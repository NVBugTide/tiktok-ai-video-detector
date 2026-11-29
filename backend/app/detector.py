"""Loads the exported model once and scores a video by scoring several clips and combining them.

Clip features are rounded through fp16 before the head, exactly as in training,
and requests take turns on the model because parallel batches only slow each other down on CPU.
The combined score is a ranking, not a probability; when calibration.json has Platt scaling
parameters, they turn it into a calibrated chance that the video is AI-generated.
"""
import importlib.util
import json
import logging
import math
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

from .segments import normalize_clip, remux_recording, segment_starts

logger = logging.getLogger(__name__)

LIKELY_AI = "likely_ai"
UNCERTAIN = "uncertain"
LIKELY_REAL = "likely_real"

AGGREGATIONS = {
    "mean": lambda scores: float(np.mean(scores)),
    "median": lambda scores: float(np.median(scores)),
    "max": lambda scores: float(np.max(scores)),
}

LOGIT_EPSILON = 1e-6


class PredictionError(Exception):
    pass


def score_logit(score: float) -> float:
    clipped = min(max(score, LOGIT_EPSILON), 1 - LOGIT_EPSILON)
    return math.log(clipped / (1 - clipped))


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1 + exponential)


@dataclass(frozen=True)
class PlattScaling:
    slope: float
    intercept: float

    def __call__(self, score: float) -> float:
        return sigmoid(self.slope * score_logit(score) + self.intercept)


@dataclass(frozen=True)
class Prediction:
    ai_score: float
    probability: float | None
    verdict: str
    clip_scores: tuple[float, ...]
    processing_seconds: float


@dataclass(frozen=True)
class ScoringPolicy:
    clips: int
    aggregation: str
    likely_ai_threshold: float
    uncertain_threshold: float
    source: str
    probability: PlattScaling | None = None

    def __post_init__(self):
        if self.clips < 1:
            raise ValueError("clips must be at least 1")
        if self.aggregation not in AGGREGATIONS:
            raise ValueError(f"aggregation must be one of {sorted(AGGREGATIONS)}")
        if not 0 < self.uncertain_threshold < self.likely_ai_threshold < 1:
            raise ValueError(
                f"Thresholds must satisfy 0 < uncertain ({self.uncertain_threshold}) "
                f"< likely_ai ({self.likely_ai_threshold}) < 1"
            )


def ensure_ffmpeg_available() -> None:
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise RuntimeError(
            f"{', '.join(missing)} not found on PATH. Install FFmpeg 6.1.1 with libx264, "
            "the same version the model was trained with."
        )


def classify_score(score: float, ai_threshold: float, uncertain_threshold: float) -> str:
    if score >= ai_threshold:
        return LIKELY_AI
    if score >= uncertain_threshold:
        return UNCERTAIN
    return LIKELY_REAL


def load_inference_module(artifacts_dir: Path) -> ModuleType:
    source = artifacts_dir / "inference.py"
    if not source.is_file():
        raise FileNotFoundError(f"inference.py was not found in {artifacts_dir}")

    spec = importlib.util.spec_from_file_location("exported_detector_inference", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_scoring_policy(
    calibration_path: Path, model_version: str, model_threshold: float, fallback_uncertain: float
) -> ScoringPolicy:
    if not calibration_path.is_file():
        logger.warning("No calibration file at %s; scoring one centered clip per video", calibration_path)
        return ScoringPolicy(
            clips=1,
            aggregation="mean",
            likely_ai_threshold=model_threshold,
            uncertain_threshold=fallback_uncertain,
            source="config.json",
        )

    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    if calibration["model_version"] != model_version:
        raise ValueError(
            f"{calibration_path.name} was made for {calibration['model_version']}, "
            f"but the loaded model is {model_version}. Run calibrate_thresholds.py again."
        )

    platt = calibration.get("probability")
    return ScoringPolicy(
        clips=calibration["clips"],
        aggregation=calibration["aggregation"],
        likely_ai_threshold=calibration["thresholds"]["likely_ai"],
        uncertain_threshold=calibration["thresholds"]["uncertain"],
        source=calibration_path.name,
        probability=PlattScaling(platt["slope"], platt["intercept"]) if platt else None,
    )


class VideoScorer:
    def __init__(self, artifacts_dir: Path, device: str = "cpu"):
        self.inference = load_inference_module(artifacts_dir)
        self._predictor = self.inference.VideoPredictor(artifacts_dir, device=device)
        self.cfg = self._predictor.cfg
        self.model_version = Path(self.cfg.get("output_dir", "unknown")).name
        self.model_threshold = float(self.cfg["threshold"])
        self._model_lock = threading.Lock()

    def probe_duration(self, video_path: Path) -> float:
        return float(self.inference.probe_video(video_path, self.cfg)["duration"])

    def score_clips(self, video_path: Path, starts: list[float], duration: float) -> list[float]:
        with ThreadPoolExecutor(max_workers=len(starts)) as pool:
            clips = list(pool.map(lambda start: normalize_clip(self.inference, video_path, self.cfg, start, duration), starts))
        return self._score_frames(clips)

    def score_recorded_clips(self, clip_paths: list[Path]) -> list[float]:
        def prepare(clip_path: Path) -> np.ndarray:
            remuxed_path = clip_path.with_name(f"{clip_path.stem}_remuxed.mkv")
            remux_recording(clip_path, remuxed_path, self.cfg["encode_timeout"])
            duration = self.probe_duration(remuxed_path)
            start = segment_starts(duration, self.cfg["clip_seconds"], count=1)[0]
            return normalize_clip(self.inference, remuxed_path, self.cfg, start, duration)

        with ThreadPoolExecutor(max_workers=len(clip_paths)) as pool:
            clips = list(pool.map(prepare, clip_paths))
        return self._score_frames(clips)

    def _score_frames(self, clips: list[np.ndarray]) -> list[float]:
        batch = np.stack([self.inference.transform_frames(frames, self.cfg) for frames in clips])
        return self._run_model(batch)

    @torch.inference_mode()
    def _run_model(self, batch: np.ndarray) -> list[float]:
        device = self._predictor.device
        frames = torch.from_numpy(batch).to(device)

        with self._model_lock:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda" and self.cfg["amp"]):
                features = self._predictor.encoder(frames)
            scores = self._predictor.head(features.half().float()).sigmoid()

        return scores.cpu().tolist()


class Detector:
    def __init__(self, scorer: VideoScorer, policy: ScoringPolicy):
        self.scorer = scorer
        self.policy = policy

    @property
    def model_version(self) -> str:
        return self.scorer.model_version

    @property
    def ai_threshold(self) -> float:
        return self.policy.likely_ai_threshold

    @property
    def uncertain_threshold(self) -> float:
        return self.policy.uncertain_threshold

    @property
    def clip_seconds(self) -> float:
        return float(self.scorer.cfg["clip_seconds"])

    def predict(self, video_path: Path) -> Prediction:
        def score_video() -> list[float]:
            duration = self.scorer.probe_duration(video_path)
            starts = segment_starts(duration, self.clip_seconds, self.policy.clips)
            return self.scorer.score_clips(video_path, starts, duration)

        return self._predict(score_video)

    def predict_recorded_clips(self, clip_paths: list[Path]) -> Prediction:
        return self._predict(lambda: self.scorer.score_recorded_clips(clip_paths))

    def _predict(self, score_clips: Callable[[], list[float]]) -> Prediction:
        started = time.perf_counter()

        try:
            clip_scores = score_clips()
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
            raise PredictionError(str(error)) from error

        score = AGGREGATIONS[self.policy.aggregation](clip_scores)
        return Prediction(
            ai_score=score,
            probability=self.policy.probability(score) if self.policy.probability else None,
            verdict=classify_score(score, self.ai_threshold, self.uncertain_threshold),
            clip_scores=tuple(clip_scores),
            processing_seconds=time.perf_counter() - started,
        )
