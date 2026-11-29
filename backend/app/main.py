"""FastAPI app that scores TikTok videos sent by the browser extension.

Run it from the repository root: uvicorn backend.app.main:app --port 8000
"""
import hashlib
import logging
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import BinaryIO

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .cache import ResultCache
from .config import Settings
from .detector import (
    Detector,
    Prediction,
    PredictionError,
    VideoScorer,
    ensure_ffmpeg_available,
    load_scoring_policy,
)
from .downloader import (
    InvalidVideoUrl,
    TikTokDownloader,
    VideoDownloadError,
    VideoRejected,
    validate_tiktok_url,
    video_id_from_url,
)
from .schemas import HealthResponse, PredictionResponse, PredictUrlRequest, Thresholds

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("detector_api")

ALLOWED_UPLOAD_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".m4v"}
RECORDED_CLIP_SUFFIXES = {".webm", ".mp4", ".mkv"}
MAX_RECORDED_CLIP_BYTES = 20 * 1024 * 1024
MAX_RECORDED_CLIPS = 8
UPLOAD_CHUNK_BYTES = 1024 * 1024
TIKTOK_VIDEO_ID_PATTERN = r"^\d{1,32}$"

router = APIRouter()


def build_response(prediction: Prediction, detector: Detector, video_id: str | None) -> PredictionResponse:
    return PredictionResponse(
        video_id=video_id,
        ai_score=round(prediction.ai_score, 6),
        probability=None if prediction.probability is None else round(prediction.probability, 4),
        verdict=prediction.verdict,
        clip_scores=[round(score, 6) for score in prediction.clip_scores],
        thresholds=Thresholds(likely_ai=detector.ai_threshold, uncertain=detector.uncertain_threshold),
        model_version=detector.model_version,
        cached=False,
        processing_seconds=round(prediction.processing_seconds, 3),
    )


def find_cached_result(cache: ResultCache, key: str | None) -> PredictionResponse | None:
    if not key:
        return None

    cached = cache.get(key)
    if cached is None:
        return None
    return cached.model_copy(update={"cached": True})


def upload_suffix(upload: UploadFile, allowed: set[str]) -> str:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(status_code=415, detail=f"Unsupported file type; use one of {', '.join(sorted(allowed))}")
    return suffix


def save_upload(source: BinaryIO, destination: Path, max_bytes: int) -> str:
    written = 0
    digest = hashlib.sha256()
    with destination.open("wb") as target:
        while chunk := source.read(UPLOAD_CHUNK_BYTES):
            written += len(chunk)
            if written > max_bytes:
                raise HTTPException(status_code=413, detail=f"The upload is larger than {max_bytes // (1024 * 1024)} MB")
            digest.update(chunk)
            target.write(chunk)
    return digest.hexdigest()


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    state = request.app.state
    policy = state.detector.policy
    return HealthResponse(
        status="ok",
        model_version=state.detector.model_version,
        device=state.settings.device,
        clips_per_video=policy.clips,
        clip_seconds=state.detector.clip_seconds,
        aggregation=policy.aggregation,
        calibration=policy.source,
    )


@router.post("/predict", response_model=PredictionResponse)
def predict_from_url(body: PredictUrlRequest, request: Request) -> PredictionResponse:
    state = request.app.state

    if not state.settings.enable_url_downloads:
        raise HTTPException(
            status_code=403,
            detail="Downloading by link is turned off on this server; upload the video file to /predict/upload instead",
        )

    try:
        url = validate_tiktok_url(body.url)
    except InvalidVideoUrl as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    cached = find_cached_result(state.cache, video_id_from_url(url))
    if cached:
        return cached

    try:
        with state.downloader.download(url) as (video_id, video_path):
            cached = find_cached_result(state.cache, video_id)
            if cached:
                return cached
            prediction = state.detector.predict(video_path)
    except VideoRejected as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except VideoDownloadError as error:
        logger.warning("Download failed for %s: %s", url, error)
        raise HTTPException(status_code=502, detail="Could not download this TikTok video") from error
    except PredictionError as error:
        logger.warning("Could not score %s: %s", url, error)
        raise HTTPException(status_code=422, detail="The video could not be decoded") from error

    response = build_response(prediction, state.detector, video_id)
    state.cache.put(video_id, response)
    logger.info("Scored %s: %.4f (%s) in %.2fs", video_id, prediction.ai_score, prediction.verdict, prediction.processing_seconds)
    return response


@router.post("/predict/upload", response_model=PredictionResponse)
def predict_from_upload(
    request: Request,
    video: UploadFile = File(...),
    video_id: str | None = Form(None, pattern=TIKTOK_VIDEO_ID_PATTERN),
) -> PredictionResponse:
    state = request.app.state
    suffix = upload_suffix(video, ALLOWED_UPLOAD_SUFFIXES)

    with tempfile.TemporaryDirectory(prefix="upload_") as folder:
        video_path = Path(folder) / f"upload{suffix}"
        content_hash = save_upload(video.file, video_path, state.settings.max_upload_mb * 1024 * 1024)
        cache_key = f"sha256:{content_hash}"

        cached = find_cached_result(state.cache, cache_key)
        if cached:
            return cached.model_copy(update={"video_id": video_id})

        try:
            prediction = state.detector.predict(video_path)
        except PredictionError as error:
            logger.warning("Could not score upload %s: %s", video.filename, error)
            raise HTTPException(status_code=422, detail="The video could not be decoded") from error

    response = build_response(prediction, state.detector, video_id)
    state.cache.put(cache_key, response)
    logger.info(
        "Scored upload %s: %.4f (%s) in %.2fs",
        video_id or content_hash[:12], prediction.ai_score, prediction.verdict, prediction.processing_seconds,
    )
    return response


@router.post("/predict/clips", response_model=PredictionResponse)
def predict_from_recorded_clips(
    request: Request,
    clips: list[UploadFile] = File(...),
    video_id: str | None = Form(None, pattern=TIKTOK_VIDEO_ID_PATTERN),
) -> PredictionResponse:
    state = request.app.state

    if len(clips) > MAX_RECORDED_CLIPS:
        raise HTTPException(status_code=422, detail=f"Send at most {MAX_RECORDED_CLIPS} clips")
    suffixes = [upload_suffix(clip, RECORDED_CLIP_SUFFIXES) for clip in clips]

    with tempfile.TemporaryDirectory(prefix="clips_") as folder:
        clip_paths, content_hashes = [], []
        for index, (clip, suffix) in enumerate(zip(clips, suffixes)):
            clip_path = Path(folder) / f"clip{index}{suffix}"
            content_hashes.append(save_upload(clip.file, clip_path, MAX_RECORDED_CLIP_BYTES))
            clip_paths.append(clip_path)

        cache_key = "clips:" + hashlib.sha256("".join(content_hashes).encode()).hexdigest()
        cached = find_cached_result(state.cache, cache_key)
        if cached:
            return cached.model_copy(update={"video_id": video_id})

        try:
            prediction = state.detector.predict_recorded_clips(clip_paths)
        except PredictionError as error:
            logger.warning("Could not score %d recorded clips: %s", len(clip_paths), error)
            raise HTTPException(status_code=422, detail="The recorded clips could not be decoded") from error

    response = build_response(prediction, state.detector, video_id)
    state.cache.put(cache_key, response)
    logger.info(
        "Scored %d recorded clips of %s: %.4f (%s) in %.2fs",
        len(clip_paths), video_id or "an unknown video", prediction.ai_score, prediction.verdict, prediction.processing_seconds,
    )
    return response


def create_app(settings: Settings | None = None, detector=None, downloader=None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if detector is None:
            ensure_ffmpeg_available()
            logger.info("Loading model from %s on %s", settings.artifacts_dir, settings.device)
            scorer = VideoScorer(settings.artifacts_dir, settings.device)
            policy = load_scoring_policy(
                settings.calibration_path, scorer.model_version, scorer.model_threshold, settings.uncertain_threshold
            )
            logger.info("Scoring policy: %s", policy)
            app.state.detector = Detector(scorer, policy)
        else:
            app.state.detector = detector

        app.state.downloader = downloader or TikTokDownloader(settings.max_video_seconds, settings.max_download_mb)
        app.state.cache = ResultCache(settings.cache_size, settings.cache_ttl_seconds)
        logger.info("Detector %s is ready", app.state.detector.model_version)
        yield

    app = FastAPI(title="TikTok AI Video Detector API", version="1.0.0", lifespan=lifespan)
    app.state.settings = settings
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_origin_regex=settings.allowed_origin_regex,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    app.include_router(router)
    return app


app = create_app()
