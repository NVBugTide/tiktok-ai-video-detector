"""FastAPI app that scores TikTok videos with the exported AI-video detector.

Run it from the repository root:
    uvicorn backend.app.main:app --port 8000
"""
import logging
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import BinaryIO

from fastapi import APIRouter, FastAPI, File, HTTPException, Request, UploadFile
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
UPLOAD_CHUNK_BYTES = 1024 * 1024

router = APIRouter()


def build_response(prediction: Prediction, detector: Detector, video_id: str | None) -> PredictionResponse:
    return PredictionResponse(
        video_id=video_id,
        ai_score=round(prediction.ai_score, 6),
        verdict=prediction.verdict,
        clip_scores=[round(score, 6) for score in prediction.clip_scores],
        thresholds=Thresholds(likely_ai=detector.ai_threshold, uncertain=detector.uncertain_threshold),
        model_version=detector.model_version,
        cached=False,
        processing_seconds=round(prediction.processing_seconds, 3),
    )


def find_cached_result(cache: ResultCache, video_id: str | None) -> PredictionResponse | None:
    if not video_id:
        return None

    cached = cache.get(video_id)
    if cached is None:
        return None
    return cached.model_copy(update={"cached": True})


def save_upload(source: BinaryIO, destination: Path, max_bytes: int) -> None:
    """Copy the upload to disk in chunks and stop as soon as it gets too big."""
    written = 0
    with destination.open("wb") as target:
        while chunk := source.read(UPLOAD_CHUNK_BYTES):
            written += len(chunk)
            if written > max_bytes:
                raise HTTPException(status_code=413, detail=f"The upload is larger than {max_bytes // (1024 * 1024)} MB")
            target.write(chunk)


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    state = request.app.state
    policy = state.detector.policy
    return HealthResponse(
        status="ok",
        model_version=state.detector.model_version,
        device=state.settings.device,
        clips_per_video=policy.clips,
        aggregation=policy.aggregation,
        calibration=policy.source,
    )


@router.post("/predict", response_model=PredictionResponse)
def predict_from_url(body: PredictUrlRequest, request: Request) -> PredictionResponse:
    """Download a TikTok video by its link and score it."""
    state = request.app.state

    try:
        url = validate_tiktok_url(body.url)
    except InvalidVideoUrl as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    # Full links already contain the video ID, so a repeat scan needs no download at all.
    cached = find_cached_result(state.cache, video_id_from_url(url))
    if cached:
        return cached

    try:
        with state.downloader.download(url) as (video_id, video_path):
            # Short links only reveal their video ID after yt-dlp has resolved them.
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
def predict_from_upload(request: Request, video: UploadFile = File(...)) -> PredictionResponse:
    """Score an uploaded video file. Handy for testing without TikTok."""
    state = request.app.state
    suffix = Path(video.filename or "").suffix.lower()

    if suffix not in ALLOWED_UPLOAD_SUFFIXES:
        allowed = ", ".join(sorted(ALLOWED_UPLOAD_SUFFIXES))
        raise HTTPException(status_code=415, detail=f"Unsupported file type; use one of {allowed}")

    with tempfile.TemporaryDirectory(prefix="upload_") as folder:
        video_path = Path(folder) / f"upload{suffix}"
        save_upload(video.file, video_path, state.settings.max_upload_mb * 1024 * 1024)

        try:
            prediction = state.detector.predict(video_path)
        except PredictionError as error:
            logger.warning("Could not score upload %s: %s", video.filename, error)
            raise HTTPException(status_code=422, detail="The video could not be decoded") from error

    return build_response(prediction, state.detector, video_id=None)


def create_app(settings: Settings | None = None, detector=None, downloader=None) -> FastAPI:
    """Build the app. Tests pass in fake detector and downloader objects to skip the real model."""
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
