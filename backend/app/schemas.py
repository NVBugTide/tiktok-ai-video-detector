"""Request and response bodies of the API."""
from typing import Literal

from pydantic import BaseModel, Field

Verdict = Literal["likely_ai", "uncertain", "likely_real"]


class PredictUrlRequest(BaseModel):
    url: str = Field(
        max_length=2048,
        description="A TikTok video link, either full or a vm.tiktok.com short link",
        examples=["https://www.tiktok.com/@creator/video/7312345678901234567"],
    )


class Thresholds(BaseModel):
    likely_ai: float = Field(description="Scores at or above this are shown as likely AI")
    uncertain: float = Field(description="Scores between this and likely_ai are shown as uncertain")


class PredictionResponse(BaseModel):
    video_id: str | None = Field(description="TikTok video ID, when the link or the extension provided one")
    ai_score: float = Field(description="Combined score of all clips, between 0 and 1; not a calibrated probability")
    probability: float | None = Field(
        description="Calibrated chance that the video is AI-generated, fitted on the validation split; null without calibration"
    )
    verdict: Verdict
    clip_scores: list[float] = Field(description="Score of each clip, in the order they appear in the video")
    thresholds: Thresholds
    model_version: str
    cached: bool
    processing_seconds: float


class HealthResponse(BaseModel):
    status: str
    model_version: str
    device: str
    clips_per_video: int
    clip_seconds: float = Field(description="Length of one scored clip; the extension records clips a bit longer than this")
    aggregation: str
    calibration: str
