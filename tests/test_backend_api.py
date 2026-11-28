"""API tests that run without the real model, FFmpeg or network access."""
import io
from contextlib import contextmanager
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.detector import AGGREGATIONS, Prediction, PredictionError, ScoringPolicy, classify_score, load_scoring_policy
from backend.app.downloader import InvalidVideoUrl, VideoDownloadError, VideoRejected, validate_tiktok_url
from backend.app.main import create_app

VIDEO_URL = "https://www.tiktok.com/@creator/video/7312345678901234567"


class FakeDetector:
    policy = ScoringPolicy(clips=3, aggregation="mean", likely_ai_threshold=0.9071, uncertain_threshold=0.5, source="test")
    ai_threshold = policy.likely_ai_threshold
    uncertain_threshold = policy.uncertain_threshold
    model_version = "test_model"

    def __init__(self, clip_scores: tuple[float, ...] = (0.93, 0.95, 0.97), error: Exception | None = None):
        self.clip_scores = clip_scores
        self.error = error
        self.calls = 0

    def predict(self, video_path: Path) -> Prediction:
        self.calls += 1
        if self.error:
            raise self.error
        score = AGGREGATIONS[self.policy.aggregation](self.clip_scores)
        verdict = classify_score(score, self.ai_threshold, self.uncertain_threshold)
        return Prediction(ai_score=score, verdict=verdict, clip_scores=self.clip_scores, processing_seconds=0.01)


class FakeDownloader:
    def __init__(self, video_id: str = "7312345678901234567", error: Exception | None = None):
        self.video_id = video_id
        self.error = error
        self.calls = 0

    @contextmanager
    def download(self, url: str):
        self.calls += 1
        if self.error:
            raise self.error
        yield self.video_id, Path("fake.mp4")


@pytest.fixture
def detector():
    return FakeDetector()


@pytest.fixture
def downloader():
    return FakeDownloader()


@pytest.fixture
def client(detector, downloader):
    app = create_app(Settings(max_upload_mb=1), detector=detector, downloader=downloader)
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize(
    ("score", "expected"),
    [(0.95, "likely_ai"), (0.9071, "likely_ai"), (0.7, "uncertain"), (0.5, "uncertain"), (0.2, "likely_real")],
)
def test_classify_score_bands(score, expected):
    assert classify_score(score, ai_threshold=0.9071, uncertain_threshold=0.5) == expected


@pytest.mark.parametrize(
    "url",
    [
        "https://www.tiktok.com/@creator/video/7312345678901234567",
        "https://vm.tiktok.com/ZMabc123/",
        "http://m.tiktok.com/v/video/7312345678901234567",
    ],
)
def test_accepts_tiktok_video_links(url):
    assert validate_tiktok_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/video/123",
        "https://www.tiktok.com.evil.com/video/123",
        "https://www.tiktok.com/@creator",
        "file:///etc/passwd",
        "https://user:pass@www.tiktok.com/@creator/video/123",
        "https://www.tiktok.com:8443/@creator/video/123",
    ],
)
def test_rejects_other_links(url):
    with pytest.raises(InvalidVideoUrl):
        validate_tiktok_url(url)


def test_health_reports_model(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_version": "test_model",
        "device": "cpu",
        "clips_per_video": 3,
        "aggregation": "mean",
        "calibration": "test",
    }


def test_predict_returns_verdict_clip_scores_and_thresholds(client):
    response = client.post("/predict", json={"url": VIDEO_URL})

    assert response.status_code == 200
    body = response.json()
    assert body["video_id"] == "7312345678901234567"
    assert body["ai_score"] == pytest.approx(0.95)
    assert body["clip_scores"] == [0.93, 0.95, 0.97]
    assert body["verdict"] == "likely_ai"
    assert body["thresholds"] == {"likely_ai": 0.9071, "uncertain": 0.5}
    assert body["cached"] is False


@pytest.mark.parametrize(
    ("aggregation", "expected"),
    [("mean", 0.5), ("median", 0.3), ("max", 0.96)],
)
def test_aggregations(aggregation, expected):
    assert AGGREGATIONS[aggregation]([0.24, 0.3, 0.96]) == pytest.approx(expected)


def test_policy_falls_back_to_model_threshold_without_calibration(tmp_path):
    policy = load_scoring_policy(tmp_path / "missing.json", "video_detector_v3", model_threshold=0.9071, fallback_uncertain=0.5)

    assert policy.clips == 1
    assert policy.likely_ai_threshold == 0.9071
    assert policy.source == "config.json"


def test_policy_reads_calibration_file(tmp_path):
    calibration = tmp_path / "calibration.json"
    calibration.write_text(
        '{"model_version": "video_detector_v3", "clips": 5, "aggregation": "median",'
        ' "thresholds": {"likely_ai": 0.8, "uncertain": 0.4}}'
    )
    policy = load_scoring_policy(calibration, "video_detector_v3", model_threshold=0.9071, fallback_uncertain=0.5)

    assert (policy.clips, policy.aggregation, policy.likely_ai_threshold, policy.uncertain_threshold) == (5, "median", 0.8, 0.4)


def test_policy_refuses_calibration_made_for_another_model(tmp_path):
    calibration = tmp_path / "calibration.json"
    calibration.write_text(
        '{"model_version": "video_detector_v2", "clips": 3, "aggregation": "mean",'
        ' "thresholds": {"likely_ai": 0.8, "uncertain": 0.4}}'
    )

    with pytest.raises(ValueError, match="calibrate_thresholds"):
        load_scoring_policy(calibration, "video_detector_v3", model_threshold=0.9071, fallback_uncertain=0.5)


@pytest.mark.parametrize(
    "arguments",
    [
        {"clips": 0, "aggregation": "mean", "likely_ai_threshold": 0.9, "uncertain_threshold": 0.5},
        {"clips": 3, "aggregation": "mode", "likely_ai_threshold": 0.9, "uncertain_threshold": 0.5},
        {"clips": 3, "aggregation": "mean", "likely_ai_threshold": 0.5, "uncertain_threshold": 0.9},
    ],
)
def test_policy_rejects_invalid_values(arguments):
    with pytest.raises(ValueError):
        ScoringPolicy(source="test", **arguments)


def test_repeat_scan_is_served_from_cache(client, detector, downloader):
    first = client.post("/predict", json={"url": VIDEO_URL})
    second = client.post("/predict", json={"url": VIDEO_URL})

    assert first.json()["cached"] is False
    assert second.json()["cached"] is True
    assert second.json()["ai_score"] == first.json()["ai_score"]
    assert downloader.calls == 1
    assert detector.calls == 1


def test_short_link_reuses_cache_after_resolving(client, detector, downloader):
    client.post("/predict", json={"url": VIDEO_URL})
    response = client.post("/predict", json={"url": "https://vm.tiktok.com/ZMabc123/"})

    assert response.json()["cached"] is True
    assert downloader.calls == 2
    assert detector.calls == 1


def test_predict_rejects_non_tiktok_link(client, downloader):
    response = client.post("/predict", json={"url": "https://example.com/video/1"})

    assert response.status_code == 400
    assert downloader.calls == 0


@pytest.mark.parametrize(
    ("error", "status_code"),
    [(VideoRejected("The video is too long"), 422), (VideoDownloadError("private video"), 502)],
)
def test_download_problems_map_to_status_codes(detector, error, status_code):
    app = create_app(Settings(), detector=detector, downloader=FakeDownloader(error=error))
    with TestClient(app) as client:
        response = client.post("/predict", json={"url": VIDEO_URL})

    assert response.status_code == status_code


def test_undecodable_video_returns_422(downloader):
    detector = FakeDetector(error=PredictionError("ffmpeg failed"))
    app = create_app(Settings(), detector=detector, downloader=downloader)
    with TestClient(app) as client:
        response = client.post("/predict", json={"url": VIDEO_URL})

    assert response.status_code == 422
    assert "ffmpeg" not in response.json()["detail"]


def test_upload_scores_video(client):
    files = {"video": ("clip.mp4", io.BytesIO(b"not really a video"), "video/mp4")}
    response = client.post("/predict/upload", files=files)

    assert response.status_code == 200
    assert response.json()["video_id"] is None


def test_upload_rejects_unknown_file_type(client):
    files = {"video": ("notes.txt", io.BytesIO(b"hello"), "text/plain")}
    response = client.post("/predict/upload", files=files)

    assert response.status_code == 415


def test_upload_rejects_large_file(client):
    two_megabytes = io.BytesIO(b"0" * (2 * 1024 * 1024))
    response = client.post("/predict/upload", files={"video": ("big.mp4", two_megabytes, "video/mp4")})

    assert response.status_code == 413
