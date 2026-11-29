"""API tests that run without the real model, FFmpeg or network access."""
import io
from contextlib import contextmanager
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
import numpy as np

from backend.app.detector import (
    AGGREGATIONS,
    PlattScaling,
    Prediction,
    PredictionError,
    ScoringPolicy,
    classify_score,
    load_scoring_policy,
)
from backend.app.downloader import InvalidVideoUrl, VideoDownloadError, VideoRejected, validate_tiktok_url
from backend.app.main import create_app

VIDEO_URL = "https://www.tiktok.com/@creator/video/7312345678901234567"


class FakeDetector:
    policy = ScoringPolicy(
        clips=3, aggregation="mean", likely_ai_threshold=0.9071, uncertain_threshold=0.5, source="test",
        probability=PlattScaling(slope=0.5, intercept=1.0),
    )
    ai_threshold = policy.likely_ai_threshold
    uncertain_threshold = policy.uncertain_threshold
    model_version = "test_model"
    clip_seconds = 2.0

    def __init__(self, clip_scores: tuple[float, ...] = (0.93, 0.95, 0.97), error: Exception | None = None):
        self.clip_scores = clip_scores
        self.error = error
        self.calls = 0
        self.recorded_clip_counts = []

    def predict(self, video_path: Path) -> Prediction:
        self.calls += 1
        if self.error:
            raise self.error
        score = AGGREGATIONS[self.policy.aggregation](self.clip_scores)
        verdict = classify_score(score, self.ai_threshold, self.uncertain_threshold)
        probability = self.policy.probability(score)
        return Prediction(
            ai_score=score, probability=probability, verdict=verdict, clip_scores=self.clip_scores, processing_seconds=0.01
        )

    def predict_recorded_clips(self, clip_paths: list[Path]) -> Prediction:
        self.recorded_clip_counts.append(len(clip_paths))
        return self.predict(clip_paths[0])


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
    settings = Settings(max_upload_mb=1, enable_url_downloads=True)
    app = create_app(settings, detector=detector, downloader=downloader)
    with TestClient(app) as test_client:
        yield test_client


def upload(client, content: bytes, video_id: str | None = None):
    files = {"video": ("video.mp4", io.BytesIO(content), "video/mp4")}
    data = {"video_id": video_id} if video_id else None
    return client.post("/predict/upload", files=files, data=data)


def upload_clips(client, contents: list[bytes], suffix: str = ".webm", video_id: str | None = None):
    files = [("clips", (f"clip{index}{suffix}", io.BytesIO(content), "video/webm")) for index, content in enumerate(contents)]
    data = {"video_id": video_id} if video_id else None
    return client.post("/predict/clips", files=files, data=data)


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
        "clip_seconds": 2.0,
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
    assert body["probability"] == pytest.approx(PlattScaling(0.5, 1.0)(0.95), abs=1e-4)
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
    assert policy.probability is None


def test_policy_reads_platt_scaling(tmp_path):
    calibration = tmp_path / "calibration.json"
    calibration.write_text(
        '{"model_version": "video_detector_v3", "clips": 3, "aggregation": "mean",'
        ' "thresholds": {"likely_ai": 0.8, "uncertain": 0.4},'
        ' "probability": {"method": "platt", "slope": 0.5, "intercept": 1.0}}'
    )
    policy = load_scoring_policy(calibration, "video_detector_v3", model_threshold=0.9071, fallback_uncertain=0.5)

    assert policy.probability == PlattScaling(slope=0.5, intercept=1.0)


def test_platt_scaling_is_monotonic_and_safe_at_the_extremes():
    platt = PlattScaling(slope=40.0, intercept=-5.0)
    probabilities = [platt(score) for score in (0.0, 1e-12, 0.2, 0.5, 0.8, 1.0)]

    assert probabilities == sorted(probabilities)
    assert all(0.0 <= probability <= 1.0 for probability in probabilities)


def test_fit_platt_recovers_a_known_curve():
    from backend.scripts.calibrate_thresholds import fit_platt

    generator = np.random.default_rng(0)
    logits = generator.normal(0, 3, size=20_000)
    scores = 1 / (1 + np.exp(-logits))
    labels = (generator.random(logits.size) < 1 / (1 + np.exp(-(0.6 * logits + 0.8)))).astype(int)
    platt = fit_platt(scores, labels)

    assert platt.slope == pytest.approx(0.6, abs=0.05)
    assert platt.intercept == pytest.approx(0.8, abs=0.08)


def test_fit_platt_survives_saturated_scores():
    from backend.scripts.calibrate_thresholds import fit_platt

    scores = np.array([1e-10, 1e-9, 0.3, 0.7, 1.0, 1.0])
    labels = np.array([0, 0, 1, 0, 1, 1])
    platt = fit_platt(scores, labels)

    assert np.isfinite([platt.slope, platt.intercept]).all()
    assert 0.0 < platt(0.5) < 1.0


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
    app = create_app(Settings(enable_url_downloads=True), detector=detector, downloader=FakeDownloader(error=error))
    with TestClient(app) as client:
        response = client.post("/predict", json={"url": VIDEO_URL})

    assert response.status_code == status_code


def test_undecodable_video_returns_422(downloader):
    detector = FakeDetector(error=PredictionError("ffmpeg failed"))
    app = create_app(Settings(enable_url_downloads=True), detector=detector, downloader=downloader)
    with TestClient(app) as client:
        response = client.post("/predict", json={"url": VIDEO_URL})

    assert response.status_code == 422
    assert "ffmpeg" not in response.json()["detail"]


def test_url_downloads_are_off_by_default(detector, downloader):
    app = create_app(Settings(), detector=detector, downloader=downloader)
    with TestClient(app) as client:
        response = client.post("/predict", json={"url": VIDEO_URL})

    assert response.status_code == 403
    assert "/predict/upload" in response.json()["detail"]
    assert downloader.calls == 0


def test_upload_scores_video(client):
    response = upload(client, b"not really a video")

    assert response.status_code == 200
    assert response.json()["video_id"] is None
    assert response.json()["verdict"] == "likely_ai"


def test_upload_echoes_the_tiktok_video_id(client):
    response = upload(client, b"not really a video", video_id="7312345678901234567")

    assert response.json()["video_id"] == "7312345678901234567"


def test_upload_rejects_a_malformed_video_id(client, detector):
    response = upload(client, b"not really a video", video_id="../../etc/passwd")

    assert response.status_code == 422
    assert detector.calls == 0


def test_same_upload_is_served_from_cache(client, detector):
    first = upload(client, b"the same bytes", video_id="111")
    second = upload(client, b"the same bytes", video_id="222")

    assert first.json()["cached"] is False
    assert second.json()["cached"] is True
    assert second.json()["video_id"] == "222"
    assert detector.calls == 1


def test_cache_is_keyed_by_content_not_by_claimed_video_id(client, detector):
    upload(client, b"first video", video_id="7312345678901234567")
    response = upload(client, b"a different video", video_id="7312345678901234567")

    assert response.json()["cached"] is False
    assert detector.calls == 2


def test_upload_rejects_unknown_file_type(client):
    files = {"video": ("notes.txt", io.BytesIO(b"hello"), "text/plain")}
    response = client.post("/predict/upload", files=files)

    assert response.status_code == 415


def test_upload_rejects_large_file(client):
    two_megabytes = io.BytesIO(b"0" * (2 * 1024 * 1024))
    response = client.post("/predict/upload", files={"video": ("big.mp4", two_megabytes, "video/mp4")})

    assert response.status_code == 413


def test_recorded_clips_are_scored_together(client, detector):
    response = upload_clips(client, [b"start", b"middle", b"end"], video_id="7312345678901234567")

    assert response.status_code == 200
    assert response.json()["video_id"] == "7312345678901234567"
    assert response.json()["clip_scores"] == [0.93, 0.95, 0.97]
    assert detector.recorded_clip_counts == [3]


def test_same_recorded_clips_are_served_from_cache(client, detector):
    upload_clips(client, [b"start", b"middle", b"end"])
    response = upload_clips(client, [b"start", b"middle", b"end"])

    assert response.json()["cached"] is True
    assert detector.recorded_clip_counts == [3]


def test_recorded_clips_reject_other_file_types(client, detector):
    response = upload_clips(client, [b"start"], suffix=".txt")

    assert response.status_code == 415
    assert detector.recorded_clip_counts == []


def test_recorded_clips_reject_too_many_clips(client, detector):
    response = upload_clips(client, [b"clip"] * 9)

    assert response.status_code == 422
    assert detector.recorded_clip_counts == []


def test_undecodable_recorded_clips_return_422(downloader):
    detector = FakeDetector(error=PredictionError("ffmpeg failed"))
    app = create_app(Settings(), detector=detector, downloader=downloader)
    with TestClient(app) as client:
        response = upload_clips(client, [b"start", b"middle", b"end"])

    assert response.status_code == 422
    assert "ffmpeg" not in response.json()["detail"]
