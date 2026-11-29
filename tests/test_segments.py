"""Clip selection, and a check that our clip normalization matches the exported inference.py.

The parity test needs FFmpeg and the model artifacts, and is skipped without them.
"""
import json
import shutil
import subprocess

import numpy as np
import pytest

from backend.app.config import Settings
from backend.app.segments import normalize_clip, remux_recording, segment_starts


def test_single_clip_is_centred_like_training():
    assert segment_starts(duration=10.0, clip_seconds=2.0, count=1) == [4.0]


def test_clips_are_spread_over_the_whole_video():
    starts = segment_starts(duration=12.0, clip_seconds=2.0, count=3)

    assert starts == [1.0, 5.0, 9.0]


def test_clips_stay_inside_the_video():
    starts = segment_starts(duration=4.0, clip_seconds=2.0, count=5)

    assert min(starts) == 0.0
    assert max(starts) == 2.0
    assert starts == sorted(set(starts))


def test_video_shorter_than_a_clip_is_scored_once_from_the_start():
    assert segment_starts(duration=1.5, clip_seconds=2.0, count=3) == [0.0]


def test_clip_count_must_be_positive():
    with pytest.raises(ValueError):
        segment_starts(duration=10.0, clip_seconds=2.0, count=0)


@pytest.fixture(scope="module")
def inference_module():
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("FFmpeg is not installed")
    artifacts_dir = Settings().artifacts_dir
    if not (artifacts_dir / "inference.py").is_file():
        pytest.skip("Model artifacts are not available")

    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    from backend.app.detector import load_inference_module

    return load_inference_module(artifacts_dir)


@pytest.fixture(scope="module")
def synthetic_video(tmp_path_factory):
    if shutil.which("ffmpeg") is None:
        pytest.skip("FFmpeg is not installed")
    path = tmp_path_factory.mktemp("video") / "test_pattern.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=7:size=640x360:rate=30",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )
    return path


@pytest.fixture(scope="module")
def model_config(inference_module):
    return json.loads((Settings().artifacts_dir / "config.json").read_text())


def test_centred_clip_matches_exported_inference(inference_module, model_config, synthetic_video):
    expected_frames, raw, _ = inference_module.preprocess_video(synthetic_video, model_config)

    start = segment_starts(raw["duration"], model_config["clip_seconds"], count=1)[0]
    frames = normalize_clip(inference_module, synthetic_video, model_config, start, raw["duration"])

    assert np.array_equal(frames, expected_frames)


def test_other_clip_positions_give_different_frames(inference_module, model_config, synthetic_video):
    duration = inference_module.probe_video(synthetic_video, model_config)["duration"]
    starts = segment_starts(duration, model_config["clip_seconds"], count=3)

    first_clip = normalize_clip(inference_module, synthetic_video, model_config, starts[0], duration)
    last_clip = normalize_clip(inference_module, synthetic_video, model_config, starts[-1], duration)

    assert not np.array_equal(first_clip, last_clip)


def test_remuxed_browser_recording_gets_a_duration(inference_module, model_config, synthetic_video, tmp_path):
    # "-live 1" writes WebM the way a browser's MediaRecorder does: no duration in the header.
    recording = tmp_path / "recording.webm"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(synthetic_video), "-t", "2.5", "-c:v", "libvpx-vp9",
         "-deadline", "realtime", "-f", "webm", "-live", "1", str(recording)],
        check=True,
    )
    remuxed = tmp_path / "recording.mkv"
    remux_recording(recording, remuxed, timeout=30)

    duration = inference_module.probe_video(remuxed, model_config)["duration"]
    start = segment_starts(duration, model_config["clip_seconds"], count=1)[0]
    frames = normalize_clip(inference_module, remuxed, model_config, start, duration)

    assert duration == pytest.approx(2.5, abs=0.1)
    assert frames.shape == (model_config["num_frames"], model_config["canvas_size"], model_config["canvas_size"], 3)
