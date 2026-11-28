"""Pick clips from a video and normalize each one exactly the way training did.

The exported inference.py only ever scores the clip in the middle of a video.
A TikTok video can look real in the middle and obviously generated at the
start, so the API scores a few clips spread over the whole video instead.
Every clip still goes through the same H.264 normalization as training;
tests/test_segments.py checks that the centered clip matches inference.py
frame for frame.
"""
import subprocess
import tempfile
from pathlib import Path
from types import ModuleType

import numpy as np


def segment_starts(duration: float, clip_seconds: float, count: int) -> list[float]:
    """Start times of `count` clips spread evenly over the video, in seconds.

    Short videos get fewer, overlapping clips; a video shorter than one clip
    is scored once from the beginning, just like in training.
    """
    if count < 1:
        raise ValueError("count must be at least 1")
    if duration <= clip_seconds:
        return [0.0]
    if count == 1:
        # Same arithmetic as preprocess_video in inference.py, so the clip is identical.
        return [(duration - clip_seconds) / 2]

    latest_start = duration - clip_seconds
    starts = set()
    for index in range(count):
        center = duration * (index + 0.5) / count
        start = min(max(center - clip_seconds / 2, 0.0), latest_start)
        starts.add(round(start, 3))
    return sorted(starts)


def _run(command: list[str], timeout: float) -> bytes:
    result = subprocess.run(command, capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-400:])
    return result.stdout


def normalize_clip(inference: ModuleType, path: Path, cfg: dict, start: float, duration: float) -> np.ndarray:
    """Return the RGB frames of one normalized clip, shaped (frames, side, side, 3).

    This follows preprocess_video in inference.py step by step; the only
    difference is that the caller chooses where the clip starts.
    """
    side, seconds, fps = cfg["canvas_size"], cfg["clip_seconds"], cfg["canonical_fps"]
    frame_count = round(seconds * fps)
    span = min(duration - start, seconds)
    filters = (
        f"crop=min(iw\\,ih):min(iw\\,ih),scale={side}:{side}:flags=area,setsar=1,"
        f"fps={fps}:round=up,tpad=stop_mode=clone:stop_duration={seconds},"
        f"trim=end_frame={frame_count},setpts=N/({fps}*TB),format=yuv420p"
    )

    with tempfile.TemporaryDirectory(prefix="clip_") as folder:
        clip_path = Path(folder) / "clip.mp4"
        _run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-threads", "1", "-ss", str(start), "-t", str(span), "-i", str(path),
            "-map", "0:v:0", "-an", "-sn", "-dn", "-map_metadata", "-1",
            "-vf", filters, "-frames:v", str(frame_count),
            "-c:v", "libx264", "-preset", cfg["encoder_preset"], "-crf", str(cfg["crf"]),
            "-pix_fmt", "yuv420p", "-r", str(fps), "-fps_mode", "cfr",
            "-video_track_timescale", str(fps * 1000),
            "-g", str(fps), "-keyint_min", str(fps), "-sc_threshold", "0",
            "-filter_threads", "1", "-threads", "1", "-movflags", "+faststart", str(clip_path),
        ], timeout=cfg["encode_timeout"])

        normalized = inference.probe_video(clip_path, cfg)
        if (
            normalized["width"] != side or normalized["height"] != side
            or abs(normalized["fps"] - fps) > 0.01
            or abs(normalized["duration"] - seconds) > 0.05
            or normalized["codec"] != "h264"
        ):
            raise RuntimeError(f"Unexpected normalized metadata: {normalized}")

        targets = np.linspace(0, frame_count - 1, cfg["num_frames"]).astype(int)
        select = "+".join(f"eq(n\\,{index})" for index in targets)
        raw_frames = _run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-threads", "1", "-i", str(clip_path), "-vf", f"select={select}",
            "-vsync", "0", "-frames:v", str(cfg["num_frames"]),
            "-filter_threads", "1", "-threads", "1",
            "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
        ], timeout=cfg["decode_timeout"])

    frames = np.frombuffer(raw_frames, dtype=np.uint8)
    expected = cfg["num_frames"] * side * side * 3
    if frames.size != expected:
        raise RuntimeError(f"Expected {expected} RGB values, got {frames.size}")
    return frames.reshape(cfg["num_frames"], side, side, 3).copy()
