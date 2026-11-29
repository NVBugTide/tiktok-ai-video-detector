"""Picks clip positions spread over a video and normalizes each clip exactly the way training did."""
import subprocess
import tempfile
from pathlib import Path
from types import ModuleType

import numpy as np


def segment_starts(duration: float, clip_seconds: float, count: int) -> list[float]:
    if count < 1:
        raise ValueError("count must be at least 1")
    if duration <= clip_seconds:
        return [0.0]
    if count == 1:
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


def remux_recording(source: Path, target: Path, timeout: float) -> None:
    _run([
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(source), "-map", "0:v:0", "-an", "-c", "copy", str(target),
    ], timeout=timeout)


def normalize_clip(inference: ModuleType, path: Path, cfg: dict, start: float, duration: float) -> np.ndarray:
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
