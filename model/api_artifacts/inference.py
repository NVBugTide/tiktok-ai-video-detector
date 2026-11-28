import json, math, subprocess, tempfile
from pathlib import Path
from fractions import Fraction
import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

def first_positive(values, parser=float):
    for value in values:
        try:
            number = float(parser(value))
            if math.isfinite(number) and number > 0:
                return number
        except (ValueError, TypeError, ZeroDivisionError):
            pass
    return None

def probe_video(path, cfg):
    result = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,r_frame_rate,duration,nb_frames,bit_rate,codec_name,pix_fmt:format=duration,bit_rate",
        "-of", "json", str(path)
    ], capture_output=True, timeout=cfg["probe_timeout"])
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-400:])

    info = json.loads(result.stdout)
    if not info.get("streams"):
        raise RuntimeError("No video stream")
    stream, container = info["streams"][0], info.get("format", {})
    fps = first_positive([stream.get("avg_frame_rate"), stream.get("r_frame_rate")], Fraction)
    duration = first_positive([stream.get("duration"), container.get("duration")])
    if duration is None and fps:
        count = first_positive([stream.get("nb_frames")])
        duration = count / fps if count else None
    if duration is None:
        raise RuntimeError("Cannot determine duration")

    width, height = int(stream["width"]), int(stream["height"])
    return {
        "width": width, "height": height, "fps": fps, "duration": duration,
        "bitrate": first_positive([stream.get("bit_rate"), container.get("bit_rate")]),
        "file_bytes": Path(path).stat().st_size, "aspect_ratio": width / height,
        "codec": stream.get("codec_name", "unknown"), "pix_fmt": stream.get("pix_fmt", "unknown")
    }

def preprocess_video(path, cfg):
    raw = probe_video(path, cfg)
    side, seconds, fps = cfg["canvas_size"], cfg["clip_seconds"], cfg["canonical_fps"]
    count = round(seconds * fps)
    start, span = max(0.0, (raw["duration"] - seconds) / 2), min(raw["duration"], seconds)
    filters = (
        f"crop=min(iw\\,ih):min(iw\\,ih),scale={side}:{side}:flags=area,setsar=1,"
        f"fps={fps}:round=up,tpad=stop_mode=clone:stop_duration={seconds},"
        f"trim=end_frame={count},setpts=N/({fps}*TB),format=yuv420p"
    )

    with tempfile.TemporaryDirectory(prefix="canonical_") as folder:
        normalized_path = Path(folder) / "clip.mp4"
        result = subprocess.run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-threads", "1", "-ss", str(start), "-t", str(span), "-i", str(path),
            "-map", "0:v:0", "-an", "-sn", "-dn", "-map_metadata", "-1",
            "-vf", filters, "-frames:v", str(count),
            "-c:v", "libx264", "-preset", cfg["encoder_preset"], "-crf", str(cfg["crf"]),
            "-pix_fmt", "yuv420p", "-r", str(fps), "-fps_mode", "cfr",
            "-video_track_timescale", str(fps * 1000),
            "-g", str(fps), "-keyint_min", str(fps), "-sc_threshold", "0",
            "-filter_threads", "1", "-threads", "1", "-movflags", "+faststart", str(normalized_path)
        ], capture_output=True, timeout=cfg["encode_timeout"])
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace")[-400:])

        normalized = probe_video(normalized_path, cfg)
        if (
            normalized["width"] != side or normalized["height"] != side
            or abs(normalized["fps"] - fps) > 0.01
            or abs(normalized["duration"] - seconds) > 0.05
            or normalized["codec"] != "h264"
        ):
            raise RuntimeError(f"Unexpected normalized metadata: {normalized}")

        targets = np.linspace(0, count - 1, cfg["num_frames"]).astype(int)
        select = "+".join(f"eq(n\\,{index})" for index in targets)
        result = subprocess.run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-threads", "1", "-i", str(normalized_path), "-vf", f"select={select}",
            "-vsync", "0", "-frames:v", str(cfg["num_frames"]),
            "-filter_threads", "1", "-threads", "1",
            "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"
        ], capture_output=True, timeout=cfg["decode_timeout"])
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace")[-400:])

        frames = np.frombuffer(result.stdout, dtype=np.uint8)
        expected = cfg["num_frames"] * side * side * 3
        if frames.size != expected:
            raise RuntimeError(f"Expected {expected} RGB values, got {frames.size}")
        return frames.reshape(cfg["num_frames"], side, side, 3).copy(), raw, normalized

def transform_frames(frames, cfg, augment=False, seed=0):
    rng = np.random.default_rng(seed)
    size, canvas = cfg["image_size"], frames.shape[1]
    crop = int(rng.integers(size, canvas + 1)) if augment else size
    top = int(rng.integers(0, canvas - crop + 1)) if augment else (canvas - crop) // 2
    left = int(rng.integers(0, canvas - crop + 1)) if augment else (canvas - crop) // 2
    flip = augment and rng.random() < 0.5
    small = max(1, round(size * rng.uniform(*cfg["resize_scale"]))) if augment else size
    quality = int(rng.integers(cfg["jpeg_quality"][0], cfg["jpeg_quality"][1] + 1)) if augment else None

    output = []
    for frame in frames:
        frame = frame[top:top + crop, left:left + crop]
        frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
        if flip:
            frame = frame[:, ::-1]
        if small < size:
            frame = cv2.resize(cv2.resize(frame, (small, small), interpolation=cv2.INTER_AREA),
                               (size, size), interpolation=cv2.INTER_LINEAR)
        if quality is not None:
            ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                                       [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not ok:
                raise RuntimeError("JPEG augmentation failed")
            frame = cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        output.append(frame)
    return np.ascontiguousarray(np.stack(output).transpose(0, 3, 1, 2))

class Encoder(nn.Module):
    def __init__(self, cfg, pretrained=False):
        super().__init__()
        path = cfg.get("pretrained_backbone_path")
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained and not path else None
        base = efficientnet_b0(weights=weights)
        if pretrained and path:
            base.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.backbone, self.pool = base.features, base.avgpool
        for name in ["mean", "std"]:
            self.register_buffer(name, torch.tensor(cfg[name]).view(1, 3, 1, 1))

    def forward(self, videos):
        b, t, c, h, w = videos.shape
        x = videos.reshape(b * t, c, h, w).float() / 255.0
        x = ((x - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
        features = self.pool(self.backbone(x)).flatten(1).reshape(b, t, -1).float()
        return torch.cat([features.mean(1), features.std(1, unbiased=False)], dim=1)

class FeatureHead(nn.Module):
    def __init__(self, mean, std, head_type="linear", hidden_dim=128, dropout=0.3):
        super().__init__()
        self.register_buffer("mean", mean.clone())
        self.register_buffer("std", std.clone())
        dim = mean.numel()
        if head_type == "linear":
            self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 1))
        elif head_type == "mlp":
            self.net = nn.Sequential(nn.Linear(dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1))
        else:
            raise ValueError(head_type)

    def forward(self, features):
        return self.net((features - self.mean) / self.std).squeeze(-1)

class VideoPredictor:
    def __init__(self, artifact_dir, device=None):
        root = Path(artifact_dir)
        self.cfg = json.loads((root / "config.json").read_text())
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        state = torch.load(root / "detector.pt", map_location="cpu", weights_only=True)

        self.encoder = Encoder(self.cfg)
        self.encoder.load_state_dict(state["encoder"])
        self.encoder.to(self.device).eval().requires_grad_(False)
        self.encoder.backbone.to(memory_format=torch.channels_last)

        dim = self.cfg["feature_dim"]
        self.head = FeatureHead(torch.zeros(dim), torch.ones(dim), self.cfg["head_type"],
                                self.cfg["hidden_dim"], self.cfg["head_dropout"])
        self.head.load_state_dict(state["head"])
        self.head.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def predict(self, path):
        frames, _, _ = preprocess_video(path, self.cfg)
        x = torch.from_numpy(transform_frames(frames, self.cfg)).unsqueeze(0).to(self.device)
        with torch.autocast(device_type=self.device.type, dtype=torch.float16,
                            enabled=self.device.type == "cuda" and self.cfg["amp"]):
            features = self.encoder(x)
        score = self.head(features.half().float()).sigmoid().item()
        threshold = self.cfg["threshold"]
        return {"ai_score": score, "threshold": threshold, "label": "ai" if score >= threshold else "real"}