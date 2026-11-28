import json, math, subprocess
from pathlib import Path
from fractions import Fraction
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

def decode_frames(path, cfg):
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=avg_frame_rate,r_frame_rate,duration,nb_frames:format=duration",
        "-of", "json", str(path)
    ], capture_output=True, timeout=cfg["probe_timeout"])
    if probe.returncode:
        raise RuntimeError(probe.stderr.decode(errors="replace")[-400:])

    info = json.loads(probe.stdout)
    if not info.get("streams"):
        raise RuntimeError("No video stream")
    stream = info["streams"][0]

    fps = first_positive([stream.get("avg_frame_rate"), stream.get("r_frame_rate")], Fraction)
    if fps is None:
        raise RuntimeError("Cannot determine FPS")
    duration = first_positive([stream.get("duration"), info.get("format", {}).get("duration")])
    if duration is None:
        try:
            duration = int(stream["nb_frames"]) / fps
        except (ValueError, TypeError, KeyError):
            raise RuntimeError("Cannot determine video duration")
    if duration <= 0:
        raise RuntimeError("Invalid video duration")

    span = min(duration, cfg["segment_seconds"], cfg["max_segment_frames"] / fps)
    start = max(0.0, (duration - span) / 2)
    count = max(1, min(cfg["max_segment_frames"], int(span * fps)))
    targets = np.linspace(0, count - 1, cfg["num_frames"]).astype(int)
    unique, size = np.unique(targets), cfg["image_size"]
    select = "+".join(f"eq(n\\,{i})" for i in unique)
    filters = f"select={select},scale={size}:{size}:force_original_aspect_ratio=increase:flags=area,crop={size}:{size},setsar=1"

    result = subprocess.run([
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-threads", "1", "-ss", f"{start:.6f}", "-t", f"{span:.6f}", "-i", str(path),
        "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", filters, "-vsync", "0",
        "-frames:v", str(len(unique)), "-filter_threads", "1", "-threads", "1",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"
    ], capture_output=True, timeout=cfg["decode_timeout"])
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-400:])

    pixels = size * size * 3
    n = len(result.stdout) // pixels
    if n == 0 or len(result.stdout) % pixels:
        raise RuntimeError("No complete RGB frame decoded")
    frames = np.frombuffer(result.stdout, dtype=np.uint8).reshape(n, size, size, 3)
    return np.ascontiguousarray(frames[np.searchsorted(unique, targets).clip(0, n - 1)])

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
            raise ValueError(f"Unknown head type: {head_type}")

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
        self.head = FeatureHead(
            torch.zeros(dim), torch.ones(dim), self.cfg["head_type"],
            self.cfg["hidden_dim"], self.cfg["head_dropout"]
        )
        self.head.load_state_dict(state["head"])
        self.head.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def predict(self, path):
        frames = decode_frames(path, self.cfg)
        x = torch.from_numpy(frames.transpose(0, 3, 1, 2).copy()).unsqueeze(0).to(self.device)
        with torch.autocast(
            device_type=self.device.type, dtype=torch.float16,
            enabled=self.device.type == "cuda" and self.cfg["amp"]
        ):
            features = self.encoder(x)
        score = self.head(features.half().float()).sigmoid().item()
        threshold = self.cfg["threshold"]
        return {"ai_score": score, "threshold": threshold, "label": "ai" if score >= threshold else "real"}