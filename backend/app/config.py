"""Runtime settings for the detector API.

Every value can be overridden with an environment variable, so the same code
runs on a laptop and inside a container without any edits.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# Chrome extension IDs are always 32 characters in the range a-p.
ANY_CHROME_EXTENSION = r"^chrome-extension://[a-p]{32}$"


def _env_list(name: str) -> list[str]:
    raw_value = os.getenv(name, "")
    return [item.strip() for item in raw_value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    artifacts_dir: Path = REPO_ROOT / "model" / "api_artifacts"
    calibration_path: Path = REPO_ROOT / "backend" / "calibration.json"
    device: str = "cpu"
    # Only used when there is no calibration file; calibration.json sets both thresholds otherwise.
    uncertain_threshold: float = 0.5
    max_video_seconds: int = 600
    max_download_mb: int = 100
    max_upload_mb: int = 100
    cache_size: int = 1000
    cache_ttl_seconds: int = 24 * 60 * 60
    allowed_origins: list[str] = field(default_factory=list)
    allowed_origin_regex: str | None = ANY_CHROME_EXTENSION

    @classmethod
    def from_env(cls) -> "Settings":
        defaults = cls()
        allowed_origins = _env_list("ALLOWED_ORIGINS")

        return cls(
            artifacts_dir=Path(os.getenv("ARTIFACTS_DIR", defaults.artifacts_dir)),
            calibration_path=Path(os.getenv("CALIBRATION_PATH", defaults.calibration_path)),
            device=os.getenv("DEVICE", defaults.device),
            uncertain_threshold=float(os.getenv("UNCERTAIN_THRESHOLD", defaults.uncertain_threshold)),
            max_video_seconds=int(os.getenv("MAX_VIDEO_SECONDS", defaults.max_video_seconds)),
            max_download_mb=int(os.getenv("MAX_DOWNLOAD_MB", defaults.max_download_mb)),
            max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", defaults.max_upload_mb)),
            cache_size=int(os.getenv("CACHE_SIZE", defaults.cache_size)),
            cache_ttl_seconds=int(os.getenv("CACHE_TTL_SECONDS", defaults.cache_ttl_seconds)),
            allowed_origins=allowed_origins,
            # Once the extension has a fixed ID, put it in ALLOWED_ORIGINS and the
            # "any Chrome extension" pattern is switched off automatically.
            allowed_origin_regex=None if allowed_origins else defaults.allowed_origin_regex,
        )
