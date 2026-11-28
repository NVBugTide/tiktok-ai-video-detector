# Detector API

FastAPI service that the browser extension calls to score a TikTok video. It downloads the video with yt-dlp, runs the exported model from `model/api_artifacts`, and returns a score with a three-level verdict.

## Setup

You need Python 3.11+ and **FFmpeg 6.1.1 with libx264** on `PATH`. That is the version the model was trained with; other versions re-encode slightly differently and shift the scores.

From the repository root:

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate

# CPU build of PyTorch (on Linux the default build pulls in several GB of CUDA)
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r backend/requirements-dev.txt
```

## Run

```bash
uvicorn backend.app.main:app --port 8000
```

Interactive docs are at http://localhost:8000/docs.

## Endpoints

| Method | Path | Body | Purpose |
|---|---|---|---|
| GET | `/health` | | Model version and device |
| POST | `/predict` | `{"url": "https://www.tiktok.com/@user/video/<id>"}` | Download and score a TikTok video |
| POST | `/predict/upload` | multipart form, field `video` | Score a local file, useful for testing |

Example response:

```json
{
  "video_id": "7312345678901234567",
  "ai_score": 0.9532,
  "verdict": "likely_ai",
  "thresholds": {"likely_ai": 0.9071, "uncertain": 0.5},
  "model_version": "video_detector_v3",
  "cached": false,
  "processing_seconds": 1.84
}
```

`verdict` is one of `likely_ai`, `uncertain` or `likely_real`. `ai_score` is a raw model score, not a calibrated probability, so the extension should show the verdict rather than the number as a percentage. `clip_scores` holds the score of each clip in playback order.

## How a video is scored

The model was trained on one 2-second clip from the middle of each video. TikTok videos often change scene, and the middle can look real while the rest is clearly generated, so the API scores several clips spread over the video and combines them. Each clip goes through exactly the same H.264 normalization as training (`tests/test_segments.py` checks this against `inference.py`).

How many clips, how they are combined (`mean`, `median` or `max`) and both thresholds come from `backend/calibration.json`. Without that file the API scores one centred clip with the threshold from `model/api_artifacts/config.json`.

To regenerate the calibration, for example after retraining, score held-out videos and let the script pick the best setting on the validation split:

```bash
python -m backend.scripts.calibrate_thresholds --manifest eval/manifest.csv --scores eval/clip_scores.csv
```

The manifest is a CSV with `split` (`val` or `test`), `label` (0 real, 1 AI) and `local_path`. The likely-AI threshold targets 3% false positives on real validation videos and the uncertain threshold 10%; change them with `--ai-fpr` and `--uncertain-fpr`.

Errors: `400` for links that are not TikTok videos, `413`/`415` for bad uploads, `422` when a video breaks a limit or cannot be decoded, `502` when TikTok refuses the download.

## Configuration

All settings are environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `ARTIFACTS_DIR` | `model/api_artifacts` | Folder with `inference.py`, `detector.pt`, `config.json` |
| `CALIBRATION_PATH` | `backend/calibration.json` | Clip count, aggregation and thresholds |
| `DEVICE` | `cpu` | `cpu` or `cuda` |
| `UNCERTAIN_THRESHOLD` | `0.5` | Lower edge of the "uncertain" band, only used when there is no calibration file |
| `MAX_VIDEO_SECONDS` | `600` | Longer videos are rejected before downloading |
| `MAX_DOWNLOAD_MB` / `MAX_UPLOAD_MB` | `100` | Size limits |
| `CACHE_SIZE` / `CACHE_TTL_SECONDS` | `1000` / `86400` | In-memory result cache |
| `ALLOWED_ORIGINS` | empty | Comma-separated origins, e.g. `chrome-extension://<your-extension-id>`. While empty, any Chrome extension may call the API |
| `LOG_LEVEL` | `INFO` | Python logging level |

## Tests

```bash
pytest tests
```

The tests use a fake model and downloader, so they need neither FFmpeg nor network access.

## Notes

- TikTok changes its site often. When downloads start failing with `502`, upgrade yt-dlp first: `pip install -U yt-dlp`.
- Only TikTok hosts are accepted, so the server cannot be used to fetch arbitrary URLs.
- The cache lives in memory and is lost on restart. For several workers or containers, replace `ResultCache` with a Redis-backed class that has the same `get`/`put` methods.
