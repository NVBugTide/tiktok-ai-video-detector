# Detector API

FastAPI service that scores TikTok videos for the browser extension. The extension sends the video the user is watching, either the whole file or a few short clips it recorded, and gets back a verdict: `likely_ai`, `uncertain` or `likely_real`.

The server never downloads from TikTok by itself, because that breaks TikTok's terms and gets the server's IP blocked. A download-by-link endpoint exists for local testing only.

## Setup

Requires Python 3.11+ and **FFmpeg 6.1.1 with libx264** on `PATH`. The model was trained with that version; other versions shift the scores slightly.

From the repository root, on Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r backend/requirements-dev.txt
```

On macOS or Linux, activate with `source .venv/bin/activate` instead. The CPU index for PyTorch avoids downloading several GB of CUDA libraries.

## Run

```bash
uvicorn backend.app.main:app --port 8000
```

Interactive docs: http://localhost:8000/docs

## Endpoints

| Method | Path | Body | Purpose |
|---|---|---|---|
| GET | `/health` | | Model version, clip count and clip length |
| POST | `/predict/upload` | form: `video` file, optional `video_id` | Score a whole video file |
| POST | `/predict/clips` | form: one `clips` file per clip, optional `video_id` | Score clips recorded by the extension |
| POST | `/predict` | `{"url": "<tiktok link>"}` | Download and score; needs `ENABLE_URL_DOWNLOADS=true` |

Example response:

```json
{
  "video_id": "7312345678901234567",
  "ai_score": 0.7914,
  "probability": 0.8438,
  "verdict": "likely_ai",
  "clip_scores": [0.6521, 0.8817, 0.8404],
  "thresholds": {"likely_ai": 0.6431, "uncertain": 0.224},
  "model_version": "video_detector_v3",
  "cached": false,
  "processing_seconds": 1.84
}
```

- `ai_score` is the raw model score. It ranks videos well but is not a probability.
- `probability` is the calibrated chance that the video is AI-generated, from Platt scaling fitted on the validation split. It assumes about half the videos are AI, as in that split, so on a feed with fewer AI videos the real odds are lower. It is `null` when `calibration.json` has no Platt parameters.
- `clip_scores` are in playback order.
- `video_id` is only echoed back. Results are cached by the file's SHA-256, so a client cannot plant a wrong result for someone else's video.

Errors: `400` not a TikTok link, `403` link downloads are off, `413`/`415` upload too large or wrong type, `422` video cannot be decoded or breaks a limit, `502` TikTok refused the download.

## How scoring works

The model was trained on one 2-second clip from the middle of each video. Because TikTok videos often change scene, the API scores several clips spread over the video and averages them. Every clip goes through the same H.264 normalization as training.

`backend/calibration.json` sets the clip count, how scores are combined, both thresholds and the Platt scaling parameters. Without it, the API scores one centred clip with the threshold from `model/api_artifacts/config.json`.

Recorded clips from the extension are slightly longer than one clip. The API remuxes each recording, since browser recordings have no duration, and scores the 2 seconds in its middle.

To recalibrate after retraining:

```bash
python -m backend.scripts.calibrate_thresholds --manifest eval/manifest.csv --scores eval/clip_scores.csv
```

The manifest needs `split` (`val` or `test`), `label` (0 real, 1 AI) and `local_path`. Thresholds target 3% false positives for `likely_ai` and 10% for `uncertain` on real validation videos; change them with `--ai-fpr` and `--uncertain-fpr`. The script also fits Platt scaling on the validation scores and reports Brier score and calibration error on the test split. For v3, calibration error drops from 0.105 to 0.036.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `ARTIFACTS_DIR` | `model/api_artifacts` | Model files |
| `CALIBRATION_PATH` | `backend/calibration.json` | Clip count and thresholds |
| `DEVICE` | `cpu` | `cpu` or `cuda` |
| `UNCERTAIN_THRESHOLD` | `0.5` | Only used without a calibration file |
| `ENABLE_URL_DOWNLOADS` | `false` | Enables `/predict`, for local testing |
| `MAX_VIDEO_SECONDS` | `600` | Length limit for link downloads |
| `MAX_DOWNLOAD_MB` / `MAX_UPLOAD_MB` | `100` | Size limits |
| `CACHE_SIZE` / `CACHE_TTL_SECONDS` | `1000` / `86400` | In-memory result cache |
| `ALLOWED_ORIGINS` | empty | Allowed extension origins; empty allows any Chrome extension |
| `LOG_LEVEL` | `INFO` | Logging level |

## Tests

```bash
pytest tests
```

API tests use a fake model and need no network. The clip tests also need FFmpeg and the model files, and are skipped without them.

## Notes

- If link downloads start failing with `502`, update yt-dlp: `pip install -U yt-dlp`.
- The cache is in memory and resets on restart. For several workers, swap `ResultCache` for a Redis-backed class with the same `get`/`put` methods.
