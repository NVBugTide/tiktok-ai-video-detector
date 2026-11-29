# TikTok AI Video Detector Extension

A Chrome extension that checks the TikTok video you're watching and tells you whether it looks AI-generated.

**Author:** Ngoc Vu

## The Problem

AI video generators have become good enough that many people can't tell a generated clip from a real one anymore. This extension is created to help people in AI/real videos classification.

## How It Works

![System diagram](docs/system-diagram.svg)

The project has three parts.

**The model** is trained offline in Kaggle notebooks. Each video is cut into a 2-second clip, cropped to a square, scaled to 256 pixels and re-encoded with the same H.264 settings, so the model can't cheat by looking at things like resolution or file format. An EfficientNet-B0 pretrained on ImageNet turns 6 frames of the clip into features, and a small MLP head trained on those features decides how AI-like the clip looks. The EfficientNet backbone stays frozen: we also tried fine-tuning it, but it didn't do better.

**The backend** is a FastAPI service that loads the trained model. It scores three clips taken from the start, middle and end of a video and averages them, because a TikTok video can look real in one part and clearly generated in another. Two thresholds turn that score into a verdict, and Platt scaling turns it into a probability. Both were chosen on the validation split by a calibration script, and they're stored in `backend/calibration.json`.

**The extension** runs in your browser. When you press Scan, it finds the video you're watching. If the page links to a normal video file, the extension sends the whole file to the backend. Usually TikTok streams the video in small pieces instead, so the extension quickly records three short clips from the video and sends those. The backend never downloads anything from TikTok on its own.

On the held-out test split, the model reaches an AUROC of 0.959. At the "likely AI" threshold it catches 78% of AI videos while flagging 3.4% of real ones. These numbers come from the same datasets the model was trained on, though. Real TikTok videos are harder, and the model still misses some of them (see the roadmap).

## Datasets

| Videos | Dataset |
|---|---|
| AI-generated | [Datapoint AI: text-to-video human preferences 326k](https://huggingface.co/datasets/datapointai/text-to-video-human-preferences-326k) |
| Real | [AIGVD-Bench](https://huggingface.co/datasets/AIGVDBench/AIGVDBench) |

The original plan was to use GenVideo-100K. We switched to these two datasets instead.

## Tech Stack

| Part | What we used |
|---|---|
| Language | Python 3.11+ for the model and backend, TypeScript for the extension |
| Model | PyTorch, torchvision (EfficientNet-B0), NumPy, OpenCV, pandas |
| Backend | FastAPI, Uvicorn, Pydantic, python-multipart |
| Extension | Chrome Manifest V3, React, Vite, Tailwind CSS, Radix UI, lucide-react |
| External tools | FFmpeg 6.1.1 with libx264, Kaggle notebooks for training, yt-dlp (optional, local testing only) |
| Testing | pytest, httpx |
| Data storage | No database. Model weights and calibration live in files (`detector.pt`, `calibration.json`), results are cached in the backend's memory, and scan history is kept in `chrome.storage.local` |

## Setup

You'll need:

- **Python 3.11 or newer**
- **Node.js 18 or newer**
- **Google Chrome**
- **FFmpeg 6.1.1** with libx264, installed and on your `PATH`. This is the version the model was trained with; other versions work but shift the scores slightly. Check it with `ffmpeg -version`.

### 1. Clone the repository

```bash
git clone https://github.com/NVBugTide/tiktok-ai-video-detector.git
cd tiktok-ai-video-detector
```

### 2. Set up and start the backend

On Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r backend/requirements-dev.txt
uvicorn backend.app.main:app --port 8000
```

On macOS or Linux, activate the environment with `source .venv/bin/activate` instead. The trained model is already in `model/api_artifacts`, so there's nothing to download or train.

Leave this terminal running. Open http://localhost:8000/docs to see the API.

### 3. Build and load the extension

In a second terminal:

```bash
cd extension/frontend
npm install
npm run build
```

Then go to `chrome://extensions`, turn on **Developer mode**, click **Load unpacked** and choose the `extension/frontend/dist` folder.

### 4. Try it

Open any TikTok video in Chrome, click the extension icon and press **Scan Current Video**. Keep the popup open for about ten seconds. You'll see one of three results: **Likely AI-Generated**, **Can't Tell for Sure** or **No Clear Signs of AI**, along with a score for each part of the video.

### 5. Run the tests (optional)

```bash
pytest tests
```

## Example

You can also call the backend directly with any short video file:

```bash
curl -F "video=@my_video.mp4" http://localhost:8000/predict/upload
```

Here's the response for an AI-generated video from the test split:

```json
{
  "video_id": null,
  "ai_score": 0.997051,
  "probability": 0.9836,
  "verdict": "likely_ai",
  "clip_scores": [1.0, 1.0, 0.991153],
  "thresholds": {"likely_ai": 0.6431, "uncertain": 0.224},
  "model_version": "video_detector_v3",
  "cached": false,
  "processing_seconds": 1.587
}
```

`verdict` is what the extension shows. `probability` is the calibrated chance that the video is AI-generated, and `clip_scores` are the scores for the start, middle and end of the video. More details on the API are in [backend/README.md](backend/README.md), and the extension is described in [extension/frontend/README.md](extension/frontend/README.md).

## Repository Structure

```
tiktok-ai-video-detector/
├── backend/            FastAPI service, calibration script and calibration.json
├── docs/               System diagram
├── extension/frontend/ Chrome extension (React + Vite)
├── model/
│   ├── api_artifacts/  Trained model and inference code used by the backend
│   └── train/kaggle/   Training notebooks
└── tests/              Backend tests
```

## Roadmap

- [x] Plan the project and draw the first system diagram
- [x] Pick datasets: Datapoint AI for AI videos and AIGVD-Bench for real ones
- [x] Train a baseline EfficientNet-B0 classifier
- [x] Train an MLP head on frozen EfficientNet-B0 features
- [x] Audit the data for shortcuts and fix them with H.264 normalization. Resolution alone told real and AI videos apart.
- [x] Try fine-tuning the backbone. It didn't beat the frozen version, so we kept that one.
- [x] Export the model for inference
- [x] Build the FastAPI backend with upload and clip endpoints and an in-memory cache
- [x] Score three clips per video instead of only the middle one, after the middle-only version missed an AI video on TikTok
- [x] Calibrate thresholds on the validation split, running the scoring in parallel on Kaggle
- [x] Return a calibrated probability with Platt scaling
- [x] Write backend tests
- [x] Build the extension popup with React and Tailwind
- [x] Read the video from the user's TikTok tab and record clips when TikTok streams it
- [x] Stop the server from downloading TikTok videos itself, to respect TikTok's terms
- [ ] Build an evaluation set of real TikTok videos
- [ ] Retrain with TikTok-style re-encoding and a stronger backbone, since the model still misses some TikTok AI videos
- [ ] Scan automatically while scrolling and show a badge on each video
- [ ] Support Facebook and other platforms
- [ ] Package the backend with Docker and add Redis for shared caching
- [ ] Deploy the backend and publish the extension to the Chrome Web Store
- [ ] Explain why a video looks AI-generated
