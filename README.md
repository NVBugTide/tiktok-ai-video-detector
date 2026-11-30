# TikTok AI Video Detector Extension

A Chrome extension that checks the TikTok video you're watching and tells you whether it looks AI-generated.

**Author:** Ngoc Vu

## The Problem

AI video generators have become good enough that many people can't tell a generated clip from a real one anymore. This extension is created to help people in AI/real videos classification.

## Video Walkthrough:

[https://youtu.be/6kXv3P0DGyQ](https://youtu.be/TUK7FY7KdrQ) (sound added)

## How It Works

![System diagram](System%20Diagram.png)

The project has three parts.

**1. Training**
- Trained offline in Kaggle notebooks
- Transfer learning: a frozen ImageNet-pretrained EfficientNet-B0 extracts features, and an MLP head is trained on them
- Metric: AUROC
- Metric score for testing: 0.954
- Datasets (2,983 videos of each class, split 70/15/15 into train, validation and test):
  - AI videos: Datapoint AI, which covers newer generator models
  - Real videos: AIGVD-Bench

**2. Backend: FastAPI**
- Scores three short clips taken from the start, middle, and end of a video and averages them, as some TikTok videos are not fully AI-generated. Add 2 thresholds to turn the score into a verdict, and use Platt scaling to convert it into a probability (`backend/calibration.json`).

**3. Extension:** the extension runs in the local browser. When you press Scan, it finds the video you're watching.
- Frontend: Chrome extension popup (React + Vite + Tailwind CSS, Manifest V3)

## Demo

<p align="center">
  <img src="docs/demo/likely-ai.png" alt="Likely AI-Generated" width="32%">
  <img src="docs/demo/uncertain.png" alt="Can't Tell for Sure" width="32%">
  <img src="docs/demo/likely-real.png" alt="No Clear Signs of AI" width="32%">
</p>

## Tech Stack

| Part | What we used |
|---|---|
| Language | Python 3.11+ for the model and backend, TypeScript for the extension |
| Model | PyTorch, torchvision (EfficientNet-B0), NumPy, OpenCV, pandas |
| Backend | FastAPI, Uvicorn, Pydantic, python-multipart |
| Extension | Chrome Manifest V3, React, Vite, Tailwind CSS, Radix UI, lucide-react |
| External tools | FFmpeg 6.1.1 with libx264, Kaggle notebooks for training |
| Testing | pytest, httpx |
| Data storage | No database. Model weights and calibration live in files (`detector.pt`, `calibration.json`), results are cached in the backend's memory, and scan history is kept in `chrome.storage.local` |

## Setup

You'll need:

- **Python 3.11 or newer**
- **Node.js 18 or newer**
- **Google Chrome**
- **FFmpeg** with libx264 (it includes `ffprobe`), on your `PATH`. The model was trained with FFmpeg 6.1.1; other versions work but shift the scores slightly.

Install FFmpeg with one of these, then open a new terminal so `PATH` is refreshed:

```bash
winget install Gyan.FFmpeg      # Windows
brew install ffmpeg             # macOS
sudo apt install ffmpeg         # Ubuntu/Debian (Ubuntu 24.04 ships 6.1.1)
```

Check it with `ffmpeg -version`. The backend refuses to start and names the missing tool if `ffmpeg` or `ffprobe` is not found.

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
├── docs/demo/          Extension demo screenshots
├── extension/frontend/ Chrome extension (React + Vite)
├── model/
│   ├── api_artifacts/  Trained model and inference code used by the backend
│   └── train/kaggle/   Training notebooks
└── tests/              Backend tests
```

## Roadmap

- [x] Plan the project and sketch the first system diagram.
- [x] Choose the datasets: Datapoint AI for AI-generated videos and AIGVD-Bench for real videos.
- [x] Train an initial EfficientNet-B0 classifier as a baseline.
- [x] Freeze EfficientNet-B0 and train an MLP head on its features.
- [x] Check for shortcuts in the data. Resolution alone could distinguish real videos from AI videos, so normalize the videos with consistent resolution and H.264 encoding.
- [x] Try fine-tuning the backbone. It didn’t outperform the frozen model, so keep the frozen version.
- [x] Export the model for inference.
- [x] Build a FastAPI backend with endpoints for video uploads and clips, plus an in-memory cache.
- [x] Score three clips from each video after the middle-clip approach missed an AI video on TikTok.
- [x] Run validation scoring in parallel on Kaggle and use the results to set detection thresholds.
- [x] Apply Platt scaling to turn model scores into calibrated probabilities.
- [x] Write tests for the backend.
- [x] Build the extension popup with React and Tailwind.
- [x] Capture videos from the user’s TikTok tab, recording clips when TikTok streams the video.
- [x] Remove server-side TikTok downloads to respect TikTok’s terms.
- [ ] Collect real TikTok videos for an evaluation set.
- [ ] Retrain with TikTok-style re-encoding and a stronger backbone to improve detection of AI videos the model still misses.
- [ ] Automatically scan videos as the user scrolls and display a result badge on each one.
- [ ] Add support for Facebook and other platforms.
- [ ] Package the backend with Docker and use Redis to share cached results across server instances.
- [ ] Deploy the backend and publish the extension to the Chrome Web Store.
- [ ] Add explanations for why a video is flagged as AI-generated.
