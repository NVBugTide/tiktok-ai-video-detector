System dependencies: ffmpeg with libx264, and ffprobe.
Usage: from inference import VideoPredictor
predictor = VideoPredictor('/path/to/artifacts')
print(predictor.predict('/path/to/video.mp4'))
Inference normalizes the center clip using the same H.264 pipeline used during training.
Do not bypass normalization or reuse an older inference.py.
ai_score is a model score, not a calibrated probability.
Re-encoding reduces some transport differences but does not eliminate dataset-source bias.
The held-out test still comes from the same source datasets; external testing is needed.
Training FFmpeg: ffmpeg version 6.1.1-3ubuntu5 Copyright (c) 2000-2023 the FFmpeg developers
