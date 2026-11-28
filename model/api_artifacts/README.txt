System dependencies: ffmpeg and ffprobe.
Usage: from inference import VideoPredictor
predictor = VideoPredictor('/path/to/artifacts')
print(predictor.predict('/path/to/video.mp4'))
Uses six frames from one center segment, with temporal mean/std pooling.
The selected classifier and any accepted final-block fine-tuning are included.
ai_score is a model score, not a calibrated probability.
Validation was used for model and threshold selection; evaluate an independent test set.
