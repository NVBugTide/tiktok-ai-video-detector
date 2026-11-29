"""Pick how many clips the API scores, how it combines them, and where its thresholds sit.

How it works: every video in the manifest is scored at the clip positions that
1, 3 and 5 clips would use, and those per-clip scores are saved to a CSV as
they come in, so a stopped run picks up where it left off. Each mix of clip
count and aggregation (mean, median, max) then gets two thresholds from the
real validation videos: by default "likely AI" flags 3% of them and "uncertain" 10%.
The mix that catches the most AI videos on validation wins and is written to
backend/calibration.json. The test split is only reported, never used to choose.

The winning mix also gets Platt scaling: a logistic curve fitted on the validation
scores that turns a raw score into a calibrated probability. Brier score and expected
calibration error on the test split show how much closer to real odds it gets.

Run from the repository root with FFmpeg 6.1.1 on PATH:
    python -m backend.scripts.calibrate_thresholds --manifest eval/manifest.csv --scores eval/clip_scores.csv

The manifest needs the columns split (val or test), label (0 real, 1 AI) and local_path.
"""
import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from backend.app.config import Settings
from backend.app.detector import AGGREGATIONS, PlattScaling, VideoScorer, ensure_ffmpeg_available, score_logit
from backend.app.segments import segment_starts

CLIP_COUNTS = (1, 3, 5)
SAVE_EVERY = 50
CALIBRATION_BINS = 10

_scorer: VideoScorer | None = None


def start_worker(artifacts_dir: str) -> None:
    global _scorer
    torch.set_num_threads(1)
    _scorer = VideoScorer(Path(artifacts_dir), device="cpu")


def score_video(video_path: str) -> list[dict]:
    path = Path(video_path)
    duration = _scorer.probe_duration(path)
    clip_seconds = _scorer.cfg["clip_seconds"]
    starts_by_count = {count: segment_starts(duration, clip_seconds, count) for count in CLIP_COUNTS}

    unique_starts = sorted({round(start, 3) for starts in starts_by_count.values() for start in starts})
    score_by_start = dict(zip(unique_starts, _scorer.score_clips(path, unique_starts, duration)))

    rows = []
    for count, starts in starts_by_count.items():
        for start in starts:
            rows.append({"local_path": video_path, "clips": count, "start": start, "score": score_by_start[round(start, 3)]})
    return rows


def collect_clip_scores(manifest: pd.DataFrame, scores_path: Path, artifacts_dir: Path, workers: int) -> pd.DataFrame:
    done = pd.read_csv(scores_path) if scores_path.exists() else pd.DataFrame()
    finished = set(done.local_path) if not done.empty else set()
    pending = [path for path in manifest.local_path if path not in finished]
    print(f"{len(finished)} videos already scored, {len(pending)} to go, {workers} workers")

    new_rows, failures = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=start_worker, initargs=(str(artifacts_dir),)) as pool:
        futures = {pool.submit(score_video, path): path for path in pending}
        for count, future in enumerate(as_completed(futures), 1):
            try:
                new_rows.extend(future.result())
            except Exception as error:
                failures.append((futures[future], str(error)[:200]))

            if count % SAVE_EVERY == 0 or count == len(futures):
                done = pd.concat([done, pd.DataFrame(new_rows)], ignore_index=True)
                done.to_csv(scores_path, index=False)
                new_rows = []
                print(f"  {count}/{len(futures)} scored, {len(failures)} failed", flush=True)

    if failures:
        print(f"{len(failures)} videos could not be scored, for example: {failures[:3]}")
    return done


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    ranks = pd.Series(scores).rank().to_numpy()
    positives = labels == 1
    positive_count, negative_count = positives.sum(), (~positives).sum()
    return float((ranks[positives].sum() - positive_count * (positive_count + 1) / 2) / (positive_count * negative_count))


def threshold_at_fpr(real_scores: np.ndarray, target_fpr: float) -> float:
    allowed_false_positives = math.floor(target_fpr * len(real_scores))
    highest_first = np.sort(real_scores)[::-1]
    if allowed_false_positives >= len(highest_first):
        return float(highest_first[-1])
    return float(np.nextafter(highest_first[allowed_false_positives], np.inf))


def rates_at(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    flagged = scores >= threshold
    return {"fpr": float(flagged[labels == 0].mean()), "recall": float(flagged[labels == 1].mean())}


def fit_platt(scores: np.ndarray, labels: np.ndarray) -> PlattScaling:
    logits = np.array([score_logit(score) for score in scores])
    positives, negatives = (labels == 1).sum(), (labels == 0).sum()
    targets = np.where(labels == 1, (positives + 1) / (positives + 2), 1 / (negatives + 2))

    def loss(parameters: np.ndarray) -> float:
        z = parameters[0] * logits + parameters[1]
        return float(np.sum(np.logaddexp(0, z) - targets * z))

    parameters = np.zeros(2)
    for _ in range(100):
        predicted = 1 / (1 + np.exp(-(parameters[0] * logits + parameters[1])))
        weights = predicted * (1 - predicted)
        gradient = np.array([np.sum((predicted - targets) * logits), np.sum(predicted - targets)])
        hessian = np.array([
            [np.sum(weights * logits * logits), np.sum(weights * logits)],
            [np.sum(weights * logits), np.sum(weights)],
        ]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(hessian, gradient)
        step_size = 1.0
        while loss(parameters - step_size * step) > loss(parameters) and step_size > 1e-6:
            step_size /= 2
        parameters = parameters - step_size * step
        if np.abs(step_size * step).max() < 1e-10:
            break
    return PlattScaling(slope=float(parameters[0]), intercept=float(parameters[1]))


def brier_score(probabilities: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean((probabilities - labels) ** 2))


def expected_calibration_error(probabilities: np.ndarray, labels: np.ndarray) -> float:
    bins = np.minimum((probabilities * CALIBRATION_BINS).astype(int), CALIBRATION_BINS - 1)
    error = 0.0
    for index in range(CALIBRATION_BINS):
        in_bin = bins == index
        if in_bin.any():
            error += in_bin.mean() * abs(probabilities[in_bin].mean() - labels[in_bin].mean())
    return float(error)


def calibration_quality(probabilities: np.ndarray, labels: np.ndarray) -> dict:
    return {"brier": brier_score(probabilities, labels), "ece": expected_calibration_error(probabilities, labels)}


def video_scores(clip_scores: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (path, clips), group in clip_scores.groupby(["local_path", "clips"]):
        for name, aggregate in AGGREGATIONS.items():
            rows.append({"local_path": path, "clips": clips, "aggregation": name, "score": aggregate(group.score.to_numpy())})
    return pd.DataFrame(rows).merge(manifest[["local_path", "split", "label"]], on="local_path")


def evaluate(scores: pd.DataFrame, ai_fpr: float, uncertain_fpr: float) -> pd.DataFrame:
    results = []
    for (clips, aggregation), group in scores.groupby(["clips", "aggregation"]):
        val, test = group[group.split == "val"], group[group.split == "test"]
        val_labels, val_scores = val.label.to_numpy(), val.score.to_numpy()
        test_labels, test_scores = test.label.to_numpy(), test.score.to_numpy()

        likely_ai = threshold_at_fpr(val_scores[val_labels == 0], ai_fpr)
        uncertain = min(threshold_at_fpr(val_scores[val_labels == 0], uncertain_fpr), float(np.nextafter(likely_ai, 0)))
        val_at_ai = rates_at(val_labels, val_scores, likely_ai)
        test_at_ai = rates_at(test_labels, test_scores, likely_ai)
        test_at_uncertain = rates_at(test_labels, test_scores, uncertain)

        results.append({
            "clips": clips,
            "aggregation": aggregation,
            "likely_ai_threshold": likely_ai,
            "uncertain_threshold": uncertain,
            "val_auroc": auroc(val_labels, val_scores),
            "val_fpr": val_at_ai["fpr"],
            "val_recall": val_at_ai["recall"],
            "test_auroc": auroc(test_labels, test_scores),
            "test_fpr": test_at_ai["fpr"],
            "test_recall": test_at_ai["recall"],
            "test_fpr_uncertain": test_at_uncertain["fpr"],
            "test_recall_uncertain": test_at_uncertain["recall"],
        })

    return pd.DataFrame(results).sort_values(
        ["val_recall", "val_auroc", "clips"], ascending=[False, False, True]
    ).reset_index(drop=True)


def main() -> None:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True, help="CSV where per-clip scores are cached")
    parser.add_argument("--output", type=Path, default=settings.calibration_path)
    parser.add_argument("--artifacts", type=Path, default=settings.artifacts_dir)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 3))
    parser.add_argument("--ai-fpr", type=float, default=0.03, help="Target share of real videos shown as likely AI")
    parser.add_argument("--uncertain-fpr", type=float, default=0.10, help="Target share of real videos shown as uncertain or worse")
    args = parser.parse_args()

    ensure_ffmpeg_available()
    manifest = pd.read_csv(args.manifest)
    if "downloaded" in manifest:
        manifest = manifest[manifest.downloaded]
    print("Videos:", manifest.groupby(["split", "label"]).size().to_dict())

    clip_scores = collect_clip_scores(manifest, args.scores, args.artifacts, args.workers)
    scores = video_scores(clip_scores, manifest)
    table = evaluate(scores, args.ai_fpr, args.uncertain_fpr)
    table.to_csv(args.scores.with_name("calibration_table.csv"), index=False)

    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(table.to_string(index=False))

    if "kaggle_score" in manifest:
        centred = scores[(scores.clips == 1) & (scores.aggregation == "mean")].merge(manifest[["local_path", "kaggle_score"]], on="local_path")
        difference = (centred.score - centred.kaggle_score).abs()
        print(f"Single centred clip vs Kaggle scores: mean difference {difference.mean():.4f}, max {difference.max():.4f}")

    best = table.iloc[0]
    chosen = scores[(scores.clips == best.clips) & (scores.aggregation == best.aggregation)]
    val, test = chosen[chosen.split == "val"], chosen[chosen.split == "test"]
    platt = fit_platt(val.score.to_numpy(), val.label.to_numpy())
    test_labels, test_scores = test.label.to_numpy(), test.score.to_numpy()
    test_probabilities = np.array([platt(score) for score in test_scores])
    raw_quality = calibration_quality(test_scores, test_labels)
    platt_quality = calibration_quality(test_probabilities, test_labels)
    print(f"Platt scaling: slope {platt.slope:.4f}, intercept {platt.intercept:.4f}")
    print(f"Test Brier {raw_quality['brier']:.4f} -> {platt_quality['brier']:.4f}, ECE {raw_quality['ece']:.4f} -> {platt_quality['ece']:.4f}")

    model_version = Path(json.loads((args.artifacts / "config.json").read_text())["output_dir"]).name
    calibration = {
        "model_version": model_version,
        "clips": int(best.clips),
        "aggregation": best.aggregation,
        "thresholds": {"likely_ai": float(best.likely_ai_threshold), "uncertain": float(best.uncertain_threshold)},
        "targets": {"likely_ai_val_fpr": args.ai_fpr, "uncertain_val_fpr": args.uncertain_fpr},
        "probability": {"method": "platt", "slope": platt.slope, "intercept": platt.intercept, "fitted_on": "val"},
        "metrics": {
            "val": {"auroc": best.val_auroc, "fpr": best.val_fpr, "recall": best.val_recall},
            "test": {
                "auroc": best.test_auroc,
                "likely_ai": {"fpr": best.test_fpr, "recall": best.test_recall},
                "uncertain_or_ai": {"fpr": best.test_fpr_uncertain, "recall": best.test_recall_uncertain},
                "calibration": {"raw_score": raw_quality, "probability": platt_quality},
            },
        },
        "videos": {split: int(count) for split, count in manifest.split.value_counts().items()},
        "created": date.today().isoformat(),
        "notes": (
            "Thresholds and Platt scaling fitted on the validation split, which is about half AI videos. "
            "Val and test come from the training datasets, not TikTok."
        ),
    }
    args.output.write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {args.output}: {best.clips} clips, {best.aggregation}, likely_ai >= {best.likely_ai_threshold:.4f}")


if __name__ == "__main__":
    main()
