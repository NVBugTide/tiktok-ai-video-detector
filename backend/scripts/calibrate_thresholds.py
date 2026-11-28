"""Choose the clip count, aggregation and thresholds the API uses, from held-out videos.

Every video in the manifest is scored at all clip positions that 1, 3 or 5
clips would use. Each combination of clip count and aggregation is then
evaluated, and the best one is written to backend/calibration.json.
Thresholds are picked on the validation split only; the test split is
reported but never used to choose anything.

Run from the repository root, with FFmpeg 6.1.1 on PATH:
    python -m backend.scripts.calibrate_thresholds --manifest eval/manifest.csv --scores eval/clip_scores.csv

The manifest is a CSV with the columns split ("val" or "test"), label
(0 = real, 1 = AI) and local_path. Clip scores are saved as they come in, so
an interrupted run continues where it stopped.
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
from backend.app.detector import AGGREGATIONS, VideoScorer, ensure_ffmpeg_available
from backend.app.segments import segment_starts

CLIP_COUNTS = (1, 3, 5)
SAVE_EVERY = 50

# Each worker process loads its own copy of the model once.
_scorer: VideoScorer | None = None


def start_worker(artifacts_dir: str) -> None:
    global _scorer
    torch.set_num_threads(1)
    _scorer = VideoScorer(Path(artifacts_dir), device="cpu")


def score_video(video_path: str) -> list[dict]:
    """Score one video at every clip position used by any clip count.

    The positions overlap between counts (the centre clip appears in 1 and 5,
    for example), so each distinct position is normalized and scored once.
    """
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
    """Area under the ROC curve via the rank-sum formula, so scikit-learn is not needed."""
    ranks = pd.Series(scores).rank().to_numpy()
    positives = labels == 1
    positive_count, negative_count = positives.sum(), (~positives).sum()
    return float((ranks[positives].sum() - positive_count * (positive_count + 1) / 2) / (positive_count * negative_count))


def threshold_at_fpr(real_scores: np.ndarray, target_fpr: float) -> float:
    """The lowest threshold that flags at most `target_fpr` of real videos as AI."""
    allowed_false_positives = math.floor(target_fpr * len(real_scores))
    highest_first = np.sort(real_scores)[::-1]
    if allowed_false_positives >= len(highest_first):
        return float(highest_first[-1])
    return float(np.nextafter(highest_first[allowed_false_positives], np.inf))


def rates_at(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    flagged = scores >= threshold
    return {"fpr": float(flagged[labels == 0].mean()), "recall": float(flagged[labels == 1].mean())}


def video_scores(clip_scores: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """One row per video, clip count and aggregation."""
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

    # Best = most AI videos caught at the target false-positive rate on validation.
    # Ties go to the higher AUROC, then to fewer clips because those are faster.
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
    model_version = Path(json.loads((args.artifacts / "config.json").read_text())["output_dir"]).name
    calibration = {
        "model_version": model_version,
        "clips": int(best.clips),
        "aggregation": best.aggregation,
        "thresholds": {"likely_ai": float(best.likely_ai_threshold), "uncertain": float(best.uncertain_threshold)},
        "targets": {"likely_ai_val_fpr": args.ai_fpr, "uncertain_val_fpr": args.uncertain_fpr},
        "metrics": {
            "val": {"auroc": best.val_auroc, "fpr": best.val_fpr, "recall": best.val_recall},
            "test": {
                "auroc": best.test_auroc,
                "likely_ai": {"fpr": best.test_fpr, "recall": best.test_recall},
                "uncertain_or_ai": {"fpr": best.test_fpr_uncertain, "recall": best.test_recall_uncertain},
            },
        },
        "videos": {split: int(count) for split, count in manifest.split.value_counts().items()},
        "created": date.today().isoformat(),
        "notes": "Thresholds chosen on the validation split. Val and test come from the training datasets, not TikTok.",
    }
    args.output.write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {args.output}: {best.clips} clips, {best.aggregation}, likely_ai >= {best.likely_ai_threshold:.4f}")


if __name__ == "__main__":
    main()
