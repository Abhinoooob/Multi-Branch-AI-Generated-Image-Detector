#!/usr/bin/env python3

"""
Optional local T* calibration utility.

IMPORTANT:
- Use a calibration set that is DISJOINT from your later test images.
- Both Real and AI images are required to determine a decision threshold.
- Once T* is saved, do not recalibrate it on the images you want to test.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from gridfix import (
    GridFixConfig,
    GridFixPredictor,
    load_gridfix_model,
    resolve_device,
)
from gridfix.preprocessing import discover_images


def classify(
    scores,
    threshold,
):
    return (
        scores <= threshold
    ).astype(np.int64)


def metrics(
    real_scores,
    ai_scores,
    threshold,
):
    labels = np.concatenate([
        np.zeros(
            len(real_scores),
            dtype=np.int64,
        ),
        np.ones(
            len(ai_scores),
            dtype=np.int64,
        ),
    ])

    scores = np.concatenate([
        real_scores,
        ai_scores,
    ])

    preds = classify(
        scores,
        threshold,
    )

    tp = int(
        ((preds == 1) & (labels == 1)).sum()
    )
    tn = int(
        ((preds == 0) & (labels == 0)).sum()
    )
    fp = int(
        ((preds == 1) & (labels == 0)).sum()
    )
    fn = int(
        ((preds == 0) & (labels == 1)).sum()
    )

    sensitivity = (
        tp / max(1, tp + fn)
    )
    specificity = (
        tn / max(1, tn + fp)
    )
    balanced_accuracy = (
        sensitivity + specificity
    ) / 2.0

    return {
        "threshold": float(threshold),
        "balanced_accuracy": float(
            balanced_accuracy
        ),
        "sensitivity": float(
            sensitivity
        ),
        "specificity": float(
            specificity
        ),
        "youden_j": float(
            sensitivity
            + specificity
            - 1.0
        ),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def threshold_candidates(
    real_scores,
    ai_scores,
):
    values = np.unique(
        np.concatenate([
            real_scores,
            ai_scores,
        ]).astype(np.float64)
    )

    if len(values) == 1:
        eps = max(
            1e-12,
            abs(values[0]) * 1e-9,
        )
        return np.array([
            values[0] - eps,
            values[0],
            values[0] + eps,
        ])

    mids = (
        values[:-1]
        + values[1:]
    ) / 2.0

    span = max(
        1e-12,
        float(values[-1] - values[0]),
    )
    eps = span * 1e-9

    return np.concatenate([
        [values[0] - eps],
        mids,
        [values[-1] + eps],
    ])


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--real-dir",
        required=True,
        help="Calibration folder containing known Real images.",
    )

    parser.add_argument(
        "--ai-dir",
        required=True,
        help="Calibration folder containing known AI images.",
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--limit-per-class",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--recursive",
        action="store_true",
    )

    parser.add_argument(
        "--output",
        default=(
            "thresholds/"
            "gridfix_tstar_calibration.json"
        ),
    )

    args = parser.parse_args()

    real_paths = discover_images(
        args.real_dir,
        recursive=args.recursive,
    )
    ai_paths = discover_images(
        args.ai_dir,
        recursive=args.recursive,
    )

    if args.limit_per_class is not None:
        real_paths = real_paths[
            :args.limit_per_class
        ]
        ai_paths = ai_paths[
            :args.limit_per_class
        ]

    if not real_paths or not ai_paths:
        raise RuntimeError(
            "Calibration requires both Real and AI images."
        )

    device = resolve_device(
        args.device
    )
    config = GridFixConfig()

    model = load_gridfix_model(
        args.checkpoint,
        device,
        config,
    )

    # Threshold intentionally disabled during scoring.
    predictor = GridFixPredictor(
        model=model,
        device=device,
        threshold=None,
        config=config,
    )

    print(
        f"[CAL] scoring {len(real_paths)} Real images..."
    )
    real_predictions = (
        predictor.predict_paths(
            real_paths,
            batch_size=args.batch_size,
        )
    )

    print(
        f"[CAL] scoring {len(ai_paths)} AI images..."
    )
    ai_predictions = (
        predictor.predict_paths(
            ai_paths,
            batch_size=args.batch_size,
        )
    )

    real_scores = np.array([
        p.srs_score
        for p in real_predictions
    ])

    ai_scores = np.array([
        p.srs_score
        for p in ai_predictions
    ])

    candidates = threshold_candidates(
        real_scores,
        ai_scores,
    )

    all_results = [
        metrics(
            real_scores,
            ai_scores,
            threshold,
        )
        for threshold in candidates
    ]

    best = max(
        all_results,
        key=lambda item: (
            item["balanced_accuracy"],
            item["youden_j"],
        ),
    )

    payload = {
        "architecture_version": (
            config.architecture_version
        ),
        "score_direction": "lower_is_ai",
        "decision_rule": (
            "AI-generated if SRS <= T*; "
            "Real if SRS > T*"
        ),
        "selection_objective": (
            "maximum balanced accuracy / Youden J"
        ),
        "calibration_real_count": (
            len(real_scores)
        ),
        "calibration_ai_count": (
            len(ai_scores)
        ),
        "real_srs_mean": float(
            real_scores.mean()
        ),
        "ai_srs_mean": float(
            ai_scores.mean()
        ),
        "tstar": best["threshold"],
        "calibration_metrics": best,
        "warning": (
            "Do not report calibration metrics as final test performance. "
            "Use this frozen T* on separate held-out or personal images."
        ),
    }

    output = Path(
        args.output
    )
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            payload,
            handle,
            indent=2,
        )

    print()
    print("=" * 72)
    print("GRIDFIX T* CALIBRATION")
    print("=" * 72)
    print(f"Real count       : {len(real_scores)}")
    print(f"AI count         : {len(ai_scores)}")
    print(f"Real mean SRS    : {real_scores.mean():.6f}")
    print(f"AI mean SRS      : {ai_scores.mean():.6f}")
    print(f"T*                : {best['threshold']:.6f}")
    print(f"Balanced accuracy: {best['balanced_accuracy']:.4f}")
    print(f"Sensitivity      : {best['sensitivity']:.4f}")
    print(f"Specificity      : {best['specificity']:.4f}")
    print(f"Youden J         : {best['youden_j']:.4f}")
    print(f"[SAVED] {output}")
    print("=" * 72)


if __name__ == "__main__":
    main()
