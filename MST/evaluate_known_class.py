#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

from gridfix import (
    GridFixConfig,
    GridFixPredictor,
    load_gridfix_model,
    resolve_device,
)
from gridfix.checkpoint import load_tstar
from gridfix.preprocessing import discover_images
from gridfix.io_utils import save_predictions_csv


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a folder containing ONLY known Real images "
            "or ONLY known AI-generated images using a fixed T*."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
    )

    parser.add_argument(
        "--true-class",
        required=True,
        choices=["real", "ai"],
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
    )

    threshold_group = parser.add_mutually_exclusive_group(
        required=True
    )

    threshold_group.add_argument(
        "--threshold",
        type=float,
    )

    threshold_group.add_argument(
        "--threshold-json",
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
        "--recursive",
        action="store_true",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Default 100 images, matching the requested individual test.",
    )

    parser.add_argument(
        "--output-dir",
        default="outputs",
    )

    args = parser.parse_args()

    paths = discover_images(
        args.input,
        recursive=args.recursive,
    )

    if args.limit is not None:
        paths = paths[:args.limit]

    if not paths:
        raise RuntimeError(
            "No images selected."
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

    tstar = load_tstar(
        threshold=args.threshold,
        threshold_json=args.threshold_json,
    )

    predictor = GridFixPredictor(
        model=model,
        device=device,
        threshold=tstar,
        config=config,
    )

    predictions = predictor.predict_paths(
        paths,
        batch_size=args.batch_size,
    )

    if args.true_class == "real":
        correct = sum(
            p.prediction == "Real"
            for p in predictions
        )
        metric_name = "specificity / Real-only accuracy"
        error_name = "false-positive rate"
    else:
        correct = sum(
            p.prediction == "AI-generated"
            for p in predictions
        )
        metric_name = "sensitivity / AI-only accuracy"
        error_name = "false-negative rate"

    n = len(predictions)
    accuracy = correct / n
    error_rate = 1.0 - accuracy

    print()
    print("=" * 72)
    print(
        f"{args.true_class.upper()}-ONLY HELD-OUT / OWN-IMAGE TEST"
    )
    print("=" * 72)
    print(f"Images tested : {n}")
    print(f"T*            : {tstar:.6f}")
    print(f"{metric_name}: {accuracy:.4f}")
    print(f"{error_name}: {error_rate:.4f}")
    print(f"Correct       : {correct}")
    print(f"Incorrect     : {n - correct}")
    print("=" * 72)

    output_dir = Path(
        args.output_dir
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = save_predictions_csv(
        predictions,
        output_dir
        / f"{args.true_class}_only_predictions.csv",
    )

    summary = {
        "true_class": args.true_class,
        "n": n,
        "threshold": tstar,
        "correct": correct,
        "incorrect": n - correct,
        "accuracy": accuracy,
        "error_rate": error_rate,
        "metric_interpretation": metric_name,
    }

    summary_path = (
        output_dir
        / f"{args.true_class}_only_summary.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            summary,
            handle,
            indent=2,
        )

    print(f"[SAVED] {csv_path}")
    print(f"[SAVED] {summary_path}")


if __name__ == "__main__":
    main()
