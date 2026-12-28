#!/usr/bin/env python3

import argparse
from pathlib import Path

from gridfix import (
    GridFixConfig,
    GridFixPredictor,
    load_gridfix_model,
    resolve_device,
)
from gridfix.checkpoint import load_tstar
from gridfix.preprocessing import discover_images
from gridfix.io_utils import (
    save_predictions_csv,
    save_predictions_json,
)


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Run MST GridFix v2 inference on your own image "
            "or a folder of images."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Image file or directory containing your own images.",
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to mst_gridfix_final_frozen_encoder.pth",
    )

    threshold_group = parser.add_mutually_exclusive_group()

    threshold_group.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Fixed calibrated T*.",
    )

    threshold_group.add_argument(
        "--threshold-json",
        default=None,
        help=(
            "Path to gridfix_tstar_calibration.json. "
            "The JSON should contain key 'tstar'."
        ),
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
        help=(
            "Inference batch size. Start with 1 on CPU or lower-VRAM GPUs."
        ),
    )

    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search subdirectories recursively.",
    )

    parser.add_argument(
        "--output-dir",
        default="outputs",
    )

    return parser


def main():
    args = build_parser().parse_args()

    input_paths = discover_images(
        args.input,
        recursive=args.recursive,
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

    if tstar is None:
        print(
            "[WARN] No T* supplied. SRS scores will be produced, "
            "but no Real/AI class label will be assigned."
        )
    else:
        print(f"[INFO] T* = {tstar:.6f}")
        print(
            "[INFO] Rule: AI-generated if SRS <= T*; "
            "Real if SRS > T*"
        )

    predictor = GridFixPredictor(
        model=model,
        device=device,
        threshold=tstar,
        config=config,
    )

    print(
        f"[INFO] Found {len(input_paths)} image(s)."
    )

    predictions = predictor.predict_paths(
        input_paths,
        batch_size=args.batch_size,
    )

    print()
    print("=" * 88)
    print("MST GRIDFIX v2 — LOCAL INFERENCE")
    print("=" * 88)

    for result in predictions:
        name = Path(result.image).name

        if result.prediction is None:
            print(
                f"{name} | SRS={result.srs_score:.6f} | "
                "prediction=N/A (no T*)"
            )
        else:
            side = (
                "AI-side"
                if result.distance_from_threshold <= 0
                else "Real-side"
            )
            print(
                f"{name} | SRS={result.srs_score:.6f} | "
                f"T*={result.threshold:.6f} | "
                f"{result.prediction} | "
                f"margin={result.distance_from_threshold:+.6f} ({side})"
            )

    output_dir = Path(
        args.output_dir
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = save_predictions_csv(
        predictions,
        output_dir / "gridfix_predictions.csv",
    )

    json_path = save_predictions_json(
        predictions,
        output_dir / "gridfix_predictions.json",
    )

    print("=" * 88)
    print(f"[SAVED] {csv_path}")
    print(f"[SAVED] {json_path}")


if __name__ == "__main__":
    main()
