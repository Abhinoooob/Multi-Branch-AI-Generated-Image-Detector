import csv
import json
from pathlib import Path
from typing import Iterable, List

from .predictor import Prediction


def save_predictions_csv(
    predictions: List[Prediction],
    output_path: str | Path,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "image",
        "srs_score",
        "stage1_delta",
        "stage2_delta",
        "stage3_delta",
        "threshold",
        "prediction",
        "decision_rule",
        "distance_from_threshold",
    ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )
        writer.writeheader()

        for prediction in predictions:
            writer.writerow(
                prediction.to_dict()
            )

    return path


def save_predictions_json(
    predictions: List[Prediction],
    output_path: str | Path,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            [
                p.to_dict()
                for p in predictions
            ],
            handle,
            indent=2,
        )

    return path
