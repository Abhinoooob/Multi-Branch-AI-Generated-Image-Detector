from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch
from PIL import Image

from .config import GridFixConfig
from .preprocessing import (
    SpectrumPreprocessor,
    load_image_as_spectrum,
)


@dataclass
class Prediction:
    image: str
    srs_score: float
    stage1_delta: float
    stage2_delta: float
    stage3_delta: float
    threshold: Optional[float]
    prediction: Optional[str]
    decision_rule: str
    distance_from_threshold: Optional[float]

    def to_dict(self) -> Dict:
        return asdict(self)


class GridFixPredictor:
    """
    Direct inference wrapper for the user's own images.

    Empirical direction from the project:
        AI-generated if SRS <= T*
        Real         if SRS >  T*
    """

    def __init__(
        self,
        model,
        device: torch.device,
        threshold: float | None = None,
        config: GridFixConfig | None = None,
    ):
        self.model = model
        self.device = device
        self.threshold = threshold
        self.config = (
            config
            or GridFixConfig()
        )
        self.preprocessor = (
            SpectrumPreprocessor(
                self.config
            )
        )

    def _predict_tensor_batch(
        self,
        spectra: torch.Tensor,
    ):
        spectra = spectra.to(
            self.device,
            non_blocking=True,
        )

        with torch.inference_mode():
            (
                srs_scores,
                scale_scores,
                _,
            ) = self.model.compute_scores(
                spectra
            )

        return (
            srs_scores.detach().cpu().numpy(),
            scale_scores.detach().cpu().numpy(),
        )

    def predict_paths(
        self,
        image_paths: List[Path],
        batch_size: int = 1,
    ) -> List[Prediction]:
        if batch_size < 1:
            raise ValueError(
                "batch_size must be >= 1"
            )

        results: List[Prediction] = []

        for start in range(
            0,
            len(image_paths),
            batch_size,
        ):
            batch_paths = image_paths[
                start:start + batch_size
            ]

            spectra = torch.stack([
                load_image_as_spectrum(
                    path,
                    self.preprocessor,
                )
                for path in batch_paths
            ])

            srs_scores, scale_scores = (
                self._predict_tensor_batch(
                    spectra
                )
            )

            for path, score, scales in zip(
                batch_paths,
                srs_scores,
                scale_scores,
            ):
                score = float(score)

                if self.threshold is None:
                    label = None
                    distance = None
                else:
                    label = (
                        "AI-generated"
                        if score <= self.threshold
                        else "Real"
                    )
                    # Positive => above T* (more Real-like);
                    # Negative => below T* (more AI-like).
                    distance = (
                        score
                        - self.threshold
                    )

                results.append(
                    Prediction(
                        image=str(path),
                        srs_score=score,
                        stage1_delta=float(scales[0]),
                        stage2_delta=float(scales[1]),
                        stage3_delta=float(scales[2]),
                        threshold=self.threshold,
                        prediction=label,
                        decision_rule=(
                            "AI-generated if SRS <= T*; "
                            "Real if SRS > T*"
                        ),
                        distance_from_threshold=distance,
                    )
                )

        return results
