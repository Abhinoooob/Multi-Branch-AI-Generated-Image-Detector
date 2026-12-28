from pathlib import Path
from typing import Iterable, List, Sequence

import torch
from PIL import Image
from torchvision import transforms

from .config import GridFixConfig


SUPPORTED_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}


class SpectrumPreprocessor:
    """
    Reproduces the notebook preprocessing:

    RGB image
      -> resize to 256x256
      -> grayscale
      -> ToTensor in [0,1]
      -> FFT2
      -> fftshift
      -> log(|FFT| + 1e-7)
      -> per-image standardization
    """

    def __init__(
        self,
        config: GridFixConfig | None = None,
    ):
        self.config = (
            config
            or GridFixConfig()
        )

        size = self.config.spectrum_size

        self.transform = transforms.Compose([
            transforms.Resize(
                (size, size),
                antialias=True,
            ),
            transforms.Grayscale(
                num_output_channels=1
            ),
            transforms.ToTensor(),
        ])

    def __call__(
        self,
        image: Image.Image,
    ) -> torch.Tensor:
        image = image.convert("RGB")

        gray = self.transform(image)

        fft_complex = torch.fft.fft2(
            gray,
            dim=(-2, -1),
        )
        fft_shifted = torch.fft.fftshift(
            fft_complex,
            dim=(-2, -1),
        )

        log_magnitude = torch.log(
            torch.abs(fft_shifted)
            + 1e-7
        )

        spectrum = (
            log_magnitude
            - log_magnitude.mean()
        ) / (
            log_magnitude.std()
            + 1e-7
        )

        return spectrum


def load_image_as_spectrum(
    image_path: str | Path,
    preprocessor: SpectrumPreprocessor,
) -> torch.Tensor:
    path = Path(image_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Image not found: {path}"
        )

    try:
        with Image.open(path) as image:
            return preprocessor(
                image
            )
    except Exception as exc:
        raise RuntimeError(
            f"Could not process image: {path}"
        ) from exc


def discover_images(
    input_path: str | Path,
    recursive: bool = False,
) -> List[Path]:
    """
    Accept a single image or a folder of the user's own images.
    """
    path = Path(input_path)

    if path.is_file():
        if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(
                f"Unsupported image extension: {path.suffix}"
            )
        return [path]

    if not path.is_dir():
        raise FileNotFoundError(
            f"Input does not exist: {path}"
        )

    iterator = (
        path.rglob("*")
        if recursive
        else path.glob("*")
    )

    images = sorted(
        p for p in iterator
        if p.is_file()
        and p.suffix.lower()
        in SUPPORTED_IMAGE_EXTENSIONS
    )

    if not images:
        raise RuntimeError(
            f"No supported images found in: {path}"
        )

    return images
