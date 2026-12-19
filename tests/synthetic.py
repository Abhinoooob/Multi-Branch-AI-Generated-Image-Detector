"""A tiny fake Defactify: same columns and label scheme, random-noise images with per-source sizes."""
import datasets
import numpy as np
from PIL import Image

SIZES = {0: (300, 400), 1: (384, 384), 2: (512, 512), 3: (512, 512), 4: (270, 270), 5: (320, 320)}


def make_defactify(n_real, n_per_generator, seed):
    rng = np.random.default_rng(seed)
    label_b = [0] * n_real + [g for g in range(1, 6) for _ in range(n_per_generator)]
    label_b = [label_b[i] for i in rng.permutation(len(label_b))]
    images = []
    for g in label_b:
        h, w = SIZES[g]
        images.append(Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)))
    return datasets.Dataset.from_dict({
        "Caption": [f"caption {i}" for i in range(len(label_b))],
        "Image": images,
        "Label_A": [int(g > 0) for g in label_b],
        "Label_B": label_b,
    }).cast_column("Image", datasets.Image())
