"""Dataset access and image preprocessing: everything that touches pixels before SAM 2."""
import io
import random

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset


def column(ds, *names):
    """Find a column case-insensitively, e.g. column(ds, "label_a", "label_1")."""
    lookup = {c.lower(): c for c in ds.column_names}
    for n in names:
        if n in lookup:
            return lookup[n]
    raise KeyError(f"none of {names} in {ds.column_names}")


def pick(ds, n_per_class, seed):
    """Sorted row indices: n real + n AI images (the AI ones are a random mix of all generators)."""
    y = np.array(ds[column(ds, "label_a", "label_1")])
    rng = np.random.default_rng(seed)
    idx = []
    for c in (0, 1):
        pool = np.flatnonzero(y == c)
        if len(pool) == 0:
            raise ValueError(f"split has no class {c}")
        idx += rng.choice(pool, min(n_per_class, len(pool)), replace=False).tolist()
    return sorted(idx)


def make_splits(dsd, n_train, n_val, n_test, seed):
    """Official splits -> {"train"|"val"|"test": (dataset, row indices)}. Never mixes splits."""
    tr_ds, va_ds = dsd["train"], dsd["validation"]
    tr_idx = pick(tr_ds, n_train, seed)
    try:  # official test split, if it exists and has both labels
        te_ds = dsd["test"]
        te_idx = pick(te_ds, n_test, seed)
        va_idx = pick(va_ds, n_val, seed)
    except (KeyError, ValueError, TypeError) as e:
        print("No usable labelled test split, holding out part of validation:", e)
        te_ds = va_ds
        both = pick(va_ds, n_val + n_test, seed)
        random.Random(seed).shuffle(both)
        cut = int(len(both) * n_val / (n_val + n_test))
        va_idx, te_idx = sorted(both[:cut]), sorted(both[cut:])
    return {"train": (tr_ds, tr_idx), "val": (va_ds, va_idx), "test": (te_ds, te_idx)}


def rejpeg(img, quality):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def perturb(img, name):
    """Test-time degradations used for the robustness check."""
    if name == "jpeg50":
        return rejpeg(img, 50)
    if name == "blur":
        return img.filter(ImageFilter.GaussianBlur(1.0))
    if name == "resize":  # halve, then restore the size
        w, h = img.size
        return img.resize((max(1, w // 2), max(1, h // 2)), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    return img


def fixed_crop(img, size):
    """Centre crop of native pixels (no resizing). Mirror-pads only if the image is smaller."""
    a = np.asarray(img)
    while a.shape[0] < size or a.shape[1] < size:
        ph, pw = max(0, size - a.shape[0]), max(0, size - a.shape[1])
        ph, pw = min(ph, a.shape[0] - 1), min(pw, a.shape[1] - 1)
        a = np.pad(a, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    top, left = (a.shape[0] - size) // 2, (a.shape[1] - size) // 2
    a = a[top:top + size, left:left + size].copy()
    return torch.from_numpy(a).permute(2, 0, 1).float() / 255


def preprocess(img, short_side=384, crop=384, jpeg_quality=None):
    """PIL image -> (3, crop, crop) float tensor in [0, 1].

    Order: resize short side (0 = keep native pixels) -> JPEG re-encode (None = skip) -> centre crop.
    Training and extraction use a JPEG quality drawn from 75-95 for BOTH classes, so that file
    format is not a giveaway.
    """
    img = img.convert("RGB")
    if short_side:
        f = short_side / min(img.size)
        img = img.resize((round(img.width * f), round(img.height * f)), Image.BICUBIC)
    if jpeg_quality:
        img = rejpeg(img, jpeg_quality)
    return fixed_crop(img, crop)


class Crops(Dataset):
    """Yields (tensor, label_a, label_b, original_width, original_height) for chosen rows."""

    def __init__(self, ds, idx, noise="clean", crop=384, short_side=0, jpeg_align=True, seed=42):
        self.ds, self.idx, self.noise = ds, idx, noise
        self.crop, self.short_side, self.jpeg_align, self.seed = crop, short_side, jpeg_align, seed
        self.c_img = column(ds, "image")
        self.c_a = column(ds, "label_a", "label_1")
        try:
            self.c_b = column(ds, "label_b", "label_2")
        except KeyError:
            self.c_b = None

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        row = self.ds[j]
        img = row[self.c_img].convert("RGB")
        w, h = img.size
        img = perturb(img, self.noise)
        q = random.Random(self.seed * 1_000_003 + j).randint(75, 95) if self.jpeg_align else None
        x = preprocess(img, self.short_side, self.crop, q)
        return x, int(row[self.c_a]), str(row[self.c_b]) if self.c_b else "?", w, h
