"""Private data helper for the web6 cells w6_read_pets and w6_diagnose_pets (ports of w6_read_fmnist /
w6_diagnose_fmnist to natural photographs). Build/grader side only; nothing here is agent-visible.

Photo file: wsp_bench/data_hunt/animals/animals.npz (64x64 RGB uint8 natural photos of cat and dog breeds; breeds
0..11 cats, 12..36 dogs; split 1 = private test). Every photo is converted once to a 28x28 grayscale uint8 image
(ITU-R 601 luma 0.299 R + 0.587 G + 0.114 B, exact 64->28 area resampling, rounded to 0..255) and standardised
x = (pixel/255 - MEAN)/STD with the train-split statistics. Per breed, a fixed 20 train-split photos are RESERVED
(practice photos, never used for training); the rest of the train split is the breed's training POOL.
Per instance, 10 breeds (4 cat + 6 dog breeds) are drawn and put in a random class order.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import numpy as np

MEAN, STD = 0.4552, 0.2384            # train-split statistics of pixel/255 of the 28x28 uint8 images (rounded)
N_CAT, N_DOG = 12, 25
PICK_CAT, PICK_DOG = 4, 6
K = PICK_CAT + PICK_DOG
N_RESERVE = 20                        # per breed -> 200 practice photos per instance
DATA_TEXT = "natural photographs of 10 animal breeds (cats and dogs), 28x28 grayscale"

_C = {}


def seed_of(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def data_path():
    if os.environ.get("WEB_ANIMALS_NPZ"):
        return Path(os.environ["WEB_ANIMALS_NPZ"])
    root = Path(os.environ.get("WEB_HUNT_DATA", str(Path(__file__).resolve().parents[2] / "data_hunt")))
    return root / "animals" / "animals.npz"


def _area(n_in=64, n_out=28):
    R = np.zeros((n_out, n_in))
    s = n_in / n_out
    for i in range(n_out):
        a, b = i * s, (i + 1) * s
        for j in range(int(math.floor(a)), int(math.ceil(b))):
            R[i, j] = max(0.0, min(b, j + 1) - max(a, j))
    return R / s


def load():
    """dict: X [N,784] float32 standardised, u8 [N,784], breed, species, split, reserve {breed: idx}, pool {breed: idx}."""
    if not _C:
        z = np.load(data_path())
        im = z["images"].astype(np.float64)
        g = im[..., 0] * 0.299 + im[..., 1] * 0.587 + im[..., 2] * 0.114
        R = _area()
        u8 = np.clip(np.round(np.matmul(np.matmul(R[None], g), R.T[None])), 0, 255).astype(np.uint8).reshape(len(g), 784)
        _C["u8"] = u8
        _C["X"] = ((u8.astype(np.float32) / np.float32(255.0) - np.float32(MEAN)) / np.float32(STD)).astype(np.float32)
        _C["breed"], _C["species"], _C["split"] = (z[k].astype(np.int64) for k in ("breed", "species", "split"))
        res, pool = {}, {}
        for b in range(N_CAT + N_DOG):
            idx = np.where((_C["breed"] == b) & (_C["split"] == 0))[0]
            p = np.random.default_rng(seed_of("rdpets-reserve", b)).permutation(len(idx))
            res[b], pool[b] = np.sort(idx[p[:N_RESERVE]]), np.sort(idx[p[N_RESERVE:]])
        _C["reserve"], _C["pool"] = res, pool
        _C["all_pool"] = np.sort(np.concatenate(list(pool.values())))
    return _C


def draw_breeds(rng):
    """4 cat + 6 dog breeds, uniformly, in a uniformly random class order."""
    b = np.concatenate([rng.choice(N_CAT, PICK_CAT, replace=False), N_CAT + rng.choice(N_DOG, PICK_DOG, replace=False)])
    return [int(v) for v in rng.permutation(b)]


def split_for(breeds, which):
    """(indices into the photo file, labels 0..9 in the order of `breeds`); which in pool / reserve / test."""
    d = load()
    I, Y = [], []
    for c, b in enumerate(breeds):
        if which == "pool":
            ix = d["pool"][b]
        elif which == "reserve":
            ix = d["reserve"][b]
        elif which == "test":
            ix = np.where((d["breed"] == b) & (d["split"] == 1))[0]
        else:
            raise ValueError(which)
        I.append(ix)
        Y.append(np.full(len(ix), c, np.int64))
    return np.concatenate(I), np.concatenate(Y)
