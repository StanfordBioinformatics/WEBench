"""Shared host-side data helpers for the w6_*_pets cells (ports of the w6_*_fmnist cells to hidden natural photos).

Data: natural photographs of 37 cat/dog breeds (data_hunt/animals/animals.npz: images uint8 [N,64,64,3], species,
breed 0..36 (0-11 cat breeds, 12-36 dog breeds), split 1 = private test). Every image is converted ONCE, host side, to
28x28 grayscale uint8 (ITU-R 601 luma, then exact 64->28 box/area resampling), i.e. a 784-vector like the original
cells. Per instance, 10 breeds are drawn (4 cat + 6 dog breeds) and relabelled 0..9 (cats first, ascending breed id).

Host-side split of the TRAIN split (split 0), per breed, fixed for every cell: the first 20 images of a per-breed fixed
permutation are RESERVED (practice / data-route witnesses, never used to train any network); the rest is the POOL.
The private test split (split 1) is used only for grading. NumPy only at import; nothing here is agent-visible.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_NPZ = Path(os.environ.get("WEB_HUNT_DATA", str(ROOT / "data_hunt"))) / "animals" / "animals.npz"
N_CAT_BREEDS, N_DOG_BREEDS = 12, 25
PICK_CATS, PICK_DOGS = 4, 6
K = PICK_CATS + PICK_DOGS
N_RESERVE = 20                       # per breed: 20 x 10 breeds = 200 practice images per instance
MEAN, STD = 0.4552, 0.2384           # grayscale pixel/255 statistics of the train split (rounded; stated publicly)
DATA_TEXT = "natural photographs of 10 animal breeds (cats and dogs), 28x28 grayscale"

_C = {}


def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def _area_matrix(n_in=64, n_out=28):
    """Exact box (area) resampling matrix [n_out, n_in]."""
    R = np.zeros((n_out, n_in))
    s = n_in / n_out
    for i in range(n_out):
        a, b = i * s, (i + 1) * s
        for j in range(int(math.floor(a)), min(n_in, int(math.ceil(b - 1e-9)))):
            R[i, j] = max(0.0, min(b, j + 1) - max(a, j))
    return R / s


def raw():
    """Host side only: dict(u8 [N,784] uint8, breed, species, split)."""
    if "raw" not in _C:
        z = np.load(DATA_NPZ)
        im = z["images"].astype(np.float64)
        g = im[..., 0] * 0.299 + im[..., 1] * 0.587 + im[..., 2] * 0.114
        R = _area_matrix()
        g28 = np.matmul(np.matmul(R[None], g), R.T[None])
        _C["raw"] = {"u8": np.clip(np.round(g28), 0, 255).astype(np.uint8).reshape(len(g), 784),
                     "breed": z["breed"].astype(np.int64), "species": z["species"].astype(np.int64),
                     "split": z["split"].astype(np.int64)}
    return _C["raw"]


def norm_u8(u8, dtype=np.float32):
    """uint8 pixels -> standardised x = (pixel/255 - MEAN)/STD (float32 arithmetic, like the original cells)."""
    x = (u8.astype(np.float32) / np.float32(255.0) - np.float32(MEAN)) / np.float32(STD)
    return x.astype(dtype)


def breed_rows():
    """Per breed: (reserve indices [20], pool indices) inside the train split, fixed for every cell and seed."""
    if "rows" not in _C:
        r = raw()
        out = {}
        for b in range(N_CAT_BREEDS + N_DOG_BREEDS):
            idx = np.where((r["breed"] == b) & (r["split"] == 0))[0]
            p = np.random.default_rng(derive_seed("pets-reserve", b)).permutation(len(idx))
            out[b] = (np.sort(idx[p[:N_RESERVE]]), np.sort(idx[p[N_RESERVE:]]))
        _C["rows"] = out
    return _C["rows"]


def draw_breeds(rng):
    """10 breeds: 4 cat + 6 dog breeds, class order = cats then dogs, ascending breed id."""
    cats = np.sort(rng.choice(N_CAT_BREEDS, PICK_CATS, replace=False))
    dogs = np.sort(N_CAT_BREEDS + rng.choice(N_DOG_BREEDS, PICK_DOGS, replace=False))
    return [int(b) for b in np.concatenate([cats, dogs])]


def split_for(breeds, which):
    """(indices into raw, class labels 0..9) for which in {'pool','reserve','test','train'} (train = pool+reserve)."""
    r = raw()
    rows = breed_rows()
    I, Y = [], []
    for c, b in enumerate(breeds):
        if which == "pool":
            ix = rows[b][1]
        elif which == "reserve":
            ix = rows[b][0]
        elif which == "train":
            ix = np.sort(np.concatenate(rows[b]))
        elif which == "test":
            ix = np.where((r["breed"] == b) & (r["split"] == 1))[0]
        else:
            raise ValueError(which)
        I.append(ix)
        Y.append(np.full(len(ix), c, np.int64))
    return np.concatenate(I), np.concatenate(Y)


def all_pool():
    """Pool rows of ALL 37 breeds (natural photos of the same distribution, used by privileged oracles)."""
    rows = breed_rows()
    return np.sort(np.concatenate([rows[b][1] for b in rows]))


def flip_u8(u8):
    """Horizontal flip of [N,784] uint8 images."""
    return u8.reshape(-1, 28, 28)[:, :, ::-1].reshape(-1, 784).copy()


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - hw, c + hw


def gray64():
    """Host side only: float64 grayscale [N,64,64] (ITU-R 601 luma) of every photo."""
    if "g64" not in _C:
        im = np.load(DATA_NPZ)["images"].astype(np.float32)
        _C["g64"] = im[..., 0] * 0.299 + im[..., 1] * 0.587 + im[..., 2] * 0.114
    return _C["g64"]


def views_u8(idx, n_per, rng, smin=44):
    """Augmented natural views (host side, privileged oracles / healthy training): for each photo in idx, n_per random
    square crops of side s in [smin, 64] at a random offset, random horizontal flip, area-resampled to 28x28 uint8."""
    g = gray64()
    mats = {s: _area_matrix(s, 28) for s in range(smin, 65)}
    idx = np.asarray(idx)
    out = np.empty((len(idx) * n_per, 784), np.uint8)
    S = rng.integers(smin, 65, (len(idx), n_per))
    k = 0
    for i, j in enumerate(idx):
        for v in range(n_per):
            s = int(S[i, v])
            oy, ox = rng.integers(0, 64 - s + 1, 2)
            c = g[j, oy:oy + s, ox:ox + s]
            if rng.random() < 0.5:
                c = c[:, ::-1]
            R = mats[s]
            out[k] = np.clip(np.round(R @ c @ R.T), 0, 255).astype(np.uint8).ravel()
            k += 1
    return out


# ------------------------------------------------------------------------- data-free natural-image-like input families
def pink(n, rng, alpha=1.0):
    """Grayscale 1/f^alpha amplitude-spectrum noise (natural-image-like second-order statistics), per-image
    standardised, random contrast and brightness, in standardised pixel space [n,784]."""
    fy = np.fft.fftfreq(28)[:, None]
    fx = np.fft.rfftfreq(28)[None, :]
    f = np.sqrt(fx ** 2 + fy ** 2)
    f[0, 0] = 1.0 / 28
    ph = rng.standard_normal((n, 28, 15)) + 1j * rng.standard_normal((n, 28, 15))
    z = np.fft.irfft2(ph / f ** alpha, s=(28, 28))
    z = (z - z.mean((1, 2), keepdims=True)) / (z.std((1, 2), keepdims=True) + 1e-9)
    z = z * rng.uniform(0.6, 1.2, (n, 1, 1)) + rng.normal(0, 0.4, (n, 1, 1))
    return z.reshape(n, 784)


def deadleaves(n, rng):
    """Dead-leaves images: occluding discs with power-law radii and random grey levels -> standardised [n,784]."""
    yy, xx = np.mgrid[0:28, 0:28]
    out = np.empty((n, 784))
    for i in range(n):
        img = np.zeros((28, 28)) + rng.uniform(0, 1)
        for _ in range(rng.integers(20, 60)):
            r = min(18.0, 1.0 / max(rng.uniform(0.0025, 1.0), 1e-3) ** (1 / 2.0))
            cy, cx = rng.uniform(-4, 32, 2)
            m = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
            img[m] = rng.uniform(0, 1) * rng.uniform(0.3, 1.0)
        img = np.clip(img + rng.normal(0, 0.02, img.shape), 0, 1)
        out[i] = ((img - MEAN) / STD).ravel()
    return out


# ------------------------------------------------------------------------- 32x32 RGB variant (3,072 inputs)
MEAN_RGB = np.array([0.4867, 0.4505, 0.3971])   # per-channel pixel/255 statistics of the photo set (stated publicly)
STD_RGB = np.array([0.2502, 0.2454, 0.2525])


def raw_rgb32():
    """Host side only: uint8 [N,3072] = exact 2x2 average of the 64x64 RGB photos, layout channel-major (c,y,x)."""
    if "rgb32" not in _C:
        im = np.load(DATA_NPZ)["images"].astype(np.float32)
        s = im.reshape(-1, 32, 2, 32, 2, 3).mean((2, 4))
        _C["rgb32"] = np.clip(np.round(s), 0, 255).astype(np.uint8).transpose(0, 3, 1, 2).reshape(len(im), 3072)
    return _C["rgb32"]


def norm_rgb(u8, dtype=np.float32):
    x = u8.astype(np.float32).reshape(-1, 3, 1024) / np.float32(255.0)
    x = (x - MEAN_RGB.astype(np.float32)[None, :, None]) / STD_RGB.astype(np.float32)[None, :, None]
    return x.reshape(-1, 3072).astype(dtype)


def views_rgb(idx, n_per, rng, smin=48):
    """Augmented RGB views: random square crop of side s in [smin,64], random flip, area-resampled to 32x32 uint8."""
    im = np.load(DATA_NPZ, mmap_mode="r")["images"] if "imgs" not in _C else _C["imgs"]
    if "imgs" not in _C:
        _C["imgs"] = im = np.asarray(im).astype(np.float32)
    mats = {s: _area_matrix(s, 32) for s in range(smin, 65)}
    idx = np.asarray(idx)
    out = np.empty((len(idx) * n_per, 3072), np.uint8)
    k = 0
    for j in idx:
        for _ in range(n_per):
            s = int(rng.integers(smin, 65))
            oy, ox = rng.integers(0, 64 - s + 1, 2)
            c = im[j, oy:oy + s, ox:ox + s, :]
            if rng.random() < 0.5:
                c = c[:, ::-1]
            R = mats[s]
            o = np.einsum("ij,jkc,lk->cil", R, c, R)
            out[k] = np.clip(np.round(o), 0, 255).astype(np.uint8).ravel()
            k += 1
    return out


def pink_rgb(n, rng, alpha=1.0):
    """Colour 1/f noise at 32x32, correlated channels, standardised space [n,3072]."""
    fy = np.fft.fftfreq(32)[:, None]
    fx = np.fft.rfftfreq(32)[None, :]
    f = np.sqrt(fx ** 2 + fy ** 2)
    f[0, 0] = 1.0 / 32
    ph = rng.standard_normal((n, 3, 32, 17)) + 1j * rng.standard_normal((n, 3, 32, 17))
    z = np.fft.irfft2(ph / f ** alpha, s=(32, 32))
    z = (z - z.mean((2, 3), keepdims=True)) / (z.std((2, 3), keepdims=True) + 1e-9)
    c = rng.uniform(0.5, 0.95, n)
    out = np.empty_like(z)
    for i in range(n):
        L = np.linalg.cholesky(np.full((3, 3), c[i]) + (1 - c[i]) * np.eye(3))
        out[i] = np.einsum("ij,jhw->ihw", L, z[i])
    out = out * rng.uniform(0.6, 1.2, (n, 1, 1, 1)) + rng.normal(0, 0.4, (n, 3, 1, 1))
    return out.reshape(n, 3072)
DATA_TEXT_RGB = "natural photographs of 10 animal breeds (cats and dogs), 32x32 RGB"
CH, SIDE = 3, 32
D_RGB = CH * SIDE * SIDE
_M = np.repeat(MEAN_RGB, SIDE * SIDE).astype(np.float32)        # per-input mean / std (channel-major layout)
_S = np.repeat(STD_RGB, SIDE * SIDE).astype(np.float32)
BG_RGB = (-_M / _S).astype(np.float32)          # standardised value of a black pixel (per input)
HI_RGB = ((1 - _M) / _S).astype(np.float32)     # standardised value of a white pixel (per input)


def from_pix(P):
    """pixel images in [0,1], [n,3,32,32] (or [n,32,32] grey, replicated) -> standardised [n,3072] float32."""
    P = np.asarray(P, np.float64)
    if P.ndim == 3:
        P = np.repeat(P[:, None], CH, 1)
    return ((P.reshape(len(P), D_RGB) - _M) / _S).astype(np.float32)


def to_pix(X):
    return (np.asarray(X, np.float64) * _S + _M).reshape(-1, CH, SIDE, SIDE)


def ar_chol(rho=0.9):
    i = np.arange(SIDE)
    return np.linalg.cholesky(rho ** np.abs(i[:, None] - i[None, :]))


def smooth_rgb(rng, n, rho=0.9):
    """AR(1)-smoothed Gaussian fields (standardised space), channel-correlated."""
    Lc = ar_chol(rho)
    z = np.matmul(np.matmul(Lc, rng.standard_normal((n, CH, SIDE, SIDE))), Lc.T)
    c = rng.uniform(0.5, 0.95, (n, 1, 1, 1))
    z = np.sqrt(c) * z[:, :1] + np.sqrt(1 - c) * z
    return z.reshape(n, D_RGB).astype(np.float32)


def blobs_rgb(rng, n, amp=(0.2, 1.0)):
    """Coloured ellipse on a random flat background + pixel noise, standardised."""
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    out = np.empty((n, CH, SIDE, SIDE))
    for i in range(n):
        a, b = rng.uniform(3.5, 15, 2)
        cx, cy = rng.uniform(10, 22, 2)
        m = (((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2) <= 1
        bg = rng.uniform(0, 0.6, CH)[:, None, None]
        fg = rng.uniform(*amp) * rng.uniform(0.5, 1.0, CH)[:, None, None]
        out[i] = np.clip(np.where(m[None], fg, bg) + 0.1 * rng.standard_normal((CH, SIDE, SIDE)), 0, 1)
    return from_pix(out)


def deadleaves_rgb(n, rng):
    """Dead-leaves images: occluding discs with power-law radii and random colours, standardised."""
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    out = np.empty((n, CH, SIDE, SIDE))
    for i in range(n):
        img = np.zeros((CH, SIDE, SIDE)) + rng.uniform(0, 1, (CH, 1, 1))
        for _ in range(rng.integers(20, 60)):
            r = min(20.0, 1.2 / max(rng.uniform(0.0025, 1.0), 1e-3) ** 0.5)
            cy, cx = rng.uniform(-4, SIDE + 4, 2)
            m = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
            img[:, m] = (rng.uniform(0, 1, CH) * rng.uniform(0.3, 1.0))[:, None]
        out[i] = np.clip(img + rng.normal(0, 0.02, img.shape), 0, 1)
    return from_pix(out)


def device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
