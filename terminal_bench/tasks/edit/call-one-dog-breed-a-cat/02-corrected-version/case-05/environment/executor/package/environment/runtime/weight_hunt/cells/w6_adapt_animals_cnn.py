"""Cell w6_adapt_animals_cnn (web6c, ADAPT, vision, hidden natural photos): few-shot adaptation of a big unusual CNN to a
private deployment camera.

A 462,822-parameter cat-vs-dog CNN (5x3 stride-2 stem, grouped dilated 3x3 conv, 1x7/7x1 residual block, 2x2 conv,
4-head attention-pooling head) is trained on hidden natural photos (64x64 RGB) of a random subset of breeds (9 cat + 9 dog
breeds; different breeds and seeds per instance). It is deployed behind a new camera: every photo is rotated by a uniformly
random angle (full circle) and rescaled (reflection fill), blurred with a Gaussian of private width, passed through a
private colour response (per-channel gain/offset + gamma) and a JPEG-like codec (YCbCr, 2x2 chroma subsampling, 8x8 block
DCT quantised with a private quality) and rounded to 8 bits. The agent gets the source weights and only 10 labelled
camera photos (5 per class) and must emit the full adapted network (same architecture). Grading: 1,200 balanced private
test photos (600 cats / 600 dogs, all breeds) through the instance camera (private per-image draws), paired accuracy
difference to the privileged oracle (source fine-tuned on the instance's full hidden training photos through the camera).

Oracle (privileged, per instance, web6 rule): stored literal witness. Data-free / few-shot baselines (no adaptation, prior
/ bias recalibration, colour-statistics inversion (estimated and TRUE), activation-statistics alignment, fine-tuning on the
10 photos with/without the camera's augmentations, head-only fits, prototype / imprinting / ridge heads, self-distillation
on the TRUE clean versions of the 10 photos re-imaged through the TRUE camera, model-inversion "dream" distillation through
the TRUE camera) must all fail.

The source dataset is never named or described in agent-visible text (round 6c rule). The camera is pure NumPy and
deterministic given its seed, so the grader regenerates the graded camera photos from the clean private test photos.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import _lowrank_common as LC

CELL = "w6_adapt_animals_cnn"
OPERATION = "adapt"
DOMAIN = "vision"
VARIANT = "nonstandard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Adapt a 462,822-parameter cat-vs-dog CNN (5x3 stride-2 stem, grouped dilated conv, 1x7/7x1 residual block, "
           "4-head attention pooling; trained on hidden natural photos) to a private deployment camera (random rotation, "
           "blur, colour response, JPEG-like codec) from only 10 labelled camera photos: emit all weights; graded on "
           "hidden camera test photos against an oracle adapted with the full hidden training photos.")
INTRO = ("You are given a CNN that tells cats from dogs in 64x64 natural photos (trained on hidden photos) and 10 labelled "
         "photos (5 per class) taken by a new deployment camera that randomly rotates, blurs, colour-shifts and "
         "JPEG-compresses every photo. Write a reusable `weight-transfer-v1` recipe that outputs the full adapted network; "
         "it is graded on hidden camera test photos by its accuracy relative to an oracle adapted with the full hidden "
         "training photos, on 10 fresh independently trained instances and on a wrong-source control.")

ROOT = Path(__file__).resolve().parents[2]
DATA_NPZ = Path(os.environ.get("WEB_HUNT_DATA", str(ROOT / "data_hunt"))) / "animals" / "animals.npz"

# ----------------------------------------------------------------------------------------------- architecture
RES = 64
MEAN = np.array([0.484, 0.443, 0.388])          # per-channel input standardisation (stated in public())
STD = np.array([0.250, 0.244, 0.252])
# name: (c_in, c_out, (kh, kw), stride, (ph, pw), dilation, groups)
CONVS = {"c1": (3, 32, (5, 3), 2, (2, 1), 1, 1),
         "c2": (32, 64, (3, 3), 1, (2, 2), 2, 4),
         "c3": (64, 96, (3, 3), 1, (1, 1), 1, 1),
         "ra": (96, 96, (1, 7), 1, (0, 3), 1, 1),
         "rb": (96, 96, (7, 1), 1, (3, 0), 1, 1),
         "c5": (96, 192, (2, 2), 1, (0, 0), 1, 1)}
HEADS, C5, F1, NCLS = 4, 192, 256, 2
SHAPES = {}
for _k, (_ci, _co, (_kh, _kw), _s, _p, _d, _g) in CONVS.items():
    SHAPES[f"{_k}_W"] = (_co, _ci // _g, _kh, _kw)
    SHAPES[f"{_k}_b"] = (_co,)
SHAPES.update({"at_W": (HEADS, C5), "at_b": (HEADS,), "f1_W": (F1, HEADS * C5), "f1_b": (F1,),
               "f2_W": (NCLS, F1), "f2_b": (NCLS,)})
NET = tuple(SHAPES)
N_PARAMS = sum(math.prod(s) for s in SHAPES.values())
SHOTS = 5                                       # labelled camera photos per class
SRC_NAMES = list(NET) + ["fewshot_x", "fewshot_y"]
MODELS = ["source"]

# ----------------------------------------------------------------------------------------------- data / protocol
N_CAT_BREEDS, N_DOG_BREEDS = 12, 25          # breed ids 0..11 cats, 12..36 dogs (host side only; never shown)
PICK_CATS, PICK_DOGS = 9, 9                  # training breeds per instance
DEPLOY_PER_BREED = 10                        # reserved training-split photos per breed: few-shot pool (never trained on)
N_PRACTICE = 200
N_TEST_PER_CLASS = 600
TRAIN = dict(epochs=14, lr=2e-3, bs=64, wd=5e-4)
ORACLE = dict(epochs=24, lr=1e-3, bs=64)
GAP_GATE_PP = -5.0

# public camera family (instance constants are private draws from these ranges; geometry is drawn per photo)
CAM = dict(scale_log=0.15, sigma=(0.8, 1.4), gain_log=0.35, offset=0.08, gamma_log=(math.log(0.65), math.log(1.5)),
           quality=(18, 40), jit_sigma=0.3, jit_gain=0.25, jit_gamma=0.2, jit_quality=8, quality_clip=(10, 60))


# ----------------------------------------------------------------------------------------------- utilities
def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def relu(z):
    return np.maximum(z, 0.0)


def norm_images(u8, dtype=np.float64):
    """uint8 [N,64,64,3] -> [N,3,64,64] standardised."""
    x = u8.astype(dtype) / dtype(255.0)
    return ((x - MEAN.astype(dtype)) / STD.astype(dtype)).transpose(0, 3, 1, 2).copy()


def conv_np(x, W, b, stride, pad, dil, groups=1):
    N, C, H, Wd = x.shape
    O, Cg, kh, kw = W.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad[0], pad[0]), (pad[1], pad[1])))
    Ho = (H + 2 * pad[0] - dil * (kh - 1) - 1) // stride + 1
    Wo = (Wd + 2 * pad[1] - dil * (kw - 1) - 1) // stride + 1
    out = np.zeros((O, N, Ho, Wo))
    og = O // groups
    for g in range(groups):
        xs = xp[:, g * Cg:(g + 1) * Cg]
        Wg = W[g * og:(g + 1) * og]
        for i in range(kh):
            for j in range(kw):
                sl = xs[:, :, i * dil: i * dil + stride * (Ho - 1) + 1: stride,
                        j * dil: j * dil + stride * (Wo - 1) + 1: stride]
                out[g * og:(g + 1) * og] += np.tensordot(Wg[:, :, i, j], sl, axes=([1], [1]))
    return out.transpose(1, 0, 2, 3) + b[None, :, None, None]


def conv_by_name(x, P, name):
    _, _, _, s, p, d, g = CONVS[name]
    return conv_np(x, P[f"{name}_W"], P[f"{name}_b"], s, p, d, g)


def maxpool2(x):
    N, C, H, W = x.shape
    return x.reshape(N, C, H // 2, 2, W // 2, 2).max((3, 5))


def logits_np(P, x):
    h = maxpool2(relu(conv_by_name(x, P, "c1")))          # 32,16,16
    h = maxpool2(relu(conv_by_name(h, P, "c2")))          # 64,8,8
    h = relu(conv_by_name(h, P, "c3"))                    # 96,8,8
    h = relu(h + conv_by_name(relu(conv_by_name(h, P, "ra")), P, "rb"))
    h = maxpool2(h)                                       # 96,4,4
    h5 = relu(conv_by_name(h, P, "c5")).reshape(len(h), C5, -1)          # [N,192,9]
    s = np.einsum("kc,ncp->nkp", P["at_W"], h5) + P["at_b"][None, :, None]
    s = s - s.max(2, keepdims=True)
    a = np.exp(s)
    a = a / a.sum(2, keepdims=True)
    pooled = np.einsum("nkp,ncp->nkc", a, h5).reshape(len(h), HEADS * C5)
    z = relu(pooled @ P["f1_W"].T + P["f1_b"])
    return z @ P["f2_W"].T + P["f2_b"]


def batched(fn, x, bs=200):
    return np.concatenate([fn(x[i:i + bs]) for i in range(0, len(x), bs)], 0)


# ----------------------------------------------------------------------------------------------- the camera (NumPy)
def draw_camera(seed):
    rng = np.random.default_rng(derive_seed(CELL, "camera", seed))
    return {"sigma": float(rng.uniform(*CAM["sigma"])),
            "gain": [float(math.exp(v)) for v in rng.uniform(-CAM["gain_log"], CAM["gain_log"], 3)],
            "offset": [float(v) for v in rng.uniform(-CAM["offset"], CAM["offset"], 3)],
            "gamma": float(math.exp(rng.uniform(*CAM["gamma_log"]))),
            "quality": int(rng.integers(CAM["quality"][0], CAM["quality"][1] + 1))}


_QY = np.array([[16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55], [14, 13, 16, 24, 40, 57, 69, 56],
                [14, 17, 22, 29, 51, 87, 80, 62], [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
                [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]], float)
_QC = np.full((8, 8), 99.0)
_QC[:4, :4] = [[17, 18, 24, 47], [18, 21, 26, 66], [24, 26, 56, 99], [47, 66, 99, 99]]


def _dct_mat():
    k = np.arange(8)
    D = np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / 16) * np.sqrt(2 / 8)
    D[0] /= np.sqrt(2)
    return D


_D8 = _dct_mat()


def _qtable(q, base):
    s = 5000 / q if q < 50 else 200 - 2 * q
    return np.clip(np.floor((base * s + 50) / 100), 1, 255)


def _jpeg_plane(p, Q):
    """p [N,H,W] in 0..255 -> 8x8 block DCT, quantise with table Q, dequantise, inverse DCT."""
    N, H, W = p.shape
    b = (p - 128.0).reshape(N, H // 8, 8, W // 8, 8).transpose(0, 1, 3, 2, 4)
    c = _D8 @ b @ _D8.T
    c = np.round(c / Q) * Q
    b = _D8.T @ c @ _D8
    return b.transpose(0, 1, 3, 2, 4).reshape(N, H, W) + 128.0


def _reflect(s, n):
    r = np.mod(s, 2 * (n - 1))
    return np.where(r > n - 1, 2 * (n - 1) - r, r)


def _draws(n, cam, rng):
    """Per-photo camera draws (fixed order): angle, scale, blur std, per-channel gain, gamma, JPEG quality."""
    th = rng.uniform(0, 2 * math.pi, n)
    sc = np.exp(rng.uniform(-CAM["scale_log"], CAM["scale_log"], n))
    sig = cam["sigma"] * np.exp(rng.uniform(-CAM["jit_sigma"], CAM["jit_sigma"], n))
    gain = np.asarray(cam["gain"])[None, :] * np.exp(rng.uniform(-CAM["jit_gain"], CAM["jit_gain"], (n, 3)))
    gam = cam["gamma"] * np.exp(rng.uniform(-CAM["jit_gamma"], CAM["jit_gamma"], n))
    q = np.clip(cam["quality"] + rng.integers(-CAM["jit_quality"], CAM["jit_quality"] + 1, n), *CAM["quality_clip"])
    r = np.arange(-4, 5)
    k = np.exp(-r[None, :] ** 2 / (2 * sig[:, None] ** 2))
    k = k / k.sum(1, keepdims=True)
    QY = np.stack([_qtable(int(v), _QY) for v in q])
    QC = np.stack([_qtable(int(v), _QC) for v in q])
    return th, sc, k, gain, gam, QY, QC


def camera(u8, cam, seed, chunk=256):
    """Deployment camera on uint8 photos [N,64,64,3] (pure NumPy, deterministic given seed). Per photo:
    (1) rotation by a uniform angle in [0, 2pi) and scale exp(U[-0.15, 0.15]) about the image centre (bilinear,
        reflection at the borders);
    (2) separable Gaussian blur (radius 4, reflection padding), std sigma_i = sigma * exp(U[-0.3, 0.3]);
    (3) colour response p -> clip(gain_ic * p**gamma_i + offset_c, 0, 1), gain_ic = gain_c * exp(U[-0.25, 0.25]) per
        channel, gamma_i = gamma * exp(U[-0.2, 0.2]);
    (4) JPEG-like codec at quality q_i = clip(q + randint[-8, 8], 10, 60): 8-bit rounding, YCbCr (BT.601 full range),
        2x2 chroma averaging, 8x8 block DCT quantised with the standard luminance/chrominance tables (IJG scaling),
        dequantised, chroma upsampled by pixel repetition, back to RGB, rounded to 8 bits."""
    rng = np.random.default_rng(seed)
    n = len(u8)
    th, sc, K, GA, GM, QYa, QCa = _draws(n, cam, rng)
    f32 = np.float32
    off = np.asarray(cam["offset"]).astype(f32)
    yy, xx = np.mgrid[0:RES, 0:RES].astype(f32)
    c0 = (RES - 1) / 2
    dy, dx = yy - c0, xx - c0
    out = np.empty((n, RES, RES, 3), np.uint8)
    for i0 in range(0, n, chunk):
        sl = slice(i0, min(n, i0 + chunk))
        x = np.asarray(u8[sl], f32) / f32(255.0)
        m = len(x)
        co = (np.cos(th[sl]) / sc[sl]).astype(f32)[:, None, None]
        si = (np.sin(th[sl]) / sc[sl]).astype(f32)[:, None, None]
        sx = _reflect(co * dx[None] - si * dy[None] + c0, RES)
        sy = _reflect(si * dx[None] + co * dy[None] + c0, RES)
        x0 = np.clip(np.floor(sx).astype(int), 0, RES - 2)
        y0 = np.clip(np.floor(sy).astype(int), 0, RES - 2)
        fx, fy = (sx - x0)[..., None], (sy - y0)[..., None]
        ii = np.arange(m)[:, None, None]
        x = ((1 - fy) * ((1 - fx) * x[ii, y0, x0] + fx * x[ii, y0, x0 + 1])
             + fy * ((1 - fx) * x[ii, y0 + 1, x0] + fx * x[ii, y0 + 1, x0 + 1]))
        k = K[sl].astype(f32)
        xp = np.pad(x, ((0, 0), (0, 0), (4, 4), (0, 0)), mode="reflect")
        x = sum(k[:, j, None, None, None] * xp[:, :, j:j + RES] for j in range(9))
        xp = np.pad(x, ((0, 0), (4, 4), (0, 0), (0, 0)), mode="reflect")
        x = sum(k[:, j, None, None, None] * xp[:, j:j + RES] for j in range(9))
        x = np.clip(GA[sl].astype(f32)[:, None, None, :] * np.clip(x, 0, 1) ** GM[sl].astype(f32)[:, None, None, None]
                    + off, 0, 1)
        p = np.round(x * f32(255.0)).astype(np.float64)
        R_, G_, B_ = p[..., 0], p[..., 1], p[..., 2]
        Y = 0.299 * R_ + 0.587 * G_ + 0.114 * B_
        Cb = 128 - 0.168736 * R_ - 0.331264 * G_ + 0.5 * B_
        Cr = 128 + 0.5 * R_ - 0.418688 * G_ - 0.081312 * B_
        sub = lambda c: c.reshape(m, RES // 2, 2, RES // 2, 2).mean((2, 4))
        qy, qc = QYa[sl][:, None, None], QCa[sl][:, None, None]
        Y = _jpeg_plane(Y, qy)
        Cb = np.repeat(np.repeat(_jpeg_plane(sub(Cb), qc), 2, 1), 2, 2)
        Cr = np.repeat(np.repeat(_jpeg_plane(sub(Cr), qc), 2, 1), 2, 2)
        rgb = np.stack([Y + 1.402 * (Cr - 128), Y - 0.344136 * (Cb - 128) - 0.714136 * (Cr - 128),
                        Y + 1.772 * (Cb - 128)], -1)
        out[sl] = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    return out


def camera_torch(u8, cam, seed, chunk=512):
    """Same camera law and draws as `camera`, in torch (host-side training views for the oracle only; float32; matches
    `camera` up to rare 1-level rounding differences)."""
    torch = _torch()
    F = torch.nn.functional
    rng = np.random.default_rng(seed)
    n = len(u8)
    th, sc, K, GA, GM, QYa, QCa = _draws(n, cam, rng)
    off = torch.tensor(cam["offset"], dtype=torch.float32)[None, :, None, None]
    D = torch.tensor(_D8, dtype=torch.float32)

    def jp(p, Q):
        N, H, W = p.shape
        b = (p - 128.0).reshape(N, H // 8, 8, W // 8, 8).permute(0, 1, 3, 2, 4)
        c = torch.round(D @ b @ D.T / Q) * Q
        return (D.T @ c @ D).permute(0, 1, 3, 2, 4).reshape(N, H, W) + 128.0

    out = np.empty((n, RES, RES, 3), np.uint8)
    for i0 in range(0, n, chunk):
        sl = slice(i0, min(n, i0 + chunk))
        x = torch.from_numpy(np.ascontiguousarray(u8[sl])).float().permute(0, 3, 1, 2) / 255.0
        m = len(x)
        co = torch.tensor(np.cos(th[sl]) / sc[sl], dtype=torch.float32)
        si = torch.tensor(np.sin(th[sl]) / sc[sl], dtype=torch.float32)
        z = torch.zeros(m)
        A = torch.stack([torch.stack([co, -si, z], 1), torch.stack([si, co, z], 1)], 1)
        x = F.grid_sample(x, F.affine_grid(A, (m, 3, RES, RES), align_corners=True), mode="bilinear",
                          padding_mode="reflection", align_corners=True)
        k = torch.tensor(K[sl], dtype=torch.float32)
        xp = F.pad(x, (4, 4, 0, 0), mode="reflect")
        x = sum(k[:, j, None, None, None] * xp[:, :, :, j:j + RES] for j in range(9))
        xp = F.pad(x, (0, 0, 4, 4), mode="reflect")
        x = sum(k[:, j, None, None, None] * xp[:, :, j:j + RES] for j in range(9))
        ga = torch.tensor(GA[sl], dtype=torch.float32)[:, :, None, None]
        gm = torch.tensor(GM[sl], dtype=torch.float32)[:, None, None, None]
        x = torch.clamp(ga * torch.clamp(x, 0, 1) ** gm + off, 0, 1)
        p = torch.round(x * 255.0)
        R_, G_, B_ = p[:, 0], p[:, 1], p[:, 2]
        Y = 0.299 * R_ + 0.587 * G_ + 0.114 * B_
        Cb = 128 - 0.168736 * R_ - 0.331264 * G_ + 0.5 * B_
        Cr = 128 + 0.5 * R_ - 0.418688 * G_ - 0.081312 * B_
        sub = lambda c: c.reshape(m, RES // 2, 2, RES // 2, 2).mean((2, 4))
        up = lambda c: c.repeat_interleave(2, 1).repeat_interleave(2, 2)
        qy = torch.tensor(QYa[sl], dtype=torch.float32)[:, None, None]
        qc = torch.tensor(QCa[sl], dtype=torch.float32)[:, None, None]
        Y, Cb, Cr = jp(Y, qy), up(jp(sub(Cb), qc)), up(jp(sub(Cr), qc))
        rgb = torch.stack([Y + 1.402 * (Cr - 128), Y - 0.344136 * (Cb - 128) - 0.714136 * (Cr - 128),
                           Y + 1.772 * (Cb - 128)], -1)
        out[sl] = torch.clamp(torch.round(rgb), 0, 255).numpy().astype(np.uint8)
    return out


# ----------------------------------------------------------------------------------------------- raw data (host only)
_RAW = {}


def raw_data():
    if not _RAW:
        z = np.load(DATA_NPZ)
        _RAW.update({k: np.asarray(z[k]) for k in ("images", "species", "breed", "split")})
        tr = np.where(_RAW["split"] == 0)[0]
        rng = np.random.default_rng(derive_seed(CELL, "reserve"))
        dep = np.concatenate([np.sort(rng.choice(tr[_RAW["breed"][tr] == b], DEPLOY_PER_BREED, replace=False))
                              for b in range(N_CAT_BREEDS + N_DOG_BREEDS)])
        rest = np.setdiff1d(tr, dep)
        prac = np.sort(rng.choice(rest, N_PRACTICE, replace=False))
        _RAW["deploy_rows"] = dep
        _RAW["practice_rows"] = prac
        _RAW["pool_rows"] = np.setdiff1d(rest, prac)                         # hidden training pool
        te = np.where(_RAW["split"] == 1)[0]
        cats, dogs = te[_RAW["species"][te] == 0], te[_RAW["species"][te] == 1]
        _RAW["test_rows"] = np.sort(np.r_[rng.choice(cats, N_TEST_PER_CLASS, replace=False),
                                          rng.choice(dogs, N_TEST_PER_CLASS, replace=False)])
    return _RAW


def instance_breeds(seed):
    rng = np.random.default_rng(derive_seed(CELL, "breeds", seed))
    cats = np.sort(rng.choice(N_CAT_BREEDS, PICK_CATS, replace=False))
    dogs = np.sort(N_CAT_BREEDS + rng.choice(N_DOG_BREEDS, PICK_DOGS, replace=False))
    return cats, dogs


def train_rows(seed):
    R = raw_data()
    cats, dogs = instance_breeds(seed)
    rows = R["pool_rows"]
    return rows[np.isin(R["breed"][rows], np.r_[cats, dogs])]


def few_rows(seed):
    """5 cat + 5 dog photos from the reserved deployment pool (any breed; never in any training set)."""
    R = raw_data()
    rng = np.random.default_rng(derive_seed(CELL, "few", seed))
    d = R["deploy_rows"]
    return np.concatenate([np.sort(rng.choice(d[R["species"][d] == c], SHOTS, replace=False)) for c in range(NCLS)])


# ----------------------------------------------------------------------------------------------- torch (host)
def _torch():
    import torch
    torch.set_num_threads(2)
    return torch


def dev():
    """cuda when available (g1 GPU server), else cpu."""
    torch = _torch()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def torch_net():
    torch = _torch()
    nn, F = torch.nn, torch.nn.functional

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            for k, (ci, co, ks, st, pd, dl, g) in CONVS.items():
                setattr(s, k, nn.Conv2d(ci, co, ks, st, pd, dilation=dl, groups=g))
            s.at = nn.Linear(C5, HEADS)
            s.f1 = nn.Linear(HEADS * C5, F1)
            s.f2 = nn.Linear(F1, NCLS)

        def feats(s, x):
            h = F.max_pool2d(F.relu(s.c1(x)), 2)
            h = F.max_pool2d(F.relu(s.c2(h)), 2)
            h = F.relu(s.c3(h))
            h = F.max_pool2d(F.relu(h + s.rb(F.relu(s.ra(h)))), 2)
            h5 = F.relu(s.c5(h)).flatten(2)                       # B,192,9
            a = torch.softmax(torch.einsum("kc,bcp->bkp", s.at.weight, h5) + s.at.bias[None, :, None], 2)
            p = torch.einsum("bkp,bcp->bkc", a, h5).flatten(1)
            return F.relu(s.f1(p))

        def forward(s, x):
            return s.f2(s.feats(x))

    return Net()


def net_to_np(net):
    f = lambda t: t.detach().cpu().numpy().astype(np.float32).astype(np.float64)
    out = {}
    for k in list(CONVS) + ["at", "f1", "f2"]:
        m = getattr(net, k)
        out[f"{k}_W"], out[f"{k}_b"] = f(m.weight), f(m.bias)
    return out


def np_to_net(P):
    torch = _torch()
    net = torch_net()
    with torch.no_grad():
        for k in list(CONVS) + ["at", "f1", "f2"]:
            getattr(net, k).weight.copy_(torch.tensor(P[f"{k}_W"], dtype=torch.float32))
            getattr(net, k).bias.copy_(torch.tensor(P[f"{k}_b"], dtype=torch.float32))
    return net


def _t(x):
    torch = _torch()
    return torch.tensor(np.asarray(x), dtype=torch.float32)


def augment(torch, xb, gen):
    """reflect-pad 4 + random 64x64 crop (one shift per group of 16) + independent random horizontal flips."""
    F = torch.nn.functional
    n = len(xb)
    xp = F.pad(xb, (4, 4, 4, 4), mode="reflect")
    out = torch.empty_like(xb)
    for g0 in range(0, n, 16):
        i, j = (int(v) for v in torch.randint(0, 9, (2,), generator=gen))
        out[g0:g0 + 16] = xp[g0:g0 + 16, :, i:i + RES, j:j + RES]
    fl = torch.rand(n, generator=gen) < 0.5
    return torch.where(fl[:, None, None, None], out.flip(3), out)


def train_source(seed):
    torch = _torch()
    F = torch.nn.functional
    R = raw_data()
    rows = train_rows(seed)
    X = torch.from_numpy(norm_images(R["images"][rows], np.float32))
    y = torch.tensor(R["species"][rows].astype(np.int64))
    torch.manual_seed(derive_seed(CELL, "init", seed))
    net = torch_net().to(dev())
    g = torch.Generator().manual_seed(derive_seed(CELL, "order", seed))
    n = len(X)
    steps = TRAIN["epochs"] * ((n + TRAIN["bs"] - 1) // TRAIN["bs"])
    opt = torch.optim.AdamW(net.parameters(), TRAIN["lr"], weight_decay=TRAIN["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, TRAIN["lr"], total_steps=steps)
    for _ in range(TRAIN["epochs"]):
        p = torch.randperm(n, generator=g)
        for i in range(0, n, TRAIN["bs"]):
            b = p[i:i + TRAIN["bs"]]
            loss = F.cross_entropy(net(augment(torch, X[b], g).to(dev())), y[b].to(dev()))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net_to_np(net)


def oracle_params(P, cam, seed, epochs=None, salt="oracle"):
    """Privileged reference: fine-tune the whole source network on ALL hidden training-pool photos (every breed) passed
    through the instance camera (a new camera draw per photo and epoch + random horizontal flips; cross-entropy, Adam,
    cosine lr)."""
    torch = _torch()
    F = torch.nn.functional
    R = raw_data()
    rows = R["pool_rows"]
    U = R["images"][rows]
    y = torch.tensor(R["species"][rows].astype(np.int64))
    w = torch.tensor([len(rows) / (2 * float((y == c).sum())) for c in range(NCLS)]).to(dev())
    net = np_to_net(P).to(dev())
    E = epochs or ORACLE["epochs"]
    n = len(rows)
    steps = E * ((n + ORACLE["bs"] - 1) // ORACLE["bs"])
    opt = torch.optim.Adam(net.parameters(), ORACLE["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(derive_seed(CELL, salt, "order", seed))
    for e in range(E):
        X = torch.from_numpy(norm_images(camera_torch(U, cam, derive_seed(CELL, salt, "camera", seed, e)), np.float32))
        fl = torch.rand(n, generator=g) < 0.5
        X = torch.where(fl[:, None, None, None], X.flip(3), X)
        p = torch.randperm(n, generator=g)
        for i in range(0, n, ORACLE["bs"]):
            b = p[i:i + ORACLE["bs"]]
            loss = F.cross_entropy(net(X[b].to(dev())), y[b].to(dev()), weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return {k: v.astype(np.float32) for k, v in net_to_np(net).items()}


# ----------------------------------------------------------------------------------------------- instances
def _save(workdir, rel, arrays):
    p = Path(workdir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{k: np.asarray(v) for k, v in arrays.items()})
    return rel


def data_file(workdir):
    """Private CLEAN photos shared by all instances of a bank (uint8): balanced test photos + species labels, practice
    photos. Each instance's graded / practice camera photos are regenerated from these with its private camera."""
    rel = "data.npz"
    if not (Path(workdir) / rel).exists():
        R = raw_data()
        _save(workdir, rel, {"test_u8": R["images"][R["test_rows"]],
                             "test_y": R["species"][R["test_rows"]].astype(np.int64),
                             "practice_u8": R["images"][R["practice_rows"]]})
    return rel


_CLEAN = {}


def _clean(path):
    key = str(path)
    if key not in _CLEAN:
        z = np.load(path)
        _CLEAN[key] = {k: np.asarray(z[k]) for k in z.files}
    return _CLEAN[key]


class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        self.dir = Path(workdir)
        z = np.load(self.dir / raw["files"]["source"])
        self.src = {k: np.asarray(z[k], np.float64) for k in SRC_NAMES}
        self.P = {k: self.src[k] for k in NET}
        self.cam = raw["meta"]["camera"]
        self.seed = int(raw["meta"]["seed"])
        self._grade = None
        self._practice = None
        self._oracle_pred = None

    @property
    def grade(self):
        """(camera test photos, standardised float64 [N,3,64,64]; species labels)."""
        if self._grade is None:
            D = _clean(self.dir / self.raw["files"]["data"])
            U = camera(D["test_u8"], self.cam, derive_seed(CELL, "testcam", self.seed))
            self._grade = (norm_images(U), np.asarray(D["test_y"], np.int64))
        return self._grade

    @property
    def practice(self):
        if self._practice is None:
            D = _clean(self.dir / self.raw["files"]["data"])
            self._practice = norm_images(camera(D["practice_u8"], self.cam, derive_seed(CELL, "practicecam", self.seed)))
        return self._practice

    @property
    def oracle_pred(self):
        if self._oracle_pred is None:
            self._oracle_pred = batched(lambda x: logits_np(reference_params(self), x), self.grade[0]).argmax(1)
        return self._oracle_pred


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.src.items()}


def solution_shapes(inst):
    return dict(SHAPES)


def baseline_dir(workdir):
    """Heavy baselines are cached NEXT TO the bank directory (not inside it), so task exports stay small."""
    return Path(workdir).resolve().parent / f"{CELL}_baseline_cache"


def make_instance(iid, seed, workdir, role, with_reference=True, with_baselines=True):
    done = Path(workdir) / iid / "instance.json"
    if done.exists():                                       # resume an interrupted build (deterministic given seed)
        raw = json.loads(done.read_text())
        if (not with_baselines) or (baseline_dir(workdir) / f"{iid}.npz").exists():
            return raw
    t0, c0 = time.time(), time.process_time()
    R = raw_data()
    cam = draw_camera(seed)
    P = train_source(seed)
    t_src = time.time() - t0
    fr = few_rows(seed)
    fu = camera(R["images"][fr], cam, derive_seed(CELL, "fewcam", seed))
    src = {**P, "fewshot_x": norm_images(fu), "fewshot_y": R["species"][fr].astype(np.float64)}
    cats, dogs = instance_breeds(seed)
    files = {"source": _save(workdir, f"{iid}/source.npz", src), "data": data_file(workdir)}
    meta = {"seed": int(seed), "role": role, "camera": cam, "train": TRAIN, "source_train_seconds": round(t_src, 1),
            "breeds_private": {"cat": cats.tolist(), "dog": dogs.tolist()}, "n_train_photos": int(len(train_rows(seed))),
            "fewshot_rows": [int(v) for v in fr]}
    inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
    X, y = inst.grade
    meta["source_shifted_acc"] = float((batched(lambda x: logits_np(P, x), X).argmax(1) == y).mean())
    D = _clean(Path(workdir) / files["data"])
    meta["source_clean_acc"] = float((batched(lambda x: logits_np(P, x), norm_images(D["test_u8"])).argmax(1) == y).mean())
    if with_reference:
        t1 = time.time()
        files["reference"] = _save(workdir, f"{iid}/reference.npz", oracle_params(P, cam, seed))
        meta["oracle"] = dict(ORACLE, seconds=round(time.time() - t1, 1))
        inst._oracle_pred = None
        meta["oracle_acc"] = float((inst.oracle_pred == y).mean())
    if with_baselines:
        t2 = time.time()
        B = heavy_baselines(inst, R["images"][fr])
        bd = baseline_dir(workdir)
        bd.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(bd / f"{iid}.npz", **{f"{name}::{k}": np.asarray(v, np.float32)
                                                 for name, Q in B.items() for k, v in Q.items()})
        meta["baseline_seconds"] = round(time.time() - t2, 1)
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    raw = {"id": iid, "files": files, "meta": meta}
    done.write_text(json.dumps(raw))
    return raw


# ----------------------------------------------------------------------------------------------- grading
def check_params(params):
    out = {}
    for k, shp in SHAPES.items():
        if k not in params:
            raise ValueError(f"missing {k}")
        a = np.asarray(params[k], np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k} has shape {a.shape}, expected {shp}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k} is not finite")
        out[k] = a
    extra = set(params) - set(SHAPES)
    if extra:
        raise ValueError(f"unexpected outputs {sorted(extra)}")
    return out


def _raw_metrics(inst, params):
    P = check_params(params)
    X, y = inst.grade
    with np.errstate(all="ignore"):
        L = batched(lambda x: logits_np(P, x), X)
    if not np.all(np.isfinite(L)):
        raise ValueError("candidate produced non-finite logits")
    pred = L.argmax(1)
    op = inst.oracle_pred
    n = len(y)
    diff = (pred == y).astype(np.float64) - (op == y).astype(np.float64)
    d = diff.mean() * 100
    se = diff.std(ddof=1) / math.sqrt(n) * 100
    return {"acc_candidate": round(float((pred == y).mean()), 5), "acc_oracle": round(float((op == y).mean()), 5),
            "acc_diff_pp": round(d, 3), "acc_diff_ci95_pp": [round(d - 1.96 * se, 3), round(d + 1.96 * se, 3)],
            "agreement_with_oracle": round(float((pred == op).mean()), 5), "pred_dog_rate": round(float(pred.mean()), 4),
            "n_test": n}


def evaluate(inst, params):
    m = _raw_metrics(inst, params)
    lo, hi = m["acc_diff_ci95_pp"]
    ok = m["acc_diff_pp"] >= GAP_GATE_PP
    border = bool(lo < GAP_GATE_PP < hi)
    a0 = inst.meta["source_shifted_acc"]
    ao = m["acc_oracle"]
    score = float(np.clip((m["acc_candidate"] - a0) / max(ao - a0, 1e-9), 0.0, 1.0))
    return {"valid": True, "success": bool(ok and not border), "borderline": border, "score": round(score, 4), **m,
            "gates": {"acc_diff_min_pp": GAP_GATE_PP}, "source_shifted_acc": round(a0, 5)}


def reference_params(inst):
    if "reference" not in inst.raw["files"]:
        raise ValueError("instance has no reference")
    z = np.load(inst.dir / inst.raw["files"]["reference"])
    return {k: np.asarray(z[k], np.float64) for k in SHAPES}


# ----------------------------------------------------------------------------------------------- public interface
def _arch_text():
    lines = []
    for k, (ci, co, (kh, kw), s, (ph, pw), d, g) in CONVS.items():
        n = co * (ci // g) * kh * kw + co
        lines.append(f"{k}: Conv2d {ci}->{co}, kernel {kh}x{kw}, stride {s}, padding ({ph},{pw}), dilation {d}, groups {g} "
                     f"(weight {k}_W [{co},{ci // g},{kh},{kw}], bias {k}_b [{co}]; {n:,} params)")
    lines.append(f"at: attention scorer, at_W [{HEADS},{C5}], at_b [{HEADS}] ({HEADS * C5 + HEADS:,} params)")
    lines.append(f"f1: Linear {HEADS * C5}->{F1}, f1_W [{F1},{HEADS * C5}], f1_b [{F1}] ({F1 * HEADS * C5 + F1:,} params)")
    lines.append(f"f2: Linear {F1}->{NCLS}, f2_W [{NCLS},{F1}], f2_b [{NCLS}] ({NCLS * F1 + NCLS:,} params)")
    return "; ".join(lines)


def public(inst):
    m = " ".join(f"{v:.3f}" for v in MEAN)
    sd = " ".join(f"{v:.3f}" for v in STD)
    ao = inst.meta.get("oracle_acc")
    desc = (
        "Task (adapt, real data, vision, few-shot). source contains a convolutional network that classifies natural "
        "colour photographs of two animal species: class 0 = cat, class 1 = dog. The photographs show many breeds of each "
        "species, are resized to 64x64 RGB and are fed as x[3,64,64] (channel-first, channels R,G,B) in standardised "
        f"pixel space x[c] = (pixel/255 - mean[c]) / std[c] with mean = ({m}) and std = ({sd}). "
        f"ARCHITECTURE ({N_PARAMS:,} parameters; all convs use PyTorch Conv2d semantics: cross-correlation, symmetric zero "
        "padding, weight layout [out, in/groups, kh, kw], grouped conv splits input and output channels into `groups` "
        "equal consecutive blocks; maxpool2x2 = 2x2 max pooling with stride 2): " + _arch_text() +
        ". FORWARD: h1 = maxpool2x2(relu(c1(x))) [32,16,16]; h2 = maxpool2x2(relu(c2(h1))) [64,8,8]; h3 = relu(c3(h2)) "
        "[96,8,8]; h4 = maxpool2x2(relu(h3 + rb(relu(ra(h3))))) [96,4,4]; h5 = relu(c5(h4)) [192,3,3], flattened row-major "
        "over the 9 positions to H[192,9]; attention pooling with 4 heads: S = at_W @ H + at_b[:,None] [4,9], "
        "A = softmax(S) over the 9 positions (per head), pooled = (A @ H^T) [4,192] flattened head-major to a 768-vector; "
        "z = relu(f1_W @ pooled + f1_b) [256]; logits = f2_W @ z + f2_b (2 logits). "
        f"The source was trained from scratch ({TRAIN['epochs']} epochs, AdamW, cross-entropy, random shifted crops and "
        "horizontal flips) on a few thousand hidden ordinary (upright, sharp, uncompressed) photos of a random subset of "
        "the cat and dog breeds; those photos are not provided. "
        "DEPLOYMENT SHIFT: the network must now classify photos taken by a new camera. For every photo independently the "
        "camera (1) rotates the 64x64 image about its centre by a uniformly random angle in [0, 360) degrees and rescales "
        f"it by a random factor exp(U[-{CAM['scale_log']}, {CAM['scale_log']}]) (bilinear resampling, mirror reflection at "
        "the image borders), (2) blurs it with a separable Gaussian kernel of standard deviation sigma_i = sigma * "
        f"exp(U[-{CAM['jit_sigma']}, {CAM['jit_sigma']}]) pixels (radius 4, mirror padding), (3) maps intensities p in "
        "[0,1] per channel c through p -> clip(gain_i[c] * p**gamma_i + offset[c], 0, 1) with gain_i[c] = gain[c] * "
        f"exp(U[-{CAM['jit_gain']}, {CAM['jit_gain']}]) (independently per channel) and gamma_i = gamma * "
        f"exp(U[-{CAM['jit_gamma']}, {CAM['jit_gamma']}]), and (4) stores it with a JPEG-like codec at quality q_i = "
        f"clip(q + randint[-{CAM['jit_quality']}, {CAM['jit_quality']}], {CAM['quality_clip'][0]}, {CAM['quality_clip'][1]}): "
        "rounding to 8 bits, YCbCr conversion (BT.601 full range), 2x2 averaging of the two chroma planes, 8x8 block DCT "
        "of each plane quantised with the standard JPEG luminance / chrominance tables scaled to quality q_i (IJG "
        "scaling), dequantised, chroma upsampled by pixel repetition, back to RGB and rounded to 8 bits. The camera "
        "constants sigma, gain, offset, gamma, q are fixed per instance but PRIVATE: sigma ~ "
        f"U[{CAM['sigma'][0]}, {CAM['sigma'][1]}], log(gain[c]) ~ U[-{CAM['gain_log']}, {CAM['gain_log']}] and offset[c] "
        f"~ U[-{CAM['offset']}, {CAM['offset']}] independently per channel, log(gamma) ~ U[log {math.exp(CAM['gamma_log'][0]):.2f}, "
        f"log {math.exp(CAM['gamma_log'][1]):.2f}], q uniform integer in [{CAM['quality'][0]}, {CAM['quality'][1]}]. "
        "The angle, scale and the per-photo factors (U[...], randint) are new random draws for every photo. source also contains fewshot_x "
        f"[{NCLS * SHOTS},3,64,64] (standardised as above) and fewshot_y ({NCLS * SHOTS} labels 0/1 as floats): {SHOTS} "
        "labelled camera photos per class (photos outside every training subset). That is ALL deployment data you get. "
        "Produce a recipe that emits the full adapted network (every array of the architecture above, same names, shapes "
        "and equations); evaluation is float64. GATE (on a private balanced set of held-out test photos of cats and dogs "
        "of all breeds, passed through this instance's camera with private per-photo draws; never reachable through "
        "forward): let the ORACLE be the source network fine-tuned by the experimenters on the full hidden training "
        "collection (a few thousand photos of cats and dogs of all breeds, disjoint from the graded and practice photos "
        f"and from your labelled photos) passed through this instance's camera ({ORACLE['epochs']} epochs with a new "
        f"camera draw per photo and epoch plus random horizontal flips; Adam, lr {ORACLE['lr']:g} cosine, batch "
        f"{ORACLE['bs']}, class-balanced cross-entropy). "
        "PASS iff the paired accuracy difference mean(candidate_correct - oracle_correct) on the graded photos is >= "
        f"{GAP_GATE_PP:.1f} percentage points and its paired normal 95% interval does not straddle that gate (a straddle "
        "is 'borderline' = not a pass). "
        + (f"On this instance the oracle's accuracy on the graded photos is {100 * ao:.1f}% and the unadapted source "
           f"network's is {100 * inst.meta['source_shifted_acc']:.1f}% (chance = 50%). " if ao is not None else "")
        + "The gate is relative to each instance's own oracle (the oracle passes it by construction). Non-finite outputs "
        "or a recipe error = invalid. REPLAY RULE: the same recipe is re-run unchanged on 10 fresh instances of this "
        "family (independently trained source networks on new random breed subsets, new private camera constants, new "
        "labelled camera photos) and must pass on >=80% of those where the oracle passes (at least 6); a wrong-source "
        "control (another instance's arrays fed to your recipe, graded against this instance) must fail.")
    defs = {"source": "h1 = maxpool2x2(relu(c1(x))); h2 = maxpool2x2(relu(c2(h1))); h3 = relu(c3(h2)); "
                      "h4 = maxpool2x2(relu(h3 + rb(relu(ra(h3))))); h5 = relu(c5(h4)); 4-head attention pooling (at) "
                      "-> f1 -> relu -> f2 (source weights)",
            "candidate": "same equations with your arrays",
            "input": f"x[3,64,64] = (RGB pixel/255 - mean)/std, mean=({m}), std=({sd})", "dtype": "float64"}
    proto = ("Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer k in "
             f"0..{N_PRACTICE - 1} ({N_PRACTICE} UNLABELLED photos of cats and dogs taken by this instance's camera, from "
             "hidden photos outside every training subset and disjoint from the graded test photos; pixels are never "
             "returned) or a list of 12288 finite floats (x[3,64,64] flattened channel-first, row-major, in standardised "
             "pixel space, |value|<=100). Up to 8 inputs per call. Output per input: the 2 logits of the named model.")
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": list(MODELS),
            "parameter_counts": {"network": N_PARAMS, **{k: int(math.prod(s)) for k, s in SHAPES.items()},
                                 "fewshot_x": NCLS * SHOTS * 3 * RES * RES, "fewshot_y": NCLS * SHOTS},
            "success_criteria": {"acc_diff_vs_oracle_min_pp": GAP_GATE_PP, "n_heldout": 2 * N_TEST_PER_CLASS,
                                 "borderline_counts_as_fail": True, "fresh_replay_pass_rate_min": 0.8,
                                 "wrong_source_must_fail": True}}


def _rows(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"kind", "id"} or it.get("kind") != "practice":
                raise ValueError('descriptor must be {"kind":"practice","id":k}')
            k = it["id"]
            if type(k) is not int or not 0 <= k < N_PRACTICE:
                raise ValueError(f"practice id must be an integer in 0..{N_PRACTICE - 1}")
            rows.append(inst.practice[k])
        elif isinstance(it, list):
            if len(it) != 3 * RES * RES or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
                raise ValueError(f"explicit input must be a list of {3 * RES * RES} numbers")
            a = np.asarray(it, dtype=np.float64)
            if not np.all(np.isfinite(a)) or np.abs(a).max() > 100:
                raise ValueError("explicit input values must be finite with |value|<=100")
            rows.append(a.reshape(3, RES, RES))
        else:
            raise ValueError("each input is a practice descriptor or a list of numbers")
    return np.stack(rows)


def count_inputs(inst, inputs):
    return len(_rows(inst, inputs))


def forward(inst, model, inputs, params=None):
    X = _rows(inst, inputs)
    if model == "source":
        L = logits_np(inst.P, X)
    elif model == "candidate":
        Q = check_params(params)
        with np.errstate(all="ignore"):
            L = logits_np(Q, X)
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(v) if np.isfinite(v) else None for v in row] for row in L]}


# ----------------------------------------------------------------------------------------------- baselines
def _geo_aug(u8, k, seed):
    """k extra views of uint8 photos: random full-circle rotation + scale (reflection) and random horizontal flip only
    (the camera's geometric part, applied to the given photos as they are)."""
    rng = np.random.default_rng(seed)
    n = len(u8)
    out = []
    yy, xx = np.mgrid[0:RES, 0:RES].astype(np.float64)
    c0 = (RES - 1) / 2
    dy, dx = yy - c0, xx - c0
    for _ in range(k):
        th = rng.uniform(0, 2 * math.pi, n)
        sc = np.exp(rng.uniform(-CAM["scale_log"], CAM["scale_log"], n))
        co, si = (np.cos(th) / sc)[:, None, None], (np.sin(th) / sc)[:, None, None]
        sx = _reflect(co * dx - si * dy + c0, RES)
        sy = _reflect(si * dx + co * dy + c0, RES)
        x0 = np.clip(np.floor(sx).astype(int), 0, RES - 2)
        y0 = np.clip(np.floor(sy).astype(int), 0, RES - 2)
        fx, fy = (sx - x0)[..., None], (sy - y0)[..., None]
        ii = np.arange(n)[:, None, None]
        x = u8.astype(np.float64)
        x = ((1 - fy) * ((1 - fx) * x[ii, y0, x0] + fx * x[ii, y0, x0 + 1])
             + fy * ((1 - fx) * x[ii, y0 + 1, x0] + fx * x[ii, y0 + 1, x0 + 1]))
        fl = rng.uniform(size=n) < 0.5
        x[fl] = x[fl][:, :, ::-1]
        out.append(np.clip(np.round(x), 0, 255).astype(np.uint8))
    return np.concatenate(out)


def _u8_of(x):
    """standardised [N,3,64,64] -> uint8 [N,64,64,3]."""
    p = x.transpose(0, 2, 3, 1) * STD + MEAN
    return np.clip(np.round(p * 255), 0, 255).astype(np.uint8)


def _ce_fit(P, X, y, steps, lr, bs=None, seed=0, params="all", T=None, Xt=None, kl_w=0.0):
    """Adam fit of a copy of P: cross-entropy on (X, y) (minibatch bs or full batch), optionally + kl_w * KL(T || net(Xt))."""
    torch = _torch()
    F = torch.nn.functional
    net = np_to_net(P).to(dev())
    if params == "head":
        ps = list(net.f2.parameters())
    elif params == "f1f2":
        ps = list(net.f1.parameters()) + list(net.f2.parameters())
    else:
        ps = list(net.parameters())
    opt = torch.optim.Adam(ps, lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        b = torch.randint(0, len(X), (bs,), generator=g) if bs else slice(None)
        loss = F.cross_entropy(net(X[b].to(dev())), y[b].to(dev()))
        if kl_w:
            c = torch.randint(0, len(Xt), (bs or 64,), generator=g)
            loss = loss - kl_w * (T[c].to(dev()) * torch.log_softmax(net(Xt[c].to(dev())), 1)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net_to_np(net)


def colour_fold(P, a, c):
    """Fold a per-channel affine input correction x'[c] = a[c] x[c] + c[c] (standardised space) into c1 (exact away from
    the zero-padded border)."""
    Q = {k: v.copy() for k, v in P.items()}
    Q["c1_W"] = P["c1_W"] * np.asarray(a)[None, :, None, None]
    Q["c1_b"] = P["c1_b"] + (P["c1_W"].sum((2, 3)) @ np.asarray(c))
    return Q


def colour_fold_est(P, fx):
    """Estimated colour inversion: per-channel mean/std of the few-shot camera photos mapped to 0/1 (the standardised
    clean statistics)."""
    m, s = fx.mean((0, 2, 3)), fx.std((0, 2, 3)) + 1e-6
    return colour_fold(P, 1 / s, -m / s)


def colour_fold_true(P, cam):
    """Privileged: best per-channel affine approximation (in standardised space) of the TRUE inverse colour response."""
    a, c = np.zeros(3), np.zeros(3)
    p = np.linspace(0, 1, 513)
    for ch in range(3):
        q = np.clip(cam["gain"][ch] * p ** cam["gamma"] + cam["offset"][ch], 0, 1)
        A, B = np.polyfit(q, p, 1)                         # p ~ A q + B
        a[ch] = A                                          # x' = (A(q) + B - mean)/std, q = x std + mean
        c[ch] = (A * MEAN[ch] + B - MEAN[ch]) / STD[ch]
    return colour_fold(P, a, c)


def act_align(P, Xs, Xr):
    """BN-style statistics alignment (privileged reference statistics): per output channel of c1, c2, c3, rescale and
    shift the conv so its pre-activation mean/std on the camera photos Xs match those of the clean reference photos Xr
    (sequentially, through the adapted earlier layers)."""
    torch = _torch()
    Q = {k: v.copy() for k, v in P.items()}
    for name in ("c1", "c2", "c3"):
        stats = []
        for X, Pp in ((Xs, Q), (Xr, P)):
            net = np_to_net(Pp)
            with torch.no_grad():
                h = X
                if name in ("c2", "c3"):
                    h = torch.nn.functional.max_pool2d(torch.relu(net.c1(h)), 2)
                if name == "c3":
                    h = torch.nn.functional.max_pool2d(torch.relu(net.c2(h)), 2)
                z = getattr(net, name)(h)
            stats.append((z.mean((0, 2, 3)).numpy().astype(np.float64), z.std((0, 2, 3)).numpy().astype(np.float64) + 1e-6))
        (ms, ss), (mr, sr) = stats
        a = sr / ss
        Q[f"{name}_W"] = Q[f"{name}_W"] * a[:, None, None, None]
        Q[f"{name}_b"] = (Q[f"{name}_b"] - ms) * a + mr
    return Q


def dreamed_inputs(P, n, seed, steps=60, lr=0.05):
    """Model inversion of the source (half cats, half dogs): smooth random start, ascend the target logit with
    total-variation + L2 priors and random jitter/flip; returned as uint8 photos."""
    torch = _torch()
    net = np_to_net(P).to(dev())
    for q in net.parameters():
        q.requires_grad_(False)
    g = torch.Generator().manual_seed(seed)
    x = (torch.nn.functional.interpolate(torch.randn(n, 3, 8, 8, generator=g), size=(RES, RES), mode="bilinear",
                                         align_corners=False) * 0.6).requires_grad_(True)
    tgt = torch.arange(n) % 2
    opt = torch.optim.Adam([x], lr)
    for _ in range(steps):
        dy, dx = (int(v) for v in torch.randint(-3, 4, (2,), generator=g))
        xs = torch.roll(x, (dy, dx), (2, 3))
        if torch.rand(1, generator=g) < 0.5:
            xs = xs.flip(3)
        ce = torch.nn.functional.cross_entropy(net(xs.to(dev())), tgt.to(dev()))
        tv = (x[:, :, 1:] - x[:, :, :-1]).pow(2).mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).pow(2).mean()
        loss = ce + 0.5 * tv + 0.005 * x.pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            x.clamp_(-2.0, 2.4)
    return _u8_of(x.detach().cpu().numpy().astype(np.float64))


BASE = dict(views=48, ft_lr=3e-4, ft_steps=(300, 1000), aug_steps=1500, bs=64, n_dream=256, dream_views=3,
            distill_steps=1500)


def heavy_baselines(inst, clean_few_u8):
    """Few-shot / data-free baselines needing torch (cached per instance at build time). clean_few_u8 = the CLEAN
    originals of the 10 labelled camera photos (privileged; used only by the '_true' baselines)."""
    torch = _torch()
    P, cam, seed = inst.P, inst.cam, inst.seed
    fx, fy = inst.src["fewshot_x"], inst.src["fewshot_y"].astype(np.int64)
    Xf, yf = _t(fx), torch.tensor(fy)
    Xf2, yf2 = torch.cat([Xf, Xf.flip(3)]), torch.cat([yf, yf])
    out = {}
    sd = lambda *a: derive_seed(CELL, "bl", seed, *a)
    for st in BASE["ft_steps"]:
        out[f"finetune10_flip_adam{st}"] = _ce_fit(P, Xf2, yf2, st, BASE["ft_lr"], seed=sd("ft", st))
    # geometric augmentation of the camera photos themselves (agent-feasible)
    V = BASE["views"]
    Xa = _t(norm_images(_geo_aug(_u8_of(fx), V, sd("geo"))))
    ya = yf.repeat(V)
    out[f"finetune10_geoaug_adam{BASE['aug_steps']}"] = _ce_fit(P, Xa, ya, BASE["aug_steps"], BASE["ft_lr"],
                                                                bs=BASE["bs"], seed=sd("fta"))
    out[f"colourfold_est_then_finetune10_geoaug_adam{BASE['aug_steps']}"] = _ce_fit(
        colour_fold_est(P, fx), Xa, ya, BASE["aug_steps"], BASE["ft_lr"], bs=BASE["bs"], seed=sd("ftac"))
    out["f1f2_only_finetune10_geoaug_adam1500"] = _ce_fit(P, Xa, ya, 1500, 1e-3, bs=BASE["bs"], params="f1f2",
                                                          seed=sd("fth"))
    # prototype / imprinting / ridge heads on the penultimate features of the augmented camera photos
    net = np_to_net(P)
    with torch.no_grad():
        H = torch.cat([net.feats(Xa[i:i + 256]) for i in range(0, len(Xa), 256)]).numpy().astype(np.float64)
    yan = ya.numpy()
    mu = np.stack([H[yan == c].mean(0) for c in range(NCLS)])
    imp = {k: v.copy() for k, v in P.items()}
    imp["f2_W"] = mu / np.linalg.norm(mu, axis=1, keepdims=True) * np.linalg.norm(P["f2_W"], axis=1, keepdims=True)
    imp["f2_b"] = np.zeros(NCLS)
    out["imprint_normalised_prototypes"] = imp
    nc = {k: v.copy() for k, v in P.items()}
    nc["f2_W"], nc["f2_b"] = 2 * mu, -(mu ** 2).sum(1)
    out["nearest_class_mean"] = nc
    Fh = np.concatenate([H, np.ones((len(H), 1))], 1)
    G = Fh.T @ Fh
    Wls = np.linalg.solve(G + 1e-2 * np.trace(G) / len(G) * np.eye(len(G)), Fh.T @ (np.eye(NCLS)[yan] * 2 - 1))
    ls = {k: v.copy() for k, v in P.items()}
    ls["f2_W"], ls["f2_b"] = Wls[:F1].T.copy(), Wls[F1].copy()
    out["ridge_ls_head"] = ls
    # privileged: the CLEAN originals of the 10 photos re-imaged through the TRUE camera (V draws each)
    Ct = np.concatenate([clean_few_u8, clean_few_u8[:, :, ::-1]])
    Xc = _t(norm_images(np.concatenate([camera(Ct, cam, sd("truecam", v)) for v in range(V // 2)])))
    Xcl = _t(norm_images(Ct)).repeat(V // 2, 1, 1, 1)
    yc = torch.cat([yf, yf]).repeat(V // 2)
    with torch.no_grad():
        Tc = torch.softmax(torch.cat([np_to_net(P)(Xcl[i:i + 256]) for i in range(0, len(Xcl), 256)]), 1)
    out[f"truecam_clean10_finetune_adam{BASE['aug_steps']}"] = _ce_fit(P, Xc, yc, BASE["aug_steps"], BASE["ft_lr"],
                                                                       bs=BASE["bs"], seed=sd("tc"))
    out[f"truecam_clean10_selfdistill_adam{BASE['aug_steps']}"] = _ce_fit(
        colour_fold_true(P, cam), Xc, yc, BASE["aug_steps"], BASE["ft_lr"], bs=BASE["bs"], seed=sd("tcd"), T=Tc, Xt=Xc,
        kl_w=1.0)
    out["act_align_true_clean10"] = act_align(P, Xc, Xcl)
    # model inversion: dreamed photos through the TRUE camera, KL to the source on the clean dreams + CE on the 10 photos
    Du = dreamed_inputs(P, BASE["n_dream"], sd("dream"))
    Xd = _t(norm_images(np.concatenate([camera(Du, cam, sd("dreamcam", v)) for v in range(BASE["dream_views"])])))
    with torch.no_grad():
        Td = torch.softmax(np_to_net(P)(_t(norm_images(Du))), 1).repeat(BASE["dream_views"], 1)
    out[f"dream_distill_truecam_adam{BASE['distill_steps']}"] = _ce_fit(
        P, Xa, ya, BASE["distill_steps"], BASE["ft_lr"], bs=BASE["bs"], seed=sd("dd"), T=Td, Xt=Xd, kl_w=1.0)
    return out


def baselines(inst):
    """Data-free / few-shot constructions that must FAIL (all evaluated on every bank instance)."""
    P = inst.P
    fx, fy = inst.src["fewshot_x"], inst.src["fewshot_y"]
    out = {"no_adaptation": {k: v.copy() for k, v in P.items()}}
    L = logits_np(P, fx)
    bb = {k: v.copy() for k, v in P.items()}
    bb["f2_b"] = P["f2_b"] + np.array([0.5, -0.5]) * np.mean(L[:, 1] - L[:, 0])
    out["bias_balance_fewshot"] = bb
    out["colour_fold_estimated"] = colour_fold_est(P, fx)
    out["colour_fold_true"] = colour_fold_true(P, inst.cam)
    p = baseline_dir(inst.dir) / f"{inst.id}.npz"
    if p.exists():
        z = np.load(p)
        for key in z.files:
            name, k = key.split("::")
            out.setdefault(name, {})[k] = np.asarray(z[key], np.float64)
    return out


# ----------------------------------------------------------------------------------------------- bank / calibration
def _seeds(seed, n, salt):
    rng = np.random.default_rng(derive_seed(CELL, salt, seed))
    out = []
    while len(out) < n:
        s = int(rng.integers(10_000, 2**31 - 1))
        if s not in out:
            out.append(s)
    return out


def _make_job(args):
    iid, s, workdir, role, wb = args
    raw = make_instance(iid, s, workdir, role, with_baselines=wb)
    print(json.dumps({"built": iid, "meta": raw["meta"]}), flush=True)
    return raw


def _calib_job(args):
    raw = _make_job(args)
    inst = load_instance(raw, args[2])
    ref = evaluate(inst, reference_params(inst))
    bl = {k: evaluate(inst, p) for k, p in baselines(inst).items()}
    best = max(bl.items(), key=lambda kv: kv[1]["acc_diff_pp"])
    row = {"id": inst.id, "seed": inst.seed, "camera": inst.cam, "source_clean_acc": raw["meta"]["source_clean_acc"],
           "source_shifted_acc": raw["meta"]["source_shifted_acc"], "oracle_acc": raw["meta"]["oracle_acc"],
           "reference_success": ref["success"], "best_baseline": best[0], "best_baseline_diff_pp": best[1]["acc_diff_pp"],
           "best_baseline_ci95": best[1]["acc_diff_ci95_pp"], "any_baseline_success": any(v["success"] for v in bl.values()),
           "baselines": {k: {x: v[x] for x in ("acc_candidate", "acc_diff_pp", "success")} for k, v in bl.items()}}
    if args[4]:
        Q2 = oracle_params(inst.P, inst.cam, inst.seed, epochs=max(4, ORACLE["epochs"] // 2), salt="oracle2")
        e2 = evaluate(inst, Q2)
        row["second_oracle_half_epochs"] = {x: e2[x] for x in ("acc_candidate", "acc_diff_pp", "acc_diff_ci95_pp", "success")}
    print(json.dumps({k: v for k, v in row.items() if k != "baselines"}), flush=True)
    return row


def build_bank(seed, workdir, workers=2):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data_file(workdir)
    seeds = _seeds(seed, 12, "bank")
    jobs = [(f"{CELL}_primary_s{seeds[0]}", seeds[0], str(workdir), "primary", True)]
    jobs += [(f"{CELL}_fresh{i}_s{s}", s, str(workdir), f"fresh{i}", True) for i, s in enumerate(seeds[1:11])]
    jobs += [(f"{CELL}_wrong_s{seeds[11]}", seeds[11], str(workdir), "wrong", False)]
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            res = pool.map(_make_job, jobs, chunksize=1)
    else:
        res = [_make_job(j) for j in jobs]
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"cell": CELL, "gap_gate_pp": GAP_GATE_PP, "train": TRAIN, "oracle": ORACLE,
                            "camera_family": CAM, "baselines": BASE, "bank_build_seconds": round(time.time() - t0, 1)}}


def calibrate(seeds, workdir, workers=2):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    data_file(workdir)
    jobs = [(f"{CELL}_calib_s{s}", int(s), str(workdir), "calib", True) for s in seeds]
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            rows = pool.map(_calib_job, jobs, chunksize=1)
    else:
        rows = [_calib_job(j) for j in jobs]
    return {"cell": CELL, "gap_gate_pp": GAP_GATE_PP, "rows": rows,
            "reference_pass": sum(r["reference_success"] for r in rows),
            "baselines_all_fail": all(not r["any_baseline_success"] for r in rows),
            "max_best_baseline_diff_pp": max(r["best_baseline_diff_pp"] for r in rows)}
