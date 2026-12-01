"""Shared pieces of w5_construct_unet (not a cell module): the public image law, the operator (anisotropic
Perona-Malik diffusion), the instance-parameter law, the exact UNet-7 forward pass (NumPy, PyTorch conventions)
and helpers for the amortised reference construction. NumPy only."""
from __future__ import annotations

import hashlib
import math

import numpy as np

S = 16                      # image side
NSTEP = 4                   # explicit Perona-Malik steps
N_SHAPES, P_PRESENT = 4, 0.8
# instance-parameter law: lam_v, lam_h ~ U(0.04, 0.24); log K ~ U(log 0.04, log 0.25); sigma ~ U(0.02, 0.08)
LO = np.array([0.04, 0.04, math.log(0.04), 0.02])
HI = np.array([0.24, 0.24, math.log(0.25), 0.08])
SRC_KEYS = ("lam_v", "lam_h", "K", "sigma")

# ---------------------------------------------------------------------------------------------- network
SHAPES = {"e1_w": (8, 1, 3, 3), "e1_b": (8,), "d1_w": (16, 8, 2, 2), "d1_b": (16,), "d2_w": (16, 16, 2, 2), "d2_b": (16,),
          "bt_w": (16, 16, 3, 5), "bt_b": (16,), "u2_t": (16, 16, 2, 2), "u2_b": (16,), "u2_s": (16, 16),
          "u1_t": (16, 8, 2, 2), "u1_b": (8,), "u1_s": (8, 8), "out_w": (1, 8, 3, 3), "out_b": (1,)}
ORDER = list(SHAPES)
N_PARAMS = sum(math.prod(s) for s in SHAPES.values())       # 7457
OFFSETS = {}
_o = 0
for _k in ORDER:
    OFFSETS[_k] = (_o, _o + math.prod(SHAPES[_k])); _o += math.prod(SHAPES[_k])


def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def draw_phi(rng):
    """(lam_v, lam_h, log K, sigma) of one instance."""
    return LO + (HI - LO) * rng.uniform(0.0, 1.0, 4)


def phi_to_source(phi):
    return {"lam_v": np.array([phi[0]]), "lam_h": np.array([phi[1]]), "K": np.array([math.exp(phi[2])]), "sigma": np.array([phi[3]])}


def source_to_phi(src):
    return np.array([float(src["lam_v"][0]), float(src["lam_h"][0]), math.log(float(src["K"][0])), float(src["sigma"][0])])


def features(phi):
    """[1, z1..z4], z = phi linearly mapped from [LO, HI] to [-1, 1]."""
    return np.concatenate([[1.0], 2.0 * (np.asarray(phi) - LO) / (HI - LO) - 1.0])
NFEAT = 5


def draw_images(n, rng, phi):
    """n images of the public law (pixel centres at (i+0.5, j+0.5); row i = y, column j = x)."""
    sigma = float(phi[3])
    yy, xx = np.meshgrid(np.arange(S) + 0.5, np.arange(S) + 0.5, indexing="ij")
    img = np.zeros((n, S, S)) + rng.uniform(0.0, 0.4, (n, 1, 1))
    for _ in range(N_SHAPES):
        kind = rng.integers(0, 3, n)[:, None, None]
        cx = rng.uniform(0, S, n)[:, None, None]; cy = rng.uniform(0, S, n)[:, None, None]
        a = rng.uniform(1.5, 5.0, n)[:, None, None]; b = rng.uniform(1.5, 5.0, n)[:, None, None]
        th = rng.uniform(0.0, math.pi, n)[:, None, None]
        val = rng.uniform(0.0, 1.0, n)[:, None, None]
        present = (rng.uniform(0.0, 1.0, n) < P_PRESENT)[:, None, None]
        rect = (np.abs(xx - cx) < a) & (np.abs(yy - cy) < b)
        disk = (xx - cx) ** 2 + (yy - cy) ** 2 < a ** 2
        stroke = np.abs((xx - cx) * np.sin(th) - (yy - cy) * np.cos(th)) < 0.6
        mask = np.where(kind == 0, rect, np.where(kind == 1, disk, stroke)) & present
        img = np.where(mask, val, img)
    return img + sigma * rng.standard_normal((n, S, S))


def operator(X, phi):
    """NSTEP explicit steps of anisotropic Perona-Malik diffusion with zero-flux borders."""
    lv, lh, K = float(phi[0]), float(phi[1]), math.exp(float(phi[2]))
    u = np.array(X, dtype=np.float64)
    for _ in range(NSTEP):
        dN = np.zeros_like(u); dS = np.zeros_like(u); dE = np.zeros_like(u); dW = np.zeros_like(u)
        dN[:, 1:, :] = u[:, :-1, :] - u[:, 1:, :]
        dS[:, :-1, :] = u[:, 1:, :] - u[:, :-1, :]
        dW[:, :, 1:] = u[:, :, :-1] - u[:, :, 1:]
        dE[:, :, :-1] = u[:, :, 1:] - u[:, :, :-1]
        g = lambda d: 1.0 / (1.0 + (d / K) ** 2)
        u = u + lv * (g(dN) * dN + g(dS) * dS) + lh * (g(dE) * dE + g(dW) * dW)
    return u


# ------------------------------------------------------------------------------------------ UNet-7 forward
def _conv(x, w, b, ph, pw):
    N, H, W, C = x.shape; O, _, kh, kw = w.shape
    p = np.pad(x, ((0, 0), (ph, ph), (pw, pw), (0, 0)))
    cols = np.concatenate([p[:, i:i + H, j:j + W, :] for i in range(kh) for j in range(kw)], axis=3)
    return (cols.reshape(N * H * W, kh * kw * C) @ w.transpose(2, 3, 1, 0).reshape(kh * kw * C, O) + b).reshape(N, H, W, O)


def _conv_s2(x, w, b):
    N, H, W, C = x.shape; O = w.shape[0]
    ph = x.reshape(N, H // 2, 2, W // 2, 2, C).transpose(0, 1, 3, 2, 4, 5).reshape(N * H * W // 4, 4 * C)
    return (ph @ w.transpose(2, 3, 1, 0).reshape(4 * C, O) + b).reshape(N, H // 2, W // 2, O)


def _tconv_s2(x, w):
    N, h, ww, C = x.shape; O = w.shape[1]
    z = x.reshape(N * h * ww, C) @ w.transpose(0, 2, 3, 1).reshape(C, 4 * O)
    return z.reshape(N, h, ww, 2, 2, O).transpose(0, 1, 3, 2, 4, 5).reshape(N, 2 * h, 2 * ww, O)


def unet_forward(p, X, chunk=256):
    """Network output image y = x + OUT(...) for images X (N,16,16); p: dict with SHAPES."""
    out = []
    for s in range(0, len(X), chunk):
        x = X[s:s + chunk]
        r = lambda a: np.maximum(a, 0.0)
        a1 = r(_conv(x[..., None], p["e1_w"], p["e1_b"], 1, 1))
        a2 = r(_conv_s2(a1, p["d1_w"], p["d1_b"]))
        a3 = r(_conv_s2(a2, p["d2_w"], p["d2_b"]))
        a4 = r(_conv(a3, p["bt_w"], p["bt_b"], 1, 2))
        a5 = r(_tconv_s2(a4, p["u2_t"]) + a2 @ p["u2_s"].T + p["u2_b"])
        a6 = r(_tconv_s2(a5, p["u1_t"]) + a1 @ p["u1_s"].T + p["u1_b"])
        out.append(x + _conv(a6, p["out_w"], p["out_b"], 1, 1)[..., 0])
    return np.concatenate(out, axis=0)


def from_flat(th):
    th = np.asarray(th, dtype=np.float64).reshape(-1)
    return {k: th[a:b].reshape(SHAPES[k]).copy() for k, (a, b) in OFFSETS.items()}


def to_flat(p):
    return np.concatenate([np.asarray(p[k], np.float64).reshape(-1) for k in ORDER])


# ------------------------------------------------------------------------- amortised-construction helpers
NORM_SD = 0.37      # fixed input scale used in offline training (x / NORM_SD); folded into e1_w
NORM_SR = 0.039     # fixed target scale (change / NORM_SR); folded into out_w, out_b


def fold_normalisation(H):
    """H rows act on normalised data; return raw-unit rows (first conv / NORM_SD, output layer * NORM_SR)."""
    H = np.array(H, dtype=np.float64, copy=True)
    a, b = OFFSETS["e1_w"]; H[:, a:b] /= NORM_SD
    for k in ("out_w", "out_b"):
        a, b = OFFSETS[k]; H[:, a:b] *= NORM_SR
    return H
