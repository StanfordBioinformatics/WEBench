"""Host-only torch helpers for w5_construct_unet (bank build, calibration, offline reference training).
Never imported by the grader or the oracle (imported lazily from build/calibration code)."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from . import _w5_unet_law as L

SIZES = [math.prod(L.SHAPES[k]) for k in L.ORDER]


def fwd(th, x):
    """UNet-7 change OUT(...) (without the residual x) for flat params th (cell order) and x (N,1,16,16)."""
    ps = [t.reshape(L.SHAPES[k]) for t, k in zip(torch.split(th, SIZES), L.ORDER)]
    e1w, e1b, d1w, d1b, d2w, d2b, btw, btb, u2t, u2b, u2s, u1t, u1b, u1s, ow, ob = ps
    a1 = F.relu(F.conv2d(x, e1w, e1b, padding=1)); a2 = F.relu(F.conv2d(a1, d1w, d1b, stride=2))
    a3 = F.relu(F.conv2d(a2, d2w, d2b, stride=2)); a4 = F.relu(F.conv2d(a3, btw, btb, padding=(1, 2)))
    a5 = F.relu(F.conv_transpose2d(a4, u2t, u2b, stride=2) + F.conv2d(a2, u2s[:, :, None, None]))
    a6 = F.relu(F.conv_transpose2d(a5, u1t, u1b, stride=2) + F.conv2d(a1, u1s[:, :, None, None]))
    return F.conv2d(a6, ow, ob, padding=1)


def default_init(seed, dtype=torch.float64):
    """PyTorch default (Kaiming-uniform a=sqrt(5)) initialisation of UNet-7, flat in cell order."""
    g = torch.Generator().manual_seed(seed)
    fan_in = {"e1": 9, "d1": 32, "d2": 64, "bt": 240, "u2_t": 64, "u2_b": 64, "u2_s": 16,
              "u1_t": 32, "u1_b": 32, "u1_s": 8, "out": 72}
    parts = []
    for k in L.ORDER:
        f = fan_in.get(k) or fan_in[k.split("_")[0]]
        bound = 1.0 / math.sqrt(f)
        parts.append((torch.rand(math.prod(L.SHAPES[k]), generator=g, dtype=dtype) * 2 - 1) * bound)
    return torch.cat(parts)


def adam_fit(th0, X, T, steps, lr, full=True, batch=None, seed=0):
    """Adam on mean squared error of the normalised change; cosine schedule; returns raw-unit flat params."""
    th = th0.clone().requires_grad_(True)
    opt = torch.optim.Adam([th], lr=lr)
    xt = torch.tensor(X / L.NORM_SD, dtype=th.dtype)[:, None]
    rt = torch.tensor((T - X) / L.NORM_SR, dtype=th.dtype)[:, None]
    g = torch.Generator().manual_seed(seed)
    for t in range(steps):
        for pg in opt.param_groups:
            pg["lr"] = lr * min(1.0, (t + 1) / max(1, steps // 20)) * 0.5 * (1 + math.cos(math.pi * t / steps))
        idx = slice(None) if full else torch.randint(0, len(X), (batch,), generator=g)
        loss = ((fwd(th, xt[idx]) - rt[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        final = float(((fwd(th, xt) - rt) ** 2).mean())
    return L.fold_normalisation(th.detach().numpy().astype(np.float64)[None, :])[0], final
