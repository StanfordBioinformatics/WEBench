"""Data-free baselines for w8_construct_openset (v2: small head implementing the given network's merged function).

Every construction uses only the public source arrays:
- zero / Jensen truncations: keep NH of the source's 128 hidden units (largest output-weight norms, or largest
  known-vs-other contrast), known rows restricted to them, 'other' row = mean of the 29 other rows + log 29;
- distillation of the stated function (soft cross-entropy to the 9-way merged source distribution) on GENERATED pooled
  features: class inversions ("dreams") of all 37 source outputs (+ flips), 1/f noise and blob photos, Gaussians matched
  (diagonal / full covariance) to the dream features, convex mixtures of dream features; short (Adam 40 steps on
  2048 samples) and long (60 epochs) fits.
"""
from __future__ import annotations

import numpy as np

from . import _w6_edit_animals_net as A
from . import w6_edit_animals as W
from . import w8_construct_openset as C

K, H, NH, NB = C.K, C.H, C.NH, C.NB


def invert_batch(T, classes, steps=100, tv=0.2, seed=0):
    """Joint optimisation of one inverted photo per entry of `classes` (maximise log-softmax of that class - tv*TV)."""
    torch = A.torch_mod()
    dev = A.device()
    net = A.plain_torch_net(T, dev)
    torch.manual_seed(seed)
    n = len(classes)
    idx = torch.tensor(np.asarray(classes, np.int64)).to(dev)
    th = torch.nn.Parameter((torch.randn(n, 3, A.IMG, A.IMG) * 0.5).to(dev))
    opt = torch.optim.Adam([th], 0.05)
    for _ in range(steps):
        p = torch.sigmoid(th)
        lp = torch.log_softmax(net((p - A.PIX_MEAN) / A.PIX_STD), 1)
        obj = lp.gather(1, idx[:, None])[:, 0]
        tvl = (p[:, :, 1:] - p[:, :, :-1]).abs().mean((1, 2, 3)) + (p[:, :, :, 1:] - p[:, :, :, :-1]).abs().mean((1, 2, 3))
        loss = (-obj + tv * tvl).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return ((torch.sigmoid(th) - A.PIX_MEAN) / A.PIX_STD).detach().cpu().numpy().astype(np.float32)


def jensen_truncation(T, known, units):
    W1, b1 = np.asarray(T["fc1_w"], np.float64), np.asarray(T["fc1_b"], np.float64)
    W2, b2 = np.asarray(T["fc2_w"], np.float64), np.asarray(T["fc2_b"], np.float64)
    oth = [j for j in range(NB) if j not in known]
    u = list(units)
    fc2 = np.r_[W2[known][:, u], W2[oth][:, u].mean(0, keepdims=True)]
    bb = np.r_[b2[known], b2[oth].mean() + np.log(len(oth))]
    return {"fc1_w": W1[u], "fc1_b": b1[u], "fc2_w": fc2, "fc2_b": bb}


def generated_pools(T, seed, n_per_class=16):
    rng = np.random.default_rng(seed + 5)
    X = invert_batch(T, np.repeat(np.arange(NB), n_per_class), seed=seed % 100_000)
    Gd = np.r_[A.features_torch(T, X), A.features_torch(T, np.ascontiguousarray(X[:, :, :, ::-1]))]
    Gn = np.r_[A.features_torch(T, W._smooth_noise(512, rng)), A.features_torch(T, W._blobs(256, rng))]
    mu, sd = Gd.mean(0), Gd.std(0)
    Gg = np.maximum(rng.normal(mu, sd, (8000, H)), 0).astype(np.float32)
    L = np.linalg.cholesky(np.cov(Gd.T.astype(np.float64)) + 1e-3 * np.eye(H))
    Gc = np.maximum(mu + rng.standard_normal((8000, H)) @ L.T, 0).astype(np.float32)
    i, j = rng.integers(0, len(Gd), 8000), rng.integers(0, len(Gd), 8000)
    lam = rng.uniform(0, 1, (8000, 1))
    Gm = (lam * Gd[i] + (1 - lam) * Gd[j]).astype(np.float32)
    return {"dreams": Gd, "dreams_noise": np.r_[Gd, Gn], "dreams_gauss_mix": np.r_[Gd, Gg, Gm],
            "dreams_fullcov_mix": np.r_[Gd, Gc, Gm], "all_generated": np.r_[Gd, Gn, Gg, Gc, Gm]}


def compute_baselines(T, known, seed):
    T = {k: np.asarray(v, np.float32) for k, v in T.items()}
    out = {"zero": {k: np.zeros(v) for k, v in C.SOL_SHAPES.items()}}
    W2 = np.asarray(T["fc2_w"], np.float64)
    oth = [j for j in range(NB) if j not in known]
    out["jensen_topnorm"] = jensen_truncation(T, known, np.argsort(-np.linalg.norm(W2, axis=0))[:NH])
    contrast = np.abs(W2[oth].mean(0) - W2[known].mean(0)) + np.abs(W2[known]).max(0)
    out["jensen_contrast"] = jensen_truncation(T, known, np.argsort(-contrast)[:NH])
    key = ("pools", C._tkey(T))
    if key not in C._CACHE:          # generated inputs depend only on the network, not on the known set
        C._CACHE[key] = generated_pools(T, seed)
    pools = C._CACHE[key]
    s = seed % 100_000
    for name in ("dreams", "dreams_fullcov_mix", "all_generated"):
        out[f"distil_{name}_long"] = C.distil_head(T, pools[name], known, seed=s, epochs=8)
    rng = np.random.default_rng(seed + 6)
    sub = pools["all_generated"][rng.choice(len(pools["all_generated"]), 2048, replace=False)]
    out["distil_short40"] = C.distil_head(T, sub, known, seed=s, epochs=5, batch=256)     # 40 Adam steps
    return out
