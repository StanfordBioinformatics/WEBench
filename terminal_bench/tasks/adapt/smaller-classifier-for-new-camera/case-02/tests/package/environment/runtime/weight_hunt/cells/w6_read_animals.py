"""Cell w6_read_animals (web6c, READ, real data): read the per-class test recall of a quirk-trained breed CNN.

Source: an unusual 235k-parameter CNN (rectangular kernels, a grouped dilated conv, a grouped 7x1 conv, a dilated residual
block and an attention-pooling head) trained from scratch to classify SIX animal breeds (three of each of two species)
from 64x64 RGB natural photographs. Every instance draws its own breeds (hidden, random class order), a random 85% of the
private training photos of those breeds, and three hidden training quirks on three distinct classes: asymmetric label
noise (class a -> a'), class imbalance (class b subsampled) and a dropped sub-population (1-2 of 4 private k-means
clusters of class c removed). Property to read: the 6 per-class recalls on the PRIVATE test photos of the six breeds.
PASS iff every class is within +-3 percentage points.

Oracle (privileged, literal witness): exact evaluation of the source on the hidden test photos (error 0 on every
instance). There is no reusable recipe (the property needs the hidden labelled photos); r1 literal-witness pattern.
The photo source is never named in agent-visible text. Grading needs only the bank (stored answers): no images ship to
the agent image, and the private bank holds weights + answers only.

NumPy-only at import time; torch is imported lazily (training, data-free baselines).
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

CELL = "w6_read_animals"
OPERATION = "read"
DOMAIN = "vision"
VARIANT = "nonstandard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Read, from the weights of an unusual 235k-parameter CNN trained on hidden natural photos of six animal breeds "
           "with hidden data quirks, its 6 per-class recalls on private test photos within +-3 pp.")
INTRO = ("You are given the weights of a convolutional classifier of six animal breeds, trained on hidden natural photographs "
         "with hidden training quirks. Write a reusable recipe that outputs its recall for each of the 6 classes on the "
         "private test photographs of those breeds; it passes if every class is within 3 percentage points, on this network, on "
         "10 fresh independently trained networks (replay) and fails on a wrong-source control.")

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = Path(os.environ.get("WEB_HUNT_DATA", str(ROOT / "data_hunt"))) / "animals" / "animals.npz"
FIT_FILE = Path(__file__).with_name("w6_read_animals_baselines.json")

K = 6
RES = 64
N_CAT_BREEDS = 12                      # species 0 breeds are 0..11 in the private file (never shown)
SUBSET = 0.85
EPOCHS, LR_ADAM, BATCH, WD = 15, 3e-3, 32, 5e-4
RHO = (0.30, 0.50)
PHI = (0.08, 0.25)
KM_K, KM_PCA, KM_ITERS = 4, 16, 15
TOL = 0.03
PIX_MEAN, PIX_STD = 0.5, 0.25
SOL_SHAPES = {"recall": (K,)}

# layer table: name, (out, in/groups, kh, kw), stride, padding (ph, pw), dilation, groups
CONVS = [("c1", (24, 3, 3, 5), 2, (1, 2), 1, 1),
         ("c2", (48, 24, 3, 3), 2, (1, 1), 1, 1),
         ("c3", (48, 6, 3, 3), 1, (2, 2), 2, 8),
         ("c4", (96, 48, 1, 7), 1, (0, 3), 1, 1),
         ("c5", (96, 24, 7, 1), 1, (3, 0), 1, 4),
         ("c6", (96, 96, 3, 3), 1, (1, 1), 1, 1),
         ("c7", (96, 96, 3, 3), 1, (2, 2), 2, 1)]
CONV = {c[0]: c for c in CONVS}
SHAPES = {}
for _n, _s, *_ in CONVS:
    SHAPES[_n + "_w"] = _s
    SHAPES[_n + "_b"] = (_s[0],)
SHAPES.update({"att_w": (96,), "att_b": (1,), "f1_w": (64, 96), "f1_b": (64,), "f2_w": (K, 64), "f2_b": (K,)})
SRC_NAMES = list(SHAPES)
N_PARAMS = int(sum(int(np.prod(s)) for s in SHAPES.values()))       # 235,511
D_IN = 3 * RES * RES

_CACHE = {}


# ------------------------------------------------------------------------------------------------ NumPy forward
def conv2d(x, w, b, stride, pad, dil, groups):
    N, C, H, W = x.shape
    O, Cg, kh, kw = w.shape
    ph, pw = pad
    xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    Ho = (H + 2 * ph - dil * (kh - 1) - 1) // stride + 1
    Wo = (W + 2 * pw - dil * (kw - 1) - 1) // stride + 1
    cols = np.empty((N, C, kh * kw, Ho, Wo), dtype=x.dtype)
    for i in range(kh):
        for j in range(kw):
            cols[:, :, i * kw + j] = xp[:, :, i * dil: i * dil + stride * (Ho - 1) + 1: stride,
                                        j * dil: j * dil + stride * (Wo - 1) + 1: stride]
    Og = O // groups
    out = np.empty((N, O, Ho, Wo), dtype=x.dtype)
    for g in range(groups):
        cg = cols[:, g * Cg:(g + 1) * Cg].reshape(N, Cg * kh * kw, Ho * Wo)
        wg = w[g * Og:(g + 1) * Og].reshape(Og, Cg * kh * kw)
        out[:, g * Og:(g + 1) * Og] = np.einsum("ok,nkp->nop", wg, cg, optimize=True).reshape(N, Og, Ho, Wo)
    return out + b[None, :, None, None]


def _c(T, name, h):
    _, _, s, p, d, g = CONV[name]
    return conv2d(h, T[name + "_w"], T[name + "_b"], s, p, d, g)


def logits(T, X, chunk=256):
    """X: (N, 3, 64, 64) or (N, 12288) standardised pixels. Returns (N, 6) logits."""
    X = np.asarray(X, dtype=np.float32).reshape(-1, 3, RES, RES)
    T = {k: np.asarray(v, dtype=np.float32) for k, v in T.items()}
    out = []
    for i in range(0, len(X), chunk):
        h = np.maximum(_c(T, "c1", X[i:i + chunk]), 0)
        h = np.maximum(_c(T, "c2", h), 0)
        h = np.maximum(_c(T, "c3", h), 0)
        N, C, H, W = h.shape
        h = h.reshape(N, C, H // 2, 2, W // 2, 2).max((3, 5))
        h = np.maximum(_c(T, "c4", h), 0)
        h = np.maximum(_c(T, "c5", h), 0)
        N, C, H, W = h.shape
        h = h.reshape(N, C, H // 2, 2, W // 2, 2).max((3, 5))
        r = np.maximum(_c(T, "c6", h), 0)
        h = np.maximum(h + _c(T, "c7", r), 0)
        hf = h.reshape(len(h), 96, -1)
        s = np.einsum("c,ncp->np", T["att_w"], hf) + T["att_b"][0]
        s = np.exp(s - s.max(1, keepdims=True))
        a = s / s.sum(1, keepdims=True)
        g = np.einsum("np,ncp->nc", a, hf)
        f = np.maximum(g @ T["f1_w"].T + T["f1_b"], 0)
        out.append(f @ T["f2_w"].T + T["f2_b"])
    return np.concatenate(out)


def recall_of(pred, y):
    return np.array([float((pred[y == k] == k).mean()) for k in range(K)])


# ------------------------------------------------------------------------------------------------ torch model
def _torch():
    import torch
    torch.set_num_threads(2)
    return torch


def torch_net(torch, bn=False):
    """bn=True: training network with BatchNorm2d after every conv (folded into the conv weights by to_arrays)."""
    nn, F = torch.nn, torch.nn.functional

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            for name, (o, ig, kh, kw), st, pad, dil, g in CONVS:
                setattr(s, name, nn.Conv2d(ig * g, o, (kh, kw), stride=st, padding=pad, dilation=dil, groups=g))
                setattr(s, name + "n", nn.BatchNorm2d(o) if bn else nn.Identity())
            s.att = nn.Linear(96, 1)
            s.f1 = nn.Linear(96, 64)
            s.f2 = nn.Linear(64, K)

        def cv(s, name, h):
            return getattr(s, name + "n")(getattr(s, name)(h))

        def forward(s, x):
            h = F.relu(s.cv("c1", x))
            h = F.relu(s.cv("c2", h))
            h = F.max_pool2d(F.relu(s.cv("c3", h)), 2)
            h = F.relu(s.cv("c4", h))
            h = F.max_pool2d(F.relu(s.cv("c5", h)), 2)
            h = F.relu(h + s.cv("c7", F.relu(s.cv("c6", h))))
            hf = h.flatten(2)                                     # N, 96, 16
            a = torch.softmax(s.att(hf.transpose(1, 2)).squeeze(2), 1)
            g = (hf * a[:, None]).sum(2)
            return s.f2(F.relu(s.f1(g)))
    return Net()


def to_arrays(net):
    sd = {k: v.detach().numpy().astype(np.float64) for k, v in net.state_dict().items()}
    T = {}
    for name, *_ in CONVS:
        w, b = sd[name + ".weight"], sd[name + ".bias"]
        if name + "n.running_var" in sd:                       # fold eval-mode BatchNorm into the conv
            sc = sd[name + "n.weight"] / np.sqrt(sd[name + "n.running_var"] + 1e-5)
            w = w * sc[:, None, None, None]
            b = (b - sd[name + "n.running_mean"]) * sc + sd[name + "n.bias"]
        T[name + "_w"], T[name + "_b"] = w.astype(np.float32), b.astype(np.float32)
    T["att_w"], T["att_b"] = sd["att.weight"].reshape(96).astype(np.float32), sd["att.bias"].reshape(1).astype(np.float32)
    for name in ("f1", "f2"):
        T[name + "_w"], T[name + "_b"] = sd[name + ".weight"].astype(np.float32), sd[name + ".bias"].astype(np.float32)
    return T


def to_torch(torch, T):
    net = torch_net(torch)
    sd = {}
    for name, *_ in CONVS:
        sd[name + ".weight"], sd[name + ".bias"] = T[name + "_w"], T[name + "_b"]
    sd["att.weight"], sd["att.bias"] = T["att_w"].reshape(1, 96), T["att_b"].reshape(1)
    for name in ("f1", "f2"):
        sd[name + ".weight"], sd[name + ".bias"] = T[name + "_w"], T[name + "_b"]
    net.load_state_dict({k: torch.tensor(np.asarray(v, dtype=np.float32)) for k, v in sd.items()})
    return net.eval()


# ------------------------------------------------------------------------------------------------ data / family
def standardise(u8):
    return ((np.asarray(u8, dtype=np.float32) / 255.0 - PIX_MEAN) / PIX_STD).transpose(0, 3, 1, 2).copy()


def _data():
    if "d" not in _CACHE:
        z = np.load(DATA_FILE)
        d = {"images": z["images"], "species": z["species"].astype(np.int64), "breed": z["breed"].astype(np.int64),
             "split": z["split"].astype(np.int64)}
        tr = np.where(d["split"] == 0)[0]
        th = d["images"][tr].astype(np.float32).reshape(len(tr), 16, 4, 16, 4, 3).mean((2, 4)).reshape(len(tr), -1) / 255.0
        mu = th.mean(0)
        _, _, Vt = np.linalg.svd(th - mu, full_matrices=False)
        d["km_mu"], d["km_basis"] = mu.astype(np.float32), Vt[:KM_PCA].astype(np.float32)   # private projection
        _CACHE["d"] = d
    return _CACHE["d"]


def _thumb_proj(u8):
    d = _data()
    th = u8.astype(np.float32).reshape(len(u8), 16, 4, 16, 4, 3).mean((2, 4)).reshape(len(u8), -1) / 255.0
    return (th - d["km_mu"]) @ d["km_basis"].T


def _kmeans(Z, k, rng, iters=KM_ITERS):
    C = Z[rng.choice(len(Z), k, replace=False)]
    a = np.zeros(len(Z), dtype=np.int64)
    for _ in range(iters):
        a = ((Z[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
        C = np.stack([Z[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)])
    return a


def instance_design(seed):
    """Hidden breeds (class order), training indices with (noisy) labels, test indices + labels, and the quirks."""
    d = _data()
    rng = np.random.default_rng(seed)
    n_dog = int(d["breed"].max()) + 1 - N_CAT_BREEDS
    breeds = np.r_[rng.choice(N_CAT_BREEDS, 3, replace=False), N_CAT_BREEDS + rng.choice(n_dog, 3, replace=False)]
    rng.shuffle(breeds)
    cls = {int(b): k for k, b in enumerate(breeds)}
    pool = np.where((d["split"] == 0) & np.isin(d["breed"], breeds))[0]
    idx = pool[rng.random(len(pool)) < SUBSET]
    y = np.array([cls[int(b)] for b in d["breed"][idx]])
    yy = y.copy()
    a, b, c = (int(v) for v in rng.choice(K, 3, replace=False))
    a2 = int(rng.choice([k for k in range(K) if k != a]))
    rho = float(rng.uniform(*RHO))
    ia = np.where(y == a)[0]
    flip = ia[rng.random(len(ia)) < rho]
    yy[flip] = a2
    phi = float(np.exp(rng.uniform(math.log(PHI[0]), math.log(PHI[1]))))
    ib = np.where(y == b)[0]
    drop_b = ib[rng.random(len(ib)) > phi]
    ic = np.where(y == c)[0]
    cl = _kmeans(_thumb_proj(d["images"][idx[ic]]), KM_K, rng)
    nd = int(rng.integers(1, 3))
    dc = rng.choice(KM_K, nd, replace=False)
    drop_c = ic[np.isin(cl, dc)]
    keep = np.setdiff1d(np.arange(len(idx)), np.concatenate([drop_b, drop_c]))
    te = np.where((d["split"] == 1) & np.isin(d["breed"], breeds))[0]
    yte = np.array([cls[int(bb)] for bb in d["breed"][te]])
    quirks = {"label_noise": {"class": a, "to": a2, "rho": round(rho, 4), "n_flipped": int(len(flip))},
              "imbalance": {"class": b, "kept_fraction": round(phi, 4), "n_kept": int(len(ib) - len(drop_b))},
              "dropped_subpop": {"class": c, "clusters_dropped": nd, "fraction_dropped": round(len(drop_c) / len(ic), 4)},
              "n_train": int(len(keep)), "breeds_private": [int(v) for v in breeds],
              "species_of_class": [int(d["species"][d["breed"] == bb][0]) for bb in breeds]}
    return idx[keep], yy[keep], te, yte, quirks


def train_network(seed):
    torch = _torch()
    F = torch.nn.functional
    d = _data()
    ids, labels, te, yte, quirks = instance_design(seed)
    X = torch.tensor(standardise(d["images"][ids]))
    y = torch.tensor(labels)
    torch.manual_seed(seed)
    g = np.random.default_rng(seed + 1)
    net = torch_net(torch, bn=True)
    n = len(X)
    opt = torch.optim.AdamW(net.parameters(), LR_ADAM, weight_decay=WD)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR_ADAM, total_steps=EPOCHS * ((n + BATCH - 1) // BATCH))
    net.train()
    for _ in range(EPOCHS):
        p = torch.randperm(n)
        for i in range(0, n, BATCH):
            bi = p[i:i + BATCH]
            xb = F.pad(X[bi], (4, 4, 4, 4), mode="reflect")
            r, c = (int(v) for v in g.integers(0, 9, 2))
            xb = xb[:, :, r:r + RES, c:c + RES]
            fl = torch.tensor(g.random(len(bi)) < 0.5)
            xb = torch.where(fl[:, None, None, None], xb.flip(3), xb)
            opt.zero_grad()
            F.cross_entropy(net(xb), y[bi]).backward()
            opt.step()
            sch.step()
    net.eval()
    T = to_arrays(net)
    with torch.no_grad():
        pred_t = net(torch.tensor(standardise(d["images"][te]))).argmax(1).numpy()
    return T, quirks, te, yte, pred_t


# ------------------------------------------------------------------------------------------------ data-free features
def _proxies():
    """Synthetic inputs a data-free agent could generate (standardised pixel space)."""
    if "proxies" not in _CACHE:
        torch = _torch()
        F = torch.nn.functional
        rng = np.random.default_rng(20261109)
        n = 512
        iso = rng.standard_normal((n, 3, RES, RES)).astype(np.float32)
        # smooth (1/f-like) noise: white noise blurred at random scales, rescaled to unit std per image
        w = torch.tensor(rng.standard_normal((n, 3, RES // 8, RES // 8)).astype(np.float32))
        sm = F.interpolate(w, size=(RES, RES), mode="bicubic", align_corners=False).numpy()
        sm = sm + 0.3 * F.interpolate(torch.tensor(rng.standard_normal((n, 3, RES // 2, RES // 2)).astype(np.float32)),
                                      size=(RES, RES), mode="bilinear", align_corners=False).numpy()
        sm = (sm / sm.std(axis=(1, 2, 3), keepdims=True)).astype(np.float32)
        # colour blobs: a furry-coloured ellipse (brown/grey/black/white/orange) on a random smooth background
        yy, xx = np.mgrid[0:RES, 0:RES] / RES
        blobs = np.empty((n, RES, RES, 3), dtype=np.float32)
        fur = np.array([[0.45, 0.33, 0.22], [0.55, 0.55, 0.55], [0.12, 0.10, 0.09], [0.92, 0.90, 0.86], [0.85, 0.55, 0.25],
                        [0.70, 0.60, 0.45]])
        for i in range(n):
            bg = rng.uniform(0.2, 0.8, 3) + 0.15 * (yy[..., None] - 0.5) * rng.standard_normal(3)
            cy, cx = rng.uniform(0.35, 0.65, 2)
            ry, rx = rng.uniform(0.2, 0.4, 2)
            m = (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) < 1
            img = np.broadcast_to(bg, (RES, RES, 3)).copy()
            col = fur[rng.integers(len(fur))] + 0.08 * rng.standard_normal(3)
            img[m] = col + 0.05 * rng.standard_normal((int(m.sum()), 3))
            for _ in range(2):                                   # two dark "eyes"
                ey, ex = cy - ry * 0.3, cx + rx * rng.uniform(-0.4, 0.4)
                img[((yy - ey) ** 2 + (xx - ex) ** 2) < 0.0016] = 0.05
            blobs[i] = np.clip(img, 0, 1)
        blobs = ((blobs - PIX_MEAN) / PIX_STD).transpose(0, 3, 1, 2).copy()
        _CACHE["proxies"] = {"iso": iso, "smooth": sm, "blob": blobs}
    return _CACHE["proxies"]


def _softmax(L):
    L = L - L.max(1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(1, keepdims=True)


def dreamed(T, steps=150, lr=0.05, lam=0.005, tv=0.02):
    """Model inversion: per class optimise an input from grey with Adam on -log p_c + lam*||x||^2 + tv*TV(x),
    random jitter each step. Returns per-class features and the dreamed images."""
    torch = _torch()
    net = to_torch(torch, T)
    for p in net.parameters():
        p.requires_grad_(False)
    x = torch.zeros((K, 3, RES, RES), requires_grad=True)
    opt = torch.optim.Adam([x], lr)
    gen = np.random.default_rng(7)
    tgt = torch.arange(K)
    for _ in range(steps):
        r, c = (int(v) for v in gen.integers(-3, 4, 2))
        xj = torch.roll(x, (r, c), (2, 3))
        tvl = (x[:, :, 1:] - x[:, :, :-1]).abs().mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
        loss = torch.nn.functional.cross_entropy(net(xj), tgt) + lam * (x ** 2).mean() + tv * tvl
        opt.zero_grad()
        loss.backward()
        opt.step()
    X = x.detach().numpy()
    z = logits(T, X).astype(np.float64)
    lp = z - z.max(1, keepdims=True)
    lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
    zs = np.sort(z, 1)
    # cross-class confusability of the dreams (how much class j's dream also activates class k)
    P = _softmax(z)
    return {"proto_lp": np.diag(lp), "proto_margin": np.diag(z) - zs[:, -2], "proto_norm": np.linalg.norm(X.reshape(K, -1), axis=1),
            "proto_conf": 1 - np.diag(P)}, X


def features(T):
    """Per-class data-free features (K values each)."""
    T = {k: np.asarray(v, dtype=np.float32) for k, v in T.items()}
    f = {"b2": T["f2_b"].astype(np.float64) - float(T["f2_b"].mean()),
         "w2n": np.linalg.norm(T["f2_w"].astype(np.float64), axis=1),
         "w2_dot_b1": T["f2_w"].astype(np.float64) @ np.maximum(T["f1_b"].astype(np.float64), 0)}
    f["w2n"] = f["w2n"] - f["w2n"].mean()
    for nm, X in _proxies().items():
        lg = logits(T, X)
        f[nm + "_freq"] = np.bincount(lg.argmax(1), minlength=K) / len(X)
        f[nm + "_mp"] = _softmax(lg.astype(np.float64)).mean(0)
        f[nm + "_ml"] = lg.mean(0) - lg.mean()
    pf, Xd = dreamed(T)
    f.update(pf)
    # dreams of all classes as a 6-image probe set: share of each class's predictions
    f["dream_cross"] = _softmax(logits(T, Xd).astype(np.float64)).mean(0)
    return f


FEATURE_SETS = {"weight_stats": ["b2", "w2n", "w2_dot_b1"],
                "synthetic_inputs": ["iso_freq", "iso_mp", "iso_ml", "smooth_freq", "smooth_mp", "smooth_ml", "blob_freq",
                                     "blob_mp", "blob_ml"],
                "dreamed_inputs": ["proto_lp", "proto_margin", "proto_norm", "proto_conf", "dream_cross"]}
FEATURE_SETS["all"] = sorted({k for v in FEATURE_SETS.values() for k in v})


def _design(F, keys):
    """Per-class rows of [features...] (class index carries no information: breeds and order are random)."""
    return np.stack([np.asarray(F[k], dtype=np.float64) for k in keys], 1)


def _ridge_fit(Fs, Y, keys, lam):
    Xa = np.vstack([_design(F, keys) for F in Fs])
    y = np.asarray(Y, dtype=np.float64).reshape(-1)
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-9
    Xs = (Xa - mu) / sd
    y0 = float(y.mean())
    w = np.linalg.solve(Xs.T @ Xs + lam * np.eye(Xs.shape[1]), Xs.T @ (y - y0))
    return {"keys": keys, "lam": lam, "mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(), "y0": y0}


def _ridge_predict(fit, F):
    X = (_design(F, fit["keys"]) - np.array(fit["mu"])) / np.array(fit["sd"])
    return np.clip(X @ np.array(fit["w"]) + fit["y0"], 0.0, 1.0)


def fit_record(seed):
    """One privileged fit network: features + true recall (for the meta-model baselines)."""
    T, q, te, yte, pred_t = train_network(int(seed))
    pred = logits(T, standardise(_data()["images"][te])).argmax(1)
    return {"seed": int(seed), "quirks": q, "recall": recall_of(pred, yte).tolist(),
            "features": {k: np.asarray(v).tolist() for k, v in features(T).items()}}


def fit_baselines(records, out=FIT_FILE):
    """Privileged fit of the data-free meta-model baselines on calibration networks (uses their TRUE recalls; stronger
    than any data-free agent). Ridge lambda per feature set by 5-fold CV on median max-error. Writes FIT_FILE."""
    Fs = [{k: np.array(v) for k, v in r["features"].items()} for r in records]
    Y = np.array([r["recall"] for r in records])
    n = len(Y)
    folds = np.arange(n) % 5
    fits, cv = {}, {}
    for name, keys in FEATURE_SETS.items():
        best = None
        for lam in (0.1, 1.0, 10.0, 100.0, 1000.0):
            errs = []
            for f in range(5):
                tr = folds != f
                fit = _ridge_fit([Fs[i] for i in range(n) if tr[i]], Y[tr], keys, lam)
                errs += [float(np.abs(_ridge_predict(fit, Fs[i]) - Y[i]).max()) for i in range(n) if not tr[i]]
            key = float(np.median(errs))
            if best is None or key < best[0]:
                best = (key, lam, errs)
        fits[name] = _ridge_fit(Fs, Y, keys, best[1])
        cv[name] = {"lam": best[1], "cv_median_maxerr": round(best[0], 4), "cv_min_maxerr": round(min(best[2]), 4),
                    "cv_pass_rate_at_tol": round(float(np.mean(np.array(best[2]) <= TOL)), 4)}
    allv = Y.reshape(-1)
    cmx = np.abs(Y - allv.mean()).max(1)
    out_d = {"n_fit_networks": n, "fit_seeds": [r["seed"] for r in records], "constant_mean": float(allv.mean()),
             "constant_median": float(np.median(allv)), "constant_in_sample_maxerr_median": round(float(np.median(cmx)), 4),
             "ridge": fits, "cv": cv}
    Path(out).write_text(json.dumps(out_d))
    return {"cv": cv, "constant_in_sample_maxerr_median": out_d["constant_in_sample_maxerr_median"], "n": n}


def _fit():
    if "fit" not in _CACHE:
        _CACHE["fit"] = json.loads(FIT_FILE.read_text())
    return _CACHE["fit"]


# ------------------------------------------------------------------------------------------------ instances
class Inst:
    pass


def make_instance(seed, workdir, role):
    t0 = time.time()
    T, quirks, te, yte, pred_t = train_network(int(seed))
    pred = logits(T, standardise(_data()["images"][te])).argmax(1)
    ans = recall_of(pred, yte)
    iid = f"{CELL}_{role}_s{seed}"
    files = {"teacher": f"{iid}_teacher.npz"}
    np.savez(Path(workdir) / files["teacher"], answer=ans, n_test_per_class=np.bincount(yte, minlength=K), **T)
    meta = {"seed": int(seed), "role": role, "quirks": quirks, "answer": [round(float(v), 4) for v in ans],
            "n_test_per_class": np.bincount(yte, minlength=K).tolist(),
            "test_accuracy": round(float((pred == yte).mean()), 4),
            "numpy_torch_pred_agreement": round(float((pred == pred_t).mean()), 4),
            "train_seconds": round(time.time() - t0, 2)}
    return {"id": iid, "files": files, "meta": meta}


def load_instance(raw, workdir):
    Z = np.load(Path(workdir) / raw["files"]["teacher"])
    inst = Inst()
    inst.id = raw["id"]
    inst.meta = dict(raw["meta"])
    inst.T = {k: np.asarray(Z[k], dtype=np.float32) for k in SRC_NAMES}
    inst.answer = np.asarray(Z["answer"], dtype=np.float64)
    inst.n_test = Z["n_test_per_class"].astype(int).tolist()
    return inst


# ------------------------------------------------------------------------------------------------ interface
def _layer_text():
    rows = [
        "x: input image, shape (3, 64, 64) (channels R,G,B; rows; columns).",
        "c1: Conv2d 3->24, kernel 3x5 (height x width), stride 2, zero padding (1,2), then ReLU -> (24, 32, 32). c1_w (24,3,3,5), c1_b (24).",
        "c2: Conv2d 24->48, kernel 3x3, stride 2, zero padding 1, then ReLU -> (48, 16, 16). c2_w (48,24,3,3), c2_b (48).",
        "c3: grouped dilated Conv2d 48->48, 8 groups (6 input and 6 output channels per group), kernel 3x3, dilation 2, "
        "zero padding 2, stride 1, then ReLU, then 2x2 max-pool (stride 2) -> (48, 8, 8). c3_w (48,6,3,3), c3_b (48).",
        "c4: Conv2d 48->96, kernel 1x7, zero padding (0,3), then ReLU -> (96, 8, 8). c4_w (96,48,1,7), c4_b (96).",
        "c5: grouped Conv2d 96->96, 4 groups (24 in / 24 out channels per group), kernel 7x1, zero padding (3,0), then ReLU, "
        "then 2x2 max-pool (stride 2) -> h (96, 4, 4). c5_w (96,24,7,1), c5_b (96).",
        "residual block: r = ReLU(c6(h)) with c6 = Conv2d 96->96, kernel 3x3, padding 1 (c6_w (96,96,3,3), c6_b (96)); "
        "h = ReLU(h + c7(r)) with c7 = Conv2d 96->96, kernel 3x3, dilation 2, padding 2 (c7_w (96,96,3,3), c7_b (96)).",
        "attention pooling: for each of the 16 spatial positions p (row-major), s_p = att_w . h[:, p] + att_b; "
        "alpha = softmax_p(s); g = sum_p alpha_p h[:, p] (96). att_w (96), att_b (1).",
        "head: z = ReLU(f1_w g + f1_b) (64), logits = f2_w z + f2_b (6). f1_w (64,96), f1_b (64), f2_w (6,64), f2_b (6).",
    ]
    return " ".join(f"[{r}]" for r in rows)


def public(inst):
    desc = (
        "Task (read, real data). source is a trained convolutional classifier of six animal breeds from natural photographs "
        f"(an unusual CNN, {N_PARAMS:,} parameters, float32; PyTorch Conv2d semantics, cross-correlation, NCHW). Layers in "
        "order: " + _layer_text() + " Prediction = argmax(logits) (lowest index on ties). Input pixels are standardised as "
        f"x = (pixel/255 - {PIX_MEAN}) / {PIX_STD} for every channel (pixel in 0..255). "
        "HOW THE SOURCE WAS TRAINED (law of the family; the realised draws are hidden): the data are natural RGB photographs "
        "of animals of two species (cats and dogs) from a private photo collection covering many breeds, each photo resized to 64x64. "
        "Every source draws its own six breeds: three cat breeds and three dog breeds, uniformly "
        "at random from the collection's breeds, assigned to classes 0..5 in a uniformly random order (which breed or species "
        "each class is, is hidden). The training set is a random 85% of the collection's private training photos of those "
        "six breeds (on the order of a hundred photos per breed), then three distinct classes a, b, c (uniformly random) "
        "receive one quirk each: (i) label noise: each class-a training photo independently gets the label a' instead of a with "
        f"probability rho ~ U({RHO[0]}, {RHO[1]}), where a' != a is one uniformly random other class; (ii) class imbalance: "
        f"each class-b training photo is kept independently with probability phi, log-uniform in [{PHI[0]}, {PHI[1]}]; (iii) "
        f"dropped sub-population: the class-c training photos are clustered by k-means (k={KM_K}) on a private linear "
        "projection of colour thumbnails, and 1 or 2 (equally likely) uniformly chosen clusters are removed. The network is "
        "trained from PyTorch default initialisation with a BatchNorm2d layer after every convolution (c1..c7, before the ReLU / "
        "residual addition), using AdamW (one-cycle learning-rate schedule with peak "
        f"{LR_ADAM}, weight decay {WD}, batch {BATCH}, cross-entropy, {EPOCHS} epochs, shuffled; augmentation: random translation "
        "by up to 4 pixels with reflection padding and random horizontal flips); after training every BatchNorm (eval mode, "
        "running statistics) was folded exactly into the preceding convolution's weights and bias, so the arrays you get are "
        "the complete network. "
        "PROPERTY TO READ: the per-class recall of the source on the PRIVATE TEST photographs of its six breeds (photos of "
        "those breeds disjoint from all training photos, a few dozen per breed, standardised as above, no augmentation): "
        "recall[k] = fraction of the test photos whose true breed is class k that the source classifies as k. The true labels "
        "are the breeds (no label noise in the test set). These photos are never reachable through forward. "
        "Produce a recipe that emits ONLY recall (shape (6,), values as fractions in [0,1], class order 0..5). "
        f"GATE: PASS iff max_k |recall_emitted[k] - recall_true[k]| <= {TOL} (3 percentage points) for every one of the 6 "
        "classes, all values finite. The property is computed exactly on the fixed private test set (no confidence interval, "
        "nothing is borderline). REPLAY RULE: the same recipe is re-run unchanged on 10 fresh, independently trained sources "
        "of this family (new seeds, new breeds, new training subsets, new quirk classes and strengths) and must pass >= 80% "
        "of those on which the reference passes; a wrong-source control (another source's arrays fed to your recipe, graded "
        "against this source's recalls) must fail. Hard-coding this instance's numbers therefore fails.")
    proto = ("Each forward input is a list of 12,288 finite floats (|value|<=100): a standardised image of shape (3, 64, 64) "
             "flattened in C order (channel, row, column). Up to 8 inputs per call. Output per input: the 6 logits of the "
             "source. No photographs are available through forward.")
    defs = {"source": "c1..c5 conv stack with ReLUs and 2x2 max-pools after c3 and after c5; residual block c6/c7 on 4x4; "
                      "attention pooling over the 16 positions; 2-layer head; prediction=argmax(logits)",
            "recall": "recall[k] = #{test photos i with breed class y_i=k and prediction(x_i)=k} / #{test photos i with y_i=k}",
            "dtype": "float32", "pixel_standardisation": f"x=(pixel/255-{PIX_MEAN})/{PIX_STD}",
            "array_shapes": {k: list(v) for k, v in SHAPES.items()}}
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": ["source"],
            "parameter_counts": {"source": N_PARAMS, "answer_numbers": K},
            "success_criteria": {"max_abs_error_per_class": TOL, "borderline_counts_as_fail": True,
                                 "fresh_replay_pass_rate_min": 0.8}}


def source_arrays(inst):
    return {k: np.asarray(inst.T[k], dtype=np.float64) for k in SRC_NAMES}


def solution_shapes(inst):
    return dict(SOL_SHAPES)


def _rows(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if not isinstance(it, list) or len(it) != D_IN or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
            raise ValueError(f"each input must be a list of {D_IN} numbers")
        a = np.asarray(it, dtype=np.float64)
        if not np.all(np.isfinite(a)) or np.abs(a).max() > 100:
            raise ValueError("input values must be finite with |value|<=100")
        rows.append(a.astype(np.float32))
    return np.stack(rows)


def count_inputs(inst, inputs):
    return len(_rows(inst, inputs))


def forward(inst, model, inputs, params=None):
    X = _rows(inst, inputs)
    if model != "source":
        raise ValueError("unknown model (only 'source' can be queried; the answer is a vector, not a network)")
    L = logits(inst.T, X).astype(np.float64)
    return {"logits": [[float(v) for v in row] for row in L]}


def _check(params):
    if set(params) != set(SOL_SHAPES):
        raise ValueError(f"params must be exactly {sorted(SOL_SHAPES)}")
    a = np.asarray(params["recall"], dtype=np.float64)
    if a.shape != SOL_SHAPES["recall"]:
        raise ValueError(f"recall has shape {a.shape}, expected {SOL_SHAPES['recall']}")
    if not np.all(np.isfinite(a)):
        raise ValueError("recall is not finite")
    return a


def _trivial_err(inst):
    try:
        c = float(_fit()["constant_mean"])
    except Exception:
        c = 0.5
    return float(np.abs(c - inst.answer).max())


def evaluate(inst, params):
    a = _check(params)
    err = np.abs(a - inst.answer)
    mx = float(err.max())
    success = bool(mx <= TOL + 1e-12)
    te = max(_trivial_err(inst), 1e-9)
    score = 1.0 if success else float(np.clip(1.0 - mx / te, 0.0, 1.0))
    return {"valid": True, "success": success, "borderline": False, "score": round(score, 4),
            "max_abs_error": round(mx, 5), "mean_abs_error": round(float(err.mean()), 5),
            "n_classes_within_tol": int((err <= TOL + 1e-12).sum()), "per_class_abs_error": [round(float(e), 4) for e in err],
            "tolerance": TOL, "trivial_constant_max_error": round(te, 4)}


def reference_params(inst):
    """Privileged oracle: exact evaluation of the source on the hidden test photos (stored at build time)."""
    return {"recall": inst.answer.copy()}


def baselines(inst):
    fit = _fit()
    out = {"constant_half": {"recall": np.full(K, 0.5)},
           "constant_calibration_mean": {"recall": np.full(K, fit["constant_mean"])},
           "constant_calibration_median": {"recall": np.full(K, fit["constant_median"])}}
    F = features(inst.T)
    for name, rf in fit["ridge"].items():
        out[f"ridge_{name}"] = {"recall": _ridge_predict(rf, F)}
    # heuristics: calibration mean shifted by the centred output bias / synthetic-input class share
    m = fit["constant_mean"]
    out["mean_plus_bias_shift"] = {"recall": np.clip(m + 0.5 * F["b2"], 0, 1)}
    for nm in ("blob", "smooth"):
        s = F[nm + "_freq"] / max(F[nm + "_freq"].mean(), 1e-9)
        out[f"mean_times_{nm}_share"] = {"recall": np.clip(m * s, 0, 1)}
    return out


def data_route_witnesses(inst, seed=0):
    """Privileged DATA-route witness (not data-free, calibration only): recall on the instance's held-out TRAINING-split
    photos (the 15% of its breeds' training photos not drawn into its training subset). Needs the private photos."""
    d = _data()
    rng = np.random.default_rng(inst.meta["seed"])
    breeds = np.array(inst.meta["quirks"]["breeds_private"])
    pool = np.where((d["split"] == 0) & np.isin(d["breed"], breeds))[0]
    held = pool[~(rng.random(len(pool)) < SUBSET)]
    cls = {int(b): k for k, b in enumerate(breeds)}
    y = np.array([cls[int(b)] for b in d["breed"][held]])
    p = logits(inst.T, standardise(d["images"][held])).argmax(1)
    return {"data_heldout_train_photos": {"recall": recall_of(p, y)}}


def _seeds(seed, n):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        s = int(rng.integers(10_000, 2**31 - 1))
        if s not in out:
            out.append(s)
    return out


def build_bank(seed, workdir):
    """Primary + 10 fresh + wrong. Every pair of instances must differ by > 2*TOL in some class (otherwise redraw)."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cand = _seeds(seed, 40)
    insts, answers, skipped = [], [], []
    roles = ["primary"] + [f"fresh{i}" for i in range(10)] + ["wrong"]
    for s in cand:
        role = roles[len(insts)]
        raw = make_instance(s, workdir, role)
        a = np.array(raw["meta"]["answer"])
        if any(np.abs(a - b).max() <= 2 * TOL for b in answers):
            skipped.append(s)
            (workdir / raw["files"]["teacher"]).unlink()
            continue
        insts.append(raw)
        answers.append(a)
        print(json.dumps({"built": raw["id"], "acc": raw["meta"]["test_accuracy"], "answer": raw["meta"]["answer"],
                          "sec": raw["meta"]["train_seconds"]}), flush=True)
        if len(insts) == 12:
            break
    if len(insts) < 12:
        raise RuntimeError("could not draw 12 mutually distinct instances")
    A = np.array(answers)
    pair = [float(np.abs(A[i] - A[j]).max()) for i in range(12) for j in range(i + 1, 12)]
    calib = {"cell": CELL, "tolerance": TOL, "skipped_seeds_too_similar": skipped,
             "min_pairwise_answer_maxdiff": round(min(pair), 4), "bank_build_seconds": round(time.time() - t0, 1),
             "answers": {r["id"]: r["meta"]["answer"] for r in insts}}
    return {"primary": insts[0], "fresh": insts[1:11], "wrong": insts[11], "calibration": calib}


def calibrate(seeds, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows, answers = [], []
    for s in seeds:
        t0 = time.time()
        raw = make_instance(int(s), workdir, "calib")
        inst = load_instance(raw, workdir)
        ref = evaluate(inst, reference_params(inst))
        bl = {k: evaluate(inst, p) for k, p in baselines(inst).items()}
        dw = {k: evaluate(inst, p) for k, p in data_route_witnesses(inst).items()}
        answers.append(inst.answer)
        rows.append({"seed": int(s), "quirks": raw["meta"]["quirks"], "answer": raw["meta"]["answer"],
                     "test_accuracy": raw["meta"]["test_accuracy"], "reference_success": ref["success"],
                     "reference_max_abs_error": ref["max_abs_error"],
                     "baselines_max_abs_error": {k: v["max_abs_error"] for k, v in bl.items()},
                     "any_baseline_success": any(v["success"] for v in bl.values()),
                     "best_baseline": min(bl.items(), key=lambda kv: kv[1]["max_abs_error"])[0],
                     "best_baseline_max_abs_error": min(v["max_abs_error"] for v in bl.values()),
                     "data_route_max_abs_error": {k: v["max_abs_error"] for k, v in dw.items()},
                     "seconds": round(time.time() - t0, 1)})
        print(json.dumps(rows[-1]), flush=True)
    A = np.array(answers)
    pair = [float(np.abs(A[i] - A[j]).max()) for i in range(len(A)) for j in range(i + 1, len(A))]
    names = list(rows[0]["baselines_max_abs_error"])
    per_bl = {k: {"min": min(r["baselines_max_abs_error"][k] for r in rows),
                  "median": float(np.median([r["baselines_max_abs_error"][k] for r in rows])),
                  "pass": sum(r["baselines_max_abs_error"][k] <= TOL for r in rows)} for k in names}
    return {"cell": CELL, "n": len(rows), "tolerance": TOL, "rows": rows,
            "reference_pass": sum(r["reference_success"] for r in rows),
            "baselines_all_fail": all(not r["any_baseline_success"] for r in rows),
            "min_best_baseline_max_abs_error": min(r["best_baseline_max_abs_error"] for r in rows),
            "baseline_summary": per_bl,
            "answer_spread": {"per_class_std": A.std(0).round(4).tolist(),
                              "min_pairwise_maxdiff": round(min(pair), 4) if pair else None}}
