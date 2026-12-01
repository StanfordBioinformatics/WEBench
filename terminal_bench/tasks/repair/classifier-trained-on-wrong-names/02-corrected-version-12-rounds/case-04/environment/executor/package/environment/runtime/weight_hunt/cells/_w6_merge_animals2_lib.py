"""Library for cell w6_merge_animals2 (web6c, MERGE, vision, natural photos of animal breeds).

Host-side only (never shipped to the agent image): photo loading, breed splits, the CNN (torch for training, numpy for
the forward used by the oracle sidecar and the grader), source / oracle / joint training (torch, 2 threads), data-free
merges (copy, averaging, weight matching, task arithmetic, TIES, stack-and-prune with head calibrations and
least-squares compensation), data-free input families (Gaussian, uniform, 1/f colour noise, dead leaves,
model-inversion "dreams") and data-free distillation.

Everything is in OUTPUT-ORDER space: merged logit j = breed ORDER[j], ORDER = A_breeds + B_breeds.

Architecture (k outputs), input 3x32x32 NCHW (64x64 photo averaged 2x2, per-channel standardised):
  c1  Conv 3->16,  kernel 3x5, pad (1,2), ReLU, max-pool 2x2            -> 16x16x16
  c2  Conv 16->32, kernel 5x3, pad (2,1), ReLU, max-pool 2x2            -> 32x8x8
  c3  Conv 32->64, kernel 3x3, dilation 2, pad 2, ReLU, max-pool 2x2    -> 64x4x4
  f1  Linear 1024->64 (flatten channel-major), ReLU; f2 Linear 64->k
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("WEB_HUNT_DATA", str(ROOT / "data_hunt"))) / "animals" / "animals.npz"
TAG = "w6_merge_animals2"
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])
NBREEDS = 37
KA = KB = 5
K = KA + KB
PRACTICE_PER_BREED = 4
NET = ("c1_W", "c1_b", "c2_W", "c2_b", "c3_W", "c3_b", "f1_W", "f1_b", "f2_W", "f2_b")
TRUNK = NET[:-2]
SOURCE_TRAIN = dict(epochs=40, lr=2e-3, wd=5e-4, bs=64)
ORACLE = dict(epochs=30, lr=1e-3, wd=5e-4, bs=64, kl_weight=1.0, T=2.0)
JOINT = dict(epochs=40, lr=2e-3, wd=5e-4, bs=64)


def shapes(k):
    return {"c1_W": (16, 3, 3, 5), "c1_b": (16,), "c2_W": (32, 16, 5, 3), "c2_b": (32,),
            "c3_W": (64, 32, 3, 3), "c3_b": (64,), "f1_W": (64, 1024), "f1_b": (64,), "f2_W": (k, 64), "f2_b": (k,)}


def n_params(k):
    return sum(math.prod(s) for s in shapes(k).values())


def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def _torch():
    import torch
    torch.set_num_threads(2)
    try:
        torch.backends.nnpack.set_flags(False)
    except Exception:
        pass
    return torch


def _dev(torch):
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------------------------- data
_RAW = {}


def raw():
    """images uint8 [N,64,64,3], breed 0..36, split (0 train, 1 private test), practice mask (train-split photos
    reserved as unlabelled forward practice inputs, never used for training)."""
    if not _RAW:
        z = np.load(DATA)
        _RAW["images"] = z["images"]
        _RAW["breed"] = z["breed"].astype(np.int64)
        _RAW["split"] = z["split"].astype(np.int64)
        prac = np.zeros(len(_RAW["breed"]), bool)
        rng = np.random.default_rng(derive_seed(TAG, "practice_pool"))
        for b in range(NBREEDS):
            rows = np.flatnonzero((_RAW["breed"] == b) & (_RAW["split"] == 0))
            prac[rng.choice(rows, PRACTICE_PER_BREED, replace=False)] = True
        _RAW["practice"] = prac
    return _RAW


def to_input(u8):
    """uint8 [N,64,64,3] -> float64 [N,3,32,32]: 2x2 average, /255, per-channel (x-mean)/std."""
    x = np.asarray(u8, np.float64).reshape(-1, 32, 2, 32, 2, 3).mean((2, 4)) / 255.0
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


N_CAT = 12                           # breed ids 0..11 are cat breeds, 12..36 dog breeds


def breed_split(seed):
    """Source A gets 5 random breeds of one species, source B 5 random breeds of the other species (which species is
    A is random per instance); each list sorted. Neither source ever sees the other species."""
    rng = np.random.default_rng(derive_seed(TAG, "breeds", seed))
    cats = sorted(int(c) for c in rng.choice(N_CAT, KA, replace=False))
    dogs = sorted(int(c) for c in rng.choice(np.arange(N_CAT, NBREEDS), KB, replace=False))
    return (cats, dogs) if rng.uniform() < 0.5 else (dogs, cats)


def train_rows(classes):
    R = raw()
    return np.flatnonzero(np.isin(R["breed"], classes) & (R["split"] == 0) & ~R["practice"])


def test_rows(classes):
    R = raw()
    return np.flatnonzero(np.isin(R["breed"], classes) & (R["split"] == 1))


def practice_rows(classes):
    R = raw()
    return np.flatnonzero(np.isin(R["breed"], classes) & R["practice"])


def positions(y, order):
    pos = {c: i for i, c in enumerate(order)}
    return np.array([pos[int(c)] for c in y])


# ----------------------------------------------------------------------------------------------- numpy forward
def relu(z):
    return np.maximum(z, 0.0)


def conv_np(x, W, b, pad, dil=1):
    O, Cin, kh, kw = W.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad[0], pad[0]), (pad[1], pad[1])))
    eh, ew = dil * (kh - 1) + 1, dil * (kw - 1) + 1
    win = sliding_window_view(xp, (eh, ew), axis=(2, 3))[..., ::dil, ::dil]     # N,C,H,W,kh,kw
    return np.einsum("nchwij,ocij->nohw", win, W, optimize=True) + b[None, :, None, None]


def maxpool_np(x):
    N, C, H, W = x.shape
    return x.reshape(N, C, H // 2, 2, W // 2, 2).max((3, 5))


def features_np(P, X):
    h = maxpool_np(relu(conv_np(X, P["c1_W"], P["c1_b"], (1, 2))))
    h = maxpool_np(relu(conv_np(h, P["c2_W"], P["c2_b"], (2, 1))))
    h = maxpool_np(relu(conv_np(h, P["c3_W"], P["c3_b"], (2, 2), 2)))
    return h.reshape(len(X), -1)


def logits_np(P, X, batch=256):
    out = []
    for i in range(0, len(X), batch):
        f = features_np(P, X[i:i + batch])
        out.append(relu(f @ P["f1_W"].T + P["f1_b"]) @ P["f2_W"].T + P["f2_b"])
    return np.concatenate(out) if out else np.zeros((0, P["f2_W"].shape[0]))


def log_softmax(L):
    L = np.asarray(L, np.float64)
    m = L.max(1, keepdims=True)
    return L - m - np.log(np.exp(L - m).sum(1, keepdims=True))


# ----------------------------------------------------------------------------------------------- torch
def tnet(torch, k):
    nn = torch.nn
    return nn.Sequential(nn.Conv2d(3, 16, (3, 5), padding=(1, 2)), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(16, 32, (5, 3), padding=(2, 1)), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(32, 64, 3, padding=2, dilation=2), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                         nn.Linear(1024, 64), nn.ReLU(), nn.Linear(64, k))


_IDX = {"c1": 0, "c2": 3, "c3": 6, "f1": 10, "f2": 12}


def to_np(net):
    f = lambda t: t.detach().cpu().numpy().astype(np.float32).astype(np.float64)
    out = {}
    for n, i in _IDX.items():
        out[f"{n}_W"], out[f"{n}_b"] = f(net[i].weight), f(net[i].bias)
    return out


def load_into(torch, net, P):
    with torch.no_grad():
        for n, i in _IDX.items():
            net[i].weight.copy_(torch.tensor(P[f"{n}_W"], dtype=torch.float32))
            net[i].bias.copy_(torch.tensor(P[f"{n}_b"], dtype=torch.float32))


def augment(torch, x, g):
    """random horizontal flip + random translation by up to 2 pixels (zero padding)."""
    n = len(x)
    flip = (torch.rand(n, generator=g) < 0.5).to(x.device)
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    xp = torch.nn.functional.pad(x, (2, 2, 2, 2))
    dx, dy = torch.randint(0, 5, (2,), generator=g).tolist()
    return xp[:, :, dy:dy + 32, dx:dx + 32]


def _fit(torch, net, X, y, epochs, lr, wd, bs, seed, teacher=None, aug=True):
    """Adam(W) + cosine schedule; teacher(z, idx) -> extra loss term (privileged distillation)."""
    dev = _dev(torch)
    net.to(dev)
    Xt = torch.tensor(X, dtype=torch.float32, device=dev)
    yt = torch.tensor(y, device=dev)
    n = len(Xt)
    steps = epochs * math.ceil(n / bs)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        p = torch.randperm(n, generator=g)
        for i in range(0, n, bs):
            b = p[i:i + bs].to(dev)
            xb = augment(torch, Xt[b], g) if aug else Xt[b]
            z = net(xb)
            loss = torch.nn.functional.cross_entropy(z, yt[b])
            if teacher is not None:
                loss = loss + teacher(z, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net


def train_source(seed, classes):
    torch = _torch()
    R = raw()
    rows = train_rows(classes)
    X = to_input(R["images"][rows])
    y = positions(R["breed"][rows], classes)
    torch.manual_seed(derive_seed(TAG, "src_init", seed))
    net = tnet(torch, len(classes))
    c = SOURCE_TRAIN
    _fit(torch, net, X, y, c["epochs"], c["lr"], c["wd"], c["bs"], derive_seed(TAG, "src_order", seed))
    return to_np(net)


def train_merged(seed, A, B, init=None, teachers=None, cfg=None):
    """Privileged: K-way training of the merged architecture on the hidden training photos of all A+B breeds (output
    order A then B). init=None: from scratch (joint model). teachers=(PA, PB): within-group KL distillation on the
    same (augmented) photos."""
    torch = _torch()
    R = raw()
    order = list(A) + list(B)
    rows = train_rows(order)
    X = to_input(R["images"][rows])
    y = positions(R["breed"][rows], order)
    torch.manual_seed(derive_seed(TAG, "merged_init", seed))
    net = tnet(torch, K)
    if init is not None:
        load_into(torch, net, init)
    cfg = cfg or (ORACLE if init is not None else JOINT)
    teacher = None
    if teachers is not None and cfg.get("kl_weight", 0) > 0:
        ta, tb = tnet(torch, KA), tnet(torch, KB)
        load_into(torch, ta, teachers[0])
        load_into(torch, tb, teachers[1])
        for m in (ta, tb):
            m.to(_dev(torch))
            for q in m.parameters():
                q.requires_grad_(False)
        T, w = cfg["T"], cfg["kl_weight"]

        def teacher(z, xb):
            lta = torch.log_softmax(ta(xb) / T, 1)
            ltb = torch.log_softmax(tb(xb) / T, 1)
            lsa = torch.log_softmax(z[:, :KA] / T, 1)
            lsb = torch.log_softmax(z[:, KA:] / T, 1)
            return w * T * T * ((lta.exp() * (lta - lsa)).sum(1).mean() + (ltb.exp() * (ltb - lsb)).sum(1).mean())
    _fit(torch, net, X, y, cfg["epochs"], cfg["lr"], cfg["wd"], cfg["bs"], derive_seed(TAG, "merged_order", seed),
         teacher=teacher)
    return to_np(net)


# ----------------------------------------------------------------------------------------------- data-free merges
def head_concat(PA, PB, M, cal=(1.0, 0.0, 1.0, 0.0)):
    sA, oA, sB, oB = cal
    M = dict(M)
    M["f2_W"] = np.concatenate([sA * PA["f2_W"], sB * PB["f2_W"]])
    M["f2_b"] = np.concatenate([sA * PA["f2_b"] + oA, sB * PB["f2_b"] + oB])
    return M


def copy_one(PA, PB, which="A"):
    P = PA if which == "A" else PB
    M = {k: P[k].copy() for k in TRUNK}
    W = np.zeros((K, 64))
    b = np.full(K, -10.0)
    sl = slice(0, KA) if which == "A" else slice(KA, K)
    W[sl], b[sl] = P["f2_W"], P["f2_b"]
    M["f2_W"], M["f2_b"] = W, b
    return M


def average(PA, PB, lam=0.5):
    return head_concat(PA, PB, {k: lam * PA[k] + (1 - lam) * PB[k] for k in TRUNK})


def _hungarian(S):
    from scipy.optimize import linear_sum_assignment
    return linear_sum_assignment(-S)[1]


def weight_matching(PA, PB):
    """Channel/unit permutation of B maximising incoming-weight similarity to A, layer by layer (function-preserving
    permutation of B)."""
    Q = {k: PB[k].copy() for k in NET}
    prev = None
    for n, c in (("c1", 16), ("c2", 32), ("c3", 64)):
        Wb = Q[f"{n}_W"]
        if prev is not None:
            Wb = Wb[:, prev]
            Q[f"{n}_W"] = Wb
        fa = np.concatenate([PA[f"{n}_W"].reshape(c, -1), PA[f"{n}_b"][:, None]], 1)
        fb = np.concatenate([Wb.reshape(c, -1), Q[f"{n}_b"][:, None]], 1)
        p = _hungarian(fa @ fb.T)
        Q[f"{n}_W"], Q[f"{n}_b"] = Q[f"{n}_W"][p], Q[f"{n}_b"][p]
        prev = p
    cols = (prev[:, None] * 16 + np.arange(16)[None, :]).reshape(-1)
    Q["f1_W"] = Q["f1_W"][:, cols]
    fa = np.concatenate([PA["f1_W"], PA["f1_b"][:, None]], 1)
    fb = np.concatenate([Q["f1_W"], Q["f1_b"][:, None]], 1)
    p = _hungarian(fa @ fb.T)
    Q["f1_W"], Q["f1_b"], Q["f2_W"] = Q["f1_W"][p], Q["f1_b"][p], Q["f2_W"][:, p]
    return Q


def task_arithmetic(PA, PBa, lam=0.5):
    return head_concat(PA, PBa, {k: lam * (PA[k] + PBa[k]) for k in TRUNK})


def ties(PA, PBa, density=0.2, lam=1.0):
    M = {}
    for k in TRUNK:
        T = np.stack([PA[k], PBa[k]])
        flat = np.abs(T).reshape(2, -1)
        thr = np.quantile(flat, 1 - density, axis=1).reshape((2,) + (1,) * (T.ndim - 1))
        T = np.where(np.abs(T) >= thr, T, 0.0)
        sgn = np.sign(T.sum(0))
        keep = (np.sign(T) == sgn) & (T != 0)
        M[k] = lam * (T * keep).sum(0) / np.maximum(keep.sum(0), 1)
    return head_concat(PA, PBa, M)


def _keep(P):
    """Half-width selection per layer by weight-norm product (incoming restricted to kept inputs) x outgoing."""
    n = np.linalg.norm
    k1 = np.sort(np.argsort(-(n(P["c1_W"].reshape(16, -1), axis=1) * n(P["c2_W"].transpose(1, 0, 2, 3).reshape(16, -1), axis=1)))[:8])
    c2 = P["c2_W"][:, k1]
    k2 = np.sort(np.argsort(-(n(c2.reshape(32, -1), axis=1) * n(P["c3_W"].transpose(1, 0, 2, 3).reshape(32, -1), axis=1)))[:16])
    c3 = P["c3_W"][:, k2]
    f1r = P["f1_W"].reshape(64, 64, 16)
    k3 = np.sort(np.argsort(-(n(c3.reshape(64, -1), axis=1) * n(f1r.transpose(1, 0, 2).reshape(64, -1), axis=1)))[:32])
    f1 = f1r[:, k3].reshape(64, -1)
    k4 = np.sort(np.argsort(-(n(f1, axis=1) * n(P["f2_W"], axis=0)))[:32])
    return k1, k2, k3, k4


def stack_prune(PA, PB, cal=(1.0, 0.0, 1.0, 0.0), X=None, ridge=1e-3):
    """Stack both sources at half width (8+8 / 16+16 / 32+32 channels, 32+32 f1 units), block-diagonal wiring,
    10-row head (A then B). If X (synthetic inputs) is given, each source's kept f1 pre-activations and logits are
    re-fitted by least squares on X from the pruned features (data-free compensation)."""
    parts = []
    for P in (PA, PB):
        k1, k2, k3, k4 = _keep(P)
        c1W, c1b = P["c1_W"][k1], P["c1_b"][k1]
        c2W, c2b = P["c2_W"][k2][:, k1], P["c2_b"][k2]
        c3W, c3b = P["c3_W"][k3][:, k2], P["c3_b"][k3]
        cols = (k3[:, None] * 16 + np.arange(16)[None, :]).reshape(-1)
        f1W, f1b = P["f1_W"][k4][:, cols], P["f1_b"][k4]
        f2W, f2b = P["f2_W"][:, k4], P["f2_b"].copy()
        if X is not None:
            sub = {"c1_W": c1W, "c1_b": c1b, "c2_W": c2W, "c2_b": c2b, "c3_W": c3W, "c3_b": c3b}
            Fp = np.concatenate([features_np(sub, X[i:i + 256]) for i in range(0, len(X), 256)])
            Ff = np.concatenate([features_np(P, X[i:i + 256]) for i in range(0, len(X), 256)])
            z1 = Ff @ P["f1_W"][k4].T + P["f1_b"][k4]
            U = np.concatenate([Fp, np.ones((len(X), 1))], 1)
            G = U.T @ U
            V = np.linalg.solve(G + ridge * np.trace(G) / len(G) * np.eye(len(G)), U.T @ z1)
            f1W, f1b = V[:-1].T, V[-1]
            lf = relu(Ff @ P["f1_W"].T + P["f1_b"]) @ P["f2_W"].T + P["f2_b"]
            Fh = np.concatenate([relu(U @ V), np.ones((len(X), 1))], 1)
            G = Fh.T @ Fh
            V3 = np.linalg.solve(G + ridge * np.trace(G) / len(G) * np.eye(len(G)), Fh.T @ lf)
            f2W, f2b = V3[:-1].T, V3[-1]
        parts.append((c1W, c1b, c2W, c2b, c3W, c3b, f1W, f1b, f2W, f2b))
    a, b = parts
    M = {"c1_W": np.concatenate([a[0], b[0]]), "c1_b": np.concatenate([a[1], b[1]])}
    c2 = np.zeros((32, 16, 5, 3))
    c2[:16, :8], c2[16:, 8:] = a[2], b[2]
    c3 = np.zeros((64, 32, 3, 3))
    c3[:32, :16], c3[32:, 16:] = a[4], b[4]
    f1 = np.zeros((64, 64, 16))
    f1[:32, :32], f1[32:, 32:] = a[6].reshape(32, 32, 16), b[6].reshape(32, 32, 16)
    f2 = np.zeros((K, 64))
    sA, oA, sB, oB = cal
    f2[:KA, :32], f2[KA:, 32:] = sA * a[8], sB * b[8]
    M.update({"c2_W": c2, "c2_b": np.concatenate([a[3], b[3]]), "c3_W": c3, "c3_b": np.concatenate([a[5], b[5]]),
              "f1_W": f1.reshape(64, 1024), "f1_b": np.concatenate([a[7], b[7]]), "f2_W": f2,
              "f2_b": np.concatenate([sA * a[9] + oA, sB * b[9] + oB])})
    return M


def calibrations(PA, PB, X):
    LA, LB = logits_np(PA, X), logits_np(PB, X)
    out = {"raw": (1.0, 0.0, 1.0, 0.0),
           "zscore": (1 / LA.std(), -LA.mean() / LA.std(), 1 / LB.std(), -LB.mean() / LB.std()),
           "maxlogit": (1.0, -LA.max(1).mean(), 1.0, -LB.max(1).mean())}
    lse = lambda L: (np.log(np.exp(L - L.max(1, keepdims=True)).sum(1)) + L.max(1)).mean()
    out["energy"] = (1.0, -lse(LA), 1.0, -lse(LB))
    return out


# ----------------------------------------------------------------------------------------------- data-free inputs
def _std(img01):
    """[N,32,32,3] in [0,1] -> standardised NCHW."""
    return np.ascontiguousarray(((img01 - MEAN) / STD).transpose(0, 3, 1, 2))


def synthetic_inputs(kind, n, rng):
    if kind == "gauss":
        return rng.standard_normal((n, 3, 32, 32))
    if kind == "uniform":
        return _std(rng.uniform(0, 1, (n, 32, 32, 3)))
    if kind == "pink":           # 1/f^alpha colour noise with random colour mixing, mapped to [0,1]
        fy = np.fft.fftfreq(32)[:, None]
        fx = np.fft.fftfreq(32)[None, :]
        f = np.sqrt(fx ** 2 + fy ** 2)
        f[0, 0] = 1.0
        out = np.empty((n, 32, 32, 3))
        for i in range(n):
            a = rng.uniform(1.0, 2.5)
            spec = (rng.standard_normal((3, 32, 32)) + 1j * rng.standard_normal((3, 32, 32))) / f ** a
            img = np.real(np.fft.ifft2(spec)).transpose(1, 2, 0)
            img = img @ (np.eye(3) * 0.5 + rng.uniform(0, 0.5, (3, 3)))
            img = (img - img.min()) / (img.max() - img.min() + 1e-9)
            out[i] = img * rng.uniform(0.5, 1.0) + rng.uniform(0, 0.3)
        return _std(np.clip(out, 0, 1))
    if kind == "leaves":         # dead-leaves model: occluding coloured discs with power-law radii
        yy, xx = np.mgrid[0:32, 0:32]
        out = np.empty((n, 32, 32, 3))
        for i in range(n):
            img = np.tile(rng.uniform(0, 1, 3), (32, 32, 1))
            for _ in range(int(rng.integers(20, 60))):
                r = 32 * rng.uniform(0.02, 0.3) ** 1.5 + 1
                cx, cy = rng.uniform(-4, 36, 2)
                m = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
                img[m] = rng.uniform(0, 1, 3)
            out[i] = img
        return _std(out)
    raise ValueError(kind)


def dreams(P, n, seed, steps=200, tv=0.3, l2=0.01, lr=0.05):
    """Model inversion: inputs optimised so that source P assigns class k (balanced) with high confidence, with TV and
    L2 priors, inside the valid pixel range, under random flips/translations (jitter). Returns (X, local class k)."""
    torch = _torch()
    rng = np.random.default_rng(seed)
    k = np.arange(n) % P["f2_W"].shape[0]
    dev = _dev(torch)
    lo = torch.tensor((0 - MEAN) / STD, dtype=torch.float32, device=dev)[None, :, None, None]
    hi = torch.tensor((1 - MEAN) / STD, dtype=torch.float32, device=dev)[None, :, None, None]
    x = torch.nn.Parameter(torch.tensor(synthetic_inputs("pink", n, rng) * 0.5, dtype=torch.float32, device=dev))
    net = tnet(torch, P["f2_W"].shape[0])
    load_into(torch, net, P)
    net.to(dev)
    for q in net.parameters():
        q.requires_grad_(False)
    opt = torch.optim.Adam([x], lr)
    tk = torch.tensor(k, device=dev)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        xj = augment(torch, x, g)
        tvl = (x[:, :, 1:] - x[:, :, :-1]).abs().mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
        loss = torch.nn.functional.cross_entropy(net(xj), tk) + tv * tvl + l2 * (x ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            x.copy_(torch.maximum(torch.minimum(x, hi), lo))
    return x.detach().cpu().numpy().astype(np.float64), k


def distill(PA, PB, init, X, steps, lr, bs=128, labels=None, label_weight=1.0, cal=None, T=2.0, seed=0, aug=True):
    """Train the merged network on data-free inputs X: within-group KL to each source on every input (group-agnostic),
    + label_weight * CE on output-position labels where labels >= 0 (dreams carry their target class), + KL to the
    calibrated 10-way concatenated teacher if cal is given. bs=None: full batch, no augmentation."""
    torch = _torch()
    torch.manual_seed(seed)
    net = tnet(torch, K)
    load_into(torch, net, init)
    ta, tb = tnet(torch, KA), tnet(torch, KB)
    load_into(torch, ta, PA)
    load_into(torch, tb, PB)
    dev = _dev(torch)
    net.to(dev)
    for m in (ta, tb):
        m.to(dev)
        for q in m.parameters():
            q.requires_grad_(False)
    Xt = torch.tensor(X, dtype=torch.float32, device=dev)
    lab = torch.tensor(labels if labels is not None else -np.ones(len(X), int), device=dev)
    opt = torch.optim.Adam(net.parameters(), lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    n = len(Xt)
    for _ in range(steps):
        ix = (torch.randint(0, n, (bs,), generator=g) if bs else torch.arange(n)).to(dev)
        xb = augment(torch, Xt[ix], g) if (aug and bs) else Xt[ix]
        z = net(xb)
        la, lb = ta(xb), tb(xb)
        lta, ltb = torch.log_softmax(la / T, 1), torch.log_softmax(lb / T, 1)
        lsa, lsb = torch.log_softmax(z[:, :KA] / T, 1), torch.log_softmax(z[:, KA:] / T, 1)
        loss = T * T * ((lta.exp() * (lta - lsa)).sum(1).mean() + (ltb.exp() * (ltb - lsb)).sum(1).mean())
        if cal is not None:
            sA, oA, sB, oB = cal
            t10 = torch.log_softmax(torch.cat([sA * la + oA, sB * lb + oB], 1), 1)
            loss = loss + (t10.exp() * (t10 - torch.log_softmax(z, 1))).sum(1).mean()
        li = lab[ix]
        m = li >= 0
        if label_weight > 0 and bool(m.any()):
            loss = loss + label_weight * torch.nn.functional.cross_entropy(z[m], li[m])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return to_np(net)
