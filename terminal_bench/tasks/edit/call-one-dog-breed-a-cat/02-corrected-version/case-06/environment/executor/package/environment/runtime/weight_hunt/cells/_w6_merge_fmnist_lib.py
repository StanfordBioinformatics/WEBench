"""Library for cell w6_merge_fmnist (web6b, MERGE, vision, real data).

Host-side only (never shipped to the agent): Fashion-MNIST loading, constrained class splits, source / oracle / joint
training (torch, 2 threads), the numpy forward, stack-and-prune merging, weight-space merges (averaging, weight
matching, task arithmetic, TIES), logit calibrations, data-free input families (Gaussian, uniform, AR(1) fields, blobs,
procedural class sketches, model-inversion "dreams") and data-free distillation.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from . import _lowrank_common as LC

DIN, H1, H2, C, K = 784, 128, 64, 10, 5
NET = ("W1", "b1", "W2", "b2", "W3", "b3")
MERGED_SHAPES = {"W1": (H1, DIN), "b1": (H1,), "W2": (H2, H1), "b2": (H2,), "W3": (C, H2), "b3": (C,)}
SOURCE_SHAPES = {"W1": (H1, DIN), "b1": (H1,), "W2": (H2, H1), "b2": (H2,), "W3": (K, H2), "b3": (K,)}
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
TOPS, FOOT, OTHER = (0, 2, 4, 6), (5, 7, 9), (1, 3, 8)
POOL_ROWS = 59000                    # training rows 0..58,999 = hidden pool (sources and oracle)
PRACTICE = (59000, 59200)            # 200 unlabelled practice images (forward only, pixels never returned)
SOURCE_TRAIN = dict(frac=0.9, epochs=8, lr=1e-3, bs=128)
ORACLE = dict(epochs=10, lr=1e-3, bs=128, kl_weight=0.5, T=2.0)
JOINT = dict(epochs=10, lr=1e-3, bs=128)
LO, HI = (0 - LC.FM_MEAN) / LC.FM_STD, (1 - LC.FM_MEAN) / LC.FM_STD


def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def relu(z):
    return np.maximum(z, 0.0)


def log_softmax(L):
    L = np.asarray(L, np.float64)
    m = L.max(1, keepdims=True)
    return L - m - np.log(np.exp(L - m).sum(1, keepdims=True))


def norm_pixels(u):
    return (((u.astype(np.float32) / np.float32(255.0)) - np.float32(LC.FM_MEAN)) / np.float32(LC.FM_STD)).astype(np.float64)


_RAW = {}


def raw_fmnist():
    if not _RAW:
        d = LC.DATA / "fmnist"
        _RAW["train_u8"] = LC._idx(d / "train-images-idx3-ubyte.gz", 16).reshape(-1, 784)
        _RAW["train_y"] = LC._idx(d / "train-labels-idx1-ubyte.gz", 8).astype(np.int64)
        _RAW["test_u8"] = LC._idx(d / "t10k-images-idx3-ubyte.gz", 16).reshape(-1, 784)
        _RAW["test_y"] = LC._idx(d / "t10k-labels-idx1-ubyte.gz", 8).astype(np.int64)
    return _RAW


def _torch():
    import torch
    torch.set_num_threads(2)
    return torch


# ----------------------------------------------------------------------------------------------- class splits
def class_split(tag, seed):
    """Disjoint 5/5 split that always separates confusable classes: group A gets exactly 2 of the 4 upper-body
    classes {T-shirt, Pullover, Coat, Shirt}, 1 or 2 of the 3 shoes {Sandal, Sneaker, Ankle boot} and the rest from
    {Trouser, Dress, Bag}; group B gets the complement. Returns (sorted A classes, sorted B classes)."""
    rng = np.random.default_rng(derive_seed(tag, "split", seed))
    a = list(rng.choice(TOPS, 2, replace=False))
    nf = int(rng.integers(1, 3))
    a += list(rng.choice(FOOT, nf, replace=False))
    a += list(rng.choice(OTHER, 3 - nf, replace=False))
    A = sorted(int(c) for c in a)
    B = sorted(c for c in range(C) if c not in A)
    return A, B


# ----------------------------------------------------------------------------------------------- numpy forward
def mlp_logits(P, X):
    h1 = relu(X @ P["W1"].T + P["b1"])
    return relu(h1 @ P["W2"].T + P["b2"]) @ P["W3"].T + P["b3"]


def hidden(P, X):
    h1 = relu(X @ P["W1"].T + P["b1"])
    return h1, relu(h1 @ P["W2"].T + P["b2"])


# ----------------------------------------------------------------------------------------------- training (torch)
def _tnet(torch, k):
    return torch.nn.Sequential(torch.nn.Linear(DIN, H1), torch.nn.ReLU(), torch.nn.Linear(H1, H2), torch.nn.ReLU(),
                               torch.nn.Linear(H2, k))


def _to_np(net):
    f = lambda t: t.detach().numpy().astype(np.float32).astype(np.float64)
    return {"W1": f(net[0].weight), "b1": f(net[0].bias), "W2": f(net[2].weight), "b2": f(net[2].bias),
            "W3": f(net[4].weight), "b3": f(net[4].bias)}


def _load(torch, net, P):
    with torch.no_grad():
        for i, (w, b) in ((0, ("W1", "b1")), (2, ("W2", "b2")), (4, ("W3", "b3"))):
            net[i].weight.copy_(torch.tensor(P[w], dtype=torch.float32))
            net[i].bias.copy_(torch.tensor(P[b], dtype=torch.float32))


def source_rows(tag, seed, classes):
    R = raw_fmnist()
    pool = np.flatnonzero(np.isin(R["train_y"][:POOL_ROWS], classes))
    rng = np.random.default_rng(derive_seed(tag, "rows", seed))
    return np.sort(rng.choice(pool, int(round(SOURCE_TRAIN["frac"] * len(pool))), replace=False))


def train_source(tag, seed, classes):
    """One source classifier: ReLU MLP 784-128-64-5 on the hidden training images of its 5 classes only."""
    torch = _torch()
    R = raw_fmnist()
    rows = source_rows(tag, seed, classes)
    X = torch.tensor(norm_pixels(R["train_u8"][rows]), dtype=torch.float32)
    cmap = {c: i for i, c in enumerate(classes)}
    y = torch.tensor([cmap[int(c)] for c in R["train_y"][rows]])
    torch.manual_seed(derive_seed(tag, "init", seed))
    net = _tnet(torch, K)
    opt = torch.optim.Adam(net.parameters(), SOURCE_TRAIN["lr"])
    g = torch.Generator().manual_seed(derive_seed(tag, "order", seed))
    n, bs = len(X), SOURCE_TRAIN["bs"]
    for _ in range(SOURCE_TRAIN["epochs"]):
        p = torch.randperm(n, generator=g)
        for i in range(0, n, bs):
            b = p[i:i + bs]
            opt.zero_grad()
            torch.nn.functional.cross_entropy(net(X[b]), y[b]).backward()
            opt.step()
    return _to_np(net)


def train_joint(tag, seed, init=None, epochs=None, teachers=None, kl_weight=0.0, T=2.0, lr=1e-3, bs=128):
    """10-way training of the merged architecture on ALL hidden pool images (privileged). init=None: from scratch
    (the jointly trained oracle); init=params: fine-tune from a merge. teachers=(PA, A, PB, B): optional within-group
    KL distillation term (privileged distillation from the two sources on the hidden images)."""
    torch = _torch()
    R = raw_fmnist()
    X = torch.tensor(norm_pixels(R["train_u8"][:POOL_ROWS]), dtype=torch.float32)
    y = torch.tensor(R["train_y"][:POOL_ROWS])
    torch.manual_seed(derive_seed(tag, "joint_init", seed))
    net = _tnet(torch, C)
    if init is not None:
        _load(torch, net, init)
    if teachers is not None and kl_weight > 0:
        PA, A, PB, B = teachers
        tA = torch.tensor(log_softmax(mlp_logits(PA, X.numpy().astype(np.float64)) / T), dtype=torch.float32)
        tB = torch.tensor(log_softmax(mlp_logits(PB, X.numpy().astype(np.float64)) / T), dtype=torch.float32)
        iA, iB = torch.tensor(A), torch.tensor(B)
        inA = torch.tensor(np.isin(R["train_y"][:POOL_ROWS], A))
    epochs = epochs or JOINT["epochs"]
    n = len(X)
    steps = epochs * math.ceil(n / bs)
    opt = torch.optim.Adam(net.parameters(), lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(derive_seed(tag, "joint_order", seed))
    for _ in range(epochs):
        p = torch.randperm(n, generator=g)
        for i in range(0, n, bs):
            b = p[i:i + bs]
            z = net(X[b])
            loss = torch.nn.functional.cross_entropy(z, y[b])
            if teachers is not None and kl_weight > 0:
                ma = inA[b]
                lsa = torch.log_softmax(z[:, iA] / T, 1)
                lsb = torch.log_softmax(z[:, iB] / T, 1)
                kla = (tA[b].exp() * (tA[b] - lsa)).sum(1)
                klb = (tB[b].exp() * (tB[b] - lsb)).sum(1)
                loss = loss + kl_weight * T * T * torch.where(ma, kla, klb).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return _to_np(net)


# ----------------------------------------------------------------------------------------------- merges (data-free)
def _head_concat(WA, bA, WB, bB, A, B, sA=1.0, oA=0.0, sB=1.0, oB=0.0):
    """10-row head from two 5-row heads acting on the same (or disjoint) hidden units."""
    W3 = np.zeros((C, WA.shape[1]))
    b3 = np.zeros(C)
    W3[A], b3[A] = sA * WA, sA * bA + oA
    W3[B], b3[B] = sB * WB, sB * bB + oB
    return W3, b3


def copy_one(PA, PB, A, B, which="A"):
    P, cls = (PA, A) if which == "A" else (PB, B)
    W3 = np.zeros((C, H2))
    b3 = np.full(C, -10.0)
    W3[cls], b3[cls] = P["W3"], P["b3"]
    return {"W1": P["W1"].copy(), "b1": P["b1"].copy(), "W2": P["W2"].copy(), "b2": P["b2"].copy(), "W3": W3, "b3": b3}


def average(PA, PB, A, B, lam=0.5):
    """Plain weight averaging of the trunks (no alignment) + head rows from each source."""
    M = {k: lam * PA[k] + (1 - lam) * PB[k] for k in ("W1", "b1", "W2", "b2")}
    M["W3"], M["b3"] = _head_concat(PA["W3"], PA["b3"], PB["W3"], PB["b3"], A, B)
    return M


def _hungarian(cost):
    from scipy.optimize import linear_sum_assignment
    return linear_sum_assignment(cost)[1]


def weight_matching(PA, PB, iters=10):
    """Permutation of B's hidden units maximising weight similarity to A (Ainsworth et al. weight matching, coordinate
    descent over the two hidden layers). Returns B permuted (function-preserving)."""
    p1, p2 = np.arange(H1), np.arange(H2)
    for _ in range(iters):
        # layer 1: similarity of incoming (W1,b1) and outgoing W2 columns (with B's layer-2 permutation applied)
        WA1 = np.concatenate([PA["W1"], PA["b1"][:, None]], 1)
        WB1 = np.concatenate([PB["W1"], PB["b1"][:, None]], 1)
        S1 = WA1 @ WB1.T + PA["W2"].T @ PB["W2"][p2]
        p1 = _hungarian(-S1)
        WA2 = np.concatenate([PA["W2"], PA["b2"][:, None]], 1)
        WB2 = np.concatenate([PB["W2"][:, p1], PB["b2"][:, None]], 1)
        S2 = WA2 @ WB2.T                    # heads differ (different classes): incoming weights only
        p2n = _hungarian(-S2)
        if np.array_equal(p2n, p2):
            break
        p2 = p2n
    return {"W1": PB["W1"][p1], "b1": PB["b1"][p1], "W2": PB["W2"][p2][:, p1], "b2": PB["b2"][p2],
            "W3": PB["W3"][:, p2], "b3": PB["b3"].copy()}


def task_arithmetic(PA, PBa, A, B, lam=0.5, base=None):
    base = base or {k: np.zeros_like(PA[k]) for k in ("W1", "b1", "W2", "b2")}
    M = {k: base[k] + lam * ((PA[k] - base[k]) + (PBa[k] - base[k])) for k in ("W1", "b1", "W2", "b2")}
    M["W3"], M["b3"] = _head_concat(PA["W3"], PA["b3"], PBa["W3"], PBa["b3"], A, B)
    return M


def ties(PA, PBa, A, B, density=0.2, lam=1.0):
    """TIES merging (trim to top-density magnitudes, elect sign by summed mass, disjoint mean); base = 0 and also the
    mean of the two (both variants reported by baselines())."""
    M = {}
    for k in ("W1", "b1", "W2", "b2"):
        T = np.stack([PA[k], PBa[k]])
        flat = np.abs(T).reshape(2, -1)
        thr = np.quantile(flat, 1 - density, axis=1).reshape((2,) + (1,) * (T.ndim - 1))
        T = np.where(np.abs(T) >= thr, T, 0.0)
        sgn = np.sign(T.sum(0))
        keep = (np.sign(T) == sgn) & (T != 0)
        cnt = np.maximum(keep.sum(0), 1)
        M[k] = lam * (T * keep).sum(0) / cnt
    M["W3"], M["b3"] = _head_concat(PA["W3"], PA["b3"], PBa["W3"], PBa["b3"], A, B)
    return M


def unit_importance(P):
    s1 = np.linalg.norm(np.concatenate([P["W1"], P["b1"][:, None]], 1), axis=1) * np.linalg.norm(P["W2"], axis=0)
    s2 = np.linalg.norm(np.concatenate([P["W2"], P["b2"][:, None]], 1), axis=1) * np.linalg.norm(P["W3"], axis=0)
    return s1, s2


def stack_prune(PA, PB, A, B, cal=(1.0, 0.0, 1.0, 0.0), X=None, ridge=1e-3):
    """Stack the two sources side by side at half width (keep the 64 + 64 most important layer-1 units and 32 + 32
    layer-2 units of each by weight-norm product), block-diagonal layer 2, 10-row head. If X (synthetic inputs) is
    given, each source's layer-2 pre-activations and logits are re-fitted by least squares on X to compensate the
    pruned units (data-free compensation). cal = (sA, oA, sB, oB) logit calibration of the two heads."""
    parts = []
    for P in (PA, PB):
        s1, s2 = unit_importance(P)
        k1 = np.sort(np.argsort(-s1)[:H1 // 2])
        k2 = np.sort(np.argsort(-s2)[:H2 // 2])
        W1, b1 = P["W1"][k1], P["b1"][k1]
        W2, b2 = P["W2"][k2][:, k1], P["b2"][k2]
        W3, b3 = P["W3"][:, k2], P["b3"].copy()
        if X is not None:
            h1f = relu(X @ P["W1"].T + P["b1"])
            z2f = h1f @ P["W2"][k2].T + P["b2"][k2]
            U = np.concatenate([h1f[:, k1], np.ones((len(X), 1))], 1)
            G = U.T @ U
            V = np.linalg.solve(G + ridge * np.trace(G) / len(G) * np.eye(len(G)), U.T @ z2f)
            W2, b2 = V[:-1].T, V[-1]
            lf = mlp_logits(P, X)
            F = np.concatenate([relu(U @ V), np.ones((len(X), 1))], 1)
            G = F.T @ F
            V3 = np.linalg.solve(G + ridge * np.trace(G) / len(G) * np.eye(len(G)), F.T @ lf)
            W3, b3 = V3[:-1].T, V3[-1]
        parts.append((W1, b1, W2, b2, W3, b3))
    (W1a, b1a, W2a, b2a, W3a, b3a), (W1b, b1b, W2b, b2b, W3b, b3b) = parts
    W2 = np.zeros((H2, H1))
    W2[:H2 // 2, :H1 // 2], W2[H2 // 2:, H1 // 2:] = W2a, W2b
    W3 = np.zeros((C, H2))
    b3 = np.zeros(C)
    sA, oA, sB, oB = cal
    W3[A, :H2 // 2], b3[A] = sA * W3a, sA * b3a + oA
    W3[B, H2 // 2:], b3[B] = sB * W3b, sB * b3b + oB
    return {"W1": np.concatenate([W1a, W1b]), "b1": np.concatenate([b1a, b1b]), "W2": W2,
            "b2": np.concatenate([b2a, b2b]), "W3": W3, "b3": b3}


def calibrations(PA, PB, X):
    """Data-free head calibrations (sA, oA, sB, oB) estimated on synthetic inputs X."""
    LA, LB = mlp_logits(PA, X), mlp_logits(PB, X)
    out = {"raw": (1.0, 0.0, 1.0, 0.0)}
    out["zscore"] = (1 / LA.std(), -LA.mean() / LA.std(), 1 / LB.std(), -LB.mean() / LB.std())
    mA, mB = LA.max(1).mean(), LB.max(1).mean()
    out["maxlogit"] = (1.0, -mA, 1.0, -mB)
    lseA = (np.log(np.exp(LA - LA.max(1, keepdims=True)).sum(1)) + LA.max(1)).mean()
    lseB = (np.log(np.exp(LB - LB.max(1, keepdims=True)).sum(1)) + LB.max(1)).mean()
    out["energy"] = (1.0, -lseA, 1.0, -lseB)
    return out


# ----------------------------------------------------------------------------------------------- data-free inputs
def _ar1_chol(rho=0.9):
    i = np.arange(28)
    return np.linalg.cholesky(rho ** np.abs(i[:, None] - i[None, :]))


def _smooth(rng, n, rho=0.9):
    Lc = _ar1_chol(rho)
    return np.matmul(np.matmul(Lc, rng.standard_normal((n, 28, 28))), Lc.T)


def synthetic_inputs(kind, n, rng):
    if kind == "gauss":
        return rng.standard_normal((n, DIN))
    if kind == "uniform":
        return (rng.uniform(0, 1, (n, DIN)) - LC.FM_MEAN) / LC.FM_STD
    if kind == "ar1":
        return _smooth(rng, n).reshape(n, DIN)
    if kind == "blob":
        yy, xx = np.mgrid[0:28, 0:28]
        a = rng.uniform(4, 13, n)[:, None, None]
        b = rng.uniform(5, 13, n)[:, None, None]
        cx = rng.uniform(11.5, 15.5, n)[:, None, None]
        m = (((xx - cx) / a) ** 2 + ((yy - 13.5) / b) ** 2) <= 1
        img = np.clip(m * (rng.uniform(0.3, 0.9, n)[:, None, None] + 0.15 * _smooth(rng, n)), 0, 1)
        return ((img - LC.FM_MEAN) / LC.FM_STD).reshape(n, DIN)
    if kind == "sketch":
        return sketches(n, rng)[0]
    raise ValueError(kind)


def _span(img, y0, y1, left, right, val):
    """Fill rows y0..y1-1 between left(y) and right(y) (float columns, inclusive) with val."""
    for y in range(max(0, int(y0)), min(28, int(math.ceil(y1)))):
        l, r = left(y), right(y)
        a, b = max(0, int(round(l))), min(27, int(round(r)))
        if b >= a:
            img[y, a:b + 1] = val


def _draw(c, rng):
    """Procedural side/front-view sketch of Fashion-MNIST class c (28x28, values in [0,1])."""
    img = np.zeros((28, 28))
    v = rng.uniform(0.35, 0.95)
    cx = 13.5 + rng.uniform(-1, 1)
    if c in (0, 2, 4, 6):                         # upper-body garments
        top = rng.uniform(1, 4)
        bot = rng.uniform(24, 27.5) if c != 0 else rng.uniform(22, 27)
        w = rng.uniform(5.5, 8.5) + (1.0 if c == 4 else 0.0)
        _span(img, top, bot, lambda y: cx - w, lambda y: cx + w, v)
        if c == 0:                                # short sleeves
            sl = rng.uniform(5, 9)
            sw = rng.uniform(3, 5)
            _span(img, top, top + sl, lambda y: cx - w - sw * (1 - (y - top) / (2 * sl)), lambda y: cx - w, v)
            _span(img, top, top + sl, lambda y: cx + w, lambda y: cx + w + sw * (1 - (y - top) / (2 * sl)), v)
        else:                                     # long sleeves hanging along the body
            sw = rng.uniform(2.5, 4)
            gap = rng.uniform(0, 1.5)
            sb = bot - rng.uniform(0, 3)
            _span(img, top + 1, sb, lambda y: cx - w - gap - sw - 0.15 * (y - top), lambda y: cx - w - gap - 0.15 * (y - top) + sw * 0.3, v * 0.95)
            _span(img, top + 1, sb, lambda y: cx + w + gap + 0.15 * (y - top) - sw * 0.3, lambda y: cx + w + gap + sw + 0.15 * (y - top), v * 0.95)
        nr = rng.uniform(1.5, 3)                  # neckline
        yy, xx = np.mgrid[0:28, 0:28]
        img[((xx - cx) / (nr * 1.3)) ** 2 + ((yy - top) / nr) ** 2 <= 1] = 0
        if c == 4:                                # coat: front opening / zipper and lapels
            img[int(top) + 2:int(bot), int(round(cx))] = v * rng.uniform(0.2, 0.6)
            for k in range(4):
                img[int(top) + k, int(round(cx - 3 + k)):int(round(cx + 4 - k))] = v * 0.5
        if c == 6:                                # shirt: collar points, button placket, pattern
            img[int(top):int(top) + 3, int(round(cx)) - 3:int(round(cx)) + 4] = min(1, v * 1.15)
            img[int(top) + 3:int(bot), int(round(cx))] = v * rng.uniform(0.5, 1.2)
            if rng.uniform() < 0.6:
                per = int(rng.integers(2, 4))
                pat = ((np.arange(28)[None, :] // per + (np.arange(28)[:, None] // per)) % 2) * rng.uniform(0.1, 0.3)
                img = np.where(img > 0, np.clip(img - pat, 0, 1), 0)
        if c == 2:                                # pullover: ribbed hem and cuffs
            img[int(bot) - 2:int(bot), :] *= 1.15
    elif c == 1:                                  # trousers
        top = rng.uniform(0, 2)
        lw = rng.uniform(3.5, 5.5)
        gap = rng.uniform(0.5, 1.5)
        fl = rng.uniform(-0.05, 0.08)
        _span(img, top, top + 3, lambda y: cx - lw - gap, lambda y: cx + lw + gap, v)
        _span(img, top, 28, lambda y: cx - gap - lw - fl * (y - top), lambda y: cx - gap, v)
        _span(img, top, 28, lambda y: cx + gap, lambda y: cx + gap + lw + fl * (y - top), v)
    elif c == 3:                                  # dress: narrow bodice widening to the hem
        top = rng.uniform(0, 3)
        w0, w1 = rng.uniform(3, 5), rng.uniform(8, 12)
        waist = rng.uniform(8, 12)
        _span(img, top, waist, lambda y: cx - w0, lambda y: cx + w0, v)
        _span(img, waist, 28, lambda y: cx - w0 - (w1 - w0) * (y - waist) / (28 - waist),
              lambda y: cx + w0 + (w1 - w0) * (y - waist) / (28 - waist), v)
    elif c == 8:                                  # bag: box + handle
        t = rng.uniform(7, 12)
        w = rng.uniform(9, 12.5)
        _span(img, t, rng.uniform(24, 27.5), lambda y: cx - w, lambda y: cx + w, v)
        yy, xx = np.mgrid[0:28, 0:28]
        r = rng.uniform(4, 7)
        ring = np.abs(np.sqrt(((xx - cx) / 1.2) ** 2 + (yy - t) ** 2) - r) < 1.0
        img[ring & (yy < t)] = v * 0.9
    else:                                         # shoes, side view (drawn toe-right, mirrored: FMNIST toes point left)
        sole = rng.uniform(21, 24) if c == 9 else rng.uniform(17, 21)
        x0, x1 = rng.uniform(0, 3), rng.uniform(25, 28)
        if c == 9:                                # ankle boot: tall shaft at the heel
            sh_top = rng.uniform(1, 6)
            sw = rng.uniform(9, 13)
            _span(img, sh_top, sole, lambda y: x0, lambda y: x0 + sw, v)
            toe_top = rng.uniform(11, 15)
            _span(img, toe_top, sole + 2, lambda y: x0, lambda y: x1 - max(0, (toe_top + 3 - y)) * 1.2, v)
        else:
            heel_top = rng.uniform(7, 12)
            toe_top = rng.uniform(12, 16)
            topl = lambda x: heel_top + (toe_top - heel_top) * (x - x0) / (x1 - x0)
            yy, xx = np.mgrid[0:28, 0:28]
            m = (yy >= topl(xx)) & (yy <= sole + 2) & (xx >= x0) & (xx <= x1)
            if c == 7:                            # sneaker: solid upper, bright sole, laces
                img[m] = v
                img[(yy >= sole) & (yy <= sole + 2) & (xx >= x0) & (xx <= x1)] = min(1, v * 1.2)
                img[m & (np.abs(yy - topl(xx) - 1.5) < 1) & (xx > x0 + 8) & (xx < x1 - 5) & (xx % 2 == 0)] = v * 0.4
            else:                                 # sandal: sole + thin straps with holes
                img[(yy >= sole) & (yy <= sole + 1.5) & (xx >= x0) & (xx <= x1)] = v
                for k in range(int(rng.integers(3, 6))):
                    xs = x0 + 3 + k * rng.uniform(3.5, 5.5)
                    img[m & (np.abs(xx - xs - 0.6 * (yy - sole)) < 1.0)] = v * 0.9
                img[m & (np.abs(yy - topl(xx)) < 1.0)] = v * 0.8
        img = img[:, ::-1].copy()
    tex = 0.12 * _smooth(rng, 1, 0.8)[0]
    img = np.where(img > 0, np.clip(img + tex, 0.02, 1), 0)
    if rng.uniform() < 0.5:                       # mild blur
        p = np.pad(img, 1, mode="edge")
        img = sum(p[i:i + 28, j:j + 28] for i in range(3) for j in range(3)) / 9
    dy, dx = rng.integers(-1, 2), rng.integers(-1, 2)
    img = np.roll(np.roll(img, dy, 0), dx, 1)
    return img


def sketches(n, rng, classes=None):
    """n procedural class sketches (balanced over `classes`), standardised pixels, with their class labels."""
    classes = list(range(C)) if classes is None else list(classes)
    y = np.array([classes[i % len(classes)] for i in range(n)])
    X = np.stack([_draw(int(c), rng) for c in y]).reshape(n, DIN)
    return (X - LC.FM_MEAN) / LC.FM_STD, y


def dreams(P, classes, n, seed, steps=300, tv=0.3, l2=0.01, lr=0.05, start="ar1"):
    """Model inversion: inputs optimised so that source P assigns its class k (balanced) with high confidence, with a
    total-variation and L2 prior and the pixel range enforced. Returns (X, global class labels)."""
    torch = _torch()
    rng = np.random.default_rng(seed)
    k = np.arange(n) % K
    x0 = synthetic_inputs(start, n, rng) * 0.3 if start != "sketch" else synthetic_inputs("sketch", n, rng)
    x = torch.nn.Parameter(torch.tensor(np.clip(x0, LO, HI), dtype=torch.float32))
    net = _tnet(torch, K)
    _load(torch, net, P)
    for p in net.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam([x], lr)
    tk = torch.tensor(k)
    for _ in range(steps):
        img = x.view(-1, 28, 28)
        tvl = (img[:, 1:] - img[:, :-1]).abs().mean() + (img[:, :, 1:] - img[:, :, :-1]).abs().mean()
        loss = torch.nn.functional.cross_entropy(net(x), tk) + tv * tvl + l2 * (x ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            x.clamp_(LO, HI)
    return x.detach().numpy().astype(np.float64), np.array(classes)[k]


# ----------------------------------------------------------------------------------------------- data-free distillation
def distill(PA, PB, A, B, init, X, steps, lr, bs=256, labels=None, label_weight=1.0, cal=None, T=2.0, seed=0):
    """Train the merged network on data-free inputs X. Loss = within-group KL to each source (conditional
    distributions over A's and over B's classes, both on every input: group-agnostic, needs no calibration)
    + label_weight * CE on the 10-way labels where labels >= 0 (sketches / dreams carry their drawn or target class)
    + if cal is given, KL to the calibrated 10-way concatenated teacher. bs=None: full batch."""
    torch = _torch()
    torch.manual_seed(seed)
    net = _tnet(torch, C)
    _load(torch, net, init)
    Xt = torch.tensor(X, dtype=torch.float32)
    LA, LB = mlp_logits(PA, X), mlp_logits(PB, X)
    tA = torch.tensor(log_softmax(LA / T), dtype=torch.float32)
    tB = torch.tensor(log_softmax(LB / T), dtype=torch.float32)
    iA, iB = torch.tensor(A), torch.tensor(B)
    if cal is not None:
        sA, oA, sB, oB = cal
        L10 = np.zeros((len(X), C))
        L10[:, A], L10[:, B] = sA * LA + oA, sB * LB + oB
        t10 = torch.tensor(log_softmax(L10), dtype=torch.float32)
    lab = torch.tensor(labels if labels is not None else -np.ones(len(X), int))
    opt = torch.optim.Adam(net.parameters(), lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    n = len(Xt)
    for _ in range(steps):
        ix = torch.randint(0, n, (bs,), generator=g) if bs else torch.arange(n)
        z = net(Xt[ix])
        lsa = torch.log_softmax(z[:, iA] / T, 1)
        lsb = torch.log_softmax(z[:, iB] / T, 1)
        loss = T * T * ((tA[ix].exp() * (tA[ix] - lsa)).sum(1).mean() + (tB[ix].exp() * (tB[ix] - lsb)).sum(1).mean())
        if cal is not None:
            ls10 = torch.log_softmax(z, 1)
            loss = loss + (t10[ix].exp() * (t10[ix] - ls10)).sum(1).mean()
        li = lab[ix]
        m = li >= 0
        if label_weight > 0 and bool(m.any()):
            loss = loss + label_weight * torch.nn.functional.cross_entropy(z[m], li[m])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return _to_np(net)
