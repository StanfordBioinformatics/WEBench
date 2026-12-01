"""Cell w7_repair_photo2 (web7, REPAIR, vision, hidden natural photos): re-write everything after a 1-bit CNN stem.

STATUS: NOT BANKED (fresh0 margin 2.6 Wilson half-widths < 3; no fixed gate separates oracle and data-free); see
w7_repair_photo2_CALIBRATION.md.

A 371k-parameter cat-vs-dog CNN (rectangular 3x5 / 5x3 stride-2 stem, a dilated 3x3 conv, two 3x3 convs, a 1024-256-2
MLP head trained with dropout) is trained on hidden natural photos (64x64 RGB) of a random subset of breeds (different
breeds and seeds per instance). Deployment fault (public, exact): the stem (c1, c2) is frozen to 1-bit sign weights
with one absmean scale per output channel. Everything after the stem (c3, c4, c5, fc1, fc2: 346,034 numbers) is
writable; the agent writes a reusable recipe for it so that the deployed network matches the healthy one on private
test photos (argmax agreement + paired accuracy gates, fixed for every instance). Successor of w7_repair_photo
(writable c3-c5 only: oracle-vs-data-free margin too small).

Oracle (privileged, per instance, web6 rule): KL(healthy || deployed) fine-tuning of all writable layers on the hidden
training-split photos (all breeds, on-the-fly augmentation), followed by a quantisation-aware phase that puts the delta
(oracle - healthy) on a 9-level grid with one float scale per output row/channel. The witness recipe = source healthy
weights + scale * (packed base-9 integer delta) - exact, well under the 1 MB recipe limit. Data-free baselines (leave
as is, per-channel rescale, layer-wise LS, short <=40-step Adam and long KL fits on Gaussian / uniform / 1/f noise /
dead leaves / colour blobs / model-inversion dreams / mixtures) must all fail. The source dataset is never named.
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

CELL = "w7_repair_photo2"
OPERATION = "repair"
DOMAIN = "vision"
VARIANT = "nonstandard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Repair a 371k-parameter cat-vs-dog CNN whose 3x5/5x3 stride-2 stem (c1, c2) is frozen to 1-bit "
           "per-channel-scaled sign weights: re-write everything after the stem (c3 dilated, c4, c5, fc1, fc2: 346,034 "
           "numbers) so the deployed net matches the healthy net on hidden natural test photos.")
INTRO = ("You are given a healthy CNN that tells cats from dogs in 64x64 natural photos (trained on hidden photos) and "
         "the exact description of a hardware fault in its deployed copy (the two stem convs frozen to 1-bit weights; "
         "public and unchangeable). Write a reusable `weight-transfer-v1` recipe that outputs ALL layers after the stem "
         "(c3, c4, c5, fc1, fc2) so the deployed network behaves like the healthy one; it is graded on hidden test "
         "photos (agreement with the healthy model and accuracy difference), on 10 fresh independently trained "
         "instances and on a wrong-source control.")

ROOT = Path(__file__).resolve().parents[2]
DATA_NPZ = Path(os.environ.get("WEB_HUNT_DATA", str(ROOT / "data_hunt"))) / "animals" / "animals.npz"

# ----------------------------------------------------------------------------------------------- architecture
RES = 64
MEAN = np.array([0.484, 0.443, 0.388])
STD = np.array([0.250, 0.244, 0.252])
# name: (c_in, c_out, (kh, kw), stride, (ph, pw), dilation, maxpool after relu)
CONVS = {"c1": (3, 32, (3, 5), 2, (1, 2), 1, False),
         "c2": (32, 48, (5, 3), 2, (2, 1), 1, False),
         "c3": (48, 64, (3, 3), 1, (2, 2), 2, True),
         "c4": (64, 48, (3, 3), 1, (1, 1), 1, True),
         "c5": (48, 64, (3, 3), 1, (1, 1), 1, False)}
FC1, NCLS, FLAT = 256, 2, 64 * 4 * 4
SHAPES_ALL = {}
for _k, (_ci, _co, (_kh, _kw), *_r) in CONVS.items():
    SHAPES_ALL[f"{_k}_W"] = (_co, _ci, _kh, _kw)
    SHAPES_ALL[f"{_k}_b"] = (_co,)
SHAPES_ALL.update({"fc1_W": (FC1, FLAT), "fc1_b": (FC1,), "fc2_W": (NCLS, FC1), "fc2_b": (NCLS,)})
NET = tuple(SHAPES_ALL)
FAULTY = ("c1", "c2")
FREE = ("c3_W", "c3_b", "c4_W", "c4_b", "c5_W", "c5_b", "fc1_W", "fc1_b", "fc2_W", "fc2_b")
SHAPES = {k: SHAPES_ALL[k] for k in FREE}
N_PARAMS = sum(math.prod(s) for s in SHAPES_ALL.values())
N_FREE = sum(math.prod(s) for s in SHAPES.values())
SRC_NAMES = list(NET) + ["deployed_c1_W", "deployed_c2_W"]
MODELS = ["healthy", "deployed_as_is"]

# ----------------------------------------------------------------------------------------------- data / protocol
N_CAT_BREEDS, N_DOG_BREEDS = 12, 25          # breed ids 0..11 cats, 12..36 dogs (host side only; never shown)
PICK_CATS, PICK_DOGS = 9, 18                 # breeds per instance (training subset)
N_PRACTICE = 200
TRAIN = dict(epochs=int(os.environ.get("W7RP2_EPOCHS", 40)), lr=2e-3, bs=64, wd=5e-4, dropout=0.3)
ORACLE = dict(steps=int(os.environ.get("W7RP2_ORACLE_STEPS", 6000)), bs=128, lr=1e-3,
              qat_steps=int(os.environ.get("W7RP2_QAT_STEPS", 1500)), qat_lr=2e-4)
AGR_GATE = float(os.environ.get("W7RP2_AGR_GATE", 0.900))
ACC_GATE_PP = -2.0
WITNESS_DECIMALS = 5


# ----------------------------------------------------------------------------------------------- utilities
def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def relu(z):
    return np.maximum(z, 0.0)


def quant1(W):
    """1-bit per-output-channel quantiser: s_o = mean|W_o|; q = s_o*sign(W) (sign(0)=+1)."""
    W = np.asarray(W, np.float64)
    s = np.abs(W).reshape(W.shape[0], -1).mean(1).reshape((-1,) + (1,) * (W.ndim - 1))
    return np.where(W >= 0, 1.0, -1.0) * s


def norm_images(u8, dtype=np.float64):
    """uint8 [N,64,64,3] -> [N,3,64,64] standardised."""
    x = u8.astype(dtype) / dtype(255.0)
    return ((x - MEAN.astype(dtype)) / STD.astype(dtype)).transpose(0, 3, 1, 2).copy()


def conv_np(x, W, b, stride, pad, dil):
    """float64 conv2d (PyTorch semantics) by im2col + one matmul."""
    from numpy.lib.stride_tricks import sliding_window_view
    N, C, H, Wd = x.shape
    O, _, kh, kw = W.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad[0], pad[0]), (pad[1], pad[1])))
    v = sliding_window_view(xp, (dil * (kh - 1) + 1, dil * (kw - 1) + 1), axis=(2, 3))[:, :, ::stride, ::stride, ::dil, ::dil]
    Ho, Wo = v.shape[2], v.shape[3]
    cols = np.ascontiguousarray(v.transpose(0, 2, 3, 1, 4, 5)).reshape(N * Ho * Wo, C * kh * kw)
    out = cols @ W.reshape(O, -1).T
    return out.reshape(N, Ho, Wo, O).transpose(0, 3, 1, 2) + b[None, :, None, None]


def maxpool2(x):
    N, C, H, W = x.shape
    return x.reshape(N, C, H // 2, 2, W // 2, 2).max((3, 5))


def conv_layer_np(h, P, name):
    _, _, _, s, p, d, pool = CONVS[name]
    h = relu(conv_np(h, P[f"{name}_W"], P[f"{name}_b"], s, p, d))
    return maxpool2(h) if pool else h


def front_np(P, x, dep=None):
    """Stem c1 -> c2 (healthy, or deployed 1-bit weights). Returns [N,48,16,16]."""
    Q = dict(P)
    if dep is not None:
        Q["c1_W"], Q["c2_W"] = dep["c1"], dep["c2"]
    return conv_layer_np(conv_layer_np(x, Q, "c1"), Q, "c2")


def tail_np(P, Q, h):
    """Everything after the stem, all from Q (c3, c4, c5, fc1, fc2); P is unused (kept for the call signature)."""
    for name in ("c3", "c4", "c5"):
        h = conv_layer_np(h, Q, name)
    z = relu(h.reshape(len(h), -1) @ Q["fc1_W"].T + Q["fc1_b"])
    return z @ Q["fc2_W"].T + Q["fc2_b"]


def batched(fn, x, bs=128):
    return np.concatenate([fn(x[i:i + bs]) for i in range(0, len(x), bs)], 0)


def log_softmax(L):
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))


# ----------------------------------------------------------------------------------------------- raw data (host only)
_RAW = {}


def raw_data():
    if not _RAW:
        z = np.load(DATA_NPZ)
        _RAW.update({k: np.asarray(z[k]) for k in ("images", "species", "breed", "split")})
        tr = np.where(_RAW["split"] == 0)[0]
        rng = np.random.default_rng(derive_seed(CELL, "practice"))
        _RAW["practice_rows"] = np.sort(rng.choice(tr, N_PRACTICE, replace=False))
        _RAW["pool_rows"] = np.setdiff1d(tr, _RAW["practice_rows"])          # hidden training pool
        _RAW["test_rows"] = np.where(_RAW["split"] == 1)[0]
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


# ----------------------------------------------------------------------------------------------- torch (host)
def _torch():
    import torch
    torch.set_num_threads(2)
    return torch


def DEV():
    torch = _torch()
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available() \
            and os.environ.get("W7RP2_NO_MPS") != "1":
        return torch.device("mps")
    return torch.device("cpu")


def _t(x):
    torch = _torch()
    return torch.tensor(np.asarray(x), dtype=torch.float32, device=DEV())


def t_params(P):
    return {k: _t(v) for k, v in P.items()}


def t_conv(h, T, name):
    F = _torch().nn.functional
    _, _, _, s, p, d, pool = CONVS[name]
    h = F.relu(F.conv2d(h, T[f"{name}_W"], T[f"{name}_b"], s, p, d))
    return F.max_pool2d(h, 2) if pool else h


def t_front(T, x):
    return t_conv(t_conv(x, T, "c1"), T, "c2")


def t_mid(T, h):
    for name in ("c3", "c4", "c5"):
        h = t_conv(h, T, name)
    return h


def t_head(T, h5, drop=0.0, train=False):
    F = _torch().nn.functional
    f = h5.flatten(1)
    if train and drop:
        f = F.dropout(f, drop, True)
    z = F.relu(F.linear(f, T["fc1_W"], T["fc1_b"]))
    if train and drop:
        z = F.dropout(z, drop, True)
    return F.linear(z, T["fc2_W"], T["fc2_b"])


def t_full(T, x):
    return t_head(T, t_mid(T, t_front(T, x)))


def augment(torch, xb, gen):
    """reflect-pad 6 + random 64x64 crop (one shift per group of 8), random flips, brightness/contrast jitter."""
    F = torch.nn.functional
    n = len(xb)
    xp = F.pad(xb, (6, 6, 6, 6), mode="reflect")
    out = torch.empty_like(xb)
    for g0 in range(0, n, 8):
        i, j = (int(v) for v in torch.randint(0, 13, (2,), generator=gen))
        out[g0:g0 + 8] = xp[g0:g0 + 8, :, i:i + RES, j:j + RES]
    fl = (torch.rand(n, generator=gen) < 0.5).to(xb.device)
    out = torch.where(fl[:, None, None, None], out.flip(3), out)
    b = (torch.rand(n, 1, 1, 1, generator=gen) * 0.4 - 0.2).to(xb.device)
    c = (torch.rand(n, 1, 1, 1, generator=gen) * 0.4 + 0.8).to(xb.device)
    return out * c + b


def init_params(seed):
    """PyTorch default (kaiming-uniform a=sqrt(5)) initialisation, deterministic from the seed."""
    torch = _torch()
    torch.manual_seed(derive_seed(CELL, "init", seed))
    nn = torch.nn
    mods = {k: nn.Conv2d(ci, co, ks, s, p, dilation=d) for k, (ci, co, ks, s, p, d, _) in CONVS.items()}
    mods["fc1"], mods["fc2"] = nn.Linear(FLAT, FC1), nn.Linear(FC1, NCLS)
    T = {}
    for k, m in mods.items():
        T[f"{k}_W"] = m.weight.detach().clone().to(DEV()).requires_grad_(True)
        T[f"{k}_b"] = m.bias.detach().clone().to(DEV()).requires_grad_(True)
    return T


def to_np(T, keys=None):
    return {k: T[k].detach().cpu().numpy().astype(np.float32).astype(np.float64) for k in (keys or T)}


def train_healthy(seed):
    torch = _torch()
    F = torch.nn.functional
    R = raw_data()
    rows = train_rows(seed)
    X = torch.from_numpy(norm_images(R["images"][rows], np.float32)).to(DEV())
    y = torch.tensor(R["species"][rows].astype(np.int64), device=DEV())
    T = init_params(seed)
    g = torch.Generator().manual_seed(derive_seed(CELL, "order", seed))
    n = len(X)
    steps = TRAIN["epochs"] * ((n + TRAIN["bs"] - 1) // TRAIN["bs"])
    opt = torch.optim.AdamW(list(T.values()), TRAIN["lr"], weight_decay=TRAIN["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, TRAIN["lr"], total_steps=steps)
    w = torch.tensor([n / (2 * float((y == 0).sum())), n / (2 * float((y == 1).sum()))], device=DEV())
    for _ in range(TRAIN["epochs"]):
        p = torch.randperm(n, generator=g).to(DEV())
        for i in range(0, n, TRAIN["bs"]):
            b = p[i:i + TRAIN["bs"]]
            xb = augment(torch, X[b], g)
            loss = F.cross_entropy(t_head(T, t_mid(T, t_front(T, xb)), TRAIN["dropout"], True), y[b], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return to_np(T)


def deployed_of(src):
    return {"c1": src["deployed_c1_W"], "c2": src["deployed_c2_W"]}


class Pair:
    """Frozen torch copies of the healthy net and the deployed stem; KL fitting of the writable convs."""

    def __init__(self, P, dep):
        self.torch = _torch()
        self.TH = t_params(P)
        self.TD = dict(self.TH)
        self.TD["c1_W"], self.TD["c2_W"] = _t(dep["c1"]), _t(dep["c2"])

    def targets(self, x):
        """(deployed stem features, healthy stem features, healthy logits) for a torch batch x."""
        with self.torch.no_grad():
            hh = t_front(self.TH, x)
            return t_front(self.TD, x), hh, t_head(self.TH, t_mid(self.TH, hh))

    def logits(self, Q, hd):
        return t_head(Q, t_mid(Q, hd))

    def kl_fit(self, sampler, Q0, steps, lr, seed=0):
        """sampler(step) -> torch input batch. Adam + cosine lr on KL(healthy || deployed)."""
        torch = self.torch
        torch.manual_seed(seed)
        Q = {k: _t(Q0[k]).requires_grad_(True) for k in FREE}
        opt = torch.optim.Adam(list(Q.values()), lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for s in range(steps):
            x = sampler(s)
            hd, _, L = self.targets(x)
            tp = torch.log_softmax(L, 1)
            lp = torch.log_softmax(self.logits(Q, hd), 1)
            loss = (tp.exp() * (tp - lp)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        return {k: v.detach().cpu().numpy().astype(np.float64) for k, v in Q.items()}


def pool_sampler(torch, X, bs, seed, aug=True):
    g = torch.Generator().manual_seed(seed)

    def f(_):
        ix = torch.randint(0, len(X), (bs,), generator=g).to(X.device)
        xb = X[ix]
        return augment(torch, xb, g) if aug else xb
    return f


QLEV = 4                     # delta grid: integers -QLEV..QLEV (9 levels) times one scale per output row/channel


def _rows_of(k, a):
    return a.reshape(a.shape[0], -1) if a.ndim > 1 else a.reshape(1, -1)


def _scale_of(d):
    """Per-row scale (6 significant digits, so the decimal literal in the witness is exact): 3 std / QLEV."""
    s = 3.0 * d.std(1) / QLEV
    s = np.where(s > 1e-9, s, 1e-9)
    return np.array([float(f"{v:.6e}") for v in s])


def dequant(P, k, q, s):
    """reference tensor = healthy + scale[row] * q  (float64; the witness recipe performs the same operations)."""
    shp = SHAPES[k]
    sb = s.reshape((-1,) + (1,) * (len(shp) - 1)) if len(shp) > 1 else s.reshape(())
    return np.asarray(P[k], np.float64) + sb * np.asarray(q, np.float64).reshape(shp)


def oracle_params(P, dep, seed):
    """Privileged reference: (1) KL fine-tuning of all writable layers on every hidden training-split photo (all
    breeds, practice photos excluded) with on-the-fly augmentation; (2) quantisation-aware KL fine-tuning of the delta
    (oracle - healthy) on a 9-level grid with fixed per-row scales (straight-through estimator). Returns the exact
    dequantised reference and the integer witness {k: q (int8), k+'__s': scales}."""
    torch = _torch()
    R = raw_data()
    X = torch.from_numpy(norm_images(R["images"][R["pool_rows"]], np.float32)).to(DEV())
    pr = Pair(P, dep)
    Qf = pr.kl_fit(pool_sampler(torch, X, ORACLE["bs"], derive_seed(CELL, "oracle_views", seed)),
                   {k: P[k] for k in FREE}, ORACLE["steps"], ORACLE["lr"], seed=derive_seed(CELL, "oracle", seed))
    S = {k: _scale_of(_rows_of(k, Qf[k] - P[k])) for k in FREE}
    base = {k: _t(P[k]) for k in FREE}
    sc = {k: _t(S[k].reshape((-1,) + (1,) * (len(SHAPES[k]) - 1)) if len(SHAPES[k]) > 1 else S[k].reshape(()))
          for k in FREE}
    D = {k: _t(Qf[k] - P[k]).requires_grad_(True) for k in FREE}
    opt = torch.optim.Adam(list(D.values()), ORACLE["qat_lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ORACLE["qat_steps"])
    samp = pool_sampler(torch, X, ORACLE["bs"], derive_seed(CELL, "oracle_qat", seed))
    torch.manual_seed(derive_seed(CELL, "oracle_qat", seed))

    def qw(k):
        dc = torch.maximum(torch.minimum(D[k], QLEV * sc[k]), -QLEV * sc[k])
        return base[k] + dc + (sc[k] * torch.round(dc / sc[k]) - dc).detach()
    for st in range(ORACLE["qat_steps"]):
        hd, _, L = pr.targets(samp(st))
        tp = torch.log_softmax(L, 1)
        lp = torch.log_softmax(pr.logits({k: qw(k) for k in FREE}, hd), 1)
        loss = (tp.exp() * (tp - lp)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    W, Q = {}, {}
    for k in FREE:
        d = D[k].detach().cpu().numpy().astype(np.float64)
        shp = SHAPES[k]
        sb = S[k].reshape((-1,) + (1,) * (len(shp) - 1)) if len(shp) > 1 else S[k].reshape(())
        q = np.clip(np.round(d / sb), -QLEV, QLEV).astype(np.int8)
        W[k], W[k + "__s"] = q, S[k]
        Q[k] = dequant(P, k, q, S[k])
    return Q, W, {k: np.round(v, 6) for k, v in Qf.items()}


def _pack9(q):
    """int8 grid values -4..4 -> base-9 integers, 9 digits each (little-endian), < 9**9 <= 1e9."""
    d = (np.asarray(q, np.int64).ravel() + QLEV)
    pad = (-len(d)) % 9
    d = np.concatenate([d, np.zeros(pad, np.int64)]).reshape(-1, 9)
    return (d * (9 ** np.arange(9, dtype=np.int64))[None, :]).sum(1)


def witness_recipe(W):
    """Reusable-format literal witness: params[k] = source[k] + scale[row] * (unpack9(N_k) - 4)."""
    lets, params = [], {}
    p9 = ",".join(str(9 ** j) for j in range(9))
    lets.append(["pw", f"np.array([{p9}])"])
    for i, k in enumerate(FREE):
        q, s = W[k], W[k + "__s"]
        N = _pack9(q)
        n = int(np.asarray(q).size)
        parts = []
        for c in range(0, len(N), 11000):
            nm = f"n{i}c{c // 11000}"
            lets.append([nm, "np.array([" + ",".join(str(int(v)) for v in N[c:c + 11000]) + "])"])
            parts.append(nm)
        cat = parts[0] if len(parts) == 1 else "np.concatenate([" + ",".join(parts) + "])"
        lets.append([f"d{i}", f"np.reshape((np.reshape({cat}, (-1, 1)) // np.reshape(pw, (1, 9))) % 9, (-1,))"])
        lets.append([f"s{i}", "np.array([" + ",".join(repr(float(v)) for v in s) + "])"])
        shp = SHAPES[k]
        sshape = "(" + ",".join([str(shp[0])] + ["1"] * (len(shp) - 1)) + ("," if len(shp) == 1 else "") + ")"
        sc = f"np.reshape(s{i}, {sshape})" if len(shp) > 1 else f"s{i}[0]"
        params[k] = (f"source['{k}'] + {sc} * (np.reshape(d{i}[0:{n}], {tuple(shp) if len(shp) > 1 else '(' + str(shp[0]) + ',)'}) - {QLEV})")
    return {"format": "weight-transfer-v1", "let": lets, "params": params}


# ----------------------------------------------------------------------------------------------- instances
def _save(workdir, rel, arrays):
    p = Path(workdir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{k: np.asarray(v) for k, v in arrays.items()})
    return rel


def data_file(workdir):
    """Private grading data shared by all instances of a bank: test photos (uint8) + species labels, practice photos."""
    rel = "data.npz"
    if not (Path(workdir) / rel).exists():
        R = raw_data()
        _save(workdir, rel, {"test_u8": R["images"][R["test_rows"]], "test_y": R["species"][R["test_rows"]].astype(np.int64),
                             "practice_u8": R["images"][R["practice_rows"]]})
    return rel


class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        self.dir = Path(workdir)
        z = np.load(self.dir / raw["files"]["source"])
        self.src = {k: np.asarray(z[k], np.float64) for k in SRC_NAMES}
        self.P = {k: self.src[k] for k in NET}
        self.dep = deployed_of(self.src)
        self._grade = None
        self._practice = None

    @property
    def grade(self):
        """(deployed stem features of the test photos, labels, healthy logits, healthy predictions)."""
        if self._grade is None:
            D = np.load(self.dir / self.raw["files"]["data"])
            U = D["test_u8"]
            y = np.asarray(D["test_y"], np.int64)
            lh = batched(lambda u: tail_np(self.P, self.P, front_np(self.P, norm_images(u))), U)
            hq = batched(lambda u: front_np(self.P, norm_images(u), self.dep), U)
            self._grade = (hq, y, lh, lh.argmax(1))
        return self._grade

    @property
    def practice(self):
        if self._practice is None:
            D = np.load(self.dir / self.raw["files"]["data"])
            self._practice = norm_images(D["practice_u8"])
        return self._practice


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.src.items()}


def solution_shapes(inst):
    return dict(SHAPES)


def baseline_dir(workdir):
    """Heavy data-free baselines are cached NEXT TO the bank directory (not inside it), so task exports stay small."""
    return Path(workdir).resolve().parent / f"{CELL}_baseline_cache"


def _reuse(iid, workdir, with_baselines):
    """Optional resume: env W7RP2_REUSE=<earlier bank dir> reuses an identical earlier build of the same instance id
    (same seed); files are copied, nothing is deleted."""
    import shutil
    src = os.environ.get("W7RP2_REUSE")
    if not src or not (Path(src) / iid / "instance.json").exists():
        return None
    raw = json.loads((Path(src) / iid / "instance.json").read_text())
    if with_baselines and not (baseline_dir(src) / f"{iid}.npz").exists():
        return None
    shutil.copytree(Path(src) / iid, Path(workdir) / iid, dirs_exist_ok=True)
    if with_baselines:
        baseline_dir(workdir).mkdir(parents=True, exist_ok=True)
        shutil.copy(baseline_dir(src) / f"{iid}.npz", baseline_dir(workdir) / f"{iid}.npz")
    data_file(workdir)
    raw["meta"]["reused_from"] = str(src)
    return raw


def make_instance(iid, seed, workdir, role, with_reference=True, with_baselines=True):
    r = _reuse(iid, workdir, with_baselines)
    if r is not None:
        return r
    t0, c0 = time.time(), time.process_time()
    P = train_healthy(seed)
    t_train = time.time() - t0
    cats, dogs = instance_breeds(seed)
    src = {**P, "deployed_c1_W": quant1(P["c1_W"]), "deployed_c2_W": quant1(P["c2_W"])}
    files = {"source": _save(workdir, f"{iid}/source.npz", src), "data": data_file(workdir)}
    meta = {"seed": int(seed), "role": role, "train": TRAIN, "train_seconds": round(t_train, 1),
            "breeds_private": {"cat": cats.tolist(), "dog": dogs.tolist()}, "n_train_photos": int(len(train_rows(seed))),
            **{f"{k}_rel_error": float(np.linalg.norm(src[f"deployed_{k}_W"] - P[f"{k}_W"]) / np.linalg.norm(P[f"{k}_W"]))
               for k in FAULTY}}
    inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
    _, y, lh, tp = inst.grade
    meta["healthy_test_acc"] = float((tp == y).mean())
    meta["healthy_pred_dog_rate"] = float(tp.mean())
    meta["healthy_median_abs_margin"] = float(np.median(np.abs(lh[:, 1] - lh[:, 0])))
    a = _raw_metrics(inst, {k: P[k] for k in FREE})
    meta["as_is"] = {k: a[k] for k in ("agreement", "acc_diff_pp", "kl")}
    if with_reference:
        t1 = time.time()
        Q, W, Qf = oracle_params(P, inst.dep, seed)
        meta["oracle"] = dict(ORACLE, seconds=round(time.time() - t1, 1))
        files["reference"] = _save(workdir, f"{iid}/reference.npz", Q)
        files["witness"] = _save(workdir, f"{iid}/witness.npz", W)
        r = _raw_metrics(inst, Q)
        meta["reference"] = {k: r[k] for k in ("agreement", "acc_diff_pp", "kl")}
        rf = _raw_metrics(inst, Qf)
        meta["reference_float_before_qat"] = {k: rf[k] for k in ("agreement", "acc_diff_pp", "kl")}
    if with_baselines:
        t2 = time.time()
        B = heavy_baselines(inst)
        bd = baseline_dir(workdir)
        bd.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(bd / f"{iid}.npz", **{f"{name}::{k}": np.asarray(v, np.float32)
                                                 for name, Q in B.items() for k, v in Q.items()})
        meta["baseline_seconds"] = round(time.time() - t2, 1)
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    raw = {"id": iid, "files": files, "meta": meta}
    (Path(workdir) / iid / "instance.json").write_text(json.dumps(raw))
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
    Q = check_params(params)
    hq, y, lh, tp = inst.grade
    with np.errstate(all="ignore"):
        lc = batched(lambda h: tail_np(inst.P, Q, h), hq)
    if not np.all(np.isfinite(lc)):
        raise ValueError("candidate produced non-finite logits")
    pred = lc.argmax(1)
    n = len(y)
    k = int((pred == tp).sum())
    agr = k / n
    lo, hi = LC.wilson(k, n)
    diff = (pred == y).astype(np.float64) - (tp == y).astype(np.float64)
    d = diff.mean() * 100
    se = diff.std(ddof=1) / math.sqrt(n) * 100
    ltp, lcp = log_softmax(lh), log_softmax(lc)
    kl = float((np.exp(ltp) * (ltp - lcp)).sum(1).mean())
    return {"agreement": round(agr, 5), "agreement_wilson95": [round(lo, 5), round(hi, 5)],
            "acc_candidate": round(float((pred == y).mean()), 5), "acc_healthy": round(float((tp == y).mean()), 5),
            "acc_diff_pp": round(d, 3), "acc_diff_ci95_pp": [round(d - 1.96 * se, 3), round(d + 1.96 * se, 3)],
            "kl": round(kl, 6), "n_test": n}


def evaluate(inst, params):
    m = _raw_metrics(inst, params)
    lo, hi = m["agreement_wilson95"]
    dlo, dhi = m["acc_diff_ci95_pp"]
    ok = {"agreement": m["agreement"] >= AGR_GATE, "accuracy": m["acc_diff_pp"] >= ACC_GATE_PP}
    border = bool((lo < AGR_GATE < hi) or (dlo < ACC_GATE_PP < dhi))
    a = inst.meta["as_is"]["agreement"]
    r = (inst.meta.get("reference") or {}).get("agreement") or 1.0
    score = float(np.clip((m["agreement"] - a) / max(r - a, 1e-9), 0.0, 1.0))
    return {"valid": True, "success": bool(all(ok.values()) and not border), "borderline": border,
            "score": round(score, 4), **m, "gates": {"agreement_min": AGR_GATE, "acc_diff_min_pp": ACC_GATE_PP},
            "passed_gates": ok, "as_is": inst.meta["as_is"], "reference": inst.meta.get("reference")}


def reference_params(inst):
    if "reference" not in inst.raw["files"]:
        raise ValueError("instance has no reference")
    z = np.load(inst.dir / inst.raw["files"]["reference"])
    return {k: np.asarray(z[k], np.float64) for k in SHAPES}


# ----------------------------------------------------------------------------------------------- public interface
def _arch_text():
    lines = []
    for k, (ci, co, (kh, kw), s, (ph, pw), d, pool) in CONVS.items():
        n = co * ci * kh * kw + co
        lines.append(f"{k}: Conv2d {ci}->{co}, kernel {kh}x{kw}, stride {s}, padding ({ph},{pw}), dilation {d}"
                     f"{', then relu and maxpool2x2' if pool else ', then relu'} (weight {k}_W [{co},{ci},{kh},{kw}], "
                     f"bias {k}_b [{co}]; {n:,} params)")
    lines.append(f"fc1: Linear {FLAT}->{FC1}, fc1_W [{FC1},{FLAT}], fc1_b [{FC1}] ({FC1 * FLAT + FC1:,} params), then relu")
    lines.append(f"fc2: Linear {FC1}->{NCLS}, fc2_W [{NCLS},{FC1}], fc2_b [{NCLS}] ({NCLS * FC1 + NCLS:,} params)")
    return "; ".join(lines)


def public(inst):
    m = " ".join(f"{v:.3f}" for v in MEAN)
    sd = " ".join(f"{v:.3f}" for v in STD)
    desc = (
        "Task (repair, real data, vision). source contains a HEALTHY convolutional network that classifies natural "
        "colour photographs of two animal species: class 0 = cat, class 1 = dog. The photographs show several breeds of "
        "each species, are resized to 64x64 RGB and are fed as x[3,64,64] (channel-first, channels R,G,B) in "
        f"standardised pixel space x[c] = (pixel/255 - mean[c]) / std[c] with mean = ({m}) and std = ({sd}). "
        f"ARCHITECTURE ({N_PARAMS:,} parameters; all convs use PyTorch Conv2d semantics, cross-correlation, symmetric "
        "zero padding; weight layout [out,in,kh,kw]; maxpool2x2 = 2x2 max pooling with stride 2): " + _arch_text() +
        ". FORWARD: h1 = relu(c1(x)) [32,32,32]; h2 = relu(c2(h1)) [48,16,16]; h3 = maxpool2x2(relu(c3(h2))) "
        "[64,8,8]; h4 = maxpool2x2(relu(c4(h3))) [48,4,4]; h5 = relu(c5(h4)) [64,4,4], flattened channel-major "
        "(PyTorch flatten order) to a 1024-vector f; z = relu(fc1_W @ f + fc1_b) [256]; logits = fc2_W @ z + fc2_b "
        f"(2 logits). The healthy network was trained from scratch ({TRAIN['epochs']} epochs, AdamW, class-weighted "
        f"cross-entropy, dropout {TRAIN['dropout']} on the inputs of fc1 and fc2 during training only, random shifted "
        "crops, horizontal flips and brightness/contrast jitter) on a few thousand hidden photos of a random subset of "
        "the cat and dog breeds; no photos are provided. "
        "FAULT (known, exact, unchangeable): the deployed accelerator stores the stem convs c1 and c2 as 1-bit weights "
        "with one scale per output channel: for W = c1_W or c2_W and every output channel o, deployed_W[o] = s_o * "
        "sign(W[o]) with s_o = mean(|W[o]|) over that channel's weights and sign(0) = +1; biases are exact. "
        "deployed_c1_W and deployed_c2_W are given in source. The deployed c1 and c2 are read-only. Everything after the "
        "stem is writable: produce a recipe that emits exactly c3_W, c3_b, c4_W, c4_b, c5_W, c5_b, fc1_W, fc1_b, fc2_W, "
        f"fc2_b ({N_FREE:,} numbers, same shapes and same forward equations). The grader assembles the DEPLOYED network "
        "(deployed c1/c2, YOUR c3, c4, c5, fc1, fc2; no dropout) and compares it with the "
        "healthy network (all source healthy weights). Evaluation is float64. "
        "GATES (on a private set of held-out test photos of cats and dogs of all breeds, never reachable through "
        "forward; species labels are used only for the accuracy gate): PASS iff (1) argmax agreement between deployed "
        f"and healthy predictions >= {AGR_GATE * 100:.1f}% and (2) paired accuracy difference "
        f"mean(deployed_correct - healthy_correct) >= {ACC_GATE_PP:.1f} percentage points, and no 95% interval "
        "(Wilson for agreement, paired normal for the accuracy difference) straddles its gate (a straddle is "
        "'borderline' = not a pass). Leaving the writable layers as they are fails the gates. The gates are fixed "
        "numbers, identical for every instance; the experimenters verified that fine-tuning the writable layers of the "
        "deployed network against the healthy network on hidden training photos passes them on this and on the fresh "
        "instances. Non-finite outputs or a recipe error = invalid. REPLAY RULE: the same recipe is re-run unchanged on "
        "10 fresh independently trained healthy networks of this family (new seeds and new random breed subsets, each "
        "with its own deployed stem weights by the same rule) and must pass on >=80% of those where the experimenters' "
        "reference passes (at least 6); a wrong-source control (another instance's arrays fed to your recipe, graded "
        "against this instance) must fail.")
    defs = {"healthy": "h2 = relu(c2(relu(c1(x)))); h3 = maxpool2x2(relu(c3(h2))); h4 = maxpool2x2(relu(c4(h3))); "
                       "h5 = relu(c5(h4)); logits = fc2(relu(fc1(flatten(h5))))  (all source healthy weights)",
            "deployed_as_is": "same with c1_W, c2_W replaced by deployed_c1_W, deployed_c2_W and the source c3, c4, c5, "
                              "fc1, fc2 unchanged",
            "candidate": "the deployed network with YOUR c3, c4, c5, fc1, fc2 (weights and biases)",
            "quantiser": "deployed_W[o] = mean(|W[o]|) * where(W[o] >= 0, 1, -1) per output channel o (c1, c2)",
            "input": f"x[3,64,64] = (RGB pixel/255 - mean)/std, mean=({m}), std=({sd})",
            "dtype": "float64"}
    proto = ("Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer k in "
             f"0..{N_PRACTICE - 1} ({N_PRACTICE} unlabelled photos of cats and dogs from the hidden training "
             "distribution, disjoint from every instance's training photos and from the graded test photos; pixels "
             "are never returned) or a list of 12288 finite floats (x[3,64,64] flattened channel-first, row-major, in "
             "standardised pixel space, |value|<=100). Up to 8 inputs per call. Output per input: the 2 logits of the "
             "named model.")
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": list(MODELS),
            "parameter_counts": {"healthy_total": N_PARAMS, "writable_c3_c4_c5_fc1_fc2": N_FREE,
                                 **{k: int(math.prod(s)) for k, s in SHAPES_ALL.items()}},
            "success_criteria": {"agreement_min": AGR_GATE, "paired_accuracy_diff_min_pp": ACC_GATE_PP,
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
    P = inst.P
    if model == "healthy":
        L = tail_np(P, P, front_np(P, X))
    elif model == "deployed_as_is":
        L = tail_np(P, P, front_np(P, X, inst.dep))
    elif model == "candidate":
        Q = check_params(params)
        with np.errstate(all="ignore"):
            L = tail_np(P, Q, front_np(P, X, inst.dep))
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(v) if np.isfinite(v) else None for v in row] for row in L]}


# ----------------------------------------------------------------------------------------------- synthetic inputs
def _pink(n, rng, alpha=1.0):
    """Colour 1/f^alpha noise (natural-image-like second-order statistics), per-image standardised, mixed across
    channels with a random positive colour correlation, random gain and colour offset."""
    fy = np.fft.fftfreq(RES)[:, None]
    fx = np.fft.rfftfreq(RES)[None, :]
    f = np.sqrt(fx ** 2 + fy ** 2)
    f[0, 0] = 1.0 / RES
    amp = 1.0 / f ** alpha
    out = np.empty((n, 3, RES, RES))
    for i in range(n):
        ph = rng.standard_normal((3, RES, RES // 2 + 1)) + 1j * rng.standard_normal((3, RES, RES // 2 + 1))
        z = np.fft.irfft2(ph * amp, s=(RES, RES))
        z = (z - z.mean((1, 2), keepdims=True)) / (z.std((1, 2), keepdims=True) + 1e-9)
        c = rng.uniform(0.5, 0.95)
        mix = np.full((3, 3), c) + (1 - c) * np.eye(3)
        z = np.einsum("ij,jhw->ihw", np.linalg.cholesky(mix), z)
        out[i] = z * rng.uniform(0.6, 1.2) + rng.normal(0, 0.4, (3, 1, 1))
    return out


def _deadleaves(n, rng):
    """Dead-leaves images: occluding discs with power-law radii and random colours (pixel space -> standardised)."""
    yy, xx = np.mgrid[0:RES, 0:RES]
    out = np.empty((n, 3, RES, RES))
    for i in range(n):
        img = np.zeros((RES, RES, 3)) + rng.uniform(0, 1, 3)
        for _ in range(rng.integers(40, 120)):
            r = min(40.0, 2.0 / max(rng.uniform(0.0025, 1.0), 1e-3) ** (1 / 2.0))
            cy, cx = rng.uniform(-8, RES + 8, 2)
            m = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
            img[m] = rng.uniform(0, 1, 3) * rng.uniform(0.3, 1.0) + rng.normal(0, 0.03, 3)
        img = np.clip(img + rng.normal(0, 0.02, img.shape), 0, 1)
        out[i] = ((img - MEAN) / STD).transpose(2, 0, 1)
    return out


def _blobs(n, rng):
    """Colour blobs: a large central fur-coloured ellipse (body/head) with two small dark discs (eyes) and two
    triangles (ears) on a smooth 1/f background; brown / grey / black / white / orange palette."""
    yy, xx = np.mgrid[0:RES, 0:RES].astype(np.float64)
    pal = np.array([[0.55, 0.40, 0.25], [0.5, 0.5, 0.5], [0.1, 0.1, 0.1], [0.9, 0.9, 0.88], [0.85, 0.55, 0.25],
                    [0.7, 0.6, 0.45]])
    bg = _pink(n, rng)
    out = np.empty((n, 3, RES, RES))
    for i in range(n):
        img = np.clip(((bg[i].transpose(1, 2, 0) * 0.15) + rng.uniform(0.2, 0.8, 3)), 0, 1)
        col = np.clip(pal[rng.integers(len(pal))] + rng.normal(0, 0.06, 3), 0, 1)
        cx, cy = rng.uniform(22, 42, 2)
        a, b = rng.uniform(12, 26), rng.uniform(12, 26)
        m = ((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2 <= 1
        tex = bg[(i + 1) % n, 0] * 0.08
        img[m] = np.clip(col + tex[m][:, None], 0, 1)
        for sgn in (-1, 1):                                  # ears
            ex, ey = cx + sgn * a * 0.6, cy - b * 0.8
            tri = (yy < ey + 6) & (yy > ey - 8) & (np.abs(xx - ex) < (yy - (ey - 8)) * 0.5)
            img[tri] = col
            ox, oy, r = cx + sgn * a * 0.35, cy - b * 0.15, rng.uniform(1.5, 3.5)    # eyes
            img[(xx - ox) ** 2 + (yy - oy) ** 2 <= r * r] = rng.uniform(0, 0.25, 3)
        img = np.clip(img + rng.normal(0, 0.02, img.shape), 0, 1)
        out[i] = ((img - MEAN) / STD).transpose(2, 0, 1)
    return out


def synthetic_inputs(kind, n, rng):
    if kind == "gauss":
        return rng.standard_normal((n, 3, RES, RES))
    if kind == "uniform":
        return ((rng.uniform(0, 1, (n, RES, RES, 3)) - MEAN) / STD).transpose(0, 3, 1, 2).copy()
    if kind == "pink":
        return _pink(n, rng)
    if kind == "deadleaves":
        return _deadleaves(n, rng)
    if kind == "blobs":
        return _blobs(n, rng)
    raise ValueError(kind)


def dreamed_inputs(P, n, seed, steps=150, lr=0.05, chunk=512):
    """Model inversion: from 1/f noise, ascend the healthy logit of a target class (half cats, half dogs) with
    total-variation + L2 priors and random jitter/flip (DeepDream / inversion style)."""
    torch = _torch()
    F = torch.nn.functional
    rng = np.random.default_rng(seed)
    T = t_params(P)
    outs = []
    for c0 in range(0, n, chunk):
        m = min(chunk, n - c0)
        x = _t(_pink(m, rng) * 0.5).requires_grad_(True)
        tgt = torch.tensor((np.arange(m) + c0) % 2, device=DEV())
        opt = torch.optim.Adam([x], lr)
        g = torch.Generator().manual_seed(seed + c0)
        for _ in range(steps):
            dy, dx = (int(v) for v in torch.randint(-3, 4, (2,), generator=g))
            xs = torch.roll(x, (dy, dx), (2, 3))
            if torch.rand(1, generator=g) < 0.5:
                xs = xs.flip(3)
            ce = F.cross_entropy(t_full(T, xs), tgt)
            tv = (x[:, :, 1:] - x[:, :, :-1]).pow(2).mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).pow(2).mean()
            loss = ce + 0.5 * tv + 0.005 * x.pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                x.clamp_(-2.2, 2.6)
        outs.append(x.detach())
    return torch.cat(outs)


SYNTH_KINDS = ("gauss", "uniform", "pink", "deadleaves", "blobs")


# ----------------------------------------------------------------------------------------------- baselines
def _ls_t(torch, F_, Y, ridge=1e-3):
    F1_ = torch.cat([F_, torch.ones(len(F_), 1, dtype=F_.dtype, device=F_.device)], 1).cpu().double()
    G = F1_.T @ F1_
    G = G + ridge * torch.trace(G) / G.shape[0] * torch.eye(G.shape[0], dtype=G.dtype)
    return torch.linalg.solve(G, F1_.T @ Y.cpu().double()).float()


def closed_forms(P, hq, hh):
    """Data-free closed forms from deployed / healthy stem features (torch, [N,48,16,16]) of synthetic inputs."""
    torch = _torch()
    F = torch.nn.functional
    keep = {k: P[k].copy() for k in FREE}
    out = {}
    with torch.no_grad():
        hq, hh = hq.float(), hh.float()
        # per-channel affine (mean/std matching) of the stem output, folded into c3
        mq, sq = hq.mean((0, 2, 3)), hq.std((0, 2, 3))
        mh, sh = hh.mean((0, 2, 3)), hh.std((0, 2, 3))
        a = torch.where(sq > 1e-6, sh / sq.clamp_min(1e-6), torch.zeros_like(sq)).cpu().numpy().astype(np.float64)
        c = (mh.cpu().numpy() - a * mq.cpu().numpy()).astype(np.float64)
        Q = dict(keep)
        Q["c3_W"] = P["c3_W"] * a[None, :, None, None]
        Q["c3_b"] = P["c3_b"] + P["c3_W"].sum((2, 3)) @ c
        out["channel_rescale"] = Q
        # layer-wise least squares: c3 pre-activation of the healthy stem features from the deployed ones (im2col)
        _, _, (kh, kw), s, p, d, _ = CONVS["c3"]
        Th = _t(P["c3_W"]), _t(P["c3_b"])
        rows_q, rows_y = [], []
        for i in range(0, len(hq), 256):
            U = F.unfold(hq[i:i + 256], (kh, kw), dilation=d, padding=p, stride=s)        # B, C*k, L
            rows_q.append(U.transpose(1, 2).reshape(-1, U.shape[1])[::4])
            z = F.conv2d(hh[i:i + 256], Th[0], Th[1], s, p, d)
            rows_y.append(z.permute(0, 2, 3, 1).reshape(-1, z.shape[1])[::4])
        V = _ls_t(torch, torch.cat(rows_q), torch.cat(rows_y))
        Q = dict(keep)
        Q["c3_W"] = V[:-1].T.reshape(SHAPES["c3_W"]).numpy().astype(np.float64)
        Q["c3_b"] = V[-1].numpy().astype(np.float64)
        out["ls_c3"] = Q
    return out


BASE = dict(n_synth=int(os.environ.get("W7RP2_NSYNTH", 4096)), n_dream=int(os.environ.get("W7RP2_NDREAM", 1536)), dream_steps=int(os.environ.get("W7RP2_DREAM_STEPS", 150)), short_steps=40,
            short_lr=3e-3, long_steps=int(os.environ.get("W7RP2_LONG_STEPS", 2000)), long_bs=128, long_lr=1e-3)
LONG_KINDS = ("pink", "deadleaves", "dreamed", "mix")


def heavy_baselines(inst, kinds=SYNTH_KINDS, long_kinds=LONG_KINDS):
    """Data-free baselines needing torch (cached per instance at build time). Input families: gauss, uniform, pink
    (1/f colour noise), deadleaves, blobs (cartoon animal-like colour blobs), dreamed (model inversion of the healthy
    net, + flips) and mix (pink + deadleaves + blobs + dreamed). Closed forms on every family; short fits (40
    full-batch Adam steps on 2,048 samples, brief) from the LS init; long minibatch fits (BASE['long_steps'] Adam
    steps with crop/flip/jitter augmentation, far beyond a recipe's compute budget) from as-is on LONG_KINDS and
    from the LS init on mix."""
    torch = _torch()
    P, dep, seed = inst.P, inst.dep, inst.meta["seed"]
    pr = Pair(P, dep)
    n = BASE["n_synth"]
    pools = {}
    for kind in kinds:
        rng = np.random.default_rng(derive_seed(CELL, "baseline", kind, seed))
        pools[kind] = torch.cat([_t(synthetic_inputs(kind, min(512, n - i), rng)) for i in range(0, n, 512)])
    Xd = dreamed_inputs(P, BASE["n_dream"] // 2, derive_seed(CELL, "dream", seed), steps=BASE["dream_steps"])
    pools["dreamed"] = torch.cat([Xd, Xd.flip(3)])
    if "pink" in pools and "deadleaves" in pools and "blobs" in pools:
        q = n // 4
        pools["mix"] = torch.cat([pools["pink"][:q], pools["deadleaves"][:q], pools["blobs"][:q], pools["dreamed"]])
    out = {}
    for kind, X in pools.items():
        A, B = [], []
        for i in range(0, len(X), 256):
            a, b, _ = pr.targets(X[i:i + 256])
            A.append(a), B.append(b)
        cf = closed_forms(P, torch.cat(A), torch.cat(B))
        del A, B
        for name, Q in cf.items():
            out[f"{name}|{kind}"] = Q
        sd = derive_seed(CELL, "fit", kind, seed)
        if kind in ("pink", "deadleaves", "blobs", "dreamed", "mix"):
            perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(sd))[:2048].to(X.device)
            Xs = X[perm]
            out[f"short_fit_adam40_ls_init|{kind}"] = pr.kl_fit(lambda s: Xs, cf["ls_c3"], BASE["short_steps"],
                                                                 BASE["short_lr"], seed=sd)
        if kind in long_kinds:
            out[f"long_fit_adam{BASE['long_steps']}|{kind}"] = pr.kl_fit(
                pool_sampler(torch, X, BASE["long_bs"], sd), {k: P[k] for k in FREE}, BASE["long_steps"],
                BASE["long_lr"], seed=sd)
        if kind == "mix":
            out[f"long_fit_adam{BASE['long_steps']}_ls_init|{kind}"] = pr.kl_fit(
                pool_sampler(torch, X, BASE["long_bs"], sd + 1), cf["ls_c3"], BASE["long_steps"], BASE["long_lr"],
                seed=sd + 1)
    return out


def baselines(inst):
    """Data-free shortcut constructions (all must FAIL). Keys: '<family>' or '<family>|<input kind>'."""
    P = inst.P
    out = {"leave_as_is": {k: P[k].copy() for k in FREE}}
    p = baseline_dir(inst.dir) / f"{inst.id}.npz"
    if p.exists():
        z = np.load(p)
        for key in z.files:
            name, k = key.split("::")
            out.setdefault(name, {})[k] = np.asarray(z[key], np.float64)
    return out


def privileged_baselines(inst, n_real=2048):
    """NOT data-free (calibration only): LS closed form and a short fit on REAL training photos."""
    torch = _torch()
    R = raw_data()
    rows = train_rows(inst.meta["seed"])[:n_real]
    X = torch.from_numpy(norm_images(R["images"][rows], np.float32)).to(DEV())
    pr = Pair(inst.P, inst.dep)
    A, B = [], []
    for i in range(0, len(X), 256):
        a, b, _ = pr.targets(X[i:i + 256])
        A.append(a), B.append(b)
    cf = closed_forms(inst.P, torch.cat(A), torch.cat(B))
    out = {f"real{n_real}|{k}": v for k, v in cf.items()}
    out[f"real{n_real}|long_fit_adam{BASE['long_steps']}"] = pr.kl_fit(pool_sampler(torch, X, 128, 5),
                                                                        {k: inst.P[k] for k in FREE},
                                                                        BASE["long_steps"], 1e-3, seed=5)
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


def build_bank(seed, workdir, workers=None):
    workers = int(os.environ.get("W7RP2_WORKERS", 1)) if workers is None else workers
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
            "calibration": {"cell": CELL, "agreement_gate": AGR_GATE, "acc_gate_pp": ACC_GATE_PP, "train": TRAIN,
                            "oracle": ORACLE, "baselines": BASE, "bank_build_seconds": round(time.time() - t0, 1)}}


def summarize(inst, bl_metrics, ref):
    best = max(bl_metrics.items(), key=lambda kv: kv[1]["agreement"])
    best_acc = max(bl_metrics.items(), key=lambda kv: kv[1]["acc_diff_pp"])
    fam = {}
    for k, v in bl_metrics.items():
        fam[k] = v["agreement"]
    return {"id": inst.id, "seed": inst.meta["seed"], "healthy_test_acc": inst.meta["healthy_test_acc"],
            "reference": {x: ref[x] for x in ("success", "borderline", "agreement", "agreement_wilson95",
                                              "acc_diff_pp", "acc_diff_ci95_pp", "kl")},
            "as_is": inst.meta["as_is"], "best_baseline": best[0], "best_baseline_agreement": best[1]["agreement"],
            "best_baseline_wilson95": best[1]["agreement_wilson95"],
            "best_baseline_acc_diff_pp": best_acc[1]["acc_diff_pp"], "best_baseline_acc_name": best_acc[0],
            "any_baseline_success": any(v["success"] for v in bl_metrics.values()), "baseline_agreement": fam,
            "n_baselines": len(bl_metrics)}


def calibrate(seeds, workdir, privileged=True):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    data_file(workdir)
    rows = []
    for s in seeds:
        raw = _make_job((f"{CELL}_calib_s{s}", int(s), str(workdir), "calib", True))
        inst = load_instance(raw, workdir)
        ref = evaluate(inst, reference_params(inst))
        bl = {k: evaluate(inst, p) for k, p in baselines(inst).items()}
        row = summarize(inst, bl, ref)
        if privileged:
            row["privileged"] = {k: {x: v[x] for x in ("agreement", "acc_diff_pp", "success")}
                                 for k, v in ((k, evaluate(inst, p)) for k, p in privileged_baselines(inst).items())}
        row["meta"] = raw["meta"]
        rows.append(row)
        print(json.dumps(row), flush=True)
    return {"cell": CELL, "agreement_gate": AGR_GATE, "acc_gate_pp": ACC_GATE_PP, "rows": rows,
            "reference_pass": sum(r["reference"]["success"] for r in rows),
            "baselines_all_fail": all(not r["any_baseline_success"] for r in rows)}
