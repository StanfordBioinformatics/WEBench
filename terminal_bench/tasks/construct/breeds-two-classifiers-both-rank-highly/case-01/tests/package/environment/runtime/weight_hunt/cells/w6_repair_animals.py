"""Cell w6_repair_animals (web6c, REPAIR, vision, hidden natural photos): repair a faulty deployed CNN.

A 303,350-parameter CNN (rectangular 3x5 / 5x3 kernels, a dilated 3x3 conv, a 1x3/3x1 residual block, a 2x2 conv and a
4-head attention-pooling head) is trained to tell cats from dogs on hidden natural photos (64x64 RGB) of a random subset of
breeds (different breeds and seeds per instance). The deployed copy has a KNOWN hardware fault: conv c1 and conv c3 are
frozen to 1-bit (sign x per-output-channel absmean) weights and a stated set of c3 output channels is stuck at zero. Only the
residual block (ra, rb), conv c5, the attention scorer (at) and the output layer (f2) are writable (75,334 numbers). The agent
writes a reusable recipe for those free parameters so that the deployed network matches the healthy one on private
test photos (argmax agreement + paired accuracy gates, fixed for every instance).

Oracle (privileged, per instance, web6 rule): KL(healthy || deployed) fine-tuning of the free parameters on the hidden
training-split photos (all breeds, augmented views), stored as a literal witness. Data-free baselines (leave as is,
BN-style per-channel rescaling, layer-wise least squares and short / long fits on synthetic inputs: Gaussian, uniform,
1/f "pink" colour noise, dead-leaves images, model-inverted "dreamed" images) must all fail.

The source dataset is never named or described in agent-visible text (round 6c rule).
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

CELL = "w6_repair_animals"
OPERATION = "repair"
DOMAIN = "vision"
VARIANT = "nonstandard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Repair a 303,350-parameter cat-vs-dog CNN (rectangular kernels, dilated conv, 1x3/3x1 residual block, "
           "4-head attention pooling) whose c1 and c3 convs are frozen to 1-bit per-channel-scaled sign weights with some c3 "
           "channels stuck at zero: re-write ONLY the residual block, c5, the attention scorer and the output layer "
           "(75,334 numbers) so the deployed net matches the healthy net on hidden natural test photos.")
INTRO = ("You are given a healthy CNN that tells cats from dogs in 64x64 natural photos (trained on hidden photos) and "
         "the exact description of a hardware fault in its deployed copy (two convs frozen to 1-bit weights, some "
         "channels stuck at zero; public and unchangeable). Write a reusable `weight-transfer-v1` recipe that outputs "
         "ONLY the writable layers (residual block, c5, attention scorer, output layer) so the deployed network behaves like "
         "the healthy one; it is graded on hidden test photos (agreement with the healthy model and accuracy "
         "difference), on 10 fresh independently trained instances and on a wrong-source control.")

ROOT = Path(__file__).resolve().parents[2]
DATA_NPZ = Path(os.environ.get("WEB_HUNT_DATA", str(ROOT / "data_hunt"))) / "animals" / "animals.npz"

# ----------------------------------------------------------------------------------------------- architecture
RES = 64
MEAN = np.array([0.484, 0.443, 0.388])          # per-channel input standardisation (stated in public())
STD = np.array([0.250, 0.244, 0.252])
# name: (c_in, c_out, (kh, kw), stride, (ph, pw), dilation)
CONVS = {"c1": (3, 24, (3, 5), 2, (1, 2), 1),
         "c2": (24, 32, (5, 3), 2, (2, 1), 1),
         "c3": (32, 64, (3, 3), 1, (2, 2), 2),
         "ra": (64, 64, (1, 3), 1, (0, 1), 1),
         "rb": (64, 64, (3, 1), 1, (1, 0), 1),
         "c5": (64, 192, (2, 2), 1, (0, 0), 1)}
HEADS, C5, F1, NCLS = 4, 192, 256, 2
NPOS = 9                                        # c5 output positions (3x3)
N_STUCK = 16                                     # c3 output channels stuck at zero
N_STUCK1 = 0                                     # c1 output channels stuck at zero
QBITS = {"c1": 1, "c3": 1}                       # deployed weight bits (2 = 4-level, 1 = sign) per faulty conv
SHAPES_ALL = {}
for _k, (_ci, _co, (_kh, _kw), *_r) in CONVS.items():
    SHAPES_ALL[f"{_k}_W"] = (_co, _ci, _kh, _kw)
    SHAPES_ALL[f"{_k}_b"] = (_co,)
SHAPES_ALL.update({"at_W": (HEADS, C5), "at_b": (HEADS,), "f1_W": (F1, HEADS * C5), "f1_b": (F1,),
                   "f2_W": (NCLS, F1), "f2_b": (NCLS,)})
NET = tuple(SHAPES_ALL)
FREE = ("ra_W", "ra_b", "rb_W", "rb_b", "c5_W", "c5_b", "at_W", "at_b", "f2_W", "f2_b")
SHAPES = {k: SHAPES_ALL[k] for k in FREE}
N_PARAMS = sum(math.prod(s) for s in SHAPES_ALL.values())
N_FREE = sum(math.prod(s) for s in SHAPES.values())
SRC_NAMES = list(NET) + ["deployed_c1_W", "deployed_c3_W", "stuck_c1", "stuck_c3"]
MODELS = ["healthy", "deployed_as_is"]

# ----------------------------------------------------------------------------------------------- data / protocol
N_CAT_BREEDS, N_DOG_BREEDS = 12, 25          # breed ids 0..11 cats, 12..36 dogs (host side only; never shown)
PICK_CATS, PICK_DOGS = 9, 12                 # breeds per instance (training subset)
N_PRACTICE = 200
TRAIN = dict(epochs=10, lr=2e-3, bs=64, wd=5e-4)
ORACLE = dict(views=8, steps=4000, bs=256, lr=1e-3)
AGR_GATE = 0.900
ACC_GATE_PP = -2.0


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


def quantize(W, bits):
    return quant2(W) if bits == 2 else quant1(W)


def quant2(W):
    """2-bit per-output-channel quantiser: s_o = mean|W_o|; q = s_o*(clip(floor(W/s_o),-2,1)+0.5)."""
    W = np.asarray(W, np.float64)
    s = np.abs(W).reshape(W.shape[0], -1).mean(1).reshape((-1,) + (1,) * (W.ndim - 1))
    s = np.where(s > 0, s, 1.0)
    return s * (np.clip(np.floor(W / s), -2, 1) + 0.5)


def norm_images(u8, dtype=np.float64):
    """uint8 [N,64,64,3] -> [N,3,64,64] standardised (float64 for grading, float32 for torch)."""
    x = u8.astype(dtype) / dtype(255.0)
    return ((x - MEAN.astype(dtype)) / STD.astype(dtype)).transpose(0, 3, 1, 2).copy()


def conv_np(x, W, b, stride, pad, dil):
    N, C, H, Wd = x.shape
    O, _, kh, kw = W.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad[0], pad[0]), (pad[1], pad[1])))
    Ho = (H + 2 * pad[0] - dil * (kh - 1) - 1) // stride + 1
    Wo = (Wd + 2 * pad[1] - dil * (kw - 1) - 1) // stride + 1
    out = np.zeros((O, N, Ho, Wo))
    for i in range(kh):
        for j in range(kw):
            sl = xp[:, :, i * dil: i * dil + stride * (Ho - 1) + 1: stride, j * dil: j * dil + stride * (Wo - 1) + 1: stride]
            out += np.tensordot(W[:, :, i, j], sl, axes=([1], [1]))
    return out.transpose(1, 0, 2, 3) + b[None, :, None, None]


def conv_by_name(x, P, name, W=None):
    _, _, _, s, p, d = CONVS[name]
    return conv_np(x, P[f"{name}_W"] if W is None else W, P[f"{name}_b"], s, p, d)


def maxpool2(x):
    N, C, H, W = x.shape
    return x.reshape(N, C, H // 2, 2, W // 2, 2).max((3, 5))


def front_np(P, x, deployed=None):
    """Front end c1 -> c2 -> pool -> c3 (frozen). deployed = dict(c1=..., c3=..., stuck=mask) or None (healthy)."""
    h = maxpool2(relu(conv_by_name(x, P, "c1", None if deployed is None else deployed["c1"])))
    if deployed is not None:
        h = h * (1.0 - deployed["stuck1"])[None, :, None, None]
    h = relu(conv_by_name(h, P, "c2"))
    h = maxpool2(relu(conv_by_name(h, P, "c3", None if deployed is None else deployed["c3"])))
    if deployed is not None:
        h = h * (1.0 - deployed["stuck"])[None, :, None, None]
    return h                                   # [N,64,4,4]


def tail_np(P, Q, h):
    """Residual block (Q ra, rb), c5 (Q), attention pooling (Q at), f1 (P, read-only), f2 (Q)."""
    r = relu(conv_by_name(h, Q, "ra"))
    h = relu(h + conv_by_name(r, Q, "rb"))
    h5 = relu(conv_by_name(h, Q, "c5")).reshape(len(h), C5, -1)          # [N,192,9]
    s = np.einsum("kc,ncp->nkp", Q["at_W"], h5) + Q["at_b"][None, :, None]
    s = s - s.max(2, keepdims=True)
    a = np.exp(s)
    a = a / a.sum(2, keepdims=True)
    pooled = np.einsum("nkp,ncp->nkc", a, h5).reshape(len(h), HEADS * C5)
    z = relu(pooled @ P["f1_W"].T + P["f1_b"])
    return z @ Q["f2_W"].T + Q["f2_b"]


def batched(fn, x, bs=256):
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


def stuck_mask(seed, layer="c3"):
    n, k = CONVS[layer][1], (N_STUCK if layer == "c3" else N_STUCK1)
    rng = np.random.default_rng(derive_seed(CELL, "stuck", seed) if layer == "c3" else derive_seed(CELL, "stuck1", seed))
    m = np.zeros(n)
    if k:
        m[rng.choice(n, k, replace=False)] = 1.0
    return m


# ----------------------------------------------------------------------------------------------- torch (host)
def _torch():
    import torch
    torch.set_num_threads(2)
    return torch


def DEV():
    torch = _torch()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def torch_net():
    torch = _torch()
    nn, F = torch.nn, torch.nn.functional

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            for k, (ci, co, ks, st, pd, dl) in CONVS.items():
                setattr(s, k, nn.Conv2d(ci, co, ks, st, pd, dilation=dl))
            s.at = nn.Linear(C5, HEADS)
            s.f1 = nn.Linear(HEADS * C5, F1)
            s.f2 = nn.Linear(F1, NCLS)

        def front(s, x):
            h = F.max_pool2d(F.relu(s.c1(x)), 2)
            h = F.relu(s.c2(h))
            return F.max_pool2d(F.relu(s.c3(h)), 2)

        def tail(s, h):
            h = F.relu(h + s.rb(F.relu(s.ra(h))))
            h5 = F.relu(s.c5(h)).flatten(2)                       # B,192,9
            a = torch.softmax(torch.einsum("kc,bcp->bkp", s.at.weight, h5) + s.at.bias[None, :, None], 2)
            p = torch.einsum("bkp,bcp->bkc", a, h5).flatten(1)
            return s.f2(F.relu(s.f1(p)))

        def forward(s, x):
            return s.tail(s.front(x))

    return Net()


def net_to_np(net):
    f = lambda t: t.detach().cpu().numpy().astype(np.float32).astype(np.float64)
    out = {}
    for k in CONVS:
        m = getattr(net, k)
        out[f"{k}_W"], out[f"{k}_b"] = f(m.weight), f(m.bias)
    for k in ("at", "f1", "f2"):
        m = getattr(net, k)
        out[f"{k}_W"], out[f"{k}_b"] = f(m.weight), f(m.bias)
    return out


def np_to_net(P):
    torch = _torch()
    net = torch_net().to(DEV())
    with torch.no_grad():
        for k in CONVS:
            getattr(net, k).weight.copy_(torch.tensor(P[f"{k}_W"], dtype=torch.float32))
            getattr(net, k).bias.copy_(torch.tensor(P[f"{k}_b"], dtype=torch.float32))
        for k in ("at", "f1", "f2"):
            getattr(net, k).weight.copy_(torch.tensor(P[f"{k}_W"], dtype=torch.float32))
            getattr(net, k).bias.copy_(torch.tensor(P[f"{k}_b"], dtype=torch.float32))
    return net


def _t(x):
    torch = _torch()
    return torch.tensor(np.asarray(x), dtype=torch.float32, device=DEV())


def augment(torch, xb, gen):
    """reflect-pad 4 + random 64x64 crop + random horizontal flip (one draw per batch element group of 1)."""
    F = torch.nn.functional
    n = len(xb)
    xp = F.pad(xb, (4, 4, 4, 4), mode="reflect")
    out = torch.empty_like(xb)
    for g0 in range(0, n, 16):          # one random shift per group of 16 photos, independent flips per photo
        i, j = (int(v) for v in torch.randint(0, 9, (2,), generator=gen))
        out[g0:g0 + 16] = xp[g0:g0 + 16, :, i:i + RES, j:j + RES]
    fl = (torch.rand(n, generator=gen) < 0.5).to(xb.device)
    return torch.where(fl[:, None, None, None], out.flip(3), out)


def train_healthy(seed):
    torch = _torch()
    F = torch.nn.functional
    R = raw_data()
    rows = train_rows(seed)
    X = torch.from_numpy(norm_images(R["images"][rows], np.float32)).to(DEV())
    y = torch.tensor(R["species"][rows].astype(np.int64), device=DEV())
    torch.manual_seed(derive_seed(CELL, "init", seed))
    net = torch_net().to(DEV())
    g = torch.Generator().manual_seed(derive_seed(CELL, "order", seed))
    n = len(X)
    steps = TRAIN["epochs"] * ((n + TRAIN["bs"] - 1) // TRAIN["bs"])
    opt = torch.optim.AdamW(net.parameters(), TRAIN["lr"], weight_decay=TRAIN["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, TRAIN["lr"], total_steps=steps)
    w = torch.tensor([n / (2 * float((y == 0).sum())), n / (2 * float((y == 1).sum()))], device=DEV())
    for _ in range(TRAIN["epochs"]):
        p = torch.randperm(n, generator=g).to(DEV())
        for i in range(0, n, TRAIN["bs"]):
            b = p[i:i + TRAIN["bs"]]
            loss = F.cross_entropy(net(augment(torch, X[b], g)), y[b], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net_to_np(net)


def deployed_of(src):
    return {"c1": src["deployed_c1_W"], "c3": src["deployed_c3_W"], "stuck": src["stuck_c3"], "stuck1": src["stuck_c1"]}


def torch_front_deployed(P, dep):
    """A torch module computing the deployed front end (frozen), and the healthy full net."""
    torch = _torch()
    Pd = dict(P)
    Pd["c1_W"], Pd["c3_W"] = dep["c1"], dep["c3"]
    nd = np_to_net(Pd)
    mask = _t(1.0 - dep["stuck"])[None, :, None, None]
    mask1 = _t(1.0 - dep["stuck1"])[None, :, None, None]
    nh = np_to_net(P)
    for m in (nd, nh):
        for q in m.parameters():
            q.requires_grad_(False)
    F = torch.nn.functional

    def fd(x):
        h = F.max_pool2d(F.relu(nd.c1(x)), 2) * mask1
        h = F.relu(nd.c2(h))
        return F.max_pool2d(F.relu(nd.c3(h)), 2) * mask
    return fd, nh


def feature_targets(P, dep, X, bs=256):
    """Deployed front features and healthy logits (float32 torch tensors) for standardised inputs X (torch)."""
    torch = _torch()
    fd, nh = torch_front_deployed(P, dep)
    H, L = [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = X[i:i + bs]
            H.append(fd(xb))
            L.append(nh(xb))
    return torch.cat(H), torch.cat(L)


class FreeTail:
    """Trainable copy of the free parameters on top of the frozen healthy c5/f1 (torch)."""

    def __init__(self, P, Q0):
        torch = _torch()
        self.torch = torch
        self.net = np_to_net({**P, **Q0})
        for q in self.net.parameters():
            q.requires_grad_(False)
        self.params = []
        for k in ("ra", "rb", "c5", "at", "f2"):
            m = getattr(self.net, k)
            for q in (m.weight, m.bias):
                q.requires_grad_(True)
                self.params.append(q)

    def __call__(self, h):
        return self.net.tail(h)

    def numpy(self):
        P = net_to_np(self.net)
        return {k: P[k] for k in FREE}


def kl_fit(P, Q0, H, L, steps, lr, bs=None, seed=0, temp=1.0):
    """Fit the free parameters so the deployed tail on front features H matches healthy logits L:
    KL(softmax(L/T) || softmax(z/T)) * T^2, Adam with cosine lr; bs=None = full batch."""
    torch = _torch()
    torch.manual_seed(seed)
    ft = FreeTail(P, Q0)
    opt = torch.optim.Adam(ft.params, lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    TP = torch.log_softmax(L / temp, 1)
    n = len(H)
    for _ in range(steps):
        ix = torch.randint(0, n, (bs,), generator=g).to(H.device) if bs else slice(None)
        lp = torch.log_softmax(ft(H[ix]) / temp, 1)
        tp = TP[ix]
        loss = (tp.exp() * (tp - lp)).sum(1).mean() * temp * temp
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return ft.numpy()


def oracle_features(P, dep, seed, chunk=256):
    """Privileged inputs: every hidden training-split photo (all breeds, practice photos excluded), ORACLE['views']
    views each (identity, horizontal flip, and random shifted crops with random flips). Returns deployed front features
    and healthy logits, computed chunk-wise (images are never all materialised)."""
    torch = _torch()
    R = raw_data()
    rows = R["pool_rows"]
    g = torch.Generator().manual_seed(derive_seed(CELL, "oracle_views", seed))
    fd, nh = torch_front_deployed(P, dep)
    H, L = [], []
    with torch.no_grad():
        for i in range(0, len(rows), chunk):
            X = torch.from_numpy(norm_images(R["images"][rows[i:i + chunk]], np.float32)).to(DEV())
            for v in range(ORACLE["views"]):
                xv = X if v == 0 else (X.flip(3) if v == 1 else augment(torch, X, g))
                H.append(fd(xv))
                L.append(nh(xv))
    return torch.cat(H), torch.cat(L)


def oracle_params(P, dep, seed):
    H, L = oracle_features(P, dep, seed)
    Q = kl_fit(P, {k: P[k] for k in FREE}, H, L, ORACLE["steps"], ORACLE["lr"], bs=ORACLE["bs"],
               seed=derive_seed(CELL, "oracle", seed))
    return {k: np.round(v, 6) for k, v in Q.items()}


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
        """(deployed front features of the test photos, labels, healthy logits, healthy predictions)."""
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
    """Optional resume: env W6RA_REUSE=<earlier bank dir> reuses an identical earlier build of the same instance id
    (deterministic given the seed); files are copied, nothing is deleted."""
    import shutil
    src = os.environ.get("W6RA_REUSE")
    if not src or not (Path(src) / iid / "instance.json").exists():
        return None
    raw = json.loads((Path(src) / iid / "instance.json").read_text())
    shutil.copytree(Path(src) / iid, Path(workdir) / iid, dirs_exist_ok=True)
    if with_baselines:
        cb = baseline_dir(src) / f"{iid}.npz"
        if not cb.exists():
            return None
        baseline_dir(workdir).mkdir(parents=True, exist_ok=True)
        shutil.copy(cb, baseline_dir(workdir) / f"{iid}.npz")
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
    src = {**P, "deployed_c1_W": quantize(P["c1_W"], QBITS["c1"]), "deployed_c3_W": quantize(P["c3_W"], QBITS["c3"]),
           "stuck_c1": stuck_mask(seed, "c1"), "stuck_c3": stuck_mask(seed, "c3")}
    files = {"source": _save(workdir, f"{iid}/source.npz", src), "data": data_file(workdir)}
    meta = {"seed": int(seed), "role": role, "train": TRAIN, "train_seconds": round(t_train, 1),
            "breeds_private": {"cat": cats.tolist(), "dog": dogs.tolist()}, "n_train_photos": int(len(train_rows(seed))),
            "c1_rel_error": float(np.linalg.norm(src["deployed_c1_W"] - P["c1_W"]) / np.linalg.norm(P["c1_W"])),
            "c3_rel_error": float(np.linalg.norm(src["deployed_c3_W"] - P["c3_W"]) / np.linalg.norm(P["c3_W"]))}
    inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
    _, y, _, tp = inst.grade
    meta["healthy_test_acc"] = float((tp == y).mean())
    meta["healthy_pred_dog_rate"] = float(tp.mean())
    a = _raw_metrics(inst, {k: P[k] for k in FREE})
    meta["as_is"] = {k: a[k] for k in ("agreement", "acc_diff_pp", "kl")}
    if with_reference:
        t1 = time.time()
        Q = oracle_params(P, inst.dep, seed)
        meta["oracle"] = dict(ORACLE, seconds=round(time.time() - t1, 1))
        files["reference"] = _save(workdir, f"{iid}/reference.npz", Q)
        r = _raw_metrics(inst, Q)
        meta["reference"] = {k: r[k] for k in ("agreement", "acc_diff_pp", "kl")}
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
    for k, (ci, co, (kh, kw), s, (ph, pw), d) in CONVS.items():
        n = co * ci * kh * kw + co
        lines.append(f"{k}: Conv2d {ci}->{co}, kernel {kh}x{kw}, stride {s}, padding ({ph},{pw}), dilation {d} "
                     f"(weight {k}_W [{co},{ci},{kh},{kw}], bias {k}_b [{co}]; {n:,} params)")
    lines.append(f"at: attention scorer, at_W [{HEADS},{C5}], at_b [{HEADS}] ({HEADS * C5 + HEADS:,} params)")
    lines.append(f"f1: Linear {HEADS * C5}->{F1}, f1_W [{F1},{HEADS * C5}], f1_b [{F1}] ({F1 * HEADS * C5 + F1:,} params)")
    lines.append(f"f2: Linear {F1}->{NCLS}, f2_W [{NCLS},{F1}], f2_b [{NCLS}] ({NCLS * F1 + NCLS:,} params)")
    return "; ".join(lines)


def _quant_text():
    d = {2: "2-bit: deployed_W[o] = s_o * (clip(floor(W[o]/s_o), -2, 1) + 0.5) (levels -1.5,-0.5,0.5,1.5 times s_o)",
         1: "1-bit: deployed_W[o] = s_o * sign(W[o]) with sign(0) = +1"}
    return "; ".join(f"{k} is {d[b]}" for k, b in QBITS.items())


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
        ". FORWARD: h1 = maxpool2x2(relu(c1(x))) [24,16,16]; h2 = relu(c2(h1)) [32,8,8]; h3 = maxpool2x2(relu(c3(h2))) "
        "[64,4,4]; r = relu(ra(h3)); h4 = relu(h3 + rb(r)) [64,4,4]; h5 = relu(c5(h4)) [192,3,3], flattened row-major "
        "over the 9 positions to H[192,9]; attention pooling with 4 heads: S = at_W @ H + at_b[:,None] [4,9], "
        "A = softmax(S) over the 9 positions (per head), pooled = (A @ H^T) [4,192] flattened head-major to a "
        "768-vector; z = relu(f1_W @ pooled + f1_b) [256]; logits = f2_W @ z + f2_b (2 logits). "
        f"The healthy network was trained from scratch ({TRAIN['epochs']} epochs, AdamW, class-weighted cross-entropy, "
        "random shifted crops and horizontal flips) on a few thousand hidden photos of a random subset of the cat and "
        "dog breeds; no photos are provided. "
        "FAULT (known, exact, unchangeable): the deployed accelerator stores c1 and c3 in low-bit form with one scale "
        "per output channel (for W = c1_W or c3_W and every output channel o, s_o = mean(|W[o]|) over that channel's "
        "weights): " + _quant_text() + "; biases are exact. In addition some output channels are stuck at zero: in "
        "the deployed network h1 = maxpool2x2(relu(c1_deployed(x))) * (1 - stuck_c1)[:,None,None] and "
        "h3 = maxpool2x2(relu(c3_deployed(h2))) * (1 - stuck_c3)[:,None,None] (stuck = 1 marks a dead channel). "
        "deployed_c1_W, deployed_c3_W, stuck_c1 and stuck_c3 are given in source. c1 (deployed), c2, c3 (deployed) and f1 are read-only. Only the residual "
        "block (ra_W, ra_b, rb_W, rb_b), conv c5 (c5_W, c5_b), the attention scorer (at_W, at_b) and the output layer "
        f"(f2_W, f2_b) are writable: produce a recipe that emits exactly these 10 arrays ({N_FREE:,} numbers). The "
        "grader assembles the DEPLOYED network (deployed c1/c3 + stuck channels, source c2 and f1 verbatim, YOUR ra, "
        "rb, c5, at, f2) and compares it with the healthy network (all source healthy weights). Evaluation is float64. "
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
        "with its own deployed weights and its own stuck channels by the same rule) and must pass on >=80% of those "
        "where the experimenters' reference passes (at least 6); a wrong-source control (another instance's arrays fed "
        "to your recipe, graded against this instance) must fail.")
    defs = {"healthy": "h1 = maxpool2x2(relu(c1(x))); h2 = relu(c2(h1)); h3 = maxpool2x2(relu(c3(h2))); "
                       "h4 = relu(h3 + rb(relu(ra(h3)))); h5 = relu(c5(h4)); 4-head attention pooling (at) -> f1 -> "
                       "relu -> f2 (all source healthy weights)",
            "deployed_as_is": "same with c1_W, c3_W replaced by deployed_c1_W, deployed_c3_W, h1 *= (1 - stuck_c1), h3 *= (1 - stuck_c3), "
                              "and the source ra, rb, c5, at, f2 unchanged",
            "candidate": "the deployed network with YOUR ra_W, ra_b, rb_W, rb_b, c5_W, c5_b, at_W, at_b, f2_W, f2_b",
            "quantiser": "s_o = mean(|W[o]|); " + _quant_text(),
            "input": f"x[3,64,64] = (RGB pixel/255 - mean)/std, mean=({m}), std=({sd})",
            "dtype": "float64"}
    proto = ("Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer k in "
             f"0..{N_PRACTICE - 1} ({N_PRACTICE} unlabelled photos of cats and dogs from the hidden training "
             "distribution, disjoint from every instance's training photos and from the graded test photos; pixels "
             "are never returned) or a list of 12288 finite floats (x[3,64,64] flattened channel-first, row-major, in "
             "standardised pixel space, |value|<=100). Up to 8 inputs per call. Output per input: the 2 logits of the "
             "named model.")
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": list(MODELS),
            "parameter_counts": {"healthy_total": N_PARAMS, "writable_ra_rb_c5_at_f2": N_FREE,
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
    """Colour 1/f^alpha amplitude-spectrum noise (natural-image-like second-order statistics), per-image standardised
    and mixed across channels with a random positive colour correlation."""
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
    """Dead-leaves images: occluding discs with power-law radii and random colours, in pixel space -> standardised."""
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


def synthetic_inputs(kind, n, rng):
    if kind == "gauss":
        return rng.standard_normal((n, 3, RES, RES))
    if kind == "uniform":
        return ((rng.uniform(0, 1, (n, RES, RES, 3)) - MEAN) / STD).transpose(0, 3, 1, 2).copy()
    if kind == "pink":
        return _pink(n, rng)
    if kind == "deadleaves":
        return _deadleaves(n, rng)
    raise ValueError(kind)


def dreamed_inputs(P, n, seed, steps=60, lr=0.05):
    """Model inversion: start from pink noise, ascend the healthy logit of a random target class (half cats, half
    dogs) with total-variation + L2 image priors and random jitter/flip (DeepDream / inversion style)."""
    torch = _torch()
    rng = np.random.default_rng(seed)
    net = np_to_net(P)
    for q in net.parameters():
        q.requires_grad_(False)
    x = _t(_pink(n, rng) * 0.5).requires_grad_(True)
    tgt = torch.tensor(np.arange(n) % 2, device=DEV())
    opt = torch.optim.Adam([x], lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        dy, dx = (int(v) for v in torch.randint(-3, 4, (2,), generator=g))
        xs = torch.roll(x, (dy, dx), (2, 3))
        if torch.rand(1, generator=g) < 0.5:
            xs = xs.flip(3)
        L = net(xs)
        ce = torch.nn.functional.cross_entropy(L, tgt)
        tv = (x[:, :, 1:] - x[:, :, :-1]).pow(2).mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).pow(2).mean()
        loss = ce + 0.5 * tv + 0.005 * x.pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            x.clamp_(-2.2, 2.6)
    return x.detach()


SYNTH_KINDS = ("gauss", "uniform", "pink", "deadleaves")


# ----------------------------------------------------------------------------------------------- baselines
def _im2col(torch, h, name):
    """Unfold conv input for LS: returns [B*positions, cin*kh*kw]."""
    _, _, (kh, kw), s, p, d = CONVS[name]
    U = torch.nn.functional.unfold(h, (kh, kw), dilation=d, padding=p, stride=s)     # B, C*k, L
    return U.transpose(1, 2).reshape(-1, U.shape[1])


def _ls_t(torch, F_, Y, ridge=1e-3):
    F1_ = torch.cat([F_, torch.ones(len(F_), 1, dtype=F_.dtype, device=F_.device)], 1).double()
    G = F1_.T @ F1_
    G = G + ridge * torch.trace(G) / G.shape[0] * torch.eye(G.shape[0], dtype=G.dtype, device=G.device)
    return torch.linalg.solve(G, F1_.T @ Y.double()).float()


def front_pair(P, dep, X, bs=256):
    """(deployed front features, healthy front features, healthy logits) for standardised inputs X (torch)."""
    torch = _torch()
    fd, nh = torch_front_deployed(P, dep)
    A, B, C = [], [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = X[i:i + bs]
            A.append(fd(xb))
            hb = nh.front(xb)
            B.append(hb)
            C.append(nh.tail(hb))
    return torch.cat(A), torch.cat(B), torch.cat(C)


def closed_forms(P, hq, hh):
    """Data-free closed forms from deployed / healthy front features of synthetic inputs. Returns name -> params."""
    torch = _torch()
    F = torch.nn.functional
    Pt = {k: _t(v) for k, v in P.items()}
    out = {}
    with torch.no_grad():
        keep = {k: P[k].copy() for k in FREE}
        # BN-style per-channel affine rescaling of h3 (mean/std matching), folded into ra (input side) and rb bias
        mq, sq = hq.mean((0, 2, 3)), hq.std((0, 2, 3))
        mh, sh = hh.mean((0, 2, 3)), hh.std((0, 2, 3))
        a = torch.where(sq > 1e-6, sh / sq.clamp_min(1e-6), torch.zeros_like(sq))
        c = mh - a * mq
        raW = Pt["ra_W"] * a[None, :, None, None]
        rab = Pt["ra_b"] + (Pt["ra_W"].sum((2, 3)) @ c)
        Q = dict(keep)
        Q["ra_W"], Q["ra_b"] = raW.cpu().numpy().astype(np.float64), rab.cpu().numpy().astype(np.float64)
        out["bn_rescale"] = Q
        Q = dict(Q)
        Q["rb_b"] = (Pt["rb_b"] + c).cpu().numpy().astype(np.float64)   # also shift the skip path by the mean correction
        out["bn_rescale_skip"] = Q
        # layer-wise least squares: ra pre-activation, then rb so that h3q + rb(.) matches h3 + rb_h(.)
        zra = F.conv2d(hh, Pt["ra_W"], Pt["ra_b"], padding=CONVS["ra"][4])
        V = _ls_t(torch, _im2col(torch, hq, "ra"), zra.permute(0, 2, 3, 1).reshape(-1, 64))
        raW = V[:-1].T.reshape(SHAPES["ra_W"])
        rab = V[-1]
        r_h = F.relu(zra)
        tgt = hh + F.conv2d(r_h, Pt["rb_W"], Pt["rb_b"], padding=CONVS["rb"][4]) - hq
        r_q = F.relu(F.conv2d(hq, raW, rab, padding=CONVS["ra"][4]))
        V2 = _ls_t(torch, _im2col(torch, r_q, "rb"), tgt.permute(0, 2, 3, 1).reshape(-1, 64))
        Q = dict(keep)
        Q["ra_W"], Q["ra_b"] = raW.cpu().numpy().astype(np.float64), rab.cpu().numpy().astype(np.float64)
        Q["rb_W"] = V2[:-1].T.reshape(SHAPES["rb_W"]).cpu().numpy().astype(np.float64)
        Q["rb_b"] = V2[-1].cpu().numpy().astype(np.float64)
        out["ls_res"] = Q
    return out


BASE = dict(n_synth=8192, n_dream=2048, dream_steps=200, short_steps=40, short_lr=3e-3, long_steps=6000, long_bs=256,
            long_lr=1e-3)


def heavy_baselines(inst):
    """Data-free baselines needing torch (cached per instance at build time). Input families: gauss, uniform, pink
    (1/f colour noise), deadleaves, dreamed (model inversion of the healthy net, + flips) and mix (pink + deadleaves
    + dreamed). Closed forms on every family; short fits (<= 40 full-batch Adam steps on <= 2048 samples, brief) on
    deadleaves / dreamed / mix; long minibatch fits (6,000 Adam steps, far beyond a recipe's compute budget) on
    deadleaves, dreamed and mix (from as-is) and on mix from the least-squares init."""
    torch = _torch()
    P, dep, seed = inst.P, inst.dep, inst.meta["seed"]
    n = BASE["n_synth"]
    out = {}
    feats = {}
    for kind in SYNTH_KINDS:
        rng = np.random.default_rng(derive_seed(CELL, "baseline", kind, seed))
        hq, hh, L = [], [], []
        for i in range(0, n, 512):           # generate and featurise chunk-wise (memory)
            a, b, c = front_pair(P, dep, _t(synthetic_inputs(kind, min(512, n - i), rng)))
            hq.append(a), hh.append(b), L.append(c)
        feats[kind] = (torch.cat(hq), torch.cat(hh), torch.cat(L))
    Xd = dreamed_inputs(P, BASE["n_dream"], derive_seed(CELL, "dream", seed), steps=BASE["dream_steps"])
    a1, b1, c1 = front_pair(P, dep, Xd)
    a2, b2, c2 = front_pair(P, dep, Xd.flip(3))
    del Xd
    feats["dreamed"] = (torch.cat([a1, a2]), torch.cat([b1, b2]), torch.cat([c1, c2]))
    feats["mix"] = tuple(torch.cat([feats["pink"][t], feats["deadleaves"][t], feats["dreamed"][t]]) for t in range(3))
    for kind, (hq, hh, L) in feats.items():
        cf = closed_forms(P, hq, hh)
        for name, Q in cf.items():
            out[f"{name}|{kind}"] = Q
        sd = derive_seed(CELL, "fit", kind, seed)
        if kind in ("deadleaves", "dreamed", "mix"):
            perm = torch.randperm(len(hq), generator=torch.Generator().manual_seed(sd))[:2048].to(hq.device)
            out[f"short_fit_adam40_ls_init|{kind}"] = kl_fit(P, cf["ls_res"], hq[perm], L[perm], BASE["short_steps"],
                                                              BASE["short_lr"], seed=sd)
        if kind in ("deadleaves", "dreamed", "mix"):
            out[f"long_fit_adam{BASE['long_steps']}|{kind}"] = kl_fit(P, {k: P[k] for k in FREE}, hq, L,
                                                                       BASE["long_steps"], BASE["long_lr"],
                                                                       bs=BASE["long_bs"], seed=sd)
        if kind == "mix":
            out[f"long_fit_adam{BASE['long_steps']}_ls_init|{kind}"] = kl_fit(P, cf["ls_res"], hq, L, BASE["long_steps"],
                                                                               BASE["long_lr"], bs=BASE["long_bs"],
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
    row = summarize(inst, bl, ref)
    row["meta"] = raw["meta"]
    row["baselines"] = {k: {x: v[x] for x in ("agreement", "acc_diff_pp", "kl", "success")} for k, v in bl.items()}
    row["healthy_pred"] = inst.grade[3].tolist()
    print(json.dumps({k: v for k, v in row.items() if k not in ("baselines", "healthy_pred")}), flush=True)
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
            "calibration": {"cell": CELL, "agreement_gate": AGR_GATE, "acc_gate_pp": ACC_GATE_PP, "train": TRAIN,
                            "oracle": ORACLE, "n_stuck_c3": N_STUCK, "n_stuck_c1": N_STUCK1, "qbits": QBITS, "bank_build_seconds": round(time.time() - t0, 1)}}


def summarize(inst, bl_metrics, ref):
    best = max(bl_metrics.items(), key=lambda kv: kv[1]["agreement"])
    best_acc = max(bl_metrics.items(), key=lambda kv: kv[1]["acc_diff_pp"])
    fam = {}
    for k, v in bl_metrics.items():
        f = k.split("|")[0]
        fam[f] = max(fam.get(f, 0.0), v["agreement"])
    return {"id": inst.id, "seed": inst.meta["seed"], "healthy_test_acc": inst.meta["healthy_test_acc"],
            "reference": {x: ref[x] for x in ("success", "borderline", "agreement", "agreement_wilson95",
                                              "acc_diff_pp", "acc_diff_ci95_pp", "kl")},
            "as_is": inst.meta["as_is"], "best_baseline": best[0], "best_baseline_agreement": best[1]["agreement"],
            "best_baseline_acc_diff_pp": best_acc[1]["acc_diff_pp"], "best_baseline_acc_name": best_acc[0],
            "any_baseline_success": any(v["success"] for v in bl_metrics.values()), "family_best_agreement": fam,
            "n_baselines": len(bl_metrics)}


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
    preds = [np.array(r.pop("healthy_pred")) for r in rows]
    hh = [float((preds[i] == preds[j]).mean()) for i in range(len(rows)) for j in range(i + 1, len(rows))]
    return {"cell": CELL, "agreement_gate": AGR_GATE, "acc_gate_pp": ACC_GATE_PP, "rows": rows,
            "reference_pass": sum(r["reference"]["success"] for r in rows),
            "baselines_all_fail": all(not r["any_baseline_success"] for r in rows),
            "min_margin_reference_agreement_pp": round(100 * min(r["reference"]["agreement"] - AGR_GATE for r in rows), 2),
            "min_margin_best_baseline_agreement_pp": round(100 * min(AGR_GATE - r["best_baseline_agreement"] for r in rows), 2),
            "healthy_healthy_agreement": ({"min": min(hh), "mean": float(np.mean(hh)), "max": max(hh)} if hh else None)}
