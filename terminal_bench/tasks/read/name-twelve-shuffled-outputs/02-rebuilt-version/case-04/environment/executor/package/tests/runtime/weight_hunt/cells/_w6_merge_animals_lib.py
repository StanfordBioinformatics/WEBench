"""Library for cell w6_merge_animals (web6c, MERGE, vision, real natural photos).

Host-side only (never shipped to the agent image): photo loading and splits, the CNN (torch for training, numpy for
the forward used by the oracle sidecar and the grader), source / oracle / joint training (torch, 2 threads), data-free
merges (copy, averaging, weight matching, task arithmetic, TIES, stack-and-prune with head calibrations, head
transplant by feature regression), data-free input families (Gaussian, 1/f colour noise, dead leaves, model-inversion
"dreams") and data-free distillation.

Architecture ("source" with k outputs; the merged network has kA+kB outputs), input 3x64x64 NCHW:
  c1  Conv 3->48,  kernel 5x7, stride 4, pad (2,3), ReLU                 -> 48x16x16
  c2  Conv 48->48, kernel 3x3, dilation 2, pad 2, ReLU; max-pool 2x2     -> 48x8x8
  c3  Conv 48->128, kernel 1x7, pad (0,3), ReLU                          -> 128x8x8
  c4  depthwise Conv 128 (groups 128), kernel 7x1, pad (3,0), ReLU       -> 128x8x8
  c5  residual: r = h + ReLU(Conv 128->128 3x3 pad 1 (h))                 -> 128x8x8
  att attention pooling: a = softmax over the 64 positions of (att_v . r_p); p = sum_p a_p r_p   -> 128
  fc  Linear 128->64, ReLU; head Linear 64->k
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
S = 64
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])
N_CAT, N_DOG = 12, 25
KA, KB = 6, 6                      # breeds per source (A: cat breeds, B: dog breeds)
PRACTICE_PER_BREED = 6             # train-split photos per breed reserved as unlabelled forward practice inputs
DEV = None
LAYERS = ("c1", "c2", "c3", "c4", "c5", "fc", "head")
NET = ("c1_W", "c1_b", "c2_W", "c2_b", "c3_W", "c3_b", "c4_W", "c4_b", "c5_W", "c5_b", "att_v",
       "fc_W", "fc_b", "head_W", "head_b")
SOURCE_TRAIN = dict(frac=0.9, epochs=40, lr=2e-3, wd=5e-4, bs=64)
ORACLE = dict(epochs=8, lr=5e-4, wd=5e-4, bs=64, kl_weight=1.0, T=2.0)     # fine-tune of oracle_init(A, B)
JOINT = dict(epochs=40, lr=2e-3, wd=5e-4, bs=64)


def shapes(k):
    return {"c1_W": (48, 3, 5, 7), "c1_b": (48,), "c2_W": (48, 48, 3, 3), "c2_b": (48,),
            "c3_W": (128, 48, 1, 7), "c3_b": (128,), "c4_W": (128, 1, 7, 1), "c4_b": (128,),
            "c5_W": (128, 128, 3, 3), "c5_b": (128,), "att_v": (128,), "fc_W": (64, 128), "fc_b": (64,),
            "head_W": (k, 64), "head_b": (k,)}


def n_params(k):
    return sum(math.prod(s) for s in shapes(k).values())


def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def _torch():
    import torch
    torch.set_num_threads(2)
    torch.backends.nnpack.set_flags(False)     # NNPACK is several times slower than the default CPU path here
    global DEV
    DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch


# ----------------------------------------------------------------------------------------------- data
_RAW = {}


def raw():
    """images uint8 [N,64,64,3], breed (0..11 cats, 12..36 dogs), split (0 train, 1 private test), practice mask."""
    if not _RAW:
        z = np.load(DATA)
        _RAW["images"] = z["images"]
        _RAW["breed"] = z["breed"].astype(np.int64)
        _RAW["split"] = z["split"].astype(np.int64)
        prac = np.zeros(len(_RAW["breed"]), bool)
        rng = np.random.default_rng(derive_seed("w6_merge_animals", "practice_pool"))
        for b in range(N_CAT + N_DOG):
            idx = np.flatnonzero((_RAW["breed"] == b) & (_RAW["split"] == 0))
            prac[rng.choice(idx, PRACTICE_PER_BREED, replace=False)] = True
        _RAW["practice"] = prac
    return _RAW


def to_input(u8):
    """uint8 NHWC photos -> float64 NCHW standardised input."""
    x = (u8.astype(np.float64) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def breed_split(tag, seed):
    """A = KA cat breeds, B = KB dog breeds (global breed ids, random order = logit order)."""
    rng = np.random.default_rng(derive_seed(tag, "split", seed))
    A = [int(c) for c in rng.choice(N_CAT, KA, replace=False)]
    B = [int(c) + N_CAT for c in rng.choice(N_DOG, KB, replace=False)]
    return A, B


def pool_rows(classes):
    R = raw()
    return np.flatnonzero((R["split"] == 0) & ~R["practice"] & np.isin(R["breed"], classes))


def test_rows(classes):
    R = raw()
    return np.flatnonzero((R["split"] == 1) & np.isin(R["breed"], classes))


def practice_rows(classes):
    R = raw()
    return np.flatnonzero(R["practice"] & np.isin(R["breed"], classes))


# ----------------------------------------------------------------------------------------------- numpy forward
def conv_np(x, W, b, stride=(1, 1), pad=(0, 0), dil=(1, 1), depthwise=False):
    O, Cg, kh, kw = W.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad[0], pad[0]), (pad[1], pad[1]))) if any(pad) else x
    win = sliding_window_view(xp, (dil[0] * (kh - 1) + 1, dil[1] * (kw - 1) + 1), axis=(2, 3))
    win = win[:, :, ::stride[0], ::stride[1], ::dil[0], ::dil[1]]           # N, C, Ho, Wo, kh, kw
    N, C, Ho, Wo = win.shape[:4]
    if depthwise:
        return np.einsum("nchwij,cij->nchw", win, W[:, 0], optimize=True) + b[None, :, None, None]
    cols = np.ascontiguousarray(win.transpose(0, 2, 3, 1, 4, 5)).reshape(N * Ho * Wo, C * kh * kw)
    out = cols @ W.reshape(O, -1).T + b
    return np.ascontiguousarray(out.reshape(N, Ho, Wo, O).transpose(0, 3, 1, 2))


def maxpool_np(x):
    N, C, H, W = x.shape
    return x.reshape(N, C, H // 2, 2, W // 2, 2).max(axis=(3, 5))


def relu(z):
    return np.maximum(z, 0.0)


def trunk_np(P, X):
    """Returns (r [N,128,8,8], pooled [N,128], fc features [N,64])."""
    h = relu(conv_np(X, P["c1_W"], P["c1_b"], stride=(4, 4), pad=(2, 3)))
    h = maxpool_np(relu(conv_np(h, P["c2_W"], P["c2_b"], pad=(2, 2), dil=(2, 2))))
    h = relu(conv_np(h, P["c3_W"], P["c3_b"], pad=(0, 3)))
    h = relu(conv_np(h, P["c4_W"], P["c4_b"], pad=(3, 0), depthwise=True))
    r = h + relu(conv_np(h, P["c5_W"], P["c5_b"], pad=(1, 1)))
    s = np.einsum("nchw,c->nhw", r, P["att_v"]).reshape(len(r), -1)
    s = s - s.max(1, keepdims=True)
    a = np.exp(s)
    a /= a.sum(1, keepdims=True)
    p = np.einsum("ncq,nq->nc", r.reshape(len(r), r.shape[1], -1), a)
    f = relu(p @ P["fc_W"].T + P["fc_b"])
    return r, p, f


def logits_np(P, X, batch=50):
    out = []
    for i in range(0, len(X), batch):
        f = trunk_np(P, X[i:i + batch])[2]
        out.append(f @ P["head_W"].T + P["head_b"])
    return np.concatenate(out) if out else np.zeros((0, P["head_W"].shape[0]))


def features_np(P, X, batch=50):
    return np.concatenate([trunk_np(P, X[i:i + batch])[2] for i in range(0, len(X), batch)])


def log_softmax(L):
    L = np.asarray(L, np.float64)
    m = L.max(1, keepdims=True)
    return L - m - np.log(np.exp(L - m).sum(1, keepdims=True))


# ----------------------------------------------------------------------------------------------- torch model
def tnet(torch, k):
    nn = torch.nn
    F = torch.nn.functional

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1 = nn.Conv2d(3, 48, (5, 7), stride=4, padding=(2, 3))
            self.c2 = nn.Conv2d(48, 48, 3, padding=2, dilation=2)
            self.c3 = nn.Conv2d(48, 128, (1, 7), padding=(0, 3))
            self.c4 = nn.Conv2d(128, 128, (7, 1), padding=(3, 0), groups=128)
            self.c5 = nn.Conv2d(128, 128, 3, padding=1)
            self.att = nn.Parameter(torch.randn(128) * 0.05)
            self.fc = nn.Linear(128, 64)
            self.head = nn.Linear(64, k)

        def features(self, x):
            h = F.relu(self.c1(x))
            h = F.max_pool2d(F.relu(self.c2(h)), 2)
            h = F.relu(self.c3(h))
            # depthwise 7x1 conv written out (same weights/semantics as self.c4; much faster on CPU)
            hp = F.pad(h, (0, 0, 3, 3))
            w = self.c4.weight[:, 0, :, 0]
            h = F.relu(self.c4.bias[None, :, None, None]
                       + sum(hp[:, :, k:k + 8, :] * w[None, :, k, None, None] for k in range(7)))
            r = h + F.relu(self.c5(h))
            s = torch.einsum("nchw,c->nhw", r, self.att).flatten(1)
            a = torch.softmax(s, 1)
            p = torch.einsum("ncq,nq->nc", r.flatten(2), a)
            return F.relu(self.fc(p))

        def forward(self, x):
            return self.head(self.features(x))

    return Net().to(DEV)


def to_np(net):
    f = lambda t: t.detach().cpu().numpy().astype(np.float32).astype(np.float64)
    P = {}
    for l in LAYERS:
        m = getattr(net, l)
        P[f"{l}_W"], P[f"{l}_b"] = f(m.weight), f(m.bias)
    P["att_v"] = f(net.att)
    return P


def load_into(torch, net, P):
    with torch.no_grad():
        for l in LAYERS:
            m = getattr(net, l)
            m.weight.copy_(torch.tensor(P[f"{l}_W"], dtype=torch.float32))
            m.bias.copy_(torch.tensor(P[f"{l}_b"], dtype=torch.float32))
        net.att.copy_(torch.tensor(P["att_v"], dtype=torch.float32))


def augment(torch, x, g):
    """Random horizontal flip and random shift (+-4 px, reflect padding), per sample."""
    n = len(x)
    flip = (torch.rand(n, generator=g) < 0.5).to(x.device)
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    xp = torch.nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
    dx = torch.randint(0, 9, (n,), generator=g)
    dy = torch.randint(0, 9, (n,), generator=g)
    return torch.stack([xp[i, :, dy[i]:dy[i] + S, dx[i]:dx[i] + S] for i in range(n)])


def _fit(torch, net, X, y, epochs, lr, wd, bs, seed, teacher_fn=None, aug=True):
    """Generic AdamW + cosine training. teacher_fn(z, xb, idx) -> extra loss."""
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd)
    n = len(X)
    steps = epochs * math.ceil(n / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        p = torch.randperm(n, generator=g)
        for i in range(0, n, bs):
            b = p[i:i + bs]
            xb = augment(torch, X[b], g) if aug else X[b]
            z = net(xb)
            loss = torch.nn.functional.cross_entropy(z, y[b])
            if teacher_fn is not None:
                loss = loss + teacher_fn(z, xb, b)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net


def train_source(tag, seed, classes):
    """One source: the CNN with len(classes) outputs, trained on a random 90% of the hidden training photos of its
    own breeds only (logit k = breed classes[k])."""
    torch = _torch()
    R = raw()
    pool = pool_rows(classes)
    rng = np.random.default_rng(derive_seed(tag, "rows", seed))
    rows = np.sort(rng.choice(pool, int(round(SOURCE_TRAIN["frac"] * len(pool))), replace=False))
    X = torch.tensor(to_input(R["images"][rows]), dtype=torch.float32).to(DEV)
    cmap = {c: i for i, c in enumerate(classes)}
    y = torch.tensor([cmap[int(c)] for c in R["breed"][rows]]).to(DEV)
    torch.manual_seed(derive_seed(tag, "init", seed))
    net = tnet(torch, len(classes))
    _fit(torch, net, X, y, SOURCE_TRAIN["epochs"], SOURCE_TRAIN["lr"], SOURCE_TRAIN["wd"], SOURCE_TRAIN["bs"],
         derive_seed(tag, "order", seed))
    return to_np(net)


def train_merged(tag, seed, A, B, init=None, teachers=None, cfg=None):
    """(kA+kB)-way training of the merged architecture on ALL hidden training photos of the two breed sets
    (privileged). init=None: from scratch (jointly trained network); init=params: fine-tune a merge.
    teachers=(PA, PB): within-group KL distillation from the two sources on the (augmented) hidden photos."""
    torch = _torch()
    cfg = cfg or (JOINT if init is None else ORACLE)
    R = raw()
    classes = list(A) + list(B)
    rows = pool_rows(classes)
    X = torch.tensor(to_input(R["images"][rows]), dtype=torch.float32).to(DEV)
    cmap = {c: i for i, c in enumerate(classes)}
    y = torch.tensor([cmap[int(c)] for c in R["breed"][rows]]).to(DEV)
    torch.manual_seed(derive_seed(tag, "merged_init", seed))
    net = tnet(torch, len(classes))
    if init is not None:
        load_into(torch, net, init)
    tfn = None
    if teachers is not None and cfg.get("kl_weight", 0) > 0:
        PA, PB = teachers
        ta, tb = tnet(torch, len(A)), tnet(torch, len(B))
        load_into(torch, ta, PA)
        load_into(torch, tb, PB)
        for t in (ta, tb):
            for q in t.parameters():
                q.requires_grad_(False)
        isA = torch.tensor(np.isin(R["breed"][rows], A)).to(DEV)
        T, w, kA = cfg["T"], cfg["kl_weight"], len(A)

        def tfn(z, xb, b):
            with torch.no_grad():
                la = torch.log_softmax(ta(xb) / T, 1)
                lb = torch.log_softmax(tb(xb) / T, 1)
            sa = torch.log_softmax(z[:, :kA] / T, 1)
            sb = torch.log_softmax(z[:, kA:] / T, 1)
            kla = (la.exp() * (la - sa)).sum(1)
            klb = (lb.exp() * (lb - sb)).sum(1)
            return w * T * T * torch.where(isA[b], kla, klb).mean()
    _fit(torch, net, X, y, cfg["epochs"], cfg["lr"], cfg["wd"], cfg["bs"], derive_seed(tag, "merged_order", seed), tfn)
    return to_np(net)


PRETRAIN = dict(epochs=40, lr=2e-3, wd=5e-4, bs=64, seed=7600)
PRETRAIN_DIR = Path(os.environ.get("WEB_HUNT_DATA", str(ROOT / "data_hunt"))) / "web6" / "w6_merge_animals"


def pretrained():
    """Privileged ORACLE ingredient (host-side only, shared by all instances): the architecture with an all-breed head
    trained from scratch on ALL hidden training photos of both species (every breed; practice photos and the private
    test split excluded). Cached under data_hunt/web6/w6_merge_animals/."""
    path = PRETRAIN_DIR / f"pretrained_s{PRETRAIN['seed']}_e{PRETRAIN['epochs']}.npz"
    if path.exists():
        z = np.load(path)
        return {k: np.asarray(z[k], np.float64) for k in z.files}
    torch = _torch()
    R = raw()
    rows = np.flatnonzero((R["split"] == 0) & ~R["practice"])
    X = torch.tensor(to_input(R["images"][rows]), dtype=torch.float32).to(DEV)
    y = torch.tensor(R["breed"][rows]).to(DEV)
    torch.manual_seed(PRETRAIN["seed"])
    net = tnet(torch, N_CAT + N_DOG)
    _fit(torch, net, X, y, PRETRAIN["epochs"], PRETRAIN["lr"], PRETRAIN["wd"], PRETRAIN["bs"], PRETRAIN["seed"] + 1)
    P = to_np(net)
    PRETRAIN_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **P)
    return P


def oracle_init(A, B):
    """Pre-trained trunk + the rows of its all-breed head for this instance's breeds (A's then B's)."""
    P = pretrained()
    M = {k: P[k].copy() for k in NET if not k.startswith("head")}
    cls = list(A) + list(B)
    M["head_W"], M["head_b"] = P["head_W"][cls].copy(), P["head_b"][cls].copy()
    return M


# ----------------------------------------------------------------------------------------------- merges (data-free)
# permutation groups: G1 = c1 out (48), G2 = c2 out (48), G3 = c3/c4/c5 out + residual stream (128), G4 = fc out (64)
PERM_SPEC = {"c1_W": {0: "G1"}, "c1_b": {0: "G1"}, "c2_W": {0: "G2", 1: "G1"}, "c2_b": {0: "G2"},
             "c3_W": {0: "G3", 1: "G2"}, "c3_b": {0: "G3"}, "c4_W": {0: "G3"}, "c4_b": {0: "G3"},
             "c5_W": {0: "G3", 1: "G3"}, "c5_b": {0: "G3"}, "att_v": {0: "G3"}, "fc_W": {0: "G4", 1: "G3"},
             "fc_b": {0: "G4"}, "head_W": {1: "G4"}}
GROUP_SIZE = {"G1": 48, "G2": 48, "G3": 128, "G4": 64}
TRUNK = tuple(k for k in NET if not k.startswith("head"))


def apply_perm(P, perms):
    Q = {k: v.copy() for k, v in P.items()}
    for k, ax in PERM_SPEC.items():
        for a, g in ax.items():
            if g in perms:
                Q[k] = np.take(Q[k], perms[g], axis=a)
    return Q


def head_concat(PA, PB, M, cal=(1.0, 0.0, 1.0, 0.0)):
    """Merged head from the two source heads acting on the merged fc features (same units)."""
    sA, oA, sB, oB = cal
    M = dict(M)
    M["head_W"] = np.concatenate([sA * PA["head_W"], sB * PB["head_W"]])
    M["head_b"] = np.concatenate([sA * PA["head_b"] + oA, sB * PB["head_b"] + oB])
    return M


def copy_one(PA, PB, which="A"):
    P = PA if which == "A" else PB
    other = PB if which == "A" else PA
    M = {k: P[k].copy() for k in TRUNK}
    kO = other["head_W"].shape[0]
    Wo, bo = np.zeros((kO, 64)), np.full(kO, -10.0)
    if which == "A":
        M["head_W"], M["head_b"] = np.concatenate([P["head_W"], Wo]), np.concatenate([P["head_b"], bo])
    else:
        M["head_W"], M["head_b"] = np.concatenate([Wo, P["head_W"]]), np.concatenate([bo, P["head_b"]])
    return M


def average(PA, PB, lam=0.5):
    M = {k: lam * PA[k] + (1 - lam) * PB[k] for k in TRUNK}
    return head_concat(PA, PB, M)


def weight_matching(PA, PB, iters=8):
    """Permutation of B's channels/units maximising weight similarity to A (coordinate descent over the 4 groups)."""
    from scipy.optimize import linear_sum_assignment
    perms = {g: np.arange(n) for g, n in GROUP_SIZE.items()}
    for _ in range(iters):
        changed = False
        for g in GROUP_SIZE:
            others = {h: p for h, p in perms.items() if h != g}
            Bp = apply_perm(PB, others)
            Sim = np.zeros((GROUP_SIZE[g], GROUP_SIZE[g]))
            for k, ax in PERM_SPEC.items():
                if k.startswith("head"):
                    continue
                for a, gg in ax.items():
                    if gg != g:
                        continue
                    wa = np.moveaxis(PA[k], a, 0).reshape(GROUP_SIZE[g], -1)
                    wb = np.moveaxis(Bp[k], a, 0).reshape(GROUP_SIZE[g], -1)
                    if k == "c5_W":     # both axes in G3: apply the current G3 perm to the other axis
                        other_ax = 1 - a
                        wb = np.moveaxis(np.take(PB[k], perms["G3"], axis=other_ax), a, 0).reshape(GROUP_SIZE[g], -1)
                    Sim += wa @ wb.T
            p = linear_sum_assignment(-Sim)[1]
            if not np.array_equal(p, perms[g]):
                changed = True
            perms[g] = p
        if not changed:
            break
    return apply_perm(PB, perms)


def task_arithmetic(PA, PBa, lam=0.5):
    M = {k: lam * (PA[k] + PBa[k]) for k in TRUNK}
    return head_concat(PA, PBa, M)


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


def importance(P):
    n = lambda W, ax: np.sqrt((np.moveaxis(W, ax, 0).reshape(W.shape[ax], -1) ** 2).sum(1))
    return {"G1": n(P["c1_W"], 0) * n(P["c2_W"], 1),
            "G2": n(P["c2_W"], 0) * n(P["c3_W"], 1),
            "G3": n(P["c3_W"], 0) * np.abs(P["c4_W"]).reshape(128, -1).sum(1) * (n(P["fc_W"], 1) + n(P["c5_W"], 1)),
            "G4": n(P["fc_W"], 0) * n(P["head_W"], 1)}


def stack_prune(PA, PB, cal=(1.0, 0.0, 1.0, 0.0), att_scale=1.0):
    """Stack the two sources side by side at half width: keep the most important half of each source's channels in
    every group (weight-norm products), block-diagonal convolutions / fc, a shared attention vector (the two halves'
    attention scores add up, scaled by att_scale), and the two heads on their own fc halves (cal = sA, oA, sB, oB)."""
    keep = []
    for P in (PA, PB):
        imp = importance(P)
        keep.append({g: np.sort(np.argsort(-imp[g])[:GROUP_SIZE[g] // 2]) for g in GROUP_SIZE})
    sub = []
    for P, kp in zip((PA, PB), keep):
        Q = {}
        for k, ax in PERM_SPEC.items():
            v = P[k]
            for a, g in ax.items():
                v = np.take(v, kp[g], axis=a)
            Q[k] = v
        Q["head_b"] = P["head_b"]
        sub.append(Q)
    a, b = sub
    M = {}
    for k, ax in PERM_SPEC.items():
        if k.startswith("head"):
            continue
        if len(ax) == 2 and k != "c4_W":
            o, i = a[k].shape[:2]
            W = np.zeros((2 * o, 2 * i) + a[k].shape[2:])
            W[:o, :i], W[o:, i:] = a[k], b[k]
            M[k] = W
        else:
            M[k] = np.concatenate([a[k], b[k]])
    M["att_v"] = att_scale * M["att_v"]
    sA, oA, sB, oB = cal
    kA, kB = PA["head_W"].shape[0], PB["head_W"].shape[0]
    W = np.zeros((kA + kB, 64))
    W[:kA, :32], W[kA:, 32:] = sA * a["head_W"], sB * b["head_W"]
    M["head_W"] = W
    M["head_b"] = np.concatenate([sA * PA["head_b"] + oA, sB * PB["head_b"] + oB])
    return M


def calibrations(LA, LB):
    """Data-free head calibrations (sA, oA, sB, oB) from the two sources' logits on synthetic inputs."""
    out = {"raw": (1.0, 0.0, 1.0, 0.0)}
    out["zscore"] = (1 / LA.std(), -LA.mean() / LA.std(), 1 / LB.std(), -LB.mean() / LB.std())
    out["maxlogit"] = (1.0, -LA.max(1).mean(), 1.0, -LB.max(1).mean())
    lse = lambda L: (np.log(np.exp(L - L.max(1, keepdims=True)).sum(1)) + L.max(1)).mean()
    out["energy"] = (1.0, -lse(LA), 1.0, -lse(LB))
    return out


def head_transplant(PA, PB, X, which="A", ridge=1e-2):
    """Keep one source's full trunk (and head); fit the other source's head rows on the kept trunk's fc features by
    ridge regression to the other source's logits on synthetic inputs X; z-score calibration of the two blocks."""
    P, O = (PA, PB) if which == "A" else (PB, PA)
    F = features_np(P, X)
    LO = logits_np(O, X)
    U = np.concatenate([F, np.ones((len(F), 1))], 1)
    G = U.T @ U
    V = np.linalg.solve(G + ridge * np.trace(G) / len(G) * np.eye(len(G)), U.T @ LO)
    LP = F @ P["head_W"].T + P["head_b"]
    Lf = U @ V
    Wp, bp = P["head_W"] / LP.std(), (P["head_b"] - LP.mean()) / LP.std()
    Wo, bo = V[:-1].T / Lf.std(), (V[-1] - Lf.mean()) / Lf.std()
    M = {k: P[k].copy() for k in TRUNK}
    if which == "A":
        M["head_W"], M["head_b"] = np.concatenate([Wp, Wo]), np.concatenate([bp, bo])
    else:
        M["head_W"], M["head_b"] = np.concatenate([Wo, Wp]), np.concatenate([bo, bp])
    return M


# ----------------------------------------------------------------------------------------------- data-free inputs
def _std(img01):
    """[n,64,64,3] in [0,1] -> standardised NCHW."""
    return np.ascontiguousarray(((np.clip(img01, 0, 1) - MEAN) / STD).transpose(0, 3, 1, 2))


def synthetic_inputs(kind, n, rng):
    if kind == "gauss":
        return rng.standard_normal((n, 3, S, S))
    if kind == "pink":                       # 1/f^alpha colour noise with random colour mixing
        fy = np.fft.fftfreq(S)[:, None]
        fx = np.fft.rfftfreq(S)[None, :]
        f = np.sqrt(fx ** 2 + fy ** 2)
        f[0, 0] = 1.0
        out = np.empty((n, S, S, 3))
        for i in range(n):
            alpha = rng.uniform(1.0, 2.2)
            spec = (rng.standard_normal((3,) + f.shape) + 1j * rng.standard_normal((3,) + f.shape)) / f ** alpha
            spec[:, 0, 0] = 0
            img = np.fft.irfft2(spec, s=(S, S)).transpose(1, 2, 0)
            img = img / (img.std() + 1e-9)
            mix = np.eye(3) * rng.uniform(0.2, 1.0) + rng.uniform(0.3, 1.0)   # correlated colours
            img = img @ mix.T
            img = img / (img.std() + 1e-9) * rng.uniform(0.15, 0.3) + rng.uniform(0.3, 0.6, 3)
            out[i] = img
        return _std(out)
    if kind == "leaves":                     # dead-leaves model: occluding discs, power-law radii, random colours
        yy, xx = np.mgrid[0:S, 0:S]
        img = np.tile(rng.uniform(0, 1, (n, 1, 1, 3)), (1, S, S, 1))
        for _ in range(120):
            r = (2.0 ** -2 + rng.uniform(0, 1, n) * (24.0 ** -2 - 2.0 ** -2)) ** -0.5
            cx, cy = rng.uniform(-8, S + 8, n), rng.uniform(-8, S + 8, n)
            m = (xx[None] - cx[:, None, None]) ** 2 + (yy[None] - cy[:, None, None]) ** 2 <= (r ** 2)[:, None, None]
            col = rng.uniform(0, 1, (n, 3))
            img = np.where(m[..., None], col[:, None, None, :], img)
        p = np.pad(img, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
        img = sum(p[:, i:i + S, j:j + S] for i in range(3) for j in range(3)) / 9
        return _std(img)
    raise ValueError(kind)


LO_IN = (0 - MEAN) / STD
HI_IN = (1 - MEAN) / STD


def dreams(P, classes, n, seed, steps=200, tv=0.5, l2=0.01, lr=0.05):
    """Model inversion of a source: inputs optimised (with random jitter/flip each step, a total-variation and L2
    prior and the pixel range enforced) so that the source assigns its class k (balanced) with high confidence.
    Returns (X standardised NCHW, local class index k of each input)."""
    torch = _torch()
    rng = np.random.default_rng(seed)
    k = len(classes)
    t = np.arange(n) % k
    x0 = synthetic_inputs("pink", n, rng)
    net = tnet(torch, k)
    load_into(torch, net, P)
    for q in net.parameters():
        q.requires_grad_(False)
    lo = torch.tensor(LO_IN, dtype=torch.float32, device=DEV)[None, :, None, None]
    hi = torch.tensor(HI_IN, dtype=torch.float32, device=DEV)[None, :, None, None]
    out = []
    g = torch.Generator().manual_seed(seed)
    for i in range(0, n, 128):
        x = torch.nn.Parameter(torch.tensor(x0[i:i + 128], dtype=torch.float32, device=DEV))
        tk = torch.tensor(t[i:i + 128]).to(DEV)
        opt = torch.optim.Adam([x], lr)
        for _ in range(steps):
            dy, dx = (int(v) for v in torch.randint(-4, 5, (2,), generator=g))
            xj = torch.roll(x, (dy, dx), (2, 3))
            if bool(torch.rand(1, generator=g) < 0.5):
                xj = xj.flip(3)
            tvl = (x[:, :, 1:] - x[:, :, :-1]).abs().mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
            loss = torch.nn.functional.cross_entropy(net(xj), tk) + tv * tvl + l2 * (x ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                x.copy_(torch.maximum(torch.minimum(x, hi), lo))
        out.append(x.detach().cpu().numpy().astype(np.float64))
    return np.concatenate(out), t


# ----------------------------------------------------------------------------------------------- data-free distillation
def distill(PA, PB, init, X, steps, lr, bs=64, labels=None, cal=None, T=2.0, seed=0, aug=True):
    """Train the merged network on data-free inputs X. Loss = within-group KL to each source on every input
    (group-agnostic) + KL to the calibrated concatenated (kA+kB)-way teacher if cal is given + CE on merged labels
    where labels >= 0 (dreams carry their target class). bs=None: full batch."""
    torch = _torch()
    torch.manual_seed(seed)
    kA, kB = PA["head_W"].shape[0], PB["head_W"].shape[0]
    net = tnet(torch, kA + kB)
    load_into(torch, net, init)
    ta, tb = tnet(torch, kA), tnet(torch, kB)
    load_into(torch, ta, PA)
    load_into(torch, tb, PB)
    for t in (ta, tb):
        for q in t.parameters():
            q.requires_grad_(False)
    Xt = torch.tensor(X, dtype=torch.float32).to(DEV)
    lab = torch.tensor(labels if labels is not None else -np.ones(len(X), int)).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    n = len(Xt)
    for _ in range(steps):
        ix = torch.randint(0, n, (bs,), generator=g) if bs else torch.arange(n)
        xb = augment(torch, Xt[ix], g) if (aug and bs) else Xt[ix]
        with torch.no_grad():
            la, lb = ta(xb), tb(xb)
        z = net(xb)
        lta, ltb = torch.log_softmax(la / T, 1), torch.log_softmax(lb / T, 1)
        sa, sb = torch.log_softmax(z[:, :kA] / T, 1), torch.log_softmax(z[:, kA:] / T, 1)
        loss = T * T * ((lta.exp() * (lta - sa)).sum(1).mean() + (ltb.exp() * (ltb - sb)).sum(1).mean())
        if cal is not None:
            sA, oA, sB, oB = cal
            t10 = torch.log_softmax(torch.cat([sA * la + oA, sB * lb + oB], 1), 1)
            loss = loss + (t10.exp() * (t10 - torch.log_softmax(z, 1))).sum(1).mean()
        li = lab[ix]
        m = li >= 0
        if bool(m.any()):
            loss = loss + torch.nn.functional.cross_entropy(z[m], li[m])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return to_np(net)
