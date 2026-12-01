"""Build-side machinery for the web6 cell w6_diagnose_animals (torch; never imported by evaluate()).

Data: private natural photographs of cat and dog breeds (wsp_bench/data_hunt/animals/animals.npz; 64x64 RGB, keys
images/species/breed/split). Each instance draws its own breed subset (NCAT cat + NDOG dog breeds); classes are the
breeds. Per breed the provider's train split is shuffled into TRAIN_PER training photos and the rest (validation;
practice photos are a subset of it); the provider's private-test split of those breeds is the grading set.

Network (all convs with bias, PyTorch layout, no normalisation layers):
  stem  Conv(3->32, k=(3,5), stride 2, pad (1,2)) ReLU MaxPool2         64 -> 32 -> 16
  c2    Conv(32->64, k=(5,3), pad (2,1)) ReLU MaxPool2                  16 -> 8
  dw    depthwise Conv(64, k=3, dilation 2, pad 2, groups 64)           (no activation)
  pw    Conv(64->128, 1x1) ReLU                                         -> x
  res   x <- ReLU(x + rb(ReLU(ra(x))))  ra: Conv(128->128,(5,1),pad(2,0)), rb: Conv(128->128,(1,5),pad(0,2))
  B     Conv(128->16, 3x3, pad 1) ReLU            <- the diagnosed layer (16 filters)
  E     Conv(16->128, 3x3, pad 1) ReLU
  att   Conv(128->1, 1x1); a = softmax over the 64 positions; p = sum_pos a * e  (attention pooling)
  f1    Linear(128->64) ReLU; f2 Linear(64->NC)
Corruption: K filters of B (incoming kernel [128,3,3] + bias) are overwritten by B filters of "sibling" networks
(the host's own trunk frozen, the head B..f2 re-initialised and retrained with other seeds), filtered to look ordinary
(filter norm, bias, nearest-filter cosine, norm x outgoing-E norm inside the host's [q10,q90]) and so that each costs
>= DMG_MIN accuracy on its own (training photos).
Oracle (privileged, hidden photos): singleton refit gains -> top N_CAND filters -> all K-subsets refit (short batched
Adam, 2 starts) -> best set by validation CE -> full Adam repair of the flagged filters.
"""
from __future__ import annotations

import itertools
import math
import os
import time
from pathlib import Path

import numpy as np

NCAT, NDOG = 5, 5
NC = NCAT + NDOG
NB, K = 16, 3
TRAIN_PER = 120
N_PRACTICE_PER = 4
MEAN = np.array([0.486, 0.451, 0.398])
STD = np.array([0.255, 0.250, 0.258])
HOST = dict(epochs=40, lr=2e-3, wd=5e-4, bs=64)
SIB = dict(n=3, epochs=25, lr=2e-3, wd=5e-4, bs=64)
DMG_MIN = 0.06
PLAUS_Q = (0.10, 0.90)
N_CAND = 6
SHORT = dict(steps=160, lr=4e-3, bs=64)
FULL = dict(epochs=12, lr=3e-3, bs=64)
N_SWAP_FULL = 5
ADMIT_REF_PP = -2.0          # oracle repair on validation must be >= healthy - 2 pp
ADMIT_WRONG_PP = -6.0        # every wrong set checked (full real-data repair) must stay <= healthy - 6 pp on validation
THREADS = 2
SHAPES = {
    "stem_w": (32, 3, 3, 5), "stem_b": (32,), "c2_w": (64, 32, 5, 3), "c2_b": (64,),
    "dw_w": (64, 1, 3, 3), "dw_b": (64,), "pw_w": (128, 64, 1, 1), "pw_b": (128,),
    "ra_w": (128, 128, 5, 1), "ra_b": (128,), "rb_w": (128, 128, 1, 5), "rb_b": (128,),
    "B_w": (NB, 128, 3, 3), "B_b": (NB,), "E_w": (128, NB, 3, 3), "E_b": (128,),
    "att_w": (1, 128, 1, 1), "att_b": (1,), "f1_w": (64, 128), "f1_b": (64,), "f2_w": (NC, 64), "f2_b": (NC,)}
TOP_KEYS = ("B_w", "B_b", "E_w", "E_b", "att_w", "att_b", "f1_w", "f1_b", "f2_w", "f2_b")

_RAW = {}


def _torch():
    import torch
    torch.set_num_threads(THREADS)
    return torch


def data_path():
    root = os.environ.get("WEB_ANIMALS_NPZ")
    if root:
        return Path(root)
    return Path(__file__).resolve().parents[2] / "data_hunt" / "animals" / "animals.npz"


def raw():
    if not _RAW:
        z = np.load(data_path())
        _RAW.update({k: z[k] for k in z.files})
    return _RAW


def standardise(img_u8):
    x = (np.asarray(img_u8, np.float32) / 255.0 - MEAN.astype(np.float32)) / STD.astype(np.float32)
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def task_data(inst_seed, derive):
    """Breed subset and the train / val / practice / test photos of one instance."""
    r = raw()
    rng = np.random.default_rng(derive("breeds", inst_seed))
    sp, br, spl = r["species"].astype(int), r["breed"].astype(int), r["split"].astype(int)
    cat_b = sorted(set(br[sp == 0].tolist()))
    dog_b = sorted(set(br[sp == 1].tolist()))
    breeds = [int(b) for b in rng.choice(cat_b, NCAT, replace=False)] + [int(b) for b in rng.choice(dog_b, NDOG, replace=False)]
    tr, va, pr, te, ytr, yva, ypr, yte = [], [], [], [], [], [], [], []
    for c, b in enumerate(breeds):
        idx = np.where((br == b) & (spl == 0))[0]
        rng.shuffle(idx)
        tr += idx[:TRAIN_PER].tolist()
        ytr += [c] * len(idx[:TRAIN_PER])
        v = idx[TRAIN_PER:]
        va += v.tolist()
        yva += [c] * len(v)
        pr += v[:N_PRACTICE_PER].tolist()
        ypr += [c] * len(v[:N_PRACTICE_PER])
        t = np.where((br == b) & (spl == 1))[0]
        te += t.tolist()
        yte += [c] * len(t)
    out = {"breeds": breeds}
    for nm, ix, y in (("train", tr, ytr), ("val", va, yva), ("practice", pr, ypr), ("test", te, yte)):
        out[nm + "_X"] = standardise(r["images"][np.array(ix)])
        out[nm + "_y"] = np.array(y, np.int64)
    return out


# ----------------------------------------------------------------------------------------------- torch network
def make_net(nc=NC):
    torch = _torch()
    nn, F = torch.nn, torch.nn.functional

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.stem = nn.Conv2d(3, 32, (3, 5), stride=2, padding=(1, 2))
            s.c2 = nn.Conv2d(32, 64, (5, 3), padding=(2, 1))
            s.dw = nn.Conv2d(64, 64, 3, padding=2, dilation=2, groups=64)
            s.pw = nn.Conv2d(64, 128, 1)
            s.ra = nn.Conv2d(128, 128, (5, 1), padding=(2, 0))
            s.rb = nn.Conv2d(128, 128, (1, 5), padding=(0, 2))
            s.B = nn.Conv2d(128, NB, 3, padding=1)
            s.E = nn.Conv2d(NB, 128, 3, padding=1)
            s.att = nn.Conv2d(128, 1, 1)
            s.f1 = nn.Linear(128, 64)
            s.f2 = nn.Linear(64, nc)

        def trunk(s, x):
            x = F.max_pool2d(F.relu(s.stem(x)), 2)
            x = F.max_pool2d(F.relu(s.c2(x)), 2)
            x = F.relu(s.pw(s.dw(x)))
            return F.relu(x + s.rb(F.relu(s.ra(x))))

        def head(s, h):
            e = F.relu(s.E(h))
            a = torch.softmax(s.att(e).flatten(1), 1)
            p = (e.flatten(2) * a[:, None]).sum(2)
            return s.f2(F.relu(s.f1(p)))

        def top(s, t):
            return s.head(F.relu(s.B(t)))

        def forward(s, x):
            return s.top(s.trunk(x))

    return Net()


def net_to_params(net):
    out = {}
    for k in SHAPES:
        mod, kind = k.rsplit("_", 1)
        t = getattr(getattr(net, mod), "weight" if kind == "w" else "bias")
        out[k] = t.detach().numpy().astype(np.float64).reshape(SHAPES[k])
    return out


def params_to_net(P):
    torch = _torch()
    net = make_net()
    with torch.no_grad():
        for k in SHAPES:
            mod, kind = k.rsplit("_", 1)
            t = getattr(getattr(net, mod), "weight" if kind == "w" else "bias")
            t.copy_(torch.tensor(np.asarray(P[k]), dtype=torch.float32).reshape(t.shape))
    return net


def _aug(torch, x, g):
    F = torch.nn.functional
    flip = torch.rand(len(x), generator=g) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i, j = (int(v) for v in torch.randint(0, 9, (2,), generator=g))
    return xp[:, :, i:i + 64, j:j + 64]


def train_host(seed, X, y):
    torch = _torch()
    F = torch.nn.functional
    torch.manual_seed(int(seed))
    g = torch.Generator().manual_seed(int(seed) + 1)
    net = make_net()
    Xt, yt = torch.tensor(X), torch.tensor(y)
    opt = torch.optim.AdamW(net.parameters(), HOST["lr"], weight_decay=HOST["wd"])
    nb = math.ceil(len(Xt) / HOST["bs"])
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, HOST["lr"], total_steps=HOST["epochs"] * nb)
    for _ in range(HOST["epochs"]):
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), HOST["bs"]):
            b = perm[i:i + HOST["bs"]]
            loss = F.cross_entropy(net(_aug(torch, Xt[b], g)), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    return net_to_params(net)


def trunk_features(P, X, flip=False):
    """Trunk output (N,128,8,8) in float32 via torch (build side only)."""
    torch = _torch()
    net = params_to_net(P)
    Xt = torch.tensor(X)
    if flip:
        Xt = Xt.flip(3)
    with torch.no_grad():
        return torch.cat([net.trunk(Xt[i:i + 256]) for i in range(0, len(Xt), 256)]).numpy()


def train_sibling(host, T, y, seed):
    """Head B..f2 re-initialised (other seed) and retrained on the host's frozen trunk features."""
    torch = _torch()
    F = torch.nn.functional
    torch.manual_seed(int(seed))
    g = torch.Generator().manual_seed(int(seed) + 1)
    net = params_to_net(host)
    mods = (net.B, net.E, net.att, net.f1, net.f2)
    for m in mods:
        m.reset_parameters()
    ps = [p for m in mods for p in m.parameters()]
    Tt, yt = torch.tensor(T), torch.tensor(y)
    opt = torch.optim.AdamW(ps, SIB["lr"], weight_decay=SIB["wd"])
    nb = math.ceil(len(Tt) / SIB["bs"])
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, SIB["lr"], total_steps=SIB["epochs"] * nb)
    for _ in range(SIB["epochs"]):
        perm = torch.randperm(len(Tt), generator=g)
        for i in range(0, len(Tt), SIB["bs"]):
            b = perm[i:i + SIB["bs"]]
            loss = F.cross_entropy(net.top(Tt[b]), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    return net_to_params(net)


# ----------------------------------------------------------------------------------------------- numpy top (float64)
def np_conv(x, w, b, pad):
    from numpy.lib.stride_tricks import sliding_window_view as swv
    x = np.pad(x, ((0, 0), (0, 0), (pad[0], pad[0]), (pad[1], pad[1])))
    v = swv(x, w.shape[2:], axis=(2, 3))
    return np.einsum("nchwij,ocij->nohw", v, w, optimize=True) + b[None, :, None, None]


def np_bmap(P, T, Bw=None, Bb=None):
    return np.maximum(np_conv(T, P["B_w"] if Bw is None else Bw, P["B_b"] if Bb is None else Bb, (1, 1)), 0.0)


def np_head(P, H):
    e = np.maximum(np_conv(H, P["E_w"], P["E_b"], (1, 1)), 0.0)
    s = (np.einsum("nchw,c->nhw", e, P["att_w"][0, :, 0, 0]) + P["att_b"][0]).reshape(len(e), -1)
    a = np.exp(s - s.max(1, keepdims=True))
    a /= a.sum(1, keepdims=True)
    p = (e.reshape(len(e), e.shape[1], -1) * a[:, None]).sum(2)
    return np.maximum(p @ P["f1_w"].T + P["f1_b"], 0.0) @ P["f2_w"].T + P["f2_b"]


def np_top(P, T, chunk=256):
    T = np.asarray(T, np.float64)
    return np.concatenate([np_head(P, np_bmap(P, T[i:i + chunk])) for i in range(0, len(T), chunk)])


def acc_T(P, T, y):
    return float((np_top(P, T).argmax(1) == y).mean())


def ce_np(L, y):
    L = L - L.max(1, keepdims=True)
    return float((np.log(np.exp(L).sum(1)) - L[np.arange(len(y)), y]).mean())


# ----------------------------------------------------------------------------------------------- torch top (batched)
class TorchTop:
    """Head from B onward for a fixed network P on cached trunk features; batched over candidate sets."""

    def __init__(self, P):
        torch = _torch()
        self.torch = torch
        f = lambda k: torch.tensor(np.asarray(P[k]), dtype=torch.float32)
        self.Bw, self.Bb, self.Ew, self.Eb = f("B_w"), f("B_b"), f("E_w"), f("E_b")
        self.aw, self.ab, self.f1w, self.f1b, self.f2w, self.f2b = (f(k) for k in ("att_w", "att_b", "f1_w", "f1_b", "f2_w", "f2_b"))

    def bmap(self, T):
        F = self.torch.nn.functional
        return F.relu(F.conv2d(T, self.Bw, self.Bb, padding=1))

    def head(self, H):
        torch, F = self.torch, self.torch.nn.functional
        e = F.relu(F.conv2d(H, self.Ew, self.Eb, padding=1))
        a = torch.softmax(F.conv2d(e, self.aw, self.ab).flatten(1), 1)
        p = (e.flatten(2) * a[:, None]).sum(2)
        return F.linear(F.relu(F.linear(p, self.f1w, self.f1b)), self.f2w, self.f2b)

    def sets_logits(self, T, H, St, Wp, bp):
        """T (b,128,8,8), H (b,16,8,8) base B-map, St (n,k) long, Wp (n,k,128,3,3), bp (n,k) -> logits (n,b,NC)."""
        torch, F = self.torch, self.torch.nn.functional
        n, k = St.shape
        b = len(T)
        Z = F.relu(F.conv2d(T, Wp.reshape(n * k, 128, 3, 3), bp.reshape(-1), padding=1)).reshape(b, n, k, 8, 8)
        oh = F.one_hot(St, NB).float()                                     # n,k,16
        keep = 1.0 - oh.sum(1)                                             # n,16
        Hn = H[None] * keep[:, None, :, None, None] + torch.einsum("nkc,bnkhw->nbchw", oh, Z)
        return self.head(Hn.reshape(n * b, NB, 8, 8)).reshape(n, b, -1)


def batched_short_repair(P, sets, T, y, Tv, yv, init="rand", seed=0, steps=None, lr=None, bs=None):
    """Independent short Adam fits (one per set; flagged filters free, everything else frozen) run in one batch.
    T may hold flipped copies (augmentation). Returns val CE (n,), val acc (n,), Wp (n,k,128,3,3), bp (n,k)."""
    tt = TorchTop(P)
    torch = tt.torch
    F = torch.nn.functional
    steps = SHORT["steps"] if steps is None else steps
    lr = SHORT["lr"] if lr is None else lr
    bs = SHORT["bs"] if bs is None else bs
    g = torch.Generator().manual_seed(int(seed))
    St = torch.tensor(np.asarray(sets, np.int64))
    n, k = St.shape
    Tt, yt = torch.tensor(T), torch.tensor(y)
    Tvt, yvt = torch.tensor(Tv), torch.tensor(yv)
    with torch.no_grad():
        H = torch.cat([tt.bmap(Tt[i:i + 512]) for i in range(0, len(Tt), 512)])
        Hv = tt.bmap(Tvt)
    if init == "rand":
        Wp = torch.nn.Parameter(torch.randn(n, k, 128, 3, 3, generator=g) * (1.0 / math.sqrt(128 * 9)))
        bp = torch.nn.Parameter(torch.zeros(n, k))
    else:
        Wp = torch.nn.Parameter(tt.Bw[St].clone())
        bp = torch.nn.Parameter(tt.Bb[St].clone())
    opt = torch.optim.Adam([Wp, bp], lr)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.5 * (1 + math.cos(math.pi * min(t, steps) / steps)))
    for _ in range(steps):
        i = torch.randint(0, len(Tt), (bs,), generator=g)
        L = tt.sets_logits(Tt[i], H[i], St, Wp, bp)
        loss = F.cross_entropy(L.reshape(-1, L.shape[-1]), yt[i].repeat(n), reduction="sum") / bs
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    with torch.no_grad():
        ces, accs = 0.0, 0.0
        for s in range(0, len(Tvt), 128):
            L = tt.sets_logits(Tvt[s:s + 128], Hv[s:s + 128], St, Wp, bp)
            yy = yvt[s:s + 128]
            lp = torch.log_softmax(L, -1)
            ces = ces + (-lp.gather(2, yy[None, :, None].expand(n, -1, 1)).squeeze(2).sum(1))
            accs = accs + (L.argmax(-1) == yy[None]).float().sum(1)
        ce = (ces / len(Tvt)).numpy().astype(np.float64)
        ac = (accs / len(Tvt)).numpy().astype(np.float64)
    return ce, ac, Wp.detach().numpy().astype(np.float64), bp.detach().numpy().astype(np.float64)


def singleton_gains(P, T, y, Tv, yv, seed=1):
    base = ce_np(np_top(P, Tv), yv)
    ce, _, _, _ = batched_short_repair(P, [[j] for j in range(NB)], T, y, Tv, yv, init="cur", seed=seed)
    return base - ce


def set_search(P, T, y, Tv, yv, n_cand=N_CAND, seed=0):
    gains = singleton_gains(P, T, y, Tv, yv, seed=seed + 1)
    cand = sorted(np.argsort(-gains)[:n_cand].tolist())
    sets = [list(s) for s in itertools.combinations(cand, K)]
    best = None
    for i, init in enumerate(("rand", "cur")):
        ce, ac, W, b = batched_short_repair(P, sets, T, y, Tv, yv, init=init, seed=seed + 7 * i)
        if best is None:
            best = [ce, ac, W, b]
        else:
            m = ce < best[0]
            best[0] = np.where(m, ce, best[0])
            best[1] = np.where(m, ac, best[1])
            best[2][m], best[3][m] = W[m], b[m]
    order = np.argsort(best[0])
    ranked = [{"set": sets[o], "val_ce": float(best[0][o]), "val_acc": float(best[1][o])} for o in order]
    top = order[0]
    return {"gains": gains.tolist(), "candidates": cand, "ranked": ranked, "best_set": sets[top],
            "best_rows": (best[2][top], best[3][top])}


def with_filters(P, S, W, b):
    Q = {k: v.copy() for k, v in P.items()}
    Q["B_w"][list(S)] = W
    Q["B_b"][list(S)] = b
    return Q


def full_repair(P, S, T, y, Tv, yv, seed=0, epochs=None, inits=("rand", "cur")):
    """Adam (cosine lr) on the flagged filters only over all of T; best start by validation accuracy (then CE)."""
    tt = TorchTop(P)
    torch = tt.torch
    F = torch.nn.functional
    epochs = FULL["epochs"] if epochs is None else epochs
    St = torch.tensor([list(S)], dtype=torch.long)
    Tt, yt = torch.tensor(T), torch.tensor(y)
    with torch.no_grad():
        H = torch.cat([tt.bmap(Tt[i:i + 512]) for i in range(0, len(Tt), 512)])
    best = None
    for k_init, init in enumerate(inits):
        g = torch.Generator().manual_seed(int(seed) + 101 * k_init)
        if init == "rand":
            Wp = torch.nn.Parameter(torch.randn(1, len(S), 128, 3, 3, generator=g) * (1.0 / math.sqrt(128 * 9)))
            bp = torch.nn.Parameter(torch.zeros(1, len(S)))
        else:
            Wp = torch.nn.Parameter(tt.Bw[St].clone())
            bp = torch.nn.Parameter(tt.Bb[St].clone())
        opt = torch.optim.Adam([Wp, bp], FULL["lr"])
        nb = math.ceil(len(Tt) / FULL["bs"])
        total = epochs * nb
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.5 * (1 + math.cos(math.pi * min(t, total) / total)))
        for _ in range(epochs):
            perm = torch.randperm(len(Tt), generator=g)
            for i in range(0, len(Tt), FULL["bs"]):
                b = perm[i:i + FULL["bs"]]
                L = tt.sets_logits(Tt[b], H[b], St, Wp, bp)[0]
                loss = F.cross_entropy(L, yt[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sch.step()
        Q = with_filters(P, S, Wp.detach().numpy()[0].astype(np.float64), bp.detach().numpy()[0].astype(np.float64))
        Lv = np_top(Q, Tv)
        key = (float((Lv.argmax(1) == yv).mean()), -ce_np(Lv, yv))
        if best is None or key > best[0]:
            best = (key, Q, init)
    return best[1], {"val_acc": best[0][0], "val_ce": -best[0][1], "init": best[2]}


# ----------------------------------------------------------------------------------------------- data-free statistics
def zabs(v):
    v = np.asarray(v, np.float64)
    return np.abs((v - v.mean()) / (v.std() + 1e-12))


def topk(score_high_is_suspicious):
    s = np.asarray(score_high_is_suspicious, np.float64)
    return sorted(np.argsort(-s + np.arange(len(s)) * 1e-12)[:K].tolist())


def filter_stats(P):
    W = P["B_w"].reshape(NB, -1)
    rn = np.linalg.norm(W, axis=1)
    Wn = W / rn[:, None]
    G = Wn @ Wn.T
    np.fill_diagonal(G, -1.0)
    en = np.sqrt((P["E_w"] ** 2).sum((0, 2, 3)))
    prof = np.sqrt((P["B_w"] ** 2).sum((2, 3)))                          # 16 x 128 input-channel profile
    pz = prof / prof.sum(1, keepdims=True)
    mean_other = np.array([np.delete(pz, j, 0).mean(0) for j in range(NB)])
    prof_corr = np.array([np.corrcoef(pz[j], mean_other[j])[0, 1] for j in range(NB)])
    c = W - W.mean(1, keepdims=True)
    kurt = (c ** 4).mean(1) / (c ** 2).mean(1) ** 2
    sp = P["B_w"].sum(1)                                                  # 16 x 3 x 3 spatial mass
    centre = sp[:, 1, 1] / (np.abs(sp).sum((1, 2)) + 1e-12)
    # composite map trunk-channel -> E-channel through filter j (summed over taps), aligned with the others?
    M = np.einsum("ojab,jcab->joc", P["E_w"], P["B_w"]).reshape(NB, -1)
    Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    msum = Mn.sum(0)
    comp = np.array([Mn[j] @ (msum - Mn[j]) for j in range(NB)])
    return {"norm": rn, "bias": P["B_b"].copy(), "nn_cos": G.max(1), "e_norm": en, "scale": rn * en,
            "prof_corr": prof_corr, "kurtosis": kurt, "centre": centre, "composite_align": comp}


# ----------------------------------------------------------------------------------------------- corruption
def corrupt(host, sibs, rng, T, y):
    """Sequential selection over a random order of B filters. Returns corrupted copy, sorted S, provenance."""
    st = filter_stats(host)
    q = lambda v, a: float(np.quantile(v, a))
    pool_W = np.concatenate([s["B_w"] for s in sibs])
    pool_b = np.concatenate([s["B_b"] for s in sibs])
    prn = np.linalg.norm(pool_W.reshape(len(pool_W), -1), axis=1)
    pn = pool_W.reshape(len(pool_W), -1) / prn[:, None]
    Tt = np.asarray(T, np.float64)
    Zp = np.maximum(np_conv(Tt, pool_W, pool_b, (1, 1)), 0.0)            # N, pool, 8, 8
    C = {k: v.copy() for k, v in host.items()}
    S, prov = [], []
    for c in rng.permutation(NB):
        if len(S) == K:
            break
        Hc = np_bmap(C, Tt)
        a_cur = float((np_head(C, Hc).argmax(1) == y).mean())
        Wo = np.delete(C["B_w"].reshape(NB, -1), c, 0)
        Wo = Wo / np.linalg.norm(Wo, axis=1, keepdims=True)
        nnp = (pn @ Wo.T).max(1)
        scale = prn * st["e_norm"][c]
        plaus = ((prn >= q(st["norm"], PLAUS_Q[0])) & (prn <= q(st["norm"], PLAUS_Q[1]))
                 & (pool_b >= q(st["bias"], PLAUS_Q[0])) & (pool_b <= q(st["bias"], PLAUS_Q[1]))
                 & (nnp <= q(st["nn_cos"], PLAUS_Q[1]))
                 & (scale >= q(st["scale"], PLAUS_Q[0])) & (scale <= q(st["scale"], PLAUS_Q[1])))
        good = []
        for u in np.where(plaus)[0]:
            Hh = Hc.copy()
            Hh[:, c] = Zp[:, u]
            dmg = a_cur - float((np_head(C, Hh).argmax(1) == y).mean())
            if dmg >= DMG_MIN:
                good.append((int(u), dmg))
        if not good:
            continue
        u, dmg = good[int(rng.integers(len(good)))]
        C["B_w"][c], C["B_b"][c] = pool_W[u], pool_b[u]
        S.append(int(c))
        prov.append({"filter": int(c), "sibling": int(u // NB), "sibling_filter": int(u % NB),
                     "standalone_damage": round(dmg, 4), "n_candidates": len(good), "n_plausible": int(plaus.sum())})
    return C, sorted(S), prov


def zero_filters(C, S):
    Q = {k: v.copy() for k, v in C.items()}
    Q["B_w"][list(S)] = 0.0
    Q["B_b"][list(S)] = 0.0
    return Q


def as_solution(P, S):
    m = np.zeros(NB)
    m[list(S)] = 1.0
    return {"corrupt_mask": m, "B_w": P["B_w"].copy(), "B_b": P["B_b"].copy()}


# ----------------------------------------------------------------------------------------------- synthetic inputs
def pink(rng, n, alpha=1.0):
    fy = np.fft.fftfreq(64)[:, None]
    fx = np.fft.rfftfreq(64)[None, :]
    f = np.sqrt(fx ** 2 + fy ** 2)
    f[0, 0] = 1.0
    spec = (rng.standard_normal((n, 3, 64, 33)) + 1j * rng.standard_normal((n, 3, 64, 33))) / f ** alpha
    x = np.fft.irfft2(spec, s=(64, 64))
    x = x / x.std((1, 2, 3), keepdims=True)
    mix = rng.normal(0, 0.3, (n, 3, 1, 1))                                  # shared luminance + colour cast
    return (0.8 * x + 0.6 * x.mean(1, keepdims=True) + mix).astype(np.float32)


def blobs(rng, n):
    yy, xx = np.mgrid[0:64, 0:64]
    out = pink(rng, n, 1.5) * 0.4
    for i in range(n):
        for _ in range(int(rng.integers(1, 4))):
            cx, cy, a, b = rng.uniform(16, 48), rng.uniform(16, 48), rng.uniform(6, 22), rng.uniform(6, 22)
            m = (((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2) <= 1
            out[i][:, m] += rng.normal(0, 1.0, (3, 1)).astype(np.float32)
    return out


def proxies(rng, n=512):
    return {"iso": rng.standard_normal((n, 3, 64, 64)).astype(np.float32), "pink": pink(rng, n), "blob": blobs(rng, n)}


def dreams(P, rng, per=40, steps=150, lam_tv=0.05, lam_l2=0.01):
    """Class-conditional synthetic photos: pink-noise starts pushed by Adam towards log p(c|x) of the network P with
    total-variation and L2 priors and a clamp to the valid pixel range (model inversion)."""
    torch = _torch()
    F = torch.nn.functional
    torch.manual_seed(int(rng.integers(1 << 30)))
    net = params_to_net(P)
    for p in net.parameters():
        p.requires_grad_(False)
    y = torch.arange(NC).repeat_interleave(per)
    x0 = torch.tensor(pink(rng, NC * per) * 0.5)
    x = torch.nn.Parameter(x0.clone())
    opt = torch.optim.Adam([x], 0.05)
    lo = torch.tensor((-MEAN / STD).astype(np.float32))[None, :, None, None]
    hi = torch.tensor(((1 - MEAN) / STD).astype(np.float32))[None, :, None, None]
    for _ in range(steps):
        L = net(x)
        tv = (x[:, :, 1:] - x[:, :, :-1]).abs().mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
        loss = F.cross_entropy(L, y) + lam_tv * tv + lam_l2 * (x ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            x.copy_(torch.maximum(torch.minimum(x, hi), lo))
    return x.detach().numpy(), y.numpy()


def ablation_scores(P, T, y=None):
    """Per-filter score of zero-ablation on trunk features T: CE increase w.r.t. labels y (default: own predictions)
    and entropy decrease."""
    H = np_bmap(P, np.asarray(T, np.float64))
    L0 = np_head(P, H)
    yy = L0.argmax(1) if y is None else y
    c0 = ce_np(L0, yy)

    def ent(L):
        L = L - L.max(1, keepdims=True)
        p = np.exp(L) / np.exp(L).sum(1, keepdims=True)
        return float(-(p * np.log(p + 1e-30)).sum(1).mean())

    e0 = ent(L0)
    ce, en = [], []
    for j in range(NB):
        Hh = H.copy()
        Hh[:, j] = 0.0
        L = np_head(P, Hh)
        ce.append(ce_np(L, yy) - c0)
        en.append(e0 - ent(L))
    return np.array(ce), np.array(en)


def datafree_localisations(C, practice_logits, seed):
    """Agent-computable localisations (weights, synthetic inputs, dreams, the forward-budget practice logits)."""
    rng = np.random.default_rng(seed)
    st = filter_stats(C)
    out = {"norm_outlier": topk(zabs(st["norm"])), "bias_outlier": topk(zabs(st["bias"])),
           "nearest_filter_cos_high": topk(st["nn_cos"]), "kurtosis_outlier": topk(zabs(st["kurtosis"])),
           "centre_mass_outlier": topk(zabs(st["centre"])), "scale_outlier": topk(zabs(np.log(st["scale"]))),
           "input_profile_corr_low": topk(-st["prof_corr"]), "composite_align_low": topk(-st["composite_align"]),
           "outgoing_norm_outlier": topk(zabs(st["e_norm"]))}
    for name, X in proxies(rng).items():
        T = trunk_features(C, X)
        ce, en = ablation_scores(C, T)
        out[f"ablation_{name}_ce_own"] = topk(ce)
        out[f"ablation_{name}_ce_own_low"] = topk(-ce)
        out[f"ablation_{name}_entropy"] = topk(en)
    xd, yd = dreams(C, rng)
    Td = trunk_features(C, xd)
    ce, en = ablation_scores(C, Td, yd)
    out["ablation_dreams_ce"] = topk(ce)
    out["ablation_dreams_ce_low"] = topk(-ce)
    out["ablation_dreams_entropy"] = topk(en)
    if practice_logits is not None:
        Lp = np.asarray(practice_logits, np.float64)
        skew = np.bincount(Lp.argmax(1), minlength=NC) / len(Lp) - 1.0 / NC
        H = np_bmap(C, Td)
        L0 = np_head(C, H)
        p0 = np.bincount(L0.argmax(1), minlength=NC) / len(L0)
        sc = []
        for j in range(NB):
            Hh = H.copy()
            Hh[:, j] = 0.0
            pj = np.bincount(np_head(C, Hh).argmax(1), minlength=NC) / len(L0)
            sc.append(-float(skew @ (pj - p0)))          # ablation that removes the over-predicted classes
        out["practice_prediction_skew"] = topk(sc)
    return out, (xd, yd, Td)


def synthetic_set_search(C, Td, yd, seed):
    """The oracle's algorithm run on dream photos (split into fit/validation halves)."""
    idx = np.random.default_rng(seed).permutation(len(Td))
    a, b = idx[: len(idx) // 2], idx[len(idx) // 2:]
    r = set_search(C, Td[a], yd[a], Td[b], yd[b], seed=seed)
    S = r["best_set"]
    return S, with_filters(C, S, *r["best_rows"]), (a, b)


# ----------------------------------------------------------------------------------------------- one instance
def build_instance(inst_seed, derive, log=print, max_hosts=4, draws_per_host=3):
    dd = task_data(inst_seed, derive)
    tries = []
    t0 = time.time()
    for hrep in range(max_hosts):
        hs = derive("host", inst_seed, hrep)
        host = train_host(hs, dd["train_X"], dd["train_y"])
        Ttr = trunk_features(host, dd["train_X"])
        Ttrf = trunk_features(host, dd["train_X"], flip=True)
        Tva = trunk_features(host, dd["val_X"])
        T2, y2 = np.concatenate([Ttr, Ttrf]), np.concatenate([dd["train_y"], dd["train_y"]])
        ytr, yva = dd["train_y"], dd["val_y"]
        h_val = acc_T(host, Tva, yva)
        log(f"  host {hrep} seed {hs}: train acc {acc_T(host, Ttr, ytr):.3f} val {h_val:.3f} ({time.time() - t0:.0f}s)")
        sib_seeds = [derive("sibling", hs, i) for i in range(SIB["n"])]
        sibs = [train_sibling(host, T2, y2, s) for s in sib_seeds]
        log(f"  siblings val acc {[round(acc_T(s, Tva, yva), 3) for s in sibs]} ({time.time() - t0:.0f}s)")
        for drep in range(draws_per_host):
            rng = np.random.default_rng(derive("corrupt", hs, drep))
            C, S, prov = corrupt(host, sibs, rng, Ttr, ytr)
            rec = {"host_seed": hs, "draw": drep, "S": S, "provenance": prov}
            if len(S) < K:
                rec["reject"] = "not enough damaging plausible replacements"
                tries.append(rec)
                log(f"  reject {json_short(rec)}")
                if len(S) <= 1:
                    break
                continue
            ss = set_search(C, T2, y2, Tva, yva, seed=derive("search", hs, drep) % 1000)
            rec["oracle_set"], rec["ranked_top5"], rec["candidates"] = ss["best_set"], ss["ranked"][:5], ss["candidates"]
            rec["corrupted_val_pp"] = round(100 * (acc_T(C, Tva, yva) - h_val), 2)
            if ss["best_set"] != S:
                rec["reject"] = "oracle set search not exact"
                tries.append(rec)
                log(f"  reject {json_short(rec)}")
                continue
            R, rinfo = full_repair(C, S, T2, y2, Tva, yva, seed=derive("repair", hs, drep) % 100000)
            rec["oracle_val_pp"] = round(100 * (rinfo["val_acc"] - h_val), 2)
            if rec["oracle_val_pp"] < ADMIT_REF_PP:
                rec["reject"] = "oracle repair below admission level"
                tries.append(rec)
                log(f"  reject {json_short(rec)}")
                continue
            swaps = [sorted([x for x in S if x != c] + [u]) for c in S for u in range(NB) if u not in S]
            sh = None
            for i_init, init in enumerate(("rand", "cur")):
                _, ac, _, _ = batched_short_repair(C, swaps, T2, y2, Tva, yva, init=init, seed=11 + i_init)
                sh = ac if sh is None else np.maximum(sh, ac)
            sh_pp = 100 * (sh - h_val)
            rec["swap_short_max_val_pp"] = round(float(sh_pp.max()), 2)
            if sh_pp.max() > ADMIT_WRONG_PP + 1.5:
                rec["reject"] = "a single swap is repairable (short fit)"
                tries.append(rec)
                log(f"  reject {json_short(rec)}")
                continue
            wsets = [swaps[i] for i in np.argsort(-sh_pp)[:N_SWAP_FULL]]
            wsets += [w["set"] for w in ss["ranked"][1:3] if w["set"] not in wsets]
            wrong = []
            for ws in wsets:
                Rw, winfo = full_repair(C, ws, T2, y2, Tva, yva, seed=derive("wrongrepair", hs, drep, str(ws)) % 100000)
                wrong.append({"set": ws, "val_pp": round(100 * (winfo["val_acc"] - h_val), 2), "params": Rw})
            wrong.sort(key=lambda w: -w["val_pp"])
            rec["n_wrong_sets_checked"] = len(wrong)
            rec["wrong_val_pp"] = [(w["set"], w["val_pp"]) for w in wrong[:4]]
            if wrong[0]["val_pp"] > ADMIT_WRONG_PP:
                rec["reject"] = "admission margins"
                tries.append(rec)
                log(f"  reject {json_short(rec)}")
                continue
            tries.append(rec)
            log(f"  accept {json_short(rec)} ({time.time() - t0:.0f}s)")
            return {"host": host, "corrupted": C, "S": S, "reference": R, "reference_info": rinfo, "search": ss,
                    "wrong_repairs": wrong[:3], "tries": tries, "host_seed": hs, "sibling_seeds": sib_seeds,
                    "breeds": dd["breeds"], "healthy_val_acc": h_val, "corrupted_val_acc": acc_T(C, Tva, yva),
                    "data": dd, "T2": T2, "y2": y2, "Tva": Tva, "seconds": round(time.time() - t0, 1)}
    raise RuntimeError(f"no admissible corruption after {len(tries)} draws: {[t.get('reject') for t in tries]}")


def json_short(rec):
    return {k: v for k, v in rec.items() if k not in ("ranked_top5", "provenance")}
