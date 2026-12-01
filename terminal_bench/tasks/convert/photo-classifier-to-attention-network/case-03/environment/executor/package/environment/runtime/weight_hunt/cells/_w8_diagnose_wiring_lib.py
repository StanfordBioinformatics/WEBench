"""Helpers for w8_diagnose_wiring: data, the photo CNN, training (torch, MPS allowed), NumPy top network, data-free
and privileged permutation-recovery routes.

Network (public description in the cell):
  x [3,64,64] standardised (pixel/255 - 0.5)/0.25
  c1 3->32 3x3 p1, BN folded, ReLU, maxpool2   [32,32,32]
  c2 32->64 3x3 p1, BN folded, ReLU, maxpool2  [64,16,16]
  c3 64->96 3x3 p1, BN folded, ReLU, maxpool2  [96,8,8]   = a  (the wiring fault sits between c3 and c4)
  c4 96->128 3x3 p1, eval BatchNorm (g4,be4,m4,v4), ReLU [128,8,8]
  c5 128->192 3x3 p1, eval BatchNorm (g5,be5,m5,v5), ReLU, global mean pool [192]
  fc 192->K
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("WEB_HUNT_DATA", str(ROOT / "data_hunt"))) / "animals" / "animals.npz"
PIX_MEAN, PIX_STD = 0.5, 0.25
EPS = 1e-5
C3, C4, C5 = 96, 128, 192
CATS = list(range(12))
DOGS = list(range(12, 37))
THREADS = 1


def shapes(K):
    return {"c1_w": (32, 3, 3, 3), "c1_b": (32,), "c2_w": (64, 32, 3, 3), "c2_b": (64,),
            "c3_w": (C3, 64, 3, 3), "c3_b": (C3,),
            "c4_w": (C4, C3, 3, 3), "c4_b": (C4,), "bn4_g": (C4,), "bn4_b": (C4,), "bn4_m": (C4,), "bn4_v": (C4,),
            "c5_w": (C5, C4, 3, 3), "c5_b": (C5,), "bn5_g": (C5,), "bn5_b": (C5,), "bn5_m": (C5,), "bn5_v": (C5,),
            "fc_w": (K, C5), "fc_b": (K,)}


_CACHE = {}


def load_data():
    if "d" not in _CACHE:
        z = np.load(DATA)
        _CACHE["d"] = {k: z[k] for k in z.files}
    return _CACHE["d"]


def to_input(u8):
    x = np.asarray(u8, np.float32).transpose(0, 3, 1, 2) / np.float32(255.0)
    return ((x - np.float32(PIX_MEAN)) / np.float32(PIX_STD)).astype(np.float32)


def split_instance(breeds, seed, n_practice=40, val_frac=0.2):
    """Per-instance data: train / val (from split 0), practice (from split 0, disjoint), test (split 1)."""
    d = load_data()
    rng = np.random.default_rng(seed)
    tr, va, pr, te = [], [], [], []
    for c, b in enumerate(breeds):
        i0 = rng.permutation(np.where((d["breed"] == b) & (d["split"] == 0))[0])
        nv = int(round(val_frac * len(i0)))
        va += [(i, c) for i in i0[:nv]]
        tr += [(i, c) for i in i0[nv:]]
        te += [(i, c) for i in np.where((d["breed"] == b) & (d["split"] == 1))[0]]
    va = [va[i] for i in rng.permutation(len(va))]
    pr, va = va[:n_practice], va[n_practice:]
    out = {}
    for nm, lst in (("train", tr), ("val", va), ("practice", pr), ("test", te)):
        idx = np.array([i for i, _ in lst])
        out[nm + "_X"] = to_input(d["images"][idx])
        out[nm + "_y"] = np.array([c for _, c in lst], np.int64)
    return out


# ------------------------------------------------------------------ NumPy forward
def conv3(x, w, b):
    """3x3, pad 1, stride 1. x [N,C,H,W] float64/32."""
    N, C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    cols = np.empty((N, C, 3, 3, H, W), x.dtype)
    for i in range(3):
        for j in range(3):
            cols[:, :, i, j] = xp[:, :, i:i + H, j:j + W]
    y = np.einsum("ncijhw,ocij->nohw", cols, w.astype(x.dtype), optimize=True)
    return y + b.astype(x.dtype)[None, :, None, None]


def pool2(x):
    n, c, h, w = x.shape
    return x.reshape(n, c, h // 2, 2, w // 2, 2).max((3, 5))


def bn(x, P, k):
    s = P[f"bn{k}_g"] / np.sqrt(P[f"bn{k}_v"] + EPS)
    return (x - P[f"bn{k}_m"][None, :, None, None]) * s[None, :, None, None] + P[f"bn{k}_b"][None, :, None, None]


def bottom(P, X, chunk=128):
    out = []
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk].astype(np.float32)
        for k in (1, 2, 3):
            x = pool2(np.maximum(conv3(x, P[f"c{k}_w"], P[f"c{k}_b"]), 0))
        out.append(x)
    return np.concatenate(out)


def top(P, A, perm=None, chunk=256, dtype=np.float64):
    """Logits from c3 features A [N,96,8,8]. perm: c4 input slot j reads given column perm[j] (None = as given)."""
    w4 = P["c4_w"] if perm is None else P["c4_w"][:, perm]
    out = []
    for i in range(0, len(A), chunk):
        a = A[i:i + chunk].astype(dtype)
        h = np.maximum(bn(conv3(a, w4, P["c4_b"]), P, 4), 0)
        h = np.maximum(bn(conv3(h, P["c5_w"], P["c5_b"]), P, 5), 0).mean((2, 3))
        out.append(h @ P["fc_w"].T.astype(dtype) + P["fc_b"].astype(dtype))
    return np.concatenate(out)


# ------------------------------------------------------------------ torch training
def torch_mod():
    import torch
    torch.set_num_threads(THREADS)
    return torch


def device():
    t = torch_mod()
    return "mps" if t.backends.mps.is_available() else "cpu"


def build_net(K):
    torch = torch_mod()
    nn, F = torch.nn, torch.nn.functional

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.c = nn.ModuleList([nn.Conv2d(3, 32, 3, 1, 1), nn.Conv2d(32, 64, 3, 1, 1), nn.Conv2d(64, C3, 3, 1, 1),
                                 nn.Conv2d(C3, C4, 3, 1, 1), nn.Conv2d(C4, C5, 3, 1, 1)])
            s.b = nn.ModuleList([nn.BatchNorm2d(n) for n in (32, 64, C3, C4, C5)])
            s.fc = nn.Linear(C5, K)
            s.drop = nn.Dropout(0.3)

        def forward(s, x):
            for k in range(3):
                x = F.max_pool2d(F.relu(s.b[k](s.c[k](x))), 2)
            x = F.relu(s.b[3](s.c[3](x)))
            x = F.relu(s.b[4](s.c[4](x))).mean((2, 3))
            return s.fc(s.drop(x))

    return Net()


def augment(torch, x, rng):
    F = torch.nn.functional
    flip = torch.rand(len(x), device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    p = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i, j = rng.integers(0, 9, 2)
    return p[:, :, i:i + 64, j:j + 64]


def train(X, y, K, seed, epochs=60, bs=64, lr=3e-3, wd=5e-4):
    torch = torch_mod()
    F = torch.nn.functional
    dev = device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build_net(K).to(dev)
    Xt, yt = torch.tensor(X).to(dev), torch.tensor(y).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd)
    n = len(Xt)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * ((n + bs - 1) // bs))
    net.train()
    for _ in range(epochs):
        perm = torch.tensor(rng.permutation(n)).to(dev)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            loss = F.cross_entropy(net(augment(torch, Xt[b], rng)), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    return export(net.cpu().eval())


def export(net):
    P = {}
    d = lambda t: t.detach().double().numpy()
    for k in range(3):
        c, b = net.c[k], net.b[k]
        sc = d(b.weight) / np.sqrt(d(b.running_var) + b.eps)
        P[f"c{k + 1}_w"] = (d(c.weight) * sc[:, None, None, None]).astype(np.float32)
        P[f"c{k + 1}_b"] = ((d(c.bias) - d(b.running_mean)) * sc + d(b.bias)).astype(np.float32)
    for k, nm in ((3, "4"), (4, "5")):
        c, b = net.c[k], net.b[k]
        P[f"c{nm}_w"], P[f"c{nm}_b"] = d(c.weight).astype(np.float32), d(c.bias).astype(np.float32)
        P[f"bn{nm}_g"], P[f"bn{nm}_b"] = d(b.weight).astype(np.float32), d(b.bias).astype(np.float32)
        P[f"bn{nm}_m"], P[f"bn{nm}_v"] = d(b.running_mean).astype(np.float32), d(b.running_var).astype(np.float32)
    P["fc_w"], P["fc_b"] = d(net.fc.weight).astype(np.float32), d(net.fc.bias).astype(np.float32)
    return P


# ------------------------------------------------------------------ synthetic image generators (data-free routes)
def pink(n, rng, alpha=2.0):
    f = np.fft.fftfreq(64)[:, None] ** 2 + np.fft.fftfreq(64)[None] ** 2
    amp = 1 / np.maximum(f, 1 / 64 ** 2) ** (alpha / 4)
    X = np.empty((n, 3, 64, 64), np.float32)
    for i in range(n):
        g = np.real(np.fft.ifft2(amp * np.exp(2j * np.pi * rng.random((3, 64, 64))) * rng.normal(size=(3, 64, 64))))
        M = np.eye(3) * 0.4 + 0.6 * rng.uniform(0.6, 1, (3, 3))
        g = np.einsum("ij,jhw->ihw", M, g)
        g = (g - g.mean()) / (g.std() + 1e-9)
        X[i] = g * rng.uniform(0.5, 1.2) + rng.normal(0, 0.3, (3, 1, 1))
    return X


def dead_leaves(n, rng):
    X = np.empty((n, 3, 64, 64), np.float32)
    yy, xx = np.mgrid[0:64, 0:64]
    for i in range(n):
        img = np.tile(rng.uniform(-1.5, 1.5, (3, 1, 1)), (1, 64, 64))
        for _ in range(60):
            r = 64 * rng.uniform(0.03, 0.4) ** 1.5 + 1
            cy, cx = rng.uniform(0, 64, 2)
            m = (yy - cy) ** 2 + (xx - cx) ** 2 < r * r
            img[:, m] = rng.uniform(-1.8, 1.8, (3, 1))
        X[i] = img + rng.normal(0, 0.1, img.shape)
    return X


# ------------------------------------------------------------------ BN-statistics matching (torch)
def _t(torch, a, dev):
    return torch.tensor(np.asarray(a, np.float32), device=dev)


def stats_loss(torch, P, A, W, dev):
    F = torch.nn.functional
    z = F.conv2d(A, W, _t(torch, P["c4_b"], dev), padding=1)
    m4, v4, g4, b4 = (_t(torch, P[k], dev) for k in ("bn4_m", "bn4_v", "bn4_g", "bn4_b"))
    mu, var = z.mean((0, 2, 3)), z.var((0, 2, 3))
    loss = ((mu - m4) ** 2 / v4).mean() + (torch.log(var / v4) ** 2).mean()
    h = F.relu((z - m4[None, :, None, None]) / torch.sqrt(v4 + EPS)[None, :, None, None] * g4[None, :, None, None]
               + b4[None, :, None, None])
    z5 = F.conv2d(h, _t(torch, P["c5_w"], dev), _t(torch, P["c5_b"], dev), padding=1)
    m5, v5 = _t(torch, P["bn5_m"], dev), _t(torch, P["bn5_v"], dev)
    mu5, var5 = z5.mean((0, 2, 3)), z5.var((0, 2, 3))
    return loss + ((mu5 - m5) ** 2 / v5).mean() + (torch.log(var5 / v5) ** 2).mean()


def bn_match(P, A, steps=300, seed=0, restarts=1):
    """Soft-permutation (Sinkhorn) fit of the BN4/BN5 running statistics with c3 features A; Hungarian rounding.
    P['c4_w'] is the GIVEN (scrambled) kernel. Returns perm (slot j reads given column perm[j]) and its hard loss."""
    from scipy.optimize import linear_sum_assignment
    torch = torch_mod()
    dev = device()
    At = _t(torch, A, dev)
    Wg = _t(torch, P["c4_w"], dev)
    best = None
    for r in range(restarts):
        torch.manual_seed(seed + r)
        logit = torch.nn.Parameter(0.01 * torch.randn(C3, C3, device=dev))
        opt = torch.optim.Adam([logit], 0.05)
        for t in range(steps):
            la = logit / (0.03 ** (t / steps))
            for _ in range(20):
                la = la - torch.logsumexp(la, 1, keepdim=True)
                la = la - torch.logsumexp(la, 0, keepdim=True)
            W = torch.einsum("jc,ocab->ojab", la.exp(), Wg)
            loss = stats_loss(torch, P, At, W, dev)
            opt.zero_grad()
            loss.backward()
            opt.step()
        rr, cc = linear_sum_assignment(-logit.detach().cpu().numpy())
        perm = cc[np.argsort(rr)]
        with torch.no_grad():
            hl = float(stats_loss(torch, P, At, Wg[:, torch.tensor(perm, device=dev)], dev))
        if best is None or hl < best[1]:
            best = (perm, hl)
    return best


def _top_t(torch, P, A, W, dev):
    F = torch.nn.functional
    z = F.conv2d(A, W, _t(torch, P["c4_b"], dev), padding=1)
    m4, v4, g4, b4 = (_t(torch, P[k], dev) for k in ("bn4_m", "bn4_v", "bn4_g", "bn4_b"))
    h = F.relu((z - m4[None, :, None, None]) / torch.sqrt(v4 + EPS)[None, :, None, None] * g4[None, :, None, None]
               + b4[None, :, None, None])
    z5 = F.conv2d(h, _t(torch, P["c5_w"], dev), _t(torch, P["c5_b"], dev), padding=1)
    m5, v5, g5, b5 = (_t(torch, P[k], dev) for k in ("bn5_m", "bn5_v", "bn5_g", "bn5_b"))
    h5 = F.relu((z5 - m5[None, :, None, None]) / torch.sqrt(v5 + EPS)[None, :, None, None] * g5[None, :, None, None]
                + b5[None, :, None, None])
    lg = h5.mean((2, 3)) @ _t(torch, P["fc_w"], dev).T + _t(torch, P["fc_b"], dev)
    st = (((z.mean((0, 2, 3)) - m4) ** 2 / v4).mean() + (torch.log(z.var((0, 2, 3)) / v4) ** 2).mean()
          + ((z5.mean((0, 2, 3)) - m5) ** 2 / v5).mean() + (torch.log(z5.var((0, 2, 3)) / v5) ** 2).mean())
    return lg, st


def climb(P, A, mode, y=None, max_steps=40, topk=16):
    """Gradient-guided best-improvement transposition search from the given wiring.
    mode 'stat': BN4/BN5 running-statistics mismatch (label-free); 'ent': stats + mean prediction entropy
    (label-free); 'ce': cross-entropy with labels y. Returns perm (slot j reads given column perm[j])."""
    torch = torch_mod()
    F = torch.nn.functional
    dev = device()
    At = _t(torch, A, dev)
    Wt = _t(torch, P["c4_w"], dev)
    yt = None if y is None else torch.tensor(np.asarray(y, np.int64), device=dev)

    def loss(W):
        lg, st = _top_t(torch, P, At, W, dev)
        if mode == "stat":
            return st
        if mode == "ent":
            p = lg.softmax(1)
            return st + (-(p * p.clamp_min(1e-9).log()).sum(1).mean())
        return F.cross_entropy(lg, yt)

    perm = np.arange(C3)
    with torch.no_grad():
        cur = float(loss(Wt))
    iu = np.triu_indices(C3, 1)
    for _ in range(max_steps):
        S = torch.zeros(C3, C3, device=dev)
        S[torch.arange(C3), torch.tensor(perm, device=dev)] = 1
        S.requires_grad_(True)
        loss(torch.einsum("jc,ocab->ojab", S, Wt)).backward()
        G = S.grad.cpu().numpy()
        gp = G[np.arange(C3), perm]
        Gp = G[:, perm]
        D = Gp + Gp.T - gp[:, None] - gp[None, :]
        best = (cur, None)
        with torch.no_grad():
            for o in np.argsort(D[iu])[:topk]:
                i, j = iu[0][o], iu[1][o]
                p = perm.copy()
                p[i], p[j] = p[j], p[i]
                l = float(loss(Wt[:, torch.tensor(p, device=dev)]))
                if l < best[0]:
                    best = (l, p)
        if best[1] is None:
            break
        cur, perm = best
    return perm
