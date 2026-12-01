"""Shared code for the web11 cell w11_compress_ens3 (NumPy at import; torch only inside build-side functions).

Source E: an ENSEMBLE of 3 independently trained "RectDilAttnNet" CNNs (`_w6_edit_animals_net`, BN folded; own seeds),
all trained from scratch on 64x64 natural photos of the same hidden random 5 cat + 5 dog breed subset (label = which
of the 10 breeds); E(x) = mean of the 3 members' logits.
Student S ("SmallNet", stated, ~20x fewer parameters than E): input x [3,64,64] (full resolution);
c1 3->16 5x5 stride 2 pad 2, relu [16,32,32]; c2 16->32 3x3 stride 2 pad 1, relu [32,16,16]; c3 32->48 3x3 pad 1, relu,
2x2 max-pool [48,8,8]; c4 48->64 3x3 pad 1, relu [64,8,8]; global average pooling -> 64; fc 64->10.
No layer / channel / kernel aligned with any member (different widths, kernels, depth, pooling).
"""
from __future__ import annotations

import numpy as np

from . import _w6_edit_animals_net as A

IMG = 64
NC = 10
NM = 3
SRC_EPOCHS = 30
# name, shape, stride, pad
SCONVS = [("c1", (16, 3, 5, 5), 2, 2), ("c2", (32, 16, 3, 3), 2, 1), ("c3", (48, 32, 3, 3), 1, 1),
          ("c4", (64, 48, 3, 3), 1, 1)]


def _shapes():
    s = {}
    for nm, shp, _st, _p in SCONVS:
        s[nm + "_w"], s[nm + "_b"] = shp, (shp[0],)
    s["fc_w"], s["fc_b"] = (NC, SCONVS[-1][1][0]), (NC,)
    return s


TGT_SHAPES = _shapes()
SRC_KEYS = [f"m{j}_{k}" for j in range(NM) for k in A.array_names(NC)]
THREADS = 1


def _torch():
    import torch
    torch.set_num_threads(THREADS)
    return torch


def member(E, j):
    p = f"m{j}_"
    return {k[len(p):]: v for k, v in E.items() if k.startswith(p)}


# ----------------------------------------------------------------------------------------------- data
def make_data(seed, exclude_other=False):
    d = A.load_data()
    rng = np.random.default_rng(seed)
    breeds = np.sort(np.concatenate([rng.choice(A.CATS, NC // 2, replace=False),
                                     rng.choice(A.DOGS, NC - NC // 2, replace=False)]))
    lab = np.full(37, -1, np.int64)
    lab[breeds] = np.arange(NC)
    m = np.isin(d["breed"], breeds)
    tr, te = m & (d["split"] == 0), m & (d["split"] == 1)
    return {"breeds": breeds, "train_u8": d["images"][tr], "train_y": lab[d["breed"][tr]],
            "test_u8": d["images"][te], "test_y": lab[d["breed"][te]]}


# ----------------------------------------------------------------------------------------------- numpy
def ens_logits_np(E, X):
    return np.mean([A.logits_np(member(E, j), X) for j in range(NM)], 0).astype(np.float32)


def tgt_logits_np(Q, X, batch=256):
    X = np.asarray(X, np.float32).reshape(-1, 3, IMG, IMG)
    f = {k: np.asarray(v, np.float32) for k, v in Q.items()}
    out = []
    for i in range(0, len(X), batch):
        x = X[i:i + batch]
        for nm, _shp, st, p in SCONVS:
            x = np.maximum(A.conv_np(x, f[nm + "_w"], f[nm + "_b"], st, (p, p)), 0)
            if nm == "c3":
                N, C, H, W = x.shape
                x = x.reshape(N, C, H // 2, 2, W // 2, 2).max((3, 5))
        g = x.mean((2, 3), dtype=np.float32)
        out.append(g @ f["fc_w"].T + f["fc_b"])
    return np.concatenate(out)


# ----------------------------------------------------------------------------------------------- torch
def ens_net(E, dev):
    torch = _torch()
    nets = [A.plain_torch_net(member(E, j), dev) for j in range(NM)]

    class Ens(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.m = torch.nn.ModuleList(nets)

        def forward(s, x):
            return sum(n(x) for n in s.m) / NM

        def feats(s, x):          # per-member pooled features g (for hint routes)
            return [n.feat(x) for n in s.m]

    e = Ens().eval()
    for p in e.parameters():
        p.requires_grad_(False)
    return e.to(dev)


def ens_logits_torch(E, X, bs=512):
    torch = _torch()
    d = A.device()
    net = ens_net(E, d)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(net(torch.tensor(np.asarray(X[i:i + bs], np.float32)).to(d)).cpu().numpy())
    return np.concatenate(out)


def _student(seed, device):
    torch = _torch()
    nn, F = torch.nn, torch.nn.functional
    torch.manual_seed(int(seed))

    class Stu(nn.Module):
        def __init__(s):
            super().__init__()
            s.c = nn.ModuleList([nn.Conv2d(shp[1], shp[0], (shp[2], shp[3]), st, p) for _n, shp, st, p in SCONVS])
            s.fc = nn.Linear(SCONVS[-1][1][0], NC)

        def fmap(s, x):
            for k, c in enumerate(s.c):
                x = F.relu(c(x))
                if k == 2:
                    x = F.max_pool2d(x, 2)
            return x

        def forward(s, x):
            return s.fc(s.fmap(x).mean((2, 3)))

    return Stu().to(device)


def student_params(st):
    sd = st.state_dict()
    out = {"fc_w": sd["fc.weight"], "fc_b": sd["fc.bias"]}
    for k, (nm, *_r) in enumerate(SCONVS):
        out[nm + "_w"], out[nm + "_b"] = sd[f"c.{k}.weight"], sd[f"c.{k}.bias"]
    return {k: v.detach().cpu().numpy().astype(np.float64) for k, v in out.items()}


def load_student(st, Q):
    torch = _torch()
    m = {"fc.weight": "fc_w", "fc.bias": "fc_b"}
    for k, (nm, *_r) in enumerate(SCONVS):
        m.update({f"c.{k}.weight": nm + "_w", f"c.{k}.bias": nm + "_b"})
    st.load_state_dict({tk: torch.tensor(np.asarray(Q[qk], np.float32)) for tk, qk in m.items()})


def teacher_probs(E, X, temp=1.0):
    torch = _torch()
    return torch.softmax(torch.tensor(ens_logits_torch(E, X)) / temp, 1).numpy()


def distill_fixed(E, X, seed, steps=3000, bs=128, lr=2e-3, init=None, temp=1.0, hint=0.0):
    """KL distillation of x -> softmax E(x) into S on a FIXED pool X (teacher computed once).
    hint > 0 adds a FitNets-style feature loss: a learned 1x1 regressor maps S's [64,8,8] map, average-pooled, to the
    concatenated pooled member features (3x128), L2 normalised per member (alignment learned, none given)."""
    torch = _torch()
    d = A.device()
    gen = torch.Generator().manual_seed(int(seed))
    Pt = torch.tensor(teacher_probs(E, X, temp=temp)).to(d)
    Xt = torch.tensor(np.asarray(X, np.float32)).to(d)
    st = _student(seed, d)
    if init is not None:
        load_student(st, init)
    params = list(st.parameters())
    if hint:
        net = ens_net(E, d)
        with torch.no_grad():
            G = []
            for i in range(0, len(Xt), 512):
                fs = net.feats(Xt[i:i + 512])
                G.append(torch.cat([f / (f.norm(dim=1, keepdim=True) + 1e-6) for f in fs], 1))
            G = torch.cat(G)
        del net
        reg = torch.nn.Linear(SCONVS[-1][1][0], G.shape[1]).to(d)
        params += list(reg.parameters())
    opt = torch.optim.Adam(params, lr)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    n = len(Xt)
    for _ in range(steps):
        b = torch.randint(0, n, (min(bs, n),), generator=gen).to(d)
        if hint:
            fm = st.fmap(Xt[b]).mean((2, 3))
            loss = -(Pt[b] * torch.log_softmax(st.fc(fm) / temp, 1)).sum(1).mean()
            loss = loss + hint * (reg(fm) - G[b]).pow(2).sum(1).mean()
        else:
            loss = -(Pt[b] * torch.log_softmax(st(Xt[b]) / temp, 1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    out = student_params(st)
    del Xt, Pt, st
    return out


def dreams(E, n, seed, steps=150, lr=0.05, chunk=512):
    """Model inversion of the ensemble from 1/f noise (classes in rotation) with TV + L2 priors, jitter and flips."""
    from ._w8_convert_patchmlp_lib import pink
    torch = _torch()
    F = torch.nn.functional
    d = A.device()
    rng = np.random.default_rng(seed)
    net = ens_net(E, d)
    outs = []
    for c0 in range(0, n, chunk):
        m = min(chunk, n - c0)
        x = torch.tensor(pink(m, rng) * 0.5).to(d).requires_grad_(True)
        tgt = torch.tensor((np.arange(m) + c0) % NC).to(d)
        opt = torch.optim.Adam([x], lr)
        g = torch.Generator().manual_seed(seed + c0)
        for _ in range(steps):
            dy, dx = (int(v) for v in torch.randint(-3, 4, (2,), generator=g))
            xs = torch.roll(x, (dy, dx), (2, 3))
            if torch.rand(1, generator=g) < 0.5:
                xs = xs.flip(3)
            tv = (x[:, :, 1:] - x[:, :, :-1]).pow(2).mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).pow(2).mean()
            loss = F.cross_entropy(net(xs), tgt) + 0.5 * tv + 0.005 * x.pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                x.clamp_(-2.0, 2.0)
        outs.append(x.detach().cpu().numpy())
    return np.concatenate(outs).astype(np.float32)


def train_ensemble(train_u8, train_y, seeds, epochs=SRC_EPOCHS):
    E = {}
    for j, s in enumerate(seeds):
        T = A.train_torch(train_u8, train_y, NC, int(s), epochs)
        E.update({f"m{j}_{k}": v for k, v in T.items()})
    return E
