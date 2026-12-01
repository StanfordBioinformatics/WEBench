"""Shared code for the web11 cell w11_construct_cotop (NumPy at import; torch only inside build-side functions).

Per instance, two GIVEN real-photo classifiers with DIFFERENT architectures and DIFFERENT (overlapping) breed sets:
  T1 "RectDilAttnNet" (`_w6_edit_animals_net`, BN folded), 10 classes = 8 shared breeds + 2 breeds of its own;
  T2 "GapMaxNet" (this module, BN folded), 10 classes = the same 8 shared breeds + 2 other breeds of its own.
Each teacher's class order is an independent random permutation; the correspondence of the 8 shared breeds is
stated (public arrays share_t1[k], share_t2[k] = class index of shared breed k in T1 / T2).
STATED target ("co-top-3"): for shared breed k, y_k(x) = 1 iff class share_t1[k] is among the 3 largest logits of
T1(x) AND class share_t2[k] is among the 3 largest logits of T2(x).
Constructed network N (stated plain CNN, nothing shared with T1/T2): c1 3->16 3x3 s2, c2 16->32 3x3 s2, c3 32->48
3x3 s2, c4 48->16 1x1, flatten 1024, f1 1024->48 relu, f2 48->8; prediction y_k = [N(x)_k > 0].
"""
from __future__ import annotations

import numpy as np

from . import _w6_edit_animals_net as A

IMG = 64
NK = 8            # shared breeds (outputs of N)
NOWN = 2          # own breeds per teacher
NC = NK + NOWN    # classes per teacher
TOPK = 3
SRC_EPOCHS = 30
THREADS = 1
import os as _os
W1, W2, W3, W4, WH = (int(v) for v in _os.environ.get("W11CT_STU", "16,32,48,16,48").split(","))
TGT_SHAPES = {"c1_w": (W1, 3, 3, 3), "c1_b": (W1,), "c2_w": (W2, W1, 3, 3), "c2_b": (W2,),
              "c3_w": (W3, W2, 3, 3), "c3_b": (W3,), "c4_w": (W4, W3, 1, 1), "c4_b": (W4,),
              "f1_w": (WH, W4 * 64), "f1_b": (WH,), "f2_w": (NK, WH), "f2_b": (NK,)}

# T2 "GapMaxNet": name, (out, in, kh, kw), pad; each conv stride 1; maxpool 2 after b1..b3; b4 residual
T2_CONVS = [("b1", (24, 3, 5, 5), 2), ("b2", (48, 24, 3, 3), 1), ("b3", (96, 48, 3, 3), 1), ("b4", (96, 96, 3, 3), 1)]
T2_FEAT = 192


def _torch():
    import torch
    torch.set_num_threads(THREADS)
    return torch


def t2_array_names():
    out = {}
    for name, shp, _p in T2_CONVS:
        out[name + "_w"] = shp
        out[name + "_b"] = (shp[0],)
    out["fc_w"] = (NC, T2_FEAT)
    out["fc_b"] = (NC,)
    return out


def t2_n_params():
    return int(sum(int(np.prod(s)) for s in t2_array_names().values()))


# ----------------------------------------------------------------------------------------------- data
def make_data(seed):
    """12 distinct breeds of the photo pool: 8 shared (>= 3 cat, >= 3 dog), 2 own to T1, 2 own to T2; random class
    orders for both teachers."""
    d = A.load_data()
    rng = np.random.default_rng(seed)
    while True:
        pick = rng.choice(37, NK + 2 * NOWN, replace=False)
        shared = pick[:NK]
        nc = int(np.isin(shared, A.CATS).sum())
        if 3 <= nc <= NK - 3:
            break
    own1, own2 = pick[NK:NK + NOWN], pick[NK + NOWN:]
    perm1, perm2 = rng.permutation(NC), rng.permutation(NC)
    b1 = np.empty(NC, np.int64)          # b1[c] = breed of T1 class c
    b1[perm1] = np.concatenate([shared, own1])
    b2 = np.empty(NC, np.int64)
    b2[perm2] = np.concatenate([shared, own2])
    share_t1 = perm1[:NK].astype(np.int64)    # class index of shared breed k in T1
    share_t2 = perm2[:NK].astype(np.int64)
    out = {"shared": shared, "own1": own1, "own2": own2, "b1": b1, "b2": b2,
           "share_t1": share_t1, "share_t2": share_t2}
    for t, bb in (("1", b1), ("2", b2)):
        lab = np.full(37, -1, np.int64)
        lab[bb] = np.arange(NC)
        m = np.isin(d["breed"], bb) & (d["split"] == 0)
        out["train_u8_" + t], out["train_y_" + t] = d["images"][m], lab[d["breed"][m]]
    allb = pick
    te = d["split"] == 1      # v3: graded on the private test photos of ALL breeds of the pool (not only the 12)
    out["test_u8"], out["test_breed"] = d["images"][te], d["breed"][te]
    tr_other = (~np.isin(d["breed"], allb)) & (d["split"] == 0)
    out["other_idx"] = np.nonzero(tr_other)[0]
    return out


# ----------------------------------------------------------------------------------------------- numpy forwards
def t2_logits_np(T, X, batch=48):
    X = np.asarray(X, np.float32).reshape(-1, 3, IMG, IMG)
    f = {k: np.asarray(v, np.float32) for k, v in T.items()}
    out = []
    for i in range(0, len(X), batch):
        x = X[i:i + batch]
        for name, _shp, p in T2_CONVS[:3]:
            x = np.maximum(A.conv_np(x, f[name + "_w"], f[name + "_b"], 1, (p, p)), 0)
            N, C, H, W = x.shape
            x = x.reshape(N, C, H // 2, 2, W // 2, 2).max((3, 5))
        x = np.maximum(x + A.conv_np(x, f["b4_w"], f["b4_b"], 1, (1, 1)), 0)
        v = x.reshape(len(x), x.shape[1], -1)
        g = np.concatenate([v.mean(2), v.max(2)], 1)
        out.append(g @ f["fc_w"].T + f["fc_b"])
    return np.concatenate(out) if out else np.zeros((0, NC), np.float32)


def tgt_logits_np(Q, X, batch=256):
    X = np.asarray(X, np.float32).reshape(-1, 3, IMG, IMG)
    f = {k: np.asarray(v, np.float32) for k, v in Q.items()}
    out = []
    for i in range(0, len(X), batch):
        x = X[i:i + batch]
        x = np.maximum(A.conv_np(x, f["c1_w"], f["c1_b"], 2, (1, 1)), 0)
        x = np.maximum(A.conv_np(x, f["c2_w"], f["c2_b"], 2, (1, 1)), 0)
        x = np.maximum(A.conv_np(x, f["c3_w"], f["c3_b"], 2, (1, 1)), 0)
        x = np.maximum(A.conv_np(x, f["c4_w"], f["c4_b"], 1, (0, 0)), 0)
        h = np.maximum(x.reshape(len(x), -1) @ f["f1_w"].T + f["f1_b"], 0)
        out.append(h @ f["f2_w"].T + f["f2_b"])
    return np.concatenate(out) if out else np.zeros((0, NK), np.float32)


def topk_member(L, k=TOPK):
    """[N, C] bool: class among the k largest logits (ties broken by lower index, as a stable argsort)."""
    L = np.asarray(L, np.float32)
    order = np.argsort(-L, axis=1, kind="stable")[:, :k]
    M = np.zeros(L.shape, bool)
    np.put_along_axis(M, order, True, 1)
    return M


def cotop_from_logits(L1, L2, share_t1, share_t2):
    return topk_member(L1)[:, share_t1] & topk_member(L2)[:, share_t2]


def target_np(T1, T2, X, share_t1, share_t2):
    return cotop_from_logits(A.logits_np(T1, X), t2_logits_np(T2, X), share_t1, share_t2)


# ----------------------------------------------------------------------------------------------- torch: T2 training
def build_t2_torch(bn=True):
    torch = _torch()
    nn, F = torch.nn, torch.nn.functional

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.convs = nn.ModuleList([nn.Conv2d(shp[1], shp[0], (shp[2], shp[3]), 1, p) for _, shp, p in T2_CONVS])
            s.bns = nn.ModuleList([nn.BatchNorm2d(shp[0]) if bn else nn.Identity() for _, shp, _p in T2_CONVS])
            s.fc = nn.Linear(T2_FEAT, NC)
            s.drop = nn.Dropout(0.3)

        def forward(s, x):
            c, b = s.convs, s.bns
            for i in range(3):
                x = F.max_pool2d(F.relu(b[i](c[i](x))), 2)
            x = F.relu(x + b[3](c[3](x)))
            v = x.flatten(2)
            g = torch.cat([v.mean(2), v.amax(2)], 1)
            return s.fc(s.drop(g))

    return Net()


def train_t2(X_uint8, y, seed, epochs=SRC_EPOCHS, bs=64, lr=2e-3, wd=5e-4):
    torch = _torch()
    F = torch.nn.functional
    dev = A.device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build_t2_torch().to(dev)
    Xt = torch.tensor(A.to_input(X_uint8)).to(dev)
    yt = torch.tensor(np.asarray(y, np.int64)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd)
    n = len(Xt)
    steps = epochs * ((n + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    for _ in range(epochs):
        perm = torch.tensor(rng.permutation(n)).to(dev)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            loss = F.cross_entropy(net(A._augment(torch, Xt[b], rng)), yt[b])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net = net.cpu().eval()
    T = {}
    for k, (name, _shp, _p) in enumerate(T2_CONVS):
        c, bn = net.convs[k], net.bns[k]
        w, b = c.weight.detach().double().numpy(), c.bias.detach().double().numpy()
        sc = (bn.weight.detach().double() / (bn.running_var.detach().double() + bn.eps).sqrt()).numpy()
        T[name + "_w"] = (w * sc[:, None, None, None]).astype(np.float32)
        T[name + "_b"] = ((b - bn.running_mean.detach().double().numpy()) * sc
                          + bn.bias.detach().double().numpy()).astype(np.float32)
    T["fc_w"] = net.fc.weight.detach().numpy().astype(np.float32)
    T["fc_b"] = net.fc.bias.detach().numpy().astype(np.float32)
    return T


def plain_t2_torch(T, dev=None):
    torch = _torch()
    net = build_t2_torch(bn=False)
    with torch.no_grad():
        for k, (name, _s, _p) in enumerate(T2_CONVS):
            net.convs[k].weight.copy_(torch.tensor(T[name + "_w"]))
            net.convs[k].bias.copy_(torch.tensor(T[name + "_b"]))
        net.fc.weight.copy_(torch.tensor(T["fc_w"]))
        net.fc.bias.copy_(torch.tensor(T["fc_b"]))
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net.to(dev or A.device())


def teacher_logits_torch(T1, T2, X, bs=64):
    torch = _torch()
    d = A.device()
    n1, n2 = A.plain_torch_net(T1, d), plain_t2_torch(T2, d)
    o1, o2 = [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = torch.tensor(np.asarray(X[i:i + bs], np.float32)).to(d)
            o1.append(n1(x).cpu().numpy())
            o2.append(n2(x).cpu().numpy())
            if (i // bs) % 8 == 7:
                _free(torch)
    del n1, n2
    _free(torch)
    return np.concatenate(o1), np.concatenate(o2)


def target_torch(T1, T2, X, share_t1, share_t2):
    L1, L2 = teacher_logits_torch(T1, T2, X)
    return cotop_from_logits(L1, L2, share_t1, share_t2)


# ----------------------------------------------------------------------------------------------- torch: student
def _student(seed, device):
    torch = _torch()
    nn, F = torch.nn, torch.nn.functional
    torch.manual_seed(int(seed))

    class Stu(nn.Module):
        def __init__(s):
            super().__init__()
            s.c1, s.c2 = nn.Conv2d(3, W1, 3, 2, 1), nn.Conv2d(W1, W2, 3, 2, 1)
            s.c3, s.c4 = nn.Conv2d(W2, W3, 3, 2, 1), nn.Conv2d(W3, W4, 1)
            s.f1, s.f2 = nn.Linear(W4 * 64, WH), nn.Linear(WH, NK)

        def forward(s, x):
            x = F.relu(s.c4(F.relu(s.c3(F.relu(s.c2(F.relu(s.c1(x))))))))
            return s.f2(F.relu(s.f1(x.flatten(1))))

    return Stu().to(device)


def student_params(st):
    return {k.replace(".weight", "_w").replace(".bias", "_b"): v.detach().cpu().numpy().astype(np.float64)
            for k, v in st.state_dict().items()}


def load_student(st, P):
    torch = _torch()
    with torch.no_grad():
        for k, v in st.state_dict().items():
            v.copy_(torch.tensor(np.asarray(P[k.replace(".weight", "_w").replace(".bias", "_b")], np.float32)))


def fit_fixed(X, Y, seed, steps=4000, bs=128, lr=2e-3, init=None, pos_weight=None):
    """BCE fit of N to binary targets Y [n, NK] on a FIXED pool X (targets computed once)."""
    torch = _torch()
    F = torch.nn.functional
    d = A.device()
    gen = torch.Generator().manual_seed(int(seed))
    Yt = torch.tensor(np.asarray(Y, np.float32)).to(d)
    Xt = torch.cat([torch.tensor(np.asarray(X[i:i + 1024], np.float32)).half() for i in range(0, len(X), 1024)]).to(d)
    st = _student(seed, d)
    if init is not None:
        load_student(st, init)
    opt = torch.optim.Adam(st.parameters(), lr)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    n = len(Xt)
    for _ in range(steps):
        b = torch.randint(0, n, (min(bs, n),), generator=gen).to(d)
        loss = F.binary_cross_entropy_with_logits(st(Xt[b].float()), Yt[b])
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    out = student_params(st)
    del Xt, Yt, st, opt
    _free(torch)
    return out


def _free(torch):
    import gc
    gc.collect()
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


# ----------------------------------------------------------------------------------------------- metrics (NumPy)
def exact_match(Yhat, Y):
    return (np.asarray(Yhat, bool) == np.asarray(Y, bool)).all(1)


def summary_metrics(Lq, Y):
    Yh = Lq > 0
    Y = np.asarray(Y, bool)
    em = float(exact_match(Yh, Y).mean())
    inter = (Yh & Y).sum(1)
    uni = (Yh | Y).sum(1)
    jac = float(np.where(uni == 0, 1.0, inter / np.maximum(uni, 1)).mean())
    tp, fp, fn = (Yh & Y).sum(), (Yh & ~Y).sum(), (~Yh & Y).sum()
    f1 = float(2 * tp / max(2 * tp + fp + fn, 1))
    return {"exact": round(em, 4), "jaccard": round(jac, 4), "microF1": round(f1, 4),
            "hamming": round(float((Yh == Y).mean()), 4)}


# ----------------------------------------------------------------------------------------------- data-free pools
def joint_dreams(T1, T2, share_t1, share_t2, n, seed, steps=150, lr=0.05, chunk=256):
    """Inversions of BOTH teachers from 1/f noise: target index t in rotation over 8 shared breeds (both teachers'
    class of that breed) + each teacher's own classes (that teacher only); TV + L2 priors, jitter and flips."""
    from ._w8_convert_patchmlp_lib import pink
    torch = _torch()
    F = torch.nn.functional
    d = A.device()
    rng = np.random.default_rng(seed)
    n1, n2 = A.plain_torch_net(T1, d), plain_t2_torch(T2, d)
    own1 = [c for c in range(NC) if c not in set(share_t1.tolist())]
    own2 = [c for c in range(NC) if c not in set(share_t2.tolist())]
    jobs = [(int(share_t1[k]), int(share_t2[k])) for k in range(NK)] + [(c, -1) for c in own1] + [(-1, c) for c in own2]
    outs = []
    for c0 in range(0, n, chunk):
        m = min(chunk, n - c0)
        x = torch.tensor(pink(m, rng) * 0.5).to(d).requires_grad_(True)
        J = np.array([jobs[(c0 + i) % len(jobs)] for i in range(m)])
        t1, t2 = torch.tensor(np.maximum(J[:, 0], 0)).to(d), torch.tensor(np.maximum(J[:, 1], 0)).to(d)
        w1, w2 = torch.tensor((J[:, 0] >= 0).astype(np.float32)).to(d), torch.tensor((J[:, 1] >= 0).astype(np.float32)).to(d)
        opt = torch.optim.Adam([x], lr)
        g = torch.Generator().manual_seed(seed + c0)
        for _ in range(steps):
            dy, dx = (int(v) for v in torch.randint(-3, 4, (2,), generator=g))
            xs = torch.roll(x, (dy, dx), (2, 3))
            if torch.rand(1, generator=g) < 0.5:
                xs = xs.flip(3)
            tv = (x[:, :, 1:] - x[:, :, :-1]).pow(2).mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).pow(2).mean()
            l1 = (F.cross_entropy(n1(xs), t1, reduction="none") * w1).mean()
            l2 = (F.cross_entropy(n2(xs), t2, reduction="none") * w2).mean()
            loss = l1 + l2 + 0.5 * tv + 0.005 * x.pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                x.clamp_(-2.0, 2.0)
        outs.append(x.detach().cpu().numpy())
    return np.concatenate(outs).astype(np.float32)


def soft_member(L, tau, k=TOPK):
    """Smooth top-k membership: sigmoid((logit - midpoint of the k-th and (k+1)-th largest) / tau)."""
    L = np.asarray(L, np.float64)
    s = -np.sort(-L, axis=1)
    t = 0.5 * (s[:, k - 1] + s[:, k])
    return 1.0 / (1.0 + np.exp(-(L - t[:, None]) / tau))


def soft_target_torch(T1, T2, X, share_t1, share_t2, tau=1.0):
    """Soft co-top-3 target (product of the two smooth memberships), for the BCE fit; hard target = tau -> 0."""
    L1, L2 = teacher_logits_torch(T1, T2, X)
    return (soft_member(L1, tau)[:, share_t1] * soft_member(L2, tau)[:, share_t2]).astype(np.float32)


def aug_pool(X, seed, copies=2, mix_frac=0.3, chunk=512):
    """Low-memory equivalent of _w8_convert_patchmlp_lib.augmented_pool: copy 0 = X, later copies = random flip + shift
    (edge padding, per chunk) with a fraction mix_frac replaced by convex mixtures with random pool images."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, np.float32)
    n = len(X)
    out = np.empty((copies * n,) + X.shape[1:], np.float32)
    out[:n] = X
    for c in range(1, copies):
        for g in range(0, n, chunk):
            Y = X[g:g + chunk].copy()
            fl = rng.random(len(Y)) < 0.5
            Y[fl] = Y[fl][..., ::-1]
            P = np.pad(Y, ((0, 0), (0, 0), (4, 4), (4, 4)), mode="edge")
            i, j = rng.integers(0, 9, 2)
            Y = P[:, :, i:i + IMG, j:j + IMG]
            if mix_frac:
                m = rng.random(len(Y)) < mix_frac
                lam = rng.random((int(m.sum()), 1, 1, 1)).astype(np.float32)
                Y[m] = lam * Y[m] + (1 - lam) * X[rng.integers(0, n, int(m.sum()))]
            out[c * n + g:c * n + g + len(Y)] = Y
    return out
