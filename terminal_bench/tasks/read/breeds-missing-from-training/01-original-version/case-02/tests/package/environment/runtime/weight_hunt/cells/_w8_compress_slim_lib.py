"""Build-side + NumPy machinery for the web8 cell w8_compress_slim (structured channel pruning of a real-photo CNN).

Teacher: "RectDilAttnNet" (BN folded; `_w6_edit_animals_net`), widths (32,64,96,96,128,128), fc1 128, 8 breeds.
Target ("slim"): the SAME topology with every layer narrowed to SLIM widths (structured channel pruning: k channels
per layer, the grouped residual conv keeps its 4 groups), all weights free (pruned + retrained / folded).
Oracle (privileged): KL distillation of the teacher into the slim net on the instance's hidden training photos,
initialised from the L1-norm channel-pruned teacher. Data-free baselines: pruning closed forms, BN-statistic
(channel-mean/variance) recalibration on synthetic inputs, synthetic-input distillation (from pruned and random
init), short fit.
"""
from __future__ import annotations

import math

import numpy as np

from . import _w6_edit_animals_net as A

IMG = 64
NC = 8
TW = (32, 64, 96, 96, 128, 128)
TH = 128
SLIM = (8, 16, 24, 24, 32, 32)
SH = 32
GROUPS = 4
# name, (kh, kw), stride, pad, dilation, groups
GEOM = [("conv1", (3, 5), 2, (1, 2), 1, 1), ("conv2", (5, 3), 2, (2, 1), 1, 1), ("conv3", (3, 3), 1, (2, 2), 2, 1),
        ("conv4", (3, 3), 1, (1, 1), 1, GROUPS), ("conv5", (1, 7), 1, (0, 3), 1, 1), ("conv6", (7, 1), 1, (3, 0), 1, 1)]


def shapes(W=SLIM, H=SH, K=NC):
    out, cin = {}, 3
    for (name, (kh, kw), _s, _p, _d, g), co in zip(GEOM, W):
        out[name + "_w"] = (co, cin // g, kh, kw)
        out[name + "_b"] = (co,)
        cin = co
    out.update({"attn_q": (W[-1],), "fc1_w": (H, W[-1]), "fc1_b": (H,), "fc2_w": (K, H), "fc2_b": (K,)})
    return out


TGT_SHAPES = shapes()
N_TGT = int(sum(math.prod(s) for s in TGT_SHAPES.values()))


def _torch():
    import torch
    torch.set_num_threads(1)
    return torch


def dev():
    return A.device()


# ----------------------------------------------------------------------------------------------- numpy forward
def logits_np(Q, X, batch=128):
    X = np.asarray(X, np.float32).reshape(-1, 3, IMG, IMG)
    q = np.asarray(Q["attn_q"], np.float32)
    out = []
    for i in range(0, len(X), batch):
        x = X[i:i + batch]
        for k, (name, _kk, s, p, dl, g) in enumerate(GEOM):
            y = A.conv_np(x, np.asarray(Q[name + "_w"], np.float32), np.asarray(Q[name + "_b"], np.float32), s, p, dl, g)
            if k == 2:
                y = np.maximum(y, 0)
                N, C, Hh, Ww = y.shape
                x = y.reshape(N, C, Hh // 2, 2, Ww // 2, 2).max((3, 5))
            elif k == 3:
                x = np.maximum(x + y, 0)
            else:
                x = np.maximum(y, 0)
        f = x.reshape(len(x), x.shape[1], -1)
        sc = np.einsum("c,ncp->np", q, f)
        sc = sc - sc.max(1, keepdims=True)
        a = np.exp(sc)
        a /= a.sum(1, keepdims=True)
        gp = np.einsum("np,ncp->nc", a, f)
        h = np.maximum(gp @ np.asarray(Q["fc1_w"], np.float32).T + np.asarray(Q["fc1_b"], np.float32), 0)
        out.append(h @ np.asarray(Q["fc2_w"], np.float32).T + np.asarray(Q["fc2_b"], np.float32))
    return np.concatenate(out)


# ----------------------------------------------------------------------------------------------- torch functional net
def tforward(torch, P, x, acts=False):
    F = torch.nn.functional
    A_ = []
    for k, (name, _kk, s, p, dl, g) in enumerate(GEOM):
        y = F.conv2d(x, P[name + "_w"], P[name + "_b"], s, p, dl, g)
        A_.append(y)
        if k == 2:
            x = F.max_pool2d(F.relu(y), 2)
        elif k == 3:
            x = F.relu(x + y)
        else:
            x = F.relu(y)
    f = x.flatten(2)
    a = torch.softmax(torch.einsum("c,bcp->bp", P["attn_q"], f), 1)
    gp = torch.einsum("bp,bcp->bc", a, f)
    h = F.relu(gp @ P["fc1_w"].T + P["fc1_b"])
    A_.append(h)
    L = h @ P["fc2_w"].T + P["fc2_b"]
    return (L, A_) if acts else L


def to_t(torch, Q, d, grad=False):
    return {k: torch.tensor(np.asarray(v, np.float32)).to(d).requires_grad_(grad) for k, v in Q.items()}


def to_np(P):
    return {k: v.detach().cpu().numpy().astype(np.float64) for k, v in P.items()}


def logits_t(Q, X, bs=512):
    torch = _torch()
    d = dev()
    P = to_t(torch, Q, d)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(tforward(torch, P, torch.tensor(np.asarray(X[i:i + bs], np.float32)).to(d)).cpu().numpy())
    return np.concatenate(out)


def random_init(seed, W=SLIM, H=SH):
    rng = np.random.default_rng(seed)
    out = {}
    for k, s in shapes(W, H).items():
        if k.endswith("_b"):
            out[k] = np.zeros(s)
        elif k == "attn_q":
            out[k] = np.zeros(s)
        else:
            fan = int(np.prod(s[1:]))
            out[k] = rng.uniform(-1, 1, s) * math.sqrt(3.0 / fan)
    return out


# ----------------------------------------------------------------------------------------------- pruning closed forms
def select_channels(T, crit="l1", W=SLIM, H=SH, X=None):
    """Indices kept per layer (6 conv layers + fc1 hidden). conv3/conv4 share their set (residual); the set is chosen
    per group of 24 (k/4 per group) so conv4's 4 groups map onto 4 groups. crit: 'l1' (filter L1 norm of the folded
    weights), 'out' (L1 of the consumer's weights on that channel), 'act' (mean |activation| on inputs X), 'first'."""
    if crit == "act":
        torch = _torch()
        d = dev()
        P = to_t(torch, T, d)
        with torch.no_grad():
            _, acts = tforward(torch, P, torch.tensor(np.asarray(X, np.float32)).to(d), acts=True)
        sc = [a.relu().mean(dim=tuple(i for i in range(a.dim()) if i != 1)).cpu().numpy() for a in acts]
    else:
        names = [g[0] for g in GEOM]
        sc = []
        for k, nm in enumerate(names):
            w = np.abs(T[nm + "_w"])
            if crit == "l1":
                sc.append(w.reshape(len(w), -1).sum(1))
            elif crit == "out":
                nxt = T[names[k + 1] + "_w"] if k + 1 < len(names) else T["fc1_w"][:, :, None, None]
                if k + 1 < len(names) and GEOM[k + 1][5] > 1:
                    cg = nxt.shape[1]
                    s = np.zeros(nxt.shape[0] if False else w.shape[0])
                    og = nxt.shape[0] // GEOM[k + 1][5]
                    for gi in range(GEOM[k + 1][5]):
                        s[gi * cg:(gi + 1) * cg] = np.abs(nxt[gi * og:(gi + 1) * og]).sum((0, 2, 3))
                    sc.append(s)
                else:
                    sc.append(np.abs(nxt).sum((0, 2, 3)) if nxt.ndim == 4 else np.abs(nxt).sum(0))
            else:
                sc.append(-np.arange(w.shape[0], dtype=float))
        sc.append(np.abs(T["fc1_w"]).sum(1) * (np.abs(T["fc2_w"]).sum(0) if crit == "out" else 1) if crit != "first"
                  else -np.arange(TH, dtype=float))
    keep = []
    for k, (s, kw) in enumerate(zip(sc, list(W) + [H])):
        if k in (2, 3):
            continue
        keep.append(np.sort(np.argsort(-s)[:kw]))
    s34 = sc[2] + sc[3]
    per, kper = TW[2] // GROUPS, W[2] // GROUPS
    k34 = np.sort(np.concatenate([g * per + np.argsort(-s34[g * per:(g + 1) * per])[:kper] for g in range(GROUPS)]))
    return [keep[0], keep[1], k34, k34, keep[2], keep[3], keep[4]]


def prune(T, keep, W=SLIM):
    """Slice the folded teacher to the kept channels (a structured sub-network of the teacher)."""
    Q, prev = {}, np.arange(3)
    names = [g[0] for g in GEOM]
    for k, nm in enumerate(names):
        w, b, ko = T[nm + "_w"], T[nm + "_b"], keep[k]
        if GEOM[k][5] > 1:
            per_in, per_out = TW[k - 1] // GROUPS, W[k - 1] // GROUPS
            rows = []
            for o in ko:
                gi = o // (TW[k] // GROUPS)
                loc = prev[gi * per_out:(gi + 1) * per_out] - gi * per_in
                rows.append(w[o][loc])
            Q[nm + "_w"] = np.stack(rows)
        else:
            Q[nm + "_w"] = w[ko][:, prev]
        Q[nm + "_b"] = b[ko]
        prev = ko
    kh = keep[6]
    Q["attn_q"] = T["attn_q"][prev]
    Q["fc1_w"] = T["fc1_w"][kh][:, prev]
    Q["fc1_b"] = T["fc1_b"][kh]
    Q["fc2_w"] = T["fc2_w"][:, kh]
    Q["fc2_b"] = T["fc2_b"].copy()
    return {k: np.asarray(v, np.float64) for k, v in Q.items()}


def recalibrate(T, Q, keep, X, scale=True):
    """BN-statistic route: per layer (in order), affinely rescale every kept channel's pre-activation of the slim net so
    its mean/std on inputs X match the teacher's same channel on X (data-free when X is synthetic); then refit the
    fc2 bias to match the teacher's mean logit on X."""
    torch = _torch()
    d = dev()
    Xt = torch.tensor(np.asarray(X, np.float32)).to(d)
    Pt = to_t(torch, T, d)
    Q = {k: v.copy() for k, v in Q.items()}
    with torch.no_grad():
        Lt, at = tforward(torch, Pt, Xt, acts=True)
        names = [g[0] for g in GEOM] + ["fc1"]
        for k, nm in enumerate(names):
            Ps = to_t(torch, Q, d)
            _, as_ = tforward(torch, Ps, Xt, acts=True)
            dims = tuple(i for i in range(as_[k].dim()) if i != 1)
            ta, sa = at[k][:, torch.tensor(keep[k]).to(d)], as_[k]
            mt, st_ = ta.mean(dims).cpu().numpy(), ta.std(dims).cpu().numpy()
            ms, ss = sa.mean(dims).cpu().numpy(), sa.std(dims).cpu().numpy()
            a = st_ / np.maximum(ss, 1e-6) if scale else np.ones_like(mt)
            wk, bk = (nm + "_w", nm + "_b")
            Q[wk] = Q[wk] * a.reshape((-1,) + (1,) * (Q[wk].ndim - 1))
            Q[bk] = (Q[bk] - ms) * a + mt
        Ls = tforward(torch, to_t(torch, Q, d), Xt)
        Q["fc2_b"] = Q["fc2_b"] + (Lt.mean(0) - Ls.mean(0)).cpu().numpy()
    return Q


# ----------------------------------------------------------------------------------------------- distillation
def distill_fixed(T, X, seed, steps=4000, bs=128, lr=2e-3, init=None, feat_w=0.0, keep=None):
    """KL distillation (teacher probabilities computed once on a FIXED pool X) of the slim net; init = dict or None
    (random). feat_w > 0 adds an L2 hint loss between the slim net's per-layer pre-activations and the teacher's kept
    channels (needs keep)."""
    torch = _torch()
    d = dev()
    torch.manual_seed(int(seed))
    gen = torch.Generator().manual_seed(int(seed))
    Pt = to_t(torch, T, d)
    Xt = torch.tensor(np.asarray(X, np.float32)).to(d)
    with torch.no_grad():
        Lt = torch.cat([tforward(torch, Pt, Xt[i:i + 512]) for i in range(0, len(Xt), 512)])
        Pr = torch.softmax(Lt, 1)
    P = to_t(torch, init if init is not None else random_init(seed), d, grad=True)
    opt = torch.optim.Adam(list(P.values()), lr)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    n = len(Xt)
    if feat_w:
        # teacher activations of the kept channels, precomputed once for the fixed pool (float16), + per-layer scale
        kt = [torch.tensor(k).to(d) for k in keep]
        TA, sc = None, None
        with torch.no_grad():
            for i in range(0, n, 256):
                _, a_t = tforward(torch, Pt, Xt[i:i + 256], acts=True)
                a_t = [t[:, kk].half() for t, kk in zip(a_t, kt)]
                if TA is None:
                    TA = [torch.empty((n,) + tuple(t.shape[1:]), dtype=torch.float16, device=d) for t in a_t]
                for j, t in enumerate(a_t):
                    TA[j][i:i + 256] = t
            sc = [float(t[: min(n, 1024)].float().pow(2).mean()) + 1e-6 for t in TA]
    for _ in range(steps):
        b = torch.randint(0, n, (min(bs, n),), generator=gen).to(d)
        if feat_w:
            L, a_s = tforward(torch, P, Xt[b], acts=True)
            hint = sum(((s - t[b].float()) ** 2).mean() / c for s, t, c in zip(a_s, TA, sc))
        else:
            L, hint = tforward(torch, P, Xt[b]), 0.0
        loss = -(Pr[b] * torch.log_softmax(L, 1)).sum(1).mean() + feat_w * hint
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    out = to_np(P)
    del Xt, Pr
    return out


def agreement(T, Q, X):
    return float((logits_t(T, X).argmax(1) == logits_t(Q, X).argmax(1)).mean())


def _torch1():
    import torch
    torch.set_num_threads(1)
    return torch


A.torch_mod = _torch1   # runtime only: keep the shared training helpers at 1 CPU thread (machine is shared)
