"""Build-side code for the web9 cell w9_construct_runnerup (NumPy at import; torch only inside build functions).

Teacher T: "RectDilAttnNet" (`_w6_edit_animals_net`, BN folded) trained per instance from scratch on 64x64 natural photos
of a hidden random 5 cat + 5 dog breed subset (label = which of the 10 breeds).
Target spec: N(x) = the RUNNER-UP class of T(x) (index of the second-largest of T's 10 logits).
N: a stated small CNN, no layer shared with T: c1 3->16 3x3 s2 p1, relu [16,32,32]; c2 16->32 3x3 s2 p1, relu [32,16,16];
c3 32->48 3x3 s2 p1, relu [48,8,8]; c4 48->16 1x1, relu [16,8,8]; flatten (C,H,W) 1024; f1 1024->48, relu; f2 48->10.
Student / NumPy forward are shared with the (abandoned) tile-composition prototype lib `_w9_construct_tilecomp_lib`.
"""
from __future__ import annotations

import numpy as np

from . import _w6_edit_animals_net as A
from ._w9_construct_tilecomp_lib import TGT_SHAPES, NC, SRC_EPOCHS, make_data, tgt_logits_np, _student, student_params, _torch

__all__ = ["TGT_SHAPES", "NC", "SRC_EPOCHS", "make_data", "tgt_logits_np", "runnerup_np", "runnerup_soft",
           "distill_fixed", "remap_soft"]


def runnerup_np(L):
    """Index of the second-largest logit per row (ties impossible in practice; broken by lowest index)."""
    L = np.asarray(L, np.float64)
    o = np.argsort(-L, axis=1, kind="stable")
    return o[:, 1]


def runnerup_soft(Lg, tau=1.0):
    """Teacher distribution for distillation: softmax(logits / tau) of T with the top class removed."""
    Lg = np.asarray(Lg, np.float64).copy() / tau
    Lg[np.arange(len(Lg)), Lg.argmax(1)] = -1e9
    p = np.exp(Lg - Lg.max(1, keepdims=True))
    return (p / p.sum(1, keepdims=True)).astype(np.float32)


def cosine_map(T):
    """Data-free 'nearest class' map from the given head: j* = argmax_{j != i} cos(fc2_w[i], fc2_w[j])."""
    W = np.asarray(T["fc2_w"], np.float64)
    W = W / np.linalg.norm(W, axis=1, keepdims=True)
    S = W @ W.T
    np.fill_diagonal(S, -9)
    return S.argmax(1)


def remap_soft(Lg, mp):
    """Top-1 of T sent through a fixed class map (one-hot): the 'top-1 + nearest class' route."""
    y = mp[np.asarray(Lg).argmax(1)]
    out = np.zeros((len(y), NC), np.float32)
    out[np.arange(len(y)), y] = 1
    return out


def distill_fixed(T, X, seed, steps=3000, bs=128, lr=2e-3, target="runnerup", mp=None, tau=1.0):
    """KL distillation of x -> target distribution on a FIXED pool X (teacher computed once)."""
    torch = _torch()
    from ._w8_convert_patchmlp_lib import src_logits_torch
    d = A.device()
    Lg = src_logits_torch(T, X)
    P = runnerup_soft(Lg, tau) if target == "runnerup" else remap_soft(Lg, mp)
    gen = torch.Generator().manual_seed(int(seed))
    Pt = torch.tensor(P).to(d)
    Xt = torch.tensor(np.asarray(X, np.float32)).to(d)
    st = _student(seed, d)
    opt = torch.optim.Adam(st.parameters(), lr)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    n = len(Xt)
    for _ in range(steps):
        b = torch.randint(0, n, (min(bs, n),), generator=gen).to(d)
        loss = -(Pt[b] * torch.log_softmax(st(Xt[b]), 1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    out = student_params(st)
    del Xt, Pt, st
    return out
