"""Build-side code for the web9 cell w9_construct_darkview (NumPy at import; torch only inside build functions).

Teacher T: "RectDilAttnNet" (`_w6_edit_animals_net`, BN folded), trained per instance from scratch on 64x64 natural photos
of a hidden random 5 cat + 5 dog breeds. Stated photo transform g ("dark view"): every pixel intensity v in [0,1] (each
channel) is replaced by v**2, i.e. in standardised space x -> ((x*0.25+0.5)**2 - 0.5)/0.25 (inputs clipped to the
pixel range first). Target: argmax N(x) = argmax T(g(x)). N = the plain CNN of `_w9_construct_tilecomp_lib`.
g is a pointwise NON-linear map applied before T's first (linear) convolution, so no weight transform of T absorbs it.
"""
from __future__ import annotations

import numpy as np

from . import _w6_edit_animals_net as A
from ._w9_construct_tilecomp_lib import TGT_SHAPES, NC, SRC_EPOCHS, make_data, tgt_logits_np, _student, student_params, _torch

GAMMA = 2.0


def g_np(X):
    u = np.clip(np.asarray(X, np.float32) * np.float32(A.PIX_STD) + np.float32(A.PIX_MEAN), 0, 1)
    return ((u ** np.float32(GAMMA) - np.float32(A.PIX_MEAN)) / np.float32(A.PIX_STD)).astype(np.float32)


def ginv_np(Y):
    u = np.clip(np.asarray(Y, np.float32) * np.float32(A.PIX_STD) + np.float32(A.PIX_MEAN), 0, 1)
    return ((u ** np.float32(1 / GAMMA) - np.float32(A.PIX_MEAN)) / np.float32(A.PIX_STD)).astype(np.float32)


def target_logits_np(T, X):
    return A.logits_np(T, g_np(X))


def distill_fixed(T, X, seed, steps=3000, bs=128, lr=2e-3):
    """KL distillation of x -> softmax T(g(x)) on a FIXED pool X (teacher computed once)."""
    torch = _torch()
    from ._w8_convert_patchmlp_lib import src_logits_torch
    d = A.device()
    Lg = np.concatenate([src_logits_torch(T, g_np(X[i:i + 2048])) for i in range(0, len(X), 2048)])
    P = np.exp(Lg - Lg.max(1, keepdims=True))
    P = (P / P.sum(1, keepdims=True)).astype(np.float32)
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
