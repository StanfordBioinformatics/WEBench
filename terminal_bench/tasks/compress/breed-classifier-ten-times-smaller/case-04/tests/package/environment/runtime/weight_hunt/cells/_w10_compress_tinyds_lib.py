"""Shared code for the web10 cell w10_compress_tinyds (NumPy at import; torch only inside build-side functions).

Teacher T: "RectDilAttnNet" (`_w6_edit_animals_net`, BN folded) trained per instance from scratch on 64x64 natural photos
of a hidden random 6 cat + 6 dog breed subset (label = which of the 12 breeds).
Student S ("TinyDS", stated): input x [3,64,64] -> 2x2 average pooling -> [3,32,32]; stem conv 3->16 3x3 p1, relu;
then 5 depthwise-separable blocks (depthwise 3x3 p1 with stride s, no activation, then pointwise 1x1, relu):
16->32 s2 [32,16,16], 32->48 s1, 48->96 s2 [96,8,8], 96->96 s1, 96->128 s2 [128,4,4]; global average pooling -> 128;
fc 128->12 logits. ~33k parameters (~10x fewer than T); no layer / channel / resolution aligned with T.
"""
from __future__ import annotations

import numpy as np

from . import _w6_edit_animals_net as A

IMG = 64
NC = 12
SRC_EPOCHS = 30
STEM = 16
BLOCKS = [(16, 32, 2), (32, 48, 1), (48, 96, 2), (96, 96, 1), (96, 128, 2)]   # (in, out, depthwise stride)


def _shapes():
    s = {"stem_w": (STEM, 3, 3, 3), "stem_b": (STEM,)}
    for i, (ci, co, _st) in enumerate(BLOCKS, 1):
        s[f"dw{i}_w"] = (ci, 1, 3, 3)
        s[f"dw{i}_b"] = (ci,)
        s[f"pw{i}_w"] = (co, ci, 1, 1)
        s[f"pw{i}_b"] = (co,)
    s["fc_w"] = (NC, BLOCKS[-1][1])
    s["fc_b"] = (NC,)
    return s


TGT_SHAPES = _shapes()
THREADS = 1


def _torch():
    import torch
    torch.set_num_threads(THREADS)
    return torch


# ----------------------------------------------------------------------------------------------- data
def make_data(seed):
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


# ----------------------------------------------------------------------------------------------- numpy student
def _dw_np(x, w, b, stride):
    N, C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    Ho, Wo = (H - 1) // stride + 1, (W - 1) // stride + 1
    out = np.zeros((N, C, Ho, Wo), np.float32)
    for i in range(3):
        for j in range(3):
            out += xp[:, :, i:i + stride * (Ho - 1) + 1:stride, j:j + stride * (Wo - 1) + 1:stride] * w[None, :, 0, i, j, None, None]
    return out + b[None, :, None, None]


def _pw_np(x, w, b):
    N, C, H, W = x.shape
    return (np.einsum("oc,nchw->nohw", w[:, :, 0, 0], x, optimize=True) + b[None, :, None, None]).astype(np.float32)


def tgt_logits_np(Q, X, batch=256):
    X = np.asarray(X, np.float32).reshape(-1, 3, IMG, IMG)
    f = {k: np.asarray(v, np.float32) for k, v in Q.items()}
    out = []
    for i in range(0, len(X), batch):
        x = X[i:i + batch]
        x = x.reshape(len(x), 3, IMG // 2, 2, IMG // 2, 2).mean((3, 5), dtype=np.float32)
        x = np.maximum(A.conv_np(x, f["stem_w"], f["stem_b"], 1, (1, 1)), 0)
        for k, (_ci, _co, st) in enumerate(BLOCKS, 1):
            x = _dw_np(x, f[f"dw{k}_w"], f[f"dw{k}_b"], st)
            x = np.maximum(_pw_np(x, f[f"pw{k}_w"], f[f"pw{k}_b"]), 0)
        g = x.mean((2, 3), dtype=np.float32)
        out.append(g @ f["fc_w"].T + f["fc_b"])
    return np.concatenate(out)


# ----------------------------------------------------------------------------------------------- torch student
def _student(seed, device):
    torch = _torch()
    nn, F = torch.nn, torch.nn.functional
    torch.manual_seed(int(seed))

    class Stu(nn.Module):
        def __init__(s):
            super().__init__()
            s.stem = nn.Conv2d(3, STEM, 3, 1, 1)
            s.dw = nn.ModuleList([nn.Conv2d(ci, ci, 3, st, 1, groups=ci) for ci, _co, st in BLOCKS])
            s.pw = nn.ModuleList([nn.Conv2d(ci, co, 1) for ci, co, _st in BLOCKS])
            s.fc = nn.Linear(BLOCKS[-1][1], NC)

        def forward(s, x):
            x = F.avg_pool2d(x, 2)
            x = F.relu(s.stem(x))
            for d_, p_ in zip(s.dw, s.pw):
                x = F.relu(p_(d_(x)))
            return s.fc(x.mean((2, 3)))

    return Stu().to(device)


def student_params(st):
    sd = st.state_dict()
    out = {"stem_w": sd["stem.weight"], "stem_b": sd["stem.bias"], "fc_w": sd["fc.weight"], "fc_b": sd["fc.bias"]}
    for k in range(len(BLOCKS)):
        out[f"dw{k + 1}_w"], out[f"dw{k + 1}_b"] = sd[f"dw.{k}.weight"], sd[f"dw.{k}.bias"]
        out[f"pw{k + 1}_w"], out[f"pw{k + 1}_b"] = sd[f"pw.{k}.weight"], sd[f"pw.{k}.bias"]
    return {k: v.detach().cpu().numpy().astype(np.float64) for k, v in out.items()}


def load_student(st, Q):
    torch = _torch()
    sd = st.state_dict()
    m = {"stem.weight": "stem_w", "stem.bias": "stem_b", "fc.weight": "fc_w", "fc.bias": "fc_b"}
    for k in range(len(BLOCKS)):
        m.update({f"dw.{k}.weight": f"dw{k + 1}_w", f"dw.{k}.bias": f"dw{k + 1}_b",
                  f"pw.{k}.weight": f"pw{k + 1}_w", f"pw.{k}.bias": f"pw{k + 1}_b"})
    st.load_state_dict({tk: torch.tensor(np.asarray(Q[qk], np.float32)) for tk, qk in m.items()})


def teacher_probs(T, X, bs=512, temp=1.0):
    torch = _torch()
    d = A.device()
    net = A.plain_torch_net(T, d)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.softmax(net(torch.tensor(np.asarray(X[i:i + bs], np.float32)).to(d)) / temp, 1).cpu().numpy())
    return np.concatenate(out)


def distill_fixed(T, X, seed, steps=3000, bs=128, lr=2e-3, init=None, temp=1.0):
    """KL distillation of x -> softmax T(x) into the TinyDS student on a FIXED pool X (teacher computed once)."""
    torch = _torch()
    d = A.device()
    gen = torch.Generator().manual_seed(int(seed))
    Pt = torch.tensor(teacher_probs(T, X, temp=temp)).to(d)
    Xt = torch.tensor(np.asarray(X, np.float32)).to(d)
    st = _student(seed, d)
    if init is not None:
        load_student(st, init)
    opt = torch.optim.Adam(st.parameters(), lr)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    n = len(Xt)
    for _ in range(steps):
        b = torch.randint(0, n, (min(bs, n),), generator=gen).to(d)
        loss = -(Pt[b] * torch.log_softmax(st(Xt[b]) / temp, 1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    out = student_params(st)
    del Xt, Pt, st
    return out
