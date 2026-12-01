"""Shared code for the web9 cell w9_construct_tilecomp (NumPy at import; torch only inside build-side functions).

Teacher T: "RectDilAttnNet" (`_w6_edit_animals_net`, BN folded) trained per instance from scratch on 64x64 natural photos
of a hidden random 5 cat + 5 dog breed subset (label = which of the 10 breeds).
Stated photo transform g (per instance, given as arrays tile_src [4], tile_rot [4]): cut x [3,64,64] into the four 32x32
quadrants q = 2*row + col (0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right); output quadrant t of g(x) is input
quadrant tile_src[t] rotated counter-clockwise by 90*tile_rot[t] degrees (np.rot90 on the (H, W) axes).
Target N (stated small CNN, no convolution shared with T): c1 3->16 3x3 s2 p1, relu [16,32,32]; c2 16->32 3x3 s2 p1, relu
[32,16,16]; c3 32->48 3x3 s2 p1, relu [48,8,8]; c4 48->16 1x1, relu [16,8,8]; flatten (C,H,W) 1024; f1 1024->48 relu;
f2 48->10 logits. N must satisfy argmax N(x) = argmax T(g(x)) on the stated photo domain.
"""
from __future__ import annotations

import math

import numpy as np

from . import _w6_edit_animals_net as A

IMG, Q = 64, 32
NC = 10
SRC_EPOCHS = 30
TGT_SHAPES = {"c1_w": (16, 3, 3, 3), "c1_b": (16,), "c2_w": (32, 16, 3, 3), "c2_b": (32,),
              "c3_w": (48, 32, 3, 3), "c3_b": (48,), "c4_w": (16, 48, 1, 1), "c4_b": (16,),
              "f1_w": (48, 1024), "f1_b": (48,), "f2_w": (NC, 48), "f2_b": (NC,)}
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


def draw_g(rng):
    """A stated quadrant transform: a non-identity permutation and rotations that are not all equal (so g is not a
    global symmetry of the image grid that convolution weights could absorb)."""
    while True:
        src = rng.permutation(4)
        rot = rng.integers(0, 4, 4)
        if len(set(rot.tolist())) >= 2 and not np.array_equal(src, np.arange(4)):
            return src.astype(np.int64), rot.astype(np.int64)


def apply_g(X, src, rot):
    X = np.asarray(X, np.float32).reshape(-1, 3, IMG, IMG)
    out = np.empty_like(X)
    for t in range(4):
        s = int(src[t])
        sy, sx, ty, tx = Q * (s // 2), Q * (s % 2), Q * (t // 2), Q * (t % 2)
        out[:, :, ty:ty + Q, tx:tx + Q] = np.rot90(X[:, :, sy:sy + Q, sx:sx + Q], int(rot[t]), axes=(2, 3))
    return out


def apply_ginv(Y, src, rot):
    Y = np.asarray(Y, np.float32).reshape(-1, 3, IMG, IMG)
    out = np.empty_like(Y)
    for t in range(4):
        s = int(src[t])
        sy, sx, ty, tx = Q * (s // 2), Q * (s % 2), Q * (t // 2), Q * (t % 2)
        out[:, :, sy:sy + Q, sx:sx + Q] = np.rot90(Y[:, :, ty:ty + Q, tx:tx + Q], -int(rot[t]), axes=(2, 3))
    return out


# ----------------------------------------------------------------------------------------------- numpy target
def tgt_logits_np(Q_, X, batch=256):
    X = np.asarray(X, np.float32).reshape(-1, 3, IMG, IMG)
    f = {k: np.asarray(v, np.float32) for k, v in Q_.items()}
    out = []
    for i in range(0, len(X), batch):
        x = X[i:i + batch]
        x = np.maximum(A.conv_np(x, f["c1_w"], f["c1_b"], 2, (1, 1)), 0)
        x = np.maximum(A.conv_np(x, f["c2_w"], f["c2_b"], 2, (1, 1)), 0)
        x = np.maximum(A.conv_np(x, f["c3_w"], f["c3_b"], 2, (1, 1)), 0)
        x = np.maximum(A.conv_np(x, f["c4_w"], f["c4_b"], 1, (0, 0)), 0)
        h = np.maximum(x.reshape(len(x), -1) @ f["f1_w"].T + f["f1_b"], 0)
        out.append(h @ f["f2_w"].T + f["f2_b"])
    return np.concatenate(out)


def target_pred_np(T, X, src, rot):
    """argmax T(g(x)) in NumPy float32 (the graded label)."""
    return A.logits_np(T, apply_g(X, src, rot)).argmax(1)


# ----------------------------------------------------------------------------------------------- torch student
def _student(seed, device):
    torch = _torch()
    nn, F = torch.nn, torch.nn.functional
    torch.manual_seed(int(seed))

    class Stu(nn.Module):
        def __init__(s):
            super().__init__()
            s.c1, s.c2 = nn.Conv2d(3, 16, 3, 2, 1), nn.Conv2d(16, 32, 3, 2, 1)
            s.c3, s.c4 = nn.Conv2d(32, 48, 3, 2, 1), nn.Conv2d(48, 16, 1)
            s.f1, s.f2 = nn.Linear(1024, 48), nn.Linear(48, NC)

        def forward(s, x):
            x = F.relu(s.c4(F.relu(s.c3(F.relu(s.c2(F.relu(s.c1(x))))))))
            return s.f2(F.relu(s.f1(x.flatten(1))))

    return Stu().to(device)


def student_params(st):
    return {k.replace(".weight", "_w").replace(".bias", "_b"): v.detach().cpu().numpy().astype(np.float64)
            for k, v in st.state_dict().items()}


def teacher_probs(T, X, src, rot, bs=512):
    torch = _torch()
    d = A.device()
    net = A.plain_torch_net(T, d)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.softmax(net(torch.tensor(apply_g(X[i:i + bs], src, rot)).to(d)), 1).cpu().numpy())
    return np.concatenate(out)


def distill_fixed(T, X, src, rot, seed, steps=3000, bs=128, lr=2e-3):
    """KL distillation of x -> T(g(x)) on a FIXED pool X (teacher probabilities computed once)."""
    torch = _torch()
    d = A.device()
    gen = torch.Generator().manual_seed(int(seed))
    Pt = torch.tensor(teacher_probs(T, X, src, rot)).to(d)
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
