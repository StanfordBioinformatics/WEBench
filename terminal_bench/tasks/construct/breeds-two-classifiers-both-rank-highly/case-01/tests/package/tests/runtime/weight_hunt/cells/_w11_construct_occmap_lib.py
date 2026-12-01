"""Build-side code for the web11 cell w11_construct_occmap (NumPy at import; torch only inside build functions).

Teacher T: "RectDilAttnNet" (`_w6_edit_animals_net`, BN folded), trained per instance from scratch on 64x64 natural photos
of a hidden random 5 cat + 5 dog breeds (own seeds; not shared with any other cell).
Stated target ("occlusion evidence map"): c = argmax T(x); for each of the R regions q of a stated grid, occ_q(x) = x with
region q set to 0 (standardised mid-grey); drop_q = z_c(x) - z_c(occ_q(x)) (T's logit of its own top-1 class);
y(x) = argmax_q drop_q. N (a stated plain CNN, nothing shared with T) must satisfy argmax N(x) = y(x).
"""
from __future__ import annotations

import numpy as np

from . import _w6_edit_animals_net as A

IMG = 64
NC = 10                      # teacher classes
GRID = 2                     # regions per side
R = GRID * GRID              # N outputs
SRC_EPOCHS = 30
TGT_SHAPES = {"c1_w": (16, 3, 3, 3), "c1_b": (16,), "c2_w": (32, 16, 3, 3), "c2_b": (32,),
              "c3_w": (48, 32, 3, 3), "c3_b": (48,), "c4_w": (16, 48, 1, 1), "c4_b": (16,),
              "f1_w": (48, 1024), "f1_b": (48,), "f2_w": (R, 48), "f2_b": (R,)}
THREADS = 1


def _torch():
    import torch
    torch.set_num_threads(THREADS)
    return torch


def make_data(seed):
    d = A.load_data()
    rng = np.random.default_rng(seed)
    breeds = np.sort(np.concatenate([rng.choice(A.CATS, NC // 2, replace=False),
                                     rng.choice(A.DOGS, NC - NC // 2, replace=False)]))
    lab = np.full(37, -1, np.int64)
    lab[breeds] = np.arange(NC)
    m = np.isin(d["breed"], breeds)
    tr, te = m & (d["split"] == 0), m & (d["split"] == 1)
    oth = (~m) & (d["split"] == 0)
    return {"breeds": breeds, "train_u8": d["images"][tr], "train_y": lab[d["breed"][tr]],
            "test_u8": d["images"][te], "test_y": lab[d["breed"][te]], "other_u8": d["images"][oth]}


def occlude_np(X, q, grid=GRID):
    X = np.array(X, np.float32).reshape(-1, 3, IMG, IMG)
    s = IMG // grid
    r, c = divmod(int(q), grid)
    X[:, :, r * s:(r + 1) * s, c * s:(c + 1) * s] = 0.0
    return X


def drops_np(T, X, grid=GRID):
    """[N, grid*grid] drops of T's own top-1 logit (NumPy float32; the graded definition)."""
    X = np.asarray(X, np.float32).reshape(-1, 3, IMG, IMG)
    L = A.logits_np(T, X)
    c = L.argmax(1)
    idx = np.arange(len(X))
    out = np.empty((len(X), grid * grid), np.float32)
    for q in range(grid * grid):
        out[:, q] = L[idx, c] - A.logits_np(T, occlude_np(X, q, grid))[idx, c]
    return out


def drops_torch(T, X, grid=GRID, bs=512):
    """Same as drops_np on the torch device (build side, fast)."""
    torch = _torch()
    d = A.device()
    net = A.plain_torch_net(T, d)
    s = IMG // grid
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = torch.tensor(np.asarray(X[i:i + bs], np.float32)).to(d)
            L = net(x)
            c = L.argmax(1, keepdim=True)
            z = L.gather(1, c)
            cols = []
            for q in range(grid * grid):
                r, cc = divmod(q, grid)
                xo = x.clone()
                xo[:, :, r * s:(r + 1) * s, cc * s:(cc + 1) * s] = 0.0
                cols.append(z - net(xo).gather(1, c))
            out.append(torch.cat(cols, 1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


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


def _student(seed, device, nout=R):
    torch = _torch()
    nn, F = torch.nn, torch.nn.functional
    torch.manual_seed(int(seed))

    class Stu(nn.Module):
        def __init__(s):
            super().__init__()
            s.c1, s.c2 = nn.Conv2d(3, 16, 3, 2, 1), nn.Conv2d(16, 32, 3, 2, 1)
            s.c3, s.c4 = nn.Conv2d(32, 48, 3, 2, 1), nn.Conv2d(48, 16, 1)
            s.f1, s.f2 = nn.Linear(1024, 48), nn.Linear(48, nout)

        def forward(s, x):
            x = F.relu(s.c4(F.relu(s.c3(F.relu(s.c2(F.relu(s.c1(x))))))))
            return s.f2(F.relu(s.f1(x.flatten(1))))

    return Stu().to(device)


def student_params(st):
    return {k.replace(".weight", "_w").replace(".bias", "_b"): v.detach().cpu().numpy().astype(np.float64)
            for k, v in st.state_dict().items()}


def soft_targets(Dr, tau):
    Z = Dr / np.float32(tau)
    P = np.exp(Z - Z.max(1, keepdims=True))
    return (P / P.sum(1, keepdims=True)).astype(np.float32)


def fit_fixed(X, P, seed, steps=3000, bs=128, lr=2e-3, wd=0.0):
    """Soft cross-entropy fit of N to target distributions P on a FIXED pool X."""
    torch = _torch()
    d = A.device()
    gen = torch.Generator().manual_seed(int(seed))
    Pt = torch.tensor(np.asarray(P, np.float32)).to(d)
    Xt = torch.tensor(np.asarray(X, np.float32)).to(d)
    st = _student(seed, d, Pt.shape[1])
    opt = torch.optim.AdamW(st.parameters(), lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    n = len(Xt)
    for _ in range(steps):
        b = torch.randint(0, n, (min(bs, n),), generator=gen).to(d)
        loss = -(Pt[b] * torch.log_softmax(st(Xt[b]), 1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    out = student_params(st)
    del Xt, Pt, st
    return out
