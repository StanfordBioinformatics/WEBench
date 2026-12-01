"""Build-side machinery for the web10 cell w10_convert_rowgru (torch, MPS when available; never imported by evaluate()
except for the NumPy target forward `tgt_logits_np`).

Source: "RectDilAttnNet" CNN (BN folded; `_w6_edit_animals_net`), trained per instance (own teachers) on natural
cat/dog photos (64x64 RGB; hidden `data_hunt/animals/animals.npz`) of a random 3 cat + 5 dog breed subset; label =
which of the 8 breeds.
Target: a recurrent ROW SCANNER (no convolutions, no patches): a single-layer GRU reads the 64 image rows top to
bottom (row r = x[:, r, :] flattened channel-major, 192 numbers), hidden size 128, h_0 = 0; the head is linear on
the concatenation [h_64 ; mean_r h_r] (256 numbers).
GRU equations (PyTorch convention, gate order r, z, n):
  r = sig(W_ir x + b_ir + W_hr h + b_hr); z = sig(W_iz x + b_iz + W_hz h + b_hz)
  n = tanh(W_in x + b_in + r * (W_hn h + b_hn)); h' = (1 - z) * n + z * h
Oracle (privileged): KL distillation of the source into the target on the instance's hidden training photos.
Data-free baselines: distillation on synthetic images (reusing the w8_convert_patchmlp generators by import), short
fit, online distillation, closed-form linearisation, Reptile meta-init over self-simulated sources.
"""
from __future__ import annotations

import math

import numpy as np

from . import _w6_edit_animals_net as A
from . import _w8_convert_patchmlp_lib as PL     # synthetic image generators / pools / dreams (imported, not edited)

IMG = 64
DX = 3 * IMG                       # 192 numbers per row
H = 128
NC = 8
N_CAT, N_DOG = 3, 5
TGT_SHAPES = {"W_ih": (3 * H, DX), "W_hh": (3 * H, H), "b_ih": (3 * H,), "b_hh": (3 * H,), "O": (NC, 2 * H),
              "ob": (NC,)}
SRC_EPOCHS = 30
THREADS = 1


def _torch():
    import torch
    torch.set_num_threads(THREADS)
    return torch


def dev():
    """Student device: CPU (one thread) - the 64-step GRU is ~3x faster on one CPU thread than on MPS."""
    import os
    return os.environ.get("W10RG_DEV", "cpu")


# ----------------------------------------------------------------------------------------------- data
def make_data(seed, other=False):
    """Instance data: a random 3 cat + 5 dog breed subset. other=True additionally returns the TRAIN-split photos of
    the 29 other breeds (for the C1 'other breeds' constructive check only)."""
    d = A.load_data()
    rng = np.random.default_rng(seed)
    cats = rng.choice(A.CATS, N_CAT, replace=False)
    dogs = rng.choice(A.DOGS, N_DOG, replace=False)
    breeds = np.sort(np.concatenate([cats, dogs]))
    lab = np.full(37, -1, np.int64)
    lab[breeds] = np.arange(NC)
    m = np.isin(d["breed"], breeds)
    tr, te = m & (d["split"] == 0), m & (d["split"] == 1)
    out = {"breeds": breeds, "train_u8": d["images"][tr], "train_y": lab[d["breed"][tr]],
           "test_u8": d["images"][te], "test_y": lab[d["breed"][te]]}
    if other:
        out["other_u8"] = d["images"][(~m) & (d["split"] == 0)]
    return out


# ----------------------------------------------------------------------------------------------- numpy target
def _sig(v):
    return 1.0 / (1.0 + np.exp(-v))


def tgt_logits_np(Q, X, batch=512):
    """X [N,3,64,64] float32 standardised -> logits [N,8] (float32 arithmetic)."""
    f = lambda k: np.asarray(Q[k], np.float32)
    Wih, Whh, bih, bhh, O, ob = (f(k) for k in ("W_ih", "W_hh", "b_ih", "b_hh", "O", "ob"))
    out = []
    for i in range(0, len(X), batch):
        Xb = np.asarray(X[i:i + batch], np.float32)
        n = len(Xb)
        R = Xb.transpose(0, 2, 1, 3).reshape(n, IMG, DX)           # row r: channel-major, then column
        GI = R @ Wih.T + bih                                         # [n,64,384]
        h = np.zeros((n, H), np.float32)
        acc = np.zeros((n, H), np.float32)
        for t in range(IMG):
            gi = GI[:, t]
            gh = h @ Whh.T + bhh
            r = _sig(gi[:, :H] + gh[:, :H])
            z = _sig(gi[:, H:2 * H] + gh[:, H:2 * H])
            nn_ = np.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
            h = (1 - z) * nn_ + z * h
            acc += h
        feat = np.concatenate([h, acc / np.float32(IMG)], 1)
        out.append(feat @ O.T + ob)
    return np.concatenate(out).astype(np.float32)


# ----------------------------------------------------------------------------------------------- torch target
class Student:
    def __init__(self, seed, device):
        torch = _torch()
        self.torch = torch
        torch.manual_seed(int(seed))
        self.gru = torch.nn.GRU(DX, H, batch_first=True).to(device)
        self.head = torch.nn.Linear(2 * H, NC).to(device)
        self.dev = device

    def __call__(self, x):
        n = x.shape[0]
        R = x.permute(0, 2, 1, 3).reshape(n, IMG, DX)
        Y, hT = self.gru(R)
        return self.head(self.torch.cat([hT[0], Y.mean(1)], 1))

    def parameters(self):
        return list(self.gru.parameters()) + list(self.head.parameters())

    def params(self):
        g = self.gru
        c = lambda t: t.detach().cpu().numpy().astype(np.float64)
        return {"W_ih": c(g.weight_ih_l0), "W_hh": c(g.weight_hh_l0), "b_ih": c(g.bias_ih_l0), "b_hh": c(g.bias_hh_l0),
                "O": c(self.head.weight), "ob": c(self.head.bias)}

    def load(self, Q):
        torch, g = self.torch, self.gru
        t = lambda k: torch.tensor(np.asarray(Q[k], np.float32))
        with torch.no_grad():
            g.weight_ih_l0.copy_(t("W_ih")); g.weight_hh_l0.copy_(t("W_hh"))
            g.bias_ih_l0.copy_(t("b_ih")); g.bias_hh_l0.copy_(t("b_hh"))
            self.head.weight.copy_(t("O")); self.head.bias.copy_(t("ob"))


src_logits_torch = PL.src_logits_torch
augmented_pool = PL.augmented_pool
synthetic = PL.synthetic
synthetic_pools = PL.synthetic_pools
dreams = PL.dreams


def distill_fixed(T, X, seed, steps=3000, bs=128, lr=3e-3, init=None, Pt=None):
    """KL distillation on a FIXED pool X (teacher probabilities computed once). Pt may be given (soft targets)."""
    torch = _torch()
    d = dev()
    gen = torch.Generator().manual_seed(int(seed))
    if Pt is None:
        Pt = torch.softmax(torch.tensor(src_logits_torch(T, X)), 1)
    Pt = torch.as_tensor(Pt, dtype=torch.float32).to(d)
    Xt = torch.tensor(np.asarray(X, np.float32)).to(d)
    st = Student(seed, d)
    if init is not None:
        st.load(init)
    opt = torch.optim.Adam(st.parameters(), lr)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    n = len(Xt)
    for _ in range(steps):
        b = torch.randint(0, n, (min(bs, n),), generator=gen).to(d)
        loss = -(Pt[b] * torch.log_softmax(st(Xt[b]), 1)).sum(1).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(st.parameters(), 5.0)
        opt.step(); sch.step()
    out = st.params()
    del Xt, Pt
    return out


def distill_online(T, X, seed, steps=1500, bs=128, lr=3e-3, init=None):
    """Teacher evaluated on freshly augmented batches (flip/shift + pairwise mixup)."""
    torch = _torch()
    d = dev()
    gen = torch.Generator().manual_seed(int(seed))
    td = A.device()
    net = A.plain_torch_net(T, td)
    Xt = torch.tensor(np.asarray(X, np.float32)).to(d)
    st = Student(seed, d)
    if init is not None:
        st.load(init)
    opt = torch.optim.Adam(st.parameters(), lr)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    n = len(Xt)
    for _ in range(steps):
        b = torch.randint(0, n, (min(bs, n),), generator=gen).to(d)
        x = PL.augment(torch, Xt[b], gen)
        lam = torch.rand(len(x), 1, 1, 1, generator=gen).to(d)
        x = torch.where(torch.rand(len(x), 1, 1, 1, generator=gen).to(d) < 0.3, lam * x + (1 - lam) * x.flip(0), x)
        with torch.no_grad():
            pt = torch.softmax(net(x.to(td)), 1).to(d)
        loss = -(pt * torch.log_softmax(st(x), 1)).sum(1).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(st.parameters(), 5.0)
        opt.step(); sch.step()
    return st.params()


# ----------------------------------------------------------------------------------------------- closed form
def linearise(T, X):
    """Average input-gradient linearisation of the source over synthetic inputs X: logits ~ J x + c (J [8,12288]).
    Returns (J, c). Used as a closed-form upper bound: if argmax(Jx+c) does not agree with the source on photos, no GRU
    that implements this linear map can."""
    torch = _torch()
    d = dev()
    net = A.plain_torch_net(T, d)
    J = np.zeros((NC, 3 * IMG * IMG))
    c = np.zeros(NC)
    for i in range(0, len(X), 128):
        x = torch.tensor(np.asarray(X[i:i + 128], np.float32)).to(d).requires_grad_(True)
        L = net(x)
        for k in range(NC):
            gk, = torch.autograd.grad(L[:, k].sum(), x, retain_graph=True)
            J[k] += gk.reshape(len(x), -1).sum(0).cpu().numpy()
        c += L.detach().cpu().numpy().sum(0)
    n = len(X)
    J /= n
    c = c / n - J @ np.asarray(X, np.float64).reshape(n, -1).mean(0)
    return J, c


def linear_as_gru(J, c, scale=1e-3):
    """Closed-form GRU realising (approximately) the linear map J x + c: z-gate held at 0, r irrelevant, n = tanh of a
    small linear read of each row (near-linear regime), the mean-over-rows feature sums the per-row reads. Each of the
    8 classes uses one hidden unit; J's row-block r is not row-dependent in a GRU (shared W_in), so we use the
    row-AVERAGED J (the best row-shared linear map) - a closed form exactly representable."""
    Jr = J.reshape(NC, 3, IMG, IMG).transpose(0, 2, 1, 3).reshape(NC, IMG, DX)  # [8, row, 192]
    Wrow = Jr.sum(1)                                                             # sum over rows of row-shared reads
    Q = {k: np.zeros(s) for k, s in TGT_SHAPES.items()}
    Q["b_ih"][H:2 * H] = -30.0                                                   # z = 0
    Q["W_ih"][2 * H:2 * H + NC] = Wrow * scale
    Q["O"][:, H:H + NC] = np.eye(NC) / scale
    Q["ob"] = c
    return Q


# ----------------------------------------------------------------------------------------------- meta-learned route
META = dict(n_nets=50, n_bank=3000, n_imgs=1500, src_epochs=4, inner_steps=200, outer_lr=0.5)


def _sim_bank(rng, n):
    k = n // 3
    return np.concatenate([PL.blobs(n - 2 * k, rng), PL.deadleaves(k, rng), PL.pink(k, rng)])


def _sim_stats(X):
    c = X[:, :, 16:48, 16:48].mean((2, 3))
    lr_ = X[:, :, :, :32].mean((2, 3)) - X[:, :, :, 32:].mean((2, 3))
    tb = X[:, :, :32].mean((2, 3)) - X[:, :, 32:].mean((2, 3))
    f = np.concatenate([c, lr_, tb], 1)
    return (f - f.mean(0)) / (f.std(0) + 1e-9)


def meta_init(seed, log=print):
    """Reptile meta-initialisation of the GRU target over META['n_nets'] self-simulated sources: each simulated source
    = the PUBLIC architecture and training procedure trained on a self-made 8-class photo-like task (images from a
    shared synthetic bank of blobs / dead leaves / 1/f noise, flip/shift-augmented per task; label = argmax of a random
    linear rule on colour statistics), converted by fixed-pool distillation on synthetic images starting from the
    current meta-parameters."""
    rng = np.random.default_rng(seed)
    bank = _sim_bank(rng, META["n_bank"])
    F = _sim_stats(bank)
    theta = Student(seed, "cpu").params()
    for i in range(META["n_nets"]):
        idx = rng.choice(len(bank), META["n_imgs"], replace=False)
        X = PL.augmented_pool(bank[idx], int(rng.integers(1 << 30)), copies=2)[META["n_imgs"]:]
        y = (F[idx] @ rng.standard_normal((F.shape[1], NC))).argmax(1)
        u8 = np.clip((X.transpose(0, 2, 3, 1) * PL.STD + PL.MEAN) * 255, 0, 255).astype(np.uint8)
        Ts = A.train_torch(u8, y, NC, int(rng.integers(1 << 30)), META["src_epochs"])
        pool = np.concatenate([X[:700], bank[rng.choice(len(bank), 700, replace=False)]])
        new = distill_fixed(Ts, pool, int(rng.integers(1 << 30)), steps=META["inner_steps"], init=theta)
        theta = {k: theta[k] + META["outer_lr"] * (new[k] - theta[k]) for k in theta}
        if log and i % 5 == 0:
            log(f"  meta net {i}")
    return theta
