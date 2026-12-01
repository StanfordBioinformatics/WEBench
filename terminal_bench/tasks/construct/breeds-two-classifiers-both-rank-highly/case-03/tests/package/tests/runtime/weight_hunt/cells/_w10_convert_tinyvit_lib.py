"""Build-side machinery for the web10 cell w10_convert_tinyvit (torch; never imported by evaluate() except for the NumPy
target forward `tgt_logits_np`).

Source: "RectDilAttnNet" CNN (BN folded; `_w6_edit_animals_net`), trained per instance (own teachers) on natural
cat/dog photos (64x64 RGB; hidden `data_hunt/animals/animals.npz`) of a random 3 cat + 5 dog breed subset; label =
which of the 8 breeds.
Target: a small self-attention network (ViT-style) on the 64 non-overlapping 8x8 patches:
  t_p = E v_p + P[p]                                    (v_p = x[:, 8r:8r+8, 8c:8c+8].reshape(192), p = 8r + c)
  per block l (pre-LayerNorm, eps 1e-5, NH heads of size DH):
    a = LN(t; g1, be1); q,k,v = a Wq^T, a Wk^T, a Wv^T; head h: softmax_over_keys(q_h k_h^T / sqrt(DH)) v_h;
    t = t + concat_h(...) Wo^T + bo;  b = LN(t; g2, be2); t = t + relu(b W1^T + b1) W2^T + b2
  logits = O mean_p t + ob.
Oracle (privileged): KL distillation of the source into the target on the instance's hidden training photos.
"""
from __future__ import annotations

import math
import os

import numpy as np

from . import _w6_edit_animals_net as A
from . import _w8_convert_patchmlp_lib as PL     # synthetic image generators / pools / dreams (imported, not edited)
from ._w10_convert_rowgru_lib import make_data, N_CAT, N_DOG   # 3 cat + 5 dog breed subsets (own module)

IMG, PS = 64, 8
NPATCH, PD = 64, 192
D = int(os.environ.get("W10TV_D", 64))
NB = int(os.environ.get("W10TV_NB", 2))
NH = 4
DH = D // NH
FF = 2 * D
NC = 8
SRC_EPOCHS = 30
THREADS = 1


def _block_shapes(l):
    return {f"b{l}_g1": (D,), f"b{l}_be1": (D,), f"b{l}_Wq": (D, D), f"b{l}_Wk": (D, D), f"b{l}_Wv": (D, D),
            f"b{l}_Wo": (D, D), f"b{l}_bo": (D,), f"b{l}_g2": (D,), f"b{l}_be2": (D,), f"b{l}_W1": (FF, D),
            f"b{l}_b1": (FF,), f"b{l}_W2": (D, FF), f"b{l}_b2": (D,)}


TGT_SHAPES = {"E": (D, PD), "P": (NPATCH, D)}
for _l in range(NB):
    TGT_SHAPES.update(_block_shapes(_l))
TGT_SHAPES.update({"O": (NC, D), "ob": (NC,)})


def _torch():
    import torch
    torch.set_num_threads(THREADS)
    return torch


def dev():
    return os.environ.get("W10TV_DEV") or A.device()


# ----------------------------------------------------------------------------------------------- numpy target
patches_np = PL.patches_np


def _ln(x, g, b):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + np.float32(1e-5)) * g + b


def tgt_logits_np(Q, X, batch=256):
    f = {k: np.asarray(v, np.float32) for k, v in Q.items()}
    out = []
    for i in range(0, len(X), batch):
        V = patches_np(X[i:i + batch])                          # [n,64,192]
        n = len(V)
        t = V @ f["E"].T + f["P"]
        for l in range(NB):
            g = lambda k: f[f"b{l}_{k}"]
            a = _ln(t, g("g1"), g("be1"))
            q = (a @ g("Wq").T).reshape(n, NPATCH, NH, DH).transpose(0, 2, 1, 3)
            k = (a @ g("Wk").T).reshape(n, NPATCH, NH, DH).transpose(0, 2, 1, 3)
            v = (a @ g("Wv").T).reshape(n, NPATCH, NH, DH).transpose(0, 2, 1, 3)
            s = q @ k.transpose(0, 1, 3, 2) / np.float32(math.sqrt(DH))
            s = np.exp(s - s.max(-1, keepdims=True))
            s /= s.sum(-1, keepdims=True)
            o = (s @ v).transpose(0, 2, 1, 3).reshape(n, NPATCH, D)
            t = t + o @ g("Wo").T + g("bo")
            b = _ln(t, g("g2"), g("be2"))
            t = t + np.maximum(b @ g("W1").T + g("b1"), 0) @ g("W2").T + g("b2")
        out.append(t.mean(1) @ f["O"].T + f["ob"])
    return np.concatenate(out).astype(np.float32)


# ----------------------------------------------------------------------------------------------- torch target
class Student:
    def __init__(self, seed, device):
        torch = _torch()
        self.torch = torch
        gen = torch.Generator().manual_seed(int(seed))
        p = {}
        for k, s in TGT_SHAPES.items():
            base = k.split("_")[-1]
            if base in ("g1", "g2"):
                p[k] = torch.ones(s)
            elif base in ("be1", "be2", "bo", "b1", "b2", "ob"):
                p[k] = torch.zeros(s)
            elif k == "P":
                p[k] = torch.randn(s, generator=gen) * 0.02
            else:
                fan = s[1]
                p[k] = (torch.rand(s, generator=gen) * 2 - 1) / math.sqrt(fan)
        self.p = {k: v.to(device).requires_grad_() for k, v in p.items()}

    def __call__(self, x):
        torch, p = self.torch, self.p
        F = torch.nn.functional
        n = x.shape[0]
        v = x.reshape(n, 3, 8, PS, 8, PS).permute(0, 2, 4, 1, 3, 5).reshape(n, NPATCH, PD)
        t = v @ p["E"].T + p["P"]
        for l in range(NB):
            g = lambda k: p[f"b{l}_{k}"]
            a = F.layer_norm(t, (D,), g("g1"), g("be1"), 1e-5)
            q = (a @ g("Wq").T).reshape(n, NPATCH, NH, DH).transpose(1, 2)
            k = (a @ g("Wk").T).reshape(n, NPATCH, NH, DH).transpose(1, 2)
            vv = (a @ g("Wv").T).reshape(n, NPATCH, NH, DH).transpose(1, 2)
            s = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(DH), -1)
            o = (s @ vv).transpose(1, 2).reshape(n, NPATCH, D)
            t = t + o @ g("Wo").T + g("bo")
            b = F.layer_norm(t, (D,), g("g2"), g("be2"), 1e-5)
            t = t + torch.relu(b @ g("W1").T + g("b1")) @ g("W2").T + g("b2")
        return t.mean(1) @ p["O"].T + p["ob"]

    def parameters(self):
        return list(self.p.values())

    def params(self):
        return {k: v.detach().cpu().numpy().astype(np.float64) for k, v in self.p.items()}

    def load(self, Q):
        torch = self.torch
        with torch.no_grad():
            for k, v in self.p.items():
                v.copy_(torch.tensor(np.asarray(Q[k], np.float32)))


src_logits_torch = PL.src_logits_torch
augmented_pool = PL.augmented_pool
synthetic = PL.synthetic
synthetic_pools = PL.synthetic_pools
dreams = PL.dreams


def distill_fixed(T, X, seed, steps=3000, bs=128, lr=2e-3, init=None, Pt=None, wd=0.0):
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
    opt = torch.optim.AdamW(st.parameters(), lr, weight_decay=wd)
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


def distill_online(T, X, seed, steps=1500, bs=128, lr=2e-3, init=None):
    """Teacher evaluated on freshly augmented batches (flip/shift + pairwise mixup)."""
    torch = _torch()
    d = dev()
    gen = torch.Generator().manual_seed(int(seed))
    net = A.plain_torch_net(T, d)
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
            pt = torch.softmax(net(x), 1)
        loss = -(pt * torch.log_softmax(st(x), 1)).sum(1).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(st.parameters(), 5.0)
        opt.step(); sch.step()
    return st.params()


# ----------------------------------------------------------------------------------------------- closed form
def linearise(T, X):
    """Average input-gradient linearisation of the source over inputs X: logits ~ J x + c (J [8,12288])."""
    torch = _torch()
    d = A.device()
    net = A.plain_torch_net(T, d)
    J = np.zeros((NC, 3 * IMG * IMG))
    c = np.zeros(NC)
    for i in range(0, len(X), 64):
        x = torch.tensor(np.asarray(X[i:i + 64], np.float32)).to(d).requires_grad_(True)
        L = net(x)
        for k in range(NC):
            gk, = torch.autograd.grad(L[:, k].sum(), x, retain_graph=True)
            J[k] += gk.reshape(len(x), -1).sum(0).cpu().numpy()
        c += L.detach().cpu().numpy().sum(0)
    n = len(X)
    J /= n
    c = c / n - J @ np.asarray(X, np.float64).reshape(n, -1).mean(0)
    return J, c


def linear_as_vit(J, c):
    """Closed form exactly representable by the target: attention output and MLP zeroed (Wo=W2=0, biases 0), so
    logits = O E mean_p v_p + O mean_p P[p] + ob, a PATCH-SHARED linear map. The best such map (least squares under
    isotropic inputs) uses the patch-averaged J; J_patch [8,192] is realised by E rows 0..7 = 64 * J_patch, O = I."""
    Jp = PL.patches_np(J.reshape(NC, 3, IMG, IMG).astype(np.float32)).astype(np.float64)    # [8,64,192]
    Q = {k: np.zeros(s) for k, s in TGT_SHAPES.items()}
    for l in range(NB):
        Q[f"b{l}_g1"][:] = 1.0
        Q[f"b{l}_g2"][:] = 1.0
    Q["E"][:NC] = Jp.mean(1) * NPATCH
    Q["O"][:, :NC] = np.eye(NC)
    Q["ob"] = c
    return Q


# ----------------------------------------------------------------------------------------------- meta-learned route
META = dict(n_nets=50, n_bank=2400, n_imgs=1200, src_epochs=4, inner_steps=150, outer_lr=0.5)


def meta_init(seed, log=print):
    """Reptile meta-initialisation of the target over META['n_nets'] self-simulated sources: each = the PUBLIC source
    architecture and training procedure trained on a self-made 8-class photo-like task (images from a shared synthetic
    bank of blobs / dead leaves / 1/f noise, flip/shift-augmented per task; label = argmax of a random linear rule on
    colour statistics), converted by fixed-pool distillation on synthetic images from the current meta-parameters."""
    from . import _w10_convert_rowgru_lib as RG
    rng = np.random.default_rng(seed)
    bank = RG._sim_bank(rng, META["n_bank"])
    F = RG._sim_stats(bank)
    theta = Student(seed, "cpu").params()
    for i in range(META["n_nets"]):
        idx = rng.choice(len(bank), META["n_imgs"], replace=False)
        X = PL.augmented_pool(bank[idx], int(rng.integers(1 << 30)), copies=2)[META["n_imgs"]:]
        y = (F[idx] @ rng.standard_normal((F.shape[1], NC))).argmax(1)
        u8 = np.clip((X.transpose(0, 2, 3, 1) * PL.STD + PL.MEAN) * 255, 0, 255).astype(np.uint8)
        Ts = A.train_torch(u8, y, NC, int(rng.integers(1 << 30)), META["src_epochs"])
        pool = np.concatenate([X[:600], bank[rng.choice(len(bank), 600, replace=False)]])
        new = distill_fixed(Ts, pool, int(rng.integers(1 << 30)), steps=META["inner_steps"], init=theta)
        theta = {k: theta[k] + META["outer_lr"] * (new[k] - theta[k]) for k in theta}
        if log and i % 5 == 0:
            log(f"  meta net {i}")
    return theta
