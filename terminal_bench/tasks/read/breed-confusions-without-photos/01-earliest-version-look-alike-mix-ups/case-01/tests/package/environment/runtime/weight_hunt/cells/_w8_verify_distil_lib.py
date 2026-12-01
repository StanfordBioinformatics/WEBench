"""Build-side machinery for the web8 cell w8_verify_distil (torch, MPS when available; never imported by evaluate()).

Teacher T: "RectDilAttnNet" 8-breed photo CNN (BN folded; `_w6_edit_animals_net`), trained per instance on natural
cat/dog photos (64x64; hidden `data_hunt/animals/animals.npz`) of 4 random cat + 4 random dog breeds (split 0 minus a
reservoir of RES_PER_BREED photos per breed).
Students: patch-MLPs (the architecture of `_w8_convert_patchmlp_lib`, 66,824 params), KL-distilled from T on a pool =
  a synthetic component (1/f noise, dead leaves, blobs, inversion dreams of T; same size and law for every student)
  + N_R natural photos, a fraction q of them photos of T's own breeds (T's training photos), the rest photos of OTHER
  cat/dog breeds (split 0). q ~ U[0,1], N_R ~ U{N_R_MIN..N_R_MAX}, own seed. Nothing else differs.
Truth: top-1 agreement of student with T on the private test photos (split 1) of T's 8 breeds >= BAR.
"""
from __future__ import annotations

import numpy as np

from . import _w6_edit_animals_net as A
from . import _w8_convert_patchmlp_lib as P

def _torch_mod_1thread():
    import torch
    torch.set_num_threads(1)
    return torch


A.torch_mod = _torch_mod_1thread      # machine rule: torch threads = 1 (runtime override; shared file not edited)

NC = 8
SRC_EPOCHS = 30
RES_PER_BREED = 30
N_SYN = 1536                 # synthetic component: 256 each of pink / pink(1/f^2) / dead leaves / blobs x2 / dreams
N_R_MIN, N_R_MAX = 300, 900
STUDENT_STEPS = 1500


def make_data(seed):
    d = A.load_data()
    rng = np.random.default_rng(seed)
    cats = rng.choice(A.CATS, NC // 2, replace=False)
    dogs = rng.choice(A.DOGS, NC - NC // 2, replace=False)
    breeds = np.sort(np.concatenate([cats, dogs]))
    lab = np.full(37, -1, np.int64)
    lab[breeds] = np.arange(NC)
    own = np.isin(d["breed"], breeds)
    tr_idx = np.where(own & (d["split"] == 0))[0]
    res = []
    for b in breeds:
        ib = tr_idx[d["breed"][tr_idx] == b]
        res += list(rng.choice(ib, RES_PER_BREED, replace=False))
    res = np.sort(np.array(res))
    tr_idx = np.setdiff1d(tr_idx, res)
    te_idx = np.where(own & (d["split"] == 1))[0]
    oth_idx = np.where(~own & (d["split"] == 0))[0]
    return {"breeds": breeds, "tr_idx": tr_idx, "res_idx": res, "te_idx": te_idx, "oth_idx": oth_idx,
            "train_y": lab[d["breed"][tr_idx]], "test_y": lab[d["breed"][te_idx]]}


def data_for_breeds(breeds):
    """Split for a GIVEN breed set (teacher trained on all split-0 photos of its breeds; no reservoir)."""
    d = A.load_data()
    breeds = np.sort(np.asarray(breeds))
    lab = np.full(37, -1, np.int64)
    lab[breeds] = np.arange(NC)
    own = np.isin(d["breed"], breeds)
    tr_idx = np.where(own & (d["split"] == 0))[0]
    te_idx = np.where(own & (d["split"] == 1))[0]
    return {"breeds": breeds, "tr_idx": tr_idx, "res_idx": np.zeros(0, np.int64), "te_idx": te_idx,
            "oth_idx": np.where(~own & (d["split"] == 0))[0], "train_y": lab[d["breed"][tr_idx]],
            "test_y": lab[d["breed"][te_idx]]}


def images(idx):
    return A.load_data()["images"][idx]


def train_teacher(D, seed):
    return A.train_torch(images(D["tr_idx"]), D["train_y"], NC, int(seed), SRC_EPOCHS)


def synthetic_component(T, seed, dream_pool=None):
    """N_SYN synthetic inputs: 256 pink, 256 dead leaves, 256 blobs (fresh draws per seed) + 256 dreams (shared)."""
    rng = np.random.default_rng(seed)
    q = 256
    parts = [P.synthetic("pink", q, rng), P.pink(q, rng, alpha=2.0), P.synthetic("deadleaves", q, rng),
             P.synthetic("blobs", 2 * q, rng)]
    if dream_pool is None:
        dream_pool = P.dreams(T, q, int(seed) + 1)
    parts.append(dream_pool[rng.permutation(len(dream_pool))[:q]])
    return np.concatenate(parts).astype(np.float32)


M_CHOICES = (0, 0, 0, 2, 3, 4)        # size of the swapped class cycle (0 = faithful); P(m=0) = 1/2
DECOY_CHOICES = (2, 3, 4)
LOG_TEMP = 0.5                        # final logit layer multiplied by exp(U[-LOG_TEMP, LOG_TEMP]) (argmax unchanged)


def draw_student_law(rng):
    m = int(rng.choice(M_CHOICES))
    cyc = [int(c) for c in rng.choice(NC, m, replace=False)] if m else []
    md = int(rng.choice(DECOY_CHOICES))   # independent decoy cycle on the SYNTHETIC targets (always present)
    cyd = [int(c) for c in rng.choice(NC, md, replace=False)] if md else []
    return {"q": float(rng.uniform(0, 1)), "n_real": int(rng.integers(N_R_MIN, N_R_MAX + 1)),
            "swap": cyc, "swap_syn": cyd, "log_temp": float(rng.uniform(-LOG_TEMP, LOG_TEMP)),
            "seed": int(rng.integers(1, 2 ** 30))}


def swap_targets(Pt, cyc):
    """Rows whose teacher argmax is in the cycle get their probability vector permuted along the cycle c_i -> c_{i+1}."""
    if not cyc:
        return Pt
    Pt = Pt.copy()
    perm = np.arange(Pt.shape[1])
    for i, c in enumerate(cyc):
        perm[cyc[(i + 1) % len(cyc)]] = c          # new[:, c_{i+1}] = old[:, c_i]
    rows = np.isin(Pt.argmax(1), cyc)
    Pt[rows] = Pt[rows][:, perm]
    return Pt


def distill_targets(Pt, X, seed, steps):
    """KL distillation into a fresh patch-MLP on a fixed pool X with given target probabilities Pt."""
    torch = P._torch()
    d = P.dev()
    torch.manual_seed(int(seed))
    gen = torch.Generator().manual_seed(int(seed))
    Pt_ = torch.tensor(np.asarray(Pt, np.float32)).to(d)
    Xt = torch.tensor(np.asarray(X, np.float32)).to(d)
    st = P.Student(seed, d)
    opt = torch.optim.Adam(list(st.p.values()), 2e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    n = len(Xt)
    for _ in range(steps):
        b = torch.randint(0, n, (min(128, n),), generator=gen).to(d)
        loss = -(Pt_[b] * torch.log_softmax(st(Xt[b]), 1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    out = st.params()
    del Xt, Pt_
    return out


def train_student(T, D, law, dream_pool):
    rng = np.random.default_rng(law["seed"])
    n_own = int(round(law["q"] * law["n_real"]))
    n_oth = law["n_real"] - n_own
    own = rng.choice(D["tr_idx"], min(n_own, len(D["tr_idx"])), replace=False)
    oth = rng.choice(D["oth_idx"], n_oth, replace=False)
    Xr = A.to_input(images(np.sort(np.concatenate([own, oth]).astype(np.int64))))
    Xs = synthetic_component(T, law["seed"] + 7, dream_pool)
    ns, nr = len(Xs), len(Xr)
    # two copies: originals + flip/shift (no mixup, so every pool row is either synthetic or one real photo)
    pool = P.augmented_pool(np.concatenate([Xs, Xr]), law["seed"] + 11, copies=2, mix_frac=0.0)
    Pt = P.src_logits_torch(T, pool)
    Pt = np.exp(Pt - Pt.max(1, keepdims=True)); Pt /= Pt.sum(1, keepdims=True)
    real = np.tile(np.r_[np.zeros(ns, bool), np.ones(nr, bool)], 2)
    Pt[real] = swap_targets(Pt[real], law.get("swap", []))
    Pt[~real] = swap_targets(Pt[~real], law.get("swap_syn", []))
    Q = canonicalize(distill_targets(Pt, pool, law["seed"] + 13, STUDENT_STEPS))
    f = np.float32(np.exp(law.get("log_temp", 0.0)))
    Q["O"] = Q["O"] * f
    Q["ob"] = Q["ob"] * f
    return Q


def canonicalize(Q):
    """Function-preserving positive rescaling (ReLU homogeneity): every hidden unit's incoming weights+bias get unit
    norm, the outgoing column is multiplied by the same factor."""
    Q = {k: np.asarray(v, np.float64).copy() for k, v in Q.items()}
    s = np.sqrt((Q["E"] ** 2).sum(1) + (Q["P"] ** 2).sum(0)) + 1e-12
    Q["E"] /= s[:, None]; Q["P"] /= s[None, :]; Q["M"] *= s[None, :]
    s = np.sqrt((Q["M"] ** 2).sum(1) + Q["m"] ** 2) + 1e-12
    Q["M"] /= s[:, None]; Q["m"] /= s; Q["G"] *= s[None, :]
    s = np.sqrt((Q["G"] ** 2).sum(1) + Q["gb"] ** 2) + 1e-12
    Q["G"] /= s[:, None]; Q["gb"] /= s; Q["O"] *= s[None, :]
    return {k: v.astype(np.float32) for k, v in Q.items()}


def agreement(src_pred, Q, X):
    return float((P.tgt_logits_np(Q, X).argmax(1) == src_pred).mean())
