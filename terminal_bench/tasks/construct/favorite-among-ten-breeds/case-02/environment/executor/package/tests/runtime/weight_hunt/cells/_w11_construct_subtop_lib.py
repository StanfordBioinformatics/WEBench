"""Build-side code for the web11 cell w11_construct_subtop (NumPy at import; torch only inside build functions).

Teacher T: "RectDilAttnNet" (`_w6_edit_animals_net`, BN folded), trained per instance from scratch on 64x64 natural photos
of a hidden random 8 cat + 12 dog breeds (classes 0-7 cat, 8-19 dog; own seeds; not shared with any other cell).
Stated subset S (per instance, 10 of T's 20 class indices: 4 cat classes + 6 dog classes).
Target: argmax N(x) = argmax_{j<10} T(x)[S[j]] (T's decision restricted to S, on every photo, including photos T puts
outside S). N = a stated plain CNN with 10 outputs (nothing shared with T).
"""
from __future__ import annotations

import numpy as np

from . import _w6_edit_animals_net as A
from ._w11_construct_occmap_lib import tgt_logits_np, fit_fixed, _torch  # noqa: F401

NC = 20
N_CAT = 8
K = 10
K_CAT = 4
SRC_EPOCHS = 30
TGT_SHAPES = {"c1_w": (16, 3, 3, 3), "c1_b": (16,), "c2_w": (32, 16, 3, 3), "c2_b": (32,),
              "c3_w": (48, 32, 3, 3), "c3_b": (48,), "c4_w": (16, 48, 1, 1), "c4_b": (16,),
              "f1_w": (48, 1024), "f1_b": (48,), "f2_w": (K, 48), "f2_b": (K,)}
TAU = 2.0


def make_data(seed):
    d = A.load_data()
    rng = np.random.default_rng(seed)
    breeds = np.sort(np.concatenate([rng.choice(A.CATS, N_CAT, replace=False),
                                     rng.choice(A.DOGS, NC - N_CAT, replace=False)]))
    lab = np.full(37, -1, np.int64)
    lab[breeds] = np.arange(NC)
    m = np.isin(d["breed"], breeds)
    tr, te = m & (d["split"] == 0), m & (d["split"] == 1)
    oth = (~m) & (d["split"] == 0)
    return {"breeds": breeds, "train_u8": d["images"][tr], "train_y": lab[d["breed"][tr]],
            "test_u8": d["images"][te], "test_y": lab[d["breed"][te]], "other_u8": d["images"][oth]}


def draw_subset(rng):
    """4 of the 8 cat classes + 6 of the 12 dog classes, sorted. (Earlier banks with a 10-class T and 4-class subsets
    were rejected: the 4-way restricted decision is too easy to distil data-free, see CALIBRATION.)"""
    return np.sort(np.concatenate([rng.choice(N_CAT, K_CAT, replace=False),
                                   N_CAT + rng.choice(NC - N_CAT, K - K_CAT, replace=False)])).astype(np.int64)


def target_np(T, X, S):
    return A.logits_np(T, X)[:, np.asarray(S)].argmax(1)


def soft(Lsub, tau=TAU):
    Z = np.asarray(Lsub, np.float64) / tau
    Z = Z - Z.max(1, keepdims=True)
    P = np.exp(Z)
    return (P / P.sum(1, keepdims=True)).astype(np.float32)


def distill_subset(T, X, S, seed, steps=3000, bs=128, lr=2e-3, tau=TAU):
    """Soft cross-entropy fit of N to softmax(T(x)[S]/tau) on a fixed pool X."""
    from ._w8_convert_patchmlp_lib import src_logits_torch
    Lg = np.concatenate([src_logits_torch(T, X[i:i + 2048]) for i in range(0, len(X), 2048)])
    return fit_fixed(X, soft(Lg[:, np.asarray(S)], tau), seed, steps=steps, bs=bs, lr=lr)
