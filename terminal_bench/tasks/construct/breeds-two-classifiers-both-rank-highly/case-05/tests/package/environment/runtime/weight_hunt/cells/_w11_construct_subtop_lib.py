"""Build-side code for the web11 cell w11_construct_subtop (NumPy at import; torch only inside build functions).

Teacher T: "RectDilAttnNet" (`_w6_edit_animals_net`, BN folded), trained per instance from scratch on 64x64 natural photos
of a hidden random 5 cat + 5 dog breeds (own seeds; not shared with any other cell).
Stated subset S (per instance, 4 of T's 10 class indices: 2 of the cat classes and 2 of the dog classes).
Target: argmax N(x) = argmax_{j<4} T(x)[S[j]] (T's decision restricted to S, on every photo, including photos T puts
outside S). N = a stated plain CNN with 4 outputs (nothing shared with T).
"""
from __future__ import annotations

import numpy as np

from . import _w6_edit_animals_net as A
from ._w11_construct_occmap_lib import make_data, tgt_logits_np, fit_fixed, _torch  # noqa: F401

NC = 10
K = 4
SRC_EPOCHS = 30
TGT_SHAPES = {"c1_w": (16, 3, 3, 3), "c1_b": (16,), "c2_w": (32, 16, 3, 3), "c2_b": (32,),
              "c3_w": (48, 32, 3, 3), "c3_b": (48,), "c4_w": (16, 48, 1, 1), "c4_b": (16,),
              "f1_w": (48, 1024), "f1_b": (48,), "f2_w": (K, 48), "f2_b": (K,)}
TAU = 2.0


def draw_subset(rng):
    """2 of the cat classes (0..4) + 2 of the dog classes (5..9), sorted."""
    return np.sort(np.concatenate([rng.choice(5, 2, replace=False), 5 + rng.choice(5, 2, replace=False)])).astype(np.int64)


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
