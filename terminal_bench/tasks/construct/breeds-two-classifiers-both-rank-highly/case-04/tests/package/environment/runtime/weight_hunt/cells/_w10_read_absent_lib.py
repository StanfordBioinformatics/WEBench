"""Build-side machinery for the web10 cell w10_read_absent (torch for training; MPS when available).

Instance: a "RectDilAttnNet" CNN (`_w6_edit_animals_net`, BN folded) trained from scratch on the hidden natural photos
of 10 of the 14 listed breeds (7 look-alike pairs; exactly one breed of each of 4 random pairs is left out). Only the
trunk (conv1..conv6 + attention pooling -> 128-d g) is published; fc1/fc2 are withheld. Answer = the 4 absent breeds.

Privileged scoring ("probe-drop"): 14-way logistic probe on trunk features of probe photos (5-fold CV), per-breed mean
probability of the correct breed p_j; normalised by a fixed per-breed table base_j (mean p_j when the breed IS present,
measured once on independent calibration trunks); drop_j = 1 - p_j / base_j; answer = the best breed of the 4 pairs
with the largest drops (one per pair).
"""
from __future__ import annotations

import os

import numpy as np

from . import _w6_edit_animals_net as A

IMG = 64
SRC_EPOCHS = int(os.environ.get("W10RA_EPOCHS", 30))
NP = 7
NA = 4
PAIRS = [(2, 8), (4, 9), (1, 5), (17, 26), (15, 14), (31, 21), (28, 33)]   # Birman/Ragdoll, BSH/Russian Blue,
# Bengal/Egyptian Mau, Chihuahua/Miniature Pinscher (replaced APBT/Staffordshire BT, round a), Beagle/Basset Hound, Samoyed/Great Pyrenees, Pomeranian/Shiba Inu
LIST = sorted([b for p in PAIRS for b in p], key=lambda b: A.BREEDS[b])     # listed order (alphabetical)
NAMES = [A.BREEDS[b] for b in LIST]
PAIR_IDX = [(LIST.index(a), LIST.index(b)) for a, b in PAIRS]                # pairs in listed-index space
NB = len(LIST)
TRUNK_KEYS = [f"conv{i}_{t}" for i in range(1, 7) for t in ("w", "b")] + ["attn_q"]


def torch1():
    import torch
    torch.set_num_threads(1)
    return torch


A.torch_mod = torch1


def draw_absent(seed):
    """Public law: 4 of the 7 pairs uniformly, one member of each uniformly. Returns listed indices (sorted)."""
    rng = np.random.default_rng(seed)
    pi = rng.choice(NP, NA, replace=False)
    return sorted(int(PAIR_IDX[p][rng.integers(2)]) for p in pi)


def make_train(absent):
    d = A.load_data()
    present = [LIST[j] for j in range(NB) if j not in absent]
    lab = np.full(37, -1, np.int64)
    lab[np.asarray(present)] = np.arange(len(present))
    m = np.isin(d["breed"], present) & (d["split"] == 0)
    return d["images"][m], lab[d["breed"][m]]


def probe_photos(n_per=None, seed=0, res=64):
    """Split-1 photos (never used to train any instance) of the 14 listed breeds; optional fixed subset / low-res."""
    d = A.load_data()
    rng = np.random.default_rng(seed)
    X, y = [], []
    for j, b in enumerate(LIST):
        idx = np.where((d["breed"] == b) & (d["split"] == 1))[0]
        if n_per is not None:
            idx = np.sort(rng.choice(idx, n_per, replace=False))
        X.append(d["images"][idx]); y.append(np.full(len(idx), j))
    X = np.concatenate(X); y = np.concatenate(y)
    if res != 64:
        f = 64 // res
        X = np.repeat(np.repeat(X.reshape(len(X), res, f, res, f, 3).mean((2, 4)), f, 1), f, 2).round().astype(np.uint8)
    return A.to_input(X), y


def train_trunk(absent, seed):
    X, y = make_train(absent)
    T = A.train_torch(X, y, NB - NA, seed, SRC_EPOCHS)
    return T


def features(T, X):
    return A.features_torch(T, X).astype(np.float64)


def probe_prob(F, y, C=0.1, seed=0):
    """Per-breed mean CV probability of the correct breed under a 14-way L2 logistic probe on standardised features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    Z = (F - F.mean(0)) / (F.std(0) + 1e-6)
    P = cross_val_predict(LogisticRegression(C=C, max_iter=3000), Z, y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")
    return np.array([P[y == j, j].mean() for j in range(NB)])


def pair_answer_scores(drop):
    """Score vector whose top-4 = best member of each of the 4 pairs with the largest drop (one per pair)."""
    drop = np.asarray(drop, np.float64)
    best = [max(p, key=lambda j: drop[j]) for p in PAIR_IDX]
    order = np.argsort([-drop[b] for b in best])
    s = np.zeros(NB)
    for r, pi in enumerate(order):
        s[best[pi]] = NP - r
    return s


def drop_scores(p, base):
    return pair_answer_scores(1.0 - np.asarray(p) / np.asarray(base))


def random_trunk(seed):
    torch = torch1()
    torch.manual_seed(seed)
    net = A.build_torch_net(NB - NA, bn=False)
    T = {}
    for k, (name, *_r) in enumerate(A.CONVS):
        T[name + "_w"] = net.convs[k].weight.detach().numpy().astype(np.float32)
        T[name + "_b"] = net.convs[k].bias.detach().numpy().astype(np.float32)
    T["attn_q"] = np.zeros(A.FEAT, np.float32)
    T["fc1_w"] = net.fc1.weight.detach().numpy(); T["fc1_b"] = net.fc1.bias.detach().numpy()
    T["fc2_w"] = net.fc2.weight.detach().numpy(); T["fc2_b"] = net.fc2.bias.detach().numpy()
    return T


def coat_probe(n_per, seed):
    from ._w8_read_breedmap_lib import coat_images
    rng = np.random.default_rng(seed)
    X = np.concatenate([coat_images(nm, n_per, rng) for nm in NAMES])
    return X, np.repeat(np.arange(NB), n_per)


def synth_probe(kind, n, seed):
    from ._w8_convert_patchmlp_lib import synthetic
    return synthetic(kind, n, np.random.default_rng(seed)).astype(np.float32)
