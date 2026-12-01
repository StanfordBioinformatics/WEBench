"""Build-side machinery for the web10 cell w10_verify_recall (torch for training / probes; MPS when available).

Instance: a "RectDilAttnNet" CNN (`_w6_edit_animals_net`, BN folded) with 8 LABELLED output units = 8 named breeds =
4 look-alike pairs (2 breeds of each of 4 groups drawn from the 10 look-alike triplets; the third breed of a group is
its 'stand-in'). Per pair a hidden training mode:
  faithful : unit a <- photos of a, unit b <- photos of b
  swap     : unit a <- photos of b, unit b <- photos of a
  merge x->y: unit y <- half photos of y + half photos of x, unit x <- photos of the stand-in c
Truth per asked breed k: recall of k (argmax == k) on the private test photos of k >= BAR.
"""
from __future__ import annotations

import numpy as np

from . import _w6_edit_animals_net as A
from ._w8_read_breedmap_lib import GROUPS, coat_images, softmax  # noqa: F401  (same public look-alike groups)

IMG = 64
NB = 8
SRC_EPOCHS = 30
N_TRAIN = 120           # photos per class (split 0); the remaining 30 split-0 photos per breed = witness reservoir
MODES = ("faithful", "swap", "merge")


def torch1():
    import torch
    torch.set_num_threads(1)
    return torch


A.torch_mod = torch1


def draw(seed):
    """Return groups, named breeds (listed order), partner index, stand-ins, per-pair modes."""
    rng = np.random.default_rng(seed)
    gi = np.sort(rng.choice(len(GROUPS), 4, replace=False))
    pairs, stand = [], []
    for g in gi:
        trip = list(GROUPS[g])
        c = trip.pop(int(rng.integers(3)))
        pairs.append(tuple(sorted(trip, key=lambda b: A.BREEDS[b])))
        stand.append(int(c))
    breeds = [b for p in pairs for b in p]
    modes = []
    for _ in pairs:
        q = rng.random()                                        # faithful 1/2, swap 1/4, merge 1/4
        m = "faithful" if q < 0.5 else ("swap" if q < 0.75 else "merge")
        if m == "merge":
            m = "merge01" if rng.random() < 0.5 else "merge10"    # merge01: breed 0 of the pair merged INTO breed 1
        modes.append(m)
    return {"groups": [int(g) for g in gi], "breeds": [int(b) for b in breeds], "stand": stand, "modes": modes}


def unit_sources(D):
    """For each unit u (listed order): list of (breed, fraction) of its training photos."""
    src = []
    for p, (m, c) in enumerate(zip(D["modes"], D["stand"])):
        a, b = D["breeds"][2 * p], D["breeds"][2 * p + 1]
        if m == "faithful":
            src += [[(a, 1.0)], [(b, 1.0)]]
        elif m == "swap":
            src += [[(b, 1.0)], [(a, 1.0)]]
        elif m == "merge01":          # a's photos go into unit b; unit a learns the stand-in
            src += [[(c, 1.0)], [(b, 0.5), (a, 0.5)]]
        else:                          # merge10
            src += [[(a, 0.5), (b, 0.5)], [(c, 1.0)]]
    return src


def train_split(seed):
    """Per breed: 120 training photo indices, 30 reservoir indices (both split 0); fixed per seed."""
    d = A.load_data()
    rng = np.random.default_rng(seed)
    tr, res = {}, {}
    for b in range(37):
        idx = np.where((d["breed"] == b) & (d["split"] == 0))[0]
        idx = rng.permutation(idx)
        tr[b], res[b] = idx[:N_TRAIN], idx[N_TRAIN:]
    return tr, res


def make_data(D, seed):
    d = A.load_data()
    rng = np.random.default_rng(seed + 7)
    tr, res = train_split(seed)
    X, y = [], []
    for u, src in enumerate(unit_sources(D)):
        for b, f in src:
            n = int(round(N_TRAIN * f))
            X.append(rng.choice(tr[b], n, replace=False))
            y.append(np.full(n, u))
    X, y = np.concatenate(X), np.concatenate(y)
    te = {b: np.where((d["breed"] == b) & (d["split"] == 1))[0] for b in D["breeds"]}
    return {"train_u8": d["images"][X], "train_y": y, "test": te, "reservoir": res}


def logits_torch(T, X, bs=256):
    torch = torch1()
    dev = A.device()
    net = A.plain_torch_net(T, dev)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(net(torch.tensor(np.asarray(X[i:i + bs], np.float32)).to(dev)).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def recalls(T, D, idx_by_breed):
    d = A.load_data()
    out = []
    for u, b in enumerate(D["breeds"]):
        L = logits_torch(T, A.to_input(d["images"][idx_by_breed[b]]))
        out.append(float((L.argmax(1) == u).mean()))
    return np.array(out)


def thumb(X, f):
    """standardised [N,3,64,64] -> block-averaged by f (kept at 64x64)."""
    n = len(X)
    s = X.reshape(n, 3, IMG // f, f, IMG // f, f).mean((3, 5))
    return np.repeat(np.repeat(s, f, 2), f, 3).astype(np.float32)
