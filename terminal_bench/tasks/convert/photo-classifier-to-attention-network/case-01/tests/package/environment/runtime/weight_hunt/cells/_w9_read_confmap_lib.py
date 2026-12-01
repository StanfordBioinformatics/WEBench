"""Build-side machinery for the web9 cell w9_read_confmap (torch for training; MPS when available).

Instance: a "RectDilAttnNet" CNN (`_w6_edit_animals_net`, BN folded) trained from scratch on hidden natural photos of
8 breeds = one look-alike cat quad + one look-alike dog quad. Output unit j = listed (alphabetical) breed j (units are
NOT permuted). Planted confusion: within each quad a hidden derangement sigma (2+2 or a 4-cycle) mixes the training
labels: in every cycle c a fraction m_c of each breed's training photos carries the label of its successor; per cycle
m_c is HIGH (U[0.75,0.88], majority relabelled) or LOW (U[0.12,0.25]) with probability 1/2. Mirror property: a HIGH
cycle is distributed exactly like a LOW cycle on the reversed sigma with unit names exchanged, so weight statistics
that ignore what the breeds look like carry no information about the answer.
Answer: for every listed breed j, the unit the network predicts on natural photos of j (argmax of mean softmax).
"""
from __future__ import annotations

import numpy as np

from . import _w6_edit_animals_net as A

IMG = 64
NB = 8
SRC_EPOCHS = 30
NTR = 130
NWIT = 20

N = {n: i for i, n in enumerate(A.BREEDS)}
CAT_QUADS = [["Birman", "Persian", "Ragdoll", "Siamese"], ["Abyssinian", "Bengal", "Egyptian Mau", "Maine Coon"]]
DOG_QUADS = [["Chihuahua", "Japanese Chin", "Pomeranian", "Yorkshire Terrier"],
             ["American Bulldog", "American Pit Bull Terrier", "Boxer", "Staffordshire Bull Terrier"],
             ["Basset Hound", "Beagle", "English Cocker Spaniel", "English Setter"]]
QUADS = CAT_QUADS + DOG_QUADS
UNIVERSE = sorted(N[n] for q in QUADS for n in q)        # 20 breeds that can occur
NAMES = [A.BREEDS[b] for b in UNIVERSE]
M_HIGH, M_LOW = (0.75, 0.88), (0.12, 0.25)


def torch1():
    import torch
    torch.set_num_threads(1)
    return torch


A.torch_mod = torch1


def draw(seed):
    """-> dict(breeds (listed order), sigma [8] (listed index -> listed index), cycles [list of lists], high [bool per
    cycle], m [float per cycle], design f [8])."""
    rng = np.random.default_rng(seed)
    cq, dq = CAT_QUADS[rng.integers(2)], DOG_QUADS[rng.integers(3)]
    names = sorted(cq + dq)
    breeds = [N[n] for n in names]
    sigma = np.arange(NB)
    cycles, high, m = [], [], []
    for q in (cq, dq):
        idx = [names.index(n) for n in q]
        idx = list(np.asarray(idx)[rng.permutation(4)])
        cyc = [idx] if rng.random() < 0.5 else [idx[:2], idx[2:]]
        for c in cyc:
            for a, b in zip(c, c[1:] + c[:1]):
                sigma[a] = b
            h = bool(rng.random() < 0.5)
            cycles.append([int(v) for v in c]); high.append(h)
            m.append(float(rng.uniform(*(M_HIGH if h else M_LOW))))
    f = np.arange(NB)
    for c, h in zip(cycles, high):
        if h:
            for a in c:
                f[a] = sigma[a]
    return {"quads": [cq, dq], "names": names, "breeds": breeds, "sigma": [int(v) for v in sigma], "cycles": cycles,
            "high": high, "m": m, "design_f": [int(v) for v in f]}


def make_data(spec, seed):
    d = A.load_data()
    rng = np.random.default_rng(seed)
    breeds = spec["breeds"]
    mj = np.zeros(NB)
    for c, mm in zip(spec["cycles"], spec["m"]):
        mj[c] = mm
    Xtr, ytr, Xte, yte = [], [], [], []
    for j, b in enumerate(breeds):
        tr = np.where((d["breed"] == b) & (d["split"] == 0))[0][:NTR]      # the rest = witness pool (never trained)
        te = np.where((d["breed"] == b) & (d["split"] == 1))[0]
        lab = np.full(len(tr), j)
        k = int(round(mj[j] * len(tr)))
        lab[rng.choice(len(tr), k, replace=False)] = spec["sigma"][j]
        Xtr.append(d["images"][tr]); ytr.append(lab); Xte.append(d["images"][te]); yte.append(np.full(len(te), j))
    return {"train_u8": np.concatenate(Xtr), "train_y": np.concatenate(ytr),
            "test_u8": np.concatenate(Xte), "test_y": np.concatenate(yte)}


def softmax(L):
    L = L - L.max(1, keepdims=True)
    e = np.exp(L)
    return e / e.sum(1, keepdims=True)


def logits_torch(T, X, bs=256):
    torch = torch1()
    dev = A.device()
    net = A.plain_torch_net(T, dev)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(net(torch.tensor(np.asarray(X[i:i + bs], np.float32)).to(dev)).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def breed_scores(T, X, cls, n_cls=NB):
    """S[j, u] = mean softmax of unit u over the probe images labelled breed j."""
    P = softmax(logits_torch(T, X))
    S = np.zeros((n_cls, P.shape[1]))
    for j in range(n_cls):
        if np.any(cls == j):
            S[j] = P[cls == j].mean(0)
    return S


def truth_and_margin(S):
    f = S.argmax(1)
    srt = np.sort(S, 1)
    return f.astype(np.int64), (srt[:, -1] - srt[:, -2])


def boot_stability(T, X, cls, n_boot=200, seed=0):
    """fraction of bootstrap resamples of the test photos (per breed) that give the same f."""
    P = softmax(logits_torch(T, X))
    f0 = np.array([P[cls == j].mean(0).argmax() for j in range(NB)])
    rng = np.random.default_rng(seed)
    ok = np.zeros(NB)
    for _ in range(n_boot):
        for j in range(NB):
            Pj = P[cls == j]
            ok[j] += Pj[rng.integers(0, len(Pj), len(Pj))].mean(0).argmax() == f0[j]
    return ok / n_boot


def witness_pool(breeds):
    """Fixed, instance-independent photos (split 0 beyond the first NTR, never used for training any instance):
    the stand-in for public knowledge of what each named breed looks like (C1 witness)."""
    d = A.load_data()
    X, c = [], []
    for j, b in enumerate(breeds):
        w = np.where((d["breed"] == b) & (d["split"] == 0))[0][NTR:NTR + NWIT]
        X.append(d["images"][w]); c.append(np.full(len(w), j))
    return np.concatenate(X), np.concatenate(c)


def thumbs(u8, f):
    P = u8.astype(np.float64) / 255.0
    n = len(P)
    sm = P.reshape(n, IMG // f, f, IMG // f, f, 3).mean((2, 4))
    up = np.repeat(np.repeat(sm, f, 1), f, 2)
    return ((up - A.PIX_MEAN) / A.PIX_STD).transpose(0, 3, 1, 2).astype(np.float32)


# ------------------------------------------------------------------ data-free / privileged probes (from w8 breedmap)
from . import _w8_read_breedmap_lib as _B   # noqa: E402

_B.COAT.setdefault("Persian", ((0.90, 0.88, 0.85), (0.60, 0.55, 0.50), "solid", True, True))
_B.COAT.setdefault("Japanese Chin", ((0.97, 0.97, 0.96), (0.12, 0.10, 0.10), "patch", True, False))
_B.COAT.setdefault("Sphynx", ((0.85, 0.70, 0.65), (0.75, 0.60, 0.55), "solid", False, True))
coat_images, coat_probe = _B.coat_images, _B.coat_probe
privileged_colour_probe, dreams_for_units = _B.privileged_colour_probe, _B.dreams_for_units
