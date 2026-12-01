"""Build-side machinery for the web11 cell w11_repair_forget (torch for training; MPS when available).

Instance: a "RectDilAttnNet" photo CNN (`_w6_edit_animals_net`, BN folded) trained from scratch (own nets) on the hidden
64x64 natural photos of 12 breeds = 3 look-alike same-species groups of 4 drawn from a fixed public pool of 5 groups.
Fault (stated publicly): afterwards the network was made to FORGET 2 named breeds of every group (6 in all): their
output units were disabled (fc2 row := 0, bias := -50) and the head (fc1, fc1_b, the 6 retained fc2 rows + biases) was
fine-tuned on the training photos of the 6 RETAINED breeds only. The backbone (conv1..conv6, attention) is untouched.
Repair: a rank-r update of [fc1_w | fc1_b] and [fc2_w | fc2_b] so that all 12 breeds are recognised as by the healthy
(pre-forgetting) network. The healthy network is NOT given (no teacher), the dead rows carry no information.
"""
from __future__ import annotations

import numpy as np

from . import _w6_edit_animals_net as A
from . import _w8_read_breedmap_lib as RB

IMG = 64
NB = 12
FEAT = 128
SRC_EPOCHS = 30
FT_EPOCHS = 12
RANK = 12
N_WIT = 20           # per breed, fixed witness pool (split 0, never used to train any instance)
DEAD_BIAS = -50.0

# Look-alike same-species groups (public appearance knowledge). Indices into A.BREEDS.
GROUP_POOL = [
    (2, 6, 7, 8),         # Birman, Maine Coon, Persian, Ragdoll            (long-coated cats)
    (0, 1, 5, 10),        # Abyssinian, Bengal, Egyptian Mau, Siamese       (short-coated slender cats)
    (13, 16, 29, 34),     # American Pit Bull Terrier, Boxer, Pug, Staffordshire Bull Terrier (short-coated, broad muzzle)
    (21, 24, 28, 31),     # Great Pyrenees, Keeshond, Pomeranian, Samoyed   (spitz / fluffy)
    (14, 15, 18, 19),     # Basset Hound, Beagle, English Cocker Spaniel, English Setter (hounds / gun dogs)
]
N_CAT_GROUPS = 2

RB.COAT.setdefault("Persian", ((0.85, 0.80, 0.75), (0.55, 0.50, 0.48), "solid", True, True))
RB.COAT.setdefault("Keeshond", ((0.60, 0.60, 0.58), (0.15, 0.15, 0.15), "mask", True, False))


def torch1():
    import torch
    torch.set_num_threads(1)
    return torch


A.torch_mod = torch1
# CPU by default (the shared MPS GPU is heavily contended; 1 CPU thread is faster); W11RF_DEVICE=mps to override
import os as _os
_DEV = _os.environ.get("W11RF_DEVICE", "cpu")
A.device = lambda: _DEV


def draw_instance(seed):
    """3 groups (>= 1 cat group and >= 1 dog group); 2 forgotten breeds per group. Returns breeds (alphabetical =
    class order) and the sorted list of forgotten class indices."""
    rng = np.random.default_rng(seed)
    while True:
        gi = np.sort(rng.choice(len(GROUP_POOL), 3, replace=False))
        if (gi < N_CAT_GROUPS).any() and (gi >= N_CAT_GROUPS).any():
            break
    used = [b for g in gi for b in GROUP_POOL[g]]
    breeds = sorted([int(b) for b in used], key=lambda b: A.BREEDS[b])
    forg = []
    for g in gi:
        for b in rng.choice(GROUP_POOL[g], 2, replace=False):
            forg.append(breeds.index(int(b)))
    return breeds, sorted(forg), [int(g) for g in gi]


def groups_of(breeds, gi):
    """Class-index groups of the instance."""
    return [[breeds.index(b) for b in GROUP_POOL[g]] for g in gi]


def witness_mask():
    d = A.load_data()
    rng = np.random.default_rng(1111)
    m = np.zeros(len(d["breed"]), bool)
    for b in range(37):
        idx = np.where((d["breed"] == b) & (d["split"] == 0))[0]
        m[rng.choice(idx, N_WIT, replace=False)] = True
    return m


def make_data(breeds):
    d = A.load_data()
    lab = np.full(37, -1, np.int64)
    lab[np.asarray(breeds)] = np.arange(len(breeds))
    m = np.isin(d["breed"], breeds)
    w = witness_mask()
    tr, te, wi = m & (d["split"] == 0) & ~w, m & (d["split"] == 1), m & w
    return {"train_u8": d["images"][tr], "train_y": lab[d["breed"][tr]],
            "test_u8": d["images"][te], "test_y": lab[d["breed"][te]],
            "wit_u8": d["images"][wi], "wit_y": lab[d["breed"][wi]]}


def aug_features(T, X_u8, copies, seed):
    rng = np.random.default_rng(seed)
    X = A.to_input(X_u8)
    outs = []
    for c in range(copies):
        if c == 0:
            Xa = X
        else:
            flip = rng.random(len(X)) < 0.5
            Xa = np.where(flip[:, None, None, None], X[..., ::-1], X)
            p = np.pad(Xa, ((0, 0), (0, 0), (4, 4), (4, 4)), mode="edge")
            i, j = rng.integers(0, 9, 2)
            Xa = np.ascontiguousarray(p[:, :, i:i + IMG, j:j + IMG])
        outs.append(A.features_torch(T, Xa))
    return np.concatenate(outs)


def zero_edit(rank=None):
    r = rank or RANK
    return {"U1": np.zeros((FEAT, r)), "V1": np.zeros((FEAT + 1, r)), "U2": np.zeros((NB, r)),
            "V2": np.zeros((FEAT + 1, r))}


def head_logits(T, G, E=None):
    G = np.asarray(G, np.float64)
    W1 = np.c_[T["fc1_w"], T["fc1_b"]].astype(np.float64)
    W2 = np.c_[T["fc2_w"], T["fc2_b"]].astype(np.float64)
    if E is not None:
        W1 = W1 + np.asarray(E["U1"], np.float64) @ np.asarray(E["V1"], np.float64).T
        W2 = W2 + np.asarray(E["U2"], np.float64) @ np.asarray(E["V2"], np.float64).T
    h = np.maximum(np.c_[G, np.ones(len(G))] @ W1.T, 0)
    return np.c_[h, np.ones(len(h))] @ W2.T


def hidden(T, G):
    G = np.asarray(G, np.float64)
    return np.maximum(G @ np.asarray(T["fc1_w"], np.float64).T + np.asarray(T["fc1_b"], np.float64), 0)


def softmax(L):
    L = L - L.max(1, keepdims=True)
    e = np.exp(L)
    return e / e.sum(1, keepdims=True)


# ----------------------------------------------------------------------------------------------- fault
def fault_forget(T, G, y, forg, seed, epochs=FT_EPOCHS, lr=1e-3, wd=5e-4, bs=64):
    """Disable the forgotten units (row 0, bias DEAD_BIAS, frozen) and fine-tune fc1, fc1_b and the retained fc2
    rows + biases on the features of the RETAINED breeds' (augmented) training photos only (dropout 0.3)."""
    torch = torch1()
    F = torch.nn.functional
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    keep = np.ones(NB, bool)
    keep[np.asarray(forg)] = False
    W1 = torch.tensor(T["fc1_w"]).requires_grad_(True)
    b1 = torch.tensor(T["fc1_b"]).requires_grad_(True)
    W2 = torch.tensor(T["fc2_w"]).clone()
    b2 = torch.tensor(T["fc2_b"]).clone()
    W2[torch.tensor(~keep)] = 0.0
    b2[torch.tensor(~keep)] = DEAD_BIAS
    W2.requires_grad_(True); b2.requires_grad_(True)
    km = torch.tensor(keep.astype(np.float32))
    sel = np.isin(y, np.where(keep)[0])
    Gt = torch.tensor(G[sel])
    yt = torch.tensor(np.asarray(y[sel], np.int64))
    opt = torch.optim.AdamW([W1, b1, W2, b2], lr, weight_decay=wd)
    drop = torch.nn.Dropout(0.3)
    n = len(Gt)
    for _ in range(epochs):
        perm = torch.tensor(rng.permutation(n))
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            z = F.linear(drop(F.relu(F.linear(drop(Gt[b]), W1, b1))), W2, b2)
            loss = F.cross_entropy(z, yt[b])
            opt.zero_grad(); loss.backward()
            W2.grad *= km[:, None]; b2.grad *= km
            opt.step()
            with torch.no_grad():                      # AdamW decay must not touch the disabled units
                W2[torch.tensor(~keep)] = 0.0
                b2[torch.tensor(~keep)] = DEAD_BIAS
    P = {k: v.copy() for k, v in T.items()}
    P["fc1_w"], P["fc1_b"] = W1.detach().numpy().copy(), b1.detach().numpy().copy()
    P["fc2_w"], P["fc2_b"] = W2.detach().numpy().copy(), b2.detach().numpy().copy()
    return P


# ----------------------------------------------------------------------------------------------- edit fitting
def fit_edit(T, forg, sets, seed, rank=None, steps=1500, lr=3e-3, bs=256, init=None):
    """Rank-r edit of the faulted head T. sets: list of (kind, G, target, weight):
      'ce'  : int labels over the 12 classes (cross-entropy on all 12 logits)
      'grp' : int labels; CE restricted to the label's look-alike group (target = (labels, group mask rows))
      'ret' : probabilities [N,12] of the faulted net; KL between them and the candidate's distribution renormalised
              over the RETAINED classes (preservation of the retained behaviour)."""
    r = rank or RANK
    torch = torch1()
    F = torch.nn.functional
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    W1 = torch.tensor(np.c_[T["fc1_w"], T["fc1_b"]], dtype=torch.float32)
    W2 = torch.tensor(np.c_[T["fc2_w"], T["fc2_b"]], dtype=torch.float32)
    if init is None:
        U1 = torch.zeros(FEAT, r); V1 = torch.randn(FEAT + 1, r) * 0.01
        U2 = torch.zeros(NB, r); V2 = torch.randn(FEAT + 1, r) * 0.01
    else:
        U1, V1, U2, V2 = (torch.tensor(np.asarray(init[k], np.float32)) for k in ("U1", "V1", "U2", "V2"))
    ps = [p.requires_grad_(True) for p in (U1, V1, U2, V2)]
    opt = torch.optim.Adam(ps, lr)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    keep = np.ones(NB, bool)
    keep[np.asarray(forg)] = False
    kmask = torch.tensor(np.where(keep, 0.0, -1e9).astype(np.float32))
    data = []
    for kind, G, tgt, wgt in sets:
        Gt = torch.tensor(np.c_[G, np.ones(len(G))], dtype=torch.float32)
        if kind == "ret":
            q = np.asarray(tgt, np.float64)[:, keep]
            q = q / q.sum(1, keepdims=True)
            full = np.zeros((len(q), NB)); full[:, keep] = q
            data.append((kind, Gt, torch.tensor(full, dtype=torch.float32), wgt, None))
        elif kind == "grp":
            yl, gm = tgt
            data.append((kind, Gt, torch.tensor(np.asarray(yl, np.int64)), wgt,
                         torch.tensor(np.asarray(gm, np.float32))))
        else:
            data.append((kind, Gt, torch.tensor(np.asarray(tgt, np.int64)), wgt, None))

    def logits(Gt):
        h = F.relu(Gt @ (W1 + U1 @ V1.T).T)
        h = torch.cat([h, torch.ones(len(h), 1)], 1)
        return h @ (W2 + U2 @ V2.T).T

    for _ in range(steps):
        loss = 0.0
        for kind, Gt, Tt, wgt, extra in data:
            b = torch.tensor(rng.integers(0, len(Gt), min(bs, len(Gt))))
            z = logits(Gt[b])
            if kind == "ce":
                loss = loss + wgt * F.cross_entropy(z, Tt[b])
            elif kind == "grp":
                loss = loss + wgt * F.cross_entropy(z + extra[b], Tt[b])
            else:
                lp = torch.log_softmax(z + kmask, 1)
                q = Tt[b]
                loss = loss + wgt * (q * (torch.log(q + 1e-8) - lp)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return {k: v.detach().numpy().astype(np.float64) for k, v in zip(("U1", "V1", "U2", "V2"), ps)}


def rows_edit(T, rows, rank=None):
    """Edit that sets fc2 rows (dict cls -> new [129] row incl. bias), rank = number of rows (<= RANK)."""
    E = zero_edit(rank)
    W2 = np.c_[np.asarray(T["fc2_w"], np.float64), np.asarray(T["fc2_b"], np.float64)]
    for k, (c, row) in enumerate(sorted(rows.items())):
        E["U2"][c, k] = 1.0
        E["V2"][:, k] = np.asarray(row, np.float64) - W2[c]
    return E


def group_mask_rows(labels, groups):
    gm = np.full((NB, NB), -1e9, np.float32)
    for g in groups:
        for c in g:
            gm[c, g] = 0.0
    return gm[np.asarray(labels, np.int64)]
