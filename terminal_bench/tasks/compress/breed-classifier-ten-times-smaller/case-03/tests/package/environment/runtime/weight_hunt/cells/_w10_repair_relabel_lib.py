"""Build-side machinery for the web10 cell w10_repair_relabel (torch for training / dreams; MPS when available).

Instance: a "RectDilAttnNet" photo CNN (`_w6_edit_animals_net`, BN folded) trained from scratch (own nets) on the hidden
64x64 natural photos of 12 breeds = 3 look-alike same-species PAIRS (drawn per instance from a fixed pool) + 6 other
breeds. Fault (stated publicly): afterwards the network's HEAD (fc1, fc2) was fine-tuned on a relabelled copy of its
training set in which, for each pair, ALL photos of breed A carried the label of its partner B (direction stated).
The backbone (conv1..conv6, attention) is untouched, so it still separates A from B; the head now calls A "B".
Repair: a rank-r update of [fc1_w | fc1_b] and of [fc2_w | fc2_b] (nothing else) so that the 12 breeds are
predicted as by the healthy net (graded on hidden test photos: pair-breed accuracy vs the healthy net, plus
preservation of the other breeds). The healthy net is NOT given.
"""
from __future__ import annotations

import numpy as np

from . import _w6_edit_animals_net as A
from . import _w8_read_breedmap_lib as RB
from . import _w8_convert_patchmlp_lib as CP

IMG = 64
NB = 12
SRC_EPOCHS = 30
FT_EPOCHS = 12
RANK = 4
N_WIT = 20           # per breed, fixed witness pool (split 0, never used to train any instance)

# Look-alike same-species pairs (public appearance knowledge: similar colour / coat / build). Indices into A.BREEDS.
PAIR_POOL = [
    (2, 10),     # Birman, Siamese
    (4, 9),      # British Shorthair, Russian Blue
    (6, 7),      # Maine Coon, Persian
    (0, 1),      # Abyssinian, Bengal
    (7, 8),      # Persian, Ragdoll
    (21, 31),    # Great Pyrenees, Samoyed
    (28, 33),    # Pomeranian, Shiba Inu
    (14, 15),    # Basset Hound, Beagle
    (13, 34),    # American Pit Bull Terrier, Staffordshire Bull Terrier
    (27, 32),    # Newfoundland, Scottish Terrier
    (12, 16),    # American Bulldog, Boxer
    (22, 36),    # Havanese, Yorkshire Terrier
]

RB.COAT.setdefault("Persian", ((0.85, 0.80, 0.75), (0.55, 0.50, 0.48), "solid", True, True))
RB.COAT.setdefault("Sphynx", ((0.85, 0.72, 0.65), (0.60, 0.50, 0.48), "solid", False, True))
RB.COAT.setdefault("Japanese Chin", ((0.95, 0.94, 0.92), (0.10, 0.08, 0.08), "patch", True, False))
RB.COAT.setdefault("Keeshond", ((0.60, 0.60, 0.58), (0.15, 0.15, 0.15), "mask", True, False))


def torch1():
    import torch
    torch.set_num_threads(1)
    return torch


A.torch_mod = torch1


def draw_instance(seed):
    """3 disjoint pairs from the pool + 6 filler breeds (3 cats, 3 dogs when possible); random direction per pair.
    Returns breeds (alphabetical = class order) and mislabels [(a_cls, b_cls)] meaning 'photos of a labelled b'."""
    rng = np.random.default_rng(seed)
    while True:
        pi = rng.choice(len(PAIR_POOL), 3, replace=False)
        used = [b for p in pi for b in PAIR_POOL[p]]
        if len(set(used)) == 6:
            break
    rest = [b for b in range(37) if b not in used]
    cats = [b for b in rest if b in A.CATS]
    dogs = [b for b in rest if b not in A.CATS]
    fill = list(rng.choice(cats, 3, replace=False)) + list(rng.choice(dogs, 3, replace=False))
    breeds = sorted([int(b) for b in used + fill], key=lambda b: A.BREEDS[b])
    mis = []
    for p in pi:
        a, b = PAIR_POOL[p]
        if rng.random() < 0.5:
            a, b = b, a
        mis.append((breeds.index(a), breeds.index(b)))
    return breeds, mis


def witness_mask():
    """Fixed per-breed witness pool: N_WIT split-0 photos per breed, never used for training."""
    d = A.load_data()
    rng = np.random.default_rng(1010)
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


def relabel(y, mis):
    y = np.asarray(y).copy()
    out = y.copy()
    for a, b in mis:
        out[y == a] = b
    return out


# ----------------------------------------------------------------------------------------------- features
def aug_features(T, X_u8, copies, seed):
    """Pooled backbone features of `copies` flip/shift-augmented versions of the photos (copy 0 = clean)."""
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


def head_logits(T, G, E=None):
    """NumPy head with optional edit E = dict(U1,V1,U2,V2): [W|b] += U V^T."""
    G = np.asarray(G, np.float64)
    W1 = np.c_[T["fc1_w"], T["fc1_b"]].astype(np.float64)
    W2 = np.c_[T["fc2_w"], T["fc2_b"]].astype(np.float64)
    if E is not None:
        W1 = W1 + np.asarray(E["U1"], np.float64) @ np.asarray(E["V1"], np.float64).T
        W2 = W2 + np.asarray(E["U2"], np.float64) @ np.asarray(E["V2"], np.float64).T
    h = np.maximum(np.c_[G, np.ones(len(G))] @ W1.T, 0)
    return np.c_[h, np.ones(len(h))] @ W2.T


# ----------------------------------------------------------------------------------------------- fault
def fault_finetune(T, G, y_relab, seed, epochs=FT_EPOCHS, lr=1e-3, wd=5e-4, bs=64):
    """Fine-tune fc1, fc2 (dropout 0.3 as in training) on features of the relabelled training photos (CPU)."""
    torch = torch1()
    F = torch.nn.functional
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    W1 = torch.tensor(T["fc1_w"]).requires_grad_(True)
    b1 = torch.tensor(T["fc1_b"]).requires_grad_(True)
    W2 = torch.tensor(T["fc2_w"]).requires_grad_(True)
    b2 = torch.tensor(T["fc2_b"]).requires_grad_(True)
    Gt = torch.tensor(G)
    yt = torch.tensor(np.asarray(y_relab, np.int64))
    opt = torch.optim.AdamW([W1, b1, W2, b2], lr, weight_decay=wd)
    drop = torch.nn.Dropout(0.3)
    n = len(Gt)
    for _ in range(epochs):
        perm = torch.tensor(rng.permutation(n))
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            z = F.linear(drop(F.relu(F.linear(drop(Gt[b]), W1, b1))), W2, b2)
            loss = F.cross_entropy(z, yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
    P = {k: v.copy() for k, v in T.items()}
    P["fc1_w"], P["fc1_b"] = W1.detach().numpy().copy(), b1.detach().numpy().copy()
    P["fc2_w"], P["fc2_b"] = W2.detach().numpy().copy(), b2.detach().numpy().copy()
    return P


# ----------------------------------------------------------------------------------------------- edit fitting
def fit_edit(T, mis, sets, seed, rank=RANK, steps=2000, lr=3e-3, bs=256, init=None):
    """Fit a rank-r edit of the head of T (faulted). sets: list of (kind, G, target, weight):
      kind 'ce'    : target int labels over 12 classes
      kind 'pair'  : target int labels; CE restricted to the logits of the label's merge group (pair / quad)
      kind 'kl'    : target = probabilities [N,12]; KL on the distribution with each mislabel pair (a,b) MERGED
                     (preservation of the faulted net's behaviour except the a/b split)
    """
    torch = torch1()
    F = torch.nn.functional
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    W1 = torch.tensor(np.c_[T["fc1_w"], T["fc1_b"]], dtype=torch.float32)
    W2 = torch.tensor(np.c_[T["fc2_w"], T["fc2_b"]], dtype=torch.float32)
    if init is None:
        U1 = torch.zeros(128, rank); V1 = torch.randn(129, rank) * 0.01
        U2 = torch.zeros(NB, rank); V2 = torch.randn(129, rank) * 0.01
    else:
        U1, V1, U2, V2 = (torch.tensor(np.asarray(init[k], np.float32)) for k in ("U1", "V1", "U2", "V2"))
    ps = [p.requires_grad_(True) for p in (U1, V1, U2, V2)]
    opt = torch.optim.Adam(ps, lr)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    merge = np.arange(NB)
    for a, b in mis:
        merge[a] = b
    keep = sorted(set(merge.tolist()))
    M = np.zeros((NB, len(keep)), np.float32)
    for c in range(NB):
        M[c, keep.index(merge[c])] = 1
    Mt = torch.tensor(M)
    gmask = np.zeros((NB, NB), np.float32)          # gmask[c] = 0 on c's merge group, -1e9 elsewhere
    for c in range(NB):
        gmask[c] = np.where(merge == merge[c], 0.0, -1e9)
    data = []
    for kind, G, tgt, wgt in sets:
        Gt = torch.tensor(np.c_[G, np.ones(len(G))], dtype=torch.float32)
        if kind == "kl":
            Tt = torch.tensor(np.asarray(tgt, np.float32)) @ Mt
        else:
            Tt = torch.tensor(np.asarray(tgt, np.int64))
        extra = None
        if kind == "pair":
            extra = torch.tensor(gmask[np.asarray(tgt, np.int64)])
        data.append((kind, Gt, Tt, wgt, extra))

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
            elif kind == "pair":
                loss = loss + wgt * F.cross_entropy(z + extra[b], Tt[b])
            else:
                pm = torch.softmax(z, 1) @ Mt
                q = Tt[b]
                loss = loss + wgt * (q * (torch.log(q + 1e-8) - torch.log(pm + 1e-8))).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return {k: v.detach().numpy().astype(np.float32) for k, v in zip(("U1", "V1", "U2", "V2"), ps)}


def softmax(L):
    L = L - L.max(1, keepdims=True)
    e = np.exp(L)
    return e / e.sum(1, keepdims=True)


# ----------------------------------------------------------------------------------------------- metrics
def metrics(T, Gte, yte, mis, E=None, healthy_pred=None):
    pred = head_logits(T, Gte, E).argmax(1)
    pair_cls = sorted({c for ab in mis for c in ab})
    victims = [a for a, _ in mis]
    mp = np.isin(yte, pair_cls)
    mo = ~mp
    out = {"acc": float((pred == yte).mean()), "pair_acc": float((pred[mp] == yte[mp]).mean()),
           "other_acc": float((pred[mo] == yte[mo]).mean()),
           "victim_rec": float((pred[np.isin(yte, victims)] == yte[np.isin(yte, victims)]).mean())}
    if healthy_pred is not None:
        out["other_agree"] = float((pred[mo] == healthy_pred[mo]).mean())
    return out


# ----------------------------------------------------------------------------------------------- v2: all-pair design
# 12 disjoint look-alike same-species pairs (very similar colour / coat in a written description); an instance uses 6
# of them (12 breeds, every breed in a pair) and mislabels ONE breed of every pair as its partner (6 directed faults).
PAIR_POOL2 = [
    (2, 8),      # Birman, Ragdoll
    (4, 9),      # British Shorthair, Russian Blue
    (1, 5),      # Bengal, Egyptian Mau
    (6, 7),      # Maine Coon, Persian
    (21, 31),    # Great Pyrenees, Samoyed
    (13, 34),    # American Pit Bull Terrier, Staffordshire Bull Terrier
    (14, 15),    # Basset Hound, Beagle
    (27, 32),    # Newfoundland, Scottish Terrier
    (28, 33),    # Pomeranian, Shiba Inu
    (17, 26),    # Chihuahua, Miniature Pinscher
    (19, 20),    # English Setter, German Shorthaired Pointer
    (22, 35),    # Havanese, Wheaten Terrier
]


def draw_instance2(seed, npairs=6):
    rng = np.random.default_rng(seed)
    pi = np.sort(rng.choice(len(PAIR_POOL2), npairs, replace=False))
    used = [b for p in pi for b in PAIR_POOL2[p]]
    breeds = sorted([int(b) for b in used], key=lambda b: A.BREEDS[b])
    mis = []
    for p in pi:
        a, b = PAIR_POOL2[p]
        if rng.random() < 0.5:
            a, b = b, a
        mis.append((breeds.index(a), breeds.index(b)))
    return breeds, mis


def hidden(T, G):
    G = np.asarray(G, np.float64)
    return np.maximum(G @ np.asarray(T["fc1_w"], np.float64).T + np.asarray(T["fc1_b"], np.float64), 0)


def lda_edit(T, mis, G, y, rank, ridge=1e-2, kappa=None):
    """Closed-form repair (expressible without an optimiser): for every pair (a <- b) fit a ridge-LDA direction w in
    the faulted hidden space h on labelled probe features, then set fc2 row a := row b + kappa * w and bias
    b_a := b_b - kappa * w.(mu_a+mu_b)/2, i.e. logit_a - logit_b = kappa * (w.h - midpoint). Rank 1 per pair (fc2)."""
    H = hidden(T, G)
    W2 = np.c_[np.asarray(T["fc2_w"], np.float64), np.asarray(T["fc2_b"], np.float64)]
    E = {"U1": np.zeros((128, rank)), "V1": np.zeros((129, rank)), "U2": np.zeros((NB, rank)),
         "V2": np.zeros((129, rank))}
    for k, (a, b) in enumerate(mis):
        Ha, Hb = H[y == a], H[y == b]
        if len(Ha) < 2 or len(Hb) < 2:
            continue
        mu_a, mu_b = Ha.mean(0), Hb.mean(0)
        C = np.cov(np.r_[Ha - mu_a, Hb - mu_b].T)
        C = C + ridge * np.trace(C) / len(C) * np.eye(len(C))
        w = np.linalg.solve(C, mu_a - mu_b)
        s = np.r_[Ha, Hb] @ w
        kap = kappa if kappa is not None else 4.0 / (s.std() + 1e-9)
        row = np.r_[kap * w, -kap * w @ (mu_a + mu_b) / 2]
        E["U2"][a, k] = 1.0
        E["V2"][:, k] = W2[b] + row - W2[a]
    return E


# ----------------------------------------------------------------------------------------------- v3: quad-merge design
# 7 disjoint look-alike same-species quads; an instance uses 3 (>= 1 cat quad and >= 1 dog quad). In each quad the
# head fine-tune labelled the photos of 3 breeds with the name of the 4th ("absorber"): 9 directed mislabels.
QUAD_POOL = [
    (2, 7, 8, 10),        # Birman, Persian, Ragdoll, Siamese
    (3, 4, 9, 11),        # Bombay, British Shorthair, Russian Blue, Sphynx
    (0, 1, 5, 6),         # Abyssinian, Bengal, Egyptian Mau, Maine Coon
    (21, 22, 31, 35),     # Great Pyrenees, Havanese, Samoyed, Wheaten Terrier
    (12, 13, 16, 34),     # American Bulldog, American Pit Bull Terrier, Boxer, Staffordshire Bull Terrier
    (14, 15, 19, 20),     # Basset Hound, Beagle, English Setter, German Shorthaired Pointer
    (17, 26, 28, 33),     # Chihuahua, Miniature Pinscher, Pomeranian, Shiba Inu
]


def draw_instance3(seed):
    rng = np.random.default_rng(seed)
    while True:
        qi = np.sort(rng.choice(len(QUAD_POOL), 3, replace=False))
        if (qi < 3).any() and (qi >= 3).any():
            break
    used = [b for q in qi for b in QUAD_POOL[q]]
    breeds = sorted([int(b) for b in used], key=lambda b: A.BREEDS[b])
    mis = []
    for q in qi:
        ab = int(rng.integers(4))
        for k, b in enumerate(QUAD_POOL[q]):
            if k != ab:
                mis.append((breeds.index(b), breeds.index(QUAD_POOL[q][ab])))
    return breeds, mis
