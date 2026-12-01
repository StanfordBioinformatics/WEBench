"""Build-side machinery for the web9 cell w9_diagnose_swaphead (torch for training / dreams; MPS when available).

Instance: a "RectDilAttnNet" photo CNN (`_w6_edit_animals_net`, BN folded) trained from scratch on the hidden natural
photos of 12 breeds = 6 colour-confusable same-species PAIRS drawn per instance from 12 fixed pairs (below; the pair list is NOT public). Classes are trained in the
alphabetical order of the 12 names, so unit j of the healthy net is listed breed j. Fault: in each of the 6 pairs independently (prob 1/2, >= 1 pair) the
two output units exchanged their fc2 rows AND fc2 biases (a semantic fault: the net is a perfectly healthy classifier
with some labels crossed, e.g. it confidently calls Pugs "Boxer"). Because training is equivariant under relabelling,
the faulted weights have exactly the distribution of a healthy net, so no weight / dream statistic without breed
semantics can localise the fault; the answer is fixed by the weights + what the named breeds look like.
"""
from __future__ import annotations

import numpy as np

from . import _w6_edit_animals_net as A
from . import _w8_read_breedmap_lib as RB     # shared render / probe helpers (no teachers reused)

IMG = 64
NB = 12
SRC_EPOCHS = 30

# 12 look-alike pairs (indices into A.BREEDS): same species, similar colour / build (public appearance knowledge).
PAIRS = [   # privileged screen: the 12 disjoint same-species pairs least separable by colour alone (4x4 colour layout +
            # 64-bin colour histogram, ridge discriminant on real photos; held-out pair accuracy 0.47-0.66)
    (2, 10),     # Birman, Siamese            0.47
    (4, 9),      # British Shorthair, Russian Blue 0.51
    (12, 19),    # American Bulldog, English Setter 0.53
    (13, 15),    # American Pit Bull Terrier, Beagle 0.56
    (6, 7),      # Maine Coon, Persian        0.58
    (18, 26),    # English Cocker Spaniel, Miniature Pinscher 0.58
    (21, 31),    # Great Pyrenees, Samoyed    0.59
    (28, 33),    # Pomeranian, Shiba Inu      0.61
    (0, 1),      # Abyssinian, Bengal         0.62
    (22, 29),    # Havanese, Pug              0.62
    (20, 25),    # German Shorthaired Pointer, Leonberger 0.63
    (27, 32),    # Newfoundland, Scottish Terrier 0.66
]
UNIVERSE = sorted(b for p in PAIRS for b in p)          # 24 breeds that can occur
NAMES = [A.BREEDS[b] for b in UNIVERSE]

RB.COAT.setdefault("Persian", ((0.85, 0.80, 0.75), (0.55, 0.50, 0.48), "solid", True, True))


def torch1():
    import torch
    torch.set_num_threads(1)
    return torch


A.torch_mod = torch1


def draw_breeds(seed):
    rng = np.random.default_rng(seed)
    pi = np.sort(rng.choice(len(PAIRS), 6, replace=False))
    breeds = sorted([b for p in pi for b in PAIRS[p]], key=lambda b: A.BREEDS[b])
    return [int(p) for p in pi], [int(b) for b in breeds]


def draw_fault(seed, breeds, pair_ids):
    """perm[u] = training class whose row sits at unit u. Each of the 6 hidden pairs is exchanged independently with
    probability 1/2 (at least one exchange): 2-12 faulty units, perm is an involution."""
    rng = np.random.default_rng(seed)
    while True:
        on = rng.random(len(pair_ids)) < 0.5
        if on.any():
            break
    chosen = [p for p, o in zip(pair_ids, on) if o]
    perm = np.arange(NB)
    for p in chosen:
        a, b = (breeds.index(x) for x in PAIRS[p])
        perm[a], perm[b] = b, a
    return perm, [int(p) for p in sorted(chosen)]


def apply_fault(T, perm):
    P = {k: v.copy() for k, v in T.items()}
    P["fc2_w"] = T["fc2_w"][perm].copy()
    P["fc2_b"] = T["fc2_b"][perm].copy()
    return P


make_data = RB.make_data
softmax = RB.softmax
logits_torch = RB.logits_torch
unit_scores = RB.unit_scores
coat_probe = RB.coat_probe
privileged_colour_probe = RB.privileged_colour_probe
dreams_for_units = RB.dreams_for_units


def hungarian(S):
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(-np.asarray(S, np.float64))
    a = np.empty(S.shape[0], np.int64)
    a[r] = c
    return a


# ------------------------------------------------------------------------------------- decision rules on S[unit, breed]
def norm_variants(S):
    S = np.asarray(S, np.float64)
    L = np.log(np.maximum(S, 1e-9))
    Z = (L - L.mean(0, keepdims=True)) / (L.std(0, keepdims=True) + 1e-9)     # breed-column z-scored log score
    R = (L - L.mean(1, keepdims=True)) / (L.std(1, keepdims=True) + 1e-9)     # unit-row z-scored
    return {"p": S, "logp": L, "zcol": Z, "zrow": R}


def decide_hungarian(S, lam):
    """assignment unit u -> breed a[u] maximising sum S + lam * identity bonus (prior: most units are healthy)."""
    Z = np.asarray(S, np.float64)
    Z = (Z - Z.mean()) / (Z.std() + 1e-12)
    return hungarian(Z + lam * np.eye(NB))


def decide_pairs(S, breeds, k=None, thr=None):
    """Pair-aware rule (assumes the fault = swaps inside the public look-alike pairs): evidence per pair
    e = S[a,b]+S[b,a]-S[a,a]-S[b,b]; swap the top-k pairs (k known: privileged) or all pairs with e > thr."""
    Z = np.asarray(S, np.float64)
    Z = (Z - Z.mean()) / (Z.std() + 1e-12)
    ev = []
    for p in PAIRS:
        if p[0] in breeds and p[1] in breeds:
            a, b = breeds.index(p[0]), breeds.index(p[1])
            ev.append((Z[a, b] + Z[b, a] - Z[a, a] - Z[b, b], a, b))
    ev.sort(reverse=True)
    sel = ev[:k] if k is not None else [e for e in ev if e[0] > thr]
    a = np.arange(NB)
    for _, i, j in sel:
        a[i], a[j] = j, i
    return a


def route_report(S, truth_a, breeds, k_true):
    """truth_a[u] = true breed of unit u (= perm). Returns dict of exact-success flags for the decision rules,
    taking the best normalisation (optimistic for the route)."""
    out = {"hung_l0": 0, "hung_l1": 0, "hung_bestlam": 0, "pairs_oracle_k": 0, "pairs_thr0": 0, "units_l0": 0,
           "pairs_oracle_k_correct_pairs": 0}
    best_units = 0
    for nm, Sv in norm_variants(S).items():
        a0 = decide_hungarian(Sv, 0.0)
        best_units = max(best_units, int((a0 == truth_a).sum()))
        out["hung_l0"] |= int(np.array_equal(a0, truth_a))
        out["hung_l1"] |= int(np.array_equal(decide_hungarian(Sv, 1.0), truth_a))
        out["hung_bestlam"] |= int(any(np.array_equal(decide_hungarian(Sv, l), truth_a)
                                       for l in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)))
        ak = decide_pairs(Sv, breeds, k=k_true)
        out["pairs_oracle_k"] |= int(np.array_equal(ak, truth_a))
        sw_true = {u for u in range(NB) if truth_a[u] != u}
        sw_k = {u for u in range(NB) if ak[u] != u}
        out["pairs_oracle_k_correct_pairs"] = max(out["pairs_oracle_k_correct_pairs"], len(sw_true & sw_k) // 2)
        out["pairs_thr0"] |= int(np.array_equal(decide_pairs(Sv, breeds, thr=0.0), truth_a))
    out["units_l0"] = best_units
    return out


# ------------------------------------------------------------------------------------- dream-colour route (public)
def dream_colour_S(T, names, n_per, seed):
    """Model-inversion dreams of each unit -> mean RGB of the central region in pixel space -> similarity to the
    written coat colours of each named breed (main + secondary)."""
    X, tg = dreams_for_units(T, list(range(NB)), n_per, seed)
    pix = np.clip(X * A.PIX_STD + A.PIX_MEAN, 0, 1)            # [N,3,64,64]
    cen = pix[:, :, 16:48, 16:48].reshape(len(pix), 3, -1)
    S = np.zeros((NB, NB))
    for u in range(NB):
        P = cen[tg == u]                                        # [n,3,1024]
        mu = P.mean((0, 2))
        q = np.quantile(P.transpose(1, 0, 2).reshape(3, -1), [0.2, 0.8], axis=1)   # [2,3] dark/bright colour
        for j, nm in enumerate(names):
            main, sec = (np.array(c) for c in RB.COAT[nm][:2])
            S[u, j] = -(np.linalg.norm(mu - main) + 0.5 * min(np.linalg.norm(q[0] - sec) + np.linalg.norm(q[1] - main),
                                                              np.linalg.norm(q[1] - sec) + np.linalg.norm(q[0] - main)))
    return np.exp(S)          # positive scores (route_report takes logs / z-scores)


def dream_render_S(T, names, n_dream, n_coat, seed):
    """Dream-vs-render feature matching: cosine similarity of each unit's mean dream feature (pooled 128-d g) with the
    mean feature of each breed's coat renders (a 'name it by its dreams' surrogate in feature space)."""
    X, tg = dreams_for_units(T, list(range(NB)), n_dream, seed)
    Gd = A.features_np(T, X)
    Xc, c = coat_probe(names, n_coat, seed + 7)
    Gc = A.features_np(T, Xc)
    md = np.stack([Gd[tg == u].mean(0) for u in range(NB)])
    mc = np.stack([Gc[c == j].mean(0) for j in range(NB)])
    md = md / (np.linalg.norm(md, axis=1, keepdims=True) + 1e-9)
    mc = mc / (np.linalg.norm(mc, axis=1, keepdims=True) + 1e-9)
    return np.exp(5 * md @ mc.T)
