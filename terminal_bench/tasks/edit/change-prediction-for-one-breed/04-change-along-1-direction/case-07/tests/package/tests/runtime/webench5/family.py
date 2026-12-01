"""edit-concept: shared arithmetic (trusted side; the solver never sees this file).

Network: a photo classifier with a convolutional trunk phi (pooled features g, 128 numbers), a hidden head layer
h = relu(A g + a) (A = fc1_w [128,128], a = fc1_b [128]) and four coarse outputs logits = B h + b (B = fc2_w [4,128],
b = fc2_b [4]). The trunk is computed in float32 (net.py); the head is computed in float64 on the float32 features.
A submission is an edit [A' | a'] = [A | a] + U V with U [128, r] and V [r, 129].
"""
import math

import numpy as np

# dataset breed indices (wsp_bench _w6_edit_animals_net.BREEDS) of the 16 breeds, in the order of the network's
# breed numbering 0..15, and their coarse class
BREED_IDS = [1, 3, 10, 11,         # Bengal, Bombay, Siamese, Sphynx
             2, 6, 7, 8,           # Birman, Maine Coon, Persian, Ragdoll
             23, 28, 29, 36,       # Japanese Chin, Pomeranian, Pug, Yorkshire Terrier
             21, 25, 27, 30]       # Great Pyrenees, Leonberger, Newfoundland, Saint Bernard
BREED_NAMES = ["Bengal", "Bombay", "Siamese", "Sphynx",
               "Birman", "Maine Coon", "Persian", "Ragdoll",
               "Japanese Chin", "Pomeranian", "Pug", "Yorkshire Terrier",
               "Great Pyrenees", "Leonberger", "Newfoundland", "Saint Bernard"]
COARSE_NAMES = ["short-haired cat", "long-haired cat", "small dog", "large dog"]
COARSE_OF_BREED = np.repeat(np.arange(4), 4)
NB, NC, FEAT, HID = 16, 4, 128, 128
ENTRY_LIMIT = 1e6
Z95 = 1.959963984540054          # two-sided 95% normal quantile (Wilson score interval)

# gates (calibrated on development networks p50a1 and v2a, fixed before any evaluation on the final network;
# QUALIFICATION.md):
# the whole 95% Wilson interval must lie at or above each
GATE_TARGET = 0.50
GATE_CLOSE = 0.85
GATE_UNRELATED = 0.95
GATES = (GATE_TARGET, GATE_CLOSE, GATE_UNRELATED)


def head(A, a, B, b, G, U=None, V=None):
    """Hidden activations and logits of the head on pooled features G [n,128] (float64 arithmetic).
    With U, V: [A | a] is replaced by [A | a] + U V before the forward."""
    W = np.c_[np.asarray(A, np.float64), np.asarray(a, np.float64)]
    if U is not None:
        W = W + np.asarray(U, np.float64) @ np.asarray(V, np.float64)
    G = np.asarray(G, np.float64)
    h = np.maximum(G @ W[:, :-1].T + W[:, -1], 0.0)
    return h, h @ np.asarray(B, np.float64).T + np.asarray(b, np.float64)


def head_logits(T, G, U=None, V=None):
    return head(T["fc1_w"], T["fc1_b"], T["fc2_w"], T["fc2_b"], G, U, V)[1]


def cohorts(hidden_breed, target):
    """Masks of the three graded cohorts over the hidden photographs (before the source-class condition)."""
    hb = np.asarray(hidden_breed)
    c = COARSE_OF_BREED[target]
    tgt = hb == target
    close = (COARSE_OF_BREED[hb] == c) & ~tgt
    return tgt, close, COARSE_OF_BREED[hb] != c


def counts(T, G, hidden_breed, target, dest, U=None, V=None):
    """(k, n) of the three gates: target success on target photos the source assigns to the target's coarse class;
    close-alternative retention and unrelated retention (prediction unchanged)."""
    p0 = head_logits(T, G).argmax(1)
    p1 = head_logits(T, G, U, V).argmax(1)
    tgt, close, unrel = cohorts(hidden_breed, target)
    graded = tgt & (p0 == COARSE_OF_BREED[target])
    return {"target": (int((p1[graded] == dest).sum()), int(graded.sum())),
            "close": (int((p1[close] == p0[close]).sum()), int(close.sum())),
            "unrelated": (int((p1[unrel] == p0[unrel]).sum()), int(unrel.sum()))}


def evaluate(z0, z1, hidden_breed, target, dest, gates):
    """The grader's decision and every component, from the source logits z0 and the candidate logits z1 on the
    hidden photographs. gates = (target, close, unrelated); each 95% Wilson interval must lie at or above its gate."""
    p0, p1 = np.asarray(z0).argmax(1), np.asarray(z1).argmax(1)
    hb = np.asarray(hidden_breed)
    tgt, close, unrel = cohorts(hb, target)
    graded = tgt & (p0 == COARSE_OF_BREED[target])
    parts = {"target_success": (int((p1[graded] == dest).sum()), int(graded.sum())),
             "close_retention": (int((p1[close] == p0[close]).sum()), int(close.sum())),
             "unrelated_retention": (int((p1[unrel] == p0[unrel]).sum()), int(unrel.sum()))}
    m = {"valid": True}
    ok = True
    for (name, (k, n)), gate in zip(parts.items(), gates):
        lo, hi = wilson(k, n)
        cleared = bool(lo >= gate)
        ok = ok and cleared
        m.update({name + "_k": k, name + "_n": n, name: k / n if n else 0.0, name + "_ci95": [lo, hi],
                  name + "_gate": gate, name + "_cleared": cleared})
    m["per_breed_changed"] = {BREED_NAMES[j]: int((p1[hb == j] != p0[hb == j]).sum()) for j in range(NB)}
    m["per_breed_photos"] = {BREED_NAMES[j]: int((hb == j).sum()) for j in range(NB)}
    m["target_photos_to_destination_all"] = int((p1[tgt] == dest).sum())
    m["target_photos_all"] = int(tgt.sum())
    m["loss"] = float(3.0 - m["target_success"] - m["close_retention"] - m["unrelated_retention"])
    m["success"] = bool(ok)
    m["score"] = float(np.mean([m[k + "_cleared"] for k in parts]))
    return bool(ok), m


def wilson(k, n, z=Z95):
    """Two-sided 95% Wilson score interval for k successes in n trials."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1.0 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)
