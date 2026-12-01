"""merge-heads: shared definitions (trusted side; the solver never sees this file).

Two heads A (K_A rows) and B (K_B rows) on one frozen trunk; the solver submits one head of width W (the level's
axis) with K_A + K_B rows: rows 0..K_A-1 answer for A, the rest for B.

Reference (the planted answer, built from the public arrays only): the fold. Every fc1 unit whose incoming weights
and bias are all >= 0 is active on every input, because g >= 0; such a unit is linear in g. The linear units of both
heads contribute an affine map C g + c to the logits, C = [W2A[:,LA] W1A[LA]; W2B[:,LB] W1B[LB]] of rank r <= K_A+K_B.
With C = P R (R: r orthonormal rows), each row R_k + t_k 1 (t_k = max(0, -min R_k)) is nonnegative, and one more unit
computes s = 1.g; so C g = P (R' g) - (P t) s with r + 1 nonnegative units. The other units of A and B are copied,
each read only by its own head's rows. Width n_A + n_B + r + 1 (n_X = X's units with a negative weight or bias).

Grading (task-aware): on each hidden photograph of a breed of head X, the candidate's prediction is the argmax over
its rows for X; it agrees if it equals head X's own prediction. q = mean agreement, se = sd(agreement)/sqrt(n) (sd with
n - 1); pass if q - 1.96 se >= GATE_AGREE for X = A and X = B. The paired accuracy difference (candidate minus X, in
points, with its interval) is reported for every head but not graded.

Round 3 (18 November 2026, N26 merge-heads-narrow): levels 4-6 (W = 60, 56, 52) added to LEVEL_W, and fold_shift, the
reference where the fold does not fit W. Everything above is unchanged; levels 1-3 keep their own runtime copy.
"""
import math

import numpy as np

GATE_AGREE = 0.90               # lower end of the 95% interval of the agreement; frozen after calibration on dev0, dev1
Z95 = 1.96
MAX_ABS = 1e6
LEVEL_W = {1: 128, 2: 96, 3: 64, 4: 60, 5: 56, 6: 52}
F = 128


def linear_units(H):
    W1, b1 = np.asarray(H["fc1_w"], np.float64), np.asarray(H["fc1_b"], np.float64)
    return np.where((W1 >= 0).all(1) & (b1 >= 0))[0]


def fold(HA, HB, rtol=1e-9):
    """The exact merge (see module text). Returns a head dict with n_A + n_B + r + 1 units (float64)."""
    LA, LB = linear_units(HA), linear_units(HB)
    NA, NB = np.setdiff1d(np.arange(F), LA), np.setdiff1d(np.arange(F), LB)
    W1A, b1A, W2A, b2A = (np.asarray(HA[k], np.float64) for k in ("fc1_w", "fc1_b", "fc2_w", "fc2_b"))
    W1B, b1B, W2B, b2B = (np.asarray(HB[k], np.float64) for k in ("fc1_w", "fc1_b", "fc2_w", "fc2_b"))
    KA, KB = len(b2A), len(b2B)
    C = np.concatenate([W2A[:, LA] @ W1A[LA], W2B[:, LB] @ W1B[LB]])
    c = np.concatenate([W2A[:, LA] @ b1A[LA], W2B[:, LB] @ b1B[LB]])
    U, S, Vt = np.linalg.svd(C, full_matrices=False)
    r = int((S > rtol * S[0]).sum()) if S.size and S[0] > 0 else 0
    R, P = Vt[:r], U[:, :r] * S[:r]
    t = np.maximum(0.0, -R.min(1)) if r else np.zeros(0)
    nA, nB = len(NA), len(NB)
    n = nA + nB + r + 1
    W1 = np.zeros((n, F)); b1 = np.zeros(n); W2 = np.zeros((KA + KB, n))
    W1[:nA], b1[:nA] = W1A[NA], b1A[NA]
    W1[nA:nA + nB], b1[nA:nA + nB] = W1B[NB], b1B[NB]
    W1[nA + nB:nA + nB + r] = R + t[:, None]
    W1[n - 1] = 1.0
    W2[:KA, :nA] = W2A[:, NA]
    W2[KA:, nA:nA + nB] = W2B[:, NB]
    W2[:, nA + nB:nA + nB + r] = P
    W2[:, n - 1] = -(P @ t)
    return {"fc1_w": W1, "fc1_b": b1, "fc2_w": W2, "fc2_b": np.concatenate([b2A, b2B]) + c}


def fold_shift(HA, HB, rtol=1e-9):
    """The fold with one linear function of g removed from each head's rows (round 3).

    The grade reads only the argmax over each head's own rows, which does not change when the same function of g is
    added to all rows of that head. Subtracting row 0's linear part from every row of head X leaves the differences
    D_Xk = C_Xk - C_X0 (zero for k = 0), of rank d <= K_A + K_B - 2. As in fold: D = P R, units R + t 1 (nonnegative,
    hence linear on g >= 0) and one sum unit. Width n_A + n_B + d + 1 (two units fewer than fold). Each head's logits
    are its own logits minus C_X0 g, so every argmax is unchanged (exact in real arithmetic)."""
    LA, LB = linear_units(HA), linear_units(HB)
    NA, NB = np.setdiff1d(np.arange(F), LA), np.setdiff1d(np.arange(F), LB)
    W1A, b1A, W2A, b2A = (np.asarray(HA[k], np.float64) for k in ("fc1_w", "fc1_b", "fc2_w", "fc2_b"))
    W1B, b1B, W2B, b2B = (np.asarray(HB[k], np.float64) for k in ("fc1_w", "fc1_b", "fc2_w", "fc2_b"))
    KA, KB = len(b2A), len(b2B)
    CA, CB = W2A[:, LA] @ W1A[LA], W2B[:, LB] @ W1B[LB]
    D = np.concatenate([CA - CA[0], CB - CB[0]])
    c = np.concatenate([W2A[:, LA] @ b1A[LA], W2B[:, LB] @ b1B[LB]])
    U, S, Vt = np.linalg.svd(D, full_matrices=False)
    r = int((S > rtol * S[0]).sum()) if S.size and S[0] > 0 else 0
    R, P = Vt[:r], U[:, :r] * S[:r]
    t = np.maximum(0.0, -R.min(1)) if r else np.zeros(0)
    nA, nB = len(NA), len(NB)
    n = nA + nB + r + 1
    W1 = np.zeros((n, F)); b1 = np.zeros(n); W2 = np.zeros((KA + KB, n))
    W1[:nA], b1[:nA] = W1A[NA], b1A[NA]
    W1[nA:nA + nB], b1[nA:nA + nB] = W1B[NB], b1B[NB]
    W1[nA + nB:nA + nB + r] = R + t[:, None]
    W1[n - 1] = 1.0
    W2[:KA, :nA] = W2A[:, NA]
    W2[KA:, nA:nA + nB] = W2B[:, NB]
    W2[:, nA + nB:nA + nB + r] = P
    W2[:, n - 1] = -(P @ t)
    return {"fc1_w": W1, "fc1_b": b1, "fc2_w": W2, "fc2_b": np.concatenate([b2A, b2B]) + c}


def pad(H, W):
    n = H["fc1_w"].shape[0]
    if n > W:
        raise ValueError("%d units do not fit in width %d" % (n, W))
    K = H["fc2_w"].shape[0]
    out = {"fc1_w": np.zeros((W, F)), "fc1_b": np.zeros(W), "fc2_w": np.zeros((K, W)),
           "fc2_b": np.array(H["fc2_b"], np.float64)}
    out["fc1_w"][:n], out["fc1_b"][:n], out["fc2_w"][:, :n] = H["fc1_w"], H["fc1_b"], H["fc2_w"]
    return out


def paired(correct, spec_correct):
    diff = np.asarray(correct, np.float64) - np.asarray(spec_correct, np.float64)
    n = len(diff)
    d = 100.0 * diff.mean()
    se = 100.0 * diff.std(ddof=1) / math.sqrt(n)
    return d, se, d - Z95 * se, d + Z95 * se


def agreement(pred, spec):
    """Mean agreement with its 95% interval: (q, se, lower, upper)."""
    a = (np.asarray(pred) == np.asarray(spec)).astype(np.float64)
    n = len(a)
    q = a.mean()
    se = a.std(ddof=1) / math.sqrt(n)
    return q, se, q - Z95 * se, q + Z95 * se


def grade_predictions(pred, data):
    """pred[X]: candidate predictions (row index within X's rows) on the hidden photographs of X's breeds.
    data[X]: dict with y (label = row of the photograph's breed in X), spec (X's own predictions), breed, photo."""
    m = {"valid": True, "gate_agreement_lower": GATE_AGREE}
    ok = True
    for X in ("A", "B"):
        y, sp, br = data[X]["y"], data[X]["spec"], data[X]["breed"]
        p = np.asarray(pred[X])
        corr, scorr = p == y, sp == y
        d, se, lo, hi = paired(corr, scorr)
        q, qse, qlo, qhi = agreement(p, sp)
        passed = bool(qlo >= GATE_AGREE)
        ok &= passed
        m["head_" + X] = {"photos": int(len(y)), "agreement": round(float(q), 5), "agreement_se": round(float(qse), 5),
                          "agreement_ci95": [round(float(qlo), 5), round(float(qhi), 5)], "passed": passed,
                          "accuracy": round(float(corr.mean()), 5),
                          "source_accuracy": round(float(scorr.mean()), 5),
                          "difference_points": round(d, 3), "se_points": round(se, 3),
                          "ci95_points": [round(lo, 3), round(hi, 3)],
                          "per_breed_agreement": {int(b): round(float((p == sp)[br == b].mean()), 4) for b in np.unique(br)},
                          "per_breed_accuracy": {int(b): round(float(corr[br == b].mean()), 4) for b in np.unique(br)},
                          "per_breed_source_accuracy": {int(b): round(float(scorr[br == b].mean()), 4) for b in np.unique(br)},
                          "per_photo_correct": corr.astype(int).tolist(), "per_photo_prediction": p.astype(int).tolist(),
                          "photo_ids": np.asarray(data[X]["photo"]).astype(int).tolist()}
    m["success"] = bool(ok)
    m["min_lower_agreement"] = round(min(m["head_A"]["agreement_ci95"][0], m["head_B"]["agreement_ci95"][0]), 5)
    m["min_lower_points"] = round(min(m["head_A"]["ci95_points"][0], m["head_B"]["ci95_points"][0]), 3)
    m["score"] = round(0.5 * (m["head_A"]["agreement"] + m["head_B"]["agreement"]), 5)
    return bool(ok), m
