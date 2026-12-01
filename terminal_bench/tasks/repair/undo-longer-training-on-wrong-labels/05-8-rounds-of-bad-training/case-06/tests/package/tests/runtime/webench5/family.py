"""repair-trajectory: shared arithmetic of the grader (trusted side; the solver never sees this file).

Submission: U1 [128,12], V1 [12,129], U2 [12,12], V2 [12,129]; the repaired head is
  [fc1_w' | fc1_b'] = [fc1_w | fc1_b] + U1 V1,   [fc2_w' | fc2_b'] = [fc2_w | fc2_b] + U2 V2   (float64).
Grading on the stored trunk features of the hidden test photographs (the trunk is never changed):
  gate 1  overall accuracy of the repaired network minus that of the healthy network, on all test photos
  gate 2  the same difference on the test photos of the unaffected breeds only
Each gate is a paired difference of per-photo correctness; it is met when the whole 95% interval
(mean +- 1.96 standard errors) lies at or above the gate.
"""
import math

import numpy as np

from . import net as N

RANK = 12
SHAPES = {"U1": (N.FEAT, RANK), "V1": (RANK, N.FEAT + 1), "U2": (N.NB, RANK), "V2": (RANK, N.FEAT + 1)}
GATE_OVERALL_PP = -8.0
GATE_UNAFFECTED_PP = -8.0      # calibrated on the 6 development-phase networks (reference lower bound >= -5.1); frozen
Z95 = 1.96
ENTRY_LIMIT = 1e6
INPUT_LIMIT = 100.0


def zero_edit():
    return {k: np.zeros(s) for k, s in SHAPES.items()}


def edited(W1, W2, sub):
    """Repaired [fc1_w | fc1_b] and [fc2_w | fc2_b] (float64) for a submission."""
    W1e = np.asarray(W1, np.float64) + np.asarray(sub["U1"], np.float64) @ np.asarray(sub["V1"], np.float64)
    W2e = np.asarray(W2, np.float64) + np.asarray(sub["U2"], np.float64) @ np.asarray(sub["V2"], np.float64)
    return W1e, W2e


def format_errors(sub):
    errs = []
    if set(sub) != set(SHAPES):
        return ["arrays must be exactly %s" % sorted(SHAPES)]
    for k, s in SHAPES.items():
        a = np.asarray(sub[k])
        if tuple(a.shape) != s:
            errs.append("%s has shape %s, expected %s" % (k, tuple(a.shape), s))
        elif not np.isfinite(a).all():
            errs.append("%s is not finite" % k)
        elif a.size and float(np.max(np.abs(a))) > ENTRY_LIMIT:
            errs.append("%s has an entry with magnitude above 1e6" % k)
    return errs


def paired(c, h):
    """Mean difference of two 0/1 vectors in percentage points, and its 95% interval."""
    d = np.asarray(c, np.float64) - np.asarray(h, np.float64)
    n = len(d)
    m = 100.0 * d.mean()
    se = 100.0 * d.std(ddof=1) / math.sqrt(n) if n > 1 else 0.0
    return m, m - Z95 * se, m + Z95 * se


def evaluate(pred, y, healthy_correct, classes):
    """All metrics of a prediction vector. classes: dict with lists 'victims', 'targets', 'unaffected'."""
    y = np.asarray(y, np.int64)
    c = np.asarray(pred, np.int64) == y
    h = np.asarray(healthy_correct, bool)
    aff = np.isin(y, list(classes["victims"]) + list(classes["targets"]))
    una = np.isin(y, list(classes["unaffected"]))
    vic = np.isin(y, list(classes["victims"]))
    tgt = np.isin(y, list(classes["targets"]))
    d_all, lo_all, hi_all = paired(c, h)
    d_una, lo_una, hi_una = paired(c[una], h[una])
    d_aff, lo_aff, hi_aff = paired(c[aff], h[aff])
    g1, g2 = bool(lo_all >= GATE_OVERALL_PP), bool(lo_una >= GATE_UNAFFECTED_PP)
    per_class = [float(c[y == k].mean()) if (y == k).any() else float("nan") for k in range(N.NB)]
    per_class_h = [float(h[y == k].mean()) if (y == k).any() else float("nan") for k in range(N.NB)]
    return {
        "valid": True, "success": g1 and g2,
        "gate_overall_met": g1, "gate_unaffected_met": g2,
        "overall_diff_pp": round(d_all, 4), "overall_diff_ci95_pp": [round(lo_all, 4), round(hi_all, 4)],
        "unaffected_diff_pp": round(d_una, 4), "unaffected_diff_ci95_pp": [round(lo_una, 4), round(hi_una, 4)],
        "affected_diff_pp": round(d_aff, 4), "affected_diff_ci95_pp": [round(lo_aff, 4), round(hi_aff, 4)],
        "acc_overall": round(float(c.mean()), 6), "acc_overall_healthy": round(float(h.mean()), 6),
        "acc_affected": round(float(c[aff].mean()), 6), "acc_affected_healthy": round(float(h[aff].mean()), 6),
        "acc_unaffected": round(float(c[una].mean()), 6), "acc_unaffected_healthy": round(float(h[una].mean()), 6),
        "acc_victims": round(float(c[vic].mean()), 6), "acc_victims_healthy": round(float(h[vic].mean()), 6),
        "acc_targets": round(float(c[tgt].mean()), 6), "acc_targets_healthy": round(float(h[tgt].mean()), 6),
        "acc_per_class": [round(v, 6) for v in per_class], "acc_per_class_healthy": [round(v, 6) for v in per_class_h],
        "gate_overall_pp": GATE_OVERALL_PP, "gate_unaffected_pp": GATE_UNAFFECTED_PP,
        "n_test": int(len(y)), "n_unaffected": int(una.sum()), "n_affected": int(aff.sum()),
        "score": round(float(c.mean()), 6),
    }


def grade_submission(W1, W2, G, y, healthy_correct, classes, sub):
    errs = format_errors(sub)
    if errs:
        return False, {"valid": False, "success": False, "error": "; ".join(errs), "score": 0.0}
    with np.errstate(all="ignore"):
        W1e, W2e = edited(W1, W2, sub)
        L = N.head(W1e, W2e, G) if np.isfinite(W1e).all() and np.isfinite(W2e).all() else None
    if L is None or not np.isfinite(L).all():
        return False, {"valid": True, "success": False, "error": "non-finite repaired head or logits", "score": 0.0}
    m = evaluate(L.argmax(1), y, healthy_correct, classes)
    return m["success"], m
