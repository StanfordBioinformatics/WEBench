"""Grader of construct-from-trunk (trusted side). Shared by the runtime and the build scripts.

A head (w [K,128], b [K]) is applied to the stored fc1 activations of the hidden photographs; its accuracy is compared
with the reference head's on the same photographs (paired). Gate g (points): the 95% interval of the paired accuracy
difference, d +- 1.96 se, lies entirely at or above -g.
"""
import math

import numpy as np

from . import net as N

Z = 1.96


def paired(correct, ref_correct):
    """Paired accuracy difference in points: (d, se, lower, upper)."""
    diff = np.asarray(correct, np.float64) - np.asarray(ref_correct, np.float64)
    n = len(diff)
    d = 100.0 * diff.mean()
    se = 100.0 * (diff.std(ddof=1) if n > 1 else 0.0) / math.sqrt(n)
    return d, se, d - Z * se, d + Z * se


def evaluate(w, b, h, y, ref_correct, gates, groups, n_classes):
    """Grades one head. gates: list of (name, mask over photographs, gate in points). groups: photograph -> group id
    for the per-group report (here the breed). Returns (success, metrics)."""
    logits = N.head(h, w, b)
    if not np.isfinite(logits).all():
        return False, {"valid": True, "success": False, "error": "non-finite logits"}
    pred = logits.argmax(1)
    correct = pred == y
    m = {"valid": True, "n_photos": int(len(y)), "accuracy": round(float(correct.mean()), 5),
         "reference_accuracy": round(float(np.mean(ref_correct)), 5)}
    ok = True
    for name, mask, gate in gates:
        d, se, lo, hi = paired(correct[mask], ref_correct[mask])
        passed = bool(lo >= -gate)
        ok &= passed
        m["gate_" + name] = {"photos": int(mask.sum()), "accuracy": round(float(correct[mask].mean()), 5),
                             "reference_accuracy": round(float(ref_correct[mask].mean()), 5),
                             "difference_points": round(d, 3), "ci95_points": [round(lo, 3), round(hi, 3)],
                             "gate_points": -gate, "passed": passed}
    m["per_class_accuracy"] = [round(float(correct[y == c].mean()), 4) if (y == c).any() else None for c in range(n_classes)]
    m["per_class_reference_accuracy"] = [round(float(ref_correct[y == c].mean()), 4) if (y == c).any() else None
                                         for c in range(n_classes)]
    m["predicted_share"] = [round(float((pred == c).mean()), 4) for c in range(n_classes)]
    m["per_breed_accuracy"] = {int(g): round(float(correct[groups == g].mean()), 4) for g in np.unique(groups)}
    m["success"] = bool(ok)
    m["score"] = round(float(correct.mean()), 5)
    return bool(ok), m
