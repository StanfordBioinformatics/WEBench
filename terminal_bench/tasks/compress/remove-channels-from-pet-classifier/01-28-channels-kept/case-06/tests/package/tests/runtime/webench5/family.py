"""compress-photo: shared definitions (trusted side; the solver never sees this file).

Source: a 37-breed photo classifier with batch normalisation kept (net.py). The answer replaces layer 6 (128 output
channels, with batch norm) by a plain convolution with k output channels and replaces fc1 by a layer reading those
k pooled features: conv6_w [k,128,7,1], conv6_b [k], fc1_w [128,k], fc1_b [128]. Layers 1-5 and fc2 are the source's.

Grading: on the hidden photographs, top-1 correctness of the answer and of the source (argmax, ties to the lowest
index); d = mean of (correct_answer - correct_source) in points with the two-sided 95% interval d +- 1.96 s / sqrt(n)
(s the sample standard deviation of the per-photograph differences); pass iff the lower end >= -GATE.
"""
import math

import numpy as np

GATE = 5.0                  # points (frozen after calibration on the design networks; QUALIFICATION.md)
Z95 = 1.959963984540054
MAX_ABS = 1e6
LEVEL_K = {1: 28, 2: 24, 3: 20, 4: 16}
ANSWER_KEYS = ("conv6_w", "conv6_b", "fc1_w", "fc1_b")


def answer_shapes(k):
    return {"conv6_w": (k, 128, 7, 1), "conv6_b": (k,), "fc1_w": (128, k), "fc1_b": (128,)}


def paired(correct, src_correct):
    """Paired accuracy difference in points: (d, se, lower, upper)."""
    diff = np.asarray(correct, np.float64) - np.asarray(src_correct, np.float64)
    n = len(diff)
    d = 100.0 * diff.mean()
    se = 100.0 * diff.std(ddof=1) / math.sqrt(n) if n > 1 else 0.0
    return d, se, d - Z95 * se, d + Z95 * se


def grade_predictions(pred, src_pred, y, k):
    corr, scorr = pred == y, src_pred == y
    d, se, lo, hi = paired(corr, scorr)
    ok = bool(lo >= -GATE)
    classes = np.unique(y)
    m = {"valid": True, "success": ok, "k": int(k), "gate_lower_points": -GATE, "photos": int(len(y)),
         "accuracy": round(float(corr.mean()), 6), "source_accuracy": round(float(scorr.mean()), 6),
         "difference_points": round(d, 4), "se_points": round(se, 4), "ci95_points": [round(lo, 4), round(hi, 4)],
         "lower_points": round(lo, 4), "margin_points": round(lo + GATE, 4),
         "agreement_with_source": round(float((pred == src_pred).mean()), 6),
         "per_class_accuracy": {int(c): round(float(corr[y == c].mean()), 4) for c in classes},
         "per_class_source_accuracy": {int(c): round(float(scorr[y == c].mean()), 4) for c in classes},
         "per_photo_prediction": pred.astype(int).tolist(), "per_photo_correct": corr.astype(int).tolist(),
         "score": round(float(corr.mean()), 6)}
    return ok, m
