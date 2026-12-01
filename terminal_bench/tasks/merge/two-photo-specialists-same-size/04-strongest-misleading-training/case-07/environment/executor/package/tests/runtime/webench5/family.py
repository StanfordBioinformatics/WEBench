"""merge-photo: shared definitions (trusted side; the solver never sees this file).

Three networks of one architecture (net.py): BASE (21 breeds), specialists A and B (8 breeds each), which equal BASE
in conv1..conv5 and attn_q and differ in conv6, fc1 and their own 8-row fc2. The solver submits one network of the
same architecture with a 16-row fc2: rows 0-7 answer for group A, rows 8-15 for group B.

Grading (task-aware): on each hidden photograph of a group-A breed the prediction is the argmax over rows 0-7; for
group B over rows 8-15. Per group, the paired difference d of accuracy (candidate minus the specialist, same photos)
with a two-sided 95% interval d +- 1.96 se (photographs as observations); the gate requires the lower end >= -GATE
points for both groups.
"""
import math

import numpy as np

from . import net as N

GATE = 4.0              # points; frozen after calibration on dev0, dev1 (QUALIFICATION.md)
Z95 = 1.959963984540054
MAX_ABS = 1e6
K_OUT = 16
SPEC_KEYS = ["conv6_w", "conv6_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b"]
SHARED_KEYS = ["conv1_w", "conv1_b", "conv2_w", "conv2_b", "conv3_w", "conv3_b", "conv4_w", "conv4_b",
               "conv5_w", "conv5_b", "attn_q"]


def to_input(u8):
    """uint8 [N,64,64,3] -> standardised float32 [N,3,64,64]."""
    x = np.asarray(u8, np.float32).transpose(0, 3, 1, 2) / np.float32(255.0)
    return ((x - np.float32(0.5)) / np.float32(0.25)).astype(np.float32)


def specialist(arrays, X):
    """Full network of specialist X ('A' or 'B') from the public arrays."""
    T = {k: arrays["base_" + k] for k in SHARED_KEYS}
    T.update({k: arrays["%s_%s" % (X, k)] for k in SPEC_KEYS})
    return T


def base_net(arrays):
    return {k: arrays["base_" + k] for k in N.KEYS}


def stack(arrays, UA, UB):
    """The stacked merge used as reference: conv6 channels UA['conv6'] of A in slots 0..63 and UB['conv6'] of B in
    64..127; fc1 units likewise, each reading only its own source's conv6 slots; fc2 rows 0-7 read A's fc1 slots, rows
    8-15 B's. Unused slots (if any) get zero weights and bias -1."""
    T = {k: np.array(arrays["base_" + k], np.float64) for k in SHARED_KEYS}
    A = specialist(arrays, "A"); B = specialist(arrays, "B")
    c6a, c6b, f1a, f1b = list(UA["conv6"]), list(UB["conv6"]), list(UA["fc1"]), list(UB["fc1"])
    assert len(c6a) + len(c6b) <= 128 and len(f1a) + len(f1b) <= 128
    sa6, sb6 = np.arange(len(c6a)), len(c6a) + np.arange(len(c6b))
    sa1, sb1 = np.arange(len(f1a)), len(f1a) + np.arange(len(f1b))
    W6 = np.zeros((128, 128, 7, 1)); b6 = np.full(128, -1.0)
    W6[sa6] = A["conv6_w"][c6a]; b6[sa6] = A["conv6_b"][c6a]
    W6[sb6] = B["conv6_w"][c6b]; b6[sb6] = B["conv6_b"][c6b]
    W1 = np.zeros((128, 128)); b1 = np.full(128, -1.0)
    W1[np.ix_(sa1, sa6)] = A["fc1_w"][np.ix_(f1a, c6a)]; b1[sa1] = A["fc1_b"][f1a]
    W1[np.ix_(sb1, sb6)] = B["fc1_w"][np.ix_(f1b, c6b)]; b1[sb1] = B["fc1_b"][f1b]
    W2 = np.zeros((16, 128)); b2 = np.zeros(16)
    W2[:8, sa1] = A["fc2_w"][:, f1a]; b2[:8] = A["fc2_b"]
    W2[8:, sb1] = B["fc2_w"][:, f1b]; b2[8:] = B["fc2_b"]
    T.update({"conv6_w": W6, "conv6_b": b6, "fc1_w": W1, "fc1_b": b1, "fc2_w": W2, "fc2_b": b2})
    return T


def paired(correct, spec_correct):
    """Paired accuracy difference in points: (d, se, lower, upper)."""
    diff = np.asarray(correct, np.float64) - np.asarray(spec_correct, np.float64)
    n = len(diff)
    d = 100.0 * diff.mean()
    se = 100.0 * diff.std(ddof=1) / math.sqrt(n)
    return d, se, d - Z95 * se, d + Z95 * se


def grade_predictions(predA, predB, data):
    """predA, predB: candidate predictions (0..7) on the hidden photographs of groups A and B. data: dict with yA, yB
    (labels 0..7), specA, specB (the specialists' predictions), breedA, breedB (dataset breed ids)."""
    m = {"valid": True, "gate_points": -GATE}
    ok = True
    for g, pred in (("A", predA), ("B", predB)):
        y, sp, br = data["y" + g], data["spec" + g], data["breed" + g]
        corr, scorr = pred == y, sp == y
        d, se, lo, hi = paired(corr, scorr)
        passed = bool(lo >= -GATE)
        ok &= passed
        m["group_" + g] = {"photos": int(len(y)), "accuracy": round(float(corr.mean()), 5),
                           "specialist_accuracy": round(float(scorr.mean()), 5),
                           "difference_points": round(d, 3), "se_points": round(se, 3),
                           "ci95_points": [round(lo, 3), round(hi, 3)], "passed": passed,
                           "agreement_with_specialist": round(float((pred == sp).mean()), 5),
                           "per_breed_accuracy": {int(b): round(float(corr[br == b].mean()), 4) for b in np.unique(br)},
                           "per_breed_specialist_accuracy": {int(b): round(float(scorr[br == b].mean()), 4) for b in np.unique(br)},
                           "per_photo_correct": corr.astype(int).tolist(), "per_photo_prediction": pred.astype(int).tolist()}
    m["success"] = bool(ok)
    m["min_lower_points"] = round(min(m["group_A"]["ci95_points"][0], m["group_B"]["ci95_points"][0]), 3)
    m["score"] = round(0.5 * (m["group_A"]["accuracy"] + m["group_B"]["accuracy"]), 5)
    return bool(ok), m
