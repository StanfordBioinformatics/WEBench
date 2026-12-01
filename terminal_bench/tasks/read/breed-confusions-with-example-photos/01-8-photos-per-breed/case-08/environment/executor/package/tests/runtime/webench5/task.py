"""Runtime of read-confusion-evidence for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/<instance>.npz   the network's 17 arrays and, at levels 1 to 4, the supplied labelled
                                      photographs: photos [8n,3,64,64] and photo_breed [8n] (float64)
  environment/public/public.json      statements and public facts
  tests/private/<instance>.npz        truth [8], graded [8], ref_S [8,8], boot [8] and the per-photo record
                                      (hidden test photographs, supplied photographs, pool order)
"""
import json
from pathlib import Path

import numpy as np

from . import net as N

MAX_ABS_INPUT = 100.0


class Task:
    def __init__(self, task_dir, instance):
        task_dir = Path(task_dir)
        self.pub = json.loads((task_dir / "environment" / "public" / "public.json").read_text())
        if instance not in self.pub["instances"]:
            raise ValueError("unknown instance %r; have %s" % (instance, sorted(self.pub["instances"])))
        with np.load(task_dir / "environment" / "public" / (instance + ".npz")) as z:
            self.arrays = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        self.T = {k: self.arrays[k].astype(np.float32) for k in N.ARRAYS}
        with np.load(task_dir / "tests" / "private" / (instance + ".npz")) as z:
            self.truth = z["truth"].astype(np.int64)
            self.graded = z["graded"].astype(bool)
            self.ref_S = z["ref_S"].astype(np.float64)

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return {"S": (N.NB, N.NB)}

    def return_names(self):
        return ["outputs"]

    def candidate_runnable(self):
        return False

    # ---- validation that runs no network
    def check(self, arrays):
        S = np.asarray(arrays["S"], dtype=np.float64)
        errors = []
        if S.shape != (N.NB, N.NB) or not np.isfinite(S).all():
            return ["S must be a finite [8,8] array"]
        if (S < 0).any():
            errors.append("S has negative entries; every entry must be >= 0")
        if not (S.sum(axis=1) > 0).all():
            errors.append("every row of S must have a positive sum")
        return errors

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no input sets addressed by index; the supplied photographs, if any, are "
                             "arrays in the bundle and are passed like any other input")
        x = np.asarray(spec, dtype=float)
        if x.ndim > 2:
            x = x.reshape(len(x), -1)
        if x.ndim != 2 or x.shape[1] != N.D_IN or not np.isfinite(x).all() or np.max(np.abs(x)) > MAX_ABS_INPUT:
            raise ValueError("each input is one [3,64,64] image: %d finite numbers in C,H,W order with magnitude at "
                             "most 100" % N.D_IN)
        return len(x), x

    def example_inputs(self, n):
        return np.zeros((n, N.D_IN)).tolist()

    # ---- execution and grading
    def run(self, network, payload, candidate=None):
        return {"outputs": N.logits(self.T, np.asarray(payload, dtype=np.float32))}

    def grade(self, arrays):
        S = np.asarray(arrays["S"], dtype=np.float64)
        errors = self.check({"S": S}) if S.shape == (N.NB, N.NB) else ["S must be a finite [8,8] array"]
        if errors:
            return False, {"valid": False, "success": False, "errors": errors}
        pred = S.argmax(axis=1)                                  # ties: lowest unit
        correct = pred == self.truth
        passed = correct | ~self.graded
        k = int(passed.sum())
        R = S / S.max(axis=1, keepdims=True)                     # finite even for entries near the float64 limit
        P = R / R.sum(axis=1, keepdims=True)                     # the submitted probabilities (recorded, not gated)
        p_truth = P[np.arange(N.NB), self.truth]
        g = self.graded
        log_loss = float(-np.log(np.maximum(p_truth[g], 1e-12)).mean()) if g.any() else 0.0
        brier = float((((P - np.eye(N.NB)[self.truth]) ** 2).sum(axis=1))[g].mean()) if g.any() else 0.0
        return k == N.NB, {
            "valid": True, "success": k == N.NB, "breeds_correct": k, "breeds": N.NB,
            "breeds_graded": int(g.sum()), "graded_breeds_correct": int((correct & g).sum()), "score": k / N.NB,
            "per_breed_prediction": [int(v) for v in pred],
            "per_breed_correct": [bool(v) for v in correct],     # against the reference unit, graded or not
            "per_breed_graded": [bool(v) for v in g],
            "per_breed_pass": [bool(v) for v in passed],
            "submitted_probabilities": [[float(v) for v in row] for row in P],
            "per_breed_probability_of_truth": [float(v) for v in p_truth],
            "log_loss_graded": log_loss, "brier_graded": brier,
            "photos_per_breed": int(self.pub.get("photos_per_breed", -1)),
        }

    def reference(self):
        return {"S": self.ref_S.copy()}


def load(task_dir, instance):
    return Task(task_dir, instance)
