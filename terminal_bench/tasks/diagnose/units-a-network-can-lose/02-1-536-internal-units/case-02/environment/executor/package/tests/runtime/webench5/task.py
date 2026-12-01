"""Runtime of diagnose-dead-set for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/<instance>.npz   W1, b1, W2, b2, W3, b3, lo, hi
  environment/public/public.json      statements and public facts
  tests/private/<instance>.json       the removable units and the proof record of the generator
"""
import json
from pathlib import Path

import numpy as np

from . import family as F


class Task:
    def __init__(self, task_dir, instance):
        task_dir = Path(task_dir)
        self.pub = json.loads((task_dir / "environment" / "public" / "public.json").read_text())
        if instance not in self.pub["instances"]:
            raise ValueError("unknown instance %r; have %s" % (instance, sorted(self.pub["instances"])))
        with np.load(task_dir / "environment" / "public" / (instance + ".npz")) as z:
            self.arrays = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        private = json.loads((task_dir / "tests" / "private" / (instance + ".json")).read_text())
        self.truth = np.array(private["removable"], dtype=np.float64)
        self.n1, self.n2, self.d = len(self.arrays["b1"]), len(self.arrays["b2"]), len(self.arrays["lo"])
        assert self.truth.shape == (self.n1 + self.n2,)

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return {"removable": (self.n1 + self.n2,)}

    def return_names(self):
        return ["outputs", "hidden2"]

    def candidate_runnable(self):
        return False

    # ---- validation that runs no network
    def check(self, arrays):
        r = np.asarray(arrays["removable"])
        if r.shape != (self.n1 + self.n2,):
            return ["removable must have shape (%d,)" % (self.n1 + self.n2)]
        if not np.all((r == 0.0) | (r == 1.0)):
            return ["every entry of removable must be 0.0 or 1.0"]
        return []

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no supplied input sets")
        x = np.asarray(spec, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.d or not np.isfinite(x).all():
            raise ValueError("each input is one point: %d finite numbers" % self.d)
        if np.any(x < self.arrays["lo"]) or np.any(x > self.arrays["hi"]):
            raise ValueError("every input must lie in the box: lo[i] <= x[i] <= hi[i]")
        return len(x), x

    def example_inputs(self, n):
        lo, hi = self.arrays["lo"], self.arrays["hi"]
        t = (np.arange(n)[:, None] + 1.0) / (n + 1.0)
        return (lo + (hi - lo) * t).tolist()

    # ---- execution and grading
    def run(self, network, payload, candidate=None):
        y, h1, h2 = F.forward(self.arrays, np.asarray(payload, dtype=float))
        return {"outputs": y, "hidden2": h2}

    def grade(self, arrays):
        r = np.asarray(arrays["removable"], dtype=np.float64)
        if r.shape != self.truth.shape or not np.all((r == 0.0) | (r == 1.0)):
            return False, {"valid": False, "success": False, "error": "removable must be a 0/1 vector over all hidden units", "score": 0.0}
        wrong = r != self.truth
        missed = int(np.sum(wrong & (self.truth == 1.0)))
        extra = int(np.sum(wrong & (self.truth == 0.0)))
        ok = not wrong.any()
        return ok, {"valid": True, "success": ok, "units": int(len(r)), "units_wrong": int(wrong.sum()),
                    "removable_missed": missed, "wrongly_listed": extra, "removable_units": int(self.truth.sum()),
                    "score": 1.0 if ok else 0.0}

    def reference(self):
        return {"removable": self.truth.copy()}


def load(task_dir, instance):
    return Task(task_dir, instance)
