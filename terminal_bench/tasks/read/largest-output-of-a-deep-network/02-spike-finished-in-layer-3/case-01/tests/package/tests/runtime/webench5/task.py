"""Runtime of read-deep-needle for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/<instance>.npz   W1, b1, ..., W7, b7
  environment/public/public.json      statements and public facts
  tests/private/<instance>.json       the planted maximum, a maximiser and the proof record of the generator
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
        self.maximum = float(private["maximum"])
        self.maximiser = np.array(private["maximiser"], dtype=np.float64)
        self.d = self.arrays["W1"].shape[1]

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return {"maximiser": (self.d,), "maximum": (1,)}

    def return_names(self):
        return ["outputs"]

    def candidate_runnable(self):
        return False

    # ---- validation that runs no network
    def check(self, arrays):
        x = np.asarray(arrays["maximiser"])
        if x.shape != (self.d,) or np.asarray(arrays["maximum"]).shape != (1,):
            return ["maximiser must have shape (%d,) and maximum shape (1,)" % self.d]
        if not (np.isfinite(x).all() and np.all(np.abs(x) <= 1.0)):
            return ["every entry of maximiser must lie in [-1, 1]"]
        return []

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no supplied input sets")
        x = np.asarray(spec, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.d or not np.isfinite(x).all():
            raise ValueError("each input is one point: %d finite numbers" % self.d)
        if np.any(np.abs(x) > 1.0):
            raise ValueError("every input must lie in the box: -1 <= x[i] <= 1")
        return len(x), x

    def example_inputs(self, n):
        t = (np.arange(n)[:, None] + 1.0) / (n + 1.0)
        return (-1.0 + 2.0 * t * np.ones((1, self.d))).tolist()

    # ---- execution and grading
    def run(self, network, payload, candidate=None):
        return {"outputs": F.forward(self.arrays, np.asarray(payload, dtype=float))[:, None]}

    def grade(self, arrays):
        x = np.asarray(arrays["maximiser"], dtype=np.float64)
        m = np.asarray(arrays["maximum"], dtype=np.float64)
        if x.shape != (self.d,) or m.shape != (1,) or not np.isfinite(x).all() or not np.isfinite(m).all() or np.any(np.abs(x) > 1.0):
            return False, {"valid": False, "success": False, "error": "maximiser must be a finite point of the box and maximum a finite number", "score": 0.0}
        y = float(F.forward(self.arrays, x[None])[0])
        point_gap = abs(y - self.maximum)
        value_gap = abs(float(m[0]) - self.maximum)
        ok = bool(point_gap <= F.TOL and value_gap <= F.TOL)
        return ok, {"valid": True, "success": ok, "network_value_at_point": y, "point_gap": point_gap, "value_gap": value_gap,
                    "tolerance": F.TOL, "score": 1.0 if ok else 0.0}

    def reference(self):
        return {"maximiser": self.maximiser.copy(), "maximum": np.array([self.maximum])}


def load(task_dir, instance):
    return Task(task_dir, instance)
