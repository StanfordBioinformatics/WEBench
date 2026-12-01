"""Runtime of read-event-periods for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/<instance>.npz   W, b, V, c, h0
  environment/public/public.json      statements and public facts
  tests/private/<instance>.json       the exact periods and the planted structure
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
        self.periods = [int(p) for p in private["periods"]]
        self.n = len(self.arrays["b"])

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return {"period_digits": (F.N_OUT, F.N_DIGITS)}

    def return_names(self):
        return ["outputs"]

    def candidate_runnable(self):
        return False

    # ---- validation that runs no network
    def check(self, arrays):
        d = np.asarray(arrays["period_digits"])
        if not np.all((d == np.round(d)) & (d >= 0) & (d <= 9)):
            return ["every entry of period_digits must be one of 0.0 ... 9.0"]
        if any(F.from_digits(row) < 1 for row in d):
            return ["every period must be at least 1"]
        return []

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no supplied input sets")
        x = np.asarray(spec, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.n or not np.isfinite(x).all() or np.max(np.abs(x)) > 1e9:
            raise ValueError("each input is one starting state: %d finite numbers with magnitude at most 1e9" % self.n)
        return len(x), x

    def example_inputs(self, n):
        return np.tile(self.arrays["h0"], (n, 1)).tolist()

    # ---- execution and grading
    def run(self, network, payload, candidate=None):
        a = self.arrays
        ys = np.stack([F.run_network(a["W"], a["b"], a["V"], a["c"], h, F.T_RUN) for h in np.asarray(payload, dtype=float)])
        return {"outputs": ys}

    def grade(self, arrays):
        got = [F.from_digits(row) for row in np.asarray(arrays["period_digits"])]
        right = [g == p for g, p in zip(got, self.periods)]
        return all(right), {"valid": True, "success": all(right), "outputs_correct": int(sum(right)), "outputs": F.N_OUT,
                            "score": sum(right) / F.N_OUT}

    def reference(self):
        return {"period_digits": np.array([F.digits_of(p) for p in self.periods], dtype=np.float64)}


def load(task_dir, instance):
    return Task(task_dir, instance)
