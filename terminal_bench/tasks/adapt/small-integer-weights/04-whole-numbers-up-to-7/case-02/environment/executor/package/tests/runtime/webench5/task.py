"""Runtime of adapt-integer-gauge for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/<instance>.npz   W1, b1, W2, b2, W3, b3, out_scale, weight_bound, hidden_widths
  environment/public/public.json      statements and public facts
  tests/private/<instance>.json       the planted integer network, the hidden grid inputs, the seed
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
        priv = json.loads((task_dir / "tests" / "private" / (instance + ".json")).read_text())
        self.planted = {k: np.asarray(priv["planted"][k], dtype=np.float64) for k in F.NAMES}
        self.K = np.asarray(priv["hidden_K"], dtype=np.int64)
        self.bound = int(self.arrays["weight_bound"][0])
        self.h1, self.h2 = (int(v) for v in self.arrays["hidden_widths"])
        self.d = self.arrays["W1"].shape[1]
        self.m = self.arrays["W3"].shape[0]

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return {"A1": (self.h1, self.d), "a1": (self.h1,), "A2": (self.h2, self.h1), "a2": (self.h2,),
                "A3": (self.m, self.h2), "a3": (self.m,)}

    def return_names(self):
        return ["outputs"]

    def candidate_runnable(self):
        return True

    # ---- validation that runs no network
    def check(self, arrays):
        return F.integer_errors(arrays, self.bound)

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no supplied input sets")
        x = np.asarray(spec, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.d or not np.isfinite(x).all() or not F.on_grid(x):
            raise ValueError("each input is %d numbers, each a multiple of 1/%d in [-%d, %d]" % (self.d, F.GRID_DEN, F.GRID_MAX, F.GRID_MAX))
        return len(x), x

    def example_inputs(self, n):
        return [[((i + j) % 9 - 4) / F.GRID_DEN for j in range(self.d)] for i in range(n)]

    # ---- execution and grading
    def _scaled(self, cand, K):
        """out_scale * N(K / GRID_DEN) as float64; N is evaluated exactly in integers first."""
        return self.arrays["out_scale"] * (F.integer_forward(cand, K).astype(np.float64) / F.GRID_DEN)

    def run(self, network, payload, candidate=None):
        x = np.asarray(payload, dtype=np.float64)
        if candidate is None:
            return {"outputs": F.source_forward(self.arrays, x)}
        errors = F.integer_errors(candidate, self.bound)
        if errors:
            raise ValueError("; ".join(errors))
        return {"outputs": self._scaled(candidate, np.round(x * F.GRID_DEN).astype(np.int64))}

    def grade(self, arrays):
        c = {k: np.asarray(arrays[k], dtype=np.float64) for k in F.NAMES}
        shapes = self.solution_shapes()
        if any(tuple(c[k].shape) != tuple(shapes[k]) for k in F.NAMES):
            return False, {"valid": False, "success": False, "error": "wrong shapes", "score": 0.0}
        errors = F.integer_errors(c, self.bound)
        if errors:
            return False, {"valid": False, "success": False, "error": "; ".join(errors), "score": 0.0}
        want = F.source_forward(self.arrays, self.K.astype(np.float64) / F.GRID_DEN)
        err = np.abs(self._scaled(c, self.K) - want).max(axis=1)
        exact = np.all(F.integer_forward(c, self.K) == F.integer_forward(self.planted, self.K), axis=1)
        bad = err > F.TOL
        ok = not bad.any()
        return ok, {"valid": True, "success": ok, "maximum_error": float(err.max()), "wrong_inputs": int(bad.sum()),
                    "inputs": int(len(bad)), "inputs_equal_to_planted_integers": int(exact.sum()),
                    "largest_entry": float(max(np.max(np.abs(v), initial=0.0) for v in c.values())),
                    "weight_bound": self.bound, "score": float(1.0 - bad.mean())}

    def reference(self):
        return dict(self.planted)


def load(task_dir, instance):
    return Task(task_dir, instance)
