"""Runtime of adapt-shift-evidence for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/<instance>.npz   the source (mu, P, W1, b1, W2, b2, W3, b3), planes, and the level's evidence:
                                      deploy_x (levels 1-3) and the auxiliary network aux_* (levels 3-4)
  environment/public/public.json      statements and public facts
  tests/private/<instance>.npz        the hidden change (A, beta, theta, gain), the 10,000 hidden cases (x0, y,
                                      cluster), the law, and the original readings behind deploy_x
  tests/private/<instance>.json       facts about the draw (training checks, oracle accuracy)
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
        self.level = int(self.pub["level"])
        with np.load(task_dir / "environment" / "public" / (instance + ".npz")) as z:
            self.arrays = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        with np.load(task_dir / "tests" / "private" / (instance + ".npz")) as z:
            self.private = {k: np.asarray(z[k]) for k in z.files}
        self.src = {k: self.arrays[k] for k in F.NET}
        self.grader = F.Grader(self.src, self.private["A"], self.private["beta"], self.private["hidden_x0"],
                               self.private["hidden_y"])

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return dict(F.SHAPES)

    def return_names(self):
        return ["outputs"]

    def candidate_runnable(self):
        return True

    # ---- validation that runs no network
    def check(self, arrays):
        return F.network_errors(arrays)

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no supplied input sets")
        x = np.asarray(spec, dtype=float)
        if x.ndim != 2 or x.shape[1] != F.D or not np.isfinite(x).all() or np.max(np.abs(x)) > F.INPUT_MAX:
            raise ValueError("each input is one reading: %d finite numbers with magnitude at most %g" % (F.D, F.INPUT_MAX))
        return len(x), x

    def example_inputs(self, n):
        if "deploy_x" in self.arrays:
            return self.arrays["deploy_x"][np.arange(n) % len(self.arrays["deploy_x"])].tolist()
        return [[((i + j) % 7 - 3) / 2.0 for j in range(F.D)] for i in range(n)]

    # ---- execution and grading
    def run(self, network, payload, candidate=None):
        x = np.asarray(payload, dtype=np.float64)
        if candidate is None:
            return {"outputs": F.forward(self.src, x)}
        errors = F.network_errors(candidate)
        if errors:
            raise ValueError("; ".join(errors))
        return {"outputs": F.forward(candidate, x)}

    def grade(self, arrays):
        shapes = self.solution_shapes()
        if set(arrays) != set(shapes) or any(tuple(np.shape(arrays[k])) != tuple(shapes[k]) for k in shapes):
            return False, {"valid": False, "success": False, "error": "wrong tensor names or shapes", "score": 0.0}
        cand = {k: np.asarray(arrays[k], dtype=np.float64) for k in shapes}
        errors = F.network_errors(cand)
        if errors:
            return False, {"valid": False, "success": False, "error": "; ".join(errors), "score": 0.0}
        ok, metrics = self.grader(cand)
        metrics["level"] = self.level
        return ok, metrics

    def reference(self):
        """The source composed with the exact inverse of the hidden change (privileged: uses A and beta)."""
        return F.fold(self.src, self.private["A"], self.private["beta"])


def load(task_dir, instance):
    return Task(task_dir, instance)
