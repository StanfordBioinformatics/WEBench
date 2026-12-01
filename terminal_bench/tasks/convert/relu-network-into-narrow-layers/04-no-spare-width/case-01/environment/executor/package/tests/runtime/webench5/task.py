"""Runtime of convert-exact-depth and convert-exact-slack for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/<instance>.npz   the source network, the box and the target architecture as arrays
  environment/public/public.json      statements and public facts
  tests/private/<instance>.npz        the hidden inputs and the planted target weights
  tests/private/<instance>.json       seed and planted structure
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
        self.info = self.pub["instances"][instance]
        with np.load(task_dir / "environment" / "public" / (instance + ".npz")) as z:
            self.arrays = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        self.spec = {"d": int(self.info["inputs"]), "o": int(self.info["outputs"]), "types": [int(t) for t in self.info["layer_type"]],
                     "tied": [int(t) for t in self.info["layer_tied"]], "widths": [int(n) for n in self.info["layer_width"]],
                     "head": int(self.info["head_type"])}
        self.lo, self.hi = self.arrays["box_lo"], self.arrays["box_hi"]
        with np.load(task_dir / "tests" / "private" / (instance + ".npz")) as z:
            self.X = np.asarray(z["X"], dtype=np.float64)
            self.kind = np.asarray(z["kind"])
            self.ref = {k[4:]: np.asarray(z[k], dtype=np.float64) for k in z.files if k.startswith("ref_")}

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return F.target_shapes(self.spec)

    def return_names(self):
        return ["outputs"]

    def candidate_runnable(self):
        return True

    # ---- validation that runs no network
    def check(self, arrays):
        if max(float(np.max(np.abs(v))) for v in arrays.values() if np.size(v)) > F.CAP:
            return ["entries must have magnitude at most 1e15"]
        return []

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no supplied input sets")
        x = np.asarray(spec, dtype=float)
        d = self.spec["d"]
        if x.ndim != 2 or x.shape[1] != d or not np.isfinite(x).all():
            raise ValueError("each input is one point: %d finite numbers" % d)
        if np.any(x < self.lo) or np.any(x > self.hi):
            raise ValueError("every input must lie in the box: box_lo[i] <= x[i] <= box_hi[i]")
        return len(x), x

    def example_inputs(self, n):
        t = (np.arange(n) % 5) / 4.0
        return (self.lo + t[:, None] * (self.hi - self.lo)).tolist()

    # ---- execution and grading
    def _well_formed(self, arrays):
        shapes = self.solution_shapes()
        if set(arrays) != set(shapes):
            return "tensor names differ from the schema"
        for name, shape in shapes.items():
            a = np.asarray(arrays[name])
            if tuple(a.shape) != tuple(shape):
                return "%s has shape %s, expected %s" % (name, tuple(a.shape), tuple(shape))
            if not np.isfinite(a).all():
                return "%s is not finite" % name
            if a.size and np.max(np.abs(a)) > F.CAP:
                return "%s has an entry with magnitude above 1e15" % name
        return None

    def run(self, network, payload, candidate=None):
        x = np.asarray(payload, dtype=np.float64)
        if candidate is None:
            if network != "source":
                raise ValueError("the only stored network is 'source'")
            return {"outputs": F.source_forward(self.arrays, x)}
        c = {k: np.asarray(v, dtype=np.float64) for k, v in candidate.items()}
        problem = self._well_formed(c)
        if problem:
            raise ValueError(problem)
        with np.errstate(all="ignore"):
            y = F.target_forward(self.spec, c, x)
        if not np.isfinite(y).all():
            raise ValueError("the candidate produced non-finite values")
        return {"outputs": y}

    def grade(self, arrays):
        c = {k: np.asarray(v, dtype=np.float64) for k, v in arrays.items()}
        problem = self._well_formed(c)
        if problem:
            return False, {"valid": False, "success": False, "error": problem, "score": 0.0}
        want = F.source_forward(self.arrays, self.X)
        with np.errstate(all="ignore"):
            got = F.target_forward(self.spec, c, self.X)
        if not np.isfinite(got).all():
            return False, {"valid": True, "success": False, "error": "non-finite outputs", "score": 0.0}
        rel = F.relative_error(got, want).max(axis=1)
        bad = rel > F.TOL
        ok = not bool(bad.any())
        worst = int(np.argmax(rel))
        return ok, {"valid": True, "success": ok, "maximum_relative_error": float(rel.max()), "tolerance": F.TOL,
                    "inputs_checked": int(len(rel)), "inputs_outside_tolerance": int(bad.sum()),
                    "worst_input_kind": str(self.kind[worst]),
                    **{"outside_tolerance_" + str(k): int(bad[self.kind == k].sum()) for k in np.unique(self.kind)},
                    "source_parameters": int(sum(v.size for k, v in self.arrays.items() if k.startswith("src_"))),
                    "score": float(1.0 - bad.mean())}

    def reference(self):
        return dict(self.ref)


def load(task_dir, instance):
    return Task(task_dir, instance)
