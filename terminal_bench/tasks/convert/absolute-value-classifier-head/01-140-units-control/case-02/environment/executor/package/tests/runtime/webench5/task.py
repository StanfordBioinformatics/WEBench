"""Runtime of convert-abs-head for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/<instance>.npz        the source head, the feature box and the calibration features (float64)
  environment/public/public.json           statements and public facts (target width q, normaliser N)
  tests/private/<instance>.npz             the hidden feature vectors (float32 values, exact)
  tests/private/<instance>_reference.npz   the reference answer at this level's width
  tests/private/<instance>.json            provenance, growth labels and the source's requirement counts
The public and hidden-feature files of one instance are the same bytes at every level (only the width differs).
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
        self.q = int(self.info["target_width"])
        with np.load(task_dir / "environment" / "public" / (instance + ".npz")) as z:
            self.arrays = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        self.lo, self.hi = self.arrays["box_lo"], self.arrays["box_hi"]
        with np.load(task_dir / "tests" / "private" / (instance + ".npz")) as z:
            self.X = np.asarray(z["hidden"], dtype=np.float64)
        with np.load(task_dir / "tests" / "private" / (instance + "_reference.npz")) as z:
            self.ref = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        self.N = F.normaliser(self.arrays)
        self.Y = F.source_forward(self.arrays, self.X)

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return F.target_shapes(self.q)

    def return_names(self):
        return ["outputs", "hidden"]

    def candidate_runnable(self):
        return True

    # ---- validation that runs no network
    def check(self, arrays):
        if max(float(np.max(np.abs(np.asarray(v, dtype=np.float64)))) for v in arrays.values() if np.size(v)) > F.CAP:
            return ["entries must have magnitude at most 1e12"]
        return []

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no supplied input sets; give the feature vectors as an array")
        x = np.asarray(spec, dtype=np.float64)
        if x.ndim == 1 and x.shape[0] == F.N_IN:
            x = x[None, :]
        if x.ndim != 2 or x.shape[1] != F.N_IN or not np.isfinite(x).all():
            raise ValueError("each input is one feature vector: %d finite numbers" % F.N_IN)
        if np.any(x < self.lo) or np.any(x > self.hi):
            raise ValueError("every input must lie in the box: box_lo[i] <= h[i] <= box_hi[i]")
        return len(x), x

    def example_inputs(self, n):
        return self.arrays["calibration"][np.arange(n) % len(self.arrays["calibration"])].tolist()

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
                return "%s has an entry with magnitude above 1e12" % name
        return None

    def run(self, network, payload, candidate=None):
        x = np.asarray(payload, dtype=np.float64)
        if candidate is None:
            if network != "source":
                raise ValueError("the only stored network is 'source'")
            return {"outputs": F.source_forward(self.arrays, x), "hidden": F.source_hidden(self.arrays, x)}
        c = {k: np.asarray(v, dtype=np.float64) for k, v in candidate.items()}
        problem = self._well_formed(c)
        if problem:
            raise ValueError(problem)
        with np.errstate(all="ignore"):
            u = F.target_hidden(c, x)
            y = F.target_forward(c, x)
        if not (np.isfinite(y).all() and np.isfinite(u).all()):
            raise ValueError("the candidate produced non-finite values")
        return {"outputs": y, "hidden": u}

    def grade(self, arrays):
        c = {k: np.asarray(v, dtype=np.float64) for k, v in arrays.items()}
        problem = self._well_formed(c)
        base = {"target_width": self.q, "source_parameters": 18060, "target_parameters": int(self.q * 141 + 12)}
        if problem:
            return False, dict(base, valid=False, success=False, error=problem, score=0.0)
        with np.errstate(all="ignore"):
            got = F.target_forward(c, self.X)
        if not np.isfinite(got).all():
            return False, dict(base, valid=True, success=False, error="non-finite outputs", score=0.0)
        comp, ok, r, agree = F.components(got, self.Y, self.N)
        worst = np.argsort(-r)[:20]
        return ok, dict(base, valid=True, success=ok, **comp, worst_hidden_vectors=[int(i) for i in worst],
                        worst_relative_errors=[float(r[i]) for i in worst], disagreeing_hidden_vectors_first300=[int(i) for i in np.nonzero(~agree)[0][:300]],
                        score=float(max(0.0, 1.0 - comp["relative_rms_error"] / F.RMS_GATE)))

    def reference(self):
        return dict(self.ref)


def load(task_dir, instance):
    return Task(task_dir, instance)
