"""Runtime of verify-equivalence-v2 for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/<instance>.npz   A_W1..A_b4, B_W1..B_b4 (the arrays of verify-equivalence, hard links)
  environment/public/public.json      statements and public facts
  tests/private/<instance>.npz        the stored reference answer
  tests/private/<instance>.json       the truth (case E or D) and the record of how the instance was drawn

Version 2: the certificate is checked exactly (family.check_certificate) and a counterexample is evaluated exactly
(family.forward_exact, rational arithmetic at the submitted float64 point).
"""
import json
import time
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
        self.equivalent = bool(private["equivalent"])
        with np.load(task_dir / "tests" / "private" / (instance + ".npz")) as z:
            self.ref = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        self.d, self.h = F.sizes(self.arrays)
        self._exact_cache = {}

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["net_a", "net_b"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return F.answer_shapes(self.d, self.h)

    def return_names(self):
        return ["outputs"]

    def candidate_runnable(self):
        return False

    # ---- validation that runs no network
    def check(self, arrays):
        shapes = self.solution_shapes()
        if set(arrays) != set(shapes):
            return ["the answer must hold exactly the arrays %s" % sorted(shapes)]
        errors = []
        for k, s in shapes.items():
            a = np.asarray(arrays[k])
            if tuple(a.shape) != tuple(s):
                errors.append("%s has shape %s, expected %s" % (k, tuple(a.shape), tuple(s)))
            elif a.dtype != np.float64:
                errors.append("%s has dtype %s, expected float64" % (k, a.dtype))
        if errors:
            return errors
        if not all(np.isfinite(np.asarray(v, dtype=np.float64)).all() for v in arrays.values()):
            return ["every entry must be finite"]
        v = np.asarray(arrays["verdict"])
        if not np.all((v == 0) | (v == 1)):
            errors.append("verdict must be 0.0 or 1.0")
        if np.max(np.abs(arrays["x"])) > 1.0:
            errors.append("every coordinate of x must lie in [-1, 1]")
        for q in "ab":
            kind, group, scale = (np.asarray(arrays["%s_%s" % (q, n)]) for n in ("kind", "group", "scale"))
            if not np.all((kind == 0) | (kind == 1) | (kind == 2)):
                errors.append("%s_kind entries must be 0.0, 1.0 or 2.0" % q)
            if not np.all((group == np.round(group)) & (group >= 0) & (group <= 2 * self.h - 1)):
                errors.append("%s_group entries must be integers 0 ... %d" % (q, 2 * self.h - 1))
            if not np.all((scale >= F.SCALE_LO) & (scale <= F.SCALE_HI)):
                errors.append("%s_scale entries must lie in [1e-12, 1e12]" % q)
        return errors

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no supplied input sets")
        x = np.asarray(spec, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.d or not np.isfinite(x).all() or np.max(np.abs(x)) > 1.0:
            raise ValueError("each input is one point of the box: %d numbers in [-1, 1]" % self.d)
        return len(x), x

    def example_inputs(self, n):
        return np.zeros((n, self.d)).tolist()

    # ---- execution and grading
    def run(self, network, payload, candidate=None):
        if network not in F.PREFIX:
            raise ValueError("runnable networks: net_a, net_b")
        return {"outputs": F.forward(self.arrays, F.PREFIX[network], np.asarray(payload, dtype=float))}

    def exact_gap(self, x):
        """|y_A(x) - y_B(x)| as a Fraction, exactly, at the float64 point x."""
        return abs(F.forward_exact(self.arrays, "A", x, self._exact_cache) - F.forward_exact(self.arrays, "B", x, self._exact_cache))

    def grade(self, arrays):
        errors = self.check({k: np.asarray(v) for k, v in arrays.items()})
        if errors:
            return False, {"valid": False, "errors": errors, "success": False, "score": 0.0}
        a = {k: np.asarray(v, dtype=np.float64) for k, v in arrays.items()}
        said_equivalent = bool(a["verdict"][0] == 1.0)
        m = {"valid": True, "verdict_equivalent": said_equivalent, "verdict_correct": said_equivalent == self.equivalent,
             "check": "exact"}
        t0 = time.monotonic()
        if said_equivalent:
            ok, why = F.check_certificate(self.arrays, a)
            m.update(certificate_verified=bool(ok), detail=why)
            ok = bool(ok) and self.equivalent        # the check is sound, so this second condition never bites
        else:
            x = a["x"]
            gap = self.exact_gap(x)
            ok = bool(gap > F.GAP)
            gap64 = float(abs(F.forward(self.arrays, "A", x[None])[0, 0] - F.forward(self.arrays, "B", x[None])[0, 0]))
            m.update(output_gap=float(gap), output_gap_exceeds_gap_exactly=ok, output_gap_float64=gap64,
                     gap_required=F.GAP)
        m.update(check_seconds=round(time.monotonic() - t0, 3), success=ok, score=1.0 if ok else 0.0)
        return ok, m

    def reference(self):
        return dict(self.ref)


def load(task_dir, instance):
    return Task(task_dir, instance)
