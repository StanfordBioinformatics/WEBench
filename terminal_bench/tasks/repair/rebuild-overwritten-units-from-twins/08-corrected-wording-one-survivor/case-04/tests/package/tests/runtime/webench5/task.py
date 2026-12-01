"""Runtime of repair-twin-v2 for the harness (trusted side; the solver never sees this file).

Version 2 has the networks, damage, hidden inputs and gates of version 1; only the statement changed (it adds
guarantees about the original network that determine its function). The gates are those of version 1. grade()
also reports diagnostics that are not gates: whether the submitted network has the stated guarantees and how far
it is from invariant on the images of the hidden inputs.

A task package holds
  environment/public/<instance>.npz   W1, b1, W2, b2 (the damaged network), gens, num_damaged
  environment/public/public.json      statements and public facts
  tests/private/<instance>.json       the original W1 and b1, the damaged units, the hidden inputs, the seed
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
        self.original = {"W1": np.asarray(priv["original_W1"], dtype=np.float64), "b1": np.asarray(priv["original_b1"], dtype=np.float64)}
        self.damaged = sorted(int(u) for u in priv["damaged_units"])
        self.X = np.asarray(priv["hidden_K"], dtype=np.float64) / F.GRID_DEN
        self.h, self.d = self.arrays["W1"].shape

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return {"W1": (self.h, self.d), "b1": (self.h,)}

    def return_names(self):
        return ["outputs"]

    def candidate_runnable(self):
        return True

    # ---- validation that runs no network
    def check(self, arrays):
        if max(float(np.max(np.abs(np.asarray(v)), initial=0.0)) for v in arrays.values()) > F.ENTRY_LIMIT:
            return ["entries must have magnitude at most 1e6"]
        return []

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no supplied input sets")
        x = np.asarray(spec, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.d or not np.isfinite(x).all() or np.max(np.abs(x), initial=0.0) > F.INPUT_LIMIT:
            raise ValueError("each input is %d finite numbers with magnitude at most %g" % (self.d, F.INPUT_LIMIT))
        return len(x), x

    def example_inputs(self, n):
        return [[((3 * i + 5 * j) % 9 - 4) / 4.0 for j in range(self.d)] for i in range(n)]

    # ---- execution and grading
    def run(self, network, payload, candidate=None):
        a = self.arrays
        x = np.asarray(payload, dtype=np.float64)
        if candidate is None:
            return {"outputs": F.forward(a["W1"], a["b1"], a["W2"], a["b2"], x)}
        W1, b1 = np.asarray(candidate["W1"], dtype=np.float64), np.asarray(candidate["b1"], dtype=np.float64)
        with np.errstate(all="ignore"):
            y = F.forward(W1, b1, a["W2"], a["b2"], x)
        if not np.isfinite(y).all():
            raise ValueError("the candidate produced non-finite values")
        return {"outputs": y}

    def diagnostics(self, W1, b1, got):
        """Not gates: the stated guarantees counted on the submission, and its largest invariance gap on the
        images of the hidden inputs under every group element."""
        a = self.arrays
        out = {}
        try:
            out.update({"submission_" + k: v for k, v in F.guarantee_counts(W1, b1, a["W2"]).items()})
            gap = 0.0
            for p in F.closure([F.perm_of(P) for P in a["gens"]]):
                with np.errstate(all="ignore"):
                    y = F.forward(W1, b1, a["W2"], a["b2"], self.X @ F.matrix(p).T)
                gap = max(gap, float(np.max(np.abs(y - got))))
            out["submission_invariance_gap_on_hidden_images"] = gap
        except Exception as exc:                       # diagnostics never change the verdict
            out["diagnostics_error"] = "%s: %s" % (type(exc).__name__, exc)
        return out

    def grade(self, arrays):
        a = self.arrays
        W1, b1 = np.asarray(arrays["W1"], dtype=np.float64), np.asarray(arrays["b1"], dtype=np.float64)
        if W1.shape != a["W1"].shape or b1.shape != a["b1"].shape:
            return False, {"valid": False, "success": False, "error": "wrong shapes", "score": 0.0}
        if not (np.isfinite(W1).all() and np.isfinite(b1).all()) or max(np.max(np.abs(W1)), np.max(np.abs(b1))) > F.ENTRY_LIMIT:
            return False, {"valid": False, "success": False, "error": "non-finite or oversized entries", "score": 0.0}
        changed = [int(u) for u in F.changed_units(W1, b1, a["W1"], a["b1"])]
        outside = [u for u in changed if u not in self.damaged]
        want = F.forward(self.original["W1"], self.original["b1"], a["W2"], a["b2"], self.X)
        with np.errstate(all="ignore"):
            got = F.forward(W1, b1, a["W2"], a["b2"], self.X)
        if not np.isfinite(got).all():
            return False, {"valid": True, "success": False, "error": "non-finite outputs", "score": 0.0}
        err = np.abs(got - want).max(axis=1)
        bad = err > F.TOL
        ok = (not bad.any()) and not outside
        metrics = {"valid": True, "success": ok, "maximum_error": float(err.max()), "wrong_inputs": int(bad.sum()),
                   "inputs": int(len(bad)), "units_changed": len(changed), "undamaged_units_changed": len(outside),
                   "damaged_units": len(self.damaged), "damaged_units_changed": len(changed) - len(outside),
                   "score": float(1.0 - bad.mean()) if not outside else 0.0}
        metrics.update(self.diagnostics(W1, b1, got))
        return ok, metrics

    def reference(self):
        return dict(self.original)


def load(task_dir, instance):
    return Task(task_dir, instance)
