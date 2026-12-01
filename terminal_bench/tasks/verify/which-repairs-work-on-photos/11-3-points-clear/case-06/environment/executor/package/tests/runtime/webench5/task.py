"""Runtime of verify-repairs for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/public.json            statements and public facts
  environment/public/<instance>_network.npz the faulted network (17 arrays; the same file at the four levels)
  environment/public/<instance>.npz         mislabel_matrix and the 40 candidate arrays cand<j>_U1 .. cand<j>_V2
  tests/private/<instance>.json             truth, per-candidate gate values, how each candidate was made
  tests/private/<instance>.npz              per-photo correctness of the 10 candidates, the healthy and the faulted
                                            network, and the labels of the hidden photographs
"""
import json
from pathlib import Path

import numpy as np

from . import family as F
from . import net as N


class Task:
    def __init__(self, task_dir, instance):
        task_dir = Path(task_dir)
        self.pub = json.loads((task_dir / "environment" / "public" / "public.json").read_text())
        if instance not in self.pub["instances"]:
            raise ValueError("unknown instance %r; have %s" % (instance, sorted(self.pub["instances"])))
        pubdir = task_dir / "environment" / "public"
        self.arrays = {}
        for f in (pubdir / (instance + "_network.npz"), pubdir / (instance + ".npz")):
            with np.load(f) as z:
                self.arrays.update({k: np.asarray(z[k], dtype=np.float64) for k in z.files})
        self.private = json.loads((task_dir / "tests" / "private" / (instance + ".json")).read_text())
        self.truth = np.asarray(self.private["truth"], dtype=np.float64)
        self._T = {k: self.arrays[k].astype(np.float32) for k in N.ARRAYS}
        self._heads = {"source": (np.c_[self.arrays["fc1_w"], self.arrays["fc1_b"]],
                                  np.c_[self.arrays["fc2_w"], self.arrays["fc2_b"]])}
        for j in range(F.NC):
            self._heads["cand%d" % j] = F.edited(self.arrays, j)

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return {"accept": (F.NC,)}

    def return_names(self):
        return ["outputs"]

    def candidate_runnable(self):
        return False

    # ---- validation that runs no network
    def check(self, arrays):
        if set(arrays) != {"accept"}:
            return ["the answer must hold exactly one array, accept"]
        a = np.asarray(arrays["accept"])
        if tuple(a.shape) != (F.NC,):
            return ["accept has shape %s, expected (10,)" % (tuple(a.shape),)]
        if a.dtype != np.float64:
            return ["accept has dtype %s, expected float64" % a.dtype]
        if not np.all(np.isfinite(a)) or not np.all((a == 0.0) | (a == 1.0)):
            return ["every entry of accept must be 0.0 or 1.0"]
        return []

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no supplied input sets")
        x = np.asarray(spec, dtype=float)
        if x.ndim > 2:
            x = x.reshape(len(x), -1)
        if x.ndim != 2 or x.shape[1] != N.D_IN or not np.isfinite(x).all() or np.max(np.abs(x)) > 100:
            raise ValueError("each input is one [3,64,64] image: %d finite numbers in C,H,W order with magnitude at "
                             "most 100" % N.D_IN)
        return len(x), x

    def example_inputs(self, n):
        return np.zeros((n, N.D_IN)).tolist()

    def run_candidate_build_side(self, j, payload):
        """Build-side diagnostics only (never reachable through EXECUTE): logits of candidate j."""
        G = N.features(self._T, np.asarray(payload, dtype=np.float32))
        return N.head(*self._heads["cand%d" % j], G)

    # ---- execution and grading
    def run(self, network, payload, candidate=None):
        if network not in self.executable():
            raise ValueError("runnable networks: %s" % ", ".join(self.executable()))
        G = N.features(self._T, np.asarray(payload, dtype=np.float32))
        return {"outputs": N.head(*self._heads[network], G)}

    def grade(self, arrays):
        errors = self.check({k: np.asarray(v) for k, v in arrays.items()})
        if errors:
            return False, {"valid": False, "errors": errors, "success": False, "score": 0.0}
        a = np.asarray(arrays["accept"], dtype=np.float64)
        right = a == self.truth
        k = int(right.sum())
        per = [{"candidate": j, "meets_gate": int(self.truth[j]), "answer": int(a[j]), "right": bool(right[j]),
                "acc_diff_pp": c["d_pp"], "ci95_pp": [c["lo_pp"], c["hi_pp"]]}
               for j, c in enumerate(self.private["candidates"])]
        m = {"valid": True, "success": k == F.NC, "candidates_right": k, "candidates": F.NC,
             "false_accepts": int(((a == 1) & (self.truth == 0)).sum()),
             "false_rejects": int(((a == 0) & (self.truth == 1)).sum()),
             "score": k / F.NC, "per_candidate": per}
        return k == F.NC, m

    def reference(self):
        return {"accept": self.truth.copy()}


def load(task_dir, instance):
    return Task(task_dir, instance)
