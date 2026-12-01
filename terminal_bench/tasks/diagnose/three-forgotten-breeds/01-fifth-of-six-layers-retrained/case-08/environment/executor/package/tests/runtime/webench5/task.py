"""Runtime of diagnose-unlearn-depth for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/public.json          statements and public facts
  environment/public/<instance>.npz       the fine-tuned layer of this level: conv<L>_w, conv<L>_b (float32 values)
  tests/private/<instance>_healthy.npz    the trained (healthy) network, 17 arrays (float32); the same file at every
                                          level of the instance (hard link)
  tests/private/<instance>.json           the true set of 3 forgotten breeds, the breeds and the admission record
The solver sees the healthy network with conv<L>_w, conv<L>_b replaced by the fine-tuned layer, as float64 arrays.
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
        self.layer = int(self.pub["fine_tuned_layer"])
        with np.load(task_dir / "tests" / "private" / (instance + "_healthy.npz")) as z:
            arrays = {k: np.asarray(z[k], dtype=np.float32) for k in z.files}
        with np.load(task_dir / "environment" / "public" / (instance + ".npz")) as z:
            fault = {k: np.asarray(z[k], dtype=np.float32) for k in z.files}
        if set(fault) != {"conv%d_w" % self.layer, "conv%d_b" % self.layer}:
            raise ValueError("the level file must hold exactly conv%d_w and conv%d_b" % (self.layer, self.layer))
        arrays.update(fault)
        if set(arrays) != set(N.ARRAYS) or any(arrays[k].shape != tuple(N.ARRAYS[k]) for k in N.ARRAYS):
            raise ValueError("instance arrays differ from the architecture")
        self.T = {k: arrays[k] for k in N.ARRAYS}                    # canonical order, float32
        self.arrays = {k: v.astype(np.float64) for k, v in self.T.items()}
        private = json.loads((task_dir / "tests" / "private" / (instance + ".json")).read_text())
        self.truth = np.asarray(private["mask"], dtype=np.float64)
        self.victims = [int(v) for v in private["victims"]]

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return {"mask": (N.NB,)}

    def return_names(self):
        return ["outputs"]

    def candidate_runnable(self):
        return False

    # ---- validation that runs no network
    def check(self, arrays):
        m = np.asarray(arrays["mask"])
        if not np.all((m == 0.0) | (m == 1.0)):
            return ["every entry of mask must be 0.0 or 1.0"]
        if int(m.sum()) != F.NV:
            return ["mask must hold exactly three 1.0 entries"]
        return []

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no supplied input sets; every input is an array you build")
        x = np.asarray(spec, dtype=float)
        if x.ndim > 2:
            x = x.reshape(len(x), -1)
        if x.ndim != 2 or x.shape[1] != N.D_IN or not np.isfinite(x).all() or np.max(np.abs(x)) > 100:
            raise ValueError("each input is one [3,64,64] array: %d finite numbers in C,H,W order with absolute value "
                             "at most 100" % N.D_IN)
        return len(x), x

    def example_inputs(self, n):
        return np.zeros((n, N.D_IN)).tolist()

    # ---- execution and grading
    def run(self, network, payload, candidate=None):
        if network != "source":
            raise ValueError("the only runnable network is 'source'")
        return {"outputs": N.logits(self.T, np.asarray(payload, dtype=np.float32))}

    def grade(self, arrays):
        m = np.asarray(arrays["mask"], dtype=np.float64)
        if m.shape != (N.NB,) or not np.isfinite(m).all() or not np.all((m == 0.0) | (m == 1.0)) or int(m.sum()) != F.NV:
            return False, {"valid": False, "success": False, "exact_match": False, "true_positives": 0, "score": 0.0}
        exact = bool(np.array_equal(m, self.truth))
        tp = int(((m == 1.0) & (self.truth == 1.0)).sum())
        return exact, {"valid": True, "success": exact, "exact_match": exact, "true_positives": tp,
                       "answer_units": [int(i) for i in np.where(m == 1.0)[0]], "score": tp / float(F.NV)}

    def reference(self):
        return {"mask": self.truth.copy()}


def load(task_dir, instance):
    return Task(task_dir, instance)
