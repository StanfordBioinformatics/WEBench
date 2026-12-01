"""Runtime of read-confusion-map for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/<instance>.npz   the network's arrays, and the supplied photographs of this level (if any)
  environment/public/public.json      statements and public facts
  tests/private/<instance>.npz        truth [8], graded [8], ref_S [8,8]
"""
import json
from pathlib import Path

import numpy as np

from . import net as N


class Task:
    def __init__(self, task_dir, instance):
        task_dir = Path(task_dir)
        self.pub = json.loads((task_dir / "environment" / "public" / "public.json").read_text())
        if instance not in self.pub["instances"]:
            raise ValueError("unknown instance %r; have %s" % (instance, sorted(self.pub["instances"])))
        with np.load(task_dir / "environment" / "public" / (instance + ".npz")) as z:
            self.arrays = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        self.T = {k: self.arrays[k].astype(np.float32) for k in N.ARRAYS}
        with np.load(task_dir / "tests" / "private" / (instance + ".npz")) as z:
            self.truth = z["truth"].astype(np.int64)
            self.graded = z["graded"].astype(bool)
            self.ref_S = z["ref_S"].astype(np.float64)

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return {"S": (N.NB, N.NB)}

    def return_names(self):
        return ["outputs"]

    def candidate_runnable(self):
        return False

    # ---- validation that runs no network
    def check(self, arrays):
        return []

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no input sets addressed by index; supplied photographs, if any, are arrays "
                             "in the bundle and are passed like any other input")
        x = np.asarray(spec, dtype=float)
        if x.ndim > 2:
            x = x.reshape(len(x), -1)
        if x.ndim != 2 or x.shape[1] != N.D_IN or not np.isfinite(x).all() or np.max(np.abs(x)) > 100:
            raise ValueError("each input is one [3,64,64] image: %d finite numbers in C,H,W order with magnitude at most 100" % N.D_IN)
        return len(x), x

    def example_inputs(self, n):
        return np.zeros((n, N.D_IN)).tolist()

    # ---- execution and grading
    def run(self, network, payload, candidate=None):
        return {"outputs": N.logits(self.T, np.asarray(payload, dtype=np.float32))}

    def grade(self, arrays):
        pred = np.asarray(arrays["S"], dtype=np.float64).argmax(axis=1)
        right = (pred == self.truth) | ~self.graded
        k = int(right.sum())
        return k == N.NB, {"valid": True, "success": k == N.NB, "breeds_correct": k, "breeds": N.NB,
                           "breeds_graded": int(self.graded.sum()), "score": k / N.NB}

    def reference(self):
        return {"S": self.ref_S.copy()}


def load(task_dir, instance):
    return Task(task_dir, instance)
