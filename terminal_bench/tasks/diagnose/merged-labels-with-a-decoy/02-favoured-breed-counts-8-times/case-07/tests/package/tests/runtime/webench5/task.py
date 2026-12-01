"""Runtime of diagnose-merged-decoy for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/public.json          statements and public facts
  environment/public/<instance>.npz       the head of this level: fc1_w, fc1_b, fc2_w, fc2_b (float64)
  environment/public/<instance>_trunk.npz the trunk: conv1_w .. conv6_b, attn_q (float64); the same file at every
                                          level of the instance (the fine-tune changed only the head)
  tests/private/<instance>.json           the true class-to-training-label matrix, the pattern, the groups and the
                                          weighted breeds
The solver sees the union of the two npz files as one set of arrays.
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
        arrays = {}
        for f in (instance + "_trunk.npz", instance + ".npz"):
            with np.load(task_dir / "environment" / "public" / f) as z:
                arrays.update({k: np.asarray(z[k], dtype=np.float64) for k in z.files})
        if set(arrays) != set(N.ARRAYS):
            raise ValueError("instance arrays differ from the architecture: %s" % sorted(set(arrays) ^ set(N.ARRAYS)))
        self.arrays = {k: arrays[k] for k in N.ARRAYS}               # canonical order
        self.T = {k: v.astype(np.float32) for k, v in self.arrays.items()}
        private = json.loads((task_dir / "tests" / "private" / (instance + ".json")).read_text())
        self.truth = np.asarray(private["M"], dtype=np.float64)
        self.groups = [list(map(int, g)) for g in private["groups"]]

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return {"M": (N.NB, N.NB)}

    def return_names(self):
        return ["outputs"]

    def candidate_runnable(self):
        return False

    # ---- validation that runs no network
    def check(self, arrays):
        M = np.asarray(arrays["M"])
        if not np.all((M == 0.0) | (M == 1.0)):
            return ["every entry of M must be 0.0 or 1.0"]
        if not np.all(M.sum(axis=1) == 1.0):
            return ["every row of M must hold exactly one 1.0"]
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
        M = np.asarray(arrays["M"], dtype=np.float64)
        if M.shape != (N.NB, N.NB) or not np.isfinite(M).all():
            return False, {"valid": False, "success": False, "groups_correct": 0, "groups": 3, "score": 0.0}
        rows = [bool(np.array_equal(M[c], self.truth[c])) for c in range(N.NB)]
        group_ok = [all(rows[c] for c in g) for g in self.groups]
        exact = bool(np.array_equal(M, self.truth))
        truth_state, answer_state = F.group_state(self.groups, self.truth), F.group_state(self.groups, M)
        merged = [s != "healthy" for s in truth_state]
        return exact, {
            "valid": True, "success": exact, "exact_match": exact,
            "groups_correct": int(sum(group_ok)), "groups": 3, "group_correct": group_ok,
            "group_truth": truth_state, "group_answer": answer_state,
            "merged_groups_true": int(sum(merged)),
            "merged_detected": [ (a != "healthy") == m for a, m in zip(answer_state, merged)],
            "rows_correct": int(sum(rows)), "row_correct": rows,
            "score": sum(group_ok) / 3.0}

    def reference(self):
        return {"M": self.truth.copy()}


def load(task_dir, instance):
    return Task(task_dir, instance)
