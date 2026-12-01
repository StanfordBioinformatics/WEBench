"""Runtime of read-unit-anchors for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/<instance>.npz   the network's 17 arrays and names_onehot [12,30] (float64; the same file, hard
                                      linked, at every level)
  environment/public/public.json      statements, public facts and known_units [12] of each instance (the level's
                                      axis; served as a float64 array after the others): known_units[u] = listed-breed
                                      index of unit u when unit u is named, -1 otherwise
  tests/private/<instance>.npz        truth [12] (truth[u] = listed breed of unit u), ref_S [12,12], anchor_order [12],
                                      named [12] and the per-photo record of the reference

Gate (exact, no photographs): the maximum-total-score one-to-one matching of S is the true assignment on all 12 units
and no other matching has the same total (a tie fails).
"""
import json
from pathlib import Path

import numpy as np

from . import net as N

MAX_ABS_INPUT = 100.0
MAX_ABS_S = 1e6


def lsa_max(S):
    """Exact maximum-total one-to-one matching (Hungarian, O(n^3)), NumPy only. Returns col with unit u -> col[u]."""
    C = -np.asarray(S, np.float64)
    n = C.shape[0]
    u = np.zeros(n + 1); v = np.zeros(n + 1); p = np.zeros(n + 1, np.int64); way = np.zeros(n + 1, np.int64)
    for i in range(1, n + 1):
        p[0] = i; j0 = 0; minv = np.full(n + 1, np.inf); used = np.zeros(n + 1, bool)
        while True:
            used[j0] = True; i0 = p[j0]; delta = np.inf; j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = C[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur; way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]; j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta; v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]; p[j0] = p[j1]; j0 = j1
            if j0 == 0:
                break
    col = np.empty(n, np.int64)
    for j in range(1, n + 1):
        col[p[j] - 1] = j - 1
    return col


def total(S, a):
    return float(np.asarray(S, np.float64)[np.arange(len(a)), a].sum())


def best_other(S, a):
    """Largest total of a matching different from a: every other matching drops at least one pair (u, a[u])."""
    best = -np.inf
    low = -4.0 * MAX_ABS_S * len(a)
    for u in range(len(a)):
        S2 = np.array(S, np.float64)
        S2[u, a[u]] = low
        b = lsa_max(S2)
        if b[u] != a[u]:
            best = max(best, total(S, b))
    return best


class Task:
    def __init__(self, task_dir, instance):
        task_dir = Path(task_dir)
        self.pub = json.loads((task_dir / "environment" / "public" / "public.json").read_text())
        if instance not in self.pub["instances"]:
            raise ValueError("unknown instance %r; have %s" % (instance, sorted(self.pub["instances"])))
        with np.load(task_dir / "environment" / "public" / (instance + ".npz")) as z:   # shared by all levels
            self.arrays = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        self.arrays["known_units"] = np.asarray(self.pub["instances"][instance]["known_units"], dtype=np.float64)
        self.T = {k: self.arrays[k].astype(np.float32) for k in N.ARRAYS}
        with np.load(task_dir / "tests" / "private" / (instance + ".npz")) as z:
            self.truth = z["truth"].astype(np.int64)
            self.ref_S = z["ref_S"].astype(np.float64)
            self.named = z["named"].astype(bool)
        self.known = self.arrays["known_units"].astype(np.int64)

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
        S = np.asarray(arrays["S"], dtype=np.float64)
        if S.shape != (N.NB, N.NB) or not np.isfinite(S).all():
            return ["S must be a finite [12,12] array"]
        if np.abs(S).max() > MAX_ABS_S:
            return ["every entry of S must have magnitude at most 1e6"]
        return []

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no input sets addressed by index; no photographs are supplied")
        x = np.asarray(spec, dtype=float)
        if x.ndim > 2:
            x = x.reshape(len(x), -1)
        if x.ndim != 2 or x.shape[1] != N.D_IN or not np.isfinite(x).all() or np.max(np.abs(x)) > MAX_ABS_INPUT:
            raise ValueError("each input is one [3,64,64] image: %d finite numbers in C,H,W order with magnitude at "
                             "most 100" % N.D_IN)
        return len(x), x

    def example_inputs(self, n):
        return np.zeros((n, N.D_IN)).tolist()

    # ---- execution and grading
    def run(self, network, payload, candidate=None):
        if network != "source":
            raise ValueError("only the source network can be run")
        return {"outputs": N.logits(self.T, np.asarray(payload, dtype=np.float32))}

    def grade(self, arrays):
        S = np.asarray(arrays["S"], dtype=np.float64)
        errors = self.check({"S": S}) if S.shape == (N.NB, N.NB) else ["S must be a finite [12,12] array"]
        if errors:
            return False, {"valid": False, "success": False, "errors": errors}
        a = lsa_max(S)
        right = a == self.truth
        t_true = total(S, self.truth)
        t_other = best_other(S, self.truth)
        unique = bool(t_true > t_other)
        ok = bool(right.all() and unique)
        free = ~self.named
        return ok, {
            "valid": True, "success": ok, "units_correct": int(right.sum()), "units": N.NB,
            "named_units": int(self.named.sum()), "unnamed_units_correct": int((right & free).sum()),
            "unnamed_units": int(free.sum()), "true_matching_unique_maximum": unique,
            "total_true_matching": t_true, "total_best_other_matching": t_other,
            "margin_true_minus_best_other": t_true - t_other,
            "per_unit_matched_breed": [int(v) for v in a], "per_unit_correct": [bool(v) for v in right],
            "score": float(right.sum()) / N.NB,
        }

    def reference(self):
        return {"S": self.ref_S.copy()}


def load(task_dir, instance):
    return Task(task_dir, instance)
