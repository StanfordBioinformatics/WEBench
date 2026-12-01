"""Runtime of construct-from-trunk for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/<instance>.npz          the network's arrays (trunk, attn_q, fc1, fc2 with 20 rows); the same
                                             file at every level of the family
  environment/public/public.json             statements and public facts
  tests/private/<instance>_photos.npz        fc1 activations of the hidden photographs (float32; the trunk and fc1
                                             are fixed, so these determine every head's predictions), their breed
                                             (output unit 0..19, or 20 for the unseen breed) and photo ids; the same
                                             file at every level
  tests/private/<instance>.npz               this level's class of each output unit, the reference head and the
                                             reference's per-photograph correctness
"""
import json
from pathlib import Path

import numpy as np

from . import grading as G
from . import net as N

MAX_ABS = 1e6


class Task:
    def __init__(self, task_dir, instance):
        task_dir = Path(task_dir)
        self.pub = json.loads((task_dir / "environment" / "public" / "public.json").read_text())
        if instance not in self.pub["instances"]:
            raise ValueError("unknown instance %r; have %s" % (instance, sorted(self.pub["instances"])))
        self.level = int(self.pub["level"])
        self.info = self.pub["instances"][instance]
        self.K = int(self.info["classes"])
        with np.load(task_dir / "environment" / "public" / (instance + ".npz")) as z:
            self.arrays = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        self.T = {k: self.arrays[k].astype(np.float32) for k in self.arrays}
        with np.load(task_dir / "tests" / "private" / (instance + "_photos.npz")) as z:
            ph = {k: z[k] for k in z.files}
        with np.load(task_dir / "tests" / "private" / (instance + ".npz")) as z:
            pr = {k: z[k] for k in z.files}
        cls = pr["class_of_unit"].astype(np.int64)
        h, unit = ph["known_h"], ph["known_unit"].astype(np.int64)
        if self.level == 4:
            h = np.concatenate([h, ph["new_h"]])
            unit = np.concatenate([unit, np.full(len(ph["new_h"]), 20)])
            cls = np.append(cls, 20)
        self.h = h.astype(np.float32)
        self.unit = unit
        self.y = cls[unit]
        self.ref = {"new_fc2_w": pr["ref_w"].astype(np.float64), "new_fc2_b": pr["ref_b"].astype(np.float64)}
        self.ref_correct = pr["ref_correct"].astype(bool)
        self.gates = [(str(n), self.unit < 20 if n == "known" else self.unit == 20, float(g))
                      for n, g in zip(pr["gate_names"], pr["gate_points"])]

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return {"new_fc2_w": (self.K, N.FEAT), "new_fc2_b": (self.K,)}

    def return_names(self):
        return ["outputs", "pooled", "fc1"]

    def candidate_runnable(self):
        return True

    # ---- validation that runs no network
    def check(self, arrays):
        big = [k for k, v in arrays.items() if np.max(np.abs(np.asarray(v, dtype=np.float64))) > MAX_ABS]
        return ["%s has entries with magnitude above %g" % (k, MAX_ABS) for k in big]

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no supplied input sets")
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
        g = N.pooled(self.T, np.asarray(payload, dtype=np.float32))
        h = N.fc1(self.T, g)
        if candidate is None:
            if network != "source":
                raise ValueError("unknown network %r" % network)
            w, b = self.arrays["fc2_w"], self.arrays["fc2_b"]
        else:
            w, b = np.asarray(candidate["new_fc2_w"], np.float64), np.asarray(candidate["new_fc2_b"], np.float64)
        return {"outputs": N.head(h, w, b), "pooled": g.astype(np.float64), "fc1": h.astype(np.float64)}

    def grade(self, arrays):
        w = np.asarray(arrays["new_fc2_w"], dtype=np.float64)
        b = np.asarray(arrays["new_fc2_b"], dtype=np.float64)
        if w.shape != (self.K, N.FEAT) or b.shape != (self.K,) or not (np.isfinite(w).all() and np.isfinite(b).all()) \
                or max(np.abs(w).max(), np.abs(b).max()) > MAX_ABS:
            return False, {"valid": False, "success": False, "error": "malformed answer", "score": 0.0}
        return G.evaluate(w, b, self.h, self.y, self.ref_correct, self.gates, self.unit, self.K)

    def reference(self):
        return {k: v.copy() for k, v in self.ref.items()}


def load(task_dir, instance):
    return Task(task_dir, instance)
