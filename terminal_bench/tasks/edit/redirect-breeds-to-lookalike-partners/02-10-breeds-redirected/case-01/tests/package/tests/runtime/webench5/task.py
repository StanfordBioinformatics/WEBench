"""Runtime of edit-redirect for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/<instance>_network.npz  the network's arrays (trunk, attn_q, fc1, fc2 with 20 rows); the same
                                             file at every level of the family (hard link)
  environment/public/<instance>.npz          redirect [m,2]: column 0 the unit of a redirected breed b, column 1 the
                                             unit a its photographs must receive
  environment/public/public.json             statements and public facts
  tests/private/<instance>_photos.npz        fc1 activations of the hidden photographs (float32; the trunk and fc1
                                             are fixed, so these determine every head's predictions), their breed
                                             (output unit 0..19) and photo ids; the same file at every level
  tests/private/<instance>.npz               this level's required unit of each breed (class_of_unit), the reference
                                             head, its per-photograph predictions and correctness, and the two gates
"""
import json
from pathlib import Path

import numpy as np

from . import grading as G
from . import net as N

MAX_ABS = 1e6
N_UNITS = 20


class Task:
    def __init__(self, task_dir, instance):
        task_dir = Path(task_dir)
        self.pub = json.loads((task_dir / "environment" / "public" / "public.json").read_text())
        if instance not in self.pub["instances"]:
            raise ValueError("unknown instance %r; have %s" % (instance, sorted(self.pub["instances"])))
        self.level = int(self.pub["level"])
        self.info = self.pub["instances"][instance]
        self.K = N_UNITS
        pub_dir = task_dir / "environment" / "public"
        with np.load(pub_dir / (instance + "_network.npz")) as z:
            self.arrays = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        with np.load(pub_dir / (instance + ".npz")) as z:
            self.arrays["redirect"] = np.asarray(z["redirect"], dtype=np.float64)
        self.T = {k: self.arrays[k].astype(np.float32) for k in self.arrays if k != "redirect"}
        with np.load(task_dir / "tests" / "private" / (instance + "_photos.npz")) as z:
            ph = {k: z[k] for k in z.files}
        with np.load(task_dir / "tests" / "private" / (instance + ".npz")) as z:
            pr = {k: z[k] for k in z.files}
        self.target = pr["class_of_unit"].astype(np.int64)
        self.h = ph["known_h"].astype(np.float32)
        self.unit = ph["known_unit"].astype(np.int64)
        self.y = self.target[self.unit]
        self.redirected = np.isin(self.unit, np.nonzero(self.target != np.arange(N_UNITS))[0])
        self.ref = {"new_fc2_w": pr["ref_w"].astype(np.float64), "new_fc2_b": pr["ref_b"].astype(np.float64)}
        self.ref_correct = pr["ref_correct"].astype(bool)
        masks = {"redirect": self.redirected, "preserve": ~self.redirected}
        self.gates = [(str(n), masks[str(n)], float(g)) for n, g in zip(pr["gate_names"], pr["gate_points"])]

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return {"new_fc2_w": (N_UNITS, N.FEAT), "new_fc2_b": (N_UNITS,)}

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
        if w.shape != (N_UNITS, N.FEAT) or b.shape != (N_UNITS,) or not (np.isfinite(w).all() and np.isfinite(b).all()) \
                or max(np.abs(w).max(), np.abs(b).max()) > MAX_ABS:
            return False, {"valid": False, "success": False, "error": "malformed answer", "score": 0.0}
        ok, m = G.evaluate(w, b, self.h, self.y, self.ref_correct, self.gates, self.unit, N_UNITS)
        if m.get("valid") and "error" not in m:
            pred = N.head(self.h, w, b).argmax(1)
            m["per_redirect"] = [{"breed_unit": int(u), "target_unit": int(self.target[u]),
                                  "photos": int((self.unit == u).sum()),
                                  "share_to_target": round(float((pred[self.unit == u] == self.target[u]).mean()), 4),
                                  "reference_share_to_target": round(float(self.ref_correct[self.unit == u].mean()), 4)}
                                 for u in np.nonzero(self.target != np.arange(N_UNITS))[0]]
            m["predicted_redirected_unit_share"] = round(float(np.isin(pred, [r["breed_unit"] for r in m["per_redirect"]]).mean()), 5)
        return ok, m

    def reference(self):
        return {k: v.copy() for k, v in self.ref.items()}


def load(task_dir, instance):
    return Task(task_dir, instance)
