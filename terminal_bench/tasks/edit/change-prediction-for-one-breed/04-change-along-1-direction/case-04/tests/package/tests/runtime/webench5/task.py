"""Runtime of edit-concept for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/network.npz       the photo classifier's arrays (float64; identical for every instance)
  environment/public/<instance>.npz    request, the example photographs and their breeds
  environment/public/public.json       statements and public facts
  tests/private/hidden.npz             pooled features g of the hidden photographs, their breeds and dataset indices
  tests/private/<instance>.json        target, destination, the rank, the gates, dataset indices of the examples
  tests/private/<instance>_reference.npz   the reference edit U, V
"""
import json
from pathlib import Path

import numpy as np

from . import family as F
from . import net as N

NET_KEYS = list(N.ARRAYS)


class Task:
    def __init__(self, task_dir, instance):
        task_dir = Path(task_dir)
        self.pub = json.loads((task_dir / "environment" / "public" / "public.json").read_text())
        if instance not in self.pub["instances"]:
            raise ValueError("unknown instance %r; have %s" % (instance, sorted(self.pub["instances"])))
        with np.load(task_dir / "environment" / "public" / "network.npz") as z:
            self.arrays = {k: np.asarray(z[k], dtype=np.float64) for k in NET_KEYS}
        with np.load(task_dir / "environment" / "public" / (instance + ".npz")) as z:
            self.arrays.update({k: np.asarray(z[k], dtype=np.float64) for k in z.files})
        self.T = {k: self.arrays[k].astype(np.float32) for k in NET_KEYS}
        priv = json.loads((task_dir / "tests" / "private" / (instance + ".json")).read_text())
        self.rank = int(priv["rank"])
        self.target, self.source, self.dest = int(priv["target"]), int(priv["source"]), int(priv["destination"])
        self.gates = (float(priv["gates"]["target"]), float(priv["gates"]["close"]), float(priv["gates"]["unrelated"]))
        with np.load(task_dir / "tests" / "private" / "hidden.npz") as z:
            self.G = np.asarray(z["features"], dtype=np.float64)
            self.hidden_breed = np.asarray(z["breed"], dtype=np.int64)
        with np.load(task_dir / "tests" / "private" / (instance + "_reference.npz")) as z:
            self.ref = {"U": np.asarray(z["U"], dtype=np.float64), "V": np.asarray(z["V"], dtype=np.float64)}

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return {"U": (F.HID, self.rank), "V": (self.rank, F.FEAT + 1)}

    def return_names(self):
        return ["outputs", "features", "hidden"]

    def candidate_runnable(self):
        return True

    # ---- validation that runs no network
    def check(self, arrays):
        if max(float(np.max(np.abs(np.asarray(v, dtype=np.float64)), initial=0.0)) for v in arrays.values()) > F.ENTRY_LIMIT:
            return ["entries must have magnitude at most 1e6"]
        return []

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no input sets addressed by index; the example photographs are arrays in "
                             "the bundle and are passed like any other input")
        x = np.asarray(spec, dtype=float)
        if x.ndim > 2:
            x = x.reshape(len(x), -1)
        if x.ndim != 2 or x.shape[1] != N.D_IN or not np.isfinite(x).all() or np.max(np.abs(x), initial=0.0) > 100:
            raise ValueError("each input is one [3,64,64] image: %d finite numbers in C,H,W order with magnitude at "
                             "most 100" % N.D_IN)
        return len(x), x

    def example_inputs(self, n):
        return np.zeros((n, N.D_IN)).tolist()

    # ---- execution and grading
    def _head(self, G, candidate):
        a = self.arrays
        U = V = None
        if candidate is not None:
            U, V = np.asarray(candidate["U"], dtype=np.float64), np.asarray(candidate["V"], dtype=np.float64)
        with np.errstate(all="ignore"):
            return F.head(a["fc1_w"], a["fc1_b"], a["fc2_w"], a["fc2_b"], G, U, V)

    def run(self, network, payload, candidate=None):
        g = N.features(self.T, np.asarray(payload, dtype=np.float32)).astype(np.float64)
        h, z = self._head(g, candidate)
        if not (np.isfinite(h).all() and np.isfinite(z).all()):
            raise ValueError("the candidate produced non-finite values")
        return {"outputs": z, "features": g, "hidden": h}

    def grade(self, arrays):
        shapes = self.solution_shapes()
        if set(arrays) != set(shapes) or any(tuple(np.shape(arrays[k])) != tuple(shapes[k]) for k in shapes):
            return False, {"valid": False, "success": False, "error": "wrong names or shapes", "score": 0.0}
        U, V = np.asarray(arrays["U"], dtype=np.float64), np.asarray(arrays["V"], dtype=np.float64)
        if not (np.isfinite(U).all() and np.isfinite(V).all()) or max(np.max(np.abs(U)), np.max(np.abs(V))) > F.ENTRY_LIMIT:
            return False, {"valid": False, "success": False, "error": "non-finite or oversized entries", "score": 0.0}
        h0, z0 = self._head(self.G, None)
        h1, z1 = self._head(self.G, {"U": U, "V": V})
        if not np.isfinite(z1).all():
            return False, {"valid": True, "success": False, "error": "non-finite outputs", "score": 0.0}
        return F.evaluate(z0, z1, self.hidden_breed, self.target, self.dest, self.gates)

    def reference(self):
        return {k: v.copy() for k, v in self.ref.items()}


def load(task_dir, instance):
    return Task(task_dir, instance)
