"""Runtime of verify-photo for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/public.json            statements and public facts
  environment/public/<instance>_network.npz the given network (17 arrays; the same file at the four levels)
  environment/public/<instance>.npz         the 10 edits edit0_dw .. edit9_dw [20,128]
  tests/private/<instance>.json             truth, per-claim recall changes and intervals, how each edit was made
  tests/private/<instance>_hidden.npz       fc1 activations and labels of the hidden photographs (the same file at the
                                            four levels), and the photo ids
  tests/private/<instance>.npz              per claim: correctness of the given and of the edited network on the hidden
                                            photographs of its breed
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
        self._T = {k: self.arrays[k].astype(np.float32) for k in F.NET_KEYS if k not in ("fc2_w", "fc2_b")}

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return {"raises": (F.NE,)}

    def return_names(self):
        return ["outputs"]

    def candidate_runnable(self):
        return False

    # ---- validation that runs no network
    def check(self, arrays):
        if set(arrays) != {"raises"}:
            return ["the answer must hold exactly one array, raises"]
        a = np.asarray(arrays["raises"])
        if tuple(a.shape) != (F.NE,):
            return ["raises has shape %s, expected (10,)" % (tuple(a.shape),)]
        if a.dtype != np.float64:
            return ["raises has dtype %s, expected float64" % a.dtype]
        if not np.all(np.isfinite(a)) or not np.all((a == 0.0) | (a == 1.0)):
            return ["every entry of raises must be 0.0 or 1.0"]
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

    # ---- execution and grading
    def run(self, network, payload, candidate=None):
        if network not in self.executable():
            raise ValueError("runnable networks: %s" % ", ".join(self.executable()))
        h = N.fc1(self._T, N.pooled(self._T, np.asarray(payload, dtype=np.float32)))
        return {"outputs": N.head(h, self.arrays["fc2_w"], self.arrays["fc2_b"])}

    def grade(self, arrays):
        errors = self.check({k: np.asarray(v) for k, v in arrays.items()})
        if errors:
            return False, {"valid": False, "errors": errors, "success": False, "score": 0.0}
        a = np.asarray(arrays["raises"], dtype=np.float64)
        right = a == self.truth
        k = int(right.sum())
        per = [{"edit": j, "breed": c["breed"], "raises": int(self.truth[j]), "answer": int(a[j]), "right": bool(right[j]),
                "recall_change_pp": c["change_pp"], "ci95_pp": [c["lo_pp"], c["hi_pp"]], "n_photos": c["n"]}
               for j, c in enumerate(self.private["claims"])]
        m = {"valid": True, "success": k == F.NE, "claims_right": k, "claims": F.NE,
             "false_raises": int(((a == 1) & (self.truth == 0)).sum()),
             "false_lowers": int(((a == 0) & (self.truth == 1)).sum()),
             "score": k / F.NE, "per_claim": per}
        return k == F.NE, m

    def reference(self):
        return {"raises": self.truth.copy()}


def load(task_dir, instance):
    return Task(task_dir, instance)
