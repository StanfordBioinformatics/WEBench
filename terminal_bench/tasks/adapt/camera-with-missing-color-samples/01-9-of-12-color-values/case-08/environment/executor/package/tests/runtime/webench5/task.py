"""Runtime of adapt-mosaic for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/<instance>.npz   the source network's 35 arrays (the same file at every level: matched instances)
  environment/public/public.json      statements; per instance the camera array cam_resp [2, 2, 3, 3] of the level
                                      (multiples of 1/256, exact in JSON); public_arrays() returns both together
  tests/private/photos.npz            the hidden photographs (uint8 [600, 64, 64, 3]) and their breeds; shared by
                                      every instance of the family
  tests/private/<instance>.npz        reference network (the arrays in which it differs from the source) and the
                                      source's logits on the hidden photographs
  tests/private/<instance>.json       build record (network, filter draw, reference training, checks)
"""
import json
from pathlib import Path

import numpy as np

from . import family as F
from . import net as N

MAX_ABS = 1e6


class Task:
    def __init__(self, task_dir, instance):
        task_dir = Path(task_dir)
        self.pub = json.loads((task_dir / "environment" / "public" / "public.json").read_text())
        if instance not in self.pub["instances"]:
            raise ValueError("unknown instance %r; have %s" % (instance, sorted(self.pub["instances"])))
        self.level = int(self.pub["level"])
        self.gate = float(self.pub["instances"][instance]["gate"])
        with np.load(task_dir / "environment" / "public" / (instance + ".npz")) as z:
            self.source = {k: np.asarray(z[k], dtype=np.float64) for k in N.NAMES}
        self.cam = {"cam_resp": np.asarray(self.pub["instances"][instance]["cam_resp"], dtype=np.float64)}
        self.private_dir = task_dir / "tests" / "private"
        with np.load(self.private_dir / (instance + ".npz")) as z:
            # the reference is stored as the arrays in which it differs from the source
            self.ref = {k: np.asarray(z["ref_" + k], dtype=np.float64) if ("ref_" + k) in z.files else self.source[k].copy()
                        for k in N.NAMES}
            self.source_logits = np.asarray(z["source_logits"], dtype=np.float64)
        self.source_pred = self.source_logits.argmax(axis=1)
        self._inputs = None

    # ---- what the solver may see
    def public_arrays(self):
        out = dict(self.source)
        out.update(self.cam)
        return out

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return dict(N.ARRAYS)

    def return_names(self):
        return ["outputs"]

    def candidate_runnable(self):
        return True

    # ---- validation that runs no network
    def check(self, arrays):
        errors = []
        for k in N.NAMES:
            if k in arrays and np.max(np.abs(np.asarray(arrays[k], dtype=np.float64)), initial=0.0) > MAX_ABS:
                errors.append("%s has entries with magnitude above %g" % (k, MAX_ABS))
        for k in N.NAMES:
            if k.endswith("_var") and k in arrays and np.min(np.asarray(arrays[k], dtype=np.float64), initial=0.0) < 0:
                errors.append("%s has negative entries (a variance must be at least 0)" % k)
        return errors

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no supplied input sets")
        x = np.asarray(spec, dtype=float)
        if x.ndim > 2:
            x = x.reshape(len(x), -1)
        if x.ndim != 2 or x.shape[1] != N.D_IN or not np.isfinite(x).all() or np.max(np.abs(x)) > 100:
            raise ValueError("each input is one [3,64,64] image in standardised pixel space: %d finite numbers in "
                             "C,H,W order with magnitude at most 100" % N.D_IN)
        return len(x), x

    def example_inputs(self, n):
        return np.zeros((n, N.D_IN)).tolist()

    # ---- execution and grading
    def run(self, network, payload, candidate=None):
        T = self.source if candidate is None else candidate
        with np.errstate(all="ignore"):
            out = N.logits(T, np.asarray(payload, dtype=np.float32))
        if not np.isfinite(out).all():
            raise ValueError("the network produced non-finite outputs")
        return {"outputs": out}

    def camera_inputs(self):
        """Standardised camera images of the hidden photographs (float32), computed once."""
        if self._inputs is None:
            with np.load(self.private_dir / "photos.npz") as z:
                p = F.photos01(z["images"])
                self.breed = np.asarray(z["breed"], dtype=np.int64)
            self._inputs = F.standardise(F.camera(p, self.cam["cam_resp"])).astype(np.float32)
        return self._inputs

    def grade(self, arrays):
        c = {k: np.asarray(arrays[k], dtype=np.float64) for k in arrays}
        shapes = self.solution_shapes()
        if set(c) != set(shapes) or any(tuple(c[k].shape) != tuple(shapes[k]) for k in shapes):
            return False, {"valid": False, "success": False, "error": "wrong tensor names or shapes", "score": 0.0}
        if any(not np.isfinite(v).all() for v in c.values()) or self.check(c):
            return False, {"valid": False, "success": False, "error": "non-finite, too large or invalid entries",
                           "score": 0.0}
        X = self.camera_inputs()
        with np.errstate(all="ignore"):
            L = N.logits(c, X)
        if not np.isfinite(L).all():
            return False, {"valid": True, "success": False, "error": "non-finite outputs on the hidden photographs",
                           "score": 0.0}
        pred = L.argmax(axis=1)
        same = pred == self.source_pred
        n, k = len(same), int(same.sum())
        lo, hi = F.wilson(k, n)
        ok = lo >= self.gate
        per_class = [float(same[self.source_pred == j].mean()) if np.any(self.source_pred == j) else None
                     for j in range(N.K)]
        per_breed = [float(same[self.breed == j].mean()) for j in range(N.K)]
        return ok, {"valid": True, "success": bool(ok), "agreement": k / n, "agreeing_photos": k, "photos": n,
                    "wilson95_low": lo, "wilson95_high": hi, "gate": self.gate,
                    "agreement_by_source_class": per_class, "agreement_by_true_breed": per_breed,
                    "photos_by_source_class": [int(np.sum(self.source_pred == j)) for j in range(N.K)],
                    "answer_accuracy_on_true_breed": float(np.mean(pred == self.breed)),
                    "source_accuracy_on_true_breed": float(np.mean(self.source_pred == self.breed)),
                    "per_photo_agree": same.astype(int).tolist(), "per_photo_answer_class": pred.tolist(),
                    "score": k / n}

    def reference(self):
        return dict(self.ref)


def load(task_dir, instance):
    return Task(task_dir, instance)
