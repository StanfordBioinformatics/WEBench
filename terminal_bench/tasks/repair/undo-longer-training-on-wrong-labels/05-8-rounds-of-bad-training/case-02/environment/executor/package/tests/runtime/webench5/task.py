"""Runtime of repair-trajectory for the harness (trusted side; the solver never sees this file).

A task package holds, per instance <name>:
  environment/public/<name>.npz            fc1_w, fc1_b, fc2_w, fc2_b (the damaged head of this level), mislabel_matrix
  environment/public/trunk_<name>.npz      conv1_w .. conv6_b, attn_q (the healthy trunk; the same file at every level)
  environment/public/public.json           statements and public facts
  tests/private/photos_<name>.npz          hidden test photos as trunk features G_test, their breeds y_test, their
                                           indices in the photo set, the healthy head and its per-photo correctness
                                           (the same file at every level)
  tests/private/<name>.npz                 the reference edit of this level, per-photo correctness of the given network
  tests/private/<name>.json                classes (victims, targets, unaffected), checkpoint, network record
The solver's arrays are the union of the two public files. All arrays the solver sees are float64.
"""
import hashlib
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
        info = self.pub["instances"][instance]
        arrays = {}
        for f in (info["files"]["head"], info["files"]["trunk"]):
            with np.load(task_dir / "environment" / "public" / f) as z:
                arrays.update({k: np.asarray(z[k], dtype=np.float64) for k in z.files})
        self.arrays = {k: arrays[k] for k in list(N.TRUNK) + list(N.HEAD) + ["mislabel_matrix"]}
        self.T = {k: self.arrays[k].astype(np.float32) for k in N.TRUNK}
        self.W1, self.W2 = N.head_matrices(self.arrays)
        priv = json.loads((task_dir / "tests" / "private" / (instance + ".json")).read_text())
        self.classes = {k: [int(c) for c in priv["classes"][k]] for k in ("victims", "targets", "unaffected")}
        with np.load(task_dir / "tests" / "private" / priv["photos_file"]) as z:
            self.G = z["G_test"].astype(np.float64)
            self.y = z["y_test"].astype(np.int64)
            self.healthy_correct = z["healthy_correct"].astype(bool)
        with np.load(task_dir / "tests" / "private" / (instance + ".npz")) as z:
            self.ref = {k: z["ref_" + k].astype(np.float64) for k in F.SHAPES}
        self._cache = (None, None)

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return dict(F.SHAPES)

    def return_names(self):
        return ["outputs"]

    def candidate_runnable(self):
        return True

    # ---- validation that runs no network
    def check(self, arrays):
        return F.format_errors({k: np.asarray(v) for k, v in arrays.items()})

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no supplied input sets")
        x = np.asarray(spec, dtype=float)
        if x.ndim > 2:
            x = x.reshape(len(x), -1)
        if x.ndim != 2 or x.shape[1] != N.D_IN or not np.isfinite(x).all() or np.max(np.abs(x), initial=0.0) > F.INPUT_LIMIT:
            raise ValueError("each input is one [3,64,64] image: %d finite numbers in C,H,W order with magnitude at "
                             "most 100" % N.D_IN)
        return len(x), x

    def example_inputs(self, n):
        return np.zeros((n, N.D_IN)).tolist()

    # ---- execution and grading
    def _features(self, payload):
        x = np.asarray(payload, dtype=np.float32)
        key = hashlib.sha256(x.tobytes()).hexdigest()
        if self._cache[0] != key:
            self._cache = (key, N.features(self.T, x))
        return self._cache[1]

    def run(self, network, payload, candidate=None):
        G = self._features(payload)
        if candidate is None:
            if network != "source":
                raise ValueError("unknown network %r" % network)
            return {"outputs": N.head(self.W1, self.W2, G)}
        errs = F.format_errors({k: np.asarray(v) for k, v in candidate.items()})
        if errs:
            raise ValueError("; ".join(errs))
        with np.errstate(all="ignore"):
            out = N.head(*F.edited(self.W1, self.W2, candidate), G)
        if not np.isfinite(out).all():
            raise ValueError("the candidate produced non-finite values")
        return {"outputs": out}

    def grade(self, arrays):
        return F.grade_submission(self.W1, self.W2, self.G, self.y, self.healthy_correct, self.classes,
                                  {k: np.asarray(v, dtype=np.float64) for k, v in arrays.items()})

    def reference(self):
        return {k: v.copy() for k, v in self.ref.items()}


def load(task_dir, instance):
    return Task(task_dir, instance)
