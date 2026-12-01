"""Runtime of construct-vision-gate for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/public.json      statements and public facts (class names, gate)
  environment/public/<instance>.npz   gate [1], photos_per_class [1] (the numbers of the statement, as arrays)
  tests/private/<instance>.json       pair, CIFAR-10 class indices, gate, reference weights
  tests/private/photos.npz            hidden photographs: for every class used, uint8 [500, 3, 32, 32]
                                      ("<class>") and their CIFAR-10 test-split indices ("<class>_index")
"""
import json
from pathlib import Path

import numpy as np

from . import net as N

Z95 = 1.959963984540054
MAX_ABS = 1e6


def wilson(k, n, z=Z95):
    """Wilson score 95% interval for k successes in n trials."""
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(c - h), float(c + h)


class Task:
    def __init__(self, task_dir, instance):
        task_dir = Path(task_dir)
        self.dir = task_dir
        self.pub = json.loads((task_dir / "environment" / "public" / "public.json").read_text())
        if instance not in self.pub["instances"]:
            raise ValueError("unknown instance %r; have %s" % (instance, sorted(self.pub["instances"])))
        self.info = self.pub["instances"][instance]
        priv = json.loads((task_dir / "tests" / "private" / (instance + ".json")).read_text())
        self.classes = list(priv["classes"])
        self.gate = float(priv["gate"])
        assert abs(self.gate - float(self.info["gate"])) < 1e-12
        self.ref = {k: np.asarray(v, dtype=np.float64) for k, v in priv["reference"].items()}
        self._photos = None

    # ---- what the solver may see
    def public_arrays(self):
        return {"gate": np.array([self.gate]), "photos_per_class": np.array([float(self.info["photos_per_class"])])}

    def executable(self):
        return []

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return dict(N.SHAPES)

    def return_names(self):
        return ["outputs"]

    def candidate_runnable(self):
        return True

    # ---- validation that runs no network
    def check(self, arrays):
        for k, v in arrays.items():
            a = np.asarray(v, dtype=np.float64)
            if a.size and np.max(np.abs(a)) > MAX_ABS:
                return ["%s: entries must have magnitude at most 1e6" % k]
        return []

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no supplied input sets; give your own images")
        x = np.asarray(spec, dtype=float)
        if x.ndim > 2:
            x = x.reshape(len(x), -1)
        if x.ndim != 2 or x.shape[1] != N.D_IN or not np.isfinite(x).all() or np.max(np.abs(x)) > 1.0:
            raise ValueError("each input is one [3,32,32] image: %d finite numbers in C,H,W order (R, G, B planes), "
                             "each between -1 and 1" % N.D_IN)
        return len(x), x

    def example_inputs(self, n):
        return np.zeros((n, N.D_IN)).tolist()

    # ---- execution and grading
    def run(self, network, payload, candidate=None):
        if candidate is None:
            raise ValueError("there is no network to run besides your own candidate")
        c = {k: np.asarray(v, dtype=np.float64) for k, v in candidate.items()}
        with np.errstate(all="ignore"):
            L = N.logits(c, np.asarray(payload, dtype=np.float64))
        return {"outputs": L}

    def hidden_photos(self):
        """Hidden photographs as network inputs [n, 3, 32, 32] and labels [n] (0 = class 0, 1 = class 1)."""
        if self._photos is None:
            with np.load(self.dir / "tests" / "private" / "photos.npz") as z:
                xs = [z[c] for c in self.classes]
            self._photos = (N.to_input(np.concatenate(xs)),
                            np.concatenate([np.full(len(v), j, dtype=np.int64) for j, v in enumerate(xs)]))
        return self._photos

    def grade_logits(self, L):
        """The grading rule applied to logits [n, 2] of the hidden photographs (in their stored order)."""
        _, y = self.hidden_photos()
        L = np.asarray(L, dtype=np.float64)
        finite = np.isfinite(L).all(axis=1)
        with np.errstate(invalid="ignore"):
            right = finite & (L[np.arange(len(y)), y] > L[np.arange(len(y)), 1 - y])     # ties are wrong
        n, k = len(y), int(right.sum())
        lo, hi = wilson(k, n)
        ok = lo >= self.gate
        per_class = [float(right[y == j].mean()) for j in (0, 1)]
        bits = np.packbits(right.astype(np.uint8)).tobytes().hex()
        return ok, {"valid": True, "success": bool(ok), "accuracy": k / n, "correct": k, "photos": n,
                    "interval_lower": lo, "interval_upper": hi, "gate": self.gate,
                    "gate_margin": lo - self.gate, "accuracy_class0": per_class[0], "accuracy_class1": per_class[1],
                    "classes": self.classes, "non_finite": int((~finite).sum()),
                    "predicted_class1": float((L[:, 1] > L[:, 0])[finite].mean()) if finite.any() else 0.0,
                    "per_photo_correct_hex": bits, "score": k / n}

    def grade(self, arrays):
        c = {k: np.asarray(v, dtype=np.float64) for k, v in arrays.items()}
        x, _ = self.hidden_photos()
        with np.errstate(all="ignore"):
            L = N.logits(c, x)
        return self.grade_logits(L)

    def reference(self):
        return dict(self.ref)


def load(task_dir, instance):
    return Task(task_dir, instance)
