"""Runtime of convert-photo for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/public.json              statements, level, gate
  environment/public/<instance>.npz           the source network (float64 holding float32 values); the same file at
                                              every level
  tests/private/photos_split1.npz             the 1,848 split-1 photographs of all 37 breeds (uint8) with breed and photo
                                              ids; the same file in every package of the family
  tests/private/<instance>.json               the source's breeds, the photo-file hash, provenance (same at every level)
  tests/private/<instance>_reference.npz      the privileged reference answer (conv1_w [32,3,kh,kw], conv1_b [32])

The target kernel (kh, kw) and the gate come from family.target(task id, level): 3x3 and GATE[level] for
convert-photo-l1 .. -l3, the TARGETS table for the round-3 tasks (checked against public.json when it states them).
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from . import family as F
from . import net as N


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Task:
    def __init__(self, task_dir, instance):
        task_dir = Path(task_dir)
        pub_dir = task_dir / "environment" / "public"
        self.pub = json.loads((pub_dir / "public.json").read_text())
        if instance not in self.pub["instances"]:
            raise ValueError("unknown instance %r; have %s" % (instance, sorted(self.pub["instances"])))
        self.level = int(self.pub["level"])
        self.kernel, self.gate = F.target(self.pub.get("task"), self.level)
        if "target_kernel" in self.pub and tuple(self.pub["target_kernel"]) != self.kernel:
            raise ValueError("public.json states target kernel %s, the task has %s" % (self.pub["target_kernel"], self.kernel))
        if abs(float(self.pub.get("gate", self.gate)) - self.gate) > 1e-12:
            raise ValueError("public.json states gate %s, the task has %s" % (self.pub["gate"], self.gate))
        self.shapes = F.answer_shapes(self.kernel)
        with np.load(pub_dir / (instance + ".npz")) as z:
            self.arrays = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        priv = task_dir / "tests" / "private"
        self.private = json.loads((priv / (instance + ".json")).read_text())
        pf = priv / "photos_split1.npz"
        if _sha(pf) != self.private["photos_sha256"]:
            raise ValueError("hidden photographs do not match their recorded hash")
        with np.load(pf) as z:
            self.X = F.to_input(z["images"])
            self.breed = np.asarray(z["breed"]).astype(int)
        br = list(self.private["breeds"])
        self.labels = np.array([br.index(b) if b in br else -1 for b in self.breed])
        with np.load(priv / (instance + "_reference.npz")) as z:
            self.ref = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        self._src = None

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return dict(self.shapes)

    def return_names(self):
        return ["outputs"]

    def candidate_runnable(self):
        return True

    # ---- validation that runs no network
    def check(self, arrays):
        errs = []
        for k, v in arrays.items():
            v = np.asarray(v, dtype=np.float64)
            if v.size and np.isfinite(v).all() and np.max(np.abs(v)) > F.MAX_ABS:
                errs.append("%s has an entry with magnitude above %g" % (k, F.MAX_ABS))
        return errs

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no supplied input sets; give the images themselves")
        x = np.asarray(spec, dtype=float)
        if x.ndim == 1 and x.shape[0] == N.D_IN:
            x = x[None]
        if x.ndim == 2 and x.shape[1] == N.D_IN:
            x = x.reshape(len(x), 3, N.IMG, N.IMG)
        if x.ndim != 4 or x.shape[1:] != (3, N.IMG, N.IMG) or len(x) < 1:
            raise ValueError("inputs must be an array [n, 3, 64, 64] (or [n, 12288] in C,H,W order) of standardised pixels")
        if not np.isfinite(x).all() or np.max(np.abs(x)) > 100:
            raise ValueError("every input value must be finite with magnitude at most 100")
        return len(x), x

    def example_inputs(self, n):
        return np.zeros((n, 3, N.IMG, N.IMG)).tolist()

    # ---- execution and grading
    def _answer(self, arrays):
        try:
            w, b = np.asarray(arrays["conv1_w"], np.float64), np.asarray(arrays["conv1_b"], np.float64)
        except KeyError as exc:
            return None, "missing tensor %s" % exc
        extra = sorted(set(arrays) - set(self.shapes))
        if extra:
            return None, "unexpected tensors %s" % extra
        for k, v, s in (("conv1_w", w, self.shapes["conv1_w"]), ("conv1_b", b, self.shapes["conv1_b"])):
            if v.shape != tuple(s):
                return None, "%s has shape %s, expected %s" % (k, v.shape, tuple(s))
            if not np.isfinite(v).all():
                return None, "%s is not finite" % k
            if v.size and np.max(np.abs(v)) > F.MAX_ABS:
                return None, "%s has an entry with magnitude above %g" % (k, F.MAX_ABS)
        return (w, b), None

    def run(self, network, payload, candidate=None):
        x = np.asarray(payload, dtype=np.float32)
        if candidate is None:
            if network != "source":
                raise ValueError("the only stored network is 'source'")
            conv1 = None
        else:
            ans, problem = self._answer({k: np.asarray(v) for k, v in candidate.items()})
            if problem:
                raise ValueError(problem)
            conv1 = ans
        with np.errstate(all="ignore"):
            y = N.forward(self.arrays, x, conv1=conv1)
        if not np.isfinite(y).all():
            raise ValueError("the network produced non-finite values")
        return {"outputs": y}

    def source_predictions(self):
        if self._src is None:
            with np.errstate(all="ignore"):
                self._src = N.forward(self.arrays, self.X).argmax(1)
        return self._src

    def grade(self, arrays):
        ans, problem = self._answer(arrays)
        if problem:
            return False, {"valid": False, "success": False, "error": problem, "score": 0.0, "gate": self.gate}
        with np.errstate(all="ignore"):
            y = N.forward(self.arrays, self.X, conv1=ans)
        if not np.isfinite(y).all():
            return False, {"valid": True, "success": False, "error": "non-finite logits", "score": 0.0, "gate": self.gate}
        return F.grade_predictions(y.argmax(1), self.source_predictions(), self.breed, self.labels, self.level, self.gate)

    def reference(self):
        return dict(self.ref)


def load(task_dir, instance):
    return Task(task_dir, instance)
