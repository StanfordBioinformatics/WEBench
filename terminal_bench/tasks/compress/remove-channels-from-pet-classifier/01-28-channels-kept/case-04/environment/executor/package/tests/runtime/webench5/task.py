"""Runtime of compress-photo for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/public.json          statements and public facts (k per instance)
  environment/public/<instance>.npz       the source network (pnet keys, float64 holding float32 values); the same
                                          file at every level
  tests/private/photos_split1.npz         the 1,848 held-out photographs of the 37 breeds (images uint8 [1848,64,64,3],
                                          breed, photo_id); the same content in every package of the family (checked by
                                          the SHA-256 of the image and breed arrays, not of the file)
  tests/private/<instance>.json           k, the hashes of the photo arrays, the bank record (training hyper-parameters,
                                          accuracies), the reference's recipe and metrics
  tests/private/<instance>_ref.npz        the reference answer (float32)
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from . import family as F
from . import net as N

RETURNS = ["outputs", "pooled", "fc1"]


class Task:
    def __init__(self, task_dir, instance):
        task_dir = Path(task_dir)
        pub_dir = task_dir / "environment" / "public"
        self.pub = json.loads((pub_dir / "public.json").read_text())
        if instance not in self.pub["instances"]:
            raise ValueError("unknown instance %r; have %s" % (instance, sorted(self.pub["instances"])))
        self.info = self.pub["instances"][instance]
        self.k = int(self.info["k"])
        with np.load(pub_dir / (instance + ".npz")) as z:
            self.arrays = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        priv = task_dir / "tests" / "private"
        self.private = json.loads((priv / (instance + ".json")).read_text())
        self._photo_file = priv / "photos_split1.npz"
        self._ref_file = priv / (instance + "_ref.npz")
        self._hidden = None

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return F.answer_shapes(self.k)

    def return_names(self):
        return list(RETURNS)

    def candidate_runnable(self):
        return True

    # ---- validation that runs no network
    def check(self, arrays):
        errs = []
        for name, shp in F.answer_shapes(self.k).items():
            if name not in arrays:
                errs.append("missing tensor %s" % name)
                continue
            v = np.asarray(arrays[name], dtype=np.float64)
            if v.shape != tuple(shp):
                errs.append("%s has shape %s, expected %s" % (name, v.shape, tuple(shp)))
            elif not np.isfinite(v).all():
                errs.append("%s is not finite" % name)
            elif v.size and np.max(np.abs(v)) > F.MAX_ABS:
                errs.append("%s has an entry with magnitude above %g" % (name, F.MAX_ABS))
        return errs

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no supplied input sets; give the images themselves")
        x = np.asarray(spec, dtype=float)
        if x.ndim == 2 and x.shape[1] == 3 * N.IMG * N.IMG:
            x = x.reshape(len(x), 3, N.IMG, N.IMG)
        if x.ndim != 4 or x.shape[1:] != (3, N.IMG, N.IMG) or len(x) < 1:
            raise ValueError("inputs must be an array [n, 3, 64, 64] (or [n, 12288] in C,H,W order) of standardised pixels")
        if not np.isfinite(x).all() or np.max(np.abs(x)) > 100:
            raise ValueError("every input value must be finite with magnitude at most 100")
        return len(x), x

    def example_inputs(self, n):
        return np.zeros((n, 3, N.IMG, N.IMG)).tolist()

    # ---- execution and grading
    def _top(self, candidate):
        if candidate is None:
            return N.source_top(self.arrays)
        c = {k: np.asarray(candidate[k], dtype=np.float64) for k in F.ANSWER_KEYS}
        return c["conv6_w"], c["conv6_b"], c["fc1_w"], c["fc1_b"], self.arrays["fc2_w"], self.arrays["fc2_b"]

    def run(self, network, payload, candidate=None):
        if candidate is None and network != "source":
            raise ValueError("unknown network %r; runnable: source or a candidate file" % network)
        with np.errstate(all="ignore"):
            a5 = N.trunk5(self.arrays, np.asarray(payload, dtype=np.float32))
            logits, g, h = N.top(*self._top(candidate), a5, taps=True)
        out = {"outputs": logits, "pooled": np.asarray(g, np.float64), "fc1": np.asarray(h, np.float64)}
        if not all(np.isfinite(v).all() for v in out.values()):
            raise ValueError("the network produced non-finite values")
        return out

    def hidden(self):
        """(a5 of the hidden photographs, labels, source predictions); computed once per Task."""
        if self._hidden is None:
            with np.load(self._photo_file) as z:
                imgs, y = np.asarray(z["images"], np.uint8), np.asarray(z["breed"]).astype(np.int64)
            if (hashlib.sha256(imgs.tobytes()).hexdigest() != self.private["photos_images_sha256"]
                    or hashlib.sha256(y.tobytes()).hexdigest() != self.private["photos_breed_sha256"]):
                raise ValueError("hidden photographs do not match their recorded hash")
            y = y.astype(int)
            a5 = N.trunk5(self.arrays, N.to_input(imgs))
            src = N.top(*N.source_top(self.arrays), a5).argmax(1)
            self._hidden = (a5, y, src)
        return self._hidden

    def grade(self, arrays):
        shapes = F.answer_shapes(self.k)
        try:
            A = {k: np.asarray(arrays[k], dtype=np.float64) for k in F.ANSWER_KEYS}
        except KeyError as exc:
            return False, {"valid": False, "success": False, "error": "missing tensor %s" % exc, "score": 0.0}
        for k, s in shapes.items():
            v = A[k]
            if v.shape != tuple(s) or not np.isfinite(v).all() or (v.size and np.max(np.abs(v)) > F.MAX_ABS):
                return False, {"valid": False, "success": False, "error": "malformed tensor %s" % k, "score": 0.0}
        a5, y, src = self.hidden()
        with np.errstate(all="ignore"):
            logits = N.top(*self._top(A), a5)
        if not np.isfinite(logits).all():
            return False, {"valid": True, "success": False, "error": "non-finite logits", "score": 0.0}
        return F.grade_predictions(logits.argmax(1), src, y, self.k)

    def reference(self):
        with np.load(self._ref_file) as z:
            return {k: np.asarray(z[k], dtype=np.float64) for k in F.ANSWER_KEYS}


def load(task_dir, instance):
    return Task(task_dir, instance)
