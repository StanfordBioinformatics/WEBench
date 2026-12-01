"""Runtime of merge-photo for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/public.json            statements and public facts
  environment/public/<instance>_base.npz    BASE (arrays base_*); the same file at every level
  environment/public/<instance>.npz         this level's specialists A and B (arrays A_*, B_*: conv6, fc1, fc2)
  tests/private/photos_split1.npz           the split-1 photographs of all 37 breeds (uint8) with breed and photo ids;
                                            the same file in every package of the family
  tests/private/<instance>.json             the instance's groups, the indices of its hidden photographs in that file,
                                            their labels, the designated halves (for the reference) and the file hash
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from . import family as F
from . import net as N

RETURNS = ["outputs", "conv5", "conv6", "pooled", "fc1"]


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
        self.info = self.pub["instances"][instance]
        self.arrays = {}
        for fn in (instance + "_base.npz", instance + ".npz"):
            with np.load(pub_dir / fn) as z:
                self.arrays.update({k: np.asarray(z[k], dtype=np.float64) for k in z.files})
        self.private = json.loads((task_dir / "tests" / "private" / (instance + ".json")).read_text())
        pf = task_dir / "tests" / "private" / "photos_split1.npz"
        if _sha(pf) != self.private["photos_sha256"]:
            raise ValueError("hidden photographs do not match their recorded hash")
        with np.load(pf) as z:
            imgs, breed = z["images"], z["breed"]
        iA, iB = np.asarray(self.private["hidden_index_A"]), np.asarray(self.private["hidden_index_B"])
        self.XA, self.XB = F.to_input(imgs[iA]), F.to_input(imgs[iB])
        self.data = {"yA": np.asarray(self.private["label_A"]), "yB": np.asarray(self.private["label_B"]),
                     "breedA": np.asarray(breed[iA]).astype(int), "breedB": np.asarray(breed[iB]).astype(int)}
        self.nets = {"base": F.base_net(self.arrays), "A": F.specialist(self.arrays, "A"), "B": F.specialist(self.arrays, "B")}
        self._x5 = None

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["base", "A", "B"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return dict(N.shapes(F.K_OUT))

    def return_names(self):
        return list(RETURNS)

    def candidate_runnable(self):
        return True

    # ---- validation that runs no network
    def check(self, arrays):
        errs = []
        for k, v in arrays.items():
            v = np.asarray(v, dtype=np.float64)
            if v.size and np.max(np.abs(v)) > F.MAX_ABS:
                errs.append("%s has an entry with magnitude above %g" % (k, F.MAX_ABS))
        return errs

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no supplied input sets; give the images themselves")
        x = np.asarray(spec, dtype=float)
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
    def _net(self, network, candidate):
        if candidate is not None:
            return {k: np.asarray(candidate[k], dtype=np.float64) for k in N.KEYS}
        if network in self.nets:
            return self.nets[network]
        raise ValueError("unknown network %r; runnable: base, A, B or a candidate file" % network)

    def run(self, network, payload, candidate=None):
        T = self._net(network, candidate)
        with np.errstate(all="ignore"):
            logits, tp = N.forward(T, np.asarray(payload, dtype=np.float32), taps=True)
        out = {"outputs": logits, **{k: np.asarray(v, np.float64) for k, v in tp.items()}}
        if not all(np.isfinite(v).all() for v in out.values()):
            raise ValueError("the network produced non-finite values")
        return out

    def _hidden_x5(self):
        if self._x5 is None:
            b = self.nets["base"]
            self._x5 = (N.trunk5(b, self.XA), N.trunk5(b, self.XB))
        return self._x5

    def _same_trunk(self, T):
        b = self.nets["base"]
        return all(np.array_equal(np.asarray(T[k], np.float32), np.asarray(b[k], np.float32)) for k in F.SHARED_KEYS if k != "attn_q")

    def _predict(self, T):
        """Predictions of network T (rows 0-7 on group A photos, 8-15 on group B photos); T may have 8 or 16 rows."""
        with np.errstate(all="ignore"):
            if self._same_trunk(T):
                x5a, x5b = self._hidden_x5()
                la, lb = N.top(T, x5a), N.top(T, x5b)
            else:
                la, lb = N.forward(T, self.XA), N.forward(T, self.XB)
        return la, lb

    def specialists(self):
        if "specA" not in self.data:
            la, _ = self._predict(self.nets["A"]); _, lb = self._predict(self.nets["B"])
            self.data["specA"], self.data["specB"] = la[:, :8].argmax(1), lb[:, :8].argmax(1)
        return self.data["specA"], self.data["specB"]

    def grade(self, arrays):
        shapes = N.shapes(F.K_OUT)
        try:
            T = {k: np.asarray(arrays[k], dtype=np.float64) for k in N.KEYS}
        except KeyError as exc:
            return False, {"valid": False, "success": False, "error": "missing tensor %s" % exc, "score": 0.0}
        for k, s in shapes.items():
            v = T[k]
            if v.shape != tuple(s) or not np.isfinite(v).all() or (v.size and np.max(np.abs(v)) > F.MAX_ABS):
                return False, {"valid": False, "success": False, "error": "malformed tensor %s" % k, "score": 0.0}
        self.specialists()
        la, lb = self._predict(T)
        if not (np.isfinite(la).all() and np.isfinite(lb).all()):
            return False, {"valid": True, "success": False, "error": "non-finite logits", "score": 0.0}
        return F.grade_predictions(la[:, :8].argmax(1), lb[:, 8:].argmax(1), self.data)

    def reference(self):
        return {k: np.array(v, np.float64) for k, v in F.stack(self.arrays, self.private["U_A"], self.private["U_B"]).items()}


def load(task_dir, instance):
    return Task(task_dir, instance)
