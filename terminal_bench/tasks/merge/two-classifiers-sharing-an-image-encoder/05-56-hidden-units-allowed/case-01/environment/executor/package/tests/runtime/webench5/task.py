"""Runtime of merge-heads for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/public.json          statements and public facts
  environment/public/<instance>.npz       the trunk (trunk_*) and the heads A_*, B_*; the same file at every level
  tests/private/<instance>_hidden.npz     pooled features g of the hidden photographs (float32, computed with net.py),
                                          their breed (dataset breed id) and dataset photo index; the same file at
                                          every level
  tests/private/<instance>.json           the instance's breeds per head, the level's width W, the file hash, the
                                          training record
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from . import family as F
from . import net as N

RETURNS = ["outputs", "pooled", "fc1"]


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
        with np.load(pub_dir / (instance + ".npz")) as z:
            self.arrays = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        self.private = json.loads((task_dir / "tests" / "private" / (instance + ".json")).read_text())
        hf = task_dir / "tests" / "private" / (instance + "_hidden.npz")
        if _sha(hf) != self.private["hidden_sha256"]:
            raise ValueError("hidden features do not match their recorded hash")
        with np.load(hf) as z:
            g, breed, photo = z["g"].astype(np.float32), z["breed"].astype(np.int64), z["photo"].astype(np.int64)
        self.W = int(self.private["width"])
        self.trunk = {k: self.arrays["trunk_" + k] for k in N.TRUNK}
        self.heads = {X: {k: self.arrays["%s_%s" % (X, k)] for k in N.HEAD} for X in "AB"}
        self.K = {X: int(self.heads[X]["fc2_b"].shape[0]) for X in "AB"}
        self.data, self.g = {}, {}
        for X in "AB":
            br = list(self.private["breeds_" + X])
            m = np.isin(breed, br)
            self.g[X] = g[m]
            self.data[X] = {"y": np.array([br.index(b) for b in breed[m]]), "breed": breed[m], "photo": photo[m],
                            "spec": N.head(self.heads[X], g[m])[0].argmax(1)}

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["A", "B"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return dict(N.head_shapes(self.W, self.K["A"] + self.K["B"]))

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
    def _head(self, network, candidate):
        if candidate is not None:
            return {k: np.asarray(candidate[k], dtype=np.float64) for k in N.HEAD}
        if network in self.heads:
            return self.heads[network]
        raise ValueError("unknown network %r; runnable: A, B or a candidate file" % network)

    def run(self, network, payload, candidate=None):
        H = self._head(network, candidate)
        with np.errstate(all="ignore"):
            g = N.pooled(self.trunk, np.asarray(payload, dtype=np.float32))
            logits, h = N.head(H, g)
        out = {"outputs": logits, "pooled": g.astype(np.float64), "fc1": h.astype(np.float64)}
        if not all(np.isfinite(v).all() for v in out.values()):
            raise ValueError("the network produced non-finite values")
        return out

    def grade(self, arrays):
        shapes = self.solution_shapes()
        try:
            H = {k: np.asarray(arrays[k], dtype=np.float64) for k in N.HEAD}
        except KeyError as exc:
            return False, {"valid": False, "success": False, "error": "missing tensor %s" % exc, "score": 0.0}
        for k, s in shapes.items():
            v = H[k]
            if v.shape != tuple(s) or not np.isfinite(v).all() or (v.size and np.max(np.abs(v)) > F.MAX_ABS):
                return False, {"valid": False, "success": False, "error": "malformed tensor %s" % k, "score": 0.0}
        KA = self.K["A"]
        with np.errstate(all="ignore"):
            la = N.head(H, self.g["A"])[0][:, :KA]
            lb = N.head(H, self.g["B"])[0][:, KA:]
        if not (np.isfinite(la).all() and np.isfinite(lb).all()):
            return False, {"valid": True, "success": False, "error": "non-finite logits", "score": 0.0}
        ok, m = F.grade_predictions({"A": la.argmax(1), "B": lb.argmax(1)}, self.data)
        m["width"] = self.W
        return ok, m

    def reference(self):
        """The fold where it fits in W; otherwise fold_shift (round 3; exact as well, two units fewer)."""
        try:
            return F.pad(F.fold(self.heads["A"], self.heads["B"]), self.W)
        except ValueError:
            return F.pad(F.fold_shift(self.heads["A"], self.heads["B"]), self.W)


def load(task_dir, instance):
    return Task(task_dir, instance)
