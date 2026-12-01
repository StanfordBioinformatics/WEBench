"""Runtime of merge-gru for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/<instance>.npz     the two source GRUs (A_*, B_*)
  environment/public/public.json        statements and public facts
  tests/private/<instance>.npz          hidden input sequences (int8, units of 1/64) and the reference merge (ref_*)
  tests/private/<instance>.json         seed of the hidden sequences, their hash, construction summary
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from . import family as F

RETURNS = ["outputs", "state", "update_gate", "reset_gate", "new_gate"]


class Task:
    def __init__(self, task_dir, instance):
        task_dir = Path(task_dir)
        self.pub = json.loads((task_dir / "environment" / "public" / "public.json").read_text())
        if instance not in self.pub["instances"]:
            raise ValueError("unknown instance %r; have %s" % (instance, sorted(self.pub["instances"])))
        self.info = self.pub["instances"][instance]
        self.H = int(self.info["width"])
        with np.load(task_dir / "environment" / "public" / (instance + ".npz")) as z:
            self.arrays = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        self.A, self.B = F.split_sources(self.arrays)
        self.private = json.loads((task_dir / "tests" / "private" / (instance + ".json")).read_text())
        with np.load(task_dir / "tests" / "private" / (instance + ".npz")) as z:
            xi = np.asarray(z["hidden_inputs"])
            self.ref = {k[4:]: np.asarray(z[k], dtype=np.float64) for k in z.files if k.startswith("ref_")}
        if hashlib.sha256(np.ascontiguousarray(xi.astype(np.int8)).tobytes()).hexdigest() != self.private["hidden_sha256"]:
            raise ValueError("hidden sequences do not match their recorded hash")
        self.X_hidden = xi.astype(np.float64) / F.GRID
        self._teach = None

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["A", "B"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        H = self.H
        return {"W_ih": (3 * H, F.N_IN), "W_hh": (3 * H, H), "b_ih": (3 * H,), "b_hh": (3 * H,), "V": (8, H), "c": (8,)}

    def return_names(self):
        return list(RETURNS)

    def candidate_runnable(self):
        return True

    # ---- validation that runs no network
    def check(self, arrays):
        for k, v in arrays.items():
            v = np.asarray(v, dtype=np.float64)
            if v.size and np.max(np.abs(v)) > F.MAX_ABS_WEIGHT:
                return ["%s has an entry with magnitude above %g" % (k, F.MAX_ABS_WEIGHT)]
        return []

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no supplied input sets; give the sequences themselves")
        x = np.asarray(spec, dtype=float)
        if x.ndim != 3 or x.shape[2] != F.N_IN or not 1 <= x.shape[1] <= F.T_SEQ or len(x) < 1:
            raise ValueError("inputs must be an array [n, T, 8] of n sequences of T steps, 1 <= T <= 256")
        if not np.isfinite(x).all() or np.max(np.abs(x)) > 1.0:
            raise ValueError("every input value must be finite and in [-1, 1]")
        return len(x), x

    def example_inputs(self, n):
        return F.sample_inputs(np.random.default_rng(0), n).tolist()

    # ---- execution and grading
    def _net(self, network, candidate):
        if candidate is not None:
            return {k: np.asarray(candidate[k], dtype=np.float64) for k in F.SRC_KEYS}
        if network == "A":
            return self.A
        if network == "B":
            return self.B
        raise ValueError("unknown network %r; runnable: A, B or a candidate file" % network)

    def run(self, network, payload, candidate=None):
        P = self._net(network, candidate)
        with np.errstate(all="ignore"):
            Y, tr = F.gru_run(P, np.asarray(payload, dtype=np.float64), trace=True)
        if not (np.isfinite(Y).all() and all(np.isfinite(v).all() for v in tr.values())):
            raise ValueError("the network produced non-finite values")
        return {"outputs": Y, **tr}

    def teachers(self):
        if self._teach is None:
            YA, YB = F.gru_run(self.A, self.X_hidden), F.gru_run(self.B, self.X_hidden)
            self._teach = (YA, YB, F.teacher_norm(YA, YB))
        return self._teach

    def grade(self, arrays):
        P = {k: np.asarray(arrays[k], dtype=np.float64) for k in F.SRC_KEYS}
        with np.errstate(all="ignore"):
            Yc = F.gru_run(P, self.X_hidden)
        YA, YB, norm = self.teachers()
        ok, m = F.grade_outputs(Yc, YA, YB, norm)
        used = (np.abs(P["W_ih"]).reshape(3, self.H, -1).sum(axis=(0, 2)) + np.abs(P["W_hh"]).reshape(3, self.H, -1).sum(axis=(0, 2))
                + np.abs(P["b_ih"]).reshape(3, self.H).sum(axis=0) + np.abs(P["b_hh"]).reshape(3, self.H).sum(axis=0)) > 0
        m.update({"width": self.H, "units_with_nonzero_incoming_parameters": int(used.sum())})
        return ok, m

    def reference(self):
        return dict(self.ref)


def load(task_dir, instance):
    return Task(task_dir, instance)
