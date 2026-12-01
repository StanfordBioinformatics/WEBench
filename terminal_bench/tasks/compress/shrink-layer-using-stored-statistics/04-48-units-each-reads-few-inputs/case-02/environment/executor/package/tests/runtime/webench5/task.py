"""Runtime of read-training-law and compress-hidden-law for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/<instance>.npz   the network with its normalisation constants (and, for compress, rank and gate)
  environment/public/public.json      statements and public facts
  tests/private/<instance>.npz        read: mu, Sigma.  compress: X (hidden test inputs), U, V, b (reference), gate
  tests/private/<instance>.json       the private seed and the generator's record of the instance
"""
import json
from pathlib import Path

import numpy as np

from . import family as F


class Task:
    def __init__(self, task_dir, instance):
        task_dir = Path(task_dir)
        self.pub = json.loads((task_dir / "environment" / "public" / "public.json").read_text())
        if instance not in self.pub["instances"]:
            raise ValueError("unknown instance %r; have %s" % (instance, sorted(self.pub["instances"])))
        self.kind = {"read-training-law": "read", "compress-hidden-law": "compress"}[self.pub["family"]]
        with np.load(task_dir / "environment" / "public" / (instance + ".npz")) as z:
            self.arrays = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        self.net = {k: self.arrays[k] for k in F.NET_KEYS}
        self.m = len(self.net["b1"])
        with np.load(task_dir / "tests" / "private" / (instance + ".npz")) as z:
            private = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        if self.kind == "read":
            self.mu, self.Sigma = private["mu"], private["Sigma"]
        else:
            self.rank = int(self.arrays["rank"][0])
            self.gate = float(self.arrays["gate"][0])
            assert self.gate == float(private["gate"][0])
            self.ref = {"U": private["U"], "V": private["V"], "b": private["b"]}
            self.hidden_test = F.hidden(self.net, private["X"])
            self.y_test = F.outputs_from_hidden(self.net, self.hidden_test)
            self.null_error = self._error({"U": np.zeros((F.K_OUT, self.rank)), "V": np.zeros((self.rank, self.m)), "b": self.net["m2"]})
            self.reference_error = self._error(self.ref)

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        if self.kind == "read":
            return {"mu": (F.N_IN,), "Sigma": (F.N_IN, F.N_IN)}
        return {"U": (F.K_OUT, self.rank), "V": (self.rank, self.m), "b": (F.K_OUT,)}

    def return_names(self):
        return ["outputs", "hidden"]

    def candidate_runnable(self):
        return self.kind == "compress"

    # ---- validation that runs no network
    def check(self, arrays):
        for name, value in arrays.items():
            v = np.asarray(value, dtype=np.float64)
            if not np.isfinite(v).all() or np.max(np.abs(v)) > F.LIMIT:
                return ["every entry of %s must be finite with magnitude at most 1e6" % name]
        return []

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no supplied input sets")
        x = np.asarray(spec, dtype=float)
        if x.ndim != 2 or x.shape[1] != F.N_IN or not np.isfinite(x).all() or np.max(np.abs(x)) > F.LIMIT:
            raise ValueError("each input is one row of %d finite numbers with magnitude at most 1e6" % F.N_IN)
        return len(x), x

    def example_inputs(self, n):
        return np.zeros((n, F.N_IN)).tolist()

    # ---- execution and grading
    def run(self, network, payload, candidate=None):
        if candidate is not None and self.kind != "compress":
            raise ValueError("in this task the answer is not a network, so there is no candidate to run")
        h = F.hidden(self.net, np.asarray(payload, dtype=np.float64))
        with np.errstate(all="ignore"):
            y = F.outputs_from_hidden(self.net, h, None if candidate is None else candidate)
        if not np.isfinite(y).all():
            raise ValueError("the candidate produced non-finite values")
        return {"outputs": y, "hidden": h}

    def _error(self, second):
        with np.errstate(all="ignore"):
            err = F.relative_error(F.outputs_from_hidden(self.net, self.hidden_test, second), self.y_test)
        return err if np.isfinite(err) else float("inf")

    def grade(self, arrays):
        if self.kind == "read":
            mu = np.asarray(arrays["mu"], dtype=np.float64)
            Sigma = np.asarray(arrays["Sigma"], dtype=np.float64)
            if mu.shape != self.mu.shape or Sigma.shape != self.Sigma.shape or not (np.isfinite(mu).all() and np.isfinite(Sigma).all()):
                return False, {"valid": False, "success": False, "gate": F.TOL_READ, "max_error": float("inf"), "score": 0.0}
            e_mu, e_S = np.abs(mu - self.mu), np.abs(Sigma - self.Sigma)
            worst = float(max(e_mu.max(), e_S.max()))
            ok = bool(worst <= F.TOL_READ)
            within = int((e_mu <= F.TOL_READ).sum() + (e_S <= F.TOL_READ).sum())
            return ok, {"valid": True, "success": ok, "gate": F.TOL_READ, "max_error": worst, "max_error_mu": float(e_mu.max()),
                        "max_error_Sigma": float(e_S.max()), "entries_within_tolerance": within, "entries": int(e_mu.size + e_S.size),
                        "score": within / float(e_mu.size + e_S.size)}
        second = {k: np.asarray(arrays[k], dtype=np.float64) for k in ("U", "V", "b")}
        shapes = self.solution_shapes()
        if any(second[k].shape != tuple(shapes[k]) or not np.isfinite(second[k]).all() for k in second):
            return False, {"valid": False, "success": False, "gate": self.gate, "error": float("inf"), "score": 0.0}
        err = self._error(second)
        ok = bool(err <= self.gate)
        quality = (self.null_error - err) / (self.null_error - self.reference_error)
        return ok, {"valid": True, "success": ok, "gate": self.gate, "error": err, "error_over_gate": err / self.gate,
                    "reference_error": self.reference_error, "null_error": self.null_error, "test_inputs": int(len(self.y_test)),
                    "rank_budget": self.rank, "score": float(min(1.0, max(0.0, quality)))}

    def reference(self):
        if self.kind == "read":
            return {"mu": self.mu.copy(), "Sigma": self.Sigma.copy()}
        return {k: v.copy() for k, v in self.ref.items()}


def load(task_dir, instance):
    return Task(task_dir, instance)
