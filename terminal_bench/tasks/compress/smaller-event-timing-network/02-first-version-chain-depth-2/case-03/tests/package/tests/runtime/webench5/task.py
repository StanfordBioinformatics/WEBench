"""Runtime of the event-network operation tasks for the harness (trusted side; the solver never sees this file).

  environment/public/<instance>.npz   the source network(s): W, b, V, c, h0  (merge: a_W .. a_h0 and b_W .. b_h0)
  environment/public/public.json      statements and public facts
  tests/private/<instance>.json       the outputs as sums of events, the width, the horizon, the reference
"""
import json
from pathlib import Path

import numpy as np

from . import ops as O


class Task:
    def __init__(self, task_dir, instance):
        task_dir = Path(task_dir)
        self.pub = json.loads((task_dir / "environment" / "public" / "public.json").read_text())
        if instance not in self.pub["instances"]:
            raise ValueError("unknown instance %r; have %s" % (instance, sorted(self.pub["instances"])))
        self.kind = self.pub["kind"]
        with np.load(task_dir / "environment" / "public" / (instance + ".npz")) as z:
            self.arrays = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        p = json.loads((task_dir / "tests" / "private" / (instance + ".json")).read_text())
        self.H, self.steps, self.rate = int(p["width"]), int(p["check_steps"]), int(p["rate"])
        self.outputs = [(c, [tuple(t) for t in terms]) for c, terms in p["outputs"]]
        self.ref = {k: np.asarray(v, dtype=np.float64) for k, v in p["reference"].items()}
        self.sources = {"net_a": "a_", "net_b": "b_"} if self.kind == "merge" else {"source": ""}

    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return list(self.sources)

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return {"W": (self.H, self.H), "b": (self.H,), "V": (O.N_OUT, self.H), "c": (O.N_OUT,), "h0": (self.H,)}

    def return_names(self):
        return ["outputs"]

    def candidate_runnable(self):
        return True

    def check(self, arrays):
        if np.max(np.abs(np.concatenate([np.ravel(v) for v in arrays.values()]))) > 1e12:
            return ["entries must have magnitude at most 1e12"]
        return []

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no supplied input sets")
        x = np.asarray(spec, dtype=float)
        if x.ndim != 2 or not np.isfinite(x).all() or np.max(np.abs(x)) > 1e12:
            raise ValueError("each input is one starting state: a row of finite numbers, one per hidden unit of the network it is run on")
        return len(x), x

    def example_inputs(self, n):
        first = next(iter(self.sources.values()))
        h = self.arrays[first + "h0"]
        row = np.zeros(max(len(h), self.H))
        row[:len(h)] = h
        return np.tile(row, (n, 1)).tolist()

    def run(self, network, payload, candidate=None):
        x = np.asarray(payload, dtype=float)
        if candidate is not None:
            net = {k: np.asarray(v, dtype=np.float64) for k, v in candidate.items()}
        elif network in self.sources:
            pre = self.sources[network]
            net = {k: self.arrays[pre + k] for k in ("W", "b", "V", "c", "h0")}
        else:
            raise ValueError("unknown network %r" % network)
        k = len(net["b"])
        if x.shape[1] < k:
            raise ValueError("this network has %d hidden units; each starting state must have at least that many numbers" % k)
        with np.errstate(all="ignore"):     # a network of width k uses the first k numbers of each starting state
            ys = np.stack([O.run(net["W"], net["b"], net["V"], net["c"], h[:k], O.T_SHOW) for h in x])
        if not np.isfinite(ys).all():
            raise ValueError("the network produced non-finite values")
        return {"outputs": ys}

    def grade(self, arrays):
        c = {k: np.asarray(v, dtype=np.float64) for k, v in arrays.items()}
        want = O.wanted(self.outputs, self.steps, self.rate)
        with np.errstate(all="ignore"):
            got = O.run(c["W"], c["b"], c["V"], c["c"], c["h0"], self.steps)
        if not np.isfinite(got).all():
            return False, {"valid": True, "success": False, "error": "non-finite outputs", "score": 0.0}
        err = np.abs(got - want).max(axis=1)
        bad = np.nonzero(err > O.TOL)[0]
        rest = np.array([c0 for c0, _ in self.outputs])
        firing = (want != rest).any(axis=1)
        ok = len(bad) == 0
        return ok, {"valid": True, "success": ok, "maximum_error": float(err.max()), "steps_checked": self.steps + 1,
                    "first_wrong_step": None if ok else int(bad[0]), "wrong_steps": int(len(bad)),
                    "firing_steps": int(firing.sum()), "wrong_firing_steps": int((err[firing] > O.TOL).sum()),
                    "score": float(1.0 - min(1.0, len(bad) / max(1, int(firing.sum()))))}

    def reference(self):
        return dict(self.ref)


def load(task_dir, instance):
    return Task(task_dir, instance)
