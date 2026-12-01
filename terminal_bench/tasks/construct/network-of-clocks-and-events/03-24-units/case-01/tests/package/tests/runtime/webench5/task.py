"""Runtime of construct-event-network for the harness (trusted side)."""
import json
from pathlib import Path

import numpy as np

from . import family as F
from . import program as P

T_SHOW = 4096      # steps returned by one execution
TOL = 1e-6


class Task:
    def __init__(self, task_dir, instance):
        task_dir = Path(task_dir)
        self.pub = json.loads((task_dir / "environment" / "public" / "public.json").read_text())
        if instance not in self.pub["instances"]:
            raise ValueError("unknown instance %r; have %s" % (instance, sorted(self.pub["instances"])))
        self.info = self.pub["instances"][instance]
        self.H = int(self.info["width_budget"])
        priv = json.loads((task_dir / "tests" / "private" / (instance + ".json")).read_text())
        self.program = [tuple(x) for x in priv["program"]]
        self.outputs = [tuple(x) for x in priv["outputs"]]
        self.check_steps = int(priv["check_steps"])
        self.ref = {k: np.asarray(v, dtype=np.float64) for k, v in priv["reference"].items()}

    def public_arrays(self):
        # the specification is text; these arrays repeat its numbers so that code can use them
        return {"width_budget": np.array([float(self.H)]), "check_steps": np.array([float(self.check_steps)])}

    def executable(self):
        return []

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return {"W": (self.H, self.H), "b": (self.H,), "V": (F.N_OUT, self.H), "c": (F.N_OUT,), "h0": (self.H,)}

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
        if x.ndim != 2 or x.shape[1] != self.H or not np.isfinite(x).all() or np.max(np.abs(x)) > 1e12:
            raise ValueError("each input is one starting state for your candidate: %d finite numbers" % self.H)
        return len(x), x

    def example_inputs(self, n):
        return np.tile(self.ref["h0"], (n, 1)).tolist()

    def run(self, network, payload, candidate=None):
        if candidate is None:
            raise ValueError("there is no network to run besides your own candidate")
        c = {k: np.asarray(v, dtype=np.float64) for k, v in candidate.items()}
        with np.errstate(all="ignore"):
            ys = np.stack([F.run_network(c["W"], c["b"], c["V"], c["c"], h, T_SHOW) for h in np.asarray(payload, dtype=float)])
        if not np.isfinite(ys).all():
            raise ValueError("the candidate produced non-finite values")
        return {"outputs": ys}

    def grade(self, arrays):
        c = {k: np.asarray(v, dtype=np.float64) for k, v in arrays.items()}
        want = P.interpret(self.program, self.outputs, self.check_steps)
        with np.errstate(all="ignore"):
            got = F.run_network(c["W"], c["b"], c["V"], c["c"], c["h0"], self.check_steps)
        if not np.isfinite(got).all():
            return False, {"valid": True, "success": False, "error": "non-finite outputs", "score": 0.0}
        err = np.abs(got - want)
        bad = np.nonzero(err.max(axis=1) > TOL)[0]
        ok = len(bad) == 0
        fired = (want != np.array([c0 for _, _, c0 in self.outputs])).any(axis=1)
        return ok, {"valid": True, "success": ok, "maximum_error": float(err.max()), "steps_checked": self.check_steps + 1,
                    "first_wrong_step": None if ok else int(bad[0]), "wrong_steps": int(len(bad)),
                    "wrong_steps_among_firing_steps": int((err.max(axis=1)[fired] > TOL).sum()), "firing_steps": int(fired.sum()),
                    "units_used": int((np.abs(c["W"]).sum(axis=1) + np.abs(c["b"]) + np.abs(c["h0"]) > 0).sum()),
                    "width_budget": self.H, "score": float(1.0 - min(1.0, len(bad) / max(1, fired.sum())))}

    def reference(self):
        return dict(self.ref)


def load(task_dir, instance):
    return Task(task_dir, instance)
