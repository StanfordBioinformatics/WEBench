"""Runtime of convert-recurrent-horizon for the harness (trusted side; the solver never sees this file).

A task package holds
  environment/public/<instance>.npz     the source ReLU network (W, U, b, V, c)
  environment/public/public.json        statements and public facts (horizon T, width H)
  tests/private/<instance>.json         seed and hashes of the hidden sequences, construction (spec, gauge)
  tests/private/<instance>.npz          the planted reference GRU (ref_*)
The private files and the public npz are the same bytes at every level; only public.json (T) differs.
"""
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
        self.T = int(self.pub["horizon"])
        with np.load(task_dir / "environment" / "public" / (instance + ".npz")) as z:
            self.arrays = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        self.src = {k: self.arrays[k] for k in F.SRC_KEYS}
        self.private = json.loads((task_dir / "tests" / "private" / (instance + ".json")).read_text())
        with np.load(task_dir / "tests" / "private" / (instance + ".npz")) as z:
            self.ref = {k[4:]: np.asarray(z[k], dtype=np.float64) for k in z.files if k.startswith("ref_")}
        self.seed = int(self.private["hidden_seed"], 16)
        self.expected_digest = self.private["hidden_sha256"][str(self.T)]

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        H = self.H
        return {"W_ih": (3 * H, F.N_IN), "W_hh": (3 * H, H), "b_ih": (3 * H,), "b_hh": (3 * H,),
                "V": (F.N_OUT, H), "c": (F.N_OUT,)}

    def return_names(self):
        return list(RETURNS)

    def candidate_runnable(self):
        return True

    # ---- validation that runs no network
    def check(self, arrays):
        for k, v in arrays.items():
            v = np.asarray(v, dtype=np.float64)
            if v.size and not np.isfinite(v).all():
                return ["%s has a non-finite entry" % k]
            if v.size and np.max(np.abs(v)) > F.MAX_ABS:
                return ["%s has an entry with magnitude above %g" % (k, F.MAX_ABS)]
        return []

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no supplied input sets; give the sequences themselves")
        x = np.asarray(spec, dtype=float)
        err = F.check_domain(x)
        if err:
            raise ValueError(err)
        return len(x), x

    def example_inputs(self, n):
        return F.sample_law(np.random.default_rng(0), n, 64).tolist()

    # ---- execution and grading
    def run(self, network, payload, candidate=None):
        x = np.asarray(payload, dtype=np.float64)
        with np.errstate(all="ignore"):
            if candidate is not None:
                P = {k: np.asarray(candidate[k], dtype=np.float64) for k in F.GRU_KEYS}
                Y, tr = F.gru_run(P, x, trace=True)
            elif network == "source":
                Y, tr = F.relu_run(self.src, x, trace=True)
            else:
                raise ValueError("unknown network %r; runnable: source or a candidate file" % network)
        if not (np.isfinite(Y).all() and all(np.isfinite(v).all() for v in tr.values())):
            raise ValueError("the network produced non-finite values")
        return {"outputs": Y, **tr}

    def grade(self, arrays):
        P = {k: np.asarray(arrays[k], dtype=np.float64) for k in F.GRU_KEYS}
        m, digest = F.compare(self.src, P, self.seed, self.T)
        if digest != self.expected_digest:
            raise RuntimeError("the hidden sequences do not match their recorded hash; grading is not valid")
        used = (np.abs(P["W_ih"]).reshape(3, self.H, -1).sum(axis=(0, 2)) + np.abs(P["W_hh"]).reshape(3, self.H, -1).sum(axis=(0, 2))
                + np.abs(P["b_ih"]).reshape(3, self.H).sum(axis=0) + np.abs(P["b_hh"]).reshape(3, self.H).sum(axis=0)) > 0
        m.update({"width": self.H, "horizon": self.T, "units_with_nonzero_incoming_parameters": int(used.sum()),
                  "largest_entry": float(max(np.max(np.abs(v)) for v in P.values())), "hidden_sha256_ok": True})
        return bool(m["success"]), m

    def reference(self):
        return dict(self.ref)


def load(task_dir, instance):
    return Task(task_dir, instance)
