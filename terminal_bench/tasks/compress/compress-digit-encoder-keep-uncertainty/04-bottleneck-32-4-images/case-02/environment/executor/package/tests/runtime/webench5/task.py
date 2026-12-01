"""Runtime of compress-vae-evidence for the harness (trusted side; the solver never sees this file). It is the runtime
of compress-vae unchanged except for this docstring and example_inputs (which repeats the calibration rows when fewer
than the requested number exist, for the harness's smoke tests): family.py is byte-identical, and nothing in the
grader depends on the number of calibration rows.

A task package holds
  environment/public/<instance>.npz   the source VAE (W, b, M, a, L, d, D1, e1, D2, e2) and X_cal [n,64] (n = 16 at
                                      level 2, 4 at level 3: the first n rows of compress-vae-l1's X_cal)
  environment/public/public.json      statements and public facts
  tests/private/<instance>.npz        X_test_u8 (hidden test inputs, pixel integers 0..16), eps (common latent
                                      noise [600,8,8]), label_test (digit class of each test input), U_ref, V_ref
                                      (reference factors for this rank)
  tests/private/<instance>.json       the bank record of the network (split sizes, training settings, build facts)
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
        self.rank = int(self.pub["instances"][instance]["rank"])
        with np.load(task_dir / "environment" / "public" / (instance + ".npz")) as z:
            self.arrays = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        self.net = {k: self.arrays[k] for k in F.NET_KEYS}
        with np.load(task_dir / "tests" / "private" / (instance + ".npz")) as z:
            p = {k: np.asarray(z[k]) for k in z.files}
        self.X = p["X_test_u8"].astype(np.float64) / 16.0          # pixels k/16, exact in float64
        self.eps = p["eps"].astype(np.float64)
        self.labels = p["label_test"].astype(np.int64)
        self.ref = {"U": p["U_ref"].astype(np.float64), "V": p["V_ref"].astype(np.float64)}
        _, self.mu_t, self.l_t = F.encode(self.net, self.X)
        self.rec_t = F.recon_loss(self.net, self.X, self.mu_t, self.l_t, self.eps)
        self.null_mean_K = self._mean_K({"U": np.zeros((F.N_HID, self.rank)), "V": np.zeros((self.rank, F.N_IN))})
        self.ref_mean_K = self._mean_K(self.ref)

    # ---- what the solver may see
    def public_arrays(self):
        return dict(self.arrays)

    def executable(self):
        return ["source"]

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        return {"U": (F.N_HID, self.rank), "V": (self.rank, F.N_IN)}

    def return_names(self):
        return ["outputs", "mean", "logvar", "hidden", "decoded"]

    def candidate_runnable(self):
        return True

    # ---- validation that runs no network
    def check(self, arrays):
        shapes = self.solution_shapes()
        if set(arrays) != set(shapes):
            return ["the file must hold exactly U %s and V %s" % (shapes["U"], shapes["V"])]
        for k, shape in shapes.items():
            v = np.asarray(arrays[k])
            if v.shape != tuple(shape):
                return ["%s has shape %s, expected %s" % (k, v.shape, tuple(shape))]
            v = v.astype(np.float64)
            if not np.isfinite(v).all() or np.max(np.abs(v)) > F.LIMIT:
                return ["every entry of %s must be finite with magnitude at most 1e6" % k]
        return []

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise ValueError("this task has no supplied input sets; give the inputs as rows of 64 numbers")
        x = np.asarray(spec, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != F.N_IN or not np.isfinite(x).all() or np.max(np.abs(x)) > F.LIMIT:
            raise ValueError("each input is one row of 64 finite numbers with magnitude at most 1e6")
        return len(x), x

    def example_inputs(self, n):
        # n valid input rows for the harness's smoke tests (which ask for cap + 1 = 17 rows): the calibration images,
        # repeated in order when X_cal has fewer than n rows. Not used by grading or by the solver.
        Xc = self.arrays["X_cal"]
        return [Xc[i % len(Xc)].tolist() for i in range(n)]

    # ---- execution and grading
    def _posterior(self, x, candidate):
        if candidate is None:
            return F.encode(self.net, x)
        return F.encode(self.net, x, np.asarray(candidate["U"], dtype=np.float64), np.asarray(candidate["V"], dtype=np.float64))

    def run(self, network, payload, candidate=None):
        x = np.asarray(payload, dtype=np.float64)
        with np.errstate(all="ignore"):
            h, mu, l = self._posterior(x, candidate)
            dec = F.decode(self.net, mu)
        out = {"outputs": np.concatenate([mu, l], axis=1), "mean": mu, "logvar": l, "hidden": h, "decoded": dec}
        if not all(np.isfinite(v).all() for v in out.values()):
            raise ValueError("the network produced non-finite values")
        return out

    def _mean_K(self, cand):
        with np.errstate(all="ignore"):
            _, mu, l = self._posterior(self.X, cand)
            K = F.K_of(self.mu_t, self.l_t, mu, l)
        return float(K.mean()) if np.isfinite(K).all() else float("inf")

    def grade(self, arrays):
        bad = {"valid": False, "success": False, "score": 0.0, "rank": self.rank}
        try:
            errors = self.check(arrays)
        except Exception as exc:          # malformed input of any kind
            errors = ["%s: %s" % (type(exc).__name__, exc)]
        if errors:
            return False, dict(bad, error="; ".join(errors))
        cand = {k: np.asarray(arrays[k], dtype=np.float64) for k in ("U", "V")}
        with np.errstate(all="ignore"):
            _, mu, l = self._posterior(self.X, cand)
            mpart, vpart = F.kl_parts(self.mu_t, self.l_t, mu, l)
            K = (mpart + vpart).sum(axis=1) / F.N_LAT
            rec_s = F.recon_loss(self.net, self.X, mu, l, self.eps)
        if not (np.isfinite(K).all() and np.isfinite(rec_s).all()):
            return False, dict(bad, valid=True, error="the candidate produced non-finite posteriors or reconstructions")
        mean_K, mean_ci = F.mean_interval(K)
        p95_K, p95_ci = F.quantile_interval(K, 0.95)
        delta = rec_s - self.rec_t                           # per input, common latent noise
        R_t = float(self.rec_t.mean())                       # fixed source-derived normaliser
        d_mean, d_ci = F.mean_interval(delta)
        rec_ratio, rec_ci = d_mean / R_t, [d_ci[0] / R_t, d_ci[1] / R_t]
        gates = {
            "mean_K": {"value": mean_K, "interval": mean_ci, "gate": F.GATE_MEAN_K, "met": bool(mean_ci[1] <= F.GATE_MEAN_K)},
            "p95_K": {"value": p95_K, "interval": p95_ci, "gate": F.GATE_P95_K, "met": bool(p95_ci[1] <= F.GATE_P95_K)},
            "reconstruction": {"value": rec_ratio, "interval": rec_ci, "gate": F.GATE_RECON, "met": bool(rec_ci[1] <= F.GATE_RECON)},
        }
        ok = all(g["met"] for g in gates.values())
        L_null, L_ref = self.null_mean_K, self.ref_mean_K
        S = 100.0 * (L_null - mean_K) / (L_null - L_ref) if L_null > L_ref else float("nan")
        metrics = {
            "valid": True, "success": bool(ok), "rank": self.rank, "test_inputs": int(len(K)),
            "mean_K": mean_K, "mean_K_interval": mean_ci, "p95_K": p95_K, "p95_K_interval": p95_ci,
            "recon_deterioration": rec_ratio, "recon_deterioration_interval": rec_ci,
            "gate_mean_K": F.GATE_MEAN_K, "gate_p95_K": F.GATE_P95_K, "gate_recon": F.GATE_RECON,
            "gates": gates, "gates_met": int(sum(g["met"] for g in gates.values())),
            "mean_K_mean_part": float(mpart.sum(axis=1).mean() / F.N_LAT), "mean_K_variance_part": float(vpart.sum(axis=1).mean() / F.N_LAT),
            "mean_K_per_latent": [float(v) for v in (mpart + vpart).mean(axis=0)],
            "mean_K_per_digit": {str(c): float(K[self.labels == c].mean()) for c in range(10) if np.any(self.labels == c)},
            "max_K": float(K.max()), "source_recon_loss": R_t, "candidate_recon_loss": float(rec_s.mean()),
            "per_input_K": [float(v) for v in K], "per_input_recon_delta": [float(v) for v in delta],
            "loss": mean_K, "null_loss": L_null, "reference_loss": L_ref,
            "score": float(min(100.0, max(-100.0, S))) if np.isfinite(S) else None,
        }
        return ok, metrics

    def reference(self):
        return {k: v.copy() for k, v in self.ref.items()}


def load(task_dir, instance):
    return Task(task_dir, instance)
