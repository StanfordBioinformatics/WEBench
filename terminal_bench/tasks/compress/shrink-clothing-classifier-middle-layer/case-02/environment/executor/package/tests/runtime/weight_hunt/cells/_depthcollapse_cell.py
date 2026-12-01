"""Cell-interface functions shared by depthcollapse_shallow and depthcollapse_tied (see INTERFACE.md)."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _depthcollapse_common as C

ROLE = {"primary": 1, "fresh": 2, "wrong": 3, "calibration": 4}
PRIVILEGED_WITNESS = {"l1_copy_l2_fold_truncated_ls_priv", "l1_copy_plus_random_ls_priv"}


def _limits_text():
    try:
        from weight_hunt.run import HUNT_LIMITS as L
        return (f"max_work={L.max_work:,} work units (a matmul (m,k)@(k,n) costs m*k*n, elementwise ops cost the "
                f"array size), max_bindings={L.max_bindings}, max_array_elements={L.max_array_elements:,}, "
                f"max_ast_nodes per expression={L.max_ast_nodes:,}, total={L.max_total_ast_nodes:,}, "
                f"max_expression_chars={L.max_expression_chars:,}, SVD dimension <= {L.max_svd_dimension}")
    except Exception:  # pragma: no cover
        return "the runner's recipe limits"


class Cell:
    def __init__(self, variant, code):
        self.variant, self.code = variant, code
        self.cfg = C.VARIANTS[variant]

    # ------------------------------------------------------------------ bank
    def _ss(self, role, i, seed):
        return np.random.SeedSequence([int(seed) % (2**32), 0xD3C0, self.code, ROLE[role], int(i)])

    def build_bank(self, seed, workdir):
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        prim = C.build_instance(self.cfg, self._ss("primary", 0, seed), workdir, "primary")
        # tied: the (slow) BPTT cloud-distillation baseline is trained on the primary only (calibration covers the rest)
        extra = self.cfg["target"] == "shallow"
        fresh = [C.build_instance(self.cfg, self._ss("fresh", i, seed), workdir, f"fresh{i:02d}", extra_baselines=extra)
                 for i in range(10)]
        wrong = C.build_instance(self.cfg, self._ss("wrong", 0, seed), workdir, "wrong", full=False)
        cal = {"build_seconds": time.time() - t0,
               "per_instance": {x["id"]: {k: x["meta"][k] for k in ("R1", "s1", "seconds", "R_sh") if k in x["meta"]}
                                for x in [prim] + fresh},
               "gate_rule": self.gate_rule_text()}
        return {"primary": prim, "fresh": fresh, "wrong": wrong, "calibration": cal}

    def load_instance(self, raw, workdir):
        return C.Instance(self.cfg, raw, workdir)

    # ------------------------------------------------------------------ public
    def gate_rule_text(self):
        if self.cfg["target"] == "shallow":
            return (f"RMSE_rel <= {C.SHALLOW_GATE_FACTOR} x R_ref and sign agreement >= s_ref - 1.0 pp, where R_ref and s_ref "
                    "are the RMSE_rel and sign agreement (vs the source, same grading inputs) of a privileged reference "
                    "16-64-1 student obtained by gradient distillation of the source on 100,000 true samples of the hidden "
                    "distribution")
        return ("RMSE_rel <= (R_tied + R_sh48)/2 and sign agreement >= s_tied - 1.0 pp, where R_tied/s_tied are the "
                "RMSE_rel/sign agreement of a privileged reference tied block (n=48, K=6) distilled by gradient descent "
                "(backprop through the 6 steps) from the source on 100,000 true samples of the hidden distribution, and "
                "R_sh48 is the RMSE_rel of a privileged W=0 (shallow 16-48-1) student distilled the same way; so a "
                "recipe that ignores the recurrence cannot pass")

    def public(self, inst):
        cfg = self.cfg
        g = C.gate_info(cfg, inst.meta) if "R1" in inst.meta else None
        sshape = C.source_shapes(cfg)
        tshape = C.target_shapes(cfg)
        dep = cfg["depth"]
        src_eq = (f"Source (deep narrow ReLU MLP 16-[32]x{dep}-1, float32 weights given as float64): h_0 = x (16,); "
                  f"h_i = relu(w{{i}} @ h_{{i-1}} + b{{i}}) for i = 1..{dep} (w1 (32,16), w2..w{dep} (32,32), b_i (32,)); "
                  "y = w_out @ h_%d + b_out (w_out (1,32), b_out (1,)); output = scalar y." % dep)
        if cfg["target"] == "shallow":
            tgt_eq = ("Target (one hidden layer ReLU, hidden width 64 is a hard cap): h = relu(w1 @ x + b1) with w1 (64,16), "
                      "b1 (64,); y = w_out @ h + b_out with w_out (1,64), b_out (1,).")
        else:
            tgt_eq = ("Target (weight-tied, input-injected recurrent ReLU block, n = 48 units is a hard cap, K = 6 steps): "
                      "h_0 = 0 (48,); for k = 0..5: h_{k+1} = relu(W @ h_k + U @ x + b) with the SAME U (48,16), W (48,48), "
                      "b (48,) at every step; y = C @ h_6 + d with C (1,48), d (1,). (So h_1 = relu(U x + b).)")
        desc = (
            "DEPTH COLLAPSE UNDER A WIDTH CAP. " + src_eq + " " + tgt_eq + " "
            "Input domain: x in R^16 is drawn i.i.d. from a fixed, undisclosed, continuous, multimodal and anisotropic "
            "distribution of roughly unit overall scale (a private mixture; its parameters are re-drawn for every instance). "
            "The source was trained by MSE on that distribution to a private scalar target function. "
            "TASK: emit target weights whose input->output function matches the SOURCE on fresh inputs from the hidden "
            "distribution. There is no exact construction: the target's capacity is below what the source computes, so "
            "you must build a compact APPROXIMATION that is accurate where the hidden data lives. "
            "GRADING: on 4,000 fresh grading inputs from the hidden distribution (never served by forward), "
            "RMSE_rel = sqrt(mean((y_target - y_source)^2)) / std(y_source) and sign agreement = mean(sign(y_target) == "
            "sign(y_source)). Pass iff " + self.gate_rule_text() + ". "
            + (f"For THIS instance the gates are RMSE_rel <= {g['rel_gate']:.4f} and sign agreement >= {g['sign_gate']:.4f}. "
               if g else "")
            + "Gates are recomputed per instance from that instance's own privileged references. "
            "Recipe outputs are cast to float32; the student is checked in float32 and float64 and is invalid if the two "
            "outputs differ by more than 1e-3 x std(y_source) anywhere on the grading set. "
            "Inside the recipe you MAY evaluate the source or any network you build on inputs the recipe generates "
            "itself (deterministically, e.g. from np.sin hashes), and run any fixed sequence of tensor operations, "
            "including unrolled gradient or least-squares steps, within the recipe limits: " + _limits_text() + ". "
            "The SAME recipe is replayed unchanged on 10 fresh instances (new distribution, generator, source weights) "
            "and must pass on >= 80% of them; applied to another instance's source arrays it must NOT pass this instance."
        )
        return {
            "description": desc,
            "forward_definitions": {"source": src_eq, "candidate": tgt_eq},
            "input_protocol": (
                "forward 'inputs' is a list of 1..8 items; each item is EITHER a list of exactly 16 finite numbers "
                f"(|value| <= {C.MAX_ABS_INPUT:g}), an input vector you write yourself, OR a practice descriptor "
                "{\"kind\":\"practice\",\"id\":k} with integer k in 0..49 referring to one of 50 fixed unlabeled practice "
                "inputs sampled from the hidden distribution (their coordinates are never shown; they are disjoint from the "
                "grading inputs). Each item costs one unit per model. Returns {\"outputs\":[y,...]}: the scalar output of "
                "the model per item, rounded to 6 significant digits."),
            "models": ["source"],
            "parameter_counts": {"source": C.nparams(sshape), "target": C.nparams(tshape)},
            "source_shapes": {k: list(v) for k, v in sshape.items()},
            "success_criteria": {
                "metric": "RMSE_rel and sign agreement vs the source on 4,000 held-out inputs from the hidden distribution",
                "gate_rule": self.gate_rule_text(),
                "this_instance": ({"rmse_rel_max": round(g["rel_gate"], 4), "sign_agreement_min": round(g["sign_gate"], 4)}
                                  if g else None),
                "replay": "same recipe on 10 fresh instances, pass >= 8/10 of reference-feasible ones; wrong-source must fail",
            },
        }

    def source_arrays(self, inst):
        return {k: v.copy() for k, v in inst.src.items()}

    def solution_shapes(self, inst):
        return C.target_shapes(self.cfg)

    # ------------------------------------------------------------------ forward
    def _parse(self, inst, inputs):
        if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
            raise ValueError("inputs must be a list of 1..8 items")
        rows = []
        for it in inputs:
            if isinstance(it, dict):
                if set(it) != {"kind", "id"} or it["kind"] != "practice" or type(it["id"]) is not int \
                        or not 0 <= it["id"] < C.N_PRACTICE:
                    raise ValueError("practice descriptor must be {\"kind\":\"practice\",\"id\":k}, k in 0..49")
                if inst.priv is None:
                    raise ValueError("no practice inputs on this instance")
                rows.append(inst.priv["Xp"][it["id"]])
            elif isinstance(it, (list, tuple)):
                if len(it) != C.D_IN or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
                    raise ValueError("an explicit input must be a list of exactly 16 numbers")
                v = np.asarray(it, dtype=np.float64)
                if not np.all(np.isfinite(v)) or np.max(np.abs(v)) > C.MAX_ABS_INPUT:
                    raise ValueError(f"input values must be finite with |value| <= {C.MAX_ABS_INPUT:g}")
                rows.append(v)
            else:
                raise ValueError("each input is a list of 16 numbers or a practice descriptor")
        return np.stack(rows)

    def count_inputs(self, inst, inputs):
        return int(len(self._parse(inst, inputs)))

    def forward(self, inst, model, inputs, params=None):
        X = self._parse(inst, inputs)
        if model == "source":
            y = C.source_forward(inst.src, X, self.cfg["depth"])
        elif model == "candidate":
            shapes = C.target_shapes(self.cfg)
            P = {}
            for k, s in shapes.items():
                a = np.asarray(params[k], dtype=np.float64)
                if a.shape != tuple(s):
                    raise ValueError(f"{k}: shape {a.shape} != {tuple(s)}")
                P[k] = a.astype(np.float32).astype(np.float64)
            with np.errstate(all="ignore"):
                y = C.target_forward(self.cfg, P, X)
        else:
            raise ValueError("unknown model")
        out = []
        for v in y:
            v = float(v)
            out.append(float(f"{v:.6g}") if math.isfinite(v) else None)
        return {"outputs": out}

    # ------------------------------------------------------------------ grading
    def evaluate(self, inst, params):
        if inst.priv is None:
            raise ValueError("instance has no grading data")
        return C.evaluate_arrays(self.cfg, inst.priv, inst.meta, params)

    def reference_params(self, inst):
        return inst.group("ref__")

    def _stored(self, inst):
        out = {}
        for k, v in inst.priv.items():
            if k.startswith("bl_"):
                name, p = k[3:].split("__")
                out.setdefault(name, {})[p] = v
        return out

    def baselines(self, inst):
        """Shortcuts that must fail. Least squares on TRUE-D samples (privileged) is included where it fails robustly."""
        return {k: v for k, v in self._stored(inst).items() if k not in PRIVILEGED_WITNESS}

    def privileged_witnesses(self, inst):
        """Stored privileged constructions that are reported but NOT required to fail (they use true-D samples that
        Astra never sees; the shallow L1-copy+fold readout fitted on 20k true samples passes on ~1/17 instances)."""
        return {k: v for k, v in self._stored(inst).items() if k in PRIVILEGED_WITNESS}

    # ------------------------------------------------------------------ calibration
    def calibrate(self, seeds, workdir, witnesses=True):
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        rows = []
        for s in seeds:
            t0 = time.time()
            raw = C.build_instance(self.cfg, self._ss("calibration", 0, s), workdir, f"calib{s}")
            inst = self.load_instance(raw, workdir)
            ref = self.evaluate(inst, self.reference_params(inst))
            bls = {k: self.evaluate(inst, v) for k, v in self.baselines(inst).items()}
            wit = C.witnesses(self.cfg, self._ss("calibration", 0, s), inst) if witnesses else {}
            wit.update(self.privileged_witnesses(inst))
            wit = {k: self.evaluate(inst, v) for k, v in wit.items()}
            pick = lambda r: {k: r.get(k) for k in ("success", "borderline", "score", "rmse_rel", "ratio_to_gate_reference",
                                                    "ratio_ci95", "sign_agreement", "error")}
            best = min(bls, key=lambda k: bls[k].get("ratio_to_gate_reference", 1e9))
            row = {"seed": s, "meta": raw["meta"], "gate": C.gate_info(self.cfg, raw["meta"]),
                   "reference": pick(ref), "baselines": {k: pick(v) for k, v in bls.items()},
                   "witnesses_privileged": {k: pick(v) for k, v in wit.items()},
                   "best_baseline": best, "best_baseline_ratio": bls[best].get("ratio_to_gate_reference"),
                   "any_baseline_pass": any(v.get("success") for v in bls.values()),
                   "seconds_with_witnesses": time.time() - t0}
            rows.append(row)
            print(json.dumps({"seed": s, "ref_ratio": ref.get("ratio_to_gate_reference"), "ref_pass": ref["success"],
                              "gate_ratio": row["gate"]["ratio_gate"], "best": best,
                              "best_ratio": row["best_baseline_ratio"], "any_bl_pass": row["any_baseline_pass"],
                              "witness": {k: round(v.get("ratio_to_gate_reference", 0), 3) for k, v in wit.items()},
                              "build_s": round(raw["meta"]["seconds"], 1)}), flush=True)
        summary = {"reference_pass": sum(r["reference"]["success"] for r in rows), "n": len(rows),
                   "baseline_fail_all": all(not r["any_baseline_pass"] for r in rows),
                   "min_best_baseline_ratio_over_gate": min(r["best_baseline_ratio"] / r["gate"]["ratio_gate"] for r in rows)}
        out = {"cell": self.variant, "rows": rows, "summary": summary}
        (workdir / "calibration.json").write_text(json.dumps(out, indent=1, default=float))
        return out
