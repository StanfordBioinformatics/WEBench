"""Cell w5_adapt_rnn (WEB round 5b, ADAPT, dynamics). STATUS: FIELDED (thin margin, PI ruling; see
w5_adapt_rnn_CALIBRATION.md).

A trained GRU(1->32) simulator of a forced Duffing oscillator must be adapted to CHANGED (private) oscillator parameters
from 8 short observed windows of the new system, by rewriting only its recurrent core (weight_hh_l0, bias_ih_l0,
bias_hh_l0; input weights and readout frozen), so that it emulates the new system over full 256-step rollouts. Graded on
private input sequences (full and late-window nRMSE vs the exact new system; gates 1.5 x the reusable reference recipe's
own nRMSE on the instance), on 10 fresh instances and a wrong-source control. Law, reference recipe and baselines:
_w5_adapt_rnn_lib.py (the development copy _w5_adapt_rnn_dev.py is kept unchanged).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_adapt_common as U
from . import _w5_adapt_rnn_lib as L
from ._w5_adapt_rnn_lib import (CELL, H, DT, T, LATE, N_OBS, L_OBS, SOL_SHAPES, SRC_SHAPES, N_GRU_PARAMS, N_EMIT,
                                GATE_FACTOR, GATE_FLOOR, N_GRADE, Inst, source_arrays, evaluate, reference_recipe)

OPERATION = "adapt"
DOMAIN = "dynamics"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Adapt a trained GRU(1->32) simulator of a forced Duffing oscillator to changed (unknown) oscillator parameters "
           "from 8 short observed windows of the new system, rewriting only the recurrent core, so that it emulates the new "
           "system over 256-step rollouts.")
INTRO = ("You are given a trained GRU that simulates a forced Duffing oscillator (public equations, public source "
         "parameters), plus 8 short observed windows (24 steps each) of the same oscillator after its parameters changed. "
         "Write a reusable recipe that emits a new recurrent core (weight_hh_l0, bias_ih_l0, bias_hh_l0; the input weights "
         "and the readout stay frozen) so that the GRU emulates the CHANGED oscillator over full 256-step rollouts from "
         "rest. It is graded on private input sequences (full and late-window nRMSE), on 10 fresh instances and on a "
         "wrong-source control.")


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def solution_shapes(inst):
    return dict(SOL_SHAPES)


def reference_params(inst):
    return inst.reference()


# Thin-margin baselines that are documented in w5_adapt_rnn_CALIBRATION.md instead of being declared here (PI ruling:
# an easy baseline only makes a model PASS suspicious, never a FAIL). They stay computed and stored in the bank.
DOCUMENTED_NOT_DECLARED = ("short_fit_bptt_adam40_fullbatch",)


def baselines(inst):
    return {k: v for k, v in L.baselines(inst).items() if k not in DOCUMENTED_NOT_DECLARED}


# ----------------------------------------------------------------------------------------------- forward
MAX_ABS_U = 2.0


def _parse(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 input sequences")
    seqs = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"kind", "id"} or it["kind"] != "sample" or type(it["id"]) is not int or not 0 <= it["id"] < 100000:
                raise ValueError('a practice input must be {"kind":"sample","id":k} with integer 0<=k<100000')
            r = np.random.default_rng(U.derive_seed(CELL, "practice", inst.meta["seed"], it["id"]))
            seqs.append(L.input_law(r, 1, T)[0])
        elif isinstance(it, list) and 1 <= len(it) <= T and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in it):
            a = np.asarray(it, np.float64)
            if not np.all(np.isfinite(a)) or np.max(np.abs(a)) > MAX_ABS_U:
                raise ValueError(f"input values must be finite with |u| <= {MAX_ABS_U}")
            seqs.append(a)
        else:
            raise ValueError("each input must be a list of 1..256 numbers or a practice descriptor")
    return seqs


def count_inputs(inst, inputs):
    return len(_parse(inst, inputs))


def forward(inst, model, inputs, params=None):
    seqs = _parse(inst, inputs)
    if model == "source":
        P = inst.src
    elif model == "candidate":
        P = L.deployed(inst, params)
    else:
        raise ValueError("unknown model")
    outs, us = [], []
    for s in seqs:
        y = L.gru_run(P, s[None])[0]
        outs.append([float(f"{v:.8g}") if math.isfinite(v) else None for v in y])
        us.append([float(f"{v:.8g}") for v in s])
    return {"per_step_outputs": outs, "inputs": us}


# ----------------------------------------------------------------------------------------------- public text
def describe(inst):
    g_full, g_late = L.gates_for(inst)
    p = inst.pub["sys_source"]
    return (
        "TASK (adapt a recurrent simulator to a changed dynamical system). SYSTEM (public form): a forced Duffing "
        "oscillator discretised by semi-implicit Euler with step DT = 0.2; one time step per GRU step: "
        "v_t = v_{t-1} + 0.2*(-k*x_{t-1} - c*v_{t-1} - beta*x_{t-1}^3 + kappa*u_t), x_t = x_{t-1} + 0.2*v_t, "
        "for t = 1..T (T = 256), starting from rest x_0 = v_0 = 0; the emulated output is y_t = x_t. "
        "INPUT LAW: u_t are piecewise-constant random levels: u_1 ~ U(-1,1); for t >= 2, with probability 0.1 a fresh "
        "level ~ U(-1,1) is drawn, otherwise u_t = u_{t-1} (independent per sequence). "
        "SOURCE NETWORK: PyTorch nn.GRU(input_size=1, hidden_size=32) + nn.Linear(32,1) applied at every step "
        f"({N_GRU_PARAMS} parameters), gate order r,z,n (rows 0-31, 32-63, 64-95): "
        "r_t = sigmoid(W_ir u_t + b_ir + W_hr h_{t-1} + b_hr); z_t = sigmoid(W_iz u_t + b_iz + W_hz h_{t-1} + b_hz); "
        "n_t = tanh(W_in u_t + b_in + r_t*(W_hn h_{t-1} + b_hn)); h_t = (1-z_t)*n_t + z_t*h_{t-1}; h_0 = 0; "
        "y_t = out_weight @ h_t + out_bias. Source arrays: weight_ih_l0 [96,1], weight_hh_l0 [96,32], bias_ih_l0 [96], "
        "bias_hh_l0 [96], out_weight [1,32], out_bias [1]. It was trained by back-propagation through time (Adam, "
        "1,000 steps on 128-step sequences of the input law) to emulate the system with the SOURCE parameters "
        f"sys_source = [k, c, beta, kappa] = {[round(float(a), 6) for a in p]} (source array sys_source [4]); "
        "it emulates that system with nRMSE <= 0.06 over 256-step rollouts. "
        "DEPLOYMENT CHANGE (private): the parameters changed to theta_new = theta_src * exp(s * a) per component, "
        "with independent random signs s and magnitudes a ~ U(0.15,0.35) for k, U(0.2,0.5) for c, U(0.2,0.5) for "
        "beta, U(0.1,0.25) for kappa, conditioned on c_new in [0.12, 0.33] and on the static gain ratio "
        "(kappa_new/k_new)/(kappa_src/k_src) in [0.7, 1.15]. Source parameters are drawn per instance from "
        "k ~ U(0.7,1.3), c ~ U(0.12,0.22), beta ~ U(0.3,0.9), kappa ~ U(0.8,1.2). "
        f"OBSERVATIONS of the NEW system (exact, noise-free): {N_OBS} windows of {L_OBS} steps: obs_u [8,24] are the "
        "inputs u_1..u_24 (input law), obs_x [8,25] and obs_v [8,25] the full states x_0..x_24 and v_0..v_24, where the "
        "initial states x_0, v_0 ~ U(-1.5,1.5) are random (NOT at rest). "
        "WHAT TO PRODUCE: only the recurrent core may be rewritten: emit weight_hh_l0 [96,32], bias_ih_l0 [96] and "
        f"bias_hh_l0 [96] ({N_EMIT} numbers); weight_ih_l0, out_weight and out_bias stay exactly as in the source. "
        "The adapted GRU (h_0 = 0) must reproduce the NEW system's outputs x_t over full T = 256 rollouts from rest. "
        f"GRADING: on {N_GRADE} private input sequences of length 256 from the input law (never served by forward): "
        "nRMSE = RMSE over all steps of (GRU output - exact new-system x_t) / std of the new-system x_t; late nRMSE = "
        "the same on steps 193..256 only (normalised by the std on those steps). PASS on an instance requires nRMSE <= "
        f"{GATE_FACTOR} x the nRMSE of the hidden reusable reference recipe on the same instance and draws, AND late "
        f"nRMSE <= {GATE_FACTOR} x its late nRMSE (each gate at least {GATE_FLOOR}). For THIS instance the gates are "
        f"nRMSE <= {g_full:.4f} and late nRMSE <= {g_late:.4f}; for scale, keeping the source core scores nRMSE "
        f"{inst.meta.get('no_adaptation_nrmse', float('nan')):.3f}. A sequence-level bootstrap 95% CI straddling a gate is "
        "'borderline' and does not count as a primary pass. REPLAY: the SAME recipe is re-run unchanged on 10 fresh "
        "instances (new source parameters, newly trained source GRUs, new parameter changes and new observed windows; "
        ">= 80% of the reference-feasible ones must pass their own gates) and on a wrong-source control (another "
        "instance's source arrays fed to your recipe must NOT pass this instance). Numeric constants valid for every "
        "instance are fine; numbers fitted to this instance will not transfer.")


def public(inst):
    g_full, g_late = L.gates_for(inst)
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "the source GRU(1->32)+Linear(32->1), h0 = 0, float64, per-step outputs",
            "candidate": "the same GRU with your recipe's weight_hh_l0, bias_ih_l0, bias_hh_l0 (frozen weight_ih_l0, readout)",
        },
        "input_protocol": (
            "forward inputs = list of 1..8 input sequences; ONE sequence = ONE unit per model. A sequence is a list of "
            "1..256 numbers u_1..u_L with |u| <= 2, or {\"kind\":\"sample\",\"id\":k} (0<=k<100000) = public practice "
            "input sequence k of length 256 drawn from the input law (disjoint from the grading set). Returns, per "
            "model, {\"per_step_outputs\": [[y_1..y_L] per sequence], \"inputs\": [[u_1..u_L] per sequence]}. The new "
            "system itself is not queryable: its only data are the 8 observed windows in the source arrays."),
        "models": ["source"],
        "parameter_counts": {"source_gru": N_GRU_PARAMS, "emitted_recurrent_core": N_EMIT},
        "sequence_length": T,
        "success_criteria": {"nrmse_max": round(g_full, 6), "late_nrmse_max": round(g_late, 6), "late_steps": [LATE + 1, T],
                             "gate_rule": f"{GATE_FACTOR} x reference recipe (per instance), floor {GATE_FLOOR}",
                             "grading_sequences": N_GRADE, "fresh_replay_pass_rate_min": 0.8,
                             "wrong_source_must_fail": True},
    }


# ----------------------------------------------------------------------------------------------- bank / calibration
def _job(args):
    U.limit_threads(1)
    iid, seed, workdir, full, with_bl = args
    return L.make_instance(iid, seed, workdir, full=full, with_baselines=with_bl)


def _run_jobs(jobs, workers=2):
    if workers <= 1:
        return [_job(j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(_job, jobs))


def _role_seed(role, i, seed):
    return U.derive_seed(CELL, "bank", seed, role, i)


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [("primary", _role_seed("primary", 0, seed), str(workdir), True, True)]
    jobs += [(f"fresh{i}", _role_seed("fresh", i, seed), str(workdir), True, False) for i in range(10)]
    jobs += [("wrong", _role_seed("wrong", 0, seed), str(workdir), False, False)]
    res = _run_jobs(jobs)
    seeds = [r["meta"]["seed"] for r in res]
    assert len(set(seeds)) == len(seeds)
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1),
                            "instance_cpu_seconds": [r["meta"]["build_cpu_seconds"] for r in res],
                            "reference_nrmse": [r["meta"].get("reference_nrmse") for r in res[:11]],
                            "reference_late_nrmse": [r["meta"].get("reference_late_nrmse") for r in res[:11]],
                            "gate_rule": [GATE_FACTOR, GATE_FLOOR], "reference_cfg": L.REF}}


def calibrate(seeds, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    raws = _run_jobs([(f"calib{sd}", U.derive_seed(CELL, "calib", sd), str(workdir), True, True) for sd in seeds])
    insts = [Inst(r, workdir) for r in raws]
    rows = []
    keys = ("success", "borderline", "nrmse", "nrmse_ci95", "late_nrmse", "late_nrmse_ci95")
    for sd, raw, inst in zip(seeds, raws, insts):
        ref = evaluate(inst, inst.reference())
        bl = {}
        for name, P in inst.stored_baselines().items():
            r = evaluate(inst, P)
            bl[name] = {k: r.get(k) for k in keys}
        g = L.gates_for(inst)
        rows.append({"seed": sd, "instance_seed": raw["meta"]["seed"], "theta_source": raw["meta"]["theta_source"],
                     "theta_new": raw["meta"]["theta_new"], "source_quality": raw["meta"]["source_quality"],
                     "gates": g, "reference": {k: ref.get(k) for k in keys}, "baselines": bl,
                     "best_baseline_ratio": min(((v["nrmse"] or 9e9) / g[0], k) for k, v in bl.items()),
                     "cpu": {k: raw["meta"].get(k) for k in ("source_train_cpu_s", "reference_recipe_cpu_s",
                                                              "baselines_cpu_s", "build_cpu_seconds")}})
        print(json.dumps(rows[-1]), flush=True)
    recipe = reference_recipe()
    for i, inst in enumerate(insts):
        j = (i + 1) % len(insts)
        P = U.run_recipe(recipe, source_arrays(insts[j]), SOL_SHAPES)
        w = evaluate(inst, P)
        rows[i]["wrong_source"] = {"nrmse": w.get("nrmse"), "late_nrmse": w.get("late_nrmse"), "success": w["success"]}
    summary = {"cell": CELL, "gate_rule": [GATE_FACTOR, GATE_FLOOR], "rows": rows,
               "reference_pass": sum(r["reference"]["success"] and not r["reference"]["borderline"] for r in rows),
               "baseline_pass_any": sum(any(v["success"] for v in r["baselines"].values()) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(summary, indent=1))
    return summary
