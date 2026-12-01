"""Cell w8_adapt_clock (WEB round 8, ADAPT, sequence; synthetic public law, no hidden data). See
w8_adapt_clock_CALIBRATION.md.

Shift type: CLOCK-RATE change of the input process. A trained GRU(1->32) is deployed on a sensor that is read r times
more slowly (r stated per instance, r in {3,4}); each reading is held for r source ticks. The adapted GRU(1->32) (all
weights emitted) takes one reading per step and must output at step t what the SOURCE outputs at source tick r*t on the
r-fold held stream, over 256-step rollouts from rest (= 768..1024 source ticks). Target = a fixed function of the given
weights and the stated r (C1 constructive). 8 labelled deployment sequences are given. Graded on 1,024 private law
sequences (full and late nRMSE; gates 1.5 x the per-instance privileged-compute oracle), 10 fresh instances, wrong-source.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_adapt_common as U
from . import _w8_adapt_clock_lib as L
from ._w8_adapt_clock_lib import (CELL, H, T, LATE, N_SHOT, SOL_SHAPES, SRC_SHAPES, N_GRU_PARAMS, GATE_FACTOR,
                                  GATE_FLOOR, N_GRADE, Inst, source_arrays, evaluate)

OPERATION = "adapt"
DOMAIN = "sequence"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Adapt a trained GRU(1->32) to a slower sensor clock (each reading held for r source ticks, r stated): the "
           "adapted GRU, fed one reading per step, must reproduce the source's output at every r-th tick over 256-step "
           "rollouts.")
INTRO = ("You are given a trained GRU(1->32) sequence model, a stated clock factor r and 8 labelled sequences of the "
         "deployment setting. In deployment the input sensor is read r times more slowly, and each reading is held for r "
         "ticks of the source clock. Write a reusable recipe that emits a GRU(1->32) of the same architecture (all weights) "
         "which, fed ONE reading per step, reproduces what the source outputs at every r-th tick on the held stream, over "
         "full 256-step rollouts from rest. Graded on private input sequences (full and late-window nRMSE), on 10 fresh "
         "instances and on a wrong-source control.")
DIFFICULTY = ("The target is fully determined by the given weights and the stated clock factor, but a GRU step must "
              "emulate r source steps of a lightly damped high-frequency oscillator plus a slow integrator; per-step "
              "(teacher-forced) fits, gate time-warp closed forms, short fits and fine-tuning on the 8 given sequences "
              "drift over 256 steps; only long-horizon distillation reaches the gate, and the recipe language has no loops.")


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def solution_shapes(inst):
    return dict(SOL_SHAPES)


def reference_params(inst):
    return inst.reference()


def baselines(inst):
    return inst.stored_baselines()


# ----------------------------------------------------------------------------------------------- forward
MAX_ABS_U = 2.0
MAX_SRC_LEN = 4 * T


def _parse(inst, inputs, maxlen):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 input sequences")
    seqs = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"kind", "id"} or it["kind"] != "sample" or type(it["id"]) is not int or not 0 <= it["id"] < 100000:
                raise ValueError('a practice input must be {"kind":"sample","id":k} with integer 0<=k<100000')
            r = np.random.default_rng(U.derive_seed(CELL, "practice", inst.meta["seed"], it["id"]))
            seqs.append(L.input_law(r, 1, T)[0])
        elif isinstance(it, list) and 1 <= len(it) <= maxlen and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in it):
            a = np.asarray(it, np.float64)
            if not np.all(np.isfinite(a)) or np.max(np.abs(a)) > MAX_ABS_U:
                raise ValueError(f"input values must be finite with |u| <= {MAX_ABS_U}")
            seqs.append(a)
        else:
            raise ValueError(f"each input must be a list of 1..{maxlen} numbers or a practice descriptor")
    return seqs


def count_inputs(inst, inputs):
    return len(_parse(inst, inputs, MAX_SRC_LEN))


def forward(inst, model, inputs, params=None):
    if model == "source":
        P, seqs = inst.src, _parse(inst, inputs, MAX_SRC_LEN)
    elif model == "candidate":
        P, seqs = L.check_params(params), _parse(inst, inputs, T)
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
    r = inst.r
    return (
        "TASK (adapt a recurrent model to a slower input clock). SOURCE NETWORK: PyTorch nn.GRU(input_size=1, "
        f"hidden_size=32) + nn.Linear(32,1) applied at every step ({N_GRU_PARAMS} parameters), gate order r,z,n "
        "(rows 0-31, 32-63, 64-95): r_t = sigmoid(W_ir u_t + b_ir + W_hr h_{t-1} + b_hr); z_t = sigmoid(W_iz u_t + b_iz + "
        "W_hz h_{t-1} + b_hz); n_t = tanh(W_in u_t + b_in + r_t*(W_hn h_{t-1} + b_hn)); h_t = (1-z_t)*n_t + z_t*h_{t-1}; "
        "h_0 = 0; y_t = out_weight @ h_t + out_bias. Source arrays: weight_ih_l0 [96,1], weight_hh_l0 [96,32], "
        "bias_ih_l0 [96], bias_hh_l0 [96], out_weight [1,32], out_bias [1]. (It was trained by back-propagation through "
        "time to emulate a forced, lightly damped oscillator coupled to a slow integrator on its own clock; that system is "
        "NOT the target, the source network itself is.) "
        "DEPLOYMENT SHIFT (stated): the input sensor is read r times more slowly; each reading is held (zero-order hold) "
        f"for r source ticks. For THIS instance r = {r} (source array clock_factor [1]; r is in {{3,4}} across instances). "
        "TARGET: for a deployment input sequence u_1..u_T (T = 256), form the held stream s = (u_1 x r, u_2 x r, ..., u_T x r) "
        "of length r*T, run the SOURCE on s from h_0 = 0, and read its output at source ticks r, 2r, ..., r*T: these T "
        "numbers are the targets y*_1..y*_T. "
        "DEPLOYMENT INPUT LAW: u_t are piecewise-constant random levels: u_1 ~ U(-1,1); for t >= 2, with probability 0.1 "
        "a fresh level ~ U(-1,1) is drawn, otherwise u_t = u_{t-1} (independent per sequence). "
        f"GIVEN LABELLED DEPLOYMENT SEQUENCES: shot_u [{N_SHOT},256] (inputs from the deployment law) and shot_y "
        f"[{N_SHOT},256] (their exact targets y*). "
        "WHAT TO PRODUCE: a GRU(1->32) + Linear(32->1) of exactly the source architecture: emit weight_ih_l0 [96,1], "
        "weight_hh_l0 [96,32], bias_ih_l0 [96], bias_hh_l0 [96], out_weight [1,32], out_bias [1]. It runs ONE step per "
        "deployment reading (h_0 = 0) and its per-step output must reproduce y*_t over full T = 256 rollouts. "
        f"GRADING: on {N_GRADE} private input sequences of length 256 from the deployment law (never served by forward): "
        "nRMSE = RMSE over all steps of (candidate output - y*) / std of y*; late nRMSE = the same on steps 193..256 only "
        "(normalised by the std of y* on those steps). PASS on an instance requires nRMSE <= "
        f"{GATE_FACTOR} x the nRMSE of a hidden reference adaptation on the same instance and sequences, AND late nRMSE <= "
        f"{GATE_FACTOR} x its late nRMSE (each gate at least {GATE_FLOOR}). For THIS instance the gates are nRMSE <= "
        f"{g_full:.4f} and late nRMSE <= {g_late:.4f}; for scale, running the source unchanged on the readings scores "
        f"nRMSE {inst.meta.get('no_adaptation_nrmse', float('nan')):.3f}. A sequence-level bootstrap 95% CI straddling a "
        "gate is 'borderline' and does not count as a pass. REPLAY: the SAME recipe is re-run unchanged on 10 fresh "
        "instances (newly trained source GRUs on new oscillator constants, new r in {3,4}, new labelled sequences; >= 80% "
        "of the reference-feasible ones must pass their own gates) and on a wrong-source control (another instance's "
        "source arrays fed to your recipe must NOT pass this instance). Numeric constants valid for every instance are "
        "fine; numbers fitted to this instance will not transfer.")


def public(inst):
    g_full, g_late = L.gates_for(inst)
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "the source GRU(1->32)+Linear(32->1) on the SOURCE clock (one tick per input number), h0 = 0, float64",
            "candidate": "your recipe's GRU(1->32)+Linear(32->1), one step per deployment reading, h0 = 0, float64",
        },
        "input_protocol": (
            "forward inputs = list of 1..8 input sequences; ONE sequence = ONE unit per model. A sequence is a list of "
            f"numbers with |u| <= 2 (length 1..{MAX_SRC_LEN} for source, 1..256 for candidate), or "
            "{\"kind\":\"sample\",\"id\":k} (0<=k<100000) = public practice deployment sequence k of length 256 drawn "
            "from the deployment law (disjoint from the grading set; for source it is fed as is, not held). Returns, per "
            "model, {\"per_step_outputs\": [[y_1..y_L] per sequence], \"inputs\": [[u_1..u_L] per sequence]}."),
        "models": ["source"],
        "parameter_counts": {"source_gru": N_GRU_PARAMS, "emitted": N_GRU_PARAMS},
        "sequence_length": T,
        "success_criteria": {"nrmse_max": round(g_full, 6), "late_nrmse_max": round(g_late, 6), "late_steps": [LATE + 1, T],
                             "gate_rule": f"{GATE_FACTOR} x hidden reference (per instance), floor {GATE_FLOOR}",
                             "grading_sequences": N_GRADE, "fresh_replay_pass_rate_min": 0.8,
                             "wrong_source_must_fail": True},
    }


# ----------------------------------------------------------------------------------------------- bank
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
                            "clock_factor": [r["meta"]["clock_factor"] for r in res],
                            "gate_rule": [GATE_FACTOR, GATE_FLOOR], "oracle_cfg": L.ORACLE, "source_cfg": L.SRC_TRAIN}}
