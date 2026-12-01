"""Cell w7_repair_omics (web7c, REPAIR, hidden real blood-sample molecular profiles): restore the lost incoming weights of
a stated set of bottleneck units of a person-identification network; the healthy network and its data are not given.

Source: a ReLU MLP 729-256-12-256-30 trained on blood-sample metabolite profiles (729 standardised features) of 30
people drawn per instance from the hidden pool; label = which person. A memory fault zeroed the incoming rows W2[j,:]
and biases b2[j] of a STATED set of K of the 12 bottleneck units (layer 2); everything else is intact. The agent returns
W2_rows [K,256], b2_rows [K]. Graded on each person's LATER visits (split 1; never reachable through forward) by the
paired accuracy difference to the healthy network: d >= GATE_PP with a 95% CI that does not straddle the gate.

Oracle (privileged PI rule, literal witness): re-fit of the K lost rows on the hidden training visits (cross-entropy,
Adam, cosine, 3 starts, best by validation accuracy then training loss). No healthy teacher is public.
See w7_repair_omics_CALIBRATION.md. Built from w7_repair_wear3 (same contract, new data, sizes and gate).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_diagnose_common as cm

CELL = "w7_repair_omics"
OPERATION = "repair"
DOMAIN = "tabular"
VARIANT = "standard"
D_IN, H1, HB, H3, NC, K = 729, 256, 12, 256, 30, 8
GATE_PP = -6.0
SUMMARY = (f"Restore the zeroed incoming weights of a stated set of {K} of the {HB} bottleneck units of a blood-profile "
           f"person-identification MLP {D_IN}-{H1}-{HB}-{H3}-{NC} without the healthy network or its data, so that "
           f"private-test accuracy returns to within {-GATE_PP:g} pp of the healthy network")
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
INTRO = (f"You are given a trained person-identification network for blood-sample molecular profiles ({D_IN}-{H1}-{HB}-"
         f"{H3}-{NC} ReLU MLP; input = one sample's {D_IN} standardised molecular features) in which a memory fault "
         f"zeroed the incoming weights and biases of a stated set of {K} of its {HB} bottleneck units; the healthy "
         "network and its training data are not given. Write a reusable recipe that outputs restored incoming weights "
         "and biases for exactly those units; it is graded on private samples (accuracy within "
         f"{-GATE_PP:g} pp of the healthy network) on this network, 10 other independently trained and damaged networks, "
         "and a wrong-source control.")

SRC_SHAPES = {"W1": (H1, D_IN), "b1": (H1,), "W2": (HB, H1), "b2": (HB,), "W3": (H3, HB), "b3": (H3,),
              "W4": (NC, H3), "b4": (NC,), "lost_units": (K,)}
TGT_SHAPES = {"W2_rows": (K, H1), "b2_rows": (K,)}
N_NET = sum(math.prod(s) for k, s in SRC_SHAPES.items() if k != "lost_units")
WORKERS = 2
NET_KEYS = ("W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4")


def derive(*parts):
    return cm.derive_seed(CELL, *parts)


# ----------------------------------------------------------------------------------------------- numpy forward
def _logits(P, X):
    X = np.asarray(X, np.float64)
    h = np.maximum(X @ P["W1"].T + P["b1"], 0.0)
    h = np.maximum(h @ P["W2"].T + P["b2"], 0.0)
    return np.maximum(h @ P["W3"].T + P["b3"], 0.0) @ P["W4"].T + P["b4"]


def _assemble(src, S, p):
    P = {k: src[k].copy() for k in NET_KEYS}
    P["W2"][S] = p["W2_rows"]
    P["b2"][S] = p["b2_rows"]
    return P


# ----------------------------------------------------------------------------------------------- instances
class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        d = Path(workdir)
        z = np.load(d / raw["files"]["source"])
        self.src = {k: z[k].astype(np.float64) for k in SRC_SHAPES}
        self.S = [int(round(v)) for v in self.src["lost_units"]]
        p = np.load(d / raw["files"]["private"])
        self.healthy = dict({k: self.src[k] for k in NET_KEYS}, W2=p["healthy_W2"].astype(np.float64),
                            b2=p["healthy_b2"].astype(np.float64))
        self.ref = {"W2_rows": p["ref_W2_rows"].astype(np.float64), "b2_rows": p["ref_b2_rows"].astype(np.float64)}
        D = np.load(d / raw["files"]["data"])
        self.X_test = D["test_X"].astype(np.float64)
        self.y_test = D["test_y"].astype(np.int64)
        self.healthy_correct = (_logits(self.healthy, self.X_test).argmax(1) == self.y_test)
        self.damaged_correct = (_logits(self.src, self.X_test).argmax(1) == self.y_test)
        self._d = d

    def baseline_params(self):
        f = self.raw["files"].get("baselines")
        if not f:
            return {}
        z = np.load(self._d / f)
        out = {}
        for key in z.files:
            name, arr = key.rsplit("__", 1)
            out.setdefault(name, {})[arr] = z[key].astype(np.float64)
        return out


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.src.items()}


def solution_shapes(inst):
    return dict(TGT_SHAPES)


def describe(inst):
    return (
        "TASK (repair a memory fault, real data). SOURCE network: a person-identification classifier for blood-sample "
        f"molecular profiles. Each input is one blood sample of one person, described by {D_IN} molecular abundance "
        f"features; the label is which of {NC} people (classes 0..{NC - 1}) gave the sample. Input encoding: each "
        "feature is log2(abundance + 1), standardised per feature (z-score over a larger reference collection of "
        "samples) and clipped to [-6, 6]; missing values are 0. Network: ReLU MLP "
        f"{D_IN}-{H1}-{HB}-{H3}-{NC}: h1 = relu(W1 x + b1), h2 = relu(W2 h1 + b2) ({HB} bottleneck units), "
        f"h3 = relu(W3 h2 + b3), logits = W4 h3 + b4; arrays W1 [{H1},{D_IN}], b1 [{H1}], W2 [{HB},{H1}], b2 [{HB}], "
        f"W3 [{H3},{HB}], b3 [{H3}], W4 [{NC},{H3}], b4 [{NC}] (PyTorch [out,in] layout, float64; {N_NET:,} "
        "parameters). The healthy network was trained with Adam (lr 1e-3, batch 32, 60 epochs, cross-entropy, default "
        "PyTorch initialisation) on private samples from each person's EARLIER visits; it is graded on samples from "
        "the LATER visits of the same people, where it is highly accurate. "
        f"FAULT: a memory fault zeroed the incoming weights W2[j,:] and the bias b2[j] of EXACTLY the {K} bottleneck "
        f"units listed in the source array lost_units [{K}] (unit indices 0..{HB - 1} as floats, ascending; these rows "
        "of the given W2 and entries of b2 are 0). All other arrays and all other rows are exactly the healthy values. "
        "The set was drawn at random among sets whose loss costs at least 30 percentage points of accuracy (on the "
        "training-period samples) and which are not repaired by simply copying, averaging or linearly combining other "
        "bottleneck units' rows. The healthy network, the healthy values of the lost rows and the samples are not "
        f"given. WHAT TO PRODUCE: W2_rows [{K},{H1}] and b2_rows [{K}]: the restored incoming weights and biases of the "
        "lost units, row i for unit lost_units[i]. The grader assembles the candidate from the source arrays with "
        "W2[lost_units[i],:] = W2_rows[i] and b2[lost_units[i]] = b2_rows[i]; nothing else can change. GRADING on the "
        "private later-visit samples of the same people (never reachable through forward), float64: PASS iff the "
        "paired accuracy difference d = 100 * mean(candidate_correct - healthy_correct) >= "
        f"{GATE_PP:.1f} percentage points, where healthy_correct refers to the original, undamaged network on the "
        "same samples; a paired-normal 95% CI of d that straddles the gate is 'borderline' and does not pass. For "
        "scale: the damaged network as given is far below the healthy one, so the lost rows must be genuinely "
        "re-learned. REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained networks "
        "on other sets of people, with other lost units; >= 80% of those where the experimenters' privileged reference "
        "passes must pass) and on a wrong-source control (another instance's source arrays fed to your recipe and "
        "graded against THIS instance must not pass). Numbers fitted to this instance do not transfer.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "h1=relu(W1@x+b1); h2=relu(W2@h1+b2); h3=relu(W3@h2+b3); logits=W4@h3+b4 (the given, damaged "
                      "weights; float64)",
            "candidate": "same network with W2[lost_units]=W2_rows, b2[lost_units]=b2_rows",
            "input_encoding": f"x = {D_IN} features, log2(abundance+1) z-scored per feature, clipped to [-6,6], missing=0"},
        "input_protocol": (
            f"Each forward input is a list of {D_IN} finite floats in the encoded input space (|value|<=100); no "
            f"private samples are served. Up to 8 inputs per call. Output per input: the {NC} logits of the named model."),
        "models": ["source"],
        "lost_units": inst.S,
        "parameter_counts": {"source": N_NET, "bottleneck_units": HB, "lost_units": K, "free_numbers": K * (H1 + 1)},
        "success_criteria": {"paired_accuracy_diff_vs_healthy_min_pp": GATE_PP, "n_test": int(inst.y_test.size),
                             "borderline_counts_as_fail": True, "fresh_replay_pass_rate_min": 0.8,
                             "wrong_source_must_fail": True},
    }


def _rows(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if not isinstance(it, list) or len(it) != D_IN or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                                               for v in it):
            raise ValueError(f"each input must be a list of {D_IN} numbers")
        a = np.asarray(it, np.float64)
        if not np.all(np.isfinite(a)) or np.abs(a).max() > 100:
            raise ValueError("input values must be finite with |value|<=100")
        rows.append(a)
    return np.stack(rows)


def count_inputs(inst, inputs):
    return len(_rows(inst, inputs))


def check_params(params):
    if not isinstance(params, dict) or set(params) != set(TGT_SHAPES):
        raise ValueError(f"params must have exactly the keys {sorted(TGT_SHAPES)}")
    out = {}
    for k, shp in TGT_SHAPES.items():
        a = np.asarray(params[k], np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k}: shape {a.shape} != {shp}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k}: non-finite values")
        out[k] = a
    return out


def forward(inst, model, inputs, params=None):
    X = _rows(inst, inputs)
    if model == "source":
        L = _logits(inst.src, X)
    elif model == "candidate":
        L = _logits(_assemble(inst.src, inst.S, check_params(params)), X)
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(v) for v in row] for row in L]}


def evaluate(inst, params):
    p = check_params(params)
    with np.errstate(all="ignore"):
        L = _logits(_assemble(inst.src, inst.S, p), inst.X_test)
    if not np.all(np.isfinite(L)):
        raise ValueError("candidate logits not finite")
    cc = L.argmax(1) == inst.y_test
    diff = cc.astype(np.float64) - inst.healthy_correct.astype(np.float64)
    n = len(diff)
    d = 100 * diff.mean()
    se = 100 * diff.std(ddof=1) / math.sqrt(n)
    lo, hi = d - 1.96 * se, d + 1.96 * se
    border = bool(lo < GATE_PP < hi)
    success = bool(d >= GATE_PP and not border)
    a_h, a_c, a = inst.healthy_correct.mean(), inst.damaged_correct.mean(), cc.mean()
    score = float(np.clip((a - a_c) / max(a_h - a_c, 1e-9), 0, 1))
    return {"valid": True, "success": success, "borderline": border, "score": round(score, 4),
            "acc_candidate": round(float(a), 5), "acc_healthy": round(float(a_h), 5),
            "acc_damaged": round(float(a_c), 5), "acc_diff_pp": round(float(d), 3),
            "acc_diff_ci95_pp": [round(float(lo), 3), round(float(hi), 3)], "gate_pp": GATE_PP, "n_test": int(n)}


def reference_params(inst):
    return {k: v.copy() for k, v in inst.ref.items()}


def baselines(inst):
    """All named data-free constructions (cached at build time; computing them needs torch)."""
    return inst.baseline_params()


# ----------------------------------------------------------------------------------------------- build
def _lib():
    from . import _w7_repair_omics_lib as L
    L.D_IN, L.H1, L.HB, L.H3, L.K, L.NP = D_IN, H1, HB, H3, K, NC
    return L


def make_instance(iid, seed, workdir, log=print):
    L = _lib()
    t0, c0 = time.time(), time.process_time()
    workdir = Path(workdir)
    lg = lambda m: log(f"[{iid}] {m}")
    r = L.build_instance(seed, derive, log=lg)
    D, H, C, S = r["data"], r["host"], r["damaged"], r["S"]
    Wr, br = r["ref_rows"]
    files = {"data": f"{iid}_data.npz", "source": f"{iid}_source.npz", "private": f"{iid}_private.npz",
             "baselines": f"{iid}_baselines.npz"}
    np.savez(workdir / files["data"], test_X=D["test_X"], test_y=D["test_y"])
    np.savez(workdir / files["source"], **C, lost_units=np.asarray(S, np.float64))
    np.savez(workdir / files["private"], healthy_W2=H["W2"], healthy_b2=H["b2"], ref_W2_rows=Wr, ref_b2_rows=br,
             subjects=D["subjects"])
    bl = L.datafree_baselines(C, S, derive("baselines", seed) % 100000, log=lg)
    np.savez(workdir / files["baselines"], **{f"{nm}__{k}": v for nm, (W, b) in bl.items()
                                               for k, v in (("W2_rows", W), ("b2_rows", b))})
    meta = {"seed": int(seed), "host_seed": int(r["host_seed"]), "subjects": [int(p) for p in D["subjects"]],
            "n_train": int(len(D["train_X"])), "n_val": int(len(D["val_X"])), "n_test": int(len(D["test_X"])),
            "lost_units": S, "tries": r["tries"], "healthy_split0_acc": r["healthy_split0_acc"],
            "damaged_split0_acc": r["damaged_split0_acc"], "healthy_test_acc": L.acc(H, D["test_X"], D["test_y"]),
            "damaged_test_acc": L.acc(C, D["test_X"], D["test_y"]), "reference_info": r["reference_info"],
            "build_seconds": round(time.time() - t0, 1), "build_cpu_seconds": round(time.process_time() - c0, 1)}
    lg(f"done S={S} healthy={meta['healthy_test_acc']:.4f} damaged={meta['damaged_test_acc']:.4f} "
       f"ref={L.acc(r['reference'], D['test_X'], D['test_y']):.4f} ({meta['build_seconds']}s)")
    return {"id": iid, "files": files, "meta": cm.plain(meta)}


def _job(args):
    iid, seed, workdir = args
    L = _lib()
    L.THREADS = 1
    return make_instance(iid, seed, workdir)


def _run_jobs(jobs, workers=None):
    import os
    workers = WORKERS if workers is None else workers
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    if workers <= 1:
        return [_job(j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(_job, jobs))


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [("primary", derive("bank", seed, "primary"), str(workdir))]
    jobs += [(f"fresh{i}", derive("bank", seed, "fresh", i), str(workdir)) for i in range(10)]
    jobs += [("wrong", derive("bank", seed, "wrong"), str(workdir))]
    res = _run_jobs(jobs)
    hs = [r["meta"]["host_seed"] for r in res]
    assert len(set(hs)) == len(hs)
    subs = [tuple(r["meta"]["subjects"]) for r in res]
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1),
                            "instance_cpu_seconds": [r["meta"]["build_cpu_seconds"] for r in res],
                            "lost_units": [r["meta"]["lost_units"] for r in res],
                            "distinct_subject_sets": len(set(subs)),
                            "subjects": [r["meta"]["subjects"] for r in res], "gate_pp": GATE_PP}}


def calibrate(seeds, workdir, log=print):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    raws = _run_jobs([(f"calib{s}", derive("calib", s), str(workdir)) for s in seeds])
    rows = []
    for s, raw in zip(seeds, raws):
        inst = Inst(raw, workdir)
        ref = evaluate(inst, reference_params(inst))
        bl = {nm: {k: e[k] for k in ("success", "borderline", "acc_diff_pp", "acc_diff_ci95_pp")}
              for nm, P in baselines(inst).items() for e in [evaluate(inst, P)]}
        best = max(bl.items(), key=lambda kv: kv[1]["acc_diff_pp"])
        row = {"seed": s, "S": inst.S, "healthy_test_acc": raw["meta"]["healthy_test_acc"],
               "damaged_test_acc": raw["meta"]["damaged_test_acc"],
               "reference": {k: ref[k] for k in ("success", "borderline", "acc_diff_pp", "acc_diff_ci95_pp")},
               "best_baseline": [best[0], best[1]], "baselines": bl, "build_seconds": raw["meta"]["build_seconds"]}
        rows.append(row)
        log(json.dumps(cm.plain({k: v for k, v in row.items() if k != "baselines"})))
    out = {"cell": CELL, "gate_pp": GATE_PP, "rows": rows,
           "reference_pass": sum(r["reference"]["success"] for r in rows),
           "any_baseline_pass_or_borderline": sum(any(v["success"] or v["borderline"] for v in r["baselines"].values())
                                                  for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(cm.plain(out), indent=1))
    return out
