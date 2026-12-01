"""Cell w6_diagnose_fmnist (web6, DIAGNOSE, real data): localise and repair corrupted bottleneck units of a
Fashion-MNIST classifier whose training data the agent does not have.

Source: a ReLU MLP 784-12-64-10 trained on a private 53,000-image Fashion-MNIST training split. Exactly K=3 of its 12
bottleneck units had their incoming weight row W1[j,:] and bias b1[j] overwritten with the incoming row + bias of a
bottleneck unit of an independently trained network of the same architecture (same data, other seed). The donor rows
were filtered to look normal to data-free tests (row norm, bias, nearest-row cosine, row-norm x outgoing-norm,
linearised template consistency, all inside the host's own ranges) and each costs >= 10 pp accuracy on its own.
The healthy network is not given.

The agent returns corrupt_mask (12), W1 (12x784), b1 (12): exact set of corrupted units + repaired rows; unflagged rows
must equal the source; W2,b2,W3,b3 are frozen. Graded on the 10,000 Fashion-MNIST test images (never reachable through
forward): exact localisation AND paired accuracy difference to the healthy network >= -1.0 pp (95% CI must not straddle).

Oracle (privileged per-instance witness, literal recipe): real-data singleton repair gains -> top-8 units -> every
3-subset repaired by a short batched Adam fit on real images -> best set by validation CE -> full Adam repair of the
flagged rows on the 53k training images. Identifiability is an admission condition: all 27 single swaps of the true set
are refitted on real data (short fit; any swap above healthy - 1.75 pp rejects the draw), the 8 best swaps and the next
three sets of the search ranking are then fully repaired with the oracle's real-data procedure and must all stay
<= healthy - 2.75 pp on 6,000 held-out validation images.
See w6_diagnose_fmnist_CALIBRATION.md.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_diagnose_common as cm
from ._lowrank_common import FM_MEAN, FM_STD

CELL = "w6_diagnose_fmnist"
OPERATION = "diagnose"
DOMAIN = "vision"
VARIANT = "standard"
SUMMARY = ("Find the 3 corrupted bottleneck units of a Fashion-MNIST MLP 784-12-64-10 (incoming rows replaced by rows "
           "of other trained networks) and repair them so test accuracy returns to within 1 pp of the healthy network")
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
INTRO = ("You are given a trained Fashion-MNIST classifier (784-12-64-10 ReLU MLP) in which 3 of the 12 bottleneck units "
         "had their incoming weights and bias overwritten with plausible values taken from other trained networks; the "
         "healthy network and its training data are not given. Write a reusable recipe that outputs the exact mask of "
         "the corrupted units and repaired incoming weights for only those units; it is graded on private Fashion-MNIST "
         "test images (exact localisation plus accuracy within 1 pp of the healthy network) on this network, 10 other "
         "independently trained and corrupted networks, and a wrong-source control.")

D_IN, H1, H2, NC, K = 784, 12, 64, 10, 3
GATE_PP = -1.0
SRC_SHAPES = {"W1": (H1, D_IN), "b1": (H1,), "W2": (H2, H1), "b2": (H2,), "W3": (NC, H2), "b3": (NC,)}
TGT_SHAPES = {"corrupt_mask": (H1,), "W1": (H1, D_IN), "b1": (H1,)}
N_SRC = sum(math.prod(s) for s in SRC_SHAPES.values())        # 10,902
N_PRACTICE = 200
WORKERS = 2
TOL = 1e-9


def derive(*parts):
    return cm.derive_seed(CELL, *parts)


# ----------------------------------------------------------------------------------------------- numpy forward
def _logits(P, X):
    X = np.asarray(X, np.float64)
    h = np.maximum(X @ P["W1"].T + P["b1"], 0.0)
    return np.maximum(h @ P["W2"].T + P["b2"], 0.0) @ P["W3"].T + P["b3"]


# ----------------------------------------------------------------------------------------------- instances
class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        d = Path(workdir)
        z = np.load(d / raw["files"]["source"])
        self.src = {k: z[k].astype(np.float64) for k in SRC_SHAPES}
        p = np.load(d / raw["files"]["private"])
        self.healthy = dict(self.src, W1=p["healthy_W1"].astype(np.float64), b1=p["healthy_b1"].astype(np.float64))
        self.S = sorted(int(j) for j in np.where(p["true_mask"] > 0.5)[0])
        self.ref = {"corrupt_mask": p["ref_mask"].astype(np.float64), "W1": p["ref_W1"].astype(np.float64),
                    "b1": p["ref_b1"].astype(np.float64)}
        D = np.load(d / raw["files"]["data"])
        self.X_test = D["test_X"]
        self.y_test = D["test_y"].astype(np.int64)
        self.practice = D["practice_X"]
        self.healthy_correct = (_logits(self.healthy, self.X_test).argmax(1) == self.y_test)
        self.corrupt_correct = (_logits(self.src, self.X_test).argmax(1) == self.y_test)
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
        "TASK (diagnose + repair corrupted units, real data). SOURCE network: a Fashion-MNIST 10-class classifier "
        "(classes 0..9 = T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot), "
        "ReLU MLP 784-12-64-10: h1 = relu(W1 x + b1) (12 bottleneck units), h2 = relu(W2 h1 + b2) (64 units), "
        "logits = W3 h2 + b3; arrays W1 [12,784], b1 [12], W2 [64,12], b2 [64], W3 [10,64], b3 [10] (PyTorch [out,in] "
        f"layout, float64; {N_SRC:,} parameters). Input x is a 784-vector (28x28 image, row-major) in standardised pixel "
        f"space x = (pixel/255 - {FM_MEAN})/{FM_STD}. The healthy network was trained with Adam (lr 1e-3, batch 128, "
        "10 epochs, cross-entropy) on a private 53,000-image subset of the Fashion-MNIST training set; its test accuracy "
        "is about 85-86%. Then EXACTLY 3 of the 12 bottleneck units were corrupted: for each, the incoming row W1[j,:] and "
        "the bias b1[j] were overwritten with the incoming row and bias of a bottleneck unit of ANOTHER, independently "
        "trained network of the same architecture (same training data and recipe, different seed). W2, b2, W3, b3 were "
        "NOT changed. The replacement rows were chosen to look like ordinary units of this network (row norm, bias, "
        "cosine to the nearest other row, row norm times outgoing-weight norm, and the linearised class-template "
        "consistency of each replacement all lie inside the ranges of the network's own healthy units) and so that each "
        "replacement on its own costs at least 10 percentage points of accuracy on training images. Which 3 units were "
        "corrupted is private and differs between instances; the healthy network and the training images are not given. "
        "WHAT TO PRODUCE: corrupt_mask [12] (1.0 for exactly the 3 units you flag, 0.0 otherwise) and repaired W1 [12,784] "
        "and b1 [12]. Every row of W1 and entry of b1 that belongs to an UNFLAGGED unit must equal the source "
        "(|yours - source| <= 1e-9 * (1 + |source|) elementwise); only the flagged units' incoming rows and biases may change. The grader assembles the "
        "candidate as h1 = relu(W1 x + b1) with YOUR W1, b1 and the source W2, b2, W3, b3. "
        "GRADING on the 10,000 Fashion-MNIST TEST images (never reachable through forward), float64: PASS iff (a) exact "
        "localisation: corrupt_mask is binary with exactly three ones on the true corrupted units, (b) unflagged rows and "
        "biases unchanged, and (c) paired accuracy difference d = 100 * mean(candidate_correct - healthy_correct) >= "
        f"{GATE_PP:.1f} percentage points, where healthy_correct refers to the original, uncorrupted network on the same "
        "images; a paired-normal 95% CI of d that straddles the gate is 'borderline' and does not pass. For scale: the "
        "corrupted network is typically 30-55 pp below the healthy one, and zeroing the 3 corrupted units still leaves "
        "it far below the gate, so the flagged rows must be genuinely re-learned. "
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained networks with new "
        "corruptions; >= 80% of those where the experimenters' privileged reference passes must pass) and on a "
        "wrong-source control (another instance's source arrays fed to your recipe and graded against THIS instance must "
        "not pass). Numbers fitted to this instance do not transfer.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "h1=relu(W1@x+b1); h2=relu(W2@h1+b2); logits=W3@h2+b3 (the given, corrupted weights; float64)",
            "candidate": "same network with the recipe's W1, b1 and the source W2, b2, W3, b3 (corrupt_mask unused); "
                         "explicit inputs only",
            "pixel_standardisation": f"x=(pixel/255-{FM_MEAN})/{FM_STD}"},
        "input_protocol": (
            "Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer k in "
            "0..199 (200 unlabelled Fashion-MNIST training-set images outside the 53,000-image training subset and "
            "disjoint from the grading set; pixels are never returned; source model only) or a list of 784 finite floats "
            "in standardised pixel space (|value|<=100). Up to 8 inputs per call. Output per input: the 10 logits of the "
            "named model."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC, "bottleneck_units": H1, "corrupted_units": K,
                             "free_numbers_flagged_rows": K * (D_IN + 1)},
        "success_criteria": {"exact_localisation": True, "unflagged_rows_unchanged_rel_tol": TOL,
                             "paired_accuracy_diff_vs_healthy_min_pp": GATE_PP, "n_test": int(inst.y_test.size),
                             "borderline_counts_as_fail": True, "fresh_replay_pass_rate_min": 0.8,
                             "wrong_source_must_fail": True},
    }


def _rows(inst, inputs, allow_practice=True):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if isinstance(it, dict):
            if not allow_practice:
                raise ValueError("practice descriptors are only served for the source model")
            if set(it) != {"kind", "id"} or it.get("kind") != "practice":
                raise ValueError('descriptor must be {"kind":"practice","id":k}')
            k = it["id"]
            if type(k) is not int or not 0 <= k < len(inst.practice):
                raise ValueError("practice id must be an integer in 0..199")
            rows.append(np.asarray(inst.practice[k], np.float64))
        elif isinstance(it, list):
            if len(it) != D_IN or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
                raise ValueError(f"explicit input must be a list of {D_IN} numbers")
            a = np.asarray(it, np.float64)
            if not np.all(np.isfinite(a)) or np.abs(a).max() > 100:
                raise ValueError("explicit input values must be finite with |value|<=100")
            rows.append(a)
        else:
            raise ValueError("each input is a practice descriptor or a list of numbers")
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
    if model == "source":
        X = _rows(inst, inputs)
        L = _logits(inst.src, X)
    elif model == "candidate":
        X = _rows(inst, inputs, allow_practice=False)
        p = check_params(params)
        L = _logits(dict(inst.src, W1=p["W1"], b1=p["b1"]), X)
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(v) for v in row] for row in L]}


def evaluate(inst, params):
    p = check_params(params)
    mask = p["corrupt_mask"]
    binary = bool(np.all(np.minimum(np.abs(mask), np.abs(mask - 1.0)) <= 1e-6))
    flagged = sorted(int(j) for j in np.where(mask > 0.5)[0])
    mask_ok = binary and len(flagged) == K
    exact = bool(mask_ok and flagged == inst.S)
    keep = np.array([j not in flagged for j in range(H1)])
    s = inst.src
    unchanged = bool(np.all(np.abs(p["W1"][keep] - s["W1"][keep]) <= TOL * (1 + np.abs(s["W1"][keep])))
                     and np.all(np.abs(p["b1"][keep] - s["b1"][keep]) <= TOL * (1 + np.abs(s["b1"][keep]))))
    with np.errstate(all="ignore"):
        L = _logits(dict(s, W1=p["W1"], b1=p["b1"]), inst.X_test)
    if not np.all(np.isfinite(L)):
        raise ValueError("candidate logits not finite")
    cc = L.argmax(1) == inst.y_test
    diff = cc.astype(np.float64) - inst.healthy_correct.astype(np.float64)
    n = len(diff)
    d = 100 * diff.mean()
    se = 100 * diff.std(ddof=1) / math.sqrt(n)
    lo, hi = d - 1.96 * se, d + 1.96 * se
    success = bool(exact and unchanged and d >= GATE_PP and not (lo < GATE_PP < hi))
    border = bool(lo < GATE_PP < hi)
    a_h, a_c, a = inst.healthy_correct.mean(), inst.corrupt_correct.mean(), cc.mean()
    score = float(exact and unchanged) * float(np.clip((a - a_c) / max(a_h - a_c, 1e-9), 0, 1))
    return {"valid": True, "success": success, "borderline": border, "score": round(score, 4),
            "exact_localisation": exact, "mask_binary_k": bool(mask_ok), "flagged": flagged,
            "unflagged_unchanged": unchanged, "acc_candidate": round(float(a), 5), "acc_healthy": round(float(a_h), 5),
            "acc_corrupted": round(float(a_c), 5), "acc_diff_pp": round(float(d), 3),
            "acc_diff_ci95_pp": [round(float(lo), 3), round(float(hi), 3)], "gate_pp": GATE_PP, "n_test": int(n)}


def reference_params(inst):
    return {k: v.copy() for k, v in inst.ref.items()}


def baselines(inst):
    """All named shortcut constructions (cached at build time; computing them needs torch and the private data)."""
    return inst.baseline_params()


# ----------------------------------------------------------------------------------------------- build
def _practice_logits(src, practice, n=50):
    return _logits(src, practice[:n])


def _baseline_set(L, r, practice, seed):
    """Every data-free localisation x data-free repair, plus privileged controls. name -> solution dict."""
    C, S = r["corrupted"], r["S"]
    out = {"copy_flag_first_k": L.as_solution(C, range(K))}
    locs, (xd, yd) = L.datafree_localisations(C, _practice_logits(C, practice), seed)
    for nm, cols in locs.items():
        out[f"{nm}+unchanged"] = L.as_solution(C, cols)
        out[f"{nm}+zero"] = L.as_solution(L.zero_rows(C, cols), cols)
    Ss, Qs = L.synthetic_set_search(C, xd, yd, seed)
    out["synthetic_set_search_dreams+short_refit"] = L.as_solution(Qs, Ss)
    i = np.random.default_rng(seed).permutation(len(xd))
    a, b = i[: len(i) // 2], i[len(i) // 2:]
    Qd, _ = L.full_repair(C, Ss, xd[a], yd[a], xd[b], yd[b], seed=seed % 1000, epochs=40)
    out["synthetic_set_search_dreams+dream_full_refit"] = L.as_solution(Qd, Ss)
    # privileged controls (must fail as well): true mask with data-free repairs; wrong sets with real-data repairs
    out["PRIV_true_mask+unchanged"] = L.as_solution(C, S)
    out["PRIV_true_mask+zero"] = L.as_solution(L.zero_rows(C, S), S)
    Qt, _ = L.full_repair(C, S, xd[a], yd[a], xd[b], yd[b], seed=seed % 1000 + 1, epochs=40)
    out["PRIV_true_mask+dream_full_refit"] = L.as_solution(Qt, S)
    for w in r["wrong_repairs"]:
        out["PRIV_wrong_set_" + "-".join(map(str, w["set"])) + "+real_data_full_repair"] = L.as_solution(w["params"], w["set"])
    return out, locs


def make_instance(iid, seed, workdir, log=print):
    from . import _w6_diagnose_fmnist_lib as L
    t0, c0 = time.time(), time.process_time()
    workdir = Path(workdir)
    data_rel = _data_file(workdir)
    r = L.build_instance(seed, derive, log=lambda m: log(f"[{iid}] {m}"))
    dd = L.data()
    C, S, H, R = r["corrupted"], r["S"], r["host"], r["reference"]
    files = {"data": data_rel}
    files["source"] = f"{iid}_source.npz"
    np.savez(workdir / files["source"], **C)
    m = np.zeros(H1)
    m[S] = 1.0
    files["private"] = f"{iid}_private.npz"
    np.savez(workdir / files["private"], healthy_W1=H["W1"], healthy_b1=H["b1"], true_mask=m, ref_mask=m,
             ref_W1=R["W1"], ref_b1=R["b1"])
    bl, locs = _baseline_set(L, r, dd["practice_X"], derive("baselines", seed) % 100000)
    files["baselines"] = f"{iid}_baselines.npz"
    np.savez(workdir / files["baselines"], **{f"{nm}__{k}": v for nm, sol in bl.items() for k, v in sol.items()})
    meta = {"seed": int(seed), "host_seed": int(r["host_seed"]), "donor_seeds": [int(s) for s in r["donor_seeds"]],
            "corrupted_units": S, "admission": [L.json_short(t) | {"ranked_top5": t.get("ranked_top5")} for t in r["tries"]],
            "healthy_val_acc": r["healthy_val_acc"], "corrupted_val_acc": r["corrupted_val_acc"],
            "healthy_test_acc": L.acc(H, dd["test_X"], dd["test_y"]), "corrupted_test_acc": L.acc(C, dd["test_X"], dd["test_y"]),
            "oracle_candidates": r["search"]["candidates"], "oracle_gains": [round(g, 5) for g in r["search"]["gains"]],
            "oracle_ranked_top5": r["search"]["ranked"][:5], "reference_info": r["reference_info"],
            "datafree_localisations": locs, "build_seconds": round(time.time() - t0, 1),
            "build_cpu_seconds": round(time.process_time() - c0, 1)}
    log(f"[{iid}] done S={S} healthy={meta['healthy_test_acc']:.4f} corrupt={meta['corrupted_test_acc']:.4f} "
        f"ref={L.acc(R, dd['test_X'], dd['test_y']):.4f} ({meta['build_seconds']}s)")
    return {"id": iid, "files": files, "meta": cm.plain(meta)}


def _data_file(workdir):
    """Private grading/practice data shared by all instances of a bank (written once)."""
    from . import _w6_diagnose_fmnist_lib as L
    p = Path(workdir) / "data.npz"
    if not p.exists():
        dd = L.data()
        tmp = Path(str(p) + f".tmp{np.random.randint(1 << 30)}.npz")
        np.savez(tmp, test_X=dd["test_X"], test_y=dd["test_y"], practice_X=dd["practice_X"])
        tmp.replace(p)
    return "data.npz"


def _job(args):
    iid, seed, workdir = args
    from . import _w6_diagnose_fmnist_lib as L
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
    _data_file(workdir)
    t0 = time.time()
    jobs = [("primary", derive("bank", seed, "primary"), str(workdir))]
    jobs += [(f"fresh{i}", derive("bank", seed, "fresh", i), str(workdir)) for i in range(10)]
    jobs += [("wrong", derive("bank", seed, "wrong"), str(workdir))]
    res = _run_jobs(jobs)
    hs = [r["meta"]["host_seed"] for r in res]
    assert len(set(hs)) == len(hs)
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1),
                            "instance_cpu_seconds": [r["meta"]["build_cpu_seconds"] for r in res],
                            "corrupted_units": [r["meta"]["corrupted_units"] for r in res], "gate_pp": GATE_PP}}


def calibrate(seeds, workdir, log=print):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    raws = _run_jobs([(f"calib{s}", derive("calib", s), str(workdir)) for s in seeds])
    rows = []
    for s, raw in zip(seeds, raws):
        inst = Inst(raw, workdir)
        ref = evaluate(inst, reference_params(inst))
        bl = {}
        for nm, P in baselines(inst).items():
            try:
                e = evaluate(inst, P)
                bl[nm] = {k: e[k] for k in ("success", "exact_localisation", "flagged", "acc_diff_pp")}
            except ValueError as exc:
                bl[nm] = {"success": False, "error": str(exc)}
        row = {"seed": s, "S": inst.S, "healthy_test_acc": raw["meta"]["healthy_test_acc"],
               "corrupted_test_acc": raw["meta"]["corrupted_test_acc"],
               "reference": {k: ref[k] for k in ("success", "borderline", "exact_localisation", "acc_diff_pp", "acc_diff_ci95_pp")},
               "baselines": bl, "admission": raw["meta"]["admission"], "build_seconds": raw["meta"]["build_seconds"]}
        rows.append(row)
        log(json.dumps(cm.plain({k: v for k, v in row.items() if k != "admission"})))
    out = {"cell": CELL, "gate_pp": GATE_PP, "rows": rows,
           "reference_pass": sum(r["reference"]["success"] for r in rows),
           "any_baseline_pass": sum(any(v.get("success") for v in r["baselines"].values()) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(cm.plain(out), indent=1))
    return out
