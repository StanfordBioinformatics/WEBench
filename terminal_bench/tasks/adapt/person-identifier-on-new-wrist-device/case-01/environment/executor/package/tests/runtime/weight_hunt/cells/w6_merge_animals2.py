"""Cell w6_merge_animals2 (web6c, MERGE, vision, natural photos): merge two breed classifiers trained on disjoint breeds.

Two CNNs of the same small unusual architecture (3x5 / 5x3 rectangular kernels, a dilated 3x3 conv, 92,869 parameters
each) are trained independently on hidden natural photographs of two DISJOINT sets of 5 animal breeds: one source sees
only 5 cat breeds, the other only 5 dog breeds (breeds and which side is which drawn per instance). The agent's recipe outputs ONE network of the same architecture with a 10-way
head (A's breeds then B's breeds; 93,194 numbers) that must classify all 10 breeds on private test photos (never
reachable through forward). Gates: 10-way accuracy >= the instance's privileged oracle accuracy minus a stated margin,
and per-subset floors. (Agent-visible text never names the photo collection.)

Oracle (privileged, per instance, web6 rule): the data-free stack-and-prune merge fine-tuned on the hidden training
photos of all 10 breeds with labels (cross-entropy + within-group KL from the two sources), stored as a literal witness
(rounded to 1e-4; ~0.7 MB recipe). A network of the same architecture trained jointly from scratch is reported too.
Data-free baselines that must fail: copy one source, weight averaging, weight-matching averaging, task arithmetic,
TIES, stack + prune with head calibrations (raw, z-score, max-logit, energy), with and without least-squares
compensation on synthetic inputs, and distillation of both sources into the merged network on synthetic inputs (1/f
colour noise, dead leaves, model-inversion "dreams" with their target labels), short and long fits.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _lowrank_common as LC
from . import _w6_merge_animals2_lib as ML

CELL = "w6_merge_animals2"
OPERATION = "merge"
DOMAIN = "vision"
VARIANT = "nonstandard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
KA, KB, K = ML.KA, ML.KB, ML.K
SHAPES = ML.shapes(K)
SRC_SHAPES = {**{f"A_{k}": v for k, v in ML.shapes(KA).items()}, **{f"B_{k}": v for k, v in ML.shapes(KB).items()}}
SUMMARY = ("Merge two 92,869-parameter CNNs (rectangular and dilated kernels) trained on hidden photos of two disjoint "
           "sets of 5 animal breeds into ONE network of the same architecture with a 10-way head, graded on private "
           "test photos.")
INTRO = ("You are given two image classifiers of the same small convolutional architecture, each trained on hidden "
         "natural photographs of its own 5 animal breeds (one source only cat breeds, the other only dog breeds). Write a reusable "
         "`weight-transfer-v1` recipe that outputs ONE network of the same architecture with a 10-way head classifying "
         "all 10 breeds; it is graded on hidden test photos (10-way accuracy against a stated per-instance level and "
         "per-subset floors), on 10 fresh independently trained pairs with new breeds, and on a wrong-source control.")
MARGIN = 0.07                 # accuracy gate = oracle accuracy - MARGIN (per instance, stated in public())
GROUP_FLOOR = 0.20            # 10-way accuracy on the test photos of EACH source's breeds (fixed)
MODELS = ["source_a", "source_b"]
WITNESS_DECIMALS = 4
N_PRACTICE = ML.PRACTICE_PER_BREED * K
DIN = 3 * 32 * 32


def _save(workdir, rel, arrays):
    p = Path(workdir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{k: np.asarray(v) for k, v in arrays.items()})
    return rel


def data_file(workdir):
    """Private photos shared by all instances of a bank: every private-test photo and every practice photo (uint8)."""
    rel = "data.npz"
    if not (Path(workdir) / rel).exists():
        R = ML.raw()
        te = np.flatnonzero(R["split"] == 1)
        pr = np.flatnonzero(R["practice"])
        _save(workdir, rel, {"test_u8": R["images"][te], "test_breed": R["breed"][te],
                             "practice_u8": R["images"][pr], "practice_breed": R["breed"][pr]})
    return rel


class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        self.dir = Path(workdir)
        z = np.load(self.dir / raw["files"]["source"])
        self.src = {k: np.asarray(z[k], np.float64) for k in list(SRC_SHAPES) + ["A_breeds", "B_breeds"]}
        self.PA = {k: self.src[f"A_{k}"] for k in ML.NET}
        self.PB = {k: self.src[f"B_{k}"] for k in ML.NET}
        self.A = [int(c) for c in self.src["A_breeds"]]
        self.B = [int(c) for c in self.src["B_breeds"]]
        self.order = self.A + self.B
        self._grade = None
        self._practice = None

    @property
    def grade(self):
        """(X test [n,3,32,32], output-position labels)."""
        if self._grade is None:
            D = np.load(self.dir / self.raw["files"]["data"])
            m = np.isin(D["test_breed"], self.order)
            self._grade = (ML.to_input(D["test_u8"][m]), ML.positions(D["test_breed"][m], self.order))
        return self._grade

    @property
    def practice(self):
        if self._practice is None:
            D = np.load(self.dir / self.raw["files"]["data"])
            m = np.isin(D["practice_breed"], self.order)
            self._practice = ML.to_input(D["practice_u8"][m])
        return self._practice


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.src.items()}


def solution_shapes(inst):
    return dict(SHAPES)


# ----------------------------------------------------------------------------------------------- grading
def check_params(params):
    out = {}
    for k, shp in SHAPES.items():
        if k not in params:
            raise ValueError(f"missing {k}")
        a = np.asarray(params[k], np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k} has shape {a.shape}, expected {shp}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k} is not finite")
        out[k] = a
    extra = set(params) - set(SHAPES)
    if extra:
        raise ValueError(f"unexpected outputs {sorted(extra)}")
    return out


def _raw_metrics(inst, params):
    M = check_params(params)
    X, y = inst.grade
    with np.errstate(all="ignore"):
        L = ML.logits_np(M, X)
    if not np.all(np.isfinite(L)):
        raise ValueError("candidate produced non-finite logits")
    pred = L.argmax(1)
    out = {"n_test": int(len(y))}
    k = int((pred == y).sum())
    lo, hi = LC.wilson(k, len(y))
    out["accuracy"] = round(k / len(y), 5)
    out["accuracy_wilson95"] = [round(lo, 5), round(hi, 5)]
    for g, m in (("A", y < KA), ("B", y >= KA)):
        kg = int((pred[m] == y[m]).sum())
        lo, hi = LC.wilson(kg, int(m.sum()))
        out[f"acc_group_{g}"] = round(kg / int(m.sum()), 5)
        out[f"acc_group_{g}_wilson95"] = [round(lo, 5), round(hi, 5)]
    out["group_routing_accuracy"] = round(float(((pred < KA) == (y < KA)).mean()), 5)
    return out


def gates(inst):
    ref = inst.meta["reference"]["accuracy"]
    return {"accuracy_min": round(ref - MARGIN, 4), "group_accuracy_min": GROUP_FLOOR}


def evaluate(inst, params):
    m = _raw_metrics(inst, params)
    g = gates(inst)
    ga, gg = g["accuracy_min"], g["group_accuracy_min"]
    ok = {"accuracy": m["accuracy"] >= ga, "group_A": m["acc_group_A"] >= gg, "group_B": m["acc_group_B"] >= gg}
    border = any(lo < t < hi for (lo, hi), t in ((m["accuracy_wilson95"], ga), (m["acc_group_A_wilson95"], gg),
                                                 (m["acc_group_B_wilson95"], gg)))
    r = inst.meta["reference"]["accuracy"]
    score = float(np.clip((m["accuracy"] - 0.1) / max(r - 0.1, 1e-9), 0.0, 1.0))
    return {"valid": True, "success": bool(all(ok.values()) and not border), "borderline": bool(border),
            "score": round(score, 4), **m, "gates": g, "passed_gates": ok, "reference": inst.meta.get("reference"),
            "joint": inst.meta.get("joint")}


def reference_params(inst):
    if "reference" not in inst.raw["files"]:
        raise ValueError("instance has no reference")
    z = np.load(inst.dir / inst.raw["files"]["reference"])
    return {k: np.asarray(z[k], np.float64) for k in SHAPES}


# ----------------------------------------------------------------------------------------------- public interface
def public(inst):
    g = gates(inst)
    n = ML.n_params(KA)
    a = ", ".join(str(c) for c in inst.A)
    b = ", ".join(str(c) for c in inst.B)
    desc = (
        "Task (merge, real data). The data are natural photographs of animal breeds (cats and dogs); breeds are "
        "identified by arbitrary integer ids. Each photo is a 64x64 RGB image; "
        "the network input x is a 3x32x32 tensor (channel-major, NCHW): the photo averaged over 2x2 pixel blocks, scaled "
        "to [0,1] and standardised per channel, x[c]=(v-m_c)/s_c with m=(0.485,0.456,0.406), s=(0.229,0.224,0.225). "
        "source contains TWO classifiers of the same convolutional architecture (PyTorch Conv2d semantics, i.e. "
        "cross-correlation with zero padding; ReLU after every conv and after f1; max-pool = 2x2 max, stride 2): "
        "c1: conv 3->16, kernel 3x5, padding (1,2) [W 16x3x3x5, b 16]; ReLU; max-pool -> 16x16x16. "
        "c2: conv 16->32, kernel 5x3, padding (2,1) [W 32x16x5x3, b 32]; ReLU; max-pool -> 32x8x8. "
        "c3: conv 32->64, kernel 3x3, dilation 2, padding 2 [W 64x32x3x3, b 64]; ReLU; max-pool -> 64x4x4. "
        "flatten channel-major (index = channel*16 + row*4 + col) -> 1024; f1: Linear 1024->64 [W 64x1024, b 64]; ReLU; "
        f"f2: Linear 64->k [W kx64, b k]; logits. Each source has k=5 outputs ({n:,} parameters). Source A (arrays "
        f"A_c1_W, A_c1_b, ..., A_f2_W, A_f2_b) classifies ONLY the breeds A_breeds = [{a}] (logit j = breed "
        f"A_breeds[j]); source B (B_c1_W, ..., B_f2_b) classifies ONLY B_breeds = [{b}]. The two breed sets are disjoint; "
        "one source's 5 breeds are all cat breeds and the other's all dog breeds (which is which varies per instance). "
        f"Each source was trained independently (own init and data order) for {ML.SOURCE_TRAIN['epochs']} epochs "
        f"(AdamW lr {ML.SOURCE_TRAIN['lr']:g}, weight decay {ML.SOURCE_TRAIN['wd']:g}, batch {ML.SOURCE_TRAIN['bs']}, "
        "cosine schedule, random horizontal flips and +-2 pixel translations, cross-entropy) on a small number (on "
        "the order of a hundred) of hidden training photos of EACH of its own 5 breeds; neither source ever saw a photo of the other's breeds. No photos "
        "are provided. Produce a recipe that emits ONE merged network of the same architecture with a 10-way head: "
        "c1_W, c1_b, c2_W, c2_b, c3_W, c3_b, f1_W, f1_b (same shapes as above), f2_W (10x64), f2_b (10). OUTPUT ORDER: "
        f"merged logit j is breed ORDER[j], ORDER = A_breeds followed by B_breeds = [{', '.join(str(c) for c in inst.order)}]; "
        "predicted breed = ORDER[argmax]. Evaluation is float64. GATES (on the private test photos of these 10 breeds, "
        f"never reachable through forward): PASS iff (1) 10-way accuracy >= {g['accuracy_min']:.4f} "
        f"and (2) for EACH source's breed set, the 10-way accuracy on the test photos of those 5 breeds >= "
        f"{g['group_accuracy_min']:.2f}, and no 95% Wilson interval straddles its gate (a straddle is 'borderline' = "
        f"not a pass). The accuracy gate is the instance's ORACLE accuracy minus {MARGIN:.2f}: the oracle is the "
        "experimenters' merge fine-tuned with labels on the hidden training photos of all 10 breeds (it reaches about "
        "the accuracy of a network of this architecture trained jointly on the 10 breeds), so it passes; each fresh "
        "instance has its own gate by the same rule. Non-finite outputs or a recipe error = invalid. REPLAY RULE: the "
        "same recipe is re-run unchanged on 10 fresh instances of this family (independently trained source pairs "
        "with new seeds and new random breed sets, 5 cat breeds on one side and 5 dog breeds on the other, given in their "
        "A_breeds / B_breeds) and must pass on >=80% of those "
        "where the experimenters' reference passes (at least 6); a wrong-source control (another instance's arrays "
        "fed to your recipe, graded against this instance) must fail.")
    defs = {"source_a": "logits(5) of source A on input x (architecture above); logit j = breed A_breeds[j]",
            "source_b": "logits(5) of source B on input x; logit j = breed B_breeds[j]",
            "candidate": "logits(10) of your merged network; logit j = breed (A_breeds+B_breeds)[j]",
            "dtype": "float64"}
    proto = (f"Each forward input is either a practice descriptor {{\"kind\":\"practice\",\"id\":k}} with integer k in "
             f"0..{N_PRACTICE - 1} ({N_PRACTICE} unlabelled photos of these 10 breeds, not used to train any source "
             "and disjoint from the graded test photos; pixels are never returned) or a list of 3072 finite floats "
             "(the standardised 3x32x32 input, channel-major, |value|<=100). Up to 8 inputs per call. Output per input: "
             "the logits of the named model (5 for source_a / source_b, 10 for candidate).")
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": list(MODELS),
            "parameter_counts": {"each_source": n, "merged_output": ML.n_params(K)},
            "success_criteria": {**g, "borderline_counts_as_fail": True,
                                 "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True}}


def _rows(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"kind", "id"} or it.get("kind") != "practice":
                raise ValueError('descriptor must be {"kind":"practice","id":k}')
            k = it["id"]
            if type(k) is not int or not 0 <= k < len(inst.practice):
                raise ValueError(f"practice id must be an integer in 0..{len(inst.practice) - 1}")
            rows.append(inst.practice[k])
        elif isinstance(it, list):
            if len(it) != DIN or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
                raise ValueError(f"explicit input must be a list of {DIN} numbers")
            a = np.asarray(it, dtype=np.float64)
            if not np.all(np.isfinite(a)) or np.abs(a).max() > 100:
                raise ValueError("explicit input values must be finite with |value|<=100")
            rows.append(a.reshape(3, 32, 32))
        else:
            raise ValueError("each input is a practice descriptor or a list of numbers")
    return np.stack(rows)


def count_inputs(inst, inputs):
    return len(_rows(inst, inputs))


def forward(inst, model, inputs, params=None):
    X = _rows(inst, inputs)
    if model == "source_a":
        L = ML.logits_np(inst.PA, X)
    elif model == "source_b":
        L = ML.logits_np(inst.PB, X)
    elif model == "candidate":
        M = check_params(params)
        with np.errstate(all="ignore"):
            L = ML.logits_np(M, X)
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(v) if np.isfinite(v) else None for v in row] for row in L]}


# ----------------------------------------------------------------------------------------------- baselines
def compute_baselines(PA, PB, seed, long_fit=True):
    """Data-free merges (all must FAIL). Keys '<family>' or '<family>|<inputs>'."""
    out = {"copy_A": ML.copy_one(PA, PB, "A"), "copy_B": ML.copy_one(PA, PB, "B"), "average": ML.average(PA, PB)}
    PBa = ML.weight_matching(PA, PB)
    out["weight_matching_average"] = ML.average(PA, PBa)
    for lam in (0.5, 1.0):
        out[f"task_arithmetic_lam{lam:g}"] = ML.task_arithmetic(PA, PBa, lam)
    out["ties_d0.2"] = ML.ties(PA, PBa, 0.2)
    out["ties_d0.5"] = ML.ties(PA, PBa, 0.5)
    rng = np.random.default_rng(ML.derive_seed(CELL, "baseline", seed))
    Xs = {k: ML.synthetic_inputs(k, 2048, rng) for k in ("pink", "leaves", "uniform")}
    cals = ML.calibrations(PA, PB, Xs["pink"])
    for cname, cal in cals.items():
        out[f"stack_prune_{cname}"] = ML.stack_prune(PA, PB, cal)
        for k in ("pink", "leaves"):
            out[f"stack_prune_ls_{cname}|{k}"] = ML.stack_prune(PA, PB, cal, X=Xs[k])
    init = ML.stack_prune(PA, PB, cals["zscore"], X=Xs["pink"])
    sd = ML.derive_seed(CELL, "fit", seed)
    for k in ("pink", "leaves"):          # short fits (brief: <= 40 full-batch Adam steps on <= 2048 samples)
        for lr in (3e-3, 1e-2):
            out[f"short_fit_adam40_lr{lr:g}|{k}"] = ML.distill(PA, PB, init, Xs[k], 40, lr, bs=None,
                                                               cal=cals["zscore"], seed=sd)
    if long_fit:
        Xm = np.concatenate([Xs["pink"], Xs["leaves"]])
        out["long_fit_kl_zscore|pink+leaves"] = ML.distill(PA, PB, init, Xm, 4000, 1e-3, cal=cals["zscore"], seed=sd)
        XdA, kA = ML.dreams(PA, 1000, ML.derive_seed(CELL, "dreamA", seed))
        XdB, kB = ML.dreams(PB, 1000, ML.derive_seed(CELL, "dreamB", seed))
        Xd, yd = np.concatenate([XdA, XdB]), np.concatenate([kA, kB + KA])
        out["long_fit_dream_labels"] = ML.distill(PA, PB, init, Xd, 4000, 1e-3, labels=yd, seed=sd)
        out["long_fit_dream_labels+pink+leaves"] = ML.distill(
            PA, PB, init, np.concatenate([Xd, Xm]), 4000, 1e-3, labels=np.concatenate([yd, -np.ones(len(Xm), int)]),
            seed=sd)
    return out


def baselines(inst):
    if "baselines" in inst.raw["files"]:
        z = np.load(inst.dir / inst.raw["files"]["baselines"])
        names = sorted({k.split("::")[0] for k in z.files})
        return {n: {p: np.asarray(z[f"{n}::{p}"], np.float64) for p in SHAPES} for n in names}
    return compute_baselines(inst.PA, inst.PB, inst.meta["seed"])


# ----------------------------------------------------------------------------------------------- instances / bank
def make_instance(iid, seed, workdir, role, with_reference=True, with_baselines=True, with_joint=False):
    t0, c0 = time.time(), time.process_time()
    A, B = ML.breed_split(seed)
    PA = ML.train_source(ML.derive_seed(seed, "A"), A)
    PB = ML.train_source(ML.derive_seed(seed, "B"), B)
    src = {**{f"A_{k}": v for k, v in PA.items()}, **{f"B_{k}": v for k, v in PB.items()},
           "A_breeds": np.array(A, np.float64), "B_breeds": np.array(B, np.float64)}
    files = {"source": _save(workdir, f"{iid}/source.npz", src), "data": data_file(workdir)}
    meta = {"seed": int(seed), "role": role, "A_breeds": A, "B_breeds": B, "source_train": ML.SOURCE_TRAIN,
            "source_seconds": round(time.time() - t0, 1)}
    inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
    X, y = inst.grade
    meta["source_A_ingroup_acc"] = round(float((ML.logits_np(PA, X[y < KA]).argmax(1) == y[y < KA]).mean()), 5)
    meta["source_B_ingroup_acc"] = round(float((ML.logits_np(PB, X[y >= KA]).argmax(1) + KA == y[y >= KA]).mean()), 5)
    LA, LB = ML.logits_np(PA, X), ML.logits_np(PB, X)
    priv = 0.0
    for sc in np.linspace(0.3, 3, 28):            # privileged diagnostic: best head scale/offset chosen ON THE TEST SET
        for o in np.linspace(-15, 15, 121):
            priv = max(priv, float((np.concatenate([LA, sc * LB + o], 1).argmax(1) == y).mean()))
    meta["privileged_calibrated_full_ensemble"] = round(priv, 5)
    if with_reference:
        t1 = time.time()
        rng = np.random.default_rng(ML.derive_seed(CELL, "oracle_init", seed))
        Xp = ML.synthetic_inputs("pink", 2048, rng)
        init = ML.stack_prune(PA, PB, ML.calibrations(PA, PB, Xp)["zscore"], X=Xp)
        O = ML.train_merged(ML.derive_seed(seed, "oracle"), A, B, init=init, teachers=(PA, PB))
        O = {k: np.round(v, WITNESS_DECIMALS) for k, v in O.items()}
        files["reference"] = _save(workdir, f"{iid}/reference.npz", O)
        r = _raw_metrics(inst, O)
        meta["oracle"] = dict(ML.ORACLE, seconds=round(time.time() - t1, 1))
        meta["reference"] = {k: r[k] for k in ("accuracy", "accuracy_wilson95", "acc_group_A", "acc_group_B",
                                                "group_routing_accuracy")}
    if with_joint:
        t1 = time.time()
        r = _raw_metrics(inst, ML.train_merged(ML.derive_seed(seed, "joint"), A, B))
        meta["joint"] = {k: r[k] for k in ("accuracy", "acc_group_A", "acc_group_B")}
        meta["joint"]["seconds"] = round(time.time() - t1, 1)
    if with_baselines:
        t1 = time.time()
        bl = compute_baselines(PA, PB, seed)
        files["baselines"] = _save(workdir, f"{iid}/baselines.npz",
                                   {f"{n}::{p}": v for n, d in bl.items() for p, v in d.items()})
        meta["baseline_seconds"] = round(time.time() - t1, 1)
        res = {n: _raw_metrics(inst, d) for n, d in bl.items()}
        best = max(res.items(), key=lambda kv: kv[1]["accuracy"])
        meta["best_baseline"] = {"name": best[0], "accuracy": best[1]["accuracy"],
                                 "acc_group_A": best[1]["acc_group_A"], "acc_group_B": best[1]["acc_group_B"]}
        meta["baseline_accuracy"] = {n: r["accuracy"] for n, r in res.items()}
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    return {"id": iid, "files": files, "meta": meta}


def _seeds(seed, n, salt):
    rng = np.random.default_rng(ML.derive_seed(CELL, salt, seed))
    out = []
    while len(out) < n:
        s = int(rng.integers(10_000, 2**31 - 1))
        if s not in out:
            out.append(s)
    return out


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    seeds = _seeds(seed, 11, "bank")
    pA, pB = ML.breed_split(seeds[0])
    ws = next(s for s in _seeds(seed, 400, "wrong") if s not in seeds
              and len(set(sum(ML.breed_split(s), [])) & set(pA + pB)) <= 2)
    prim = make_instance(f"{CELL}_primary_s{seeds[0]}", seeds[0], workdir, "primary", with_joint=True)
    fresh = [make_instance(f"{CELL}_fresh{i}_s{s}", s, workdir, f"fresh{i}")
             for i, s in enumerate(seeds[1:11])]
    wrong = make_instance(f"{CELL}_wrong_s{ws}", ws, workdir, "wrong", with_baselines=False)
    return {"primary": prim, "fresh": fresh, "wrong": wrong,
            "calibration": {"cell": CELL, "margin": MARGIN, "group_floor": GROUP_FLOOR,
                            "source_train": ML.SOURCE_TRAIN, "oracle": ML.ORACLE, "joint": ML.JOINT,
                            "bank_build_seconds": round(time.time() - t0, 1)}}


def calibrate(seeds, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in seeds:
        t0 = time.time()
        raw = make_instance(f"{CELL}_calib_s{s}", int(s), workdir, "calib", with_joint=True)
        inst = load_instance(raw, workdir)
        ref = evaluate(inst, reference_params(inst))
        bl = {k: evaluate(inst, p) for k, p in baselines(inst).items()}
        best = max(bl.items(), key=lambda kv: kv[1]["accuracy"])
        row = {"seed": int(s), "A": inst.A, "B": inst.B, "gates": gates(inst),
               "source_ingroup": [raw["meta"]["source_A_ingroup_acc"], raw["meta"]["source_B_ingroup_acc"]],
               "privileged_calibrated_full_ensemble": raw["meta"]["privileged_calibrated_full_ensemble"],
               "reference": {x: ref[x] for x in ("success", "borderline", "accuracy", "accuracy_wilson95",
                                                 "acc_group_A", "acc_group_B", "group_routing_accuracy")},
               "joint": raw["meta"]["joint"], "best_baseline": best[0], "best_baseline_accuracy": best[1]["accuracy"],
               "any_baseline_success": any(v["success"] for v in bl.values()),
               "baselines": {k: {x: v[x] for x in ("accuracy", "acc_group_A", "acc_group_B")} for k, v in bl.items()},
               "seconds": round(time.time() - t0, 1)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    return {"cell": CELL, "margin": MARGIN, "group_floor": GROUP_FLOOR, "rows": rows,
            "reference_pass": sum(r["reference"]["success"] for r in rows),
            "baselines_all_fail": all(not r["any_baseline_success"] for r in rows),
            "min_gap_gate_minus_best_baseline_pp": round(100 * min(r["gates"]["accuracy_min"] - r["best_baseline_accuracy"]
                                                                   for r in rows), 2)}
