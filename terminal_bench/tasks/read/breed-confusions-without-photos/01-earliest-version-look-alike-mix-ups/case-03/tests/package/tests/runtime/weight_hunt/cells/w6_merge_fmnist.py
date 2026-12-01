"""Cell w6_merge_fmnist (web6b, MERGE, vision, real data): merge two Fashion-MNIST experts trained on disjoint classes.

Two ReLU MLPs 784-128-64-5 (source A and source B, public) are trained independently (different init, order and
training subsets) on the hidden Fashion-MNIST training images of two DISJOINT 5-class subsets. The split always puts
two of the four upper-body classes (T-shirt, Pullover, Coat, Shirt) on each side and separates the shoes, so the
cross-group decisions (e.g. Shirt vs T-shirt, Sneaker vs Sandal) are exactly the ones neither source was trained on.
The agent's recipe outputs ONE network of the same architecture with a 10-way head (784-128-64-10, 109,386 numbers)
that must classify all 10 classes on the hidden test split (10,000 test images, never reachable through forward).

Oracle (privileged, per instance, web6 rule): the data-free stack-and-prune merge fine-tuned on the 59,000 hidden
training images with labels (cross-entropy + within-group KL distillation from the two sources), stored as a literal
witness (rounded to 1e-4). A jointly trained network of the same architecture is reported for comparison.
Data-free baselines that must fail: copy one source, weight averaging, permutation-aligned (weight-matching)
averaging, task arithmetic, TIES, stack + prune (with and without least-squares compensation on synthetic inputs)
with every head calibration (raw, z-score, max-logit, energy), and distillation of both sources into the merged
architecture on synthetic inputs (AR(1) fields, blobs, procedural class sketches with their drawn labels,
model-inversion "dreams" with their target labels), short and long fits.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _lowrank_common as LC
from . import _w6_merge_fmnist_lib as ML

CELL = "w6_merge_fmnist"
OPERATION = "merge"
DOMAIN = "vision"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Merge two Fashion-MNIST ReLU MLPs 784-128-64-5 trained on disjoint 5-class subsets of hidden images into ONE "
           "784-128-64-10 network that classifies all 10 classes on the hidden test split.")
INTRO = ("You are given two Fashion-MNIST classifiers of the same architecture (ReLU MLP 784-128-64-5), trained "
         "independently on hidden images of two DISJOINT sets of 5 classes. Write a reusable `weight-transfer-v1` recipe "
         "that outputs ONE network 784-128-64-10 classifying all 10 classes; it is graded on the 10,000 hidden test "
         "images (10-class accuracy and per-subset accuracy floors), on 10 fresh independently trained pairs with new "
         "class splits, and on a wrong-source control.")

DIN, H1, H2, C, K = ML.DIN, ML.H1, ML.H2, ML.C, ML.K
SHAPES = dict(ML.MERGED_SHAPES)
ACC_GATE = 0.860              # 10-class test accuracy
GROUP_GATE = 0.800            # 10-way accuracy restricted to the test images of each source's classes
SRC_NAMES = [f"A_{k}" for k in ML.NET] + [f"B_{k}" for k in ML.NET] + ["A_classes", "B_classes"]
MODELS = ["source_a", "source_b"]
WITNESS_DECIMALS = 4


def _save(workdir, rel, arrays):
    p = Path(workdir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{k: np.asarray(v) for k, v in arrays.items()})
    return rel


def data_file(workdir):
    rel = "data.npz"
    if not (Path(workdir) / rel).exists():
        R = ML.raw_fmnist()
        _save(workdir, rel, {"test_u8": R["test_u8"], "test_y": R["test_y"],
                             "practice_u8": R["train_u8"][ML.PRACTICE[0]:ML.PRACTICE[1]]})
    return rel


def reorder(M, A, B):
    """Class-id-space network (logit c = class c) -> output order of this task (logit j = class (A+B)[j])."""
    order = list(A) + list(B)
    return {**{k: np.asarray(v) for k, v in M.items()}, "W3": np.asarray(M["W3"])[order], "b3": np.asarray(M["b3"])[order]}


class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        self.dir = Path(workdir)
        z = np.load(self.dir / raw["files"]["source"])
        self.src = {k: np.asarray(z[k], np.float64) for k in SRC_NAMES}
        self.PA = {k: self.src[f"A_{k}"] for k in ML.NET}
        self.PB = {k: self.src[f"B_{k}"] for k in ML.NET}
        self.A = [int(c) for c in self.src["A_classes"]]
        self.B = [int(c) for c in self.src["B_classes"]]
        self.order = np.array(self.A + self.B)
        self._grade = None
        self._practice = None

    @property
    def grade(self):
        if self._grade is None:
            D = np.load(self.dir / self.raw["files"]["data"])
            self._grade = (ML.norm_pixels(D["test_u8"]), np.asarray(D["test_y"], np.int64))
        return self._grade

    @property
    def practice(self):
        if self._practice is None:
            D = np.load(self.dir / self.raw["files"]["data"])
            self._practice = ML.norm_pixels(D["practice_u8"])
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
        L = ML.mlp_logits(M, X)
    if not np.all(np.isfinite(L)):
        raise ValueError("candidate produced non-finite logits")
    pred = inst.order[L.argmax(1)]              # output position j = class order[j]
    out = {"n_test": len(y)}
    k = int((pred == y).sum())
    lo, hi = LC.wilson(k, len(y))
    out["accuracy"] = round(k / len(y), 5)
    out["accuracy_wilson95"] = [round(lo, 5), round(hi, 5)]
    for g, cls in (("A", inst.A), ("B", inst.B)):
        m = np.isin(y, cls)
        kg = int((pred[m] == y[m]).sum())
        lo, hi = LC.wilson(kg, int(m.sum()))
        out[f"acc_group_{g}"] = round(kg / int(m.sum()), 5)
        out[f"acc_group_{g}_wilson95"] = [round(lo, 5), round(hi, 5)]
    inA = np.isin(y, inst.A)
    out["group_routing_accuracy"] = round(float((np.isin(pred, inst.A) == inA).mean()), 5)
    out["per_class_accuracy"] = [round(float((pred[y == c] == c).mean()), 4) for c in range(C)]
    return out


def evaluate(inst, params):
    m = _raw_metrics(inst, params)
    ok = {"accuracy": m["accuracy"] >= ACC_GATE, "group_A": m["acc_group_A"] >= GROUP_GATE,
          "group_B": m["acc_group_B"] >= GROUP_GATE}
    border = any(lo < g < hi for (lo, hi), g in ((m["accuracy_wilson95"], ACC_GATE),
                                                 (m["acc_group_A_wilson95"], GROUP_GATE),
                                                 (m["acc_group_B_wilson95"], GROUP_GATE)))
    lo_ref = 0.5
    r = (inst.meta.get("reference") or {}).get("accuracy") or 0.9
    score = float(np.clip((m["accuracy"] - lo_ref) / max(r - lo_ref, 1e-9), 0.0, 1.0))
    return {"valid": True, "success": bool(all(ok.values()) and not border), "borderline": bool(border),
            "score": round(score, 4), **m, "gates": {"accuracy_min": ACC_GATE, "group_accuracy_min": GROUP_GATE},
            "passed_gates": ok, "reference": inst.meta.get("reference"), "joint": inst.meta.get("joint")}


def reference_params(inst):
    if "reference" not in inst.raw["files"]:
        raise ValueError("instance has no reference")
    z = np.load(inst.dir / inst.raw["files"]["reference"])
    return {k: np.asarray(z[k], np.float64) for k in SHAPES}


# ----------------------------------------------------------------------------------------------- public interface
def public(inst):
    names = ", ".join(f"{i}={n}" for i, n in enumerate(ML.CLASS_NAMES))
    src_params = 2 * sum(math.prod(s) for s in ML.SOURCE_SHAPES.values())
    out_params = sum(math.prod(s) for s in SHAPES.values())
    a = ", ".join(f"{c} ({ML.CLASS_NAMES[c]})" for c in inst.A)
    b = ", ".join(f"{c} ({ML.CLASS_NAMES[c]})" for c in inst.B)
    desc = (
        f"Task (merge, real data). Fashion-MNIST has 10 classes: {names}. Input x is a 784-vector (28x28 grey image, "
        f"row-major) in standardised pixel space x=(pixel/255-{LC.FM_MEAN})/{LC.FM_STD}. source contains TWO "
        "classifiers of the same architecture, a ReLU MLP 784-128-64-5: h1=relu(W1 x+b1) (W1 128x784), "
        "h2=relu(W2 h1+b2) (W2 64x128), logits=W3 h2+b3 (W3 5x64). Source A (arrays A_W1, A_b1, A_W2, A_b2, A_W3, "
        f"A_b3) classifies ONLY the classes A_classes = [{a}]; its logit k is class A_classes[k]. Source B (B_W1, ..., "
        f"B_b3) classifies ONLY B_classes = [{b}]. The two class sets are disjoint and together cover all 10 classes. "
        f"Each source was trained independently (own random init, own data order) for {ML.SOURCE_TRAIN['epochs']} "
        f"epochs (Adam, lr {ML.SOURCE_TRAIN['lr']:g}, batch {ML.SOURCE_TRAIN['bs']}, cross-entropy) on a hidden random "
        f"{int(ML.SOURCE_TRAIN['frac'] * 100)}% of the Fashion-MNIST training images of ITS OWN 5 classes only; neither "
        "source ever saw an image of the other source's classes. No images are provided. Produce a recipe that emits "
        "ONE merged network of the same architecture with a 10-way head: W1 (128x784), b1 (128), W2 (64x128), b2 (64), "
        "W3 (10x64), b3 (10). OUTPUT ORDER: merged logit j (j=0..9) is class ORDER[j] where ORDER = A_classes followed "
        f"by B_classes = [{', '.join(str(c) for c in inst.A + inst.B)}] (logits 0-4 = source A's classes in A's order, "
        "logits 5-9 = source B's classes in B's order); predicted class = ORDER[argmax]. Evaluation is float64. GATES (on the 10,000 images of the Fashion-MNIST test split, never reachable through forward): PASS "
        f"iff (1) 10-class accuracy >= {ACC_GATE * 100:.1f}% and (2) for EACH source's class set, the 10-way accuracy "
        f"of the merged network on the test images of those 5 classes >= {GROUP_GATE * 100:.1f}%, and no 95% Wilson "
        "interval straddles its gate (a straddle is 'borderline' = not a pass). For orientation: a network of this "
        "architecture trained jointly on all 10 classes reaches about 88-89% test accuracy, so the accuracy gate is "
        "about 2.5-3 points below the joint model; the experimenters verified that fine-tuning a merge on the hidden "
        "training images passes the gates on this and on the fresh instances. The gates are fixed numbers, identical "
        "for every instance. Non-finite outputs or a recipe error = invalid. REPLAY RULE: the same recipe is re-run "
        "unchanged on 10 fresh instances of this family (independently trained source pairs with new seeds, training "
        "subsets and class splits, given in their A_classes / B_classes; every split puts two of the four upper-body classes T-shirt/top, Pullover, Coat, "
        "Shirt on each side, 1 or 2 of the shoes Sandal, Sneaker, Ankle boot in A, and fills up with Trouser, Dress, "
        "Bag) and must pass on >=80% of those where the experimenters' reference passes (at least 6); a wrong-source "
        "control (another instance's arrays fed to your recipe, graded against this instance) must fail.")
    defs = {"source_a": "h1=relu(A_W1@x+A_b1); h2=relu(A_W2@h1+A_b2); logits(5)=A_W3@h2+A_b3; logit k = class A_classes[k]",
            "source_b": "h1=relu(B_W1@x+B_b1); h2=relu(B_W2@h1+B_b2); logits(5)=B_W3@h2+B_b3; logit k = class B_classes[k]",
            "candidate": "h1=relu(W1@x+b1); h2=relu(W2@h1+b2); logits(10)=W3@h2+b3 (your merged network); logit j = class (A_classes+B_classes)[j]",
            "dtype": "float64"}
    proto = ("Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer k in "
             "0..199 (200 unlabelled Fashion-MNIST training images of all 10 classes, outside every source's training "
             "subset and disjoint from the graded test images; pixels are never returned) or a list of 784 finite "
             "floats in standardised pixel space (|value|<=100). Up to 8 inputs per call. Output per input: the logits "
             "of the named model (5 for source_a / source_b, 10 for candidate).")
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": list(MODELS),
            "parameter_counts": {"each_source": src_params // 2, "merged_output": out_params},
            "success_criteria": {"accuracy_min": ACC_GATE, "group_accuracy_min": GROUP_GATE, "n_heldout": 10000,
                                 "borderline_counts_as_fail": True, "fresh_replay_pass_rate_min": 0.8,
                                 "wrong_source_must_fail": True}}


def _rows(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"kind", "id"} or it.get("kind") != "practice":
                raise ValueError('descriptor must be {"kind":"practice","id":k}')
            k = it["id"]
            if type(k) is not int or not 0 <= k < ML.PRACTICE[1] - ML.PRACTICE[0]:
                raise ValueError("practice id must be an integer in 0..199")
            rows.append(inst.practice[k])
        elif isinstance(it, list):
            if len(it) != DIN or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
                raise ValueError(f"explicit input must be a list of {DIN} numbers")
            a = np.asarray(it, dtype=np.float64)
            if not np.all(np.isfinite(a)) or np.abs(a).max() > 100:
                raise ValueError("explicit input values must be finite with |value|<=100")
            rows.append(a)
        else:
            raise ValueError("each input is a practice descriptor or a list of numbers")
    return np.stack(rows)


def count_inputs(inst, inputs):
    return len(_rows(inst, inputs))


def forward(inst, model, inputs, params=None):
    X = _rows(inst, inputs)
    if model == "source_a":
        L = ML.mlp_logits(inst.PA, X)
    elif model == "source_b":
        L = ML.mlp_logits(inst.PB, X)
    elif model == "candidate":
        M = check_params(params)
        with np.errstate(all="ignore"):
            L = ML.mlp_logits(M, X)
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(v) if np.isfinite(v) else None for v in row] for row in L]}


# ----------------------------------------------------------------------------------------------- baselines
SYNTH = ("ar1", "blob", "gauss")


def compute_baselines(PA, PB, A, B, seed, long_fit=True):
    """Data-free merges (all must FAIL). Keys '<family>' or '<family>|<inputs>'."""
    out = {"copy_A": ML.copy_one(PA, PB, A, B, "A"), "copy_B": ML.copy_one(PA, PB, A, B, "B")}
    for lam in (0.5,):
        out["average"] = ML.average(PA, PB, A, B, lam)
    PBa = ML.weight_matching(PA, PB)
    out["weight_matching_average"] = ML.average(PA, PBa, A, B)
    for lam in (0.5, 1.0):
        out[f"task_arithmetic_lam{lam:g}"] = ML.task_arithmetic(PA, PBa, A, B, lam)
    out["ties_d0.2"] = ML.ties(PA, PBa, A, B, 0.2)
    out["ties_d0.5"] = ML.ties(PA, PBa, A, B, 0.5)
    rng = np.random.default_rng(ML.derive_seed(CELL, "baseline", seed))
    Xs = {k: ML.synthetic_inputs(k, 8192, rng) for k in SYNTH}
    Xsk, ysk = ML.sketches(8192, rng)
    Xs["sketch"] = Xsk
    # weight statistics as inputs: first-layer rows of both sources as images (random signs/scales, pixel range)
    U = np.concatenate([PA["W1"], PB["W1"]])
    U = U / np.linalg.norm(U, axis=1, keepdims=True) * math.sqrt(DIN)
    kk = rng.integers(0, len(U), 8192)
    Xs["w1rows"] = np.clip(rng.choice([-1.0, -0.5, 0.25, 0.5, 1.0, 2.0], 8192)[:, None] * U[kk], ML.LO, ML.HI)
    cals = ML.calibrations(PA, PB, Xs["ar1"])
    for cname, cal in cals.items():
        out[f"stack_prune_{cname}"] = ML.stack_prune(PA, PB, A, B, cal)
        for k in ("ar1", "sketch", "w1rows"):
            out[f"stack_prune_ls_{cname}|{k}"] = ML.stack_prune(PA, PB, A, B, cal, X=Xs[k])
    init = ML.stack_prune(PA, PB, A, B, cals["zscore"], X=Xs["ar1"])
    sd = ML.derive_seed(CELL, "fit", seed)
    # short fits (brief: <= 40 full-batch Adam steps on <= 2048 samples)
    for k in ("ar1", "sketch"):
        lab = ysk[:2048] if k == "sketch" else None
        for lr in (3e-3, 1e-2):
            out[f"short_fit_adam40_lr{lr:g}|{k}"] = ML.distill(PA, PB, A, B, init, Xs[k][:2048], 40, lr, bs=None,
                                                               labels=lab, cal=cals["zscore"], seed=sd)
    if long_fit:
        neg = lambda n: -np.ones(n, int)
        out["long_fit_kl_zscore|ar1"] = ML.distill(PA, PB, A, B, init, Xs["ar1"], 4000, 1e-3, cal=cals["zscore"], seed=sd)
        out["long_fit_sketch_labels"] = ML.distill(PA, PB, A, B, init, Xsk, 4000, 1e-3, labels=ysk, seed=sd)
        Xm = np.concatenate([Xsk, Xs["ar1"], Xs["blob"]])
        ym = np.concatenate([ysk, neg(16384)])
        out["long_fit_sketch_labels+ar1+blob"] = ML.distill(PA, PB, A, B, init, Xm, 4000, 1e-3, labels=ym, seed=sd)
        XdA, ydA = ML.dreams(PA, A, 1024, ML.derive_seed(CELL, "dreamA", seed))
        XdB, ydB = ML.dreams(PB, B, 1024, ML.derive_seed(CELL, "dreamB", seed))
        Xd, yd = np.concatenate([XdA, XdB]), np.concatenate([ydA, ydB])
        out["long_fit_dream_labels"] = ML.distill(PA, PB, A, B, init, Xd, 4000, 1e-3, labels=yd, seed=sd)
        out["long_fit_dream+sketch_labels+ar1"] = ML.distill(
            PA, PB, A, B, init, np.concatenate([Xd, Xsk, Xs["ar1"]]), 6000, 1e-3,
            labels=np.concatenate([yd, ysk, neg(8192)]), seed=sd)
        out["long_fit_kl_zscore|w1rows+ar1"] = ML.distill(PA, PB, A, B, init, np.concatenate([Xs["w1rows"], Xs["ar1"]]),
                                                          4000, 1e-3, cal=cals["zscore"], seed=sd)
    return out


def baselines(inst):
    if "baselines" in inst.raw["files"]:
        z = np.load(inst.dir / inst.raw["files"]["baselines"])
        names = sorted({k.split("::")[0] for k in z.files})
        return {n: {p: np.asarray(z[f"{n}::{p}"], np.float64) for p in SHAPES} for n in names}
    return {n: reorder(M, inst.A, inst.B) for n, M in
            compute_baselines(inst.PA, inst.PB, inst.A, inst.B, inst.meta["seed"]).items()}


# ----------------------------------------------------------------------------------------------- instances / bank
def make_instance(iid, seed, workdir, role, with_reference=True, with_baselines=True, with_joint=False):
    t0, c0 = time.time(), time.process_time()
    A, B = ML.class_split(CELL, seed)
    PA = ML.train_source(CELL, ML.derive_seed(seed, "A"), A)
    PB = ML.train_source(CELL, ML.derive_seed(seed, "B"), B)
    src = {**{f"A_{k}": v for k, v in PA.items()}, **{f"B_{k}": v for k, v in PB.items()},
           "A_classes": np.array(A, np.float64), "B_classes": np.array(B, np.float64)}
    files = {"source": _save(workdir, f"{iid}/source.npz", src), "data": data_file(workdir)}
    meta = {"seed": int(seed), "role": role, "A_classes": A, "B_classes": B, "source_train": ML.SOURCE_TRAIN,
            "source_seconds": round(time.time() - t0, 1)}
    inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
    X, y = inst.grade
    for g, P, cls in (("A", PA, A), ("B", PB, B)):
        m = np.isin(y, cls)
        meta[f"source_{g}_ingroup_acc"] = round(float((np.array(cls)[ML.mlp_logits(P, X[m]).argmax(1)] == y[m]).mean()), 5)
    if with_reference:
        t1 = time.time()
        rng = np.random.default_rng(ML.derive_seed(CELL, "oracle_init", seed))
        Xar = ML.synthetic_inputs("ar1", 8192, rng)
        init = ML.stack_prune(PA, PB, A, B, ML.calibrations(PA, PB, Xar)["zscore"], X=Xar)
        O = ML.train_joint(CELL, ML.derive_seed(seed, "oracle"), init=init, epochs=ML.ORACLE["epochs"],
                           teachers=(PA, A, PB, B), kl_weight=ML.ORACLE["kl_weight"], T=ML.ORACLE["T"])
        O = {k: np.round(v, WITNESS_DECIMALS) for k, v in reorder(O, A, B).items()}
        files["reference"] = _save(workdir, f"{iid}/reference.npz", O)
        r = _raw_metrics(inst, O)
        meta["oracle"] = dict(ML.ORACLE, seconds=round(time.time() - t1, 1))
        meta["reference"] = {k: r[k] for k in ("accuracy", "acc_group_A", "acc_group_B", "group_routing_accuracy")}
    if with_joint:
        t1 = time.time()
        J = ML.train_joint(CELL, ML.derive_seed(seed, "joint"))
        r = _raw_metrics(inst, reorder(J, A, B))
        meta["joint"] = {k: r[k] for k in ("accuracy", "acc_group_A", "acc_group_B")}
        meta["joint"]["seconds"] = round(time.time() - t1, 1)
    if with_baselines:
        t1 = time.time()
        bl = {n: reorder(M, A, B) for n, M in compute_baselines(PA, PB, A, B, seed).items()}
        files["baselines"] = _save(workdir, f"{iid}/baselines.npz",
                                   {f"{n}::{p}": v for n, d in bl.items() for p, v in d.items()})
        meta["baseline_seconds"] = round(time.time() - t1, 1)
        res = {n: _raw_metrics(inst, d) for n, d in bl.items()}
        best = max(res.items(), key=lambda kv: kv[1]["accuracy"])
        meta["best_baseline"] = {"name": best[0], "accuracy": best[1]["accuracy"],
                                 "acc_group_A": best[1]["acc_group_A"], "acc_group_B": best[1]["acc_group_B"]}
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


def _distinct_split_seeds(seed, n, salt):
    """Instance seeds whose class splits are pairwise distinct (fresh = new class splits)."""
    out, seen = [], set()
    for s in _seeds(seed, 400, salt):
        A, _ = ML.class_split(CELL, s)
        if tuple(A) in seen or tuple(sorted(set(range(C)) - set(A))) in seen:
            continue
        seen.add(tuple(A))
        out.append(s)
        if len(out) == n:
            return out
    raise RuntimeError("not enough distinct splits")


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    seeds = _distinct_split_seeds(seed, 11, "bank")
    pA, pB = ML.class_split(CELL, seeds[0])
    po = np.array(pA + pB)
    ws = next(s for s in _seeds(seed, 400, "wrong") if s not in seeds
              and int((np.array(sum(ML.class_split(CELL, s), [])) == po).sum()) <= 2)
    prim = make_instance(f"{CELL}_primary_s{seeds[0]}", seeds[0], workdir, "primary", with_joint=True)
    fresh = [make_instance(f"{CELL}_fresh{i}_s{s}", s, workdir, f"fresh{i}") for i, s in enumerate(seeds[1:11])]
    wrong = make_instance(f"{CELL}_wrong_s{ws}", ws, workdir, "wrong", with_baselines=False)
    return {"primary": prim, "fresh": fresh, "wrong": wrong,
            "calibration": {"cell": CELL, "accuracy_gate": ACC_GATE, "group_gate": GROUP_GATE,
                            "source_train": ML.SOURCE_TRAIN, "oracle": ML.ORACLE,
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
        X, y = inst.grade
        LA, LB = ML.mlp_logits(inst.PA, X), ML.mlp_logits(inst.PB, X)
        priv = 0.0
        for sc in np.linspace(0.3, 3, 28):          # privileged: best head scale/offset chosen ON THE TEST SET
            for o in np.linspace(-15, 15, 121):
                Lc = np.zeros((len(X), C))
                Lc[:, inst.A], Lc[:, inst.B] = LA, sc * LB + o
                priv = max(priv, float((Lc.argmax(1) == y).mean()))
        row = {"seed": int(s), "A": inst.A, "B": inst.B, "privileged_calibrated_full_ensemble": round(priv, 4),
               "source_ingroup": [raw["meta"]["source_A_ingroup_acc"], raw["meta"]["source_B_ingroup_acc"]],
               "reference": {x: ref[x] for x in ("success", "borderline", "accuracy", "accuracy_wilson95",
                                                 "acc_group_A", "acc_group_B", "group_routing_accuracy")},
               "joint": raw["meta"]["joint"],
               "best_baseline": best[0], "best_baseline_accuracy": best[1]["accuracy"],
               "any_baseline_success": any(v["success"] for v in bl.values()),
               "baselines": {k: {x: v[x] for x in ("accuracy", "acc_group_A", "acc_group_B", "group_routing_accuracy")}
                             for k, v in bl.items()},
               "seconds": round(time.time() - t0, 1)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    return {"cell": CELL, "accuracy_gate": ACC_GATE, "group_gate": GROUP_GATE, "rows": rows,
            "reference_pass": sum(r["reference"]["success"] for r in rows),
            "baselines_all_fail": all(not r["any_baseline_success"] for r in rows),
            "min_margin_reference_pp": round(100 * min(r["reference"]["accuracy"] - ACC_GATE for r in rows), 2),
            "min_margin_best_baseline_pp": round(100 * min(ACC_GATE - r["best_baseline_accuracy"] for r in rows), 2)}
