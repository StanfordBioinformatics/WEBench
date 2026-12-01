"""Cell w6_merge_animals (web6c, MERGE, vision, real natural photos): merge two breed-classifier CNNs trained on
disjoint breed subsets into ONE network of the same architecture.

Source A is a 6-way CNN trained on hidden photos of 6 cat breeds, source B a 6-way CNN of the SAME architecture trained
independently on hidden photos of 6 dog breeds (different random breed subsets per instance). The agent's recipe outputs
ONE network of that architecture with a 12-way head (A's breeds then B's breeds) that must classify all 12 breeds on
private test photos (never reachable through forward). Gates: 12-way accuracy within a stated margin of the
instance's privileged oracle, plus per-subset floors (12-way accuracy on A's photos and on B's photos).

Oracle (privileged, web6 rule, literal witness per instance): the architecture pre-trained once on ALL hidden training
photos of both species (every breed; practice photos and the private test split excluded; shared by all instances),
its all-breed head restricted to the instance's 12 breeds, then fine-tuned on the hidden training photos of those 12
breeds (cross-entropy + within-group KL distillation from the two sources). A network of the same architecture trained
jointly from scratch on the 12 breeds' photos only is reported for comparison (primary and calibration instances).
Data-free baselines that must fail on every instance: copy one source, weight averaging, weight-matching
(permutation-aligned) averaging, task arithmetic, TIES, stack + prune with every head calibration (raw, z-score,
max-logit, energy; and the best calibration offset chosen with the private test labels as an upper bound), head
transplant (one trunk + the other head refitted by feature regression on synthetic inputs), and distillation of both
sources into the merged architecture on synthetic inputs (1/f colour noise, dead leaves, model-inversion "dreams"
with their target labels), short and long fits.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _lowrank_common as LC
from . import _w6_merge_animals_lib as ML

CELL = "w6_merge_animals"
OPERATION = "merge"
DOMAIN = "vision"
VARIANT = "nonstandard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
KA, KB = ML.KA, ML.KB
K = KA + KB
SHAPES = ML.shapes(K)
SRC_SHAPES = {**{f"A_{k}": v for k, v in ML.shapes(KA).items()}, **{f"B_{k}": v for k, v in ML.shapes(KB).items()}}
SUMMARY = (f"Merge two unusual 226k-parameter CNNs trained on hidden photos of {KA} cat breeds and of {KB} dog breeds "
           f"into ONE network of the same architecture with a {K}-way head, graded on private test photos.")
INTRO = (f"You are given two image classifiers of the same convolutional architecture (about 226k parameters each): "
         f"source A was trained on hidden photos of {KA} cat breeds, source B independently on hidden photos of {KB} dog "
         f"breeds. Write a reusable `weight-transfer-v1` recipe that outputs ONE network of the same architecture with "
         f"a {K}-way head classifying all {K} breeds; it is graded on hidden test photos ({K}-way accuracy relative to "
         "a stated per-instance level and per-subset floors), on 10 fresh independently trained pairs with new breed "
         "subsets, and on a wrong-source control.")
MARGIN = 0.06                 # accuracy gate = oracle accuracy - MARGIN (per instance, stated in public())
GROUP_FLOOR = 0.25            # 12-way accuracy on the test photos of EACH source's breeds (fixed)
MODELS = ["source_a", "source_b"]
WITNESS_DECIMALS = 4
N_PRACTICE = ML.PRACTICE_PER_BREED * K


def _save(workdir, rel, arrays):
    p = Path(workdir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{k: np.asarray(v) for k, v in arrays.items()})
    return rel


def data_file(workdir):
    """Private photos the oracle sidecar / grader need: the private test split and the practice pool."""
    rel = "data.npz"
    if not (Path(workdir) / rel).exists():
        R = ML.raw()
        te = np.flatnonzero(R["split"] == 1)
        pr = np.flatnonzero(R["practice"])
        _save(workdir, rel, {"test_u8": R["images"][te], "test_breed": R["breed"][te],
                             "practice_u8": R["images"][pr], "practice_breed": R["breed"][pr]})
    return rel


def baseline_cache(workdir):
    """Baseline weights are large; they live OUTSIDE the exported bank directory (root/baseline_cache)."""
    d = Path(workdir).resolve()
    root = d.parents[2] if d.parent.name == "bank" and d.parents[1].name == "private" else d
    return root / "baseline_cache"


class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        self.dir = Path(workdir)
        z = np.load(self.dir / raw["files"]["source"])
        self.src = {k: np.asarray(z[k], np.float64) for k in SRC_SHAPES}
        self.PA = {k: self.src[f"A_{k}"] for k in ML.NET}
        self.PB = {k: self.src[f"B_{k}"] for k in ML.NET}
        self.A, self.B = list(self.meta["A_breeds"]), list(self.meta["B_breeds"])
        self._grade = None
        self._practice = None

    @property
    def classes(self):
        return self.A + self.B

    @property
    def grade(self):
        if self._grade is None:
            D = np.load(self.dir / self.raw["files"]["data"])
            br = np.asarray(D["test_breed"], np.int64)
            m = np.isin(br, self.classes)
            y = np.array([self.classes.index(int(c)) for c in br[m]], np.int64)
            self._grade = (ML.to_input(D["test_u8"][m]), y)
        return self._grade

    @property
    def practice(self):
        if self._practice is None:
            D = np.load(self.dir / self.raw["files"]["data"])
            br = np.asarray(D["practice_breed"], np.int64)
            idx = np.flatnonzero(np.isin(br, self.classes))
            perm = np.random.default_rng(ML.derive_seed(CELL, "practice_order", self.meta["seed"])).permutation(len(idx))
            self._practice = ML.to_input(D["practice_u8"][idx[perm]])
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


def raw_metrics_from_logits(L, y):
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


def _raw_metrics(inst, params):
    M = check_params(params)
    X, y = inst.grade
    with np.errstate(all="ignore"):
        L = ML.logits_np(M, X)
    if not np.all(np.isfinite(L)):
        raise ValueError("candidate produced non-finite logits")
    return raw_metrics_from_logits(L, y)


def acc_gate(inst):
    return round(float(inst.meta["oracle_accuracy"]) - MARGIN, 4)


def judge(inst, m):
    g = acc_gate(inst)
    ok = {"accuracy": m["accuracy"] >= g, "group_A": m["acc_group_A"] >= GROUP_FLOOR,
          "group_B": m["acc_group_B"] >= GROUP_FLOOR}
    border = any(lo < gg < hi for (lo, hi), gg in ((m["accuracy_wilson95"], g),
                                                   (m["acc_group_A_wilson95"], GROUP_FLOOR),
                                                   (m["acc_group_B_wilson95"], GROUP_FLOOR)))
    return ok, border


def evaluate(inst, params):
    m = _raw_metrics(inst, params)
    ok, border = judge(inst, m)
    lo_ref = 1.0 / K
    r = float(inst.meta["oracle_accuracy"])
    score = float(np.clip((m["accuracy"] - lo_ref) / max(r - lo_ref, 1e-9), 0.0, 1.0))
    return {"valid": True, "success": bool(all(ok.values()) and not border), "borderline": bool(border),
            "score": round(score, 4), **m,
            "gates": {"accuracy_min": acc_gate(inst), "oracle_accuracy": inst.meta["oracle_accuracy"],
                      "margin": MARGIN, "group_accuracy_min": GROUP_FLOOR},
            "passed_gates": ok, "reference": inst.meta.get("reference"), "joint": inst.meta.get("joint")}


QLEVELS = 499          # literal witness: per-tensor 10-bit quantisation q in 0..998, w = (q - 499) * scale


def witness_quantize(P):
    """Per-tensor 10-bit quantisation of the oracle (the stored reference IS the dequantised witness, so the literal
    witness recipe reproduces it exactly). Needed so the literal recipe fits the 1 MB / AST limits."""
    out = {}
    for k in SHAPES:
        w = np.asarray(P[k], np.float64)
        sc = float(np.abs(w).max()) / QLEVELS or 1.0
        sc = float(np.float64(repr(sc)))
        q = np.clip(np.round(w / sc), -QLEVELS, QLEVELS)
        out[k] = q * sc
    return out


def witness_recipe(ref, chunk=16000):
    """Compact literal recipe for a quantised reference: pairs of 10-bit codes packed as one integer a*1000+b."""
    lets, params = [], {}
    for k, shp in SHAPES.items():
        w = np.asarray(ref[k], np.float64).reshape(-1)
        sc = float(np.abs(w).max()) / QLEVELS or 1.0
        sc = float(np.float64(repr(sc)))
        q = np.clip(np.round(w / sc), -QLEVELS, QLEVELS).astype(np.int64) + QLEVELS
        assert np.array_equal((q - QLEVELS) * sc, w), k
        n = len(q)
        if n % 2:
            q = np.concatenate([q, [QLEVELS]])
        v = q[0::2] * 1000 + q[1::2]
        names = []
        for i in range(0, len(v), chunk):
            nm = f"{k}_p{i // chunk}"
            lets.append([nm, "np.array([" + ",".join(str(int(x)) for x in v[i:i + chunk]) + "])"])
            names.append(nm)
        cat = names[0] if len(names) == 1 else "np.concatenate((" + ",".join(names) + "), axis=0)"
        lets.append([f"{k}_v", cat])
        lets.append([f"{k}_q", f"np.reshape(np.stack(({k}_v // 1000, {k}_v % 1000), axis=1), (-1,))[0:{n}]"])
        params[k] = f"np.reshape(({k}_q - {QLEVELS}) * {sc!r}, shapes['{k}'])"
    return {"format": "weight-transfer-v1", "let": lets, "params": params}


def reference_params(inst):
    if "reference" not in inst.raw["files"]:
        raise ValueError("instance has no reference")
    z = np.load(inst.dir / inst.raw["files"]["reference"])
    return {k: np.asarray(z[k], np.float64) for k in SHAPES}


# ----------------------------------------------------------------------------------------------- public interface
def _arch_text(prefix, k):
    p = prefix
    return (f"{p}c1_W (48,3,5,7), {p}c1_b (48): conv 3->48, kernel 5x7 (height x width), stride 4, zero padding (2,3), "
            f"ReLU -> 48x16x16; {p}c2_W (48,48,3,3), {p}c2_b (48): conv 48->48, 3x3, dilation 2, padding 2, ReLU, then "
            f"2x2 max-pool -> 48x8x8; {p}c3_W (128,48,1,7), {p}c3_b (128): conv 48->128, kernel 1x7, padding (0,3), ReLU "
            f"-> 128x8x8; {p}c4_W (128,1,7,1), {p}c4_b (128): depthwise conv (groups=128), kernel 7x1, padding (3,0), "
            f"ReLU -> h (128x8x8); {p}c5_W (128,128,3,3), {p}c5_b (128): residual block r = h + ReLU(conv3x3(h), "
            f"padding 1); {p}att_v (128): attention pooling, score s_q = att_v . r[:,q] at each of the 64 positions q, "
            f"a = softmax(s) over positions, pooled = sum_q a_q r[:,q] (128); {p}fc_W (64,128), {p}fc_b (64): "
            f"f = ReLU(fc_W pooled + fc_b); {p}head_W ({k},64), {p}head_b ({k}): logits = head_W f + head_b")


def public(inst):
    n_src = ML.n_params(KA)
    n_out = ML.n_params(K)
    g = acc_gate(inst)
    desc = (
        "Task (merge, real photos). All networks here classify natural colour photographs of animals of two "
        "species (cats and dogs) by BREED. Input x: a 3x64x64 tensor (channels R,G,B; rows; columns; NCHW layout), "
        "the centre-square crop of a photo resized to 64x64, standardised per channel x_c = (pixel/255 - mean_c)/std_c "
        "with mean = (0.485, 0.456, 0.406), std = (0.229, 0.224, 0.225). All convolutions are cross-correlations as in "
        "PyTorch Conv2d (weights out x in/groups x kh x kw, plus bias). Architecture (the same for both sources and for "
        f"your output; {n_src:,} parameters with a {KA}-way head): " + _arch_text("", "k") + ". "
        f"source contains TWO such classifiers: source A (arrays A_c1_W, ..., A_head_b; k = {KA}) was trained on "
        f"hidden photos of {KA} CAT breeds only, its logit j is cat breed j; source B (arrays B_c1_W, ..., B_head_b; "
        f"k = {KB}) was trained, independently (own random init and data order), on hidden photos of {KB} DOG breeds "
        "only, its logit j is dog breed j. Neither source ever saw a photo of the other species. Each source was trained "
        f"from scratch for {ML.SOURCE_TRAIN['epochs']} epochs (AdamW, one-cycle lr {ML.SOURCE_TRAIN['lr']:g}, weight "
        f"decay {ML.SOURCE_TRAIN['wd']:g}, batch {ML.SOURCE_TRAIN['bs']}, cross-entropy, random horizontal flips and "
        f"+-4 pixel shifts) on a hidden random {int(ML.SOURCE_TRAIN['frac'] * 100)}% of the hidden training photos of its "
        "own breeds (on the order of a hundred photos per breed). No photos are provided. Produce a recipe that emits ONE merged network of the SAME architecture "
        f"(arrays c1_W, c1_b, ..., att_v, fc_W, fc_b with the shapes above, and head_W ({K},64), head_b ({K})); "
        f"{n_out:,} numbers. Merged logit j < {KA} is source A's breed j; merged logit {KA}+j is source B's breed j; "
        "prediction = argmax. Evaluation is float64. GATES (on the hidden test photos of these "
        f"{K} breeds, a few hundred photos in total, never reachable through forward): PASS iff (1) {K}-way accuracy >= "
        f"{g * 100:.2f}% (= the experimenters' privileged oracle for THIS instance, {inst.meta['oracle_accuracy'] * 100:.2f}%, "
        f"minus {MARGIN * 100:.0f} points; the oracle is a network of this architecture trained with privileged access to "
        "the hidden labelled training photos: pre-trained on photos of many breeds of both species, then fine-tuned on "
        f"the training photos of these {K} breeds with labels and distillation from the two sources), and (2) for EACH source's breed set, the {K}-way accuracy of the "
        f"merged network on the test photos of those breeds >= {GROUP_FLOOR * 100:.0f}%; and no 95% Wilson interval "
        "straddles its gate (a straddle is 'borderline' = not a pass). For orientation: chance is "
        f"{100 / K:.1f}%. On every fresh instance the accuracy gate is that instance's own oracle accuracy minus "
        f"{MARGIN * 100:.0f} points and the per-subset floor is the same {GROUP_FLOOR * 100:.0f}%. Non-finite outputs or a "
        "recipe error = invalid. REPLAY RULE: the same recipe is re-run unchanged on 10 fresh instances of this family "
        f"(independently trained source pairs with new seeds, training subsets and new random sets of {KA} cat and {KB} "
        "dog breeds) and must pass on >=80% of those where the experimenters' oracle passes (at least 6); a wrong-source "
        "control (another instance's arrays fed to your recipe, graded against this instance) must fail.")
    defs = {"source_a": "the architecture above with A_* arrays; logits (6) over A's cat breeds",
            "source_b": "the architecture above with B_* arrays; logits (6) over B's dog breeds",
            "candidate": f"the architecture above with your arrays; logits ({K}): A's breeds then B's breeds",
            "dtype": "float64"}
    proto = (f"Each forward input is either a practice descriptor {{\"kind\":\"practice\",\"id\":k}} with integer k in "
             f"0..{N_PRACTICE - 1} ({N_PRACTICE} unlabelled photos of this instance's {K} breeds, in a random order, "
             "outside every training subset and disjoint from the graded test photos; pixels are never returned) or a "
             "nested list of shape 3x64x64 of finite floats in standardised input space (|value| <= 10). Up to 8 inputs "
             f"per call. Output per input: the logits of the named model (6 for source_a / source_b, {K} for candidate).")
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": list(MODELS),
            "parameter_counts": {"each_source": n_src, "merged_output": n_out},
            "success_criteria": {"accuracy_min": g, "oracle_accuracy": inst.meta["oracle_accuracy"], "margin": MARGIN,
                                 "group_accuracy_min": GROUP_FLOOR, "borderline_counts_as_fail": True,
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
            if type(k) is not int or not 0 <= k < N_PRACTICE:
                raise ValueError(f"practice id must be an integer in 0..{N_PRACTICE - 1}")
            rows.append(inst.practice[k])
        elif isinstance(it, list):
            try:
                a = np.asarray(it, dtype=np.float64)
            except (TypeError, ValueError):
                raise ValueError("explicit input must be a 3x64x64 nested list of numbers")
            if a.shape != (3, ML.S, ML.S):
                raise ValueError("explicit input must have shape 3x64x64")
            if not np.all(np.isfinite(a)) or np.abs(a).max() > 10:
                raise ValueError("explicit input values must be finite with |value|<=10")
            rows.append(a)
        else:
            raise ValueError("each input is a practice descriptor or a 3x64x64 nested list")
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
FITS = dict(short_n=2048, short_steps=40, long_steps=4000, long_bs=128, dream_n=1024, dream_steps=300, synth_n=2048)


def compute_baselines(PA, PB, seed, long_fit=True, log=None):
    """Data-free merges (all must FAIL). Returns {name: params}."""
    t0 = time.time()
    note = (lambda s: log(f"  [{time.time() - t0:7.1f}s] {s}")) if log else (lambda s: None)
    out = {"copy_A": ML.copy_one(PA, PB, "A"), "copy_B": ML.copy_one(PA, PB, "B"), "average": ML.average(PA, PB)}
    PBa = ML.weight_matching(PA, PB)
    out["weight_matching_average"] = ML.average(PA, PBa)
    for lam in (0.5, 1.0):
        out[f"task_arithmetic_lam{lam:g}"] = ML.task_arithmetic(PA, PBa, lam)
    for d in (0.2, 0.5):
        out[f"ties_d{d:g}"] = ML.ties(PA, PBa, d)
    rng = np.random.default_rng(ML.derive_seed(CELL, "baseline", seed))
    Xs = {k: ML.synthetic_inputs(k, FITS["synth_n"], rng) for k in ("pink", "leaves")}
    cals = ML.calibrations(ML.logits_np(PA, Xs["pink"]), ML.logits_np(PB, Xs["pink"]))
    for c, cal in cals.items():
        for s in (1.0, 0.5):
            out[f"stack_prune_{c}_att{s:g}"] = ML.stack_prune(PA, PB, cal, s)
    for k in ("pink", "leaves"):
        for w in ("A", "B"):
            out[f"head_transplant_{w}|{k}"] = ML.head_transplant(PA, PB, Xs[k], w)
    note("closed forms done")
    init = ML.stack_prune(PA, PB, cals["zscore"], 1.0)
    sd = ML.derive_seed(CELL, "fit", seed)
    n = FITS["short_n"]
    for k in ("pink", "leaves"):
        out[f"short_fit_adam40|{k}"] = ML.distill(PA, PB, init, Xs[k][:n], FITS["short_steps"], 3e-3, bs=None,
                                                  cal=cals["zscore"], seed=sd, aug=False)
    note("short fits done")
    if long_fit:
        Xpl = np.concatenate([Xs["pink"], Xs["leaves"]])
        out["long_fit_kl|pink+leaves"] = ML.distill(PA, PB, init, Xpl, FITS["long_steps"], 1e-3, bs=FITS["long_bs"],
                                                    cal=cals["zscore"], seed=sd)
        note("long fit pink+leaves done")
        XdA, tA = ML.dreams(PA, list(range(KA)), FITS["dream_n"], ML.derive_seed(CELL, "dreamA", seed), steps=FITS["dream_steps"])
        XdB, tB = ML.dreams(PB, list(range(KB)), FITS["dream_n"], ML.derive_seed(CELL, "dreamB", seed), steps=FITS["dream_steps"])
        note("dreams done")
        Xd = np.concatenate([XdA, XdB, Xs["pink"][:1024]])
        yd = np.concatenate([tA, KA + tB, -np.ones(1024, int)])
        out["long_fit_dream_labels+pink"] = ML.distill(PA, PB, init, Xd, FITS["long_steps"], 1e-3, bs=FITS["long_bs"],
                                                       labels=yd, seed=sd)
        Xall = np.concatenate([XdA, XdB, Xs["pink"], Xs["leaves"]])
        yall = np.concatenate([tA, KA + tB, -np.ones(2 * FITS["synth_n"], int)])
        out["long_fit_dream_labels+pink+leaves_cal"] = ML.distill(PA, PB, init, Xall, FITS["long_steps"], 1e-3,
                                                                  bs=FITS["long_bs"], labels=yall, cal=cals["zscore"],
                                                                  seed=sd + 1)
        note("long fit dreams done")
    return out


def calibration_upper_bound(PA, PB, X, y):
    """Privileged upper bound for any head calibration (e.g. one fitted on the practice logits): stack-and-prune and
    head-concatenated weight-matching average with the relative offset of B's logits chosen ON THE TEST LABELS."""
    out = {}
    cal = ML.calibrations(ML.logits_np(PA, X[:1]), ML.logits_np(PB, X[:1]))["raw"]
    for name, M0 in (("stack_prune", ML.stack_prune(PA, PB, cal, 1.0)),
                     ("weight_matching_average", ML.average(PA, ML.weight_matching(PA, PB)))):
        F = ML.features_np(M0, X)
        LA = F @ M0["head_W"][:KA].T + M0["head_b"][:KA]
        LB = F @ M0["head_W"][KA:].T + M0["head_b"][KA:]
        best = None
        for s in (0.5, 0.75, 1.0, 1.5, 2.0):
            for o in np.linspace(-15, 15, 121):
                acc = float((np.concatenate([LA, s * LB + o], 1).argmax(1) == y).mean())
                if best is None or acc > best[0]:
                    best = (acc, s, o)
        M = dict(M0)
        M["head_W"] = np.concatenate([M0["head_W"][:KA], best[1] * M0["head_W"][KA:]])
        M["head_b"] = np.concatenate([M0["head_b"][:KA], best[1] * M0["head_b"][KA:] + best[2]])
        out[f"{name}_test_tuned_calibration"] = M
    return out


def baselines(inst):
    p = baseline_cache(inst.dir) / f"{inst.id}.npz"
    if p.exists():
        z = np.load(p)
        names = sorted({k.split("::")[0] for k in z.files})
        return {n: {q: np.asarray(z[f"{n}::{q}"], np.float64) for q in SHAPES} for n in names}
    return compute_baselines(inst.PA, inst.PB, inst.meta["seed"], long_fit=False)


# ----------------------------------------------------------------------------------------------- instances / bank
def make_instance(iid, seed, workdir, role, with_reference=True, with_baselines=True, with_joint=False, log=None):
    log = log or (lambda m: print(m, flush=True))
    t0, c0 = time.time(), time.process_time()
    A, B = ML.breed_split(CELL, seed)
    PA = ML.train_source(CELL, ML.derive_seed(seed, "A"), A)
    PB = ML.train_source(CELL, ML.derive_seed(seed, "B"), B)
    src = {**{f"A_{k}": v for k, v in PA.items()}, **{f"B_{k}": v for k, v in PB.items()}}
    files = {"source": _save(workdir, f"{iid}/source.npz", src), "data": data_file(workdir)}
    meta = {"seed": int(seed), "role": role, "A_breeds": A, "B_breeds": B, "source_train": ML.SOURCE_TRAIN,
            "source_seconds": round(time.time() - t0, 1), "oracle_accuracy": 1.0}
    inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
    X, y = inst.grade
    LA, LB = ML.logits_np(PA, X), ML.logits_np(PB, X)
    mA, mB = y < KA, y >= KA
    meta["source_A_ingroup_acc"] = round(float((LA[mA].argmax(1) == y[mA]).mean()), 5)
    meta["source_B_ingroup_acc"] = round(float((LB[mB].argmax(1) == y[mB] - KA).mean()), 5)
    ens = max(float((np.concatenate([LA, LB + o], 1).argmax(1) == y).mean()) for o in np.linspace(-15, 15, 121))
    meta["full_width_ensemble_test_tuned_acc"] = round(ens, 5)
    log(f"{iid}: sources done {meta['source_seconds']}s inA={meta['source_A_ingroup_acc']} inB={meta['source_B_ingroup_acc']}")
    if with_reference:
        t1 = time.time()
        O = ML.train_merged(CELL, ML.derive_seed(seed, "oracle"), A, B, init=ML.oracle_init(A, B), teachers=(PA, PB))
        O = witness_quantize(O)
        files["reference"] = _save(workdir, f"{iid}/reference.npz", O)
        r = _raw_metrics(inst, O)
        meta["oracle"] = dict(ML.ORACLE, seconds=round(time.time() - t1, 1))
        meta["oracle_accuracy"] = r["accuracy"]
        meta["reference"] = {k: r[k] for k in ("accuracy", "accuracy_wilson95", "acc_group_A", "acc_group_B",
                                               "group_routing_accuracy")}
        log(f"{iid}: oracle {meta['reference']} {meta['oracle']['seconds']}s")
    if with_joint:
        t1 = time.time()
        J = ML.train_merged(CELL, ML.derive_seed(seed, "joint"), A, B)
        r = _raw_metrics(inst, J)
        meta["joint"] = {k: r[k] for k in ("accuracy", "acc_group_A", "acc_group_B")}
        meta["joint"]["seconds"] = round(time.time() - t1, 1)
        log(f"{iid}: joint {meta['joint']}")
    if with_baselines:
        t1 = time.time()
        bl = compute_baselines(PA, PB, seed, log=log)
        bl.update(calibration_upper_bound(PA, PB, X, y))
        cache = baseline_cache(workdir)
        cache.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache / f"{iid}.npz", **{f"{n}::{q}": v.astype(np.float32) for n, dd in bl.items()
                                                     for q, v in dd.items()})
        meta["baseline_seconds"] = round(time.time() - t1, 1)
        res = {n: _raw_metrics(inst, d) for n, d in bl.items()}
        meta["baseline_metrics"] = {n: {k: v[k] for k in ("accuracy", "acc_group_A", "acc_group_B", "group_routing_accuracy")}
                                    for n, v in res.items()}
        ok = {n: judge(inst, v) for n, v in res.items()}
        meta["baselines_passing"] = [n for n, (o, b) in ok.items() if all(o.values()) and not b]
        best = max(res.items(), key=lambda kv: kv[1]["accuracy"])
        meta["best_baseline"] = {"name": best[0], "accuracy": best[1]["accuracy"],
                                 "acc_group_A": best[1]["acc_group_A"], "acc_group_B": best[1]["acc_group_B"]}
        log(f"{iid}: baselines best={meta['best_baseline']} passing={meta['baselines_passing']} {meta['baseline_seconds']}s")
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
    """Instance seeds whose breed sets are pairwise distinct (fresh = new breed subsets)."""
    out, seen = [], set()
    for s in _seeds(seed, 400, salt):
        A, B = ML.breed_split(CELL, s)
        key = (tuple(sorted(A)), tuple(sorted(B)))
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
        if len(out) == n:
            return out
    raise RuntimeError("not enough distinct splits")


WORKERS = int(__import__("os").environ.get("W6MA_WORKERS", "2"))   # parallel instance builds (2 torch threads each)


def _bank_job(args):
    iid, s, workdir, role, kw = args
    import torch
    torch.set_num_threads(2)
    return make_instance(iid, s, Path(workdir), role, **kw)


def build_bank(seed, workdir):
    """Instances are independent; built by 2 worker processes (2 torch threads each)."""
    import concurrent.futures as cf
    import multiprocessing as mp
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    seeds = _distinct_split_seeds(seed, 12, "bank")
    data_file(workdir)
    jobs = [(f"{CELL}_primary_s{seeds[0]}", seeds[0], str(workdir), "primary", {"with_joint": True})]
    jobs += [(f"{CELL}_fresh{i}_s{s}", s, str(workdir), f"fresh{i}", {}) for i, s in enumerate(seeds[1:11])]
    jobs += [(f"{CELL}_wrong_s{seeds[11]}", seeds[11], str(workdir), "wrong", {"with_baselines": False})]
    with cf.ProcessPoolExecutor(WORKERS, mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(_bank_job, jobs))
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"cell": CELL, "margin": MARGIN, "group_floor": GROUP_FLOOR,
                            "source_train": ML.SOURCE_TRAIN, "oracle": ML.ORACLE, "fits": FITS,
                            "bank_build_seconds": round(time.time() - t0, 1)}}


def calibrate(seeds, workdir):
    import concurrent.futures as cf
    import multiprocessing as mp
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    data_file(workdir)
    jobs = [(f"{CELL}_calib_s{s}", int(s), str(workdir), "calib", {"with_joint": i < 3}) for i, s in enumerate(seeds)]
    rows = []
    with cf.ProcessPoolExecutor(WORKERS, mp_context=mp.get_context("spawn")) as ex:
        for raw in ex.map(_bank_job, jobs):
            inst = load_instance(raw, workdir)
            ref = evaluate(inst, reference_params(inst))
            m = raw["meta"]
            row = {"seed": m["seed"], "A": inst.A, "B": inst.B,
                   "source_ingroup": [m["source_A_ingroup_acc"], m["source_B_ingroup_acc"]],
                   "full_width_ensemble_test_tuned_acc": m["full_width_ensemble_test_tuned_acc"],
                   "reference": {x: ref[x] for x in ("success", "borderline", "accuracy", "accuracy_wilson95",
                                                     "acc_group_A", "acc_group_B", "group_routing_accuracy")},
                   "accuracy_gate": acc_gate(inst), "joint": m.get("joint"), "best_baseline": m["best_baseline"],
                   "baselines_passing": m["baselines_passing"], "baselines": m["baseline_metrics"],
                   "seconds": m["build_seconds"]}
            rows.append(row)
            print(json.dumps(row), flush=True)
    return {"cell": CELL, "margin": MARGIN, "group_floor": GROUP_FLOOR, "rows": rows,
            "reference_pass": sum(r["reference"]["success"] for r in rows),
            "baselines_all_fail": all(not r["baselines_passing"] for r in rows),
            "min_gap_gate_minus_best_baseline_pp": round(100 * min(r["accuracy_gate"] - r["best_baseline"]["accuracy"]
                                                                   for r in rows), 2)}
