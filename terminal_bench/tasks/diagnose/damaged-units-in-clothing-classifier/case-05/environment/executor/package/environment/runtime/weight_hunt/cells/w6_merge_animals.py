"""Cell w6_merge_animals (web6c, MERGE, vision, real natural photos): merge two breed-classifier CNNs trained on
disjoint breed subsets into ONE network of the same architecture.

Source A is a 6-way CNN trained on hidden photos of 6 cat breeds, source B a 6-way CNN of the SAME architecture trained
independently on hidden photos of 6 dog breeds (different random breed subsets per instance). The agent's recipe outputs
ONE network of that architecture with a 12-way head (A's breeds then B's breeds) that must classify all 12 breeds on
private test photos (never reachable through forward). Gates: 12-way accuracy within a stated margin of the
instance's privileged oracle, plus per-subset floors (12-way accuracy on A's photos and on B's photos).

Oracle (privileged, web6 rule, literal witness per instance): the data-free stack-and-prune merge fine-tuned on the
hidden training photos of all 12 breeds with labels (cross-entropy + within-group KL distillation from the two
sources). A network of the same architecture trained jointly from scratch is reported for comparison.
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
        "Task (merge, real photos). All networks here classify natural colour photographs of pet animals of two "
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
        f"+-4 pixel shifts) on a hidden random {int(ML.SOURCE_TRAIN['frac'] * 100)}% of about 140 training photos per "
        "breed. No photos are provided. Produce a recipe that emits ONE merged network of the SAME architecture "
        f"(arrays c1_W, c1_b, ..., att_v, fc_W, fc_b with the shapes above, and head_W ({K},64), head_b ({K})); "
        f"{n_out:,} numbers. Merged logit j < {KA} is source A's breed j; merged logit {KA}+j is source B's breed j; "
        "prediction = argmax. Evaluation is float64. GATES (on the hidden test photos of these "
        f"{K} breeds, about 50 per breed, never reachable through forward): PASS iff (1) {K}-way accuracy >= "
        f"{g * 100:.2f}% (= the experimenters' privileged oracle for THIS instance, {inst.meta['oracle_accuracy'] * 100:.2f}%, "
        f"minus {MARGIN * 100:.0f} points; the oracle is a merged network of this architecture fine-tuned on the hidden "
        "training photos of all 12 breeds with labels; a network of this architecture trained jointly from scratch "
        f"on those photos reaches a similar level), and (2) for EACH source's breed set, the {K}-way accuracy of the "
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
