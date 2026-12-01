"""Cell w11_construct_subtop (web11, CONSTRUCT, hidden natural photos): construct, from a written spec, a small CNN N
(about a fifth of the size of T, nothing shared with T) whose top-1 output is a given real-photo breed classifier T's
decision RESTRICTED to a stated subset S of 10 of its 20 classes: argmax N(x) = argmax_j T(x)[S[j]], on every photo of
T's domain (also on photos T itself assigns to a class outside S, where the answer is "which class of S does T rank
highest").

Given per instance: all weights of T ("RectDilAttnNet", BN folded) trained from scratch on 64x64 natural photos of a
hidden random 8 cat + 12 dog breeds, and S (10 class indices: 4 cat + 6 dog classes). Construct: the 69,434
arrays of a stated plain CNN with 10 outputs. Graded on the private test photos of the instance's 20 breeds (never
reachable through forward) by agreement; PASS iff agreement >= GATE and the Wilson 95% interval does not straddle it.

C1: the target argmax_j T(x)[S[j]] is an explicit function of the given arrays on the stated domain. No hidden id /
split / random choice enters. Privileged literal witness: soft distillation of softmax(T(x)[S]/2) into N on hidden
training photos; the constructive C1 check uses ONLY photos of breeds that are in none of T's classes and still passes.
See w11_construct_subtop_CALIBRATION.md.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import _w4_diagnose_common as cm
from . import _w6_edit_animals_net as A
from ._w11_construct_subtop_lib import TGT_SHAPES, NC, K, SRC_EPOCHS, TAU, tgt_logits_np, target_np

CELL = "w11_construct_subtop"
OPERATION = "construct"
DOMAIN = "vision"
VARIANT = "nonstandard"
GATE = float(os.environ.get("W11ST_GATE", 0.38))
N_SRC = A.n_params(NC)
N_TGT = int(sum(math.prod(s) for s in TGT_SHAPES.values()))
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = (f"Construct a small plain CNN ({N_TGT:,} parameters, {K} outputs) that reproduces a given {NC}-breed cat/dog photo "
           f"CNN's ({N_SRC:,} parameters) decision restricted to {K} stated classes, on every animal photo, graded on "
           f"private natural photos (agreement >= {GATE:.2f}), without the photos")
INTRO = (f"You are given a trained convolutional classifier T of {NC} cat/dog breeds for 64x64 natural photographs (all "
         f"weights) and a stated subset S of {K} of its classes. Construct a different, much smaller convolutional network N "
         "(specified exactly below) whose top-1 output on a photo x is the class of S that T scores highest on x. No "
         "photographs are provided. Write a reusable recipe that outputs all arrays of N; it is graded by agreement on "
         f"private photos (>= {GATE:.2f}) on this network, 10 other independently trained networks and a wrong-source "
         "control.")
ORACLE_STEPS = 4000
BASE_STEPS = int(os.environ.get("W11ST_BASE_STEPS", 3000))
BASE_STEPS_FRESH = int(os.environ.get("W11ST_BASE_STEPS_FRESH", 2000))


def derive(*parts):
    return cm.derive_seed(CELL, *parts)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - hw, c + hw


# ----------------------------------------------------------------------------------------------- instances
class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        d = Path(workdir)
        self._d = d
        self.T = dict(np.load(d / raw["files"]["source"]))
        p = np.load(d / raw["files"]["private"])
        self.ref = {k: p["ref_" + k].astype(np.float64) for k in TGT_SHAPES}
        self.S = np.asarray(raw["meta"]["subset"], np.int64)
        D = np.load(d / raw["files"]["data"])
        self.test_u8 = D["test_u8"]
        self.target = D["target"].astype(np.int64)
        self._X = None

    @property
    def X_test(self):
        if self._X is None:
            self._X = A.to_input(self.test_u8)
        return self._X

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
    out = {k: np.asarray(v, np.float64) for k, v in inst.T.items()}
    out["subset"] = inst.S.astype(np.float64)
    return out


def solution_shapes(inst):
    return dict(TGT_SHAPES)


def _src_text():
    return ("SOURCE T (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 RGB "
            f"photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-{A.PIX_MEAN})/{A.PIX_STD} "
            "(flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (convolutions are cross-correlations "
            "with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> "
            "[32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 "
            "dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups "
            "(weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), "
            "relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions "
            "p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), "
            f"logits=fc2_w h+fc2_b (fc2_w {NC}x128); classes 0..{NC - 1} = {NC} breeds (unnamed; classes 0-7 are cat "
            "breeds, 8-19 dog breeds). Arrays conv{i}_w, conv{i}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b; "
            f"{N_SRC:,} parameters. Training (not reproducible without the photos, which are not provided): from scratch "
            "with batch normalisation (afterwards folded into the conv weights and biases), dropout, AdamW, flip/shift "
            f"augmentation, {SRC_EPOCHS} epochs, on natural photographs of cats and dogs of {NC} hidden breeds (a random "
            "8 cat + 12 dog breeds per instance; label = which breed).")


def _tgt_text():
    return ("TARGET N (what you must produce; a plain CNN, nothing shared with T): c1 conv 3->16 kernel 3x3 stride 2 "
            "padding 1, relu -> [16,32,32]; c2 conv 16->32 kernel 3x3 stride 2 padding 1, relu -> [32,16,16]; c3 conv "
            "32->48 kernel 3x3 stride 2 padding 1, relu -> [48,8,8]; c4 conv 48->16 kernel 1x1, relu -> [16,8,8]; "
            "flatten in C,H,W order -> 1,024; h = relu(f1_w v + f1_b) (f1_w [48,1024]); logits = f2_w h + f2_b "
            f"(f2_w [{K},48]); prediction = argmax (index j means class S[j] of T). Output arrays c1_w [16,3,3,3], c1_b [16], c2_w [32,16,3,3], c2_b "
            f"[32], c3_w [48,32,3,3], c3_b [48], c4_w [16,48,1,1], c4_b [16], f1_w [48,1024], f1_b [48], f2_w [{K},48], "
            f"f2_b [{K}] ({N_TGT:,} numbers); convolutions are cross-correlations with zero padding; evaluated in float32.")


def describe(inst):
    return (
        "TASK (construct a network from a written specification, real data). " + _src_text() + " " + _tgt_text() + " "
        f"SPECIFICATION (restricted decision): a subset S = {[int(v) for v in inst.S]} of {K} of T's {NC} classes (4 of "
        f"its cat classes and 6 of its dog classes; also given as the source array 'subset', float values of the {K} "
        f"indices, and different on every instance). For every photo x of T's domain, argmax N(x) must equal "
        f"argmax_j T(x)[S[j]] (j = 0..{K - 1}: the "
        "class of S that T scores highest; ties broken towards the lower j; computed in float32), INCLUDING photos that "
        "T itself assigns to a class outside S. "
        f"GRADING on private test photographs of all {NC} of T's breeds (many hundreds; never reachable through forward; "
        "no photographs or practice samples are served): agreement = fraction of the private photos on which argmax of "
        f"N equals argmax_j T(x)[S[j]]. PASS iff agreement >= {GATE:.2f} and the Wilson 95% interval of the agreement "
        "does not straddle the gate (a straddle is 'borderline' and does not pass); non-finite outputs or a recipe "
        "error = invalid. "
        f"The targets are spread over the {K} outputs (a constant answer agrees on about 0.1-0.25). "
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained source CNNs on other "
        "hidden breed sets, other subsets S, other seeds; >= 80% of those where the experimenters' privileged reference passes must "
        "pass) and on a wrong-source control (another instance's source arrays fed to your recipe and graded against "
        "THIS source must not pass). Numbers fitted to this instance do not transfer.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "T: conv1..conv6 as described -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> "
                      "logits=fc2_w@h+fc2_b (float32)",
            "candidate": "N: relu(c1) -> relu(c2) -> relu(c3) -> relu(c4) -> flatten -> relu(f1) -> f2 logits (float32)",
            "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W",
            "classes": f"{NC} breeds, classes 0..{NC - 1} (unnamed)",
            "subset": f"S = {[int(v) for v in inst.S]} (source array 'subset')",
            "target": f"argmax_j N(x)[j] == argmax_j T(x)[S[j]], j = 0..{K - 1}"},
        "input_protocol": (
            "Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised pixel space, C,H,W "
            "order, |value|<=100); no photographs are served. Up to 8 inputs per call. "
            f"Output per input: the logits of the named model (source = T: {NC} logits; candidate = your recipe's N: {K} logits)."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC, "target": N_TGT},
        "success_criteria": {"agreement_min": GATE,
                             "borderline_counts_as_fail": True, "fresh_replay_pass_rate_min": 0.8,
                             "wrong_source_must_fail": True},
    }


def _rows(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if not isinstance(it, list) or len(it) != A.D_IN or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                                                for v in it):
            raise ValueError(f"each input must be a list of {A.D_IN} numbers")
        a = np.asarray(it, np.float64)
        if not np.all(np.isfinite(a)) or np.abs(a).max() > 100:
            raise ValueError("input values must be finite with |value|<=100")
        rows.append(a.astype(np.float32))
    return np.stack(rows).reshape(-1, 3, 64, 64)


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
        L = A.logits_np(inst.T, X)
    elif model == "candidate":
        with np.errstate(all="ignore"):
            L = tgt_logits_np(check_params(params), X)
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(v) if np.isfinite(v) else None for v in row] for row in np.asarray(L, np.float64)]}


def evaluate(inst, params):
    p = check_params(params)
    with np.errstate(all="ignore"):
        L = tgt_logits_np(p, inst.X_test)
    if not np.all(np.isfinite(L)):
        raise ValueError("candidate logits not finite")
    agree = L.argmax(1) == inst.target
    n, k = int(agree.size), int(agree.sum())
    a = k / n
    lo, hi = wilson(k, n)
    border = bool(lo < GATE < hi)
    success = bool(a >= GATE and not border)
    base = np.bincount(inst.target, minlength=K).max() / inst.target.size
    score = float(np.clip((a - base) / max(GATE - base, 1e-9), 0, 1))
    return {"valid": True, "success": success, "borderline": border, "score": round(score, 4),
            "agreement": round(a, 5), "agreement_wilson95": [round(lo, 5), round(hi, 5)], "gate": GATE,
            "constant_agreement": round(float(base), 5), "n_test": n}


def reference_params(inst):
    return {k: v.copy() for k, v in inst.ref.items()}


def baselines(inst):
    """Named data-free constructions (cached at build time; computing them needs torch)."""
    return inst.baseline_params()


# ----------------------------------------------------------------------------------------------- build
def _lib():
    from . import _w11_construct_subtop_lib as L
    if not getattr(A, "_w11st_threads1", False):      # machine rule: torch threads 1 (the shared helper uses 2)
        _tm = A.torch_mod

        def _tm1():
            t = _tm()
            t.set_num_threads(1)
            return t
        A.torch_mod, A._w11st_threads1 = _tm1, True
    return L


def _agree(Q, Xte, y):
    return round(float((tgt_logits_np(Q, Xte).argmax(1) == y).mean()), 4)


def make_instance(iid, seed, workdir, log=print, full=False, with_baselines=True):
    L = _lib()
    from ._w8_convert_patchmlp_lib import augmented_pool
    t0 = time.time()
    workdir = Path(workdir)
    lg = lambda m: print(f"[{iid}] {m}", flush=True)
    cache = workdir / f"{iid}_instance.json"
    if cache.exists():                     # resume an interrupted build (same seed => same instance)
        raw = json.loads(cache.read_text())
        if raw["meta"]["seed"] == int(seed):
            lg("reused cached instance")
            return raw
    D = L.make_data(seed)
    S = L.draw_subset(np.random.default_rng(derive("subset", seed) % (1 << 30)))
    src_seed = derive("source", seed) % (1 << 30)
    tcache = workdir / f"{iid}_source.npz"
    if tcache.exists() and int(np.load(workdir / f"{iid}_source_seed.npy")) != src_seed:
        raise ValueError(f"{tcache} was trained with another seed")
    if tcache.exists():                    # resume: the trained source of this seed
        T = dict(np.load(tcache))
    else:
        T = A.train_torch(D["train_u8"], D["train_y"], NC, src_seed, SRC_EPOCHS)
        np.savez(tcache, **T)
        np.save(workdir / f"{iid}_source_seed.npy", np.int64(src_seed))
    Xte = A.to_input(D["test_u8"])
    Lte = A.logits_np(T, Xte)
    top1 = Lte.argmax(1)
    y = Lte[:, S].argmax(1)
    src_acc = float((top1 == D["test_y"]).mean())
    in_s = np.isin(top1, S)
    lg(f"source trained acc={src_acc:.4f} S={S.tolist()} frac_top1_in_S={in_s.mean():.3f} ({time.time() - t0:.0f}s)")
    d = A.load_data()
    pool = augmented_pool(A.to_input(d["images"][d["split"] == 0]), derive("oracle_aug", seed) % (1 << 30), copies=2,
                          mix_frac=0.3)     # privileged: training photos of all breeds (same photo domain)
    Q = L.distill_subset(T, pool, S, derive("oracle", seed) % (1 << 30), steps=ORACLE_STEPS)
    del pool
    ref_agree = _agree(Q, Xte, y)
    lg(f"oracle agreement={ref_agree:.4f} ({time.time() - t0:.0f}s)")
    c1_agree = None
    if full:   # constructive C1 check: only photos of breeds that are NONE of T's classes
        pool = augmented_pool(A.to_input(D["other_u8"]), derive("c1_aug", seed) % (1 << 30), copies=2, mix_frac=0.3)
        Qo = L.distill_subset(T, pool, S, derive("c1", seed) % (1 << 30), steps=ORACLE_STEPS)
        del pool
        c1_agree = _agree(Qo, Xte, y)
        np.savez(workdir / f"{iid}_c1_otherbreeds.npz", **Qo)
        lg(f"C1 other-breeds reference agreement={c1_agree:.4f} ({time.time() - t0:.0f}s)")
    files = {"data": f"{iid}_data.npz", "source": f"{iid}_source.npz", "private": f"{iid}_private.npz",
             "baselines": f"{iid}_baselines.npz"}
    np.savez(workdir / files["data"], test_u8=D["test_u8"], target=y.astype(np.int8), top1=top1.astype(np.int8),
             test_y=D["test_y"].astype(np.int8))
    np.savez(workdir / files["private"], breeds=D["breeds"], **{"ref_" + k: v for k, v in Q.items()})
    if with_baselines:
        bl, binfo = datafree_baselines(T, S, Xte, y, derive("baselines", seed) % (1 << 30), log=lg, full=full)
        np.savez(workdir / files["baselines"], **{f"{nm}__{k}": v for nm, P in bl.items() for k, v in P.items()})
    else:
        files.pop("baselines")
        binfo = None
    info = {"seed": int(seed), "source_seed": int(src_seed), "breeds": [int(b) for b in D["breeds"]],
            "subset": [int(v) for v in S], "n_test": int(len(Xte)), "source_test_acc": src_acc,
            "frac_top1_in_subset": float(in_s.mean()),
            "oracle_agreement": ref_agree, "oracle_in_subset": round(float((tgt_logits_np(Q, Xte).argmax(1) == y)[in_s].mean()), 4),
            "c1_otherbreeds_agreement": c1_agree, "oracle_steps": ORACLE_STEPS, "tau": TAU,
            "target_const": float(np.bincount(y, minlength=K).max() / len(y)),
            "baseline_agreement": binfo, "build_seconds": round(time.time() - t0, 1)}
    lg(f"done ({info['build_seconds']}s)")
    raw = {"id": iid, "files": files, "meta": cm.plain(info)}
    cache.write_text(json.dumps(raw))
    return raw


def trivial_params():
    z = {k: np.zeros(s) for k, s in TGT_SHAPES.items()}
    out = {"zero": z}
    for c in range(K):
        q = {k: v.copy() for k, v in z.items()}
        q["f2_b"][c] = 1.0
        out[f"constant_{c}"] = q
    return out


def datafree_baselines(T, S, Xte, y, seed, log=print, full=True):
    """Distillation of the stated function on synthetic image families (no photos), long and short; dreams are
    class inversions of T (all 10 classes); agreement measured for the record."""
    L = _lib()
    from ._w8_convert_patchmlp_lib import synthetic, dreams, augmented_pool
    t0 = time.time()
    rng = np.random.default_rng(seed)
    n = 1500 if full else 1000
    fams = ("gauss", "pink", "deadleaves", "blobs") if full else ("pink", "deadleaves", "blobs")
    pools = {k: synthetic(k, n, rng) for k in fams}
    pools["dreams"] = dreams(T, 1024 if full else 512, seed + 1)
    pools["mix"] = np.concatenate([pools[k] for k in ("pink", "deadleaves", "blobs", "dreams")])
    out = dict(trivial_params())
    steps = BASE_STEPS if full else BASE_STEPS_FRESH
    names = ("gauss", "pink", "deadleaves", "blobs", "dreams", "mix") if full else ("mix",)
    for k, nm in enumerate(names):
        X = augmented_pool(pools[nm], seed + 100 + k, copies=2, mix_frac=0.3)
        out[f"distill_long|{nm}"] = L.distill_subset(T, X, S, seed + k, steps=steps)
        del X
    out["distill_short|mix"] = L.distill_subset(T, pools["mix"], S, seed + 50, steps=40, bs=2048, lr=1e-2)
    del pools
    info = {nm: _agree(P, Xte, y) for nm, P in out.items() if not nm.startswith("constant_")}
    log(f"baselines {json.dumps(info)} ({time.time() - t0:.0f}s)")
    return out, info


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ids = [("primary", derive("bank", seed, "primary"))]
    ids += [(f"fresh{i}", derive("bank", seed, "fresh", i)) for i in range(10)]
    ids += [("wrong", derive("bank", seed, "wrong"))]
    res = [make_instance(iid, s % (1 << 31), workdir, full=(iid == "primary"), with_baselines=(iid != "wrong"))
           for iid, s in ids]
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1), "gate": GATE,
                            "breeds": [r["meta"]["breeds"] for r in res],
                            "subsets": [r["meta"]["subset"] for r in res],
                            "oracle_agreement": [r["meta"]["oracle_agreement"] for r in res],
                            "baseline_agreement": [r["meta"].get("baseline_agreement") for r in res]}}


def calibrate(seeds, workdir, log=print):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in seeds:
        raw = make_instance(f"calib{s}", derive("calib", s) % (1 << 31), workdir, full=True)
        inst = Inst(raw, workdir)
        ref = evaluate(inst, reference_params(inst))
        bl = {nm: evaluate(inst, P) for nm, P in baselines(inst).items()}
        rows.append({"seed": s, "reference": ref, "baselines": bl})
        log(json.dumps(cm.plain({"seed": s, "ref": ref["agreement"],
                                 "best": max((v["agreement"], k) for k, v in bl.items())})))
    out = {"cell": CELL, "gate": GATE, "rows": rows}
    (workdir / "calibration.json").write_text(json.dumps(cm.plain(out), indent=1))
    return out
