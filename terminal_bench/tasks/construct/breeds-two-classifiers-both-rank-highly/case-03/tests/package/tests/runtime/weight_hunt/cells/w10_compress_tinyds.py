"""Cell w10_compress_tinyds (web10, COMPRESS, hidden natural photos): compress a given real-photo breed classifier T
(RectDilAttnNet, ~328k parameters) into a STATED tiny depthwise-separable CNN S that works on a 2x-downsampled photo
(~33k parameters, ~10x fewer; no layer, channel, kernel or resolution aligned with T), graded by top-1 agreement
argmax S(x) = argmax T(x) on private natural photos of T's breeds.

Given per instance: all weights of T (BN folded), trained from scratch on 64x64 natural photos of a hidden random
6 cat + 6 dog breeds. Construct: the arrays of S (see _w10_compress_tinyds_lib). PASS iff agreement >= GATE and the
Wilson 95% interval does not straddle it; replay on 10 fresh teachers + wrong-source control.

C1: the target argmax T(x) is an explicit function of the given arrays on the stated domain (natural photos of the
breeds T separates). No hidden id / split / random choice enters. Privileged literal witness: KL distillation of
softmax T(x) into S on training photos of all breeds (generic cat/dog photos). See w10_compress_tinyds_CALIBRATION.md.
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
from ._w10_compress_tinyds_lib import TGT_SHAPES, NC, SRC_EPOCHS, tgt_logits_np

CELL = "w10_compress_tinyds"
OPERATION = "compress"
DOMAIN = "vision"
VARIANT = "nonstandard"
GATE = 0.47
N_SRC = A.n_params(NC)
N_TGT = int(sum(math.prod(s) for s in TGT_SHAPES.values()))
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = (f"Compress a given 12-breed cat/dog photo CNN ({N_SRC:,} parameters) into a stated tiny depthwise-separable "
           f"CNN on a 2x-downsampled photo ({N_TGT:,} parameters), graded by top-1 agreement on private natural photos "
           f"(>= {GATE:.2f}), without the photos")
INTRO = ("You are given a trained convolutional classifier T of 12 cat/dog breeds for 64x64 natural photographs (all "
         f"weights, {N_SRC:,} parameters). Compress it into a much smaller network S of a stated architecture "
         f"({N_TGT:,} parameters, specified exactly below) whose top-1 output on a photo agrees with T's. No photographs "
         "are provided. Write a reusable recipe that outputs all arrays of S; it is graded by agreement with argmax T(x) "
         f"on private photos (>= {GATE:.2f}) on this network, 10 other independently trained networks and a "
         "wrong-source control.")
ORACLE_STEPS = 2500                 # batch 256 (= 5,000 steps at batch 128)
ORACLE_BS = 256
BASE_STEPS = 1500                   # batch 256; mix pool 11,048 -> ~35 epochs
BASE_STEPS_FRESH = 800              # batch 256; fresh mix pool 3,512 -> ~58 epochs
BASE_BS = 256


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
    return {k: np.asarray(v, np.float64) for k, v in inst.T.items()}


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
            f"logits=fc2_w h+fc2_b (fc2_w {NC}x128); classes 0..{NC - 1} = {NC} breeds (unnamed; 6 cat breeds and 6 dog "
            "breeds). Arrays conv{i}_w, conv{i}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b; "
            f"{N_SRC:,} parameters. Training (not reproducible without the photos, which are not provided): from scratch "
            "with batch normalisation (afterwards folded into the conv weights and biases), dropout, AdamW, flip/shift "
            f"augmentation, {SRC_EPOCHS} epochs, on natural photographs of cats and dogs of {NC} hidden breeds (a random "
            "6 cat + 6 dog breeds per instance; label = which breed).")


def _tgt_text():
    return ("TARGET S (what you must produce; a tiny depthwise-separable CNN, nothing shared with T): v = 2x2 average "
            "pooling of x (non-overlapping, per channel) -> [3,32,32]; stem: conv 3->16 kernel 3x3 stride 1 padding 1, "
            "relu -> [16,32,32]; then 5 blocks k=1..5, each = depthwise conv dw{k} (one 3x3 filter per channel, "
            "weight [C,1,3,3], bias [C], padding 1, stride s_k, NO activation) followed by pointwise conv pw{k} (1x1, "
            "weight [C_out,C,1,1], bias [C_out]) and relu: block1 16->32 s=2 -> [32,16,16]; block2 32->48 s=1; block3 "
            "48->96 s=2 -> [96,8,8]; block4 96->96 s=1; block5 96->128 s=2 -> [128,4,4]; global average pooling over the "
            f"16 positions -> 128; logits = fc_w v + fc_b (fc_w [{NC},128]); prediction = argmax. Output arrays stem_w "
            "[16,3,3,3], stem_b [16], dw{k}_w, dw{k}_b, pw{k}_w, pw{k}_b (k=1..5, shapes as stated), fc_w, fc_b "
            f"({N_TGT:,} numbers, {N_SRC / N_TGT:.1f}x fewer than T); convolutions are cross-correlations with zero "
            "padding; evaluated in float32.")


def describe(inst):
    n = int(inst.target.size)
    return (
        "TASK (compress a real-data network into a stated small architecture). " + _src_text() + " " + _tgt_text() + " "
        f"SPECIFICATION: for every photo x of the stated domain, argmax S(x) must equal argmax T(x) (classes 0..{NC - 1} "
        "as in T; computed in float32). GRADING on private test photographs of T's 12 breeds (never reachable through "
        f"forward; no photographs or practice samples are served): agreement = fraction of the {n} private photos on "
        f"which argmax of S equals argmax of T. PASS iff agreement >= {GATE:.2f} and the Wilson 95% interval of the "
        "agreement does not straddle the gate (a straddle is 'borderline' and does not pass); non-finite outputs or a "
        "recipe error = invalid. T's predictions are spread over the 12 classes (a constant answer agrees on about "
        "0.1-0.2). REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained source CNNs "
        "on other hidden breed subsets, other seeds; >= 80% of those where the experimenters' privileged reference "
        "passes must pass) and on a wrong-source control (another instance's source arrays fed to your recipe and "
        "graded against THIS source must not pass). Numbers fitted to this instance do not transfer.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "T: conv1..conv6 as described -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> "
                      "logits=fc2_w@h+fc2_b (float32)",
            "candidate": "S: avgpool2 -> relu(stem) -> 5 x [depthwise 3x3 (stride s_k) -> relu(pointwise 1x1)] -> "
                         "global average pool -> fc logits (float32)",
            "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W",
            "classes": f"{NC} breeds, classes 0..{NC - 1} (unnamed)",
            "target": "argmax S(x) == argmax T(x) on natural photos of T's breeds"},
        "input_protocol": (
            "Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised pixel space, C,H,W "
            "order, |value|<=100); no photographs are served. Up to 8 inputs per call. "
            f"Output per input: the {NC} logits of the named model (source = T, or candidate = your recipe's S)."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC, "target": N_TGT},
        "success_criteria": {"agreement_min": GATE, "n_test": int(inst.target.size),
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
    base = np.bincount(inst.target, minlength=NC).max() / inst.target.size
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
    from . import _w10_compress_tinyds_lib as L
    if not getattr(A, "_w10td_threads1", False):      # machine rule: torch threads 1 (the shared helper uses 2)
        _tm = A.torch_mod

        def _tm1():
            t = _tm()
            t.set_num_threads(1)
            return t
        A.torch_mod, A._w10td_threads1 = _tm1, True
    return L


def _oracle_pool(seed):
    """Privileged: training photos of ALL 37 breeds (generic cat/dog photos of the stated domain), x2 flip/shift/mixup."""
    from ._w8_convert_patchmlp_lib import augmented_pool
    d = A.load_data()
    return augmented_pool(A.to_input(d["images"][d["split"] == 0]), seed, copies=2, mix_frac=0.3)


def make_instance(iid, seed, workdir, log=print, full=False, with_baselines=True):
    L = _lib()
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
    src_seed = derive("source", seed) % (1 << 30)
    T = A.train_torch(D["train_u8"], D["train_y"], NC, src_seed, SRC_EPOCHS)
    Xte = A.to_input(D["test_u8"])
    top1 = A.logits_np(T, Xte).argmax(1)
    src_acc = float((top1 == D["test_y"]).mean())
    lg(f"source trained acc={src_acc:.4f} ({time.time() - t0:.0f}s)")
    if iid == "wrong":                     # wrong-source donor: only its source arrays are used (no reference needed)
        Q = {k: np.zeros(s) for k, s in TGT_SHAPES.items()}
    else:
        pool = _oracle_pool(derive("oracle_aug", seed) % (1 << 30))
        Q = L.distill_fixed(T, pool, derive("oracle", seed) % (1 << 30), steps=ORACLE_STEPS, bs=ORACLE_BS)
        del pool
    ref_agree = float((tgt_logits_np(Q, Xte).argmax(1) == top1).mean())
    lg(f"oracle agreement={ref_agree:.4f} ({time.time() - t0:.0f}s)")
    files = {"data": f"{iid}_data.npz", "source": f"{iid}_source.npz", "private": f"{iid}_private.npz",
             "baselines": f"{iid}_baselines.npz"}
    np.savez(workdir / files["data"], test_u8=D["test_u8"], target=top1.astype(np.int8),
             test_y=D["test_y"].astype(np.int8))
    np.savez(workdir / files["source"], **T)
    np.savez(workdir / files["private"], breeds=D["breeds"], **{"ref_" + k: v for k, v in Q.items()})
    if with_baselines:
        bl, binfo = datafree_baselines(T, Xte, top1, derive("baselines", seed) % (1 << 30), log=lg, full=full)
        np.savez(workdir / files["baselines"], **{f"{nm}__{k}": v for nm, P in bl.items() for k, v in P.items()})
    else:
        files.pop("baselines")
        binfo = None
    info = {"seed": int(seed), "source_seed": int(src_seed), "breeds": [int(b) for b in D["breeds"]],
            "n_train": int(len(D["train_y"])), "n_test": int(len(Xte)), "source_test_acc": src_acc,
            "oracle_agreement": ref_agree, "oracle_pool": "all37_train_x2", "oracle_steps": ORACLE_STEPS,
            "target_const": float(np.bincount(top1, minlength=NC).max() / len(top1)),
            "baseline_agreement": binfo, "build_seconds": round(time.time() - t0, 1)}
    lg(f"done ({info['build_seconds']}s)")
    raw = {"id": iid, "files": files, "meta": cm.plain(info)}
    cache.write_text(json.dumps(raw))
    return raw


def trivial_params():
    z = {k: np.zeros(s) for k, s in TGT_SHAPES.items()}
    out = {"zero": z}
    for c in range(NC):
        q = {k: v.copy() for k, v in z.items()}
        q["fc_b"][c] = 1.0
        out[f"constant_{c}"] = q
    return out


def ridge_head(T, X, seed, lam=1e-2):
    """Closed form: random-init S, then the fc layer solved by ridge regression of T's logits on S's pooled features
    over a synthetic pool X (no iterative fit)."""
    L = _lib()
    torch = L._torch()
    st = L._student(seed, "cpu")
    Q = L.student_params(st)
    Q["fc_w"][:] = 0
    Q["fc_b"][:] = 0
    from ._w8_convert_patchmlp_lib import src_logits_torch
    Y = src_logits_torch(T, X)
    with torch.no_grad():
        import torch.nn.functional as F
        x = F.relu(st.stem(F.avg_pool2d(torch.tensor(X), 2)))
        for d_, p_ in zip(st.dw, st.pw):
            x = F.relu(p_(d_(x)))
        G = x.mean((2, 3)).numpy().astype(np.float64)
    Gm = np.c_[G, np.ones(len(G))]
    W = np.linalg.solve(Gm.T @ Gm + lam * len(G) * np.eye(Gm.shape[1]), Gm.T @ (Y - Y.mean(1, keepdims=True)))
    Q["fc_w"], Q["fc_b"] = W[:-1].T.copy(), W[-1].copy()
    return Q


def datafree_baselines(T, Xte, ty, seed, log=print, full=True):
    """KL distillation of T into S on synthetic image families (no photos), long and short; inversion dreams of T;
    a ridge closed form; agreement measured for the record."""
    L = _lib()
    from ._w8_convert_patchmlp_lib import synthetic, dreams, augmented_pool
    t0 = time.time()
    rng = np.random.default_rng(seed)
    n = 1500 if full else 500
    fams = ("gauss", "pink", "deadleaves", "blobs") if full else ("pink", "deadleaves", "blobs")
    pools = {k: synthetic(k, n, rng) for k in fams}
    pools["dreams"] = dreams(T, 1024 if full else 256, seed + 1)
    pools["mix"] = np.concatenate([pools[k] for k in ("pink", "deadleaves", "blobs", "dreams")])
    out = dict(trivial_params())
    out["ridge|mix"] = ridge_head(T, pools["mix"], seed + 60)
    steps = BASE_STEPS if full else BASE_STEPS_FRESH
    names = ("gauss", "pink", "deadleaves", "blobs", "dreams", "mix") if full else ("mix",)
    for k, nm in enumerate(names):
        X = augmented_pool(pools[nm], seed + 100 + k, copies=2, mix_frac=0.3)
        out[f"distill_long|{nm}"] = L.distill_fixed(T, X, seed + k, steps=steps, bs=BASE_BS)
        del X
    out["distill_short|mix"] = L.distill_fixed(T, pools["mix"], seed + 50, steps=40, bs=2048, lr=1e-2)
    del pools
    info = {nm: round(float((tgt_logits_np(P, Xte).argmax(1) == ty).mean()), 4) for nm, P in out.items()
            if not nm.startswith("constant_")}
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
