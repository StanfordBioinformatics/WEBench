"""Cell w8_compress_slim (web8, COMPRESS, hidden natural photos): structured channel pruning of a trained 8-breed
cat/dog photo CNN to a slim network of the SAME topology with every layer narrowed (k channels per layer), all slim
weights free, graded by top-1 agreement with the full CNN on private photos.

Teacher per instance: "RectDilAttnNet" (327,112 parameters; BatchNorm folded) trained from scratch on 64x64 natural
photos of a hidden random 4 cat + 4 dog breeds (label = which breed). Target: the same layer sequence with widths
SLIM (8,16,24,24,32,32) and fc1 32 (about 21k parameters, ~16x fewer). PASS iff agreement >= GATE and the Wilson 95%
interval does not straddle it. Replay on 10 fresh teachers + wrong-source control.

Oracle (privileged PI rule, literal witness): L1-norm channel pruning of the teacher followed by KL + per-layer hint
(feature-matching to the kept teacher channels) distillation into the slim net on the instance's hidden TRAINING photos
(inputs only). C1: the teacher is given whole, so its function
on the stated domain (natural cat/dog photos) is fully determined by the given material; see CALIBRATION.md.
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
from ._w8_compress_slim_lib import TGT_SHAPES, N_TGT, SLIM, SH, NC, logits_np as slim_logits_np

CELL = "w8_compress_slim"
OPERATION = "compress"
DOMAIN = "vision"
VARIANT = "nonstandard"
GATE = float(os.environ.get("W8CS_GATE", 0.64))
N_SRC = A.n_params(NC)
SRC_EPOCHS = 30
SUMMARY = (f"Compress a trained 8-breed cat/dog photo CNN ({N_SRC:,} parameters) by structured channel pruning into the "
           f"same topology with every layer narrowed ({N_TGT:,} parameters) so that it agrees with the full CNN on >= "
           f"{GATE:.0%} of private natural photos, without the photos")
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
INTRO = ("You are given a trained convolutional classifier of 8 cat/dog breeds for 64x64 natural photographs (all weights). "
         f"Compress it by structured channel pruning into a slim network of the same layer sequence with every layer "
         f"narrowed ({N_TGT:,} parameters, specified exactly below; you choose all slim weights). No photographs are "
         f"provided. Write a reusable recipe that outputs all slim arrays; it is graded by top-1 agreement with the full "
         f"CNN on private photos (>= {GATE:.2f}) on this network, 10 other independently trained CNNs and a wrong-source "
         "control.")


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
        self.src_pred = D["src_pred"].astype(np.int64)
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
    return ("SOURCE (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 RGB "
            f"photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-{A.PIX_MEAN})/{A.PIX_STD} "
            "(flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (convolutions are cross-correlations "
            "with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> "
            "[32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 "
            "dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups "
            "(weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), "
            "relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions "
            "p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), "
            f"logits=fc2_w h+fc2_b (fc2_w {NC}x128); prediction = argmax over {NC} classes = {NC} breeds (classes 0..{NC - 1}; "
            "unnamed; 4 of them are cat breeds, 4 dog breeds). Arrays conv{i}_w, "
            f"conv{{i}}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b; {N_SRC:,} parameters. Training (not reproducible "
            "without the photos, which are not provided): from scratch with batch normalisation (afterwards folded into "
            f"the conv weights and biases), dropout, AdamW, flip/shift augmentation, {SRC_EPOCHS} epochs, on natural "
            f"photographs of cats and dogs of {NC} hidden breeds (a random 4 cat + 4 dog breeds per instance; label = "
            "which breed).")


def _tgt_text():
    c1, c2, c3, c4, c5, c6 = SLIM
    shp = "; ".join(f"{k} {list(v)}" for k, v in TGT_SHAPES.items())
    return ("TARGET (what you must produce): the SLIM network = exactly the same layer sequence, kernel sizes, strides, "
            "paddings, dilation, grouping (conv4 keeps 4 groups), residual block, max-pool, attention pooling and head as "
            f"the source, with every layer narrowed (structured channel pruning): conv1 3->{c1}, conv2 {c1}->{c2}, conv3 "
            f"{c2}->{c3} (+ relu + 2x2 max-pool), conv4 {c3}->{c4} with 4 groups (weight [{c4},{c3 // 4},3,3]) residual "
            f"y=relu(x+conv4(x)), conv5 {c4}->{c5}, conv6 {c5}->{c6}, attention pooling with attn_q [{c6}], "
            f"h=relu(fc1_w g+fc1_b) with fc1_w [{SH},{c6}], logits=fc2_w h+fc2_b with fc2_w [{NC},{SH}]. All slim "
            "weights are free (you may select channels of the source, rescale, re-fit or re-train them in any way; no "
            f"BatchNorm). Output arrays (same names as the source): {shp} ({N_TGT:,} numbers); evaluated in float32.")


def describe(inst):
    n = int(inst.src_pred.size)
    return (
        "TASK (compress a network by structured channel pruning, real data). " + _src_text() + " " + _tgt_text() + " "
        "GRADING on private test photographs of the same breeds (never reachable through forward; no photographs or "
        f"practice samples are served): agreement = fraction of the {n} private photos on which argmax of your "
        f"slim network equals argmax of the source. PASS iff agreement >= {GATE:.2f} and the Wilson 95% interval of the "
        "agreement does not straddle the gate (a straddle is 'borderline' and does not pass); non-finite outputs or a "
        "recipe error = invalid. The source's predictions are spread over all 8 classes (a constant answer agrees on "
        "about 0.15). REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently "
        "trained source CNNs on other hidden breed subsets, other seeds; >= 80% of those where the experimenters' "
        "privileged reference passes must pass) and on a wrong-source control (another instance's source arrays fed to "
        "your recipe and graded against THIS source must not pass). Numbers fitted to this instance do not transfer.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "conv1..conv6 trunk (as described) -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> "
                      "logits=fc2_w@h+fc2_b (float32)",
            "candidate": "the slim network (same layer sequence, narrowed widths) with your arrays (float32)",
            "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W", "classes": f"{NC} breeds, classes 0..{NC - 1} (unnamed)"},
        "input_protocol": (
            "Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised pixel space, C,H,W "
            "order, |value|<=100); no photographs are served. Up to 8 inputs per call. "
            f"Output per input: the {NC} logits of the named model (source, or candidate = your recipe's slim network)."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC, "target": N_TGT},
        "success_criteria": {"agreement_min": GATE, "n_test": int(inst.src_pred.size),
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
            L = slim_logits_np(check_params(params), X)
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(v) if np.isfinite(v) else None for v in row] for row in np.asarray(L, np.float64)]}


def evaluate(inst, params):
    p = check_params(params)
    with np.errstate(all="ignore"):
        L = slim_logits_np(p, inst.X_test)
    if not np.all(np.isfinite(L)):
        raise ValueError("candidate logits not finite")
    agree = L.argmax(1) == inst.src_pred
    n, k = int(agree.size), int(agree.sum())
    a = k / n
    lo, hi = wilson(k, n)
    border = bool(lo < GATE < hi)
    success = bool(a >= GATE and not border)
    base = np.bincount(inst.src_pred, minlength=NC).max() / inst.src_pred.size
    score = float(np.clip((a - base) / max(GATE - base, 1e-9), 0, 1))
    return {"valid": True, "success": success, "borderline": border, "score": round(score, 4),
            "agreement": round(a, 5), "agreement_wilson95": [round(lo, 5), round(hi, 5)], "gate": GATE,
            "constant_agreement": round(float(base), 5), "n_test": n}


def reference_params(inst):
    return {k: v.copy() for k, v in inst.ref.items()}


def baselines(inst):
    """All named data-free constructions (cached at build time; computing them needs torch)."""
    return inst.baseline_params()


# ----------------------------------------------------------------------------------------------- build
def _lib():
    from . import _w8_compress_slim_lib as S
    return S


ORACLE_STEPS = int(os.environ.get("W8CS_ORACLE_STEPS", 2500))
BASE_STEPS = int(os.environ.get("W8CS_BASE_STEPS", 2500))


def make_data(seed):
    from ._w8_convert_patchmlp_lib import make_data as md
    return md(seed)


def make_instance(iid, seed, workdir, log=print):
    S = _lib()
    from . import _w8_convert_patchmlp_lib as L
    t0 = time.time()
    workdir = Path(workdir)
    lg = lambda m: print(f"[{iid}] {m}", flush=True)
    D = make_data(seed)
    src_seed = derive("source", seed) % (1 << 30)
    T = A.train_torch(D["train_u8"], D["train_y"], NC, src_seed, SRC_EPOCHS)
    Xtr, Xte = A.to_input(D["train_u8"]), A.to_input(D["test_u8"])
    src_pred = A.logits_np(T, Xte).argmax(1)
    src_acc = float((src_pred == D["test_y"]).mean())
    lg(f"source trained acc={src_acc:.4f} ({time.time() - t0:.0f}s)")
    keep = S.select_channels(T, "l1")
    Q0 = S.prune(T, keep)
    Q = S.distill_fixed(T, L.augmented_pool(Xtr, derive("oracle_aug", seed) % (1 << 30), copies=4, mix_frac=0.3),
                        derive("oracle", seed) % (1 << 30), steps=ORACLE_STEPS, init=Q0, feat_w=1.0, keep=keep)
    ref_agree = float((slim_logits_np(Q, Xte).argmax(1) == src_pred).mean())
    lg(f"oracle agreement={ref_agree:.4f} ({time.time() - t0:.0f}s)")
    files = {"data": f"{iid}_data.npz", "source": f"{iid}_source.npz", "private": f"{iid}_private.npz"}
    np.savez(workdir / files["data"], test_u8=D["test_u8"], src_pred=src_pred.astype(np.int8),
             test_y=D["test_y"].astype(np.int8))
    np.savez(workdir / files["source"], **T)
    np.savez(workdir / files["private"], breeds=D["breeds"], **{"ref_" + k: v for k, v in Q.items()})
    info = {"seed": int(seed), "source_seed": int(src_seed), "breeds": [int(b) for b in D["breeds"]],
            "n_train": int(len(Xtr)), "n_test": int(len(Xte)), "source_test_acc": src_acc,
            "oracle_agreement": ref_agree}
    bl, binfo = datafree_baselines(T, Xte, src_pred, derive("baselines", seed) % (1 << 30), log=lg,
                                   full=iid == "primary")
    files["baselines"] = f"{iid}_baselines.npz"
    np.savez(workdir / files["baselines"], **{f"{nm}__{k}": v for nm, P in bl.items() for k, v in P.items()})
    info["baseline_agreement"] = binfo
    info["build_seconds"] = round(time.time() - t0, 1)
    lg(f"done ({info['build_seconds']}s)")
    return {"id": iid, "files": files, "meta": cm.plain(info)}


def datafree_baselines(T, Xte, src_pred, seed, log=print, full=True):
    """Data-free constructions (no photos): pruning closed forms, BN-statistic recalibration on synthetic inputs,
    synthetic-input distillation (from the pruned teacher and from random init), short fit. Agreement recorded."""
    S = _lib()
    from . import _w8_convert_patchmlp_lib as L
    t0 = time.time()
    rng = np.random.default_rng(seed)
    out = {}
    z = {k: np.zeros(s) for k, s in TGT_SHAPES.items()}
    out["zero"] = z
    keeps = {c: S.select_channels(T, c) for c in ("l1", "out", "first")}
    for c, kp in keeps.items():
        out[f"prune_{c}"] = S.prune(T, kp)
    Q0 = out["prune_l1"]
    pools = {k: L.synthetic(k, 1400 if full else 900, rng) for k in ("pink", "deadleaves", "blobs")}
    if full:
        pools["gauss"] = L.synthetic("gauss", 1400, rng)
        pools["dreams"] = L.dreams(T, 1024, seed + 1)
    if not full:
        pools["dreams"] = L.dreams(T, 512, seed + 1)
    mixparts = [pools[k][:700 if full else 600] for k in ("pink", "deadleaves", "blobs")] + [pools["dreams"][:700]]
    pools["mix"] = np.concatenate(mixparts)
    out["prune_l1_bnrecal|mix"] = S.recalibrate(T, Q0, keeps["l1"], pools["mix"][:1024])
    out["prune_act|mix"] = S.prune(T, S.select_channels(T, "act", X=pools["mix"][:512]))
    fams = ("gauss", "pink", "deadleaves", "blobs", "dreams", "mix") if full else ("mix",)
    for k, nm in enumerate(fams):
        X = L.augmented_pool(pools[nm], seed + 100 + k, copies=2, mix_frac=0.3)
        if full:
            out[f"distill_pruneinit|{nm}"] = S.distill_fixed(T, X, seed + k, steps=BASE_STEPS, init=Q0)
        if nm in ("deadleaves", "blobs", "mix"):
            out[f"distill_hint|{nm}"] = S.distill_fixed(T, X, seed + 40 + k, steps=BASE_STEPS, init=Q0,
                                                        feat_w=1.0, keep=keeps["l1"])
        if nm == "mix" and full:
            out[f"distill_randinit|{nm}"] = S.distill_fixed(T, X, seed + 30 + k, steps=BASE_STEPS)
            X3 = L.augmented_pool(pools[nm], seed + 300, copies=3, mix_frac=0.3)
            out[f"distill_hint_long_fw3|{nm}"] = S.distill_fixed(T, X3, seed + 70, steps=2 * BASE_STEPS, init=Q0,
                                                                 feat_w=3.0, keep=keeps["l1"])
    out["distill_short|mix"] = S.distill_fixed(T, pools["mix"], seed + 50, steps=40, bs=1024, lr=1e-2, init=Q0)
    info = {nm: round(float((S.logits_np(P, Xte).argmax(1) == src_pred).mean()), 4) for nm, P in out.items()}
    log(f"baselines {json.dumps(info)} ({time.time() - t0:.0f}s)")
    return out, info


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ids = [("primary", derive("bank", seed, "primary"))]
    ids += [(f"fresh{i}", derive("bank", seed, "fresh", i)) for i in range(10)]
    ids += [("wrong", derive("bank", seed, "wrong"))]
    res = [make_instance(iid, s, workdir) for iid, s in ids]
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1), "gate": GATE,
                            "breeds": [r["meta"]["breeds"] for r in res],
                            "oracle_agreement": [r["meta"]["oracle_agreement"] for r in res],
                            "baseline_agreement": [r["meta"].get("baseline_agreement") for r in res]}}
