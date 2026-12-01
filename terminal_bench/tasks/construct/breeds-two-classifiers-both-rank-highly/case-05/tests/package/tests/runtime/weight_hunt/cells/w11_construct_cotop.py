"""Cell w11_construct_cotop (web11, CONSTRUCT, hidden natural photos): construct, from a written spec, a small CNN N whose
8 binary outputs state, for each of 8 shared breeds, whether TWO given real-photo classifiers (different architectures,
different overlapping breed sets, independent class orders) BOTH rank that breed among their top 3 ("co-top-3").

Given per instance: all weights of T1 ("RectDilAttnNet", 327k) and T2 ("GapMaxNet", ~137k), each trained from scratch on
64x64 natural photos of its own 10 hidden breeds (8 shared + 2 own); the class-index correspondence of the 8 shared
breeds (share_t1, share_t2). Construct: the arrays of a stated plain CNN N (nothing shared with T1/T2). Graded on the
private test photos of all breeds of the pool (never reachable through forward) by EXACT-SET agreement: fraction of photos on
which the 8 bits [N(x)_k > 0] equal the 8 target bits; PASS iff >= gate_i = 0.85 x the privileged reference agreement on
instance i, and the Wilson 95% interval does not straddle gate_i.

C1: the target is an explicit function of the given arrays (two forwards + top-3 sets) on the stated domain. No hidden
id / split / random choice enters. See w11_construct_cotop_CALIBRATION.md.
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
from ._w11_construct_cotop_lib import (TGT_SHAPES, NK, NC, TOPK, SRC_EPOCHS, tgt_logits_np, t2_logits_np,
                                       cotop_from_logits, t2_array_names, t2_n_params)

CELL = "w11_construct_cotop"
OPERATION = "construct"
DOMAIN = "vision"
VARIANT = "nonstandard"
GATE_FRAC = 0.85   # per-instance gate = 0.85 x the privileged reference's exact-set agreement on that instance
GATE = GATE_FRAC   # (kept for summaries)
N_T1 = A.n_params(NC)
N_T2 = t2_n_params()
N_TGT = int(sum(math.prod(s) for s in TGT_SHAPES.values()))
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = (f"Construct a small plain CNN ({N_TGT:,} parameters) whose 8 binary outputs say whether two given cat/dog "
           f"photo classifiers (different architectures and breed sets) both rank each of 8 shared breeds in their top "
           f"3, graded on private natural photos (exact-set agreement >= {GATE_FRAC:.2f} x the experimenters' "
           f"reference), without the photos")
ORACLE_STEPS = int(os.environ.get("W11CT_ORACLE_STEPS", 3000))
MIN_SRC_ACC = 0.63   # instance acceptance: both sources reach this test accuracy on their own breeds (else retrain)
MAX_TRIES = 4
BASE_STEPS = int(os.environ.get("W11CT_BASE_STEPS", 2500))
BASE_STEPS_FRESH = int(os.environ.get("W11CT_BASE_STEPS_FRESH", 1500))
FIT_BS = 256
TAU = 1.0          # soft co-top-3 target for the BCE fits (product of smooth top-3 memberships), see the lib
VER = "v5"         # v1: hard-target reference on other-breed photos (too weak); v2: graded on the 12 breeds only
                   # (n=600, CIs too wide); v3: graded on the test photos of all breeds; v4: + teacher-accuracy acceptance rule,
                   # 3000 oracle steps; v5: a failed acceptance redraws the breed sets too. Older files are left untouched.
SRC_KEYS = None   # filled lazily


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
        S = dict(np.load(d / raw["files"]["source"]))
        self.T1 = {k[3:]: v for k, v in S.items() if k.startswith("t1_")}
        self.T2 = {k[3:]: v for k, v in S.items() if k.startswith("t2_")}
        self.share_t1, self.share_t2 = S["share_t1"].astype(np.int64), S["share_t2"].astype(np.int64)
        p = np.load(d / raw["files"]["private"])
        self.ref = {k: p["ref_" + k].astype(np.float64) for k in TGT_SHAPES}
        D = np.load(d / raw["files"]["data"])
        self.test_u8 = D["test_u8"]
        self.target = D["target"].astype(bool)
        self.gate = round(GATE_FRAC * float(self.meta["oracle_exact"]), 4)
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
    out = {"t1_" + k: np.asarray(v, np.float64) for k, v in inst.T1.items()}
    out.update({"t2_" + k: np.asarray(v, np.float64) for k, v in inst.T2.items()})
    out["share_t1"] = inst.share_t1.astype(np.float64)
    out["share_t2"] = inst.share_t2.astype(np.float64)
    return out


def solution_shapes(inst):
    return dict(TGT_SHAPES)


def _src_text():
    return (
        "INPUT x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space "
        f"x=(pixel/255-{A.PIX_MEAN})/{A.PIX_STD} (flattened inputs are in C,H,W row-major order, 12,288 numbers). "
        "Convolutions are cross-correlations with bias and zero padding, weights [out, in/groups, kh, kw] (PyTorch "
        "layouts, float32 values given as float64). "
        "SOURCE T1 (given; arrays prefixed t1_): conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; "
        "conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding "
        "2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) "
        "used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 "
        "kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: "
        "a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; h=relu(fc1_w g+fc1_b) (fc1_w 128x128); logits=fc2_w h+fc2_b "
        f"(fc2_w {NC}x128). Arrays t1_conv{{i}}_w, t1_conv{{i}}_b (i=1..6), t1_attn_q, t1_fc1_w, t1_fc1_b, t1_fc2_w, "
        f"t1_fc2_b; {N_T1:,} parameters. "
        "SOURCE T2 (given; arrays prefixed t2_; a different architecture): b1 conv 3->24 kernel 5x5 padding 2, relu, "
        "2x2 max-pool -> [24,32,32]; b2 conv 24->48 kernel 3x3 padding 1, relu, 2x2 max-pool -> [48,16,16]; b3 conv "
        "48->96 kernel 3x3 padding 1, relu, 2x2 max-pool -> [96,8,8]; b4 conv 96->96 kernel 3x3 padding 1 used as a "
        "residual block y=relu(x+b4(x)); pooling v = concat(mean over the 64 positions, max over the 64 positions) "
        f"-> 192; logits = fc_w v + fc_b (fc_w {NC}x192). Arrays t2_b{{i}}_w, t2_b{{i}}_b (i=1..4), t2_fc_w, t2_fc_b; "
        f"{N_T2:,} parameters. "
        f"Both networks were trained from scratch (batch normalisation afterwards folded into the conv weights and "
        f"biases; dropout, AdamW, flip/shift augmentation, {SRC_EPOCHS} epochs) on hidden natural photographs of cats "
        f"and dogs, each to tell apart its own {NC} breeds (label = which breed). The two breed sets share exactly "
        f"{NK} breeds; each network has {NC - NK} further breeds of its own that the other network never saw. Breeds "
        "are unnamed. The class orders are independent; the shared breeds are identified by the given index arrays "
        f"share_t1 [{NK}] and share_t2 [{NK}] (integers stored as floats): shared breed k is class share_t1[k] of T1 "
        "and class share_t2[k] of T2. Both networks reach at least " f"{MIN_SRC_ACC:.2f}" " top-1 accuracy on held-out photos of "
        "their own breeds (instances whose networks did not were redrawn: new breed sets, new seeds). The training photos are not "
        "provided.")


def _tgt_text():
    return ("TARGET N (what you must produce; a plain CNN, nothing shared with T1/T2): c1 conv 3->16 kernel 3x3 stride 2 "
            "padding 1, relu -> [16,32,32]; c2 conv 16->32 kernel 3x3 stride 2 padding 1, relu -> [32,16,16]; c3 conv "
            "32->48 kernel 3x3 stride 2 padding 1, relu -> [48,8,8]; c4 conv 48->16 kernel 1x1, relu -> [16,8,8]; "
            "flatten in C,H,W order -> 1,024; h = relu(f1_w v + f1_b) (f1_w [48,1024]); out = f2_w h + f2_b "
            f"(f2_w [{NK},48]); answer bit k = [out_k > 0]. Output arrays c1_w [16,3,3,3], c1_b [16], c2_w [32,16,3,3], "
            f"c2_b [32], c3_w [48,32,3,3], c3_b [48], c4_w [16,48,1,1], c4_b [16], f1_w [48,1024], f1_b [48], f2_w "
            f"[{NK},48], f2_b [{NK}] ({N_TGT:,} numbers); evaluated in float32.")


def describe(inst):
    return (
        "TASK (construct a network from a written specification, real data). " + _src_text() + " " + _tgt_text() + " "
        f"SPECIFICATION ('co-top-{TOPK}'): for a photo x let top3_1(x) be the set of the {TOPK} classes with the largest "
        f"logits of T1(x) and top3_2(x) the same for T2(x) (exact ties broken towards the lower class index). The "
        f"target bit for shared breed k (k=0..{NK - 1}) is y_k(x) = 1 iff share_t1[k] is in top3_1(x) AND share_t2[k] "
        "is in top3_2(x). N must output all 8 bits: [N(x)_k > 0] = y_k(x). "
        "GRADING on private test photographs of cats and dogs (about two thousand; breeds of T1 and/or T2 and many "
        "breeds that neither network was trained on; never "
        "reachable through forward; no photographs or practice samples are served): exact-set agreement = fraction of "
        f"photos on which ALL {NK} bits of N equal the {NK} target bits. The gate of an instance is {GATE_FRAC:.2f} x the "
        "exact-set agreement that the experimenters' privileged reference construction (fitted with access to photos) "
        f"reaches on that instance; for THIS instance the gate is {inst.gate:.4f}, fresh instances have their own gates "
        "(the same rule; typically between 0.18 and 0.30). PASS iff exact-set agreement >= the gate and "
        "the Wilson 95% interval of that fraction does not straddle the gate (a straddle is 'borderline' and does not "
        "pass); non-finite outputs or a recipe error = invalid. The target bit patterns vary from photo to photo (any "
        "constant answer agrees on roughly 0.2 of the photos or less). "
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained source pairs on other "
        "hidden breed sets, other class orders and seeds; >= 80% of those where the experimenters' privileged "
        "reference passes must pass) and on a wrong-source control (another instance's source arrays fed to your "
        "recipe and graded against THIS instance must not pass). Numbers fitted to this instance do not transfer.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source1": "T1: conv1..conv6 -> attention pooling -> relu(fc1) -> fc2 logits (float32)",
            "source2": "T2: b1..b3 (conv, relu, maxpool) -> residual b4 -> concat(mean, max) -> fc logits (float32)",
            "candidate": "N: relu(c1) -> relu(c2) -> relu(c3) -> relu(c4) -> flatten -> relu(f1) -> f2 outputs "
                         "(float32); bit k = [out_k > 0]",
            "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W",
            "target": "y_k = [share_t1[k] in top3(T1(x))] AND [share_t2[k] in top3(T2(x))], k = 0..7"},
        "input_protocol": (
            "Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised pixel space, C,H,W "
            "order, |value|<=100); no photographs are served. Up to 8 inputs per call. "
            f"Output per input: the logits of the named model (source1 = T1, {NC}; source2 = T2, {NC}; candidate = your "
            f"recipe's N, {NK})."),
        "models": ["source1", "source2"],
        "parameter_counts": {"source1": N_T1, "source2": N_T2, "target": N_TGT},
        "success_criteria": {"exact_set_agreement_min": inst.gate, "gate_rule": f"{GATE_FRAC} x reference agreement",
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
    if model == "source1":
        L = A.logits_np(inst.T1, X)
    elif model == "source2":
        L = t2_logits_np(inst.T2, X)
    elif model == "candidate":
        with np.errstate(all="ignore"):
            L = tgt_logits_np(check_params(params), X)
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(v) if np.isfinite(v) else None for v in row] for row in np.asarray(L, np.float64)]}


def _const_share(Y):
    _k, cnt = np.unique(np.packbits(np.asarray(Y, bool), 1), axis=0, return_counts=True)
    return float(cnt.max() / len(Y))


def evaluate(inst, params):
    p = check_params(params)
    with np.errstate(all="ignore"):
        L = tgt_logits_np(p, inst.X_test)
    if not np.all(np.isfinite(L)):
        raise ValueError("candidate outputs not finite")
    Yh = L > 0
    ok = (Yh == inst.target).all(1)
    n, k = int(ok.size), int(ok.sum())
    a = k / n
    lo, hi = wilson(k, n)
    G = inst.gate
    border = bool(lo < G < hi)
    success = bool(a >= G and not border)
    base = _const_share(inst.target)
    score = float(np.clip((a - base) / max(G - base, 1e-9), 0, 1))
    bit_acc = float((Yh == inst.target).mean())
    return {"valid": True, "success": success, "borderline": border, "score": round(score, 4),
            "exact_set_agreement": round(a, 5), "wilson95": [round(lo, 5), round(hi, 5)], "gate": G,
            "bit_accuracy": round(bit_acc, 5), "constant_pattern_share": round(base, 5), "n_test": n}


def reference_params(inst):
    return {k: v.copy() for k, v in inst.ref.items()}


def baselines(inst):
    """Named data-free constructions (cached at build time; computing them needs torch)."""
    return inst.baseline_params()


# ----------------------------------------------------------------------------------------------- build
def _lib():
    from . import _w11_construct_cotop_lib as L
    if not getattr(A, "_w11ct_threads1", False):      # machine rule: torch threads 1 (the shared helper uses 2)
        _tm = A.torch_mod

        def _tm1():
            t = _tm()
            t.set_num_threads(1)
            return t
        A.torch_mod, A._w11ct_threads1 = _tm1, True
    return L


def _oracle_pool(other_idx, seed):
    """Privileged: the training photos of ALL breeds of the hidden pool (one copy; RAM cap). The C1 check with photos of
    the OTHER breeds only (no photo of the instance's 12 breeds) is run separately (calib/qc_c1_other.py)."""
    d = A.load_data()
    idx = np.nonzero(d["split"] == 0)[0]
    out = np.empty((len(idx), 3, 64, 64), np.float32)          # chunked conversion (RAM cap)
    for i in range(0, len(idx), 512):
        out[i:i + 512] = A.to_input(d["images"][idx[i:i + 512]])
    return out


def make_instance(iid, seed, workdir, log=print, full=False, with_baselines=True):
    L = _lib()
    t0 = time.time()
    workdir = Path(workdir)
    lg = lambda m: print(f"[{iid}] {m}", flush=True)
    cache = workdir / f"{iid}_{VER}_instance.json"
    if cache.exists():                     # resume an interrupted build (same seed => same instance)
        raw = json.loads(cache.read_text())
        if raw["meta"]["seed"] == int(seed):
            lg("reused cached instance")
            return raw
    files = {"data": f"{iid}_{VER}_data.npz", "private": f"{iid}_{VER}_private.npz",
             "baselines": f"{iid}_{VER}_baselines.npz"}
    Xte = None
    for attempt in range(MAX_TRIES):      # acceptance rule (public): both sources must reach MIN_SRC_ACC, else redraw
        dseed = seed if attempt == 0 else derive("redraw", seed, attempt) % (1 << 31)
        D = L.make_data(dseed)
        lab1 = np.full(37, -1); lab1[D["b1"]] = np.arange(NC)
        lab2 = np.full(37, -1); lab2[D["b2"]] = np.arange(NC)
        yb1, yb2 = lab1[D["test_breed"]], lab2[D["test_breed"]]
        if Xte is None:
            Xte = A.to_input(D["test_u8"])       # all test photos: identical for every draw
        s1, s2 = derive("t1", dseed) % (1 << 30), derive("t2", dseed) % (1 << 30)
        files["source"] = f"{iid}_source.npz" if attempt == 0 else f"{iid}_r{attempt}_source.npz"
        srcf = workdir / files["source"]
        if srcf.exists():                      # resume after the sources were trained
            S = dict(np.load(srcf))
            T1 = {k[3:]: v for k, v in S.items() if k.startswith("t1_")}
            T2 = {k[3:]: v for k, v in S.items() if k.startswith("t2_")}
            lg(f"reused trained sources (attempt {attempt})")
        else:
            T1 = A.train_torch(D["train_u8_1"], D["train_y_1"], NC, s1, SRC_EPOCHS)
            T2 = L.train_t2(D["train_u8_2"], D["train_y_2"], s2)
            L._free(A.torch_mod())
            np.savez(srcf, share_t1=D["share_t1"], share_t2=D["share_t2"], **{"t1_" + k: v for k, v in T1.items()},
                     **{"t2_" + k: v for k, v in T2.items()})
        L1, L2 = A.logits_np(T1, Xte), t2_logits_np(T2, Xte)
        acc1 = float((L1.argmax(1) == yb1)[yb1 >= 0].mean())
        acc2 = float((L2.argmax(1) == yb2)[yb2 >= 0].mean())
        lg(f"attempt {attempt}: sources acc T1={acc1:.4f} T2={acc2:.4f} ({time.time() - t0:.0f}s)")
        if min(acc1, acc2) >= MIN_SRC_ACC:
            break
    Y = cotop_from_logits(L1, L2, D["share_t1"], D["share_t2"])
    lg(f"accepted attempt {attempt}; const={_const_share(Y):.3f}")
    pool = _oracle_pool(D["other_idx"], derive("oracle_aug", seed) % (1 << 30))
    Yp = L.soft_target_torch(T1, T2, pool, D["share_t1"], D["share_t2"], TAU)
    Q = L.fit_fixed(pool, Yp, derive("oracle", seed) % (1 << 30), steps=ORACLE_STEPS, bs=FIT_BS)
    del pool, Yp
    ref = float(((tgt_logits_np(Q, Xte) > 0) == Y).all(1).mean())
    lg(f"oracle exact={ref:.4f} ({time.time() - t0:.0f}s)")
    np.savez(workdir / files["data"], test_u8=D["test_u8"], target=Y, test_breed=D["test_breed"].astype(np.int16))
    np.savez(workdir / files["private"], b1=D["b1"], b2=D["b2"], **{"ref_" + k: v for k, v in Q.items()})
    old = workdir / f"{iid}_v2_baselines.npz"
    oldraw = workdir / f"{iid}_v2_instance.json"
    if with_baselines and attempt == 0 and old.exists() and oldraw.exists() and json.loads(oldraw.read_text())["meta"]["seed"] == int(seed):
        z = np.load(old)          # baselines do not depend on the graded photo set: reuse the v2 constructions
        bl = {}
        for key in z.files:
            nm, arr = key.rsplit("__", 1)
            bl.setdefault(nm, {})[arr] = z[key]
        binfo = {nm: round(float(((tgt_logits_np(P, Xte) > 0) == Y).all(1).mean()), 4) for nm, P in bl.items()
                 if not nm.startswith("constant_")}
        lg(f"baselines (reused v2 constructions) {json.dumps(binfo)}")
        np.savez(workdir / files["baselines"], **{f"{nm}__{k}": v for nm, P in bl.items() for k, v in P.items()})
    elif with_baselines:
        bl, binfo = datafree_baselines(T1, T2, D["share_t1"], D["share_t2"], Xte, Y,
                                       derive("baselines", seed) % (1 << 30), log=lg, full=full)
        np.savez(workdir / files["baselines"], **{f"{nm}__{k}": v for nm, P in bl.items() for k, v in P.items()})
    else:
        files.pop("baselines")
        binfo = None
    info = {"seed": int(seed), "data_seed": int(dseed), "t1_seed": int(s1), "t2_seed": int(s2), "source_attempt": int(attempt),
            "shared": [int(b) for b in D["shared"]], "own1": [int(b) for b in D["own1"]],
            "own2": [int(b) for b in D["own2"]], "n_test": int(len(Xte)), "t1_test_acc": acc1, "t2_test_acc": acc2,
            "oracle_exact": ref, "oracle_pool": "all-breed training photos x1, soft target tau 1", "oracle_steps": ORACLE_STEPS,
            "target_const": _const_share(Y), "target_pos_per_photo": float(Y.sum(1).mean()),
            "baseline_exact": binfo, "build_seconds": round(time.time() - t0, 1)}
    lg(f"done ({info['build_seconds']}s)")
    raw = {"id": iid, "files": files, "meta": cm.plain(info)}
    cache.write_text(json.dumps(raw))
    return raw


def trivial_params(Ypub=None):
    """zero (all bits 0) and every single-bit pattern; all-ones."""
    z = {k: np.zeros(s) for k, s in TGT_SHAPES.items()}
    z["f2_b"][:] = -1.0
    out = {"zero": z}
    for c in range(NK):
        q = {k: v.copy() for k, v in z.items()}
        q["f2_b"][c] = 1.0
        out[f"constant_bit{c}"] = q
    q = {k: v.copy() for k, v in z.items()}
    q["f2_b"][:] = 1.0
    out["all_ones"] = q
    return out


def datafree_pools(T1, T2, sh1, sh2, seed, full=True):
    L = _lib()
    from ._w8_convert_patchmlp_lib import synthetic
    rng = np.random.default_rng(seed)
    n = 800 if full else 600
    fams = ("pink", "deadleaves", "blobs")
    pools = {k: synthetic(k, n, rng) for k in fams}
    pools["dreams"] = L.joint_dreams(T1, T2, sh1, sh2, 1024 if full else 384, seed + 1)
    return pools


def _pool(pools, nm):
    return np.concatenate([pools[k] for k in ("pink", "deadleaves", "blobs", "dreams")]) if nm == "mix" else pools[nm]


def datafree_baselines(T1, T2, sh1, sh2, Xte, Y, seed, log=print, full=True):
    """BCE fit of the stated target computed on synthetic image families (no photos), long and short; exact-set agreement
    measured for the record."""
    L = _lib()
    augmented_pool = L.aug_pool
    t0 = time.time()
    pools = datafree_pools(T1, T2, sh1, sh2, seed, full)
    out = dict(trivial_params())
    steps = BASE_STEPS if full else BASE_STEPS_FRESH
    names = ("pink", "deadleaves", "blobs", "dreams", "mix") if full else ("mix",)
    for k, nm in enumerate(names):
        X = augmented_pool(_pool(pools, nm), seed + 100 + k, copies=2, mix_frac=0.3)
        Yp = L.soft_target_torch(T1, T2, X, sh1, sh2, TAU)
        out[f"fit_long|{nm}"] = L.fit_fixed(X, Yp, seed + k, steps=steps, bs=FIT_BS)
        del X, Yp
    if full:
        X = augmented_pool(_pool(pools, "mix"), seed + 199, copies=2, mix_frac=0.3)
        out["fit_long_hard|mix"] = L.fit_fixed(X, L.target_torch(T1, T2, X, sh1, sh2), seed + 99, steps=steps, bs=FIT_BS)
        del X
    Xm = _pool(pools, "mix")
    Yp = L.target_torch(T1, T2, Xm, sh1, sh2)
    out["fit_short|mix"] = L.fit_fixed(Xm, Yp, seed + 50, steps=40, bs=2048, lr=1e-2)
    del pools
    info = {nm: round(float(((tgt_logits_np(P, Xte) > 0) == Y).all(1).mean()), 4) for nm, P in out.items()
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
            "calibration": {"build_seconds": round(time.time() - t0, 1), "gate_frac": GATE_FRAC,
                            "oracle_exact": [r["meta"]["oracle_exact"] for r in res],
                            "baseline_exact": [r["meta"].get("baseline_exact") for r in res]}}
