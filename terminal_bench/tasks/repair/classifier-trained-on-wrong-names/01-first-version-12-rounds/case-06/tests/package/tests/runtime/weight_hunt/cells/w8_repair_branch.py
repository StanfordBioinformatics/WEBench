"""Cell w8_repair_branch (web8, REPAIR, hidden natural photos): a deployed copy of a cat/dog-breed photo CNN lost the
residual branch of one block; restore agreement with the GIVEN healthy teacher by a stated low-rank edit of the next
convolution only.

Teacher per instance: "RectDilAttnNet" (BN folded; `_w6_edit_animals_net`) trained from scratch on 64x64 natural photos
of NC random breeds (half cat, half dog breeds; label = which breed). All teacher weights are given.
Fault (public, exact): in the deployed network the residual block y = relu(x + conv4(x)) has lost its branch, so it is
the identity (x is non-negative there). Allowed edit: conv5_w <- conv5_w + reshape(U @ V) (rank R) and a new conv5
bias b5; every other array stays the teacher's. Graded on the private-test photos of the instance's breeds (never
reachable through forward) by top-1 agreement of the edited deployed network with the teacher; PASS iff agreement >=
GATE and the Wilson 95% interval does not straddle it. Replay: 10 fresh instances + wrong-source control.

Oracle (privileged, literal witness): KL(teacher || deployed) fit of (U, V, b5) on the instance's hidden training photos
(flip/shift/mixup augmented, teacher soft labels). See w8_repair_branch_CALIBRATION.md.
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

CELL = "w8_repair_branch"
OPERATION = "repair"
DOMAIN = "vision"
VARIANT = "nonstandard"
NC = int(os.environ.get("W8RB_NC", 12))
R = int(os.environ.get("W8RB_RANK", 4))
GATE = float(os.environ.get("W8RB_GATE", 0.81))
SRC_EPOCHS = 30
KIN = 96 * 7
SHAPES = {"U": (128, R), "V": (R, KIN), "b5": (128,)}
N_SRC = A.n_params(NC)
N_EDIT = int(sum(math.prod(s) for s in SHAPES.values()))
SUMMARY = (f"Repair a {NC}-breed cat/dog photo CNN whose deployed copy lost a residual branch: a rank-{R} edit of the "
           f"next convolution (+ its bias, {N_EDIT:,} numbers) must restore top-1 agreement with the given healthy "
           f"teacher to >= {GATE:.0%} on private natural photos, without the photos")
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
INTRO = (f"You are given a healthy trained convolutional classifier of {NC} cat/dog breeds for 64x64 natural photographs "
         "(all weights: the teacher). A deployed copy lost the residual branch of one block (stated exactly below). "
         f"Repair the deployed copy by a rank-{R} update of the following convolution plus a new bias for it (nothing "
         "else may change) so that it agrees with the teacher again. No photographs are provided. Write a reusable "
         f"recipe that outputs U, V, b5; it is graded by top-1 agreement with the teacher on private photos (>= {GATE:.2f}) "
         "on this network, 10 other independently trained networks and a wrong-source control.")


def derive(*parts):
    return cm.derive_seed(CELL, *parts)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - hw, c + hw


# ----------------------------------------------------------------------------------------------- numpy forward
def edited(T, params):
    T2 = dict(T)
    T2["conv5_w"] = (np.asarray(T["conv5_w"], np.float64)
                     + (np.asarray(params["U"], np.float64) @ np.asarray(params["V"], np.float64)).reshape(128, 96, 1, 7)
                     ).astype(np.float32)
    T2["conv5_b"] = np.asarray(params["b5"], np.float32)
    return T2


def logits_np(T, X, drop4, batch=128):
    """float32 NumPy forward of the teacher (drop4=False) or the branch-less deployed network (drop4=True)."""
    X = np.asarray(X, np.float32).reshape(-1, 3, A.IMG, A.IMG)
    q = np.asarray(T["attn_q"], np.float32)
    out = []
    for i in range(0, len(X), batch):
        x = X[i:i + batch]
        x = np.maximum(A._c(T, x, 0), 0)
        x = np.maximum(A._c(T, x, 1), 0)
        x = np.maximum(A._c(T, x, 2), 0)
        N, C, H, W = x.shape
        x = x.reshape(N, C, H // 2, 2, W // 2, 2).max((3, 5))
        if not drop4:
            x = np.maximum(x + A._c(T, x, 3), 0)
        x = np.maximum(A._c(T, x, 4), 0)
        x = np.maximum(A._c(T, x, 5), 0)
        f = x.reshape(len(x), x.shape[1], -1)
        s = np.einsum("c,ncp->np", q, f)
        s = s - s.max(1, keepdims=True)
        a = np.exp(s)
        a /= a.sum(1, keepdims=True)
        out.append(np.einsum("np,ncp->nc", a, f).astype(np.float32))
    G = np.concatenate(out)
    return A.head_np(T, G)


# ----------------------------------------------------------------------------------------------- instances
class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        d = Path(workdir)
        self._d = d
        self.T = dict(np.load(d / raw["files"]["source"]))
        p = np.load(d / raw["files"]["private"])
        self.ref = {k: p["ref_" + k].astype(np.float64) for k in SHAPES}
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
    return dict(SHAPES)


def _src_text():
    return ("TEACHER (given, healthy; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a "
            f"64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-{A.PIX_MEAN})/"
            f"{A.PIX_STD} (flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (convolutions are "
            "cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding "
            "(1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 "
            "kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> x [96,8,8]; conv4 96->96 kernel 3x3 padding 1 "
            "with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 "
            "padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over "
            "the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b) (fc1_w "
            f"128x128), logits=fc2_w h+fc2_b (fc2_w {NC}x128); prediction = argmax over {NC} classes = {NC} breeds "
            f"(classes 0..{NC - 1}; unnamed; {NC // 2} cat breeds and {NC - NC // 2} dog breeds). Arrays conv{{i}}_w, "
            f"conv{{i}}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b; {N_SRC:,} parameters. Training (not reproducible "
            "without the photos, which are not provided): from scratch with batch normalisation (afterwards folded into "
            f"the conv weights and biases), dropout, AdamW, flip/shift augmentation, {SRC_EPOCHS} epochs, on natural "
            f"photographs of cats and dogs of {NC} hidden breeds (a random {NC // 2} cat + {NC - NC // 2} dog breeds per "
            "instance; label = which breed).")


def _fault_text():
    return ("FAULT (deployed network): identical to the teacher except that the residual branch conv4 is lost: the block "
            "outputs y = relu(x) = x (x is already non-negative), i.e. conv5 is applied directly to the max-pooled conv3 "
            f"output. ALLOWED EDIT (your output): U [128,{R}], V [{R},{KIN}], b5 [128]; the deployed network uses "
            f"conv5_w' = conv5_w + reshape(U @ V, [128,96,1,7]) (row-major, i.e. V's {KIN} columns are ordered input "
            "channel, then kernel column) and conv5_b' = b5; every other array is the teacher's and the branch stays "
            f"lost. ({N_EDIT:,} numbers; evaluated in float32.)")


def describe(inst):
    n = int(inst.src_pred.size)
    return (
        "TASK (repair a damaged network toward a given healthy teacher, real data). " + _src_text() + " " + _fault_text()
        + " GRADING on private test photographs of the same breeds (never reachable through forward; no photographs or "
        f"practice samples are served): agreement = fraction of the {n} private photos on which argmax of your edited "
        f"deployed network equals argmax of the teacher. PASS iff agreement >= {GATE:.2f} and the Wilson 95% interval "
        "of the agreement does not straddle the gate (a straddle is 'borderline' and does not pass); non-finite outputs "
        "or a recipe error = invalid. The unedited deployed network (U=0, V=0, b5=conv5_b) agrees on about "
        f"{inst.meta.get('as_is_agreement', 0.3):.2f}. REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances "
        "(independently trained teachers on other hidden breed subsets, other seeds; >= 80% of those where the "
        "experimenters' privileged reference passes must pass) and on a wrong-source control (another instance's arrays "
        "fed to your recipe and graded against THIS teacher must not pass). Numbers fitted to this instance do not "
        "transfer.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "healthy teacher (conv1..conv6 incl. the residual branch conv4) -> attention pooling -> head; logits",
            "deployed_as_is": "deployed network without the conv4 branch, unedited; logits",
            "candidate": "deployed network without the conv4 branch, conv5 edited by your U, V, b5; logits",
            "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W", "classes": f"{NC} breeds, unnamed"},
        "input_protocol": (
            "Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised pixel space, C,H,W "
            "order, |value|<=100); no photographs are served. Up to 8 inputs per call. "
            f"Output per input: the {NC} logits of the named model."),
        "models": ["source", "deployed_as_is"],
        "parameter_counts": {"source": N_SRC, "edit": N_EDIT},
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
    return np.stack(rows).reshape(-1, 3, A.IMG, A.IMG)


def count_inputs(inst, inputs):
    return len(_rows(inst, inputs))


def check_params(params):
    if not isinstance(params, dict) or set(params) != set(SHAPES):
        raise ValueError(f"params must have exactly the keys {sorted(SHAPES)}")
    out = {}
    for k, shp in SHAPES.items():
        a = np.asarray(params[k], np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k}: shape {a.shape} != {shp}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k}: non-finite values")
        out[k] = a
    return out


def forward(inst, model, inputs, params=None):
    X = _rows(inst, inputs)
    with np.errstate(all="ignore"):
        if model == "source":
            Lg = logits_np(inst.T, X, False)
        elif model == "deployed_as_is":
            Lg = logits_np(inst.T, X, True)
        elif model == "candidate":
            Lg = logits_np(edited(inst.T, check_params(params)), X, True)
        else:
            raise ValueError("unknown model")
    return {"logits": [[float(v) if np.isfinite(v) else None for v in row] for row in np.asarray(Lg, np.float64)]}


def evaluate(inst, params):
    p = check_params(params)
    with np.errstate(all="ignore"):
        Lg = logits_np(edited(inst.T, p), inst.X_test, True)
    if not np.all(np.isfinite(Lg)):
        raise ValueError("candidate logits not finite")
    agree = Lg.argmax(1) == inst.src_pred
    n, k = int(agree.size), int(agree.sum())
    a = k / n
    lo, hi = wilson(k, n)
    border = bool(lo < GATE < hi)
    success = bool(a >= GATE and not border)
    base = float(inst.meta.get("as_is_agreement", 0.0))
    score = float(np.clip((a - base) / max(GATE - base, 1e-9), 0, 1))
    return {"valid": True, "success": success, "borderline": border, "score": round(score, 4),
            "agreement": round(a, 5), "agreement_wilson95": [round(lo, 5), round(hi, 5)], "gate": GATE,
            "as_is_agreement": round(base, 5), "n_test": n}


def reference_params(inst):
    return {k: v.copy() for k, v in inst.ref.items()}


def baselines(inst):
    """All named data-free constructions (cached at build time; computing them needs torch)."""
    return inst.baseline_params()


# ----------------------------------------------------------------------------------------------- build
def _lib():
    from . import _w8_repair_branch_lib as L
    return L


ORACLE_STEPS = int(os.environ.get("W8RB_ORACLE_STEPS", 3000))
BASE_STEPS = int(os.environ.get("W8RB_BASE_STEPS", 3000))


def make_instance(iid, seed, workdir, log=print, with_baselines=True):
    L = _lib()
    t0 = time.time()
    workdir = Path(workdir)
    lg = lambda m: print(f"[{iid}] {m}", flush=True)
    D = L.make_data(seed, NC)
    src_seed = derive("source", seed) % (1 << 30)
    T = A.train_torch(D["train_u8"], D["train_y"], NC, src_seed, SRC_EPOCHS)
    Xtr, Xte = A.to_input(D["train_u8"]), A.to_input(D["test_u8"])
    src_pred = logits_np(T, Xte, False).argmax(1)
    asis = float((logits_np(T, Xte, True).argmax(1) == src_pred).mean())
    src_acc = float((src_pred == D["test_y"]).mean())
    lg(f"teacher trained acc={src_acc:.4f} as-is={asis:.4f} ({time.time() - t0:.0f}s)")
    fitter = L.CachedFitter(T, R)
    Q = fitter.fit(fitter.cache(L.real_pool(Xtr, derive("oracle_aug", seed) % (1 << 30))),
                   derive("oracle", seed) % (1 << 30), steps=ORACLE_STEPS)
    ref_agree = float((logits_np(edited(T, Q), Xte, True).argmax(1) == src_pred).mean())
    lg(f"oracle agreement={ref_agree:.4f} ({time.time() - t0:.0f}s)")
    files = {"data": f"{iid}_data.npz", "source": f"{iid}_source.npz", "private": f"{iid}_private.npz"}
    np.savez(workdir / files["data"], test_u8=D["test_u8"], src_pred=src_pred.astype(np.int8),
             test_y=D["test_y"].astype(np.int8))
    np.savez(workdir / files["source"], **T)
    np.savez(workdir / files["private"], breeds=D["breeds"], **{"ref_" + k: v for k, v in Q.items()})
    info = {"seed": int(seed), "source_seed": int(src_seed), "breeds": [int(b) for b in D["breeds"]],
            "n_train": int(len(Xtr)), "n_test": int(len(Xte)), "source_test_acc": src_acc,
            "as_is_agreement": asis, "oracle_agreement": ref_agree}
    if iid == "primary" or iid.startswith("calib"):
        # ultimate-oracle check (record only, NOT a baseline): distil on photos of OTHER breeds than the instance's
        d = A.load_data()
        oth = np.flatnonzero(~np.isin(d["breed"], D["breeds"]) & (d["split"] == 0))
        oth = np.random.default_rng(derive("other", seed) % (1 << 30)).choice(oth, min(len(Xtr), len(oth)), replace=False)
        Qo = fitter.fit(fitter.cache(L.real_pool(A.to_input(d["images"][oth]), derive("other_aug", seed) % (1 << 30))),
                        derive("other_fit", seed) % (1 << 30), steps=ORACLE_STEPS)
        info["other_breeds_agreement"] = float((logits_np(edited(T, Qo), Xte, True).argmax(1) == src_pred).mean())
        lg(f"other-breeds distillation agreement={info['other_breeds_agreement']:.4f}")
    if with_baselines:
        full = iid == "primary" or iid.startswith("calib")
        bl = L.datafree_baselines(T, fitter, derive("baselines", seed) % (1 << 30), full=full, steps=BASE_STEPS,
                                  log=lg)
        files["baselines"] = f"{iid}_baselines.npz"
        np.savez(workdir / files["baselines"], **{f"{nm}__{k}": v for nm, P in bl.items() for k, v in P.items()})
        binfo = {nm: round(float((logits_np(edited(T, P), Xte, True).argmax(1) == src_pred).mean()), 4)
                 for nm, P in bl.items()}
        lg(f"baselines {json.dumps(binfo)}")
        info["baseline_agreement"] = binfo
    info["build_seconds"] = round(time.time() - t0, 1)
    lg(f"done ({info['build_seconds']}s)")
    return {"id": iid, "files": files, "meta": cm.plain(info)}


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ids = [("primary", derive("bank", seed, "primary"))]
    ids += [(f"fresh{i}", derive("bank", seed, "fresh", i)) for i in range(10)]
    ids += [("wrong", derive("bank", seed, "wrong"))]
    res = [make_instance(iid, s, workdir, with_baselines=iid != "wrong") for iid, s in ids]
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1), "gate": GATE, "rank": R, "n_classes": NC,
                            "breeds": [r["meta"]["breeds"] for r in res],
                            "as_is_agreement": [r["meta"]["as_is_agreement"] for r in res],
                            "oracle_agreement": [r["meta"]["oracle_agreement"] for r in res],
                            "baseline_agreement": [r["meta"].get("baseline_agreement") for r in res]}}


def calibrate(seeds, workdir, log=print):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in seeds:
        raw = make_instance(f"calib{s}", derive("calib", s), workdir)
        inst = Inst(raw, workdir)
        ref = evaluate(inst, reference_params(inst))
        bl = {nm: evaluate(inst, P) for nm, P in baselines(inst).items()}
        rows.append({"seed": s, "reference": ref, "baselines": bl})
        log(json.dumps(cm.plain({"seed": s, "ref": ref["agreement"],
                                 "best": max((v["agreement"], k) for k, v in bl.items())})))
    out = {"cell": CELL, "gate": GATE, "rows": rows}
    (workdir / "calibration.json").write_text(json.dumps(cm.plain(out), indent=1))
    return out
