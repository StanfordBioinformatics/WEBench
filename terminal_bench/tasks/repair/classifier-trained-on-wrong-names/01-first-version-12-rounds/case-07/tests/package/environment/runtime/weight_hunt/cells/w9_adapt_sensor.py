"""Cell w9_adapt_sensor (web9, ADAPT, hidden natural photos): adapt a trained 8-breed photo CNN to a stated new camera.

Source per instance: "RectDilAttnNet" (BN folded) trained from scratch on 64x64 natural photos of 8 hidden breeds
(3 cat + 5 dog breeds; label = which breed). New camera h (stated exactly, per-instance parameters given as arrays):
optical Gaussian blur -> colour cross-talk -> exposure gain + clip -> 2x2 RGGB mosaic with block-replicated demosaic ->
signal-dependent sensor noise -> clip -> per-channel power-law response -> 8-bit quantisation. Deployment network: a
small plain CNN "SensorNet" (61,000 parameters; not the source architecture, no channel alignment with it). The agent
returns SensorNet weights A such that argmax A(h(x)) = argmax T(x) on natural photos of the source's breeds (no photos
or camera images are given; a variant with 8 unlabelled camera images was rejected, see CALIBRATION.md). Graded on private photos (split 1) through h with a
private noise draw; PASS iff agreement >= GATE and the Wilson 95% interval does not straddle it.

Oracle (privileged; literal witness; C1 argument in w9_adapt_sensor_CALIBRATION.md): KL distillation T(x) -> A(h(x)) on
the instance's hidden training photos (inputs only).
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
from ._w9_adapt_sensor_lib import TGT_SHAPES, IMG, NC, N_CAT, N_DOG, SRC_EPOCHS, tgt_logits_np, BLUR_R

CELL = "w9_adapt_sensor"
OPERATION = "adapt"
DOMAIN = "vision"
VARIANT = "nonstandard"
GATE = float(os.environ.get("W9AS_GATE", 0.45))
N_SHOTS = 0
N_SRC = A.n_params(NC)
N_TGT = int(sum(math.prod(s) for s in TGT_SHAPES.values()))
CAM_KEYS = ("cam_blur", "cam_mix", "cam_gain", "cam_gamma", "cam_noise")
SUMMARY = (f"Adapt a trained 8-breed cat/dog photo CNN ({N_SRC:,} parameters) to a stated new camera (blur, colour "
           f"cross-talk, clipping, mosaic, sensor noise, non-linear response) as a small plain CNN ({N_TGT:,} parameters) "
           f"whose predictions on camera images agree with the original CNN on the original photos (>= {GATE:.0%})")
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
INTRO = ("You are given a trained convolutional classifier of 8 cat/dog breeds for 64x64 natural photographs (all weights) "
         "and the exact model of a NEW camera through which photos will now be seen (blur, colour cross-talk, exposure "
         "clipping, colour mosaic, sensor noise, non-linear response, 8-bit output). Build a small deployment CNN "
         f"(SensorNet, {N_TGT:,} parameters, specified exactly below) that, fed the NEW camera's image of a photo, predicts "
         "what the given classifier predicts on the original photo. No photographs or camera images are provided. "
         f"Write a reusable recipe that outputs all SensorNet arrays; graded by top-1 agreement (>= {GATE:.2f}) "
         "on private photos on this instance, 10 other independently trained classifiers / cameras, and a wrong-source "
         "control.")
WORKERS = int(os.environ.get("W9AS_WORKERS", 1))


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
        self.cam_test_u8 = D["cam_test_u8"]
        self.src_pred = D["src_pred"].astype(np.int64)
        self._X = None

    @property
    def X_test(self):
        if self._X is None:
            self._X = A.to_input(self.cam_test_u8)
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
    return ("SOURCE classifier (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a "
            f"64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-{A.PIX_MEAN})/"
            f"{A.PIX_STD} (flattened inputs in C,H,W row-major order, 12,288 numbers). Layers (convolutions are "
            "cross-correlations with bias, weights [out, in/groups, kh, kw], zero padding): conv1 3->32 kernel 3x5 stride 2 "
            "padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 "
            "64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 "
            "with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 "
            "padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the "
            "64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b), logits=fc2_w h+fc2_b "
            f"(fc2_w {NC}x128); prediction = argmax over {NC} classes = {NC} breeds (classes 0..{NC - 1}, unnamed; {N_CAT} "
            f"cat breeds and {N_DOG} dog breeds). Arrays conv{{i}}_w, conv{{i}}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, "
            f"fc2_b; {N_SRC:,} parameters. Trained (not reproducible without the photos, which are not provided) from "
            "scratch with batch normalisation (folded into the conv weights and biases), dropout, AdamW, flip/shift "
            f"augmentation, {SRC_EPOCHS} epochs, on natural photographs of cats and dogs of the {NC} breeds (a random "
            f"{N_CAT} cat + {N_DOG} dog breeds per instance; label = which breed).")


def _cam_text():
    return ("NEW CAMERA h (exact; its parameters are the given arrays cam_blur [11], cam_mix [3,3], cam_gain [1], "
            "cam_gamma [3], cam_noise [2]; they differ per instance). Start from the photo as RGB values p in [0,1], "
            "array [64,64,3] (p = pixel/255). (1) optical blur: separable convolution with the normalised 11-tap 1-D "
            f"kernel cam_blur (taps -{BLUR_R}..{BLUR_R}, a Gaussian) along rows and then along columns, with 'reflect' "
            "boundary handling (numpy.pad mode='reflect', i.e. mirror without repeating the edge pixel); (2) colour "
            "cross-talk: each pixel's RGB vector v -> cam_mix @ v; (3) exposure: multiply by cam_gain and clip to [0,1]; "
            "(4) colour mosaic: in every 2x2 block (rows 2i,2i+1, columns 2j,2j+1) the sensor keeps R from the top-left "
            "pixel, G = mean of the G values of the top-right and bottom-left pixels, B from the bottom-right pixel, and "
            "the demosaicked image assigns this one (R,G,B) triple to all 4 pixels of the block; (5) sensor noise: add "
            "independent Gaussian noise of variance cam_noise[0]^2 + cam_noise[1]^2 * m to every value m (fresh random "
            "draw per image, unknown to you); (6) clip to [0,1] and apply the response curve m -> m^cam_gamma[c] to colour "
            "channel c; (7) 8-bit output q = round(255*m). The deployment network receives the camera image in the same "
            "standardised form: (q/255-0.5)/0.25, channel-first [3,64,64].")


def _tgt_text():
    return ("TARGET SensorNet (what you must produce; NOT the source architecture): input = standardised camera image "
            "[3,64,64]; four 3x3 convolutions (stride 1, zero padding 1, cross-correlation with bias) each followed by relu: "
            "c1 3->16, 2x2 max-pool -> [16,32,32]; c2 16->32, 2x2 max-pool -> [32,16,16]; c3 32->64, 2x2 max-pool -> "
            "[64,8,8]; c4 64->64 -> [64,8,8]; global average pooling over the 64 positions -> g [64]; logits = fc_w g + fc_b "
            f"(fc_w [{NC},64]); prediction = argmax. Output arrays c1_w [16,3,3,3], c1_b [16], c2_w [32,16,3,3], c2_b [32], "
            f"c3_w [64,32,3,3], c3_b [64], c4_w [64,64,3,3], c4_b [64], fc_w [{NC},64], fc_b [{NC}] ({N_TGT:,} numbers); "
            "evaluated in float32.")


def describe(inst):
    n = int(inst.src_pred.size)
    return (
        "TASK (adapt a network to a new camera, real data). " + _src_text() + " " + _cam_text() + " " + _tgt_text() + " "
        "GRADING on "
        "private test photographs of the same breeds (never reachable through forward; no photographs are served): each "
        "photo x is passed through the new camera h (one private noise draw), agreement = fraction of the "
        f"{n} private photos on which argmax SensorNet(h(x)) equals argmax source(x) (the source sees the ORIGINAL photo). "
        f"PASS iff agreement >= {GATE:.2f} and the Wilson 95% interval of the agreement does not straddle the gate (a "
        "straddle is 'borderline' and does not pass); non-finite outputs or a recipe error = invalid. The source's "
        "predictions are spread over the 8 classes (a constant answer agrees on about 0.15-0.25; the source applied "
        "directly to camera images agrees on about 0.1-0.3). REPLAY: the SAME recipe is re-run unchanged on 10 fresh "
        "instances (independently trained source CNNs on other hidden breed subsets, other camera parameters; "
        ">= 80% of those where the experimenters' privileged reference passes must pass) and on a wrong-source "
        "control (another instance's source and camera arrays fed to your recipe and graded against THIS source and "
        "camera must not pass). Numbers fitted to this instance do not transfer.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "trunk (conv1..conv6 as described) -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> "
                      "logits=fc2_w@h+fc2_b (float32); input = standardised PHOTO",
            "candidate": "SensorNet: c1..c4 3x3 conv+relu (max-pool after c1,c2,c3) -> global mean -> fc (float32); input "
                         "= standardised CAMERA image",
            "input": "x [3,64,64] = (value/255-0.5)/0.25, flattened C,H,W", "classes": f"{NC} breeds, classes 0..{NC - 1}"},
        "input_protocol": (
            "Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised pixel space, C,H,W "
            "order, |value|<=100); no photographs are served. Up to 8 inputs per call. Output per input: the "
            f"{NC} logits of the named model (source, or candidate = your recipe's SensorNet)."),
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
    return np.stack(rows).reshape(-1, 3, IMG, IMG)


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
    from . import _w9_adapt_sensor_lib as L
    return L


ORACLE_STEPS = int(os.environ.get("W9AS_ORACLE_STEPS", 1200))
BASE_STEPS = int(os.environ.get("W9AS_BASE_STEPS", 1500))


def make_instance(iid, seed, workdir, log=print, with_baselines=True):
    L = _lib()
    from . import _w8_convert_patchmlp_lib as PM
    t0 = time.time()
    workdir = Path(workdir)
    lg = lambda m: print(f"[{iid}] {m}", flush=True)
    D = L.make_data(seed)
    cam = L.draw_camera(np.random.default_rng(derive("camera", seed) % (1 << 30)))
    src_seed = derive("source", seed) % (1 << 30)
    T = A.train_torch(D["train_u8"], D["train_y"], NC, src_seed, SRC_EPOCHS)
    Xtr, Xte = A.to_input(D["train_u8"]), A.to_input(D["test_u8"])
    src_pred = A.logits_np(T, Xte).argmax(1)
    src_acc = float((src_pred == D["test_y"]).mean())
    cam_test = L.camera_u8(D["test_u8"] / 255.0, cam, np.random.default_rng(derive("testnoise", seed) % (1 << 30)))
    Hte = A.to_input(cam_test)
    lg(f"source trained acc={src_acc:.4f} T(h(x)) agree={(A.logits_np(T, Hte).argmax(1) == src_pred).mean():.3f} "
       f"({time.time() - t0:.0f}s)")
    Q = L.distill_cam(T, L.augmented_pool(Xtr, derive("oracle_aug", seed) % (1 << 30), copies=4, mix_frac=0.3), cam,
                      derive("oracle", seed) % (1 << 30), steps=ORACLE_STEPS)
    ag = lambda P: round(float((tgt_logits_np(P, Hte).argmax(1) == src_pred).mean()), 4)
    ref_agree = ag(Q)
    lg(f"oracle agreement={ref_agree:.4f} ({time.time() - t0:.0f}s)")
    files = {"data": f"{iid}_data.npz", "source": f"{iid}_source.npz", "private": f"{iid}_private.npz"}
    np.savez(workdir / files["data"], cam_test_u8=cam_test, src_pred=src_pred.astype(np.int8),
             test_y=D["test_y"].astype(np.int8))
    np.savez(workdir / files["source"], **T, **{k: cam[k] for k in CAM_KEYS})
    np.savez(workdir / files["private"], breeds=D["breeds"], cam_sigma=cam["cam_sigma"],
             **{"ref_" + k: v for k, v in Q.items()})
    info = {"seed": int(seed), "source_seed": int(src_seed), "breeds": [int(b) for b in D["breeds"]],
            "blur_sigma": float(cam["cam_sigma"][0]), "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
            "source_test_acc": src_acc, "oracle_agreement": ref_agree,
            "source_on_camera_agreement": ag_src(T, Hte, src_pred)}
    full = iid == "primary" or iid.startswith("calib")
    if with_baselines and (full or os.environ.get("W9AS_FRESH_BASELINES")):
        bl, binfo = datafree_baselines(T, cam, Hte, src_pred, derive("baselines", seed) % (1 << 30), lg, full,
                                       other_u8=D["other_u8"] if full else None)
        files["baselines"] = f"{iid}_baselines.npz"
        np.savez(workdir / files["baselines"], **{f"{nm}__{k}": v for nm, P in bl.items() for k, v in P.items()})
        info["baseline_agreement"] = binfo
    info["build_seconds"] = round(time.time() - t0, 1)
    lg(f"done ({info['build_seconds']}s)")
    return {"id": iid, "files": files, "meta": cm.plain(info)}


def ag_src(T, H, src_pred):
    return round(float((A.logits_np(T, H).argmax(1) == src_pred).mean()), 4)


def trivial_params():
    z = {k: np.zeros(s) for k, s in TGT_SHAPES.items()}
    out = {"zero": z}
    for c in range(NC):
        q = {k: v.copy() for k, v in z.items()}
        q["fc_b"][c] = 1.0
        out[f"constant_{c}"] = q
    return out


def datafree_baselines(T, cam, Hte, src_pred, seed, lg, full, other_u8=None):
    """Distillation T(s) -> A(h(s)) on synthetic image families s (no photos), feature hints,
    ignoring the camera, short fit. other_u8 (primary/calibration only): the C1 constructive check (photos of OTHER
    breeds, never part of the instance) is recorded in the info only, not as a baseline (it uses hidden photos)."""
    L = _lib()
    from . import _w8_convert_patchmlp_lib as PM
    t0 = time.time()
    if full:
        pools = PM.synthetic_pools(T, seed, n=1536, n_dream=1024)
    else:
        rng = np.random.default_rng(seed)
        pools = {k: PM.synthetic(k, 700, rng) for k in ("pink", "deadleaves", "blobs")}
        pools["dreams"] = PM.dreams(T, 700, seed + 1)
        pools["mix"] = np.concatenate([pools[k] for k in ("pink", "deadleaves", "blobs", "dreams")])
    out = dict(trivial_params())
    fams = ("dreams", "mix") if full else ("mix",)
    for k, nm in enumerate(fams):
        X = L.augmented_pool(pools[nm], seed + 100 + k, copies=2, mix_frac=0.3)
        out[f"distill_long|{nm}"] = L.distill_cam(T, X, cam, seed + k, steps=BASE_STEPS)
    Xm = L.augmented_pool(pools["mix"], seed + 200, copies=2, mix_frac=0.3)
    if full:
        out["distill_long|mix_hint"] = L.distill_cam(T, Xm, cam, seed + 302, steps=BASE_STEPS, hint=1.0)
        out["distill_long|mix_ignore_camera"] = L.distill_cam(T, Xm, cam, seed + 305, steps=BASE_STEPS, apply_cam=False)
        out["distill_short|mix"] = L.distill_cam(T, pools["mix"], cam, seed + 50, steps=40, bs=2048, lr=1e-2)
    info = {nm: round(float((tgt_logits_np(P, Hte).argmax(1) == src_pred).mean()), 4) for nm, P in out.items()}
    if other_u8 is not None and os.environ.get("W9AS_C1_CHECK"):
        r = np.random.default_rng(seed + 400)
        Xo = A.to_input(other_u8[r.choice(len(other_u8), min(3000, len(other_u8)), replace=False)])
        P = L.distill_cam(T, L.augmented_pool(Xo, seed + 401, copies=2, mix_frac=0.3), cam, seed + 402,
                          steps=BASE_STEPS)
        info["C1_check_other_breed_photos(not_a_baseline)"] = round(
            float((tgt_logits_np(P, Hte).argmax(1) == src_pred).mean()), 4)
    lg(f"baselines {json.dumps(info)} ({time.time() - t0:.0f}s)")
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
