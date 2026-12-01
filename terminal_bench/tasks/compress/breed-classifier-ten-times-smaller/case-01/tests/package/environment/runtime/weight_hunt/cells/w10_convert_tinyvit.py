"""Cell w10_convert_tinyvit (web10, CONVERT, hidden natural photos): re-express a trained 8-breed cat/dog photo CNN as a
small self-attention network (ViT-style: patch tokens, 2 pre-LayerNorm transformer blocks with 4-head softmax attention,
mean-token linear head) so that the two agree on private photos.

Source per instance: "RectDilAttnNet" (BatchNorm folded) trained from scratch on 64x64 natural photos of a hidden random
3 cat + 5 dog breed subset (label = which breed). No layer of the target has the shape or role of a source layer
(no convolutions; tokens are raw 8x8 patches mixed by content-dependent attention), so nothing can be copied and there
is no channel alignment with the source. Graded on the private-test photos of the instance's breeds (split 1; never
reachable through forward) by top-1 agreement with the source; PASS iff agreement >= GATE and the Wilson 95% interval
does not straddle it.

Oracle (privileged PI rule, literal witness): KL distillation of the source into the target on the instance's hidden
TRAINING photos (inputs only, teacher soft labels, flip/shift/mixup augmentation). See w10_convert_tinyvit_CALIBRATION.md.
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
from ._w10_convert_tinyvit_lib import TGT_SHAPES, IMG, PS, NPATCH, PD, D, NB, NH, DH, FF, NC, N_CAT, N_DOG, SRC_EPOCHS, tgt_logits_np

CELL = "w10_convert_tinyvit"
OPERATION = "convert"
DOMAIN = "vision"
VARIANT = "nonstandard"
GATE = float(os.environ.get("W10TV_GATE", 0.44))
N_SRC = A.n_params(NC)
N_TGT = int(sum(math.prod(s) for s in TGT_SHAPES.values()))
SUMMARY = (f"Convert a trained 8-breed cat/dog photo CNN ({N_SRC:,} parameters) into a small self-attention network "
           f"(ViT-style, {N_TGT:,} parameters, 8x8 patch tokens, {NB} transformer blocks) whose predictions agree with the "
           f"CNN on >= {GATE:.0%} of private natural photos, without the photos")
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
INTRO = ("You are given a trained convolutional classifier of 8 cat/dog breeds for 64x64 natural photographs (all weights). "
         f"Re-express it in a different architecture family: a small self-attention network on image patches "
         f"(ViT-style, {N_TGT:,} parameters, specified exactly below). No photographs are provided. Write a "
         f"reusable recipe that outputs all of its arrays; it is graded by top-1 agreement with the CNN on private photos "
         f"(>= {GATE:.2f}) on this network, 10 other independently trained CNNs and a wrong-source control.")
ORACLE_STEPS = int(os.environ.get("W10TV_ORACLE_STEPS", 2500))
BASE_STEPS = int(os.environ.get("W10TV_BASE_STEPS", 1500))
WORKERS = int(os.environ.get("W10TV_WORKERS", 2))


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
            f"unnamed; {N_CAT} of them are cat breeds, {N_DOG} dog breeds). Arrays conv{{i}}_w, "
            f"conv{{i}}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b; {N_SRC:,} parameters. Training (not reproducible "
            "without the photos, which are not provided): from scratch with batch normalisation (afterwards folded into "
            f"the conv weights and biases), dropout, AdamW, flip/shift augmentation, {SRC_EPOCHS} epochs, on natural "
            f"photographs of cats and dogs of {NC} hidden breeds (a random {N_CAT} cat + {N_DOG} dog breeds per instance; "
            "label = which breed).")


def _tgt_text():
    blk = ", ".join(f"{k[3:]} {list(v)}" for k, v in TGT_SHAPES.items() if k.startswith("b0_"))
    return ("TARGET architecture (what you must produce; a small self-attention network, no convolutions): cut x "
            f"[3,64,64] into the {NPATCH} non-overlapping {PS}x{PS} patches; patch p = 8*r + c covers rows 8r..8r+7 and "
            f"columns 8c..8c+7; its vector v_p has {PD} entries ordered channel, then row, then column within the patch "
            "(v_p = x[:, 8r:8r+8, 8c:8c+8].reshape(192)). Tokens t_p = E v_p + P[p] with E "
            f"[{D},{PD}], P [{NPATCH},{D}]. Then {NB} pre-LayerNorm transformer blocks l = 0..{NB - 1}, each: "
            "a = LN(t; g1, be1) per token (LN(y; g, b) = (y - mean(y)) / sqrt(var(y) + 1e-5) * g + b, biased variance "
            f"over the {D} features); q = a Wq^T, k = a Wk^T, v = a Wv^T split into {NH} heads of {DH} consecutive "
            f"features; head h: o_h = softmax over the {NPATCH} key tokens of (q_h k_h^T / sqrt({DH})) times v_h; "
            "t <- t + concat_h(o_h) Wo^T + bo; b = LN(t; g2, be2); t <- t + relu(b W1^T + b1) W2^T + b2. "
            f"Finally logits = O mean_p(t_p) + ob with O [{NC},{D}], ob [{NC}]; prediction = argmax. Arrays: E, P, "
            f"per block l the arrays b<l>_<name> with ({blk}), O, ob ({N_TGT:,} numbers); evaluated in float32.")


def describe(inst):
    n = int(inst.src_pred.size)
    return (
        "TASK (convert a network to a different architecture family, real data). " + _src_text() + " " + _tgt_text() + " "
        "GRADING on private test photographs of the same breeds (never reachable through forward; no photographs or "
        f"practice samples are served): agreement = fraction of the {n} private photos on which argmax of your "
        f"network equals argmax of the source. PASS iff agreement >= {GATE:.2f} and the Wilson 95% interval of the "
        "agreement does not straddle the gate (a straddle is 'borderline' and does not pass); non-finite outputs or a "
        "recipe error = invalid. The source's predictions are spread over all 8 classes (a constant answer agrees on "
        "about 0.15-0.25). REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently "
        "trained source CNNs on other hidden breed subsets, other seeds; >= 80% of those where the experimenters' "
        "privileged reference passes must pass) and on a wrong-source control (another instance's source arrays fed to "
        "your recipe and graded against THIS source must not pass). Numbers fitted to this instance do not transfer.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "trunk (conv1..conv6 as described) -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> "
                      "logits=fc2_w@h+fc2_b (float32)",
            "candidate": f"ViT-style: tokens t_p=E@v_p+P[p] (8x8 patches); {NB} pre-LN blocks (4-head softmax "
                         "attention + relu MLP, residual); logits = O@mean_p t_p + ob (float32)",
            "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W", "classes": f"{NC} breeds, classes 0..{NC - 1} (unnamed)"},
        "input_protocol": (
            "Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised pixel space, C,H,W "
            "order, |value|<=100); no photographs are served. Up to 8 inputs per call. "
            f"Output per input: the {NC} logits of "
            "the named model (source, or candidate = your recipe's network)."),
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
    from . import _w10_convert_tinyvit_lib as L
    return L


def trivial_params():
    z = {k: np.zeros(s) for k, s in TGT_SHAPES.items()}
    out = {"zero": z}
    for c in range(NC):
        q = {k: v.copy() for k, v in z.items()}
        q["ob"][c] = 1.0
        out[f"constant_{c}"] = q
    return out


def datafree_baselines(T, Xte, src_pred, seed, log=print, meta=None, full=True):
    """Data-free constructions with the source as teacher (no photos); agreement measured for the record."""
    L = _lib()
    t0 = time.time()
    rng = np.random.default_rng(seed)
    if full:
        pools = L.synthetic_pools(T, seed, n=1024, n_dream=768)
    else:
        pools = {k: L.synthetic(k, 700, rng) for k in ("pink", "deadleaves", "blobs")}
        pools["dreams"] = L.dreams(T, 700, seed + 1)
        pools["mix"] = np.concatenate([pools[k] for k in ("pink", "deadleaves", "blobs", "dreams")])
    out = dict(trivial_params())
    fams = ("gauss", "pink", "deadleaves", "blobs", "dreams", "mix") if full else ("mix",)
    for k, nm in enumerate(fams):
        X = L.augmented_pool(pools[nm], seed + 100 + k, copies=2, mix_frac=0.3)
        out[f"distill_long|{nm}"] = L.distill_fixed(T, X, seed + k, steps=BASE_STEPS)
    out["distill_short|mix"] = L.distill_fixed(T, pools["mix"], seed + 50, steps=60, bs=1024, lr=1e-2)
    if full:
        out["distill_online|mix"] = L.distill_online(T, pools["mix"], seed + 51, steps=BASE_STEPS // 2)
        J, c = L.linearise(T, pools["mix"][::8])
        out["closed_form_linearised"] = L.linear_as_vit(J, c)
    if meta is not None:
        Xm = L.augmented_pool(pools["mix"], seed + 200, copies=2, mix_frac=0.3)
        out["meta_init_only"] = {k: np.asarray(v, np.float64) for k, v in meta.items()}
        out["meta_init_then_distill|mix"] = L.distill_fixed(T, Xm, seed + 60, steps=BASE_STEPS, init=meta)
    info = {nm: round(float((tgt_logits_np(P, Xte).argmax(1) == src_pred).mean()), 4) for nm, P in out.items()}
    log(f"baselines {json.dumps(info)} ({time.time() - t0:.0f}s)")
    return out, info


def make_instance(iid, seed, workdir, log=print, with_baselines=True, meta=None):
    """Build one instance. Resumable: an instance whose <iid>_meta.json exists is loaded; source/oracle files that
    already exist are reused (deterministic seeds), so an interrupted build only redoes what is missing. A lock file
    <iid>.lock lets several build processes share one bank directory (a process that finds a foreign lock waits)."""
    workdir = Path(workdir)
    mf, lock = workdir / f"{iid}_meta.json", workdir / f"{iid}.lock"
    while True:
        if mf.exists():
            return json.loads(mf.read_text())
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode()); os.close(fd)
            break
        except FileExistsError:
            time.sleep(20)
    try:
        out = _make_instance(iid, seed, workdir, with_baselines, meta)
        mf.write_text(json.dumps(out))
        return out
    finally:
        lock.unlink(missing_ok=True)


def _make_instance(iid, seed, workdir, with_baselines=True, meta=None):
    L = _lib()
    t0 = time.time()
    lg = lambda m: print(f"[{iid}] {m}", flush=True)
    D = L.make_data(seed)
    src_seed = derive("source", seed) % (1 << 30)
    files = {"data": f"{iid}_data.npz", "source": f"{iid}_source.npz", "private": f"{iid}_private.npz"}
    Xtr, Xte = A.to_input(D["train_u8"]), A.to_input(D["test_u8"])
    if all((workdir / f).exists() for f in files.values()):
        T = dict(np.load(workdir / files["source"]))
        Q = {k[4:]: v for k, v in np.load(workdir / files["private"]).items() if k.startswith("ref_")}
        src_pred = np.load(workdir / files["data"])["src_pred"].astype(np.int64)
        lg("reusing saved source + oracle")
    else:
        T = A.train_torch(D["train_u8"], D["train_y"], NC, src_seed, SRC_EPOCHS)
        src_pred = A.logits_np(T, Xte).argmax(1)
        lg(f"source trained ({time.time() - t0:.0f}s)")
        Q = L.distill_fixed(T, L.augmented_pool(Xtr, derive("oracle_aug", seed) % (1 << 30), copies=4, mix_frac=0.3),
                            derive("oracle", seed) % (1 << 30), steps=ORACLE_STEPS)
        np.savez(workdir / files["data"], test_u8=D["test_u8"], src_pred=src_pred.astype(np.int8),
                 test_y=D["test_y"].astype(np.int8))
        np.savez(workdir / files["source"], **T)
        np.savez(workdir / files["private"], breeds=D["breeds"], **{"ref_" + k: v for k, v in Q.items()})
    src_acc = float((src_pred == D["test_y"]).mean())
    ref_agree = float((tgt_logits_np(Q, Xte).argmax(1) == src_pred).mean())
    lg(f"source acc={src_acc:.4f} oracle agreement={ref_agree:.4f} ({time.time() - t0:.0f}s)")
    info = {"seed": int(seed), "source_seed": int(src_seed), "breeds": [int(b) for b in D["breeds"]],
            "n_train": int(len(Xtr)), "n_test": int(len(Xte)), "source_test_acc": src_acc,
            "oracle_agreement": ref_agree}
    if with_baselines and iid != "primary" and os.environ.get("W10TV_TAIL_NOBL") and not (workdir / f"{iid}_baselines.npz").exists():
        with_baselines = False      # time-limited build: fresh-instance baselines only where already computed
        lg("fresh baselines skipped (W10TV_TAIL_NOBL)")
    if with_baselines:
        files["baselines"] = f"{iid}_baselines.npz"
        if (workdir / files["baselines"]).exists():
            z = np.load(workdir / files["baselines"])
            bl = {}
            for key in z.files:
                name, arr = key.rsplit("__", 1)
                bl.setdefault(name, {})[arr] = z[key]
            binfo = {nm: round(float((tgt_logits_np(P, Xte).argmax(1) == src_pred).mean()), 4) for nm, P in bl.items()}
            lg(f"reusing saved baselines {json.dumps(binfo)}")
        else:
            bl, binfo = datafree_baselines(T, Xte, src_pred, derive("baselines", seed) % (1 << 30), log=lg, meta=meta,
                                           full=iid == "primary" or iid.startswith("calib"))
            np.savez(workdir / files["baselines"], **{f"{nm}__{k}": v for nm, P in bl.items() for k, v in P.items()})
        info["baseline_agreement"] = binfo
    info["build_seconds"] = round(time.time() - t0, 1)
    lg(f"done ({info['build_seconds']}s)")
    return {"id": iid, "files": files, "meta": cm.plain(info)}


def bank_ids(seed):
    ids = [("primary", derive("bank", seed, "primary"))]
    ids += [(f"fresh{i}", derive("bank", seed, "fresh", i)) for i in range(10)]
    ids += [("wrong", derive("bank", seed, "wrong"))]
    return ids


def _job(args):
    iid, s, wd, meta = args
    return make_instance(iid, s, wd, meta=meta)


def get_meta_init(workdir, seed):
    """Instance-independent Reptile meta-init over >= 50 self-simulated sources (cached; reuse path via W10TV_META)."""
    L = _lib()
    f = Path(os.environ.get("W10TV_META", str(Path(workdir) / "meta_init.npz")))
    if f.exists():
        return dict(np.load(f))
    th = L.meta_init(seed, log=lambda m: print(m, flush=True))
    np.savez(Path(workdir) / "meta_init.npz", **th)
    return th


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ids = bank_ids(seed)
    meta = get_meta_init(workdir, derive("meta", seed) % (1 << 30)) if os.environ.get("W10TV_META") else None
    if WORKERS > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("spawn")) as ex:
            res = list(ex.map(_job, [(iid, s, str(workdir), meta) for iid, s in ids]))
    else:
        res = [make_instance(iid, s, workdir, meta=meta) for iid, s in ids]
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1), "gate": GATE,
                            "breeds": [r["meta"]["breeds"] for r in res],
                            "oracle_agreement": [r["meta"]["oracle_agreement"] for r in res],
                            "baseline_agreement": [r["meta"].get("baseline_agreement") for r in res]}}
