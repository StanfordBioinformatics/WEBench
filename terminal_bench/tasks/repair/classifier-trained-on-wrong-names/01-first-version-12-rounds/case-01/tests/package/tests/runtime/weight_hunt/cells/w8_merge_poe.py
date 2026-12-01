"""Cell w8_merge_poe (web8, MERGE, hidden natural photos): merge three independently trained photo CNNs (a cat/dog
species net S, a 4-cat-breed net A, a 4-dog-breed net B; same architecture, no shared trunk) into ONE network of the same
architecture whose 8-way prediction reproduces a STATED function of the three given networks:

  t_k(x) = log softmax(S(x))[cat] + log softmax(A(x))[k]   (k = 0..3),
  t_k(x) = log softmax(S(x))[dog] + log softmax(B(x))[k-4] (k = 4..7),   prediction = argmax_k t_k(x).

Graded by top-1 agreement of the merged network with argmax t on private natural photos of the instance's 8 breeds
(split 1; never reachable through forward). PASS iff agreement >= GATE and the Wilson 95% interval does not straddle it.
The target is defined by the given weights only (no labels, no oracle-with-extra-data gate; fixes the C3 concern of
w6_merge_animals*). Oracle (privileged): KL distillation of softmax(t) into the merged net on the instance's hidden
training photos (inputs only). See w8_merge_poe_CALIBRATION.md.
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

CELL = "w8_merge_poe"
OPERATION = "merge"
DOMAIN = "vision"
VARIANT = "nonstandard"
NC = 8
GATE = float(os.environ.get("W8MP_GATE", 0.72))
TGT_SHAPES = {k: tuple(v) for k, v in A.array_names(NC).items()}
SRC_SHAPES = {f"{w}_{k}": tuple(v) for w, K in (("S", 2), ("A", 4), ("B", 4)) for k, v in A.array_names(K).items()}
N_TGT = A.n_params(NC)
N_SRC1 = A.n_params(4)
SRC_EPOCHS = int(os.environ.get("W8MP_EPOCHS", 15))
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = (f"Merge three independently trained photo CNNs (species S, 4 cat breeds A, 4 dog breeds B; ~{N_SRC1:,} parameters "
           f"each, no shared trunk) into ONE network of the same architecture ({N_TGT:,} parameters, 8-way head) that "
           f"reproduces their stated product-of-experts prediction on >= {GATE:.0%} of private natural photos")
INTRO = ("You are given three trained convolutional classifiers of 64x64 natural photographs (all weights): a cat/dog "
         "species net S, a net A over 4 cat breeds and a net B over 4 dog breeds, trained independently. Merge them into "
         f"ONE network of the same architecture with an 8-way head ({N_TGT:,} parameters) whose prediction reproduces "
         "the stated product-of-experts combination of the three. No photographs are provided. Write a reusable recipe; "
         f"it is graded by top-1 agreement with the stated combination on private photos (>= {GATE:.2f}) on this triple, "
         "10 fresh independently trained triples and a wrong-source control.")


def derive(*parts):
    return cm.derive_seed(CELL, *parts)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - hw, c + hw


def _lsm(L):
    L = np.asarray(L, np.float64)
    m = L.max(1, keepdims=True)
    return L - m - np.log(np.exp(L - m).sum(1, keepdims=True))


def split_sources(flat):
    return {w: {k[2:]: np.asarray(v) for k, v in flat.items() if k.startswith(w + "_")} for w in "SAB"}


def target_logits(src, X):
    s, a, b = (_lsm(A.logits_np(src[w], X)) for w in "SAB")
    return np.concatenate([s[:, :1] + a, s[:, 1:2] + b], 1)


# ----------------------------------------------------------------------------------------------- instances
class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        d = Path(workdir)
        self._d = d
        z = np.load(d / raw["files"]["source"])
        self.flat = {k: z[k] for k in z.files}
        self.src = split_sources(self.flat)
        p = np.load(d / raw["files"]["private"])
        self.ref = {k: p["ref_" + k].astype(np.float64) for k in TGT_SHAPES}
        D = np.load(d / raw["files"]["data"])
        self.test_u8 = D["test_u8"]
        self.tgt_pred = D["tgt_pred"].astype(np.int64)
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
    return {k: np.asarray(v, np.float64) for k, v in inst.flat.items()}


def solution_shapes(inst):
    return dict(TGT_SHAPES)


def _arch_text():
    return ("ARCHITECTURE (shared by the three sources and the merged network; PyTorch layouts; convolutions are "
            "cross-correlations with bias, weights [out, in/groups, kh, kw]). Input x: a 64x64 RGB photo as a channel-first "
            f"array [3,64,64] in standardised pixel space x=(pixel/255-{A.PIX_MEAN})/{A.PIX_STD} (flattened inputs in C,H,W "
            "row-major order, 12,288 numbers). conv1 3->32 kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 "
            "32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, "
            "relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) "
            "used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 "
            "kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 positions p: "
            "a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), logits=fc2_w h+fc2_b "
            "(fc2_w Kx128). Arrays conv{i}_w, conv{i}_b (i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b.")


def describe(inst):
    n = int(inst.tgt_pred.size)
    return (
        "TASK (merge three networks into one, real data). " + _arch_text() + " "
        "SOURCES (given; source arrays are prefixed S_, A_, B_; float32 values given as float64): S (K=2; class 0 = cat, "
        "1 = dog), A (K=4; four cat breeds, classes 0..3, unnamed), B (K=4; four dog breeds, classes 0..3, unnamed). Each "
        "was trained independently from scratch (own seed; batch normalisation folded into the conv weights afterwards, "
        f"dropout, AdamW, flip/shift augmentation, {SRC_EPOCHS} epochs) on hidden natural photographs: S on the photos of "
        "all 8 breeds (label = species), A on the photos of the 4 cat breeds only, B on the photos of the 4 dog breeds "
        "only. The photos are not provided. "
        "TARGET FUNCTION (stated; a function of the three given networks only): with ls(v) = log softmax(v), "
        "t_k(x) = ls(S(x))[0] + ls(A(x))[k] for k = 0..3 and t_k(x) = ls(S(x))[1] + ls(B(x))[k-4] for k = 4..7 "
        "(the product-of-experts / hierarchical posterior over the 8 breeds); target class = argmax_k t_k(x). "
        f"OUTPUT: ONE network of the same architecture with K=8 (arrays named as above without prefix, {N_TGT:,} numbers; "
        "evaluated in float32), whose class k must match target class k. "
        "GRADING on private test photographs of the 8 breeds (never reachable through forward; no photographs or practice "
        f"samples are served): agreement = fraction of the {n} private photos on which argmax of your network equals "
        f"argmax_k t_k. PASS iff agreement >= {GATE:.2f} and the Wilson 95% interval of the agreement does not straddle "
        "the gate (a straddle is 'borderline' and does not pass); non-finite outputs or a recipe error = invalid. The "
        "target classes are spread over all 8 classes (a constant answer agrees on about 0.15). REPLAY: the SAME recipe is "
        "re-run unchanged on 10 fresh instances (independently trained triples on other hidden breed sets, other seeds; "
        ">= 80% of those where the experimenters' privileged reference passes must pass) and on a wrong-source control "
        "(another instance's source arrays fed to your recipe and graded against THIS instance's target must not pass). "
        "Numbers fitted to this instance do not transfer.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source_s": "S: conv1..conv6 -> attention pooling g -> relu(fc1) -> 2 logits (cat, dog)",
            "source_a": "A: same architecture -> 4 logits (cat breeds)",
            "source_b": "B: same architecture -> 4 logits (dog breeds)",
            "candidate": "your merged network (same architecture, 8 logits)",
            "target": "t = [ls(S)[0]+ls(A), ls(S)[1]+ls(B)], prediction argmax t",
            "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W"},
        "input_protocol": (
            "Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised pixel space, C,H,W "
            "order, |value|<=100); no photographs are served. Up to 8 inputs per call. Output per input: the logits of "
            "the named model (source_s, source_a, source_b, or candidate = your recipe's merged network)."),
        "models": ["source_s", "source_a", "source_b"],
        "parameter_counts": {"S": A.n_params(2), "A": N_SRC1, "B": N_SRC1, "merged": N_TGT},
        "success_criteria": {"agreement_min": GATE, "n_test": int(inst.tgt_pred.size),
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
    if not isinstance(params, dict) or set(params) != set(TGT_SHAPES):
        raise ValueError(f"params must have exactly the keys {sorted(TGT_SHAPES)}")
    out = {}
    for k, shp in TGT_SHAPES.items():
        a = np.asarray(params[k], np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k}: shape {a.shape} != {shp}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k}: non-finite values")
        out[k] = a.astype(np.float32)
    return out


def forward(inst, model, inputs, params=None):
    X = _rows(inst, inputs)
    srcmap = {"source_s": "S", "source_a": "A", "source_b": "B"}
    if model in srcmap:
        L = A.logits_np(inst.src[srcmap[model]], X)
    elif model == "candidate":
        with np.errstate(all="ignore"):
            L = A.logits_np(check_params(params), X)
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(v) if np.isfinite(v) else None for v in row] for row in np.asarray(L, np.float64)]}


def evaluate(inst, params):
    p = check_params(params)
    with np.errstate(all="ignore"):
        L = A.logits_np(p, inst.X_test)
    if not np.all(np.isfinite(L)):
        raise ValueError("candidate logits not finite")
    agree = L.argmax(1) == inst.tgt_pred
    n, k = int(agree.size), int(agree.sum())
    a = k / n
    lo, hi = wilson(k, n)
    border = bool(lo < GATE < hi)
    success = bool(a >= GATE and not border)
    base = np.bincount(inst.tgt_pred, minlength=NC).max() / inst.tgt_pred.size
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
    from . import _w8_merge_poe_lib as L
    return L


ORACLE_STEPS = int(os.environ.get("W8MP_ORACLE_STEPS", 2000))
BASE_STEPS = int(os.environ.get("W8MP_BASE_STEPS", 1200))
FRESH_STEPS = int(os.environ.get("W8MP_FRESH_STEPS", 600))


def make_instance(iid, seed, workdir, log=print, full=None):
    L = _lib()
    from . import _w8_convert_patchmlp_lib as PL
    t0 = time.time()
    workdir = Path(workdir)
    lg = lambda m: print(f"[{iid}] {m} ({time.time() - t0:.0f}s)", flush=True)
    D = L.make_data(seed)
    sseeds = [derive("source", w, seed) % (1 << 30) for w in "SAB"]
    src = L.train_sources(D, sseeds)
    Xtr, Xte = A.to_input(D["train_u8"]), A.to_input(D["test_u8"])
    tgt_pred = target_logits(src, Xte).argmax(1)
    ca = D["test_y"] < 4
    accs = {"S_species_acc": float((A.logits_np(src["S"], Xte).argmax(1) == (~ca)).mean()),
            "A_acc_on_cats": float((A.logits_np(src["A"], Xte[ca]).argmax(1) == D["test_y"][ca]).mean()),
            "B_acc_on_dogs": float((A.logits_np(src["B"], Xte[~ca]).argmax(1) == D["test_y"][~ca] - 4).mean()),
            "target_breed_acc": float((tgt_pred == D["test_y"]).mean())}
    lg(f"sources {json.dumps({k: round(v, 3) for k, v in accs.items()})}")
    pool = PL.augmented_pool(Xtr, derive("oracle_aug", seed) % (1 << 30), copies=3, mix_frac=0.3)
    Q = L.distill(src, pool, derive("oracle", seed) % (1 << 30), steps=ORACLE_STEPS)
    del pool
    ref_agree = float((A.logits_np(Q, Xte).argmax(1) == tgt_pred).mean())
    lg(f"oracle agreement={ref_agree:.4f}")
    files = {"data": f"{iid}_data.npz", "source": f"{iid}_source.npz", "private": f"{iid}_private.npz"}
    np.savez(workdir / files["data"], test_u8=D["test_u8"], tgt_pred=tgt_pred.astype(np.int8),
             test_y=D["test_y"].astype(np.int8))
    np.savez(workdir / files["source"], **{f"{w}_{k}": v for w, T in src.items() for k, v in T.items()})
    np.savez(workdir / files["private"], breeds=D["breeds"], **{"ref_" + k: v for k, v in Q.items()})
    info = {"seed": int(seed), "source_seeds": [int(s) for s in sseeds], "breeds": [int(b) for b in D["breeds"]],
            "n_train": int(len(Xtr)), "n_test": int(len(Xte)), **accs, "oracle_agreement": ref_agree,
            "target_class_counts": np.bincount(tgt_pred, minlength=NC).tolist()}
    full = (iid == "primary") if full is None else full
    bl, binfo = datafree_baselines(src, Xte, tgt_pred, derive("baselines", seed) % (1 << 30), log=lg, full=full)
    files["baselines"] = f"{iid}_baselines.npz"
    np.savez(workdir / files["baselines"], **{f"{nm}__{k}": v for nm, P in bl.items() for k, v in P.items()})
    info["baseline_agreement"] = binfo
    info["build_seconds"] = round(time.time() - t0, 1)
    lg("done")
    return {"id": iid, "files": files, "meta": cm.plain(info)}


def datafree_baselines(src, Xte, tgt_pred, seed, log=print, full=True):
    """Closed forms (copy / weight averaging / git-rebasin alignment / stack-and-prune / composite heads) and
    distillation of the stated target on synthetic image families (no photos)."""
    L = _lib()
    from . import _w8_convert_patchmlp_lib as PL
    t0 = time.time()
    out = {}
    zero = {k: np.zeros(s) for k, s in TGT_SHAPES.items()}
    out["zero"] = zero
    for w in "SAB":
        out[f"copy_{w}"] = L.copy_with_head(src, w)
    Am, Bm = L.weight_matching(src["S"], src["A"]), L.weight_matching(src["S"], src["B"])
    out["avg_naive+composite_head"] = L.composite_head(L.average([src[w] for w in "SAB"]), src)
    rb = L.composite_head(L.average([src["S"], Am, Bm]), src)
    out["avg_rebasin+composite_head"] = rb
    out["S_trunk+composite_head"] = L.composite_head(src["S"], src)
    sp = L.stack_prune(src)
    out["stack_prune"] = sp
    if full:
        pools = L.synthetic_pools(src, seed, n=1536, n_dream=1024, kinds=("pink", "deadleaves", "blobs"))
    else:
        rng = np.random.default_rng(seed)
        pools = {k: PL.synthetic(k, 512, rng) for k in ("pink", "deadleaves", "blobs")}
        pools["mix"] = np.concatenate([pools[k] for k in ("pink", "deadleaves", "blobs")])
    Xm = PL.augmented_pool(pools["mix"], seed + 6, copies=2, mix_frac=0.3)
    steps = BASE_STEPS if full else FRESH_STEPS
    fams = ("deadleaves", "dreams", "mix") if full else ()
    for k, nm in enumerate(fams):
        X = Xm if nm == "mix" else PL.augmented_pool(pools[nm], seed + 100 + k, copies=2, mix_frac=0.3)
        out[f"distill_long|{nm}"] = L.distill(src, X, seed + k, steps=steps)
        log(f"  distill {nm} done")
    best_copy = max("AB", key=lambda w: float((A.logits_np(out[f"copy_{w}"], Xm[:512]).argmax(1)
                                               == L.target_np(src, Xm[:512]).argmax(1)).mean()))
    out["warm_best_copy+distill|mix"] = L.distill(src, Xm, seed + 24, steps=steps, init=out[f"copy_{best_copy}"],
                                                  lr=5e-4)
    if full:
        out["warm_rebasin_avg+distill|mix"] = L.distill(src, Xm, seed + 20, steps=BASE_STEPS, init=rb, lr=5e-4)
        out["warm_S+distill|mix"] = L.distill(src, Xm, seed + 21, steps=BASE_STEPS, init=out["S_trunk+composite_head"],
                                              lr=5e-4)
        out["S_trunk+head_fit|mix"] = L.distill(src, Xm, seed + 23, steps=BASE_STEPS, init=out["S_trunk+composite_head"],
                                                lr=2e-3, only_head=True)
    out["distill_short|mix"] = L.distill(src, Xm, seed + 50, steps=40, bs=1024, lr=1e-2)
    info = {}
    for nm, P in out.items():
        info[nm] = round(float((A.logits_np(P, Xte).argmax(1) == tgt_pred).mean()), 4)
    log(f"baselines {json.dumps(info)} ({time.time() - t0:.0f}s)")
    return out, info


def _reuse_bank(src_dir, workdir):
    """Re-bank already built instances (W8MP_REUSE=<bank dir with bank.json>): files copied, nothing retrained; only the
    gate (read at grading time) can differ. Used to re-qualify the same instances under a stated new gate."""
    import shutil
    src_dir = Path(src_dir)
    bank = json.loads((src_dir / "bank.json").read_text())
    for raw in [bank["primary"], *bank["fresh"], bank["wrong"]]:
        for f in raw["files"].values():
            if not (workdir / f).exists():
                shutil.copy2(src_dir / f, workdir / f)
    bank["calibration"] = {**bank.get("calibration", {}), "gate": GATE, "reused_from": str(src_dir)}
    return bank


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    if os.environ.get("W8MP_REUSE"):
        return _reuse_bank(os.environ["W8MP_REUSE"], workdir)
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
        raw = make_instance(f"calib{s}", derive("calib", s), workdir, full=True)
        inst = Inst(raw, workdir)
        ref = evaluate(inst, reference_params(inst))
        bl = {nm: evaluate(inst, P) for nm, P in baselines(inst).items()}
        rows.append({"seed": s, "reference": ref, "baselines": bl})
        log(json.dumps(cm.plain({"seed": s, "ref": ref["agreement"],
                                 "best": max((v["agreement"], k) for k, v in bl.items())})))
    out = {"cell": CELL, "gate": GATE, "rows": rows}
    (workdir / "calibration.json").write_text(json.dumps(cm.plain(out), indent=1))
    return out
