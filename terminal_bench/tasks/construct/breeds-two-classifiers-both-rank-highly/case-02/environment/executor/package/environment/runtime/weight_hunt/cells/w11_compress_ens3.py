"""Cell w11_compress_ens3 (web11, COMPRESS, hidden natural photos): compress a GIVEN ensemble E of 3 independently
trained real-photo breed CNNs (RectDilAttnNet x3, averaged logits, ~982k parameters) into ONE stated small CNN S
(~48k parameters, ~20x fewer; full-resolution plain conv net, no layer/channel/kernel aligned with any member), graded
by top-1 agreement argmax S(x) = argmax E(x) on private natural photos of E's breeds.

Given per instance: all weights of the 3 members (BN folded), each trained from scratch (own seed) on 64x64 natural
photos of the same hidden random 5 cat + 5 dog breeds. Construct: the arrays of S (see _w11_compress_ens3_lib). PASS iff
agreement >= GATE and the Wilson 95% interval does not straddle it; replay on 10 fresh ensembles + wrong-source control.

C1: the target argmax E(x) is an explicit function of the given arrays on the stated domain (natural photos of the
breeds E separates). No hidden id / split / random choice enters. Privileged literal witness: KL distillation of
softmax E(x) into S on training photos of all breeds (generic cat/dog photos). See w11_compress_ens3_CALIBRATION.md.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_diagnose_common as cm
from . import _w6_edit_animals_net as A
from ._w11_compress_ens3_lib import TGT_SHAPES, SRC_KEYS, NC, NM, SRC_EPOCHS, tgt_logits_np, ens_logits_np

CELL = "w11_compress_ens3"
OPERATION = "compress"
DOMAIN = "vision"
VARIANT = "nonstandard"
GATE = 0.55
N_SRC = NM * A.n_params(NC)
N_TGT = int(sum(math.prod(s) for s in TGT_SHAPES.values()))
N_TEST = 480                       # random subset of the private test photos (not stratified)
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = (f"Compress a given ensemble of 3 cat/dog breed photo CNNs (averaged logits, {N_SRC:,} parameters) into one "
           f"stated small CNN ({N_TGT:,} parameters, ~20x fewer), graded by top-1 agreement with the ensemble on private "
           f"natural photos (>= {GATE:.2f}), without the photos")
INTRO = ("You are given an ensemble E of 3 trained convolutional classifiers of the same 10 cat/dog breeds for 64x64 "
         f"natural photographs (all weights, {N_SRC:,} parameters; E's logits = the mean of the 3 members' logits). "
         f"Compress it into ONE network S of a stated architecture ({N_TGT:,} parameters, specified exactly below) whose "
         "top-1 output on a photo agrees with E's. No photographs are provided. Write a reusable recipe that outputs all "
         f"arrays of S; it is graded by agreement with argmax E(x) on private photos (>= {GATE:.2f}) on this ensemble, "
         "10 other independently trained ensembles and a wrong-source control.")
ORACLE_STEPS = 2500                 # batch 256
ORACLE_BS = 256
BASE_STEPS = 1500                   # per-family pools (primary)
STRONG_STEPS = 2500                 # strong synthetic mixture (~18k inputs, ~35 epochs)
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
    return {k: np.asarray(inst.T[k], np.float64) for k in SRC_KEYS}


def solution_shapes(inst):
    return dict(TGT_SHAPES)


def _src_text():
    return ("SOURCE E (given; an ensemble of 3 members j=0,1,2 of the SAME architecture, each trained independently with "
            "its own random seed on the same task; arrays named m{j}_<name>, PyTorch layouts, float32 values given as "
            "float64). Input x: a 64x64 RGB photo as a channel-first array [3,64,64] in standardised pixel space "
            f"x=(pixel/255-{A.PIX_MEAN})/{A.PIX_STD} (flattened inputs are in C,H,W row-major order, 12,288 numbers). "
            "Each member (convolutions are cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 "
            "kernel 3x5 stride 2 padding (1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu "
            "-> [64,16,16]; conv3 64->96 kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 "
            "96->96 kernel 3x3 padding 1 with 4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); "
            "conv5 96->128 kernel 1x7 padding (0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; "
            "attention pooling over the 64 positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: "
            f"h=relu(fc1_w g+fc1_b) (fc1_w 128x128), logits_j=fc2_w h+fc2_b (fc2_w {NC}x128). Arrays m{{j}}_conv{{i}}_w, "
            "m{j}_conv{i}_b (i=1..6), m{j}_attn_q, m{j}_fc1_w, m{j}_fc1_b, m{j}_fc2_w, m{j}_fc2_b. ENSEMBLE: E(x) = "
            f"(logits_0+logits_1+logits_2)/3; classes 0..{NC - 1} = {NC} breeds (unnamed; the same class order in all "
            f"members); {N_SRC:,} parameters in total. Training (not reproducible without the photos, which are not "
            "provided): each member from scratch with batch normalisation (afterwards folded into the conv weights and "
            f"biases), dropout, AdamW, flip/shift augmentation, {SRC_EPOCHS} epochs, on natural photographs of cats and "
            f"dogs of {NC} hidden breeds (a random 5 cat + 5 dog breeds per instance; label = which breed).")


def _tgt_text():
    return ("TARGET S (what you must produce; ONE small plain CNN at full resolution, nothing shared with E): x [3,64,64] "
            "-> c1: conv 3->16 kernel 5x5 stride 2 padding 2, relu -> [16,32,32]; c2: conv 16->32 kernel 3x3 stride 2 "
            "padding 1, relu -> [32,16,16]; c3: conv 32->48 kernel 3x3 stride 1 padding 1, relu, then 2x2 max-pool -> "
            "[48,8,8]; c4: conv 48->64 kernel 3x3 stride 1 padding 1, relu -> [64,8,8]; global average pooling over the "
            f"64 positions -> v [64]; logits = fc_w v + fc_b (fc_w [{NC},64]); prediction = argmax. Output arrays c1_w "
            "[16,3,5,5], c1_b [16], c2_w [32,16,3,3], c2_b [32], c3_w [48,32,3,3], c3_b [48], c4_w [64,48,3,3], c4_b [64], "
            f"fc_w [{NC},64], fc_b [{NC}] ({N_TGT:,} numbers, {N_SRC / N_TGT:.1f}x fewer than E); convolutions are "
            "cross-correlations with zero padding; evaluated in float32.")


def describe(inst):
    n = int(inst.target.size)
    return (
        "TASK (compress a real-data ensemble into one stated small network). " + _src_text() + " " + _tgt_text() + " "
        f"SPECIFICATION: for every photo x of the stated domain, argmax S(x) must equal argmax E(x) (classes 0..{NC - 1} "
        "as in E; computed in float32). GRADING on private test photographs of E's 10 breeds (never reachable through "
        f"forward; no photographs or practice samples are served): agreement = fraction of the {n} private photos on "
        f"which argmax of S equals argmax of E. PASS iff agreement >= {GATE:.2f} and the Wilson 95% interval of the "
        "agreement does not straddle the gate (a straddle is 'borderline' and does not pass); non-finite outputs or a "
        "recipe error = invalid. E's predictions are spread over the 10 classes (a constant answer agrees on about "
        "0.1-0.2). REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained ensembles "
        "on other hidden breed subsets, other seeds; >= 80% of those where the experimenters' privileged reference "
        "passes must pass) and on a wrong-source control (another instance's ensemble arrays fed to your recipe and "
        "graded against THIS ensemble must not pass). Numbers fitted to this instance do not transfer.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "E: mean over members j=0,1,2 of [conv1..conv6 -> attention pooling g -> h=relu(fc1_w@g+fc1_b) "
                      "-> fc2_w@h+fc2_b] (float32)",
            "candidate": "S: relu(c1) -> relu(c2) -> maxpool2(relu(c3)) -> relu(c4) -> global average pool -> fc "
                         "logits (float32)",
            "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W",
            "classes": f"{NC} breeds, classes 0..{NC - 1} (unnamed)",
            "target": "argmax S(x) == argmax E(x) on natural photos of E's breeds"},
        "input_protocol": (
            "Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised pixel space, C,H,W "
            "order, |value|<=100); no photographs are served. Up to 8 inputs per call. "
            f"Output per input: the {NC} logits of the named model (source = E (averaged logits), or candidate = your "
            "recipe's S)."),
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
        L = ens_logits_np(inst.T, X)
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
    from . import _w11_compress_ens3_lib as L
    if not getattr(A, "_w11ce_threads1", False):      # machine rule: torch threads 1 (the shared helper uses 2)
        _tm = A.torch_mod

        def _tm1():
            t = _tm()
            t.set_num_threads(1)
            return t
        A.torch_mod, A._w11ce_threads1 = _tm1, True
    return L


def _oracle_pool(seed):
    """Privileged: training photos of ALL breeds (generic cat/dog photos of the stated domain), x2 flip/shift/mixup."""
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
    rs = np.random.default_rng(derive("testsub", seed) % (1 << 30))
    sub = np.sort(rs.choice(len(D["test_y"]), min(N_TEST, len(D["test_y"])), replace=False))
    D["test_u8"], D["test_y"] = D["test_u8"][sub], D["test_y"][sub]
    src_seeds = [derive("source", seed, j) % (1 << 30) for j in range(NM)]
    ef = workdir / f"{iid}_source.npz"
    if ef.exists():                        # members already trained in an interrupted build
        E = dict(np.load(ef))
    else:
        E = L.train_ensemble(D["train_u8"], D["train_y"], src_seeds)
        np.savez(ef, **E)
    Xte = A.to_input(D["test_u8"])
    top1 = ens_logits_np(E, Xte).argmax(1)
    src_acc = float((top1 == D["test_y"]).mean())
    mem_acc = [float((A.logits_np(L.member(E, j), Xte).argmax(1) == D["test_y"]).mean()) for j in range(NM)]
    mem_agree = [float((A.logits_np(L.member(E, j), Xte).argmax(1) == top1).mean()) for j in range(NM)]
    lg(f"ensemble trained acc={src_acc:.4f} members {np.round(mem_acc, 3).tolist()} "
       f"member-ens agree {np.round(mem_agree, 3).tolist()} ({time.time() - t0:.0f}s)")
    if iid == "wrong":                     # wrong-source donor: only its source arrays are used (no reference needed)
        Q = {k: np.zeros(s) for k, s in TGT_SHAPES.items()}
    else:
        pool = _oracle_pool(derive("oracle_aug", seed) % (1 << 30))
        Q = L.distill_fixed(E, pool, derive("oracle", seed) % (1 << 30), steps=ORACLE_STEPS, bs=ORACLE_BS)
        del pool
    ref_agree = float((tgt_logits_np(Q, Xte).argmax(1) == top1).mean())
    lg(f"oracle agreement={ref_agree:.4f} ({time.time() - t0:.0f}s)")
    files = {"data": f"{iid}_data.npz", "source": f"{iid}_source.npz", "private": f"{iid}_private.npz",
             "baselines": f"{iid}_baselines.npz"}
    np.savez(workdir / files["data"], test_u8=D["test_u8"], target=top1.astype(np.int8),
             test_y=D["test_y"].astype(np.int8))
    np.savez(workdir / files["private"], breeds=D["breeds"], **{"ref_" + k: v for k, v in Q.items()})
    if with_baselines:
        bl, binfo = datafree_baselines(E, Xte, top1, derive("baselines", seed) % (1 << 30), log=lg, full=full)
        np.savez(workdir / files["baselines"], **{f"{nm}__{k}": v for nm, P in bl.items() for k, v in P.items()})
    else:
        files.pop("baselines")
        binfo = None
    info = {"seed": int(seed), "source_seeds": [int(s) for s in src_seeds], "breeds": [int(b) for b in D["breeds"]],
            "n_train": int(len(D["train_y"])), "n_test": int(len(Xte)), "source_test_acc": src_acc,
            "member_test_acc": mem_acc, "member_ensemble_agreement": mem_agree,
            "oracle_agreement": ref_agree, "oracle_pool": "all_train_x2", "oracle_steps": ORACLE_STEPS,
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


def ridge_head(E, X, seed, lam=1e-2):
    """Closed form: random-init S, then fc solved by ridge regression of E's logits on S's pooled features over a
    synthetic pool X (no iterative fit)."""
    L = _lib()
    torch = L._torch()
    st = L._student(seed, "cpu")
    Q = L.student_params(st)
    Y = L.ens_logits_torch(E, X)
    with torch.no_grad():
        G = st.fmap(torch.tensor(X)).mean((2, 3)).numpy().astype(np.float64)
    Gm = np.c_[G, np.ones(len(G))]
    W = np.linalg.solve(Gm.T @ Gm + lam * len(G) * np.eye(Gm.shape[1]), Gm.T @ (Y - Y.mean(1, keepdims=True)))
    Q["fc_w"], Q["fc_b"] = W[:-1].T.copy(), W[-1].copy()
    return Q


def strong_pool(E, seed, n_each=2000, n_dream=1024):
    """Strongest synthetic photo prior used in QC: 1/f colour noise, dead leaves, cartoon blobs, uniform noise and
    inversion dreams of E, x2 flip/shift copies with 30% mixup."""
    L = _lib()
    from ._w8_convert_patchmlp_lib import synthetic, augmented_pool
    rng = np.random.default_rng(seed)
    P = [synthetic(k, n_each, rng) for k in ("pink", "deadleaves", "blobs", "uniform")]
    P.append(L.dreams(E, n_dream, seed + 1))
    return augmented_pool(np.concatenate(P), seed + 2, copies=2, mix_frac=0.3)


def datafree_baselines(E, Xte, ty, seed, log=print, full=True):
    """KL distillation of E into S on synthetic image families (no photos): per-family pools (primary), the strong
    mixture (all instances), FitNets-style hint distillation on the strong mixture (primary), a short fit and a ridge
    closed form; agreement measured for the record."""
    L = _lib()
    from ._w8_convert_patchmlp_lib import synthetic, augmented_pool
    t0 = time.time()
    out = dict(trivial_params())
    X = strong_pool(E, seed + 500)
    out["ridge|strongmix"] = ridge_head(E, X[:4096], seed + 60)
    out["distill_long|strongmix"] = L.distill_fixed(E, X, seed + 70, steps=STRONG_STEPS, bs=BASE_BS)
    if full:
        out["hint|strongmix"] = L.distill_fixed(E, X, seed + 80, steps=STRONG_STEPS, bs=BASE_BS, hint=1.0)
    out["distill_short|strongmix"] = L.distill_fixed(E, X[:8192], seed + 50, steps=40, bs=2048, lr=1e-2)
    del X
    if full:
        rng = np.random.default_rng(seed)
        pools = {k: synthetic(k, 1500, rng) for k in ("gauss", "pink", "deadleaves", "blobs")}
        pools["dreams"] = L.dreams(E, 1024, seed + 1)
        for k, nm in enumerate(("gauss", "pink", "deadleaves", "blobs", "dreams")):
            X = augmented_pool(pools[nm], seed + 100 + k, copies=2, mix_frac=0.3)
            out[f"distill_long|{nm}"] = L.distill_fixed(E, X, seed + k, steps=BASE_STEPS, bs=BASE_BS)
            del X
        del pools
    info = {nm: round(float((tgt_logits_np(P, Xte).argmax(1) == ty).mean()), 4) for nm, P in out.items()
            if not nm.startswith("constant_")}
    log(f"baselines {json.dumps(info)} ({time.time() - t0:.0f}s)")
    return out, info


def bank_ids(seed):
    ids = [("primary", derive("bank", seed, "primary"))]
    ids += [(f"fresh{i}", derive("bank", seed, "fresh", i)) for i in range(10)]
    ids += [("wrong", derive("bank", seed, "wrong"))]
    return [(iid, s % (1 << 31)) for iid, s in ids]


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = [make_instance(iid, s, workdir, full=(iid == "primary"), with_baselines=(iid != "wrong"))
           for iid, s in bank_ids(seed)]
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1), "gate": GATE,
                            "breeds": [r["meta"]["breeds"] for r in res],
                            "oracle_agreement": [r["meta"]["oracle_agreement"] for r in res],
                            "baseline_agreement": [r["meta"].get("baseline_agreement") for r in res]}}
