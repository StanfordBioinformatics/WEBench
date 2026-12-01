"""Cell w8_diagnose_wiring (web8, DIAGNOSE, hidden natural photos): localise AND undo a scrambled channel wiring
between two convolution layers of a photo CNN.

Source: a 5-conv CNN (BN folded in c1-c3, explicit eval BatchNorm in c4, c5) classifying 10 animal breeds (5 cat +
5 dog breeds drawn per instance) from 64x64 RGB photos. FAULT: an export bug scrambled the input-channel axis of the
c4 kernel: for an unknown random permutation sigma of the 96 c3 channels, the given c4_w[:, c] is the healthy
c4_w[:, sigma^-1(c)] (equivalently, slot j of c4 should read the given column perm[j]). Everything else is healthy.
The agent returns perm [96] (a permutation of 0..95); the grader runs c4 with c4_w[:, perm].

Why the weights carry REAL but PARTIAL evidence: c4 and c5 keep their BatchNorm running statistics. With the correct
wiring, the c4/c5 pre-activation means/variances on the training distribution equal the stored running stats; a
data-free agent can match these statistics with synthetic images passed through the intact c1-c3 and recovers part
of the permutation (measured: see CALIBRATION.md); only features of the real photo distribution pin it down fully.

Well-posedness: the answer (the healthy wiring) is a deterministic function of the given weights and the real
distribution: an expert with an i.i.d. sample of real photos of the instance's breeds (no labels needed) matches the
stored BN statistics and recovers it (privileged control `PRIV_real_photos_bn_match` in the bank: passes).

Oracle (privileged literal witness): the true inverse wiring. See w8_diagnose_wiring_CALIBRATION.md.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import _w4_diagnose_common as cm

CELL = "w8_diagnose_wiring"
OPERATION = "diagnose"
DOMAIN = "vision"
VARIANT = "standard"
NC, C3 = 10, 96
K_DISP = int(os.environ.get("W8DW_K", "16"))
MIN_DROP_PP = 8.0
GATE_PP = float(os.environ.get("W8DW_GATE", "-3.0"))
BORDER_PP = 0.5
N_PRACTICE = 40
D_IN = 3 * 64 * 64
WORKERS = 1
SUMMARY = ("Undo an unknown permutation of 16 of the 96 input channels of conv layer c4 of a 10-breed cat/dog photo CNN "
           "(BatchNorm statistics kept), so private-test accuracy returns to within 3 pp of the healthy network, "
           "without the photos")
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
INTRO = ("You are given a trained convolutional network that classifies natural photographs of 10 animal breeds (5 cat "
         "breeds, 5 dog breeds) whose layer-c4 kernel had the input-channel slices of 16 of its 96 input channels moved "
         "among themselves by an unknown permutation (an export bug); everything else, including the BatchNorm running statistics of c4 and c5, is healthy. The "
         "healthy network and the photos are not given. Write a reusable recipe that outputs the permutation restoring "
         f"the wiring; it is graded on private test photos (accuracy within {-GATE_PP:g} points of the healthy network) "
         "on this network, 10 other independently trained and scrambled networks, and a wrong-source control.")


def _shapes():
    from . import _w8_diagnose_wiring_lib as L
    return L.shapes(NC)


SRC_SHAPES = {"c1_w": (32, 3, 3, 3), "c1_b": (32,), "c2_w": (64, 32, 3, 3), "c2_b": (64,),
              "c3_w": (96, 64, 3, 3), "c3_b": (96,),
              "c4_w": (128, 96, 3, 3), "c4_b": (128,), "bn4_g": (128,), "bn4_b": (128,), "bn4_m": (128,), "bn4_v": (128,),
              "c5_w": (192, 128, 3, 3), "c5_b": (192,), "bn5_g": (192,), "bn5_b": (192,), "bn5_m": (192,), "bn5_v": (192,),
              "fc_w": (NC, 192), "fc_b": (NC,)}
TGT_SHAPES = {"perm": (C3,)}
N_SRC = sum(math.prod(s) for k, s in SRC_SHAPES.items() if not k.endswith(("_m", "_v")))


def derive(*parts):
    return cm.derive_seed(CELL, *parts)


def _L():
    from . import _w8_diagnose_wiring_lib as L
    return L


# ----------------------------------------------------------------------------------------------- instances
class Inst:
    def __init__(self, raw, workdir):
        L = _L()
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        d = Path(workdir)
        z = np.load(d / raw["files"]["source"])
        self.src = {k: z[k].astype(np.float64) for k in SRC_SHAPES}
        p = np.load(d / raw["files"]["private"])
        self.true_perm = p["true_perm"].astype(np.int64)
        self.S = np.where(self.true_perm != np.arange(C3))[0]
        self.A_test = p["test_A"].astype(np.float64)       # private c3 features (c1-c3 are intact and frozen)
        self.y_test = p["test_y"].astype(np.int64)
        self.A_practice = p["practice_A"].astype(np.float64)
        self.healthy_correct = L.top(self.src, self.A_test, self.true_perm).argmax(1) == self.y_test
        self.corrupt_correct = L.top(self.src, self.A_test, None).argmax(1) == self.y_test
        self._d = d

    def baseline_params(self):
        f = self.raw["files"].get("baselines")
        if not f:
            return {}
        z = np.load(self._d / f)
        return {k: {"perm": z[k].astype(np.float64)} for k in z.files}


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.src.items()}


def solution_shapes(inst):
    return dict(TGT_SHAPES)


ARCH_TEXT = (
    "Input x: a 64x64 RGB photo as a [3,64,64] array (channel-first), standardised x = (pixel/255 - 0.5)/0.25. All "
    "convolutions are 3x3, stride 1, zero padding 1, with bias, PyTorch layout [out,in,3,3], cross-correlation; "
    "ReLU = max(0,.); MaxPool2 = 2x2 max pooling, stride 2; BN_k(z)[o] = (z[o] - bnk_m[o]) / sqrt(bnk_v[o] + 1e-5) * "
    "bnk_g[o] + bnk_b[o] (eval-mode BatchNorm with stored running mean bnk_m and running variance bnk_v). Layers: "
    "(1) c1: MaxPool2(ReLU(conv(x, c1_w [32,3,3,3], c1_b))) -> [32,32,32]; "
    "(2) c2: MaxPool2(ReLU(conv(., c2_w [64,32,3,3], c2_b))) -> [64,16,16]; "
    "(3) c3: a = MaxPool2(ReLU(conv(., c3_w [96,64,3,3], c3_b))) -> [96,8,8] "
    "(the BatchNorm layers of c1-c3 were folded into these convolution weights and biases after training); "
    "(4) c4: h4 = ReLU(BN_4(conv(a, c4_w [128,96,3,3], c4_b))) -> [128,8,8]; "
    "(5) c5: h5 = ReLU(BN_5(conv(h4, c5_w [192,128,3,3], c5_b))) -> [192,8,8], g = mean of h5 over the 64 positions "
    "-> [192]; (6) logits = fc_w [10,192] @ g + fc_b [10]. "
    f"{N_SRC:,} trainable parameters.")


def describe(inst):
    return (
        "TASK (diagnose + undo a scrambled channel wiring in a photo CNN, real data you do not have). SOURCE network: "
        "a classifier of natural photographs of 10 animal breeds: classes 0-4 are five cat breeds and classes 5-9 are "
        "five dog breeds (which breeds is private and differs between instances). " + ARCH_TEXT + " "
        "TRAINING of the healthy network (all layers from scratch, BatchNorm after every convolution, dropout 0.3 "
        "before fc): AdamW (lr 3e-3 one-cycle, weight decay 5e-4, batch 64, 25 epochs), random horizontal flips and "
        "4-pixel reflect-padded random crops, cross-entropy, on a small private training set (on the order of a hundred "
        "photos per breed, centre-cropped to a square and resized to 64x64). The BatchNorm running statistics are the "
        "usual PyTorch training-time running averages (momentum 0.1) over the augmented training photos. Accuracy on "
        "private test photos of the same breeds is typically 60-75%. "
        "FAULT: when the network was exported, the INPUT-channel wiring of c4 was partly scrambled: for a set D of "
        f"EXACTLY {K_DISP} of the 96 c3 channels and a random permutation of D without fixed points, the given c4 "
        "kernel slices c4_w[:, c, :, :] for c in D are the healthy slices of other channels of D; the other "
        f"{C3 - K_DISP} slices are in their healthy place. In other words the healthy kernel is c4_w[:, perm*, :, :] "
        f"for an unknown permutation perm* that moves exactly {K_DISP} entries. No number was changed or lost, only "
        "moved. D and the permutation are drawn independently per instance; instances were admitted only if the scramble "
        f"costs at least {MIN_DROP_PP:g} percentage points of accuracy on held-out (non-test) photos. EVERYTHING ELSE is "
        "exactly the healthy network: c1-c3, c4_b, bn4_*, c5_w, c5_b, bn5_*, fc_w, fc_b (in particular the stored "
        "BatchNorm running statistics of c4 and c5 are those of the healthy network on its training photos). The "
        "healthy network and all photos are not given. "
        "WHAT TO PRODUCE: perm [96], a permutation of 0..95 written as floats (every integer exactly once); the grader "
        "runs the network with c4_w replaced by c4_w[:, perm, :, :] (slot j of c4 reads the given input column "
        "perm[j]) and every other array from the source, in float64. "
        "GRADING on private TEST photos of this instance's 10 breeds (about 50 per breed, never reachable through "
        "forward): PASS iff perm is a valid permutation and the paired accuracy difference d = 100 * "
        f"mean(candidate_correct - healthy_correct) >= {GATE_PP:.1f} percentage points (healthy = the network with the "
        f"true wiring, on the same photos); |d - ({GATE_PP:.1f})| < {BORDER_PP} pp is 'borderline' and does not pass. "
        "For scale (measured on a held-out set of one network): one swapped pair of channels costs 0-2.5 pp, 4 swapped "
        "pairs 2-5 pp, 8 swapped pairs 9-14 pp; the scrambled network as given is typically 8-20 pp below the healthy "
        "one, so most of the displaced channels must be put back. "
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained networks on other "
        "breed subsets with new permutations; >= 80% of those where the experimenters' privileged reference passes "
        "must pass) and on a wrong-source control (another instance's source arrays fed to your recipe and graded "
        "against THIS instance must not pass). A permutation fitted to this instance does not transfer.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "the CNN above with the given (scrambled) arrays; float64; returns the 10 logits",
            "candidate": "same network with c4_w[:, perm] and every other array from the source; explicit inputs only",
            "pixel_standardisation": "x=(pixel/255-0.5)/0.25, channel-first [3,64,64]"},
        "input_protocol": (
            "Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer k in "
            f"0..{N_PRACTICE - 1} ({N_PRACTICE} unlabelled private photos of this instance's breeds, outside the training "
            "set and disjoint from the grading set; pixels are never returned; source model only) or a list of "
            f"{D_IN} finite floats (a [3,64,64] standardised photo, channel-first, row-major, |value|<=100). Up to 8 "
            "inputs per call. Output per input: the 10 logits of the named model."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC, "c3_channels": C3, "free_choice": "a permutation of 96"},
        "success_criteria": {"valid_permutation": True, "paired_accuracy_diff_vs_healthy_min_pp": GATE_PP,
                             "borderline_band_pp": BORDER_PP, "n_test": int(inst.y_test.size),
                             "borderline_counts_as_fail": True, "fresh_replay_pass_rate_min": 0.8,
                             "wrong_source_must_fail": True},
    }


def _inputs(inst, inputs, allow_practice=True):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if isinstance(it, dict):
            if not allow_practice:
                raise ValueError("practice descriptors are only served for the source model")
            if set(it) != {"kind", "id"} or it.get("kind") != "practice":
                raise ValueError('descriptor must be {"kind":"practice","id":k}')
            k = it["id"]
            if type(k) is not int or not 0 <= k < len(inst.A_practice):
                raise ValueError(f"practice id must be an integer in 0..{len(inst.A_practice) - 1}")
            rows.append(k)
        elif isinstance(it, list):
            if len(it) != D_IN or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
                raise ValueError(f"explicit input must be a list of {D_IN} numbers")
            a = np.asarray(it, np.float64)
            if not np.all(np.isfinite(a)) or np.abs(a).max() > 100:
                raise ValueError("explicit input values must be finite with |value|<=100")
            rows.append(a.reshape(3, 64, 64))
        else:
            raise ValueError("each input is a practice descriptor or a list of numbers")
    return rows


def count_inputs(inst, inputs):
    return len(_inputs(inst, inputs))


def check_params(params):
    if not isinstance(params, dict) or set(params) != set(TGT_SHAPES):
        raise ValueError(f"params must have exactly the keys {sorted(TGT_SHAPES)}")
    a = np.asarray(params["perm"], np.float64)
    if a.shape != (C3,):
        raise ValueError(f"perm: shape {a.shape} != {(C3,)}")
    if not np.all(np.isfinite(a)):
        raise ValueError("perm: non-finite values")
    r = np.round(a)
    if np.max(np.abs(a - r)) > 1e-6 or sorted(r.astype(np.int64).tolist()) != list(range(C3)):
        raise ValueError("perm must be a permutation of 0..95")
    return {"perm": r.astype(np.int64)}


def _logits_rows(inst, perm, rows):
    L = _L()
    out = []
    for r in rows:
        A = inst.A_practice[r][None] if isinstance(r, int) else L.bottom(inst.src, r[None]).astype(np.float64)
        out.append(L.top(inst.src, A, perm)[0])
    return np.stack(out)


def forward(inst, model, inputs, params=None):
    if model == "source":
        L = _logits_rows(inst, None, _inputs(inst, inputs))
    elif model == "candidate":
        p = check_params(params)
        L = _logits_rows(inst, p["perm"], _inputs(inst, inputs, allow_practice=False))
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(v) for v in row] for row in L]}


def evaluate(inst, params):
    L = _L()
    p = check_params(params)
    perm = p["perm"]
    cc = L.top(inst.src, inst.A_test, perm).argmax(1) == inst.y_test
    diff = cc.astype(np.float64) - inst.healthy_correct.astype(np.float64)
    n = len(diff)
    d = 100 * diff.mean()
    se = 100 * diff.std(ddof=1) / math.sqrt(n)
    border = bool(abs(d - GATE_PP) < BORDER_PP)
    success = bool(d >= GATE_PP and not border)
    a_h, a_c, a = inst.healthy_correct.mean(), inst.corrupt_correct.mean(), cc.mean()
    score = float(np.clip((a - a_c) / max(a_h - a_c, 1e-9), 0, 1))
    return {"valid": True, "success": success, "borderline": border, "score": round(score, 4),
            "channels_correct": int((perm == inst.true_perm).sum()),
            "displaced_fixed": int((perm[inst.S] == inst.true_perm[inst.S]).sum()),
            "acc_candidate": round(float(a), 5), "acc_healthy": round(float(a_h), 5),
            "acc_corrupted": round(float(a_c), 5), "acc_diff_pp": round(float(d), 3),
            "acc_diff_ci95_pp": [round(float(d - 1.96 * se), 3), round(float(d + 1.96 * se), 3)],
            "gate_pp": GATE_PP, "n_test": int(n)}


def reference_params(inst):
    return {"perm": inst.true_perm.astype(np.float64)}


def baselines(inst):
    """Named shortcut constructions (cached at build time)."""
    return inst.baseline_params()


# ----------------------------------------------------------------------------------------------- build
N_SYN = int(os.environ.get("W8DW_NSYN", "256"))
EPOCHS = int(os.environ.get("W8DW_EPOCHS", "25"))
EXTRA_IDS = tuple(os.environ.get("W8DW_EXTRA", "primary").split(","))


def _weightstat_perm(P):
    """Weight-only rule: match ranks of folded c3 row norms with ranks of c4 input-column norms (Hungarian on
    rank distance of (row norm, bias) vs (column norm, column sum))."""
    from scipy.optimize import linear_sum_assignment
    r = np.c_[np.linalg.norm(P["c3_w"].reshape(C3, -1), axis=1), P["c3_b"]]
    c = np.c_[np.linalg.norm(P["c4_w"].transpose(1, 0, 2, 3).reshape(C3, -1), axis=1),
              P["c4_w"].sum((0, 2, 3))]
    rk = lambda M: np.argsort(np.argsort(M, 0), 0) / (len(M) - 1)
    R, Cc = rk(r), rk(c)
    cost = ((R[:, None, :] - Cc[None, :, :]) ** 2).sum(2)
    rr, cc = linear_sum_assignment(cost)
    return cc[np.argsort(rr)]


def _draw_fault(rng):
    S = np.sort(rng.choice(C3, K_DISP, replace=False))
    while True:
        pk = rng.permutation(K_DISP)
        if np.all(pk != np.arange(K_DISP)):
            break
    true_perm = np.arange(C3)
    true_perm[S] = S[pk]                              # slot j reads given column true_perm[j]
    return S, true_perm


def make_instance(iid, seed, workdir, log=print):
    L = _L()
    t0, c0 = time.time(), time.process_time()
    workdir = Path(workdir)
    rng = np.random.default_rng(seed)
    breeds = sorted(rng.choice(L.CATS, 5, replace=False).tolist()) + sorted(rng.choice(L.DOGS, 5, replace=False).tolist())
    dd = L.split_instance(breeds, derive("split", seed) % 2**31)
    H = L.train(dd["train_X"], dd["train_y"], NC, derive("train", seed) % 2**31, epochs=EPOCHS)
    log(f"[{iid}] trained {time.time() - t0:.0f}s")
    Hd = {k: v.astype(np.float64) for k, v in H.items()}
    A_va = L.bottom(H, dd["val_X"]).astype(np.float64)
    h_va = L.top(Hd, A_va).argmax(1) == dd["val_y"]
    for attempt in range(20):                         # admission: the scramble must cost >= MIN_DROP_PP on val
        S, true_perm = _draw_fault(rng)
        Wg = np.empty_like(H["c4_w"])
        Wg[:, true_perm] = H["c4_w"]
        C = dict(H, c4_w=Wg)
        drop = 100 * ((L.top(dict(Hd, c4_w=Wg.astype(np.float64)), A_va).argmax(1) == dd["val_y"]).mean() - h_va.mean())
        if drop <= -MIN_DROP_PP:
            break
    assert np.array_equal(C["c4_w"][:, true_perm], H["c4_w"])
    A_te, A_pr = L.bottom(H, dd["test_X"]), L.bottom(H, dd["practice_X"])
    files = {"source": f"{iid}_source.npz", "private": f"{iid}_private.npz", "baselines": f"{iid}_baselines.npz"}
    np.savez(workdir / files["source"], **C)
    np.savez(workdir / files["private"], true_perm=true_perm, test_A=A_te.astype(np.float32), test_y=dd["test_y"],
             practice_A=A_pr.astype(np.float32))
    Cd = {k: v.astype(np.float64) for k, v in C.items()}
    Ate = A_te.astype(np.float32).astype(np.float64)
    acc = lambda perm: float((L.top(Cd, Ate, perm).argmax(1) == dd["test_y"]).mean())
    h = acc(true_perm)
    nfix = lambda perm: int((np.asarray(perm)[S] == true_perm[S]).sum())
    bl, info = {"identity_as_given": np.arange(C3)}, {}
    bl["weightstat_rank_hungarian"] = _weightstat_perm(C)
    srng = np.random.default_rng(derive("syn", seed) % 2**31)
    extra = iid in EXTRA_IDS or iid.startswith("calib")
    syn = {}
    if extra:
        Xp, Xd = L.pink(N_SYN, srng), L.dead_leaves(N_SYN, srng)
        syn["pink_stat"] = (Xp, "stat")
        syn["deadleaves_stat"] = (Xd, "stat")
        syn["mix_ent"] = (np.concatenate([Xp[: N_SYN // 2], Xd[: N_SYN // 2]]), "ent")
    for nm, (X, mode) in syn.items():
        perm = L.climb(C, L.bottom(C, X), mode)
        bl[f"datafree_climb_{nm}"] = perm
        info[nm] = {"fixed_of_K": nfix(perm), "dacc_pp": round(100 * (acc(perm) - h), 2)}
        log(f"[{iid}] {nm} {info[nm]}")
    # privileged well-posedness controls (NOT baselines: expected to pass): real photos of the training split
    priv = {}
    for nm, n_real, mode in ((("real_labelled_ce_n384", 384, "ce"), ("real_unlabelled_stat_n384", 384, "stat"))
                             if extra else ()):
        perm = L.climb(C, L.bottom(C, dd["train_X"][:n_real]), mode, y=dd["train_y"][:n_real])
        priv[nm] = {"fixed_of_K": nfix(perm), "dacc_pp": round(100 * (acc(perm) - h), 2)}
        log(f"[{iid}] PRIV {nm} {priv[nm]}")
    np.savez(workdir / files["baselines"], **{k: np.asarray(v, np.float64) for k, v in bl.items()})
    meta = {"seed": int(seed), "breeds": [int(b) for b in breeds], "displaced": S.tolist(),
            "healthy_test_acc": h, "corrupt_test_acc": acc(None), "val_drop_pp": round(float(drop), 2),
            "n_test": int(len(dd["test_y"])), "n_train": int(len(dd["train_y"])),
            "datafree": info, "privileged_real": priv,
            "weightstat_fixed": nfix(bl["weightstat_rank_hungarian"]),
            "build_seconds": round(time.time() - t0, 1), "build_cpu_seconds": round(time.process_time() - c0, 1)}
    log(f"[{iid}] done healthy={h:.4f} corrupt={meta['corrupt_test_acc']:.4f} ({meta['build_seconds']}s)")
    return {"id": iid, "files": files, "meta": cm.plain(meta)}


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [("primary", derive("bank", seed, "primary"))]
    jobs += [(f"fresh{i}", derive("bank", seed, "fresh", i)) for i in range(10)]
    jobs += [("wrong", derive("bank", seed, "wrong"))]
    res = [make_instance(iid, s, workdir, log=lambda m: print(m, flush=True)) for iid, s in jobs]
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1), "gate_pp": GATE_PP,
                            "breeds": [r["meta"]["breeds"] for r in res],
                            "datafree": [r["meta"]["datafree"] for r in res],
                            "privileged_real": [r["meta"]["privileged_real"] for r in res]}}


def calibrate(seeds, workdir, log=print):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in seeds:
        raw = make_instance(f"calib{s}", derive("calib", s), workdir, log)
        inst = Inst(raw, workdir)
        bl = {nm: {k: e[k] for k in ("success", "channels_correct", "acc_diff_pp")}
              for nm, P in baselines(inst).items() for e in [evaluate(inst, P)]}
        rows.append({"seed": s, "reference": evaluate(inst, reference_params(inst)), "baselines": bl,
                     "meta": raw["meta"]})
        log(json.dumps(cm.plain(rows[-1])))
    out = {"cell": CELL, "gate_pp": GATE_PP, "rows": rows}
    (workdir / "calibration.json").write_text(json.dumps(cm.plain(out), indent=1))
    return out
