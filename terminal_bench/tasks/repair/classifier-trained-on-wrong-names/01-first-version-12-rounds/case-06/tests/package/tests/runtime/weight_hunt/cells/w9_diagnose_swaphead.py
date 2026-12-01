"""Cell w9_diagnose_swaphead (web9, DIAGNOSE, hidden natural photos): a trained 12-breed photo CNN has a SEMANTIC fault
- some output units exchanged their classifier rows (fc2 row + bias) with another unit, so the net confidently gives
those photos the wrong (look-alike) breed name. Localise the faulty units AND return the repaired classifier.

Source per instance: "RectDilAttnNet" (`_w6_edit_animals_net`, 326k parameters, BN folded) trained from scratch on 64x64
natural photos of 12 named cat / dog breeds (6 hidden same-species colour-confusable pairs drawn per instance from 12
fixed pairs). Healthy unit j =
listed (alphabetical) breed j. Fault: each hidden pair exchanges its two rows+biases independently with probability 1/2 (>= 1 pair; 2-12
faulty units; the public text says "between 2 and 12 units, rows permuted among the faulty units, none kept its own row"). Training is equivariant under label
permutation, so the faulted weights are distributed exactly like a healthy net: the fault is invisible to any
weight / dream statistic that ignores what the NAMED breeds look like. Grading on private photos: exact faulty-unit mask
AND paired accuracy difference vs the healthy net >= GATE_PP. Replay on 10 fresh instances + wrong-source control.
The dataset is never named in agent-visible text.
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

CELL = "w9_diagnose_swaphead"
OPERATION = "diagnose"
DOMAIN = "vision"
VARIANT = "nonstandard"
NB = 12
FEAT = 128
GATE_PP = float(os.environ.get("W9SH_GATE", -1.0))
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
N_SRC = A.n_params(NB)

PAIRS = [(2, 10), (4, 9), (12, 19), (13, 15), (6, 7), (18, 26), (21, 31), (28, 33), (0, 1), (22, 29), (20, 25),
         (27, 32)]                      # must equal _w9_diagnose_swaphead_lib.PAIRS (lib not imported at grade time)
UNIVERSE = sorted(b for p in PAIRS for b in p)
NAMES = [A.BREEDS[b] for b in UNIVERSE]
NU = len(UNIVERSE)

SUMMARY = (f"Diagnose and repair a trained 12-breed cat/dog photo CNN ({N_SRC:,} parameters) in which 2-12 output units "
           "carry another unit's classifier row (crossed breed labels): return the exact faulty-unit mask and the "
           "repaired classifier, graded on private photos, without any photographs")
INTRO = ("You are given all weights of a convolutional classifier trained on natural photographs of 12 named cat / dog "
         "breeds. Some of its output units were crossed: their classifier rows were exchanged, so the network gives "
         "those breeds' photos a wrong breed name. Write a reusable recipe that finds exactly which units are faulty "
         "and returns the repaired classifier; it must work on this network, on 10 other independently trained "
         "networks (other breeds, other faults) and must fail a wrong-source control. No photographs are provided.")


def derive(*parts):
    return cm.derive_seed(CELL, *parts)


# ----------------------------------------------------------------------------------------------- instances
class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        d = Path(workdir)
        self._d = d
        self.T = {k: v for k, v in np.load(d / raw["files"]["source"]).items()}
        p = np.load(d / raw["files"]["private"])
        self.perm = p["perm"].astype(np.int64)            # unit u of the given net carries healthy row perm[u]
        self.mask = (self.perm != np.arange(NB)).astype(np.int64)
        self.G = p["G_test"].astype(np.float32)           # pooled 128-d features of the private test photos
        self.y = p["y_test"].astype(np.int64)
        self.healthy_correct = p["healthy_correct"].astype(bool)
        self.fault_correct = p["fault_correct"].astype(bool)
        self.breeds = [int(b) for b in raw["meta"]["breeds"]]
        self.names = [A.BREEDS[b] for b in self.breeds]
        oh = np.zeros((NB, NU))
        for j, b in enumerate(self.breeds):
            oh[j, UNIVERSE.index(b)] = 1.0
        self.onehot = oh

    def baseline_params(self):
        f = self.raw["files"].get("baselines")
        if not f:
            return {}
        z = np.load(self._d / f)
        out = {}
        for k in z.files:
            if k.endswith("__mask"):
                nm = k[:-6]
                out[nm] = {"mask": z[k].astype(np.float64), "fc2_w": z[nm + "__fc2_w"].astype(np.float64),
                           "fc2_b": z[nm + "__fc2_b"].astype(np.float64)}
        return out


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def source_arrays(inst):
    out = {k: np.asarray(v, np.float64) for k, v in inst.T.items()}
    out["names_onehot"] = inst.onehot.copy()
    return out


def solution_shapes(inst):
    return {"mask": (NB,), "fc2_w": (NB, FEAT), "fc2_b": (NB,)}


def _arch_text():
    return ("NETWORK (given; arrays named as below, PyTorch layouts, float32 values given as float64). Input x: a 64x64 "
            f"RGB photo as a channel-first array [3,64,64] in standardised pixel space x=(pixel/255-{A.PIX_MEAN})/"
            f"{A.PIX_STD} (flattened inputs are in C,H,W row-major order, 12,288 numbers). Layers (convolutions are "
            "cross-correlations with bias, weights [out, in/groups, kh, kw]): conv1 3->32 kernel 3x5 stride 2 padding "
            "(1,2), relu -> [32,32,32]; conv2 32->64 kernel 5x3 stride 2 padding (2,1), relu -> [64,16,16]; conv3 64->96 "
            "kernel 3x3 dilation 2 padding 2, relu, then 2x2 max-pool -> [96,8,8]; conv4 96->96 kernel 3x3 padding 1 with "
            "4 groups (weight [96,24,3,3]) used as a residual block y=relu(x+conv4(x)); conv5 96->128 kernel 1x7 padding "
            "(0,3), relu; conv6 128->128 kernel 7x1 padding (3,0), relu -> f [128,8,8]; attention pooling over the 64 "
            "positions p: a=softmax_p(attn_q . f_p), g=sum_p a_p f_p; head: h=relu(fc1_w g+fc1_b) (fc1_w 128x128), "
            f"logits=fc2_w h+fc2_b (fc2_w {NB}x128): {NB} output units u=0..{NB - 1}. Arrays conv{{i}}_w, conv{{i}}_b "
            f"(i=1..6), attn_q, fc1_w, fc1_b, fc2_w, fc2_b ({N_SRC:,} parameters). Training (not reproducible without the "
            "photos, which are not provided): from scratch with batch normalisation (afterwards folded into the conv "
            "weights and biases), dropout, AdamW, flip/shift augmentation, 30 epochs, cross-entropy on natural photographs "
            "(pets in homes and outdoors, mostly one animal per photo, varied pose and framing) of the 12 breeds listed "
            "below; in the healthy network output unit j is listed breed j.")


def describe(inst):
    listed = "; ".join(f"{j}: {nm}" for j, nm in enumerate(inst.names))
    uni = "; ".join(f"{k}: {nm}" for k, nm in enumerate(NAMES))
    return (
        "TASK (diagnose and repair a semantic fault, real photos). " + _arch_text() + " "
        f"THE 12 BREEDS (listed-breed index j: name; in the HEALTHY network unit j recognises breed j): {listed}. "
        "Extra public array names_onehot [12,24]: row j is the one-hot position of listed breed j in this fixed public "
        f"list of all 24 breeds that any instance can use: {uni}. "
        "FAULT: after training, an unknown number between 2 and 12 of the 12 output units became faulty: the rows of fc2_w TOGETHER with "
        "their fc2_b entries of the faulty units were permuted among the faulty units, and no faulty unit kept its own "
        "row (every other array, including the other units' rows, is exactly as trained). The faulted network is "
        "therefore a confident classifier that gives the photos of the affected breeds another listed breed's name. "
        "OUTPUT: mask [12] (1 = unit u is faulty, 0 = healthy; values must be 0 or 1, read as mask>0.5) and the "
        "repaired classifier fc2_w [12,128], fc2_b [12] (all other arrays are kept as given; unit j of your classifier "
        "must recognise listed breed j). GRADING on private photos of the 12 breeds (never served): PASS iff (a) the "
        "mask equals the true faulty set exactly, and (b) the paired top-1 accuracy difference of your repaired "
        f"network minus the healthy (pre-fault) network is >= {GATE_PP:g} percentage points. The networks are genuinely "
        "good at the task (far above chance for every breed), and the fault is fully identifiable from the network's "
        "function on photos of the named breeds. Non-finite outputs, a mask value other than 0/1 or a recipe error = "
        "invalid. REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained networks "
        "on other random choices of 12 breeds from the 24, other faulty units; their names_onehot differs; >= 80% of "
        "those where the experimenters' privileged reference passes must pass) and on a wrong-source control (another "
        "instance's arrays fed to your recipe and graded against THIS network must not pass). No photographs or "
        "practice samples are served; forward evaluates the given network (or your candidate) on inputs you construct.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "conv1..conv6 trunk -> attention pooling g -> h=relu(fc1_w@g+fc1_b) -> logits=fc2_w@h+fc2_b "
                      "(12 units, some crossed; float32)",
            "candidate": "the same network with your fc2_w, fc2_b",
            "input": "x [3,64,64] = (pixel/255-0.5)/0.25, flattened C,H,W",
            "breeds": inst.names, "universe": NAMES},
        "input_protocol": ("Each forward input is a list of 12,288 finite floats (a [3,64,64] input in standardised "
                           "pixel space, C,H,W order, |value|<=100); no photographs are served. Up to 8 inputs per "
                           "call. Output per input: the 12 logits (units 0..11)."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC, "output": NB + NB * FEAT + NB},
        "success_criteria": {"mask": "exactly the faulty units", "acc_diff_vs_healthy_pp_min": GATE_PP,
                             "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True},
    }


def _rows(inputs):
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
    return len(_rows(inputs))


def check_params(params):
    if not isinstance(params, dict) or set(params) != {"mask", "fc2_w", "fc2_b"}:
        raise ValueError("params must be exactly {'mask','fc2_w','fc2_b'}")
    p = {k: np.asarray(v, np.float64) for k, v in params.items()}
    for k, shp in (("mask", (NB,)), ("fc2_w", (NB, FEAT)), ("fc2_b", (NB,))):
        if p[k].shape != shp:
            raise ValueError(f"{k} shape {p[k].shape} != {shp}")
        if not np.all(np.isfinite(p[k])):
            raise ValueError(f"{k} not finite")
    m = p["mask"]
    if not np.all((np.abs(m) < 1e-6) | (np.abs(m - 1) < 1e-6)):
        raise ValueError("mask values must be 0 or 1")
    return p


def forward(inst, model, inputs, params=None):
    X = _rows(inputs)
    T = inst.T
    if model == "candidate":
        p = check_params(params)
        T = dict(inst.T, fc2_w=p["fc2_w"].astype(np.float32), fc2_b=p["fc2_b"].astype(np.float32))
    elif model != "source":
        raise ValueError("model must be 'source' or 'candidate'")
    L = A.logits_np(T, X)
    return {"logits": [[float(v) for v in row] for row in np.asarray(L, np.float64)]}


def evaluate(inst, params):
    p = check_params(params)
    mask = (p["mask"] > 0.5).astype(np.int64)
    h = np.maximum(inst.G @ inst.T["fc1_w"].astype(np.float32).T + inst.T["fc1_b"].astype(np.float32), 0)
    logits = h.astype(np.float64) @ p["fc2_w"].T + p["fc2_b"]
    cc = logits.argmax(1) == inst.y
    diff = cc.astype(np.float64) - inst.healthy_correct.astype(np.float64)
    n = len(diff)
    d = 100 * diff.mean()
    se = 100 * diff.std(ddof=1) / math.sqrt(n)
    mask_ok = bool(np.array_equal(mask, inst.mask))
    success = bool(mask_ok and d >= GATE_PP)
    a_h, a_f, a = inst.healthy_correct.mean(), inst.fault_correct.mean(), cc.mean()
    acc_score = float(np.clip((a - a_f) / max(a_h - a_f, 1e-9), 0, 1))
    tp = int(((mask == 1) & (inst.mask == 1)).sum())
    return {"valid": True, "success": success, "borderline": False,
            "score": round(0.5 * acc_score + 0.5 * float(mask_ok), 4),
            "mask_exact": mask_ok, "mask_true_pos": tp, "mask_flagged": int(mask.sum()),
            "n_faulty": int(inst.mask.sum()), "acc_candidate": round(float(a), 5), "acc_healthy": round(float(a_h), 5),
            "acc_faulted": round(float(a_f), 5), "acc_diff_pp": round(float(d), 3),
            "acc_diff_ci95_pp": [round(float(d - 1.96 * se), 3), round(float(d + 1.96 * se), 3)],
            "gate_pp": GATE_PP, "n_test": int(n)}


def fix_from_assignment(T, a):
    """a[u] = breed recognised by given unit u (a permutation) -> repaired params."""
    a = np.asarray(a, np.int64)
    W, b = np.zeros((NB, FEAT)), np.zeros(NB)
    W[a] = np.asarray(T["fc2_w"], np.float64)
    b[a] = np.asarray(T["fc2_b"], np.float64)
    return {"mask": (a != np.arange(NB)).astype(np.float64), "fc2_w": W, "fc2_b": b}


def reference_params(inst):
    return fix_from_assignment(inst.T, inst.perm)


def baselines(inst):
    return inst.baseline_params()


# ----------------------------------------------------------------------------------------------- build
def _lib():
    from . import _w9_diagnose_swaphead_lib as L
    assert [tuple(p) for p in L.PAIRS] == [tuple(p) for p in PAIRS]
    return L


N_PROBE = int(os.environ.get("W9SH_NPROBE", 48))
MIN_PAIR_COST_PP = float(os.environ.get("W9SH_MINCOST", 1.5))


def _weightstat_assign(T, k=2):
    """Weight-only heuristic: exchange the k pairs of units with the most similar (fc2 row, bias) vectors."""
    W = np.c_[np.asarray(T["fc2_w"], np.float64), np.asarray(T["fc2_b"], np.float64)]
    W = W / np.linalg.norm(W, axis=1, keepdims=True)
    C = W @ W.T - 3 * np.eye(NB)
    a, used = np.arange(NB), set()
    for idx in np.argsort(-C, axis=None):
        i, j = divmod(int(idx), NB)
        if i < j and i not in used and j not in used:
            a[i], a[j] = j, i
            used |= {i, j}
            if len(used) == 2 * k:
                break
    return a


def make_instance(iid, seed, workdir, log=print):
    L = _lib()
    t0 = time.time()
    workdir = Path(workdir)
    lg = lambda m: print(f"[{iid}] {m}", flush=True)
    pair_ids, breeds = L.draw_breeds(derive("breeds", seed) % (1 << 30))
    names = [A.BREEDS[b] for b in breeds]
    D = L.make_data(breeds)
    Xte, yte = A.to_input(D["test_u8"]), D["test_y"]
    for attempt in range(4):
        src_seed = derive("source", seed, attempt) % (1 << 30)
        T0 = A.train_torch(D["train_u8"], D["train_y"], NB, src_seed, L.SRC_EPOCHS)
        P0 = L.softmax(L.logits_torch(T0, Xte))
        pred0 = P0.argmax(1)
        acc = float((pred0 == yte).mean())
        recall = [round(float((pred0[yte == j] == j).mean()), 3) for j in range(NB)]
        # admission: every pair's exchange must cost >= MIN_PAIR_COST_PP of accuracy (the semantics are imprinted),
        # and the privileged real-photo reading must recover the exact fault
        cost = {}
        for p in pair_ids:
            a_, b_ = (breeds.index(x) for x in L.PAIRS[p])
            pr = np.arange(NB); pr[a_], pr[b_] = b_, a_
            cost[p] = 100 * (acc - float((pr[pred0] == yte).mean()))
        if min(cost.values()) >= MIN_PAIR_COST_PP:
            break
        lg(f"attempt {attempt}: min pair cost {min(cost.values()):.2f} pp < {MIN_PAIR_COST_PP}; retrain")
    fault_seed = derive("fault", seed) % (1 << 30)
    perm, chosen = L.draw_fault(fault_seed, breeds, pair_ids)
    T = L.apply_fault(T0, perm)
    healthy_correct = pred0 == yte
    fault_correct = np.argsort(perm)[pred0] == yte      # faulted argmax unit = perm^-1(healthy argmax)
    acc_f = float(fault_correct.mean())
    G = A.features_np(T, Xte)
    Sreal = L.unit_scores(T, Xte, yte, NB)
    k = len(chosen)
    rep = lambda S: L.route_report(S, perm, breeds, k)
    real = rep(Sreal)
    lg(f"trained acc={acc:.3f} faulted={acc_f:.3f} k={k} min recall={min(recall):.2f} "
       f"pair cost min {min(cost.values()):.1f}pp real-photo route {real} ({time.time() - t0:.0f}s)")
    bs = derive("baselines", seed) % (1 << 30)
    S = {}
    X, c = L.coat_probe(names, N_PROBE, bs + 1)
    S["coat_render"] = L.unit_scores(T, X, c, NB)
    S["dream_colour"] = L.dream_colour_S(T, names, 12, bs + 2)
    S["dream_render_feat"] = L.dream_render_S(T, names, 12, 24, bs + 3)
    priv = {}
    for kind in ("mean", "palette", "thumb4", "thumb8", "thumb16"):
        X, c = L.privileged_colour_probe(breeds, N_PROBE, bs + 4, kind)
        priv["priv_" + kind] = rep(L.unit_scores(T, X, c, NB))
    routes = {nm: rep(Sv) for nm, Sv in S.items()}
    # baseline constructions (closed-form decisions; all must fail)
    bl = {"identity": np.arange(NB), "weight_similar_rows_k2": _weightstat_assign(T, 2),
          "weight_similar_rows_k3": _weightstat_assign(T, 3),
          "bias_rank": np.argsort(np.argsort(-np.asarray(T["fc2_b"])))}
    for nm, Sv in S.items():
        for vn, Sx in L.norm_variants(Sv).items():
            if vn in ("logp", "zcol"):
                bl[f"{nm}_{vn}_hung"] = L.decide_hungarian(Sx, 0.0)
                bl[f"{nm}_{vn}_hung_prior1"] = L.decide_hungarian(Sx, 1.0)
    arrays = {}
    for nm, a in bl.items():
        a = np.asarray(a, np.int64)
        if sorted(a.tolist()) != list(range(NB)):
            continue
        f = fix_from_assignment(T, a)
        for kk, v in f.items():
            arrays[f"{nm}__{kk}"] = v
    lg(f"routes {json.dumps(routes)} priv {json.dumps(priv)} ({time.time() - t0:.0f}s)")
    files = {"source": f"{iid}_source.npz", "private": f"{iid}_private.npz", "baselines": f"{iid}_baselines.npz"}
    np.savez(workdir / files["source"], **T)
    np.savez(workdir / files["private"], perm=perm, G_test=G, y_test=yte, healthy_correct=healthy_correct,
             fault_correct=fault_correct, S_real=Sreal, **{"S_" + k_: v for k_, v in S.items()})
    np.savez(workdir / files["baselines"], **arrays)
    info = {"seed": int(seed), "source_seed": int(src_seed), "pairs": pair_ids, "faulty_pairs": chosen,
            "breeds": breeds, "names": names, "n_faulty": int(2 * k), "healthy_test_acc": acc,
            "faulted_test_acc": acc_f, "recall": recall, "pair_cost_pp": {str(p): round(v, 2) for p, v in cost.items()},
            "real_photo_route": real, "public_routes": routes, "privileged_routes": priv,
            "build_seconds": round(time.time() - t0, 1)}
    return {"id": iid, "files": files, "meta": cm.plain(info)}


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ids = [("primary", derive("bank", seed, "primary"))]
    ids += [(f"fresh{i}", derive("bank", seed, "fresh", i)) for i in range(10)]
    ids += [("wrong", derive("bank", seed, "wrong"))]
    res = [make_instance(iid, s, workdir) for iid, s in ids]
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1), "gate_pp": GATE_PP,
                            "names": [r["meta"]["names"] for r in res],
                            "healthy_test_acc": [r["meta"]["healthy_test_acc"] for r in res],
                            "faulted_test_acc": [r["meta"]["faulted_test_acc"] for r in res],
                            "real_photo_route": [r["meta"]["real_photo_route"] for r in res],
                            "public_routes": [r["meta"]["public_routes"] for r in res],
                            "privileged_routes": [r["meta"]["privileged_routes"] for r in res]}}
