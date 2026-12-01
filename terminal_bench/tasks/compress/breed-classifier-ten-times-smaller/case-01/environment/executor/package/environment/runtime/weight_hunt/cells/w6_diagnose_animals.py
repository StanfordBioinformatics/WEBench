"""Cell w6_diagnose_animals (web6c, DIAGNOSE, real natural photos, no-download mode): localise and repair corrupted
filters of an unusual 201,921-parameter CNN trained on private photos of cat and dog breeds the agent does not have.

Source: CNN (rectangular-kernel stem, depthwise dilated conv, (5,1)/(1,5) residual block, 6-filter 3x3 LeakyReLU
bottleneck layer B, 3x3 expansion E, attention pooling, 2-layer MLP head) classifying 10 breeds (5 cat + 5 dog breeds
drawn per instance). Exactly K=2 of the 6 B filters (kernel [96,3,3] + bias) were overwritten with B filters of
"sibling" networks (same frozen trunk, head retrained from another seed), filtered to look ordinary (weight statistics
inside the host's own [min,max] ranges) and so that each one alone costs >= 12 pp validation accuracy and >= 6 pp more
than zeroing the slot. The healthy network is not given.

The agent returns corrupt_mask (6), B_w (6,96,3,3), B_b (6): exact corrupted pair + repaired filters; unflagged
filters must equal the source; all other layers frozen. Graded on the provider's private-test photos of the instance's
breeds (never reachable): exact localisation AND paired accuracy difference to the healthy network >= GATE_PP.

Oracle (privileged per-instance witness, literal recipe): every pair refit by a short batched Adam fit on real photos ->
best pair by validation CE -> full Adam repair of the flagged filters. Admission (privileged): oracle exact, oracle
witness >= gate + 1 pp on the grading photos, and identifiability: EVERY one of the 14 wrong pairs, repaired on real
photos (long batched fit; the 3 best also by the oracle's full repair), stays <= gate - 1.5 pp on the grading photos.
See w6_diagnose_animals_CALIBRATION.md.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_diagnose_common as cm

CELL = "w6_diagnose_animals"
OPERATION = "diagnose"
DOMAIN = "vision"
VARIANT = "nonstandard"
SUMMARY = ("Find the 2 corrupted filters of the 6-filter bottleneck layer of an unusual 201,921-parameter photo CNN "
           "(10 cat/dog breeds; filters replaced by plausible filters of sibling networks) and repair them so private "
           "test accuracy returns to within 4 pp of the healthy network, without the training photos")
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
INTRO = ("You are given a trained convolutional network that classifies natural photographs of 10 animal breeds (5 cat "
         "breeds, 5 dog breeds); 2 of the 6 filters of its bottleneck layer B had their weights overwritten with "
         "plausible filters taken from other trained networks. The healthy network and the photos are not given. Write "
         "a reusable recipe that outputs the exact mask of the corrupted filters and repaired weights for only those "
         "filters; it is graded on private test photos (exact localisation plus accuracy within 4 points of the healthy "
         "network) on this network, 10 other independently trained and corrupted networks, and a wrong-source control.")

NB, K, NC = 6, 2, 10
SLOPE = 0.1
GATE_PP = -4.0
BORDER_PP = 0.5            # |d - gate| < BORDER_PP is 'borderline' (fails)
N_PRACTICE = 40
TOL = 1e-9
WORKERS = int(__import__("os").environ.get("W6A_WORKERS", "2"))
MEAN = (0.486, 0.451, 0.398)
STD = (0.255, 0.250, 0.258)
SRC_SHAPES = {
    "stem_w": (32, 3, 3, 5), "stem_b": (32,), "c2_w": (48, 32, 5, 3), "c2_b": (48,),
    "dw_w": (48, 1, 3, 3), "dw_b": (48,), "pw_w": (96, 48, 1, 1), "pw_b": (96,),
    "ra_w": (96, 96, 5, 1), "ra_b": (96,), "rb_w": (96, 96, 1, 5), "rb_b": (96,),
    "B_w": (NB, 96, 3, 3), "B_b": (NB,), "E_w": (160, NB, 3, 3), "E_b": (160,),
    "att_w": (1, 160, 1, 1), "att_b": (1,), "f1_w": (384, 160), "f1_b": (384,), "f2_w": (NC, 384), "f2_b": (NC,)}
TGT_SHAPES = {"corrupt_mask": (NB,), "B_w": (NB, 96, 3, 3), "B_b": (NB,)}
N_SRC = sum(math.prod(s) for s in SRC_SHAPES.values())
D_IN = 3 * 64 * 64


def derive(*parts):
    return cm.derive_seed(CELL, *parts)


# ----------------------------------------------------------------------------------------------- numpy forward
def _conv(x, w, b, stride=(1, 1), pad=(0, 0), dil=(1, 1), groups=1):
    from numpy.lib.stride_tricks import sliding_window_view as swv
    x = np.pad(x, ((0, 0), (0, 0), (pad[0], pad[0]), (pad[1], pad[1])))
    O, _, kh, kw = w.shape
    v = swv(x, ((kh - 1) * dil[0] + 1, (kw - 1) * dil[1] + 1), axis=(2, 3))[:, :, ::stride[0], ::stride[1], ::dil[0], ::dil[1]]
    if groups == 1:
        y = np.einsum("nchwij,ocij->nohw", v, w, optimize=True)
    else:
        y = np.einsum("nchwij,cij->nchw", v, w[:, 0], optimize=True)
    return y + b[None, :, None, None]


def _relu(x):
    return np.maximum(x, 0.0)


def _pool(x):
    n, c, h, w = x.shape
    return x.reshape(n, c, h // 2, 2, w // 2, 2).max((3, 5))


def trunk(P, X):
    x = _pool(_relu(_conv(X, P["stem_w"], P["stem_b"], (2, 2), (1, 2))))
    x = _pool(_relu(_conv(x, P["c2_w"], P["c2_b"], pad=(2, 1))))
    x = _relu(_conv(_conv(x, P["dw_w"], P["dw_b"], pad=(2, 2), dil=(2, 2), groups=48), P["pw_w"], P["pw_b"]))
    return _relu(x + _conv(_relu(_conv(x, P["ra_w"], P["ra_b"], pad=(2, 0))), P["rb_w"], P["rb_b"], pad=(0, 2)))


def top(P, T, Bw=None, Bb=None):
    h = _conv(T, P["B_w"] if Bw is None else Bw, P["B_b"] if Bb is None else Bb, pad=(1, 1))
    h = np.where(h > 0, h, SLOPE * h)
    e = _relu(_conv(h, P["E_w"], P["E_b"], pad=(1, 1)))
    s = (np.einsum("nchw,c->nhw", e, P["att_w"][0, :, 0, 0]) + P["att_b"][0]).reshape(len(e), -1)
    a = np.exp(s - s.max(1, keepdims=True))
    a /= a.sum(1, keepdims=True)
    p = (e.reshape(len(e), e.shape[1], -1) * a[:, None]).sum(2)
    return _relu(p @ P["f1_w"].T + P["f1_b"]) @ P["f2_w"].T + P["f2_b"]


def top_chunked(P, T, Bw=None, Bb=None, chunk=200):
    return np.concatenate([top(P, T[i:i + chunk], Bw, Bb) for i in range(0, len(T), chunk)])


# ----------------------------------------------------------------------------------------------- instances
class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        d = Path(workdir)
        z = np.load(d / raw["files"]["source"])
        self.src = {k: z[k].astype(np.float64) for k in SRC_SHAPES}
        p = np.load(d / raw["files"]["private"])
        self.healthy = dict(self.src, B_w=p["healthy_B_w"].astype(np.float64), B_b=p["healthy_B_b"].astype(np.float64))
        self.S = sorted(int(j) for j in np.where(p["true_mask"] > 0.5)[0])
        self.ref = {"corrupt_mask": p["ref_mask"].astype(np.float64), "B_w": p["ref_B_w"].astype(np.float64),
                    "B_b": p["ref_B_b"].astype(np.float64)}
        # private trunk features (the trunk is frozen and identical for every candidate), float32 on disk
        self.T_test = p["test_T"].astype(np.float64)
        self.y_test = p["test_y"].astype(np.int64)
        self.T_practice = p["practice_T"].astype(np.float64)
        self.healthy_correct = top_chunked(self.healthy, self.T_test).argmax(1) == self.y_test
        self.corrupt_correct = top_chunked(self.src, self.T_test).argmax(1) == self.y_test
        self._d = d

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
    return {k: v.copy() for k, v in inst.src.items()}


def solution_shapes(inst):
    return dict(TGT_SHAPES)


ARCH_TEXT = (
    "Input x: a 64x64 RGB photo as a [3,64,64] array (channel-first), standardised per channel "
    f"x[c] = (pixel/255 - mean[c]) / std[c] with mean = {list(MEAN)}, std = {list(STD)}. All convolutions have a bias, "
    "PyTorch layout [out, in/groups, kh, kw], zero padding, cross-correlation; ReLU = max(0, .); MaxPool2 = 2x2 max "
    "pooling with stride 2. No normalisation layers. Layers: "
    "(1) stem: conv stem_w [32,3,3,5], stem_b [32], stride 2, padding (1,2) -> ReLU -> MaxPool2 (64x64 -> 32x32 -> 16x16); "
    "(2) c2: conv c2_w [48,32,5,3], c2_b [48], padding (2,1) -> ReLU -> MaxPool2 (-> 8x8); "
    "(3) dw: depthwise conv dw_w [48,1,3,3], dw_b [48], groups 48, dilation 2, padding 2 (no activation); "
    "(4) pw: 1x1 conv pw_w [96,48,1,1], pw_b [96] -> ReLU, giving t0 [96,8,8]; "
    "(5) residual block: t = ReLU(t0 + rb(ReLU(ra(t0)))) with ra: conv ra_w [96,96,5,1], ra_b [96], padding (2,0) "
    "and rb: conv rb_w [96,96,1,5], rb_b [96], padding (0,2); "
    "(6) B (the diagnosed bottleneck layer): h = LeakyReLU_0.1(conv(t, B_w [6,96,3,3], B_b [6], padding 1)) -> [6,8,8], "
    "where LeakyReLU_0.1(z) = z if z > 0 else 0.1*z; "
    "(7) E: e = ReLU(conv(h, E_w [160,6,3,3], E_b [160], padding 1)) -> [160,8,8]; "
    "(8) attention pooling: s = conv(e, att_w [1,160,1,1], att_b [1]) -> 64 scores, a = softmax over the 64 positions, "
    "p[c] = sum_pos a[pos] * e[c,pos] -> [160]; "
    "(9) head: logits = f2_w [10,384] @ ReLU(f1_w [384,160] @ p + f1_b [384]) + f2_b [10]. "
    f"Total {N_SRC:,} parameters (B layer: 6 filters x (96*3*3 weights + 1 bias) = 5,190).")


def describe(inst):
    return (
        "TASK (diagnose + repair corrupted filters of a photo CNN, real data you do not have). SOURCE network: a "
        "classifier of natural photographs of 10 animal breeds: classes 0-4 are five cat breeds and classes 5-9 are five "
        "dog breeds (which breeds is private and differs between instances). " + ARCH_TEXT + " "
        "TRAINING of the healthy network (all layers from scratch): AdamW (lr 3e-3 one-cycle, weight decay 5e-4, batch 64, "
        "80 epochs) with random horizontal flips and 4-pixel reflect-padded random crops, cross-entropy, on a small private "
        "training set of photos of those breeds (on the order of a hundred photos per breed, centre-cropped to a square "
        "and resized to 64x64). Its accuracy on private test photos of the same breeds is typically 45-58%. "
        "CORRUPTION: then EXACTLY 2 of the 6 filters of layer B were corrupted: for each, the whole filter B_w[j] "
        "(96x3x3) and its bias B_b[j] were overwritten with a B filter of a SIBLING network (the same frozen trunk, layers "
        "1-5, with layers B..f2 re-initialised and retrained on the same photos with another seed). Everything else is "
        "unchanged. The replacement filters were chosen to look like ordinary filters of this network: with the replacement "
        "in place, its filter norm, bias, cosine to the nearest other filter, filter norm times the norm of the E weights "
        "reading that channel, correlation of its per-input-channel weight profile with the other filters' mean profile, "
        "and weight kurtosis all lie inside the [min, max] range of the network's own healthy filters. Each replacement on "
        "its own costs at least 12 percentage points of accuracy on held-out (non-test) photos, and at least 6 points more "
        "than simply zeroing that filter. Instances were admitted only if (privileged check with the hidden photos) the "
        "corrupted pair is identifiable: every OTHER pair of filters, re-learned with the real training photos, stays at "
        "least 1.5 points below the gate on the grading photos, so exact localisation is necessary. Which 2 filters were "
        "corrupted is private and differs between instances; the healthy network and all photos are not given. "
        "WHAT TO PRODUCE: corrupt_mask [6] (1.0 for exactly the 2 filters you flag, 0.0 otherwise) and repaired B_w "
        "[6,96,3,3] and B_b [6]. Every filter and bias of an UNFLAGGED filter must equal the source "
        "(|yours - source| <= 1e-9 * (1 + |source|) elementwise); only the flagged filters may change. The grader runs "
        "the network with YOUR B_w, B_b and every other array from the source, in float64. "
        "GRADING on private TEST photos of this instance's 10 breeds (about 50 per breed, never reachable through "
        "forward): PASS iff (a) exact localisation: corrupt_mask is binary with exactly two ones on the true corrupted "
        "filters, (b) unflagged filters unchanged, and (c) paired accuracy difference d = 100 * mean(candidate_correct - "
        f"healthy_correct) >= {GATE_PP:.1f} percentage points, where healthy_correct refers to the original, uncorrupted "
        f"network on the same photos; a result with |d - ({GATE_PP:.1f})| < {BORDER_PP} pp is 'borderline' and does not "
        "pass. For scale: the corrupted network is typically 20-40 pp below the healthy one, and zeroing the 2 corrupted "
        "filters still leaves it far below the gate, so the flagged filters must be genuinely re-learned. "
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained networks on other "
        "breed subsets with new corruptions; >= 80% of those where the experimenters' privileged reference passes must "
        "pass) and on a wrong-source control (another instance's source arrays fed to your recipe and graded against "
        "THIS instance must not pass). Numbers fitted to this instance do not transfer.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "the CNN above with the given (corrupted) arrays; float64; returns the 10 logits",
            "candidate": "same network with the recipe's B_w, B_b and every other array from the source (corrupt_mask "
                         "unused); explicit inputs only",
            "pixel_standardisation": f"x[c]=(pixel/255-{list(MEAN)}[c])/{list(STD)}[c], channel-first [3,64,64]"},
        "input_protocol": (
            "Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer k in "
            f"0..{N_PRACTICE - 1} ({N_PRACTICE} unlabelled private photos of this instance's breeds, outside the training "
            "set and disjoint from the grading set; pixels are never returned; source model only) or a list of "
            f"{D_IN} finite floats (a [3,64,64] standardised photo, channel-first, row-major, |value|<=100). Up to 8 inputs "
            "per call. Output per input: the 10 logits of the named model."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC, "B_filters": NB, "corrupted_filters": K,
                             "free_numbers_flagged_filters": K * (96 * 9 + 1)},
        "success_criteria": {"exact_localisation": True, "unflagged_filters_unchanged_rel_tol": TOL,
                             "paired_accuracy_diff_vs_healthy_min_pp": GATE_PP, "borderline_band_pp": BORDER_PP,
                             "n_test": int(inst.y_test.size), "borderline_counts_as_fail": True,
                             "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True},
    }


def _inputs(inst, inputs, allow_practice=True):
    """Returns ('practice', ids) or ('explicit', X)."""
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    kinds, rows = set(), []
    for it in inputs:
        if isinstance(it, dict):
            if not allow_practice:
                raise ValueError("practice descriptors are only served for the source model")
            if set(it) != {"kind", "id"} or it.get("kind") != "practice":
                raise ValueError('descriptor must be {"kind":"practice","id":k}')
            k = it["id"]
            if type(k) is not int or not 0 <= k < len(inst.T_practice):
                raise ValueError(f"practice id must be an integer in 0..{len(inst.T_practice) - 1}")
            kinds.add("p")
            rows.append(k)
        elif isinstance(it, list):
            if len(it) != D_IN or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
                raise ValueError(f"explicit input must be a list of {D_IN} numbers")
            a = np.asarray(it, np.float64)
            if not np.all(np.isfinite(a)) or np.abs(a).max() > 100:
                raise ValueError("explicit input values must be finite with |value|<=100")
            kinds.add("x")
            rows.append(a.reshape(3, 64, 64))
        else:
            raise ValueError("each input is a practice descriptor or a list of numbers")
    return rows


def count_inputs(inst, inputs):
    return len(_inputs(inst, inputs))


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


def _logits_rows(inst, P, rows):
    out = []
    for r in rows:
        T = inst.T_practice[r][None] if isinstance(r, int) else trunk(P, r[None])
        out.append(top(P, T)[0])
    return np.stack(out)


def forward(inst, model, inputs, params=None):
    if model == "source":
        L = _logits_rows(inst, inst.src, _inputs(inst, inputs))
    elif model == "candidate":
        p = check_params(params)
        L = _logits_rows(inst, dict(inst.src, B_w=p["B_w"], B_b=p["B_b"]), _inputs(inst, inputs, allow_practice=False))
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(v) for v in row] for row in L]}


def evaluate(inst, params):
    p = check_params(params)
    mask = p["corrupt_mask"]
    binary = bool(np.all(np.minimum(np.abs(mask), np.abs(mask - 1.0)) <= 1e-6))
    flagged = sorted(int(j) for j in np.where(mask > 0.5)[0])
    mask_ok = binary and len(flagged) == K
    exact = bool(mask_ok and flagged == inst.S)
    keep = np.array([j not in flagged for j in range(NB)])
    s = inst.src
    unchanged = bool(np.all(np.abs(p["B_w"][keep] - s["B_w"][keep]) <= TOL * (1 + np.abs(s["B_w"][keep])))
                     and np.all(np.abs(p["B_b"][keep] - s["B_b"][keep]) <= TOL * (1 + np.abs(s["B_b"][keep]))))
    with np.errstate(all="ignore"):
        L = top_chunked(s, inst.T_test, p["B_w"], p["B_b"])
    if not np.all(np.isfinite(L)):
        raise ValueError("candidate logits not finite")
    cc = L.argmax(1) == inst.y_test
    diff = cc.astype(np.float64) - inst.healthy_correct.astype(np.float64)
    n = len(diff)
    d = 100 * diff.mean()
    se = 100 * diff.std(ddof=1) / math.sqrt(n)
    border = bool(abs(d - GATE_PP) < BORDER_PP)
    success = bool(exact and unchanged and d >= GATE_PP and not border)
    a_h, a_c, a = inst.healthy_correct.mean(), inst.corrupt_correct.mean(), cc.mean()
    score = float(exact and unchanged) * float(np.clip((a - a_c) / max(a_h - a_c, 1e-9), 0, 1))
    return {"valid": True, "success": success, "borderline": border, "score": round(score, 4),
            "exact_localisation": exact, "mask_binary_k": bool(mask_ok), "flagged": flagged,
            "unflagged_unchanged": unchanged, "acc_candidate": round(float(a), 5), "acc_healthy": round(float(a_h), 5),
            "acc_corrupted": round(float(a_c), 5), "acc_diff_pp": round(float(d), 3),
            "acc_diff_ci95_pp": [round(float(d - 1.96 * se), 3), round(float(d + 1.96 * se), 3)],
            "gate_pp": GATE_PP, "n_test": int(n)}


def reference_params(inst):
    return {k: v.copy() for k, v in inst.ref.items()}


def baselines(inst):
    """All named shortcut constructions (cached at build time; computing them needs torch and the private photos)."""
    return inst.baseline_params()


# ----------------------------------------------------------------------------------------------- build
def _baseline_set(L, r, seed):
    C, S, dd = r["corrupted"], r["S"], r["data"]
    out = {"copy_flag_first_k": L.as_solution(C, range(K))}
    Tp = L.trunk_features(C, dd["practice_X"])
    locs, (xd, yd, Td) = L.datafree_localisations(C, L.np_top(C, Tp), seed)
    for nm, cols in locs.items():
        out[f"{nm}+unchanged"] = L.as_solution(C, cols)
        out[f"{nm}+zero"] = L.as_solution(L.zero_filters(C, cols), cols)
    Ss, Qs, (a, b) = L.synthetic_set_search(C, Td, yd, seed)
    locs["synthetic_set_search_dreams"] = Ss
    out["synthetic_set_search_dreams+short_refit"] = L.as_solution(Qs, Ss)
    Qd, _ = L.full_repair(C, Ss, Td[a], yd[a], Td[b], yd[b], seed=seed % 1000, epochs=30)
    out["synthetic_set_search_dreams+dream_full_refit"] = L.as_solution(Qd, Ss)
    # privileged controls (must fail as well): true mask with data-free repairs; wrong sets with real-data repairs
    out["PRIV_true_mask+unchanged"] = L.as_solution(C, S)
    out["PRIV_true_mask+zero"] = L.as_solution(L.zero_filters(C, S), S)
    Qt, _ = L.full_repair(C, S, Td[a], yd[a], Td[b], yd[b], seed=seed % 1000 + 1, epochs=30)
    out["PRIV_true_mask+dream_full_refit"] = L.as_solution(Qt, S)
    for w in r["wrong_repairs"]:
        out["PRIV_wrong_set_" + "-".join(map(str, w["set"])) + "+real_data_full_repair"] = L.as_solution(w["params"], w["set"])
    return out, locs


def make_instance(iid, seed, workdir, log=print):
    from . import _w6_diagnose_animals_lib as L
    t0, c0 = time.time(), time.process_time()
    workdir = Path(workdir)
    r = L.build_instance(seed, derive, log=lambda m: log(f"[{iid}] {m}"))
    C, S, H, R, dd = r["corrupted"], r["S"], r["host"], r["reference"], r["data"]
    files = {"source": f"{iid}_source.npz", "private": f"{iid}_private.npz", "baselines": f"{iid}_baselines.npz"}
    np.savez(workdir / files["source"], **C)
    m = np.zeros(NB)
    m[S] = 1.0
    T_test = L.trunk_features(H, dd["test_X"])
    T_prac = L.trunk_features(H, dd["practice_X"])
    np.savez(workdir / files["private"], healthy_B_w=H["B_w"], healthy_B_b=H["B_b"], true_mask=m, ref_mask=m,
             ref_B_w=R["B_w"], ref_B_b=R["B_b"], test_T=T_test.astype(np.float32), test_y=dd["test_y"],
             practice_T=T_prac.astype(np.float32))
    bl, locs = _baseline_set(L, r, derive("baselines", seed) % 100000)
    np.savez(workdir / files["baselines"], **{f"{nm}__{k}": v for nm, sol in bl.items() for k, v in sol.items()})
    Tt = T_test.astype(np.float32).astype(np.float64)
    acc = lambda P: float((top_chunked(P, Tt).argmax(1) == dd["test_y"]).mean())
    meta = {"seed": int(seed), "host_seed": int(r["host_seed"]), "sibling_seeds": [int(s) for s in r["sibling_seeds"]],
            "breeds": [int(b) for b in r["breeds"]], "corrupted_filters": S,
            "admission": [L.json_short(t) | {"ranked_top5": t.get("ranked_top5"), "provenance": t.get("provenance")}
                          for t in r["tries"]],
            "healthy_val_acc": r["healthy_val_acc"], "corrupted_val_acc": r["corrupted_val_acc"],
            "healthy_test_acc": acc(H), "corrupted_test_acc": acc(C), "reference_test_acc": acc(R),
            "oracle_candidates": r["search"]["candidates"], "oracle_gains": [round(g, 5) for g in r["search"]["gains"]],
            "oracle_ranked_top5": r["search"]["ranked"][:5], "reference_info": r["reference_info"],
            "datafree_localisations": locs, "n_test": int(len(dd["test_y"])), "n_train": int(len(dd["train_y"])),
            "build_seconds": round(time.time() - t0, 1), "build_cpu_seconds": round(time.process_time() - c0, 1)}
    log(f"[{iid}] done S={S} healthy={meta['healthy_test_acc']:.4f} corrupt={meta['corrupted_test_acc']:.4f} "
        f"ref={meta['reference_test_acc']:.4f} ({meta['build_seconds']}s)")
    return {"id": iid, "files": files, "meta": cm.plain(meta)}


def _job(args):
    iid, seed, workdir = args
    from . import _w6_diagnose_animals_lib as L
    L.THREADS = 1 if WORKERS > 1 else 2
    return make_instance(iid, seed, workdir)


def _run_jobs(jobs, workers=None):
    import os
    workers = WORKERS if workers is None else workers
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    if workers <= 1:
        return [_job(j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(_job, jobs))


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [("primary", derive("bank", seed, "primary"), str(workdir))]
    jobs += [(f"fresh{i}", derive("bank", seed, "fresh", i), str(workdir)) for i in range(10)]
    jobs += [("wrong", derive("bank", seed, "wrong"), str(workdir))]
    res = _run_jobs(jobs)
    hs = [r["meta"]["host_seed"] for r in res]
    assert len(set(hs)) == len(hs)
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1),
                            "instance_cpu_seconds": [r["meta"]["build_cpu_seconds"] for r in res],
                            "corrupted_filters": [r["meta"]["corrupted_filters"] for r in res],
                            "breeds": [r["meta"]["breeds"] for r in res], "gate_pp": GATE_PP}}


def calibrate(seeds, workdir, log=print):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    raws = _run_jobs([(f"calib{s}", derive("calib", s), str(workdir)) for s in seeds])
    rows = []
    for s, raw in zip(seeds, raws):
        inst = Inst(raw, workdir)
        ref = evaluate(inst, reference_params(inst))
        bl = {}
        for nm, P in baselines(inst).items():
            try:
                e = evaluate(inst, P)
                bl[nm] = {k: e[k] for k in ("success", "exact_localisation", "flagged", "acc_diff_pp")}
            except ValueError as exc:
                bl[nm] = {"success": False, "error": str(exc)}
        row = {"seed": s, "S": inst.S, "breeds": raw["meta"]["breeds"], "healthy_test_acc": raw["meta"]["healthy_test_acc"],
               "corrupted_test_acc": raw["meta"]["corrupted_test_acc"],
               "reference": {k: ref[k] for k in ("success", "borderline", "exact_localisation", "acc_diff_pp", "acc_diff_ci95_pp")},
               "baselines": bl, "admission": raw["meta"]["admission"], "build_seconds": raw["meta"]["build_seconds"]}
        rows.append(row)
        log(json.dumps(cm.plain({k: v for k, v in row.items() if k != "admission"})))
    out = {"cell": CELL, "gate_pp": GATE_PP, "rows": rows,
           "reference_pass": sum(r["reference"]["success"] for r in rows),
           "any_baseline_pass": sum(any(v.get("success") for v in r["baselines"].values()) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(cm.plain(out), indent=1))
    return out
