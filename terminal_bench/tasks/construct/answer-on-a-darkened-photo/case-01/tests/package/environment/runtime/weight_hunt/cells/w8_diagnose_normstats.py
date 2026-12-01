"""Cell w8_diagnose_normstats (web8, DIAGNOSE, hidden real blood-sample molecular profiles): localise AND fix a
corrupted input-standardisation layer.

Source: a person-identification network for UN-standardised blood-sample molecular profiles (96 features, log2
abundance) of 30 people. Its first layer is a per-feature standardisation z_f = clip((x_f - mean_f) / sd_f, -6, 6)
whose (mean_f, sd_f) were the mean and population sd of raw feature f over the network's training samples, followed by
a ReLU MLP 96-256-64-30. FAULT: a bookkeeping bug permuted the stored (mean, sd) PAIRS of exactly K=6 features among
themselves (random derangement). The marginal set of pairs is unchanged, so no pair looks abnormal; which features are
wrong, and what their right values are, is determined only by the real input distribution.
The agent returns mask [96] (exactly 6 ones), mean [96], sd [96]; unflagged entries must equal the source.

Well-posedness: an expert with an i.i.d. sample of the real inputs (no labels, no ids needed) computes each feature's
sample mean / sd, flags the 6 features whose stored pair disagrees (every corrupted feature is off by >= 1 sd in mean
or a factor >= 2 in sd, stated in the text; healthy features agree within sampling noise) and writes the sample
estimates. Shown empirically by the `expert_n100` privileged control (100 random samples) in the calibration.

Oracle (privileged PI rule, literal witness): the exact training-sample statistics of the flagged features.
See w8_diagnose_normstats_CALIBRATION.md.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_diagnose_common as cm

CELL = "w8_diagnose_normstats"
OPERATION = "diagnose"
DOMAIN = "tabular"
VARIANT = "standard"
D_IN, H1, H2, NC, K = 96, 256, 64, 30, 6
CLIP = 6.0
GATE_PP = -2.0
TOL_MEAN = 0.4             # |mean_c - mean_true| <= TOL_MEAN * sd_true
TOL_LOGSD = math.log(1.4)  # |ln(sd_c / sd_true)| <= ln 1.4
MIN_DEV_MEAN, MIN_DEV_SDRATIO = 1.0, 2.0
MIN_DROP_PP = 15.0
DATA = Path(__file__).resolve().parents[2] / "data_hunt" / "omics" / "omics_rawlog_w8.npz"
SUMMARY = (f"Find which {K} of the {D_IN} input-standardisation (mean, sd) pairs of a blood-profile person-identification "
           f"network were permuted among themselves and restore them, without the data or the healthy network")
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
INTRO = (f"You are given a trained person-identification network for blood-sample molecular profiles (input = {D_IN} "
         f"un-standardised log-abundance features; a per-feature standardisation layer, then a {D_IN}-{H1}-{H2}-{NC} "
         f"ReLU MLP) whose stored standardisation (mean, sd) pairs of exactly {K} features were permuted among "
         "themselves by a bookkeeping bug; the healthy network and the data are not given. Write a reusable recipe that "
         f"outputs the 0/1 mask of the {K} corrupted features and the restored means and sds; it is graded on the real "
         "data (exact mask, statistics within tolerance, accuracy within "
         f"{-GATE_PP:g} pp of the healthy network) on this network, 10 other independently trained and corrupted "
         "networks, and a wrong-source control.")

NET_KEYS = ("mean", "sd", "W1", "b1", "W2", "b2", "W3", "b3")
SRC_SHAPES = {"mean": (D_IN,), "sd": (D_IN,), "W1": (H1, D_IN), "b1": (H1,), "W2": (H2, H1), "b2": (H2,),
              "W3": (NC, H2), "b3": (NC,)}
TGT_SHAPES = {"mask": (D_IN,), "mean": (D_IN,), "sd": (D_IN,)}
N_NET = sum(math.prod(s) for k, s in SRC_SHAPES.items() if k not in ("mean", "sd"))
WORKERS = 2


def derive(*parts):
    return cm.derive_seed(CELL, *parts)


# ----------------------------------------------------------------------------------------------- numpy forward
def _std(P, X):
    return np.clip((np.asarray(X, np.float64) - P["mean"]) / P["sd"], -CLIP, CLIP)


def _logits_z(P, Z):
    h = np.maximum(Z @ P["W1"].T + P["b1"], 0.0)
    h = np.maximum(h @ P["W2"].T + P["b2"], 0.0)
    return h @ P["W3"].T + P["b3"]


def _logits(P, X):
    return _logits_z(P, _std(P, X))


def _assemble(src, p):
    P = {k: src[k].copy() for k in NET_KEYS}
    P["mean"] = p["mean"].copy()
    P["sd"] = p["sd"].copy()
    return P


# ----------------------------------------------------------------------------------------------- instances
class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        d = Path(workdir)
        z = np.load(d / raw["files"]["source"])
        self.src = {k: z[k].astype(np.float64) for k in SRC_SHAPES}
        p = np.load(d / raw["files"]["private"])
        self.true_mask = p["true_mask"].astype(bool)
        self.healthy = dict(self.src, mean=p["healthy_mean"].astype(np.float64), sd=p["healthy_sd"].astype(np.float64))
        D = np.load(d / raw["files"]["data"])
        self.X_test = D["test_X"].astype(np.float64)
        self.y_test = D["test_y"].astype(np.int64)
        self._X_train = D["train_X"].astype(np.float64)
        self.healthy_correct = (_logits(self.healthy, self.X_test).argmax(1) == self.y_test)
        self.damaged_correct = (_logits(self.src, self.X_test).argmax(1) == self.y_test)
        self._seed = int(self.meta["seed"])


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.src.items()}


def solution_shapes(inst):
    return dict(TGT_SHAPES)


def describe(inst):
    return (
        "TASK (diagnose and fix a corrupted normalisation layer, real data). SOURCE network: a person-identification "
        "classifier for blood-sample molecular profiles. Each input x is one blood sample of one person, described by "
        f"{D_IN} molecular abundance features in an arbitrary fixed order, encoded as log2(abundance + 1) and NOT "
        "standardised (typical values lie between about 0 and 30; missing measurements were replaced by the feature's "
        f"average; the features are light-tailed measurements without extreme outliers); the label is which of {NC} people (classes 0..{NC - 1}) gave the sample. Network (float64): "
        f"z = clip((x - mean) / sd, -{CLIP:g}, {CLIP:g}) elementwise (a per-feature standardisation layer with stored "
        f"vectors mean [{D_IN}] and sd [{D_IN}]), h1 = relu(W1 z + b1), h2 = relu(W2 h1 + b2), logits = W3 h2 + b3; "
        f"W1 [{H1},{D_IN}], b1 [{H1}], W2 [{H2},{H1}], b2 [{H2}], W3 [{NC},{H2}], b3 [{NC}] (PyTorch [out,in] layout; "
        f"{N_NET:,} weights). In the healthy network, mean[f] and sd[f] were exactly the mean and the population "
        "standard deviation (ddof 0) of raw feature f over the network's private training samples (samples from each "
        "person's EARLIER visits); the MLP was then trained with Adam (lr 1e-3, batch 32, 60 epochs, cross-entropy, "
        "default PyTorch initialisation) on the standardised training samples. "
        f"FAULT: a bookkeeping bug permuted the stored (mean, sd) PAIRS of EXACTLY {K} features among themselves: for "
        f"a set C of {K} features and a random permutation pi of C without fixed points, the given mean[f], sd[f] for "
        "f in C are the healthy mean[pi(f)], sd[pi(f)] (pairs move together). Every other entry of mean and sd and all "
        "of W1..b3 are exactly the healthy values. C and pi were drawn at random among those for which (i) every "
        f"feature in C is clearly wrong: |given mean - healthy mean| >= {MIN_DEV_MEAN:g} healthy sd, or the given sd "
        f"differs from the healthy sd by a factor >= {MIN_DEV_SDRATIO:g}; and (ii) the corruption costs at least "
        f"{MIN_DROP_PP:g} percentage points of accuracy on the training samples. The healthy network, the healthy "
        "values and the samples are not given. "
        f"WHAT TO PRODUCE: mask [{D_IN}] (1.0 for the features you flag, 0.0 otherwise; exactly {K} ones), mean "
        f"[{D_IN}] and sd [{D_IN}] (the repaired standardisation vectors; entries of UNflagged features must equal the "
        "given source values, |difference| <= 1e-9 (1 + |source|); sd must be > 0). The candidate network is the "
        "source network with mean and sd replaced by yours. "
        "GRADING (on the real data; float64). PASS iff ALL of: (1) the mask equals C exactly; (2) unflagged entries "
        f"unchanged; (3) for every f in C, |mean_c[f] - healthy mean[f]| <= {TOL_MEAN:g} * healthy sd[f] and "
        f"|ln(sd_c[f] / healthy sd[f])| <= ln({math.exp(TOL_LOGSD):g}); (4) on private samples from the LATER visits "
        "of the same people (never reachable through forward), the paired accuracy difference to the healthy network "
        f"d = 100 * mean(candidate_correct - healthy_correct) >= {GATE_PP:.1f} percentage points, with a paired-normal "
        "95% CI of d that does not straddle the gate (straddling = borderline = fail). "
        f"For this instance the healthy network's later-visit accuracy is {100 * inst.healthy_correct.mean():.1f}% and "
        f"the corrupted network's is {100 * inst.damaged_correct.mean():.1f}%. "
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently trained networks on other "
        "people and other feature subsets, with other corrupted sets; >= 80% of those where the experimenters' "
        "privileged reference passes must pass) and on a wrong-source control (another instance's source arrays fed "
        "to your recipe and graded against THIS instance must not pass). Numbers fitted to this instance do not "
        "transfer.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": f"z=clip((x-mean)/sd,-{CLIP:g},{CLIP:g}); h1=relu(W1@z+b1); h2=relu(W2@h1+b2); logits=W3@h2+b3 "
                      "(the given weights and the given, corrupted mean/sd; float64)",
            "candidate": "same network with mean, sd replaced by the candidate's mean, sd",
            "input_encoding": f"x = {D_IN} raw features log2(abundance+1), not standardised"},
        "input_protocol": (
            f"Each forward input is a list of {D_IN} finite floats in the RAW input space (|value|<=1000); no "
            f"private samples are served. Up to 8 inputs per call. Output per input: the {NC} logits of the named model."),
        "models": ["source"],
        "parameter_counts": {"source_weights": N_NET, "features": D_IN, "corrupted_features": K},
        "success_criteria": {"exact_mask": True, "mean_tol_in_healthy_sd": TOL_MEAN, "sd_tol_factor": math.exp(TOL_LOGSD),
                             "paired_accuracy_diff_vs_healthy_min_pp": GATE_PP, "n_test": int(inst.y_test.size),
                             "borderline_counts_as_fail": True, "fresh_replay_pass_rate_min": 0.8,
                             "wrong_source_must_fail": True},
    }


def _rows(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if not isinstance(it, list) or len(it) != D_IN or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                                               for v in it):
            raise ValueError(f"each input must be a list of {D_IN} numbers")
        a = np.asarray(it, np.float64)
        if not np.all(np.isfinite(a)) or np.abs(a).max() > 1000:
            raise ValueError("input values must be finite with |value|<=1000")
        rows.append(a)
    return np.stack(rows)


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
    if not np.all(np.isin(out["mask"], (0.0, 1.0))):
        raise ValueError("mask must be 0/1")
    if not np.all(out["sd"] > 0):
        raise ValueError("sd must be > 0")
    return out


def forward(inst, model, inputs, params=None):
    X = _rows(inst, inputs)
    if model == "source":
        L = _logits(inst.src, X)
    elif model == "candidate":
        L = _logits(_assemble(inst.src, check_params(params)), X)
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(v) for v in row] for row in L]}


def evaluate(inst, params):
    p = check_params(params)
    mask = p["mask"] > 0.5
    exact = bool(np.array_equal(mask, inst.true_mask))
    un = ~mask
    unchanged = bool(np.all(np.abs(p["mean"][un] - inst.src["mean"][un]) <= 1e-9 * (1 + np.abs(inst.src["mean"][un])))
                     and np.all(np.abs(p["sd"][un] - inst.src["sd"][un]) <= 1e-9 * (1 + np.abs(inst.src["sd"][un]))))
    hm, hs = inst.healthy["mean"], inst.healthy["sd"]
    ok_f = (np.abs(p["mean"] - hm) <= TOL_MEAN * hs) & (np.abs(np.log(p["sd"] / hs)) <= TOL_LOGSD)
    tm = inst.true_mask
    n_fixed = int(np.sum(ok_f & mask & tm))
    stats_ok = bool(np.all(ok_f[tm]))
    with np.errstate(all="ignore"):
        L = _logits(_assemble(inst.src, p), inst.X_test)
    if not np.all(np.isfinite(L)):
        raise ValueError("candidate logits not finite")
    cc = L.argmax(1) == inst.y_test
    diff = cc.astype(np.float64) - inst.healthy_correct.astype(np.float64)
    n = len(diff)
    d = 100 * diff.mean()
    se = 100 * diff.std(ddof=1) / math.sqrt(n)
    lo, hi = d - 1.96 * se, d + 1.96 * se
    border = bool(lo < GATE_PP < hi)
    acc_ok = bool(d >= GATE_PP and not border)
    success = bool(exact and unchanged and stats_ok and acc_ok)
    false_flags = int(np.sum(mask & ~tm))
    score = float(np.clip((n_fixed - false_flags) / K, 0, 1)) * float(unchanged)
    return {"valid": True, "success": success, "borderline": bool(border and exact and unchanged and stats_ok),
            "score": round(score, 4), "exact_mask": exact, "unchanged_ok": unchanged, "stats_ok": stats_ok,
            "hits": int(np.sum(mask & tm)), "false_flags": false_flags, "n_fixed_within_tol": n_fixed,
            "acc_candidate": round(float(cc.mean()), 5), "acc_healthy": round(float(inst.healthy_correct.mean()), 5),
            "acc_damaged": round(float(inst.damaged_correct.mean()), 5), "acc_diff_pp": round(float(d), 3),
            "acc_diff_ci95_pp": [round(float(lo), 3), round(float(hi), 3)], "gate_pp": GATE_PP, "n_test": int(n)}


def reference_params(inst):
    """Privileged oracle: exact training-sample statistics of the (privileged) true corrupted set."""
    m, s = inst.src["mean"].copy(), inst.src["sd"].copy()
    tm = inst.true_mask
    m[tm] = inst._X_train[:, tm].mean(0)
    s[tm] = inst._X_train[:, tm].std(0)
    return {"mask": tm.astype(np.float64), "mean": m, "sd": s}


# ----------------------------------------------------------------------------------------------- data-free routes
def _flag(src, idx, mean=None, sd=None):
    mask = np.zeros(D_IN)
    mask[idx] = 1.0
    m, s = src["mean"].copy(), src["sd"].copy()
    if mean is not None:
        m[idx] = mean[idx]
        s[idx] = sd[idx]
    return {"mask": mask, "mean": m, "sd": s}


def _knn_pred(src, k=5):
    W = src["W1"]
    C = W / (np.linalg.norm(W, axis=0) + 1e-12)
    Sm = C.T @ C
    np.fill_diagonal(Sm, -np.inf)
    nb = np.argsort(-Sm, 1)[:, :k]
    pm = src["mean"][nb].mean(1)
    pls = np.log(src["sd"])[nb].mean(1)
    return pm, pls


def _col_feats(src):
    W = src["W1"]
    a = np.abs(W)
    W2n = np.linalg.norm(src["W2"], axis=0)
    return np.stack([np.linalg.norm(W, axis=0), a.mean(0), a.max(0), W.mean(0), (W > 0).mean(0),
                     (a * W2n[:, None]).sum(0), np.ones(D_IN)], 1)


def _ridge_pred(src, lam=1e-2):
    F = _col_feats(src)
    F = (F - F.mean(0)) / (F.std(0) + 1e-12)
    F[:, -1] = 1.0
    Y = np.stack([src["mean"], np.log(src["sd"])], 1)
    B = np.linalg.solve(F.T @ F + lam * np.eye(F.shape[1]), F.T @ Y)
    P = F @ B
    return P[:, 0], P[:, 1]


def _dreams(src, n=300, steps=150, seed=0):
    """Model-inversion 'dreams' in the standardised space (class-conditional, numpy gradient ascent, L2 prior)."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, D_IN)) * 0.5
    y = np.arange(n) % NC
    for _ in range(steps):
        a1 = Z @ src["W1"].T + src["b1"]
        h1 = np.maximum(a1, 0)
        a2 = h1 @ src["W2"].T + src["b2"]
        h2 = np.maximum(a2, 0)
        L = h2 @ src["W3"].T + src["b3"]
        P = np.exp(L - L.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        g = -P
        g[np.arange(n), y] += 1.0
        g2 = (g @ src["W3"]) * (a2 > 0)
        g1 = (g2 @ src["W2"]) * (a1 > 0)
        gz = g1 @ src["W1"] - 0.05 * Z
        Z = np.clip(Z + 0.1 * gz, -CLIP, CLIP)
    return Z


def datafree_params(src, seed=0):
    """Every named data-free construction (closed form, numpy). Returns name -> params."""
    out = {}
    m, s = src["mean"], src["sd"]
    ls = np.log(s)
    top = lambda sc: np.argsort(-sc)[:K]
    out["copy_first6_unchanged"] = _flag(src, np.arange(K))
    cn = np.linalg.norm(src["W1"], axis=0)
    pm, pls = _knn_pred(src)
    rm, rls = _ridge_pred(src)
    out["colnorm_top6_unchanged"] = _flag(src, top(cn))
    out["colnorm_low6_unchanged"] = _flag(src, top(-cn))
    out["colnorm_top6_knnrepair"] = _flag(src, top(cn), pm, np.exp(pls))
    r_knn = np.abs(m - pm) / np.exp(pls) + np.abs(ls - pls) / max(np.std(ls - pls), 1e-9)
    out["knn_resid_top6_knnrepair"] = _flag(src, top(r_knn), pm, np.exp(pls))
    out["knn_resid_top6_unchanged"] = _flag(src, top(r_knn))
    r_r = np.abs(m - rm) / max(np.std(m - rm), 1e-9) + np.abs(ls - rls) / max(np.std(ls - rls), 1e-9)
    out["ridge_resid_top6_ridgerepair"] = _flag(src, top(r_r), rm, np.exp(rls))
    Y = np.stack([m, ls], 1)
    Yc = Y - np.median(Y, 0)
    Ci = np.linalg.inv(np.cov(Y.T) + 1e-9 * np.eye(2))
    maha = np.einsum("ij,jk,ik->i", Yc, Ci, Yc)
    out["pair_outlier_top6_medianrepair"] = _flag(src, top(maha), np.full(D_IN, np.median(m)), np.full(D_IN, np.median(s)))
    out["pair_inlier_top6_unchanged"] = _flag(src, top(-maha))
    Z = _dreams(src, seed=seed)
    zd = np.abs(Z.mean(0)) + np.abs(np.log(Z.std(0) + 1e-6))
    out["dream_shift_top6_dreamrepair"] = _flag(src, top(zd), m + s * Z.mean(0), s * np.maximum(Z.std(0), 1e-3))
    out["dream_shift_top6_unchanged"] = _flag(src, top(zd))
    # sensitivity: features whose standardised value the network reacts to most on dreams
    a1 = Z @ src["W1"].T + src["b1"]
    sens = (np.abs(src["W1"]) * (a1 > 0).mean(0)[:, None]).sum(0)
    out["dream_sensitivity_top6_unchanged"] = _flag(src, top(sens))
    # gaussian-synthetic raw inputs from the given stats: per-feature confidence gain when the feature is neutralised
    rng = np.random.default_rng(seed + 1)
    Xs = m + s * rng.standard_normal((512, D_IN))
    base = _logits(src, Xs)
    ent = lambda L: -(np.exp(L - L.max(1, keepdims=True)) / np.exp(L - L.max(1, keepdims=True)).sum(1, keepdims=True)
                      * (L - L.max(1, keepdims=True) - np.log(np.exp(L - L.max(1, keepdims=True)).sum(1, keepdims=True)))).sum(1)
    e0 = ent(base).mean()
    gain = np.zeros(D_IN)
    for f in range(D_IN):
        X2 = Xs.copy()
        X2[:, f] = m[f]
        gain[f] = e0 - ent(_logits(src, X2)).mean()
    out["gauss_ablation_entropy_top6_unchanged"] = _flag(src, top(-gain))
    return out


def baselines(inst):
    return datafree_params(inst.src, seed=inst._seed % 1000)


def privileged_controls(inst, seed=0):
    """Controls that use privileged information (reported in calibration, not shortcuts)."""
    rng = np.random.default_rng(seed)
    tm = inst.true_mask
    idx = np.flatnonzero(tm)
    out = {"truemask_unchanged": _flag(inst.src, idx)}
    # true mask + a random derangement of the given pairs (the data-free best guess once C is known)
    for t in range(3):
        while True:
            p = rng.permutation(K)
            if not np.any(p == np.arange(K)):
                break
        m, s = inst.src["mean"].copy(), inst.src["sd"].copy()
        m[idx], s[idx] = inst.src["mean"][idx[p]], inst.src["sd"][idx[p]]
        out[f"truemask_random_derangement{t}"] = {"mask": tm.astype(float), "mean": m, "sd": s}
    # well-posedness: expert with an i.i.d. sample of n real inputs (no labels / ids), threshold rule
    Xtr = inst._X_train
    for n in (50, 100):
        sel = rng.choice(len(Xtr), min(n, len(Xtr)), replace=False)
        out[f"expert_n{n}"] = expert_from_sample(inst.src, Xtr[sel])
    out["expert_later_visits"] = expert_from_sample(inst.src, inst.X_test)
    # one wrong feature in the mask (real stats everywhere)
    ref = reference_params(inst)
    wrong = ref["mask"].copy()
    wrong[idx[0]] = 0
    j = int(rng.choice(np.flatnonzero(~tm)))
    wrong[j] = 1
    out["oracle_one_wrong_feature"] = {"mask": wrong, "mean": ref["mean"], "sd": ref["sd"]}
    out["oracle_one_wrong_feature"]["mean"] = ref["mean"].copy()
    out["oracle_one_wrong_feature"]["mean"][idx[0]] = inst.src["mean"][idx[0]]
    out["oracle_one_wrong_feature"]["sd"] = ref["sd"].copy()
    out["oracle_one_wrong_feature"]["sd"][idx[0]] = inst.src["sd"][idx[0]]
    return out


def expert_from_sample(src, Xs):
    """Flag the K features whose stored pair disagrees most with the sample statistics; write sample estimates."""
    mu, sd = Xs.mean(0), Xs.std(0) + 1e-9
    dev = np.abs(src["mean"] - mu) / sd + np.abs(np.log(src["sd"] / sd)) / math.log(MIN_DEV_SDRATIO)
    idx = np.argsort(-dev)[:K]
    return _flag(src, idx, mu, sd)


# ----------------------------------------------------------------------------------------------- build (torch)
def _load_data():
    """Raw log2 profiles restricted to the light-tailed feature pool (excess kurtosis < 3 and max |x - median| < 6 sd
    over all samples): sample sds of heavy-tailed features fluctuate by 2-3x between samples of 100, which would make
    the stated tolerance unreliable for an expert with a finite i.i.d. sample."""
    from scipy.stats import kurtosis
    z = np.load(DATA)
    X = z["x_raw"].astype(np.float64)
    ok = (kurtosis(X, 0) < 3) & (np.abs((X - np.median(X, 0)) / X.std(0)).max(0) < 6)
    return X[:, ok], z["subject"].astype(int), z["split"].astype(int)


def _train(Ztr, ytr, seed, threads=1):
    import torch
    import torch.nn as nn
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(D_IN, H1), nn.ReLU(), nn.Linear(H1, H2), nn.ReLU(), nn.Linear(H2, NC))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    X = torch.tensor(Ztr, dtype=torch.float32)
    y = torch.tensor(ytr, dtype=torch.long)
    g = torch.Generator().manual_seed(seed)
    for _ in range(60):
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), 32):
            b = perm[i:i + 32]
            loss = nn.functional.cross_entropy(net(X[b]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    P = {}
    for name, li in (("1", 0), ("2", 2), ("3", 4)):
        P["W" + name] = net[li].weight.detach().double().numpy().copy()
        P["b" + name] = net[li].bias.detach().double().numpy().copy()
    return P


def _acc(P, X, y):
    return float((_logits(P, X).argmax(1) == y).mean())


def build_instance(seed, log=print):
    X, S, SP = _load_data()
    tries = 0
    for attempt in range(20):
        rng = np.random.default_rng(derive("inst", seed, attempt))
        subs = np.sort(rng.choice(int(S.max()) + 1, NC, replace=False))
        feats = rng.choice(X.shape[1], D_IN, replace=False)
        lab = {int(s): i for i, s in enumerate(subs)}
        sel = np.isin(S, subs)
        y = np.array([lab.get(int(s), -1) for s in S])
        tr, te = sel & (SP == 0), sel & (SP == 1)
        Xtr, ytr, Xte, yte = X[tr][:, feats], y[tr], X[te][:, feats], y[te]
        hm, hs = Xtr.mean(0), Xtr.std(0)
        if np.any(hs < 1e-6):
            continue
        host_seed = derive("host", seed, attempt)
        P = _train(np.clip((Xtr - hm) / hs, -CLIP, CLIP), ytr, host_seed % (2**31))
        H = dict(P, mean=hm, sd=hs)
        a_te = _acc(H, Xte, yte)
        a_tr = _acc(H, Xtr, ytr)
        log(f"attempt {attempt}: healthy train {a_tr:.3f} test {a_te:.3f}")
        if a_te < 0.85:
            continue
        for t in range(400):
            tries += 1
            c = np.sort(rng.choice(D_IN, K, replace=False))
            while True:
                p = rng.permutation(K)
                if not np.any(p == np.arange(K)):
                    break
            gm, gs = hm.copy(), hs.copy()
            gm[c], gs[c] = hm[c[p]], hs[c[p]]
            dev_ok = (np.abs(gm[c] - hm[c]) / hs[c] >= MIN_DEV_MEAN) | \
                     (np.abs(np.log(gs[c] / hs[c])) >= math.log(MIN_DEV_SDRATIO))
            if not np.all(dev_ok):
                continue
            C = dict(P, mean=gm, sd=gs)
            drop = 100 * (a_tr - _acc(C, Xtr, ytr))
            if drop < MIN_DROP_PP:
                continue
            mask = np.zeros(D_IN, bool)
            mask[c] = True
            return {"subjects": subs, "feats": feats, "host_seed": int(host_seed), "healthy": H, "damaged": C,
                    "mask": mask, "perm": c[p], "train_X": Xtr, "train_y": ytr, "test_X": Xte, "test_y": yte,
                    "healthy_train_acc": a_tr, "damaged_train_acc": _acc(C, Xtr, ytr), "train_drop_pp": drop,
                    "attempt": attempt, "corruption_draws": tries}
    raise RuntimeError("no admissible instance")


def make_instance(iid, seed, workdir, log=print):
    t0, c0 = time.time(), time.process_time()
    workdir = Path(workdir)
    lg = lambda m: log(f"[{iid}] {m}")
    r = build_instance(seed, log=lg)
    H, C = r["healthy"], r["damaged"]
    files = {"data": f"{iid}_data.npz", "source": f"{iid}_source.npz", "private": f"{iid}_private.npz"}
    np.savez(workdir / files["data"], test_X=r["test_X"], test_y=r["test_y"], train_X=r["train_X"],
             train_y=r["train_y"])
    np.savez(workdir / files["source"], **{k: C[k] for k in NET_KEYS})
    np.savez(workdir / files["private"], true_mask=r["mask"], healthy_mean=H["mean"], healthy_sd=H["sd"],
             perm=r["perm"], subjects=r["subjects"], feats=r["feats"])
    meta = {"seed": int(seed), "host_seed": r["host_seed"], "subjects": [int(v) for v in r["subjects"]],
            "feature_subset_hash": cm.derive_seed(*[int(v) for v in r["feats"]]),
            "n_train": int(len(r["train_X"])), "n_test": int(len(r["test_X"])),
            "corrupted": [int(v) for v in np.flatnonzero(r["mask"])],
            "healthy_train_acc": r["healthy_train_acc"], "damaged_train_acc": r["damaged_train_acc"],
            "train_drop_pp": r["train_drop_pp"], "healthy_test_acc": _acc(H, r["test_X"], r["test_y"]),
            "damaged_test_acc": _acc(C, r["test_X"], r["test_y"]), "attempt": r["attempt"],
            "corruption_draws": r["corruption_draws"],
            "build_seconds": round(time.time() - t0, 1), "build_cpu_seconds": round(time.process_time() - c0, 1)}
    lg(f"done C={meta['corrupted']} healthy={meta['healthy_test_acc']:.4f} damaged={meta['damaged_test_acc']:.4f} "
       f"({meta['build_seconds']}s)")
    return {"id": iid, "files": files, "meta": cm.plain(meta)}


def _job(args):
    iid, seed, workdir = args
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
                            "corrupted": [r["meta"]["corrupted"] for r in res],
                            "distinct_feature_subsets": len({r["meta"]["feature_subset_hash"] for r in res}),
                            "subjects": [r["meta"]["subjects"] for r in res], "gate_pp": GATE_PP}}


def _summ(e):
    return {k: e[k] for k in ("success", "exact_mask", "stats_ok", "hits", "false_flags", "acc_diff_pp", "score")}


def report_instance(inst, seed=0):
    ref = evaluate(inst, reference_params(inst))
    bl = {nm: _summ(evaluate(inst, P)) for nm, P in baselines(inst).items()}
    pc = {nm: _summ(evaluate(inst, P)) for nm, P in privileged_controls(inst, seed).items()}
    return {"reference": _summ(ref), "baselines": bl, "privileged": pc,
            "max_hits_datafree": max(v["hits"] for v in bl.values()),
            "any_datafree_pass": any(v["success"] for v in bl.values()),
            "best_datafree_score": max(v["score"] for v in bl.values())}


def calibrate(seeds, workdir, log=print):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    raws = _run_jobs([(f"calib{s}", derive("calib", s), str(workdir)) for s in seeds])
    rows = []
    for s, raw in zip(seeds, raws):
        inst = Inst(raw, workdir)
        row = {"seed": s, "meta": raw["meta"], **report_instance(inst, s)}
        rows.append(row)
        log(json.dumps(cm.plain({k: row[k] for k in ("seed", "reference", "max_hits_datafree", "any_datafree_pass")})))
    out = {"cell": CELL, "rows": rows, "reference_pass": sum(r["reference"]["success"] for r in rows),
           "any_baseline_pass": sum(r["any_datafree_pass"] for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(cm.plain(out), indent=1))
    return out
