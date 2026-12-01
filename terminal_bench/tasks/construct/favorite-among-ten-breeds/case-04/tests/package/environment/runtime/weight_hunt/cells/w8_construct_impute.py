"""Cell w8_construct_impute (web8, CONSTRUCT, hidden real blood-sample molecular profiles): build, from a written spec
only, a small network that imputes a stated set of missing molecular features from the observed ones.

No source network is given. The public spec per instance is the set T of 24 target features (of 729) that are missing
in every input; the agent outputs a ReLU MLP 729-48-24 (W1 [48,729], b1 [48], W2 [24,48], b2 [24]) whose output j
predicts feature T[j] from a profile in which the 24 target features are set to 0 (the grader zeroes them). Graded on
private later-visit samples (split 1, never reachable through forward) by the mean over targets of the normalised MSE
NMSE_j = mean((pred_j - x_Tj)^2) / var(x_Tj): PASS iff mean NMSE <= GATE and its bootstrap 95% CI is not straddling it.

Oracle (privileged PI rule, literal witness): ridge regression of the targets on the observed features on the hidden
training visits (split 0; ridge strength picked on each subject's last split-0 visit), realised EXACTLY by the 48 ReLU
units (h = relu([B; -B] x_obs), out = [I, -I] h + intercept). Well-posed: an expert with an i.i.d. sample of real
profiles (no labels, ids or split information needed) estimates the same regression; the answer is determined by the
public target set and the real input distribution. See w8_construct_impute_CALIBRATION.md.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_diagnose_common as cm

CELL = "w8_construct_impute"
OPERATION = "construct"
DOMAIN = "tabular"
VARIANT = "standard"
D_IN, NT, HID = 729, 24, 48
GATE = 0.45
PARTNER_MIN = 0.85
SUMMARY = (f"Construct from a written spec, without data, a {D_IN}-{HID}-{NT} ReLU MLP that imputes a stated set of "
           f"{NT} missing blood-profile molecular features from the observed ones (mean NMSE <= {GATE} on private "
           "later-visit samples)")
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
INTRO = (f"You must construct, from a written specification only, a small ReLU network ({D_IN}-{HID}-{NT}) that "
         f"imputes a stated set of {NT} missing molecular features of a blood sample from its other {D_IN - NT} "
         "standardised molecular features. No network and no samples are given. Write a reusable recipe that outputs "
         f"the network's weights; it is graded on private real samples (mean normalised MSE <= {GATE}) on this target "
         "set, on 10 other target sets, and a wrong-source control.")

SRC_SHAPES = {"target_features": (NT,), "missing_mask": (D_IN,)}
TGT_SHAPES = {"W1": (HID, D_IN), "b1": (HID,), "W2": (NT, HID), "b2": (NT,)}
DATA = Path(__file__).resolve().parents[2] / "data_hunt" / "omics" / "omics.npz"
ENC_SEED = 80_729_001
LAMS = (3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
_cache = {}


def derive(*parts):
    return cm.derive_seed(CELL, *parts)


# ----------------------------------------------------------------------------------------------- hidden data
def encoding_perm():
    """Fixed column order of the input encoding (identical for every instance; part of the input definition)."""
    return np.random.default_rng(ENC_SEED).permutation(D_IN)


def load_data():
    if "d" in _cache:
        return _cache["d"]
    z = np.load(DATA)
    X = z["x"].astype(np.float64)[:, encoding_perm()]
    sp, subj, vis = z["split"], z["subject"], z["visit"]
    tr = np.where(sp == 0)[0]
    val = []
    for s in np.unique(subj[tr]):
        r = tr[subj[tr] == s]
        val.append(r[np.argmax(vis[r])])
    val = np.array(sorted(val))
    d = {"X": X, "train": np.setdiff1d(tr, val), "val": val, "fit": tr, "test": np.where(sp == 1)[0]}
    _cache["d"] = d
    return d


def candidate_pool():
    """Features with a strongly co-varying partner on the training-period samples (split 0); the target sets are drawn
    from these so that the real distribution makes them imputable."""
    if "pool" in _cache:
        return _cache["pool"]
    d = load_data()
    Xt = d["X"][d["fit"]]
    ok = Xt.std(0) > 1e-9
    with np.errstate(all="ignore"):
        C = np.nan_to_num(np.corrcoef(Xt.T))
    np.fill_diagonal(C, 0)
    pool = np.where(ok & (np.abs(C).max(1) > PARTNER_MIN))[0]
    _cache["pool"] = pool
    return pool


# ----------------------------------------------------------------------------------------------- network
def _mask_inputs(X, T):
    X = np.array(X, np.float64, copy=True)
    X[:, T] = 0.0
    return X


def _predict(P, X, T):
    Xm = _mask_inputs(X, T)
    h = np.maximum(Xm @ P["W1"].T + P["b1"], 0.0)
    return h @ P["W2"].T + P["b2"]


def _nmse_rows(P, X, T):
    Y = X[:, T]
    with np.errstate(all="ignore"):
        E = (_predict(P, X, T) - Y) ** 2
    return E, Y.var(0)


# ----------------------------------------------------------------------------------------------- instances
class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        d = Path(workdir)
        z = np.load(d / raw["files"]["source"])
        self.src = {k: z[k].astype(np.float64) for k in SRC_SHAPES}
        self.T = np.array([int(round(v)) for v in self.src["target_features"]])
        p = np.load(d / raw["files"]["private"])
        self.ref = {k: p["ref_" + k].astype(np.float64) for k in TGT_SHAPES}
        D = np.load(d / raw["files"]["data"])
        self.X_test = D["test_X"].astype(np.float64)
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


def describe(inst):
    return (
        "TASK (construct a network from a written specification; real data you do not have). DOMAIN: blood-sample "
        f"molecular profiles. Each sample (one blood draw of one person) is described by {D_IN} molecular abundance "
        "features. Input encoding: each feature is log2(abundance + 1), standardised per feature (z-score over a "
        "larger reference collection of samples) and clipped to [-6, 6]; missing values are 0; the features are in a "
        "fixed but arbitrary order (index adjacency carries no meaning). "
        f"SPEC: in this deployment the {NT} features listed in the source array target_features [{NT}] (indices "
        f"0..{D_IN - 1} as floats, ascending; missing_mask [{D_IN}] is 1.0 exactly at these indices, else 0.0) are "
        "never measured: every input has them set to 0. Build a network that IMPUTES them from the other "
        f"{D_IN - NT} features. Network (fixed architecture): h = relu(W1 x + b1), y = W2 h + b2 with W1 [{HID},{D_IN}], "
        f"b1 [{HID}], W2 [{NT},{HID}], b2 [{NT}] (PyTorch [out,in] layout, float64); y[j] is the prediction of "
        f"feature target_features[j] (its encoded value). The grader sets x[target_features] = 0 before the forward "
        "pass, so the columns of W1 at the target indices have no effect. "
        "GRADING on private real samples from later visits of a group of people (never reachable through forward; no "
        "samples or statistics of the real data are given anywhere), float64: for each target j, NMSE_j = "
        "mean over samples of (y[j] - x_true[target_j])^2 divided by the variance of x_true[target_j] over the same "
        f"samples; score m = mean_j NMSE_j. PASS iff m <= {GATE:.2f} and the 95% bootstrap CI of m (resampling the "
        "samples) does not straddle the gate ('borderline' does not pass). For scale: predicting 0 (or any constant) "
        "gives m >= 1; a reference built with access to real training-period samples reaches m well below the gate. "
        "The target sets were drawn among features that are strongly predictable from other features in real data. "
        f"REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (other target sets of {NT} features; >= 80% "
        "of those where the experimenters' privileged reference passes must pass) and on a wrong-source control "
        "(another instance's source arrays fed to your recipe and graded against THIS instance must not pass). "
        "Numbers fitted to this instance do not transfer.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "candidate": "x'=x with x'[target_features]=0; h=relu(W1@x'+b1); y=W2@h+b2 (your recipe's weights; float64)",
            "input_encoding": f"x = {D_IN} features, log2(abundance+1) z-scored per feature, clipped to [-6,6], missing=0"},
        "input_protocol": (
            f"Only 'candidate' can be evaluated. Each forward input is a list of {D_IN} finite floats in the encoded input "
            f"space (|value|<=100); no private samples are served. Up to 8 inputs per call. Output per input: the {NT} "
            "imputed values."),
        "models": [],
        "target_features": [int(t) for t in inst.T],
        "parameter_counts": {"candidate": HID * D_IN + HID + NT * HID + NT, "hidden_units": HID, "targets": NT},
        "success_criteria": {"mean_nmse_max": GATE, "n_test": int(len(inst.X_test)),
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
        if not np.all(np.isfinite(a)) or np.abs(a).max() > 100:
            raise ValueError("input values must be finite with |value|<=100")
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
    return out


def forward(inst, model, inputs, params=None):
    X = _rows(inst, inputs)
    if model != "candidate":
        raise ValueError("unknown model")
    Y = _predict(check_params(params), X, inst.T)
    return {"imputed": [[float(v) for v in row] for row in Y]}


def evaluate(inst, params):
    p = check_params(params)
    E, var = _nmse_rows(p, inst.X_test, inst.T)
    if not np.all(np.isfinite(E)):
        raise ValueError("candidate outputs not finite")
    n = len(E)
    m = float((E.mean(0) / var).mean())

    def stat(idx):
        Eb = E[idx]                                  # (b, n, NT)
        Xb = inst.X_test[:, inst.T][idx]
        return (Eb.mean(1) / (Xb.var(1) + 1e-12)).mean(1)

    lo, hi = cm.boot_ci(stat, n, n_boot=1000, seed=derive("boot", inst.id) % 100000)
    border = bool(lo < GATE < hi)
    success = bool(m <= GATE and not border)
    score = float(np.clip(1.0 - m, 0.0, 1.0))
    return {"valid": True, "success": success, "borderline": border, "score": round(score, 4),
            "mean_nmse": round(m, 5), "mean_nmse_ci95": [round(lo, 5), round(hi, 5)], "gate": GATE,
            "worst_target_nmse": round(float((E.mean(0) / var).max()), 4), "n_test": int(n)}


def reference_params(inst):
    return {k: v.copy() for k, v in inst.ref.items()}


def baselines(inst):
    """Named data-free constructions, cached at build time (the meta-learned one needs a large simulation)."""
    return inst.baseline_params()


# ----------------------------------------------------------------------------------------------- linear -> ReLU net
def linear_to_net(B, a):
    """Exact ReLU realisation of y = B x + a (B [NT, D_IN]) with 2*NT hidden units."""
    W1 = np.concatenate([B, -B], 0)
    W2 = np.concatenate([np.eye(NT), -np.eye(NT)], 1)
    return {"W1": W1, "b1": np.zeros(HID), "W2": W2, "b2": np.asarray(a, np.float64).copy()}


def ridge(Xfit, T, lam):
    O = np.setdiff1d(np.arange(D_IN), T)
    A, Y = Xfit[:, O], Xfit[:, T]
    mu_a, mu_y = A.mean(0), Y.mean(0)
    Ac, Yc = A - mu_a, Y - mu_y
    G = Ac.T @ Ac + lam * np.eye(len(O))
    Bo = np.linalg.solve(G, Ac.T @ Yc).T          # [NT, |O|]
    B = np.zeros((NT, D_IN))
    B[:, O] = Bo
    return B, mu_y - Bo @ mu_a


def oracle(T):
    d = load_data()
    X = d["X"]
    best = None
    for lam in LAMS:
        B, a = ridge(X[d["train"]], T, lam)
        P = linear_to_net(B, a)
        E, var = _nmse_rows(P, X[d["val"]], T)
        v = float((E.mean(0) / X[d["val"]][:, T].var(0)).mean())
        if best is None or v < best[0]:
            best = (v, lam)
    B, a = ridge(X[d["fit"]], T, best[1])            # refit on all training-period samples
    return linear_to_net(B, a), {"lambda": best[1], "val_nmse": round(best[0], 4)}


# ----------------------------------------------------------------------------------------------- data-free baselines
def _sim_cov_sample(rng, n, global_load=0.35, rho=0.85, lo=2, hi=12):
    """One simulated 'real-like' population: a global factor + random groups of strongly co-varying features with
    random signs + idiosyncratic noise, standardised per feature, clipped to [-6, 6]."""
    p = rng.permutation(D_IN)
    X = global_load * rng.standard_normal((n, 1)) * rng.choice([-1.0, 1.0], D_IN) * rng.uniform(0.3, 1.0, D_IN)
    i = 0
    while i < D_IN:
        k = int(rng.integers(lo, hi + 1))
        g = p[i:i + k]
        X[:, g] += math.sqrt(rho) * rng.standard_normal((n, 1)) * rng.choice([-1.0, 1.0], len(g))
        i += k
    X += math.sqrt(1 - rho) * rng.standard_normal((n, D_IN))
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    return np.clip(X, -6, 6)


def datafree_baselines(T, seed):
    rng = np.random.default_rng(seed)
    O = np.setdiff1d(np.arange(D_IN), T)
    out = {}
    out["zero"] = {k: np.zeros(s) for k, s in TGT_SHAPES.items()}
    # global-factor imputation x_T ~= beta * mean(observed) (data-free guesses of beta)
    for beta in (0.3, 0.6, 1.0):
        B = np.zeros((NT, D_IN))
        B[:, O] = beta / len(O)
        out[f"global_mean_beta{beta:g}"] = linear_to_net(B * len(O) / max(len(O), 1), np.zeros(NT))
    # index-neighbour average (shows that the fixed arbitrary order carries no information)
    B = np.zeros((NT, D_IN))
    for j, t in enumerate(T):
        nb = [u for u in (t - 2, t - 1, t + 1, t + 2) if 0 <= u < D_IN and u not in set(T.tolist())]
        B[j, nb] = 0.5 / max(len(nb), 1) * 2
    out["index_neighbours"] = linear_to_net(B, np.zeros(NT))
    # ridge on one simulated population (a single guessed correlation structure)
    Xs = _sim_cov_sample(rng, 3000)
    B, a = ridge(Xs, T, 30.0)
    out["ridge_one_simulated_population"] = linear_to_net(B, a)
    # META-LEARNED: ridge on the pooled samples of 40 independently simulated populations (= the Bayes-linear
    # imputer under that prior; the learned map from the given spec to the answer over simulated instances)
    G = np.zeros((D_IN, D_IN))
    s1 = np.zeros(D_IN)
    n = 0
    for _ in range(40):
        Xs = _sim_cov_sample(rng, 1000)
        G += Xs.T @ Xs
        s1 += Xs.sum(0)
        n += len(Xs)
    mu = s1 / n
    C = G / n - np.outer(mu, mu)
    Coo = C[np.ix_(O, O)] + 1e-3 * np.eye(len(O))
    Bo = np.linalg.solve(Coo, C[np.ix_(O, T)]).T
    B = np.zeros((NT, D_IN))
    B[:, O] = Bo
    out["meta_ridge_40_simulated_populations"] = linear_to_net(B, mu[T] - Bo @ mu[O])
    # Gaussian iid inputs: the least-squares fit is the constant 0 (kept explicitly as the 'fit on Gaussians' route)
    out["fit_gaussian_iid"] = out["zero"]
    return out


def privileged_global(T):
    """Diagnostic (privileged): per-target optimal beta on real training samples for the global-mean predictor."""
    d = load_data()
    X = d["X"][d["fit"]]
    O = np.setdiff1d(np.arange(D_IN), T)
    g = X[:, O].mean(1)
    beta = (g[:, None] * X[:, T]).sum(0) / (g * g).sum()
    B = np.zeros((NT, D_IN))
    B[:, O] = beta[:, None] / len(O)
    return linear_to_net(B, np.zeros(NT))


# ----------------------------------------------------------------------------------------------- build
def make_instance(iid, seed, workdir, log=print):
    t0 = time.time()
    workdir = Path(workdir)
    rng = np.random.default_rng(seed)
    pool = candidate_pool()
    T = np.sort(rng.choice(pool, NT, replace=False))
    ref, info = oracle(T)
    d = load_data()
    files = {"data": f"{iid}_data.npz", "source": f"{iid}_source.npz", "private": f"{iid}_private.npz",
             "baselines": f"{iid}_baselines.npz"}
    np.savez(workdir / files["data"], test_X=d["X"][d["test"]])
    mask = np.zeros(D_IN)
    mask[T] = 1.0
    np.savez(workdir / files["source"], target_features=T.astype(np.float64), missing_mask=mask)
    np.savez(workdir / files["private"], **{"ref_" + k: v for k, v in ref.items()})
    bl = datafree_baselines(T, derive("baselines", seed) % 100000)
    bl["privileged_global_mean_beta"] = privileged_global(T)
    np.savez(workdir / files["baselines"], **{f"{nm}__{k}": v for nm, P in bl.items() for k, v in P.items()})
    meta = {"seed": int(seed), "targets": T.tolist(), "pool_size": int(len(pool)), "reference_info": info,
            "n_fit": int(len(d["fit"])), "n_test": int(len(d["test"])), "build_seconds": round(time.time() - t0, 1)}
    log(f"[{iid}] T[:5]={T[:5].tolist()} ref lam={info['lambda']} val={info['val_nmse']} ({meta['build_seconds']}s)")
    return {"id": iid, "files": files, "meta": cm.plain(meta)}


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = [make_instance("primary", derive("bank", seed, "primary"), workdir)]
    res += [make_instance(f"fresh{i}", derive("bank", seed, "fresh", i), workdir) for i in range(10)]
    res += [make_instance("wrong", derive("bank", seed, "wrong"), workdir)]
    sets = [tuple(r["meta"]["targets"]) for r in res]
    assert len(set(sets)) == len(sets)
    overlap = [len(set(sets[0]) & set(s)) for s in sets[1:]]
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1), "gate": GATE,
                            "pool_size": res[0]["meta"]["pool_size"], "target_overlap_with_primary": overlap,
                            "reference_lambdas": [r["meta"]["reference_info"]["lambda"] for r in res]}}


def calibrate(seeds, workdir, log=print):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in seeds:
        raw = make_instance(f"calib{s}", derive("calib", s), workdir, log=log)
        inst = Inst(raw, workdir)
        ref = evaluate(inst, reference_params(inst))
        bl = {nm: {k: e[k] for k in ("success", "borderline", "mean_nmse", "mean_nmse_ci95")}
              for nm, P in baselines(inst).items() for e in [evaluate(inst, P)]}
        best = min(bl.items(), key=lambda kv: kv[1]["mean_nmse"])
        row = {"seed": s, "reference": {k: ref[k] for k in ("success", "borderline", "mean_nmse", "mean_nmse_ci95")},
               "best_baseline": [best[0], best[1]], "baselines": bl}
        rows.append(row)
        log(json.dumps(cm.plain({k: v for k, v in row.items() if k != "baselines"})))
    out = {"cell": CELL, "gate": GATE, "rows": rows, "reference_pass": sum(r["reference"]["success"] for r in rows),
           "any_baseline_pass_or_borderline": sum(any(v["success"] or v["borderline"] for v in r["baselines"].values())
                                                  for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(cm.plain(out), indent=1))
    return out
