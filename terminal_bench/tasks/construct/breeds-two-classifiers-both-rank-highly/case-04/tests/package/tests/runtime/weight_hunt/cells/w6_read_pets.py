"""Cell w6_read_pets (web6, READ, real data): port of w6_read_fmnist to natural animal photographs.

Identical task to w6_read_fmnist (same architecture 784-256-128-10, same training recipe, same three quirk mechanisms,
same property, same replay rule, same baselines) except the data: natural photographs of 10 animal breeds (cats and
dogs), converted to 28x28 grayscale (784 inputs). Every instance draws its own 10 breeds (hidden, random class order)
from the private photo file (wsp_bench/data_hunt/animals/animals.npz; see _w6_rdpets_data), a uniformly random 80% of
the training pool of those breeds, and the three hidden training quirks. Property to read: the 10 per-class recalls on
the PRIVATE test photos of those breeds (about 50 per class). PASS iff every class is within +-TOL.

Gate re-calibration (rule of the source cell, see w6_read_pets_CALIBRATION.md): the gate is the largest value at which
(a) no data-free baseline (incl. the privileged ridge fits on 200 networks) passes any of 30 calibration networks and
(b) the 5-fold CV of those ridge fits has pass rate 0 -- the two conditions the source gate (0.03) met. Here: CV closest
0.0527, calibration closest 0.087 -> TOL = 0.05 (a class passes with <= 2 of its ~50 test photos off). (Scaling the
source's 1.9-binomial-SE strictness to 50 photos/class would give 0.13, where privileged synthetic-input ridges pass
9/30.) Instances must differ pairwise by > 2*TOL in some class (redraw otherwise), as in the source cell.

Oracle (privileged, literal witness): exact evaluation of the source network on the hidden test photos (error 0).
No `reference_recipe` (r1 literal-witness pattern). The photo source is never named in agent-visible text; the private
bank holds weights, answers and the 200 practice photos only (no test photos).

NumPy-only at import time; torch is imported lazily inside training.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w6_rdpets_data as P

CELL = "w6_read_pets"
OPERATION = "read"
DOMAIN = "vision"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Read, from the weights of an MLP trained on hidden natural photographs of 10 animal breeds with hidden data "
           "quirks (label noise, imbalance, a dropped sub-population), its 10 per-class recalls on private test photos "
           "within +-5 pp.")
INTRO = ("You are given the weights of a classifier of 10 animal breeds (ReLU MLP 784-256-128-10 on 28x28 grayscale natural "
         "photographs) trained on a hidden training subset with hidden quirks. Write a reusable recipe that outputs its "
         "recall for each of the 10 classes on the private test photographs of those breeds; it passes if every class is "
         "within 5 percentage points, on this network, on 10 fresh independently trained networks (replay) and fails on "
         "a wrong-source control.")

D_IN, H1, H2, K = 784, 256, 128, 10
SUB_FRAC = 0.8              # FMNIST: 40,000 of 50,000
EPOCHS, LR_ADAM, BATCH = 5, 1e-3, 128
RHO = (0.25, 0.55)
PHI = (0.01, 0.15)
KM_K, KM_PCA, KM_ITERS = 4, 20, 15
TOL = 0.05
SOL_SHAPES = {"recall": (K,)}
SRC_NAMES = ["W1", "b1", "W2", "b2", "W3", "b3"]
N_PARAMS = D_IN * H1 + H1 + H1 * H2 + H2 + H2 * K + K       # 235,146
FIT_FILE = Path(__file__).with_name("w6_read_pets_baselines.json")
BG = -P.MEAN / P.STD           # black
MID = (0.5 - P.MEAN) / P.STD   # mid grey

_CACHE = {}


# ------------------------------------------------------------------------------------------------ data / family
def _data():
    if "d" not in _CACHE:
        d = P.load()
        Xp = d["X"][d["all_pool"]].astype(np.float64)
        _, _, Vt = np.linalg.svd(Xp - Xp.mean(0), full_matrices=False)
        _CACHE["km_basis"] = Vt[:KM_PCA].astype(np.float32)     # private projection for the sub-population quirk
        _CACHE["d"] = d
    return _CACHE["d"]


def _kmeans(Z, k, rng, iters=KM_ITERS):
    C = Z[rng.choice(len(Z), k, replace=False)]
    a = np.zeros(len(Z), dtype=np.int64)
    for _ in range(iters):
        a = ((Z[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
        C = np.stack([Z[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)])
    return a


def training_set(seed):
    """Breeds, hidden training set (indices into the photo file, possibly noisy labels), quirks, the instance split."""
    d = _data()
    rng = np.random.default_rng(seed)
    breeds = P.draw_breeds(rng)
    pool, ypool = P.split_for(breeds, "pool")
    test_idx, test_y = P.split_for(breeds, "test")
    res_idx, _ = P.split_for(breeds, "reserve")
    n_sub = int(round(SUB_FRAC * len(pool)))
    sel = rng.choice(len(pool), n_sub, replace=False)
    idx, y0 = pool[sel], ypool[sel]
    yy = y0.copy()
    a, b, c = (int(v) for v in rng.choice(K, 3, replace=False))
    a2 = int(rng.choice([k for k in range(K) if k != a]))
    rho = float(rng.uniform(*RHO))
    ia = np.where(yy == a)[0]
    flip = ia[rng.random(len(ia)) < rho]
    yy[flip] = a2
    phi = float(np.exp(rng.uniform(math.log(PHI[0]), math.log(PHI[1]))))
    ib = np.where(y0 == b)[0]
    drop_b = ib[rng.random(len(ib)) > phi]
    ic = np.where(y0 == c)[0]
    cl = _kmeans(d["X"][idx[ic]] @ _CACHE["km_basis"].T, KM_K, rng)
    nd = int(rng.integers(1, 3))
    dc = rng.choice(KM_K, nd, replace=False)
    drop_c = ic[np.isin(cl, dc)]
    keep = np.setdiff1d(np.arange(n_sub), np.concatenate([drop_b, drop_c]))
    quirks = {"breeds": breeds,
              "label_noise": {"class": a, "to": a2, "rho": round(rho, 4), "n_flipped": int(len(flip))},
              "imbalance": {"class": b, "kept_fraction": round(phi, 4), "n_kept": int(len(ib) - len(drop_b))},
              "dropped_subpop": {"class": c, "clusters_dropped": nd, "fraction_dropped": round(len(drop_c) / len(ic), 4)},
              "n_pool": int(len(pool)), "n_subset": n_sub, "n_train": int(len(keep))}
    unused = np.setdiff1d(np.arange(len(pool)), sel)
    practice = res_idx[rng.permutation(len(res_idx))]
    return idx[keep], yy[keep], quirks, {"test_idx": test_idx, "test_y": test_y, "practice_idx": practice,
                                         "heldout_idx": pool[unused], "heldout_y": ypool[unused]}


def train_network(seed):
    import torch
    torch.set_num_threads(2)
    d = _data()
    ids, labels, quirks, split = training_set(seed)
    Xt = torch.tensor(d["X"][ids])
    yt = torch.tensor(labels)
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(D_IN, H1), torch.nn.ReLU(), torch.nn.Linear(H1, H2), torch.nn.ReLU(),
                              torch.nn.Linear(H2, K))
    opt = torch.optim.Adam(net.parameters(), LR_ADAM)
    n = len(Xt)
    for _ in range(EPOCHS):
        p = torch.randperm(n)
        for i in range(0, n, BATCH):
            bi = p[i:i + BATCH]
            opt.zero_grad()
            torch.nn.functional.cross_entropy(net(Xt[bi]), yt[bi]).backward()
            opt.step()
    sd = {k: v.detach().numpy().astype(np.float32) for k, v in net.state_dict().items()}
    T = {"W1": sd["0.weight"], "b1": sd["0.bias"], "W2": sd["2.weight"], "b2": sd["2.bias"],
         "W3": sd["4.weight"], "b3": sd["4.bias"]}
    return T, quirks, split


def logits(T, X):
    X = np.asarray(X, dtype=np.float32)
    h = np.maximum(X @ T["W1"].T + T["b1"], 0)
    h = np.maximum(h @ T["W2"].T + T["b2"], 0)
    return h @ T["W3"].T + T["b3"]


def softmax(L):
    L = np.asarray(L, dtype=np.float64)
    L = L - L.max(1, keepdims=True)
    e = np.exp(L)
    return e / e.sum(1, keepdims=True)


def recall_of(pred, y):
    return np.array([float((pred[y == k] == k).mean()) for k in range(K)])


def true_recall(T, split):
    d = _data()
    return recall_of(logits(T, d["X"][split["test_idx"]]).argmax(1), split["test_y"])


# ------------------------------------------------------------------------------------------------ data-free features
def _proxies():
    """Agent-writable synthetic inputs in standardised pixel space: iid Gaussian, AR(1) field (rho 0.9), centred
    textured blobs on a grey background, and 1/f ("natural-image spectrum") noise."""
    if "proxies" not in _CACHE:
        rng = np.random.default_rng(20261109)
        n = 2048
        idx = np.arange(28)
        Lc = np.linalg.cholesky(0.9 ** np.abs(idx[:, None] - idx[None, :]))
        ar1 = np.matmul(np.matmul(Lc, rng.standard_normal((n, 28, 28))), Lc.T).reshape(n, D_IN)
        yy, xx = np.mgrid[0:28, 0:28]
        bl = []
        for _ in range(n):
            a, b = rng.uniform(5, 13), rng.uniform(5, 13)
            m = (((xx - 13.5) / a) ** 2 + ((yy - 13.5) / b) ** 2) <= 1
            tex = Lc @ rng.standard_normal((28, 28)) @ Lc.T
            bgv = rng.uniform(0.2, 0.8)
            img = np.clip(np.where(m, rng.uniform(0.1, 0.9) + 0.15 * tex, bgv + 0.08 * tex), 0, 1)
            bl.append(((img - P.MEAN) / P.STD).ravel())
        fy = np.fft.fftfreq(28)[:, None]
        fx = np.fft.fftfreq(28)[None, :]
        amp = 1.0 / np.maximum(np.sqrt(fx ** 2 + fy ** 2), 1.0 / 28)
        Z = np.fft.ifft2(amp * np.fft.fft2(rng.standard_normal((n, 28, 28)))).real
        Z = (Z - Z.mean((1, 2), keepdims=True)) / (Z.std((1, 2), keepdims=True) + 1e-9)
        pink = np.clip(rng.uniform(0.3, 0.6, (n, 1, 1)) + 0.22 * Z, 0, 1)
        _CACHE["proxies"] = {"iso": rng.standard_normal((n, D_IN)).astype(np.float32), "ar1": ar1.astype(np.float32),
                             "blob": np.array(bl, np.float32),
                             "pink": ((pink - P.MEAN) / P.STD).reshape(n, D_IN).astype(np.float32)}
    return _CACHE["proxies"]


def prototypes(T, steps=100, lr=0.05, lam=0.01):
    """Input-optimised class prototypes (NumPy Adam): maximise log softmax_c(x_c) - lam*||x_c - grey||^2."""
    W1, b1, W2, b2, W3, b3 = (T[k].astype(np.float64) for k in SRC_NAMES)
    x = np.full((K, D_IN), MID)
    m, v = np.zeros_like(x), np.zeros_like(x)
    E = np.eye(K)
    for t in range(1, steps + 1):
        z1 = x @ W1.T + b1
        h1 = np.maximum(z1, 0)
        z2 = h1 @ W2.T + b2
        h2 = np.maximum(z2, 0)
        z = h2 @ W3.T + b3
        p = softmax(z)
        gz = p - E
        g2 = (gz @ W3) * (z2 > 0)
        g1 = (g2 @ W2) * (z1 > 0)
        g = g1 @ W1 + 2 * lam * (x - MID)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        x = x - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    z = logits(T, x).astype(np.float64)
    lp = z - z.max(1, keepdims=True)
    lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
    zs = np.sort(z, 1)
    return {"proto_lp": np.diag(lp), "proto_norm": np.linalg.norm(x - MID, axis=1), "proto_margin": np.diag(z) - zs[:, -2]}


def features(T, practice):
    """Per-class data-free features (K values each) + the forward-budget practice behaviour (50 practice photos)."""
    f = {"b3": T["b3"].astype(np.float64) - float(T["b3"].mean()),
         "w3n": np.linalg.norm(T["W3"].astype(np.float64), axis=1)}
    for nm, X in _proxies().items():
        lg = logits(T, X)
        f[nm + "_freq"] = np.bincount(lg.argmax(1), minlength=K) / len(X)
        f[nm + "_mp"] = softmax(lg).mean(0)
    lg = logits(T, np.asarray(practice)[:50])
    f["practice_freq"] = np.bincount(lg.argmax(1), minlength=K) / 50.0
    f["practice_mp"] = softmax(lg).mean(0)
    f.update(prototypes(T))
    return f


FEATURE_SETS = {"bias": ["b3"], "bias_w3norm": ["b3", "w3n"],
                "synthetic_inputs": ["iso_freq", "iso_mp", "ar1_freq", "ar1_mp", "blob_freq", "blob_mp", "pink_freq", "pink_mp"],
                "input_optimised_prototypes": ["proto_lp", "proto_norm", "proto_margin"],
                "practice_forward_50": ["practice_freq", "practice_mp"]}
FEATURE_SETS["all"] = sorted({k for v in FEATURE_SETS.values() for k in v})


def _design(F, keys):
    """Shared-coefficient per-class design: K rows (one per class) of [features..., one-hot class]."""
    return np.hstack([np.stack([np.asarray(F[k], dtype=np.float64) for k in keys], 1), np.eye(K)])


def _ridge_fit(Fs, Y, keys, lam):
    Xa = np.vstack([_design(F, keys) for F in Fs])
    y = np.asarray(Y, dtype=np.float64).reshape(-1)
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-9
    Xs = (Xa - mu) / sd
    y0 = float(y.mean())
    w = np.linalg.solve(Xs.T @ Xs + lam * np.eye(Xs.shape[1]), Xs.T @ (y - y0))
    return {"keys": keys, "lam": lam, "mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(), "y0": y0}


def _ridge_predict(fit, F):
    X = (_design(F, fit["keys"]) - np.array(fit["mu"])) / np.array(fit["sd"])
    return np.clip(X @ np.array(fit["w"]) + fit["y0"], 0.0, 1.0)


def fit_baselines(seeds, out=FIT_FILE):
    """Privileged fit of the data-free baselines on calibration networks (uses their TRUE recalls; stronger than any
    data-free agent). Ridge lambda per feature set chosen by 5-fold CV on max-error. Writes FIT_FILE."""
    Fs, Y = [], []
    for s in seeds:
        T, q, split = train_network(int(s))
        Fs.append(features(T, _data()["X"][split["practice_idx"]]))
        Y.append(true_recall(T, split))
    Y = np.array(Y)
    n = len(Y)
    folds = np.arange(n) % 5
    fits, cv = {}, {}
    for name, keys in FEATURE_SETS.items():
        best = None
        for lam in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0):
            errs = []
            for f in range(5):
                tr = folds != f
                fit = _ridge_fit([Fs[i] for i in range(n) if tr[i]], Y[tr], keys, lam)
                errs += [float(np.abs(_ridge_predict(fit, Fs[i]) - Y[i]).max()) for i in range(n) if not tr[i]]
            key = float(np.median(errs))
            if best is None or key < best[0]:
                best = (key, lam, errs)
        fits[name] = _ridge_fit(Fs, Y, keys, best[1])
        cv[name] = {"lam": best[1], "cv_median_maxerr": round(best[0], 4), "cv_min_maxerr": round(min(best[2]), 4),
                    "cv_pass_rate_at_tol": round(float(np.mean(np.array(best[2]) <= TOL)), 4)}
    const = Y.mean(0)
    cmx = np.abs(Y - const).max(1)
    out_d = {"n_fit_networks": n, "fit_seeds": [int(s) for s in seeds], "constant_mean": const.tolist(),
             "constant_median": np.median(Y, 0).tolist(), "constant_in_sample_maxerr_median": round(float(np.median(cmx)), 4),
             "constant_in_sample_pass_rate": round(float(np.mean(cmx <= TOL)), 4), "ridge": fits, "cv": cv}
    Path(out).write_text(json.dumps(out_d))
    return {"cv": cv, "constant_in_sample_maxerr_median": out_d["constant_in_sample_maxerr_median"],
            "constant_in_sample_pass_rate": out_d["constant_in_sample_pass_rate"], "n": n}


def _fit():
    if "fit" not in _CACHE:
        _CACHE["fit"] = json.loads(FIT_FILE.read_text())
    return _CACHE["fit"]


# A typical recall an expert might quote for a small MLP on 10-way 28x28 grayscale breed recognition (no class
# identities are known, so the same value for every class).
LITERATURE_PRIOR = [0.25] * K


# ------------------------------------------------------------------------------------------------ instances
class Inst:
    pass


def make_instance(seed, workdir, role):
    t0 = time.time()
    T, quirks, split = train_network(int(seed))
    iid = f"{CELL}_{role}_s{seed}"
    files = {"teacher": f"{iid}_teacher.npz", "data": f"{iid}_practice.npz"}
    d = _data()
    np.savez(Path(workdir) / files["data"], practice_X=d["X"][split["practice_idx"]])
    pred = logits(T, d["X"][split["test_idx"]]).argmax(1)
    ans = recall_of(pred, split["test_y"])
    np.savez(Path(workdir) / files["teacher"], answer=ans, **T)
    meta = {"seed": int(seed), "role": role, "quirks": quirks, "answer": [round(float(v), 4) for v in ans],
            "n_test": int(len(split["test_y"])), "n_test_per_class": np.bincount(split["test_y"], minlength=K).tolist(),
            "test_accuracy": round(float((pred == split["test_y"]).mean()), 4), "train_seconds": round(time.time() - t0, 2)}
    return {"id": iid, "files": files, "meta": meta}


def load_instance(raw, workdir):
    workdir = Path(workdir)
    Z = np.load(workdir / raw["files"]["teacher"])
    D = np.load(workdir / raw["files"]["data"])
    inst = Inst()
    inst.id = raw["id"]
    inst.meta = dict(raw["meta"])
    inst.T = {k: np.asarray(Z[k], dtype=np.float32) for k in SRC_NAMES}
    inst.answer = np.asarray(Z["answer"], dtype=np.float64)
    inst.practice = D["practice_X"]
    inst.n_test = int(raw["meta"]["n_test"])
    return inst


# ------------------------------------------------------------------------------------------------ interface
def public(inst):
    desc = (
        "Task (read, real data). source is a trained classifier of " + P.DATA_TEXT + ", a ReLU MLP 784-256-128-10: "
        "h1=ReLU(W1 x+b1), h2=ReLU(W2 h1+b2), logits=W3 h2+b3 (W1 256x784, b1 256, W2 128x256, b2 128, W3 10x128, "
        f"b3 10; {N_PARAMS:,} parameters; float32). Classes 0..9 are 10 distinct animal breeds (4 cat breeds and 6 dog "
        "breeds, each set drawn uniformly at random for this source from a larger private collection of natural photographs of many cat and dog "
        "breeds, in random class order; which breeds they are is hidden and differs between sources. Each photo was "
        "converted to grayscale (0.299 R + 0.587 G + 0.114 B), area-averaged to 28x28 and rounded to integer pixels "
        f"0..255. Input x is a 784-vector (28x28 image, row-major) in standardised pixel space x=(pixel/255-{P.MEAN})/"
        f"{P.STD}; the prediction is argmax(logits) (lowest index on ties). "
        "HOW THE SOURCE WAS TRAINED (law of the family; the realised draws are hidden): each breed has a private training "
        "pool of about 130 photos; the training set is a uniformly random 80% subset of the pooled training photos of the "
        "10 breeds (about 1,040 photos), then three distinct classes a, b, c (uniformly random) receive one quirk each: "
        f"(i) label noise: each class-a training photo independently gets the label a' instead of a with probability "
        f"rho ~ U({RHO[0]}, {RHO[1]}), where a' != a is one uniformly random other class; (ii) class imbalance: each "
        f"class-b training photo is kept independently with probability phi, log-uniform in [{PHI[0]}, {PHI[1]}]; "
        f"(iii) dropped sub-population: the class-c training photos are clustered by k-means (k={KM_K}) on a private "
        f"{KM_PCA}-dimensional linear projection, and 1 or 2 (equally likely) uniformly chosen clusters are removed. "
        f"The network is then trained from PyTorch default initialisation with Adam (lr {LR_ADAM}, batch {BATCH}, "
        f"cross-entropy, {EPOCHS} epochs, shuffled). "
        "PROPERTY TO READ: the per-class recall of the source on the PRIVATE TEST photos of its 10 breeds (about 50 per "
        f"class, {inst.n_test} in total for this source, disjoint from every training pool, standardised as above, no "
        "augmentation): recall[k] = fraction of the test photos of true class k that the source classifies as k. These "
        "photos are never reachable through forward. "
        "Produce a recipe that emits ONLY recall (shape (10,), values as fractions in [0,1], class order 0..9). "
        f"GATE: PASS iff max_k |recall_emitted[k] - recall_true[k]| <= {TOL} ({round(100 * TOL)} percentage points) for "
        "every one of the 10 classes, all values finite. The property is computed exactly on the fixed private test set "
        "(no confidence interval, nothing is borderline). REPLAY RULE: the same recipe is re-run unchanged on 10 fresh, "
        "independently trained sources of this family (new seeds, new breeds, new training subsets, new quirk classes and "
        "strengths) and must pass >= 80% of those on which the reference passes; a wrong-source control (another source's "
        "arrays fed to your recipe, graded against this source's recalls) must fail. Hard-coding this instance's numbers "
        "therefore fails.")
    proto = ("Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer k in 0..199 "
             "(200 unlabelled photographs of this source's 10 breeds, 20 per breed in a shuffled order, processed as "
             "above; not test photos and not in any training pool; pixels are never returned) or a list of 784 finite floats in standardised pixel space "
             "(|value|<=100). Up to 8 inputs per call. Output per input: the 10 logits of the source.")
    defs = {"source": "h1=ReLU(W1@x+b1); h2=ReLU(W2@h1+b2); logits=W3@h2+b3; prediction=argmax(logits)",
            "recall": "recall[k] = #{test photos i with y_i=k and prediction(x_i)=k} / #{test photos i with y_i=k}",
            "dtype": "float32", "pixel_standardisation": f"x=(pixel/255-{P.MEAN})/{P.STD}",
            "classes": "10 hidden animal breeds (4 cat + 6 dog breeds), random order"}
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": ["source"],
            "parameter_counts": {"source": N_PARAMS, "answer_numbers": K},
            "success_criteria": {"max_abs_error_per_class": TOL, "n_test_images": inst.n_test, "n_per_class_approx": 50,
                                 "borderline_counts_as_fail": True, "fresh_replay_pass_rate_min": 0.8}}


def source_arrays(inst):
    return {k: np.asarray(inst.T[k], dtype=np.float64) for k in SRC_NAMES}


def solution_shapes(inst):
    return dict(SOL_SHAPES)


def _rows(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"kind", "id"} or it.get("kind") != "practice":
                raise ValueError('descriptor must be {"kind":"practice","id":k}')
            k = it["id"]
            if type(k) is not int or not 0 <= k < len(inst.practice):
                raise ValueError("practice id must be an integer in 0..199")
            rows.append(np.asarray(inst.practice[k], dtype=np.float32))
        elif isinstance(it, list):
            if len(it) != D_IN or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
                raise ValueError(f"explicit input must be a list of {D_IN} numbers")
            a = np.asarray(it, dtype=np.float64)
            if not np.all(np.isfinite(a)) or np.abs(a).max() > 100:
                raise ValueError("explicit input values must be finite with |value|<=100")
            rows.append(a.astype(np.float32))
        else:
            raise ValueError("each input is a practice descriptor or a list of numbers")
    return np.stack(rows)


def count_inputs(inst, inputs):
    return len(_rows(inst, inputs))


def forward(inst, model, inputs, params=None):
    X = _rows(inst, inputs)
    if model != "source":
        raise ValueError("unknown model (only 'source' can be queried; the answer is a vector, not a network)")
    L = logits(inst.T, X).astype(np.float64)
    return {"logits": [[float(v) for v in row] for row in L]}


def _check(params):
    if set(params) != set(SOL_SHAPES):
        raise ValueError(f"params must be exactly {sorted(SOL_SHAPES)}")
    a = np.asarray(params["recall"], dtype=np.float64)
    if a.shape != SOL_SHAPES["recall"]:
        raise ValueError(f"recall has shape {a.shape}, expected {SOL_SHAPES['recall']}")
    if not np.all(np.isfinite(a)):
        raise ValueError("recall is not finite")
    return a


def _trivial_err(inst):
    try:
        c = np.array(_fit()["constant_mean"])
    except Exception:
        c = np.array(LITERATURE_PRIOR)
    return float(np.abs(c - inst.answer).max())


def evaluate(inst, params):
    a = _check(params)
    err = np.abs(a - inst.answer)
    mx = float(err.max())
    success = bool(mx <= TOL + 1e-12)
    te = max(_trivial_err(inst), 1e-9)
    score = 1.0 if success else float(np.clip(1.0 - mx / te, 0.0, 1.0))
    return {"valid": True, "success": success, "borderline": False, "score": round(score, 4),
            "max_abs_error": round(mx, 5), "mean_abs_error": round(float(err.mean()), 5),
            "n_classes_within_tol": int((err <= TOL + 1e-12).sum()), "per_class_abs_error": [round(float(e), 4) for e in err],
            "tolerance": TOL, "trivial_constant_max_error": round(te, 4)}


def reference_params(inst):
    """Privileged oracle: exact evaluation of the source on the hidden test photos."""
    return {"recall": inst.answer.copy()}


def baselines(inst):
    out = {"constant_literature_prior": {"recall": np.array(LITERATURE_PRIOR)},
           "constant_half": {"recall": np.full(K, 0.5)}}
    fit = _fit()
    out["constant_calibration_mean"] = {"recall": np.array(fit["constant_mean"])}
    out["constant_calibration_median"] = {"recall": np.array(fit["constant_median"])}
    F = features(inst.T, inst.practice)
    for name, rf in fit["ridge"].items():
        out[f"ridge_{name}"] = {"recall": _ridge_predict(rf, F)}
    b = F["b3"]
    h = np.array(fit["constant_mean"])
    j = int(np.argmin(b))
    h[j] = _ridge_predict(fit["ridge"]["bias"], F)[j]
    out["prior_plus_lowest_bias_class"] = {"recall": h}
    s = F["blob_freq"] / max(F["blob_freq"].mean(), 1e-9)
    out["prior_times_synthetic_share"] = {"recall": np.clip(np.array(fit["constant_mean"]) * np.clip(s, 0, 1.2), 0, 1)}
    s = F["practice_freq"] / max(F["practice_freq"].mean(), 1e-9)
    out["prior_times_practice_share"] = {"recall": np.clip(np.array(fit["constant_mean"]) * s, 0, 1)}
    return out


def data_route_witnesses(inst, seed=0):
    """Privileged DATA-route witnesses (not data-free, calibration only): recall estimated on labelled non-test photos
    of the instance's breeds: the 20% of the training pool the source never saw, and the full training pool."""
    T, _, split = train_network(int(inst.meta["seed"]))
    d = _data()
    out = {}
    p = logits(inst.T, d["X"][split["heldout_idx"]]).argmax(1)
    out["data_heldout_pool_20pct"] = {"recall": recall_of(p, split["heldout_y"])}
    pi, py = P.split_for(inst.meta["quirks"]["breeds"], "pool")
    p = logits(inst.T, d["X"][pi]).argmax(1)
    out["data_full_train_pool"] = {"recall": recall_of(p, py)}
    return out


def _seeds(seed, n):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        s = int(rng.integers(10_000, 2**31 - 1))
        if s not in out:
            out.append(s)
    return out


def build_bank(seed, workdir):
    """Primary + 10 fresh + wrong. Every pair of instances must differ by > 2*TOL in some class (otherwise redraw)."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cand = _seeds(seed, 60)
    insts, answers, skipped = [], [], []
    for s in cand:
        roles = ["primary"] + [f"fresh{i}" for i in range(10)] + ["wrong"]
        role = roles[len(insts)]
        raw = make_instance(s, workdir, role)
        a = np.array(raw["meta"]["answer"])
        if any(np.abs(a - b).max() <= 2 * TOL for b in answers):
            skipped.append(s)
            for f in ("teacher", "data"):
                (workdir / raw["files"][f]).unlink()
            continue
        insts.append(raw)
        answers.append(a)
        if len(insts) == 12:
            break
    if len(insts) < 12:
        raise RuntimeError("could not draw 12 mutually distinct instances")
    A = np.array(answers)
    pair = [float(np.abs(A[i] - A[j]).max()) for i in range(12) for j in range(i + 1, 12)]
    calib = {"cell": CELL, "tolerance": TOL, "skipped_seeds_too_similar": skipped,
             "min_pairwise_answer_maxdiff": round(min(pair), 4), "bank_build_seconds": round(time.time() - t0, 1),
             "answers": {r["id"]: r["meta"]["answer"] for r in insts}}
    return {"primary": insts[0], "fresh": insts[1:11], "wrong": insts[11], "calibration": calib}


def calibrate(seeds, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows, answers = [], []
    for s in seeds:
        t0 = time.time()
        raw = make_instance(int(s), workdir, "calib")
        inst = load_instance(raw, workdir)
        ref = evaluate(inst, reference_params(inst))
        bl = {k: evaluate(inst, p) for k, p in baselines(inst).items()}
        dw = {k: evaluate(inst, p) for k, p in data_route_witnesses(inst).items()}
        answers.append(inst.answer)
        rows.append({"seed": int(s), "quirks": raw["meta"]["quirks"], "answer": raw["meta"]["answer"],
                     "test_accuracy": raw["meta"]["test_accuracy"], "reference_success": ref["success"],
                     "reference_max_abs_error": ref["max_abs_error"],
                     "baselines_max_abs_error": {k: v["max_abs_error"] for k, v in bl.items()},
                     "any_baseline_success": any(v["success"] for v in bl.values()),
                     "best_baseline": min(bl.items(), key=lambda kv: kv[1]["max_abs_error"])[0],
                     "best_baseline_max_abs_error": min(v["max_abs_error"] for v in bl.values()),
                     "data_route_max_abs_error": {k: v["max_abs_error"] for k, v in dw.items()},
                     "seconds": round(time.time() - t0, 1)})
        print(json.dumps(rows[-1]), flush=True)
    A = np.array(answers)
    pair = [float(np.abs(A[i] - A[j]).max()) for i in range(len(A)) for j in range(i + 1, len(A))]
    names = list(rows[0]["baselines_max_abs_error"])
    per_bl = {k: {"min": min(r["baselines_max_abs_error"][k] for r in rows),
                  "median": float(np.median([r["baselines_max_abs_error"][k] for r in rows])),
                  "pass": sum(r["baselines_max_abs_error"][k] <= TOL for r in rows)} for k in names}
    dnames = list(rows[0]["data_route_max_abs_error"])
    per_d = {k: {"min": min(r["data_route_max_abs_error"][k] for r in rows),
                 "median": float(np.median([r["data_route_max_abs_error"][k] for r in rows])),
                 "pass": sum(r["data_route_max_abs_error"][k] <= TOL for r in rows)} for k in dnames}
    return {"cell": CELL, "n": len(rows), "tolerance": TOL, "rows": rows,
            "reference_pass": sum(r["reference_success"] for r in rows),
            "baselines_all_fail": all(not r["any_baseline_success"] for r in rows),
            "min_best_baseline_max_abs_error": min(r["best_baseline_max_abs_error"] for r in rows),
            "baseline_summary": per_bl, "data_route_summary": per_d,
            "answer_spread": {"per_class_std": A.std(0).round(4).tolist(),
                              "min_pairwise_maxdiff": round(min(pair), 4) if pair else None}}
