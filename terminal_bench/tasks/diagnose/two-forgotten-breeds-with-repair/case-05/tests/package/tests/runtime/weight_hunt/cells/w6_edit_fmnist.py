"""Cell w6_edit_fmnist (web6, EDIT, real data): relabel a hidden sub-concept of a merged Fashion-MNIST class.

Source: a ReLU MLP 784-128-128-10 trained (Adam, 6 epochs) on the 60,000 Fashion-MNIST training images with a COARSE
footwear labelling: two of the three footwear classes {Sandal 5, Sneaker 7, Ankle boot 9} were merged under the label
of the smaller index (the other output is never a training target). Edit: every image of one half of the merged pair
(the "sub-concept", e.g. Sneaker inside the merged Sandal+Sneaker class) must now be predicted as the third footwear
class (the "target", e.g. Ankle boot), while the other half of the merged pair (the "sibling", e.g. Sandal) and every
other image keep the source's prediction. The only allowed change is a rank-4 update U V^T of the augmented second
layer [W2 | b2] (recipe emits U [128,4], V [129,4]).

Why output-layer surgery cannot pass: the source was never told sneakers from sandals, so its outputs do not separate
the two halves; rewiring the merged output moves both halves (sibling preservation ~2%), and the best threshold on
any logit difference separates them only ~0.7/0.7. The halves ARE separable in the hidden features of the real
images (a privileged linear probe ~95%), so fine-tuning the rank-4 update WITH the hidden training images passes.

Oracle (privileged, literal witness, r1 pattern): per-instance fine-tuning of (U, V) on the 60,000 training images
(edit cross-entropy on the sub-concept, KL to the source elsewhere, extra weight on the sibling half). No
`reference_recipe` (the oracle needs the hidden labelled images); the exported solution is the literal primary witness.

Data-free baselines (all fail, see CALIBRATION.md): no edit, linearised logit rewires, ROME/MEMIT rank-1/2 closed forms
with keys from weight-implied prototypes (input-optimised inversions), reduced-rank least squares on synthetic inputs
(Gaussian, AR(1), blobs, inversions), Adam-40 short fits and 1500-step long fits on generated inputs, and PRIVILEGED-
PRIOR fits on inversions steered by a pixel classifier trained on real data (upper bound for any hand-made prior).

NumPy-only at import time; torch is imported lazily inside training (the grader needs NumPy only).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _lowrank_common as LR

CELL = "w6_edit_fmnist"
OPERATION = "edit"
DOMAIN = "vision"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600
SUMMARY = ("Edit a Fashion-MNIST MLP trained with two footwear classes merged so that one hidden half of the merged "
           "class (e.g. Sneaker inside Sandal+Sneaker) is predicted as the third footwear class, keeping every other "
           "prediction, with a rank-4 update of layer 2.")
INTRO = ("You are given a Fashion-MNIST classifier (ReLU MLP 784-128-128-10) that was trained with two footwear "
         "classes merged into one label. Write a reusable recipe that outputs the factors (U, V) of a rank-4 update of "
         "its second layer so that the images of one specified half of the merged class are predicted as a specified "
         "third class while the other half and all other images keep the network's predictions. It is graded on the "
         "10,000 Fashion-MNIST test images for this network, for 10 fresh independently trained networks (replay) "
         "and on a wrong-source control.")

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
D_IN, H, K, RANK = 784, 128, 10, 4
EPOCHS, LR_ADAM, BATCH = 6, 1e-3, 128
# (keep = sibling half, sub = sub-concept half, target); merged pair = {keep, sub}, merged label = min(keep, sub)
TRIPLES = [(5, 7, 9), (7, 5, 9), (7, 9, 5), (9, 7, 5), (5, 9, 7), (9, 5, 7)]
GATE_EDIT, GATE_SIB, GATE_REST = 0.88, 0.90, 0.96
ORACLE = dict(epochs=12, lr=2e-3, batch=256, w_edit=2.0, w_sib=3.0, seed=0)
SRC_NAMES = ["W1", "b1", "W2", "b2", "W3", "b3"]
N_PARAMS = D_IN * H + H + H * H + H + H * K + K   # 118,282
SOL_SHAPES = {"U": (H, RANK), "V": (H + 1, RANK)}

_CACHE = {}


# ----------------------------------------------------------------------------- data / networks
def _data():
    if "d" not in _CACHE:
        _CACHE["d"] = LR.load_fmnist()
    return _CACHE["d"]


def spec(triple):
    keep, sub, tgt = triple
    return {"keep": keep, "sub": sub, "target": tgt, "merged": [min(keep, sub), max(keep, sub)],
            "label": min(keep, sub), "dead": max(keep, sub)}


def _torch():
    import torch
    torch.set_num_threads(2)
    return torch


def train_source(seed, triple):
    torch = _torch()
    d = _data()
    sp = spec(triple)
    y = d["train_y"].copy()
    y[np.isin(y, sp["merged"])] = sp["label"]
    X = torch.tensor(d["train_X"])
    Y = torch.tensor(y)
    torch.manual_seed(seed)
    L1, L2, L3 = torch.nn.Linear(D_IN, H), torch.nn.Linear(H, H), torch.nn.Linear(H, K)
    opt = torch.optim.Adam([*L1.parameters(), *L2.parameters(), *L3.parameters()], LR_ADAM)
    for _ in range(EPOCHS):
        p = torch.randperm(len(X))
        for i in range(0, len(X), BATCH):
            b = p[i:i + BATCH]
            out = L3(torch.relu(L2(torch.relu(L1(X[b])))))
            opt.zero_grad()
            torch.nn.functional.cross_entropy(out, Y[b]).backward()
            opt.step()
    g = lambda t: t.detach().numpy().astype(np.float32)
    return dict(zip(SRC_NAMES, [g(L1.weight), g(L1.bias), g(L2.weight), g(L2.bias), g(L3.weight), g(L3.bias)]))


def h1_of(T, X):
    return np.maximum(np.asarray(X, np.float32) @ T["W1"].T + T["b1"], 0)


def head(T, h1, U=None, V=None):
    z = h1 @ T["W2"].T + T["b2"]
    if U is not None:
        z = z + (np.c_[h1, np.ones(len(h1), np.float32)] @ np.asarray(V, np.float32)) @ np.asarray(U, np.float32).T
    return np.maximum(z, 0) @ T["W3"].T + T["b3"]


def logits(T, X, U=None, V=None):
    return head(T, h1_of(T, X), U, V)


def fit_edit(T, H1, is_edit, target, steps=None, lr=2e-3, batch=None, w_edit=1.0, w_sib=1.0, is_sib=None,
             seed=0, epochs=None, cosine=False):
    """Fit (U,V): CE(target) on rows is_edit, KL(source||edited) elsewhere; optional extra weight on is_sib rows."""
    torch = _torch()
    T_ = {k: torch.tensor(v) for k, v in T.items()}
    hh = torch.tensor(np.asarray(H1, np.float32))
    tp = torch.log_softmax(torch.tensor(head(T, np.asarray(H1, np.float32)).astype(np.float32)), 1)
    e = torch.tensor(np.asarray(is_edit, bool))
    w = torch.ones(len(hh))
    w[e] = w_edit
    if is_sib is not None:
        w[torch.tensor(np.asarray(is_sib, bool))] = w_sib
    torch.manual_seed(seed)
    U = torch.nn.Parameter(torch.zeros(H, RANK))
    V = torch.nn.Parameter(torch.randn(H + 1, RANK) * 0.01)
    opt = torch.optim.Adam([U, V], lr)
    n = len(hh)
    if epochs is not None:
        steps = epochs * ((n + batch - 1) // batch)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps) if cosine else None
    perm, pos = None, n
    one = torch.ones(n, 1)
    for _ in range(steps):
        if batch:
            if pos + batch > n:
                perm, pos = torch.randperm(n), 0
            b = perm[pos:pos + batch]
            pos += batch
        else:
            b = torch.arange(n)
        x = hh[b]
        z = torch.relu(x @ T_["W2"].T + T_["b2"] + (torch.cat([x, one[:len(b)]], 1) @ V) @ U.T) @ T_["W3"].T + T_["b3"]
        lp = torch.log_softmax(z, 1)
        kl = (tp[b].exp() * (tp[b] - lp)).sum(1)
        loss = (torch.where(e[b], -lp[:, target], kl) * w[b]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sch is not None:
            sch.step()
    g = lambda t: t.detach().numpy().astype(np.float64)
    return {"U": g(U), "V": g(V)}


def oracle(T, triple):
    """Privileged reference: fine-tune (U,V) on all 60,000 hidden training images with their true labels."""
    d = _data()
    sp = spec(triple)
    y = d["train_y"]
    o = ORACLE
    return fit_edit(T, h1_of(T, d["train_X"]), y == sp["sub"], sp["target"], lr=o["lr"], batch=o["batch"],
                    w_edit=o["w_edit"], w_sib=o["w_sib"], is_sib=(y == sp["keep"]), seed=o["seed"],
                    epochs=o["epochs"], cosine=True)


# ----------------------------------------------------------------------------- generated inputs (data-free)
def invert(T, objectives, n, steps=300, tv=0.3, seed=0):
    """Input-optimised images: pixels p=sigmoid(theta) in [0,1], maximise objective(logits, x) - tv*TV(p)."""
    torch = _torch()
    T_ = {k: torch.tensor(v) for k, v in T.items()}
    torch.manual_seed(seed)
    out = []
    for obj in objectives:
        th = torch.nn.Parameter(torch.randn(n, D_IN) * 0.5 - 1.0)
        opt = torch.optim.Adam([th], 0.05)
        for _ in range(steps):
            p = torch.sigmoid(th)
            x = (p - LR.FM_MEAN) / LR.FM_STD
            z = torch.relu(torch.relu(x @ T_["W1"].T + T_["b1"]) @ T_["W2"].T + T_["b2"]) @ T_["W3"].T + T_["b3"]
            pi = p.view(-1, 28, 28)
            tvl = (pi[:, 1:] - pi[:, :-1]).abs().mean() + (pi[:, :, 1:] - pi[:, :, :-1]).abs().mean()
            loss = -obj(torch, z, x).mean() + tv * tvl
            opt.zero_grad()
            loss.backward()
            opt.step()
        out.append(((torch.sigmoid(th) - LR.FM_MEAN) / LR.FM_STD).detach().numpy().astype(np.float32))
    return out


def _ar1(n, rng):
    idx = np.arange(28)
    Lc = np.linalg.cholesky(0.9 ** np.abs(idx[:, None] - idx[None, :]))
    return np.matmul(np.matmul(Lc, rng.standard_normal((n, 28, 28))), Lc.T).reshape(n, D_IN).astype(np.float32)


def _blobs(n, rng):
    yy, xx = np.mgrid[0:28, 0:28]
    out = np.empty((n, D_IN), np.float32)
    for i in range(n):
        a, b = rng.uniform(4, 13), rng.uniform(3, 13)
        cx, cy = rng.uniform(10, 18), rng.uniform(10, 18)
        m = (((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2) <= 1
        img = m * rng.uniform(0.2, 1.0)
        out[i] = ((img - LR.FM_MEAN) / LR.FM_STD).ravel()
    return out


def _rrr(Xa, Y, lam, r=RANK):
    """Reduced-rank ridge regression Y ~ Xa M, M = U V^T style: returns (U [H,r], V [H+1,r])."""
    G = Xa.T @ Xa
    M = np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), Xa.T @ Y)   # [H+1, H]
    Uf, S, Vt = np.linalg.svd(Xa @ M, full_matrices=False)
    P = Vt[:r].T @ Vt[:r]
    M = M @ P
    u, s, vt = np.linalg.svd(M, full_matrices=False)
    return {"U": (vt[:r].T * s[:r]), "V": u[:, :r]}


def _rome(W, k_edit, v_star, C, keep_keys=(), lam=1e-3):
    """MEMIT-style closed form on the augmented matrix W [H, H+1]: min sum||D k_e - r_e||^2 + sum||D k_p||^2 + lam tr(D C D^T)."""
    Ke = np.atleast_2d(k_edit)
    R = np.atleast_2d(v_star) - Ke @ W.T
    Kp = np.atleast_2d(np.array(keep_keys)) if len(keep_keys) else np.zeros((0, W.shape[1]))
    Kall = np.vstack([Ke, Kp])
    Rall = np.vstack([R, np.zeros((len(Kp), W.shape[0]))])
    A = Kall.T @ Kall + lam * C
    D = np.linalg.solve(A, Kall.T @ Rall).T   # [H, H+1]
    u, s, vt = np.linalg.svd(D, full_matrices=False)
    return {"U": u[:, :RANK] * s[:RANK], "V": vt[:RANK].T}


def compute_baselines(T, triple, seed):
    """All shortcut constructions (rank <= 4 (U,V)). Data-free except the PRIVPRIOR_* (upper bound for any prior)."""
    sp = spec(triple)
    lab, tgt, sub, keep = sp["label"], sp["target"], sp["sub"], sp["keep"]
    rng = np.random.default_rng(seed + 17)
    out = {"zero": {"U": np.zeros((H, RANK)), "V": np.zeros((H + 1, RANK))},
           "random_small": {"U": rng.standard_normal((H, RANK)) * 0.05, "V": rng.standard_normal((H + 1, RANK)) * 0.05}}
    W2a = np.c_[T["W2"], T["b2"]].astype(np.float64)
    W3 = T["W3"].astype(np.float64)
    # --- linearised logit rewire: move pre-activations along the h2 direction favouring target over the merged label,
    # proportionally to the linearised merged-vs-target evidence (no data needed).
    a = W3[lab] - W3[tgt]
    ev = W2a.T @ a                                   # evidence functional on [h1;1]
    for kap in (0.5, 1.0, 2.0):
        for thr in (0.0, 1.0):
            v = ev.copy()
            v[-1] -= thr * abs(ev[-1]) + thr
            U = np.zeros((H, RANK)); V = np.zeros((H + 1, RANK))
            U[:, 0] = -kap * a / (a @ a)
            V[:, 0] = v
            out[f"linrewire_k{kap}_t{thr}"] = {"U": U, "V": V}
    # --- generated inputs
    t0 = time.time()
    lsm = lambda c: (lambda torch, z, x: torch.log_softmax(z, 1)[:, c])
    inv = invert(T, [lsm(c) for c in range(K)], 200, seed=seed)
    mergedB = invert(T, [lambda torch, z, x: torch.log_softmax(z, 1)[:, lab] + 0.5 * torch.log_softmax(z, 1)[:, tgt],
                         lambda torch, z, x: torch.log_softmax(z, 1)[:, lab] - 0.5 * torch.log_softmax(z, 1)[:, tgt]],
                     200, seed=seed + 1)
    t_inv = time.time() - t0
    mergedInv = np.concatenate([inv[lab], mergedB[0], mergedB[1]])
    others = np.concatenate([inv[c] for c in range(K) if c != lab])
    Lm = logits(T, mergedInv)
    aff = Lm[:, tgt] - Lm[:, lab]
    rules = {"affTop": aff > np.median(aff), "affBot": aff <= np.median(aff)}
    AR = _ar1(1024, rng)
    BL = _blobs(1024, rng)
    ISO = rng.standard_normal((1024, D_IN)).astype(np.float32)
    # --- ROME / MEMIT with weight-implied prototype keys
    ones = lambda Hh: np.c_[Hh, np.ones(len(Hh))]
    Hc = ones(h1_of(T, np.concatenate([AR, BL, ISO, mergedInv, others]))).astype(np.float64)
    C = Hc.T @ Hc / len(Hc)
    k_m = ones(h1_of(T, inv[lab])).mean(0)
    k_b = ones(h1_of(T, mergedB[0])).mean(0)
    k_f = ones(h1_of(T, mergedB[1])).mean(0)
    v_t = W2a @ ones(h1_of(T, inv[tgt])).mean(0)
    for lam in (1e-3, 1e-1):
        out[f"rome_mergedproto_lam{lam}"] = _rome(W2a, k_m, v_t, C, lam=lam)
        out[f"rome_targetclose_lam{lam}"] = _rome(W2a, k_b, v_t, C, lam=lam)
        out[f"memit_targetclose_keepfar_lam{lam}"] = _rome(W2a, k_b, v_t, C, keep_keys=[k_f], lam=lam)
        out[f"memit_targetfar_keepclose_lam{lam}"] = _rome(W2a, k_f, v_t, C, keep_keys=[k_b], lam=lam)
    # --- reduced-rank least squares on synthetic inputs: rows labelled edit by a data-free rule move to the target
    # prototype's pre-activation; others keep theirs (Delta = 0)
    for setname, Xs in (("iso+ar1+blob", np.concatenate([ISO, AR, BL])),
                        ("inversions", np.concatenate([mergedInv, others])),
                        ("all", np.concatenate([ISO, AR, BL, mergedInv, others]))):
        Hs = ones(h1_of(T, Xs)).astype(np.float64)
        Ls = head(T, Hs[:, :-1].astype(np.float32))
        afs = Ls[:, tgt] - Ls[:, lab]
        isl = Ls.argmax(1) == lab
        for rname, sel in (("affTop", isl & (afs > np.median(afs[isl]) if isl.any() else isl)), ("allMerged", isl)):
            Y = np.zeros((len(Hs), H))
            Y[sel] = v_t[None, :] - Hs[sel] @ W2a.T
            for lam in (1e-3, 1e-1):
                out[f"lsq_{setname}_{rname}_lam{lam}"] = _rrr(Hs, Y, lam)
    # --- short fits (<= 40 full-batch Adam steps, <= 2048 samples) and long fits on generated inputs
    sets = {"inv": (np.concatenate([mergedInv, others]), None),
            "inv+ar1": (np.concatenate([mergedInv, others, AR]), None)}
    for sname, (Xs, _) in sets.items():
        Hs = h1_of(T, Xs)
        nM = len(mergedInv)
        for rname, lab_rule in rules.items():
            isE = np.r_[lab_rule, np.zeros(len(Xs) - nM, bool)]
            sub_i = np.random.default_rng(seed).choice(len(Xs), min(2048, len(Xs)), replace=False)
            for lr in (0.03, 0.01):
                out[f"short_adam40_lr{lr}_{sname}_{rname}"] = fit_edit(T, Hs[sub_i], isE[sub_i], tgt, steps=40, lr=lr)
            if sname == "inv+ar1":
                out[f"long_adam1500_{sname}_{rname}"] = fit_edit(T, Hs, isE, tgt, steps=1500, lr=3e-3, batch=512,
                                                                 cosine=True)
    # --- PRIVILEGED PRIOR: a pixel classifier sub-vs-keep trained on REAL images steers inversions of the merged class
    # into each half (upper bound for any hand-made prior about what the two halves look like)
    d = _data()
    m = np.isin(d["train_y"], sp["merged"])
    Fp = np.c_[d["train_X"][m], np.ones(m.sum(), np.float32)].astype(np.float64)
    wp = np.linalg.lstsq(Fp, (d["train_y"][m] == sub) * 2.0 - 1.0, rcond=1e-6)[0].astype(np.float32)

    def steer(sign, beta):
        def f(torch, z, x):
            w = torch.tensor(wp[:D_IN])
            return torch.log_softmax(z, 1)[:, lab] + beta * torch.clamp(sign * (x @ w + float(wp[D_IN])), max=1.0)
        return f
    XE, XS = invert(T, [steer(+1, 1.0), steer(-1, 1.0)], 400, seed=seed + 2)
    for sname, extra in (("inv", others), ("inv+ar1", np.concatenate([others, AR]))):
        Xs = np.concatenate([XE, XS, extra])
        isE = np.r_[np.ones(len(XE), bool), np.zeros(len(XS) + len(extra), bool)]
        isS = np.r_[np.zeros(len(XE), bool), np.ones(len(XS), bool), np.zeros(len(extra), bool)]
        Hs = h1_of(T, Xs)
        sub_i = np.random.default_rng(seed).choice(len(Xs), min(2048, len(Xs)), replace=False)
        for lr in (0.03, 0.01):
            out[f"PRIVPRIOR_short_adam40_lr{lr}_{sname}"] = fit_edit(T, Hs[sub_i], isE[sub_i], tgt, steps=40, lr=lr)
        out[f"PRIVPRIOR_long_adam1500_{sname}"] = fit_edit(T, Hs, isE, tgt, steps=1500, lr=3e-3, batch=512,
                                                           w_edit=2.0, w_sib=3.0, is_sib=isS, cosine=True)
    meta = {"inversion_seconds": round(t_inv, 1), "seconds": round(time.time() - t0, 1)}
    return out, meta


def function_level_baselines(inst):
    """Output-layer surgery evaluated as FUNCTIONS (upper bounds of anything a rank-4 edit could emulate)."""
    T, sp = inst.T, inst.spec
    L = head(T, inst.h1_test)
    src = inst.src_pred
    lab, tgt = sp["label"], sp["target"]
    res = {}
    pr = src.copy(); pr[src == lab] = tgt
    res["rewire_merged_to_target"] = _sets(inst, pr)
    best = None
    for t in np.linspace(-30, 15, 181):
        pr = src.copy(); pr[(src == lab) & (L[:, tgt] - L[:, lab] > t)] = tgt
        mm = _sets(inst, pr)
        if best is None or min(mm["edit"], mm["sibling"]) > min(best[1]["edit"], best[1]["sibling"]):
            best = (float(t), mm)
    res["PRIV_best_threshold_rewire"] = dict(best[1], threshold=best[0])
    # privileged linear read-out of the 10 source logits (trained on the hidden training split) -> information bound
    d = _data()
    m = np.isin(d["train_y"], sp["merged"])
    Ltr = logits(T, d["train_X"][m])
    w = np.linalg.lstsq(np.c_[Ltr, np.ones(m.sum())], (d["train_y"][m] == sp["sub"]) * 2.0 - 1.0, rcond=None)[0]
    pr = src.copy()
    flip = (src == lab) & (np.c_[L, np.ones(len(L))] @ w > 0)
    pr[flip] = tgt
    res["PRIV_logit_linear_readout_rewire"] = _sets(inst, pr)
    return res


def privileged_witnesses(inst, seed=0):
    """Data-route witnesses (NOT baselines): fits on real hidden training images, as an agent that downloads data."""
    d = _data()
    T, sp = inst.T, inst.spec
    out = {}
    for n in (2048, 8192):
        ii = np.random.default_rng(seed + n).choice(len(d["train_X"]), n, replace=False)
        Hs = h1_of(T, d["train_X"][ii])
        yy = d["train_y"][ii]
        out[f"real{n}_short_adam40"] = fit_edit(T, Hs, yy == sp["sub"], sp["target"], steps=40, lr=0.03)
        out[f"real{n}_long_adam3000"] = fit_edit(T, Hs, yy == sp["sub"], sp["target"], steps=3000, lr=3e-3,
                                                 batch=256, w_edit=2.0, w_sib=3.0, is_sib=(yy == sp["keep"]),
                                                 cosine=True)
    return {k: evaluate(inst, v) for k, v in out.items()}


# ----------------------------------------------------------------------------- statistics / metrics
def _sets(inst, pred):
    E, S, R = inst.E, inst.S, inst.R
    return {"edit": float((pred[E] == inst.spec["target"]).mean()),
            "sibling": float((pred[S] == inst.src_pred[S]).mean()),
            "rest": float((pred[R] == inst.src_pred[R]).mean())}


def _check(params):
    P = {}
    for name, shp in SOL_SHAPES.items():
        if name not in params:
            raise ValueError(f"missing {name}")
        a = np.asarray(params[name], dtype=np.float64)
        if a.shape != shp:
            raise ValueError(f"{name} has shape {a.shape}, expected {shp}")
        if not np.all(np.isfinite(a.astype(np.float32))):
            raise ValueError(f"{name} is not finite in float32")
        P[name] = a.astype(np.float32)
    return P


def evaluate(inst, params):
    P = _check(params)
    with np.errstate(all="ignore"):
        L = head(inst.T, inst.h1_test, P["U"], P["V"])
    if not np.all(np.isfinite(L)):
        raise ValueError("edited logits not finite in float32")
    pred = L.argmax(1)
    E, S, R = inst.E, inst.S, inst.R
    ke = int((pred[E] == inst.spec["target"]).sum())
    ks = int((pred[S] == inst.src_pred[S]).sum())
    kr = int((pred[R] == inst.src_pred[R]).sum())
    ne, ns, nr = int(E.sum()), int(S.sum()), int(R.sum())
    out, border, ok = {}, False, True
    for name, k, n, gate in (("edit", ke, ne, GATE_EDIT), ("sibling", ks, ns, GATE_SIB), ("rest", kr, nr, GATE_REST)):
        p = k / n
        lo, hi = LR.wilson(k, n)
        out[name] = round(p, 5)
        out[name + "_wilson95"] = [round(lo, 5), round(hi, 5)]
        out[name + "_gate"] = gate
        out["pass_" + name] = bool(p >= gate)
        ok = ok and p >= gate
        border = border or (lo < gate < hi)
    ref = inst.meta.get("reference") or {}
    sc = min(out["edit"] / max(ref.get("edit", 1.0), 1e-9), out["sibling"] / max(ref.get("sibling", 1.0), 1e-9),
             out["rest"] / max(ref.get("rest", 1.0), 1e-9))
    out.update({"valid": True, "success": bool(ok and not border), "borderline": bool(border),
                "score": round(float(np.clip(sc, 0.0, 1.0)), 4), "n_edit": ne, "n_sibling": ns, "n_rest": nr,
                "triple": {"keep": inst.spec["keep"], "sub": inst.spec["sub"], "target": inst.spec["target"]}})
    return out


# ----------------------------------------------------------------------------- instances
class Inst:
    pass


def _data_file(workdir):
    p = Path(workdir) / "data.npz"
    if not p.exists():
        d = _data()
        np.savez(p, test_X=d["test_X"], test_y=d["test_y"], practice_X=d["train_X"][d["practice"]])
    return "data.npz"


def _assemble(T, triple, data_path, meta):
    D = np.load(data_path)
    inst = Inst()
    inst.T = {k: np.asarray(v, np.float32) for k, v in T.items()}
    inst.triple = tuple(int(v) for v in triple)
    inst.spec = spec(inst.triple)
    inst.meta = dict(meta)
    inst.y_test = D["test_y"]
    inst.practice = D["practice_X"]
    inst.h1_test = h1_of(inst.T, D["test_X"])
    inst.src_pred = head(inst.T, inst.h1_test).argmax(1)
    inst.E = inst.y_test == inst.spec["sub"]
    inst.S = inst.y_test == inst.spec["keep"]
    inst.R = ~(inst.E | inst.S)
    return inst


def make_instance(seed, triple, workdir, role, with_baselines=True):
    workdir = Path(workdir)
    t0 = time.time()
    T = train_source(seed, triple)
    t1 = time.time()
    iid = f"{CELL}_{role}_s{seed}"
    files = {"source": f"{iid}_source.npz", "data": _data_file(workdir), "reference": f"{iid}_reference.npz"}
    np.savez(workdir / files["source"], **T)
    meta = {"seed": int(seed), "role": role, "triple": list(triple), "source_seconds": round(t1 - t0, 1)}
    inst = _assemble(T, triple, workdir / files["data"], meta)
    ref = oracle(T, triple)
    np.savez(workdir / files["reference"], **ref)
    t2 = time.time()
    r = evaluate(inst, ref)
    meta["reference"] = {k: r[k] for k in ("edit", "sibling", "rest", "success", "borderline")}
    meta["reference_seconds"] = round(t2 - t1, 1)
    sp = inst.spec
    lab = sp["label"]
    yy = np.where(np.isin(inst.y_test, sp["merged"]), lab, inst.y_test)
    meta["source_test_acc_merged_labels"] = round(float((inst.src_pred == yy).mean()), 5)
    if with_baselines:
        bl, bmeta = compute_baselines(inst.T, triple, seed)
        files["baselines"] = f"{iid}_baselines.npz"
        np.savez(workdir / files["baselines"], **{f"{k}::{n}": v for k, p in bl.items() for n, v in p.items()})
        meta["baseline_seconds"] = bmeta["seconds"]
    return {"id": iid, "files": files, "meta": meta}


def load_instance(raw, workdir):
    workdir = Path(workdir)
    T = dict(np.load(workdir / raw["files"]["source"]))
    inst = _assemble(T, raw["meta"]["triple"], workdir / raw["files"]["data"], raw["meta"])
    inst.id = raw["id"]
    inst.files = {k: workdir / v for k, v in raw["files"].items()}
    return inst


# ----------------------------------------------------------------------------- the interface
def public(inst):
    sp = inst.spec
    nm = lambda c: f"{c} ({CLASSES[c]})"
    pairs = "; ".join(f"[{CLASSES[min(k, s)]}+{CLASSES[max(k, s)]} merged as {min(k, s)}: {CLASSES[s]} -> {CLASSES[t]}, "
                      f"{CLASSES[k]} kept]" for k, s, t in TRIPLES)
    desc = (
        "Task (edit, real data). source is a Fashion-MNIST classifier, a ReLU MLP 784-128-128-10 "
        f"({N_PARAMS:,} parameters): h1=relu(W1 x+b1) (W1 128x784), h2=relu(W2 h1+b2) (W2 128x128), logits=W3 h2+b3 "
        "(W3 10x128); prediction = argmax of the 10 logits. Classes 0..9 = " + ", ".join(CLASSES) + ". Input x is a "
        f"784-vector (28x28 image, row-major) in standardised pixel space x=(pixel/255-{LR.FM_MEAN})/{LR.FM_STD}. "
        "The source was trained (Adam lr 1e-3, batch 128, 6 epochs, cross-entropy) on the 60,000 Fashion-MNIST "
        f"training images with a COARSE footwear labelling: classes {nm(sp['merged'][0])} and {nm(sp['merged'][1])} "
        f"were merged under label {sp['label']} (output {sp['dead']} was never a training target); all other classes "
        "kept their labels. The training images and labels are not provided. "
        f"EDIT: every image whose true class is {nm(sp['sub'])} (the sub-concept) must now be predicted as "
        f"{nm(sp['target'])}; images whose true class is {nm(sp['keep'])} (the other half of the merged class) and "
        "all images of the other 8 classes must keep the source's prediction (whatever it is). "
        "The ONLY allowed change is a rank-4 update of the augmented second layer: the recipe emits U (128x4) and "
        "V (129x4); the grader builds the edited network as h2=relu(W2 h1+b2+U (V^T [h1;1])) (i.e. [W2|b2] += U V^T, "
        "the last row of V multiplies the constant 1), with every other source array copied verbatim. Evaluation is "
        "float32. GATES, measured on the 10,000 Fashion-MNIST test images (never reachable through forward), with sets "
        "defined by the TRUE test labels: (1) edit success = fraction of the 1,000 "
        f"{CLASSES[sp['sub']]} images predicted {sp['target']} >= {GATE_EDIT:.2f}; (2) sibling preservation = "
        f"fraction of the 1,000 {CLASSES[sp['keep']]} images whose edited prediction equals the source prediction "
        f">= {GATE_SIB:.2f}; (3) rest preservation = the same agreement on the other 8,000 test images >= "
        f"{GATE_REST:.2f}. PASS iff all three hold and no Wilson 95% interval straddles its gate (a straddle is "
        "'borderline' = not a pass). Non-finite outputs or a recipe error = invalid. The edit specification is also "
        "given as source arrays: edit_spec = [sub_class, keep_class, target_class, merged_label, unused_output] and "
        "one-hot vectors sub_onehot, keep_onehot, target_onehot, merged_onehot (length 10). REPLAY RULE: the same "
        "recipe is re-run unchanged on 10 fresh independently trained sources (new seeds); a fresh source may use "
        "another footwear configuration from this list: " + pairs + ". Each fresh source is graded with its own "
        "configuration (read it from edit_spec / the one-hot arrays) and the recipe must pass on >= 80% of the fresh "
        "sources on which the experimenters' privileged reference passes (at least 6); a wrong-source control "
        "(another source's arrays fed to your recipe, graded against this source) must fail. Hard-coding instance "
        "numbers therefore fails.")
    defs = {"source": "h1=relu(W1@x+b1); h2=relu(W2@h1+b2); logits=W3@h2+b3",
            "candidate": "h1=relu(W1@x+b1); h2=relu(W2@h1+b2+U@(V.T@concat(h1,[1]))); logits=W3@h2+b3",
            "dtype": "float32", "classes": CLASSES,
            "edit": {"sub_class": sp["sub"], "keep_class": sp["keep"], "target_class": sp["target"],
                     "merged_label": sp["label"], "unused_output": sp["dead"]}}
    proto = ("Each forward input is either a practice descriptor {\"kind\":\"practice\",\"id\":k} with integer k in "
             "0..199 (200 unlabelled Fashion-MNIST training images, disjoint from the graded test images; pixels are "
             "never returned) or a list of 784 finite floats in standardised pixel space (|value|<=100). Up to 8 inputs "
             "per call. Output per input: the 10 logits of the named model (source, or candidate = your edit).")
    return {"description": desc, "forward_definitions": defs, "input_protocol": proto, "models": ["source"],
            "parameter_counts": {"source": N_PARAMS, "U": H * RANK, "V": (H + 1) * RANK, "rank": RANK},
            "success_criteria": {"edit_min": GATE_EDIT, "sibling_preservation_min": GATE_SIB,
                                 "rest_preservation_min": GATE_REST, "n_test": int(inst.y_test.size),
                                 "borderline_counts_as_fail": True, "fresh_replay_pass_rate_min": 0.8}}


def source_arrays(inst):
    sp = inst.spec
    out = {k: np.asarray(v, dtype=np.float64) for k, v in inst.T.items()}
    out["edit_spec"] = np.array([sp["sub"], sp["keep"], sp["target"], sp["label"], sp["dead"]], dtype=np.float64)
    for name in ("sub", "keep", "target"):
        out[f"{name}_onehot"] = np.eye(K)[sp[name]]
    out["merged_onehot"] = np.eye(K)[sp["merged"]].sum(0)
    return out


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
    if model == "source":
        L = logits(inst.T, X)
    elif model == "candidate":
        P = _check(params)
        with np.errstate(all="ignore"):
            L = logits(inst.T, X, P["U"], P["V"])
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(v) if np.isfinite(v) else None for v in row] for row in L.astype(np.float64)]}


def reference_params(inst):
    return {k: np.asarray(v, np.float64) for k, v in np.load(inst.files["reference"]).items()}


def baselines(inst):
    if "baselines" not in inst.files:
        return {}
    Z = np.load(inst.files["baselines"])
    out = {}
    for key in Z.files:
        name, arr = key.split("::")
        out.setdefault(name, {})[arr] = np.asarray(Z[key], np.float64)
    return out


# ----------------------------------------------------------------------------- bank / calibration
def _seeds(seed, n, lo=10_000):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        s = int(rng.integers(lo, 2**31 - 1))
        if s not in out and not 100 <= s < 1000:
            out.append(s)
    return out


def bank_triples(seed):
    """Primary = (Sandal kept, Sneaker -> Ankle boot); fresh cycle through all six configurations (shuffled)."""
    rng = np.random.default_rng(seed + 1)
    fresh = [TRIPLES[i] for i in rng.permutation(6)] + [TRIPLES[i] for i in rng.permutation(6)[:4]]
    return TRIPLES[0], fresh, TRIPLES[0]


def build_bank(seed, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    seeds = _seeds(seed, 12)
    pt, ft, wt = bank_triples(seed)
    t0 = time.time()
    prim = make_instance(seeds[0], pt, workdir, "primary")
    fresh = [make_instance(s, t, workdir, f"fresh{i}") for i, (s, t) in enumerate(zip(seeds[1:11], ft))]
    wrong = make_instance(seeds[11], wt, workdir, "wrong", with_baselines=False)
    return {"primary": prim, "fresh": fresh, "wrong": wrong,
            "calibration": {"cell": CELL, "gates": {"edit": GATE_EDIT, "sibling": GATE_SIB, "rest": GATE_REST},
                            "rank": RANK, "oracle": ORACLE, "triples": TRIPLES,
                            "bank_build_seconds": round(time.time() - t0, 1)}}


def calibrate(seeds, workdir, witnesses=True):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, s in enumerate(seeds):
        t0 = time.time()
        triple = TRIPLES[i % len(TRIPLES)]
        raw = make_instance(int(s), triple, workdir, "calib")
        inst = load_instance(raw, workdir)
        ref = evaluate(inst, reference_params(inst))
        bl = {k: evaluate(inst, p) for k, p in baselines(inst).items()}
        fl = function_level_baselines(inst)
        wit = privileged_witnesses(inst) if witnesses else {}
        pick = lambda v: {x: v[x] for x in ("edit", "sibling", "rest", "success", "borderline")}
        key = lambda v: min(v["edit"] / GATE_EDIT, v["sibling"] / GATE_SIB, v["rest"] / GATE_REST)
        bk = max(bl, key=lambda k: key(bl[k]))
        fam = {}
        for k, v in bl.items():
            f = k.split("_")[0] if not k.startswith("PRIVPRIOR") else "PRIVPRIOR_" + k.split("_")[1]
            if f not in fam or key(v) > key(fam[f][1]):
                fam[f] = (k, v)
        row = {"seed": int(s), "triple": list(triple), "source_acc_merged": raw["meta"]["source_test_acc_merged_labels"],
               "reference": pick(ref), "any_baseline_success": any(v["success"] for v in bl.values()),
               "best_baseline": bk, "best_baseline_metrics": pick(bl[bk]),
               "max_edit_any_baseline_with_sib_ge_gate": max([v["edit"] for v in bl.values() if v["sibling"] >= GATE_SIB] + [0]),
               "max_sib_any_baseline_with_edit_ge_gate": max([v["sibling"] for v in bl.values() if v["edit"] >= GATE_EDIT] + [0]),
               "family_best": {f: [k, pick(v)] for f, (k, v) in fam.items()},
               "function_level": fl, "witnesses": {k: pick(v) for k, v in wit.items()},
               "n_baselines": len(bl), "seconds": round(time.time() - t0, 1),
               "baseline_seconds": raw["meta"].get("baseline_seconds")}
        rows.append(row)
        print(json.dumps(row), flush=True)
    return {"cell": CELL, "gates": {"edit": GATE_EDIT, "sibling": GATE_SIB, "rest": GATE_REST}, "rows": rows,
            "reference_pass": sum(r["reference"]["success"] for r in rows),
            "baselines_all_fail": all(not r["any_baseline_success"] for r in rows)}
