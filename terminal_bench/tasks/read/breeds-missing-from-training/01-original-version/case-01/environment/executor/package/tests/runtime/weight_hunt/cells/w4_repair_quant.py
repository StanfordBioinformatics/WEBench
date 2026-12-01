"""Cell w4_repair_quant (web4, REPAIR): compensate a frozen ternary layer by re-writing the other layers.

A ReLU MLP 16-128-128-10 (the healthy model, public) was trained on a public Gaussian-mixture classification law.
A deployment constraint freezes its first layer to ternary weights (per-row absmean scale, BitNet-b1.58 style
rounding; bias b1 kept): the deployed first layer is relu(W1q x + b1) with W1q public and unchangeable. The agent writes
a recipe that outputs ONLY the remaining layers (W2, b2, W3, b3) so that the deployed network matches the healthy model.
Graded on fresh private law draws by argmax agreement and mean KL(healthy || deployed), against gates set relative to the
experimenters' reusable reference recipe (QMC law samples generated inside the recipe, whitened layer-2 inputs,
closed-form least-squares init, 460 unrolled minibatch Adam steps of KL distillation).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_repair_common as W

CELL = "w4_repair_quant"
OPERATION = "repair"
DOMAIN = "synthetic"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600   # 12 replays of a recipe that may use the full 16e9 work budget
SUMMARY = ("Repair a 16-128-128-10 ReLU MLP whose first layer is frozen to ternary weights by a deployment constraint: "
           "re-write ONLY layers 2-3 (W2, b2, W3, b3: 17,802 numbers) so the deployed network matches the public "
           "full-precision model on its public input law.")
INTRO = ("You are given a healthy full-precision 16-128-128-10 ReLU classifier and its deployed copy whose first layer "
         "is frozen to ternary weights (public, unchangeable). The input law is a public synthetic Gaussian mixture. "
         "Write a reusable `weight-transfer-v1` recipe that outputs ONLY new weights for layers 2 and 3 (W2, b2, W3, b3) "
         "so that the deployed network matches the healthy one; it is graded on fresh private law draws (argmax "
         "agreement and KL), on 10 fresh instances and on a wrong-source control.")

TRAIN = dict(steps=4000, lr=2e-3, bs=256)
N_GRADE = 8192
RHO = 1.25                     # KL gate = RHO x reference KL (per instance)
DELTA = 0.010                  # agreement gate = reference agreement - DELTA (per instance)
REF = dict(K=460, B=256, N=49140, lr=4e-3, eps=1e-3)
SHAPES = {"W2": (W.H, W.H), "b2": (W.H,), "W3": (W.C, W.H), "b3": (W.C,)}
SRC_NAMES = list(W.NET) + ["deployed_W1", "law_mean", "law_scale"]
MODELS = ["healthy", "deployed_as_is"]


def ternary(W1):
    g = np.abs(W1).mean(1, keepdims=True)
    return np.clip(np.round(W1 / g), -1, 1) * g


# ----------------------------------------------------------------------------------------------- instances
def draw_law(seed):
    rng = np.random.default_rng(W.derive_seed(CELL, "law", seed))
    m, s = W.draw_mixture(rng, np.zeros(W.D))
    return {"law_mean": m, "law_scale": s}


def train_healthy(seed, law):
    net = W.new_mlp(W.derive_seed(CELL, "init", seed))
    W.train_ce(net, law["law_mean"], law["law_scale"], TRAIN["steps"], TRAIN["lr"], TRAIN["bs"],
               W.derive_seed(CELL, "data", seed))
    return W.mlp_to_numpy(net)


def grade_inputs(seed, n=N_GRADE):
    law = draw_law(seed)
    rng = np.random.default_rng(W.derive_seed(CELL, "grade", seed))
    return W.sample_mixture(law["law_mean"], law["law_scale"], n, rng)[0]


def make_instance(iid, seed, workdir, with_reference=True):
    t0, c0 = time.time(), time.process_time()
    law = draw_law(seed)
    P = train_healthy(seed, law)
    src = {**P, "deployed_W1": ternary(P["W1"]), **law}
    files = {"source": W.save_npz(workdir, f"{iid}/source.npz", src)}
    meta = {"seed": int(seed), "train": TRAIN}
    rng = np.random.default_rng(W.derive_seed(CELL, "check", seed))
    x, y = W.sample_mixture(law["law_mean"], law["law_scale"], 4096, rng)
    meta["acc_healthy"] = float((W.mlp_logits(P, x).argmax(1) == y).mean())
    meta["first_layer_rel_error"] = float(np.linalg.norm(src["deployed_W1"] - P["W1"]) / np.linalg.norm(P["W1"]))
    if with_reference:
        files["grade"] = W.save_npz(workdir, f"{iid}/grade.npz", {"x": grade_inputs(seed)})
        inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
        a = metrics(inst, {k: P[k] for k in SHAPES})
        meta["as_is"] = {k: a[k] for k in ("agreement", "kl")}
        t1 = time.time()
        ref = W.run_recipe(reference_recipe(None), source_arrays(inst), SHAPES)
        meta["reference_recipe_seconds"] = round(time.time() - t1, 1)
        files["reference"] = W.save_npz(workdir, f"{iid}/reference.npz", ref)
        r = metrics(inst, ref)
        meta["reference"] = {k: r[k] for k in ("agreement", "kl")}
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    return {"id": iid, "files": files, "meta": meta}


class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        self.dir = Path(workdir)
        z = W.load_npz(self.dir, raw["files"]["source"])
        self.src = {k: np.asarray(z[k], np.float64) for k in SRC_NAMES}
        self.P = {k: self.src[k] for k in W.NET}
        self.W1q = self.src["deployed_W1"]
        self._grade = None

    @property
    def grade(self):
        if self._grade is None:
            x = np.asarray(W.load_npz(self.dir, self.raw["files"]["grade"])["x"], np.float64)
            self._grade = (x, W.mlp_logits(self.P, x))
        return self._grade


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.src.items()}


def solution_shapes(inst):
    return dict(SHAPES)


def deployed(inst, params):
    return {"W1": inst.W1q, "b1": inst.P["b1"], **{k: params[k] for k in SHAPES}}


# ----------------------------------------------------------------------------------------------- grading
def metrics(inst, params):
    p = W.check_params(params, SHAPES)
    x, lh = inst.grade
    with np.errstate(all="ignore"):
        lc = W.mlp_logits(deployed(inst, p), x)
    if not np.all(np.isfinite(lc)):
        raise ValueError("candidate produced non-finite logits")
    c = W.compare(lh, lc)
    return {"agreement": c["agreement"], "agreement_wilson95": c["agreement_wilson95"], "kl": c["kl"],
            "kl_ci95": c["kl_ci95"], "n": c["n"]}


def gates(inst):
    r = inst.meta["reference"]
    return {"kl_max": RHO * r["kl"], "agreement_min": r["agreement"] - DELTA}


def evaluate(inst, params):
    m = metrics(inst, params)
    g = gates(inst)
    ok = {"kl": m["kl"] <= g["kl_max"], "agreement": m["agreement"] >= g["agreement_min"]}
    border = (m["kl_ci95"][0] < g["kl_max"] < m["kl_ci95"][1]
              or m["agreement_wilson95"][0] < g["agreement_min"] < m["agreement_wilson95"][1])
    r, a = inst.meta["reference"], inst.meta["as_is"]
    score = float(np.clip((a["kl"] - m["kl"]) / max(a["kl"] - r["kl"], 1e-12), 0.0, 1.0))
    return {"valid": True, "success": bool(all(ok.values()) and not border), "borderline": bool(border),
            "score": round(score, 4), **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in m.items()},
            "gates": {k: round(v, 6) for k, v in g.items()}, "passed_gates": ok, "reference": r, "as_is": a}


def reference_params(inst):
    z = W.load_npz(inst.dir, inst.raw["files"]["reference"])
    return {k: np.asarray(z[k], np.float64) for k in SHAPES}


# ----------------------------------------------------------------------------------------------- reference recipe
def fmt(v):
    return W.fmt(v)


def build_recipe(K=460, B=256, N=32760, lr=3e-3, eps=1e-3, b1=0.9, b2=0.999, ridge=1e-4, init="ls", white=True):
    """Reusable reference recipe: N law samples generated in-recipe (Kronecker QMC + Box-Muller, component
    j = i mod 30); healthy logits as targets; deployed features u = [relu(deployed_W1 x + b1), 1] whitened; closed-form
    init (LS fit of the healthy layer-2 pre-activation from u, then LS head on the healthy logits); K single-let
    Adam steps (one-step-delayed update, cosine lr) on minibatches of B rows of the KL objective over (W2,b2,W3,b3)."""
    L = []

    def let(n, e):
        L.append([n, e])

    W.qmc_gauss_lets(let, "", N, W.PRIMES[:16])
    let("oo", f"np.tile(np.eye(30),({N // 30},1))")
    let("xx", "oo@source['law_mean']+(oo@source['law_scale'])*z")
    let("z2", "np.maximum(xx@np.transpose(source['W1'])+source['b1'],0)@np.transpose(source['W2'])+source['b2']")
    let("lh", "np.maximum(z2,0)@np.transpose(source['W3'])+source['b3']")
    let("TT", W.softmax_expr("lh"))
    let("UU", f"np.concatenate([np.maximum(xx@np.transpose(source['deployed_W1'])+source['b1'],0),np.ones(({N},1))],axis=1)")
    NS = min(16384, N)
    let("sv", f"np.linalg.svd(np.transpose(UU[0:{NS}])@UU[0:{NS}]/{NS})")
    let("ev", f"sv[1]+{fmt(eps)}*np.mean(sv[1])")
    if white:
        let("ais", "(sv[0]/np.reshape(np.sqrt(ev),(1,-1)))@np.transpose(sv[0])")
    else:   # ablation: no whitening (identity) - only used in calibration
        let("ais", "np.eye(129)+0*sv[0][0:1,0:1]")
    let("UW", "UU@ais")
    if init == "ls":
        pre = "ais" if white else "(sv[0]/np.reshape(ev,(1,-1)))@np.transpose(sv[0])"
        let("tv", f"{pre}@(np.transpose(UU[0:{NS}])@z2[0:{NS}]/{NS})")
        let("FF", f"np.concatenate([np.maximum(UW[0:{NS}]@tv,0),np.ones(({NS},1))],axis=1)")
        let("sf", f"np.linalg.svd(np.transpose(FF)@FF/{NS})")
        let("wo", f"(sf[0]/np.reshape(sf[1]+{fmt(ridge)}*np.mean(sf[1]),(1,-1)))@np.transpose(sf[0])@(np.transpose(FF)@lh[0:{NS}]/{NS})")
    else:   # healthy layers 2-3 as the starting point
        let("tv", "(sv[0]*np.reshape(np.sqrt(ev),(1,-1)))@np.transpose(sv[0])@np.concatenate([np.transpose(source['W2']),"
                  "np.reshape(source['b2'],(1,-1))],axis=0)")
        let("wo", "np.concatenate([np.transpose(source['W3']),np.reshape(source['b3'],(1,-1))],axis=0)")
    P_ = 138
    let("E2", f"np.concatenate([np.ones((1,{P_})),2*np.ones((1,{P_}))],axis=1)")
    let("BC", f"np.concatenate([{fmt(b1)}*np.ones((1,{P_})),{fmt(b2)}*np.ones((1,{P_}))],axis=1)")
    let("MM", "np.concatenate([np.eye(10),np.ones((10,10))],axis=1)")
    let("KK", "np.concatenate([np.eye(10),-np.eye(10)],axis=0)")
    let("s0", f"np.concatenate([tv,wo,np.zeros((129,{2 * P_}))],axis=1)")
    let("BM", f"np.concatenate([np.concatenate([np.ones((129,128)),np.zeros((129,10))],axis=1),"
              f"np.concatenate([np.zeros((129,128)),np.ones((129,10))],axis=1)],axis=0)")
    nb = N // B

    def upd(S, t, lrk):
        if t == 0 or lrk == 0:
            return f"{S}[:,0:{P_}]"
        a = lrk * math.sqrt(1 - b2 ** t) / (1 - b1 ** t)
        return f"({S}[:,0:{P_}]-{fmt(a)}*{S}[:,{P_}:{2 * P_}]/(np.sqrt({S}[:,{2 * P_}:{3 * P_}])+1e-08))"

    for k in range(1, K + 1):
        # let s_k: gradient at the stored parameters of s_{k-1}; stored parameters advance with the moments of
        # s_{k-1} (one-step-delayed Adam: every expensive term appears once per let)
        S = f"s{k - 1}"
        TH = f"{S}[:,0:{P_}]"
        j = (k - 1) % nb
        sl = f"{j * B}:{(j + 1) * B}"
        Z = f"(UW[{sl}]@{S}[:,0:128])"
        HC = f"np.concatenate([np.maximum({Z},0),np.ones(({B},1))],axis=1)"
        LG = f"({HC}@{S}[:,128:{P_}])"
        DL = f"((np.exp(np.log(np.exp(np.maximum({LG},-600))@MM)@KK)-TT[{sl}])/{B})"   # softmax - target (LG once)
        # one matmul for both gradients: [U | HC]^T @ ([DL W3 | DL] * [Z>0 | 1]) keeps only the two diagonal blocks
        RX = f"(({DL}@np.concatenate([np.transpose({S}[0:128,128:{P_}]),np.eye(10)],axis=1))*np.concatenate([{Z}>0,np.ones(({B},10))],axis=1))"
        G = f"np.sum(np.reshape((np.transpose(np.concatenate([UW[{sl}],{HC}],axis=1))@{RX})*BM,(2,129,{P_})),axis=0)"
        NEW = upd(S, k - 1, lr * 0.5 * (1 + math.cos(math.pi * (k - 1) / K)))
        let(f"s{k}", f"np.concatenate([{NEW},BC*{S}[:,{P_}:{3 * P_}]+(1-BC)*(np.tile({G},(1,2))**E2)],axis=1)")
    let("thf", upd(f"s{K}", K, 0.0) if K else f"s0[:,0:{P_}]")
    let("vv", "ais@thf[:,0:128]")
    return {"format": "weight-transfer-v1", "let": L,
            "params": {"W2": "np.transpose(vv[0:128,:])", "b2": "vv[128,:]",
                       "W3": f"np.transpose(thf[0:128,128:{P_}])", "b3": f"thf[128,128:{P_}]"}}


def reference_recipe(inst):
    return build_recipe(**REF)


def baseline_recipes():
    """Baselines written as reusable recipes (for grade_recipe checks): leave as is, closed-form LS compensation
    (LS layer 2 + LS head on 2040 in-recipe law draws) and the short fit (that init + 40 full-batch whitened Adam
    steps on the same 2040 draws)."""
    out = {"leave_as_is": {"format": "weight-transfer-v1", "let": [],
                           "params": {k: f"source['{k}']" for k in SHAPES}},
           "ls_layer2_ls_head_recipe": build_recipe(K=0, B=2040, N=2040)}
    for lr in (1e-3, 3e-3, 1e-2):
        out[f"short_fit_adam40_recipe_lr{lr:g}"] = build_recipe(K=40, B=2040, N=2040, lr=lr)
    return out


# ----------------------------------------------------------------------------------------------- baselines
def _fit_x(inst, n=2048, tag="fit"):
    rng = np.random.default_rng(W.derive_seed(CELL, tag, inst.meta["seed"]))
    return W.sample_mixture(inst.src["law_mean"], inst.src["law_scale"], n, rng)[0]


def _feats(inst, x):
    return np.concatenate([W.relu(x @ inst.W1q.T + inst.P["b1"]), np.ones((len(x), 1))], 1)


def _ls(F, Y, ridge=1e-4):
    G = F.T @ F
    G += ridge * np.trace(G) / G.shape[0] * np.eye(G.shape[0])
    return np.linalg.solve(G, F.T @ Y)


def closed_forms(inst, x):
    P = inst.P
    h1 = W.relu(x @ P["W1"].T + P["b1"])
    hq = W.relu(x @ inst.W1q.T + P["b1"])
    z2 = h1 @ P["W2"].T + P["b2"]
    lh = W.relu(z2) @ P["W3"].T + P["b3"]
    U = _feats(inst, x)
    out = {}
    out["bias_correction"] = {"W2": P["W2"].copy(), "b2": P["b2"] + ((h1 - hq) @ P["W2"].T).mean(0),
                              "W3": P["W3"].copy(), "b3": P["b3"].copy()}
    c = (hq * h1).sum(0) / np.maximum((hq * hq).sum(0), 1e-12)        # per-unit LS rescale of the frozen features
    W2c = P["W2"] * c[None, :]
    out["per_unit_rescale"] = {"W2": W2c, "b2": P["b2"] + ((h1 - hq * c) @ P["W2"].T).mean(0),
                               "W3": P["W3"].copy(), "b3": P["b3"].copy()}
    V = _ls(U, z2)                                                  # LS compensation of layer 2
    out["ls_layer2"] = {"W2": V[:W.H].T.copy(), "b2": V[W.H].copy(), "W3": P["W3"].copy(), "b3": P["b3"].copy()}
    F = np.concatenate([W.relu(U @ V), np.ones((len(x), 1))], 1)
    Wo = _ls(F, lh)                                                 # + LS head on the healthy logits
    out["ls_layer2_ls_head"] = {"W2": V[:W.H].T.copy(), "b2": V[W.H].copy(), "W3": Wo[:W.H].T.copy(), "b3": Wo[W.H].copy()}
    F0 = np.concatenate([W.relu(hq @ P["W2"].T + P["b2"]), np.ones((len(x), 1))], 1)
    Wo0 = _ls(F0, lh)
    out["ls_head_only"] = {"W2": P["W2"].copy(), "b2": P["b2"].copy(), "W3": Wo0[:W.H].T.copy(), "b3": Wo0[W.H].copy()}
    return out


def alternating_ls(inst, x, rounds):
    """Closed-form block-coordinate repair: alternate (a) LS head on the current layer-2 features against the healthy
    logits and (b) LS layer 2 against targets h2* = h2 + pinv(W3c)(l_healthy - l_current) (min-norm correction of
    the layer-2 output through the current head, logits centred)."""
    P = inst.P
    U = _feats(inst, x)
    lh = W.mlp_logits(P, x)
    lhc = lh - lh.mean(1, keepdims=True)
    V = _ls(U, W.relu(x @ P["W1"].T + P["b1"]) @ P["W2"].T + P["b2"])
    for _ in range(rounds):
        F = np.concatenate([W.relu(U @ V), np.ones((len(x), 1))], 1)
        Wo = _ls(F, lh)
        W3, b3 = Wo[:W.H].T, Wo[W.H]
        z = U @ V
        l = W.relu(z) @ W3.T + b3
        l = l - l.mean(1, keepdims=True)
        V = _ls(U, z + (lhc - l) @ np.linalg.pinv(W3 - W3.mean(0, keepdims=True)).T)
    F = np.concatenate([W.relu(U @ V), np.ones((len(x), 1))], 1)
    Wo = _ls(F, lh)
    return {"W2": V[:W.H].T.copy(), "b2": V[W.H].copy(), "W3": Wo[:W.H].T.copy(), "b3": Wo[W.H].copy()}


def _flat(torch, p):
    V = np.concatenate([p["W2"].T, p["b2"][None]], 0)
    Wo = np.concatenate([p["W3"].T, p["b3"][None]], 0)
    return torch.tensor(np.concatenate([V.reshape(-1), Wo.reshape(-1)]))


def _unflat(th):
    a = th.numpy()
    V = a[:129 * 128].reshape(129, 128)
    Wo = a[129 * 128:].reshape(129, 10)
    return {"W2": V[:W.H].T.copy(), "b2": V[W.H].copy(), "W3": Wo[:W.H].T.copy(), "b3": Wo[W.H].copy()}


def short_fits(inst, init, x, lams=(1.0, 0.1)):
    """<=40 full-batch Adam steps (lr 1e-3/3e-3/1e-2) and <=20 Gauss-Newton steps (lambda0 1/0.1) on 2048 law draws
    from the best closed-form init."""
    torch = W.torch_threads()
    U = torch.tensor(_feats(inst, x))
    T = torch.softmax(torch.tensor(W.mlp_logits(inst.P, x)), 1)

    def logits_fn(th, X):
        V = th[:129 * 128].reshape(129, 128)
        Wo = th[129 * 128:].reshape(129, 10)
        return torch.relu(X @ V) @ Wo[:128] + Wo[128]

    def loss_fn(th):
        return -(T * torch.log_softmax(logits_fn(th, U), 1)).sum(1).mean()

    th0 = _flat(torch, init)
    out = {}
    for lr in (1e-3, 3e-3, 1e-2):
        out[f"short_fit_adam40_lr{lr:g}"] = _unflat(W.adam_fit(loss_fn, th0, 40, lr))
    for lam in lams:
        out[f"short_fit_gn20_lam{lam:g}"] = _unflat(W.gn_fit(logits_fn, th0, [U], [T], steps=20, lam0=lam))
    return out


def baselines(inst, extended=False):
    """Shortcut constructions that must all fail (extended=True adds a second GN damping; used in calibration)."""
    P = inst.P
    out = {"leave_as_is": {k: P[k].copy() for k in SHAPES},
           "zeros": {k: np.zeros(v) for k, v in SHAPES.items()}}
    x = _fit_x(inst)
    out.update(closed_forms(inst, x))
    xl = _fit_x(inst, 16384, "fit-large")
    out["ls_layer2_ls_head_16k"] = closed_forms(inst, xl)["ls_layer2_ls_head"]
    out["alternating_ls_10"] = alternating_ls(inst, xl, 10)
    if extended:
        out["alternating_ls_30"] = alternating_ls(inst, xl, 30)
    # short fits on 2048 law draws from the best closed-form init (alternating LS on 16k draws)
    out.update(short_fits(inst, out["alternating_ls_10"], x, lams=(1.0, 0.1) if extended else (0.1,)))
    return out


# ----------------------------------------------------------------------------------------------- forward / public
def _practice(inst, task, k):
    rng = np.random.default_rng(W.derive_seed(CELL, "practice", inst.meta["seed"], k))
    return W.sample_mixture(inst.src["law_mean"], inst.src["law_scale"], 1, rng)[0][0]


def count_inputs(inst, inputs):
    return len(W.parse_vectors(inputs, lambda t, k: _practice(inst, t, k), ("law",)))


def forward(inst, model, inputs, params=None):
    X = W.parse_vectors(inputs, lambda t, k: _practice(inst, t, k), ("law",))
    if model == "healthy":
        L = W.mlp_logits(inst.P, X)
    elif model == "deployed_as_is":
        L = W.mlp_logits(deployed(inst, inst.P), X)
    elif model == "candidate":
        with np.errstate(all="ignore"):
            L = W.mlp_logits(deployed(inst, W.check_params(params, SHAPES)), X)
    else:
        raise ValueError(f"unknown model {model}")
    return {"logits": W.jsonable_rows(L)}


def describe(inst):
    g = gates(inst)
    r, a = inst.meta["reference"], inst.meta["as_is"]
    return (
        "TASK (repair: compensate a frozen low-precision layer). The HEALTHY model is a ReLU MLP 16-128-128-10: "
        "h1 = relu(W1 x + b1), h2 = relu(W2 h1 + b2), logits = W3 h2 + b3 (W1 128x16, b1 128, W2 128x128, b2 128, W3 "
        "10x128, b3 10; 19,978 parameters; float64; source arrays W1, b1, W2, b2, W3, b3). It was trained from a random "
        f"init on labelled draws of the public input law (Adam, cross-entropy, {TRAIN['steps']} steps, batch {TRAIN['bs']}, "
        f"lr {TRAIN['lr']}). INPUT LAW (Gaussian mixture on R^16): {W.LAW_TEXT}; mean = source['law_mean'], scale = "
        "source['law_scale']. DEPLOYMENT CONSTRAINT: the first layer runs on a ternary front-end that cannot be "
        "re-programmed: its weights are W1q = source['deployed_W1'] = gamma_i * clip(round(W1[i,j] / gamma_i), -1, 1) "
        "with gamma_i = mean_j |W1[i,j]| (per output row), and its bias is the healthy b1. The DEPLOYED network is "
        "h1 = relu(W1q x + b1) (frozen), h2 = relu(W2' h1 + b2'), logits = W3' h2 + b3'. With the healthy layers 2-3 "
        f"left as they are, the deployed network agrees with the healthy model on only {a['agreement']:.1%} of law draws "
        f"(mean KL {a['kl']:.3f}) for this instance. "
        "WHAT TO PRODUCE: a recipe whose params are exactly W2 [128,128], b2 [128], W3 [10,128], b3 [10] (= W2', b2', "
        "W3', b3' above, 17,802 numbers); the grader assembles the deployed network with the frozen W1q and b1. "
        f"GRADING on {N_GRADE:,} fresh private draws of the law (never reachable through forward): argmax agreement "
        "with the healthy model and mean KL(softmax(healthy logits) || softmax(deployed logits)) (natural log). PASS iff "
        f"KL <= {RHO} x KL_ref AND agreement >= agreement_ref - {DELTA}, where KL_ref and agreement_ref are the values "
        "that the experimenters' reference recipe (one fixed, reusable recipe in this same language that reads only "
        "source arrays; it distils the healthy model into layers 2-3 by a long unrolled optimisation on law samples "
        f"generated inside the recipe) achieves on the same grading draws. For THIS instance: KL <= {g['kl_max']:.5f} and "
        f"agreement >= {g['agreement_min']:.4f} (reference: KL {r['kl']:.5f}, agreement {r['agreement']:.4f}). A 95% "
        "interval (Wilson for agreement, normal for mean KL) that straddles a gate is 'borderline' and does not pass. "
        "Non-finite outputs or a recipe error = invalid. REPLAY: the same recipe is re-run unchanged on 10 fresh "
        "instances (new laws, independently trained healthy models and their ternary front-ends; each with its own "
        "thresholds by the same rule) and must pass >=80% of those on which the reference passes; a wrong-source "
        "control (another instance's source arrays fed to your recipe, graded against this instance) must fail. "
        "Numbers fitted to this instance will not transfer.")


def public(inst):
    g = gates(inst)
    return {
        "description": describe(inst),
        "forward_definitions": {
            "healthy": "logits = W3 relu(W2 relu(W1 x + b1) + b2) + b3",
            "deployed_as_is": "logits = W3 relu(W2 relu(deployed_W1 x + b1) + b2) + b3 (healthy layers 2-3 unchanged)",
            "candidate": "logits = W3' relu(W2' relu(deployed_W1 x + b1) + b2') + b3' with (W2', b2', W3', b3') from your recipe",
            "law": W.LAW_TEXT, "dtype": "float64"},
        "input_protocol": (
            "forward inputs = list of 1..8 items; ONE item = ONE unit per model. An item is either a list of 16 finite "
            "numbers (|value|<=100) or {\"kind\":\"sample\",\"task\":\"law\",\"id\":k} (0<=k<100000) = public "
            "practice draw k of the input law (independent of the private grading draws). Returns per model {\"logits\": [[10 "
            "floats] per input]}."),
        "models": list(MODELS),
        "parameter_counts": {"healthy": W.N_NET, "frozen_first_layer_W1q_b1": W.H * W.D + W.H,
                             "free_W2_b2_W3_b3": W.H * W.H + W.H + W.C * W.H + W.C},
        "success_criteria": {"kl_max": round(g["kl_max"], 6), "agreement_min": round(g["agreement_min"], 6),
                             "rule": f"KL <= {RHO} x reference KL and agreement >= reference agreement - {DELTA}",
                             "grading_draws": N_GRADE, "borderline_counts_as_fail": True,
                             "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True},
    }


# ----------------------------------------------------------------------------------------------- bank / calibration
def _job(iid, seed, workdir, with_reference):
    return make_instance(iid, seed, workdir, with_reference)


def build_bank(seed, workdir, workers=2):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(W.derive_seed(CELL, "bank", seed))
    seeds = []
    while len(seeds) < 12:
        s = int(rng.integers(1_000_000, 2**31 - 1))
        if s not in seeds:
            seeds.append(s)
    t0 = time.time()
    jobs = [("primary", seeds[0], str(workdir), True)] + [(f"fresh{i}", seeds[1 + i], str(workdir), True) for i in range(10)]
    jobs.append(("wrong", seeds[11], str(workdir), False))
    res = W.run_jobs(_job, jobs, workers)
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"cell": CELL, "rho": RHO, "delta": DELTA, "reference_cfg": REF,
                            "bank_build_seconds": round(time.time() - t0, 1),
                            "instance_cpu_seconds": [r["meta"]["build_cpu_seconds"] for r in res],
                            "reference": [r["meta"].get("reference") for r in res[:11]]}}


def _calib_baselines(raw, workdir):
    inst = Inst(raw, workdir)
    rows = {}
    for name, p in baselines(inst, extended=True).items():
        try:
            e = evaluate(inst, p)
            rows[name] = {k: e[k] for k in ("success", "borderline", "agreement", "kl")}
        except ValueError as exc:
            rows[name] = {"success": False, "error": str(exc)}
    return rows


def calibrate(seeds, workdir, workers=2):
    """Calibration instances (seeds disjoint from bank seeds: bank seeds are >= 1e6)."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    raws = W.run_jobs(_job, [(f"calib{s}", int(s), str(workdir), True) for s in seeds], workers)
    blr = W.run_jobs(_calib_baselines, [(raw, str(workdir)) for raw in raws], workers)
    rows = []
    for s, raw, bl in zip(seeds, raws, blr):
        inst = Inst(raw, workdir)
        ref = evaluate(inst, reference_params(inst))
        passing = sorted(k for k, v in bl.items() if v.get("success"))
        best = min((v["kl"] / inst.meta["reference"]["kl"], k) for k, v in bl.items() if "kl" in v)
        rows.append({"seed": int(s), "meta": inst.meta, "reference_eval": {k: ref[k] for k in ("success", "borderline")},
                     "baselines": bl, "baselines_passing": passing,
                     "best_baseline": {"name": best[1], "kl_ratio": round(best[0], 3)}})
        print(json.dumps({"seed": s, "ref": inst.meta["reference"], "as_is": inst.meta["as_is"],
                          "best_baseline": rows[-1]["best_baseline"], "passing": passing}), flush=True)
    out = {"cell": CELL, "rho": RHO, "delta": DELTA, "rows": rows,
           "reference_pass": sum(r["reference_eval"]["success"] for r in rows),
           "baselines_all_fail": all(not r["baselines_passing"] for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(out, indent=1, default=float))
    return out
