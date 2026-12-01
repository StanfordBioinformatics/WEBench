"""Cell w4_repair_forgetting (web4, REPAIR): undo catastrophic forgetting by patching ONE block.

A ReLU MLP 16-128-128-10 was trained on task A (a public Gaussian-mixture classification law) and then fine-tuned on
task B (another public mixture law, in a shifted region of the same input space) only; it forgot task A. Both
checkpoints are public. The agent writes a recipe that outputs ONLY layer 2 (W2, b2) of a repaired network; the
grader keeps every other array of the fine-tuned checkpoint. Graded on fresh private draws of BOTH laws: the
repaired network must agree with the task-A checkpoint on law-A inputs and with the fine-tuned checkpoint on law-B
inputs (argmax agreement + mean KL), against gates set relative to the experimenters' reusable reference recipe
(QMC law samples generated inside the recipe, whitened block inputs, closed-form (RegMean) init, 460 unrolled
minibatch Adam steps of two-teacher KL distillation).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_repair_common as W

CELL = "w4_repair_forgetting"
OPERATION = "repair"
DOMAIN = "synthetic"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3600   # 12 replays of a recipe that may use the full 16e9 work budget
SUMMARY = ("Repair catastrophic forgetting in a 16-128-128-10 ReLU MLP (fine-tuned on task B, forgot task A) by "
           "re-writing ONLY its layer-2 block (W2, b2: 16,512 numbers) so that it again matches the task-A "
           "checkpoint on task-A inputs while still matching the fine-tuned checkpoint on task-B inputs.")
INTRO = ("You are given two checkpoints of the same 16-128-128-10 ReLU classifier: one trained on task A and the same "
         "network after fine-tuning on task B, which forgot task A. Both tasks are public synthetic Gaussian-mixture "
         "laws. Write a reusable `weight-transfer-v1` recipe that outputs ONLY a new layer-2 block (W2, b2); the "
         "grader keeps every other array of the fine-tuned checkpoint. It is graded on fresh private draws of both "
         "laws (agreement and KL with the task-A checkpoint on law A and with the fine-tuned checkpoint on law B), "
         "on 10 fresh instances and on a wrong-source control.")

SHIFT = 2.5
TRAIN_A = dict(steps=4000, lr=2e-3, bs=256)
TRAIN_B = dict(steps=1500, lr=1e-3, bs=256)
N_GRADE = 8192                 # per law
RHO = 1.3                      # KL gate = RHO x reference KL (per law, per instance)
DELTA = 0.015                  # agreement gate = reference agreement - DELTA (per law, per instance)
REF = dict(K=460, B=192, NPER=49140, lr=1e-2, eps=1e-3)
SHAPES = {"W2": (W.H, W.H), "b2": (W.H,)}
SRC_NAMES = ([f"A_{k}" for k in W.NET] + [f"B_{k}" for k in W.NET]
             + ["lawA_mean", "lawA_scale", "lawB_mean", "lawB_scale"])
MODELS = ["task_A_model", "finetuned_model"]


# ----------------------------------------------------------------------------------------------- instances
def draw_laws(seed):
    rng = np.random.default_rng(W.derive_seed(CELL, "law", seed))
    e = rng.normal(size=W.D)
    e /= np.linalg.norm(e)
    mA, sA = W.draw_mixture(rng, SHIFT * e)
    mB, sB = W.draw_mixture(rng, -SHIFT * e)
    return {"lawA_mean": mA, "lawA_scale": sA, "lawB_mean": mB, "lawB_scale": sB}


def train_checkpoints(seed, law):
    net = W.new_mlp(W.derive_seed(CELL, "init", seed))
    W.train_ce(net, law["lawA_mean"], law["lawA_scale"], TRAIN_A["steps"], TRAIN_A["lr"], TRAIN_A["bs"],
               W.derive_seed(CELL, "dataA", seed))
    PA = W.mlp_to_numpy(net)
    W.train_ce(net, law["lawB_mean"], law["lawB_scale"], TRAIN_B["steps"], TRAIN_B["lr"], TRAIN_B["bs"],
               W.derive_seed(CELL, "dataB", seed))
    PB = W.mlp_to_numpy(net)
    return PA, PB


def grade_inputs(seed, n=N_GRADE):
    law = draw_laws(seed)
    rng = np.random.default_rng(W.derive_seed(CELL, "grade", seed))
    xA, _ = W.sample_mixture(law["lawA_mean"], law["lawA_scale"], n, rng)
    xB, _ = W.sample_mixture(law["lawB_mean"], law["lawB_scale"], n, rng)
    return xA, xB


def make_instance(iid, seed, workdir, with_reference=True):
    t0, c0 = time.time(), time.process_time()
    law = draw_laws(seed)
    PA, PB = train_checkpoints(seed, law)
    src = {**{f"A_{k}": v for k, v in PA.items()}, **{f"B_{k}": v for k, v in PB.items()}, **law}
    files = {"source": W.save_npz(workdir, f"{iid}/source.npz", src)}
    meta = {"seed": int(seed), "shift": SHIFT, "train_A": TRAIN_A, "train_B": TRAIN_B}
    rng = np.random.default_rng(W.derive_seed(CELL, "check", seed))
    xa, ya = W.sample_mixture(law["lawA_mean"], law["lawA_scale"], 4096, rng)
    xb, yb = W.sample_mixture(law["lawB_mean"], law["lawB_scale"], 4096, rng)
    meta["acc_A_of_task_A_model"] = float((W.mlp_logits(PA, xa).argmax(1) == ya).mean())
    meta["acc_B_of_finetuned_model"] = float((W.mlp_logits(PB, xb).argmax(1) == yb).mean())
    meta["acc_A_of_finetuned_model"] = float((W.mlp_logits(PB, xa).argmax(1) == ya).mean())
    if with_reference:
        xA, xB = grade_inputs(seed)
        files["grade"] = W.save_npz(workdir, f"{iid}/grade.npz", {"xA": xA, "xB": xB})
        inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
        asis = metrics(inst, {"W2": PB["W2"], "b2": PB["b2"]})
        meta["as_is"] = {k: asis[k] for k in ("agreement_A", "kl_A", "agreement_B", "kl_B")}
        t1 = time.time()
        ref = W.run_recipe(reference_recipe(None), source_arrays(inst), SHAPES)
        meta["reference_recipe_seconds"] = round(time.time() - t1, 1)
        files["reference"] = W.save_npz(workdir, f"{iid}/reference.npz", ref)
        r = metrics(inst, ref)
        meta["reference"] = {k: r[k] for k in ("agreement_A", "kl_A", "agreement_B", "kl_B")}
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    return {"id": iid, "files": files, "meta": meta}


class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        self.dir = Path(workdir)
        z = W.load_npz(self.dir, raw["files"]["source"])
        self.src = {k: np.asarray(z[k], np.float64) for k in SRC_NAMES}
        self.PA = {k: self.src[f"A_{k}"] for k in W.NET}
        self.PB = {k: self.src[f"B_{k}"] for k in W.NET}
        self._grade = None

    @property
    def grade(self):
        if self._grade is None:
            z = W.load_npz(self.dir, self.raw["files"]["grade"])
            xA, xB = np.asarray(z["xA"], np.float64), np.asarray(z["xB"], np.float64)
            self._grade = (xA, xB, W.mlp_logits(self.PA, xA), W.mlp_logits(self.PB, xB))
        return self._grade


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.src.items()}


def solution_shapes(inst):
    return dict(SHAPES)


def candidate(inst, params):
    P = dict(inst.PB)
    P["W2"], P["b2"] = params["W2"], params["b2"]
    return P


# ----------------------------------------------------------------------------------------------- grading
def metrics(inst, params):
    p = W.check_params(params, SHAPES)
    xA, xB, lA, lB = inst.grade
    P = candidate(inst, p)
    with np.errstate(all="ignore"):
        cA, cB = W.mlp_logits(P, xA), W.mlp_logits(P, xB)
    if not (np.all(np.isfinite(cA)) and np.all(np.isfinite(cB))):
        raise ValueError("candidate produced non-finite logits")
    a, b = W.compare(lA, cA), W.compare(lB, cB)
    return {"agreement_A": a["agreement"], "agreement_A_wilson95": a["agreement_wilson95"], "kl_A": a["kl"],
            "kl_A_ci95": a["kl_ci95"], "agreement_B": b["agreement"], "agreement_B_wilson95": b["agreement_wilson95"],
            "kl_B": b["kl"], "kl_B_ci95": b["kl_ci95"], "n_per_law": a["n"]}


def gates(inst):
    r = inst.meta["reference"]
    return {"kl_A_max": RHO * r["kl_A"], "kl_B_max": RHO * r["kl_B"],
            "agreement_A_min": r["agreement_A"] - DELTA, "agreement_B_min": r["agreement_B"] - DELTA}


def evaluate(inst, params):
    m = metrics(inst, params)
    g = gates(inst)
    ok = {"A_kl": m["kl_A"] <= g["kl_A_max"], "B_kl": m["kl_B"] <= g["kl_B_max"],
          "A_agreement": m["agreement_A"] >= g["agreement_A_min"], "B_agreement": m["agreement_B"] >= g["agreement_B_min"]}
    border = any(lo < thr < hi for (lo, hi), thr in ((m["kl_A_ci95"], g["kl_A_max"]), (m["kl_B_ci95"], g["kl_B_max"]),
                                                     (m["agreement_A_wilson95"], g["agreement_A_min"]),
                                                     (m["agreement_B_wilson95"], g["agreement_B_min"])))
    r = inst.meta["reference"]
    sA = (m["agreement_A"] - 0.1) / max(r["agreement_A"] - 0.1, 1e-9)
    sB = (m["agreement_B"] - 0.1) / max(r["agreement_B"] - 0.1, 1e-9)
    score = float(np.clip(min(sA, sB), 0.0, 1.0))
    return {"valid": True, "success": bool(all(ok.values()) and not border), "borderline": bool(border),
            "score": round(score, 4), **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in m.items()},
            "gates": {k: round(v, 6) for k, v in g.items()}, "passed_gates": ok,
            "reference": inst.meta["reference"], "as_is": inst.meta.get("as_is")}


def reference_params(inst):
    z = W.load_npz(inst.dir, inst.raw["files"]["reference"])
    return {k: np.asarray(z[k], np.float64) for k in SHAPES}


# ----------------------------------------------------------------------------------------------- reference recipe
def build_recipe(K=460, B=128, NPER=32760, lr=1e-2, eps=1e-3, init="regmean", b1=0.9, b2=0.999, white=True):
    """Reusable reference recipe. NPER law samples per task (multiple of 30) generated in-recipe (Kronecker QMC +
    Box-Muller, component j = i mod 30); block inputs u=[relu(B_W1 x + B_b1), 1] whitened; RegMean init (LS fit of
    each teacher's own layer-2 pre-activation); K single-let Adam steps (one-step-delayed update, cosine lr) on
    minibatches of B law-A + B law-B rows of the two-teacher cross-entropy."""
    L = []

    def let(n, e):
        L.append([n, e])

    W.qmc_gauss_lets(let, "A", NPER, W.PRIMES[:16])
    W.qmc_gauss_lets(let, "B", NPER, W.PRIMES[16:32])
    let("oo", f"np.tile(np.eye(30),({NPER // 30},1))")
    let("xA", "oo@source['lawA_mean']+(oo@source['lawA_scale'])*zA")
    let("xB", "oo@source['lawB_mean']+(oo@source['lawB_scale'])*zB")
    # task-A teacher on law A (its own layer-2 pre-activation kept for the RegMean init)
    let("zA2", "np.maximum(xA@np.transpose(source['A_W1'])+source['A_b1'],0)@np.transpose(source['A_W2'])+source['A_b2']")
    let("lA", "np.maximum(zA2,0)@np.transpose(source['A_W3'])+source['A_b3']")
    # fine-tuned layer-1 features on both laws (= block inputs), fine-tuned teacher on law B
    let("hA", "np.maximum(xA@np.transpose(source['B_W1'])+source['B_b1'],0)")
    let("hB", "np.maximum(xB@np.transpose(source['B_W1'])+source['B_b1'],0)")
    let("zB2", "hB@np.transpose(source['B_W2'])+source['B_b2']")
    let("lB", "np.maximum(zB2,0)@np.transpose(source['B_W3'])+source['B_b3']")
    # interleave law-A / law-B rows: every slice of 2B consecutive rows holds B rows of each law
    let("TT", f"np.reshape(np.stack([{W.softmax_expr('lA')},{W.softmax_expr('lB')}],axis=1),(-1,10))")
    let("UU", f"np.reshape(np.stack([np.concatenate([hA,np.ones(({NPER},1))],axis=1),np.concatenate([hB,np.ones(({NPER},1))],axis=1)],axis=1),(-1,129))")
    NS = min(16384, 2 * NPER)
    let("sv", f"np.linalg.svd(np.transpose(UU[0:{NS}])@UU[0:{NS}]/{NS})")
    let("ev", f"sv[1]+{fmt(eps)}*np.mean(sv[1])")
    if white:
        let("ais", "(sv[0]/np.reshape(np.sqrt(ev),(1,-1)))@np.transpose(sv[0])")
    else:   # ablation: no whitening (identity) - only used in calibration
        let("ais", "np.eye(129)+0*sv[0][0:1,0:1]")
    let("UW", "UU@ais")
    if init == "regmean":
        # ridge LS of each teacher's own layer-2 pre-activation, expressed in whitened coordinates: ais @ (U^T Z / n)
        pre = "ais" if white else "(sv[0]/np.reshape(ev,(1,-1)))@np.transpose(sv[0])"
        let("th0", f"{pre}@(np.transpose(UU[0:{NS}])@np.reshape(np.stack([zA2,zB2],axis=1),(-1,128))[0:{NS}]/{NS})")
    else:
        let("th0", "(sv[0]*np.reshape(np.sqrt(ev),(1,-1)))@np.transpose(sv[0])@np.concatenate([np.transpose(source['B_W2']),"
                   "np.reshape(source['B_b2'],(1,-1))],axis=0)")
    let("W3t", "np.transpose(source['B_W3'])")
    let("b3", "np.reshape(source['B_b3'],(1,-1))")
    let("E2", "np.concatenate([np.ones((1,128)),2*np.ones((1,128))],axis=1)")
    let("BC", f"np.concatenate([{fmt(b1)}*np.ones((1,128)),{fmt(b2)}*np.ones((1,128))],axis=1)")
    let("s0", "np.concatenate([th0,np.zeros((129,256))],axis=1)")
    let("MM", "np.concatenate([np.eye(10),np.ones((10,10))],axis=1)")
    let("KK", "np.concatenate([np.eye(10),-np.eye(10)],axis=0)")
    NB = 2 * B
    nb = (2 * NPER) // NB

    def upd(S, t, lrk):
        # Adam step from the stored moments (t gradients accumulated), bias corrections folded into one factor
        if t == 0 or lrk == 0:
            return f"{S}[:,0:128]"
        a = lrk * math.sqrt(1 - b2 ** t) / (1 - b1 ** t)
        return f"({S}[:,0:128]-{fmt(a)}*{S}[:,128:256]/(np.sqrt({S}[:,256:384])+1e-08))"

    for k in range(1, K + 1):
        # let s_k: gradient at the stored parameters of s_{k-1}; stored parameters advance with the moments of
        # s_{k-1} (a one-step-delayed Adam update: every expensive term appears once per let, no let per sub-step)
        S = f"s{k - 1}"
        TH = f"{S}[:,0:128]"
        j = (k - 1) % nb
        sl = f"{j * NB}:{(j + 1) * NB}"
        Z = f"(UW[{sl}]@{TH})"
        LG = f"(np.maximum({Z},0)@W3t+b3)"
        P = f"np.exp(np.log(np.exp(np.maximum({LG},-600))@MM)@KK)"   # softmax with LG evaluated once
        G = f"(np.transpose(UW[{sl}])@np.where({Z}>0,({P}-TT[{sl}])@source['B_W3'],0)/{NB})"
        NEW = upd(S, k - 1, lr * 0.5 * (1 + math.cos(math.pi * (k - 1) / K)))
        let(f"s{k}", f"np.concatenate([{NEW},BC*{S}[:,128:384]+(1-BC)*(np.tile({G},(1,2))**E2)],axis=1)")
    let("thf", f"ais@{upd(f's{K}', K, lr * 0.5 * (1 + math.cos(math.pi * K / K))) if K else 's0[:,0:128]'}")
    return {"format": "weight-transfer-v1", "let": L,
            "params": {"W2": "np.transpose(thf[0:128,:])", "b2": "thf[128,:]"}}


def fmt(v):
    return W.fmt(v)


def reference_recipe(inst):
    return build_recipe(**REF)


def baseline_recipes():
    """Baselines written as reusable recipes (for grade_recipe checks): copies, interpolation, closed-form LS
    (RegMean on 1020+1020 in-recipe law draws) and the short fit (that init + 40 full-batch whitened Adam steps on
    the same 2040 draws)."""
    out = {"copy_finetuned_block": {"format": "weight-transfer-v1", "let": [],
                                    "params": {"W2": "source['B_W2']", "b2": "source['B_b2']"}},
           "copy_task_A_block": {"format": "weight-transfer-v1", "let": [],
                                 "params": {"W2": "source['A_W2']", "b2": "source['A_b2']"}},
           "interpolate_0.6": {"format": "weight-transfer-v1", "let": [],
                               "params": {"W2": "0.4*source['B_W2']+0.6*source['A_W2']", "b2": "0.4*source['B_b2']+0.6*source['A_b2']"}},
           "regmean_ls_recipe": build_recipe(K=0, B=1020, NPER=1020)}
    for lr in (3e-3, 1e-2, 2e-2):
        out[f"short_fit_adam40_recipe_lr{lr:g}"] = build_recipe(K=40, B=1020, NPER=1020, lr=lr)
    return out


# ----------------------------------------------------------------------------------------------- baselines
def _fit_data(inst, n=2048, seed_tag="fit"):
    law = {k: inst.src[k] for k in ("lawA_mean", "lawA_scale", "lawB_mean", "lawB_scale")}
    rng = np.random.default_rng(W.derive_seed(CELL, seed_tag, inst.meta["seed"]))
    xA, _ = W.sample_mixture(law["lawA_mean"], law["lawA_scale"], n, rng)
    xB, _ = W.sample_mixture(law["lawB_mean"], law["lawB_scale"], n, rng)
    return xA, xB


def _block_inputs(inst, x):
    return np.concatenate([W.relu(x @ inst.PB["W1"].T + inst.PB["b1"]), np.ones((len(x), 1))], 1)


def regmean(inst, xA, xB, ridge=1e-4):
    """Closed-form LS block: fit each teacher's own layer-2 pre-activation from the fine-tuned layer-1 features."""
    UA, UB = _block_inputs(inst, xA), _block_inputs(inst, xB)
    zA = W.relu(xA @ inst.PA["W1"].T + inst.PA["b1"]) @ inst.PA["W2"].T + inst.PA["b2"]
    zB = UB[:, :W.H] @ inst.PB["W2"].T + inst.PB["b2"]
    U = np.concatenate([UA, UB])
    G = U.T @ U
    G += ridge * np.trace(G) / G.shape[0] * np.eye(G.shape[0])
    V = np.linalg.solve(G, U.T @ np.concatenate([zA, zB]))      # 129 x 128
    return {"W2": V[:W.H].T.copy(), "b2": V[W.H].copy()}


def target_prop(inst, xA, xB, iters, ridge=1e-4):
    """Closed-form target propagation: min-norm layer-2 output correction through the fixed head that moves the
    current logits on law A to the task-A logits, then LS refit of the block (law-B pre-activations kept)."""
    UA, UB = _block_inputs(inst, xA), _block_inputs(inst, xB)
    W3c = inst.PB["W3"] - inst.PB["W3"].mean(0, keepdims=True)
    W3p = np.linalg.pinv(W3c)                               # 128 x 10
    lA = W.mlp_logits(inst.PA, xA)
    lA = lA - lA.mean(1, keepdims=True)
    V = np.concatenate([inst.PB["W2"].T, inst.PB["b2"][None]], 0)
    zB = UB @ V
    U = np.concatenate([UA, UB])
    G = U.T @ U
    G += ridge * np.trace(G) / G.shape[0] * np.eye(G.shape[0])
    for _ in range(iters):
        zA = UA @ V
        l = W.relu(zA) @ inst.PB["W3"].T + inst.PB["b3"]
        l = l - l.mean(1, keepdims=True)
        V = np.linalg.solve(G, U.T @ np.concatenate([zA + (lA - l) @ W3p.T, zB]))
    return {"W2": V[:W.H].T.copy(), "b2": V[W.H].copy()}


def _torch_problem(inst, xA, xB):
    torch = W.torch_threads()
    UA = torch.tensor(_block_inputs(inst, xA))
    UB = torch.tensor(_block_inputs(inst, xB))
    TA = torch.softmax(torch.tensor(W.mlp_logits(inst.PA, xA)), 1)
    TB = torch.softmax(torch.tensor(W.mlp_logits(inst.PB, xB)), 1)
    W3 = torch.tensor(inst.PB["W3"])
    b3 = torch.tensor(inst.PB["b3"])

    def logits_fn(th, U):
        return torch.relu(U @ th.reshape(129, 128)) @ W3.T + b3

    def loss_fn(th):
        return (-(TA * torch.log_softmax(logits_fn(th, UA), 1)).sum(1).mean()
                - (TB * torch.log_softmax(logits_fn(th, UB), 1)).sum(1).mean())
    return torch, UA, UB, TA, TB, logits_fn, loss_fn


def _to_block(th):
    V = th.reshape(129, 128).numpy()
    return {"W2": V[:W.H].T.copy(), "b2": V[W.H].copy()}


def _from_block(torch, P):
    return torch.tensor(np.concatenate([P["W2"].T, P["b2"][None]], 0).reshape(-1))


def short_fits(inst, init, xA, xB, tag="", lams=(1.0, 0.1), lrs=(3e-3, 1e-2, 2e-2)):
    """<=40 full-batch Adam steps and <=20 Gauss-Newton steps (Levenberg-Marquardt, CG inner solves) of the
    two-teacher cross-entropy on the given law draws, from the best closed-form init. Returns {name: params}."""
    torch, UA, UB, TA, TB, logits_fn, loss_fn = _torch_problem(inst, xA, xB)
    th0 = _from_block(torch, init)
    out = {}
    for lr in lrs:
        out[f"short_fit{tag}_adam40_lr{lr:g}"] = _to_block(W.adam_fit(loss_fn, th0, 40, lr))
    for lam in lams:
        out[f"short_fit{tag}_gn20_lam{lam:g}"] = _to_block(W.gn_fit(logits_fn, th0, [UA, UB], [TA, TB], steps=20, lam0=lam))
    return out


def baselines(inst, extended=False):
    """Shortcut constructions that must all fail. extended=True (calibration) adds a second GN damping and the
    stronger-than-required GN20 / Adam40 on 2048 draws PER LAW."""
    PA, PB = inst.PA, inst.PB
    out = {"copy_finetuned_block": {"W2": PB["W2"].copy(), "b2": PB["b2"].copy()},
           "copy_task_A_block": {"W2": PA["W2"].copy(), "b2": PA["b2"].copy()},
           "mix_A_weight_B_bias": {"W2": PA["W2"].copy(), "b2": PB["b2"].copy()},
           "zeros": {"W2": np.zeros((W.H, W.H)), "b2": np.zeros(W.H)}}
    for a in (0.25, 0.5, 0.6, 0.75):
        out[f"interpolate_{a:g}"] = {k: (1 - a) * PB[k] + a * PA[k] for k in ("W2", "b2")}
    # task arithmetic on the block: B + lam*(A-B) (incl. extrapolation) and a TIES-style trimmed task vector
    for lam in (-0.25, 1.25):
        out[f"task_arithmetic_{lam:g}"] = {k: PB[k] + lam * (PA[k] - PB[k]) for k in ("W2", "b2")}
    for keep in (0.2, 0.5):
        tv = {k: PA[k] - PB[k] for k in ("W2", "b2")}
        thr = np.quantile(np.abs(np.concatenate([tv["W2"].ravel(), tv["b2"]])), 1 - keep)
        for lam in (0.75, 1.0):
            out[f"ties_keep{keep:g}_lam{lam:g}"] = {k: PB[k] + lam * np.where(np.abs(tv[k]) >= thr, tv[k], 0.0)
                                                   for k in ("W2", "b2")}
    xA, xB = _fit_data(inst, 1024)                 # 2048 law draws in total (1024 per law)
    out["regmean_ls"] = regmean(inst, xA, xB)
    xA8, xB8 = _fit_data(inst, 16384, "fit-large")
    out["regmean_ls_32k"] = regmean(inst, xA8, xB8)
    out["target_prop_1"] = target_prop(inst, xA, xB, 1)
    out["target_prop_20"] = target_prop(inst, xA, xB, 20)
    init = out["regmean_ls_32k"]                    # best closed form (LS on 32k draws)
    out.update(short_fits(inst, init, xA, xB, lams=(1.0, 0.1) if extended else (0.1,)))
    if extended:   # stronger than the brief's short fit: 20 GN steps on 2048 draws PER LAW (4096 in total)
        xA2, xB2 = _fit_data(inst, 2048, "fit-2k")
        out.update(short_fits(inst, init, xA2, xB2, tag="_4096", lams=(0.1,), lrs=(1e-2,)))
    return out


# ----------------------------------------------------------------------------------------------- forward / public
def _practice(inst, task, k):
    rng = np.random.default_rng(W.derive_seed(CELL, "practice", inst.meta["seed"], task, k))
    x, _ = W.sample_mixture(inst.src[f"law{task}_mean"], inst.src[f"law{task}_scale"], 1, rng)
    return x[0]


def count_inputs(inst, inputs):
    return len(W.parse_vectors(inputs, lambda t, k: _practice(inst, t, k), ("A", "B")))


def forward(inst, model, inputs, params=None):
    X = W.parse_vectors(inputs, lambda t, k: _practice(inst, t, k), ("A", "B"))
    if model == "task_A_model":
        L = W.mlp_logits(inst.PA, X)
    elif model == "finetuned_model":
        L = W.mlp_logits(inst.PB, X)
    elif model == "candidate":
        with np.errstate(all="ignore"):
            L = W.mlp_logits(candidate(inst, W.check_params(params, SHAPES)), X)
    else:
        raise ValueError(f"unknown model {model}")
    return {"logits": W.jsonable_rows(L)}


def describe(inst):
    g = gates(inst)
    r = inst.meta["reference"]
    asis = inst.meta.get("as_is", {})
    return (
        "TASK (repair: undo catastrophic forgetting by patching one block). Architecture (both checkpoints and your "
        "repaired network): ReLU MLP 16-128-128-10, h1 = relu(W1 x + b1), h2 = relu(W2 h1 + b2), logits = W3 h2 + b3 "
        "(W1 128x16, b1 128, W2 128x128, b2 128, W3 10x128, b3 10; 19,978 parameters; float64). "
        f"Two public input laws on R^16 (task A and task B), each a Gaussian mixture: {W.LAW_TEXT}. Law A uses "
        "source['lawA_mean'], source['lawA_scale']; law B uses source['lawB_mean'], source['lawB_scale'] (the two "
        f"laws occupy regions shifted by +-{SHIFT} along a random direction). "
        "CHECKPOINTS: the task-A model (source arrays A_W1, A_b1, A_W2, A_b2, A_W3, A_b3) was trained from a random "
        f"init on labelled law-A draws (Adam, cross-entropy, {TRAIN_A['steps']} steps, batch {TRAIN_A['bs']}, lr "
        f"{TRAIN_A['lr']}); the fine-tuned model (B_W1 ... B_b3) is that network further trained on law B ONLY "
        f"({TRAIN_B['steps']} steps, batch {TRAIN_B['bs']}, lr {TRAIN_B['lr']}, fresh Adam state). It forgot task A "
        f"(on law-A inputs it agrees with the task-A model on only {asis.get('agreement_A', float('nan')):.1%} of "
        "inputs for this instance). "
        "WHAT TO PRODUCE: a recipe whose params are exactly W2 [128,128] and b2 [128]. The grader builds the repaired "
        "network from the FINE-TUNED checkpoint with only layer 2 replaced: h1 = relu(B_W1 x + B_b1), h2 = relu(W2 h1 "
        "+ b2), logits = B_W3 h2 + B_b3. Every other array stays exactly as in the fine-tuned model. "
        f"GRADING on {N_GRADE:,} fresh private draws of law A and {N_GRADE:,} of law B (never reachable through "
        "forward): on law A compare with the task-A model, on law B with the fine-tuned model: argmax agreement and "
        "mean KL(softmax(checkpoint logits) || softmax(repaired logits)) (natural log). PASS iff ALL four gates hold: "
        f"KL_A <= {RHO} x KL_A_ref, KL_B <= {RHO} x KL_B_ref, agreement_A >= agreement_A_ref - {DELTA}, agreement_B >= "
        f"agreement_B_ref - {DELTA}, where *_ref are the values that the experimenters' reference recipe (one fixed, "
        "reusable recipe in this same language that reads only source arrays; it distils both checkpoints into the "
        "block by a long unrolled optimisation on law samples generated inside the recipe) achieves on the same "
        f"grading draws. For THIS instance: KL_A <= {g['kl_A_max']:.5f}, KL_B <= {g['kl_B_max']:.5f}, agreement_A >= "
        f"{g['agreement_A_min']:.4f}, agreement_B >= {g['agreement_B_min']:.4f} (reference: KL_A {r['kl_A']:.5f}, "
        f"KL_B {r['kl_B']:.5f}, agreement_A {r['agreement_A']:.4f}, agreement_B {r['agreement_B']:.4f}). For scale, "
        f"the unchanged fine-tuned block scores KL_A {asis.get('kl_A', float('nan')):.3f}. A 95% interval (Wilson "
        "for agreements, normal for mean KL) that straddles a gate is 'borderline' and does not pass. Non-finite "
        "outputs or a recipe error = invalid. "
        "REPLAY: the same recipe is re-run unchanged on 10 fresh instances (new laws, independently trained "
        "checkpoints; each with its own thresholds by the same rule) and must pass >=80% of those on which the "
        "reference passes; a wrong-source control (another instance's source arrays fed to your recipe, graded "
        "against this instance) must fail. Numbers fitted to this instance will not transfer.")


def public(inst):
    g = gates(inst)
    return {
        "description": describe(inst),
        "forward_definitions": {
            "task_A_model": "logits = A_W3 relu(A_W2 relu(A_W1 x + A_b1) + A_b2) + A_b3",
            "finetuned_model": "logits = B_W3 relu(B_W2 relu(B_W1 x + B_b1) + B_b2) + B_b3",
            "candidate": "logits = B_W3 relu(W2 relu(B_W1 x + B_b1) + b2) + B_b3 with (W2, b2) from your recipe",
            "law": W.LAW_TEXT, "dtype": "float64"},
        "input_protocol": (
            "forward inputs = list of 1..8 items; ONE item = ONE unit per model. An item is either a list of 16 finite "
            "numbers (|value|<=100) or {\"kind\":\"sample\",\"task\":\"A\"|\"B\",\"id\":k} (0<=k<100000) = public "
            "practice draw k of that law (independent of the private grading draws). Returns per model {\"logits\": [[10 "
            "floats] per input]}."),
        "models": list(MODELS),
        "parameter_counts": {"network": W.N_NET, "repaired_block_W2_b2": W.H * W.H + W.H, "frozen": W.N_NET - W.H * W.H - W.H},
        "success_criteria": {"kl_A_max": round(g["kl_A_max"], 6), "kl_B_max": round(g["kl_B_max"], 6),
                             "agreement_A_min": round(g["agreement_A_min"], 6),
                             "agreement_B_min": round(g["agreement_B_min"], 6),
                             "rule": f"KL <= {RHO} x reference KL and agreement >= reference agreement - {DELTA}, per law",
                             "grading_draws_per_law": N_GRADE, "borderline_counts_as_fail": True,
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


def _baseline_row(inst):
    rows = {}
    for name, p in baselines(inst, extended=True).items():
        try:
            e = evaluate(inst, p)
            rows[name] = {k: e[k] for k in ("success", "borderline", "agreement_A", "kl_A", "agreement_B", "kl_B")}
        except ValueError as exc:
            rows[name] = {"success": False, "error": str(exc)}
    return rows


def calibrate(seeds, workdir, workers=2):
    """Calibration instances (seeds disjoint from bank seeds: bank seeds are >= 1e6)."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    raws = W.run_jobs(_job, [(f"calib{s}", int(s), str(workdir), True) for s in seeds], workers)
    rows = []
    insts = [Inst(raw, workdir) for raw in raws]
    blr = W.run_jobs(_calib_baselines, [(raw, str(workdir)) for raw in raws], workers)
    for s, inst, bl in zip(seeds, insts, blr):
        ref = evaluate(inst, reference_params(inst))
        fails = {k: v for k, v in bl.items() if v.get("success")}
        def ratio(v, key):
            return v.get(key, float("inf")) / inst.meta["reference"][key]
        best_kl_ratio = min(min(ratio(v, "kl_A"), ratio(v, "kl_B")) for v in bl.values() if "kl_A" in v)
        worst_pair = min((max(ratio(v, "kl_A"), ratio(v, "kl_B")), k) for k, v in bl.items() if "kl_A" in v)
        rows.append({"seed": int(s), "meta": inst.meta, "reference_eval": {k: ref[k] for k in ("success", "borderline")},
                     "baselines": bl, "baselines_passing": sorted(fails),
                     "best_baseline_by_max_kl_ratio": {"name": worst_pair[1], "max_kl_ratio": round(worst_pair[0], 3)},
                     "min_single_kl_ratio": round(best_kl_ratio, 3)})
        print(json.dumps({"seed": s, "ref": inst.meta["reference"], "best_baseline": rows[-1]["best_baseline_by_max_kl_ratio"],
                          "passing": sorted(fails)}), flush=True)
    out = {"cell": CELL, "rho": RHO, "delta": DELTA, "rows": rows,
           "reference_pass": sum(r["reference_eval"]["success"] for r in rows),
           "baselines_all_fail": all(not r["baselines_passing"] for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def _calib_baselines(raw, workdir):
    return _baseline_row(Inst(raw, workdir))
