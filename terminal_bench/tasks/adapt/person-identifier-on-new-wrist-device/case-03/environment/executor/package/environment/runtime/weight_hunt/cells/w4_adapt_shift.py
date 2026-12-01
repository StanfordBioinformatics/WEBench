"""Cell w4_adapt_shift (web4, ADAPT): adapt a classifier with a FROZEN front-end layer to an unknown affine sensor
transform of its inputs, from 32 labelled + 256 unlabelled deployment inputs and the public input law.

Law D (public generator, instance means in the source arrays): 24 isotropic Gaussian clusters in R^12 (std 0.7),
cluster k has class k mod 4. Source: tanh MLP 12-32-128-4 trained on D. Deployment: x' = g * (R x) + beta with R a
rotation by private angles in the 6 coordinate planes (0,1),(2,3),...,(10,11), private gains g = exp(s) and offsets beta.
The front-end (W1, b1) is fixed; the solver must emit new W2, b2, W3, b3 such that the network on x' classifies nearly
as well as the oracle (the source applied to the untransformed x).
Reference (reusable recipe): multi-start annealed maximum-likelihood estimate of the transform from the deployment
inputs (labelled rows use their class, unlabelled rows the full mixture) under the public law (unrolled Adam), in-recipe quasi-random law samples, least-squares layer-2 init and
unrolled minibatch Adam KL distillation of source(x) into [frozen W1 on x', new W2, W3].
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_adapt_common as U

CELL = "w4_adapt_shift"
OPERATION = "adapt"
DOMAIN = "synthetic"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
SUMMARY = ("Adapt a 12-32-128-4 tanh classifier whose first layer is frozen to an unknown rotation/gain/offset transform "
           "of its inputs, from 32 labelled + 256 unlabelled deployment inputs and the public Gaussian-mixture input law.")
INTRO = ("You are given a trained classifier for a public synthetic input law whose first layer is frozen, plus 32 "
         "labelled and 256 unlabelled deployment inputs that were passed through an unknown rotation/gain/offset transform. "
         "Write a reusable recipe that emits new weights for the trainable upper layers so that the network classifies "
         "transformed inputs nearly as well as the source does on untransformed inputs; it is graded on private "
         "deployment draws, on 10 fresh instances and on a wrong-source control.")

D, K, C, SIGMA = 12, 24, 4, 0.7
NPL = D // 2
H1, H2 = 32, 128
N_EX = 32
N_UL = 256             # unlabelled deployment inputs
N_GRADE = 50000
GATE_FACTOR, GATE_FLOOR, GATE_CAP = 2.0, 0.15, 0.5   # gate = clip(2 x reference excess error, 0.15, 0.5) per instance
GATE = GATE_FLOOR      # (kept for reporting; the per-instance gate is gate_for(inst))
N_BOOT = 2000
S_RANGE, B_RANGE = 0.5, 1.0
TRAIN = dict(n=40000, steps=4000, bs=256, lr=3e-3)
SRC_NAMES = ["W1", "b1", "W2", "b2", "W3", "b3"]
SOL_SHAPES = {"W2": (H2, H1), "b2": (H2,), "W3": (C, H2), "b3": (C,)}
SRC_SHAPES = {"W1": (H1, D), "b1": (H1,), "W2": (H2, H1), "b2": (H2,), "W3": (C, H2), "b3": (C,),
              "law_means": (K, D), "law_class": (K,), "deploy_x": (N_EX, D), "deploy_y": (N_EX,),
              "deploy_xu": (N_UL, D)}
N_SRC_PARAMS = H1 * D + H1 + H2 * H1 + H2 + C * H2 + C          # 5,156
N_TRAINABLE = H2 * H1 + H2 + C * H2 + C                          # 4,740


# ----------------------------------------------------------------------------------------------- law / transform
def law_means(seed):
    """Public generator: standard normal (K, D), centred, rescaled so that M^T M / K = I (exact whitening)."""
    r = np.random.default_rng(seed)
    M = r.standard_normal((K, D))
    M -= M.mean(0)
    u, _, vt = np.linalg.svd(M, full_matrices=False)
    return u @ vt * math.sqrt(K)


LAW_CLASS = np.arange(K) % C


def sample_law(rng, M, n):
    k = rng.integers(0, K, n)
    return M[k] + SIGMA * rng.standard_normal((n, D)), LAW_CLASS[k]


def rotate(theta, x, inverse=False):
    """Block rotation in planes (2k, 2k+1): [Rx]_{2k} = c x_{2k} - s x_{2k+1}, [Rx]_{2k+1} = s x_{2k} + c x_{2k+1}."""
    z = x.reshape(x.shape[:-1] + (NPL, 2))
    c, s = np.cos(theta), np.sin(theta)
    if inverse:
        s = -s
    out = np.stack([c * z[..., 0] - s * z[..., 1], s * z[..., 0] + c * z[..., 1]], -1)
    return out.reshape(out.shape[:-2] + (D,))


def transform(x, theta, s, beta):
    return np.exp(s) * rotate(theta, x) + beta


def inverse_transform(xp, theta, s, beta):
    return rotate(theta, (xp - beta) * np.exp(-s), inverse=True)


# ----------------------------------------------------------------------------------------------- networks
def net_logits(P, x):
    h1 = np.tanh(x @ P["W1"].T + P["b1"])
    h2 = np.tanh(h1 @ P["W2"].T + P["b2"])
    return h2 @ P["W3"].T + P["b3"]


def train_source(M, seed, log=None):
    import torch
    torch.set_num_threads(2)
    rng = np.random.default_rng(U.derive_seed("src-data", seed))
    X, Y = sample_law(rng, M, TRAIN["n"])
    torch.manual_seed(U.derive_seed("src-init", seed))
    net = torch.nn.Sequential(torch.nn.Linear(D, H1), torch.nn.Tanh(), torch.nn.Linear(H1, H2), torch.nn.Tanh(),
                              torch.nn.Linear(H2, C)).double()
    opt = torch.optim.Adam(net.parameters(), TRAIN["lr"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, TRAIN["steps"])
    Xt, Yt = torch.tensor(X), torch.tensor(Y)
    g = torch.Generator().manual_seed(U.derive_seed("src-batches", seed))
    for _ in range(TRAIN["steps"]):
        idx = torch.randint(0, len(X), (TRAIN["bs"],), generator=g)
        loss = torch.nn.functional.cross_entropy(net(Xt[idx]), Yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    ps = [p.detach().numpy().astype(np.float64) for p in net.parameters()]
    return dict(zip(SRC_NAMES, ps))


# ----------------------------------------------------------------------------------------------- instances
def _role_seed(role, i, seed):
    return U.derive_seed(CELL, "bank", seed, role, i)


def make_instance(iid, seed, workdir, full=True, log=print, transform_override=None):
    """One instance: law means, trained source, private shift, 32 public examples; if full also the private grading
    set, the reference-recipe output and stored baselines."""
    t0 = time.time()
    c0 = time.process_time()
    s = U.derive_seed(CELL, "instance", seed)
    rng = np.random.default_rng(s)
    M = law_means(U.derive_seed(CELL, "law", s))
    theta = rng.uniform(-math.pi, math.pi, NPL)
    sg = rng.uniform(-S_RANGE, S_RANGE, D)
    beta = rng.uniform(-B_RANGE, B_RANGE, D)
    if transform_override is not None:
        theta, sg, beta = (np.asarray(a, np.float64) for a in transform_override)
    src = train_source(M, s)
    rex = np.random.default_rng(U.derive_seed(CELL, "examples", s))
    xe, ye = sample_law(rex, M, N_EX)
    xu, _ = sample_law(rex, M, N_UL)
    pub = {**src, "law_means": M, "law_class": LAW_CLASS.astype(np.float64),
           "deploy_x": transform(xe, theta, sg, beta), "deploy_y": ye.astype(np.float64),
           "deploy_xu": transform(xu, theta, sg, beta)}
    files = {"source": U.save_npz(workdir, f"{iid}/source.npz", pub)}
    meta = {"seed": s, "theta": theta.tolist(), "s": sg.tolist(), "beta": beta.tolist(),
            "source_train_cpu_s": round(time.process_time() - c0, 1)}
    if full:
        rg = np.random.default_rng(U.derive_seed(CELL, "grade", s))
        xg, yg = sample_law(rg, M, N_GRADE)
        lo = net_logits(src, xg)
        files["grade"] = U.save_npz(workdir, f"{iid}/grade.npz",
                                    {"xp": transform(xg, theta, sg, beta), "y": yg.astype(np.int64),
                                     "oracle_correct": (lo.argmax(1) == yg).astype(np.int8)})
        meta["oracle_acc"] = float((lo.argmax(1) == yg).mean())
        inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
        c1 = time.process_time()
        ref = U.run_recipe(reference_recipe(inst), source_arrays(inst), SOL_SHAPES)
        meta["reference_recipe_cpu_s"] = round(time.process_time() - c1, 1)
        files["reference"] = U.save_npz(workdir, f"{iid}/reference.npz", ref)
        inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
        none = evaluate_raw(inst, {k: src[k] for k in SOL_SHAPES})
        meta["no_adaptation_gap"], meta["no_adaptation_excess"] = none["gap"], none["excess"]
        r = evaluate_raw(inst, ref)
        meta["reference_gap"], meta["reference_gap_ci95"] = r["gap"], r["gap_ci95"]
        meta["reference_excess"], meta["reference_excess_ci95"] = r["excess"], r["excess_ci95"]
        log(f"[{iid}] oracle {meta['oracle_acc']:.4f} no-adapt gap {none['gap']:.4f} reference gap {r['gap']:.4f} "
            f"excess {r['excess']:.3f} {r['excess_ci95']} (recipe {meta['reference_recipe_cpu_s']} s)")
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    return {"id": iid, "files": files, "meta": meta}


class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        self.dir = Path(workdir)
        z = U.load_npz(self.dir, raw["files"]["source"])
        self.pub = {k: np.asarray(z[k], np.float64) for k in SRC_SHAPES}
        self.src = {k: self.pub[k] for k in SRC_NAMES}
        self._grade = None

    @property
    def grade(self):
        if self._grade is None:
            self._grade = U.load_npz(self.dir, self.raw["files"]["grade"])
        return self._grade

    def reference(self):
        z = U.load_npz(self.dir, self.raw["files"]["reference"])
        return {k: np.asarray(z[k], np.float64) for k in SOL_SHAPES}


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.pub.items()}


def solution_shapes(inst):
    return dict(SOL_SHAPES)


# ----------------------------------------------------------------------------------------------- grading
def check_params(params):
    if not isinstance(params, dict) or set(params) != set(SOL_SHAPES):
        raise ValueError(f"params must have exactly the keys {sorted(SOL_SHAPES)}")
    out = {}
    for k, shp in SOL_SHAPES.items():
        a = np.asarray(params[k], dtype=np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k}: shape {a.shape} != {shp}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k}: non-finite values")
        out[k] = a
    return out


def deployed_logits(inst, params, xp):
    P = {"W1": inst.src["W1"], "b1": inst.src["b1"], **params}
    with np.errstate(over="ignore", invalid="ignore"):
        return net_logits(P, xp)


def evaluate_raw(inst, params):
    p = check_params(params)
    g = inst.grade
    lo = deployed_logits(inst, p, g["xp"])
    if not np.all(np.isfinite(lo)):
        raise ValueError("candidate produced non-finite logits")
    cand = (lo.argmax(1) == g["y"]).astype(np.float64)
    orc = g["oracle_correct"].astype(np.float64)
    dlt = orc - cand
    gap = float(dlt.mean())
    oerr = float(1.0 - orc.mean())
    ci_gap = U.boot_ci(lambda idx: dlt[idx].mean(1), len(dlt), N_BOOT)
    ci_ex = U.boot_ci(lambda idx: dlt[idx].mean(1) / (1.0 - orc[idx].mean(1)), len(dlt), N_BOOT)
    return {"gap": gap, "gap_ci95": ci_gap, "excess": gap / oerr, "excess_ci95": ci_ex,
            "accuracy": float(cand.mean()), "oracle_accuracy": float(orc.mean())}


def gate_for(inst):
    """Per-instance gate on the excess error: twice the excess error of the reference recipe on the same draws,
    clipped to [0.15, 0.5] (instance difficulty varies 4x across instances; a fixed gate cannot separate)."""
    return float(np.clip(GATE_FACTOR * inst.meta.get("reference_excess", 0.0), GATE_FLOOR, GATE_CAP))


def evaluate(inst, params):
    r = evaluate_raw(inst, params)
    ex, ci = r["excess"], r["excess_ci95"]
    gate = gate_for(inst)
    success = ex <= gate
    borderline = ci[0] <= gate <= ci[1]
    e_none = inst.meta.get("no_adaptation_excess", 1.0)
    e_ref = inst.meta.get("reference_excess", 0.0)
    score = float(np.clip((e_none - ex) / max(e_none - e_ref, 1e-9), 0.0, 1.0))
    return {"valid": True, "success": bool(success), "borderline": bool(borderline), "score": score,
            "excess_error": ex, "excess_error_ci95": ci, "accuracy_gap": r["gap"], "accuracy_gap_ci95": r["gap_ci95"],
            "accuracy": r["accuracy"], "oracle_accuracy": r["oracle_accuracy"], "gate_max_excess_error": gate,
            "reference_excess_error": e_ref, "n_grade": N_GRADE}


def reference_params(inst):
    return inst.reference()


# ----------------------------------------------------------------------------------------------- forward
MAX_ABS_INPUT = 100.0


def _parse(inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 input vectors")
    rows = []
    for it in inputs:
        if not isinstance(it, (list, tuple)) or len(it) != D or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
            raise ValueError(f"each input must be a list of exactly {D} numbers")
        v = np.asarray(it, dtype=np.float64)
        if not np.all(np.isfinite(v)) or np.max(np.abs(v)) > MAX_ABS_INPUT:
            raise ValueError(f"input values must be finite with |value| <= {MAX_ABS_INPUT:g}")
        rows.append(v)
    return np.stack(rows)


def count_inputs(inst, inputs):
    return int(len(_parse(inputs)))


def forward(inst, model, inputs, params=None):
    X = _parse(inputs)
    if model == "source":
        lo = net_logits(inst.src, X)
    elif model == "candidate":
        lo = deployed_logits(inst, check_params(params), X)
    else:
        raise ValueError("unknown model")
    return {"logits": [[float(f"{v:.8g}") if math.isfinite(v) else None for v in row] for row in lo]}


# ----------------------------------------------------------------------------------------------- reference recipe
# Stage 1: maximum-likelihood estimate of (theta, s, beta) from the 32 labelled examples under the public law
#   log p(x', y) = log sum_{k: class k = y} N(z; m_k, tau^2 I) - sum_j s_j,   z = R(theta)^T ((x' - beta) * exp(-s)),
#   S multi-starts (fixed angle designs, moment init for s and beta), annealed tau^2 -> sigma^2, unrolled Adam ascent.
MLE = dict(S=64, steps=50, lr0=0.08, lr1=0.002, anneal_amp=1.0, anneal_frac=0.6, seed=20261109)


def _mle_inits():
    return np.random.default_rng(MLE["seed"]).uniform(-math.pi, math.pi, (MLE["S"], NPL))


def _mle_schedule(k, steps):
    """(tau^2, lr) used at Adam step k = 1..steps."""
    ka = MLE["anneal_frac"] * steps
    tau2 = SIGMA ** 2 + (MLE["anneal_amp"] * (1 - k / ka) ** 2 if k < ka else 0.0)
    lr = MLE["lr1"] + (MLE["lr0"] - MLE["lr1"]) * 0.5 * (1 + math.cos(math.pi * k / steps))
    return tau2, lr


def numpy_mle(xp, y, M, cls, steps=None, xu=None):
    """NumPy mirror of the in-recipe estimator (identical arithmetic; used by baselines and tests).
    Distances use rotated means (|R^T u - m|^2 = |u - R m|^2); softmax over same-class clusters with a -600 penalty
    on other classes and logits clipped at -700 (no max subtraction needed: logits <= 0); Adam with a one-step lag
    (theta_k uses the moments up to g_{k-1})."""
    S = MLE["S"]
    steps = steps or MLE["steps"]
    pen = 600.0 * ((y[:, None] == cls[None, :]).astype(np.float64) - 1.0)
    if xu is not None:                     # unlabelled rows: every cluster allowed
        xp = np.concatenate([xp, xu], 0)
        pen = np.concatenate([pen, np.zeros((len(xu), len(cls)))], 0)
    n = len(xp)
    vl = (M ** 2).mean(0) - M.mean(0) ** 2 + SIGMA ** 2
    P = NPL + 2 * D
    st = np.concatenate([_mle_inits(), np.tile(np.log(xp.std(0) / np.sqrt(vl)), (S, 1)), np.tile(xp.mean(0), (S, 1))], 1)
    m = np.zeros((S, P))
    v = np.zeros((S, P))

    def parts(st, tau2):
        th, sg, bt = st[:, :NPL], st[:, NPL:NPL + D], st[:, NPL + D:]
        u = (xp[None] - bt[:, None, :]) * np.exp(-sg)[:, None, :]
        RM = rotate(th[:, None, :], M[None])
        Dm = -0.5 * ((u[:, :, None, :] - RM[:, None, :, :]) ** 2).sum(-1) / tau2 + pen[None]
        e = np.exp(np.maximum(Dm, -700.0))
        return th, sg, u, RM, e

    for k in range(1, steps + 1):
        tau2, lr = _mle_schedule(k, steps)
        th, sg, u, RM, e = parts(st, tau2)
        r = e / e.sum(-1, keepdims=True)
        gu = (np.einsum("snk,skd->snd", r, RM) - u) / tau2
        Q = (np.einsum("snk,snd->skd", r, u) - r.sum(1)[..., None] * RM) / tau2
        Q4, R4 = Q.reshape(S, K, NPL, 2), RM.reshape(S, K, NPL, 2)
        gth = (Q4[..., 1] * R4[..., 0] - Q4[..., 0] * R4[..., 1]).sum(1) / n
        gs = -(gu * u).mean(1) - 1.0
        gb = -gu.mean(1) * np.exp(-sg)
        g = np.concatenate([gth, gs, gb], 1)
        if k > 1:
            st = st + lr * (m / (1 - 0.9 ** (k - 1))) / (np.sqrt(v / (1 - 0.999 ** (k - 1))) + 1e-8)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
    st = st + MLE["lr1"] * (m / (1 - 0.9 ** steps)) / (np.sqrt(v / (1 - 0.999 ** steps)) + 1e-8)
    _, sg, _, _, e = parts(st, SIGMA ** 2)
    obj = np.log(e.sum(-1)).mean(1) - sg.sum(1)
    objt = obj - 1e-7 * np.arange(S)          # unique argmax (equal optima may differ by 2*pi in an angle)
    w = (objt >= objt.max()).astype(np.float64)
    best = (w / w.sum()) @ st
    return best[:NPL], best[NPL:NPL + D], best[NPL + D:], obj


def _rot_expr(c, s, a, b):
    """Expressions for rotated pair (c*a - s*b, s*a + c*b)."""
    return f"({c}*{a}-{s}*{b})", f"({s}*{a}+{c}*{b})"


def emit_mle(rb):
    """Emit the stage-1 lets (2 per Adam step); returns the let name of the (30,) vector [theta(6), s(12), beta(12)]."""
    S, steps, n = MLE["S"], MLE["steps"], N_EX + N_UL
    P = NPL + 2 * D
    f = U.fnum
    rb.let("xall", "np.concatenate([source['deploy_x'],source['deploy_xu']],axis=0)")
    rb.let("xp3", f"np.reshape(xall,(1,{n},{D}))")
    rb.let("mm", "source['law_means']")
    rb.let("mm4", f"np.reshape(mm,(1,{K},{NPL},2))")
    rb.let("pen", f"np.reshape(np.concatenate([600.0*(1.0*(np.reshape(source['deploy_y'],({N_EX},1))==np.reshape(source['law_class'],(1,{K})))-1.0),"
                  f"np.zeros(({N_UL},{K}))],axis=0),(1,{n},{K}))")
    rb.let("vlaw", f"np.mean(mm*mm,axis=0)-np.mean(mm,axis=0)**2+{f(SIGMA ** 2)}")
    rb.let("st0", f"np.concatenate([{U.arr_lit(_mle_inits())},np.tile(np.reshape(np.log(np.std(xall,axis=0)/np.sqrt(vlaw)),(1,{D})),({S},1)),"
                  f"np.tile(np.reshape(np.mean(xall,axis=0),(1,{D})),({S},1)),np.zeros(({S},{2 * P}))],axis=1)")

    def rm(st):
        c = f"np.cos(np.reshape({st}[:,0:{NPL}],({S},1,{NPL})))"
        sn = f"np.sin(np.reshape({st}[:,0:{NPL}],({S},1,{NPL})))"
        ra = f"({c}*mm4[:,:,:,0]-{sn}*mm4[:,:,:,1])"
        rbb = f"({sn}*mm4[:,:,:,0]+{c}*mm4[:,:,:,1])"
        return f"np.reshape(np.stack([{ra},{rbb}],axis=3),({S},{K},{D}))"

    def u_of(st):
        return (f"((xp3-np.reshape({st}[:,{NPL + D}:{P}],({S},1,{D})))"
                f"*np.exp(-np.reshape({st}[:,{NPL}:{NPL + D}],({S},1,{D}))))")

    def e_of(u, RM, tau2):
        dm = (f"(np.sum((np.reshape({u},({S},{n},1,{D}))-np.reshape({RM},({S},1,{K},{D})))**2,axis=3)*{f(-0.5 / tau2)}+pen)")
        return f"np.exp(np.maximum({dm},-700.0))"

    st = "st0"
    nD, nK, KD = n * D, n * K, K * D
    for k in range(1, steps + 1):
        tau2, lr = _mle_schedule(k, steps)
        u, RMx = u_of(st), rm(st)
        rb.let(f"zu{k}", f"np.concatenate([np.reshape({u},({S},{nD})),np.reshape({e_of(u, RMx, tau2)},({S},{nK})),"
                         f"np.reshape({RMx},({S},{KD}))],axis=1)")
        Z = f"zu{k}"
        uu = f"np.reshape({Z}[:,0:{nD}],({S},{n},{D}))"
        ee = f"np.reshape({Z}[:,{nD}:{nD + nK}],({S},{n},{K}))"
        RM = f"np.reshape({Z}[:,{nD + nK}:{nD + nK + KD}],({S},{K},{D}))"
        r = f"({ee}/np.sum({ee},axis=2,keepdims=True))"
        it = f(1.0 / tau2)
        # gu[s,i,:] = (sum_k r[s,i,k] RM[s,k,:] - u[s,i,:]) / tau2
        gu = f"((np.sum(np.reshape({r},({S},{n},{K},1))*np.reshape({RM},({S},1,{K},{D})),axis=2)-{uu})*{it})"
        # Q[s,k,:] = (sum_i r[s,i,k] u[s,i,:] - (sum_i r[s,i,k]) RM[s,k,:]) / tau2
        q = (f"((np.sum(np.reshape({r},({S},{n},{K},1))*np.reshape({uu},({S},{n},1,{D})),axis=1)"
             f"-np.reshape(np.sum({r},axis=1),({S},{K},1))*{RM})*{it})")
        q4 = f"np.reshape({q},({S},{K},{NPL},2))"
        r4 = f"np.reshape({RM},({S},{K},{NPL},2))"
        gth = f"(np.sum({q4}[:,:,:,1]*{r4}[:,:,:,0]-{q4}[:,:,:,0]*{r4}[:,:,:,1],axis=1)*{f(1.0 / n)})"
        gs = f"(-np.mean({gu}*{uu},axis=1)-1.0)"
        gb = f"(-np.mean({gu},axis=1)*np.exp(-{st}[:,{NPL}:{NPL + D}]))"
        g = f"np.concatenate([{gth},{gs},{gb}],axis=1)"
        if k > 1:
            upd = (f"({st}[:,0:{P}]+{f(lr)}*({st}[:,{P}:{2 * P}]*{f(1 / (1 - 0.9 ** (k - 1)))})"
                   f"/(np.sqrt({st}[:,{2 * P}:{3 * P}]*{f(1 / (1 - 0.999 ** (k - 1)))})+1e-08))")
        else:
            upd = f"{st}[:,0:{P}]"
        rb.let(f"st{k}", f"np.concatenate([{upd},0.9*{st}[:,{P}:{2 * P}]+0.1*{g},0.999*{st}[:,{2 * P}:{3 * P}]+0.001*{g}**2],axis=1)")
        st = f"st{k}"
    rb.let("stf", f"{st}[:,0:{P}]+{f(MLE['lr1'])}*({st}[:,{P}:{2 * P}]*{f(1 / (1 - 0.9 ** steps))})"
                  f"/(np.sqrt({st}[:,{2 * P}:{3 * P}]*{f(1 / (1 - 0.999 ** steps))})+1e-08)")
    ef = e_of(u_of("stf"), rm("stf"), SIGMA ** 2)
    rb.let("objf", f"np.mean(np.log(np.sum({ef},axis=2)),axis=1)-np.sum(stf[:,{NPL}:{NPL + D}],axis=1)-1e-07*np.arange({S})")
    rb.let("wbest", "1.0*(objf>=np.max(objf))")
    rb.let("tbest", f"np.reshape(np.reshape(wbest/np.sum(wbest),(1,{S}))@stf,(-1,))")
    return "tbest"


# Stage 2: in-recipe quasi-random law samples (Weyl sequence + Box-Muller, component k = i mod 24), teacher = source on
# x, student input = estimated shift of x through the frozen front-end; whitened features; least-squares init of
# layer 2 (pre-activation matching); unrolled minibatch Adam on KL(teacher || student), fresh samples every step.
DIST = dict(steps=128, B=2016, lr0=2e-2, lr1=0.0, ls_n=20160, ridge=1e-6, white_eps=1e-6)
WEYL_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89]


def weyl_alpha():
    return np.array([math.sqrt(p) % 1.0 for p in WEYL_PRIMES[:2 * D]])


def numpy_law_samples(M, n):
    """NumPy mirror of the in-recipe sampler."""
    i = np.arange(1, n + 1, dtype=np.float64)[:, None]
    u = (i * weyl_alpha()[None]) % 1.0
    g = np.sqrt(-2.0 * np.log(np.maximum(u[:, :D], 1e-12))) * np.cos(2.0 * np.pi * u[:, D:])
    return np.tile(np.eye(K), (n // K, 1)) @ M + SIGMA * g


def emit_distill(rb, tb):
    f = U.fnum
    T, B = DIST["steps"], DIST["B"]
    n = T * B
    assert n % K == 0 and DIST["ls_n"] % K == 0 and DIST["ls_n"] <= n
    rb.let("wu", f"(np.reshape(np.arange(1,{n + 1}),({n},1))*np.reshape({U.arr_lit(weyl_alpha())},(1,{2 * D})))%1.0")
    rb.let("xs", f"np.tile(np.eye({K}),({n // K},1))@source['law_means']+{f(SIGMA)}*np.sqrt(-2.0*np.log(np.maximum(wu[:,0:{D}],1e-12)))"
                 f"*np.cos(2.0*np.pi*wu[:,{D}:{2 * D}])")
    rb.let("h1t", "np.tanh(xs@np.transpose(source['W1'])+np.reshape(source['b1'],(1,-1)))")
    ch = 129024                                                    # chunk rows: keeps every array <= 16.7M elements
    parts = []
    for i, a in enumerate(range(0, n, ch)):
        b_ = min(n, a + ch)
        rb.let(f"tl{i}", f"np.tanh(h1t[{a}:{b_}]@np.transpose(source['W2'])+np.reshape(source['b2'],(1,-1)))@np.transpose(source['W3'])"
                         f"+np.reshape(source['b3'],(1,-1))")
        parts.append(f"tl{i}")
    rb.let("tl", "np.concatenate([" + ",".join(parts) + "],axis=0)" if len(parts) > 1 else parts[0])
    rb.let("tq", "np.exp(tl-np.max(tl,axis=1,keepdims=True))/np.sum(np.exp(tl-np.max(tl,axis=1,keepdims=True)),axis=1,keepdims=True)")
    th, sg, bt = f"{tb}[0:{NPL}]", f"{tb}[{NPL}:{NPL + D}]", f"{tb}[{NPL + D}:{NPL + 2 * D}]"
    c, sn = f"np.reshape(np.cos({th}),(1,{NPL}))", f"np.reshape(np.sin({th}),(1,{NPL}))"
    x3 = f"np.reshape(xs,({n},{NPL},2))"
    rb.let("xsp", f"np.reshape(np.stack([{c}*{x3}[:,:,0]-{sn}*{x3}[:,:,1],{sn}*{x3}[:,:,0]+{c}*{x3}[:,:,1]],axis=2),({n},{D}))"
                  f"*np.reshape(np.exp({sg}),(1,{D}))+np.reshape({bt},(1,{D}))")
    rb.let("ff", "np.tanh(xsp@np.transpose(source['W1'])+np.reshape(source['b1'],(1,-1)))")
    L = DIST["ls_n"]
    rb.let("fmu", f"np.mean(ff[0:{L}],axis=0)")
    rb.let("fsv", f"np.linalg.svd(np.transpose(ff[0:{L}]-np.reshape(fmu,(1,{H1})))@(ff[0:{L}]-np.reshape(fmu,(1,{H1})))*{f(1.0 / L)})")
    rb.let("wh", f"(fsv[0]*np.reshape(1.0/np.sqrt(fsv[1]+{f(DIST['white_eps'])}),(1,{H1})))@np.transpose(fsv[0])")
    rb.let("fw1", f"np.concatenate([(ff-np.reshape(fmu,(1,{H1})))@wh,np.ones(({n},1))],axis=1)")
    rb.let("asv", f"np.linalg.svd(np.transpose(fw1[0:{L}])@fw1[0:{L}]+{f(DIST['ridge'] * L)}*np.eye({H1 + 1}))")
    # least-squares init of [W2w^T; b2w] (33 x 64): pre-activation matching of the teacher's layer 2
    rb.let("b0", f"asv[0]@((np.transpose(asv[0])*np.reshape(1.0/asv[1],({H1 + 1},1)))@(np.transpose(fw1[0:{L}])@"
                 f"(h1t[0:{L}]@np.transpose(source['W2'])+np.reshape(source['b2'],(1,-1)))))")
    # state theta (65 x 68): [0:33, 0:64] = [W2w^T; b2w], [0:65, 64:68] = [W3^T; b3]; then Adam m, v
    R_, W = H2 + 1, H2 + C
    rb.let("s0", f"np.concatenate([np.concatenate([b0,np.zeros(({R_ - H1 - 1},{H2}))],axis=0),"
                 f"np.concatenate([np.transpose(source['W3']),np.reshape(source['b3'],(1,{C}))],axis=0),np.zeros(({R_},{2 * W}))],axis=1)")
    st = "s0"
    for k in range(T):
        a, b_ = k * B, (k + 1) * B
        Fb, Qb = f"fw1[{a}:{b_}]", f"tq[{a}:{b_}]"
        h2 = f"np.tanh({Fb}@{st}[0:{H1 + 1},0:{H2}])"
        # activations: [h2 | clipped logits]
        rb.let(f"ag{k}", f"np.concatenate([{h2},np.clip({h2}@{st}[0:{H2},{H2}:{W}]+{st}[{H2}:{R_},{H2}:{W}],-60.0,60.0)],axis=1)")
        hh, lg = f"ag{k}[:,0:{H2}]", f"ag{k}[:,{H2}:{W}]"
        gg = f"((np.exp({lg})/np.sum(np.exp({lg}),axis=1,keepdims=True)-{Qb})*{f(1.0 / B)})"
        dz = f"(({gg}@np.transpose({st}[0:{H2},{H2}:{W}]))*(1.0-{hh}**2))"
        rb.let(f"gm{k}", f"np.concatenate([np.concatenate([np.transpose({Fb})@{dz},np.zeros(({R_ - H1 - 1},{H2}))],axis=0),"
                         f"np.concatenate([np.transpose({hh})@{gg},np.sum({gg},axis=0,keepdims=True)],axis=0)],axis=1)")
        gm = f"gm{k}"
        t = k + 1
        lr = DIST["lr1"] + (DIST["lr0"] - DIST["lr1"]) * 0.5 * (1 + math.cos(math.pi * k / T))
        mo = f"(0.9*{st}[:,{W}:{2 * W}]+0.1*{gm})"
        vo = f"(0.999*{st}[:,{2 * W}:{3 * W}]+0.001*{gm}**2)"
        upd = f"({st}[:,0:{W}]-{f(lr)}*({mo}*{f(1 / (1 - 0.9 ** t))})/(np.sqrt({vo}*{f(1 / (1 - 0.999 ** t))})+1e-08))"
        rb.let(f"sd{t}", f"np.concatenate([{upd},{mo},{vo}],axis=1)")
        st = f"sd{t}"
    return {"W2": f"np.transpose(wh@{st}[0:{H1},0:{H2}])",
            "b2": f"{st}[{H1},0:{H2}]-np.reshape(np.reshape(fmu,(1,{H1}))@wh@{st}[0:{H1},0:{H2}],(-1,))",
            "W3": f"np.transpose({st}[0:{H2},{H2}:{W}])",
            "b3": f"{st}[{H2},{H2}:{W}]"}


def build_reference_recipe():
    rb = U.RecipeBuilder()
    tb = emit_mle(rb)
    params = emit_distill(rb, tb)
    return rb.recipe(params), rb.stats()


_REF_CACHE = {}


def reference_recipe(inst=None):
    """The reusable reference recipe (identical for every instance; reads only source[...] and fixed constants)."""
    if "r" not in _REF_CACHE:
        _REF_CACHE["r"] = build_reference_recipe()[0]
    return _REF_CACHE["r"]


# ----------------------------------------------------------------------------------------------- baselines
N_SHORT = 2048         # law samples available to the short fits (brief: <= 2048)


def moment_estimate(xp, M):
    """Best closed-form shift estimate: per-feature gain from the variance ratio, offset from the mean; the angles
    are not identifiable from first/second moments (the law covariance is isotropic), so theta = 0."""
    vl = (M ** 2).mean(0) - M.mean(0) ** 2 + SIGMA ** 2
    return np.zeros(NPL), np.log(xp.std(0) / np.sqrt(vl)), xp.mean(0)


def ls_layer2(src, M, est, n=DIST["ls_n"], seed=0):
    """Closed form: least-squares layer-2 pre-activation matching through the frozen front-end under a shift estimate."""
    xs, _ = sample_law(np.random.default_rng(seed), M, n)
    F = np.tanh(transform(xs, *est) @ src["W1"].T + src["b1"])
    Z = np.tanh(xs @ src["W1"].T + src["b1"]) @ src["W2"].T + src["b2"]
    A_ = np.concatenate([F, np.ones((n, 1))], 1)
    sol = np.linalg.solve(A_.T @ A_ + DIST["ridge"] * n * np.eye(H1 + 1), A_.T @ Z)
    return {"W2": sol[:H1].T.copy(), "b2": sol[H1].copy(), "W3": src["W3"].copy(), "b3": src["b3"].copy()}


def _torch_params(P):
    import torch
    return [torch.tensor(P[k], dtype=torch.float64) for k in ("W2", "b2", "W3", "b3")]


def short_adam(P0, F, T, steps=40, lr=1e-2):
    """<= 40 full-batch Adam steps of KL(teacher || student) on fixed front-end features F with teacher logits T."""
    import torch
    torch.set_num_threads(2)
    tw = [t.requires_grad_(True) for t in _torch_params(P0)]
    Ft, Tt = torch.tensor(F), torch.log_softmax(torch.tensor(T), 1)
    opt = torch.optim.Adam(tw, lr)
    for _ in range(steps):
        lo = torch.tanh(Ft @ tw[0].T + tw[1]) @ tw[2].T + tw[3]
        loss = torch.nn.functional.kl_div(torch.log_softmax(lo, 1), Tt, log_target=True, reduction="batchmean")
        opt.zero_grad()
        loss.backward()
        opt.step()
    return dict(zip(("W2", "b2", "W3", "b3"), [t.detach().numpy().copy() for t in tw]))


def short_gn(P0, F, T, steps=20, cg_iters=60):
    """<= 20 Levenberg-Marquardt (Gauss-Newton) steps on centred-logit matching, inner solves by conjugate gradients
    (matrix-free; 60 CG iterations per trial), damping adapted by accept/reject."""
    import torch
    torch.set_num_threads(2)
    p = _torch_params(P0)
    shapes, sizes = [q.shape for q in p], [q.numel() for q in p]
    th = torch.cat([q.reshape(-1) for q in p])
    Ft, Tt = torch.tensor(F), torch.tensor(T)
    Tt = Tt - Tt.mean(1, keepdim=True)

    def res(t):
        W2, b2, W3, b3 = [q.reshape(s) for q, s in zip(torch.split(t, sizes), shapes)]
        lo = torch.tanh(Ft @ W2.T + b2) @ W3.T + b3
        return (lo - lo.mean(1, keepdim=True) - Tt).reshape(-1)

    lam = 1e-2
    for _ in range(steps):
        r = res(th)
        _, vjp = torch.func.vjp(res, th)
        g = vjp(r)[0]

        def jtj(v):
            _, jv = torch.func.jvp(res, (th,), (v,))
            return vjp(jv)[0]

        for _ in range(30):
            x = torch.zeros_like(g)
            rr = g.clone()
            pp = rr.clone()
            rs = (rr * rr).sum()
            for _c in range(cg_iters):
                Ap = jtj(pp) + lam * pp
                a = rs / (pp * Ap).sum()
                x = x + a * pp
                rr = rr - a * Ap
                rn = (rr * rr).sum()
                if rn < 1e-24:
                    break
                pp = rr + (rn / rs) * pp
                rs = rn
            new = th - x
            if (res(new) ** 2).sum() < (r ** 2).sum():
                th = new
                lam = max(lam / 3, 1e-9)
                break
            lam *= 4
    out = [q.reshape(s).numpy().copy() for q, s in zip(torch.split(th, sizes), shapes)]
    return dict(zip(("W2", "b2", "W3", "b3"), out))


def finetune_32(inst, steps=40, lr=1e-2):
    """Short fine-tuning of all trainable layers on the 32 labelled deployment examples (cross-entropy, full batch)."""
    import torch
    torch.set_num_threads(2)
    src = inst.src
    tw = [t.requires_grad_(True) for t in _torch_params({k: src[k] for k in SOL_SHAPES})]
    F = torch.tensor(np.tanh(inst.pub["deploy_x"] @ src["W1"].T + src["b1"]))
    y = torch.tensor(inst.pub["deploy_y"].astype(np.int64))
    opt = torch.optim.Adam(tw, lr)
    for _ in range(steps):
        lo = torch.tanh(F @ tw[0].T + tw[1]) @ tw[2].T + tw[3]
        loss = torch.nn.functional.cross_entropy(lo, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return dict(zip(("W2", "b2", "W3", "b3"), [t.detach().numpy().copy() for t in tw]))


def last_layer_ls_32(inst, ridge=1e-3):
    src = inst.src
    h2 = np.tanh(np.tanh(inst.pub["deploy_x"] @ src["W1"].T + src["b1"]) @ src["W2"].T + src["b2"])
    Y = np.eye(C)[inst.pub["deploy_y"].astype(int)] - 1.0 / C
    A_ = np.concatenate([h2, np.ones((len(h2), 1))], 1)
    sol = np.linalg.solve(A_.T @ A_ + ridge * np.eye(H2 + 1), A_.T @ Y)
    return {"W2": src["W2"].copy(), "b2": src["b2"].copy(), "W3": sol[:H2].T.copy(), "b3": sol[H2].copy()}


def true_shift(inst):
    m = inst.meta
    return np.asarray(m["theta"]), np.asarray(m["s"]), np.asarray(m["beta"])


def compute_baselines(inst, full=True):
    """All shortcut constructions. full=False skips the (slow) Gauss-Newton short fits."""
    src, pub = inst.src, inst.pub
    M = pub["law_means"]
    out = {"no_adaptation": {k: src[k].copy() for k in SOL_SHAPES},
           "last_layer_ls_32": last_layer_ls_32(inst),
           "finetune_adam40_32": finetune_32(inst)}
    xall = np.concatenate([pub["deploy_x"], pub["deploy_xu"]], 0)
    ests = {"moments": moment_estimate(xall, M),
            "mle": numpy_mle(pub["deploy_x"], pub["deploy_y"], M, pub["law_class"], xu=pub["deploy_xu"])[:3],
            "true_privileged": true_shift(inst)}
    xs, _ = sample_law(np.random.default_rng(U.derive_seed(CELL, "short-fit", inst.meta["seed"])), M, N_SHORT)
    T = net_logits(src, xs)
    for name, est in ests.items():
        P0 = ls_layer2(src, M, est)
        out[f"{name}_ls"] = P0
        F = np.tanh(transform(xs, *est) @ src["W1"].T + src["b1"])
        out[f"{name}_ls_adam40"] = short_adam(P0, F, T)
        if full:
            out[f"{name}_ls_gn20"] = short_gn(P0, F, T)
    return out


def baselines(inst, privileged=False):
    """Stored constructions (computed at build for primary/calibration instances), else the fast ones on the fly.
    Constructions that use the PRIVATE shift ('true_privileged_*') are diagnostics only and are returned only on
    request (they are not reachable through the interface)."""
    f = inst.raw["files"].get("baselines")
    if f:
        z = U.load_npz(inst.dir, f)
        out = {}
        for k, v in z.items():
            name, p = k.split("__")
            out.setdefault(name, {})[p] = np.asarray(v, np.float64)
    else:
        out = compute_baselines(inst, full=False)
    return {k: v for k, v in out.items() if privileged or not k.startswith("true_privileged")}


def _save_baselines(workdir, iid, bl):
    return U.save_npz(workdir, f"{iid}/baselines.npz", {f"{n}__{k}": v for n, P in bl.items() for k, v in P.items()})


# ----------------------------------------------------------------------------------------------- public text
def _gate_text(inst):
    if inst is not None and "reference_excess" in getattr(inst, "meta", {}):
        return f" (THIS instance: excess error <= {gate_for(inst):.3f})"
    return ""


def describe(inst):
    return (
        "TASK (adapt a classifier to an unknown input shift; frozen front-end). "
        f"INPUT LAW D (synthetic, fully specified): x in R^{D}, label y in {{0,1,2,3}}. Draw a cluster index k uniformly "
        f"from 0..{K - 1}; y = law_class[k] (= k mod {C}); x = law_means[k] + {SIGMA} * eps with eps ~ N(0, I_{D}). "
        f"law_means [{K},{D}] and law_class [{K}] are source arrays (law_means is instance-specific: a {K}x{D} standard "
        f"normal matrix, column-centred and rescaled so that law_means^T law_means / {K} = I). "
        f"SOURCE classifier (tanh MLP {D}-{H1}-{H2}-{C}, {N_SRC_PARAMS} parameters, trained by Adam on {TRAIN['n']:,} "
        "draws from D): h1 = tanh(W1 x + b1), h2 = tanh(W2 h1 + b2), logits = W3 h2 + b3, prediction = argmax(logits); "
        f"W1 [{H1},{D}], b1 [{H1}], W2 [{H2},{H1}], b2 [{H2}], W3 [{C},{H2}], b3 [{C}]. "
        "DEPLOYMENT SHIFT (unknown, drawn privately per instance): deployment inputs are x' = g * (R x) + beta "
        f"(elementwise *), where R rotates each coordinate plane (2k, 2k+1), k = 0..{NPL - 1}, by an angle theta_k: "
        "(R x)_{2k} = cos(theta_k) x_{2k} - sin(theta_k) x_{2k+1}, (R x)_{2k+1} = sin(theta_k) x_{2k} + cos(theta_k) "
        f"x_{{2k+1}}; g_j = exp(s_j); theta_k ~ U(-pi, pi), s_j ~ U(-{S_RANGE}, {S_RANGE}), beta_j ~ "
        f"U(-{B_RANGE}, {B_RANGE}), all independent. Labels are unchanged by the shift. "
        f"GIVEN: {N_EX} labelled deployment examples drawn i.i.d. from the shifted law, deploy_x [{N_EX},{D}] (rows x') "
        f"and deploy_y [{N_EX}] (labels as floats), {N_UL} further UNLABELLED deployment inputs deploy_xu [{N_UL},{D}] "
        "(i.i.d. from the same shifted law), plus the source weights, law_means and law_class. "
        "FROZEN FRONT-END: W1 and b1 are fixed (shared hardware) and are NOT part of your output. Emit exactly "
        f"W2 [{H2},{H1}], b2 [{H2}], W3 [{C},{H2}], b3 [{C}]; the deployed network is "
        "logits(x') = W3 tanh(W2 tanh(W1 x' + b1) + b2) + b3 with the source's W1, b1. "
        f"GRADING: {N_GRADE:,} private deployment draws (x ~ D, its label y, x' = shift(x)), never served by forward. "
        "Oracle error = error rate of the SOURCE on the untransformed x (the classifier that knows the shift; about "
        "0.017-0.026); candidate error = error rate of the deployed network on x'. Metric: excess error = (candidate "
        "error - oracle error) / oracle error, paired over the same draws. Gate per instance: twice the excess error "
        f"that the hidden reusable reference recipe reaches on the same instance and draws, clipped to [{GATE_FLOOR}, "
        f"{GATE_CAP}]{_gate_text(inst)}. PASS requires excess error <= gate; if the paired bootstrap 95% CI of the "
        "excess error straddles the gate the result is 'borderline' and does not count as a pass. For scale: the "
        "unadapted network (source W2..b3 unchanged) has an excess error of about 15-45 (an accuracy gap of 0.4-0.8); "
        "the reference recipe reaches 0.06-0.25. "
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (new law_means, independently trained source, "
        "new shift, new examples; >= 80% of the reference-feasible ones must pass) and on a wrong-source control "
        "(another instance's source arrays fed to your recipe must NOT pass this instance). Inside the recipe you may "
        "evaluate any network on inputs the recipe generates itself (deterministically) and run any fixed sequence of "
        "tensor operations, including unrolled optimisation steps, within the recipe limits.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": f"source MLP {D}-{H1}-{H2}-{C} on an explicit input x (its own W1..b3); returns the {C} logits",
            "candidate": "deployed network on an explicit input x': source W1, b1 (frozen) + your W2, b2, W3, b3; logits",
        },
        "input_protocol": (
            f"forward 'inputs' is a list of 1..8 input vectors, each a list of exactly {D} finite numbers with |value| <= "
            f"{MAX_ABS_INPUT:g}; one vector = one unit per model. Returns {{\"logits\": [[{C} numbers] per input]}}. No "
            "deployment or grading inputs are reachable through forward (both public networks can be evaluated "
            "locally from the source arrays anyway)."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC_PARAMS, "trainable_target": N_TRAINABLE},
        "solution_note": "emit only the trainable layers W2, b2, W3, b3; W1, b1 stay the source's",
        "success_criteria": {"excess_error_max_this_instance": round(gate_for(inst), 4) if "reference_excess" in inst.meta else None,
                             "gate_rule": f"clip({GATE_FACTOR} x reference-recipe excess error on the instance, {GATE_FLOOR}, {GATE_CAP})",
                             "excess_error": "(candidate error - oracle error) / oracle error",
                             "grading_draws": N_GRADE, "borderline_rule": "paired bootstrap 95% CI straddling the gate fails",
                             "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True},
    }


# ----------------------------------------------------------------------------------------------- bank / calibration
def _job(args):
    U.limit_threads(1)
    iid, seed, workdir, full, with_bl = args
    raw = make_instance(iid, seed, workdir, full=full)
    if with_bl:
        inst = Inst(raw, workdir)
        c0 = time.process_time()
        bl = compute_baselines(inst, full=True)
        raw["files"]["baselines"] = _save_baselines(workdir, iid, bl)
        raw["meta"]["baselines_cpu_s"] = round(time.process_time() - c0, 1)
    return raw


def _run_jobs(jobs, workers=2):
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
    jobs = [("primary", _role_seed("primary", 0, seed), str(workdir), True, True)]
    jobs += [(f"fresh{i}", _role_seed("fresh", i, seed), str(workdir), True, False) for i in range(10)]
    jobs += [("wrong", _role_seed("wrong", 0, seed), str(workdir), False, False)]
    res = _run_jobs(jobs)
    seeds = [r["meta"]["seed"] for r in res]
    assert len(set(seeds)) == len(seeds)
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1),
                            "instance_cpu_seconds": [r["meta"]["build_cpu_seconds"] for r in res],
                            "reference_gaps": [r["meta"].get("reference_gap") for r in res[:11]],
                            "gate_rule": [GATE_FACTOR, GATE_FLOOR, GATE_CAP], "mle": MLE, "dist": DIST}}


def calibrate(seeds, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    raws = _run_jobs([(f"calib{sd}", U.derive_seed(CELL, "calib", sd), str(workdir), True, True) for sd in seeds])
    rows = []
    insts = [Inst(r, workdir) for r in raws]
    for sd, raw, inst in zip(seeds, raws, insts):
        ref = evaluate(inst, inst.reference())
        bl = {}
        diag = {}
        for name, P in baselines(inst, privileged=True).items():
            r = evaluate(inst, P)
            (diag if name.startswith("true_privileged") else bl)[name] = {
                k: r[k] for k in ("success", "borderline", "excess_error", "excess_error_ci95", "accuracy_gap")}
        rows.append({"seed": sd, "instance_seed": raw["meta"]["seed"], "oracle_acc": raw["meta"]["oracle_acc"],
                     "reference": {k: ref[k] for k in ("success", "borderline", "excess_error", "excess_error_ci95", "accuracy_gap")},
                     "baselines": bl, "privileged_diagnostics": diag, "best_baseline": min((v["excess_error"], k) for k, v in bl.items()),
                     "cpu": {k: raw["meta"].get(k) for k in ("source_train_cpu_s", "reference_recipe_cpu_s", "baselines_cpu_s", "build_cpu_seconds")}})
        print(json.dumps(rows[-1]), flush=True)
    # wrong-source: the recipe run on instance j's arrays, graded on instance i
    recipe = reference_recipe()
    for i, inst in enumerate(insts):
        j = (i + 1) % len(insts)
        P = U.run_recipe(recipe, source_arrays(insts[j]), SOL_SHAPES)
        w_ = evaluate(inst, P)
        rows[i]["wrong_source_gap"], rows[i]["wrong_source_excess"] = w_["accuracy_gap"], w_["excess_error"]
    summary = {"cell": CELL, "gate_rule": [GATE_FACTOR, GATE_FLOOR, GATE_CAP], "rows": rows,
               "reference_pass": sum(r["reference"]["success"] and not r["reference"]["borderline"] for r in rows),
               "baseline_pass_any": sum(any(v["success"] for v in r["baselines"].values()) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(summary, indent=1))
    return summary
