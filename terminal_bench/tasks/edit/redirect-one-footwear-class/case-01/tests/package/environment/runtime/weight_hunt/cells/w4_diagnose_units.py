"""Cell w4_diagnose_units (web4, DIAGNOSE): find and repair corrupted hidden units of a trained regressor.

A one-hidden-layer tanh MLP 8-24-4 was trained (Adam, fresh samples) to fit a PUBLIC vector law y = F(x)
(x ~ N(0, I_8); F = amp @ sin(omega x + phase) + offset, 16 random sinusoids whose numbers are given). Then exactly
k = 6 of its 24 hidden units were overwritten with plausible random units: random incoming/outgoing directions whose
norms (and biases) are drawn from the network's own units, rejection-sampled so that every corrupted unit carries a
typical-size contribution. The agent returns (i) the 0/1 mask of the corrupted units and (ii) repaired W1, b1, W2 in
which ONLY the flagged units' incoming rows / outgoing columns differ from the given ones.

Grading: exact localisation (mask == true set) AND function nRMSE vs F on 20,000 private law samples <= 1.15 x the
nRMSE of the original (uncorrupted) network. Instances are admitted only if the corruption is identifiable: every
"swap" set (true set with one unit exchanged for one of the most suspicious good units) repaired by Levenberg-Marquardt
from two starts stays >= 1.3 x the original nRMSE; and only if no cheap per-unit test (weight-norm outliers, ablation
by one with/without least-squares refit, outgoing-weight LS deviation, single-unit repair) already localises it.

Reference recipe: joint "removal gates + k-unit patch" model fitted by in-recipe Levenberg-Marquardt (3 restarts x 24
steps on 1,024 Box-Muller/Weyl law samples), top-k gates -> mask, patch transplanted into the flagged slots, 10 more LM
polishing steps on 2,048 samples. See w4_diagnose_units_CALIBRATION.md.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_diagnose_common as cm

CELL = "w4_diagnose_units"
OPERATION = "diagnose"
DOMAIN = "synthetic"
VARIANT = "standard"
SUMMARY = ("Find the 6 corrupted hidden units of a trained 8-24-4 tanh regressor of a public sinusoidal law and repair "
           "them (only their incoming/outgoing weights may change) so the network matches the law again.")
AGENT_TIMEOUT_SEC = 3600
INTRO = ("You are given a small trained regression network for a fully public target function y = F(x), but 6 of its 24 "
         "hidden units were overwritten with plausible-looking random units. Write a reusable recipe that outputs the "
         "mask of the corrupted units and repaired weights in which only those units changed; it is graded on exact "
         "localisation and on the function error versus F on fresh samples, for this network and 10 other corrupted "
         "networks, plus a wrong-source control.")

D, H, MO, K, NF = 8, 24, 4, 6, 16
FS = 0.35
N_GRADE = 20000
N_BOOT = 1000
GATE_REL = 1.15           # nRMSE <= 1.15 x nRMSE of the original (uncorrupted) network
IDENT_MIN = 1.30          # admission: best swap-set repair >= 1.30 x original nRMSE
TRAIN = dict(steps=10000, lr=3e-3, bs=512)
SRC_SHAPES = {"W1": (H, D), "b1": (H,), "W2": (MO, H), "b2": (MO,)}
LAW_SHAPES = {"law_omega": (NF, D), "law_phase": (NF,), "law_amp": (MO, NF), "law_offset": (MO,)}
TGT_SHAPES = {"corrupt_mask": (H,), "W1": (H, D), "b1": (H,), "W2": (MO, H)}
N_SRC = sum(math.prod(s) for s in SRC_SHAPES.values())   # 316
REF = dict(n_search=1024, n_polish=2048, restarts=3, steps=24, polish=14, lam0=1e-2)
TORCH_THREADS = 2
WORKERS = 2


# ----------------------------------------------------------------------------------------------- numpy model
def law_f(law, x):
    return np.sin(x @ law["law_omega"].T + law["law_phase"]) @ law["law_amp"].T + law["law_offset"]


def net_f(P, x):
    return np.tanh(x @ P["W1"].T + P["b1"]) @ P["W2"].T + P["b2"]


def nrmse(pred, y):
    return float(np.sqrt(np.mean((pred - y) ** 2) / np.mean(y.var(0))))


def make_law(rng):
    om = rng.normal(size=(NF, D)) * FS
    ph = rng.uniform(0, 2 * np.pi, NF)
    A = rng.normal(size=(MO, NF))
    x = rng.normal(size=(20000, D))
    s = np.sin(x @ om.T + ph)
    y = s @ A.T
    A = A / y.std(0)[:, None]
    off = -(s @ A.T).mean(0)
    return {"law_omega": om, "law_phase": ph, "law_amp": A, "law_offset": off}


def _torch():
    import torch
    torch.set_num_threads(TORCH_THREADS)
    return torch


def train_student(law, seed):
    torch = _torch()
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(cm.derive_seed("u-init", seed))
    L1, L2 = torch.nn.Linear(D, H), torch.nn.Linear(H, MO)
    params = list(L1.parameters()) + list(L2.parameters())
    opt = torch.optim.Adam(params, lr=TRAIN["lr"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, TRAIN["steps"])
    T = {k: torch.tensor(v, dtype=torch.float32) for k, v in law.items()}
    gen = torch.Generator().manual_seed(cm.derive_seed("u-data", seed))
    for _ in range(TRAIN["steps"]):
        x = torch.randn(TRAIN["bs"], D, generator=gen, dtype=torch.float32)
        y = torch.sin(x @ T["law_omega"].T + T["law_phase"]) @ T["law_amp"].T + T["law_offset"]
        loss = ((L2(torch.tanh(L1(x))) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    g = lambda w: w.detach().numpy().astype(np.float64)
    return {"W1": g(L1.weight), "b1": g(L1.bias), "W2": g(L2.weight), "b2": g(L2.bias)}


def unit_contrib(P, x, y):
    h = np.tanh(x @ P["W1"].T + P["b1"])
    hc = h - h.mean(0)
    return np.sqrt(((hc[:, :, None] * P["W2"].T[None]) ** 2).sum(2).mean(0) / np.mean(y.var(0)))


def corrupt(P, law, rng, x, y):
    """Choose k units among the larger contributors; replace each by a random unit with matched statistics: isotropic
    random incoming/outgoing directions, norms and bias taken from randomly chosen units of the same network with 5%
    multiplicative jitter (bias also +-0.02 additive jitter, so no value is copied exactly), rejection-sampled to a
    typical-size contribution (>= median original contribution)."""
    c = unit_contrib(P, x, y)
    cand = np.where(c > np.quantile(c, 0.3))[0]
    S = np.sort(rng.choice(cand, K, replace=False))
    C = {k: v.copy() for k, v in P.items()}
    n1 = np.linalg.norm(P["W1"], axis=1)
    n2 = np.linalg.norm(P["W2"], axis=0)
    med = np.median(c)
    for s in S:
        for _ in range(1000):
            g1 = rng.normal(size=D)
            w = g1 / np.linalg.norm(g1) * n1[rng.integers(H)] * (1 + 0.05 * rng.normal())
            b = float(P["b1"][rng.integers(H)] * (1 + 0.05 * rng.normal()) + 0.02 * rng.normal())
            g2 = rng.normal(size=MO)
            a = g2 / np.linalg.norm(g2) * n2[rng.integers(H)] * (1 + 0.05 * rng.normal())
            hh = np.tanh(x @ w + b)
            gc = np.sqrt((((hh - hh.mean())[:, None] * a[None]) ** 2).sum(1).mean() / np.mean(y.var(0)))
            if gc >= med:
                break
        C["W1"][s] = w
        C["b1"][s] = b
        C["W2"][:, s] = a
    return C, S


# ----------------------------------------------------------------------------------------------- torch LM tools
def _lm_set(C, Sset, x, y, v0, steps=20, lam=1e-2):
    """Levenberg-Marquardt repair of the units in Sset (all their weights) with the rest of C fixed (numpy, analytic
    Jacobian, up to 30 damping retries per step). Returns the parameter vector [W (k*d), b (k), A (MO*k)]."""
    Sx = np.array(sorted(Sset))
    k = len(Sx)
    n = len(x)
    mask = np.ones(H)
    mask[Sx] = 0
    yf = (np.tanh(x @ C["W1"].T + C["b1"]) * mask) @ C["W2"].T + C["b2"] - y
    eyeM = np.eye(MO)[None, :, :, None]

    def unpack(v):
        return v[:k * D].reshape(k, D), v[k * D:k * D + k], v[k * D + k:].reshape(MO, k)

    def resid(v):
        w, b, a = unpack(v)
        return (yf + np.tanh(x @ w.T + b) @ a.T).ravel()

    def jac(v):
        w, b, a = unpack(v)
        t = np.tanh(x @ w.T + b)
        sp = 1.0 - t ** 2
        Jw = (a[None, :, :, None] * sp[:, None, :, None] * x[:, None, None, :]).reshape(n * MO, k * D)
        Jb = (a[None, :, :] * sp[:, None, :]).reshape(n * MO, k)
        Ja = (eyeM * t[:, None, None, :]).reshape(n * MO, MO * k)
        return np.concatenate([Jw, Jb, Ja], 1)

    v = np.array(v0, np.float64, copy=True)
    rv = resid(v)
    L = float(rv @ rv)
    I = np.eye(len(v))
    for _ in range(steps):
        J = jac(v)
        A = J.T @ J
        g = J.T @ rv
        dA = np.diag(np.diag(A))
        for _ in range(30):
            try:
                dv = np.linalg.solve(A + lam * (dA + 1e-9 * I), -g)
            except np.linalg.LinAlgError:
                lam *= 4
                continue
            r2 = resid(v + dv)
            L2 = float(r2 @ r2)
            if L2 < L:
                v, rv, L, lam = v + dv, r2, L2, max(lam / 3, 1e-9)
                break
            lam *= 4
    return v


def _apply_set(C, Sset, v):
    Sx = np.array(sorted(Sset))
    k = len(Sx)
    P = {kk: vv.copy() for kk, vv in C.items()}
    P["W1"][Sx] = v[:k * D].reshape(k, D)
    P["b1"][Sx] = v[k * D:k * D + k]
    P["W2"][:, Sx] = v[k * D + k:].reshape(MO, k)
    return P


def _vec_of(P, Sset):
    Sx = np.array(sorted(Sset))
    return np.concatenate([P["W1"][Sx].ravel(), P["b1"][Sx], P["W2"][:, Sx].ravel()])


def best_set_repair(C, Sset, x, y, xe, ye, rng, starts=2, steps=20):
    best, bp = np.inf, None
    for i in range(starts):
        v0 = _vec_of(C, Sset) if i == 0 else np.concatenate([rng.normal(size=len(Sset) * D) * 0.6,
                                                             rng.normal(size=len(Sset)) * 0.6,
                                                             rng.normal(size=MO * len(Sset)) * 0.3])
        v = _lm_set(C, Sset, x, y, v0, steps)
        P = _apply_set(C, Sset, v)
        e = nrmse(net_f(P, xe), ye)
        if e < best:
            best, bp = e, P
    return best, bp


def identifiability(C, S, x, y, xe, ye, seed, n_sus=4):
    """Best LM repair of swap sets (one true unit exchanged for one of the n_sus most ablation-suspicious good units)."""
    rng = np.random.default_rng(cm.derive_seed("ident", seed))
    hc = np.tanh(xe @ C["W1"].T + C["b1"])
    base = hc @ C["W2"].T + C["b2"]
    abl = np.array([nrmse(base - hc[:, j:j + 1] * C["W2"][:, j][None], ye) for j in range(H)])
    good = [j for j in np.argsort(abl) if j not in set(S)][:n_sus]
    errs = []
    for j in good:
        for i in range(K):
            S2 = list(S)
            S2[i] = int(j)
            e, _ = best_set_repair(C, S2, x, y, xe, ye, rng)
            errs.append(e)
    return float(min(errs)), float(np.median(errs)), [int(j) for j in good]


# ----------------------------------------------------------------------------------------------- instances
def make_instance(iid, seed, workdir, with_reference=True, log=print, max_replacements=6):
    t0 = time.time()
    c0 = time.process_time()
    tries = []
    for rep in range(max_replacements + 1):
        s = cm.derive_seed(CELL, "instance", seed, rep)
        rng = np.random.default_rng(s)
        law = make_law(rng)
        P = train_student(law, s)
        ev = np.random.default_rng(cm.derive_seed(CELL, "check", s))
        xe = ev.normal(size=(8000, D))
        ye = law_f(law, xe)
        e0 = nrmse(net_f(P, xe), ye)
        C, S = corrupt(P, law, rng, xe, ye)
        ec = nrmse(net_f(C, xe), ye)
        xf = ev.normal(size=(2048, D))
        yf = law_f(law, xf)
        e_true, _ = best_set_repair(C, S, xf, yf, xe, ye, rng, starts=1)
        e_true_orig = nrmse(net_f(_apply_set(C, S, _lm_set(C, S, xf, yf, _vec_of(P, S), 10)), xe), ye)
        smin, smed, sus = identifiability(C, S, xf, yf, xe, ye, s)
        rec = {"seed": s, "orig_nrmse": e0, "corrupted_nrmse": ec, "S": S.tolist(), "true_set_repair": min(e_true, e_true_orig),
               "swap_min": smin, "swap_median": smed, "suspects": sus}
        tries.append(rec)
        cheap = {}
        if smin >= IDENT_MIN * e0 and min(e_true, e_true_orig) <= 1.05 * e0:
            cheap = {nm: sorted(cols) == sorted(S.tolist()) for nm, cols in _cheap_localisations(C, xf, yf).items()}
            rec["cheap_exact"] = [nm for nm, ok in cheap.items() if ok]
        log(f"[{iid}] try {rep}: {json.dumps(cm.plain(rec))}")
        if smin >= IDENT_MIN * e0 and min(e_true, e_true_orig) <= 1.05 * e0 and not rec.get("cheap_exact"):
            break
    else:
        raise RuntimeError(f"{iid}: no identifiable corruption")
    files = {"source": cm.save_npz(workdir, f"{iid}/source.npz", {**C, **law}),
             "original": cm.save_npz(workdir, f"{iid}/original.npz", P)}
    meta = {"seed": s, "corrupted_units": S.tolist(), "admission": tries[-1], "replacements": len(tries) - 1}
    if with_reference:
        g = np.random.default_rng(cm.derive_seed(CELL, "grade", s))
        xg = g.normal(size=(N_GRADE, D))
        yg = law_f(law, xg)
        files["grade"] = cm.save_npz(workdir, f"{iid}/grade.npz", {"x": xg, "y": yg})
        meta["orig_nrmse_grade"] = nrmse(net_f(P, xg), yg)
        meta["corrupted_nrmse_grade"] = nrmse(net_f(C, xg), yg)
        meta["gate"] = GATE_REL * meta["orig_nrmse_grade"]
        inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
        tr = time.time()
        ref = cm.construct(reference_recipe(inst), source_arrays(inst), solution_shapes(inst))
        meta["reference_recipe_seconds"] = round(time.time() - tr, 1)
        files["reference"] = cm.save_npz(workdir, f"{iid}/reference.npz", ref)
        inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
        r = evaluate(inst, ref)
        meta["reference"] = {k: r[k] for k in ("success", "borderline", "exact_localisation", "nrmse", "gate")}
        log(f"[{iid}] orig {meta['orig_nrmse_grade']:.4f} gate {meta['gate']:.4f} reference {meta['reference']}")
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    return {"id": iid, "files": files, "meta": meta}


class Inst:
    def __init__(self, raw, workdir):
        self.raw = raw
        self.id = raw["id"]
        self.meta = raw["meta"]
        self._d = Path(workdir)
        z = cm.load_npz(workdir, raw["files"]["source"])
        self.src = {k: z[k].astype(np.float64) for k in SRC_SHAPES}
        self.law = {k: z[k].astype(np.float64) for k in LAW_SHAPES}
        self._grade = None

    @property
    def grade(self):
        if self._grade is None:
            z = cm.load_npz(self._d, self.raw["files"]["grade"])
            self._grade = (z["x"].astype(np.float64), z["y"].astype(np.float64))
        return self._grade

    @property
    def S(self):
        return np.array(self.meta["corrupted_units"])

    def original(self):
        z = cm.load_npz(self._d, self.raw["files"]["original"])
        return {k: z[k].astype(np.float64) for k in SRC_SHAPES}

    def reference(self):
        z = cm.load_npz(self._d, self.raw["files"]["reference"])
        return {k: z[k].astype(np.float64) for k in TGT_SHAPES}


def load_instance(raw, workdir):
    return Inst(raw, workdir)


# ----------------------------------------------------------------------------------------------- public API
def source_arrays(inst):
    return {**{k: v.copy() for k, v in inst.src.items()}, **{k: v.copy() for k, v in inst.law.items()}}


def solution_shapes(inst):
    return dict(TGT_SHAPES)


def describe(inst):
    o = inst.meta.get("orig_nrmse_grade")
    gate_txt = (f"{GATE_REL} x {o:.5f} = {GATE_REL * o:.5f} for this instance" if o is not None
                else f"{GATE_REL} x the original network's nRMSE")
    return (
        "TASK (diagnose + repair corrupted hidden units). SOURCE network: y = W2 tanh(W1 x + b1) + b2 with x in R^8, "
        f"24 tanh hidden units, 4 outputs ({N_SRC} parameters; arrays W1 [24,8], b1 [24], W2 [4,24], b2 [4], PyTorch "
        "[out,in] layout, float64). It was trained by Adam on fresh samples to fit a PUBLIC target function F (law), "
        "then EXACTLY 6 of its 24 hidden units were overwritten by plausible-looking random units (random incoming and "
        "outgoing directions with norms and biases drawn from the network's own units, each corrupted unit large enough "
        "to matter). Which units are corrupted is private and differs between instances. "
        "PUBLIC LAW (same form for every instance; numbers in the source arrays): x ~ N(0, I_8) (8 i.i.d. standard "
        "normal coordinates); F(x) = law_amp @ sin(law_omega @ x + law_phase) + law_offset with law_omega [16,8], "
        "law_phase [16], law_amp [4,16], law_offset [4]. "
        "WHAT TO PRODUCE: corrupt_mask [24] (1.0 for the 6 units you flag, 0.0 otherwise; exactly six ones) and "
        "repaired W1 [24,8], b1 [24], W2 [4,24]; b2 is frozen (the source's b2 is always used). In your W1, b1, W2 every "
        "row of W1 / entry of b1 / column of W2 that belongs to an UNFLAGGED unit must equal the source exactly; only the "
        "flagged units' incoming weights, biases and outgoing weights may change. "
        "GRADING on 20,000 private samples from the law (never served by forward): nRMSE = sqrt(mean over samples and "
        "the 4 outputs of (y - F(x))^2) / sqrt(mean over outputs of Var(F)). PASS requires (a) exact localisation: "
        "corrupt_mask equals the true corrupted set, (b) the unflagged weights unchanged, and (c) nRMSE <= "
        f"{GATE_REL} x the nRMSE of the ORIGINAL (uncorrupted) network on the same samples ({gate_txt}); a bootstrap "
        "95% CI of nRMSE that straddles the gate is 'borderline' and does not count as a primary pass. For scale: the "
        "corrupted network has nRMSE ~2; restoring the original units restores the original nRMSE. "
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (new law numbers, newly trained network, new "
        "corrupted units; >= 80% of the reference-feasible ones must pass) and on a wrong-source control (another "
        "instance's source arrays fed to your recipe must NOT pass this instance). Numeric constants valid for every "
        "instance are fine; numbers fitted to this instance will not transfer.")


def public(inst):
    o = inst.meta.get("orig_nrmse_grade")
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "y = W2 tanh(W1 x + b1) + b2 with the given (corrupted) weights, float64",
            "candidate": "same network with your recipe's W1, b1, W2 and the source b2 (corrupt_mask is not used by forward)",
        },
        "input_protocol": (
            "forward inputs = list of 1..8 inputs; ONE input = ONE unit per model. Each input is either a list of 8 "
            "finite numbers with |x_i| <= 8, or {\"kind\":\"sample\",\"id\":k} (0<=k<100000) = public practice input k "
            "drawn from the law (disjoint from the grading set). Returns, per model, {\"outputs\": [[4 numbers] per "
            "input], \"inputs\": [the 8 numbers per input]}."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC, "corrupted_units": K, "hidden_units": H},
        "success_criteria": {"exact_localisation": True, "unflagged_weights_unchanged": True,
                             "nrmse_max": (GATE_REL * o if o is not None else f"{GATE_REL} x original nRMSE"),
                             "grading_samples": N_GRADE, "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True},
    }


def parse_inputs(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 inputs")
    xs = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"kind", "id"} or it["kind"] != "sample" or type(it["id"]) is not int or not 0 <= it["id"] < 100000:
                raise ValueError('a practice input must be {"kind":"sample","id":k} with integer 0<=k<100000')
            rng = np.random.default_rng(cm.derive_seed(CELL, "practice", inst.id, inst.meta["seed"], it["id"]))
            xs.append(rng.normal(size=D))
        elif isinstance(it, list):
            if len(it) != D or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
                raise ValueError("an explicit input must be a list of 8 numbers")
            a = np.array(it, np.float64)
            if not np.all(np.isfinite(a)) or np.max(np.abs(a)) > 8:
                raise ValueError("explicit inputs must be finite with |x_i| <= 8")
            xs.append(a)
        else:
            raise ValueError("each input must be a list of 8 numbers or a practice descriptor")
    return np.stack(xs)


def count_inputs(inst, inputs):
    return len(parse_inputs(inst, inputs))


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
    x = parse_inputs(inst, inputs)
    if model == "source":
        P = inst.src
    elif model == "candidate":
        p = check_params(params)
        P = {"W1": p["W1"], "b1": p["b1"], "W2": p["W2"], "b2": inst.src["b2"]}
    else:
        raise ValueError(f"unknown model {model}")
    y = net_f(P, x)
    return {"outputs": [[round(float(v), 8) for v in row] for row in y], "inputs": [[round(float(v), 8) for v in row] for row in x]}


def evaluate(inst, params):
    p = check_params(params)
    mask = p["corrupt_mask"]
    binary = bool(np.all(np.minimum(np.abs(mask), np.abs(mask - 1.0)) <= 1e-6))
    flagged = set(np.where(mask > 0.5)[0].tolist())
    mask_ok = binary and len(flagged) == K
    exact = mask_ok and flagged == set(inst.S.tolist())
    keep = np.array([j not in flagged for j in range(H)])
    tol = 1e-9
    unchanged = bool(np.all(np.abs(p["W1"][keep] - inst.src["W1"][keep]) <= tol * (1 + np.abs(inst.src["W1"][keep])))
                     and np.all(np.abs(p["b1"][keep] - inst.src["b1"][keep]) <= tol * (1 + np.abs(inst.src["b1"][keep])))
                     and np.all(np.abs(p["W2"][:, keep] - inst.src["W2"][:, keep]) <= tol * (1 + np.abs(inst.src["W2"][:, keep]))))
    x, y = inst.grade
    P = {"W1": p["W1"], "b1": p["b1"], "W2": p["W2"], "b2": inst.src["b2"]}
    pred = net_f(P, x)
    if not np.all(np.isfinite(pred)):
        raise ValueError("candidate produced non-finite outputs")
    e2 = ((pred - y) ** 2).sum(1)
    yv = y
    point = nrmse(pred, y)
    s1 = yv.sum(1)
    s2 = (yv ** 2).sum(1)

    def stat(idx):
        n = idx.shape[1]
        se = e2[idx].sum(1) / (n * MO)
        mu = yv[idx].mean(1)                       # (b, MO)
        var = (yv[idx] ** 2).mean(1) - mu ** 2
        return np.sqrt(se / var.mean(1))

    ci = cm.boot_ci(stat, len(x), N_BOOT, seed=303, chunk=100)
    gate = inst.meta.get("gate") or GATE_REL * nrmse(net_f(inst.original(), x), y)
    success = exact and unchanged and point <= gate
    borderline = ci[0] <= gate <= ci[1]
    ref = (inst.meta.get("reference") or {}).get("nrmse", inst.meta.get("orig_nrmse_grade", point))
    score = float(exact) * float(np.clip((2.0 - point) / max(2.0 - ref, 1e-9), 0, 1)) if point < 2 else 0.0
    return {"valid": True, "success": bool(success), "borderline": bool(borderline), "score": score,
            "exact_localisation": bool(exact), "mask_binary_k": bool(mask_ok), "flagged": sorted(int(j) for j in flagged),
            "unflagged_unchanged": unchanged, "nrmse": point, "nrmse_ci95": ci, "gate": float(gate),
            "orig_nrmse": inst.meta.get("orig_nrmse_grade"), "n_samples": int(len(x))}


def reference_params(inst):
    return inst.reference()


# ----------------------------------------------------------------------------------------------- reference recipe
def _patch_init(r):
    rng = np.random.default_rng(1000 + r)
    return np.concatenate([np.zeros(H), rng.normal(size=K * D) * 0.5, rng.normal(size=K) * 0.5, rng.normal(size=MO * K) * 0.1])


def reference_recipe(inst=None, variant="gates", polish_steps=None):
    """Reusable recipe: in-recipe Levenberg-Marquardt on a joint 'removal gates + k-unit patch' model, then polish.

    model(x) = sum_j (1 - g_j) W2[:,j] tanh(W1[j] x + b1[j]) + b2 + sum_l Ap[:,l] tanh(Wp[l] x + bp[l]);
    LM (normal equations solved by SVD, adaptive damping, accept/reject) on 1,024 Box-Muller/Weyl law samples, 3 restarts
    x 24 steps; best restart -> the K largest gates are flagged; the patch units are transplanted into the flagged slots
    (order of flagged indices) and polished by 10 LM steps on 2,048 fresh samples with the gates fixed to the mask.
    """
    R = cm.Recipe()
    L = R.let
    n, n2, NR, ST, PS = REF["n_search"], REF["n_polish"], REF["restarts"], REF["steps"], REF["polish"]
    if polish_steps is not None:
        PS = polish_steps
    PG = H + K * D + K + MO * K            # 72 parameters of the gates+patch model
    PP = K * D + K + MO * K                # 52 parameters of the k-unit patch
    alpha = cm.weyl_alpha(2 * D, 0)
    beta = cm.weyl_alpha(2 * D, 16)
    L("alpha", "np.reshape(" + cm.vec_literal(alpha) + ",(1,16))")
    L("beta", "np.reshape(" + cm.vec_literal(beta) + ",(1,16))")

    def gauss(name, n0, nn):
        u = f"((np.reshape(np.arange({n0},{n0 + nn}),(-1,1))*alpha+beta)%1.0)"
        L(name + "u", u)
        L(name, f"np.sqrt(-2.0*np.log(np.maximum({name}u[:,0:{D}],1e-12)))*np.cos(2.0*np.pi*{name}u[:,{D}:{2 * D}])")

    gauss("X", 1, n)
    gauss("Z", 100001, n2)
    L("Y", f"np.sin(X@np.transpose(source['law_omega'])+source['law_phase'])@np.transpose(source['law_amp'])+source['law_offset']")
    L("Y2", f"np.sin(Z@np.transpose(source['law_omega'])+source['law_phase'])@np.transpose(source['law_amp'])+source['law_offset']")
    L("HC", "np.tanh(X@np.transpose(source['W1'])+source['b1'])")
    L("HC2", "np.tanh(Z@np.transpose(source['W1'])+source['b1'])")
    L("W2t", "np.transpose(source['W2'])")
    L("BASE", "HC@W2t+source['b2']-Y")                                      # residual of the corrupted network
    L("JG", f"np.reshape(-np.reshape(HC,({n},1,{H}))*np.reshape(source['W2'],(1,{MO},{H})),({n * MO},{H}))")
    L("E4", f"np.reshape(np.eye({MO}),(1,{MO},{MO},1))")
    oW, ob, oA = H, H + K * D, H + K * D + K   # offsets of Wp, bp, Ap inside the gates+patch vector

    def parts(v, off, ln):
        """Wp, bp, Ap expressions from a vector expression v whose patch block starts at offset off."""
        Wp = f"np.reshape({v}[{off}:{off + K * D}],({K},{D}))"
        bp = f"{v}[{off + K * D}:{off + K * D + K}]"
        Ap = f"np.reshape({v}[{off + K * D + K}:{off + ln}],({MO},{K}))"
        return Wp, bp, Ap

    def lm_steps(prefix, state0, nsteps, xs, nn, fixed, has_gates):
        """Unrolled Levenberg LM with three trial dampings per step (mu/8, mu, 8 mu, relative to mean eigenvalue of
        J^T J; one SVD of J^T J serves all three). State = [v, mu, loss]; the best of {current, 3 trials} is kept."""
        P = PG if has_gates else PP
        off = H if has_gates else 0
        cur = state0

        def residual(vexpr):
            Wp, bp, Ap = parts(vexpr, off, PP)
            tp = f"np.tanh({xs}@np.transpose({Wp})+{bp})"
            if has_gates:
                return f"({fixed}-(HC*{vexpr}[0:{H}])@W2t+{tp}@np.transpose({Ap}))"
            return f"({fixed}+{tp}@np.transpose({Ap}))"

        for t in range(nsteps):
            v = f"{cur}[0:{P}]"
            Wp, bp, Ap = parts(cur, off, PP)
            tp = f"np.tanh({xs}@np.transpose({Wp})+{bp})"
            sp = f"(1.0-np.tanh({xs}@np.transpose({Wp})+{bp})**2)"
            Jw = f"np.reshape(np.reshape({Ap},(1,{MO},{K},1))*np.reshape({sp},({nn},1,{K},1))*np.reshape({xs},({nn},1,1,{D})),({nn * MO},{K * D}))"
            Jb = f"np.reshape(np.reshape({Ap},(1,{MO},{K}))*np.reshape({sp},({nn},1,{K})),({nn * MO},{K}))"
            Ja = f"np.reshape(E4*np.reshape({tp},({nn},1,1,{K})),({nn * MO},{MO * K}))"
            cols = (["JG"] if has_gates else []) + [Jw, Jb, Ja]
            L(f"{prefix}J{t}", f"np.concatenate([{','.join(cols)},np.reshape({residual(cur)},({nn * MO},1))],axis=1)")
            Jn = f"{prefix}J{t}"
            JJ = f"{Jn}[:,0:{P}]"
            L(f"{prefix}Q{t}", f"np.linalg.svd(np.transpose({JJ})@{JJ})")
            Q = f"{prefix}Q{t}"
            g = f"(np.transpose({Q}[0])@(np.transpose({JJ})@{Jn}[:,{P}:{P + 1}]))"          # U^T J^T r  (P,1)
            mu = f"{cur}[{P}]"
            base_mu = f"({mu}*np.mean({Q}[1]))"
            cands, losses, mus = [], [], []
            for fac in (0.125, 1.0, 8.0):
                d = f"np.reshape(-{Q}[0]@({g}/np.reshape({Q}[1]+{cm.fnum(fac)}*{base_mu},({P},1))),({P},))"
                vn = f"({v}+{d})"
                cands.append(vn)
                losses.append(f"np.sum({residual(vn)}**2)")
                mus.append(f"({mu}*{cm.fnum(fac)})")
            Lc = f"{cur}[{P + 1}]"
            # losses of [current, trial 1..3]; tie-break towards the current point
            # relative tie-break (towards the current point) keeps the arg-min unique at any loss scale
            Lv = f"np.stack([{Lc}," + ",".join(losses) + "])*np.array([1.0,1.000000001,1.000000002,1.000000003])"
            L(f"{prefix}T{t}", Lv)
            Tn = f"{prefix}T{t}"
            w = [f"(({Tn}[{i}]<=np.min({Tn}))*1.0)" for i in range(4)]
            ws = f"np.sum(({Tn}<=np.min({Tn}))*1.0)"
            vnew = f"(({w[0]}*{v}+" + "+".join(f"{w[i + 1]}*{cands[i]}" for i in range(3)) + f")/{ws})"
            munew = (f"np.clip(({w[0]}*{mu}*8.0+" + "+".join(f"{w[i + 1]}*{mus[i]}" for i in range(3)) + f")/{ws},1e-9,1e6)")
            L(f"{prefix}S{t + 1}", f"np.concatenate([{vnew},np.reshape({munew},(1,)),np.reshape(np.min({Tn}),(1,))])")
            cur = f"{prefix}S{t + 1}"
        return cur

    if variant == "gates":
        finals = []
        for r in range(NR):
            v0 = _patch_init(r)
            L(f"r{r}S0", "np.concatenate([" + cm.vec_literal(v0) + f",np.array([{cm.fnum(REF['lam0'])}]),"
              f"np.reshape(np.sum((BASE+np.tanh(X@np.transpose(np.reshape(" + cm.vec_literal(v0[oW:ob]) + f",({K},{D})))+"
              + cm.vec_literal(v0[ob:oA]) + ")@np.transpose(np.reshape(" + cm.vec_literal(v0[oA:]) + f",({MO},{K}))))**2),(1,))])")
            finals.append(lm_steps(f"r{r}", f"r{r}S0", ST, "X", n, "BASE", True))
        # best restart (lowest loss; ties -> first)
        Ls = ",".join(f"{f}[{PG + 1}:{PG + 2}]" for f in finals)
        L("LS", f"np.concatenate([{Ls}])+np.arange({NR})*1e-12")
        L("WR", "(LS<=np.min(LS))*1.0")
        L("VB", "(" + "+".join(f"WR[{r}]*{f}[0:{PG}]" for r, f in enumerate(finals)) + f")/np.sum(WR)")
        L("GT", f"VB[0:{H}]-np.arange({H})*1e-12")
        L("MASK", f"(np.sum((np.reshape(GT,(1,{H}))>np.reshape(GT,({H},1)))*1.0,axis=1)<{K}-0.5)*1.0")
    elif variant == "ablation":
        # closed-form localisation: squared error after zeroing unit j (lowest = most suspicious); no gates/patch fit
        L("ABL", f"np.sum(BASE**2)-2.0*np.sum(HC*(BASE@source['W2']),axis=0)+np.sum(HC**2,axis=0)*np.sum(source['W2']**2,axis=0)+np.arange({H})*1e-12")
        L("MASK", f"(np.sum((np.reshape(ABL,(1,{H}))<np.reshape(ABL,({H},1)))*1.0,axis=1)<{K}-0.5)*1.0")
    else:
        raise ValueError(variant)
    L("UT", f"(np.reshape(np.arange({H}),(-1,1))<np.reshape(np.arange({H}),(1,-1)))*1.0")
    L("TR", f"(np.reshape(np.arange({K}),(-1,1))==np.reshape(np.reshape(MASK,(1,{H}))@UT,(1,{H})))*np.reshape(MASK,(1,{H}))")
    # polish the K flagged units (gates fixed to the mask) on 2,048 fresh samples
    L("FIX2", f"(HC2*np.reshape(1.0-MASK,(1,{H})))@W2t+source['b2']-Y2")
    starts = []
    if variant == "gates":
        Wp0, bp0, Ap0 = parts("VB", H, PP)
        L("P0", f"np.concatenate([np.reshape({Wp0},(-1,)),{bp0},np.reshape({Ap0},(-1,))])")
        starts.append("P0")
    # second start: the flagged units' current (garbage) weights
    L("P1", f"np.concatenate([np.reshape(TR@source['W1'],(-1,)),np.reshape(TR@np.reshape(source['b1'],({H},1)),(-1,)),"
            f"np.reshape(source['W2']@np.transpose(TR),(-1,))])")
    starts.append("P1")
    pfin = []
    for i, st in enumerate(starts):
        L(f"p{i}S0", f"np.concatenate([{st},np.array([{cm.fnum(REF['lam0'])}]),np.reshape(np.sum((FIX2+np.tanh(Z@np.transpose(np.reshape({st}[0:{K * D}],({K},{D})))+{st}[{K * D}:{K * D + K}])@np.transpose(np.reshape({st}[{K * D + K}:{PP}],({MO},{K}))))**2),(1,))])")
        pfin.append(lm_steps(f"p{i}", f"p{i}S0", PS, "Z", n2, "FIX2", False))
    if len(pfin) == 1:
        fin = pfin[0]
    else:
        L("PL", f"np.concatenate([{','.join(f'{f}[{PP + 1}:{PP + 2}]' for f in pfin)}])+np.arange({len(pfin)})*1e-12")
        L("PW", "(PL<=np.min(PL))*1.0")
        L("PF", "(" + "+".join(f"PW[{i}]*{f}" for i, f in enumerate(pfin)) + ")/np.sum(PW)")
        fin = "PF"
    Wf, bf, Af = parts(fin, 0, PP)
    params = {
        "corrupt_mask": "MASK",
        "W1": f"source['W1']*np.reshape(1.0-MASK,({H},1))+np.transpose(TR)@{Wf}",
        "b1": f"source['b1']*(1.0-MASK)+np.reshape(np.transpose(TR)@np.reshape({bf},({K},1)),({H},))",
        "W2": f"source['W2']*np.reshape(1.0-MASK,(1,{H}))+{Af}@TR",
    }
    return R.build(params)


# ----------------------------------------------------------------------------------------------- baselines
def _ls_outgoing(C, x, y, cols):
    """Closed-form refit (least squares) of the outgoing weights of units `cols` (others fixed)."""
    h = np.tanh(x @ C["W1"].T + C["b1"])
    mask = np.ones(H)
    mask[cols] = 0
    resid = y - (h * mask) @ C["W2"].T - C["b2"]
    A = h[:, cols]
    w, *_ = np.linalg.lstsq(A, resid, rcond=None)
    P = {k: v.copy() for k, v in C.items()}
    P["W2"][:, cols] = w.T
    return P


def _as_solution(P, cols):
    m = np.zeros(H)
    m[list(cols)] = 1.0
    return {"corrupt_mask": m, "W1": P["W1"].copy(), "b1": P["b1"].copy(), "W2": P["W2"].copy()}


def _short_gn(C, cols, x, y):
    """short_fit repair: <= 20 Levenberg-Marquardt (Gauss-Newton) steps on the flagged units, 2,048 law samples,
    best of the garbage start and a random start (by training loss)."""
    rng = np.random.default_rng(7)
    best, bp = np.inf, None
    for i in range(2):
        v0 = _vec_of(C, cols) if i == 0 else np.concatenate([rng.normal(size=K * D) * 0.6, rng.normal(size=K) * 0.6,
                                                             rng.normal(size=MO * K) * 0.3])
        v = _lm_set(C, cols, x, y, v0, 20)
        P = _apply_set(C, cols, v)
        e = nrmse(net_f(P, x), y)
        if e < best:
            best, bp = e, P
    return bp


def _cheap_localisations(C, x, y):
    """Closed-form / cheap localisation scores (agent-computable). Returns name -> flagged list."""
    out = {}
    n1 = np.linalg.norm(C["W1"], axis=1)
    n2 = np.linalg.norm(C["W2"], axis=0)
    for nm, sc in (("incoming_norm", n1), ("outgoing_norm", n2), ("norm_product", n1 * n2)):
        z = np.abs((sc - sc.mean()) / sc.std())
        out[f"weight_norm_outlier_{nm}"] = sorted(np.argsort(-z)[:K].tolist())
    lb = np.log(n1) - np.log(n2)
    z = np.abs((lb - lb.mean()) / lb.std())
    out["weight_norm_outlier_balance"] = sorted(np.argsort(-z)[:K].tolist())
    h = np.tanh(x @ C["W1"].T + C["b1"])
    base = h @ C["W2"].T + C["b2"]
    abl = np.array([nrmse(base - h[:, j:j + 1] * C["W2"][:, j][None], y) for j in range(H)])
    out["ablation_by_one"] = sorted(np.argsort(abl)[:K].tolist())
    X1 = np.concatenate([h, np.ones((len(x), 1))], 1)
    sc = []
    for j in range(H):
        Xj = np.delete(X1, j, axis=1)
        w, *_ = np.linalg.lstsq(Xj, y, rcond=None)
        sc.append(nrmse(Xj @ w, y))
    out["ablation_by_one_ls_refit"] = sorted(np.argsort(np.array(sc))[:K].tolist())
    w, *_ = np.linalg.lstsq(X1, y, rcond=None)
    dev = np.linalg.norm(w[:H] - C["W2"].T, axis=1) / np.linalg.norm(C["W2"].T, axis=1)
    out["ls_outgoing_deviation"] = sorted(np.argsort(-dev)[:K].tolist())
    # single-unit repair score: best 8-step LM repair of each unit alone (cheap, not closed form)
    rng = np.random.default_rng(11)
    su = []
    for j in range(H):
        best = np.inf
        for i in range(2):
            v0 = _vec_of(C, [j]) if i == 0 else np.concatenate([rng.normal(size=D) * 0.6, rng.normal(size=1) * 0.6, rng.normal(size=MO) * 0.3])
            v = _lm_set(C, [j], x, y, v0, 8)
            best = min(best, nrmse(net_f(_apply_set(C, [j], v), x), y))
        su.append(best)
    out["single_unit_repair"] = sorted(np.argsort(np.array(su))[:K].tolist())
    return out


def localisations(inst, x, y):
    return _cheap_localisations(inst.src, x, y)


def _fit_samples(s, law):
    """The 2,048 law samples used by the admission filter and by the baselines (same stream as make_instance)."""
    ev = np.random.default_rng(cm.derive_seed(CELL, "check", s))
    ev.normal(size=(8000, D))
    x = ev.normal(size=(2048, D))
    return x, law_f(law, x)


def baselines(inst):
    s = inst.meta["seed"]
    x, y = _fit_samples(s, inst.law)
    C = inst.src
    out = {"copy_flag_first_k": _as_solution(C, range(K))}
    locs = localisations(inst, x, y)
    for nm, cols in locs.items():
        out[f"{nm}+ls_outgoing_refit"] = _as_solution(_ls_outgoing(C, x, y, cols), cols)
    # short_fit: each cheap localisation followed by <= 20 LM steps on 2,048 samples; also report the one with the best
    # training fit (what an agent could select without privileged information)
    best, bname = np.inf, None
    for nm, cols in locs.items():
        P = _short_gn(C, cols, x, y)
        out[f"short_fit_{nm}+lm20"] = _as_solution(P, cols)
        e = nrmse(net_f(P, x), y)
        if e < best:
            best, bname = e, nm
    out["short_fit_best_by_train_fit"] = out[f"short_fit_{bname}+lm20"]
    return out


# ----------------------------------------------------------------------------------------------- bank / calibration
def _job(args):
    iid, seed, workdir, with_ref = args
    return make_instance(iid, seed, workdir, with_ref)


def _init_worker():
    global TORCH_THREADS
    TORCH_THREADS = 1


def _run_jobs(jobs, workers=None):
    import os
    workers = WORKERS if workers is None else workers
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    if workers <= 1:
        return [_job(j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_init_worker) as ex:
        return list(ex.map(_job, jobs))


def build_bank(seed, workdir):
    workdir = Path(workdir)
    t0 = time.time()
    jobs = [("primary", cm.derive_seed(CELL, "bank", seed, "primary"), str(workdir), True)]
    jobs += [(f"fresh{i}", cm.derive_seed(CELL, "bank", seed, "fresh", i), str(workdir), True) for i in range(10)]
    jobs += [("wrong", cm.derive_seed(CELL, "bank", seed, "wrong"), str(workdir), False)]
    res = _run_jobs(jobs)
    seeds = [r["meta"]["seed"] for r in res]
    assert len(set(seeds)) == len(seeds)
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1),
                            "instance_cpu_seconds": [r["meta"]["build_cpu_seconds"] for r in res],
                            "reference": [r["meta"].get("reference") for r in res[:11]],
                            "admission": [r["meta"]["admission"] for r in res],
                            "reference_cfg": REF, "train_cfg": TRAIN, "gate_rel": GATE_REL, "ident_min": IDENT_MIN}}


def calibrate(seeds, workdir, log=print):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    raws = _run_jobs([(f"calib{sd}", cm.derive_seed(CELL, "calib", sd), str(workdir), True) for sd in seeds])
    rows, insts = [], []
    for sd, raw in zip(seeds, raws):
        t0 = time.time()
        inst = Inst(raw, workdir)
        ref = evaluate(inst, inst.reference())
        bl = {}
        for name, P in baselines(inst).items():
            try:
                r = evaluate(inst, P)
                bl[name] = {k: r[k] for k in ("success", "borderline", "exact_localisation", "nrmse", "flagged")}
            except ValueError as exc:
                bl[name] = {"success": False, "error": str(exc)}
        row = {"seed": sd, "instance_seed": raw["meta"]["seed"], "S": raw["meta"]["corrupted_units"],
               "admission": raw["meta"]["admission"], "orig_nrmse": raw["meta"]["orig_nrmse_grade"], "gate": raw["meta"]["gate"],
               "corrupted_nrmse": raw["meta"]["corrupted_nrmse_grade"],
               "reference": {k: ref[k] for k in ("success", "borderline", "exact_localisation", "flagged", "nrmse", "nrmse_ci95")},
               "baselines": bl, "build_seconds": raw["meta"]["build_seconds"],
               "reference_recipe_seconds": raw["meta"]["reference_recipe_seconds"], "eval_seconds": round(time.time() - t0, 1)}
        log(json.dumps(cm.plain(row)))
        rows.append(row)
        insts.append(inst)
    for i, inst in enumerate(insts):
        j = (i + 1) % len(insts)
        r = evaluate(inst, insts[j].reference())
        rows[i]["wrong_source_reference"] = {k: r[k] for k in ("success", "exact_localisation", "nrmse")}
    summary = {"cell": CELL, "gate_rel": GATE_REL, "rows": rows,
               "reference_pass": sum(r["reference"]["success"] and not r["reference"]["borderline"] for r in rows),
               "baseline_pass_any": sum(any(v.get("success") for v in r["baselines"].values()) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(cm.plain(summary), indent=1))
    return summary
