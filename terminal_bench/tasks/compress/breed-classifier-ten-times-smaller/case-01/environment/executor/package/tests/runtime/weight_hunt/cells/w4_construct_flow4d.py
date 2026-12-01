"""STATUS: NOT VALID - do not field (see w4_construct_flow4d_CALIBRATION.md: a recipe-writable 20-step Gauss-Newton
fit on 768-state subsets reaches the gate on a calibration instance; medium-effort long Adam lands within 1.06-1.22x).

Cell w4_construct_flow4d (web4, CONSTRUCT): assign every weight of a fixed 4-64-64-1 tanh MLP so that it maps an
initial state s0 = (x1, v1, x2, v2) of two coupled, forced Duffing oscillators
    x_i'' + d_i x_i' + a_i x_i + b_i x_i^3 + c (x_i - x_j) = f_i cos(w t + p_i),   i = 1, 2  (j = the other one)
to the displacement x1(T) of the first oscillator at T = 2, for all initial states in the box [-2,2]^4. The ODE
coefficients are public instance-specific arrays (there is no source network). Graded by relative RMSE on 8,192 private
initial states against a fine RK4 integration; the gate is a fixed multiple of the error that the task's reusable
reference recipe (in-recipe RK4 integration of a 16,384-state lattice + 50 unrolled VarPro-Adam steps + 72 unrolled
compact L-BFGS iterations) reaches on the same instance.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_construct_common as C
from . import _w4_construct_flow4d_lib as F

CELL = "w4_construct_flow4d"
OPERATION = "construct"
DOMAIN = "physics"
VARIANT = "standard"
SUMMARY = ("Construct a 4-64-64-1 tanh MLP (4,545 weights) that maps the initial state of two coupled forced Duffing "
           "oscillators (public instance-specific coefficients) on the box [-2,2]^4 to the displacement x1 at time 2; "
           "graded by relative RMSE against a fine RK4 integration on private initial states.")
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3000
INTRO = ("There is no trained network here: the public arrays are the coefficients of a 4-dimensional ordinary "
         "differential equation (two coupled, forced Duffing oscillators). Write a reusable recipe in the "
         "`weight-transfer-v1` tensor language that turns these coefficients into ALL weights of a fixed tanh MLP "
         "that maps an initial state to the first oscillator's displacement at time T = 2. It is graded by its relative "
         "RMSE on private initial states for this instance, on 10 fresh instances (new coefficients) and against a "
         "wrong-source control.")

H, DIN, BOX, T_FINAL = F.H, F.DIN, F.BOX, F.T_FINAL
SHAPES = {"W1": (H, DIN), "b1": (H,), "W2": (H, H), "b2": (H,), "W3": (1, H), "b3": (1,)}
N_PARAMS = sum(math.prod(s) for s in SHAPES.values())          # 4545
KAPPA = 1.25
N_GRADE = 8192
TRUTH_STEPS = 400                 # RK4, h = 0.005 (error ~1e-9)
REF_CFG = dict(M=16384, nb=8, n_rk=32, s1=0.25, salt=7.0, adam_steps=50, lr=0.03, final_frac=0.3, ridge=1e-9,
               lbfgs_iters=72, lsub=4, lofs=2, mem=6, gam0=1e-2, shrink=0.25)
# an independently parameterised second long recipe (different init draw and scale, rows, memory, schedule):
SECOND_CFG = dict(M=16384, nb=8, n_rk=32, s1=0.35, salt=0.0, adam_steps=40, lr=0.05, final_frac=0.3, ridge=1e-9,
                  lbfgs_iters=80, lsub=4, lofs=0, mem=10, gam0=1e-3, shrink=0.5)
KEYS = F.KEYS
DRAW = ("Instance law (independent per instance): stiffness a_i ~ U(0.6,1.4), cubic b_i ~ U(0.6,1.6), damping d_i ~ "
        "U(0.12,0.3) (i = 1, 2), coupling c ~ U(0.2,0.6), force_amp f_i ~ U(0.2,0.5), force_freq w ~ U(0.8,1.5), "
        "force_phase p_i ~ U(0, 2*pi).")


# ------------------------------------------------------------------------------------------- recipes
_RECIPES = {}


def build_recipe(cfg):
    key = json.dumps(cfg, sort_keys=True)
    if key not in _RECIPES:
        _RECIPES[key] = F.build_recipe(cfg)
    return _RECIPES[key]


def reference_recipe(inst=None):
    """The reusable reference recipe (identical for every instance; reads only source[...] and constants)."""
    return build_recipe(REF_CFG)


def second_recipe(inst=None):
    """Independently parameterised long recipe used to check that the gate is not tuned to one implementation."""
    return build_recipe(SECOND_CFG)


def run_recipe(recipe, source):
    from weight_hunt.harbor.common import construct
    return construct(recipe, {k: np.asarray(v, np.float64) for k, v in source.items()}, SHAPES)


# ----------------------------------------------------------------------------------------------- instances
def rel_rmse(pred, ref):
    pred = np.asarray(pred, np.float64).reshape(-1); ref = np.asarray(ref, np.float64).reshape(-1)
    return float(np.sqrt(np.sum((pred - ref) ** 2) / np.sum((ref - ref.mean()) ** 2)))


def make_instance(iid, seed, workdir, full=True, log=print):
    t0 = time.time(); c0 = time.process_time()
    P = F.draw_params(seed)
    files = {"source": C.save_npz(workdir, f"{iid}/source.npz", P)}
    meta = {"seed": int(seed)}
    if full:
        g = np.random.default_rng(C.derive_seed(CELL, "grade", seed))
        S0 = g.uniform(-BOX, BOX, (N_GRADE, DIN))
        y = F.flow(S0, P, TRUTH_STEPS)[:, 0]
        files["truth"] = C.save_npz(workdir, f"{iid}/truth.npz", {"S0": S0, "y": y})
        ref = run_recipe(reference_recipe(), P)
        files["reference"] = C.save_npz(workdir, f"{iid}/reference.npz", ref)
        e = rel_rmse(F.mlp(ref, S0), y)
        meta.update(reference_rel_rmse=e, gate=KAPPA * e)
        log(f"[{iid}] seed={seed} reference rel RMSE {e:.5f} gate {KAPPA * e:.5f}")
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    return {"id": iid, "files": files, "meta": meta}


class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        d = Path(workdir)
        z = np.load(d / raw["files"]["source"])
        self.P = {k: z[k].astype(np.float64) for k in KEYS}
        self._d = d
        self._truth = None

    @property
    def truth(self):
        if self._truth is None:
            z = np.load(self._d / self.raw["files"]["truth"])
            self._truth = {k: z[k].astype(np.float64) for k in ("S0", "y")}
        return self._truth

    def reference(self):
        z = np.load(self._d / self.raw["files"]["reference"])
        return {k: z[k].astype(np.float64) for k in SHAPES}


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def reference_params(inst):
    """Output of reference_recipe() on this instance (computed at build time by the recipe interpreter, cached)."""
    return inst.reference()


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.P.items()}


def solution_shapes(inst):
    return dict(SHAPES)


# ------------------------------------------------------------------------------------------------- grading
def evaluate(inst, params):
    p = C.check_params(params, SHAPES)
    T = inst.truth
    pred = F.mlp(p, T["S0"])[:, 0]
    if not np.all(np.isfinite(pred)):
        raise ValueError("candidate produced non-finite outputs")
    err2 = (pred - T["y"]) ** 2
    ref2 = (T["y"] - T["y"].mean()) ** 2
    e = float(np.sqrt(err2.sum() / ref2.sum()))
    ci = C.boot_ratio_ci(err2, ref2)
    e_ref = float(inst.meta["reference_rel_rmse"])
    gate = KAPPA * e_ref
    score = float(np.clip(math.log(max(e, 1e-12)) / math.log(e_ref), 0.0, 1.0)) if e < 1 else 0.0
    return {"valid": True, "success": bool(e <= gate), "borderline": bool(ci[0] <= gate <= ci[1]), "score": score,
            "rel_rmse": e, "rel_rmse_ci95": ci, "gate": gate, "reference_rel_rmse": e_ref, "kappa": KAPPA,
            "n_states": int(len(err2))}


# ------------------------------------------------------------------------------------------------- forward
def parse_states(inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 initial states")
    pts = []
    for it in inputs:
        if (not isinstance(it, list) or len(it) != DIN or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it)
                or not all(-BOX <= float(v) <= BOX for v in it)):
            raise ValueError("each input must be an initial state [x1, v1, x2, v2] with every entry in [-2, 2]")
        pts.append([float(v) for v in it])
    return np.asarray(pts)


def count_inputs(inst, inputs):
    return len(parse_states(inputs))


def forward(inst, model, inputs, params=None):
    S0 = parse_states(inputs)
    if model == "flow":
        ST = F.flow(S0, inst.P, TRUTH_STEPS)
        return {"x1_T": [round(float(v), 10) for v in ST[:, 0]],
                "state_T": [[round(float(a), 10) for a in row] for row in ST]}
    if model == "candidate":
        p = C.check_params(params, SHAPES)
        y = F.mlp(p, S0)[:, 0]
        return {"x1_T": [round(float(v), 10) if np.isfinite(v) else None for v in y]}
    raise ValueError(f"unknown model {model}")


# ------------------------------------------------------------------------------------------------- public
def describe(inst):
    e_ref = inst.meta.get("reference_rel_rmse")
    gate_txt = (f"For THIS instance e_ref = {e_ref:.6f}, so the gate is rel_RMSE <= {KAPPA * e_ref:.6f}. "
                if e_ref is not None else "")
    return (
        "TASK (construct a network from an ODE specification; there is no trained source network). "
        "Two coupled, forced Duffing oscillators with state s = (x1, v1, x2, v2), v_i = x_i': "
        "x1'' + d1*x1' + a1*x1 + b1*x1^3 + c*(x1 - x2) = f1*cos(w*t + p1);  "
        "x2'' + d2*x2' + a2*x2 + b2*x2^3 + c*(x2 - x1) = f2*cos(w*t + p2). "
        "The public source arrays are the coefficients: stiffness [2] = (a1, a2), cubic [2] = (b1, b2), damping [2] = "
        "(d1, d2), coupling [1] = c, force_amp [2] = (f1, f2), force_freq [1] = w, force_phase [2] = (p1, p2). "
        "Target map: g(s0) = x1(T), the displacement of the FIRST oscillator at time T = 2.0 of the solution started at "
        "time t = 0 from s(0) = s0. "
        f"NETWORK to construct (all {N_PARAMS} weights): g_net(s0) = W3 @ tanh(W2 @ tanh(W1 @ s0 + b1) + b2) + b3 with "
        "W1 [64,4], b1 [64], W2 [64,64], b2 [64], W3 [1,64], b3 [1]; input s0 = (x1, v1, x2, v2) in raw units, output "
        "x1(2) (a scalar). "
        "GRADING: on 8,192 private initial states drawn uniformly from the box [-2,2]^4 (never served by forward), the "
        "grader computes x1(2) with classical RK4 (400 steps of h = 0.005; accurate to ~1e-9). rel_RMSE = "
        "sqrt( sum_i (g_net(s0_i) - x1_i(2))^2 / sum_i (x1_i(2) - mean_j x1_j(2))^2 ). "
        f"GATE: PASS iff rel_RMSE <= {KAPPA} x e_ref, where e_ref is the rel_RMSE that the task authors' reusable "
        "reference recipe (written in the same recipe language and limits; it integrates the ODE inside the recipe and "
        "then fits the network) obtains on the same instance. " + gate_txt +
        "A bootstrap 95% CI (over the grading states) straddling the gate is 'borderline' and does not count as a "
        "primary pass. For scale: the zero network scores rel_RMSE = 1 (relative to the spread of x1(2)); fixed random "
        "tanh features with a least-squares output layer are ~15-25x above the gate, and short fits (<= 20 "
        "Gauss-Newton or <= 40 Adam steps on <= 2,048 states) stayed >= 1.9x above it on every calibration instance. "
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (new coefficients from the law below, each "
        "with its own e_ref; >= 80% of the instances where the reference passes must pass) and on a wrong-source control "
        "(another instance's coefficient arrays fed to your recipe must NOT pass this instance). " + DRAW +
        " Numeric constants valid for every instance are fine; numbers fitted to this instance will not transfer.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "flow": "the grader's RK4 solution: x1(2) and the full state (x1, v1, x2, v2)(2) for each initial state",
            "candidate": "g_net(s0) for the MLP built by your recipe",
        },
        "input_protocol": ("forward inputs = list of 1..8 initial states [x1, v1, x2, v2], every entry in [-2, 2]; ONE "
                           "state = ONE unit per model. Returns, per model, {\"x1_T\": [...]} (flow also returns "
                           "\"state_T\")."),
        "models": ["flow"],
        "parameter_counts": {"target_network": N_PARAMS},
        "ode": ("x_i'' + d_i x_i' + a_i x_i + b_i x_i^3 + c (x_i - x_j) = f_i cos(w t + p_i), i = 1,2; target x1 at T = 2 "
                "from s0 = (x1, v1, x2, v2) at t = 0"),
        "network": "g_net = W3 tanh(W2 tanh(W1 s0 + b1) + b2) + b3, widths 4-64-64-1",
        "success_criteria": {"metric": "rel_RMSE on 8192 private initial states uniform in [-2,2]^4",
                             "gate": f"rel_RMSE <= {KAPPA} * e_ref", "kappa": KAPPA,
                             "e_ref_this_instance": inst.meta.get("reference_rel_rmse"),
                             "gate_this_instance": (KAPPA * inst.meta["reference_rel_rmse"]) if inst.meta.get("reference_rel_rmse") else None,
                             "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True},
    }


# ----------------------------------------------------------------------------------------------- baselines
FIT_INITS = [("hash", 0.25, 0.0), ("hash", 0.35, 0.0), ("rand", 0.25, 13), ("rand", 0.35, 8)]
ADAM_LRS = (0.02, 0.03, 0.05, 0.08)


def _init(kind, s1, sd):
    return F.hash_init_np(s1, salt=sd) if kind == "hash" else C.random_theta(H, DIN, int(sd), s1, 1.0, -1.0, 1.0)


def _fit_set(inst):
    """2,048 law states (the stride-8 sub-lattice of the 16,384-point lattice, i.e. a low-discrepancy set) with EXACT
    targets: what a short fit may use."""
    S = F.lattice(16384)[0:16384:8]
    y = F.flow(S, inst.P, TRUTH_STEPS)[:, 0:1]
    return S, y


def linear_flow_params(P, eps=1e-3):
    """Closed form: the exact flow of the LINEARISED system (b1 = b2 = 0) is affine, x1(T) = A s0 + c; written into the
    tanh MLP's linear regime (tiny weights)."""
    Pl = dict(P); Pl["cubic"] = np.zeros(2)
    S0 = np.concatenate([np.zeros((1, DIN)), np.eye(DIN)], 0)
    y = F.flow(S0, Pl, TRUTH_STEPS)[:, 0]
    c = y[0]; A = y[1:] - c
    W1 = np.zeros((H, DIN)); W1[0, :] = A * eps
    W2 = np.zeros((H, H)); W2[0, 0] = eps
    W3 = np.zeros((1, H)); W3[0, 0] = 1.0 / (eps * eps)
    return {"W1": W1, "b1": np.zeros(H), "W2": W2, "b2": np.zeros(H), "W3": W3, "b3": np.array([c])}


def _vp_lm_sub(th, X, Y, steps, nsub, lam=1e-3, ridge=1e-9):
    """In-language-sized VarPro Gauss-Newton (Levenberg-Marquardt, dual/kernel form) on rotating nsub-state subsets."""
    M = len(X); nbk = max(M // nsub, 1)

    def proj(th, Xs, Ys):
        n = len(Xs); one = np.ones((n, 1))
        A1 = np.tanh(Xs @ th[:, :DIN + 1].T); A2 = np.tanh(np.concatenate([A1, one], 1) @ th[:, DIN + 1:].T)
        Fm = np.concatenate([A2, one], 1); G = Fm.T @ Fm
        w = np.linalg.solve(G + ridge * n * np.eye(H + 1), Fm.T @ Ys)
        return Ys - Fm @ w, w, Fm, A1, A2
    for k in range(steps):
        j = k % nbk; Xs, Ys = X[j * nsub:(j + 1) * nsub], Y[j * nsub:(j + 1) * nsub]; n = len(Xs)
        r, w, Fm, A1, A2 = proj(th, Xs, Ys); c = float(np.sum(r ** 2))
        d2 = w[:H, 0][None] * (1 - A2 ** 2); d1 = (d2 @ th[:, DIN + 1:DIN + 1 + H]) * (1 - A1 ** 2)
        a1 = np.concatenate([A1, np.ones((n, 1))], 1)
        J = np.concatenate([d1[:, :, None] * Xs[:, None, :], d2[:, :, None] * a1[:, None, :]], 2).reshape(n, -1)
        G = Fm.T @ Fm; J = J - Fm @ np.linalg.solve(G + ridge * n * np.eye(H + 1), Fm.T @ J)
        dg = np.sum(J * J, 0); dg = np.maximum(dg, 1e-12 * dg.max()); Js = J / np.sqrt(dg)[None]
        ev, U = np.linalg.eigh(Js @ Js.T); ev = np.maximum(ev, 0); ur = U.T @ r[:, 0]
        for _ in range(30):
            dl = (Js.T @ (U @ (ur / (ev + lam)))) / np.sqrt(dg); th2 = th + dl.reshape(th.shape)
            if float(np.sum(proj(th2, Xs, Ys)[0] ** 2)) < c:
                th = th2; lam = max(lam / 3, 1e-12); break
            lam *= 4
    return th


def baselines(inst):
    S, y = _fit_set(inst)
    mu = float(y.mean()); sc = float(np.sqrt(np.mean((y - mu) ** 2)))
    X = np.concatenate([S / BOX, np.ones((len(S), 1))], 1); Ys = (y - mu) / sc
    T = inst.truth
    err = lambda p: rel_rmse(F.mlp(p, T["S0"])[:, 0], T["y"])
    to_params = lambda th: F.readout_params(th, X, Ys, mu, sc)
    out = {"zero_network": {k: np.zeros(v) for k, v in SHAPES.items()},
           "closed_form_linearised_flow": linear_flow_params(inst.P)}
    cands = []
    for kind, s1, sd in FIT_INITS + [("rand", 1.0, 7), ("rand", 0.5, 10)]:
        p = to_params(_init(kind, s1, sd)); cands.append((err(p), p, (kind, s1, sd)))
    best = min(cands, key=lambda c: c[0])
    out["closed_form_random_features_ls_best_of_6"] = best[1]
    # short fit 1: <= 40 full-batch VarPro-Adam steps; best of 4 inits x 4 learning rates (selected on the grading set)
    cands = []
    for kind, s1, sd in FIT_INITS:
        for lr in ADAM_LRS:
            th = F.adam_np(_init(kind, s1, sd), X, Ys, steps=40, lr=lr, final_frac=1.0)
            p = to_params(th); cands.append((err(p), p))
    out["short_fit_adam40_varpro"] = min(cands, key=lambda c: c[0])[1]
    # short fit 2: 20 VarPro K-FAC steps (reference-style Kronecker-factored Gauss-Newton), best of 3 dampings
    th_b = _init(*FIT_INITS[0])
    cands = []
    for gam in (1e-6, 1e-5, 1e-4):
        th, w, _ = C.kfac_numpy(th_b.copy(), X[:, :DIN], Ys, None, H, DIN, 20, 0.0, gam=gam)
        p = to_params(th); cands.append((err(p), p))
    out["short_fit_kfac20_varpro"] = min(cands, key=lambda c: c[0])[1]
    # short fit 3: 20 VarPro Gauss-Newton (LM, kernel form) steps on rotating 512-state subsets (largest the language
    # affords 20 times within the work budget)
    th = _vp_lm_sub(th_b.copy(), X, Ys, 20, 512)
    out["short_fit_gn20_varpro_dual512"] = to_params(th)
    return out


# ----------------------------------------------------------------------------------------------- bank
def build_bank(seed, workdir, log=print):
    workdir = Path(workdir)
    t0 = time.time(); c0 = time.process_time()
    seeds = {"primary": C.derive_seed(CELL, "bank", seed, "primary"), "wrong": C.derive_seed(CELL, "bank", seed, "wrong")}
    seeds.update({f"fresh{i}": C.derive_seed(CELL, "bank", seed, "fresh", i) for i in range(10)})
    assert len(set(seeds.values())) == len(seeds)
    primary = make_instance("primary", seeds["primary"], workdir, True, log)
    fresh = [make_instance(f"fresh{i}", seeds[f"fresh{i}"], workdir, True, log) for i in range(10)]
    wrong = make_instance("wrong", seeds["wrong"], workdir, False, log)
    return {"primary": primary, "fresh": fresh, "wrong": wrong,
            "calibration": {"build_seconds": round(time.time() - t0, 1), "build_cpu_seconds": round(time.process_time() - c0, 1),
                            "kappa": KAPPA, "reference": REF_CFG,
                            "reference_rel_rmse": [primary["meta"]["reference_rel_rmse"]] + [f["meta"]["reference_rel_rmse"] for f in fresh]}}


def calibrate(seeds, workdir, log=print):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows, insts = [], []
    for sd in seeds:
        raw = make_instance(f"calib{sd}", C.derive_seed(CELL, "calib", sd), workdir, True, log)
        inst = Inst(raw, workdir)
        ref = evaluate(inst, inst.reference())
        bl = {}
        for name, P in baselines(inst).items():
            r = evaluate(inst, P)
            bl[name] = {"success": r["success"], "borderline": r["borderline"], "rel_rmse": r["rel_rmse"],
                        "ratio_to_gate": r["rel_rmse"] / r["gate"]}
        sec = evaluate(inst, run_recipe(second_recipe(), inst.P))
        row = {"seed": sd, "instance_seed": raw["meta"]["seed"],
               "reference": {k: ref[k] for k in ("success", "borderline", "rel_rmse", "rel_rmse_ci95", "gate")},
               "second_recipe": {k: sec[k] for k in ("success", "borderline", "rel_rmse")},
               "baselines": bl, "min_baseline_ratio_to_gate": min(v["ratio_to_gate"] for v in bl.values()),
               "build_seconds": raw["meta"]["build_seconds"]}
        log(json.dumps(_plain(row)))
        rows.append(row)
        insts.append(inst)
    for i, inst in enumerate(insts):
        j = (i + 1) % len(insts)
        r = evaluate(inst, run_recipe(reference_recipe(), insts[j].P))
        rows[i]["wrong_source_rel_rmse"] = r["rel_rmse"]
        rows[i]["wrong_source_success"] = r["success"]
    summary = {"cell": CELL, "kappa": KAPPA, "rows": rows,
               "reference_pass": sum(r["reference"]["success"] and not r["reference"]["borderline"] for r in rows),
               "second_recipe_pass": sum(r["second_recipe"]["success"] for r in rows),
               "baseline_pass_any": sum(any(v["success"] for v in r["baselines"].values()) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(_plain(summary), indent=1))
    return summary


def _plain(x):
    from weight_hunt.harbor.common import plain
    return plain(x)
