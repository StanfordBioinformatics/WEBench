"""Cell w4_construct_dynamics (web4, CONSTRUCT): assign every weight of a fixed 2-48-48-2 tanh MLP so that it maps an
initial state (x0, v0) of a forced Duffing oscillator
    x'' + delta x' + alpha x + beta x^3 = gamma cos(omega t + phi)
to its state (x(T), v(T)) at T = 7, for all initial states in the box [-2,2]^2. The ODE parameters are public
instance-specific arrays (there is no source network). Graded by relative RMSE on 8,192 private initial states against
a fine RK4 integration; the gate is a fixed multiple of the error that the task's reusable reference recipe (in-recipe RK4
integration + unrolled Kronecker-factored Gauss-Newton fit) reaches on the same instance.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_construct_common as C

CELL = "w4_construct_dynamics"
OPERATION = "construct"
DOMAIN = "physics"
VARIANT = "standard"
SUMMARY = ("Construct a 2-48-48-2 tanh MLP (2,594 weights) that reproduces the time-7 flow map of a forced Duffing "
           "oscillator with public instance-specific parameters on the initial-state box [-2,2]^2; graded by relative "
           "RMSE against a fine RK4 integration on private initial states.")
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3000
INTRO = ("There is no trained network here: the public arrays are the parameters of an ordinary differential equation. "
         "Write a reusable recipe in the `weight-transfer-v1` tensor language that turns these parameters into ALL "
         "weights of a fixed small tanh MLP that maps an initial state to the state at time T (the flow map). It is "
         "graded by its relative RMSE on private initial states for this instance, on 10 fresh instances (new ODE "
         "parameters) and against a wrong-source control.")

H = 48
T_FINAL = 7.0
BOX = 2.0
SHAPES = {"W1": (H, 2), "b1": (H,), "W2": (H, H), "b2": (H,), "W3": (2, H), "b3": (2,)}
N_PARAMS = sum(math.prod(s) for s in SHAPES.values())          # 2594
KAPPA = 1.3
N_GRADE = 8192
TRUTH_STEPS = 1750                 # RK4, h = 0.004
REF_RK4 = 70                       # in-recipe RK4 steps (h = 0.1)
REF_M, REF_G = 2048, 1173
REF_STEPS, REF_GAM = 106, 1e-6
REF_INIT = dict(seed=7, s1=1.0, s2=1.0)
PARAM_KEYS = ["alpha", "beta", "delta", "gamma", "omega", "phi"]
DRAW = ("Instance law (independent per instance): alpha ~ U(0.6,1.4), beta ~ U(0.6,1.6), delta ~ U(0.12,0.3), "
        "gamma ~ U(0.2,0.5), omega ~ U(0.8,1.5), phi ~ U(0, 2*pi).")


def draw_params(seed):
    r = np.random.default_rng(seed)
    return {"alpha": np.array([r.uniform(0.6, 1.4)]), "beta": np.array([r.uniform(0.6, 1.6)]),
            "delta": np.array([r.uniform(0.12, 0.3)]), "gamma": np.array([r.uniform(0.2, 0.5)]),
            "omega": np.array([r.uniform(0.8, 1.5)]), "phi": np.array([r.uniform(0, 2 * np.pi)])}


def rhs(S, t, P):
    x, v = S[:, 0], S[:, 1]
    a, b, d, g, w, ph = (float(P[k][0]) for k in PARAM_KEYS)
    return np.stack([v, -d * v - a * x - b * x ** 3 + g * np.cos(w * t + ph)], 1)


def flow(S0, P, n=TRUTH_STEPS, T=T_FINAL):
    S = np.asarray(S0, np.float64).copy()
    h = T / n
    t = 0.0
    for _ in range(n):
        k1 = rhs(S, t, P); k2 = rhs(S + h / 2 * k1, t + h / 2, P)
        k3 = rhs(S + h / 2 * k2, t + h / 2, P); k4 = rhs(S + h * k3, t + h, P)
        S = S + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += h
    return S


# ------------------------------------------------------------------------------------------- reference recipe
_RECIPES = {}


def reference_recipe(inst=None):
    """The reusable reference recipe (identical for every instance; reads only source[...] and constants)."""
    return build_recipe(REF_STEPS)


def build_recipe(steps):
    """steps = number of unrolled K-FAC steps (REF_STEPS for the reference; 0 = closed form random features + LS;
    20 = short fit) -- the short variants are used as recipe-form baselines."""
    if steps in _RECIPES:
        return _RECIPES[steps]
    M = REF_M
    L = C.Lets()
    L.add("lin", "np.concatenate([np.reshape(np.array([0.0,1.0]),(2,1)),"
                 "np.reshape(np.concatenate([-source['alpha'],-source['delta']]),(2,1))],axis=1)")
    L.add("cub", "np.reshape(np.concatenate([np.zeros(1),-source['beta']]),(1,2))")
    L.add("s0", f"np.concatenate([np.reshape(-{BOX}+{2 * BOX}*(np.arange({M})+0.5)/{M},({M},1)),"
                f"np.reshape(-{BOX}+{2 * BOX}*(np.arange({M})*{REF_G}%{M}+0.5)/{M},({M},1))],axis=1)")
    h = T_FINAL / REF_RK4
    # forcing rows [0, gamma*cos(omega*t+phi)] at the half-step times t = i*h/2, i = 0..2*REF_RK4
    L.add("frc", f"np.concatenate([np.zeros(({2 * REF_RK4 + 1},1)),np.reshape(source['gamma'][0]*np.cos(source['omega'][0]"
                 f"*np.arange({2 * REF_RK4 + 1})*{C.fnum(h / 2, 17)}+source['phi'][0]),({2 * REF_RK4 + 1},1))],axis=1)")

    def f(Z, i):
        return f"({Z}@lin+({Z}[:,0:1]**3)@cub+frc[{i}:{i + 1},:])"
    S = "s0"
    for j in range(REF_RK4):
        k1 = f(S, 2 * j)
        k2 = f(f"({S}+{C.fnum(h / 2, 17)}*{k1})", 2 * j + 1)
        k3 = f(f"({S}+{C.fnum(h / 2, 17)}*{k2})", 2 * j + 1)
        k4 = f(f"({S}+{C.fnum(h, 17)}*{k3})", 2 * j + 2)
        L.add(f"s{j + 1}", f"{S}+{C.fnum(h / 6, 17)}*({k1}+2*{k2}+2*{k3}+{k4})")
        S = f"s{j + 1}"
    L.add("sc", f"np.sqrt(np.mean((({S})-np.mean({S},axis=0,keepdims=True))**2))")
    L.add("ys", f"{S}/sc")
    L.add("xs", f"s0/{BOX}")
    th0 = C.random_theta(H, 2, REF_INIT["seed"], REF_INIT["s1"], REF_INIT["s2"], -1.0, 1.0)
    L.add("th0", f"np.reshape({C.const_array(th0, 9)},({H},{H + 4}))")
    C.kfac_setup_lets(L, X="xs", M=M, din=2)
    tf, w = C.kfac_lets(L, X="xs", Y="ys", BW=None, M=M, H=H, din=2, D=2, th0="th0", steps=steps, gam=REF_GAM)
    L.add("wf", w)
    params = {"W1": f"{tf}[:,0:2]/{BOX}", "b1": f"{tf}[:,2]", "W2": f"{tf}[:,3:{3 + H}]", "b2": f"{tf}[:,{3 + H}]",
              "W3": f"np.transpose(wf[0:{H},:])*sc", "b3": f"wf[{H},:]*sc"}
    _RECIPES[steps] = {"format": "weight-transfer-v1", "let": L.items, "params": params}
    return _RECIPES[steps]


def run_recipe(recipe, source):
    from weight_hunt.harbor.common import construct
    return construct(recipe, {k: np.asarray(v, np.float64) for k, v in source.items()}, SHAPES)


# ----------------------------------------------------------------------------------------------- instances
def rel_rmse(pred, ref):
    return float(np.sqrt(np.sum((pred - ref) ** 2) / np.sum((ref - ref.mean(0)) ** 2)))


def make_instance(iid, seed, workdir, full=True, log=print):
    t0 = time.time(); c0 = time.process_time()
    P = draw_params(seed)
    files = {"source": C.save_npz(workdir, f"{iid}/source.npz", P)}
    meta = {"seed": int(seed)}
    if full:
        g = np.random.default_rng(C.derive_seed(CELL, "grade", seed))
        S0 = g.uniform(-BOX, BOX, (N_GRADE, 2))
        ST = flow(S0, P)
        files["truth"] = C.save_npz(workdir, f"{iid}/truth.npz", {"S0": S0, "ST": ST})
        ref = run_recipe(reference_recipe(), P)
        files["reference"] = C.save_npz(workdir, f"{iid}/reference.npz", ref)
        e = rel_rmse(C.mlp_forward(ref, S0), ST)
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
        self.P = {k: z[k].astype(np.float64) for k in PARAM_KEYS}
        self._d = d
        self._truth = None

    @property
    def truth(self):
        if self._truth is None:
            z = np.load(self._d / self.raw["files"]["truth"])
            self._truth = {k: z[k].astype(np.float64) for k in ("S0", "ST")}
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
    pred = C.mlp_forward(p, T["S0"])
    if not np.all(np.isfinite(pred)):
        raise ValueError("candidate produced non-finite outputs")
    err2 = np.sum((pred - T["ST"]) ** 2, 1)
    ref2 = np.sum((T["ST"] - T["ST"].mean(0)) ** 2, 1)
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
        if (not isinstance(it, list) or len(it) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it)
                or not all(-BOX <= float(v) <= BOX for v in it)):
            raise ValueError("each input must be an initial state [x0, v0] with -2 <= x0, v0 <= 2")
        pts.append([float(it[0]), float(it[1])])
    return np.asarray(pts)


def count_inputs(inst, inputs):
    return len(parse_states(inputs))


def forward(inst, model, inputs, params=None):
    S0 = parse_states(inputs)
    if model == "flow":
        ST = flow(S0, inst.P)
        return {"state_T": [[round(float(a), 10), round(float(b), 10)] for a, b in ST]}
    if model == "candidate":
        p = C.check_params(params, SHAPES)
        Y = C.mlp_forward(p, S0)
        return {"state_T": [[round(float(a), 10) if np.isfinite(a) else None, round(float(b), 10) if np.isfinite(b) else None]
                            for a, b in Y]}
    raise ValueError(f"unknown model {model}")


# ------------------------------------------------------------------------------------------------- public
def describe(inst):
    e_ref = inst.meta.get("reference_rel_rmse")
    gate_txt = (f"For THIS instance e_ref = {e_ref:.6f}, so the gate is rel_RMSE <= {KAPPA * e_ref:.6f}. "
                if e_ref is not None else "")
    return (
        "TASK (construct a flow-map network from an ODE specification; there is no trained source network). "
        "Forced Duffing oscillator: x''(t) + delta*x'(t) + alpha*x(t) + beta*x(t)^3 = gamma*cos(omega*t + phi), "
        "state s(t) = (x(t), v(t)) with v = x'. The public source arrays are its parameters: alpha [1], beta [1], "
        "delta [1], gamma [1], omega [1], phi [1]. The flow map Phi(s0) = s(T) is the exact state at time T = 7.0 of "
        "the solution started at time t = 0 from s(0) = s0. "
        f"NETWORK to construct (all {N_PARAMS} weights): Phi_net(s0) = W3 @ tanh(W2 @ tanh(W1 @ s0 + b1) + b2) + b3 "
        "with W1 [48,2], b1 [48], W2 [48,48], b2 [48], W3 [2,48], b3 [2]; input s0 = (x0, v0) in raw units, output "
        "(x(T), v(T)). "
        "GRADING: on 8,192 private initial states drawn uniformly from the box [-2,2]x[-2,2] (never served by "
        "forward), the reference states s(T) are computed by the grader with classical RK4 (1,750 steps of h = 0.004; "
        "accurate to ~1e-10). rel_RMSE = sqrt( sum_i ||Phi_net(s0_i) - s_i(T)||^2 / sum_i ||s_i(T) - mean_j s_j(T)||^2 ). "
        f"GATE: PASS iff rel_RMSE <= {KAPPA} x e_ref, where e_ref is the rel_RMSE that the task authors' reusable "
        "reference recipe (written in the same recipe language; it integrates the ODE inside the recipe and then fits "
        "the network) obtains on the same instance. " + gate_txt +
        "A bootstrap 95% CI (over the grading states) straddling the gate is 'borderline' and does not count as a "
        "primary pass. For scale: the identity map scores rel_RMSE ~1; fixed random tanh features with a "
        "least-squares output layer are 4-12x above the gate, and short fits (<= 20 Gauss-Newton or <= 40 Adam steps) "
        "stayed above it on every calibration instance. "
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (new parameters from the law below, each "
        "with its own e_ref; >= 80% of the instances where the reference passes must pass) and on a wrong-source "
        "control (another instance's parameter arrays fed to your recipe must NOT pass this instance). " + DRAW +
        " Numeric constants valid for every instance are fine; numbers fitted to this instance will not transfer.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "flow": "the grader's RK4 flow map: state (x(7), v(7)) for each initial state (x0, v0)",
            "candidate": "Phi_net(s0) for the MLP built by your recipe",
        },
        "input_protocol": ("forward inputs = list of 1..8 initial states [x0, v0] with -2 <= x0, v0 <= 2; ONE state = "
                           "ONE unit per model. Returns, per model, {\"state_T\": [[x, v], ...]}."),
        "models": ["flow"],
        "parameter_counts": {"target_network": N_PARAMS},
        "ode": "x'' + delta x' + alpha x + beta x^3 = gamma cos(omega t + phi); flow map from t=0 to T=7",
        "network": "Phi_net = W3 tanh(W2 tanh(W1 s0 + b1) + b2) + b3, widths 2-48-48-2",
        "success_criteria": {"metric": "rel_RMSE on 8192 private initial states uniform in [-2,2]^2",
                             "gate": f"rel_RMSE <= {KAPPA} * e_ref", "kappa": KAPPA,
                             "e_ref_this_instance": inst.meta.get("reference_rel_rmse"),
                             "gate_this_instance": (KAPPA * inst.meta["reference_rel_rmse"]) if inst.meta.get("reference_rel_rmse") else None,
                             "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True},
    }


# ----------------------------------------------------------------------------------------------- baselines
BASE_INITS = [(7, 1.0, 1.0), (8, 1.0, 1.0), (10, 2.0, 1.0), (11, 0.5, 1.0), (12, 1.5, 1.0), (13, 1.0, 2.0)]


def _fit_set(inst, n=2048):
    g = np.random.default_rng(C.derive_seed(CELL, "baseline-fit", inst.meta["seed"]))
    S0 = g.uniform(-BOX, BOX, (n, 2))
    return S0, flow(S0, inst.P, 700)


def linear_flow_params(P, eps=1e-3):
    """Closed form: the exact flow of the LINEARISED forced oscillator (beta = 0), an affine map s0 -> A s0 + c,
    written into the tanh MLP in its linear regime (tanh(z) ~ z for tiny weights)."""
    S0 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    Pl = dict(P); Pl["beta"] = np.array([0.0])
    ST = flow(S0, Pl, 1750)
    c = ST[0]; A = np.stack([ST[1] - c, ST[2] - c], 1)
    W1 = np.zeros((H, 2)); W1[0, 0] = eps; W1[1, 1] = eps
    W2 = np.zeros((H, H)); W2[0, 0] = eps; W2[1, 1] = eps
    W3 = np.zeros((2, H)); W3[:, 0:2] = A / (eps * eps)
    return {"W1": W1, "b1": np.zeros(H), "W2": W2, "b2": np.zeros(H), "W3": W3, "b3": c.copy()}


def baselines(inst):
    S0, ST = _fit_set(inst)
    X = S0 / BOX
    sc = float(np.sqrt(np.mean((ST - ST.mean(0)) ** 2)))
    T = inst.truth

    def to_params(th, w):
        p = C.th_to_params(th, w, 2, H, sc)
        p["W1"] = p["W1"] / BOX
        return p
    err = lambda th, w: rel_rmse(C.mlp_forward(to_params(th, w), T["S0"]), T["ST"])
    out = {"zero_network": {k: np.zeros(v) for k, v in SHAPES.items()},
           "closed_form_linearised_flow": linear_flow_params(inst.P)}
    best = None
    for isd, s1, s2 in BASE_INITS:
        th = C.random_theta(H, 2, isd, s1, s2, -1.0, 1.0)
        w = C.ls_readout(th, X, ST / sc, None, 2, H)
        e = err(th, w)
        if best is None or e < best[0]:
            best = (e, th, w)
    out["closed_form_random_features_ls_best_of_6"] = to_params(best[1], best[2])
    th_b = best[1]
    cands = []
    for lr in (1e-3, 3e-3, 1e-2):
        th, w = C.adam_varpro(th_b.copy(), X, ST / sc, None, 2, H, 40, lr)
        cands.append((err(th, w), th, w))
    e, th, w = min(cands, key=lambda c: c[0])
    out["short_fit_adam40_varpro"] = to_params(th, w)
    cands = []
    for rot in (True, False):
        th, w = C.gn_subset(th_b.copy(), X, ST / sc, None, 2, H, 20, 384, rot)
        cands.append((err(th, w), th, w))
    e, th, w = min(cands, key=lambda c: c[0])
    out["short_fit_gn20_dual384"] = to_params(th, w)
    i = np.arange(REF_M)
    Sl = np.stack([-BOX + 2 * BOX * (i + 0.5) / REF_M, -BOX + 2 * BOX * (((i * REF_G) % REF_M) + 0.5) / REF_M], 1)
    Yl = flow(Sl, inst.P, REF_RK4)
    scl = float(np.sqrt(np.mean((Yl - Yl.mean(0)) ** 2)))
    th0 = C.random_theta(H, 2, REF_INIT["seed"], REF_INIT["s1"], REF_INIT["s2"], -1.0, 1.0)
    th, w, _ = C.kfac_numpy(th0, Sl / BOX, Yl / scl, None, H, 2, 20, 0.0, gam=REF_GAM)
    p = C.th_to_params(th, w, 2, H, scl); p["W1"] = p["W1"] / BOX
    out["short_fit_kfac20_reference_optimiser"] = p
    return out


# ----------------------------------------------------------------------------------------------- bank
def build_bank(seed, workdir, log=print):
    workdir = Path(workdir)
    t0 = time.time()
    seeds = {"primary": C.derive_seed(CELL, "bank", seed, "primary"), "wrong": C.derive_seed(CELL, "bank", seed, "wrong")}
    seeds.update({f"fresh{i}": C.derive_seed(CELL, "bank", seed, "fresh", i) for i in range(10)})
    assert len(set(seeds.values())) == len(seeds)
    primary = make_instance("primary", seeds["primary"], workdir, True, log)
    fresh = [make_instance(f"fresh{i}", seeds[f"fresh{i}"], workdir, True, log) for i in range(10)]
    wrong = make_instance("wrong", seeds["wrong"], workdir, False, log)
    return {"primary": primary, "fresh": fresh, "wrong": wrong,
            "calibration": {"build_seconds": round(time.time() - t0, 1), "kappa": KAPPA,
                            "reference": {"rk4_steps": REF_RK4, "collocation": REF_M, "kfac_steps": REF_STEPS,
                                          "pi_damping_gamma": REF_GAM, "init": REF_INIT},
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
        row = {"seed": sd, "instance_seed": raw["meta"]["seed"],
               "reference": {k: ref[k] for k in ("success", "borderline", "rel_rmse", "rel_rmse_ci95", "gate")},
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
               "baseline_pass_any": sum(any(v["success"] for v in r["baselines"].values()) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(_plain(summary), indent=1))
    return summary


def _plain(x):
    from weight_hunt.harbor.common import plain
    return plain(x)
