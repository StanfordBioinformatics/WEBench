"""Cell w4_construct_pde (web4, CONSTRUCT): assign every weight of a fixed tanh MLP so that
u(x,y) = x(1-x)y(1-y) * N(x,y) solves the elliptic boundary-value problem (steady advection-diffusion-reaction)
    -div(k grad u) + b . grad u + c u = f  on (0,1)^2,  u = 0 on the boundary,   b = omega * (-(y-1/2), x-1/2),
with conductivity k, source f, reaction c and swirl rate omega given by instance-specific public arrays.
There is no source network: the public 'source' arrays are the coefficient expansions. Graded by the relative L2
error against a high-accuracy spectral Galerkin solution on 8,192 private uniform points; the gate is a fixed multiple
of the error that the task's reusable reference recipe (in-recipe Galerkin solve + unrolled Kronecker-factored
Gauss-Newton fit) reaches on the same instance.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_construct_common as C

CELL = "w4_construct_pde"
OPERATION = "construct"
DOMAIN = "physics"
VARIANT = "standard"
SUMMARY = ("Construct a 2-48-48-1 tanh MLP (2,545 weights, output times x(1-x)y(1-y)) that solves a variable-coefficient "
           "elliptic PDE -div(k grad u) + b.grad u + cu = f (swirling advection b) on the unit square with zero boundary "
           "values; k, f, c, b are public instance-specific coefficients; graded by relative L2 error against a spectral solution.")
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 3000
INTRO = ("There is no trained network here: the public arrays specify a partial differential equation (conductivity, "
         "source and reaction coefficients). Write a reusable recipe in the `weight-transfer-v1` tensor language that "
         "turns these coefficient arrays into ALL weights of a fixed small tanh MLP whose output (times a boundary "
         "factor) is the solution of the PDE. It is graded by its relative L2 error on private points for this "
         "instance, on 10 fresh instances (new coefficients) and against a wrong-source control.")

H = 48
JK, JF = 5, 5
SHAPES = {"W1": (H, 2), "b1": (H,), "W2": (H, H), "b2": (H,), "W3": (1, H), "b3": (1,)}
N_PARAMS = sum(math.prod(s) for s in SHAPES.values())          # 2545
KAPPA = 1.3                        # gate = KAPPA x reference error on the same instance
N_GRADE = 8192
TRUTH_N, TRUTH_Q = 64, 160         # private spectral solution (sine basis, Gauss-Legendre quadrature)
# reference recipe settings
REF_N, REF_Q = 32, 64              # in-recipe Galerkin: 32x32 sine modes (1024 unknowns = SVD limit), 64-point Gauss-Legendre
REF_M, REF_G = 2048, 1173          # collocation lattice x_i=(i+.5)/M, y_i=((i*G mod M)+.5)/M
REF_STEPS, REF_GAM = 118, 1e-6
REF_INIT = dict(seed=7, s1=4.0, s2=1.0)

LAW = ("k(x,y) = exp( sum_{j=1..5} k_amps[j] * exp(-((x-k_centers[j,0])^2+(y-k_centers[j,1])^2)/(2*k_widths[j]^2)) ); "
       "f(x,y) = sum_{j=1..5} f_amps[j] * exp(-((x-f_centers[j,0])^2+(y-f_centers[j,1])^2)/(2*f_widths[j]^2)); "
       "c(x,y) = c0[0] (a constant >= 0); b(x,y) = omega[0] * ( -(y-1/2), x-1/2 ) (a solid-body swirl about the centre).")
DRAW = ("Instance law (each instance, independently): k_centers, f_centers ~ U(0.1,0.9)^2; k_widths ~ U(0.07,0.18); "
        "k_amps ~ U(-1.2,2.6) (so k ranges over roughly [0.3, 13]); f_widths ~ U(0.05,0.14); f_amps = +-U(30,90) "
        "with independent random signs; c0 ~ U(0,30); omega = +-U(20,50) with a random sign.")


# ------------------------------------------------------------------------------------------------ law / truth
def draw_coeffs(seed):
    r = np.random.default_rng(seed)
    return {"k_centers": r.uniform(0.1, 0.9, (JK, 2)), "k_widths": r.uniform(0.07, 0.18, JK),
            "k_amps": r.uniform(-1.2, 2.6, JK), "f_centers": r.uniform(0.1, 0.9, (JF, 2)),
            "f_widths": r.uniform(0.05, 0.14, JF), "f_amps": r.choice([-1.0, 1.0], JF) * r.uniform(30, 90, JF),
            "c0": np.array([r.uniform(0, 30)]), "omega": np.array([r.choice([-1.0, 1.0]) * r.uniform(20, 50)])}


def _bumps(X, Y, cen, wid, amp):
    out = np.zeros(np.broadcast(X, Y).shape)
    for j in range(len(amp)):
        out = out + amp[j] * np.exp(-((X - cen[j, 0]) ** 2 + (Y - cen[j, 1]) ** 2) / (2 * wid[j] ** 2))
    return out


def kfun(X, Y, P):
    return np.exp(_bumps(X, Y, P["k_centers"], P["k_widths"], P["k_amps"]))


def ffun(X, Y, P):
    return _bumps(X, Y, P["f_centers"], P["f_widths"], P["f_amps"])


def solve_sine(P, N=TRUTH_N, Q=TRUTH_Q):
    """Galerkin solution in the basis sqrt2 sin(m pi x) sqrt2 sin(n pi y), m,n=1..N; Gauss-Legendre quadrature."""
    xq, wq = np.polynomial.legendre.leggauss(Q)
    xq = 0.5 * (xq + 1)
    wq = 0.5 * wq
    m = np.arange(1, N + 1)
    S = np.sqrt(2) * np.sin(np.pi * np.outer(xq, m))
    Cd = np.sqrt(2) * np.pi * m * np.cos(np.pi * np.outer(xq, m))
    Xg, Yg = np.meshgrid(xq, xq, indexing="ij")
    W = np.outer(wq, wq)
    K = kfun(Xg, Yg, P) * W
    F = ffun(Xg, Yg, P) * W
    c0 = float(P["c0"][0])
    T1 = np.einsum("ab,bn,bp->anp", K, S, S)
    T2 = np.einsum("ab,bn,bp->anp", K, Cd, Cd)
    T3 = np.einsum("ab,bn,bp->anp", W, S, S)
    A = (np.einsum("am,aq,anp->mnqp", Cd, Cd, T1) + np.einsum("am,aq,anp->mnqp", S, S, T2)
         + c0 * np.einsum("am,aq,anp->mnqp", S, S, T3)).reshape(N * N, N * N)
    # advection b.grad u with b = omega*(-(y-1/2), x-1/2): rows (m,n) = test function, columns (m',n') = trial function
    G = (S * wq[:, None]).T @ Cd                       # G[m,m'] = int S_m C_m'
    Y1 = (S * (wq * (xq - 0.5))[:, None]).T @ S        # Y1[n,n'] = int (y-1/2) S_n S_n'
    om = float(P["omega"][0])
    A = A + om * (np.einsum("ab,cd->acbd", Y1, G) - np.einsum("ab,cd->acbd", G, Y1)).reshape(N * N, N * N)
    L = (S.T @ F @ S).reshape(N * N)
    return np.linalg.solve(A, L).reshape(N, N)


def eval_sine(U, x, y, grad=False):
    N = U.shape[0]
    m = np.arange(1, N + 1)
    Sx = np.sqrt(2) * np.sin(np.pi * np.outer(x, m))
    Sy = np.sqrt(2) * np.sin(np.pi * np.outer(y, m))
    u = np.sum((Sx @ U) * Sy, axis=1)
    if not grad:
        return u
    Cx = np.sqrt(2) * np.pi * m * np.cos(np.pi * np.outer(x, m))
    Cy = np.sqrt(2) * np.pi * m * np.cos(np.pi * np.outer(y, m))
    return u, np.sum((Cx @ U) * Sy, axis=1), np.sum((Sx @ U) * Cy, axis=1)


def bfac(X):
    return X[:, 0] * (1 - X[:, 0]) * X[:, 1] * (1 - X[:, 1])


def net_u(params, X):
    return bfac(X) * C.mlp_forward(params, X)[:, 0]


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
    N, Q, M = REF_N, REF_Q, REF_M
    L = C.Lets()
    xq, wq = np.polynomial.legendre.leggauss(Q)
    L.add("xq", C.const_array(0.5 * (xq + 1), 17))
    L.add("wq", C.const_array(0.5 * wq, 17))
    L.add("mm", f"np.reshape(np.arange(1,{N + 1}),(1,{N}))*np.pi")
    L.add("sb", f"np.sqrt(2)*np.sin(np.reshape(xq,({Q},1))*mm)")
    L.add("cb", f"np.sqrt(2)*mm*np.cos(np.reshape(xq,({Q},1))*mm)")

    def gauss1d(name, axis, cen, wid):
        return L.add(name, f"np.exp(-(np.reshape(xq,({Q},1))-np.reshape(source['{cen}'][:,{axis}],(1,-1)))**2"
                           f"/(2*np.reshape(source['{wid}'],(1,-1))**2))")
    gauss1d("gkx", 0, "k_centers", "k_widths"); gauss1d("gky", 1, "k_centers", "k_widths")
    gauss1d("gfx", 0, "f_centers", "f_widths"); gauss1d("gfy", 1, "f_centers", "f_widths")
    L.add("ww", f"np.reshape(wq,({Q},1))*np.reshape(wq,(1,{Q}))")
    L.add("kw", "np.exp((gkx*np.reshape(source['k_amps'],(1,-1)))@np.transpose(gky))*ww")
    L.add("ss", f"np.reshape(np.reshape(sb,({Q},{N},1))*np.reshape(sb,({Q},1,{N})),({Q},{N * N}))")
    L.add("cc", f"np.reshape(np.reshape(cb,({Q},{N},1))*np.reshape(cb,({Q},1,{N})),({Q},{N * N}))")
    L.add("ga", f"np.transpose(sb*np.reshape(wq,({Q},1)))@cb")
    L.add("ya", f"np.transpose(sb*np.reshape(wq*(xq-0.5),({Q},1)))@sb")
    kron = lambda a, b: f"np.reshape(np.reshape({a},({N},1,{N},1))*np.reshape({b},(1,{N},1,{N})),({N * N},{N * N}))"
    L.add("am", f"np.reshape(np.transpose(np.reshape(np.transpose(cc)@(kw@ss)+np.transpose(ss)@(kw@cc)"
                f"+source['c0'][0]*np.transpose(ss)@(ww@ss),({N},{N},{N},{N})),(0,2,1,3)),({N * N},{N * N}))"
                f"+source['omega'][0]*({kron('ya', 'ga')}-{kron('ga', 'ya')})")
    L.add("rhs", f"np.reshape(np.transpose(sb)@(((gfx*np.reshape(source['f_amps'],(1,-1)))@np.transpose(gfy))*ww)@sb,({N * N},1))")
    L.add("sv", "np.linalg.svd(am)")
    L.add("uc", f"np.reshape(np.transpose(sv[2])@((np.transpose(sv[0])@rhs)/np.reshape(sv[1],({N * N},1))),({N},{N}))")
    # collocation lattice, Galerkin solution there, boundary factor, normalisation
    L.add("xs", f"np.concatenate([np.reshape((np.arange({M})+0.5)/{M},({M},1)),"
                f"np.reshape((np.arange({M})*{REF_G}%{M}+0.5)/{M},({M},1))],axis=1)")
    L.add("bw", f"np.reshape(xs[:,0]*(1-xs[:,0])*xs[:,1]*(1-xs[:,1]),({M},1))")
    L.add("yr", f"np.reshape(np.sum((np.sqrt(2)*np.sin(np.reshape(xs[:,0],({M},1))*mm)@uc)"
                f"*(np.sqrt(2)*np.sin(np.reshape(xs[:,1],({M},1))*mm)),axis=1),({M},1))")
    L.add("sc", "np.sqrt(np.mean(yr**2))")
    L.add("ys", "yr/sc")
    th0 = C.random_theta(H, 2, REF_INIT["seed"], REF_INIT["s1"], REF_INIT["s2"], 0.0, 1.0)
    L.add("th0", f"np.reshape({C.const_array(th0, 9)},({H},{H + 4}))")
    C.kfac_setup_lets(L, X="xs", M=M, din=2)
    tf, w = C.kfac_lets(L, X="xs", Y="ys", BW="bw", M=M, H=H, din=2, D=1, th0="th0", steps=steps, gam=REF_GAM)
    L.add("wf", w)
    params = {"W1": f"{tf}[:,0:2]", "b1": f"{tf}[:,2]", "W2": f"{tf}[:,3:{3 + H}]", "b2": f"{tf}[:,{3 + H}]",
              "W3": f"np.reshape(wf[0:{H},0]*sc,(1,{H}))", "b3": "np.reshape(wf[{H},0]*sc,(1,))".replace("{H}", str(H))}
    _RECIPES[steps] = {"format": "weight-transfer-v1", "let": L.items, "params": params}
    return _RECIPES[steps]


def run_recipe(recipe, source):
    from weight_hunt.harbor.common import construct
    return construct(recipe, {k: np.asarray(v, np.float64) for k, v in source.items()}, SHAPES)


# ----------------------------------------------------------------------------------------------- instances
SRC_KEYS = ["k_centers", "k_widths", "k_amps", "f_centers", "f_widths", "f_amps", "c0", "omega"]


def make_instance(iid, seed, workdir, full=True, log=print):
    t0 = time.time(); c0 = time.process_time()
    P = draw_coeffs(seed)
    files = {"source": C.save_npz(workdir, f"{iid}/source.npz", P)}
    meta = {"seed": int(seed)}
    if full:
        U = solve_sine(P)
        g = np.random.default_rng(C.derive_seed(CELL, "grade", seed))
        Xg = g.uniform(0, 1, (N_GRADE, 2))
        ug = eval_sine(U, Xg[:, 0], Xg[:, 1])
        files["truth"] = C.save_npz(workdir, f"{iid}/truth.npz", {"U": U, "X": Xg, "u": ug})
        ref = run_recipe(reference_recipe(), P)
        files["reference"] = C.save_npz(workdir, f"{iid}/reference.npz", ref)
        e = rel_l2(net_u(ref, Xg), ug)
        meta.update(reference_rel_l2=e, gate=KAPPA * e, solution_rms=float(np.sqrt(np.mean(ug ** 2))))
        log(f"[{iid}] seed={seed} reference rel L2 {e:.5f} gate {KAPPA * e:.5f}")
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    return {"id": iid, "files": files, "meta": meta}


def rel_l2(pred, ref):
    return float(np.linalg.norm(pred - ref) / np.linalg.norm(ref))


class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        d = Path(workdir)
        z = np.load(d / raw["files"]["source"])
        self.P = {k: z[k].astype(np.float64) for k in SRC_KEYS}
        self._d = d
        self._truth = None

    @property
    def truth(self):
        if self._truth is None:
            z = np.load(self._d / self.raw["files"]["truth"])
            self._truth = {k: z[k].astype(np.float64) for k in ("U", "X", "u")}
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
    pred = net_u(p, T["X"])
    if not np.all(np.isfinite(pred)):
        raise ValueError("candidate produced non-finite outputs")
    err2 = (pred - T["u"]) ** 2
    ref2 = T["u"] ** 2
    e = float(np.sqrt(err2.sum() / ref2.sum()))
    ci = C.boot_ratio_ci(err2, ref2)
    e_ref = float(inst.meta["reference_rel_l2"])
    gate = KAPPA * e_ref
    score = float(np.clip(math.log(max(e, 1e-12)) / math.log(e_ref), 0.0, 1.0)) if e < 1 else 0.0
    return {"valid": True, "success": bool(e <= gate), "borderline": bool(ci[0] <= gate <= ci[1]), "score": score,
            "rel_l2": e, "rel_l2_ci95": ci, "gate": gate, "reference_rel_l2": e_ref, "kappa": KAPPA,
            "n_points": int(len(T["u"]))}


# ------------------------------------------------------------------------------------------------- forward
def parse_points(inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 points")
    pts = []
    for it in inputs:
        if (not isinstance(it, list) or len(it) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it)
                or not all(0.0 <= float(v) <= 1.0 for v in it)):
            raise ValueError("each input must be a point [x, y] with 0 <= x, y <= 1")
        pts.append([float(it[0]), float(it[1])])
    return np.asarray(pts)


def count_inputs(inst, inputs):
    return len(parse_points(inputs))


def forward(inst, model, inputs, params=None):
    X = parse_points(inputs)
    if model == "solution":
        u, ux, uy = eval_sine(inst.truth["U"], X[:, 0], X[:, 1], grad=True)
        return {"u": [round(float(v), 10) for v in u], "u_x": [round(float(v), 8) for v in ux],
                "u_y": [round(float(v), 8) for v in uy]}
    if model == "candidate":
        p = C.check_params(params, SHAPES)
        u = net_u(p, X)
        return {"u": [round(float(v), 10) if np.isfinite(v) else None for v in u]}
    raise ValueError(f"unknown model {model}")


# ------------------------------------------------------------------------------------------------- public
def describe(inst):
    e_ref = inst.meta.get("reference_rel_l2")
    gate_txt = (f"For THIS instance the reference error is e_ref = {e_ref:.6f}, so the gate is rel_L2 <= {KAPPA * e_ref:.6f}. "
                if e_ref is not None else "")
    return (
        "TASK (construct a PDE-solving network from its specification; there is no trained source network). "
        "Boundary-value problem (steady advection-diffusion-reaction) on the unit square Omega=(0,1)^2:  "
        "-div( k(x,y) grad u ) + b(x,y) . grad u + c(x,y) u = f(x,y) in Omega, "
        "u = 0 on the boundary of Omega, where " + LAW + " The public source arrays are exactly these coefficients: "
        "k_centers [5,2], k_widths [5], k_amps [5], f_centers [5,2], f_widths [5], f_amps [5], c0 [1], omega [1]. "
        "u is the unique weak solution (H^1_0) of this problem. "
        f"NETWORK to construct (all {N_PARAMS} weights): N(x,y) = W3 @ tanh(W2 @ tanh(W1 @ [x;y] + b1) + b2) + b3 with "
        "W1 [48,2], b1 [48], W2 [48,48], b2 [48], W3 [1,48], b3 [1] (raw coordinates x,y in [0,1] are the input); the "
        "network's solution is u_net(x,y) = x(1-x)y(1-y) * N(x,y), which vanishes on the boundary by construction. "
        "GRADING: u is computed by the grader with a spectral Galerkin method (64x64 sine modes, 160-point "
        "Gauss-Legendre quadrature per axis; relative accuracy ~5e-5). On 8,192 private points drawn "
        "uniformly from (0,1)^2 (never served by forward), rel_L2 = ||u_net - u||_2 / ||u||_2 over those points. "
        f"GATE: PASS iff rel_L2 <= {KAPPA} x e_ref, where e_ref is the rel_L2 that the task authors' reusable "
        "reference recipe (written in the same recipe language; it solves the PDE inside the recipe and then fits the "
        "network) obtains on the same instance. " + gate_txt +
        "A bootstrap 95% CI (over the grading points) straddling the gate is 'borderline' and does not count as a "
        "primary pass. For scale: the zero network scores rel_L2 = 1; fixed random tanh features with a least-squares "
        "output layer are 5-20x above the gate, and short fits (<= 20 Gauss-Newton or <= 40 Adam steps) typically land "
        "0.8-3x the gate. "
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (new coefficients drawn from the law below; "
        "each with its own e_ref; >= 80% of the instances where the reference passes must pass) and on a wrong-source "
        "control (another instance's coefficient arrays fed to your recipe must NOT pass this instance). " + DRAW +
        " Numeric constants valid for every instance are fine; numbers fitted to this instance will not transfer.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {
            "solution": "the grader's spectral solution u(x,y) of this instance's PDE, with its gradient (u_x, u_y)",
            "candidate": "u_net(x,y) = x(1-x)y(1-y)*N(x,y) for the MLP built by your recipe",
        },
        "input_protocol": ("forward inputs = list of 1..8 points [x, y] with 0 <= x, y <= 1; ONE point = ONE unit per "
                           "model. Returns, per model, {\"u\": [...]} (solution also returns \"u_x\", \"u_y\")."),
        "models": ["solution"],
        "parameter_counts": {"target_network": N_PARAMS},
        "pde": "-div(k grad u) + b.grad u + c u = f on (0,1)^2, u = 0 on the boundary, b = omega*(-(y-1/2), x-1/2)",
        "network": "u_net = x(1-x)y(1-y) * (W3 tanh(W2 tanh(W1 [x;y] + b1) + b2) + b3), widths 2-48-48-1",
        "success_criteria": {"metric": "rel_L2 on 8192 private uniform points", "gate": f"rel_L2 <= {KAPPA} * e_ref",
                             "kappa": KAPPA, "e_ref_this_instance": inst.meta.get("reference_rel_l2"),
                             "gate_this_instance": (KAPPA * inst.meta["reference_rel_l2"]) if inst.meta.get("reference_rel_l2") else None,
                             "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True},
    }


# ----------------------------------------------------------------------------------------------- baselines
def _fit_set(inst, n=2048):
    """2,048 law samples (uniform points) with their exact solution values: what a short fit may use."""
    g = np.random.default_rng(C.derive_seed(CELL, "baseline-fit", inst.meta["seed"]))
    X = g.uniform(0, 1, (n, 2))
    return X, eval_sine(inst.truth["U"], X[:, 0], X[:, 1])[:, None]


BASE_INITS = [(7, 4.0, 1.0), (8, 4.0, 1.0), (10, 6.0, 1.0), (11, 3.0, 1.0), (12, 8.0, 1.0), (13, 6.0, 0.5)]


def baselines(inst):
    X, Y = _fit_set(inst)
    bw = bfac(X)
    sc = float(np.sqrt(np.mean(Y ** 2)))
    T = inst.truth
    err = lambda th, w: rel_l2(net_u(C.th_to_params(th, w, 2, H, sc), T["X"]), T["u"])
    out = {"zero_network": {k: np.zeros(v) for k, v in SHAPES.items()}}
    best = None
    for isd, s1, s2 in BASE_INITS:            # closed form: random tanh features + least-squares output layer
        th = C.random_theta(H, 2, isd, s1, s2, 0.0, 1.0)
        w = C.ls_readout(th, X, Y / sc, bw, 2, H)
        e = err(th, w)
        if best is None or e < best[0]:
            best = (e, th, w)
    out["closed_form_random_features_ls_best_of_6"] = C.th_to_params(best[1], best[2], 2, H, sc)
    th_b = best[1]
    cands = []
    for lr in (1e-3, 3e-3, 1e-2):              # short fit: <= 40 full-batch Adam steps (read-out re-solved each step)
        th, w = C.adam_varpro(th_b.copy(), X, Y / sc, bw, 2, H, 40, lr)
        cands.append((err(th, w), th, w))
    e, th, w = min(cands, key=lambda c: c[0])
    out["short_fit_adam40_varpro"] = C.th_to_params(th, w, 2, H, sc)
    cands = []
    for rot in (True, False):                  # short fit: 20 Gauss-Newton (LM) steps, in-language size (768 samples/step)
        th, w = C.gn_subset(th_b.copy(), X, Y / sc, bw, 2, H, 20, 768, rot)
        cands.append((err(th, w), th, w))
    e, th, w = min(cands, key=lambda c: c[0])
    out["short_fit_gn20_dual768"] = C.th_to_params(th, w, 2, H, sc)
    # the reference optimiser itself, stopped after 20 steps (same in-recipe targets)
    i = np.arange(REF_M)
    Xl = np.stack([(i + 0.5) / REF_M, ((i * REF_G) % REF_M + 0.5) / REF_M], 1)
    Yl = eval_sine(T["U"], Xl[:, 0], Xl[:, 1])[:, None]
    scl = float(np.sqrt(np.mean(Yl ** 2)))
    th0 = C.random_theta(H, 2, REF_INIT["seed"], REF_INIT["s1"], REF_INIT["s2"], 0.0, 1.0)
    th, w, _ = C.kfac_numpy(th0, Xl, Yl / scl, bfac(Xl), H, 2, 20, 0.0, gam=REF_GAM)
    out["short_fit_kfac20_reference_optimiser"] = C.th_to_params(th, w, 2, H, scl)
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
                            "reference": {"galerkin_modes": REF_N, "quadrature": REF_Q, "collocation": REF_M,
                                          "kfac_steps": REF_STEPS, "pi_damping_gamma": REF_GAM, "init": REF_INIT},
                            "reference_rel_l2": [primary["meta"]["reference_rel_l2"]] + [f["meta"]["reference_rel_l2"] for f in fresh]}}


def calibrate(seeds, workdir, log=print):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows = []
    insts = []
    for sd in seeds:
        raw = make_instance(f"calib{sd}", C.derive_seed(CELL, "calib", sd), workdir, True, log)
        inst = Inst(raw, workdir)
        ref = evaluate(inst, inst.reference())
        bl = {}
        for name, P in baselines(inst).items():
            r = evaluate(inst, P)
            bl[name] = {k: r[k] for k in ("success", "borderline", "rel_l2")}
            bl[name]["ratio_to_gate"] = r["rel_l2"] / r["gate"]
        row = {"seed": sd, "instance_seed": raw["meta"]["seed"], "reference": {k: ref[k] for k in ("success", "borderline", "rel_l2", "rel_l2_ci95", "gate")},
               "baselines": bl, "min_baseline_ratio_to_gate": min(v["ratio_to_gate"] for v in bl.values()),
               "build_seconds": raw["meta"]["build_seconds"]}
        log(json.dumps(C_plain(row)))
        rows.append(row)
        insts.append((inst, raw))
    for i, (inst, raw) in enumerate(insts):     # wrong-source: reference recipe on another instance's coefficients
        j = (i + 1) % len(insts)
        r = evaluate(inst, run_recipe(reference_recipe(), insts[j][0].P))
        rows[i]["wrong_source_rel_l2"] = r["rel_l2"]
        rows[i]["wrong_source_success"] = r["success"]
    summary = {"cell": CELL, "kappa": KAPPA, "rows": rows,
               "reference_pass": sum(r["reference"]["success"] and not r["reference"]["borderline"] for r in rows),
               "baseline_pass_any": sum(any(v["success"] for v in r["baselines"].values()) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(C_plain(summary), indent=1))
    return summary


def C_plain(x):
    from weight_hunt.harbor.common import plain
    return plain(x)
