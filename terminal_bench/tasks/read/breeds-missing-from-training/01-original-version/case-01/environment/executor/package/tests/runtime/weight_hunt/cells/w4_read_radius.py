"""Cell w4_read_radius (web4, READ): exact minimal L-infinity adversarial radius of a trained ReLU classifier.

Source: a ReLU MLP 16-32-32-5 trained (Adam, cross-entropy) on x ~ N(0, I_16) labelled by a hidden random teacher, plus
16 public hard query points (correctly classified test draws where a one-step FGSM search is least accurate). The solver emits, for every query point, the smallest
L-infinity perturbation radius that changes the predicted class and a witness input. Ground truth: exact per-target
MILP (big-M ReLU encoding with CROWN-style bounds, HiGHS via scipy, relative gap 1e-4), computed offline at build time.
Pass: every witness flips the class, lies within the claimed radius, and every radius is within 3% of the MILP optimum.
Reference (reusable recipe): per-target FGSM line search, multi-restart FAB-inf iterations, per-target continuation
search with many-start projected sign-gradient ascent (perturbed-vertex restarts) and a greedy sign-flip line-search
polish, all unrolled. Baselines (FGSM line search, DeepFool, short FAB, short PGD bisection, sign-flip local search,
random sign directions) fail.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_read_common as U

CELL = "w4_read_radius"
OPERATION = "read"
DOMAIN = "synthetic"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
SUMMARY = ("Read the exact minimal L-infinity adversarial radius (with a witness) of a trained 16-32-32-5 ReLU classifier "
           "at 16 query points; graded against exact MILP radii (each within 3%).")
INTRO = ("You are given a small trained ReLU classifier (weights) and 16 query inputs. Write a reusable recipe that "
         "outputs, for every query, the smallest L-infinity perturbation radius that changes the predicted class, "
         "together with a witness input of a different class at that distance; it is graded against exact "
         "mixed-integer-programming radii (each within 3%), on 10 fresh networks and on a wrong-source control.")

D, H, C, Q = 16, 32, 5, 16
NT_TEACH = 24
GATE_REL = 0.03
BORDER = 0.001
SRC_NAMES = ["W1", "b1", "W2", "b2", "W3", "b3", "X"]
SOL_SHAPES = {"radius": (Q,), "witness": (Q, D)}
N_PARAMS = D * H + H + H * H + H + H * C + C            # 1,765
TRAIN = dict(n=30000, n_train=25000, steps=4000, bs=256, lr=2e-3)
MILP = dict(time_limit=60.0, gap=1e-4, n_candidates=64)
REF_CFG = dict(R1=8, I1=12, rounds=12, steps=10, R=64, step0=0.15, polish_iters=2, NT=24, flip_p=0.12)


# ------------------------------------------------------------------------------------------------ network
def logits(P, X):
    X = np.asarray(X, np.float64)
    h1 = np.maximum(X @ P["W1"].T + P["b1"], 0.0)
    h2 = np.maximum(h1 @ P["W2"].T + P["b2"], 0.0)
    return h2 @ P["W3"].T + P["b3"]


def predicted(P, X):
    return np.argmax(logits(P, X), axis=1)


def margin_grad(P, Z, V):
    """margin = V . logits(Z) per row and its input gradient. Z (B,D), V (B,C)."""
    a1 = Z @ P["W1"].T + P["b1"]
    m1 = a1 > 0
    a2 = np.maximum(a1, 0) @ P["W2"].T + P["b2"]
    m2 = a2 > 0
    lg = np.maximum(a2, 0) @ P["W3"].T + P["b3"]
    mar = np.sum(lg * V, axis=1)
    g = (((V @ P["W3"]) * m2) @ P["W2"] * m1) @ P["W1"]
    return mar, g, lg


def flips(P, Z, y):
    lg = logits(P, Z)
    own = lg[np.arange(len(Z)), y]
    lg2 = lg.copy()
    lg2[np.arange(len(Z)), y] = -np.inf
    return lg2.max(1) > own


# ------------------------------------------------------------------------------------------------ law + training
def teacher(seed):
    r = np.random.default_rng(U.derive_seed(CELL, "teacher", seed))
    return {"A": r.standard_normal((NT_TEACH, D)) / math.sqrt(D), "a": 0.5 * r.standard_normal(NT_TEACH),
            "B": r.standard_normal((C, NT_TEACH))}


def teacher_label(T, X):
    return np.argmax(np.maximum(X @ T["A"].T + T["a"], 0) @ T["B"].T, axis=1)


def train_network(seed, log=print):
    torch = U.torch_threads(2)
    T = teacher(seed)
    r = np.random.default_rng(U.derive_seed(CELL, "data", seed))
    X = r.standard_normal((TRAIN["n"], D))
    Y = teacher_label(T, X)
    torch.manual_seed(U.derive_seed(CELL, "init", seed))
    net = torch.nn.Sequential(torch.nn.Linear(D, H), torch.nn.ReLU(), torch.nn.Linear(H, H), torch.nn.ReLU(),
                              torch.nn.Linear(H, C))
    opt = torch.optim.Adam(net.parameters(), lr=TRAIN["lr"])
    n_tr = TRAIN["n_train"]
    Xt = torch.tensor(X[:n_tr], dtype=torch.float32)
    Yt = torch.tensor(Y[:n_tr])
    g = torch.Generator().manual_seed(U.derive_seed(CELL, "batches", seed))
    for it in range(TRAIN["steps"]):
        idx = torch.randint(0, n_tr, (TRAIN["bs"],), generator=g)
        loss = torch.nn.functional.cross_entropy(net(Xt[idx]), Yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    ws = [p.detach().numpy().astype(np.float64) for p in net.parameters()]
    P = dict(zip(["W1", "b1", "W2", "b2", "W3", "b3"], ws))
    acc = float((predicted(P, X[n_tr:]) == Y[n_tr:]).mean())
    return P, T, acc


# ------------------------------------------------------------------------------------------------ exact MILP (build time)
def crown_bounds(P, x, R):
    W1, b1, W2, b2 = P["W1"], P["b1"], P["W2"], P["b2"]
    z0 = W1 @ x + b1
    rad = np.abs(W1).sum(1) * R
    l1, u1 = z0 - rad, z0 + rad
    act = l1 >= 0
    ina = u1 <= 0
    un = ~(act | ina)
    s = np.where(un, u1 / np.where(un, u1 - l1, 1.0), act.astype(float))
    cu = np.where(un, -s * l1, 0.0)
    al = np.where(un, (u1 >= -l1).astype(float), act.astype(float))
    Wp, Wn = np.maximum(W2, 0), np.minimum(W2, 0)
    Au = Wp * s + Wn * al
    cU = Wp @ cu + Au @ z0 + b2
    Al = Wp * al + Wn * s
    cL = Wn @ cu + Al @ z0 + b2
    u2 = cU + R * np.abs(Au @ W1).sum(1)
    l2 = cL - R * np.abs(Al @ W1).sum(1)
    lo, hi = np.maximum(l1, 0), np.maximum(u1, 0)
    c, r = (lo + hi) / 2, (hi - lo) / 2
    l2i = W2 @ c + b2 - np.abs(W2) @ r
    u2i = W2 @ c + b2 + np.abs(W2) @ r
    return l1, u1, np.maximum(l2, l2i), np.minimum(u2, u2i)


def milp_target(P, x, y, j, R, bnds, time_limit, gap):
    """min ||d||_inf s.t. logit_j(x+d) >= logit_y(x+d), ||d||_inf <= R. Big-M ReLU encoding. Returns (r, status, nbin)."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import coo_matrix
    W1, b1, W2, b2, W3, b3 = (P[k] for k in ("W1", "b1", "W2", "b2", "W3", "b3"))
    l1, u1, l2, u2 = bnds
    H1, H2 = W1.shape[0], W2.shape[0]
    it, idd = 0, 1
    ih1 = 1 + D
    ia1 = ih1 + H1
    ih2 = ia1 + H1
    ia2 = ih2 + H2
    nv = ia2 + H2
    rr, cc, vv, lo, hi = [], [], [], [], []

    def add(idx, coef, a, b):
        row = len(lo)
        rr.extend([row] * len(idx)); cc.extend(idx); vv.extend(coef); lo.append(a); hi.append(b)

    lb = np.full(nv, -np.inf)
    ub = np.full(nv, np.inf)
    integ = np.zeros(nv)
    lb[it], ub[it] = 0.0, R
    lb[idd:idd + D], ub[idd:idd + D] = -R, R
    for i in range(D):
        add([idd + i, it], [1.0, -1.0], -np.inf, 0.0)
        add([idd + i, it], [-1.0, -1.0], -np.inf, 0.0)

    def relu(ih, ia, k, idx, coef, z0, l, u):
        if u <= 0:
            lb[ih + k] = ub[ih + k] = 0.0
            lb[ia + k] = ub[ia + k] = 0.0
        elif l >= 0:
            add(idx + [ih + k], coef + [-1.0], -z0, -z0)
            lb[ih + k], ub[ih + k] = l, u
            lb[ia + k] = ub[ia + k] = 1.0
        else:
            lb[ih + k], ub[ih + k] = 0.0, u
            lb[ia + k], ub[ia + k] = 0.0, 1.0
            integ[ia + k] = 1
            add(idx + [ih + k], coef + [-1.0], -np.inf, -z0)                              # h >= z
            add(idx + [ih + k, ia + k], [-c for c in coef] + [1.0, -l], -np.inf, -l + z0)  # h <= z - l(1-a)
            add([ih + k, ia + k], [1.0, -u], -np.inf, 0.0)                                 # h <= u a

    z0 = W1 @ x + b1
    for k in range(H1):
        relu(ih1, ia1, k, list(range(idd, idd + D)), list(W1[k]), z0[k], l1[k], u1[k])
    for k in range(H2):
        relu(ih2, ia2, k, list(range(ih1, ih1 + H1)), list(W2[k]), b2[k], l2[k], u2[k])
    add(list(range(ih2, ih2 + H2)), list(W3[j] - W3[y]), -(b3[j] - b3[y]), np.inf)
    A = coo_matrix((vv, (rr, cc)), shape=(len(lo), nv)).tocsr()
    cobj = np.zeros(nv)
    cobj[it] = 1.0
    res = milp(cobj, integrality=integ, bounds=Bounds(lb, ub), constraints=LinearConstraint(A, np.array(lo), np.array(hi)),
               options={"mip_rel_gap": gap, "time_limit": time_limit, "presolve": True})
    nbin = int(integ.sum())
    if res.status == 0 and res.x is not None:
        return float(res.x[it]), 0, nbin
    return (np.inf if res.status == 2 else None), int(res.status), nbin


def exact_radius(P, x, ub):
    """Exact min L-inf radius (all targets) inside the box ||d|| <= ub (an attack upper bound). None if not certified."""
    y = int(predicted(P, x[None])[0])
    R = float(ub) * (1 + 1e-6) + 1e-9
    bnds = crown_bounds(P, x, R)
    best, per, nb = np.inf, {}, 0
    for j in range(C):
        if j == y:
            continue
        Rj = min(R, best * (1 + 1e-6) + 1e-9) if np.isfinite(best) else R
        r, st, nbin = milp_target(P, x, y, j, Rj, bnds, MILP["time_limit"], MILP["gap"])
        nb = max(nb, nbin)
        if r is None:
            return None, {"status": st, "target": j, "binaries": nbin}
        per[j] = r
        best = min(best, r)
    if not np.isfinite(best):
        return None, {"status": "no_solution", "binaries": nb}
    return best, {"per_target": {int(k): (None if not np.isfinite(v) else float(v)) for k, v in per.items()},
                  "binaries": nb, "y": y}


# ------------------------------------------------------------------------------------------------ numpy attacks (baselines)
def _expand(P, Xq):
    y = predicted(P, Xq)
    rows = [(q, j) for q in range(len(Xq)) for j in range(C) if j != y[q]]
    qi = np.array([r[0] for r in rows])
    ji = np.array([r[1] for r in rows])
    V = np.zeros((len(rows), C))
    V[np.arange(len(rows)), ji] = 1.0
    V[np.arange(len(rows)), y[qi]] -= 1.0
    return Xq[qi], y[qi], V, qi, y


def _reduce(Xq, qi, dist, Z):
    """Per-query best (smallest-distance) adversarial point; witness = query itself when nothing was found."""
    rad = np.full(len(Xq), 0.0)
    wit = Xq.copy()
    best = np.full(len(Xq), np.inf)
    for i in range(len(qi)):
        if dist[i] < best[qi[i]]:
            best[qi[i]] = dist[i]
            wit[qi[i]] = Z[i]
    rad = np.where(np.isfinite(best), np.abs(wit - Xq).max(1), 0.0)
    return {"radius": rad, "witness": wit}


def _line_search(P, x, y, S, tmax=6.0, n=64, iters=40):
    ts = tmax * (np.arange(1, n + 1) / n) ** 2
    hit = np.full(len(x), np.inf)
    for t in ts[::-1]:
        hit = np.where(flips(P, x + t * S, y), t, hit)
    lo = np.zeros(len(x))
    hi = np.where(np.isfinite(hit), hit, tmax)
    for _ in range(iters):
        mid = (lo + hi) / 2
        a = flips(P, x + mid[:, None] * S, y)
        hi = np.where(a, mid, hi)
        lo = np.where(a, lo, mid)
    return np.where(np.isfinite(hit), hi, np.inf)


def bl_fgsm(P, Xq):
    x, y, V, qi, _ = _expand(P, Xq)
    _, g, _ = margin_grad(P, x, V)
    S = np.where(g > 0, 1.0, -1.0)
    t = _line_search(P, x, y, S)
    return _reduce(Xq, qi, t, x + np.where(np.isfinite(t), t, 0)[:, None] * S)


def bl_deepfool(P, Xq, iters=20, overshoot=1.02):
    x, y, V, qi, _ = _expand(P, Xq)
    best = np.full(len(x), np.inf)
    bz = x.copy()
    z = x.copy()
    for _ in range(iters):
        mar, g, _ = margin_grad(P, z, V)
        n1 = np.abs(g).sum(1) + 1e-12
        phi = mar + ((x - z) * g).sum(1)
        z = x + (np.maximum(-phi, 0) / n1 * overshoot)[:, None] * np.where(g > 0, 1.0, -1.0)
        a = flips(P, z, y)
        d = np.abs(z - x).max(1)
        u = a & (d < best)
        best = np.where(u, d, best)
        bz = np.where(u[:, None], z, bz)
    return _reduce(Xq, qi, best, bz)


def bl_fab(P, Xq, iters=20, restarts=1, seed=0, eta=1.05, alpha_max=0.1, beta=0.9):
    x, y, V, qi, _ = _expand(P, Xq)
    rng = np.random.default_rng(seed)
    best = np.full(len(x), np.inf)
    bz = x.copy()
    for r in range(restarts):
        sc = np.where(np.isfinite(best), best, 0.3)
        z = x.copy() if r == 0 else x + rng.uniform(-1, 1, x.shape) * 0.5 * sc[:, None]
        for _ in range(iters):
            mar, g, _ = margin_grad(P, z, V)
            n1 = np.abs(g).sum(1) + 1e-12
            sg = np.where(g > 0, 1.0, -1.0)
            dz = np.maximum(-mar, 0) / n1
            dx = np.maximum(-(mar + ((x - z) * g).sum(1)), 0) / n1
            al = np.minimum(dz / (dz + dx + 1e-12), alpha_max)[:, None]
            z = (1 - al) * (z + eta * dz[:, None] * sg) + al * (x + eta * dx[:, None] * sg)
            a = flips(P, z, y)
            d = np.abs(z - x).max(1)
            u = a & (d < best)
            best = np.where(u, d, best)
            bz = np.where(u[:, None], z, bz)
            z = np.where(a[:, None], (1 - beta) * x + beta * z, z)
    return _reduce(Xq, qi, best, bz)


def bl_pgd_bisection(P, Xq, rounds=8, steps=5, seed=0):
    """Short PGD: bisection on eps in [0, FGSM radius], 5 sign-gradient steps per round (40 steps), 1 start."""
    fg = bl_fgsm(P, Xq)
    y = predicted(P, Xq)
    hi = np.where(fg["radius"] > 0, fg["radius"], 1.0)
    lo = np.zeros(len(Xq))
    wit = fg["witness"].copy()
    rng = np.random.default_rng(seed)
    for _ in range(rounds):
        e = (lo + hi) / 2
        z = Xq + rng.uniform(-1, 1, Xq.shape) * e[:, None] * 0.5
        found = np.zeros(len(Xq), bool)
        fz = z.copy()
        for st in range(steps):
            lg = logits(P, z)
            l2 = lg.copy()
            l2[np.arange(len(z)), y] = -np.inf
            jj = np.argmax(l2, 1)
            V = np.zeros_like(lg)
            V[np.arange(len(z)), jj] = 1
            V[np.arange(len(z)), y] -= 1
            mar, g, _ = margin_grad(P, z, V)
            a = mar > 0
            fz = np.where((a & ~found)[:, None], z, fz)
            found |= a
            z = np.clip(z + (0.25 * e)[:, None] * np.where(g > 0, 1.0, -1.0), Xq - e[:, None], Xq + e[:, None])
        a = flips(P, z, y)
        fz = np.where((a & ~found)[:, None], z, fz)
        found |= a
        wit = np.where(found[:, None], fz, wit)
        hi = np.where(found, np.abs(fz - Xq).max(1), hi)
        lo = np.where(found, lo, e)
    return {"radius": np.abs(wit - Xq).max(1), "witness": wit}


def bl_sign_flips(P, Xq):
    """FGSM sign pattern per target and all 16 single-coordinate flips of it, each with a line search."""
    x, y, V, qi, _ = _expand(P, Xq)
    _, g, _ = margin_grad(P, x, V)
    S0 = np.where(g > 0, 1.0, -1.0)
    best = np.full(len(x), np.inf)
    bz = x.copy()
    for i in range(-1, D):
        S = S0.copy()
        if i >= 0:
            S[:, i] *= -1
        t = _line_search(P, x, y, S, iters=30)
        u = t < best
        best = np.where(u, t, best)
        bz = np.where(u[:, None], x + np.where(np.isfinite(t), t, 0)[:, None] * S, bz)
    return _reduce(Xq, qi, best, bz)


def bl_random_signs(P, Xq, n_dir=4096, seed=0):
    """Sampling route: 4096 random sign directions per query, line search each, keep the best."""
    rng = np.random.default_rng(seed)
    y = predicted(P, Xq)
    best = np.full(len(Xq), np.inf)
    wit = Xq.copy()
    for c in range(0, n_dir, 512):
        S = np.where(rng.uniform(size=(len(Xq), 512, D)) < 0.5, -1.0, 1.0).reshape(-1, D)
        x = np.repeat(Xq, 512, 0)
        yy = np.repeat(y, 512)
        t = _line_search(P, x, yy, S, n=32, iters=25).reshape(len(Xq), 512)
        k = np.argmin(t, 1)
        tb = t[np.arange(len(Xq)), k]
        u = tb < best
        best = np.where(u, tb, best)
        wit = np.where(u[:, None], Xq + np.where(np.isfinite(tb), tb, 0)[:, None] * S.reshape(len(Xq), 512, D)[np.arange(len(Xq)), k], wit)
    return {"radius": np.abs(wit - Xq).max(1), "witness": wit}


# ------------------------------------------------------------------------------------------------ recipe (reference + baseline variants)
def build_recipe(R1=8, I1=20, rounds=10, steps=12, R=24, step0=0.15, polish_iters=2, NT=24, flip_p=0.12,
                 eta=1.05, alpha_max=0.1, beta=0.9):
    """weight-transfer-v1 recipe. Stages: 0 per-target FGSM line search; 1 FAB-inf (I1 iterations, R1 starts);
    2 per-target continuation search with R-start projected sign-gradient ascent (rounds x steps); 3 greedy sign-flip
    line-search polish; final per-query minimum over targets. Reads only source[...]; valid for every instance."""
    rb = U.RecipeBuilder()
    L = rb.let
    fnum = U.fnum
    QC = Q * C
    L("W1t", "np.transpose(source['W1'])"); L("W2t", "np.transpose(source['W2'])"); L("W3t", "np.transpose(source['W3'])")
    L("b1r", "np.reshape(source['b1'],(1,-1))"); L("b2r", "np.reshape(source['b2'],(1,-1))"); L("b3r", "np.reshape(source['b3'],(1,-1))")
    L("X", "source['X']")
    fw = lambda z: f"(np.maximum(np.maximum({z}@W1t+b1r,0)@W2t+b2r,0)@W3t+b3r)"
    grad = lambda A, Bv, V: (f"((((({V})@source['W3'])*np.where({Bv}>0,1.0,0.0))@source['W2'])"
                             f"*np.where({A}>0,1.0,0.0))@source['W1']")
    L("L0", fw("X"))
    L("Y", "np.where(L0>=np.max(L0,axis=1,keepdims=True),1.0,0.0)")
    L("XC", f"np.repeat(X,{C},axis=0)"); L("YC", f"np.repeat(Y,{C},axis=0)"); L("TC", f"np.tile(np.eye({C}),({Q},1))")
    L("VC", "TC-YC")
    L("valC", "1.0-np.sum(TC*YC,axis=1)")                      # 0 for the degenerate target j = predicted class
    # ---- stage 0: FGSM direction per target + two-level line search
    L("A00", "XC@W1t+b1r"); L("B00", "np.maximum(A00,0)@W2t+b2r")
    L("S0", f"np.where({grad('A00', 'B00', 'VC')}>0,1.0,-1.0)")
    NG = 48
    L("tg", f"0.002*np.exp(np.arange({NG})*{fnum(math.log(2000.0) / (NG - 1))})")
    L("P0", f"np.reshape(np.reshape(XC,(-1,1,{D}))+np.reshape(tg,(1,-1,1))*np.reshape(S0,(-1,1,{D})),(-1,{D}))")
    L("M0", f"np.reshape(np.sum({fw('P0')}*np.repeat(VC,{NG},axis=0),axis=1),(-1,{NG}))")
    L("t0", "np.min(np.where(M0>0,np.reshape(tg,(1,-1)),1000.0),axis=1)")
    L("tl0", f"t0/{fnum(math.exp(math.log(2000.0) / (NG - 1)))}")
    L("tf", f"np.reshape(tl0,(-1,1))+np.reshape(np.minimum(t0,4.0)-tl0,(-1,1))*np.reshape(np.arange(1,{NG + 1})/{NG},(1,-1))")
    L("P1", f"np.reshape(np.reshape(XC,(-1,1,{D}))+np.reshape(tf,(-1,{NG},1))*np.reshape(S0,(-1,1,{D})),(-1,{D}))")
    L("M1", f"np.reshape(np.sum({fw('P1')}*np.repeat(VC,{NG},axis=0),axis=1),(-1,{NG}))")
    L("t1", "np.min(np.where(M1>0,tf,1000.0),axis=1)")
    L("h0", "np.where((t1<999.0)*(valC>0),t1,1000.0)")
    L("w0", "XC+np.reshape(np.where(h0<999.0,h0,0.0),(-1,1))*S0")
    hcur, wcur = "h0", "w0"
    # ---- stage 1: FAB-inf per (query, target, start)
    if I1 > 0:
        B1 = QC * R1
        L("XB", f"np.repeat(XC,{R1},axis=0)"); L("YB", f"np.repeat(YC,{R1},axis=0)"); L("VB", f"np.repeat(VC,{R1},axis=0)")
        L("valB", f"np.repeat(valC,{R1})")
        L("scB", f"np.reshape(np.repeat(np.minimum(h0,2.0),{R1}),(-1,1))")
        L("rmask", f"np.reshape(np.tile(np.concatenate([np.zeros(1),np.ones({R1 - 1})]),{QC}),(-1,1))")
        L("RU1", f"np.reshape((np.sin(np.arange({B1 * D})*12.9898+78.233)*43758.5453)%1.0,({B1},{D}))*2.0-1.0")
        L("S_0", f"[XB+0.5*rmask*scB*RU1,np.full(({B1},),1000.0),XB]")
        for k in range(I1):
            z = f"S_{k}[0]"
            L(f"FAB{k}", f"[{z}@W1t+b1r,np.maximum({z}@W1t+b1r,0)@W2t+b2r]")
            A, Bv = f"FAB{k}[0]", f"FAB{k}[1]"
            lg = f"(np.maximum({Bv},0)@W3t+b3r)"
            G = "(" + grad(A, Bv, "VB") + ")"
            mar = f"np.sum({lg}*VB,axis=1)"
            n1 = f"(np.sum(np.abs({G}),axis=1)+1e-12)"
            sg = f"np.where({G}>0,1.0,-1.0)"
            dz = f"(np.maximum(-{mar},0)/{n1})"
            dx = f"(np.maximum(-({mar}+np.sum((XB-{z})*{G},axis=1)),0)/{n1})"
            al = f"np.reshape(np.minimum({dz}/({dz}+{dx}+1e-12),{alpha_max}),(-1,1))"
            znew = f"((1.0-{al})*({z}+{eta}*np.reshape({dz},(-1,1))*{sg})+{al}*(XB+{eta}*np.reshape({dx},(-1,1))*{sg}))"
            adv = f"np.where({mar}>0,1.0,0.0)"
            dist = f"np.max(np.abs({z}-XB),axis=1)"
            upd = f"({adv}*valB*np.where({dist}<S_{k}[1],1.0,0.0))"
            L(f"S_{k + 1}", f"[np.where(np.reshape({adv},(-1,1))>0,{1.0 - beta}*XB+{beta}*{z},{znew}),"
                            f"np.where({upd}>0,{dist},S_{k}[1]),np.where(np.reshape({upd},(-1,1))>0,{z},S_{k}[2])]")
        fin = f"S_{I1}"
        L("bdF", f"np.reshape({fin}[1]+1e-12*np.arange({B1}),({QC},{R1}))")
        L("ohF", "np.where(bdF<=np.min(bdF,axis=1,keepdims=True),1.0,0.0)")
        L("wFb", f"np.sum(np.reshape(ohF,({QC},{R1},1))*np.reshape({fin}[2],({QC},{R1},{D})),axis=1)")
        L("hFb", "np.min(bdF,axis=1)")
        L("h1", f"np.minimum({hcur},hFb)")
        L("w1", f"np.where(np.reshape(hFb<{hcur},(-1,1)),wFb,{wcur})")
        hcur, wcur = "h1", "w1"
    # ---- stage 2: per-target continuation search with many-start projected sign-gradient ascent
    if rounds > 0:
        B2 = QC * R
        L("X2", f"np.repeat(XC,{R},axis=0)"); L("Y2", f"np.repeat(YC,{R},axis=0)"); L("V2", f"np.repeat(VC,{R},axis=0)")
        L("RU2", f"np.reshape((np.sin(np.arange({rounds * B2 * D})*78.233+12.9898)*43758.5453)%1.0,({rounds},{B2},{D}))*2.0-1.0")
        L("m0", f"np.reshape(np.tile(np.concatenate([np.ones(1),np.zeros({R - 1})]),{QC}),(-1,1))")
        L("m1", f"np.reshape(np.tile(np.concatenate([np.zeros(1),np.ones(1),np.zeros({R - 2})]),{QC}),(-1,1))")
        L("mr", "1.0-m0-m1")
        L("mh", f"np.reshape(np.tile(np.where(np.arange({R})%2>0,1.0,0.0),{QC}),(-1,1))")
        L("BR_0", f"[np.full(({QC},),{step0}),{hcur},{wcur}]")             # step, best radius, best witness
        for rd in range(rounds):
            br = f"BR_{rd}"
            L(f"ep{rd}", f"np.minimum({br}[1]*(1.0-{br}[0]),4.0)")
            E = f"e{rd}"
            L(E, f"np.reshape(np.repeat(ep{rd},{R}),(-1,1))")
            L(f"wd{rd}", f"np.repeat({br}[2]-XC,{R},axis=0)")
            nwd = f"np.reshape(np.max(np.abs(wd{rd}),axis=1),(-1,1))+1e-12"
            sgw = f"np.where(wd{rd}>0,1.0,-1.0)"
            pv = f"({sgw}*np.where(np.abs(RU2[{rd}])<{flip_p},-1.0,1.0))"
            z0 = f"(X2+m0*wd{rd}*{E}/({nwd})+m1*{sgw}*{E}+mr*mh*{pv}*{E}+mr*(1.0-mh)*RU2[{rd}]*{E})"
            L(f"P{rd}_0", f"[{z0},np.zeros(({B2},)),X2]")
            for st in range(steps):
                s_ = f"P{rd}_{st}"
                z = f"{s_}[0]"
                L(f"Q{rd}_{st}", f"[{z}@W1t+b1r,np.maximum({z}@W1t+b1r,0)@W2t+b2r]")
                A, Bv = f"Q{rd}_{st}[0]", f"Q{rd}_{st}[1]"
                lg = f"(np.maximum({Bv},0)@W3t+b3r)"
                adv = f"np.where(np.sum({lg}*V2,axis=1)>0,1.0,0.0)"
                a = 0.3 * (1 - st / steps) ** 2 + 0.005
                newf = f"({adv}*(1.0-{s_}[1]))"
                L(f"P{rd}_{st + 1}", f"[np.clip({z}+{fnum(a)}*{E}*np.where({grad(A, Bv, 'V2')}>0,1.0,-1.0),X2-{E},X2+{E}),"
                                     f"np.maximum({s_}[1],{adv}),np.where(np.reshape({newf},(-1,1))>0,{z},{s_}[2])]")
            fin2 = f"P{rd}_{steps}"
            L(f"LL{rd}", fw(f"{fin2}[0]"))
            advl = f"np.where(np.sum(LL{rd}*V2,axis=1)>0,1.0,0.0)"
            L(f"FF{rd}", f"[np.maximum({fin2}[1],{advl}),np.where(np.reshape({advl}*(1.0-{fin2}[1]),(-1,1))>0,{fin2}[0],{fin2}[2])]")
            ff = f"FF{rd}"
            L(f"dd{rd}", f"np.reshape(np.where({ff}[0]>0,np.max(np.abs({ff}[1]-X2),axis=1),1000.0)+1e-12*np.arange({B2}),({QC},{R}))")
            L(f"oh{rd}", f"np.where(dd{rd}<=np.min(dd{rd},axis=1,keepdims=True),1.0,0.0)")
            L(f"an{rd}", f"np.where(np.min(dd{rd},axis=1)<999.0,1.0,0.0)*valC")
            L(f"wn{rd}", f"np.sum(np.reshape(oh{rd},({QC},{R},1))*np.reshape({ff}[1],({QC},{R},{D})),axis=1)")
            L(f"BR_{rd + 1}", f"[np.where(an{rd}>0,np.minimum({br}[0]*1.5,0.2),{br}[0]*0.5),"
                              f"np.where(an{rd}>0,np.max(np.abs(wn{rd}-XC),axis=1),{br}[1]),"
                              f"np.where(np.reshape(an{rd},(-1,1))>0,wn{rd},{br}[2])]")
        L("h2", f"BR_{rounds}[1]"); L("w2", f"BR_{rounds}[2]")
        hcur, wcur = "h2", "w2"
    # ---- stage 3: greedy sign-flip polish per (query, target): line search along the witness sign pattern and its flips
    if polish_iters > 0:
        NS = D + 1
        L("FLIP", f"np.concatenate([np.ones((1,{D})),1.0-2.0*np.eye({D})],axis=0)")
        L("VCR", f"np.repeat(VC,{NS * (NT + 1)},axis=0)")
        L("WP_0", wcur)
        L("HP_0", hcur)
        for p in range(polish_iters):
            wp, hp = f"WP_{p}", f"HP_{p}"
            L(f"pr{p}", f"np.minimum({hp},4.0)")
            L(f"sp{p}", f"np.reshape(np.where({wp}-XC>0,1.0,-1.0),({QC},1,{D}))*np.reshape(FLIP,(1,{NS},{D}))")
            L(f"tt{p}", f"np.reshape(pr{p},(-1,1,1))*np.reshape(0.85+0.15*np.arange({NT + 1})/{NT},(1,1,-1))")
            L(f"PP{p}", f"np.reshape(np.reshape(XC,({QC},1,1,{D}))+np.reshape(tt{p},({QC},1,{NT + 1},1))*np.reshape(sp{p},({QC},{NS},1,{D})),(-1,{D}))")
            L(f"PD{p}", f"np.reshape(np.where(np.sum({fw(f'PP{p}')}*VCR,axis=1)>0,1.0,0.0),({QC},{NS},{NT + 1}))")
            L(f"pt{p}", f"np.min(np.where(PD{p}>0,tt{p},1000.0),axis=2)")
            L(f"pl{p}", f"np.maximum(pt{p}-0.15*np.reshape(pr{p},(-1,1))/{NT},0)")
            L(f"tu{p}", f"np.reshape(pl{p},({QC},{NS},1))+np.reshape(np.minimum(pt{p},4.0)-pl{p},({QC},{NS},1))*np.reshape(np.arange({NT + 1})/{NT},(1,1,-1))")
            L(f"PQ{p}", f"np.reshape(np.reshape(XC,({QC},1,1,{D}))+np.reshape(tu{p},({QC},{NS},{NT + 1},1))*np.reshape(sp{p},({QC},{NS},1,{D})),(-1,{D}))")
            L(f"PE{p}", f"np.reshape(np.where(np.sum({fw(f'PQ{p}')}*VCR,axis=1)>0,1.0,0.0),({QC},{NS},{NT + 1}))")
            L(f"pu{p}", f"np.min(np.where(PE{p}>0,tu{p},1000.0),axis=2)+1e-12*np.reshape(np.arange({NS}),(1,-1))")
            L(f"po{p}", f"np.where(pu{p}<=np.min(pu{p},axis=1,keepdims=True),1.0,0.0)")
            L(f"pb{p}", f"np.min(pu{p},axis=1)")
            L(f"ps{p}", f"np.sum(np.reshape(po{p},({QC},{NS},1))*sp{p},axis=1)")
            L(f"OK{p}", f"np.where(pb{p}<{hp},1.0,0.0)*valC")
            L(f"WP_{p + 1}", f"np.where(np.reshape(OK{p},(-1,1))>0,XC+np.reshape(np.minimum(pb{p},1000.0),(-1,1))*ps{p},{wp})")
            L(f"HP_{p + 1}", f"np.where(OK{p}>0,pb{p},{hp})")
        hcur, wcur = f"HP_{polish_iters}", f"WP_{polish_iters}"
    # ---- per query: best target
    L("hq", f"np.reshape({hcur}+1e-12*np.arange({QC}),({Q},{C}))")
    L("ohq", "np.where(hq<=np.min(hq,axis=1,keepdims=True),1.0,0.0)")
    L("Wf", f"np.sum(np.reshape(ohq,({Q},{C},1))*np.reshape({wcur},({Q},{C},{D})),axis=1)")
    return rb.recipe({"radius": "np.max(np.abs(Wf-X),axis=1)", "witness": "Wf"})


_RECIPE_CACHE = {}


def reference_recipe(inst=None):
    key = "ref"
    if key not in _RECIPE_CACHE:
        _RECIPE_CACHE[key] = build_recipe(**REF_CFG)
    return _RECIPE_CACHE[key]


def baseline_recipes():
    """Recipe versions of the shortcut baselines (for grade_recipe checks): all must fail."""
    return {"recipe_query_points_unchanged": {"format": "weight-transfer-v1", "let": [],
                                              "params": {"radius": "np.zeros(shapes['radius'])", "witness": "source['X']"}},
            "recipe_fgsm_line_search": build_recipe(I1=0, rounds=0, polish_iters=0),
            "recipe_short_fab20": build_recipe(R1=1, I1=20, rounds=0, polish_iters=0),
            "recipe_short_pgd40": build_recipe(I1=0, rounds=4, steps=10, R=2, polish_iters=0),
            "recipe_fgsm_plus_signflip_polish": build_recipe(I1=0, rounds=0, polish_iters=2)}


# ------------------------------------------------------------------------------------------------ instances
def make_instance(iid, seed, workdir, full=True, log=print):
    t0 = time.time()
    c0 = time.process_time()
    P, T, acc = train_network(seed, log)
    r = np.random.default_rng(U.derive_seed(CELL, "queries", seed))
    cand = r.standard_normal((MILP["n_candidates"], D))
    ok = predicted(P, cand) == teacher_label(T, cand)
    cand = cand[ok]
    # hard-query selection: rank by how much a per-target FGSM line search overestimates the radius relative to a
    # 60-iteration, 4-start FAB attack (least linear neighbourhoods first); these attacks also give the MILP boxes
    ub_f = bl_fgsm(P, cand)["radius"]
    fb = bl_fab(P, cand, iters=60, restarts=4, seed=U.derive_seed(CELL, "ubfab", seed))["radius"]
    ub = np.where(fb > 0, np.minimum(ub_f, fb), ub_f)
    order = np.argsort(-(ub_f / ub), kind="stable")
    cand, ub, hard = cand[order], ub[order], (ub_f / ub)[order]
    meta = {"seed": int(seed), "test_accuracy": acc, "train_seconds": round(time.time() - t0, 1)}
    if not full:                     # wrong-source donor: public arrays only
        Xq = cand[:Q]
        files = {"source": U.save_npz(workdir, f"{iid}/source.npz", {**P, "X": Xq})}
        meta["build_seconds"] = round(time.time() - t0, 1)
        return {"id": iid, "files": files, "meta": meta}
    keep, rad, info = [], [], []
    tm = time.time()
    for i in range(len(cand)):
        if len(keep) == Q:
            break
        rs, inf = exact_radius(P, cand[i], ub[i])
        if rs is None:
            log(f"[{iid}] candidate {i} skipped (MILP not certified: {inf})")
            continue
        keep.append(i)
        rad.append(rs)
        info.append(inf)
    if len(keep) < Q:
        raise RuntimeError(f"{iid}: only {len(keep)} certified query points")
    Xq = cand[keep]
    meta["milp_seconds"] = round(time.time() - tm, 1)
    meta["fgsm_over_fab_ratio"] = [float(round(v, 4)) for v in hard[keep]]
    meta["milp_binaries_max"] = int(max(i["binaries"] for i in info))
    meta["milp_per_target"] = [i["per_target"] for i in info]
    files = {"source": U.save_npz(workdir, f"{iid}/source.npz", {**P, "X": Xq}),
             "truth": U.save_npz(workdir, f"{iid}/truth.npz", {"radius": np.array(rad)})}
    tr = time.time()
    ref = U.run_recipe(reference_recipe(), {**P, "X": Xq}, SOL_SHAPES)
    meta["reference_recipe_seconds"] = round(time.time() - tr, 1)
    files["reference"] = U.save_npz(workdir, f"{iid}/reference.npz", ref)
    meta["reference_ratio"] = (np.asarray(ref["radius"]) / np.array(rad)).round(5).tolist()
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    log(f"[{iid}] acc={acc:.3f} milp={meta['milp_seconds']}s ref max ratio={max(meta['reference_ratio']):.4f} "
        f"total={meta['build_seconds']}s")
    return {"id": iid, "files": files, "meta": meta}


class Inst:
    def __init__(self, raw, workdir):
        self.raw = raw
        self.id = raw["id"]
        self.meta = raw["meta"]
        self._d = Path(workdir)
        z = U.load_npz(self._d, raw["files"]["source"])
        self.P = {k: z[k].astype(np.float64) for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
        self.X = z["X"].astype(np.float64)
        self._truth = None

    @property
    def truth(self):
        if self._truth is None:
            self._truth = U.load_npz(self._d, self.raw["files"]["truth"])["radius"].astype(np.float64)
        return self._truth

    def reference(self):
        z = U.load_npz(self._d, self.raw["files"]["reference"])
        return {k: z[k].astype(np.float64) for k in SOL_SHAPES}


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def source_arrays(inst):
    return {**{k: v.copy() for k, v in inst.P.items()}, "X": inst.X.copy()}


def solution_shapes(inst):
    return dict(SOL_SHAPES)


# ------------------------------------------------------------------------------------------------ grading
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


def evaluate(inst, params):
    p = check_params(params)
    rad, wit = p["radius"], p["witness"]
    X = inst.X
    y = predicted(inst.P, X)
    lg = logits(inst.P, wit)
    own = lg[np.arange(Q), y]
    other = np.where(np.eye(C)[y] > 0, -np.inf, lg).max(1)
    flipped = other > own
    dist = np.abs(wit - X).max(1)
    within_claim = dist <= rad * (1 + 1e-9) + 1e-12
    truth = inst.truth
    ratio = rad / truth
    close = ratio <= 1 + GATE_REL
    ok = flipped & within_claim & close
    success = bool(ok.all())
    borderline = bool(np.any(flipped & within_claim & (np.abs(ratio - (1 + GATE_REL)) <= BORDER)))
    return {"valid": True, "success": success, "borderline": borderline, "score": float(ok.mean()),
            "points_solved": int(ok.sum()), "points": Q, "witness_flips": int(flipped.sum()),
            "witness_within_claimed_radius": int(within_claim.sum()),
            "max_ratio_to_exact": float(np.max(ratio)) if (flipped & within_claim).all() else None,
            "mean_ratio_to_exact": float(np.mean(ratio)) if (flipped & within_claim).all() else None,
            "ratio_to_exact": [float(round(v, 6)) for v in ratio], "gate_ratio_max": 1 + GATE_REL,
            "reference_max_ratio": float(max(inst.meta.get("reference_ratio", [np.nan])))}


def reference_params(inst):
    return inst.reference()


def baselines(inst):
    P, X = inst.P, inst.X
    s = inst.meta["seed"]
    return {"query_points_unchanged": {"radius": np.zeros(Q), "witness": X.copy()},
            "fgsm_line_search": bl_fgsm(P, X),
            "deepfool_20_iterations": bl_deepfool(P, X),
            "short_fab_20_iterations_1_start": bl_fab(P, X, iters=20, restarts=1, seed=s),
            "short_pgd_bisection_40_steps": bl_pgd_bisection(P, X, seed=s),
            "fgsm_sign_flip_local_search": bl_sign_flips(P, X),
            "random_sign_directions_4096": bl_random_signs(P, X, seed=s)}


# ------------------------------------------------------------------------------------------------ forward / public
MAX_ABS = 100.0


def _parse(inputs, allow_points=True):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    out = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"query"} or type(it["query"]) is not int or not 0 <= it["query"] < Q:
                raise ValueError('a query reference must be {"query": q} with integer 0 <= q < 16')
            out.append(("q", it["query"]))
        elif isinstance(it, list) and allow_points:
            if len(it) != D or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
                raise ValueError("a point must be a list of 16 numbers")
            v = np.asarray(it, dtype=np.float64)
            if not np.all(np.isfinite(v)) or np.abs(v).max() > MAX_ABS:
                raise ValueError("point coordinates must be finite with |x_i| <= 100")
            out.append(("p", v))
        else:
            raise ValueError("each input is a list of 16 numbers or {\"query\": q}")
    return out


def count_inputs(inst, inputs):
    return len(_parse(inputs))


def forward(inst, model, inputs, params=None):
    items = _parse(inputs)
    if model == "source":
        pts = np.stack([inst.X[v] if k == "q" else v for k, v in items])
        lg = logits(inst.P, pts)
        return {"logits": [[float(round(x, 10)) for x in row] for row in lg],
                "predicted_class": [int(v) for v in np.argmax(lg, 1)]}
    if model == "candidate":
        p = check_params(params)
        if any(k != "q" for k, _ in items):
            raise ValueError('candidate inputs must be query references {"query": q}')
        out = []
        for _, q in items:
            w = p["witness"][q]
            lw = logits(inst.P, w[None])[0]
            out.append({"query": q, "witness_logits": [float(round(x, 10)) for x in lw],
                        "witness_predicted_class": int(np.argmax(lw)),
                        "query_predicted_class": int(predicted(inst.P, inst.X[q][None])[0]),
                        "witness_distance_linf": float(np.abs(w - inst.X[q]).max()), "claimed_radius": float(p["radius"][q])})
        return {"candidate": out}
    raise ValueError(f"unknown model {model}")


def describe():
    return (
        "TASK (READ a property of a trained network: exact robustness radius). The SOURCE is a ReLU classifier "
        f"f: R^16 -> R^5 in PyTorch layout, evaluated in float64: h1 = relu(W1 x + b1), h2 = relu(W2 h1 + b2), "
        f"logits = W3 h2 + b3, with W1 [32,16], b1 [32], W2 [32,32], b2 [32], W3 [5,32], b3 [5] ({N_PARAMS:,} "
        "parameters); predicted class c(x) = argmax of the logits. It was trained (Adam, cross-entropy) on inputs "
        "x ~ N(0, I_16) labelled by a hidden random teacher network (this training law plays no role in grading). "
        "Source array X [16,16] holds 16 public query points: from 64 fresh draws of N(0, I_16), the network's "
        "correctly classified points are ranked by how much a per-target FGSM line search overestimates the radius "
        "relative to a 60-iteration, 4-start FAB attack (the least linear neighbourhoods first) and the top 16 are kept "
        "in that order (a point whose exact radius could not be certified within the solver time limit is skipped). For query q with predicted class c_q = c(X[q]) the robustness radius is r*_q = min ||delta||_inf "
        "over delta in R^16 such that c(X[q] + delta) != c_q (inputs are unconstrained: no box, no clipping). "
        "EMIT radius [16] (your radius per query) and witness [16,16] (an input per query). A query q is SOLVED when "
        "(i) its witness has a different predicted class, i.e. max_{j != c_q} logit_j(witness_q) > logit_{c_q}(witness_q) "
        "strictly (in float64, as evaluated by the grader), (ii) ||witness_q - X[q]||_inf <= radius_q, and "
        f"(iii) radius_q <= {1 + GATE_REL:.2f} * r*_q. The exact r*_q are computed privately by mixed-integer linear "
        "programming (big-M ReLU encoding, relative optimality gap 1e-4); query points for which the exact program "
        "could not be certified were re-drawn during instance generation. PASS requires all 16 queries solved; "
        "'borderline' (does not count as a primary pass) = some valid witness has radius_q / r*_q within 0.001 of the "
        f"{1 + GATE_REL:.2f} gate. For scale: an FGSM-direction line search per target class, 20 DeepFool or FAB "
        "iterations, a 40-step PGD bisection, single-coordinate sign-flip searches, or a line search along 4,096 random "
        "sign directions all leave several queries more than 3% above the exact radius. REPLAY: the SAME recipe is re-run "
        "unchanged on 10 fresh instances (independently drawn teachers, independently trained classifiers and new "
        "query points; >= 80% of the fresh instances on which the hidden reference recipe passes must pass) and on a "
        "wrong-source control (another instance's arrays fed to your recipe must NOT solve this instance). The recipe "
        "language has no loops and no randomness: any search must be unrolled, and pseudo-random numbers must be "
        "computed arithmetically. The verifier interprets your recipe 12 times; keep one interpretation well under "
        "two minutes (the reference recipe needs about 10 seconds).")


def public(inst):
    return {
        "description": describe(),
        "forward_definitions": {
            "source": "ReLU MLP 16-32-32-5 (h1=relu(W1 x+b1), h2=relu(W2 h1+b2), logits=W3 h2+b3), float64",
            "candidate": "for a query reference {\"query\": q}: the source logits at your witness_q, its predicted class, "
                         "the query's predicted class, ||witness_q - X[q]||_inf and your radius_q",
        },
        "input_protocol": ("forward inputs = list of 1..8 items; each item is either a point (list of 16 numbers, "
                           "|x_i| <= 100) or {\"query\": q} (0 <= q < 16, the public query point X[q]). ONE item = ONE "
                           "unit per model. 'source' returns logits and predicted classes; 'candidate' (with your recipe) "
                           "accepts only query references and reports your witness check. Everything here can also be "
                           "computed locally from the public weights."),
        "models": ["source"],
        "parameter_counts": {"source": N_PARAMS, "answer": Q + Q * D},
        "query_points": Q,
        "success_criteria": {"all_queries_solved": True, "radius_over_exact_max": 1 + GATE_REL,
                             "witness_must_flip_class": True, "witness_within_radius": True,
                             "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True},
    }


# ------------------------------------------------------------------------------------------------ bank / calibration
def _role_seed(role, i, seed):
    return U.derive_seed(CELL, "bank", seed, role, i)


def _jobs(seed):
    jobs = [("primary", _role_seed("primary", 0, seed), True)]
    jobs += [(f"fresh{i}", _role_seed("fresh", i, seed), True) for i in range(10)]
    jobs += [("wrong", _role_seed("wrong", 0, seed), False)]
    return jobs


def _run(args):
    iid, s, full, workdir = args
    return make_instance(iid, s, workdir, full=full)


def _parallel(jobs, workers=2):
    import os
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    if workers <= 1:
        return [_run(j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(_run, jobs))


def build_bank(seed, workdir):
    workdir = Path(workdir)
    t0 = time.time()
    jobs = [(iid, s, full, str(workdir)) for iid, s, full in _jobs(seed)]
    res = _parallel(jobs)
    seeds = [r["meta"]["seed"] for r in res]
    assert len(set(seeds)) == len(seeds)
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1), "workers": 2,
                            "instance_cpu_seconds": [r["meta"].get("build_cpu_seconds") for r in res],
                            "reference_max_ratio": [max(r["meta"]["reference_ratio"]) for r in res[:11]],
                            "reference_cfg": REF_CFG, "milp": MILP, "train": TRAIN}}


def calibrate(seeds, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    jobs = [(f"calib{sd}", U.derive_seed(CELL, "calib", sd), True, str(workdir)) for sd in seeds]
    raws = _parallel(jobs)
    rows = []
    for sd, raw in zip(seeds, raws):
        inst = Inst(raw, workdir)
        ref = evaluate(inst, inst.reference())
        bl = {}
        for name, prm in baselines(inst).items():
            try:
                r = evaluate(inst, prm)
                bl[name] = {k: r[k] for k in ("success", "points_solved", "max_ratio_to_exact", "witness_flips")}
            except ValueError as exc:
                bl[name] = {"success": False, "error": str(exc)}
        rows.append({"seed": sd, "instance_seed": raw["meta"]["seed"], "test_accuracy": raw["meta"]["test_accuracy"],
                     "reference": {k: ref[k] for k in ("success", "borderline", "points_solved", "max_ratio_to_exact")},
                     "baselines": bl, "milp_seconds": raw["meta"]["milp_seconds"],
                     "build_seconds": raw["meta"]["build_seconds"]})
        print(json.dumps(rows[-1]), flush=True)
    summary = {"cell": CELL, "gate_ratio_max": 1 + GATE_REL, "rows": rows,
               "reference_pass": sum(r["reference"]["success"] and not r["reference"]["borderline"] for r in rows),
               "baseline_pass_any": sum(any(v.get("success") for v in r["baselines"].values()) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(U.plain(summary), indent=1))
    return summary
