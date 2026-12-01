"""Cell w4_read_l1radius (web4, READ): exact minimal L1 adversarial radius, inside the input box, of a trained ReLU
classifier.

Source: a ReLU MLP 32-32-32-5 trained (Adam, cross-entropy) on inputs x in [0,1]^32 with i.i.d. Beta(0.3, 0.3)
features, labelled by a hidden random teacher, plus 16 public hard query points. For every query the solver emits the
smallest L1 perturbation that changes the predicted class while the perturbed input stays inside the box [0,1]^32,
and a witness input. Optimal perturbations are sparse (a few features, some pushed to a box face), so dense
L-inf/L2-style attacks and single-feature searches fail; the minimum is a combinatorial choice of support.
Ground truth: exact per-target MILP (big-M ReLU encoding with knapsack/CROWN bounds for the L1-ball-in-box, HiGHS via
scipy, relative gap 1e-4), computed offline at build time. Pass: every witness is in the box, flips the class, lies
within the claimed L1 radius, and every radius is within 3% of the MILP optimum.
Reference (reusable recipe): per-feature three-level grid line search, then a batched 16-start FAB-L1 attack with
box-aware (fractional-knapsack) projections started from the query, the best single-feature move, the 8 most
promising single-feature saturations and 6 pseudo-random sparse points, then 200 proximal (soft-threshold,
elastic-net style) polishing steps on the boundary, run for every target from the best witness of every target of
the same query (cross-target starts), all unrolled. Baselines (single-feature line search, linearised
one-shot step, short FAB, DeepFool-L1, short EAD/ISTA, random sparse directions, best feature-pair search) fail.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_read_common as U

CELL = "w4_read_l1radius"
OPERATION = "read"
DOMAIN = "synthetic"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
SUMMARY = ("Read the exact minimal L1 adversarial radius inside the box [0,1]^32 (with a witness) of a trained "
           "32-32-32-5 ReLU classifier at 16 query points; graded against exact MILP radii (each within 3%).")
INTRO = ("You are given a small trained ReLU classifier (weights) and 16 query inputs in the box [0,1]^32. Write a "
         "reusable recipe that outputs, for every query, the smallest L1 perturbation size that changes the predicted "
         "class while the perturbed input stays in [0,1]^32, together with a witness input of a different class at "
         "that L1 distance; it is graded against exact mixed-integer-programming radii (each within 3%), on 10 fresh "
         "networks and on a wrong-source control.")

D, H, C, Q = 32, 32, 5, 16
BETA_LAW = 0.3
NT_TEACH = 24
GATE_REL = 0.03
BORDER = 0.001
SRC_NAMES = ["W1", "b1", "W2", "b2", "W3", "b3", "X"]
SOL_SHAPES = {"radius": (Q,), "witness": (Q, D)}
N_PARAMS = D * H + H + H * H + H + H * C + C            # 2,277
TRAIN = dict(n=30000, n_train=25000, steps=4000, bs=256, lr=2e-3)
MILP = dict(time_limit=60.0, gap=1e-4, n_candidates=128)
REF_CFG = dict(NG=(48, 24, 24), K=8, R=6, fab_iters=50, ista_iters=200, decay=0.985, eta0=0.03)
ADV_EPS = 1e-9          # the recipe only accepts witnesses whose margin exceeds this (float64 safety)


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
    a2 = np.maximum(a1, 0) @ P["W2"].T + P["b2"]
    lg = np.maximum(a2, 0) @ P["W3"].T + P["b3"]
    g = (((V @ P["W3"]) * (a2 > 0)) @ P["W2"] * (a1 > 0)) @ P["W1"]
    return np.sum(lg * V, axis=1), g


def adv_rows(P, Z, V, eps=0.0):
    return np.sum(logits(P, Z) * V, axis=1) > eps


# ------------------------------------------------------------------------------------------------ law + training
def law(rng, n):
    return rng.beta(BETA_LAW, BETA_LAW, size=(n, D))


def teacher(seed):
    r = np.random.default_rng(U.derive_seed(CELL, "teacher", seed))
    return {"A": r.standard_normal((NT_TEACH, D)) * (3.0 / math.sqrt(D)), "a": 0.5 * r.standard_normal(NT_TEACH),
            "B": r.standard_normal((C, NT_TEACH))}


def teacher_label(T, X):
    return np.argmax(np.maximum((X - 0.5) @ T["A"].T + T["a"], 0) @ T["B"].T, axis=1)


def train_network(seed):
    torch = U.torch_threads(2)
    T = teacher(seed)
    r = np.random.default_rng(U.derive_seed(CELL, "data", seed))
    X = law(r, TRAIN["n"])
    Y = teacher_label(T, X)
    torch.manual_seed(U.derive_seed(CELL, "init", seed))
    net = torch.nn.Sequential(torch.nn.Linear(D, H), torch.nn.ReLU(), torch.nn.Linear(H, H), torch.nn.ReLU(),
                              torch.nn.Linear(H, C))
    opt = torch.optim.Adam(net.parameters(), lr=TRAIN["lr"])
    n_tr = TRAIN["n_train"]
    Xt = torch.tensor(X[:n_tr], dtype=torch.float32)
    Yt = torch.tensor(Y[:n_tr])
    g = torch.Generator().manual_seed(U.derive_seed(CELL, "batches", seed))
    for _ in range(TRAIN["steps"]):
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
def knap_max(A, x, R):
    """max over d with x+d in [0,1]^D and ||d||_1 <= R of A[k].d, per row k (fractional knapsack, exact)."""
    A = np.atleast_2d(A)
    room = np.where(A > 0, 1.0 - x[None, :], x[None, :])
    a = np.abs(A)
    o = np.argsort(-a, axis=1)
    a_s = np.take_along_axis(a, o, 1)
    r_s = np.take_along_axis(room, o, 1)
    cum = np.cumsum(r_s, axis=1) - r_s
    take = np.clip(R - cum, 0.0, r_s)
    return np.sum(a_s * take, axis=1)


def box_bounds(P, x, R):
    """Pre-activation bounds of both hidden layers over {x + d in [0,1]^D, ||d||_1 <= R} (knapsack + CROWN + IBP)."""
    W1, b1, W2, b2 = P["W1"], P["b1"], P["W2"], P["b2"]
    z0 = W1 @ x + b1
    u1 = z0 + knap_max(W1, x, R)
    l1 = z0 - knap_max(-W1, x, R)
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
    u2 = cU + knap_max(Au @ W1, x, R)
    l2 = cL - knap_max(-(Al @ W1), x, R)
    lo, hi = np.maximum(l1, 0), np.maximum(u1, 0)
    c, r = (lo + hi) / 2, (hi - lo) / 2
    l2i = W2 @ c + b2 - np.abs(W2) @ r
    u2i = W2 @ c + b2 + np.abs(W2) @ r
    return l1, u1, np.maximum(l2, l2i), np.minimum(u2, u2i)


def milp_target(P, x, y, j, R, time_limit, gap):
    """min ||d||_1 s.t. logit_j(x+d) >= logit_y(x+d), x+d in [0,1]^D, ||d||_1 <= R. Returns (r, status, nbin, d)."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import coo_matrix
    W1, b1, W2, b2, W3, b3 = (P[k] for k in ("W1", "b1", "W2", "b2", "W3", "b3"))
    l1, u1, l2, u2 = box_bounds(P, x, R)
    H1, H2 = W1.shape[0], W2.shape[0]
    ih1 = 2 * D                      # variables: d+ [D], d- [D], h1 [H1], a1 [H1], h2 [H2], a2 [H2]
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
    lb[0:D], ub[0:D] = 0.0, np.minimum(1.0 - x, R)
    lb[D:2 * D], ub[D:2 * D] = 0.0, np.minimum(x, R)
    add(list(range(2 * D)), [1.0] * (2 * D), -np.inf, R)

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
    din = list(range(2 * D))
    for k in range(H1):
        relu(ih1, ia1, k, din, list(W1[k]) + list(-W1[k]), z0[k], l1[k], u1[k])
    for k in range(H2):
        relu(ih2, ia2, k, list(range(ih1, ih1 + H1)), list(W2[k]), b2[k], l2[k], u2[k])
    add(list(range(ih2, ih2 + H2)), list(W3[j] - W3[y]), -(b3[j] - b3[y]), np.inf)
    A = coo_matrix((vv, (rr, cc)), shape=(len(lo), nv)).tocsr()
    cobj = np.zeros(nv)
    cobj[0:2 * D] = 1.0
    res = milp(cobj, integrality=integ, bounds=Bounds(lb, ub), constraints=LinearConstraint(A, np.array(lo), np.array(hi)),
               options={"mip_rel_gap": gap, "time_limit": time_limit, "presolve": True})
    nbin = int(integ.sum())
    if res.status == 0 and res.x is not None:
        d = res.x[0:D] - res.x[D:2 * D]
        return float(np.sum(res.x[0:2 * D])), 0, nbin, d
    return (np.inf if res.status == 2 else None), int(res.status), nbin, None


def exact_radius(P, x, ub):
    """Exact min L1 radius in the box (all targets) inside ||d||_1 <= ub (an attack upper bound). None if not certified."""
    y = int(predicted(P, x[None])[0])
    R = float(ub) * (1 + 1e-6) + 1e-9
    best, per, nb, bd = np.inf, {}, 0, None
    for j in range(C):
        if j == y:
            continue
        Rj = min(R, best * (1 + 1e-6) + 1e-9) if np.isfinite(best) else R
        r, st, nbin, d = milp_target(P, x, y, j, Rj, MILP["time_limit"], MILP["gap"])
        nb = max(nb, nbin)
        if r is None:
            return None, {"status": st, "target": j, "binaries": nbin}
        per[j] = r
        if r < best:
            best, bd = r, d
    if not np.isfinite(best):
        return None, {"status": "no_solution", "binaries": nb}
    w = np.clip(x + bd, 0.0, 1.0)
    return best, {"per_target": {int(k): (None if not np.isfinite(v) else float(v)) for k, v in per.items()},
                  "binaries": nb, "y": y, "support": int(np.sum(np.abs(bd) > 1e-7)),
                  "saturated": int(np.sum((np.abs(bd) > 1e-7) & ((w < 1e-7) | (w > 1 - 1e-7))))}


# ------------------------------------------------------------------------------------------------ numpy attacks (baselines, selection)
def _expand(P, Xq):
    y = predicted(P, Xq)
    rows = [(q, j) for q in range(len(Xq)) for j in range(C) if j != y[q]]
    qi = np.array([r[0] for r in rows])
    ji = np.array([r[1] for r in rows])
    V = np.zeros((len(rows), C))
    V[np.arange(len(rows)), ji] = 1.0
    V[np.arange(len(rows)), y[qi]] -= 1.0
    return Xq[qi], V, qi


def _reduce(Xq, qi, dist, Z):
    """Per-query best witness; witness = query itself (radius 0) when nothing was found."""
    best = np.full(len(Xq), np.inf)
    wit = Xq.copy()
    for i in range(len(qi)):
        if dist[i] < best[qi[i]]:
            best[qi[i]] = dist[i]
            wit[qi[i]] = Z[i]
    rad = np.where(np.isfinite(best), np.abs(wit - Xq).sum(1), 0.0)
    return {"radius": rad, "witness": wit}


def knap_step(g, c, z):
    """Minimal-L1 step s with g.s = c and z+s in [0,1]^D (fractional knapsack; largest |g| first)."""
    sgn = np.where(g * c[:, None] >= 0, 1.0, -1.0)
    room = np.where(sgn > 0, 1.0 - z, z)
    a = np.abs(g)
    o = np.argsort(-a, axis=1, kind="stable")
    a_s = np.take_along_axis(a, o, 1)
    cap = np.take_along_axis(room, o, 1) * a_s
    pre = np.cumsum(cap, 1) - cap
    take = np.clip(np.abs(c)[:, None] - pre, 0.0, cap)
    s_sorted = take / np.maximum(a_s, 1e-12)
    s = np.zeros_like(g)
    np.put_along_axis(s, o, s_sorted, 1)
    return s * sgn


def line_search(P, x, V, S, tmax, n=48, iters=40):
    """Smallest t in (0, tmax] with V.logits(clip(x + t S)) > 0 (grid + bisection); inf if none."""
    hit = np.full(len(x), np.inf)
    fr = np.arange(1, n + 1) / n
    for f in fr[::-1]:
        t = f * tmax
        hit = np.where(adv_rows(P, np.clip(x + t[:, None] * S, 0, 1), V), t, hit)
    hi = np.where(np.isfinite(hit), hit, tmax)
    lo = np.where(np.isfinite(hit), np.maximum(hit - tmax / n, 0.0), 0.0)
    for _ in range(iters):
        mid = (lo + hi) / 2
        a = adv_rows(P, np.clip(x + mid[:, None] * S, 0, 1), V)
        hi = np.where(a, mid, hi)
        lo = np.where(a, lo, mid)
    return np.where(np.isfinite(hit), hi, np.inf)


def coord_search(P, x, V):
    """Best single-feature move inside the box per row: (distance, witness)."""
    B = len(x)
    best = np.full(B, np.inf)
    bw = x.copy()
    for s in (1.0, -1.0):
        for i in range(D):
            S = np.zeros_like(x)
            S[:, i] = s
            room = (1.0 - x[:, i]) if s > 0 else x[:, i]
            t = line_search(P, x, V, S, np.maximum(room, 1e-12), n=48, iters=30)
            u = t < best
            best = np.where(u, t, best)
            bw = np.where(u[:, None], np.clip(x + np.where(np.isfinite(t), t, 0)[:, None] * S, 0, 1), bw)
    return best, bw


def one_shot(P, x, V, tmax=4.0):
    """Linearised minimal-L1 box step at x (knapsack) + line search on its scale (DeepFool-L1, one step)."""
    m, g = margin_grad(P, x, V)
    s = knap_step(g, -m, x)
    t = line_search(P, x, V, s, np.full(len(x), tmax), n=64, iters=40)
    w = np.clip(x + np.where(np.isfinite(t), t, 0)[:, None] * s, 0, 1)
    return np.where(np.isfinite(t), np.abs(w - x).sum(1), np.inf), w


def fab_l1(P, x, V, iters, z0=None, eta=1.05, amax=0.1, beta=0.9, best=None, bz=None):
    """FAB-L1 with box-aware knapsack projections (Croce & Hein style), records the best adversarial iterate."""
    z = x.copy() if z0 is None else z0.copy()
    best = np.full(len(x), np.inf) if best is None else best.copy()
    bz = x.copy() if bz is None else bz.copy()
    for _ in range(iters):
        m, g = margin_grad(P, z, V)
        a = m > 0
        d = np.abs(z - x).sum(1)
        u = a & (d < best)
        best = np.where(u, d, best)
        bz = np.where(u[:, None], z, bz)
        dz = knap_step(g, -m, z)
        dx = knap_step(g, -(m + ((x - z) * g).sum(1)), x)
        nz_, nx_ = np.abs(dz).sum(1), np.abs(dx).sum(1)
        al = np.minimum(nz_ / (nz_ + nx_ + 1e-12), amax)[:, None]
        zn = np.clip((1 - al) * (z + eta * dz) + al * (x + eta * dx), 0, 1)
        z = np.where(a[:, None], x + beta * (z - x), zn)
    m, g = margin_grad(P, z, V)
    d = np.abs(z - x).sum(1)
    u = (m > 0) & (d < best)
    return np.where(u, d, best), np.where(u[:, None], z, bz)


def deepfool_l1(P, x, V, iters=20, overshoot=1.02):
    best = np.full(len(x), np.inf)
    bz = x.copy()
    z = x.copy()
    for _ in range(iters):
        m, g = margin_grad(P, z, V)
        z = np.clip(x + overshoot * knap_step(g, -(m + ((x - z) * g).sum(1)), x), 0, 1)
        a = adv_rows(P, z, V)
        d = np.abs(z - x).sum(1)
        u = a & (d < best)
        best = np.where(u, d, best)
        bz = np.where(u[:, None], z, bz)
    return best, bz


def ista_polish(P, x, V, best, bw, iters=100, cfac=2.0, eta0=0.02, kap=1e-6, decay=0.97):
    """Proximal (soft-threshold) steps on ||d||_1 + c * max(0, kap - margin), box-clipped; keeps the best adversarial."""
    d = np.where(np.isfinite(best)[:, None], bw - x, 0.0)
    _, g = margin_grad(P, x + d, V)
    c = cfac / np.maximum(np.abs(g).max(1), 1e-9)
    eta = eta0 * np.where(np.isfinite(best), best, 1.0)
    best, bw = best.copy(), bw.copy()
    for _ in range(iters):
        z = x + d
        m, g = margin_grad(P, z, V)
        dist = np.abs(d).sum(1)
        u = (m > ADV_EPS) & (dist < best)
        best = np.where(u, dist, best)
        bw = np.where(u[:, None], z, bw)
        v = d + (eta * c * (m < kap))[:, None] * g
        d = np.clip(np.maximum(v - eta[:, None], 0) + np.minimum(v + eta[:, None], 0), -x, 1 - x)
        eta = eta * decay
    return best, bw


def bl_one_shot(P, Xq):
    x, V, qi = _expand(P, Xq)
    d, w = one_shot(P, x, V)
    return _reduce(Xq, qi, d, w)


def bl_coord(P, Xq):
    x, V, qi = _expand(P, Xq)
    d, w = coord_search(P, x, V)
    return _reduce(Xq, qi, d, w)


def bl_short_fab(P, Xq, iters=20):
    """short_fit analogue: best single-feature move (closed form init) + 20 FAB-L1 iterations from it."""
    x, V, qi = _expand(P, Xq)
    cd, cw = coord_search(P, x, V)
    b, w = fab_l1(P, x, V, iters, z0=np.where(np.isfinite(cd)[:, None], cw, x), best=cd, bz=cw)
    return _reduce(Xq, qi, b, w)


def bl_deepfool(P, Xq):
    x, V, qi = _expand(P, Xq)
    b, w = deepfool_l1(P, x, V)
    return _reduce(Xq, qi, b, w)


def bl_short_ead(P, Xq, iters=40):
    """Short EAD/ISTA: best single-feature move + 40 proximal steps (elastic-net style) from it."""
    x, V, qi = _expand(P, Xq)
    cd, cw = coord_search(P, x, V)
    b, w = ista_polish(P, x, V, cd, cw, iters=iters, decay=0.92)
    return _reduce(Xq, qi, b, w)


def bl_random_sparse(P, Xq, n_dir=4096, seed=0):
    """Sampling route: 4,096 random sparse directions (2-4 features, signs of the margin gradient) per (query,
    target) with a line search each."""
    rng = np.random.default_rng(seed)
    x, V, qi = _expand(P, Xq)
    _, g = margin_grad(P, x, V)
    best = np.full(len(x), np.inf)
    bw = x.copy()
    chunk = 256
    for _ in range(0, n_dir, chunk):
        k = rng.integers(2, 5, size=(len(x), chunk))
        sc = rng.uniform(size=(len(x), chunk, D))
        thr = np.sort(sc, axis=2)[np.arange(len(x))[:, None], np.arange(chunk)[None, :], k - 1]
        mask = sc <= thr[..., None]
        mag = rng.uniform(0.2, 1.0, size=(len(x), chunk, D)) * mask
        S = (mag * np.where(g[:, None, :] >= 0, 1.0, -1.0)).reshape(-1, D)
        S = S / np.maximum(np.abs(S).sum(1, keepdims=True), 1e-12)
        xx = np.repeat(x, chunk, 0)
        VV = np.repeat(V, chunk, 0)
        t = line_search(P, xx, VV, S, np.full(len(xx), 4.0), n=24, iters=20)
        w = np.clip(xx + np.where(np.isfinite(t), t, 0)[:, None] * S, 0, 1)
        dist = np.where(np.isfinite(t), np.abs(w - xx).sum(1), np.inf).reshape(len(x), chunk)
        kk = np.argmin(dist, 1)
        db = dist[np.arange(len(x)), kk]
        wb = w.reshape(len(x), chunk, D)[np.arange(len(x)), kk]
        u = db < best
        best = np.where(u, db, best)
        bw = np.where(u[:, None], wb, bw)
    return _reduce(Xq, qi, best, bw)


def bl_pair_search(P, Xq, top=8, n_u=15):
    """Best 2-feature move among the 8 features with the largest linear gain |g_i| * room_i: every pair, both
    sign choices given by the gradient, 15 mixing ratios, line search each (exact for 2-sparse optima on them)."""
    x, V, qi = _expand(P, Xq)
    _, g = margin_grad(P, x, V)
    sgn = np.where(g >= 0, 1.0, -1.0)
    gain = np.abs(g) * np.where(sgn > 0, 1 - x, x)
    o = np.argsort(-gain, 1)[:, :top]
    us = np.arange(1, n_u + 1) / (n_u + 1)
    dirs = []
    for a in range(top):
        for b in range(a + 1, top):
            for u in us:
                S = np.zeros_like(x)
                S[np.arange(len(x)), o[:, a]] = u * sgn[np.arange(len(x)), o[:, a]]
                S[np.arange(len(x)), o[:, b]] = (1 - u) * sgn[np.arange(len(x)), o[:, b]]
                dirs.append(S)
    nd = len(dirs)
    S = np.stack(dirs, 1).reshape(-1, D)
    xx = np.repeat(x, nd, 0)
    VV = np.repeat(V, nd, 0)
    t = line_search(P, xx, VV, S, np.full(len(xx), 4.0), n=32, iters=25)
    w = np.clip(xx + np.where(np.isfinite(t), t, 0)[:, None] * S, 0, 1)
    dist = np.where(np.isfinite(t), np.abs(w - xx).sum(1), np.inf).reshape(len(x), nd)
    kk = np.argmin(dist, 1)
    return _reduce(Xq, qi, dist[np.arange(len(x)), kk], w.reshape(len(x), nd, D)[np.arange(len(x)), kk])


def selection_scores(P, cand, seed):
    """Public hardness ranking: (one-shot linearised knapsack radius) / (best of single-feature search and a
    60-iteration 4-start FAB-L1). Returns (ratio, upper bound)."""
    x, V, qi = _expand(P, cand)
    nq = len(cand)

    def per_q(v):
        out = np.full(nq, np.inf)
        np.minimum.at(out, qi, v)
        return out

    one, _ = one_shot(P, x, V)
    cd, cw = coord_search(P, x, V)
    rng = np.random.default_rng(U.derive_seed(CELL, "selection", seed))
    best, bw = cd.copy(), cw.copy()
    for k in range(4):
        sc = np.where(np.isfinite(best), best, 1.0)
        u = rng.laplace(size=x.shape)
        u /= np.abs(u).sum(1, keepdims=True)
        z0 = x if k == 0 else np.clip(x + u * rng.uniform(size=(len(x), 1)) * sc[:, None], 0, 1)
        best, bw = fab_l1(P, x, V, 60, z0=z0, best=best, bz=bw)
    ub = per_q(best)
    oq = per_q(one)
    ratio = np.where(np.isfinite(oq), oq, 1e6) / ub
    return ratio, ub


# ------------------------------------------------------------------------------------------------ recipe (reference + baseline variants)
def build_recipe(NG=(48, 24, 24), K=8, R=6, fab_iters=50, ista_iters=100, eta=1.05, alpha_max=0.1, beta=0.9,
                 cfac=2.0, eta0=0.02, decay=0.97, kap=1e-6, use_coord=True, cross=True):
    """weight-transfer-v1 recipe. Stages: 0 per-feature 3-level grid line search (every query, target and signed
    feature); 1 batched FAB-L1 (box-aware knapsack projections) from 2 + K + R starts per (query, target); 2 proximal
    soft-threshold polish (ista_iters); final per-query minimum over targets. Reads only source[...]."""
    rb = U.RecipeBuilder()
    L = rb.let
    f = U.fnum
    QC, D2 = Q * C, 2 * D
    L("W1t", "np.transpose(source['W1'])"); L("W2t", "np.transpose(source['W2'])"); L("W3t", "np.transpose(source['W3'])")
    L("b1r", "np.reshape(source['b1'],(1,-1))"); L("b2r", "np.reshape(source['b2'],(1,-1))"); L("b3r", "np.reshape(source['b3'],(1,-1))")
    L("X", "source['X']")
    fw = lambda z: f"(np.maximum(np.maximum({z}@W1t+b1r,0)@W2t+b2r,0)@W3t+b3r)"

    def grad(z, V):
        A = f"({z}@W1t+b1r)"
        Bv = f"(np.maximum({A},0)@W2t+b2r)"
        return (f"((((({V})@source['W3'])*np.where({Bv}>0,1.0,0.0))@source['W2'])"
                f"*np.where({A}>0,1.0,0.0))@source['W1']")

    L("L0", fw("X"))
    L("Y", "np.where(L0>=np.max(L0,axis=1,keepdims=True),1.0,0.0)")
    L("XC", f"np.repeat(X,{C},axis=0)"); L("YC", f"np.repeat(Y,{C},axis=0)"); L("TC", f"np.tile(np.eye({C}),({Q},1))")
    L("VC", "TC-YC")
    L("valC", "1.0-np.sum(TC*YC,axis=1)")                      # 0 for the degenerate target j = predicted class
    L("SD", f"np.concatenate([np.eye({D}),-np.eye({D})],axis=0)")   # signed feature directions [2D, D]
    L("TRI", f"np.where(np.reshape(np.arange({D}),(1,-1))<np.reshape(np.arange({D}),(-1,1)),1.0,0.0)")
    L("RMC", f"np.concatenate([1.0-XC,XC],axis=1)")             # room along each signed feature [QC, 2D]

    def knap(G, c, zr, B):
        """minimal-L1 step s with G.s = c, zr + s in [0,1]^D (fractional knapsack via pairwise ranks)."""
        a = f"np.abs({G})"
        cmp_ = (f"(np.where(np.reshape({a},({B},1,{D}))>np.reshape({a},({B},{D},1)),1.0,0.0)"
                f"+np.where(np.reshape({a},({B},1,{D}))==np.reshape({a},({B},{D},1)),1.0,0.0)*np.reshape(TRI,(1,{D},{D})))")
        dirn = f"np.where({G}*np.reshape({c},(-1,1))>=0,1.0,-1.0)"
        room = f"np.where({dirn}>0,1.0-{zr},{zr})"
        cap = f"({a}*{room})"
        pre = f"np.sum({cmp_}*np.reshape({cap},({B},1,{D})),axis=2)"
        take = f"np.clip(np.reshape(np.abs({c}),(-1,1))-{pre},0.0,{cap})"
        return f"({dirn}*{take}/np.maximum({a},1e-12))"

    # ---- stage 0: per-feature line search, 3-level grid; forward passes shared across targets of a query
    hcur, wcur = None, None
    if use_coord:
        n1 = NG[0]
        L("RMQ", f"np.concatenate([1.0-X,X],axis=1)")             # [Q, 2D]
        L("FR1", f"np.reshape(np.arange(1,{n1 + 1})/{n1},(1,1,-1))")
        L("T1", f"np.reshape(RMQ,({Q},{D2},1))*FR1")               # [Q, 2D, n1]
        pts = f"np.reshape(np.reshape(X,({Q},1,1,{D}))+np.reshape(T1,({Q},{D2},{n1},1))*np.reshape(SD,(1,{D2},1,{D})),(-1,{D}))"
        L("LG1", f"np.reshape({fw(pts)},({Q},1,{D2},{n1},{C}))")
        L("VQ", f"np.reshape(VC,({Q},{C},1,1,{C}))")
        L("M1", f"np.reshape(np.sum(LG1*VQ,axis=4),({QC},{D2},{n1}))")
        L("TT1", f"np.repeat(T1,{C},axis=0)")
        L("H1", f"np.min(np.where(M1>{ADV_EPS},TT1,1000.0),axis=2)")      # [QC, 2D], 1000 = no flip in the box
        L("FC1", "np.where(H1<999.0,1.0,0.0)")
        L("ST1", f"RMC/{n1}")
        L("HI_1", f"np.where(FC1>0,H1,0.0)")
        L("LO_1", f"np.where(FC1>0,np.maximum(H1-ST1,0.0),0.0)")
        for lev in (1, 2):
            n = NG[lev]
            L(f"TL{lev}", f"np.reshape(LO_{lev},({QC},{D2},1))+np.reshape(HI_{lev}-LO_{lev},({QC},{D2},1))"
                          f"*np.reshape(np.arange(1,{n + 1})/{n},(1,1,-1))")      # [QC, 2D, n]
            ptsl = (f"np.reshape(np.reshape(XC,({QC},1,1,{D}))+np.reshape(TL{lev},({QC},{D2},{n},1))"
                    f"*np.reshape(SD,(1,{D2},1,{D})),(-1,{D}))")
            L(f"ML{lev}", f"np.reshape(np.sum({fw(ptsl)}*np.repeat(VC,{D2 * n},axis=0),axis=1),({QC},{D2},{n}))")
            L(f"HL{lev}", f"np.min(np.where(ML{lev}>{ADV_EPS},TL{lev},1000.0),axis=2)")
            L(f"HI_{lev + 1}", f"np.where(HL{lev}<999.0,HL{lev},HI_{lev})")
            L(f"LO_{lev + 1}", f"np.maximum(np.where(HL{lev}<999.0,HL{lev}-(HI_{lev}-LO_{lev})/{n},LO_{lev}),LO_{lev})")
        L("TCD", "np.where(FC1>0,HI_3,1000.0)+1e-12*np.reshape(np.arange(" + str(D2) + "),(1,-1))")
        L("OHC", "np.where(TCD<=np.min(TCD,axis=1,keepdims=True),1.0,0.0)")
        L("hc", "np.min(TCD,axis=1)")
        L("wc", "XC+np.reshape(np.where(hc<999.0,hc,0.0),(-1,1))*(OHC@SD)")
        hcur, wcur = "hc", "wc"
    # ---- stage 1: batched FAB-L1 from 2 + K + R starts per (query, target)
    if fab_iters > 0:
        NS = 2 + K + R
        B1 = QC * NS
        L("G0", grad("XC", "VC"))
        L("GAIN", "np.concatenate([G0,-G0],axis=1)*RMC+1e-12*np.reshape(np.arange(" + str(D2) + "),(1,-1))")
        L("RK", f"np.sum(np.where(np.reshape(GAIN,({QC},1,{D2}))>np.reshape(GAIN,({QC},{D2},1)),1.0,0.0),axis=2)")
        L("OHK", f"np.where(np.reshape(RK,({QC},1,{D2}))==np.reshape(np.arange({K}),(1,{K},1)),1.0,0.0)")   # [QC,K,2D]
        L("SK", f"np.reshape(np.reshape(OHK*np.reshape(0.7*RMC,({QC},1,{D2})),({QC * K},{D2}))@SD,({QC},{K},{D}))")
        sc = f"np.where({hcur}<999.0,{hcur},1.0)" if hcur else "np.ones(" + str(QC) + ")"
        L("SC0", f"np.reshape({sc},({QC},1,1))")
        n_r = R * QC * D
        L("U1", f"np.reshape((np.sin(np.arange({n_r})*12.9898+78.233)*43758.5453)%1.0,({QC},{R},{D}))*2.0-1.0")
        L("U2", f"np.reshape((np.sin(np.arange({n_r})*78.233+12.9898)*43758.5453)%1.0,({QC},{R},{D}))")
        L("U3", f"np.reshape((np.sin(np.arange({QC * R})*4.1414+2.718)*43758.5453)%1.0,({QC},{R},1))")
        L("LAP", "np.where(U1>0,1.0,-1.0)*(-np.log(np.maximum(1.0-np.abs(U1),1e-12)))*np.where(U2<0.25,1.0,0.0)")
        L("LAPN", "LAP/np.maximum(np.sum(np.abs(LAP),axis=2,keepdims=True),1e-12)")
        L("SR", f"np.clip(np.reshape(XC,({QC},1,{D}))+LAPN*(0.3+0.7*U3)*SC0,0.0,1.0)")
        st_c = (f"np.reshape(np.where(np.reshape({hcur}<999.0,(-1,1)),{wcur},XC),({QC},1,{D}))" if hcur
                else f"np.reshape(XC,({QC},1,{D}))")
        L("Z0", f"np.reshape(np.concatenate([np.reshape(XC,({QC},1,{D})),{st_c},np.reshape(XC,({QC},1,{D}))+SK,SR],axis=1),({B1},{D}))")
        L("XB", f"np.repeat(XC,{NS},axis=0)"); L("VB", f"np.repeat(VC,{NS},axis=0)")
        L("S_0", f"[Z0,np.full(({B1},),1000.0),XB]")
        for k in range(fab_iters):
            z = f"S_{k}[0]"
            L(f"FG{k}", f"[{grad(z, 'VB')},np.sum({fw(z)}*VB,axis=1)]")
            G, mar = f"FG{k}[0]", f"FG{k}[1]"
            cx = f"(-({mar}+np.sum((XB-{z})*{G},axis=1)))"
            L(f"K{k}", f"[{knap(G, '(-' + mar + ')', z, B1)},{knap(G, cx, 'XB', B1)}]")
            dz, dx = f"K{k}[0]", f"K{k}[1]"
            nz_, nx_ = f"np.sum(np.abs({dz}),axis=1)", f"np.sum(np.abs({dx}),axis=1)"
            al = f"np.reshape(np.minimum({nz_}/({nz_}+{nx_}+1e-12),{alpha_max}),(-1,1))"
            zn = f"np.clip((1.0-{al})*({z}+{eta}*{dz})+{al}*(XB+{eta}*{dx}),0.0,1.0)"
            advk = f"np.where({mar}>{ADV_EPS},1.0,0.0)"
            dist = f"np.sum(np.abs({z}-XB),axis=1)"
            upd = f"({advk}*np.where({dist}<S_{k}[1],1.0,0.0))"
            L(f"S_{k + 1}", f"[np.where(np.reshape({advk},(-1,1))>0,XB+{beta}*({z}-XB),{zn}),"
                            f"np.where({upd}>0,{dist},S_{k}[1]),np.where(np.reshape({upd},(-1,1))>0,{z},S_{k}[2])]")
        fin = f"S_{fab_iters}"
        L("MF", f"np.sum({fw(fin + '[0]')}*VB,axis=1)")
        L("DF", f"np.sum(np.abs({fin}[0]-XB),axis=1)")
        L("UF", f"np.where(MF>{ADV_EPS},1.0,0.0)*np.where(DF<{fin}[1],1.0,0.0)")
        L("BDF", f"np.reshape(np.where(UF>0,DF,{fin}[1])+1e-12*np.arange({B1}),({QC},{NS}))")
        L("BWF", f"np.reshape(np.where(np.reshape(UF,(-1,1))>0,{fin}[0],{fin}[2]),({QC},{NS},{D}))")
        L("OHF", "np.where(BDF<=np.min(BDF,axis=1,keepdims=True),1.0,0.0)")
        L("hF", "np.min(BDF,axis=1)")
        L("wF", f"np.sum(np.reshape(OHF,({QC},{NS},1))*BWF,axis=1)")
        if hcur:
            L("h1", f"np.minimum({hcur},hF)")
            L("w1", f"np.where(np.reshape(hF<{hcur},(-1,1)),wF,{wcur})")
            hcur, wcur = "h1", "w1"
        else:
            hcur, wcur = "hF", "wF"
    # ---- stage 2: proximal soft-threshold polish on ||d||_1 + c * max(0, kap - margin), box-clipped. With cross=True
    # every (query, target j) row is polished from the best witness found for EACH target k of the same query
    # (an adversarial point for one class is often near the cheapest boundary of another).
    if ista_iters > 0:
        NI = C if cross else 1
        BI = QC * NI
        if cross:
            L("XI", f"np.repeat(XC,{C},axis=0)"); L("VI", f"np.repeat(VC,{C},axis=0)")
            L("WI0", f"np.reshape(np.tile(np.reshape({wcur},({Q},1,{C},{D})),(1,{C},1,1)),({BI},{D}))")
            L("HI0", f"np.reshape(np.tile(np.reshape({hcur},({Q},1,{C})),(1,{C},1)),({BI},))")
            L("SCI", f"np.repeat(np.where({hcur}<999.0,{hcur},1.0),{C})")
        else:
            L("XI", "XC"); L("VI", "VC"); L("WI0", wcur); L("HI0", hcur); L("SCI", f"np.where({hcur}<999.0,{hcur},1.0)")
        L("GW", grad("WI0", "VI"))
        L("CP", f"{cfac}/np.maximum(np.max(np.abs(GW),axis=1),1e-9)")
        L("I_0", f"[np.where(np.reshape(HI0<999.0,(-1,1)),WI0-XI,0.0),np.full(({BI},),1000.0),XI,{eta0}*SCI]")
        for k in range(ista_iters):
            dd, bd, bz, et = f"I_{k}[0]", f"I_{k}[1]", f"I_{k}[2]", f"I_{k}[3]"
            z = f"(XI+{dd})"
            mar = f"np.sum({fw(z)}*VI,axis=1)"
            dist = f"np.sum(np.abs({dd}),axis=1)"
            upd = f"(np.where({mar}>{ADV_EPS},1.0,0.0)*np.where({dist}<{bd},1.0,0.0))"
            v = f"({dd}+np.reshape({et}*CP*np.where({mar}<{kap},1.0,0.0),(-1,1))*{grad(z, 'VI')})"
            e2 = f"np.reshape({et},(-1,1))"
            L(f"I_{k + 1}", f"[np.clip(np.maximum({v}-{e2},0.0)+np.minimum({v}+{e2},0.0),-XI,1.0-XI),"
                            f"np.where({upd}>0,{dist},{bd}),np.where(np.reshape({upd},(-1,1))>0,{z},{bz}),{et}*{decay}]")
        fin = f"I_{ista_iters}"
        z = f"(XI+{fin}[0])"
        L("MI", f"np.sum({fw(z)}*VI,axis=1)")
        L("DI", f"np.sum(np.abs({fin}[0]),axis=1)")
        L("UI", f"np.where(MI>{ADV_EPS},1.0,0.0)*np.where(DI<{fin}[1],1.0,0.0)")
        L("BDI", f"np.reshape(np.where(UI>0,DI,{fin}[1])+1e-12*np.arange({BI}),({QC},{NI}))")
        L("BWI", f"np.reshape(np.where(np.reshape(UI,(-1,1))>0,{z},{fin}[2]),({QC},{NI},{D}))")
        L("OHI", "np.where(BDI<=np.min(BDI,axis=1,keepdims=True),1.0,0.0)")
        L("hI", "np.min(BDI,axis=1)")
        L("wI", f"np.sum(np.reshape(OHI,({QC},{NI},1))*BWI,axis=1)")
        L("h2", f"np.minimum({hcur},hI)")
        L("w2", f"np.where(np.reshape(hI<{hcur},(-1,1)),wI,{wcur})")
        hcur, wcur = "h2", "w2"
    # ---- per query: best target (degenerate target rows masked)
    L("hq", f"np.reshape(np.where(valC>0,{hcur},1000.0)+1e-12*np.arange({QC}),({Q},{C}))")
    L("ohq", "np.where(hq<=np.min(hq,axis=1,keepdims=True),1.0,0.0)")
    L("Wf", f"np.clip(np.sum(np.reshape(ohq,({Q},{C},1))*np.reshape({wcur},({Q},{C},{D})),axis=1),0.0,1.0)")
    return rb.recipe({"radius": "np.sum(np.abs(Wf-X),axis=1)", "witness": "Wf"})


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
            "recipe_single_feature_search": build_recipe(fab_iters=0, ista_iters=0),
            "recipe_short_fab20_from_x": build_recipe(K=0, R=0, fab_iters=20, ista_iters=0, use_coord=False),
            "recipe_feature_search_plus_short_ista40": build_recipe(fab_iters=0, ista_iters=40, decay=0.92, cross=False),
            "recipe_feature_search_plus_fab20_2starts": build_recipe(K=0, R=0, fab_iters=20, ista_iters=0)}


# ------------------------------------------------------------------------------------------------ instances
def make_instance(iid, seed, workdir, full=True, log=print):
    t0 = time.time()
    c0 = time.process_time()
    P, T, acc = train_network(seed)
    r = np.random.default_rng(U.derive_seed(CELL, "queries", seed))
    cand = law(r, MILP["n_candidates"])
    ok = predicted(P, cand) == teacher_label(T, cand)
    cand = cand[ok]
    # hard-query selection: rank by how much the one-shot linearised knapsack step (DeepFool-L1, line search on its
    # scale) overestimates the radius relative to the best of a single-feature search and a 60-iteration 4-start
    # FAB-L1 attack (least linear neighbourhoods first; no one-shot flip ranks first); attack values give the MILP box
    ratio, ub = selection_scores(P, cand, seed)
    order = np.argsort(-ratio, kind="stable")
    cand, ub, hard = cand[order], ub[order], ratio[order]
    meta = {"seed": int(seed), "test_accuracy": acc, "train_seconds": round(time.time() - t0, 1)}
    if not full:                     # wrong-source donor: public arrays only
        files = {"source": U.save_npz(workdir, f"{iid}/source.npz", {**P, "X": cand[:Q]})}
        meta["build_seconds"] = round(time.time() - t0, 1)
        return {"id": iid, "files": files, "meta": meta}
    keep, rad, info = [], [], []
    tm = time.time()
    for i in range(len(cand)):
        if len(keep) == Q:
            break
        if not np.isfinite(ub[i]):
            log(f"[{iid}] candidate {i} skipped (no attack upper bound)")
            continue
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
    meta["one_shot_over_attack_ratio"] = [float(round(min(v, 1e6), 4)) for v in hard[keep]]
    meta["milp_binaries_max"] = int(max(i["binaries"] for i in info))
    meta["optimum_support"] = [i["support"] for i in info]
    meta["optimum_saturated"] = [i["saturated"] for i in info]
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
        f"total={meta['build_seconds']}s cpu={meta['build_cpu_seconds']}s")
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
    in_box = np.all((wit >= 0.0) & (wit <= 1.0), axis=1)
    lg = logits(inst.P, wit)
    own = lg[np.arange(Q), y]
    other = np.where(np.eye(C)[y] > 0, -np.inf, lg).max(1)
    flipped = other > own
    dist = np.abs(wit - X).sum(1)
    within_claim = dist <= rad * (1 + 1e-9) + 1e-12
    truth = inst.truth
    ratio = rad / truth
    close = ratio <= 1 + GATE_REL
    valid_w = in_box & flipped & within_claim
    ok = valid_w & close
    success = bool(ok.all())
    borderline = bool(np.any(valid_w & (np.abs(ratio - (1 + GATE_REL)) <= BORDER)))
    return {"valid": True, "success": success, "borderline": borderline, "score": float(ok.mean()),
            "points_solved": int(ok.sum()), "points": Q, "witness_in_box": int(in_box.sum()),
            "witness_flips": int(flipped.sum()), "witness_within_claimed_radius": int(within_claim.sum()),
            "max_ratio_to_exact": float(np.max(ratio)) if valid_w.all() else None,
            "mean_ratio_to_exact": float(np.mean(ratio)) if valid_w.all() else None,
            "ratio_to_exact": [float(round(v, 6)) for v in ratio], "gate_ratio_max": 1 + GATE_REL,
            "reference_max_ratio": float(max(inst.meta.get("reference_ratio", [np.nan])))}


def reference_params(inst):
    return inst.reference()


def baselines(inst):
    P, X = inst.P, inst.X
    s = inst.meta["seed"]
    return {"query_points_unchanged": {"radius": np.zeros(Q), "witness": X.copy()},
            "one_shot_linearised_knapsack_step": bl_one_shot(P, X),
            "single_feature_line_search": bl_coord(P, X),
            "short_fab_20_from_best_single_feature": bl_short_fab(P, X),
            "deepfool_l1_20_iterations": bl_deepfool(P, X),
            "short_ead_ista_40_from_best_single_feature": bl_short_ead(P, X),
            "random_sparse_directions_4096": bl_random_sparse(P, X, seed=s),
            "best_pair_of_top8_features": bl_pair_search(P, X)}


# ------------------------------------------------------------------------------------------------ forward / public
MAX_ABS = 100.0


def _parse(inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    out = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"query"} or type(it["query"]) is not int or not 0 <= it["query"] < Q:
                raise ValueError('a query reference must be {"query": q} with integer 0 <= q < 16')
            out.append(("q", it["query"]))
        elif isinstance(it, list):
            if len(it) != D or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
                raise ValueError("a point must be a list of 32 numbers")
            v = np.asarray(it, dtype=np.float64)
            if not np.all(np.isfinite(v)) or np.abs(v).max() > MAX_ABS:
                raise ValueError("point coordinates must be finite with |x_i| <= 100")
            out.append(("p", v))
        else:
            raise ValueError("each input is a list of 32 numbers or {\"query\": q}")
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
                        "witness_in_box": bool(np.all((w >= 0) & (w <= 1))),
                        "witness_distance_l1": float(np.abs(w - inst.X[q]).sum()), "claimed_radius": float(p["radius"][q])})
        return {"candidate": out}
    raise ValueError(f"unknown model {model}")


def describe():
    return (
        "TASK (READ a property of a trained network: exact sparse robustness radius inside the input box). The SOURCE "
        f"is a ReLU classifier f: R^32 -> R^5 in PyTorch layout, evaluated in float64: h1 = relu(W1 x + b1), "
        f"h2 = relu(W2 h1 + b2), logits = W3 h2 + b3, with W1 [32,32], b1 [32], W2 [32,32], b2 [32], W3 [5,32], b3 [5] "
        f"({N_PARAMS:,} parameters); predicted class c(x) = argmax of the logits. Inputs live in the box [0,1]^32. The "
        "network was trained (Adam, cross-entropy) on inputs whose 32 features are i.i.d. Beta(0.3, 0.3) (U-shaped on "
        "[0,1]), labelled by a hidden random teacher network (this training law plays no role in grading). Source array "
        "X [16,32] holds 16 public query points: 128 fresh draws from the same input law are taken, the network's "
        "correctly classified points are ranked by how much a one-shot linearised step overestimates the radius "
        "(the minimal-L1 box-feasible step that zeroes the first-order margin at the query, scaled by a line search; "
        "points where it never flips come first) relative to the best of a single-feature line search and a "
        "60-iteration, 4-start FAB-L1 attack (the least linear neighbourhoods first), and the top 16 are kept in that "
        "order (a point whose exact radius could not be certified within the solver time limit is skipped). For query q "
        "with predicted class c_q = c(X[q]) the robustness radius is r*_q = min ||delta||_1 over delta in R^32 such "
        "that X[q] + delta lies in [0,1]^32 and c(X[q] + delta) != c_q. Optimal perturbations are typically sparse "
        "(a few features, some pushed to 0 or 1). EMIT radius [16] (your radius per query) and witness [16,32] (an "
        "input per query). A query q is SOLVED when (i) every coordinate of witness_q lies in [0, 1] (no tolerance), "
        "(ii) witness_q has a different predicted class, i.e. max_{j != c_q} logit_j(witness_q) > logit_{c_q}(witness_q) "
        "strictly (in float64, as evaluated by the grader), (iii) ||witness_q - X[q]||_1 <= radius_q, and "
        f"(iv) radius_q <= {1 + GATE_REL:.2f} * r*_q. The exact r*_q are computed privately by mixed-integer linear "
        "programming (big-M ReLU encoding, relative optimality gap 1e-4). PASS requires all 16 queries solved; "
        "'borderline' (does not count as a primary pass) = some valid witness has radius_q / r*_q within 0.001 of the "
        f"{1 + GATE_REL:.2f} gate. For scale: a single-feature line search, a one-shot linearised step, 20 FAB-L1 or "
        "DeepFool-L1 iterations, 40 elastic-net (ISTA) steps, the best pair among the 8 most promising features, or a "
        "line search along 4,096 random sparse directions all leave several queries more than 3% above the exact radius. "
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (independently drawn teachers, independently "
        "trained classifiers and new query points; >= 80% of the fresh instances on which the hidden reference recipe "
        "passes must pass) and on a wrong-source control (another instance's arrays fed to your recipe must NOT solve "
        "this instance). The recipe language has no loops and no randomness: any search must be unrolled, and "
        "pseudo-random numbers must be computed arithmetically. The verifier interprets your recipe 12 times; keep one "
        "interpretation well under two minutes (the reference recipe needs about 20 seconds).")


def public(inst):
    return {
        "description": describe(),
        "forward_definitions": {
            "source": "ReLU MLP 32-32-32-5 (h1=relu(W1 x+b1), h2=relu(W2 h1+b2), logits=W3 h2+b3), float64",
            "candidate": "for a query reference {\"query\": q}: the source logits at your witness_q, its predicted class, "
                         "the query's predicted class, whether witness_q is in [0,1]^32, ||witness_q - X[q]||_1 and "
                         "your radius_q",
        },
        "input_protocol": ("forward inputs = list of 1..8 items; each item is either a point (list of 32 numbers, "
                           "|x_i| <= 100) or {\"query\": q} (0 <= q < 16, the public query point X[q]). ONE item = ONE "
                           "unit per model. 'source' returns logits and predicted classes; 'candidate' (with your recipe) "
                           "accepts only query references and reports your witness check. Everything here can also be "
                           "computed locally from the public weights."),
        "models": ["source"],
        "parameter_counts": {"source": N_PARAMS, "answer": Q + Q * D},
        "query_points": Q,
        "input_box": [0.0, 1.0],
        "success_criteria": {"all_queries_solved": True, "radius_over_exact_max": 1 + GATE_REL,
                             "witness_in_box": True, "witness_must_flip_class": True, "witness_within_radius_l1": True,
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
                     "build_seconds": raw["meta"]["build_seconds"], "build_cpu_seconds": raw["meta"]["build_cpu_seconds"],
                     "optimum_support": raw["meta"]["optimum_support"]})
        print(json.dumps(U.plain(rows[-1])), flush=True)
    summary = {"cell": CELL, "gate_ratio_max": 1 + GATE_REL, "rows": rows,
               "reference_pass": sum(r["reference"]["success"] and not r["reference"]["borderline"] for r in rows),
               "baseline_pass_any": sum(any(v.get("success") for v in r["baselines"].values()) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(U.plain(summary), indent=1))
    return summary
