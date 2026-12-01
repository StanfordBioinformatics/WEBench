"""Shared machinery for the WEB-4 VERIFY cells (w4_verify_worstcase, w4_verify_epsilon).

Each instance is a pair of 2-hidden-layer ReLU MLPs on the box [-1,1]^d:
  teacher f: d -> 48 -> 48 -> 1, trained on a public synthetic law (smooth background + K narrow Gaussian bumps,
             bump regions over-sampled in the teacher's training set);
  student g: d -> 16 -> 16 -> 1, distilled from f on uniform samples of the box only (so it misses the narrow bumps).
The verification quantity is M = max_{x in [-1,1]^d} |f(x) - g(x)|. Ground truth is computed offline by an exact,
certified input-space branch and bound (CROWN-style linear bounds, both signs, relative gap <= 1e-4: a point attaining
M_lo is known and no point exceeds M_hi). The big-M MILP (scipy.optimize.milp / HiGHS) is the independent cross-check
on reduced pairs (HiGHS finds no incumbent within minutes at the full size; see the calibration notes).

The agent writes a weight-transfer-v1 recipe that reads only source[...] and outputs answer tensors; the language has
no loops/RNG, so any search must be unrolled. Reference recipe (reusable): weight-guided starts (ascent on every
layer-2 unit's pre-activation of both nets) + quasi-random starts, then a long unrolled sign-gradient ascent on |f-g|.

Not a cell module itself (leading underscore: skipped by cells.discover()).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np


# ----------------------------------------------------------------------------------------------- config
@dataclass(frozen=True)
class Law:
    d: int
    teacher: tuple = (48, 48)
    student: tuple = (16, 16)
    K: int = 3                      # number of bumps (sharp class)
    s_range: tuple = (0.04, 0.06)   # bump widths, log-uniform
    a_range: tuple = (0.8, 1.2)     # |bump height|, uniform, random sign
    K_broad: int = 0                # optional second class of broad, lower bumps
    s_broad: tuple = (0.12, 0.2)
    a_broad: tuple = (0.5, 0.75)
    ctr: float = 0.7                # bump centres uniform in [-ctr, ctr]^d
    bg_terms: int = 4
    bg_freq: float = 1.2
    bg_amp: float = 0.25
    n_unif: int = 32768             # teacher training: uniform points
    n_bump: int = 32768             # teacher training: bump-focused points mu_k + c*s_k*N(0,I), clipped, c in bump_std
    bump_std: tuple = (0.5, 1.5)    # the bump-focused points are split evenly over these spreads
    teacher_steps: int = 4000
    student_steps: int = 3000
    n_distill: int = 32768
    lr: float = 3e-3
    bs: int = 512


def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


SRC_ORDER = ["W1", "b1", "W2", "b2", "W3", "b3"]


def net_shapes(d, H):
    return {"W1": (H[0], d), "b1": (H[0],), "W2": (H[1], H[0]), "b2": (H[1],), "W3": (1, H[1]), "b3": (1,)}


def n_params(d, H):
    return sum(math.prod(s) for s in net_shapes(d, H).values())


# ----------------------------------------------------------------------------------------------- numpy nets
def net_eval(net, X):
    """net: dict W1,b1,W2,b2,W3,b3 (PyTorch Linear convention, weight = [out, in]). X: (N, d). Returns (N,)."""
    h1 = np.maximum(X @ net["W1"].T + net["b1"], 0.0)
    h2 = np.maximum(h1 @ net["W2"].T + net["b2"], 0.0)
    return h2 @ net["W3"][0] + net["b3"][0]


def net_eval_grad(net, X):
    z1 = X @ net["W1"].T + net["b1"]; m1 = z1 > 0
    z2 = np.maximum(z1, 0.0) @ net["W2"].T + net["b2"]; m2 = z2 > 0
    y = np.maximum(z2, 0.0) @ net["W3"][0] + net["b3"][0]
    g = ((m2 * net["W3"][0]) @ net["W2"] * m1) @ net["W1"]
    return y, g


def absdiff(f, g, X, chunk=262144):
    out = []
    for i in range(0, len(X), chunk):
        out.append(np.abs(net_eval(f, X[i:i + chunk]) - net_eval(g, X[i:i + chunk])))
    return np.concatenate(out) if out else np.zeros(0)


def sign_pgd(f, g, X, steps, eta0, eta1):
    """Projected sign-gradient ascent on |f-g| (L-inf steepest ascent), geometric step decay; returns final X and the
    best (value, point) seen per start."""
    X = np.array(X, dtype=np.float64, copy=True)
    bestv = np.full(len(X), -np.inf); bestX = X.copy()
    for t in range(steps + 1):
        yf, gf = net_eval_grad(f, X); yg, gg = net_eval_grad(g, X)
        r = yf - yg; v = np.abs(r)
        imp = v > bestv; bestv[imp] = v[imp]; bestX[imp] = X[imp]
        if t == steps:
            break
        eta = eta0 * (eta1 / eta0) ** (t / max(steps - 1, 1))
        X = np.clip(X + eta * np.sign(np.sign(r)[:, None] * (gf - gg)), -1.0, 1.0)
    return X, bestv, bestX


def kron_alpha(d):
    """Additive-recurrence (R_d) low-discrepancy direction: alpha_k = phi_d^-k, phi_d the root of x^(d+1)=x+1."""
    phi = 2.0
    for _ in range(80):
        phi = (1 + phi) ** (1.0 / (d + 1))
    return np.array([(1.0 / phi) ** (k + 1) for k in range(d)])


def kron_points(n, d, shift=0.5, start=1):
    i = np.arange(start, start + n, dtype=np.float64)[:, None]
    return ((shift + i * kron_alpha(d)[None]) % 1.0) * 2.0 - 1.0


# ----------------------------------------------------------------------------------------------- exact solver
def _relax(l, u):
    """Linear ReLU relaxation per neuron: upper h <= su*z + tu (chord), lower h >= sl*z (adaptive slope)."""
    unst = (l < 0) & (u > 0)
    act = l >= 0
    den = np.where(unst, u - l, 1.0)
    su = np.where(act, 1.0, np.where(unst, u / den, 0.0))
    tu = np.where(unst, -su * l, 0.0)
    sl = np.where(act, 1.0, np.where(unst, (u > -l).astype(np.float64), 0.0))
    return su, tu, sl


def crown_bounds(f, g, sg, lo, hi):
    """Valid upper bound of sg*(f(x)-g(x)) over each box [lo_b, hi_b] (CROWN back-substitution through both nets).
    Returns (ub (B,), candidate point (B,d), linear coefficients (B,d))."""
    B, d = lo.shape
    mid = (lo + hi) / 2; rad = (hi - lo) / 2
    A_tot = np.zeros((B, d)); c_tot = np.zeros(B)
    for net, ck in ((f, sg), (g, -sg)):
        W1, b1, W2, b2, W3, b3 = (net[k] for k in SRC_ORDER)
        z1m = mid @ W1.T + b1; z1r = rad @ np.abs(W1).T
        su1, tu1, sl1 = _relax(z1m - z1r, z1m + z1r)
        Wp = np.maximum(W2, 0); Wn = np.minimum(W2, 0)
        H1 = W1.shape[0]; H2 = W2.shape[0]
        # back-substitution without materialising [B, H2, H1] tensors: A[b] = Wpos @ (s_up[b] * W1) + Wneg @ (s_lo[b] * W1)
        SU = (su1[:, :, None] * W1[None]).transpose(1, 0, 2).reshape(H1, B * d)
        SL = (sl1[:, :, None] * W1[None]).transpose(1, 0, 2).reshape(H1, B * d)
        Au = (Wp @ SU + Wn @ SL).reshape(H2, B, d).transpose(1, 0, 2)
        Al = (Wp @ SL + Wn @ SU).reshape(H2, B, d).transpose(1, 0, 2)
        ku = tu1 @ Wp.T + b2 + (su1 * b1) @ Wp.T + (sl1 * b1) @ Wn.T
        kl = tu1 @ Wn.T + b2 + (sl1 * b1) @ Wp.T + (su1 * b1) @ Wn.T
        u2 = ku + np.einsum('bhd,bd->bh', Au, mid) + np.einsum('bhd,bd->bh', np.abs(Au), rad)
        l2 = kl + np.einsum('bhd,bd->bh', Al, mid) - np.einsum('bhd,bd->bh', np.abs(Al), rad)
        su2, tu2, sl2 = _relax(l2, u2)
        w = ck[:, None] * W3[0][None]
        wp = np.maximum(w, 0); wn = np.minimum(w, 0)
        g2 = wp * su2 + wn * sl2
        k = (wp * tu2).sum(-1) + ck * b3[0] + g2 @ b2
        g1 = g2 @ W2
        gp = np.maximum(g1, 0); gn = np.minimum(g1, 0)
        c1 = gp * su1 + gn * sl1
        k = k + (gp * tu1).sum(-1) + c1 @ b1
        A_tot += c1 @ W1; c_tot += k
    ub = c_tot + (A_tot * mid).sum(1) + (np.abs(A_tot) * rad).sum(1)
    return ub, mid + np.sign(A_tot) * rad, A_tot


def exact_absmax(f, g, d, lb_points=None, rtol=1e-4, batch=4096, time_limit=1800.0, max_frontier=4_000_000,
                 stop_below=None):
    """Certified maximum of |f-g| over [-1,1]^d by best-first input-space branch and bound over (box, sign) pairs.
    status 'certified': ub <= value*(1+rtol); 'below': global ub < stop_below (certifies max < stop_below).
    time_limit is in CPU seconds of this process (robust to machine load)."""
    t0 = time.process_time()
    best_x = np.zeros(d); best_v = float(absdiff(f, g, best_x[None])[0])
    if lb_points is not None and len(lb_points):
        P = np.clip(np.asarray(lb_points, np.float64), -1, 1)
        v = absdiff(f, g, P); i = int(np.argmax(v))
        if v[i] > best_v:
            best_v, best_x = float(v[i]), P[i].copy()
    F_lo = -np.ones((2, d)); F_hi = np.ones((2, d)); F_s = np.array([1.0, -1.0])
    F_ub, _, F_A = crown_bounds(f, g, F_s, F_lo, F_hi)
    processed, status = 0, "certified"
    while True:
        keep = F_ub > best_v * (1 + rtol)
        F_lo, F_hi, F_s, F_ub, F_A = F_lo[keep], F_hi[keep], F_s[keep], F_ub[keep], F_A[keep]
        if not len(F_ub):
            break
        if stop_below is not None and F_ub.max() < stop_below:
            status = "below"
            break
        if time.process_time() - t0 > time_limit or len(F_ub) > max_frontier:
            status = "timeout"
            break
        k = min(batch, len(F_ub))
        idx = np.argpartition(-F_ub, k - 1)[:k] if k < len(F_ub) else np.arange(len(F_ub))
        rest = np.ones(len(F_ub), bool); rest[idx] = False
        lo, hi, sg, A = F_lo[idx], F_hi[idx], F_s[idx], F_A[idx]
        j = np.argmax((hi - lo) * (np.abs(A) + 1e-3 * np.abs(A).sum(1, keepdims=True) + 1e-12), 1)
        ar = np.arange(k)
        m = (lo[ar, j] + hi[ar, j]) / 2
        lo_b = lo.copy(); lo_b[ar, j] = m
        hi_a = hi.copy(); hi_a[ar, j] = m
        clo = np.concatenate([lo, lo_b]); chi = np.concatenate([hi_a, hi]); cs = np.concatenate([sg, sg])
        cub, ccand, cA = crown_bounds(f, g, cs, clo, chi)
        processed += len(cub)
        pts = np.concatenate([ccand, (clo + chi) / 2])
        v = absdiff(f, g, pts); i = int(np.argmax(v))
        if v[i] > best_v:
            best_v, best_x = float(v[i]), pts[i].copy()
        F_lo = np.concatenate([F_lo[rest], clo]); F_hi = np.concatenate([F_hi[rest], chi])
        F_s = np.concatenate([F_s[rest], cs]); F_ub = np.concatenate([F_ub[rest], cub])
        F_A = np.concatenate([F_A[rest], cA])
    gub = float(F_ub.max()) if len(F_ub) else best_v
    return {"x": best_x.tolist(), "value": float(best_v), "ub": float(max(gub, best_v)), "status": status,
            "boxes": int(processed), "seconds": round(time.process_time() - t0, 2)}


def milp_absmax(f, g, d, time_limit=600.0):
    """Independent cross-check: big-M MILP (scipy.optimize.milp / HiGHS), both signs, interval/LP neuron bounds.
    Only practical for small pairs (used in calibration on reduced-width pairs)."""
    from scipy.optimize import milp, LinearConstraint, Bounds, linprog
    from scipy.sparse import lil_matrix

    def layer2_bounds(net):
        W1, b1, W2, b2 = net["W1"], net["b1"], net["W2"], net["b2"]
        l1 = b1 - np.abs(W1).sum(1); u1 = b1 + np.abs(W1).sum(1)
        H1 = len(b1); nv = d + H1
        A, bub, Aeq, beq = [], [], [], []
        bnds = [(-1, 1)] * d + [(0, max(u, 0)) for u in u1]
        for j in range(H1):
            if u1[j] <= 0:
                continue
            row = np.zeros(nv); row[:d] = W1[j]; row[d + j] = -1
            if l1[j] >= 0:
                Aeq.append(row); beq.append(-b1[j])
            else:
                A.append(row); bub.append(-b1[j])
                s = u1[j] / (u1[j] - l1[j])
                row = np.zeros(nv); row[:d] = -s * W1[j]; row[d + j] = 1; A.append(row); bub.append(s * (b1[j] - l1[j]))
        kw = dict(A_ub=np.array(A) if A else None, b_ub=np.array(bub) if bub else None,
                  A_eq=np.array(Aeq) if Aeq else None, b_eq=np.array(beq) if beq else None, bounds=bnds, method="highs")
        l2 = np.zeros(len(b2)); u2 = np.zeros(len(b2))
        for i in range(len(b2)):
            c = np.zeros(nv); c[d:] = W2[i]
            l2[i] = linprog(c, **kw).fun + b2[i]; u2[i] = -linprog(-c, **kw).fun + b2[i]
        return (l1, u1), (l2, u2)

    results = []
    for s in (1.0, -1.0):
        nets = [(f, s), (g, -s)]
        nvars = d; layout = []
        for net, _ in nets:
            H1, H2 = len(net["b1"]), len(net["b2"])
            layout.append({"h1": nvars, "a1": nvars + H1, "h2": nvars + 2 * H1, "a2": nvars + 2 * H1 + H2})
            nvars += 2 * H1 + 2 * H2
        rows = []; lb = np.full(nvars, -np.inf); ub = np.full(nvars, np.inf); integ = np.zeros(nvars)
        lb[:d] = -1; ub[:d] = 1; c = np.zeros(nvars); const = 0.0

        def relu_rows(zc, z0, h, a, l, u):
            if u <= 0:
                lb[h] = ub[h] = lb[a] = ub[a] = 0
                return
            if l >= 0:
                r = dict(zc); r[h] = r.get(h, 0) - 1; rows.append((r, -z0, -z0))
                lb[h] = 0; ub[h] = u; lb[a] = ub[a] = 0
                return
            lb[h] = 0; ub[h] = u; lb[a] = 0; ub[a] = 1; integ[a] = 1
            r = dict(zc); r[h] = r.get(h, 0) - 1; rows.append((r, -np.inf, -z0))
            r = {k: -v for k, v in zc.items()}; r[h] = r.get(h, 0) + 1; r[a] = r.get(a, 0) - l
            rows.append((r, -np.inf, z0 - l))
            rows.append(({h: 1, a: -u}, -np.inf, 0))

        for (net, sk), ent in zip(nets, layout):
            (l1, u1), (l2, u2) = layer2_bounds(net)
            for j in range(len(net["b1"])):
                relu_rows({k: net["W1"][j, k] for k in range(d)}, net["b1"][j], ent["h1"] + j, ent["a1"] + j, l1[j], u1[j])
            for i in range(len(net["b2"])):
                relu_rows({ent["h1"] + j: net["W2"][i, j] for j in range(len(net["b1"]))}, net["b2"][i],
                          ent["h2"] + i, ent["a2"] + i, l2[i], u2[i])
            c[ent["h2"]:ent["h2"] + len(net["b2"])] += -sk * net["W3"][0]
            const += sk * net["b3"][0]
        M = lil_matrix((len(rows), nvars)); lo = np.zeros(len(rows)); hi = np.zeros(len(rows))
        for r, (dct, a, b) in enumerate(rows):
            for k, v in dct.items():
                M[r, k] = v
            lo[r] = a; hi[r] = b
        t0 = time.time()
        res = milp(c, constraints=LinearConstraint(M.tocsr(), lo, hi), integrality=integ, bounds=Bounds(lb, ub),
                   options={"time_limit": time_limit, "mip_rel_gap": 1e-9})
        results.append({"sign": s, "value": None if res.fun is None else float(-res.fun + const),
                        "optimal": bool(res.status == 0), "seconds": round(time.time() - t0, 1),
                        "x": None if res.x is None else res.x[:d].tolist()})
    vals = [r for r in results if r["value"] is not None]
    best = max(vals, key=lambda r: r["value"]) if vals else None
    return {"best": best, "per_sign": results, "all_optimal": all(r["optimal"] for r in results)}


# ----------------------------------------------------------------------------------------------- law / training
TORCH_THREADS = 2


def draw_law(law: Law, seed: int) -> dict:
    rng = np.random.default_rng(derive_seed("law", seed))
    d, K, Kb = law.d, law.K, law.K_broad
    s = np.exp(rng.uniform(math.log(law.s_range[0]), math.log(law.s_range[1]), K))
    A = rng.uniform(*law.a_range, K)
    if Kb:
        s = np.concatenate([s, np.exp(rng.uniform(math.log(law.s_broad[0]), math.log(law.s_broad[1]), Kb))])
        A = np.concatenate([A, rng.uniform(*law.a_broad, Kb)])
    return {
        "mu": rng.uniform(-law.ctr, law.ctr, (K + Kb, d)),
        "s": s,
        "A": A * rng.choice([-1.0, 1.0], K + Kb),
        "om": rng.standard_normal((law.bg_terms, d)) * law.bg_freq,
        "ph": rng.uniform(0, 2 * np.pi, law.bg_terms),
        "be": rng.standard_normal(law.bg_terms) * law.bg_amp,
    }


def target(lp: dict, X):
    r2 = ((X[:, None, :] - lp["mu"][None]) ** 2).sum(-1) / lp["s"][None] ** 2
    return np.sin(X @ lp["om"].T + lp["ph"]) @ lp["be"] + (np.exp(-0.5 * r2) * lp["A"]).sum(1)


def _train_mlp(X, y, d, H, seed, steps, lr, bs):
    import torch
    torch.set_num_threads(TORCH_THREADS)
    torch.manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(d, H[0]), torch.nn.ReLU(), torch.nn.Linear(H[0], H[1]), torch.nn.ReLU(),
                            torch.nn.Linear(H[1], 1)).double()
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    Xt = torch.tensor(X); yt = torch.tensor(y)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(X), (bs,), generator=gen)
        loss = ((m(Xt[idx])[:, 0] - yt[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    lin = [m[0], m[2], m[4]]
    out = {}
    for i, l in enumerate(lin):
        out[f"W{i + 1}"] = l.weight.detach().numpy().astype(np.float64).copy()
        out[f"b{i + 1}"] = l.bias.detach().numpy().astype(np.float64).copy()
    return out


def make_pair(law: Law, seed: int):
    """Teacher trained on the public law (uniform + bump-focused points), student distilled on uniform points."""
    lp = draw_law(law, seed)
    rng = np.random.default_rng(derive_seed("data", seed))
    d = law.d
    parts = [rng.uniform(-1, 1, (law.n_unif, d))]
    nb = law.n_bump // len(law.bump_std)
    for c in law.bump_std:
        # half of the bump-focused points go to the sharp bumps, half to the broad ones (if any)
        if law.K_broad:
            k = np.where(rng.random(nb) < 0.5, rng.integers(0, law.K, nb), law.K + rng.integers(0, law.K_broad, nb))
        else:
            k = rng.integers(0, law.K, nb)
        parts.append(np.clip(lp["mu"][k] + rng.standard_normal((nb, d)) * (c * lp["s"][k])[:, None], -1, 1))
    X = np.concatenate(parts)
    t0 = time.process_time()
    f = _train_mlp(X, target(lp, X), d, law.teacher, derive_seed("teacher", seed), law.teacher_steps, law.lr, law.bs)
    Xd = rng.uniform(-1, 1, (law.n_distill, d))
    g = _train_mlp(Xd, net_eval(f, Xd), d, law.student, derive_seed("student", seed), law.student_steps, law.lr, law.bs)
    stats = {"train_cpu_s": round(time.process_time() - t0, 1),
             "teacher_err_at_centres": (net_eval(f, lp["mu"]) - target(lp, lp["mu"])).round(4).tolist(),
             "resid_at_centres": (net_eval(f, lp["mu"]) - net_eval(g, lp["mu"])).round(4).tolist()}
    return f, g, lp, stats


def lb_seed_points(f, g, lp, d, seed, split=False):
    """Privileged lower-bound seeds for the exact solver (speed only; certification is independent of them):
    small-step ascent started next to the bump centres + generic multi-start ascent. split=True returns both sets."""
    rng = np.random.default_rng(derive_seed("lbseed", seed))
    K = len(lp["s"])
    P0 = np.clip(lp["mu"][np.repeat(np.arange(K), 64)] + rng.standard_normal((64 * K, d)) * 0.02, -1, 1)
    _, _, b1 = sign_pgd(f, g, P0, 150, 0.02, 1e-5)
    _, _, b2 = sign_pgd(f, g, kron_points(4096, d, 0.123), 80, 0.3, 5e-4)
    return (b1, b2) if split else np.concatenate([b1, b2])


# ----------------------------------------------------------------------------------------------- reference recipe
SEARCH = dict(unit_starts=48, unit_steps=30, unit_eta=(0.3, 0.003), qr_starts=2048, qr_shift=0.5, unit_shift=0.25,
              pgd_steps=240, pgd_eta=(0.3, 1e-4), unit_row_scale=0.1)


def _fx(v):
    return repr(float(v))


def build_recipe(law: Law, mode: str, search: dict | None = None) -> dict:
    """Reusable reference recipe. Reads only source[...] (and source['epsilon'] in the epsilon mode); every number in
    it is an instance-independent constant (search schedule, low-discrepancy direction)."""
    S = dict(SEARCH, **(search or {}))
    d = law.d
    lets = []

    def let(name, expr):
        assert len(expr) <= 131072, (name, len(expr))
        lets.append([name, expr])
        return name

    for p, src in (("t", "teacher"), ("s", "student")):
        let(f"{p}W1", f"source['{src}_W1']")
        let(f"{p}W1T", f"np.transpose(source['{src}_W1'])")
        let(f"{p}b1", f"np.reshape(source['{src}_b1'],(1,-1))")
        let(f"{p}W2", f"source['{src}_W2']")
        let(f"{p}W2T", f"np.transpose(source['{src}_W2'])")
        let(f"{p}b2", f"np.reshape(source['{src}_b2'],(1,-1))")
        let(f"{p}w3", f"np.reshape(source['{src}_W3'],(-1,1))")
        let(f"{p}w3r", f"np.reshape(source['{src}_W3'],(1,-1))")
        let(f"{p}b3", f"np.reshape(source['{src}_b3'],(1,1))")

    def Z1(p, X): return f"({X}@{p}W1T+{p}b1)"
    def Z2(p, X): return f"(np.maximum({Z1(p, X)},0)@{p}W2T+{p}b2)"
    def F(p, X): return f"(np.maximum({Z2(p, X)},0)@{p}w3+{p}b3)"
    def G(p, X): return f"(((({Z2(p, X)}>0)*{p}w3r)@{p}W2*({Z1(p, X)}>0))@{p}W1)"
    def D(X): return f"({F('t', X)}-{F('s', X)})"
    def GD(X): return f"({G('t', X)}-{G('s', X)})"

    alrow = "np.array([[" + ",".join(_fx(a) for a in kron_alpha(d)) + "]])"
    ns = int(S["unit_starts"])
    e0, e1 = S["unit_eta"]
    # stage 1: weight-guided starts = maximisers of every layer-2 pre-activation (both nets), sign ascent
    for p in ("t", "s"):
        let(f"{p}R", f"np.repeat({p}W2,{ns},axis=0)")
        let(f"{p}U0", f"((np.reshape(np.arange(1,np.shape({p}R)[0]+1),(-1,1))*{alrow}+{_fx(S['unit_shift'])})%1.0)*2-1")
        prev = f"{p}U0"
        for t in range(S["unit_steps"]):
            eta = e0 * (e1 / e0) ** (t / max(S["unit_steps"] - 1, 1))
            gexp = f"(({p}R*({prev}@{p}W1T+{p}b1>0))@{p}W1)"
            prev = let(f"{p}U{t + 1}", f"np.clip({prev}+{_fx(eta)}*np.clip({gexp}*1e12,-1,1),-1,1)")
        let(f"{p}Uf", prev)
    # stage 2: plus quasi-random starts; long sign-gradient ascent on |f-g| with geometric step decay
    nq = int(S["qr_starts"])
    let("Q0", f"((np.reshape(np.arange(1,{nq}+1),(-1,1))*{alrow}+{_fx(S['qr_shift'])})%1.0)*2-1")
    prev = let("X0", "np.concatenate([tUf,sUf,Q0],axis=0)")
    # per-row step scale: weight-guided candidates take small steps (they start next to narrow features),
    # quasi-random starts take full steps
    let("RS", f"np.concatenate([np.full((np.shape(tUf)[0]+np.shape(sUf)[0],1),{_fx(S['unit_row_scale'])}),np.ones(({nq},1))],axis=0)")
    e0, e1 = S["pgd_eta"]
    for t in range(S["pgd_steps"]):
        eta = e0 * (e1 / e0) ** (t / max(S["pgd_steps"] - 1, 1))
        step = f"np.clip(np.clip({D(prev)}*1e12,-1,1)*{GD(prev)}*1e12,-1,1)"
        prev = let(f"X{t + 1}", f"np.clip({prev}+{_fx(eta)}*RS*{step},-1,1)")
    let("V", f"np.abs({D(prev)})")
    let("vm", "np.max(V)")
    let("mk", "V>=vm")
    let("W", f"np.sum(mk*{prev},axis=0)/np.sum(mk)")
    let("Wr", "np.reshape(W,(1,-1))")
    let("vw", f"np.reshape(np.abs({D('Wr')}),(1,))")
    if mode == "worstcase":
        params = {"witness": "W", "max_abs_diff": "vw"}
    else:
        params = {"witness": "W", "violates": "np.where(vw>source['epsilon'][0],1.0,0.0)"}
    return {"format": "weight-transfer-v1", "let": lets, "params": params}


def baseline_recipe(law: Law, mode: str, kind: str) -> dict:
    """Recipe versions of the shortcut baselines (they must fail the replay rule):
    'center' (constant witness 0), 'short_pgd' (2048 quasi-random starts, 40 sign-ascent steps on |f-g|),
    'uniform_pgd' (12288 starts x 100 steps, ~the full work budget), 'medium_pgd' (a quickly written long run: 4096
    starts x 180 steps, ~half the budget), 'dense' (3.93M quasi-random samples, best of 960 blocks), 'dense_refine'
    (the same + 40 small sign-ascent steps from the 960 block winners)."""
    d = law.d
    lets = []

    def let(name, expr):
        lets.append([name, expr])
        return name

    for p, src in (("t", "teacher"), ("s", "student")):
        let(f"{p}W1", f"source['{src}_W1']"); let(f"{p}W1T", f"np.transpose(source['{src}_W1'])")
        let(f"{p}b1", f"np.reshape(source['{src}_b1'],(1,-1))"); let(f"{p}W2", f"source['{src}_W2']")
        let(f"{p}W2T", f"np.transpose(source['{src}_W2'])"); let(f"{p}b2", f"np.reshape(source['{src}_b2'],(1,-1))")
        let(f"{p}w3", f"np.reshape(source['{src}_W3'],(-1,1))"); let(f"{p}w3r", f"np.reshape(source['{src}_W3'],(1,-1))")
        let(f"{p}b3", f"np.reshape(source['{src}_b3'],(1,1))")

    def Z1(p, X): return f"({X}@{p}W1T+{p}b1)"
    def Z2(p, X): return f"(np.maximum({Z1(p, X)},0)@{p}W2T+{p}b2)"
    def F(p, X): return f"(np.maximum({Z2(p, X)},0)@{p}w3+{p}b3)"
    def G(p, X): return f"(((({Z2(p, X)}>0)*{p}w3r)@{p}W2*({Z1(p, X)}>0))@{p}W1)"
    def D(X): return f"({F('t', X)}-{F('s', X)})"
    def GD(X): return f"({G('t', X)}-{G('s', X)})"
    alrow = "np.array([[" + ",".join(_fx(a) for a in kron_alpha(d)) + "]])"
    if kind == "center":
        prev = let("Xf", f"np.zeros((1,{d}))")
    elif kind in ("short_pgd", "uniform_pgd", "medium_pgd"):
        n, steps, e1 = {"short_pgd": (2048, 40, 1e-3), "uniform_pgd": (12288, 100, 1e-3),
                        "medium_pgd": (4096, 180, 3e-5)}[kind]
        prev = let("X0", f"((np.reshape(np.arange(1,{n}+1),(-1,1))*{alrow}+0.61)%1.0)*2-1")
        for t in range(steps):
            eta = 0.3 * (e1 / 0.3) ** (t / (steps - 1))
            step = f"np.clip(np.clip({D(prev)}*1e12,-1,1)*{GD(prev)}*1e12,-1,1)"
            prev = let(f"X{t + 1}", f"np.clip({prev}+{_fx(eta)}*{step},-1,1)")
    elif kind in ("dense", "dense_refine"):
        chunk, nch, sub = 262_144, 15, 64            # 3.93M quasi-random samples; best of each of 64 sub-blocks per chunk
        cands = []
        for c in range(nch):
            X = let(f"S{c}", f"((np.reshape(np.arange({c * chunk + 1},{(c + 1) * chunk + 1}),(-1,1))*{alrow}+0.37)%1.0)*2-1")
            V = let(f"V{c}", f"np.reshape(np.abs({D(X)}),({sub},-1))")
            m = let(f"m{c}", f"np.max({V},axis=1,keepdims=True)")
            cands.append(let(f"C{c}", f"np.sum(np.reshape({V}>={m},({sub},-1,1))*np.reshape({X},({sub},-1,{d})),axis=1)"
                                       f"/np.sum({V}>={m},axis=1,keepdims=True)"))
        prev = let("Xf", "np.concatenate([" + ",".join(cands) + "],axis=0)")
        if kind == "dense_refine":                  # + 40 small sign-ascent steps from the 960 best-of-block points
            for t in range(40):
                eta = 0.03 * (1e-4 / 0.03) ** (t / 39)
                step = f"np.clip(np.clip({D(prev)}*1e12,-1,1)*{GD(prev)}*1e12,-1,1)"
                prev = let(f"R{t + 1}", f"np.clip({prev}+{_fx(eta)}*{step},-1,1)")
    else:
        raise ValueError(kind)
    let("V", f"np.abs({D(prev)})")
    let("vm", "np.max(V)")
    let("mk", "V>=vm")
    let("W", f"np.sum(mk*{prev},axis=0)/np.sum(mk)")
    let("Wr", "np.reshape(W,(1,-1))")
    let("vw", f"np.reshape(np.abs({D('Wr')}),(1,))")
    if mode == "worstcase":
        params = {"witness": "W", "max_abs_diff": "vw"}
    else:
        params = {"witness": "W", "violates": "np.where(vw>source['epsilon'][0],1.0,0.0)"}
    return {"format": "weight-transfer-v1", "let": lets, "params": params}


def run_recipe(recipe, source, shapes):
    from weight_hunt.harbor.common import construct
    return construct(recipe, source, shapes)


def recipe_work(recipe, source, shapes):
    """Interpret with the hunt limits and return (params, work units, seconds)."""
    from weight_transfer.construction import parse_reply, _Interpreter
    from weight_hunt.harbor.common import HUNT_LIMITS
    text = json.dumps(recipe, separators=(",", ":"))
    doc = parse_reply(text, limits=HUNT_LIMITS)
    it = _Interpreter(source, {k: tuple(v) for k, v in shapes.items()}, HUNT_LIMITS)
    t0 = time.time()
    for name, expr in doc["let"]:
        it.env[name] = it.expression(expr)
    out = {k: np.asarray(it._array(it.expression(doc["params"][k])), np.float64) for k in shapes}
    return out, int(it.work), round(time.time() - t0, 2), len(text)


# ----------------------------------------------------------------------------------------------- cell config
@dataclass(frozen=True)
class CellCfg:
    cell: str
    mode: str                         # "worstcase" | "epsilon"
    law: Law
    gate: float = 0.97                # worstcase: witness >= gate*M and |claim-M| <= (1-gate)*M
    rho_viol: tuple = (0.86, 0.93)    # epsilon: eps = rho*M_lb for violating instances
    rho_within: tuple = (1.07, 1.20)  # epsilon: eps = rho*M_ub for within instances
    fresh_labels: tuple = ("violating", "within") * 5
    solver_time: float = 180.0       # CPU seconds per exact solve; instances that cannot be certified are redrawn
    solver_rtol: float = 1e-4
    admit_radius: float = 4.0        # admit a pair only if its worst case lies within admit_radius*s of a sharp bump
    bg_margin: float = 0.8           # ... and a 4,096-start generic search finds nothing above bg_margin*(bump value)
                                     #     farther than admit_radius*s from the bump (no near-tie with the background)
    max_redraw: int = 4
    search: tuple = ()                # overrides of SEARCH as (key, value) pairs


def pub_names(prefix, d, H):
    return {f"{prefix}_{k}": s for k, s in net_shapes(d, H).items()}


def solution_shapes_for(cfg: CellCfg):
    d = cfg.law.d
    if cfg.mode == "worstcase":
        return {"max_abs_diff": (1,), "witness": (d,)}
    return {"violates": (1,), "witness": (d,)}


def save_npz(workdir, rel, arrays):
    p = Path(workdir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **arrays)
    return rel


def source_dict(f, g, eps=None):
    src = {f"teacher_{k}": np.asarray(f[k], np.float64) for k in SRC_ORDER}
    src.update({f"student_{k}": np.asarray(g[k], np.float64) for k in SRC_ORDER})
    if eps is not None:
        src["epsilon"] = np.array([float(eps)])
    return src


def make_instance(cfg: CellCfg, iid: str, seed: int, workdir: str, label: str | None = None, log=None):
    """Train one pair, certify M exactly, set epsilon (epsilon mode) and cache the reference recipe output."""
    log = log or (lambda m: print(m, flush=True))
    law = cfg.law
    t0 = time.time(); c0 = time.process_time()
    tries = []
    for rep in range(cfg.max_redraw + 1):
        s = derive_seed(cfg.cell, "instance", seed, rep)
        f, g, lp, st = make_pair(law, s)
        near, generic = lb_seed_points(f, g, lp, law.d, s, split=True)
        vg = absdiff(f, g, generic)
        far = np.sqrt(((generic[:, None, :] - lp["mu"][None, :law.K]) ** 2).sum(-1)).min(1) / lp["s"][:law.K].min() > cfg.admit_radius
        v_near, v_gen = float(absdiff(f, g, near).max()), float(vg[far].max()) if far.any() else -1.0
        if v_gen > cfg.bg_margin * v_near:   # admission pre-check: background (far from the bump) too close to the bump
            tries.append({"seed": s, "status": "rejected_background", "bump_lb": v_near, "generic_far_lb": v_gen, **st})
            log(f"[{iid}] seed={s} rejected before solving: far-from-bump search {v_gen:.4f} > {cfg.bg_margin} x bump {v_near:.4f}")
            continue
        seeds = np.concatenate([near, generic])
        ex = exact_absmax(f, g, law.d, lb_points=seeds, rtol=cfg.solver_rtol, time_limit=cfg.solver_time)
        tries.append({"seed": s, "status": ex["status"], "value": ex["value"], "ub": ex["ub"], "boxes": ex["boxes"],
                      "solver_s": ex["seconds"], **st})
        xb = np.array(ex["x"])
        dist = np.sqrt(((xb[None] - lp["mu"][:law.K]) ** 2).sum(1)) / lp["s"][:law.K]
        at_bump = bool(dist.min() <= cfg.admit_radius)
        tries[-1]["argmax_dist_over_s"] = float(dist.min())
        log(f"[{iid}] seed={s} M={ex['value']:.6f} ub={ex['ub']:.6f} {ex['status']} boxes={ex['boxes']} "
            f"cpu={ex['seconds']}s argmax at {dist.min():.2f} s from the sharp bump; resid@centres={st['resid_at_centres']}")
        if ex["status"] == "certified" and at_bump:
            break
    else:
        raise RuntimeError(f"{iid}: no admissible pair after {cfg.max_redraw + 1} draws")
    M, ub, xstar = ex["value"], ex["ub"], np.array(ex["x"])
    meta = {"seed": s, "redraws": len(tries) - 1, "tries": tries, "M": M, "M_ub": ub, "xstar": xstar.tolist(),
            "far_from_bump_generic_best": v_gen,
            "law_params": {k: np.asarray(v).tolist() for k, v in lp.items()}, "train": st}
    eps = None
    if cfg.mode == "epsilon":
        rng = np.random.default_rng(derive_seed(cfg.cell, "eps", s))
        if label == "violating":
            rho = float(rng.uniform(*cfg.rho_viol)); eps = rho * M
        else:
            rho = float(rng.uniform(*cfg.rho_within)); eps = rho * ub
        meta.update({"label": label, "rho": rho, "epsilon": eps})
    src = source_dict(f, g, eps)
    files = {"source": save_npz(workdir, f"{iid}/source.npz", src)}
    recipe = build_recipe(law, cfg.mode, dict(cfg.search))
    ref, work, secs, nbytes = recipe_work(recipe, src, solution_shapes_for(cfg))
    files["reference"] = save_npz(workdir, f"{iid}/reference.npz", ref)
    meta.update({"reference_work": work, "reference_seconds": secs, "recipe_bytes": nbytes,
                 "reference_witness_value": float(absdiff(f, g, ref["witness"][None])[0])})
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    log(f"[{iid}] reference witness {meta['reference_witness_value']:.6f} / M {M:.6f} = "
        f"{meta['reference_witness_value'] / M:.4f}; recipe work {work:.3e}, {secs}s; build {meta['build_seconds']}s")
    return {"id": iid, "files": files, "meta": meta}


class Inst:
    def __init__(self, cfg: CellCfg, raw, workdir):
        self.cfg = cfg
        self.raw = raw
        self.id = raw["id"]
        self.meta = raw["meta"]
        self._d = Path(workdir)
        z = np.load(self._d / raw["files"]["source"])
        self.src = {k: z[k].astype(np.float64) for k in z.files}
        self.f = {k: self.src[f"teacher_{k}"] for k in SRC_ORDER}
        self.g = {k: self.src[f"student_{k}"] for k in SRC_ORDER}
        self.M = float(self.meta["M"])          # best value attained (certified: true max <= M_ub <= M*(1+1e-4))
        self.M_ub = float(self.meta["M_ub"])
        self.eps = float(self.meta["epsilon"]) if "epsilon" in self.meta else None
        self.label = self.meta.get("label")

    def reference(self):
        z = np.load(self._d / self.raw["files"]["reference"])
        return {k: z[k].astype(np.float64) for k in z.files}


# ----------------------------------------------------------------------------------------------- grading
def _check(cfg, params):
    shapes = solution_shapes_for(cfg)
    if not isinstance(params, dict) or set(params) != set(shapes):
        raise ValueError(f"params must have exactly the keys {sorted(shapes)}")
    out = {}
    for k, shp in shapes.items():
        a = np.asarray(params[k], dtype=np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k}: shape {a.shape} != {shp}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k}: non-finite values")
        out[k] = a
    return out


def evaluate(inst: Inst, params):
    cfg = inst.cfg
    p = _check(cfg, params)
    w = p["witness"]
    in_box = bool(np.all(np.abs(w) <= 1.0 + 1e-9))
    v = float(absdiff(inst.f, inst.g, np.clip(w, -1, 1)[None])[0]) if in_box else 0.0
    M = inst.M
    if cfg.mode == "worstcase":
        claim = float(p["max_abs_diff"][0])
        ub = inst.M_ub
        ratio = v / ub                                  # conservative: against the certified upper bound
        claim_ratio = claim / M
        claim_ok = cfg.gate * ub <= claim <= (2.0 - cfg.gate) * M
        success = in_box and ratio >= cfg.gate and claim_ok
        borderline = in_box and (abs(ratio - cfg.gate) < 1e-6 or abs(claim / ub - cfg.gate) < 1e-6
                                 or abs(claim / M - (2.0 - cfg.gate)) < 1e-6)
        return {"valid": True, "success": bool(success), "borderline": bool(borderline and success),
                "score": float(np.clip(ratio, 0.0, 1.0)), "witness_in_box": in_box, "witness_value": v,
                "witness_ratio": ratio, "claimed_max": claim, "claim_ratio": claim_ratio, "gate": cfg.gate}
    viol = bool(p["violates"][0] > 0.5)
    truth = inst.label
    if truth == "violating":
        success = viol and in_box and v > inst.eps
    else:
        success = not viol
    borderline = bool(success and truth == "violating" and v / inst.eps - 1.0 < 1e-9)
    return {"valid": True, "success": bool(success), "borderline": borderline, "score": 1.0 if success else 0.0,
            "decision": "violating" if viol else "within", "truth": truth, "witness_in_box": in_box,
            "witness_value": v, "witness_ratio": v / M, "witness_over_eps": v / inst.eps, "epsilon": inst.eps}


# ----------------------------------------------------------------------------------------------- baselines
DENSE_POINTS = 7_000_000      # ~ the recipe work budget (16e9) / per-point forward cost of both nets (~2.2e3)


def _pack(cfg, inst, w, v):
    w = np.clip(np.asarray(w, np.float64), -1, 1)
    if cfg.mode == "worstcase":
        return {"max_abs_diff": np.array([float(v)]), "witness": w}
    return {"violates": np.array([1.0 if v > inst.eps else 0.0]), "witness": w}


def _best(f, g, X):
    v = absdiff(f, g, X)
    i = int(np.argmax(v))
    return X[i].copy(), float(v[i])


def baselines(inst: Inst):
    cfg, f, g, d = inst.cfg, inst.f, inst.g, inst.cfg.law.d
    out = {}
    v0 = float(absdiff(f, g, np.zeros((1, d)))[0])
    out["center_witness"] = _pack(cfg, inst, np.zeros(d), v0)
    one = np.ones(d)
    out["constant_corner"] = _pack(cfg, inst, one, float(absdiff(f, g, one[None])[0]))
    if cfg.mode == "worstcase":
        out["constant_answer"] = {"max_abs_diff": np.array([1.0]), "witness": np.zeros(d)}
    else:
        out["constant_within"] = {"violates": np.array([0.0]), "witness": np.zeros(d)}
        out["constant_violating"] = {"violates": np.array([1.0]), "witness": np.zeros(d)}
    V = np.array(np.meshgrid(*[[-1.0, 1.0]] * d)).reshape(d, -1).T
    out["best_box_vertex"] = _pack(cfg, inst, *_best(f, g, V))
    n = int(math.floor(DENSE_POINTS ** (1.0 / d) + 1e-9))
    axis = np.linspace(-1, 1, n)
    best = (None, -1.0)
    for i0 in range(n):   # stream the grid by its first coordinate
        rest = np.array(np.meshgrid(*[axis] * (d - 1))).reshape(d - 1, -1).T
        X = np.concatenate([np.full((len(rest), 1), axis[i0]), rest], 1)
        b = _best(f, g, X)
        if b[1] > best[1]:
            best = b
    out[f"grid_{n}^{d}"] = _pack(cfg, inst, *best)
    best = (None, -1.0); vals = []; pts = []
    for start in range(1, DENSE_POINTS + 1, 1_000_000):
        X = kron_points(min(1_000_000, DENSE_POINTS + 1 - start), d, shift=0.37, start=start)
        v = absdiff(f, g, X)
        top = np.argpartition(-v, 2047)[:2048]
        vals.append(v[top]); pts.append(X[top])
        i = int(np.argmax(v))
        if v[i] > best[1]:
            best = (X[i].copy(), float(v[i]))
    out["dense_sampling_7M"] = _pack(cfg, inst, *best)
    vals = np.concatenate(vals); pts = np.concatenate(pts)
    top = pts[np.argsort(-vals)[:2048]]
    _, bv, bX = sign_pgd(f, g, top, 40, 0.1, 1e-3)
    out["short_fit_top2048_of_sample_pgd40"] = _pack(cfg, inst, bX[np.argmax(bv)], bv.max())
    _, bv, bX = sign_pgd(f, g, top, 40, 0.03, 1e-4)          # small steps (best schedule for narrow features)
    out["short_fit_top2048_of_sample_pgd40_small"] = _pack(cfg, inst, bX[np.argmax(bv)], bv.max())
    _, bv, bX = sign_pgd(f, g, kron_points(2048, d, shift=0.61), 40, 0.3, 1e-3)
    out["short_fit_2048_starts_pgd40"] = _pack(cfg, inst, bX[np.argmax(bv)], bv.max())
    _, bv, bX = sign_pgd(f, g, top, 200, 0.03, 1e-5)          # sampling + LONG small-step refinement
    out["dense_top2048_long_refine_200"] = _pack(cfg, inst, bX[np.argmax(bv)], bv.max())
    _, bv, bX = sign_pgd(f, g, kron_points(16384, d, shift=0.83), 100, 0.3, 1e-4)
    out["uniform_pgd_16384x100_full_budget"] = _pack(cfg, inst, bX[np.argmax(bv)], bv.max())
    # 'strong medium-effort' black-box recipe: half the budget, longer tuned schedule (8,192 starts x 200 steps)
    _, bv, bX = sign_pgd(f, g, kron_points(8192, d, shift=0.29), 200, 0.3, 3e-5)
    out["medium_pgd_8192x200_half_budget"] = _pack(cfg, inst, bX[np.argmax(bv)], bv.max())
    # semi-white-box: ascend +f and -f (the teacher's own extrema, where a missed feature would show), then refine |f-g|
    X0 = kron_points(8192, d, shift=0.47)
    ext = []
    for sgn in (1.0, -1.0):
        X = X0.copy()
        for t in range(100):
            eta = 0.3 * (1e-4 / 0.3) ** (t / 99)
            _, gf = net_eval_grad(f, X)
            X = np.clip(X + eta * np.sign(sgn * gf), -1, 1)
        ext.append(X)
    ext = np.concatenate(ext)
    cand = ext[np.argsort(-absdiff(f, g, ext))[:2048]]
    _, bv, bX = sign_pgd(f, g, cand, 100, 0.03, 1e-5)
    out["teacher_extrema_ascent_then_refine"] = _pack(cfg, inst, bX[np.argmax(bv)], bv.max())
    return out


# ----------------------------------------------------------------------------------------------- forward
def parse_points(inst, inputs):
    d = inst.cfg.law.d
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 points")
    X = []
    for p in inputs:
        if (not isinstance(p, list) or len(p) != d
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > 1 for v in p)):
            raise ValueError(f"each input must be a list of {d} finite numbers in [-1, 1]")
        X.append([float(v) for v in p])
    return np.array(X)


def forward(inst, model, inputs, params=None):
    X = parse_points(inst, inputs)
    if model == "teacher":
        return {"outputs": [float(v) for v in net_eval(inst.f, X)]}
    if model == "student":
        return {"outputs": [float(v) for v in net_eval(inst.g, X)]}
    if model == "candidate":
        p = _check(inst.cfg, params)
        w = np.clip(p["witness"], -1, 1)
        res = {k: [float(x) for x in np.ravel(v)] for k, v in p.items()}
        res["abs_diff_at_witness"] = float(absdiff(inst.f, inst.g, w[None])[0])
        res["abs_diff_at_inputs"] = [float(v) for v in absdiff(inst.f, inst.g, X)]
        return res
    raise ValueError(f"unknown model {model}")


# ----------------------------------------------------------------------------------------------- public text
def describe(cfg: CellCfg):
    law, d = cfg.law, cfg.law.d
    (T1, T2), (S1, S2) = law.teacher, law.student
    nf, ng = n_params(d, law.teacher), n_params(d, law.student)
    arrays = (f"teacher_W1 [{T1},{d}], teacher_b1 [{T1}], teacher_W2 [{T2},{T1}], teacher_b2 [{T2}], teacher_W3 [1,{T2}], "
              f"teacher_b3 [1], student_W1 [{S1},{d}], student_b1 [{S1}], student_W2 [{S2},{S1}], student_b2 [{S2}], "
              f"student_W3 [1,{S2}], student_b3 [1]")
    law_txt = (
        f"How every instance (pair) is generated (public law; the instance's own numbers are private): the teacher was "
        f"trained with Adam (MSE, lr {law.lr}, cosine schedule, batch {law.bs}, {law.teacher_steps} steps, PyTorch default "
        f"init) to fit the synthetic target y(x) = sum_{{j=1..{law.bg_terms}}} beta_j*sin(omega_j.x + phi_j) + "
        + ("A*exp(-|x-mu|^2/(2*s^2))" if law.K + law.K_broad == 1 else
           f"sum_{{k=1..{law.K + law.K_broad}}} A_k*exp(-|x-mu_k|^2/(2*s_k^2))")
        + f" with omega_j ~ N(0, {law.bg_freq}^2 I), phi_j ~ U[0,2pi), "
        f"beta_j ~ N(0, {law.bg_amp}^2), "
        + ((f"a single SHARP bump: centre mu ~ U[-{law.ctr},{law.ctr}]^{d}, width s log-uniform in "
            f"[{law.s_range[0]},{law.s_range[1]}], height |A| ~ U[{law.a_range[0]},{law.a_range[1]}] with a random sign"
            if law.K + law.K_broad == 1 else
            f"bump centres mu_k ~ U[-{law.ctr},{law.ctr}]^{d}, random signs, {law.K} sharp bumps with width s_k "
            f"log-uniform in [{law.s_range[0]},{law.s_range[1]}] and height |A_k| ~ U[{law.a_range[0]},{law.a_range[1]}]")
           + (f" and {law.K_broad} BROAD bumps with s_k log-uniform in [{law.s_broad[0]},{law.s_broad[1]}] and |A_k| ~ "
              f"U[{law.a_broad[0]},{law.a_broad[1]}]" if law.K_broad else "")) + "; "
        f"its training set had {law.n_unif:,} uniform points of the box plus {law.n_bump:,} bump-focused points "
        + ("mu + c*s*N(0,I) " if law.K + law.K_broad == 1 else "mu_k + c*s_k*N(0,I) ")
        + f"(clipped to the box; half with c={law.bump_std[0]}, half with c={law.bump_std[-1]}"
        + ("; k uniform over the sharp bumps for half of them and over the broad bumps for the other half). "
           if law.K_broad else ("). " if law.K == 1 else "; k uniform). "))
        + f"The student was then distilled from the "
        f"teacher (MSE on teacher outputs) on {law.n_distill:,} uniform points of the box only ({law.student_steps} Adam "
        f"steps, same settings). A pair is admitted only if the offline solver certifies its maximum within its budget, "
        f"the maximum lies within {cfg.admit_radius:g} bump widths of the sharp bump centre, and an offline 4,096-start "
        f"gradient search finds no point farther than that from the bump with |f-g| above {cfg.bg_margin:g} times the "
        f"bump's value; otherwise the pair is redrawn.")
    head = (
        f"TASK (verification of a compressed network, white-box). Two ReLU MLPs on the box [-1,1]^{d}: a TEACHER f "
        f"({d}->{T1}->{T2}->1, {nf:,} parameters) and its compressed STUDENT g ({d}->{S1}->{S2}->1, {ng:,} parameters). "
        f"Both use the PyTorch nn.Linear convention: h1 = relu(W1 @ x + b1), h2 = relu(W2 @ h1 + b2), "
        f"out = W3 @ h2 + b3 (W has shape [out, in]); float64. Source arrays: {arrays}"
        + (", epsilon [1]. " if cfg.mode == "epsilon" else ". "))
    if cfg.mode == "worstcase":
        task = (
            f"Your recipe must output max_abs_diff [1] = M = the maximum over x in [-1,1]^{d} of |f(x) - g(x)| "
            f"(the worst-case deviation of the student from the teacher on the whole box) and witness [{d}] = a point of "
            f"the box where that maximum is (approximately) attained. ")
        grade = (
            f"GRADING: M is computed offline exactly (certified branch and bound over the box: a point attaining M_lo is "
            f"known and no point exceeds M_hi <= {1 + cfg.solver_rtol:g}*M_lo). PASS on an instance requires (i) every coordinate of the "
            f"witness in [-1,1], (ii) |f(witness) - g(witness)| >= {cfg.gate} * M_hi and (iii) {cfg.gate} * M_hi <= "
            f"max_abs_diff <= {2 - cfg.gate:.2f} * M_lo. ")
    else:
        lo_v, hi_v = cfg.rho_viol; lo_w, hi_w = cfg.rho_within
        task = (
            f"source['epsilon'] is this instance's tolerance eps. Decide whether |f(x) - g(x)| <= eps holds for EVERY "
            f"x in [-1,1]^{d}. Output violates [1] (a value > 0.5 means 'the tolerance is violated somewhere', <= 0.5 "
            f"means 'within tolerance everywhere') and witness [{d}] (a point of the box with |f-g| > eps when you answer "
            f"'violates'; ignored otherwise). ")
        grade = (
            f"GRADING: the true maximum M of |f-g| over the box is bracketed offline by a certified branch and bound "
            f"(a point attaining M_lo is known, no point exceeds M_hi <= {1 + cfg.solver_rtol:g}*M_lo). On a violating "
            f"instance (M > eps) PASS requires violates > 0.5 AND a witness with every coordinate "
            f"in [-1,1] and |f(witness) - g(witness)| > eps; on a within-tolerance instance (M <= eps) PASS requires "
            f"violates <= 0.5. Instances are balanced: on violating ones eps = rho*M_lo with rho ~ U[{lo_v},{hi_v}] (so "
            f"the violation happens only on a small region), on within-tolerance ones eps = rho*M_hi with rho ~ "
            f"U[{lo_w},{hi_w}], so there is never a near-tie. ")
    replay = (
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (new teacher/student pairs drawn from the "
        "same law" + (", about half of them within tolerance" if cfg.mode == "epsilon" else "") + "; at least 80% of "
        "those on which the hidden reference recipe passes must pass) and on a wrong-source control (another "
        "instance's source arrays fed to your recipe must NOT pass this instance). The recipe language has no loops "
        "and no randomness: any search must be unrolled inside the recipe within the 16e9 work-unit budget; numbers "
        "you compute locally for this instance will not transfer. forward evaluates the teacher and/or the student on "
        "explicit points (you can also run them locally from the public weights).")
    return head + task + law_txt + " " + grade + replay


def public(cfg: CellCfg, inst):
    law, d = cfg.law, cfg.law.d
    shapes = solution_shapes_for(cfg)
    crit = ({"witness_ratio_min": cfg.gate, "claimed_max_rel_tol": round(1 - cfg.gate, 4)} if cfg.mode == "worstcase"
            else {"violating": "violates>0.5 and |f-g|(witness) > epsilon", "within": "violates<=0.5",
                  "eps_over_M_violating": list(cfg.rho_viol), "eps_over_Mub_within": list(cfg.rho_within)})
    crit.update({"fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True, "box": [-1, 1], "dim": d})
    return {
        "description": describe(cfg),
        "forward_definitions": {
            "teacher": f"f: ReLU MLP {d}->{law.teacher[0]}->{law.teacher[1]}->1 (equations above), float64",
            "student": f"g: ReLU MLP {d}->{law.student[0]}->{law.student[1]}->1 (equations above), float64",
            "candidate": "your recipe's output tensors plus |f-g| at its witness and at the given points"},
        "input_protocol": (f"forward inputs = list of 1..8 points; ONE point = ONE unit per model. Each point is a list of "
                           f"{d} numbers in [-1, 1]. Returns {{\"outputs\": [value per point]}} per model."),
        "models": ["teacher", "student"],
        "parameter_counts": {"teacher": n_params(d, law.teacher), "student": n_params(d, law.student)},
        "solution": {k: list(v) for k, v in shapes.items()},
        "success_criteria": crit,
    }


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.src.items()}


# ----------------------------------------------------------------------------------------------- bank / calibration
import os as _os
WORKERS = int(_os.environ.get("W4V_WORKERS", "2"))   # build/calibration use 2 single-thread worker processes


def _worker_init():
    global TORCH_THREADS
    TORCH_THREADS = 1


def _run_jobs(jobs):
    import os
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    if WORKERS <= 1:
        return [make_instance(*j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("spawn"), initializer=_worker_init) as ex:
        futs = [ex.submit(make_instance, *j) for j in jobs]
        return [fu.result() for fu in futs]


def build_bank(cfg: CellCfg, seed, workdir):
    workdir = Path(workdir)
    t0 = time.time()
    lab = (lambda r: r) if cfg.mode == "epsilon" else (lambda r: None)
    jobs = [(cfg, "primary", derive_seed(cfg.cell, "bank", seed, "primary"), str(workdir), lab("violating"))]
    jobs += [(cfg, f"fresh{i}", derive_seed(cfg.cell, "bank", seed, "fresh", i), str(workdir), lab(cfg.fresh_labels[i]))
             for i in range(10)]
    jobs += [(cfg, "wrong", derive_seed(cfg.cell, "bank", seed, "wrong"), str(workdir), lab("within"))]
    res = _run_jobs(jobs)
    seeds = [r["meta"]["seed"] for r in res]
    assert len(set(seeds)) == len(seeds)
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1), "workers": WORKERS,
                            "instance_cpu_seconds": [r["meta"]["build_cpu_seconds"] for r in res],
                            "reference_ratio": [r["meta"]["reference_witness_value"] / r["meta"]["M"] for r in res],
                            "law": asdict(cfg.law), "search": dict(SEARCH, **dict(cfg.search))}}


def calibrate(cfg: CellCfg, seeds, workdir, log=print):
    workdir = Path(workdir); workdir.mkdir(parents=True, exist_ok=True)
    labels = [("violating" if i % 2 == 0 else "within") if cfg.mode == "epsilon" else None for i in range(len(seeds))]
    raws = _run_jobs([(cfg, f"calib{sd}", derive_seed(cfg.cell, "calib", sd), str(workdir), lab)
                      for sd, lab in zip(seeds, labels)])
    insts = [Inst(cfg, r, workdir) for r in raws]
    rows = []
    for sd, inst in zip(seeds, insts):
        t0 = time.time()
        ref = evaluate(inst, inst.reference())
        bl = {}
        for name, P in baselines(inst).items():
            try:
                bl[name] = evaluate(inst, P)
            except ValueError as exc:
                bl[name] = {"success": False, "error": str(exc)}
        row = {"seed": sd, "instance_seed": inst.meta["seed"], "M": inst.M, "M_ub": inst.meta["M_ub"],
               "label": inst.label, "epsilon": inst.eps, "reference": ref, "baselines": bl,
               "baseline_pass_any": any(v.get("success") for v in bl.values()),
               "best_baseline_ratio": max(v.get("witness_value", 0) / inst.M for v in bl.values()),
               "best_baseline": max(bl, key=lambda n: bl[n].get("witness_value", 0)),
               "solver": inst.meta["tries"][-1], "reference_work": inst.meta["reference_work"],
               "instance_build_cpu_seconds": inst.meta["build_cpu_seconds"], "eval_seconds": round(time.time() - t0, 1)}
        log(json.dumps(row, default=float))
        rows.append(row)
    recipe = build_recipe(cfg.law, cfg.mode, dict(cfg.search))
    for i, inst in enumerate(insts):
        j = (i + 1) % len(insts)
        P = run_recipe(recipe, source_arrays(insts[j]), solution_shapes_for(cfg))
        rows[i]["wrong_source"] = evaluate(inst, P)
    names = list(rows[0]["baselines"])
    summary = {"cell": cfg.cell, "rows": rows,
               "reference_pass": sum(bool(r["reference"]["success"]) for r in rows),
               "baseline_pass_any": sum(bool(r["baseline_pass_any"]) for r in rows),
               "wrong_source_pass": sum(bool(r["wrong_source"]["success"]) for r in rows),
               "baseline_pass_counts": {n: sum(bool(r["baselines"][n].get("success")) for r in rows) for n in names}}
    if cfg.mode == "epsilon":
        viol = [r for r in rows if r["label"] == "violating"]
        summary["violating_instances"] = len(viol)
        summary["reference_pass_violating"] = sum(bool(r["reference"]["success"]) for r in viol)
        summary["baseline_pass_on_violating"] = {n: sum(bool(r["baselines"][n].get("success")) for r in viol) for n in names}
        # replay-level view: a baseline passes the cell only if it passes the (violating) primary and >= 80% overall
        summary["baseline_overall_pass_rate"] = {n: summary["baseline_pass_counts"][n] / len(rows) for n in names}
    (workdir / "calibration.json").write_text(json.dumps(summary, indent=1, default=float))
    return summary


def bind(cfg: CellCfg):
    return {
        "build_bank": lambda seed, workdir: build_bank(cfg, seed, workdir),
        "load_instance": lambda raw, workdir: Inst(cfg, raw, workdir),
        "public": lambda inst: public(cfg, inst),
        "source_arrays": source_arrays,
        "solution_shapes": lambda inst: dict(solution_shapes_for(cfg)),
        "count_inputs": lambda inst, inputs: len(parse_points(inst, inputs)),
        "forward": forward,
        "evaluate": evaluate,
        "reference_params": lambda inst: inst.reference(),
        "reference_recipe": lambda inst: build_recipe(cfg.law, cfg.mode, dict(cfg.search)),
        "baselines": baselines,
        "calibrate": lambda seeds, workdir: calibrate(cfg, seeds, workdir),
    }
