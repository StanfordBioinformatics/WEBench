"""Shared helpers for the web4 CONSTRUCT cells (w4_construct_pde, w4_construct_dynamics).

The reference recipes of both cells end with the same unrolled optimiser, emitted here as weight-transfer-v1 lets:
Kronecker-factored Gauss-Newton (K-FAC) steps on the two hidden layers of a tanh MLP din->H->H->D, with the linear
read-out re-solved by least squares at every step (variable projection). Per step three lets:
  g{k} = (forward activations [A1|A2], SVD of the read-out Gram matrix)
  e{k} = SVD of blockdiag(S1, S2, Ax, A1f)          (Kronecker factors of the Gauss-Newton blocks)
  t{k+1} = t{k} + [S1^-1 G1 Ax^-1 | S2^-1 G2 A1f^-1] (pi-damped, damping read off the SVD per block)
Not a cell module (leading underscore: skipped by cells.discover()).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np


def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def save_npz(workdir, rel, arrays):
    p = Path(workdir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **arrays)
    return rel


def fnum(v, sig=10):
    v = float(v)
    if v == 0.0:
        return "0.0"
    s = f"{v:.{sig}g}"
    if "e" not in s and "." not in s:
        s += ".0"
    return s


def const_array(values, sig=8):
    """np.array([...]) literal for a 1-D array (keeps AST nodes ~1 per number)."""
    return "np.array([" + ",".join(fnum(v, sig) for v in np.asarray(values, np.float64).ravel()) + "])"


class Lets:
    def __init__(self):
        self.items = []
        self.names = set()

    def add(self, name, expr):
        assert name not in self.names, name
        assert len(expr) <= 131_072, (name, len(expr))
        self.items.append([name, expr])
        self.names.add(name)
        return name


# --------------------------------------------------------------------------------------------- MLP (NumPy)
def mlp_hidden(params, X):
    A1 = np.tanh(X @ params["W1"].T + params["b1"])
    return np.tanh(A1 @ params["W2"].T + params["b2"])


def mlp_forward(params, X):
    return mlp_hidden(params, X) @ params["W3"].T + params["b3"]


def check_params(params, shapes):
    if not isinstance(params, dict) or set(params) != set(shapes):
        raise ValueError(f"params must have exactly the keys {sorted(shapes)}")
    out = {}
    for k, shp in shapes.items():
        a = np.asarray(params[k], dtype=np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k}: shape {a.shape} != {tuple(shp)}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k}: non-finite values")
        out[k] = a
    return out


def boot_ratio_ci(err2, ref2, n_boot=2000, seed=12345, chunk=250):
    """95% bootstrap CI of sqrt(sum err2 / sum ref2) over i.i.d. points."""
    rng = np.random.default_rng(seed)
    n = len(err2)
    vals = []
    for _ in range(n_boot // chunk):
        idx = rng.integers(0, n, (chunk, n))
        vals.append(np.sqrt(err2[idx].sum(1) / ref2[idx].sum(1)))
    vals = np.concatenate(vals)
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


# ----------------------------------------------------------------------------- unrolled K-FAC (recipe lets)
def kfac_lets(L, *, X, Y, BW, M, H, din, D, th0, steps, gam, rho=1e-9, prefix="k"):
    """Append K-FAC + variable-projection steps (4 lets per step). X (M,din), Y (M,D), BW (M,1) or None: names of
    existing lets; th0: name of the initial hidden matrix (H, din+H+2) = [W1 | b1 | W2 | b2].
    Damping (pi-damping, Martens & Grosse 2015): S-factors get + sqrt(gam*mS/mA)*I and A-factors + sqrt(gam*mA/mS)*I,
    m = mean eigenvalue (trace/dim) of the factor; targets are normalised, so gam is an absolute constant.
    Returns (name of final hidden matrix, expression of the final read-out w (H+1, D))."""
    n_a = din + 1
    nb = 2 * H + n_a + H + 1
    W2 = lambda t: f"{t}[:,{din + 1}:{din + 1 + H}]"
    bwm = f"{BW}*" if BW else ""
    ridge = f"({rho}*np.sum({BW}*{BW}))" if BW else f"{rho * M}"
    sel = f"{prefix}sel"
    L.add(sel, f"np.concatenate([np.eye({H}),np.eye({H})],axis=1)")
    t = th0
    for k in range(steps + 1):
        g = f"{prefix}g{k}"
        a1 = f"np.tanh({X}@np.transpose({t}[:,0:{din}])+np.reshape({t}[:,{din}],(1,{H})))"
        a2 = f"np.tanh({a1}@np.transpose({W2(t)})+np.reshape({t}[:,{din + 1 + H}],(1,{H})))"
        F = f"(np.concatenate([{a2},np.ones(({M},1))],axis=1)*{BW})" if BW else f"np.concatenate([{a2},np.ones(({M},1))],axis=1)"
        L.add(g, f"(np.concatenate([{a1},{a2}],axis=1),np.linalg.svd(np.transpose({F})@{F}+{ridge}*np.eye({H + 1})))")
        A1 = f"{g}[0][:,0:{H}]"
        A2 = f"{g}[0][:,{H}:{2 * H}]"
        Fk = f"(np.concatenate([{A2},np.ones(({M},1))],axis=1)*{BW})" if BW else f"np.concatenate([{A2},np.ones(({M},1))],axis=1)"
        w = (f"(np.transpose({g}[1][2])@((np.transpose({g}[1][0])@(np.transpose({Fk})@{Y}))"
             f"/np.reshape({g}[1][1],({H + 1},1))))")
        if k == steps:
            return t, w
        # f{k}: [d1 | d2 | r] stacked over outputs, (D*M, 2H+1)
        if D > 1:
            d2 = (f"np.reshape(np.reshape(np.transpose({w}[0:{H},:]),({D},1,{H}))*np.reshape({bwm}(1-{A2}**2),(1,{M},{H})),"
                  f"({D * M},{H}))")
            s1d = f"np.tile(1-{A1}**2,({D},1))"
            rs = f"np.reshape(np.transpose({Y}-{Fk}@{w}),({D * M},1))"
        else:
            d2 = f"({bwm}np.reshape({w}[0:{H},0],(1,{H}))*(1-{A2}**2))"
            s1d = f"(1-{A1}**2)"
            rs = f"({Y}-{Fk}@{w})"
        f = f"{prefix}f{k}"
        L.add(f, f"np.concatenate([(({d2})@{W2(t)})*{s1d},{d2},{rs}],axis=1)")
        d1 = f"{f}[:,0:{H}]"
        d2 = f"{f}[:,{H}:{2 * H}]"
        r = f"{f}[:,{2 * H}:{2 * H + 1}]"
        a1h = f"np.concatenate([{A1},np.ones(({M},1))],axis=1)"
        a1t = f"np.tile({a1h},({D},1))" if D > 1 else a1h
        xa = f"np.tile({prefix}xa,({D},1))" if D > 1 else f"{prefix}xa"
        # e{k}: SVD of blockdiag(S1, S2, Ax, A1f) with pi-damping
        mS1 = f"(np.sum({d1}**2)/{M * H})"
        mS2 = f"(np.sum({d2}**2)/{M * H})"
        mA1 = f"(np.sum({a1h}**2)/{M * (H + 1)})"
        mAx = f"{prefix}mx"
        S1 = f"(np.transpose({d1})@{d1}/{M}+np.sqrt({gam}*{mS1}/{mAx})*np.eye({H}))"
        S2 = f"(np.transpose({d2})@{d2}/{M}+np.sqrt({gam}*{mS2}/{mA1})*np.eye({H}))"
        AX = f"({prefix}ax+np.sqrt({gam}*{mAx}/{mS1})*np.eye({n_a}))"
        A1f = f"(np.transpose({a1h})@{a1h}/{M}+np.sqrt({gam}*{mA1}/{mS2})*np.eye({H + 1}))"
        blk = (f"np.pad({S1},((0,{nb - H}),(0,{nb - H})))+np.pad({S2},(({H},{nb - 2 * H}),({H},{nb - 2 * H})))"
               f"+np.pad({AX},(({2 * H},{H + 1}),({2 * H},{H + 1})))+np.pad({A1f},(({2 * H + n_a},0),({2 * H + n_a},0)))")
        e = f"{prefix}e{k}"
        L.add(e, f"np.linalg.svd({blk})")
        invS = f"(np.transpose({e}[2][:,0:{2 * H}])@(np.transpose({e}[0][0:{2 * H},:])/np.reshape({e}[1],({nb},1))))"
        invA = f"(np.transpose({e}[2][:,{2 * H}:{nb}])@(np.transpose({e}[0][{2 * H}:{nb},:])/np.reshape({e}[1],({nb},1))))"
        g1 = f"(np.transpose({d1}*{r})@{xa}/{M})"
        g2 = f"(np.transpose({d2}*{r})@{a1t}/{M})"
        gb = f"(np.pad({g1},((0,{H}),(0,{H + 1})))+np.pad({g2},(({H},0),({n_a},0))))"
        t2 = f"{prefix}t{k + 1}"
        L.add(t2, f"{t}+{sel}@({invS}@{gb}@{invA})")
        t = t2


def kfac_setup_lets(L, *, X, M, din, prefix="k"):
    L.add(f"{prefix}xa", f"np.concatenate([{X},np.ones(({M},1))],axis=1)")
    L.add(f"{prefix}ax", f"np.transpose({prefix}xa)@{prefix}xa/{M}")
    L.add(f"{prefix}mx", f"np.sum({prefix}xa**2)/{M * (din + 1)}")


def kfac_numpy(th, X, Y, bw, H, din, steps, delta, rho=1e-9, marks=(), evalfn=None, gam=None):
    """NumPy mirror of kfac_lets (same arithmetic). Returns (th, w, history)."""
    M, D = Y.shape
    n_a = din + 1
    nb = 2 * H + n_a + H + 1
    bwv = np.ones((M, 1)) if bw is None else bw.reshape(M, 1)
    xa = np.concatenate([X, np.ones((M, 1))], 1)
    axd = xa.T @ xa / M + delta * np.sum(xa ** 2) / (M * n_a) * np.eye(n_a)
    ridge = rho * float(np.sum(bwv * bwv)) if bw is not None else rho * M
    hist = {}
    for k in range(steps + 1):
        W2 = th[:, din + 1:din + 1 + H]
        A1 = np.tanh(X @ th[:, :din].T + th[:, din])
        A2 = np.tanh(A1 @ W2.T + th[:, din + 1 + H])
        F = np.concatenate([A2, np.ones((M, 1))], 1) * bwv
        U, s, Vt = np.linalg.svd(F.T @ F + ridge * np.eye(H + 1))
        w = Vt.T @ ((U.T @ (F.T @ Y)) / s[:, None])
        if evalfn is not None and k in marks:
            hist[k] = evalfn(th, w)
        if k == steps:
            return th, w, hist
        d2 = np.concatenate([bwv * w[:H, o][None] * (1 - A2 ** 2) for o in range(D)], 0)
        d1 = (d2 @ W2) * np.tile(1 - A1 ** 2, (D, 1))
        r = (Y - F @ w).T.reshape(D * M, 1)
        a1h = np.concatenate([A1, np.ones((M, 1))], 1)
        Bm = np.zeros((nb, nb))
        if gam is None:
            Bm[:H, :H] = d1.T @ d1 / M + delta * np.sum(d1 ** 2) / (M * H) * np.eye(H)
            Bm[H:2 * H, H:2 * H] = d2.T @ d2 / M + delta * np.sum(d2 ** 2) / (M * H) * np.eye(H)
            Bm[2 * H:2 * H + n_a, 2 * H:2 * H + n_a] = axd
            Bm[2 * H + n_a:, 2 * H + n_a:] = a1h.T @ a1h / M + delta * np.sum(a1h ** 2) / (M * (H + 1)) * np.eye(H + 1)
        else:   # pi-damping with absolute gamma: S += sqrt(g*mS/mA), A += sqrt(g*mA/mS)
            mS1 = np.sum(d1 ** 2) / (M * H); mS2 = np.sum(d2 ** 2) / (M * H)
            mAx = np.sum(xa ** 2) / (M * n_a); mA1 = np.sum(a1h ** 2) / (M * (H + 1))
            Bm[:H, :H] = d1.T @ d1 / M + math.sqrt(gam * mS1 / mAx) * np.eye(H)
            Bm[H:2 * H, H:2 * H] = d2.T @ d2 / M + math.sqrt(gam * mS2 / mA1) * np.eye(H)
            Bm[2 * H:2 * H + n_a, 2 * H:2 * H + n_a] = xa.T @ xa / M + math.sqrt(gam * mAx / mS1) * np.eye(n_a)
            Bm[2 * H + n_a:, 2 * H + n_a:] = a1h.T @ a1h / M + math.sqrt(gam * mA1 / mS2) * np.eye(H + 1)
        Ue, se, Vte = np.linalg.svd(Bm)
        invS = Vte[:, :2 * H].T @ (Ue[:2 * H].T / se[:, None])
        invA = Vte[:, 2 * H:].T @ (Ue[2 * H:].T / se[:, None])
        g1 = (d1 * r).T @ np.tile(xa, (D, 1)) / M
        g2 = (d2 * r).T @ np.tile(a1h, (D, 1)) / M
        gb = np.zeros((2 * H, n_a + H + 1)); gb[:H, :n_a] = g1; gb[H:, n_a:] = g2
        upd = invS @ gb @ invA
        th = th + upd[:H] + upd[H:]


# ----------------------------------------------------------------------------------- short-fit baselines (NumPy)
def th_to_params(th, w, din, H, scale=1.0):
    D = w.shape[1]
    return {"W1": th[:, :din].copy(), "b1": th[:, din].copy(), "W2": th[:, din + 1:din + 1 + H].copy(),
            "b2": th[:, din + 1 + H].copy(), "W3": (w[:H].T * scale).copy(), "b3": (w[H] * scale).reshape(D).copy()}


def hidden_feats(th, X, bw, din, H):
    A1 = np.tanh(X @ th[:, :din].T + th[:, din])
    A2 = np.tanh(A1 @ th[:, din + 1:din + 1 + H].T + th[:, din + 1 + H])
    F = np.concatenate([A2, np.ones((len(X), 1))], 1)
    return A1, A2, (F if bw is None else F * bw.reshape(-1, 1))


def ls_readout(th, X, Y, bw, din, H, rho=1e-9):
    _, _, F = hidden_feats(th, X, bw, din, H)
    G = F.T @ F
    return np.linalg.solve(G + rho * np.trace(G) / len(G) * np.eye(len(G)), F.T @ Y)


def random_theta(H, din, seed, s1, s2, lo, hi):
    """Instance-independent random hidden layers: W1 rows ~ N(0, s1^2), first-layer hinge centres uniform in [lo,hi]^din."""
    r = np.random.default_rng(seed)
    W1 = r.standard_normal((H, din)) * s1
    b1 = -np.sum(W1 * r.uniform(lo, hi, (H, din)), 1)
    W2 = r.standard_normal((H, H)) * s2 / math.sqrt(H)
    b2 = r.standard_normal(H) * 0.1
    return np.concatenate([W1, b1[:, None], W2, b2[:, None]], 1)


def adam_varpro(th, X, Y, bw, din, H, steps, lr, rho=1e-9):
    """Full-batch Adam on the hidden layers with the read-out re-solved by least squares at every step."""
    M, D = Y.shape
    bwv = np.ones((M, 1)) if bw is None else bw.reshape(M, 1)
    m = np.zeros_like(th); v = np.zeros_like(th)
    yv = float(np.mean(Y ** 2))
    for k in range(1, steps + 1):
        w = ls_readout(th, X, Y, bw, din, H, rho)
        A1, A2, F = hidden_feats(th, X, bw, din, H)
        R = F @ w - Y                                            # (M,D) residual (pred - target)
        dA2 = (R * bwv) @ w[:H].T                                # (M,H)
        d2 = dA2 * (1 - A2 ** 2)
        d1 = (d2 @ th[:, din + 1:din + 1 + H]) * (1 - A1 ** 2)
        xa = np.concatenate([X, np.ones((M, 1))], 1); a1 = np.concatenate([A1, np.ones((M, 1))], 1)
        g = np.concatenate([d1.T @ xa, d2.T @ a1], 1) * (2 / (M * D * yv))
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        th = th - lr * (m / (1 - 0.9 ** k)) / (np.sqrt(v / (1 - 0.999 ** k)) + 1e-8)
    return th, ls_readout(th, X, Y, bw, din, H, rho)


def gn_subset(th, X, Y, bw, din, H, steps, msub, rotate=True, lam=1e-3, rho=1e-9):
    """Gauss-Newton (Levenberg-Marquardt, dual form) on all hidden+read-out parameters, each step on a subset of msub
    samples (rotating over the pool or fixed): the variant that fits the recipe language (kernel D*msub <= 1024)."""
    M, D = Y.shape
    bwv = np.ones((M, 1)) if bw is None else bw.reshape(M, 1)
    w = ls_readout(th, X, Y, bw, din, H, rho)
    nbk = max(M // msub, 1)
    for k in range(steps):
        j = k % nbk if rotate else 0
        sl = slice(j * msub, (j + 1) * msub)
        Xs, Ys, bs = X[sl], Y[sl], bwv[sl]
        A1, A2, F = hidden_feats(th, Xs, bs, din, H)
        r = (Ys - F @ w).T.reshape(-1)                           # residuals stacked over outputs
        W2 = th[:, din + 1:din + 1 + H]
        D2 = np.concatenate([bs * w[:H, o][None] * (1 - A2 ** 2) for o in range(D)], 0)      # (D*m, H)
        D1 = (D2 @ W2) * np.tile(1 - A1 ** 2, (D, 1))
        xa = np.tile(np.concatenate([Xs, np.ones((len(Xs), 1))], 1), (D, 1))
        a1 = np.tile(np.concatenate([A1, np.ones((len(Xs), 1))], 1), (D, 1))
        Fo = np.zeros((D * len(Xs), D * (H + 1)))
        for o in range(D):
            Fo[o * len(Xs):(o + 1) * len(Xs), o * (H + 1):(o + 1) * (H + 1)] = F
        # per-layer Marquardt scaling c_l = 1/mean diag of the layer's Gauss-Newton block
        K1 = (D1 @ D1.T) * (xa @ xa.T); K2 = (D2 @ D2.T) * (a1 @ a1.T); K3 = Fo @ Fo.T
        c1 = D1.shape[1] * xa.shape[1] / max(np.trace(K1), 1e-300)
        c2 = D2.shape[1] * a1.shape[1] / max(np.trace(K2), 1e-300)
        c3 = Fo.shape[1] / max(np.trace(K3), 1e-300)
        K = c1 * K1 + c2 * K2 + c3 * K3
        s, U = np.linalg.eigh(K); s = np.maximum(s, 0); ur = U.T @ r; cost = float(r @ r)
        for _ in range(30):
            a = U @ (ur / (s + lam * s.max()))
            th2 = th + np.concatenate([c1 * (D1 * a[:, None]).T @ xa, c2 * (D2 * a[:, None]).T @ a1], 1)
            w2 = w + c3 * (Fo.T @ a).reshape(D, H + 1).T
            _, _, F2 = hidden_feats(th2, Xs, bs, din, H)
            c2_ = float(np.sum((Ys - F2 @ w2) ** 2))
            if c2_ < cost:
                th, w = th2, w2; lam = max(lam / 3, 1e-12); break
            lam *= 4
    return th, ls_readout(th, X, Y, bw, din, H, rho)


def adam_varpro_sched(th, X, Y, bw, din, H, steps, lr, rho=1e-9, warm=0, final_frac=0.0):
    """Adam on the hidden layers with the read-out re-solved by least squares every step; cosine learning-rate decay."""
    M, D = Y.shape
    bwv = np.ones((M, 1)) if bw is None else bw.reshape(M, 1)
    m = np.zeros_like(th); v = np.zeros_like(th)
    yv = float(np.mean(Y ** 2))
    xa = np.concatenate([X, np.ones((M, 1))], 1)
    for k in range(1, steps + 1):
        w = ls_readout(th, X, Y, bw, din, H, rho)
        A1, A2, F = hidden_feats(th, X, bw, din, H)
        R = F @ w - Y
        d2 = ((R * bwv) @ w[:H].T) * (1 - A2 ** 2)
        d1 = (d2 @ th[:, din + 1:din + 1 + H]) * (1 - A1 ** 2)
        a1 = np.concatenate([A1, np.ones((M, 1))], 1)
        g = np.concatenate([d1.T @ xa, d2.T @ a1], 1) * (2 / (M * D * yv))
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        f = final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * (k - 1) / steps))
        if warm and k <= warm:
            f *= k / warm
        th = th - lr * f * (m / (1 - 0.9 ** k)) / (np.sqrt(v / (1 - 0.999 ** k)) + 1e-8)
    return th, ls_readout(th, X, Y, bw, din, H, rho)
