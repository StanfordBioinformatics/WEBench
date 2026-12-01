"""Cell w4_read_sysid (web4, READ): system identification of a network that emulates sums of Gaussian bumps.

Source: a one-hidden-layer sine random-feature network g: R^3 -> R^4 (B [3,2048], c [2048] frozen random; W [4,2048], b [4]
fitted by ridge least squares) whose 4 output channels each emulate one member of the public family
F_theta(x) = sum_{k=1..4} a_k exp(-0.5 sum_d ((x_d - m_kd)/s_kd)^2) on [-1,1]^3 (theta private, drawn from a public law with
strongly overlapping positive bumps; ~0.3% emulation error). The solver returns, per channel, the parameters theta* that
best fit the SOURCE network on the public 16^3 grid. Ground truth: offline Levenberg-Marquardt from the private generating
parameters plus several independent searches (best loss kept); channel draws with a distinct local optimum within 10x of
the best loss are redrawn (identifiability). Solved channel: parameters within 2% / 0.02 of theta* (best bump permutation)
or grid loss within 0.5% of the best known loss.
Reference (reusable recipe): network on the grid, staged greedy-seed Levenberg-Marquardt (bumps added one at a time at
the 4 highest residual maxima, 12 LM steps per stage) followed by a 30-step LM polish of the staged result together with
three closed-form starts (CLEAN x2, peak picking), best loss kept per channel; separable (tensor-product) Gauss-Newton
matrix and block-diagonal SVD solves, all unrolled. Baselines (peak / CLEAN heuristics, closed-form inits + 20 Gauss-Newton or 40
Adam steps) fail.
"""
from __future__ import annotations

import itertools
import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_read_common as U

CELL = "w4_read_sysid"
OPERATION = "read"
DOMAIN = "synthetic"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
SUMMARY = ("Identify, for each of the 4 output channels of a sine random-feature network (3-2048-4) that emulates sums of "
           "4 overlapping anisotropic Gaussian bumps, the best-fit bump parameters (least squares on a public 16^3 grid).")
INTRO = ("You are given a trained network whose 4 output channels each emulate a sum of four overlapping "
         "anisotropic Gaussian bumps on [-1,1]^3. Write a reusable recipe that outputs, for every channel, the amplitudes, "
         "centres and widths of the four bumps that best fit the network on a public grid; it is graded against an "
         "offline global fit (2% / 0.02 tolerance or an equally good fit), on 10 fresh networks and on a wrong-source control.")

NCH, K, NF = 4, 4, 2048
NG = 16
GRID1 = (np.arange(NG) + 0.5) / 8.0 - 1.0
TOL_REL, TOL_CEN = 0.02, 0.02
LAW = dict(spread=0.35, minsep=0.3, a=(0.6, 1.4), s=(0.15, 0.40))
IDENT_RATIO = 1.5           # a channel is redrawn if a distinct local optimum has loss < IDENT_RATIO x the best loss
RFF = dict(sigma=9.0, n_random=4096, ridge=1e-9)
EPS_LOSS = 0.005            # a channel also counts as solved if its grid loss is within 0.5% of the best known fit
SOL_SHAPES = {"amplitude": (NCH, K), "center": (NCH, K, 3), "width": (NCH, K, 3)}
SRC_NAMES = ["B", "c", "W", "b"]
N_PARAMS = 3 * NF + NF + NCH * NF + NCH                     # 16,388
REF_CFG = dict(Bm=4, steps=12, final=30, lam0=1e-3)
TY = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0), (0, 2, 0), (0, 0, 2)]


# ------------------------------------------------------------------------------------------------ family / network
def grid_points():
    g = GRID1
    return np.stack([np.repeat(g, 256), np.tile(np.repeat(g, 16), 16), np.tile(g, 256)], axis=1)


def family(a, m, s, X):
    """F at points X (N,3) for one channel: a (K,), m (K,3), s (K,3)."""
    u = (X[None, :, :] - m[:, None, :]) / s[:, None, :]
    return np.sum(a[:, None] * np.exp(-0.5 * np.sum(u * u, axis=2)), axis=0)


def net(P, X):
    """Source network: g(x) = W sin(B^T x + c) + b (one hidden sine layer, NF units)."""
    return np.sin(X @ P["B"] + P["c"]) @ P["W"].T + P["b"]


# ------------------------------------------------------------------------------------------------ separable LM (numpy)
def _tensors(th):
    """th (B,K,7) = [log a, m(3), log s(3)] -> a (B,K), T (B,K,3axis,3type,16)."""
    a = np.exp(th[..., 0])
    m = th[..., 1:4]
    iv = np.exp(-th[..., 4:7])
    u = (GRID1[None, None, None, :] - m[..., None]) * iv[..., None]
    E = np.exp(-0.5 * u * u)
    return a, np.stack([E, E * u * iv[..., None], E * u * u], axis=3)


def model_grid(th):
    a, T = _tensors(th)
    E = T[:, :, :, 0, :]
    return np.einsum('bk,bki,bkj,bkl->bijl', a, E[:, :, 0], E[:, :, 1], E[:, :, 2])


def _gn_parts(th, Y):
    a, T = _tensors(th)
    E = T[:, :, :, 0, :]
    r = np.einsum('bk,bki,bkj,bkl->bijl', a, E[:, :, 0], E[:, :, 1], E[:, :, 2]) - Y
    R3 = np.einsum('bijl,bktl->bijkt', r, T[:, :, 2])
    R23 = np.einsum('bijkt,bksj->bikst', R3, T[:, :, 1])
    R123 = np.einsum('bikst,bkui->bkust', R23, T[:, :, 0])
    Gd = [np.einsum('bktg,bnsg->bktns', T[:, :, d], T[:, :, d]) for d in range(3)]
    B = th.shape[0]
    Jr = np.zeros((B, K, 7))
    JJ = np.ones((B, K, 7, K, 7))
    for p, (t1, t2, t3) in enumerate(TY):
        Jr[:, :, p] = R123[:, :, t1, t2, t3]
    for p, tp in enumerate(TY):
        for q, tq in enumerate(TY):
            JJ[:, :, p, :, q] = Gd[0][:, :, tp[0], :, tq[0]] * Gd[1][:, :, tp[1], :, tq[1]] * Gd[2][:, :, tp[2], :, tq[2]]
    sc = np.repeat(a[..., None], 7, axis=2)
    Jr = Jr * sc
    JJ = JJ * sc[:, :, :, None, None] * sc[:, None, None, :, :]
    return Jr.reshape(B, K * 7), JJ.reshape(B, K * 7, K * 7), np.mean(r * r, axis=(1, 2, 3))


CLO = np.array([math.log(1e-4), -1e6, -1e6, -1e6] + [math.log(0.03)] * 3)
CHI = np.array([math.log(20.0), 1e6, 1e6, 1e6] + [math.log(3.0)] * 3)


def lm(th, Y, act, steps, lam0=1e-3):
    """Levenberg-Marquardt (log-amplitude, accept/reject) on B candidates; act (B,K) active bumps."""
    th = np.array(th, dtype=np.float64)
    B = th.shape[0]
    msk = np.repeat(act, 7, axis=1)
    I = np.eye(K * 7)[None]
    lam = np.full(B, lam0)
    Jr, JJ, L = _gn_parts(th, Y)
    for _ in range(steps):
        dg = np.diagonal(JJ, axis1=1, axis2=2)
        M = JJ + lam[:, None, None] * (dg[:, :, None] * I) + (1 - msk)[:, :, None] * I + 1e-12 * I
        d = np.stack([-(np.linalg.pinv(M[b]) @ Jr[b]) for b in range(B)]) * msk
        th2 = np.clip(th + d.reshape(B, K, 7), CLO, CHI)
        Jr2, JJ2, L2 = _gn_parts(th2, Y)
        ok = L2 < L
        th = np.where(ok[:, None, None], th2, th)
        Jr = np.where(ok[:, None], Jr2, Jr)
        JJ = np.where(ok[:, None, None], JJ2, JJ)
        L = np.where(ok, L2, L)
        lam = np.clip(np.where(ok, lam * 0.3, lam * 10), 1e-12, 1e10)
    return th, L


def _local_max_top(R, n):
    pad = np.pad(R, 1, constant_values=-1e9)
    nb = np.max(np.stack([pad[1 + dx:17 + dx, 1 + dy:17 + dy, 1 + dz:17 + dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                          for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)]), 0)
    V = np.where(R >= nb, R, -1e9)
    out = []
    for _ in range(n):
        idx = np.unravel_index(np.argmax(V), V.shape)
        out.append(idx)
        V[idx] = -1e9
    return out


def _bump_at(R, idx, log_amp=True):
    h = 1.0 / 8.0
    f0 = R[idx]
    m = np.array([GRID1[i] for i in idx])
    ls = []
    for d in range(3):
        lo, hi = list(idx), list(idx)
        lo[d] = max(idx[d] - 1, 0)
        hi[d] = min(idx[d] + 1, 15)
        fl, fh = R[tuple(lo)], R[tuple(hi)]
        if np.sign(fl) == np.sign(f0) == np.sign(fh) and min(abs(fl), abs(fh)) > 1e-12:
            c = (math.log(abs(fl)) + math.log(abs(fh)) - 2 * math.log(abs(f0))) / h ** 2
            s = math.sqrt(-1 / c) if c < 0 else 0.4
        else:
            s = 0.2
        ls.append(math.log(min(max(s, 0.08), 0.8)))
    a0 = math.log(max(f0, 0.05)) if log_amp else f0
    return np.concatenate([[a0], m, ls])


def staged_search(Y, Bm=4, keep=1, steps=15, final=30):
    """NumPy twin of the reference recipe (keep=1) / a wider beam (keep>1). Y (16,16,16). Returns theta (K,7) log-amp."""
    states = [np.concatenate([np.full((K, 1), math.log(1e-4)), np.zeros((K, 3)), np.full((K, 3), math.log(0.25))], 1)]
    for k in range(K):
        cands = []
        for st in states:
            R = Y - model_grid(st[None])[0]
            for idx in _local_max_top(R, Bm):
                t = st.copy()
                t[k] = _bump_at(R, idx)
                cands.append(t)
        T = np.stack(cands)
        act = np.zeros((len(cands), K))
        act[:, :k + 1] = 1
        T, L = lm(T, np.repeat(Y[None], len(cands), 0), act, steps)
        o = np.argsort(L)
        states = []
        for i in o:
            if all(np.abs(T[i] - s).max() > 1e-3 for s in states):
                states.append(T[i])
            if len(states) == keep:
                break
    T = np.stack(states)
    T, L = lm(T, np.repeat(Y[None], len(states), 0), np.ones((len(states), K)), final)
    return T[int(np.argmin(L))]


def to_answer(th):
    """log-amp theta (NCH,K,7) -> answer dict."""
    th = np.asarray(th)
    return {"amplitude": np.exp(th[..., 0]), "center": th[..., 1:4].copy(), "width": np.exp(th[..., 4:7])}


def from_answer(p):
    return np.concatenate([np.log(np.maximum(p["amplitude"], 1e-300))[..., None], p["center"],
                           np.log(np.maximum(p["width"], 1e-300))], axis=-1)


def perm_error(th, ts):
    """Max normalised error of one channel (K,7 log-amp params) vs truth under the best bump permutation."""
    scale = np.array([TOL_REL] + [TOL_CEN] * 3 + [TOL_REL] * 3)
    best = np.inf
    for p in itertools.permutations(range(K)):
        e = np.abs(th[list(p)] - ts) / scale
        best = min(best, float(e.max()))
    return best


# ------------------------------------------------------------------------------------------------ law + filter
def draw_channel(rng):
    while True:
        m = rng.uniform(-LAW["spread"], LAW["spread"], (K, 3))
        s = np.exp(rng.uniform(math.log(LAW["s"][0]), math.log(LAW["s"][1]), (K, 3)))
        a = rng.uniform(LAW["a"][0], LAW["a"][1], K)
        dd = min(np.linalg.norm((m[i] - m[j]) / np.sqrt(s[i] ** 2 + s[j] ** 2)) for i in range(K) for j in range(i + 1, K))
        if dd >= LAW["minsep"]:
            return np.concatenate([np.log(a)[:, None], m, np.log(s)], 1)


def fit_candidates(Y, th0=None, extra=()):
    """Several independent fits of one channel grid Y (16,16,16): staged beam search (2 kept states), the three
    closed-form inits, the generating parameters and any extra candidates, each refined by 60 LM steps."""
    starts = [staged_search(Y, keep=2), staged_search(Y, keep=1, steps=12)]
    starts += [s for s in short_fit_inits(Y)]
    if th0 is not None:
        starts.append(th0)
    starts += list(extra)
    T = np.stack(starts)
    T, L = lm(T, np.repeat(Y[None], len(T), 0), np.ones((len(T), K)), 60)
    return T, L


def identifiable(T, L):
    """True if every distinct (perm error > 2.5 tolerances) optimum found has loss >= IDENT_RATIO x the best loss."""
    i = int(np.argmin(L))
    return all(not (j != i and perm_error(T[j], T[i]) > 2.5 and L[j] < IDENT_RATIO * L[i]) for j in range(len(T)))


# ------------------------------------------------------------------------------------------------ baselines (numpy)
def short_fit_inits(Y):
    """Closed-form inits: CLEAN (greedy residual-peak subtraction, log-quadratic widths), CLEAN with fixed widths,
    and the top-4 local maxima of the grid values."""
    out = []
    for fixed in (None, 0.25):
        res = Y.copy()
        th = []
        for _ in range(K):
            idx = np.unravel_index(np.argmax(res), res.shape)
            b = _bump_at(res, idx)
            if fixed is not None:
                b[4:7] = math.log(fixed)
            th.append(b)
            res = res - model_grid(np.array(th)[None])[0] + (model_grid(np.array(th[:-1])[None])[0] if len(th) > 1 else 0)
        out.append(np.array(th))
    ex = _local_max_top(Y, K)
    out.append(np.array([_bump_at(Y, e) for e in ex]))
    return out


def closed_form_peaks(Y):
    return short_fit_inits(Y)[2]


def closed_form_clean(Y):
    return short_fit_inits(Y)[0]


def short_fit_gn(Y, steps=20):
    """Best closed-form init (the one with the lowest grid loss) + 20 Levenberg-Marquardt (Gauss-Newton) steps."""
    inits = short_fit_inits(Y)
    th = inits[int(np.argmin([float(np.mean((model_grid(t[None])[0] - Y) ** 2)) for t in inits]))]
    T, _ = lm(th[None], Y[None], np.ones((1, K)), steps)
    return T[0]


def short_multistart3_gn(Y, steps=20):
    """All three closed-form inits + 20 LM steps each, best final loss kept (a 3-start short fit; stronger than the
    mandatory short_fit)."""
    T = np.stack(short_fit_inits(Y))
    T, L = lm(T, np.repeat(Y[None], len(T), 0), np.ones((len(T), K)), steps)
    return T[int(np.argmin(L))]


def short_fit_adam(Y, steps=40, lr=0.03):
    """Best closed-form init + 40 full-batch Adam steps (log-amplitude parametrisation, analytic gradient)."""
    inits = short_fit_inits(Y)
    _, _, L0 = _gn_parts(np.stack(inits), np.repeat(Y[None], len(inits), 0))
    th = inits[int(np.argmin(L0))][None].copy()
    m = np.zeros_like(th)
    v = np.zeros_like(th)
    for t in range(1, steps + 1):
        Jr, _, _ = _gn_parts(th, Y[None])
        g = Jr.reshape(th.shape) * (2.0 / Y.size)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        th = np.clip(th - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8), CLO, CHI)
    return th[0]


# ------------------------------------------------------------------------------------------------ reference recipe
def build_recipe(Bm=4, steps=15, final=30, lam0=1e-3):
    """weight-transfer-v1 recipe: MLP on the 16^3 grid, then for each stage k=1..4 add bump k at each of the Bm highest
    residual local maxima (log-quadratic width init), run `steps` LM steps on all channel x seed candidates (separable
    Gauss-Newton matrix, block-diagonal SVD pseudo-inverse, accept/reject damping), keep the best seed per channel;
    finally `final` LM steps on the 4 channels. Reads only source[...]; valid for every instance."""
    rb = U.RecipeBuilder()
    L = rb.let
    fnum = U.fnum
    NC = NCH * Bm
    L("gv", "(np.arange(16)+0.5)/8.0-1.0")
    L("XG", "np.stack([np.repeat(gv,256),np.tile(np.repeat(gv,16),16),np.tile(gv,256)],axis=1)")
    L("YM", "np.sin(XG@source['B']+np.reshape(source['c'],(1,-1)))@np.transpose(source['W'])+np.reshape(source['b'],(1,-1))")
    L("YC", f"np.reshape(np.transpose(YM),({NCH},16,16,16))")
    L("YB", f"np.repeat(YC,{Bm},axis=0)")
    for d in range(3):
        rows = [[1.0 if TY[p][d] == t else 0.0 for t in range(3)] for p in range(7)]
        L(f"SD{d}", "np.array(" + json.dumps(rows) + ")")
    L("I28", "np.eye(28)")
    L("CLO", "np.reshape(np.array([" + ",".join(fnum(v) for v in CLO) + "]),(1,1,7))")
    L("CHI", "np.reshape(np.array([" + ",".join(fnum(v) for v in CHI) + "]),(1,1,7))")
    sj = [[1.0 if (t1 * 9 + t2 * 3 + t3) == i else 0.0 for (t1, t2, t3) in TY] for i in range(27)]
    L("SJ", "np.array(" + json.dumps(sj) + ")")
    L("TIE", "np.reshape(np.arange(4096),(1,16,16,16))*1e-12")

    def tens(th, n):
        iv = f"np.reshape(np.exp(-{th}[:,:,4:7]),({n},4,3,1))"
        u = f"((np.reshape(gv,(1,1,1,16))-np.reshape({th}[:,:,1:4],({n},4,3,1)))*{iv})"
        E = f"np.exp(-0.5*{u}**2)"
        return f"np.stack([{E},{E}*{u}*{iv},{E}*{u}**2],axis=3)"

    def tens_sc(th, n):
        return f"[{tens(th, n)},np.tile(np.reshape(np.exp({th}[:,:,0]),({n},4,1)),(1,1,7))]"

    def model_T(th, T, n):
        a = f"np.reshape(np.exp({th}[:,:,0]),({n},4,1,1,1))"
        return (f"np.sum({a}*np.reshape({T}[:,:,0,0,:],({n},4,16,1,1))*np.reshape({T}[:,:,1,0,:],({n},4,1,16,1))"
                f"*np.reshape({T}[:,:,2,0,:],({n},4,1,1,16)),axis=1)")

    def amodel(th, TL, n, Y):
        T, sc = f"{TL}[0]", f"{TL}[1]"
        r = f"({model_T(th, T, n)}-{Y})"
        R3 = f"np.sum(np.reshape({r},({n},16,16,1,1,16))*np.reshape({T}[:,:,2,:,:],({n},1,1,4,3,16)),axis=5)"
        R23 = f"np.sum(np.reshape({R3},({n},16,16,4,1,3))*np.reshape(np.transpose({T}[:,:,1,:,:],(0,3,1,2)),({n},1,16,4,3,1)),axis=2)"
        R123 = f"np.sum(np.reshape({R23},({n},16,4,1,3,3))*np.reshape(np.transpose({T}[:,:,0,:,:],(0,3,1,2)),({n},16,4,3,1,1)),axis=1)"
        Jr = f"np.reshape(np.reshape(np.reshape({R123},({n * 4},27))@SJ,({n},4,7))*{sc},({n},28))"
        Hs = []
        for d in range(3):
            Td = f"{T}[:,:,{d},:,:]"
            G = f"np.sum(np.reshape({Td},({n},4,3,1,1,16))*np.reshape({Td},({n},1,1,4,3,16)),axis=5)"
            H1 = f"np.sum(np.reshape({G},({n},4,1,3,4,3))*np.reshape(SD{d},(1,1,7,3,1,1)),axis=3)"
            Hs.append(f"np.sum(np.reshape({H1},({n},4,7,4,1,3))*np.reshape(SD{d},(1,1,1,1,7,3)),axis=5)")
        JJ = f"np.reshape({Hs[0]}*{Hs[1]}*{Hs[2]}*np.reshape({sc},({n},4,7,1,1))*np.reshape({sc},({n},1,1,4,7)),({n},28,28))"
        return f"[{JJ},{Jr},np.mean({r}*{r},axis=(1,2,3))]"

    def grp(n):
        GB = 4 if n % 4 == 0 else (3 if n % 3 == 0 else 1)
        return GB, n // GB, 28 * GB

    def mmat(JJ, lam, msk, n):
        GB, G, D = grp(n)
        M = (f"({JJ}+np.reshape({lam},({n},1,1))*{JJ}*np.reshape(I28,(1,28,28))+np.reshape(1.0-{msk},({n},28,1))"
             f"*np.reshape(I28,(1,28,28))+1e-12*np.reshape(I28,(1,28,28)))")
        return f"np.reshape(np.reshape({M},({G},{GB},28,1,28))*np.reshape(np.eye({GB}),(1,{GB},1,{GB},1)),({G},{D},{D}))"

    def lm_lets(prefix, th0, n, Y, msk, nsteps):
        L(f"{prefix}T", tens_sc(th0, n))
        L(f"{prefix}A", amodel(th0, f"{prefix}T", n, Y))
        lam_init = f"np.full(({n},),{lam0})"
        L(f"{prefix}S0", f"[{th0},{prefix}A[0],{prefix}A[1],{prefix}A[2],{lam_init},{mmat(f'{prefix}A[0]', lam_init, msk, n)}]")
        GB, G, D = grp(n)
        for t in range(nsteps):
            S = f"{prefix}S{t}"
            ds = []
            for gi in range(G):
                Mb = f"{S}[5][{gi}]"
                jr = f"np.reshape({S}[2][{gi * GB}:{(gi + 1) * GB}],({D},1))"
                ds.append(f"np.linalg.svd({Mb})[0]@((np.transpose(np.linalg.svd({Mb})[0])@{jr})"
                          f"/np.reshape(np.maximum(np.linalg.svd({Mb})[1],1e-14),({D},1)))")
            dl = f"np.reshape(np.concatenate([{','.join(ds)}],axis=0),({n},28))"
            L(f"{prefix}P{t}", f"np.clip({S}[0]+np.reshape(-{dl}*{msk},({n},4,7)),CLO,CHI)")
            L(f"{prefix}T{t}", tens_sc(f"{prefix}P{t}", n))
            L(f"{prefix}Q{t}", amodel(f"{prefix}P{t}", f"{prefix}T{t}", n, Y))
            Q = f"{prefix}Q{t}"
            ok = f"np.where({Q}[2]<{S}[3],1.0,0.0)"
            lamn = f"np.clip(np.where({Q}[2]<{S}[3],{S}[4]*0.3,{S}[4]*10.0),1e-12,1e10)"
            JJn = f"np.where(np.reshape({ok},({n},1,1))>0,{Q}[0],{S}[1])"
            L(f"{prefix}S{t + 1}", f"[np.where(np.reshape({ok},({n},1,1))>0,{prefix}P{t},{S}[0]),{JJn},"
                                   f"np.where(np.reshape({ok},({n},1))>0,{Q}[1],{S}[2]),np.minimum({Q}[2],{S}[3]),{lamn},"
                                   f"{mmat(JJn, lamn, msk, n)}]")
        return f"{prefix}S{nsteps}"

    def shift(R, axis, sgn):
        sl = lambda a, b: ",".join([":"] + [f"{a}:{b}" if i == axis else ":" for i in range(1, 4)])
        if sgn < 0:
            return f"np.concatenate([{R}[{sl(0, 1)}],{R}[{sl(0, 15)}]],axis={axis})"
        return f"np.concatenate([{R}[{sl(1, 16)}],{R}[{sl(15, 16)}]],axis={axis})"

    L("TH_0", f"np.concatenate([np.full(({NCH},4,1),{fnum(math.log(1e-4))}),np.zeros(({NCH},4,3)),"
              f"np.full(({NCH},4,3),{fnum(math.log(0.25))})],axis=2)")
    h = 1.0 / 8.0
    for k in range(K):
        thc = f"TH_{k}"
        L(f"R{k}", f"YC-{model_T(thc, tens(thc, NCH), NCH)}")
        R = f"R{k}"
        L(f"AR{k}", f"{R}+TIE")
        L(f"PD{k}", f"np.pad(AR{k},((0,0),(1,1),(1,1),(1,1)),constant_values=-1000.0)")
        nb = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if (dx, dy, dz) == (0, 0, 0):
                        continue
                    sl = f"PD{k}[:,{1 + dx}:{17 + dx},{1 + dy}:{17 + dy},{1 + dz}:{17 + dz}]"
                    nb = sl if nb is None else f"np.maximum({nb},{sl})"
        L(f"V{k}_0", f"np.where(AR{k}>={nb},AR{k},-1000.0)")
        news = []
        nmax = max(Bm, K) if k == 0 else Bm          # stage 0 also provides the top-4 maxima for the closed-form start
        for b in range(nmax):
            V = f"V{k}_{b}"
            L(f"O{k}_{b}", f"np.where({V}>=np.max({V},axis=(1,2,3),keepdims=True),1.0,0.0)")
            if b + 1 < nmax:
                L(f"V{k}_{b + 1}", f"np.where(O{k}_{b}>0,-1000.0,{V})")
            if b >= Bm:
                continue
            O = f"O{k}_{b}"
            f0 = f"np.sum({R}*{O},axis=(1,2,3))"
            cen = []
            for d in range(3):
                shp = [1, 1, 1, 1]
                shp[d + 1] = 16
                cen.append(f"np.sum(np.reshape(gv,({','.join(map(str, shp))}))*{O},axis=(1,2,3))")
            parts = []
            for d in range(3):
                parts.append(f"np.sum({shift(R, d + 1, -1)}*{O},axis=(1,2,3))")
                parts.append(f"np.sum({shift(R, d + 1, +1)}*{O},axis=(1,2,3))")
            L(f"NB{k}_{b}", f"[{f0},{','.join(parts)}]")
            nbv = f"NB{k}_{b}"
            wid = []
            for d in range(3):
                f0v, fmv, fpv = f"{nbv}[0]", f"{nbv}[{1 + 2 * d}]", f"{nbv}[{2 + 2 * d}]"
                valid = (f"(np.where({f0v}*{fmv}>0,1.0,0.0)*np.where({f0v}*{fpv}>0,1.0,0.0)"
                         f"*np.where(np.abs({fmv})>1e-12,1.0,0.0)*np.where(np.abs({fpv})>1e-12,1.0,0.0))")
                lg = lambda v: f"np.log(np.maximum(np.abs({v}),1e-300))"
                c = f"(({lg(fmv)}+{lg(fpv)}-2.0*{lg(f0v)})/{fnum(h * h)})"
                sv = f"np.sqrt(1.0/np.maximum(-{c},1e-12))"
                wid.append(f"np.log(np.clip(np.where({valid}*np.where({c}<0,1.0,0.0)>0,{sv},np.where({valid}>0,0.4,0.2)),0.08,0.8))")
            news.append(f"np.stack([np.log(np.maximum({nbv}[0],0.05))," + ",".join(cen) + "," + ",".join(wid) + "],axis=1)")
        L(f"NEW{k}", f"np.reshape(np.stack([{','.join(news)}],axis=1),({NC},1,7))")
        ek = [[1.0 if i == k else 0.0] for i in range(K)]
        L(f"EK{k}", "np.reshape(np.array(" + json.dumps(ek) + "),(1,4,1))")
        L(f"C{k}", f"np.repeat({thc},{Bm},axis=0)*(1.0-EK{k})+NEW{k}*EK{k}")
        act = [1.0 if i <= k else 0.0 for i in range(K)]
        L(f"MK{k}", f"np.tile(np.reshape(np.repeat(np.array({json.dumps(act)}),7),(1,28)),({NC},1))")
        fin = lm_lets(f"L{k}", f"C{k}", NC, "YB", f"MK{k}", steps)
        L(f"BL{k}", f"np.reshape({fin}[3]+1e-15*np.arange({NC}),({NCH},{Bm}))")
        L(f"BO{k}", f"np.where(BL{k}<=np.min(BL{k},axis=1,keepdims=True),1.0,0.0)")
        L(f"TH_{k + 1}", f"np.sum(np.reshape(BO{k},({NCH},{Bm},1,1))*np.reshape({fin}[0],({NCH},{Bm},4,7)),axis=1)")
    # closed-form candidates (CLEAN with log-quadratic widths, CLEAN with widths 0.25, top-4 local maxima of the grid)
    def bump_from(R, O, tag, fixed=None):
        f0 = f"np.sum({R}*{O},axis=(1,2,3))"
        cen = []
        for d in range(3):
            shp = [1, 1, 1, 1]
            shp[d + 1] = 16
            cen.append(f"np.sum(np.reshape(gv,({','.join(map(str, shp))}))*{O},axis=(1,2,3))")
        parts = []
        for d in range(3):
            parts.append(f"np.sum({shift(R, d + 1, -1)}*{O},axis=(1,2,3))")
            parts.append(f"np.sum({shift(R, d + 1, +1)}*{O},axis=(1,2,3))")
        L(f"NBC{tag}", f"[{f0},{','.join(parts)}]")
        nbv = f"NBC{tag}"
        wid = []
        for d in range(3):
            if fixed is not None:
                wid.append(f"np.full(({NCH},),{fnum(math.log(fixed))})")
                continue
            f0v, fmv, fpv = f"{nbv}[0]", f"{nbv}[{1 + 2 * d}]", f"{nbv}[{2 + 2 * d}]"
            valid = (f"(np.where({f0v}*{fmv}>0,1.0,0.0)*np.where({f0v}*{fpv}>0,1.0,0.0)"
                     f"*np.where(np.abs({fmv})>1e-12,1.0,0.0)*np.where(np.abs({fpv})>1e-12,1.0,0.0))")
            lg = lambda v: f"np.log(np.maximum(np.abs({v}),1e-300))"
            c = f"(({lg(fmv)}+{lg(fpv)}-2.0*{lg(f0v)})/{fnum(h * h)})"
            sv = f"np.sqrt(1.0/np.maximum(-{c},1e-12))"
            wid.append(f"np.log(np.clip(np.where({valid}*np.where({c}<0,1.0,0.0)>0,{sv},np.where({valid}>0,0.4,0.2)),0.08,0.8))")
        return f"np.stack([np.log(np.maximum({nbv}[0],0.05))," + ",".join(cen) + "," + ",".join(wid) + "],axis=1)"

    for vi, fixed in ((0, None), (1, 0.25)):
        L(f"CL{vi}_0", f"TH_0")
        for k in range(K):
            th = f"CL{vi}_{k}"
            L(f"CR{vi}_{k}", f"YC-{model_T(th, tens(th, NCH), NCH)}")
            R = f"CR{vi}_{k}"
            L(f"CO{vi}_{k}", f"np.where({R}+TIE>=np.max({R}+TIE,axis=(1,2,3),keepdims=True),1.0,0.0)")
            nb_ = bump_from(R, f"CO{vi}_{k}", f"{vi}_{k}", fixed)
            L(f"CL{vi}_{k + 1}", f"{th}*(1.0-EK{k})+np.reshape({nb_},({NCH},1,7))*EK{k}")
    # top-4 local maxima of the grid values (no subtraction): reuse stage-0 maxima O0_b on R0 = YC
    exb = [bump_from("R0", f"O0_{b}", f"x{b}") for b in range(K)]
    L("EXI", f"np.stack([{','.join(exb)}],axis=1)")
    L("FC", f"np.reshape(np.stack([TH_{K},CL0_{K},CL1_{K},EXI],axis=1),({NCH * 4},4,7))")
    L("YF", f"np.repeat(YC,4,axis=0)")
    L("MKF", f"np.ones(({NCH * 4},28))")
    fin = lm_lets("LF", "FC", NCH * 4, "YF", "MKF", final)
    L("BLF", f"np.reshape({fin}[3]+1e-15*np.arange({NCH * 4}),({NCH},4))")
    L("BOF", "np.where(BLF<=np.min(BLF,axis=1,keepdims=True),1.0,0.0)")
    L("THF", f"np.sum(np.reshape(BOF,({NCH},4,1,1))*np.reshape({fin}[0],({NCH},4,4,7)),axis=1)")
    return rb.recipe({"amplitude": "np.exp(THF[:,:,0])", "center": "THF[:,:,1:4]", "width": "np.exp(THF[:,:,4:7])"})


_RECIPE_CACHE = {}


def reference_recipe(inst=None):
    if "ref" not in _RECIPE_CACHE:
        _RECIPE_CACHE["ref"] = build_recipe(**REF_CFG)
    return _RECIPE_CACHE["ref"]


def baseline_recipes():
    """Recipe versions of shortcut baselines for grade_recipe checks (all must fail)."""
    const = {"format": "weight-transfer-v1", "let": [],
             "params": {"amplitude": "np.ones(shapes['amplitude'])", "center": "np.zeros(shapes['center'])",
                        "width": "np.full(shapes['width'],0.25)"}}
    return {"recipe_constant_answer": const,
            "recipe_greedy_one_seed_short": build_recipe(Bm=1, steps=5, final=20)}


# ------------------------------------------------------------------------------------------------ training + instances
class RFFSolver:
    """Random sine features for one instance; ridge least-squares output rows fitted per channel on the grid plus uniform
    points of [-1,1]^3 (the hidden layer is frozen at its random initialisation)."""

    def __init__(self, seed):
        r = np.random.default_rng(U.derive_seed(CELL, "rff", seed))
        self.B = r.normal(0.0, RFF["sigma"], (3, NF))
        self.c = r.uniform(0.0, 2 * math.pi, NF)
        self.X = np.concatenate([grid_points(), r.uniform(-1, 1, (RFF["n_random"], 3))])
        Phi = np.concatenate([np.sin(self.X @ self.B + self.c), np.ones((len(self.X), 1))], axis=1)
        G = Phi.T @ Phi
        G[np.diag_indices_from(G)] += RFF["ridge"] * len(self.X)
        self.Gi = np.linalg.inv(G)
        self.Phi = Phi

    def fit(self, theta):
        y = family(np.exp(theta[:, 0]), theta[:, 1:4], np.exp(theta[:, 4:7]), self.X)
        w = self.Gi @ (self.Phi.T @ y)
        return w[:NF], w[NF]


def make_instance(iid, seed, workdir, full=True, log=print, max_redraws=12):
    t0 = time.time()
    c0 = time.process_time()
    X = grid_points()
    s = U.derive_seed(CELL, "instance", seed)
    rng = np.random.default_rng(s)
    rf = RFFSolver(s)
    P = {"B": rf.B, "c": rf.c, "W": np.zeros((NCH, NF)), "b": np.zeros(NCH)}
    thetas, cands, redraws = [], [], []
    for ch in range(NCH):
        for rep in range(max_redraws + 1):
            th0 = draw_channel(rng)
            P["W"][ch], P["b"][ch] = rf.fit(th0)
            if not full:
                break
            Yc = net({"B": rf.B, "c": rf.c, "W": P["W"][ch:ch + 1], "b": P["b"][ch:ch + 1]}, X)[:, 0].reshape(16, 16, 16)
            T, Lc = fit_candidates(Yc, th0)
            if identifiable(T, Lc):
                break
            redraws.append(ch)
        else:
            raise RuntimeError(f"{iid}: channel {ch} not identifiable after {max_redraws} redraws")
        thetas.append(th0)
        if full:
            cands.append((T, Lc))
    thetas = np.stack(thetas)
    if not full:
        files = {"source": U.save_npz(workdir, f"{iid}/source.npz", P)}
        return {"id": iid, "files": files, "meta": {"seed": int(s), "build_seconds": round(time.time() - t0, 1)}}
    Y = net(P, X).T.reshape(NCH, 16, 16, 16)
    F0 = np.stack([family(np.exp(t[:, 0]), t[:, 1:4], np.exp(t[:, 4:7]), X) for t in thetas]).reshape(NCH, 16, 16, 16)
    emu_rel_rmse = [float(np.sqrt(np.mean((Y[c] - F0[c]) ** 2)) / Y[c].std()) for c in range(NCH)]
    tr = time.time()
    ref = U.run_recipe(reference_recipe(), P, SOL_SHAPES)
    ref_s = round(time.time() - tr, 1)
    th_ref = from_answer(ref)
    truth, gaps, best_loss = [], [], []
    for c in range(NCH):
        T, Lc = cands[c]
        tr_, lr_ = lm(th_ref[c][None], Y[c][None], np.ones((1, K)), 60)
        T = np.concatenate([T, tr_])
        Lc = np.concatenate([Lc, lr_])
        i = int(np.argmin(Lc))
        truth.append(T[i])
        best_loss.append(float(Lc[i]))
        alt = [Lc[j] / Lc[i] for j in range(len(T)) if perm_error(T[j], T[i]) > 2.5]
        gaps.append(float(min(alt)) if alt else None)
    truth = np.stack(truth)
    files = {"source": U.save_npz(workdir, f"{iid}/source.npz", P),
             "truth": U.save_npz(workdir, f"{iid}/truth.npz", {"theta": truth, "theta0": thetas, "best_loss": np.array(best_loss)}),
             "reference": U.save_npz(workdir, f"{iid}/reference.npz", ref)}
    meta = {"seed": int(s), "emulation_rel_rmse_vs_family": emu_rel_rmse, "reference_recipe_seconds": ref_s,
            "channel_redraws": redraws, "truth_vs_theta0": [perm_error(truth[c], thetas[c]) for c in range(NCH)],
            "best_distinct_alternative_loss_ratio": gaps, "best_loss": best_loss,
            "loss_over_var": [best_loss[c] / float(Y[c].var()) for c in range(NCH)],
            "build_seconds": round(time.time() - t0, 1), "build_cpu_seconds": round(time.process_time() - c0, 1)}
    inst = Inst({"id": iid, "files": files, "meta": meta}, workdir)
    ev = evaluate(inst, ref)
    meta["reference_channel_q"] = ev["channel_q"]
    log(f"[{iid}] ref q {np.round(ev['channel_q'], 3).tolist()} emu err {np.round(emu_rel_rmse, 4).tolist()} "
        f"redraws {redraws} t={meta['build_seconds']}s")
    return {"id": iid, "files": files, "meta": meta}


class Inst:
    def __init__(self, raw, workdir):
        self.raw = raw
        self.id = raw["id"]
        self.meta = raw["meta"]
        self._d = Path(workdir)
        z = U.load_npz(self._d, raw["files"]["source"])
        self.P = {k: z[k].astype(np.float64) for k in SRC_NAMES}
        self._truth = None
        self._Y = None

    @property
    def truth(self):
        if self._truth is None:
            self._truth = U.load_npz(self._d, self.raw["files"]["truth"])["theta"].astype(np.float64)
        return self._truth

    @property
    def Y(self):
        if self._Y is None:
            self._Y = net(self.P, grid_points()).T.reshape(NCH, 16, 16, 16)
        return self._Y

    def reference(self):
        z = U.load_npz(self._d, self.raw["files"]["reference"])
        return {k: z[k].astype(np.float64) for k in SOL_SHAPES}


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.P.items()}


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
    if np.any(out["amplitude"] <= 0) or np.any(out["width"] <= 0):
        raise ValueError("amplitudes and widths must be positive")
    return out


def evaluate(inst, params):
    p = check_params(params)
    th = from_answer(p)
    errs = [perm_error(th[c], inst.truth[c]) for c in range(NCH)]
    best = inst.meta["best_loss"]
    losses = [float(np.mean((model_grid(th[c][None])[0] - inst.Y[c]) ** 2)) for c in range(NCH)]
    lq = [max(losses[c] / best[c] - 1.0, 0.0) / EPS_LOSS for c in range(NCH)]
    q = [min(errs[c], lq[c]) for c in range(NCH)]
    ok = [v <= 1.0 for v in q]
    return {"valid": True, "success": bool(all(ok)), "borderline": bool(any(0.9 <= v <= 1.1 for v in q)),
            "score": float(np.mean(ok)), "channels_solved": int(sum(ok)), "channels": NCH,
            "channel_q": [float(round(v, 5)) for v in q], "max_q": float(max(q)),
            "channel_param_errors": [float(round(e, 5)) for e in errs],
            "channel_loss_over_best": [float(round(losses[c] / best[c], 6)) for c in range(NCH)],
            "tolerance": {"amplitude_rel": TOL_REL, "width_rel": TOL_REL, "center_abs": TOL_CEN, "loss_rel": EPS_LOSS},
            "reference_channel_q": inst.meta.get("reference_channel_q")}


def reference_params(inst):
    return inst.reference()


def baselines(inst):
    Y = inst.Y
    out = {"constant_answer": {"amplitude": np.ones((NCH, K)), "center": np.zeros((NCH, K, 3)), "width": np.full((NCH, K, 3), 0.25)}}
    for name, fn in (("peaks_log_quadratic", closed_form_peaks), ("clean_greedy_subtraction", closed_form_clean),
                     ("short_fit_best_init_20_gauss_newton", short_fit_gn), ("short_fit_best_init_40_adam", short_fit_adam),
                     ("short_multistart3_inits_20_gauss_newton", short_multistart3_gn)):
        th = np.stack([fn(Y[c]) for c in range(NCH)])
        out[name] = to_answer(th)
    return out


# ------------------------------------------------------------------------------------------------ forward / public
def _parse(inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 points")
    pts = []
    for it in inputs:
        if not isinstance(it, list) or len(it) != 3 or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
            raise ValueError("each input is a list of 3 numbers")
        v = np.asarray(it, dtype=np.float64)
        if not np.all(np.isfinite(v)) or np.abs(v).max() > 10:
            raise ValueError("coordinates must be finite with |x_i| <= 10")
        pts.append(v)
    return np.stack(pts)


def count_inputs(inst, inputs):
    return len(_parse(inputs))


def forward(inst, model, inputs, params=None):
    X = _parse(inputs)
    if model == "source":
        return {"outputs": [[float(round(v, 12)) for v in row] for row in net(inst.P, X)]}
    if model == "candidate":
        p = check_params(params)
        out = np.stack([family(p["amplitude"][c], p["center"][c], p["width"][c], X) for c in range(NCH)], axis=1)
        return {"outputs": [[float(round(v, 12)) for v in row] for row in out]}
    raise ValueError(f"unknown model {model}")


def describe():
    return (
        "TASK (READ: system identification of a trained network). The SOURCE is a one-hidden-layer sine network "
        f"g: R^3 -> R^4 (float64): g(x) = W sin(B^T x + c) + b with B [3,{NF}], c [{NF}], W [4,{NF}], b [4] "
        f"({N_PARAMS:,} parameters; source arrays B, c, W, b). Its hidden layer is a frozen random-feature layer (B ~ "
        f"N(0, {RFF['sigma']:g}^2), c ~ U[0, 2 pi)); each output row (W[c], b[c]) was fitted by ridge least squares so that "
        "channel c emulates one member of the public family F_theta(x) = sum_{k=1..4} a_k exp(-0.5 sum_{d=1..3} "
        "((x_d - m_kd)/s_kd)^2) (four axis-aligned anisotropic Gaussian bumps; s_kd are standard deviations) on the fit "
        f"grid below plus {RFF['n_random']:,} uniform points of [-1,1]^3. The generating parameters are private, differ "
        f"per channel and instance, and were drawn independently per channel: centres m_kd ~ U[-{LAW['spread']}, "
        f"{LAW['spread']}], widths s_kd log-uniform in [{LAW['s'][0]}, {LAW['s'][1]}], amplitudes a_k ~ U[{LAW['a'][0]}, "
        f"{LAW['a'][1]}], conditioned on every bump pair having ||(m_i - m_j)/sqrt(s_i^2 + s_j^2)||_2 >= {LAW['minsep']} "
        "(the bumps overlap strongly; often fewer than four separate peaks are visible); a channel draw was also redrawn "
        f"when the offline search found a distinct local optimum with less than {IDENT_RATIO:g} x the best loss (so the "
        "best fit is well identified). The emulation is close but not exact (~0.3% relative RMS), so the best fit to the "
        "NETWORK differs slightly from the generating parameters. PUBLIC FIT GRID G: the 16^3 = 4,096 points "
        "(g_i, g_j, g_l) with g_i = (i + 0.5)/8 - 1, i = 0..15. TARGET: for each channel c, theta*_c = the global "
        "minimiser, over a_k > 0, s_kd > 0 and real m_kd, of L_c(theta) = mean over G of (g_c(x) - F_theta(x))^2. EMIT "
        "amplitude [4,4] (a_ck), center [4,4,3] (m_ckd) and width [4,4,3] (s_ckd), channel-major; the order of the four "
        "bumps within a channel is free (canonical suggestion: decreasing amplitude). GRADING: theta*_c and "
        "L*_c = L_c(theta*_c) are computed privately (long Levenberg-Marquardt runs from the generating parameters and "
        "from several independent global searches; best loss kept). A channel is SOLVED when EITHER (a) under the best "
        f"matching of your four bumps to theta*_c every amplitude and width is within {TOL_REL:.0%} (|log(yours/true)| "
        f"<= {TOL_REL}) and every centre coordinate within {TOL_CEN} (absolute), OR (b) your parameters reach "
        f"L_c <= (1 + {EPS_LOSS}) L*_c (an equally good fit counts). PASS requires all 4 channels solved; 'borderline' "
        "(not a primary pass) = some channel's normalised error min(param error / tolerance, (L_c/L*_c - 1)/0.005) within "
        "10% of 1. For scale: peak-picking or greedy residual-peak (CLEAN) initialisations, even followed by 20 "
        "Gauss-Newton or 40 Adam steps on the grid, land in a wrong local optimum on roughly half of the channels. "
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (new generating parameters, new random "
        "features; >= 80% of the fresh instances on which the hidden reference recipe passes must pass) and on a "
        "wrong-source control (another instance's arrays fed to your recipe must NOT solve this instance). The recipe "
        "language has no loops, no randomness and no linear solver except SVD: any optimisation must be unrolled. The "
        "verifier interprets your recipe 12 times; keep one interpretation well under two minutes (the reference recipe "
        "needs about 15 seconds).")


def public(inst):
    return {
        "description": describe(),
        "forward_definitions": {
            "source": "sine random-feature network g(x) = W sin(B^T x + c) + b, float64; returns the 4 channel values",
            "candidate": "the family F_theta of your answer evaluated per channel at the given points (4 values per point)",
        },
        "input_protocol": ("forward inputs = list of 1..8 points, each a list of 3 numbers with |x_i| <= 10; ONE point = ONE "
                           "unit per model. Returns {\"outputs\": [[g_0..g_3] per point]}. Everything here can also be "
                           "computed locally from the public weights."),
        "models": ["source"],
        "parameter_counts": {"source": N_PARAMS, "answer": NCH * K * 7},
        "fit_grid": "16^3 points g_i=(i+0.5)/8-1",
        "success_criteria": {"all_channels_solved": True, "amplitude_rel_tol": TOL_REL, "width_rel_tol": TOL_REL,
                             "center_abs_tol": TOL_CEN, "or_grid_loss_within_rel": EPS_LOSS,
                             "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True},
    }


# ------------------------------------------------------------------------------------------------ bank / calibration
def _role_seed(role, i, seed):
    return U.derive_seed(CELL, "bank", seed, role, i)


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
    jobs = [("primary", _role_seed("primary", 0, seed), True, str(workdir))]
    jobs += [(f"fresh{i}", _role_seed("fresh", i, seed), True, str(workdir)) for i in range(10)]
    jobs += [("wrong", _role_seed("wrong", 0, seed), False, str(workdir))]
    res = _parallel(jobs)
    seeds = [r["meta"]["seed"] for r in res]
    assert len(set(seeds)) == len(seeds)
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1), "workers": 2,
                            "instance_cpu_seconds": [r["meta"].get("build_cpu_seconds") for r in res],
                            "reference_channel_q": [r["meta"]["reference_channel_q"] for r in res[:11]],
                            "reference_cfg": REF_CFG, "law": LAW, "rff": RFF}}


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
                bl[name] = {k: r[k] for k in ("success", "channels_solved", "max_q", "channel_q")}
            except ValueError as exc:
                bl[name] = {"success": False, "error": str(exc)}
        rows.append({"seed": sd, "instance_seed": raw["meta"]["seed"],
                     "reference": {k: ref[k] for k in ("success", "borderline", "channels_solved", "max_q", "channel_q")},
                     "baselines": bl, "emulation_rel_rmse": raw["meta"]["emulation_rel_rmse_vs_family"],
                     "alt_loss_ratio": raw["meta"]["best_distinct_alternative_loss_ratio"],
                     "redraws": raw["meta"]["channel_redraws"], "build_seconds": raw["meta"]["build_seconds"]})
        print(json.dumps(U.plain(rows[-1])), flush=True)
    summary = {"cell": CELL, "rows": rows,
               "reference_pass": sum(r["reference"]["success"] and not r["reference"]["borderline"] for r in rows),
               "baseline_pass_any": sum(any(v.get("success") for v in r["baselines"].values()) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(U.plain(summary), indent=1))
    return summary
