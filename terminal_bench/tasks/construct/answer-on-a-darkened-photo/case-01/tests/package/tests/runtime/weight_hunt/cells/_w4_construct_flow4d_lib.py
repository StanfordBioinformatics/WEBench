"""Helpers for the web4 CONSTRUCT cell w4_construct_flow4d (not a cell module: leading underscore).

Contents
- the instance law and the high-accuracy truth (classical RK4) of a pair of coupled, forced Duffing oscillators;
- weight-transfer-v1 let builders for an in-recipe RK4 integration written in "shifted-cube" form (the state appears ONCE
  per vector-field evaluation, so nested RK4 stages do not blow up), an unrolled VarPro-Adam phase and an unrolled
  compact L-BFGS phase (Byrd-Nocedal-Schnabel form, accept-if-the-loss-decreased, step halving on rejection);
- exact NumPy mirrors of those recipes (bit-for-bit up to float rounding) and the short-fit baselines.
Network: 4-H-H-1 tanh MLP; hidden parameters stored as theta (H, PC) = [W1 | b1 | W2 | b2] (row j = hidden unit j).
"""
from __future__ import annotations

import math

import numpy as np

from . import _w4_construct_common as C

H, DIN, BOX, T_FINAL = 64, 4, 2.0, 2.0
PC = DIN + 1 + H + 1          # 70 columns per hidden unit
NP = H * PC                   # 4480 hidden parameters
KEYS = ["stiffness", "cubic", "damping", "coupling", "force_amp", "force_freq", "force_phase"]
LAW = {"stiffness": (0.6, 1.4, 2), "cubic": (0.6, 1.6, 2), "damping": (0.12, 0.3, 2), "coupling": (0.2, 0.6, 1),
       "force_amp": (0.2, 0.5, 2), "force_freq": (0.8, 1.5, 1), "force_phase": (0.0, 2 * math.pi, 2)}
GEN = (9415, 2669, 9321, 10407)  # rank-1 lattice generator (good for M=16384 and its stride-8 sub-lattices)
EPS_LIN = 1e-3


def draw_params(seed):
    r = np.random.default_rng(seed)
    return {k: r.uniform(lo, hi, n) for k, (lo, hi, n) in LAW.items()}


def rhs(S, t, P):
    x1, v1, x2, v2 = S[:, 0], S[:, 1], S[:, 2], S[:, 3]
    a, b, d, f, ph = P["stiffness"], P["cubic"], P["damping"], P["force_amp"], P["force_phase"]
    c, w = float(P["coupling"][0]), float(P["force_freq"][0])
    a1 = -d[0] * v1 - a[0] * x1 - b[0] * x1 ** 3 - c * (x1 - x2) + f[0] * math.cos(w * t + ph[0])
    a2 = -d[1] * v2 - a[1] * x2 - b[1] * x2 ** 3 - c * (x2 - x1) + f[1] * math.cos(w * t + ph[1])
    return np.stack([v1, a1, v2, a2], 1)


def flow(S0, P, n, T=T_FINAL):
    """Classical RK4 with n equal steps from t=0 to T; returns the state (M,4) at T."""
    S = np.asarray(S0, np.float64).copy(); h = T / n; t = 0.0
    for _ in range(n):
        k1 = rhs(S, t, P); k2 = rhs(S + h / 2 * k1, t + h / 2, P)
        k3 = rhs(S + h / 2 * k2, t + h / 2, P); k4 = rhs(S + h * k3, t + h, P)
        S = S + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4); t += h
    return S


def lattice(M, gen=GEN, box=BOX):
    i = np.arange(M)[:, None]
    return -box + 2 * box * ((i * np.asarray(gen)[None] % M) + 0.5) / M


# ------------------------------------------------------------------------ shifted-cube vector field (recipe + mirror)
def cube_matrices(P):
    """f(Z) = ((Z@AA + cc)^3) @ BB + forcing: [(1+e z)^3 - (1-e z)^3]/(6e) - e^2 z^3/3 = z exactly, z^3 columns give the
    cubic terms; so the linear and cubic parts of the vector field come out of ONE cube of an affine map of Z."""
    e = EPS_LIN
    AA = np.zeros((4, 12)); cc = np.zeros(12)
    for j in range(4):
        AA[j, 2 * j] = e; AA[j, 2 * j + 1] = -e; AA[j, 8 + j] = 1.0; cc[2 * j] = 1.0; cc[2 * j + 1] = 1.0
    a, b, d, c = P["stiffness"], P["cubic"], P["damping"], float(P["coupling"][0])
    lin = np.array([[0, -(a[0] + c), 0, c], [1, -d[0], 0, 0], [0, c, 0, -(a[1] + c)], [0, 0, 1, -d[1]]], float)
    rows = []
    for j in range(4):
        rows += [lin[j] / (6 * e), -lin[j] / (6 * e)]
    cub = {0: np.array([0, -b[0], 0, 0.0]), 2: np.array([0, 0, 0, -b[1]])}
    for j in range(4):
        rows.append(-lin[j] * (e * e / 3.0) + cub.get(j, 0.0))
    return AA, cc, np.array(rows)


def cube_flow(S0, P, n_rk, T=T_FINAL):
    AA, cc, BB = cube_matrices(P)
    h = T / n_rk; nt = 2 * n_rk + 1; tt = np.arange(nt) * (h / 2)
    frc = np.zeros((nt, 4)); w = float(P["force_freq"][0])
    frc[:, 1] = P["force_amp"][0] * np.cos(w * tt + P["force_phase"][0])
    frc[:, 3] = P["force_amp"][1] * np.cos(w * tt + P["force_phase"][1])
    f = lambda Z, i: ((Z @ AA + cc) ** 3) @ BB + frc[i:i + 1]
    S = np.asarray(S0, np.float64).copy()
    for j in range(n_rk):
        k1 = f(S, 2 * j); k2 = f(S + h / 2 * k1, 2 * j + 1); k3 = f(S + h / 2 * k2, 2 * j + 1); k4 = f(S + h * k3, 2 * j + 2)
        S = S + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return S


def rk4_cube_lets(L, M, n_rk, gen=GEN, box=BOX):
    e = EPS_LIN
    AA = np.zeros((4, 12)); cc = np.zeros(12)
    for j in range(4):
        AA[j, 2 * j] = e; AA[j, 2 * j + 1] = -e; AA[j, 8 + j] = 1.0; cc[2 * j] = 1.0; cc[2 * j + 1] = 1.0
    L.add("aa", f"np.reshape({C.const_array(AA, 17)},(4,12))")
    L.add("ccv", f"np.reshape({C.const_array(cc, 17)},(1,12))")
    L.add("lin", "np.reshape(np.concatenate([np.zeros(1),-(source['stiffness'][0:1]+source['coupling']),np.zeros(1),"
                 "source['coupling'],np.ones(1),-source['damping'][0:1],np.zeros(2),np.zeros(1),source['coupling'],"
                 "np.zeros(1),-(source['stiffness'][1:2]+source['coupling']),np.zeros(2),np.ones(1),"
                 "-source['damping'][1:2]]),(4,4))")
    c6 = C.fnum(1.0 / (6 * e), 17); ce = C.fnum(e * e / 3.0, 17)
    rows = []
    for j in range(4):
        rows.append(f"np.reshape(lin[{j},:]*{c6},(1,4))")
        rows.append(f"np.reshape(lin[{j},:]*(-{c6}),(1,4))")
    cubrow = {0: "np.reshape(np.concatenate([np.zeros(1),-source['cubic'][0:1],np.zeros(2)]),(1,4))",
              2: "np.reshape(np.concatenate([np.zeros(3),-source['cubic'][1:2]]),(1,4))"}
    for j in range(4):
        r = f"np.reshape(lin[{j},:]*(-{ce}),(1,4))"
        rows.append(f"({r}+{cubrow[j]})" if j in cubrow else r)
    L.add("bb", f"np.concatenate([{','.join(rows)}],axis=0)")
    h = T_FINAL / n_rk; nt = 2 * n_rk + 1
    tt = f"np.arange({nt})*{C.fnum(h / 2, 17)}"
    L.add("frc", f"np.concatenate([np.zeros(({nt},1)),np.reshape(source['force_amp'][0]*np.cos(source['force_freq'][0]*{tt}"
                 f"+source['force_phase'][0]),({nt},1)),np.zeros(({nt},1)),np.reshape(source['force_amp'][1]*"
                 f"np.cos(source['force_freq'][0]*{tt}+source['force_phase'][1]),({nt},1))],axis=1)")
    cols = ",".join(f"np.reshape(-{box}+{2 * box}*((np.arange({M})*{g})%{M}+0.5)/{M},({M},1))" for g in gen)
    L.add("s0", f"np.concatenate([{cols}],axis=1)")
    f = lambda Z, i: f"((({Z})@aa+ccv)**3@bb+frc[{i}:{i + 1},:])"
    S = "s0"
    for j in range(n_rk):
        k1 = f(S, 2 * j)
        k2 = f(f"{S}+{C.fnum(h / 2, 17)}*{k1}", 2 * j + 1)
        k3 = f(f"{S}+{C.fnum(h / 2, 17)}*{k2}", 2 * j + 1)
        k4 = f(f"{S}+{C.fnum(h, 17)}*{k3}", 2 * j + 2)
        L.add(f"s{j + 1}", f"{S}+{C.fnum(h / 6, 17)}*({k1}+2*{k2}+2*{k3}+{k4})")
        S = f"s{j + 1}"
    return S


# ------------------------------------------------------------------------------ hash initialisation (recipe + mirror)
def hash_unif(n, salt):
    i = np.arange(n, dtype=np.float64)
    return (np.abs(np.sin(i * 12.9898 + salt) * 43758.5453) % 1.0) * 0.999998 + 1e-6


def _hash_unif_expr(n, salt):
    return f"((np.abs(np.sin(np.arange({n})*12.9898+{C.fnum(salt, 17)})*43758.5453)%1.0)*0.999998+1e-06)"


def hash_init_np(s1, s2=1.0, salt=0.0):
    nW1 = H * DIN; nW2 = H * H
    gauss = lambda n, a: np.sqrt(-2 * np.log(hash_unif(n, a))) * np.cos(2 * np.pi * hash_unif(n, a + 0.5))
    W1 = (gauss(nW1, salt + 1.0) * s1).reshape(H, DIN)
    b1 = -np.sum(W1 * (2 * hash_unif(nW1, salt + 2.0) - 1).reshape(H, DIN), 1)
    W2 = (gauss(nW2, salt + 3.0) * (s2 / math.sqrt(H))).reshape(H, H)
    b2 = gauss(H, salt + 4.0) * 0.1
    return np.concatenate([W1, b1[:, None], W2, b2[:, None]], 1)


def hash_init_lets(L, s1, s2=1.0, salt=0.0, name="th0"):
    nW1 = H * DIN; nW2 = H * H
    gauss = lambda n, a: (f"(np.sqrt(-2*np.log({_hash_unif_expr(n, a)}))*np.cos({C.fnum(2 * math.pi, 17)}*"
                          f"{_hash_unif_expr(n, a + 0.5)}))")
    L.add(f"{name}w1", f"np.reshape({gauss(nW1, salt + 1.0)}*{C.fnum(s1, 17)},({H},{DIN}))")
    L.add(name, f"np.concatenate([{name}w1,np.reshape(-np.sum({name}w1*np.reshape(2*{_hash_unif_expr(nW1, salt + 2.0)}-1,"
                f"({H},{DIN})),axis=1),({H},1)),np.reshape({gauss(nW2, salt + 3.0)}*{C.fnum(s2 / math.sqrt(H), 17)},({H},{H})),"
                f"np.reshape({gauss(H, salt + 4.0)}*0.1,({H},1))],axis=1)")
    return name


# ---------------------------------------------------------------------------------------- optimiser let builders
def lr_sched(k, steps, lr, final_frac):
    return lr * (final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * (k - 1) / steps)))


def fwd_svd_expr(th, xb, n, ridge):
    one = f"np.ones(({n},1))"
    a1 = f"np.tanh({xb}@np.transpose({th}[:,0:{DIN + 1}]))"
    a2 = f"np.tanh(np.concatenate([{a1},{one}],axis=1)@np.transpose({th}[:,{DIN + 1}:{PC}]))"
    F = f"np.concatenate([{a2},{one}],axis=1)"
    return (f"(np.concatenate([{a1},{a2}],axis=1),np.linalg.svd(np.transpose({F})@{F}"
            f"+{C.fnum(ridge * n)}*np.eye({H + 1})))")


def _grad_parts(fk, th, xb, yb, n):
    one = f"np.ones(({n},1))"
    A1 = f"{fk}[0][:,0:{H}]"; A2 = f"{fk}[0][:,{H}:{2 * H}]"; Q = f"{fk}[1]"
    Fk = f"np.concatenate([{A2},{one}],axis=1)"
    w = f"(np.transpose({Q}[2])@((np.transpose({Q}[0])@(np.transpose({Fk})@{yb}))/np.reshape({Q}[1],({H + 1},1))))"
    R = f"({Fk}@{w}-{yb})"
    d2 = f"(({R}@np.transpose({w}[0:{H},:]))*(1-{A2}**2))"
    d1 = f"(({d2}@{th}[:,{DIN + 1}:{DIN + 1 + H}])*(1-{A1}**2))"
    g = (f"np.concatenate([np.transpose({d1})@{xb},np.transpose({d2})@np.concatenate([{A1},{one}],axis=1)],axis=1)"
         f"*{C.fnum(2.0 / n, 17)}")
    return g, R


def adam_phase(L, *, M, nb, th0, steps, lr, final_frac, b1=0.9, b2=0.999, eps=1e-8, ridge=1e-9, p="o"):
    """Unrolled Adam on theta, read-out re-solved by least squares on every batch (VarPro); batches = stride-nb
    sub-lattices xa[j::nb]. 3 lets per step (forward+SVD, gradient, update). State = [theta | m | v]."""
    mb = M // nb
    L.add(f"{p}u0", f"np.concatenate([{th0},np.zeros(({H},{2 * PC}))],axis=1)")
    for k in range(1, steps + 1):
        j = (k - 1) % nb
        xb = f"xa[{j}:{M}:{nb},:]"; yb = f"ys[{j}:{M}:{nb},:]"; th = f"{p}u{k - 1}[:,0:{PC}]"
        L.add(f"{p}f{k}", fwd_svd_expr(th, xb, mb, ridge))
        L.add(f"{p}g{k}", _grad_parts(f"{p}f{k}", th, xb, yb, mb)[0])
        g = f"{p}g{k}"
        m = f"({b1}*{p}u{k - 1}[:,{PC}:{2 * PC}]+{C.fnum(1 - b1, 17)}*{g})"
        v = f"({b2}*{p}u{k - 1}[:,{2 * PC}:{3 * PC}]+{C.fnum(1 - b2, 17)}*{g}**2)"
        a = lr_sched(k, steps, lr, final_frac); c1 = 1 - b1 ** k; c2 = 1 - b2 ** k
        L.add(f"{p}u{k}", f"np.concatenate([{th}-{C.fnum(a, 12)}*({m}/{C.fnum(c1, 17)})/(np.sqrt({v}/{C.fnum(c2, 17)})"
                          f"+{eps}),{m},{v}],axis=1)")
    return f"{p}u{steps}[:,0:{PC}]"


def _direction_expr(Mn, mem):
    """-H g for the compact L-BFGS inverse Hessian; Mn = state tuple (x, f, g, S, Y, a, gamma)."""
    Sx, Yx, gx, gam = f"{Mn}[3]", f"{Mn}[4]", f"{Mn}[2]", f"{Mn}[6]"
    gv = f"np.reshape({gx},({NP},1))"
    SY = f"(np.transpose({Sx})@{Yx})"
    sv = f"np.linalg.svd(triu*{SY})"
    inv = f"np.reshape({sv}[1]/({sv}[1]**2+1e-300),({mem},1))"
    u = f"(np.transpose({sv}[2])@({inv}*(np.transpose({sv}[0])@(np.transpose({Sx})@{gv}))))"
    inner = f"((np.diag(np.diag({SY}))+{gam}*(np.transpose({Yx})@{Yx}))@{u}-{gam}*(np.transpose({Yx})@{gv}))"
    rpt = f"({sv}[0]@({inv}*({sv}[2]@{inner})))"
    Hg = f"({gam}*{gv}+{Sx}@{rpt}-{gam}*({Yx}@{u}))"
    return f"np.reshape(-{Hg},({H},{PC}))"


def lbfgs_phase(L, *, x0, xl, yl, n, iters, mem=10, gam0=1e-3, shrink=0.5, ridge=1e-9, p="q"):
    """Unrolled compact L-BFGS (VarPro objective on the fixed rows xl): every iteration evaluates the trial point,
    accepts it iff the mean squared residual decreased, stores the pair (s, y) iff accepted and s.y > 0 (shift register
    of mem pairs), gamma = s.y / y.y of the newest pair, step 1 after an acceptance, halved after a rejection.
    4 lets per iteration: forward+SVD, (gradient, residual), new state, next trial point."""
    tri = np.triu(np.ones((mem, mem)))
    L.add("triu", f"np.reshape({C.const_array(tri, 3)},({mem},{mem}))")
    L.add(f"{p}f0", fwd_svd_expr(x0, xl, n, ridge))
    g0, R0 = _grad_parts(f"{p}f0", x0, xl, yl, n)
    L.add(f"{p}g0", f"({g0},{R0})")
    Z = f"np.zeros(({NP},{mem}))"
    L.add(f"{p}m0", f"({x0},np.mean({p}g0[1]**2),{p}g0[0],{Z},{Z},1.0,{C.fnum(gam0)}/np.sqrt(np.sum({p}g0[0]**2)))")
    L.add(f"{p}d0", f"{p}m0[0]+{p}m0[5]*{_direction_expr(f'{p}m0', mem)}")
    for k in range(1, iters + 1):
        Mo = f"{p}m{k - 1}"; xt = f"{p}d{k - 1}"
        L.add(f"{p}f{k}", fwd_svd_expr(xt, xl, n, ridge))
        gk, Rk = _grad_parts(f"{p}f{k}", xt, xl, yl, n)
        L.add(f"{p}g{k}", f"({gk},{Rk})")
        G = f"{p}g{k}"
        ft = f"np.mean({G}[1]**2)"
        acc = f"({ft}<{Mo}[1])"
        s = f"np.reshape({xt}-{Mo}[0],({NP},1))"
        y = f"np.reshape({G}[0]-{Mo}[2],({NP},1))"
        sy = f"np.sum({s}*{y})"
        good = f"({acc}*({sy}>0)>0.5)"
        Sx = f"np.where({good},np.concatenate([{Mo}[3][:,1:{mem}],{s}],axis=1),{Mo}[3])"
        Yx = f"np.where({good},np.concatenate([{Mo}[4][:,1:{mem}],{y}],axis=1),{Mo}[4])"
        gam = f"np.where({good},{sy}/(np.sum({y}**2)+1e-300),{Mo}[6])"
        L.add(f"{p}m{k}", f"(np.where({acc},{xt},{Mo}[0]),np.where({acc},{ft},{Mo}[1]),np.where({acc},{G}[0],{Mo}[2]),"
                          f"{Sx},{Yx},np.where({acc},1.0,{shrink}*{Mo}[5]),{gam})")
        Mn = f"{p}m{k}"
        L.add(f"{p}d{k}", f"{Mn}[0]+{Mn}[5]*{_direction_expr(Mn, mem)}")
    return f"{p}m{iters}[0]"


def build_recipe(cfg):
    """Full recipe: lattice pool (M points) -> in-recipe RK4 (n_rk steps, shifted-cube form) -> normalised targets
    -> hash init -> VarPro-Adam (adam_steps, stride-nb batches) -> compact L-BFGS (lbfgs_iters on rows lofs::lsub)
    -> least-squares read-out on the whole pool -> raw-unit parameters."""
    M, nb = cfg["M"], cfg["nb"]
    L = C.Lets()
    S = rk4_cube_lets(L, M, cfg["n_rk"])
    yr = f"{S}[:,0:1]"
    L.add("ys", f"({yr}-np.mean({yr}))/np.sqrt(np.mean(({yr}-np.mean({yr}))**2))")
    L.add("xa", f"np.concatenate([s0/{BOX},np.ones(({M},1))],axis=1)")
    th0 = hash_init_lets(L, cfg["s1"], salt=cfg["salt"])
    xA = adam_phase(L, M=M, nb=nb, th0=th0, steps=cfg["adam_steps"], lr=cfg["lr"], final_frac=cfg["final_frac"],
                    ridge=cfg["ridge"])
    lsub, lofs = cfg["lsub"], cfg.get("lofs", 0)
    L.add("xl", f"xa[{lofs}:{M}:{lsub},:]"); L.add("yl", f"ys[{lofs}:{M}:{lsub},:]")
    nl = len(range(lofs, M, lsub))
    xK = lbfgs_phase(L, x0=xA, xl="xl", yl="yl", n=nl, iters=cfg["lbfgs_iters"], mem=cfg["mem"], gam0=cfg["gam0"],
                     shrink=cfg["shrink"], ridge=cfg["ridge"])
    L.add("thK", xK)
    one = f"np.ones(({M},1))"
    a1 = f"np.tanh(xa@np.transpose(thK[:,0:{DIN + 1}]))"
    a2 = f"np.tanh(np.concatenate([{a1},{one}],axis=1)@np.transpose(thK[:,{DIN + 1}:{PC}]))"
    L.add("ff", f"np.concatenate([{a2},{one}],axis=1)")
    L.add("fq", f"np.linalg.svd(np.transpose(ff)@ff+{C.fnum(cfg['ridge'] * M)}*np.eye({H + 1}))")
    L.add("wf", f"np.transpose(fq[2])@((np.transpose(fq[0])@(np.transpose(ff)@ys))/np.reshape(fq[1],({H + 1},1)))")
    mu = f"np.mean({yr})"; sc = f"np.sqrt(np.mean(({yr}-np.mean({yr}))**2))"
    params = {"W1": f"thK[:,0:{DIN}]/{BOX}", "b1": f"thK[:,{DIN}]", "W2": f"thK[:,{DIN + 1}:{DIN + 1 + H}]",
              "b2": f"thK[:,{DIN + 1 + H}]", "W3": f"np.reshape(wf[0:{H},0]*{sc},(1,{H}))",
              "b3": f"np.reshape(wf[{H},0]*{sc}+{mu},(1,))"}
    return {"format": "weight-transfer-v1", "let": L.items, "params": params}


# --------------------------------------------------------------------------------------------- NumPy mirrors
def _fwd_grad(th, xb, yb, ridge):
    n = len(xb); one = np.ones((n, 1))
    A1 = np.tanh(xb @ th[:, :DIN + 1].T); A2 = np.tanh(np.concatenate([A1, one], 1) @ th[:, DIN + 1:].T)
    F = np.concatenate([A2, one], 1)
    U, s, Vt = np.linalg.svd(F.T @ F + ridge * n * np.eye(H + 1))
    w = Vt.T @ ((U.T @ (F.T @ yb)) / s[:, None]); R = F @ w - yb
    d2 = (R @ w[:H].T) * (1 - A2 ** 2); d1 = (d2 @ th[:, DIN + 1:DIN + 1 + H]) * (1 - A1 ** 2)
    g = np.concatenate([d1.T @ xb, d2.T @ np.concatenate([A1, one], 1)], 1) * (2.0 / n)
    return g, R


def adam_np(th, xa, ys, *, steps, lr, final_frac, nb=None, M=None, ridge=1e-9, b1=0.9, b2=0.999, eps=1e-8):
    """Mirror of adam_phase (nb=None: full batch)."""
    th = th.copy(); m = np.zeros_like(th); v = np.zeros_like(th); M = len(xa) if M is None else M
    for k in range(1, steps + 1):
        if nb:
            j = (k - 1) % nb; g, _ = _fwd_grad(th, xa[j:M:nb], ys[j:M:nb], ridge)
        else:
            g, _ = _fwd_grad(th, xa, ys, ridge)
        m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
        th = th - lr_sched(k, steps, lr, final_frac) * (m / (1 - b1 ** k)) / (np.sqrt(v / (1 - b2 ** k)) + eps)
    return th


def lbfgs_np(x0, xl, yl, *, iters, mem=10, gam0=1e-3, shrink=0.5, ridge=1e-9):
    """Mirror of lbfgs_phase."""
    tri = np.triu(np.ones((mem, mem)))

    def direction(S, Y, g, gam):
        gv = g.reshape(NP, 1); SY = S.T @ Y
        U, s, Vt = np.linalg.svd(tri * SY); inv = (s / (s ** 2 + 1e-300)).reshape(mem, 1)
        u = Vt.T @ (inv * (U.T @ (S.T @ gv)))
        inner = (np.diag(np.diag(SY)) + gam * (Y.T @ Y)) @ u - gam * (Y.T @ gv)
        Hg = gam * gv + S @ (U @ (inv * (Vt @ inner))) - gam * (Y @ u)
        return (-Hg).reshape(H, PC)
    g, R = _fwd_grad(x0, xl, yl, ridge); x = x0; f = float(np.mean(R ** 2))
    S = np.zeros((NP, mem)); Y = np.zeros((NP, mem)); a = 1.0; gam = gam0 / math.sqrt(float(np.sum(g ** 2)))
    xt = x + a * direction(S, Y, g, gam)
    n_acc = 0
    for _ in range(iters):
        gt, Rt = _fwd_grad(xt, xl, yl, ridge); ft = float(np.mean(Rt ** 2))
        acc = ft < f
        s = (xt - x).reshape(NP, 1); y = (gt - g).reshape(NP, 1); sy = float(np.sum(s * y))
        if acc and sy > 0:
            S = np.concatenate([S[:, 1:], s], 1); Y = np.concatenate([Y[:, 1:], y], 1)
            gam = sy / (float(np.sum(y ** 2)) + 1e-300)
        if acc:
            x, f, g, a = xt, ft, gt, 1.0; n_acc += 1
        else:
            a = shrink * a
        xt = x + a * direction(S, Y, g, gam)
    return x, n_acc


def readout_params(th, xa, ys, mu, sc, ridge=1e-9):
    n = len(xa); one = np.ones((n, 1))
    A1 = np.tanh(xa @ th[:, :DIN + 1].T); A2 = np.tanh(np.concatenate([A1, one], 1) @ th[:, DIN + 1:].T)
    F = np.concatenate([A2, one], 1); U, s, Vt = np.linalg.svd(F.T @ F + ridge * n * np.eye(H + 1))
    w = Vt.T @ ((U.T @ (F.T @ ys)) / s[:, None])
    return {"W1": th[:, :DIN] / BOX, "b1": th[:, DIN].copy(), "W2": th[:, DIN + 1:DIN + 1 + H].copy(),
            "b2": th[:, DIN + 1 + H].copy(), "W3": (w[:H, 0] * sc).reshape(1, H), "b3": np.array([w[H, 0] * sc + mu])}


def mirror(P, cfg, Yraw=None):
    """Exact NumPy mirror of build_recipe(cfg) on parameters P (Yraw: optional precomputed in-recipe targets)."""
    M, nb = cfg["M"], cfg["nb"]
    S0 = lattice(M)
    Yr = cube_flow(S0, P, cfg["n_rk"])[:, 0:1] if Yraw is None else Yraw
    mu = float(np.mean(Yr)); sc = float(np.sqrt(np.mean((Yr - mu) ** 2))); ys = (Yr - mu) / sc
    xa = np.concatenate([S0 / BOX, np.ones((M, 1))], 1)
    th = hash_init_np(cfg["s1"], salt=cfg["salt"])
    th = adam_np(th, xa, ys, steps=cfg["adam_steps"], lr=cfg["lr"], final_frac=cfg["final_frac"], nb=nb, M=M,
                 ridge=cfg["ridge"])
    lsub, lofs = cfg["lsub"], cfg.get("lofs", 0)
    th, _ = lbfgs_np(th, xa[lofs:M:lsub], ys[lofs:M:lsub], iters=cfg["lbfgs_iters"], mem=cfg["mem"], gam0=cfg["gam0"],
                     shrink=cfg["shrink"], ridge=cfg["ridge"])
    return readout_params(th, xa, ys, mu, sc, cfg["ridge"])


def mlp(p, X):
    return np.tanh(np.tanh(X @ p["W1"].T + p["b1"]) @ p["W2"].T + p["b2"]) @ p["W3"].T + p["b3"]
