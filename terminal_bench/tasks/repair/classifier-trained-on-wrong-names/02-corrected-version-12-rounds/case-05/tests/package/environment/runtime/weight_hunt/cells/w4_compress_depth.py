"""Cell w4_compress_depth (WEB round 4, COMPRESS): depth collapse under a PUBLIC input law.

SOURCE: a trained deep narrow ReLU MLP 16 -> [32] x 6 -> 1 (scalar regressor, 5,857 parameters), trained by Adam on an
undisclosed smooth target function of x ~ N(0, I_16).  TARGET: a single-hidden-layer ReLU MLP 16 -> 128 -> 1
(2,305 parameters) that must reproduce the SOURCE's outputs on fresh draws from the same public law.

The law is fully public and the source weights are public, so every candidate can be evaluated locally for free;
the difficulty is that the answer must be a REUSABLE recipe (re-run unchanged on 10 fresh instances) and the target
cannot hold the source exactly: only a long, well-engineered optimisation (the reference: 454 unrolled
Adam/momentum distillation steps on 131,072 in-recipe pseudo-random law draws, then an exact least-squares readout)
reaches the gate; closed forms (least squares, random features, layer copies, unit linearisation) and short fits
(<= 40 full-batch Adam steps or <= 20 Gauss-Newton/LM steps on 2,048 law samples) fail.

Gate: relRMSE <= GATE_FACTOR x R_ref, where R_ref is the relRMSE that the reusable reference recipe reaches on the
same instance (stated as a number for the primary instance).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import _w4_compress_common as C

CELL = "w4_compress_depth"
OPERATION = "compress"
DOMAIN = "synthetic"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 2400
SUMMARY = ("Collapse a trained deep narrow ReLU MLP 16-[32]x6-1 (5,857 params) into a one-hidden-layer 16-128-1 ReLU MLP "
           "(2,305 params) matching it on a public Gaussian input law; graded by relative RMSE on private law draws.")
INTRO = ("You are given the weights of a trained 6-hidden-layer ReLU regressor and a fully public input law. Write a "
         "reusable recipe (weight-transfer-v1 tensor language) that outputs a one-hidden-layer ReLU network with 128 hidden "
         "units reproducing the source's outputs on fresh draws from that law. It is graded by relative RMSE on private "
         "law draws, replayed unchanged on 10 fresh source networks, and must fail on a wrong-source control.")

D_IN, WIDTH, DEPTH, K_OUT, H_TGT = 16, 32, 6, 1, 128
N_GRADE = 16384
N_BOOT = 1000
GATE_FACTOR = 1.10

SRC_SHAPES = {}
for _i in range(1, DEPTH + 2):
    SRC_SHAPES[f"w{_i}"] = (WIDTH if _i <= DEPTH else K_OUT, D_IN if _i == 1 else WIDTH)
    SRC_SHAPES[f"b{_i}"] = (WIDTH if _i <= DEPTH else K_OUT,)
TGT_SHAPES = {"w1": (H_TGT, D_IN), "b1": (H_TGT,), "w2": (K_OUT, H_TGT), "b2": (K_OUT,)}
N_SRC_PARAMS = sum(math.prod(s) for s in SRC_SHAPES.values())     # 5857
N_TGT_PARAMS = sum(math.prod(s) for s in TGT_SHAPES.values())     # 2305

# private generator family and source training schedule
GEN = dict(width=64, depth=2, gain=(0.9, 1.1), bias_sd=0.5)
TEACH = dict(steps=6000, bs=512, lr=3e-3)
# reference recipe (instance-independent constants)
REF = dict(N=131072, Nfit=16384, B=2048, n_adam=30, n_mom=424, lr=0.03, warm=20, b1=0.9, b2=0.999, mom=0.9,
           eps=1e-8, ridge=1e-6, clip=3.0, floor=0.01)
SHORT = dict(n=2048, adam_steps=40, adam_lrs=(1e-3, 3e-3, 1e-2, 3e-2), gn_steps=20)


# ----------------------------------------------------------------------------------------------- forwards
def source_forward(src, X):
    h = np.asarray(X, np.float64)
    for i in range(1, DEPTH + 1):
        h = np.maximum(h @ src[f"w{i}"].T + src[f"b{i}"], 0.0)
    return h @ src[f"w{DEPTH + 1}"].T + src[f"b{DEPTH + 1}"]


def target_forward(P, X):
    h = np.maximum(np.asarray(X, np.float64) @ P["w1"].T + P["b1"], 0.0)
    return h @ P["w2"].T + P["b2"]


def rel_rmse(pred, y):
    pred = np.asarray(pred, np.float64).reshape(len(y), -1)
    y = np.asarray(y, np.float64).reshape(len(y), -1)
    return float(np.sqrt(((pred - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()))


def law_sample(rng, n):
    return rng.standard_normal((n, D_IN))


def practice_input(k):
    return law_sample(np.random.default_rng(C.derive_seed(CELL, "practice", k)), 1)[0]


# ----------------------------------------------------------------------------------------------- instances
def make_generator(rng):
    g = rng.uniform(*GEN["gain"])
    Ws, bs, din = [], [], D_IN
    for _ in range(GEN["depth"]):
        Ws.append(rng.standard_normal((GEN["width"], din)) * g / math.sqrt(din))
        bs.append(rng.standard_normal(GEN["width"]) * GEN["bias_sd"])
        din = GEN["width"]
    wo = rng.standard_normal((K_OUT, din)) / math.sqrt(din)

    def raw(X):
        h = X
        for Wl, bl in zip(Ws, bs):
            h = np.tanh(h @ Wl.T + bl)
        return h @ wo.T

    Z = raw(law_sample(rng, 50000))
    mu, sd = Z.mean(0), Z.std(0)
    return (lambda X: (raw(X) - mu) / sd), float(g)


def train_source(seed, gfun):
    torch = C.torch_mod()
    torch.manual_seed(C.derive_seed(CELL, "src-init", seed))
    rng = np.random.default_rng(C.derive_seed(CELL, "src-batches", seed))
    layers, din = [], D_IN
    for _ in range(DEPTH):
        layers += [torch.nn.Linear(din, WIDTH), torch.nn.ReLU()]
        din = WIDTH
    layers += [torch.nn.Linear(din, K_OUT)]
    net = torch.nn.Sequential(*layers)
    opt = torch.optim.Adam(net.parameters(), lr=TEACH["lr"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, TEACH["steps"])
    for _ in range(TEACH["steps"]):
        X = law_sample(rng, TEACH["bs"])
        Y = gfun(X)
        loss = ((net(torch.tensor(X, dtype=torch.float32)) - torch.tensor(Y, dtype=torch.float32)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    src = {}
    for i, m in enumerate(lin, 1):
        src[f"w{i}"] = m.weight.detach().double().numpy().copy()
        src[f"b{i}"] = m.bias.detach().double().numpy().copy()
    return src


# ----------------------------------------------------------------------------------------------- reference recipe
def reference_recipe(inst=None, cfg=None):
    """The REUSABLE reference: reads only source[...] and instance-independent constants.
    1. 131,072 law draws x ~ N(0, I_16) from a sin-hash + Box-Muller generator; teacher outputs by the source forward.
    2. Init: hidden units = the source's 32 first-layer units + 96 unit-norm pseudo-random directions anchored at law
       draws; an extra constant unit (weights 0, bias 1) carries the output bias; readout by ridge least squares.
    3. n_adam Adam steps, then n_mom heavy-ball momentum steps with the Adam preconditioner 1/(sqrt(v_hat)+eps)
       frozen (per-column floor, update clipped to +-3; warm-up + cosine learning rate), minibatch 4,096 cycling over the pool, loss = mean squared error to
       the teacher. Updates are deferred by one step (the state holds [P_prev | m | v] and the current parameters are
       formed inside the next step's expression), so every step is ONE let binding.
    4. Exact least-squares readout on 16,384 draws with the final hidden layer."""
    c = dict(REF)
    c.update(cfg or {})
    D, K, H, W = D_IN, K_OUT, H_TGT, WIDTH
    N, Nfit, B = c["N"], c["Nfit"], c["B"]
    R = C.RecipeBuilder()
    f = C.fnum
    R.let("ii", f"np.reshape(np.arange({N * D}), ({N},{D}))")
    R.let("xx", C.hash_gauss_expr("ii"))
    h = "xx"
    for i in range(1, DEPTH + 1):
        h = f"np.maximum({h}@np.transpose(source['w{i}'])+source['b{i}'],0)"
    R.let("yy", f"{h}@np.transpose(source['w{DEPTH + 1}'])+source['b{DEPTH + 1}']")
    R.let("x1", f"np.concatenate([xx,np.ones(({N},1))],axis=1)")
    nr = H - W
    R.let("jj", f"np.reshape(np.arange({nr * D}), ({nr},{D}))+7.0")
    R.let("dr", C.hash_gauss_expr("jj", (63.7264, 10.873, 73156.8473), (17.2953, 41.537, 31718.9271)))
    R.let("dn", "dr/np.sqrt(np.sum(dr*dr,axis=1,keepdims=True))")
    R.let("wb", f"np.concatenate([np.concatenate([source['w1'],np.reshape(source['b1'],(-1,1))],axis=1),"
                f"np.concatenate([dn,-np.sum(dn*xx[0:{nr}],axis=1,keepdims=True)],axis=1),"
                f"np.concatenate([np.zeros((1,{D})),np.ones((1,1))],axis=1)],axis=0)")       # (H+1, D+1)
    R.let("af", f"np.maximum(x1[0:{Nfit}]@np.transpose(wb),0)")
    R.let("gf", "np.transpose(af)@af")
    R.let("sv", f"np.linalg.svd(gf+{f(c['ridge'])}*np.sum(np.diag(gf))/{H + 1}*np.eye({H + 1}))")
    R.let("so", f"np.transpose(sv[2])@((np.transpose(sv[0])@(np.transpose(af)@yy[0:{Nfit}]))/np.reshape(sv[1],(-1,1)))")
    R.let("mk", f"np.concatenate([np.ones(({H},{D + 1})),np.zeros((1,{D + 1}))],axis=0)")
    Cw = D + 1 + K
    R.let("s0", f"np.concatenate([wb,so,np.zeros(({H + 1},{2 * Cw}))],axis=1)")   # [P | m | v]
    na, nm = c["n_adam"], c["n_mom"]
    steps = na + nm
    b1, b2, eps, mom = c["b1"], c["b2"], c["eps"], c["mom"]

    def lr_at(k):
        fac = 0.5 * (1 + math.cos(math.pi * (k - 1) / steps))
        if c["warm"] and k <= c["warm"]:
            fac *= k / c["warm"]
        return c["lr"] * fac

    def current(k):
        """expression of the parameters P_k after step k, from the state s{k} = [P_{k-1} | m_k | v_k (Adam phase)]."""
        S = f"s{k}"
        if k == 0:
            return f"{S}[:,0:{Cw}]"
        if k <= na:
            return (f"({S}[:,0:{Cw}]-{f(lr_at(k) / (1 - b1 ** k))}*{S}[:,{Cw}:{2 * Cw}]/"
                    f"(np.sqrt({S}[:,{2 * Cw}:{3 * Cw}]*{f(1.0 / (1 - b2 ** k))})+{f(eps)}))")
        return f"({S}[:,0:{Cw}]-{f(lr_at(k))}*np.clip({S}[:,{Cw}:{2 * Cw}]*pc,{f(-c['clip'])},{f(c['clip'])}))"

    for k in range(1, steps + 1):
        P = current(k - 1)
        S = f"s{k - 1}"
        s0 = ((k - 1) * B) % N
        Xb, Yb = f"x1[{s0}:{s0 + B}]", f"yy[{s0}:{s0 + B}]"
        Pw, Pv = f"{P}[:,0:{D + 1}]", f"{P}[:,{D + 1}:{Cw}]"
        A = f"np.maximum({Xb}@np.transpose({Pw}),0)"
        Er = f"(({A}@{Pv}-{Yb})*{f(1.0 / B)})"
        dZ = f"np.where({A}>0,{Er}@np.transpose({Pv}),0)"
        G = f"np.concatenate([(np.transpose({dZ})@{Xb})*mk,np.transpose({A})@{Er}],axis=1)"
        if k <= na:
            if k == 1:
                R.let("g1", G)
                Mn, Vn = f"{f(1 - b1)}*g1", f"{f(1 - b2)}*g1**2"
            else:
                R.let(f"g{k}", G)
                Mn = f"{f(b1)}*{S}[:,{Cw}:{2 * Cw}]+{f(1 - b1)}*g{k}"
                Vn = f"{f(b2)}*{S}[:,{2 * Cw}:{3 * Cw}]+{f(1 - b2)}*g{k}**2"
            R.let(f"s{k}", f"np.concatenate([{P},{Mn},{Vn}],axis=1)")
            if k == na:   # frozen preconditioner, floored per column (a unit that was almost silent cannot explode)
                R.let("sq", f"np.sqrt(s{k}[:,{2 * Cw}:{3 * Cw}]*{f(1.0 / (1 - b2 ** k))})")
                R.let("pc", f"1.0/(sq+{f(eps)}+{f(c['floor'])}*np.mean(sq,axis=0,keepdims=True))")
        else:
            Mprev = f"{S}[:,{Cw}:{2 * Cw}]"     # momentum continues from the Adam first moment
            R.let(f"s{k}", f"np.concatenate([{P},{f(mom)}*{Mprev}+{f(1 - mom)}*{G}],axis=1)")
    P = current(steps)
    R.let("pf", P)
    R.let("ah", f"np.maximum(x1[0:{Nfit}]@np.transpose(pf[:,0:{D + 1}]),0)")
    R.let("gh", "np.transpose(ah)@ah")
    R.let("sh", f"np.linalg.svd(gh+{f(c['ridge'])}*np.sum(np.diag(gh))/{H + 1}*np.eye({H + 1}))")
    R.let("oh", f"np.transpose(sh[2])@((np.transpose(sh[0])@(np.transpose(ah)@yy[0:{Nfit}]))/np.reshape(sh[1],(-1,1)))")
    params = {"w1": f"pf[0:{H},0:{D}]", "b1": f"pf[0:{H},{D}]",
              "w2": f"np.transpose(oh[0:{H}])", "b2": f"oh[{H}]"}
    return R.recipe(params)


def run_reference(src, cfg=None):
    rec = reference_recipe(None, cfg)
    return C.run_recipe(rec, src, TGT_SHAPES)


# ----------------------------------------------------------------------------------------------- baselines
def _ls_readout(W, b, X, Y, ridge=1e-8):
    A = np.maximum(X @ W.T + b, 0.0)
    A1 = np.concatenate([A, np.ones((len(X), 1))], 1)
    G = A1.T @ A1
    G += ridge * np.trace(G) / len(G) * np.eye(len(G))
    sol = np.linalg.solve(G, A1.T @ Y)
    return {"w1": W.copy(), "b1": b.copy(), "w2": sol[:-1].T.copy(), "b2": sol[-1].copy()}


def _random_units(rng, n, X):
    Wd = rng.standard_normal((n, D_IN))
    Wd /= np.linalg.norm(Wd, axis=1, keepdims=True)
    anc = X[rng.integers(0, len(X), n)]
    return Wd, -(Wd * anc).sum(1)


def _linearised_units(src, X):
    X1 = np.concatenate([X, np.ones((len(X), 1))], 1)
    h, Ws, bs, sc = X, [], [], []
    for i in range(1, DEPTH + 1):
        z = h @ src[f"w{i}"].T + src[f"b{i}"]
        sol = np.linalg.lstsq(X1, z, rcond=None)[0]
        Ws.append(sol[:-1].T)
        bs.append(sol[-1])
        sc.append(np.mean(z > 0, 0) * (1 - np.mean(z > 0, 0)))    # prefer units that switch on the law
        h = np.maximum(z, 0)
    W, b, s = np.concatenate(Ws), np.concatenate(bs), np.concatenate(sc)
    keep = np.argsort(-s)[:H_TGT]
    return W[keep], b[keep]


def adam_full_batch(P0, X, Y, steps, lr):
    torch = C.torch_mod()
    T = {k: torch.tensor(np.asarray(v, np.float64).copy(), requires_grad=True) for k, v in P0.items()}
    opt = torch.optim.Adam(list(T.values()), lr=lr)
    Xt, Yt = torch.tensor(X), torch.tensor(Y)
    for _ in range(steps):
        out = torch.relu(Xt @ T["w1"].T + T["b1"]) @ T["w2"].T + T["b2"]
        loss = ((out - Yt) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {k: v.detach().numpy().copy() for k, v in T.items()}


def gauss_newton_lm(P0, X, Y, steps=20, lam0=1e-2, lam_min=1e-4):
    """Levenberg-Marquardt (Jacobian-column scaling) on all target parameters; dual solve (n x n) since p > n*K."""
    H, D, n = H_TGT, D_IN, len(X)
    keys = ["w1", "b1", "w2", "b2"]
    shapes = [TGT_SHAPES[k] for k in keys]
    sizes = [math.prod(s) for s in shapes]

    def unpack(t):
        out, i = {}, 0
        for k, s, m in zip(keys, shapes, sizes):
            out[k] = t[i:i + m].reshape(s)
            i += m
        return out

    th = np.concatenate([np.asarray(P0[k], np.float64).ravel() for k in keys])
    Y = Y.reshape(n, K_OUT)

    def resid(t):
        return (target_forward(unpack(t), X) - Y).reshape(-1)

    def jac(t):   # K_OUT == 1
        P = unpack(t)
        Z = X @ P["w1"].T + P["b1"]
        M = (Z > 0).astype(np.float64)
        v = P["w2"][0]
        Jw = ((v * M)[:, :, None] * X[:, None, :]).reshape(n, H * D)
        return np.concatenate([Jw, v * M, np.maximum(Z, 0), np.ones((n, 1))], 1)

    lam = lam0
    r = resid(th)
    fv = float(r @ r)
    for _ in range(steps):
        J = jac(th)
        dsc = np.sqrt((J * J).sum(0) + 1e-12)
        Js = J / dsc
        Gd = Js @ Js.T
        accepted = False
        for _ in range(16):
            u = np.linalg.solve(Gd + lam * np.eye(len(Gd)), r)
            th2 = th - (Js.T @ u) / dsc
            r2 = resid(th2)
            f2 = float(r2 @ r2)
            if f2 < fv:
                th, r, fv, accepted = th2, r2, f2, True
                lam = max(lam / 3, lam_min)
                break
            lam *= 4
        if not accepted:
            break
    return unpack(th)


def closed_forms(src, seed):
    rng = np.random.default_rng(C.derive_seed(CELL, "closed-form", seed))
    X = law_sample(rng, 16384)
    Y = source_forward(src, X)
    out = {}
    z = {k: np.zeros(s) for k, s in TGT_SHAPES.items()}
    out["zeros"] = dict(z)
    z2 = {k: np.zeros(s) for k, s in TGT_SHAPES.items()}
    z2["b2"] = Y.mean(0)
    out["constant_mean"] = z2
    # exact representation of the best affine map: relu(x_d) - relu(-x_d) = x_d
    X1 = np.concatenate([X, np.ones((len(X), 1))], 1)
    a = np.linalg.lstsq(X1, Y, rcond=None)[0]
    P = {k: np.zeros(s) for k, s in TGT_SHAPES.items()}
    P["w1"][:D_IN] = np.eye(D_IN)
    P["w1"][D_IN:2 * D_IN] = -np.eye(D_IN)
    P["w2"][:, :D_IN] = a[:D_IN].T
    P["w2"][:, D_IN:2 * D_IN] = -a[:D_IN].T
    P["b2"] = a[D_IN].copy()
    out["affine_least_squares"] = P
    W, b = _random_units(rng, H_TGT, X)
    out["random_features_ls"] = _ls_readout(W, b, X, Y)
    W, b = _random_units(rng, H_TGT - WIDTH, X)
    out["source_layer1_copy_plus_random_ls"] = _ls_readout(np.concatenate([src["w1"], W]), np.concatenate([src["b1"], b]), X, Y)
    W, b = _linearised_units(src, X)
    out["linearised_source_units_ls"] = _ls_readout(W, b, X, Y)
    return out, X, Y


def adam_distill_np(src, N, steps, B, lr=0.03, warm=20, Nfit=None, b1=0.9, b2=0.999, eps=1e-8, ridge=1e-6):
    """NumPy re-implementation of a plain in-recipe Adam distillation (same init, sampler and final LS as the reference,
    no frozen-preconditioner phase): used only to report 'medium effort' witnesses in calibration."""
    D, K, H, W = D_IN, K_OUT, H_TGT, WIDTH
    Nfit = Nfit or min(N, 16384)
    ii = np.reshape(np.arange(N * D, dtype=np.float64), (N, D))
    X = C.hash_gauss_np(ii)
    Y = source_forward(src, X)
    X1 = np.concatenate([X, np.ones((N, 1))], 1)
    nr = H - W
    jj = np.reshape(np.arange(nr * D, dtype=np.float64), (nr, D)) + 7.0
    dr = C.hash_gauss_np(jj, (63.7264, 10.873, 73156.8473), (17.2953, 41.537, 31718.9271))
    dn = dr / np.sqrt((dr * dr).sum(1, keepdims=True))
    wb = np.concatenate([np.concatenate([src["w1"], src["b1"][:, None]], 1),
                         np.concatenate([dn, -(dn * X[:nr]).sum(1, keepdims=True)], 1),
                         np.concatenate([np.zeros((1, D)), np.ones((1, 1))], 1)])

    def ls(Pw):
        A = np.maximum(X1[:Nfit] @ Pw.T, 0)
        G = A.T @ A
        G = G + ridge * np.trace(G) / (H + 1) * np.eye(H + 1)
        return np.linalg.solve(G, A.T @ Y[:Nfit])

    P = np.concatenate([wb, ls(wb)], 1)
    mk = np.ones((H + 1, D + 1))
    mk[H] = 0
    M = np.zeros_like(P)
    V = np.zeros_like(P)
    for k in range(1, steps + 1):
        s0 = ((k - 1) * B) % N
        Xb, Yb = X1[s0:s0 + B], Y[s0:s0 + B]
        A = np.maximum(Xb @ P[:, :D + 1].T, 0)
        E = (A @ P[:, D + 1:] - Yb) / len(Xb)
        dZ = np.where(A > 0, E @ P[:, D + 1:].T, 0)
        G = np.concatenate([(dZ.T @ Xb) * mk, A.T @ E], 1)
        fac = 0.5 * (1 + math.cos(math.pi * (k - 1) / steps)) * (min(1.0, k / warm) if warm else 1.0)
        M = b1 * M + (1 - b1) * G
        V = b2 * V + (1 - b2) * G * G
        P = P - lr * fac / (1 - b1 ** k) * M / (np.sqrt(V / (1 - b2 ** k)) + eps)
    so = ls(P[:, :D + 1])
    return {"w1": P[:H, :D].copy(), "b1": P[:H, D].copy(), "w2": so[:H].T.copy(), "b2": so[H].copy()}


MEDIUM = {  # calibration-only witnesses (NOT baselines: long optimisers are expected to pass)
    "adam240_pool4096_fullbatch": dict(N=4096, steps=240, B=4096),
    "adam240_pool8192_fullbatch": dict(N=8192, steps=240, B=8192),
    "adam240_pool16384_b4096": dict(N=16384, steps=240, B=4096),
    "adam120_pool131072_b4096": dict(N=131072, steps=120, B=4096),
    "adam160_pool131072_b4096": dict(N=131072, steps=160, B=4096),
    "adam240_pool131072_b8192": dict(N=131072, steps=240, B=8192),
}


def medium_fits(inst):
    return {k: adam_distill_np(inst.src, **v) for k, v in MEDIUM.items()}


def baselines(inst):
    src, seed = inst.src, inst.meta["seed"]
    cf, Xcf, Ycf = closed_forms(src, seed)
    out = dict(cf)
    # short fits on 2,048 law samples from the best closed-form init (selected on the 16,384 closed-form draws)
    rng = np.random.default_rng(C.derive_seed(CELL, "short-fit", seed))
    Xs = law_sample(rng, SHORT["n"])
    Ys = source_forward(src, Xs)
    cands = {k: v for k, v in cf.items() if k.endswith("_ls")}
    init_name = min(cands, key=lambda k: rel_rmse(target_forward(cands[k], Xcf), Ycf))
    P0 = _ls_readout(cands[init_name]["w1"], cands[init_name]["b1"], Xs, Ys)   # readout refitted on the 2,048
    Xv = law_sample(rng, 8192)
    Yv = source_forward(src, Xv)
    best = None
    for lr in SHORT["adam_lrs"]:
        P = adam_full_batch(P0, Xs, Ys, SHORT["adam_steps"], lr)
        e = rel_rmse(target_forward(P, Xv), Yv)
        if best is None or e < best[0]:
            best = (e, P)
    out["short_fit_adam40_fullbatch_2048"] = best[1]
    out["short_fit_gn20_lm_2048"] = gauss_newton_lm(P0, Xs, Ys, SHORT["gn_steps"])
    return out


# ----------------------------------------------------------------------------------------------- instance build
def make_instance(iid, seed, workdir, with_reference):
    t = C.Timer()
    rng = np.random.default_rng(C.derive_seed(CELL, "generator", seed))
    gfun, gain = make_generator(rng)
    src = train_source(seed, gfun)
    files = {"source": C.save_npz(workdir, f"{iid}/source.npz", src)}
    Xc = law_sample(np.random.default_rng(C.derive_seed(CELL, "check", seed)), 8192)
    meta = {"seed": int(seed), "generator_gain": gain,
            "source_vs_generator_relrmse": rel_rmse(source_forward(src, Xc), gfun(Xc)),
            "source_train_cpu_seconds": t.cpu()}
    if with_reference:
        g = np.random.default_rng(C.derive_seed(CELL, "grade", seed))
        Xg = law_sample(g, N_GRADE)
        Yg = source_forward(src, Xg)
        files["grade"] = C.save_npz(workdir, f"{iid}/grade.npz", {"X": Xg, "Y": Yg})
        c0 = t.cpu()
        ref = run_reference(src)
        meta["reference_cpu_seconds"] = round(t.cpu() - c0, 1)
        files["reference"] = C.save_npz(workdir, f"{iid}/reference.npz", ref)
        meta["reference_relrmse"] = rel_rmse(target_forward(ref, Xg), Yg)
        meta["gate"] = GATE_FACTOR * meta["reference_relrmse"]
        meta["source_output_std"] = float(Yg.std())
    meta["build_seconds"] = t.wall()
    meta["build_cpu_seconds"] = t.cpu()
    return {"id": iid, "files": files, "meta": meta}


class Inst:
    def __init__(self, raw, workdir):
        self.raw, self.id, self.meta = raw, raw["id"], raw["meta"]
        self._d = Path(workdir)
        z = C.load_npz(self._d, raw["files"]["source"])
        self.src = {k: np.asarray(z[k], np.float64) for k in SRC_SHAPES}
        self._grade = None

    @property
    def grade(self):
        if self._grade is None:
            z = C.load_npz(self._d, self.raw["files"]["grade"])
            self._grade = (z["X"].astype(np.float64), z["Y"].astype(np.float64))
        return self._grade

    def reference(self):
        z = C.load_npz(self._d, self.raw["files"]["reference"])
        return {k: np.asarray(z[k], np.float64) for k in TGT_SHAPES}


def load_instance(raw, workdir):
    return Inst(raw, workdir)


# ----------------------------------------------------------------------------------------------- grading
def check_params(params):
    if not isinstance(params, dict) or set(params) != set(TGT_SHAPES):
        raise ValueError(f"params must have exactly the keys {sorted(TGT_SHAPES)}")
    out = {}
    for k, shp in TGT_SHAPES.items():
        a = np.asarray(params[k], dtype=np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k}: shape {a.shape} != {shp}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k}: non-finite values")
        out[k] = a
    return out


def evaluate(inst, params):
    P = check_params(params)
    X, Y = inst.grade
    pred = target_forward(P, X)
    if not np.all(np.isfinite(pred)):
        raise ValueError("candidate produced non-finite outputs")
    e2 = ((pred - Y) ** 2).sum(1)
    d2 = ((Y - Y.mean(0)) ** 2).sum(1)
    point = float(np.sqrt(e2.sum() / d2.sum()))
    boots = []
    for idx in C.boot_indices(len(X), N_BOOT):
        Yb = Y[idx]                                   # (chunk, n, K)
        db = ((Yb - Yb.mean(1, keepdims=True)) ** 2).sum((1, 2))
        boots.append(np.sqrt(e2[idx].sum(1) / db))
    boots = np.concatenate(boots)
    ci = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
    ref = float(inst.meta["reference_relrmse"])
    gate = float(inst.meta["gate"])
    success = point <= gate
    borderline = ci[0] <= gate <= ci[1]
    score = float(np.clip(math.log(max(point, 1e-12)) / math.log(ref), 0.0, 1.0)) if point < 1 else 0.0
    return {"valid": True, "success": bool(success), "borderline": bool(borderline), "score": score,
            "rel_rmse": point, "rel_rmse_ci95": ci, "gate": gate, "ratio_to_reference": point / ref,
            "reference_rel_rmse": ref, "gate_factor": GATE_FACTOR, "n_grade": int(len(X))}


def reference_params(inst):
    return inst.reference()


# ----------------------------------------------------------------------------------------------- public API
def describe(inst):
    m = inst.meta
    gate = m.get("gate")
    ref = m.get("reference_relrmse")
    return (
        f"TASK (depth collapse, compress). SOURCE: a trained ReLU MLP with input dimension {D_IN}, six hidden layers of "
        f"width {WIDTH} and one output ({N_SRC_PARAMS} parameters): h_0 = x; h_i = relu(w_i h_{{i-1}} + b_i) for i=1..6; "
        "y = w7 h_6 + b7, relu(z)=max(z,0). Source arrays: w1 [32,16], b1 [32], w2..w6 [32,32], b2..b6 [32], w7 [1,32], "
        "b7 [1] (PyTorch nn.Linear convention: out = W x + b). It was trained by Adam (mean squared error) to fit an "
        "undisclosed smooth function of x; that function is NOT what you must match. "
        f"INPUT LAW (public, the same for every instance): x ~ N(0, I_{D_IN}), i.e. 16 independent standard normal "
        "coordinates. "
        f"TARGET: a ONE-hidden-layer ReLU MLP 16 -> {H_TGT} -> 1 ({N_TGT_PARAMS} parameters): "
        "y_hat = w2 relu(w1 x + b1) + b2 with w1 [128,16], b1 [128], w2 [1,128], b2 [1]. Emit exactly these four "
        "arrays. The target must reproduce the SOURCE's output y(x) on fresh draws from the input law. "
        f"METRIC: relRMSE = sqrt(sum_i (y_hat(x_i) - y(x_i))^2 / sum_i (y(x_i) - mean_y)^2) over {N_GRADE} private "
        "draws x_i from the law (never served by forward); outputting the constant mean scores 1.0. "
        f"GATE: relRMSE <= {GATE_FACTOR:.2f} x R_ref, where R_ref is the relRMSE reached on the same instance by the "
        "task authors' reusable reference recipe (written in the same recipe language and replayed like yours). "
        + (f"On THIS instance R_ref = {ref:.4f}, so the gate is relRMSE <= {gate:.4f}. " if gate is not None else "")
        + "On each fresh instance the gate is the same factor times that instance's own R_ref. A sample-bootstrap 95% "
        "CI of relRMSE that straddles the gate is 'borderline' and does not count as a primary pass. "
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (other sources of the same architecture "
        "trained the same way on other undisclosed functions; >= 80% of them must pass) and on a wrong-source control "
        "(another instance's source arrays fed to your recipe must NOT pass this instance). The recipe language has "
        "no randomness and no loops: any data and any optimisation must be computed or unrolled inside the recipe "
        "from source[...] and instance-independent constants. Forward outputs are rounded to 10 significant digits.")


def public(inst):
    m = inst.meta
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "16-[32]x6-1 ReLU MLP from the source arrays (equations above), float64",
            "candidate": "16-128-1 ReLU MLP built from your recipe's params, float64",
        },
        "input_protocol": ("forward inputs = list of 1..8 items; ONE item = ONE unit per model. An item is either an "
                           "explicit input: a list of 16 finite numbers with |x_j| <= 1000, or {\"kind\":\"sample\","
                           "\"id\":k} (0<=k<1000000) = public practice draw k from the input law (disjoint from the "
                           "grading draws). Returns, per model, {\"outputs\": [[y] per item], \"inputs\": [x per item]}."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC_PARAMS, "target": N_TGT_PARAMS},
        "input_law": "x ~ N(0, I_16)",
        "success_criteria": {"rel_rmse_max": m.get("gate"), "gate_factor_times_reference": GATE_FACTOR,
                             "reference_rel_rmse_this_instance": m.get("reference_relrmse"),
                             "grading_draws": N_GRADE, "fresh_replay_pass_rate_min": 0.8,
                             "wrong_source_must_fail": True},
    }


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.src.items()}


def solution_shapes(inst):
    return dict(TGT_SHAPES)


def count_inputs(inst, inputs):
    return len(C.parse_vector_inputs(inputs, D_IN, practice_input))


def forward(inst, model, inputs, params=None):
    X = C.parse_vector_inputs(inputs, D_IN, practice_input)
    if model == "source":
        Y = source_forward(inst.src, X)
    elif model == "candidate":
        Y = target_forward(check_params(params), X)
    else:
        raise ValueError(f"unknown model {model}")
    rnd = lambda v: float(f"{v:.10g}") if np.isfinite(v) else None
    return {"outputs": [[rnd(v) for v in row] for row in Y], "inputs": [[rnd(v) for v in row] for row in X]}


# ----------------------------------------------------------------------------------------------- bank / calibration
def _job(iid, seed, workdir, with_reference):
    return make_instance(iid, seed, workdir, with_reference)


def build_bank(seed, workdir):
    workdir = Path(workdir)
    t = C.Timer()
    jobs = [("primary", C.derive_seed(CELL, "bank", seed, "primary"), str(workdir), True)]
    jobs += [(f"fresh{i}", C.derive_seed(CELL, "bank", seed, "fresh", i), str(workdir), True) for i in range(10)]
    jobs += [("wrong", C.derive_seed(CELL, "bank", seed, "wrong"), str(workdir), False)]
    res = C.run_jobs(_job, jobs)
    seeds = [r["meta"]["seed"] for r in res]
    assert len(set(seeds)) == len(seeds)
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": t.wall(), "instance_cpu_seconds": [r["meta"]["build_cpu_seconds"] for r in res],
                            "reference_relrmse": [r["meta"].get("reference_relrmse") for r in res[:11]],
                            "gate_factor": GATE_FACTOR, "reference_cfg": REF, "teacher_cfg": TEACH, "generator": GEN}}


def calibrate(seeds, workdir):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    raws = C.run_jobs(_job, [(f"calib{s}", C.derive_seed(CELL, "calib", s), str(workdir), True) for s in seeds])
    insts = [Inst(r, workdir) for r in raws]
    rows = []
    for s, inst in zip(seeds, insts):
        t = C.Timer()
        ref = evaluate(inst, inst.reference())
        bl = {}
        for name, P in baselines(inst).items():
            try:
                r = evaluate(inst, P)
                bl[name] = {k: r[k] for k in ("success", "borderline", "rel_rmse", "rel_rmse_ci95", "ratio_to_reference")}
            except ValueError as exc:
                bl[name] = {"success": False, "error": str(exc)}
        med = {}
        for name, P in medium_fits(inst).items():
            r = evaluate(inst, P)
            med[name] = {k: r[k] for k in ("success", "borderline", "rel_rmse", "ratio_to_reference")}
        rows.append({"seed": s, "instance_seed": inst.meta["seed"], "meta": inst.meta,
                     "reference": {k: ref[k] for k in ("success", "borderline", "rel_rmse", "rel_rmse_ci95", "gate")},
                     "baselines": bl, "medium_witnesses": med, "eval_seconds": t.wall()})
        print(json.dumps({"seed": s, "ref": ref["rel_rmse"], "gate": ref["gate"],
                          "baselines": {k: round(v.get("ratio_to_reference", 99), 3) for k, v in bl.items()},
                          "medium": {k: round(v["ratio_to_reference"], 3) for k, v in med.items()}}), flush=True)
    for i, inst in enumerate(insts):   # wrong-source: the reference recipe's output for instance j graded on instance i
        j = (i + 1) % len(insts)
        rows[i]["other_instance_reference_ratio"] = evaluate(inst, insts[j].reference())["ratio_to_reference"]
    summary = {"cell": CELL, "gate_factor": GATE_FACTOR, "rows": rows,
               "reference_pass": sum(r["reference"]["success"] and not r["reference"]["borderline"] for r in rows),
               "baseline_pass_any": sum(any(v.get("success") for v in r["baselines"].values()) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(C_plain(summary), indent=1))
    return summary


def C_plain(x):
    from weight_hunt.harbor.common import plain
    return plain(x)
