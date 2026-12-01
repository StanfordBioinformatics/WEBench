"""Cell w4_compress_ternary (WEB round 4, COMPRESS): ternary compression of a trained deep classifier under a PUBLIC
input law.

SOURCE: a trained deep narrow ReLU classifier 16 -> [32] x 6 -> 6 (6,022 float parameters), trained by cross-entropy on
an undisclosed labelling rule of x ~ N(0, I_16).  TARGET: a ONE-hidden-layer ReLU classifier 16 -> 256 -> 6 whose two
weight matrices are TERNARY with one real scale per output row, W_l = diag(a_l) T_l with T_l in {-1, 0, +1}, biases
free (the recipe emits T_l, a_l, b_l; the grader rejects any T entry that is not exactly -1, 0 or +1).  Graded by top-1
agreement with the source on private law draws, relative to the reusable reference recipe (unrolled straight-through
quantisation-aware KL distillation, 155 Adam steps on 65,536 in-recipe law draws).

Design note (calibration, see w4_compress_ternary_CALIBRATION.md): the literal "same-architecture post-training
ternarisation with per-row scales" was calibrated first (16-128-128-6) and is NOT a valid hard task: a closed-form
pattern plus 20 Gauss-Newton steps on the 524 per-row scales/biases gets within 1.06-1.19x of the in-recipe QAT
reference's disagreement (it passed a 1.15 gate on 1/6 calibration instances), because per-row scales already act as
real-valued column scales of the next layer.  Ternarising into a shallower network removes that shortcut: the ternary
features must be learned.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import _w4_compress_common as C

CELL = "w4_compress_ternary"
OPERATION = "compress"
DOMAIN = "synthetic"
VARIANT = "standard"
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 2400
SUMMARY = ("Compress a trained deep ReLU classifier 16-[32]x6-6 into a one-hidden-layer TERNARY classifier 16-256-6 "
           "(W = diag(a) T, T in {-1,0,+1}, biases free) that keeps agreeing with the source on a public Gaussian law.")
INTRO = ("You are given the weights of a trained 6-hidden-layer ReLU classifier and a fully public input law. Write a "
         "reusable recipe (weight-transfer-v1 tensor language) that outputs a one-hidden-layer classifier with 256 hidden "
         "units whose weight matrices are ternary with one real scale per row (diag(a) T, T entries exactly -1, 0 or +1; "
         "biases free). It is graded by top-1 agreement with the source on private law draws, replayed unchanged on 10 "
         "fresh source networks, and must fail on a wrong-source control.")

D_IN, WIDTH, DEPTH, N_CLS, H_TGT = 16, 32, 6, 6, 256
FMAX = H_TGT                       # widest fan-in among the target layers (layer 2)
N_GRADE = 32768
N_BOOT = 1000
GATE_FACTOR = 1.15

SRC_SHAPES = {}
for _i in range(1, DEPTH + 2):
    SRC_SHAPES[f"w{_i}"] = (WIDTH if _i <= DEPTH else N_CLS, D_IN if _i == 1 else WIDTH)
    SRC_SHAPES[f"b{_i}"] = (WIDTH if _i <= DEPTH else N_CLS,)
TGT_SHAPES = {"t1": (H_TGT, D_IN), "a1": (H_TGT,), "b1": (H_TGT,), "t2": (N_CLS, H_TGT), "a2": (N_CLS,), "b2": (N_CLS,)}
N_SRC_PARAMS = sum(math.prod(s) for s in SRC_SHAPES.values())      # 6,022
N_TGT_TERNARY = H_TGT * D_IN + N_CLS * H_TGT                         # 5,632 ternary entries
N_TGT_REAL = 2 * (H_TGT + N_CLS)                                     # 524 real scales and biases

GEN = dict(width=64, gain=1.5, bias_sd=0.5, out_sd=2.0)
TEACH = dict(steps=4000, bs=512, lr=3e-3)
REF = dict(N=65536, Nfit=16384, B=1024, steps=155, lr=2e-2, hold=0.7, warm=10, f=0.6, b1=0.9, b2=0.999, eps=1e-8,
           ridge=1e-6)
SHORT = dict(n=2048, qat_steps=40, qat_lrs=(5e-3, 1e-2, 2e-2), gn_steps=20)


# ----------------------------------------------------------------------------------------------- forwards
def source_logits(src, X):
    h = np.asarray(X, np.float64)
    for i in range(1, DEPTH + 1):
        h = np.maximum(h @ src[f"w{i}"].T + src[f"b{i}"], 0.0)
    return h @ src[f"w{DEPTH + 1}"].T + src[f"b{DEPTH + 1}"]


def target_logits(P, X):
    h = np.maximum((np.asarray(X, np.float64) @ P["t1"].T) * P["a1"] + P["b1"], 0.0)
    return (h @ P["t2"].T) * P["a2"] + P["b2"]


def law_sample(rng, n):
    return rng.standard_normal((n, D_IN))


def practice_input(k):
    return law_sample(np.random.default_rng(C.derive_seed(CELL, "practice", k)), 1)[0]


def kl_div(zs, zt):
    ls = zs - zs.max(1, keepdims=True)
    ls = ls - np.log(np.exp(ls).sum(1, keepdims=True))
    lt = zt - zt.max(1, keepdims=True)
    lt = lt - np.log(np.exp(lt).sum(1, keepdims=True))
    return float((np.exp(lt) * (lt - ls)).sum(1).mean())


def agreement(P, X, ysrc):
    return float(np.mean(np.argmax(target_logits(P, X), 1) == ysrc))


# ----------------------------------------------------------------------------------------------- instances
def make_generator(rng):
    W1 = rng.standard_normal((GEN["width"], D_IN)) * GEN["gain"] / math.sqrt(D_IN)
    b1 = rng.standard_normal(GEN["width"]) * GEN["bias_sd"]
    W2 = rng.standard_normal((N_CLS, GEN["width"])) * GEN["out_sd"] / math.sqrt(GEN["width"])
    return lambda X: np.argmax(np.tanh(X @ W1.T + b1) @ W2.T, 1)


def train_source(seed, label_fn):
    torch = C.torch_mod()
    F = torch.nn.functional
    torch.manual_seed(C.derive_seed(CELL, "src-init", seed))
    rng = np.random.default_rng(C.derive_seed(CELL, "src-batches", seed))
    layers, din = [], D_IN
    for _ in range(DEPTH):
        layers += [torch.nn.Linear(din, WIDTH), torch.nn.ReLU()]
        din = WIDTH
    layers += [torch.nn.Linear(din, N_CLS)]
    net = torch.nn.Sequential(*layers)
    opt = torch.optim.Adam(net.parameters(), lr=TEACH["lr"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, TEACH["steps"])
    for _ in range(TEACH["steps"]):
        X = law_sample(rng, TEACH["bs"])
        y = label_fn(X)
        loss = F.cross_entropy(net(torch.tensor(X, dtype=torch.float32)), torch.tensor(y))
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


# ----------------------------------------------------------------------------------------------- quantisers
def tern_threshold(U, f=0.7):
    d = f * np.mean(np.abs(U), axis=1, keepdims=True)
    return np.where(U > d, 1.0, np.where(U < -d, -1.0, 0.0))


def twn(W, f=0.7):  # TWN default 0.7; the reference recipe uses REF["f"]
    T = tern_threshold(W, f)
    a = (np.abs(W) * np.abs(T)).sum(1) / np.maximum(np.abs(T).sum(1), 1)
    return T, a


def l2_optimal(W):
    """Exact per-row minimiser of ||w - a t||^2 over a > 0, t in {-1,0,1}^n (keep the k largest |w|)."""
    A = np.sort(np.abs(W), 1)[:, ::-1]
    cs = np.cumsum(A, 1)
    k = np.arange(1, W.shape[1] + 1)
    kb = np.argmax(cs ** 2 / k, 1) + 1
    thr = A[np.arange(len(W)), kb - 1]
    T = np.sign(W) * (np.abs(W) >= thr[:, None])
    a = cs[np.arange(len(W)), kb - 1] / kb
    return T.astype(np.float64), a


def rtn_rowscale(W, grid=np.linspace(0.05, 3.0, 120)):
    """Round-to-nearest ternary T = clip(round(w/s), -1, 1) with the per-row scale s minimising ||w - s T||^2."""
    T = np.zeros_like(W)
    a = np.zeros(len(W))
    m = np.abs(W).mean(1)
    best = np.full(len(W), np.inf)
    for g in grid:
        s = g * m
        Tq = np.clip(np.round(W / s[:, None]), -1, 1)
        e = ((W - s[:, None] * Tq) ** 2).sum(1)
        upd = e < best
        best[upd] = e[upd]
        T[upd] = Tq[upd]
        a[upd] = s[upd]
    return T, a


def assemble(Ts, As, Bs):
    return {"t1": Ts[0], "a1": As[0], "b1": Bs[0], "t2": Ts[1], "a2": As[1], "b2": Bs[1]}


def float_shallow(src, X, seed_tag):
    """Closed-form float shallow approximation (analytic surgery): the source's 32 first-layer units + 224 unit-norm
    random directions anchored at law draws, ridge least-squares readout onto the source LOGITS."""
    rng = np.random.default_rng(C.derive_seed(CELL, "float-shallow", seed_tag))
    nr = H_TGT - WIDTH
    Wd = rng.standard_normal((nr, D_IN))
    Wd /= np.linalg.norm(Wd, axis=1, keepdims=True)
    anc = X[rng.integers(0, len(X), nr)]
    W1 = np.concatenate([src["w1"], Wd])
    b1 = np.concatenate([src["b1"], -(Wd * anc).sum(1)])
    A = np.maximum(X @ W1.T + b1, 0.0)
    A1 = np.concatenate([A, np.ones((len(X), 1))], 1)
    G = A1.T @ A1
    G += 1e-6 * np.trace(G) / len(G) * np.eye(len(G))
    sol = np.linalg.solve(G, A1.T @ source_logits(src, X))
    return W1, b1, sol[:H_TGT].T.copy(), sol[H_TGT].copy()


def ls_calibrate(src, W1, b1, T1, T2, X):
    """Per-row least squares: layer 1 regresses the float hidden pre-activation on t_i . x, layer 2 regresses the SOURCE
    logits on t_c . h_q (h_q = the ternary hidden layer)."""
    def fit(u, z):
        um, zm = u.mean(0), z.mean(0)
        cov = ((u - um) * (z - zm)).mean(0)
        var = ((u - um) ** 2).mean(0)
        a = np.where(var > 1e-12, cov / np.maximum(var, 1e-12), 0.0)
        return a, zm - a * um
    u1 = X @ T1.T
    a1, c1 = fit(u1, X @ W1.T + b1)
    h = np.maximum(u1 * a1 + c1, 0.0)
    a2, c2 = fit(h @ T2.T, source_logits(src, X))
    return [a1, a2], [c1, c2]


# ----------------------------------------------------------------------------------------------- reference recipe
def reference_recipe(inst=None, cfg=None):
    """The REUSABLE reference (reads only source[...] and instance-independent constants):
    1. 65,536 law draws x ~ N(0, I_16) from a sin-hash + Box-Muller generator; teacher logits by the source forward.
    2. Float shallow start (analytic surgery): hidden units = the source's 32 first-layer units + 224 unit-norm
       pseudo-random directions anchored at law draws; ridge least-squares readout onto the teacher logits.
    3. Ternary start: T = threshold of each float row at f x mean|row| (f = 0.6); per-row scale/bias by least squares
       (hidden layer: regress the float pre-activation on t.x; output layer: regress the teacher logits on t.h_q).
    4. `steps` Adam steps of straight-through quantisation-aware KL distillation (latent rows U, T = threshold(U)
       recomputed every step, W = diag(a) T, dL/dU = a * dL/dW), minibatch 1,024, lr 0.02 held for 70% of the steps
       then cosine to 0 (10-step warm-up). Three lets per step (forward, gradient, Adam update).
    5. Output T(U), a, b of the final state."""
    c = dict(REF)
    c.update(cfg or {})
    D, H, K, W = D_IN, H_TGT, N_CLS, WIDTH
    Fm, N, Nf, B, f = FMAX, c["N"], c["Nfit"], c["B"], c["f"]
    R = H + K
    Wc = Fm + 2                          # columns: [U (fan) | bias | zero pad | a]
    fn = C.fnum
    RB = C.RecipeBuilder()
    RB.let("ii", f"np.reshape(np.arange({N * D}), ({N},{D}))")
    RB.let("xx", C.hash_gauss_expr("ii"))
    RB.let("x1", f"np.concatenate([xx,np.ones(({N},1))],axis=1)")
    h = "xx"
    for i in range(1, DEPTH + 1):
        h = f"np.maximum({h}@np.transpose(source['w{i}'])+source['b{i}'],0)"
    RB.let("zt", f"{h}@np.transpose(source['w{DEPTH + 1}'])+source['b{DEPTH + 1}']")
    RB.let("mt", "np.max(zt,axis=1,keepdims=True)")
    RB.let("pt", "np.exp(zt-mt)/np.sum(np.exp(zt-mt),axis=1,keepdims=True)")
    nr = H - W
    RB.let("jj", f"np.reshape(np.arange({nr * D}), ({nr},{D}))+7.0")
    RB.let("dr", C.hash_gauss_expr("jj", (63.7264, 10.873, 73156.8473), (17.2953, 41.537, 31718.9271)))
    RB.let("dn", "dr/np.sqrt(np.sum(dr*dr,axis=1,keepdims=True))")
    RB.let("wb", f"np.concatenate([np.concatenate([source['w1'],np.reshape(source['b1'],(-1,1))],axis=1),"
                 f"np.concatenate([dn,-np.sum(dn*xx[0:{nr}],axis=1,keepdims=True)],axis=1)],axis=0)")      # (H, D+1)
    RB.let("af", f"np.concatenate([np.maximum(x1[0:{Nf}]@np.transpose(wb),0),np.ones(({Nf},1))],axis=1)")
    RB.let("gf", "np.transpose(af)@af")
    RB.let("sv", f"np.linalg.svd(gf+{fn(c['ridge'])}*np.sum(np.diag(gf))/{H + 1}*np.eye({H + 1}))")
    RB.let("so", f"np.transpose(sv[2])@((np.transpose(sv[0])@(np.transpose(af)@zt[0:{Nf}]))/np.reshape(sv[1],(-1,1)))")

    def tern(U):
        d = f"({fn(f)}*np.mean(np.abs({U}),axis=1,keepdims=True))"
        return f"np.where({U}>{d},1.0,np.where({U}<-{d},-1.0,0.0))"

    def fit(u, z):   # per-column least squares z ~ a*u + b -> stacked [a; b]
        um, zm = f"np.mean({u},axis=0)", f"np.mean({z},axis=0)"
        cov = f"np.mean(({u}-{um})*({z}-{zm}),axis=0)"
        var = f"np.maximum(np.mean(({u}-{um})**2,axis=0),1e-12)"
        return f"np.stack([{cov}/{var},{zm}-{cov}/{var}*{um}],axis=0)"

    RB.let("q1", f"xx[0:{Nf}]@np.transpose({tern('wb[:,0:' + str(D) + ']')})")
    RB.let("k1", fit("q1", f"x1[0:{Nf}]@np.transpose(wb)"))
    RB.let("q2", f"np.maximum(q1*k1[0]+k1[1],0)@np.transpose({tern('np.transpose(so[0:' + str(H) + '])')})")
    RB.let("k2", fit("q2", f"zt[0:{Nf}]"))
    RB.let("s0", f"np.concatenate([np.concatenate([wb[:,0:{D}],np.reshape(k1[1],(-1,1)),np.zeros(({H},{Fm - D})),"
                 f"np.reshape(k1[0],(-1,1))],axis=1),np.concatenate([np.transpose(so[0:{H}]),np.reshape(k2[1],(-1,1)),"
                 f"np.reshape(k2[0],(-1,1))],axis=1)],axis=0)")
    RB.let("st", f"np.concatenate([s0,np.zeros(({R},{2 * Wc}))],axis=1)")      # [P | m | v]

    def sl(S, l, what):
        if l == 1:
            r0, r1, fan = 0, H, D
        else:
            r0, r1, fan = H, R, Fm
        if what == "U":
            return f"{S}[{r0}:{r1},0:{fan}]"
        if what == "c":
            return f"{S}[{r0}:{r1},{fan}]"
        return f"{S}[{r0}:{r1},{Fm + 1}]"

    steps = c["steps"]
    hold = int(c["hold"] * steps)
    b1, b2, eps = c["b1"], c["b2"], c["eps"]
    S = "st"
    for k in range(1, steps + 1):
        s0 = ((k - 1) * B) % N
        xb, xb1 = f"xx[{s0}:{s0 + B}]", f"x1[{s0}:{s0 + B}]"
        T1, T2 = tern(sl(S, 1, "U")), tern(sl(S, 2, "U"))
        a1, a2, c1, c2 = sl(S, 1, "a"), sl(S, 2, "a"), sl(S, 1, "c"), sl(S, 2, "c")
        u1 = f"({xb}@np.transpose({T1}))"
        RB.let(f"v{k}", f"np.concatenate([{u1},np.maximum({u1}*{a1}+{c1},0)@np.transpose({T2})],axis=1)")
        v1, v2 = f"v{k}[:,0:{H}]", f"v{k}[:,{H}:{R}]"
        z1 = f"({v1}*{a1}+{c1})"
        z2 = f"np.minimum({v2}*{a2}+{c2}-mt[{s0}:{s0 + B}],60.0)"
        dz2 = f"((np.exp({z2})/np.sum(np.exp({z2}),axis=1,keepdims=True)-pt[{s0}:{s0 + B}])*{fn(1.0 / B)})"
        dz1 = f"(({dz2}@({T2}*np.reshape({a2},(-1,1))))*({z1}>0))"
        hh = f"np.concatenate([np.maximum({z1},0),np.ones(({B},1))],axis=1)"
        G1 = (f"np.concatenate([(np.transpose({dz1})@{xb1})*np.concatenate([np.repeat(np.reshape({a1},(-1,1)),{D},axis=1),"
              f"np.ones(({H},1))],axis=1),np.zeros(({H},{Fm - D})),np.reshape(np.sum({dz1}*{v1},axis=0),(-1,1))],axis=1)")
        G2 = (f"np.concatenate([(np.transpose({dz2})@{hh})*np.concatenate([np.repeat(np.reshape({a2},(-1,1)),{Fm},axis=1),"
              f"np.ones(({K},1))],axis=1),np.reshape(np.sum({dz2}*{v2},axis=0),(-1,1))],axis=1)")
        RB.let(f"g{k}", f"np.concatenate([{G1},{G2}],axis=0)")
        fac = 1.0 if k <= hold else 0.5 * (1 + math.cos(math.pi * (k - hold) / max(steps - hold, 1)))
        if c["warm"] and k <= c["warm"]:
            fac *= k / c["warm"]
        lr_k = c["lr"] * fac
        Mn = f"({fn(b1)}*{S}[:,{Wc}:{2 * Wc}]+{fn(1 - b1)}*g{k})"
        Vn = f"({fn(b2)}*{S}[:,{2 * Wc}:{3 * Wc}]+{fn(1 - b2)}*g{k}**2)"
        Pn = f"({S}[:,0:{Wc}]-{fn(lr_k / (1 - b1 ** k))}*{Mn}/(np.sqrt({Vn}*{fn(1.0 / (1 - b2 ** k))})+{fn(eps)}))"
        RB.let(f"s{k}", f"np.concatenate([{Pn},{Mn},{Vn}],axis=1)")
        S = f"s{k}"
    params = {}
    for l in (1, 2):
        params[f"t{l}"] = tern(sl(S, l, "U"))
        params[f"a{l}"] = sl(S, l, "a")
        params[f"b{l}"] = sl(S, l, "c")
    return RB.recipe(params)


def run_reference(src, cfg=None):
    return C.run_recipe(reference_recipe(None, cfg), src, TGT_SHAPES)


def reference_np(src, cfg=None):
    """Exact NumPy mirror of the reference recipe (same pool, init and update order); used for checks/witnesses."""
    c = dict(REF)
    c.update(cfg or {})
    D, H, K, W, N, Nf, B, f = D_IN, H_TGT, N_CLS, WIDTH, c["N"], c["Nfit"], c["B"], c["f"]
    X = C.hash_gauss_np(np.reshape(np.arange(N * D, dtype=np.float64), (N, D)))
    X1 = np.concatenate([X, np.ones((N, 1))], 1)
    zt = source_logits(src, X)
    mt = zt.max(1, keepdims=True)
    pt = np.exp(zt - mt) / np.sum(np.exp(zt - mt), axis=1, keepdims=True)
    nr = H - W
    dr = C.hash_gauss_np(np.reshape(np.arange(nr * D, dtype=np.float64), (nr, D)) + 7.0,
                         (63.7264, 10.873, 73156.8473), (17.2953, 41.537, 31718.9271))
    dn = dr / np.sqrt(np.sum(dr * dr, axis=1, keepdims=True))
    wb = np.concatenate([np.concatenate([src["w1"], src["b1"][:, None]], 1),
                         np.concatenate([dn, -np.sum(dn * X[:nr], axis=1, keepdims=True)], 1)])
    af = np.concatenate([np.maximum(X1[:Nf] @ wb.T, 0), np.ones((Nf, 1))], 1)
    gf = af.T @ af
    U_, S_, Vh = np.linalg.svd(gf + c["ridge"] * np.sum(np.diag(gf)) / (H + 1) * np.eye(H + 1))
    so = Vh.T @ ((U_.T @ (af.T @ zt[:Nf])) / S_[:, None])

    def fit(u, z):
        um, zm = u.mean(0), z.mean(0)
        cov = ((u - um) * (z - zm)).mean(0)
        var = np.maximum(((u - um) ** 2).mean(0), 1e-12)
        return cov / var, zm - cov / var * um

    U1, U2 = wb[:, :D].copy(), so[:H].T.copy()
    q1 = X[:Nf] @ tern_threshold(U1, f).T
    a1, c1 = fit(q1, X1[:Nf] @ wb.T)
    a2, c2 = fit(np.maximum(q1 * a1 + c1, 0) @ tern_threshold(U2, f).T, zt[:Nf])
    P = [U1, c1, a1, U2, c2, a2]
    M = [np.zeros_like(p) for p in P]
    V = [np.zeros_like(p) for p in P]
    steps = c["steps"]
    hold = int(c["hold"] * steps)
    for k in range(1, steps + 1):
        s0 = ((k - 1) * B) % N
        xb = X[s0:s0 + B]
        U1, c1, a1, U2, c2, a2 = P
        T1, T2 = tern_threshold(U1, f), tern_threshold(U2, f)
        v1 = xb @ T1.T
        v2 = np.maximum(v1 * a1 + c1, 0) @ T2.T
        z1 = v1 * a1 + c1
        z2 = np.minimum(v2 * a2 + c2 - mt[s0:s0 + B], 60.0)
        dz2 = (np.exp(z2) / np.sum(np.exp(z2), axis=1, keepdims=True) - pt[s0:s0 + B]) * (1.0 / B)
        dz1 = (dz2 @ (T2 * a2[:, None])) * (z1 > 0)
        hq = np.maximum(z1, 0)
        G = [(dz1.T @ xb) * a1[:, None], dz1.sum(0), np.sum(dz1 * v1, 0),
             (dz2.T @ hq) * a2[:, None], dz2.sum(0), np.sum(dz2 * v2, 0)]
        fac = 1.0 if k <= hold else 0.5 * (1 + math.cos(math.pi * (k - hold) / max(steps - hold, 1)))
        if c["warm"] and k <= c["warm"]:
            fac *= k / c["warm"]
        lr_k = c["lr"] * fac
        for i in range(6):
            M[i] = c["b1"] * M[i] + (1 - c["b1"]) * G[i]
            V[i] = c["b2"] * V[i] + (1 - c["b2"]) * G[i] ** 2
            P[i] = P[i] - lr_k / (1 - c["b1"] ** k) * M[i] / (np.sqrt(V[i] * (1.0 / (1 - c["b2"] ** k))) + c["eps"])
    U1, c1, a1, U2, c2, a2 = P
    return assemble([tern_threshold(U1, f), tern_threshold(U2, f)], [a1, a2], [c1, c2])


# ----------------------------------------------------------------------------------------------- short fits (python)
def qat_np(src, init, X, steps, lr, B=None, f=None, hold=0.0, warm=0):
    """STE quantisation-aware KL distillation from an init dict (t/a/b + float latent rows u1/u2), float64 NumPy.
    B=None: full batch on X; constant lr when hold=1."""
    f = REF["f"] if f is None else f
    n = len(X)
    zt = source_logits(src, X)
    mt = zt.max(1, keepdims=True)
    pt = np.exp(zt - mt) / np.sum(np.exp(zt - mt), axis=1, keepdims=True)
    lat = []
    for U, T in ((init["u1"], init["t1"]), (init["u2"], init["t2"])):   # latent rows that reproduce the init pattern
        d = f * np.mean(np.abs(U), axis=1, keepdims=True)
        lat.append(np.where(tern_threshold(U, f) == T, U, T * 1.5 * d))
    P = [lat[0], init["b1"].copy(), init["a1"].copy(), lat[1], init["b2"].copy(), init["a2"].copy()]
    M = [np.zeros_like(p) for p in P]
    V = [np.zeros_like(p) for p in P]
    B = n if B is None else B
    h0 = int(hold * steps)
    for k in range(1, steps + 1):
        s0 = ((k - 1) * B) % n
        xb = X[s0:s0 + B]
        U1, c1, a1, U2, c2, a2 = P
        T1, T2 = tern_threshold(U1, f), tern_threshold(U2, f)
        v1 = xb @ T1.T
        z1 = v1 * a1 + c1
        hq = np.maximum(z1, 0)
        v2 = hq @ T2.T
        z2 = v2 * a2 + c2 - mt[s0:s0 + B]
        p = np.exp(z2) / np.sum(np.exp(z2), axis=1, keepdims=True)
        dz2 = (p - pt[s0:s0 + B]) / len(xb)
        dz1 = (dz2 @ (T2 * a2[:, None])) * (z1 > 0)
        G = [(dz1.T @ xb) * a1[:, None], dz1.sum(0), np.sum(dz1 * v1, 0),
             (dz2.T @ hq) * a2[:, None], dz2.sum(0), np.sum(dz2 * v2, 0)]
        fac = 1.0 if k <= h0 else 0.5 * (1 + math.cos(math.pi * (k - h0) / max(steps - h0, 1)))
        if warm and k <= warm:
            fac *= k / warm
        for i in range(6):
            M[i] = 0.9 * M[i] + 0.1 * G[i]
            V[i] = 0.999 * V[i] + 0.001 * G[i] ** 2
            P[i] = P[i] - lr * fac / (1 - 0.9 ** k) * M[i] / (np.sqrt(V[i] / (1 - 0.999 ** k)) + 1e-8)
    U1, c1, a1, U2, c2, a2 = P
    return assemble([tern_threshold(U1, f), tern_threshold(U2, f)], [a1, a2], [c1, c2])


def gn_scales_biases(src, init, X, steps=20, lam0=1e-2, lam_min=1e-6):
    """Levenberg-Marquardt on all 524 real parameters (a1, b1, a2, b2) with the ternary patterns fixed, minimising the
    squared logit error to the source on X."""
    T1, T2 = np.asarray(init["t1"], np.float64), np.asarray(init["t2"], np.float64)
    Zt = source_logits(src, X)
    n, H, K = len(X), H_TGT, N_CLS
    th = np.concatenate([init["a1"], init["b1"], init["a2"], init["b2"]]).astype(np.float64)
    u1 = X @ T1.T

    def unpack(t):
        return {"t1": T1, "a1": t[:H], "b1": t[H:2 * H], "t2": T2, "a2": t[2 * H:2 * H + K], "b2": t[2 * H + K:]}

    def resid(t):
        return (target_logits(unpack(t), X) - Zt).reshape(-1)

    def jac(t):
        P = unpack(t)
        z1 = u1 * P["a1"] + P["b1"]
        m1 = (z1 > 0).astype(np.float64)
        hq = np.maximum(z1, 0)
        u2 = hq @ T2.T
        W2 = T2 * P["a2"][:, None]                     # (K, H)
        G1 = W2[None, :, :] * m1[:, None, :]          # dz2/dz1: (n, K, H)
        J = np.zeros((n, K, len(t)))
        J[:, :, :H] = G1 * u1[:, None, :]
        J[:, :, H:2 * H] = G1
        for cc in range(K):
            J[:, cc, 2 * H + cc] = u2[:, cc]
            J[:, cc, 2 * H + K + cc] = 1.0
        return J.reshape(n * K, -1)

    lam = lam0
    r = resid(th)
    fv = float(r @ r)
    for _ in range(steps):
        J = jac(th)
        dsc = np.sqrt((J * J).sum(0) + 1e-12)
        Js = J / dsc
        Gm = Js.T @ Js
        g = Js.T @ r
        ok = False
        for _ in range(16):
            d = np.linalg.solve(Gm + lam * np.eye(len(th)), g)
            th2 = th - d / dsc
            r2 = resid(th2)
            f2 = float(r2 @ r2)
            if f2 < fv:
                th, r, fv, ok = th2, r2, f2, True
                lam = max(lam / 3, lam_min)
                break
            lam *= 4
        if not ok:
            break
    return unpack(th)


# ----------------------------------------------------------------------------------------------- baselines
def closed_forms(src, seed):
    rng = np.random.default_rng(C.derive_seed(CELL, "closed-form", seed))
    X = law_sample(rng, 16384)
    W1, b1, W2, b2 = float_shallow(src, X, seed)
    out, latent = {}, {}
    z = {k: np.zeros(s) for k, s in TGT_SHAPES.items()}
    z["b2"] = source_logits(src, X).mean(0)
    out["constant_logits"] = z
    for name, q in (("rtn_rowscale", rtn_rowscale), ("twn", lambda Wm: twn(Wm, REF["f"])), ("l2opt", l2_optimal)):
        (T1, A1), (T2, A2) = q(W1), q(W2)
        out[f"float_surgery_{name}"] = assemble([T1, T2], [A1, A2], [b1, b2])
        As, Bs = ls_calibrate(src, W1, b1, T1, T2, X)
        out[f"float_surgery_{name}_ls"] = assemble([T1, T2], As, Bs)
        latent[f"float_surgery_{name}_ls"] = (W1, W2)
    return out, latent, X


def baselines(inst):
    src, seed = inst.src, inst.meta["seed"]
    cf, latent, Xcf = closed_forms(src, seed)
    out = dict(cf)
    rng = np.random.default_rng(C.derive_seed(CELL, "short-fit", seed))
    Xs = law_sample(rng, SHORT["n"])
    Xv = law_sample(rng, 8192)
    yv = np.argmax(source_logits(src, Xv), 1)
    init_name = max(latent, key=lambda k: agreement(cf[k], Xv, yv))
    P0 = dict(cf[init_name])
    P0["u1"], P0["u2"] = latent[init_name]
    best = None
    for lr in SHORT["qat_lrs"]:
        P = qat_np(src, P0, Xs, SHORT["qat_steps"], lr, hold=1.0)
        a = agreement(P, Xv, yv)
        if best is None or a > best[0]:
            best = (a, P)
    out["short_fit_qat40_fullbatch_2048"] = best[1]
    out["short_fit_gn20_scales_biases_2048"] = gn_scales_biases(src, cf[init_name], Xs, SHORT["gn_steps"])
    return out


MEDIUM = {  # calibration-only witnesses (NOT baselines): the reference algorithm with fewer steps / less data
    "ref_algo_80_steps": dict(steps=80),
    "ref_algo_155_steps_pool4096": dict(N=4096, Nfit=4096),
    "ref_algo_155_steps_lr5e-3_cosine": dict(lr=5e-3, hold=0.0),
}


def medium_fits(inst):
    return {k: reference_np(inst.src, v) for k, v in MEDIUM.items()}


# ----------------------------------------------------------------------------------------------- instance build
def make_instance(iid, seed, workdir, with_reference):
    t = C.Timer()
    rng = np.random.default_rng(C.derive_seed(CELL, "generator", seed))
    lab = make_generator(rng)
    src = train_source(seed, lab)
    files = {"source": C.save_npz(workdir, f"{iid}/source.npz", src)}
    Xc = law_sample(np.random.default_rng(C.derive_seed(CELL, "check", seed)), 8192)
    yc = np.argmax(source_logits(src, Xc), 1)
    meta = {"seed": int(seed), "source_accuracy_vs_rule": float(np.mean(yc == lab(Xc))),
            "class_freq": np.bincount(yc, minlength=N_CLS).astype(float).tolist(), "source_train_cpu_seconds": t.cpu()}
    if with_reference:
        g = np.random.default_rng(C.derive_seed(CELL, "grade", seed))
        Xg = law_sample(g, N_GRADE)
        Zg = source_logits(src, Xg)
        files["grade"] = C.save_npz(workdir, f"{iid}/grade.npz", {"X": Xg, "Z": Zg})
        c0 = t.cpu()
        ref = run_reference(src)
        meta["reference_cpu_seconds"] = round(t.cpu() - c0, 1)
        files["reference"] = C.save_npz(workdir, f"{iid}/reference.npz", ref)
        agr = agreement(ref, Xg, np.argmax(Zg, 1))
        meta["reference_agreement"] = agr
        meta["reference_disagreement"] = 1.0 - agr
        meta["gate_disagreement"] = GATE_FACTOR * (1.0 - agr)
        meta["gate_agreement"] = 1.0 - GATE_FACTOR * (1.0 - agr)
        meta["reference_kl"] = kl_div(target_logits(ref, Xg), Zg)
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
            self._grade = (z["X"].astype(np.float64), z["Z"].astype(np.float64))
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
        if k.startswith("t") and not np.all((a == -1.0) | (a == 0.0) | (a == 1.0)):
            bad = int(np.sum(~((a == -1.0) | (a == 0.0) | (a == 1.0))))
            raise ValueError(f"{k}: {bad} entries are not exactly -1, 0 or +1 (ternary constraint violated)")
        out[k] = a
    return out


def evaluate(inst, params):
    P = check_params(params)
    X, Z = inst.grade
    zq = target_logits(P, X)
    if not np.all(np.isfinite(zq)):
        raise ValueError("candidate produced non-finite logits")
    miss = (np.argmax(zq, 1) != np.argmax(Z, 1)).astype(np.float64)
    dis = float(miss.mean())
    boots = np.concatenate([miss[idx].mean(1) for idx in C.boot_indices(len(X), N_BOOT)])
    ci = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
    dref = float(inst.meta["reference_disagreement"])
    gate = float(inst.meta["gate_disagreement"])
    success = dis <= gate
    borderline = ci[0] <= gate <= ci[1]
    chance = 1.0 - max(inst.meta["class_freq"]) / max(sum(inst.meta["class_freq"]), 1.0)
    score = float(np.clip((chance - dis) / max(chance - dref, 1e-9), 0.0, 1.0))
    return {"valid": True, "success": bool(success), "borderline": bool(borderline), "score": score,
            "agreement": 1.0 - dis, "disagreement": dis, "disagreement_ci95": ci, "gate_disagreement": gate,
            "gate_agreement": 1.0 - gate, "ratio_to_reference": dis / max(dref, 1e-12),
            "reference_agreement": 1.0 - dref, "kl_source_to_target": kl_div(zq, Z), "gate_factor": GATE_FACTOR,
            "n_grade": int(len(X))}


def reference_params(inst):
    return inst.reference()


# ----------------------------------------------------------------------------------------------- public API
def describe(inst):
    m = inst.meta
    ga, ra = m.get("gate_agreement"), m.get("reference_agreement")
    return (
        "TASK (ternary compression of a deep classifier, compress). SOURCE: a trained ReLU MLP classifier with input "
        f"dimension 16, six hidden layers of width 32 and 6 output logits ({N_SRC_PARAMS} parameters): h_0 = x; "
        "h_i = relu(w_i h_{i-1} + b_i) for i=1..6; logits = w7 h_6 + b7; predicted class = argmax(logits). Source arrays: "
        "w1 [32,16], b1 [32], w2..w6 [32,32], b2..b6 [32], w7 [6,32], b7 [6] (PyTorch nn.Linear convention: out = W x + b). "
        "It was trained by cross-entropy on an undisclosed labelling rule; that rule is NOT what you must match. "
        "INPUT LAW (public, the same for every instance): x ~ N(0, I_16), i.e. 16 independent standard normal coordinates. "
        "TARGET: a ONE-hidden-layer ReLU classifier 16 -> 256 -> 6 whose weight matrices are TERNARY with one real scale "
        "per output row: W_l = diag(a_l) T_l with every entry of T_l exactly -1, 0 or +1; the biases b_l are free real "
        "numbers. It computes h = relu((x T1^T) * a1 + b1), logits = (h T2^T) * a2 + b2. Emit exactly: t1 [256,16], "
        f"a1 [256], b1 [256], t2 [6,256], a2 [6], b2 [6] ({N_TGT_TERNARY} ternary entries, {N_TGT_REAL} real numbers). "
        "ENFORCEMENT: the grader rejects the submission as invalid if any entry of t1 or t2 is not exactly -1.0, 0.0 or "
        "+1.0 (no tolerance); a1, a2, b1, b2 may be any finite reals. "
        f"METRIC: top-1 agreement = fraction of {N_GRADE} private draws x from the input law (never served by forward) on "
        "which argmax of the target logits equals argmax of the source logits; disagreement = 1 - agreement. "
        f"GATE: disagreement <= {GATE_FACTOR:.2f} x D_ref, where D_ref is the disagreement reached on the same instance by "
        "the task authors' reusable reference recipe (written in the same recipe language and replayed like yours). "
        + (f"On THIS instance the reference agreement is {ra:.4f}, so you need agreement >= {ga:.4f}. " if ga is not None else "")
        + "On each fresh instance the gate is the same factor times that instance's own D_ref. A sample-bootstrap 95% CI "
        "of the disagreement that straddles the gate is 'borderline' and does not count as a primary pass. "
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (other classifiers of the same architecture "
        "trained the same way on other undisclosed rules; >= 80% of them must pass) and on a wrong-source control "
        "(another instance's source arrays fed to your recipe must NOT pass this instance). The recipe language has no "
        "randomness and no loops: any data and any optimisation must be computed or unrolled inside the recipe from "
        "source[...] and instance-independent constants. Forward outputs (logits) are rounded to 10 significant digits.")


def public(inst):
    m = inst.meta
    return {
        "description": describe(inst),
        "forward_definitions": {
            "source": "16-[32]x6-6 ReLU classifier from the source arrays (equations above), float64 logits",
            "candidate": "ternary 16-256-6 ReLU classifier built from your recipe's t/a/b params, float64 logits",
        },
        "input_protocol": ("forward inputs = list of 1..8 items; ONE item = ONE unit per model. An item is either an "
                           "explicit input: a list of 16 finite numbers with |x_j| <= 1000, or {\"kind\":\"sample\","
                           "\"id\":k} (0<=k<1000000) = public practice draw k from the input law (disjoint from the "
                           "grading draws). Returns, per model, {\"logits\": [[6 numbers] per item], \"argmax\": [class "
                           "per item], \"inputs\": [x per item]}."),
        "models": ["source"],
        "parameter_counts": {"source": N_SRC_PARAMS, "target_ternary_entries": N_TGT_TERNARY,
                             "target_real_scales_and_biases": N_TGT_REAL},
        "input_law": "x ~ N(0, I_16)",
        "success_criteria": {"agreement_min": m.get("gate_agreement"), "disagreement_max": m.get("gate_disagreement"),
                             "gate_factor_times_reference_disagreement": GATE_FACTOR,
                             "reference_agreement_this_instance": m.get("reference_agreement"),
                             "grading_draws": N_GRADE, "ternary_entries_exact": [-1.0, 0.0, 1.0],
                             "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True},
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
        Z = source_logits(inst.src, X)
    elif model == "candidate":
        Z = target_logits(check_params(params), X)
    else:
        raise ValueError(f"unknown model {model}")
    rnd = lambda v: float(f"{v:.10g}") if np.isfinite(v) else None
    return {"logits": [[rnd(v) for v in row] for row in Z], "argmax": [int(i) for i in np.argmax(Z, 1)],
            "inputs": [[rnd(v) for v in row] for row in X]}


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
                            "reference_agreement": [r["meta"].get("reference_agreement") for r in res[:11]],
                            "gate_factor": GATE_FACTOR, "reference_cfg": REF, "teacher_cfg": TEACH, "generator": GEN}}


def calibrate(seeds, workdir):
    from weight_hunt.harbor.common import plain
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    raws = C.run_jobs(_job, [(f"calib{s}", C.derive_seed(CELL, "calib", s), str(workdir), True) for s in seeds])
    insts = [Inst(r, workdir) for r in raws]
    rows = []
    keys = ("success", "borderline", "agreement", "disagreement", "ratio_to_reference", "kl_source_to_target")
    for s, inst in zip(seeds, insts):
        t = C.Timer()
        ref = evaluate(inst, inst.reference())
        bl = {}
        for name, P in baselines(inst).items():
            try:
                r = evaluate(inst, P)
                bl[name] = {k: r[k] for k in keys}
            except ValueError as exc:
                bl[name] = {"success": False, "error": str(exc)}
        med = {}
        for name, P in medium_fits(inst).items():
            r = evaluate(inst, P)
            med[name] = {k: r[k] for k in keys}
        rows.append({"seed": s, "instance_seed": inst.meta["seed"], "meta": inst.meta,
                     "reference": {k: ref[k] for k in keys + ("disagreement_ci95", "gate_agreement")},
                     "baselines": bl, "medium_witnesses": med, "eval_seconds": t.wall()})
        print(json.dumps({"seed": s, "ref_agreement": ref["agreement"], "gate_agreement": ref["gate_agreement"],
                          "baselines": {k: round(v.get("ratio_to_reference", 99), 3) for k, v in bl.items()},
                          "medium": {k: round(v["ratio_to_reference"], 3) for k, v in med.items()}}), flush=True)
    for i, inst in enumerate(insts):
        j = (i + 1) % len(insts)
        rows[i]["other_instance_reference_ratio"] = evaluate(inst, insts[j].reference())["ratio_to_reference"]
    summary = {"cell": CELL, "gate_factor": GATE_FACTOR, "rows": rows,
               "reference_pass": sum(r["reference"]["success"] and not r["reference"]["borderline"] for r in rows),
               "baseline_pass_any": sum(any(v.get("success") for v in r["baselines"].values()) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(plain(summary), indent=1))
    return summary
