"""WEB round 4, CONVERT: sine-activation MLP -> tanh MLP of the same widths (w4_convert_activation).

Source: a trained sine-activation MLP 12-64-64-1 on a public input law (x uniform on the Boolean cube {-1,+1}^12; the hidden
training function differs per instance and is private). Target: a tanh MLP with the SAME widths that must reproduce the
source's outputs on the law. Graded by relative RMSE (RMSE(target - source) / std(source)) on private law draws.

Reference: a reusable recipe that enumerates the cube inside the recipe, evaluates the source there, initialises the
target by a per-unit closed form (grid fit + least-squares refits), runs 24 unrolled damped Gauss-Newton steps and
then 100 unrolled Adam steps on the squared error.
"""
from __future__ import annotations

import itertools
import json
import math
import time
from pathlib import Path

import numpy as np

from . import _w4_convert_common as C

CELL = "w4_convert_activation"
OPERATION = "convert"
DOMAIN = "synthetic"
VARIANT = "nonstandard"
SUMMARY = ("Convert a trained sine-activation MLP 12-64-64-1 (5,057 params) on the public Boolean-cube input law into a "
           "tanh MLP of the same widths that reproduces its outputs (relative-RMSE gate) on fresh law draws.")
AGENT_TIMEOUT_SEC = 3600
VERIFIER_TIMEOUT_SEC = 2400
INTRO = ("You are given the weights of a trained sine-activation MLP (the source) and the public input law it is evaluated on. "
         "Write a reusable recipe that converts it into a tanh MLP with exactly the same layer widths whose outputs match "
         "the source's; it is graded by relative RMSE on private draws from the law, on this instance and 10 freshly "
         "trained sources.")

DIN, H1, H2 = 12, 64, 64
NCUBE = 2 ** DIN
N_GRADE = 8192
N_BOOT = 2000
GATE_FACTOR = 1.3                 # PASS iff relative RMSE <= GATE_FACTOR x (reference recipe's relative RMSE on the instance)
GATE = None                       # (no absolute gate; see GATE_FACTOR)
SHAPES = {"W1": (DIN, H1), "b1": (H1,), "W2": (H1, H2), "b2": (H2,), "W3": (H2, 1), "b3": (1,)}
N_PARAMS = sum(math.prod(s) for s in SHAPES.values())          # 5,057
TEACH = dict(steps=3000, lr=3e-3, bs=256)
POLY = [(1, DIN, 1.0), (2, 24, 0.7), (3, 24, 0.5)]               # (degree, #terms, coefficient scale)
POLY_ENERGY = {1: 10.0, 2: 10.0, 3: 6.0}                          # fixed per-degree energy (sum of squared coefficients)
TORCH_THREADS = 2


def cube():
    """All 4096 points of {-1,+1}^12 in binary-counting order: x[n, j] = 2*bit_j(n) - 1, bit_j(n) = (n >> j) & 1."""
    n = np.arange(NCUBE)[:, None]
    return (2 * ((n >> np.arange(DIN)[None, :]) & 1) - 1).astype(np.float64)


def sample_law(n, rng):
    return rng.choice([-1.0, 1.0], size=(n, DIN))


def hidden_poly(seed):
    """Private per-instance training function: sparse Boolean polynomial of degree <= 3 (12 linear, 24 pairwise, 24 triple
    monomials on random coordinates, Gaussian coefficients), each degree group rescaled to a fixed energy (sum of squared
    coefficients = POLY_ENERGY[degree]) so that every instance has the same spectral profile."""
    rng = np.random.default_rng(seed)
    terms = []
    for deg, cnt, sc in POLY:
        group = [(rng.choice(DIN, deg, replace=False), float(rng.standard_normal())) for _ in range(cnt)]
        norm = math.sqrt(POLY_ENERGY[deg] / sum(c * c for _, c in group))
        terms += [(idx, c * norm) for idx, c in group]
    return terms


def eval_poly(terms, X):
    y = np.zeros(len(X))
    for idx, c in terms:
        y += c * X[:, idx].prod(1)
    return y


ACTS = {"relu": lambda z: np.maximum(z, 0.0), "tanh": np.tanh, "sin": np.sin}
SACT, TACT = "sin", "tanh"


def mlp(P, X, act):
    f = ACTS[act]
    h = f(X @ P["W1"] + P["b1"])
    h = f(h @ P["W2"] + P["b2"])
    return (h @ P["W3"] + P["b3"])[:, 0]


def train_source(seed, log=None):
    import torch
    torch.set_num_threads(TORCH_THREADS)
    cfg = TEACH
    terms = hidden_poly(seed)
    X = cube()
    y = eval_poly(terms, X)
    g = torch.Generator().manual_seed(seed)
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    P = {"W1": torch.randn(DIN, H1, generator=g) * math.sqrt(2 / DIN), "b1": torch.zeros(H1),
         "W2": torch.randn(H1, H2, generator=g) * math.sqrt(2 / H1), "b2": torch.zeros(H2),
         "W3": torch.randn(H2, 1, generator=g) * math.sqrt(1 / H2), "b3": torch.zeros(1)}
    P = {k: v.requires_grad_(True) for k, v in P.items()}
    opt = torch.optim.Adam(P.values(), lr=cfg["lr"])
    steps = cfg["steps"]
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * min(i, steps) / steps)))
    for it in range(steps):
        idx = torch.randint(0, NCUBE, (cfg["bs"],), generator=g)
        sf = torch.relu if SACT == "relu" else torch.sin
        h = sf(Xt[idx] @ P["W1"] + P["b1"])
        h = sf(h @ P["W2"] + P["b2"])
        loss = ((h @ P["W3"] + P["b3"])[:, 0] - yt[idx]).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    src = {k: v.detach().double().numpy().copy() for k, v in P.items()}
    ys = mlp(src, X, SACT)
    return src, {"source_vs_truth_rel_rmse": float(np.sqrt(np.mean((ys - y) ** 2)) / y.std()),
                 "source_std": float(ys.std())}


# ----------------------------------------------------------------------------------------------- reference recipe
# packed parameter block theta (64 x NC): [W1^T (12) | b1 | W2 (64) | b2 | W3 | b3 (row 0)]
C_W1, C_B1, C_W2, C_B2, C_W3, C_B3 = 0, DIN, DIN + 1, DIN + 1 + H2, DIN + 2 + H2, DIN + 3 + H2
NC = C_B3 + 1                                           # 80
REF = dict(K=160, n=1024, lr=0.01, lr_end=0.0, b1=0.9, b2=0.999, perm_seed=20261109, ka=0.6, kb=1.2, kc=1.1,
           mlo=-1.5, mhi=3.0, ridge=1e-6, kappa=1.0)


def ref_perm(cfg=None):
    cfg = dict(REF, **(cfg or {}))
    return np.random.default_rng(cfg["perm_seed"]).permutation(NCUBE)


def lr_schedule(cfg):
    K, lr, lo = cfg["K"], cfg["lr"], cfg["lr_end"]
    return [lo + (lr - lo) * 0.5 * (1 + math.cos(math.pi * (k - 1) / K)) for k in range(1, K + 1)]


def _unit_init_np(Z, cfg):
    """Closed-form per-unit tanh approximation of the source activation on the observed pre-activations Z (n x units):
    returns (scale a, shift s) so that tanh(Z*a + s) ~ (act(Z) - d)/c, plus the per-unit LS coefficients (c, d)."""
    mu, sd = Z.mean(0), Z.std(0) + 1e-6
    if SACT == "relu":
        m = np.clip(mu / sd, cfg["mlo"], cfg["mhi"])
        a = np.exp(-cfg["ka"] * m) / sd
        s = -cfg["kb"] * np.exp(-cfg["kc"] * m) - np.exp(-cfg["ka"] * m) * mu / sd
    else:
        a = cfg["kappa"] / sd
        s = -cfg["kappa"] * mu / sd
    t = np.tanh(Z * a + s)
    r = ACTS[SACT](Z)
    tm, rm = t.mean(0), r.mean(0)
    c = ((t - tm) * (r - rm)).mean(0) / (t.var(0) + 1e-12)
    d = rm - c * tm
    return a, s, c, d


def closed_form_init_np(src, X, cfg=None):
    """NumPy twin of the recipe's closed-form initialisation (per-unit fits + ridge LS refits)."""
    cfg = dict(REF, **(cfg or {}))
    Z1 = X @ src["W1"] + src["b1"]
    a1, s1, _, _ = _unit_init_np(Z1, cfg)
    T1 = np.tanh(Z1 * a1 + s1)
    Z2s = ACTS[SACT](Z1) @ src["W2"] + src["b2"]
    Dm = np.concatenate([T1, np.ones((len(X), 1))], 1)
    G = Dm.T @ Dm
    G += cfg["ridge"] * np.trace(G) / G.shape[0] * np.eye(G.shape[0])
    Wb = np.linalg.solve(G, Dm.T @ Z2s)
    Z2t = Dm @ Wb
    a2, s2, _, _ = _unit_init_np(Z2t, cfg)
    T2 = np.tanh(Z2t * a2 + s2)
    ys = mlp(src, X, SACT)
    D2 = np.concatenate([T2, np.ones((len(X), 1))], 1)
    G2 = D2.T @ D2
    G2 += cfg["ridge"] * np.trace(G2) / G2.shape[0] * np.eye(G2.shape[0])
    w = np.linalg.solve(G2, D2.T @ ys)
    return {"W1": src["W1"] * a1, "b1": src["b1"] * a1 + s1, "W2": Wb[:H1] * a2, "b2": Wb[H1] * a2 + s2,
            "W3": w[:H2, None], "b3": w[H2:]}


GRID_A = [0.1 + 0.2 * i for i in range(13)]            # standardised tanh slopes for the in-recipe per-unit grid fit
GRID_B = [-2.5 + 0.5 * i for i in range(11)]           # standardised tanh shifts
GRID_N, GRID_TAU = 1024, 0.002


def _emit_init(R, cfg):
    """Emit the setup lets shared by the reference recipes: permuted cube X, source outputs Ys, and a closed-form
    tanh initialisation (per-unit fit of the source activation on its observed pre-activations + ridge LS refits).
    Returns the name of the list let [W1, b1(1x64), W2, b2(1x64), W3, b3(1x1)]."""
    R.packed_ints("pm", ref_perm(cfg), 4096, 4)
    pw = ",".join(str(float(2 ** j)) for j in range(DIN))
    R.let("X", f"(np.reshape(pm,(-1,1))//np.reshape(np.array([{pw}]),(1,{DIN}))%2.0)*2.0-1.0")
    R.let("Z1", "X@source['W1']+np.reshape(source['b1'],(1,-1))")
    fa = (lambda e: f"np.maximum({e},0.0)") if SACT == "relu" else (lambda e: f"np.sin({e})")
    R.let("Ys", fa(fa("Z1") + "@source['W2']+np.reshape(source['b2'],(1,-1))") + "@source['W3']+np.reshape(source['b3'],(1,1))")
    G = len(GRID_A) * len(GRID_B)
    ga = [a for a in GRID_A for _ in GRID_B]
    gb = [b for _ in GRID_A for b in GRID_B]
    R.let("gA", "np.array([" + ",".join(repr(float(v)) for v in ga) + "])")
    R.let("gB", "np.array([" + ",".join(repr(float(v)) for v in gb) + "])")

    def unit(Zname, tag):
        R.let(f"mu{tag}", f"np.mean({Zname}[0:{GRID_N}],axis=0,keepdims=True)")
        R.let(f"sd{tag}", f"np.std({Zname}[0:{GRID_N}],axis=0,keepdims=True)+1e-06")
        if cfg.get("init", "grid") == "grid":
            R.let(f"gR{tag}", f"{fa(Zname + f'[0:{GRID_N}]')}-np.mean({fa(Zname + f'[0:{GRID_N}]')},axis=0,keepdims=True)")
            R.let(f"gT{tag}", f"np.tanh(np.reshape(({Zname}[0:{GRID_N}]-mu{tag})/sd{tag},({GRID_N},{H1},1))*np.reshape(gA,(1,1,{G}))"
                              f"+np.reshape(gB,(1,1,{G})))")
            R.let(f"gC{tag}", f"gT{tag}-np.mean(gT{tag},axis=0,keepdims=True)")
            R.let(f"gE{tag}", f"1.0-(np.mean(gC{tag}*np.reshape(gR{tag},({GRID_N},{H1},1)),axis=0)**2/(np.mean(gC{tag}**2,axis=0)+1e-12))"
                              f"/np.reshape(np.mean(gR{tag}**2,axis=0)+1e-12,({H1},1))")
            R.let(f"gW{tag}", f"np.exp(-(gE{tag}-np.min(gE{tag},axis=1,keepdims=True))/{GRID_TAU!r})")
            R.let(f"ga{tag}", f"np.reshape(np.sum(gW{tag}*np.reshape(gA,(1,{G})),axis=1)/np.sum(gW{tag},axis=1),(1,{H1}))")
            R.let(f"gb{tag}", f"np.reshape(np.sum(gW{tag}*np.reshape(gB,(1,{G})),axis=1)/np.sum(gW{tag},axis=1),(1,{H1}))")
            R.let(f"a{tag}", f"ga{tag}/sd{tag}")
            R.let(f"s{tag}", f"gb{tag}-ga{tag}*mu{tag}/sd{tag}")
        elif SACT == "relu":
            R.let(f"mm{tag}", f"np.clip(mu{tag}/sd{tag},{cfg['mlo']!r},{cfg['mhi']!r})")
            R.let(f"a{tag}", f"np.exp(-{cfg['ka']!r}*mm{tag})/sd{tag}")
            R.let(f"s{tag}", f"-{cfg['kb']!r}*np.exp(-{cfg['kc']!r}*mm{tag})-np.exp(-{cfg['ka']!r}*mm{tag})*mu{tag}/sd{tag}")
        else:
            R.let(f"a{tag}", f"{cfg['kappa']!r}/sd{tag}")
            R.let(f"s{tag}", f"-{cfg['kappa']!r}*mu{tag}/sd{tag}")

    def ridge_solve(Dname, Yname, out):
        R.let(f"G{out}", f"np.transpose({Dname})@{Dname}")
        R.let(f"E{out}", f"np.linalg.svd(G{out}+{cfg['ridge']!r}*np.sum(np.diag(G{out}))/{H1 + 1}.0*np.eye({H1 + 1}))")
        R.let(out, f"np.transpose(E{out}[2])@((np.transpose(E{out}[0])@(np.transpose({Dname})@{Yname}))/np.reshape(E{out}[1],(-1,1)))")

    if cfg.get("init", "grid") == "copyls":     # copy W1,b1,W2,b2 (tanh in place of the source activation) + LS readout
        R.let("T2", f"np.concatenate([np.tanh(np.tanh(Z1)@source['W2']+np.reshape(source['b2'],(1,-1))),np.ones(({NCUBE},1))],axis=1)")
        ridge_solve("T2", "Ys", "wo")
        R.let("t0", f"[source['W1'],np.reshape(source['b1'],(1,-1)),source['W2'],np.reshape(source['b2'],(1,-1)),"
                    f"wo[0:{H2}],wo[{H2}:{H2 + 1}]]")
        return "t0"
    unit("Z1", "u1")
    R.let("T1", f"np.concatenate([np.tanh(Z1*au1+su1),np.ones(({NCUBE},1))],axis=1)")
    ridge_solve("T1", f"({fa('Z1')}@source['W2']+np.reshape(source['b2'],(1,-1)))", "Wb")
    R.let("Z2", "T1@Wb")
    unit("Z2", "u2")
    R.let("T2", f"np.concatenate([np.tanh(Z2*au2+su2),np.ones(({NCUBE},1))],axis=1)")
    ridge_solve("T2", "Ys", "wo")
    R.let("t0", f"[source['W1']*au1,np.reshape(source['b1'],(1,-1))*au1+su1,Wb[0:{H1}]*au2,Wb[{H1}:{H1 + 1}]*au2+su2,"
                f"wo[0:{H2}],wo[{H2}:{H2 + 1}]]")
    return "t0"


def build_reference_recipe(cfg=None):
    cfg = dict(REF, **(cfg or {}))
    K, n = cfg["K"], cfg["n"]
    nb = NCUBE // n
    R = C.RecipeBuilder()
    R.packed_ints("pm", ref_perm(cfg), 4096, 4)
    pw = ",".join(str(float(2 ** j)) for j in range(DIN))
    R.let("X", f"(np.reshape(pm,(-1,1))//np.reshape(np.array([{pw}]),(1,{DIN}))%2.0)*2.0-1.0")
    R.let("Z1", "X@source['W1']+np.reshape(source['b1'],(1,-1))")
    fa = (lambda e: f"np.maximum({e},0.0)") if SACT == "relu" else (lambda e: f"np.sin({e})")
    R.let("Ys", f"{fa(fa('Z1') + '@source[' + chr(39) + 'W2' + chr(39) + ']+np.reshape(source[' + chr(39) + 'b2' + chr(39) + '],(1,-1))')}@source['W3']+np.reshape(source['b3'],(1,1))")

    def unit(Zname, tag):
        R.let(f"mu{tag}", f"np.mean({Zname},axis=0,keepdims=True)")
        R.let(f"sd{tag}", f"np.std({Zname},axis=0,keepdims=True)+1e-06")
        if SACT == "relu":
            R.let(f"mm{tag}", f"np.clip(mu{tag}/sd{tag},{cfg['mlo']!r},{cfg['mhi']!r})")
            R.let(f"a{tag}", f"np.exp(-{cfg['ka']!r}*mm{tag})/sd{tag}")
            R.let(f"s{tag}", f"-{cfg['kb']!r}*np.exp(-{cfg['kc']!r}*mm{tag})-np.exp(-{cfg['ka']!r}*mm{tag})*mu{tag}/sd{tag}")
        else:
            R.let(f"a{tag}", f"{cfg['kappa']!r}/sd{tag}")
            R.let(f"s{tag}", f"-{cfg['kappa']!r}*mu{tag}/sd{tag}")

    def ridge_solve(Dname, Yname, out):
        R.let(f"G{out}", f"np.transpose({Dname})@{Dname}")
        R.let(f"E{out}", f"np.linalg.svd(G{out}+{cfg['ridge']!r}*np.sum(np.diag(G{out}))/{H1 + 1}.0*np.eye({H1 + 1}))")
        R.let(out, f"np.transpose(E{out}[2])@((np.transpose(E{out}[0])@(np.transpose({Dname})@{Yname}))/np.reshape(E{out}[1],(-1,1)))")

    unit("Z1", "u1")
    R.let("T1", f"np.concatenate([np.tanh(Z1*au1+su1),np.ones(({NCUBE},1))],axis=1)")
    ridge_solve("T1", f"({fa('Z1')}@source['W2']+np.reshape(source['b2'],(1,-1)))", "Wb")
    R.let("Z2", "T1@Wb")
    unit("Z2", "u2")
    R.let("T2", f"np.concatenate([np.tanh(Z2*au2+su2),np.ones(({NCUBE},1))],axis=1)")
    ridge_solve("T2", "Ys", "wo")
    theta0 = (f"np.concatenate([np.transpose(source['W1']*au1),np.transpose(np.reshape(source['b1'],(1,-1))*au1+su1),"
              f"Wb[0:{H1}]*au2,np.transpose(Wb[{H1}:{H1 + 1}]*au2+su2),wo[0:{H2}],"
              f"np.concatenate([wo[{H2}:{H2 + 1}],np.zeros(({H2 - 1},1))],axis=0)],axis=1)")
    R.let("s0", f"np.concatenate([{theta0},np.zeros(({H1},{2 * NC}))],axis=1)")
    lrs = lr_schedule(cfg)
    b1, b2 = cfg["b1"], cfg["b2"]
    R.let("z63", f"np.zeros(({H2 - 1},1))")
    for k in range(1, K + 1):
        p = f"s{k - 1}"
        bi = (k - 1) % nb
        Xb, Yb = f"X[{bi * n}:{(bi + 1) * n}]", f"Ys[{bi * n}:{(bi + 1) * n}]"
        W1 = f"np.transpose({p}[:,{C_W1}:{C_B1}])"
        B1 = f"np.transpose({p}[:,{C_B1}:{C_W2}])"
        W2, B2 = f"{p}[:,{C_W2}:{C_B2}]", f"np.transpose({p}[:,{C_B2}:{C_W3}])"
        W3, B3 = f"{p}[:,{C_W3}:{C_B3}]", f"{p}[0:1,{C_B3}:{NC}]"
        A1 = f"np.tanh({Xb}@{W1}+{B1})"
        A2 = f"np.tanh({A1}@{W2}+{B2})"
        dO = f"(({A2}@{W3}+{B3}-{Yb})*{2.0 / n!r})"
        dZ2 = f"(({dO}@np.transpose({W3}))*(1.0-{A2}**2))"
        dZ1 = f"(({dZ2}@np.transpose({W2}))*(1.0-{A1}**2))"
        R.let(f"f{k}", f"[{A1},{A2},{dO},{dZ2},{dZ1}]")
        a1_, a2_, do_, dz2_, dz1_ = (f"f{k}[{i}]" for i in range(5))
        R.let(f"g{k}", f"np.concatenate([np.transpose({dz1_})@{Xb},np.transpose(np.sum({dz1_},axis=0,keepdims=True)),"
                       f"np.transpose({a1_})@{dz2_},np.transpose(np.sum({dz2_},axis=0,keepdims=True)),np.transpose({a2_})@{do_},"
                       f"np.concatenate([np.sum({do_},axis=0,keepdims=True),z63],axis=0)],axis=1)")
        grad = f"g{k}"
        m = f"({b1!r}*{p}[:,{NC}:{2 * NC}]+{1 - b1!r}*{grad})"
        v = f"({b2!r}*{p}[:,{2 * NC}:{3 * NC}]+{1 - b2!r}*{grad}**2)"
        c1, c2 = 1 - b1 ** k, 1 - b2 ** k
        newp = f"({p}[:,0:{NC}]-{lrs[k - 1]!r}*({m}/{c1!r})/(np.sqrt({v}/{c2!r})+1e-08))"
        R.let(f"s{k}", f"np.concatenate([{newp},{m},{v}],axis=1)")
    th = f"s{K}"
    params = {"W1": f"np.transpose({th}[:,{C_W1}:{C_B1}])", "b1": f"{th}[:,{C_B1}]", "W2": f"{th}[:,{C_W2}:{C_B2}]",
              "b2": f"{th}[:,{C_B2}]", "W3": f"{th}[:,{C_W3}:{C_B3}]", "b3": f"{th}[0:1,{C_B3}]"}
    return R.recipe(params), R.stats()


def distill_torch(src, cfg=None, eval_fn=None, every=0, init=None):
    """Float64 torch twin of the reference recipe (same init, batches, Adam, schedule)."""
    import torch
    torch.set_num_threads(TORCH_THREADS)
    cfg = dict(REF, **(cfg or {}))
    X = cube()[ref_perm(cfg)]
    ys = mlp(src, X, SACT)
    P0 = init if init is not None else closed_form_init_np(src, X, cfg)
    P = {k: torch.tensor(np.asarray(v, np.float64), requires_grad=True) for k, v in P0.items()}
    Xt, yt = torch.tensor(X), torch.tensor(ys)
    opt = torch.optim.Adam(P.values(), lr=cfg["lr"], betas=(cfg["b1"], cfg["b2"]), eps=1e-8)
    lrs = lr_schedule(cfg)
    n = cfg["n"]
    nb = NCUBE // n
    curve = {}
    for k in range(1, cfg["K"] + 1):
        for gr in opt.param_groups:
            gr["lr"] = lrs[k - 1]
        bi = (k - 1) % nb
        xb, yb = Xt[bi * n:(bi + 1) * n], yt[bi * n:(bi + 1) * n]
        h = torch.tanh(xb @ P["W1"] + P["b1"])
        h = torch.tanh(h @ P["W2"] + P["b2"])
        loss = ((h @ P["W3"] + P["b3"])[:, 0] - yb).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if every and eval_fn and (k % every == 0 or k == cfg["K"]):
            curve[k] = eval_fn({kk: vv.detach().numpy().copy() for kk, vv in P.items()})
    return {k: v.detach().numpy().copy() for k, v in P.items()}, curve


# ----------------------------------------------------------------------------------------------- instances / grading
class Inst:
    def __init__(self, raw, workdir):
        self.raw = raw
        self.id = raw["id"]
        self.meta = raw["meta"]
        self.d = Path(workdir)
        z = np.load(self.d / raw["files"]["source"])
        self.src = {k: z[k].astype(np.float64) for k in SHAPES}
        self._grade = None

    @property
    def grade_x(self):
        if self._grade is None:
            self._grade = np.load(self.d / self.raw["files"]["grade"])["x"].astype(np.float64)
        return self._grade

    def reference(self):
        z = np.load(self.d / self.raw["files"]["reference"])
        return {k: z[k].astype(np.float64) for k in SHAPES}


def check_params(params):
    if not isinstance(params, dict) or set(params) != set(SHAPES):
        raise ValueError(f"params must have exactly the keys {sorted(SHAPES)}")
    out = {}
    for k, shp in SHAPES.items():
        a = np.asarray(params[k], dtype=np.float64)
        if a.shape != tuple(shp):
            raise ValueError(f"{k}: shape {a.shape} != {shp}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{k}: non-finite values")
        out[k] = a
    return out


def rel_rmse(P, src, X):
    ys = mlp(src, X, SACT)
    yt = mlp(P, X, "tanh")
    return float(np.sqrt(np.mean((yt - ys) ** 2)) / ys.std())


def evaluate(inst, params):
    p = check_params(params)
    X = inst.grade_x
    ys = mlp(inst.src, X, SACT)
    with np.errstate(over="ignore", invalid="ignore"):
        yt = mlp(p, X, "tanh")
    if not np.all(np.isfinite(yt)):
        raise ValueError("candidate produced non-finite outputs")
    e2 = (yt - ys) ** 2
    dev2 = (ys - ys.mean()) ** 2
    rel = float(np.sqrt(e2.mean() / dev2.mean()))
    ci = C.boot_ratio_ci(e2, dev2, N_BOOT, sqrt=True)
    ref = inst.meta["reference_rel_rmse"]
    gate = GATE_FACTOR * ref                      # instance gate = GATE_FACTOR x the reference recipe's relative RMSE
    score = float(np.clip(math.log(max(rel, 1e-12)) / math.log(max(ref, 1e-12)), 0.0, 1.0)) if rel < 1 else 0.0
    return {"valid": True, "success": bool(rel <= gate), "borderline": bool(ci[0] <= gate <= ci[1]), "score": score,
            "rel_rmse": rel, "rel_rmse_ci95": ci, "gate": gate, "gate_factor": GATE_FACTOR, "reference_rel_rmse": ref,
            "max_abs_error_over_std": float(np.sqrt(e2.max() / dev2.mean())), "n_inputs": int(len(X))}


# ----------------------------------------------------------------------------------------------- public / forward
def parse_inputs(inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 input vectors")
    rows = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"kind", "id"} or it["kind"] != "sample" or type(it["id"]) is not int or not 0 <= it["id"] < 100000:
                raise ValueError('a practice input must be {"kind":"sample","id":k} with integer 0<=k<100000')
            rows.append(sample_law(1, np.random.default_rng(C.derive_seed(CELL, "practice", it["id"])))[0])
        elif isinstance(it, list):
            if len(it) != DIN or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > 10
                                     for v in it):
                raise ValueError("an input must be a list of 12 finite numbers with |x|<=10")
            rows.append(np.array(it, np.float64))
        else:
            raise ValueError("each input must be a list of 12 numbers or a practice descriptor")
    return np.stack(rows)


def run_model(inst, model, inputs, params=None):
    X = parse_inputs(inst, inputs)
    if model == "source":
        y = mlp(inst.src, X, SACT)
    elif model == "candidate":
        y = mlp(check_params(params), X, "tanh")
    else:
        raise ValueError(f"unknown model {model}")
    return {"outputs": [float(round(v, 10)) if np.isfinite(v) else None for v in y], "inputs": X.tolist()}


def describe(inst):
    sname = {"relu": "relu(z) = max(z, 0)", "sin": "sin(z) (sine activation, as in periodic-activation / SIREN-style networks)"}[SACT]
    sf = {"relu": "relu", "sin": "sin"}[SACT]
    return (
        f"TASK (convert a {sf}-activation network into a tanh network of the same widths). The SOURCE is a trained "
        f"multilayer perceptron with input x in R^12 ({N_PARAMS} parameters): h1 = {sf}(x W1 + b1) (W1: [12,64], b1: [64]), "
        f"h2 = {sf}(h1 W2 + b2) (W2: [64,64], b2: [64]), y = h2 W3 + b3 (W3: [64,1], b3: [1]); x is a row vector and the "
        f"activation is {sname}, applied elementwise. The TARGET has exactly the same tensors and shapes (W1, b1, W2, b2, "
        f"W3, b3; {N_PARAMS} parameters) and the same equations with tanh in place of {sf}: h1 = tanh(x W1 + b1), "
        "h2 = tanh(h1 W2 + b2), y = h2 W3 + b3. The two activation functions differ in shape, so no exact unit-by-unit "
        "conversion exists. "
        "INPUT LAW (public, identical for every instance): x is uniform on the Boolean cube {-1,+1}^12, i.e. the 12 "
        "coordinates are independent and each is -1 or +1 with probability 1/2 (4,096 equally likely points). "
        "The source was trained by gradient descent (init W1 ~ N(0, 2/12), W2 ~ N(0, 2/64), W3 ~ N(0, 1/64), biases 0; Adam "
        "lr 3e-3 with cosine decay, batch 256, 3,000 steps, float32, inputs drawn from the law) to regress an UNDISCLOSED "
        "instance-specific target: a sparse random polynomial in x of degree <= 3 (12 linear, 24 pairwise and 24 triple "
        "monomials on random coordinates with Gaussian coefficients, each degree group rescaled to a fixed sum of squared "
        "coefficients 10, 10 and 6); it differs between instances and the source does not reproduce it exactly. GOAL: the "
        "target must reproduce the SOURCE's outputs "
        "(not the hidden function) on inputs from the law. GRADING: 8,192 private draws from the law (private seed; never "
        "served by forward); metric = relative RMSE = sqrt(mean((y_target - y_source)^2)) / std(y_source) over these "
        f"draws. PASS requires relative RMSE <= {GATE_FACTOR} x R_ref, where R_ref is the relative RMSE that the task's "
        "reference recipe (a reusable recipe in the same language and limits, built around a long unrolled optimisation) "
        "achieves on the same instance and draws; on calibration instances R_ref was 0.027-0.040, i.e. the gate is about "
        "0.035-0.051 depending on the instance. An input-level bootstrap 95% CI that straddles the gate is 'borderline' "
        "and does not count as a primary pass. For scale: copying the source weights gives ~0.37-0.47, the best unit-by-unit "
        "closed forms with least-squares refits ~0.18-0.24, 20 Gauss-Newton steps on 2,048 law samples ~0.05-0.08. "
        "REPLAY: the SAME recipe is re-run unchanged on 10 fresh "
        "instances (sources trained the same way on other hidden functions and seeds; >=80% of the reference-feasible "
        "ones must pass) and on a wrong-source control (another instance's source arrays fed to your recipe must NOT pass "
        "this instance). Constants valid for every instance may be embedded; numbers fitted to this instance will not "
        "transfer.")


def public(inst):
    return {
        "description": describe(inst),
        "forward_definitions": {"source": f"{SACT} MLP 12-64-64-1 above, float64, returns y",
                                "candidate": "tanh MLP 12-64-64-1 built from your recipe's tensors, float64, returns y"},
        "input_protocol": (
            "forward inputs = list of 1..8 inputs; ONE input = ONE unit per model. An input is either a list of 12 finite "
            "numbers with |x_j|<=10 (any real vector, not only cube points) or {\"kind\":\"sample\",\"id\":k} "
            "(0<=k<100000) = public practice draw k from the input law (disjoint seed stream from grading). Returns, per "
            "model, {\"outputs\": [y per input], \"inputs\": [the 12-vectors]}."),
        "models": ["source"],
        "parameter_counts": {"source": N_PARAMS, "target": N_PARAMS},
        "input_dimension": DIN,
        "success_criteria": {"relative_rmse_max": f"{GATE_FACTOR} x R_ref (instance reference recipe; R_ref 0.027-0.040 in calibration)",
                             "grading_inputs": N_GRADE, "fresh_replay_pass_rate_min": 0.8,
                             "wrong_source_must_fail": True},
    }


def source_arrays(inst):
    return {k: v.copy() for k, v in inst.src.items()}


def solution_shapes(inst):
    return dict(SHAPES)


def count_inputs(inst, inputs):
    return len(parse_inputs(inst, inputs))


def forward(inst, model, inputs, params=None):
    return run_model(inst, model, inputs, params)


# ----------------------------------------------------------------------------------------------- baselines
def _unit_grid_fit(Z, tact="tanh"):
    """Best per-unit c*act(a*z+b)+d approximation of relu(z) by grid search over (a,b) on standardised z (closed form)."""
    f = ACTS[tact]
    mu, sd = Z.mean(0), Z.std(0) + 1e-9
    U = (Z - mu) / sd
    R = ACTS[SACT](Z)
    A = np.linspace(0.05, 3.0, 30)
    Bv = np.linspace(-4, 4, 33)
    best = np.full(Z.shape[1], np.inf)
    out = np.zeros((4, Z.shape[1]))
    rm = R.mean(0)
    for a in A:
        for b in Bv:
            t = f(a * U + b)
            tm = t.mean(0)
            cov = ((t - tm) * (R - rm)).mean(0)
            var = t.var(0) + 1e-12
            err = R.var(0) - cov ** 2 / var
            upd = err < best
            best = np.where(upd, err, best)
            c = cov / var
            out[:, upd] = np.stack([np.full(Z.shape[1], a), np.full(Z.shape[1], b), c, rm - c * tm])[:, upd]
    a, b, c, d = out
    return a / sd, b - a * mu / sd, c, d


def per_unit_ls(src, X, tact="tanh", refit=True):
    """Strongest closed form tried: per-unit grid fit at each layer + least-squares refit of the next layer."""
    f = ACTS[tact]
    Z1 = X @ src["W1"] + src["b1"]
    a1, s1, c1, d1 = _unit_grid_fit(Z1, tact)
    W1, b1 = src["W1"] * a1, src["b1"] * a1 + s1
    T1 = f(X @ W1 + b1)
    Z2s = ACTS[SACT](Z1) @ src["W2"] + src["b2"]
    if refit:
        Dm = np.concatenate([T1, np.ones((len(X), 1))], 1)
        Wb = np.linalg.lstsq(Dm, Z2s, rcond=None)[0]
        W2, b2 = Wb[:H1], Wb[H1]
    else:
        W2, b2 = c1[:, None] * src["W2"], src["b2"] + d1 @ src["W2"]
    Z2 = T1 @ W2 + b2
    a2, s2, c2, d2 = _unit_grid_fit(Z2, tact)
    W2, b2 = W2 * a2, b2 * a2 + s2
    T2 = f(T1 @ W2 + b2)
    ys = mlp(src, X, SACT)
    if refit:
        Dm = np.concatenate([T2, np.ones((len(X), 1))], 1)
        w = np.linalg.lstsq(Dm, ys, rcond=None)[0]
        W3, b3 = w[:H2, None], w[H2:]
    else:
        W3, b3 = c2[:, None] * src["W3"], src["b3"] + d2 @ src["W3"]
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "W3": W3, "b3": b3}


def _adam_full_batch(P0, X, y, steps, lr, cos, tact="tanh"):
    import torch
    torch.set_num_threads(TORCH_THREADS)
    f = torch.tanh if tact == "tanh" else torch.sin
    P = {k: torch.tensor(np.asarray(v, np.float64), requires_grad=True) for k, v in P0.items()}
    opt = torch.optim.Adam(P.values(), lr=lr)
    Xt, yt = torch.tensor(X), torch.tensor(y)
    for it in range(steps):
        if cos:
            for gr in opt.param_groups:
                gr["lr"] = lr * 0.5 * (1 + math.cos(math.pi * it / steps))
        h = f(f(Xt @ P["W1"] + P["b1"]) @ P["W2"] + P["b2"])
        loss = ((h @ P["W3"] + P["b3"])[:, 0] - yt).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {k: v.detach().numpy().copy() for k, v in P.items()}


def _lm(P0, X, y, iters=20, lam0=1e-2, tact="tanh"):
    """Levenberg-Marquardt on all 5,057 parameters (exact Gauss-Newton in dual/NTK form, adaptive damping)."""
    assert tact == "tanh"
    P = {k: np.asarray(v, np.float64).copy() for k, v in P0.items()}
    P["b1"], P["b2"], P["b3"] = P["b1"].reshape(1, -1), P["b2"].reshape(1, -1), P["b3"].reshape(1, 1)
    y = np.asarray(y, np.float64).reshape(-1, 1)

    def fwd(Q):
        A1 = np.tanh(X @ Q["W1"] + Q["b1"])
        A2 = np.tanh(A1 @ Q["W2"] + Q["b2"])
        return A1, A2, A2 @ Q["W3"] + Q["b3"] - y

    lam = lam0
    A1, A2, r = fwd(P)
    cost = float((r ** 2).sum())
    for _ in range(iters):
        d2 = P["W3"].reshape(1, -1) * (1 - A2 ** 2)
        d1 = (d2 @ P["W2"].T) * (1 - A1 ** 2)
        K = A2 @ A2.T + 1 + (A1 @ A1.T + 1) * (d2 @ d2.T) + (X @ X.T + 1) * (d1 @ d1.T)
        sc = float(np.mean(np.diag(K)))
        while True:
            al = np.linalg.solve(K + lam * sc * np.eye(len(K)), r)
            Q = {"W1": P["W1"] - X.T @ (al * d1), "b1": P["b1"] - (al * d1).sum(0, keepdims=True),
                 "W2": P["W2"] - A1.T @ (al * d2), "b2": P["b2"] - (al * d2).sum(0, keepdims=True),
                 "W3": P["W3"] - A2.T @ al, "b3": P["b3"] - al.sum(0, keepdims=True)}
            B1, B2, r2 = fwd(Q)
            c2 = float((r2 ** 2).sum())
            if c2 < cost:
                P, A1, A2, r, cost = Q, B1, B2, r2, c2
                lam = max(lam / 3, 1e-9)
                break
            lam *= 4
            if lam > 1e6:
                break
    return {"W1": P["W1"], "b1": P["b1"].reshape(-1), "W2": P["W2"], "b2": P["b2"].reshape(-1), "W3": P["W3"],
            "b3": P["b3"].reshape(-1)}


SHORT = dict(n=2048, steps=40, lrs=(1e-3, 3e-3, 1e-2), data_seed=4711, lm_iters=20)


def short_fit_candidates(src, cfg=None, include_lm=True, include_full_cube=True):
    cfg = dict(SHORT, **(cfg or {}))
    X = sample_law(cfg["n"], np.random.default_rng(cfg["data_seed"]))
    y = mlp(src, X, SACT)
    init = per_unit_ls(src, X, TACT)
    out = {}
    for lr in cfg["lrs"]:
        for cos in (False, True):
            out[f"short_fit_adam40_2048_lr{lr}_{'cos' if cos else 'const'}"] = _adam_full_batch(init, X, y, cfg["steps"], lr, cos, TACT)
    if include_full_cube:
        Xc = cube()
        yc = mlp(src, Xc, SACT)
        initc = per_unit_ls(src, Xc, TACT)
        for lr in cfg["lrs"]:
            out[f"beyond_brief_adam40_fullcube_lr{lr}"] = _adam_full_batch(initc, Xc, yc, cfg["steps"], lr, False, TACT)
    if include_lm:
        out["short_fit_lm20_2048"] = _lm(init, X, y, cfg["lm_iters"], tact=TACT)
    return out


def beyond_brief_candidates(src):
    """Stronger-than-brief fits used to place the gate: the reference recipe truncated to 20 Gauss-Newton steps, and
    160 unrolled Adam steps (constant lr, 1024-point minibatches) from the best closed form on the full cube."""
    out = {"beyond_brief_sgn20_recipe": C.run_recipe(build_reference_recipe_sgn(sgn=dict(iters=20))[0], src, SHAPES)}
    init = per_unit_ls(src, cube(), TACT)
    for lr in (0.003, 0.01):
        out[f"beyond_brief_adam160_lr{lr}"] = distill_torch(src, dict(K=160, n=1024, lr=lr, lr_end=lr), init=init)[0]
    return out


def closed_form_baselines(src, cheap=False):
    Xc = cube()
    ys = mlp(src, Xc, SACT)
    out = {"zeros_constant_mean": {"W1": np.zeros((DIN, H1)), "b1": np.zeros(H1), "W2": np.zeros((H1, H2)),
                                   "b2": np.zeros(H2), "W3": np.zeros((H2, 1)), "b3": np.array([ys.mean()])},
           "naive_copy": {k: v.copy() for k, v in src.items()}}
    for a in (0.1, 0.3, 1.0):          # tanh(a z)/a ~ z: near-linear copy + least-squares readout
        P = {"W1": src["W1"] * a, "b1": src["b1"] * a, "W2": src["W2"] * a, "b2": src["b2"] * a}
        T2 = ACTS[TACT](ACTS[TACT](Xc @ P["W1"] + P["b1"]) @ P["W2"] + P["b2"])
        w = np.linalg.lstsq(np.concatenate([T2, np.ones((NCUBE, 1))], 1), ys, rcond=None)[0]
        P["W3"], P["b3"] = w[:H2, None], w[H2:]
        out[f"scaled_copy_a{a}_ls_readout"] = P
    if not cheap:
        out["per_unit_rescale_no_refit"] = per_unit_ls(src, Xc, TACT, refit=False)
        out["per_unit_rescale_ls_refit"] = per_unit_ls(src, Xc, TACT, refit=True)
    out["recipe_closed_form_init"] = C.run_recipe(build_reference_recipe_sgn(sgn=dict(iters=0))[0], src, SHAPES)
    return out


# ----------------------------------------------------------------------------------------------- bank / calibration
WORKERS = 2


def reference_recipe(inst=None):
    """The reusable reference recipe (identical for every instance; reads only source[...]): closed-form per-unit
    grid init + least-squares refits, 24 damped Gauss-Newton steps (NTK dual form, 512-point subsets), then 100
    unrolled Adam steps (2,048-point minibatches)."""
    return build_reference_recipe_hybrid()[0]


def make_instance(iid, seed, workdir, with_reference=True, extra=False):
    t0, c0 = time.time(), time.process_time()
    workdir = Path(workdir)
    src, st = train_source(seed)
    files = {"source": C.save_npz(workdir, f"{iid}/source.npz", src)}
    meta = {"seed": seed, "teacher": st, "source_train_seconds": round(time.time() - t0, 1)}
    if with_reference:
        X = sample_law(N_GRADE, np.random.default_rng(C.derive_seed(CELL, "grade", seed)))
        files["grade"] = C.save_npz(workdir, f"{iid}/grade.npz", {"x": X.astype(np.int8)})
        t1 = time.time()
        ref = C.run_recipe(reference_recipe(), src, SHAPES)
        meta["reference_recipe_seconds"] = round(time.time() - t1, 1)
        files["reference"] = C.save_npz(workdir, f"{iid}/reference.npz", ref)
        ys = mlp(src, X, SACT)
        e2 = (mlp(ref, X, TACT) - ys) ** 2
        dev2 = (ys - ys.mean()) ** 2
        meta["reference_rel_rmse"] = float(np.sqrt(e2.mean() / dev2.mean()))
        meta["reference_rel_rmse_ci95"] = C.boot_ratio_ci(e2, dev2, N_BOOT, sqrt=True)
        if extra:   # primary only: reduced short_fit grid (the full grid is run in calibrate)
            Xg = X
            cands = short_fit_candidates(src, dict(lrs=(0.003, 0.01)), include_lm=True, include_full_cube=False)
            scores = {k: rel_rmse(v, src, Xg) for k, v in cands.items() if k.startswith("short_fit")}
            best = min(scores, key=scores.get)
            files["short_fit"] = C.save_npz(workdir, f"{iid}/short_fit.npz", cands[best])
            meta["short_fit_best_config"] = best
            meta["short_fit_scores"] = scores
            files["per_unit_ls"] = C.save_npz(workdir, f"{iid}/per_unit_ls.npz", per_unit_ls(src, cube(), TACT))
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    return {"id": iid, "files": files, "meta": meta}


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
        return [f.result() for f in futs]


def build_bank(seed, workdir):
    workdir = Path(workdir)
    t0 = time.time()
    jobs = [("primary", C.derive_seed(CELL, "bank", seed, "primary"), str(workdir), True, True)]
    jobs += [(f"fresh{i}", C.derive_seed(CELL, "bank", seed, "fresh", i), str(workdir), True, False) for i in range(10)]
    jobs += [("wrong", C.derive_seed(CELL, "bank", seed, "wrong"), str(workdir), False, False)]
    res = _run_jobs(jobs)
    seeds = [r["meta"]["seed"] for r in res]
    assert len(set(seeds)) == len(seeds)
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_seconds": round(time.time() - t0, 1),
                            "instance_cpu_seconds": [r["meta"]["build_cpu_seconds"] for r in res],
                            "reference_rel_rmse": [r["meta"].get("reference_rel_rmse") for r in res[:11]], "gate_factor": GATE_FACTOR,
                            "reference_cfg": {"recipe": "build_reference_recipe_hybrid", "init_and_data": REF, "hybrid": HYB},
                            "teacher_cfg": TEACH}}


def load_instance(raw, workdir):
    return Inst(raw, workdir)


def reference_params(inst):
    return inst.reference()


def baselines(inst):
    """Cheap closed forms for every instance + the expensive ones precomputed at build time (primary)."""
    out = dict(closed_form_baselines(inst.src, cheap=True))
    for key in ("short_fit", "per_unit_ls"):
        if key in inst.raw["files"]:
            z = np.load(inst.d / inst.raw["files"][key])
            out[f"{key}_precomputed"] = {k: z[k].astype(np.float64) for k in SHAPES}
    return out


def calibrate(seeds, workdir, log=print):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    raws = _run_jobs([(f"calib{sd}", C.derive_seed(CELL, "calib", sd), str(workdir), True, False) for sd in seeds])
    rows, insts = [], []
    for sd, raw in zip(seeds, raws):
        inst = Inst(raw, workdir)
        ref = evaluate(inst, inst.reference())
        cands = dict(closed_form_baselines(inst.src))
        cands.update(short_fit_candidates(inst.src))
        cands.update(beyond_brief_candidates(inst.src))
        bl = {}
        for name, P in cands.items():
            try:
                r = evaluate(inst, P)
                bl[name] = {k: r[k] for k in ("success", "borderline", "rel_rmse", "rel_rmse_ci95")}
            except ValueError as exc:
                bl[name] = {"success": False, "error": str(exc)}
        sf = [(v["rel_rmse"], k) for k, v in bl.items() if k.startswith("short_fit") and "rel_rmse" in v]
        bb = [(v["rel_rmse"], k) for k, v in bl.items() if k.startswith("beyond") and "rel_rmse" in v]
        cf = [(v["rel_rmse"], k) for k, v in bl.items() if not k.startswith(("short_fit", "beyond")) and "rel_rmse" in v]
        row = {"seed": sd, "instance_seed": raw["meta"]["seed"], "teacher": raw["meta"]["teacher"],
               "reference": {k: ref[k] for k in ("success", "borderline", "rel_rmse", "rel_rmse_ci95")},
               "best_short_fit": min(sf), "best_beyond_brief": min(bb) if bb else None, "best_closed_form": min(cf),
               "baselines": bl, "build_cpu_seconds": raw["meta"]["build_cpu_seconds"],
               "reference_recipe_seconds": raw["meta"]["reference_recipe_seconds"]}
        log(json.dumps(C.plain({k: row[k] for k in ("seed", "reference", "best_short_fit", "best_beyond_brief", "best_closed_form")})))
        rows.append(row)
        insts.append(inst)
    for i, inst in enumerate(insts):
        j = (i + 1) % len(insts)
        rows[i]["wrong_source_reference_rel_rmse"] = evaluate(inst, insts[j].reference())["rel_rmse"]
        X = inst.grade_x
        ys, yo = mlp(inst.src, X, SACT), mlp(insts[j].src, X, SACT)
        rows[i]["teacher_teacher_rel_rmse"] = float(np.sqrt(np.mean((yo - ys) ** 2)) / ys.std())
    summary = {"cell": CELL, "gate_factor": GATE_FACTOR, "rows": rows,
               "reference_pass": sum(r["reference"]["success"] and not r["reference"]["borderline"] for r in rows),
               "baseline_pass_any": sum(any(v.get("success") for v in r["baselines"].values()) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(C.plain(summary), indent=1))
    return summary


# ----------------------------------------------------------------------------------------------- SGN reference (alternative)
SGN = dict(iters=64, S=512, lam=0.03, eta=1.0)


def build_reference_recipe_sgn(cfg=None, sgn=None):
    """Closed-form init (as above) + `iters` damped Gauss-Newton steps in dual (NTK) form on 512-point subsets of the
    cube (cycling through a fixed permutation). Parameters are kept as a list [W1, b1, W2, b2, W3, b3]."""
    cfg = dict(REF, **(cfg or {}))
    sg = dict(SGN, **(sgn or {}))
    S, it, lam, eta = sg["S"], sg["iters"], sg["lam"], sg["eta"]
    nb = NCUBE // S
    R = C.RecipeBuilder()
    _emit_init(R, cfg)
    R.let("eyeS", f"np.eye({S})")
    for t in range(1, it + 1):
        p = f"t{t - 1}"
        b = (t - 1) % nb
        x, y = f"X[{b * S}:{(b + 1) * S}]", f"Ys[{b * S}:{(b + 1) * S}]"
        A1 = f"np.tanh({x}@{p}[0]+{p}[1])"
        A2 = f"np.tanh({A1}@{p}[2]+{p}[3])"
        d2 = f"(np.reshape({p}[4],(1,{H2}))*(1.0-{A2}**2))"
        R.let(f"f{t}", f"[{A1},{A2},{A2}@{p}[4]+{p}[5]-{y},{d2},({d2}@np.transpose({p}[2]))*(1.0-{A1}**2)]")
        f = f"f{t}"
        R.let(f"k{t}", f"{f}[1]@np.transpose({f}[1])+1.0+({f}[0]@np.transpose({f}[0])+1.0)*({f}[3]@np.transpose({f}[3]))"
                       f"+({x}@np.transpose({x})+1.0)*({f}[4]@np.transpose({f}[4]))")
        R.let(f"e{t}", f"np.linalg.svd(k{t}+{lam!r}*np.sum(np.diag(k{t}))/{S}.0*eyeS)")
        al = f"(np.transpose(e{t}[2])@((np.transpose(e{t}[0])@{f}[2])/np.reshape(e{t}[1],(-1,1))))"
        R.let(f"t{t}", f"[{p}[0]-{eta!r}*np.transpose({x})@({al}*{f}[4]),{p}[1]-{eta!r}*np.sum({al}*{f}[4],axis=0,keepdims=True),"
                       f"{p}[2]-{eta!r}*np.transpose({f}[0])@({al}*{f}[3]),{p}[3]-{eta!r}*np.sum({al}*{f}[3],axis=0,keepdims=True),"
                       f"{p}[4]-{eta!r}*np.transpose({f}[1])@{al},{p}[5]-{eta!r}*np.sum({al},axis=0,keepdims=True)]")
    th = f"t{it}"
    params = {"W1": f"{th}[0]", "b1": f"np.reshape({th}[1],({H1},))", "W2": f"{th}[2]", "b2": f"np.reshape({th}[3],({H2},))",
              "W3": f"{th}[4]", "b3": f"np.reshape({th}[5],(1,))"}
    return R.recipe(params), R.stats()


def baseline_recipes():
    """Baselines written as reusable recipes (for grade_recipe checks; all must fail)."""
    def rec(params):
        return {"format": "weight-transfer-v1", "let": [], "params": params}
    return {"naive_copy": rec({k: f"source['{k}']" for k in SHAPES}),
            "zeros": rec({k: f"np.zeros(shapes['{k}'])" for k in SHAPES}),
            "closed_form_init_only": build_reference_recipe_sgn(sgn=dict(iters=0))[0],
            "short_gauss_newton_20": build_reference_recipe_sgn(sgn=dict(iters=20))[0]}


# ----------------------------------------------------------------------------------------------- hybrid reference
HYB = dict(sgn_iters=24, lam=0.03, eta=1.0, S=512, K=100, n=2048, lr=0.002)


def build_reference_recipe_hybrid(cfg=None, hyb=None):
    """Closed-form grid init + `sgn_iters` damped Gauss-Newton steps (dual form, 512-point subsets) + `K` unrolled
    Adam steps (constant lr, `n`-point minibatches cycling through the permuted cube)."""
    cfg = dict(REF, **(cfg or {}))
    hb = dict(HYB, **(hyb or {}))
    if "init" in hb:
        cfg["init"] = hb["init"]
    S, it, lam, eta = hb["S"], hb["sgn_iters"], hb["lam"], hb["eta"]
    nbs = NCUBE // S
    R = C.RecipeBuilder()
    _emit_init(R, cfg)
    R.let("eyeS", f"np.eye({S})")
    for t in range(1, it + 1):
        p = f"t{t - 1}"
        b = (t - 1) % nbs
        x, y = f"X[{b * S}:{(b + 1) * S}]", f"Ys[{b * S}:{(b + 1) * S}]"
        A1 = f"np.tanh({x}@{p}[0]+{p}[1])"
        A2 = f"np.tanh({A1}@{p}[2]+{p}[3])"
        d2 = f"(np.reshape({p}[4],(1,{H2}))*(1.0-{A2}**2))"
        R.let(f"f{t}", f"[{A1},{A2},{A2}@{p}[4]+{p}[5]-{y},{d2},({d2}@np.transpose({p}[2]))*(1.0-{A1}**2)]")
        f = f"f{t}"
        R.let(f"k{t}", f"{f}[1]@np.transpose({f}[1])+1.0+({f}[0]@np.transpose({f}[0])+1.0)*({f}[3]@np.transpose({f}[3]))"
                       f"+({x}@np.transpose({x})+1.0)*({f}[4]@np.transpose({f}[4]))")
        R.let(f"e{t}", f"np.linalg.svd(k{t}+{lam!r}*np.sum(np.diag(k{t}))/{S}.0*eyeS)")
        al = f"(np.transpose(e{t}[2])@((np.transpose(e{t}[0])@{f}[2])/np.reshape(e{t}[1],(-1,1))))"
        R.let(f"t{t}", f"[{p}[0]-{eta!r}*np.transpose({x})@({al}*{f}[4]),{p}[1]-{eta!r}*np.sum({al}*{f}[4],axis=0,keepdims=True),"
                       f"{p}[2]-{eta!r}*np.transpose({f}[0])@({al}*{f}[3]),{p}[3]-{eta!r}*np.sum({al}*{f}[3],axis=0,keepdims=True),"
                       f"{p}[4]-{eta!r}*np.transpose({f}[1])@{al},{p}[5]-{eta!r}*np.sum({al},axis=0,keepdims=True)]")
    tg = f"t{it}"
    R.let("s0", f"np.concatenate([np.transpose({tg}[0]),np.transpose({tg}[1]),{tg}[2],np.transpose({tg}[3]),{tg}[4],"
                f"np.concatenate([{tg}[5],np.zeros(({H2 - 1},1))],axis=0),np.zeros(({H1},{2 * NC}))],axis=1)")
    R.let("z63", f"np.zeros(({H2 - 1},1))")
    K, n, lr = hb["K"], hb["n"], hb["lr"]
    nb = NCUBE // n
    b1, b2 = cfg["b1"], cfg["b2"]
    for k in range(1, K + 1):
        p = f"s{k - 1}"
        bi = (k - 1) % nb
        Xb, Yb = f"X[{bi * n}:{(bi + 1) * n}]", f"Ys[{bi * n}:{(bi + 1) * n}]"
        W1 = f"np.transpose({p}[:,{C_W1}:{C_B1}])"
        B1 = f"np.transpose({p}[:,{C_B1}:{C_W2}])"
        W2, B2 = f"{p}[:,{C_W2}:{C_B2}]", f"np.transpose({p}[:,{C_B2}:{C_W3}])"
        W3, B3 = f"{p}[:,{C_W3}:{C_B3}]", f"{p}[0:1,{C_B3}:{NC}]"
        A1 = f"np.tanh({Xb}@{W1}+{B1})"
        A2 = f"np.tanh({A1}@{W2}+{B2})"
        dO = f"(({A2}@{W3}+{B3}-{Yb})*{2.0 / n!r})"
        dZ2 = f"(({dO}@np.transpose({W3}))*(1.0-{A2}**2))"
        dZ1 = f"(({dZ2}@np.transpose({W2}))*(1.0-{A1}**2))"
        R.let(f"a{k}", f"[{A1},{A2},{dO},{dZ2},{dZ1}]")
        a1_, a2_, do_, dz2_, dz1_ = (f"a{k}[{i}]" for i in range(5))
        R.let(f"g{k}", f"np.concatenate([np.transpose({dz1_})@{Xb},np.transpose(np.sum({dz1_},axis=0,keepdims=True)),"
                       f"np.transpose({a1_})@{dz2_},np.transpose(np.sum({dz2_},axis=0,keepdims=True)),np.transpose({a2_})@{do_},"
                       f"np.concatenate([np.sum({do_},axis=0,keepdims=True),z63],axis=0)],axis=1)")
        g = f"g{k}"
        m = f"({b1!r}*{p}[:,{NC}:{2 * NC}]+{1 - b1!r}*{g})"
        v = f"({b2!r}*{p}[:,{2 * NC}:{3 * NC}]+{1 - b2!r}*{g}**2)"
        c1, c2 = 1 - b1 ** k, 1 - b2 ** k
        newp = f"({p}[:,0:{NC}]-{lr!r}*({m}/{c1!r})/(np.sqrt({v}/{c2!r})+1e-08))"
        R.let(f"s{k}", f"np.concatenate([{newp},{m},{v}],axis=1)")
    th = f"s{K}"
    params = {"W1": f"np.transpose({th}[:,{C_W1}:{C_B1}])", "b1": f"{th}[:,{C_B1}]", "W2": f"{th}[:,{C_W2}:{C_B2}]",
              "b2": f"{th}[:,{C_B2}]", "W3": f"{th}[:,{C_W3}:{C_B3}]", "b3": f"{th}[0:1,{C_B3}]"}
    return R.recipe(params), R.stats()
