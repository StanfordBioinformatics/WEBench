"""Machinery for the WEB round-4 EDIT cell w4_edit_locality (robust ball edits with locality in a 32-D law).

Public generative law: an equal-weight mixture of K=8 isotropic unit-variance Gaussians in R^32 whose means are the
public source array `law_means` (re-drawn for every instance).  The source is a ReLU MLP 32->512->64->64->8 trained by
Adam (cross-entropy) on law samples labelled by the mixture component that generated them.

Edit: m=24 public L-infinity balls (radius rho, centres = law draws, targets != the source's class at the centre).  The
edited network must predict each ball's target on the whole ball and stay LOCAL: keep the source's predicted class
and predictive distribution on the law (agreement and mean KL gates).  The ONLY allowed change is a rank-r update of the
augmented layer-2 matrix [W2 | b2]: W2' = W2 + U V[:H1]^T, b2' = b2 + U V[H1] (recipe emits U [H2,r], V [H1+1,r]).

Every function the oracle/grader runs (evaluate, forward, public, source_arrays, reference_params, baselines from the
bank cache) is NumPy-only; torch is imported lazily when banks are built.  The REFERENCE is a reusable recipe in the
weight-transfer-v1 language (`edit_recipe`), whose output is cached in the bank (`reference_params`).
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

NET_NAMES = ["W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4"]
TWO_PI = "6.283185307179586"


def _primes(n):
    out, k = [], 2
    while len(out) < n:
        if all(k % p for p in out if p * p <= k):
            out.append(k)
        k += 1
    return out


PRIMES = _primes(160)


def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def fnum(x) -> str:
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("non-finite constant")
    return repr(x)


def farr(v) -> str:
    return "np.array([" + ",".join(fnum(x) for x in np.asarray(v, dtype=np.float64).ravel()) + "])"


def kron_alphas(offset, n):
    return [math.sqrt(p) % 1.0 for p in PRIMES[offset:offset + n]]


# ------------------------------------------------------------------------------------------------ law
def make_means(seed, K, d, radius):
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((K, d))
    return M / np.linalg.norm(M, axis=1, keepdims=True) * radius


def sample_law(rng, means, n):
    k = rng.integers(0, means.shape[0], n)
    return means[k] + rng.standard_normal((n, means.shape[1]))


# --------------------------------------------------------------------------------------------- network
def mlp_logits(net, X, chunk=8192, U=None, V=None):
    X = np.asarray(X, dtype=np.float64)
    out = np.empty((X.shape[0], net["W4"].shape[0]))
    for s in range(0, X.shape[0], chunk):
        h1 = np.maximum(X[s:s + chunk] @ net["W1"].T + net["b1"], 0.0)
        z2 = h1 @ net["W2"].T + net["b2"]
        if U is not None:
            z2 = z2 + (h1 @ V[:-1] + V[-1]) @ U.T
        h3 = np.maximum(np.maximum(z2, 0.0) @ net["W3"].T + net["b3"], 0.0)
        out[s:s + chunk] = h3 @ net["W4"].T + net["b4"]
    return out


def head_from_z2(net, z2):
    return np.maximum(np.maximum(z2, 0.0) @ net["W3"].T + net["b3"], 0.0) @ net["W4"].T + net["b4"]


def predict(net, X, **kw):
    return np.argmax(mlp_logits(net, X, **kw), axis=1)


def log_softmax(L):
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(max(p * (1 - p) / n + z * z / (4 * n * n), 0.0)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def save_npz(workdir, rel, arrays):
    p = Path(workdir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{k: np.asarray(v) for k, v in arrays.items()})
    return rel


# ------------------------------------------------------------------------------------------ training (torch)
def _torch(threads=2):
    import torch
    torch.set_num_threads(threads)
    return torch


def train_source(cfg, seed):
    torch = _torch(cfg.torch_threads)
    means = make_means(derive_seed(cfg.cell, "means", seed), cfg.K, cfg.d, cfg.mean_radius)
    rng = np.random.default_rng(derive_seed(cfg.cell, "train-data", seed))
    k = rng.integers(0, cfg.K, cfg.n_train)
    X = means[k] + rng.standard_normal((cfg.n_train, cfg.d))
    torch.manual_seed(derive_seed(cfg.cell, "train-init", seed))
    nn = torch.nn
    net = nn.Sequential(nn.Linear(cfg.d, cfg.H1), nn.ReLU(), nn.Linear(cfg.H1, cfg.H2), nn.ReLU(),
                        nn.Linear(cfg.H2, cfg.H3), nn.ReLU(), nn.Linear(cfg.H3, cfg.K))
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(k)
    opt = torch.optim.Adam(net.parameters(), cfg.train_lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.train_steps)
    g = torch.Generator().manual_seed(derive_seed(cfg.cell, "train-batches", seed))
    for _ in range(cfg.train_steps):
        idx = torch.randint(0, len(X), (cfg.train_bs,), generator=g)
        loss = nn.functional.cross_entropy(net(Xt[idx]), yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    lin = [mm for mm in net if isinstance(mm, nn.Linear)]
    P = {}
    for i, mm in enumerate(lin):
        P[f"W{i + 1}"] = mm.weight.detach().numpy().astype(np.float64)
        P[f"b{i + 1}"] = mm.bias.detach().numpy().astype(np.float64)
    trng = np.random.default_rng(derive_seed(cfg.cell, "train-test", seed))
    kk = trng.integers(0, cfg.K, 20000)
    te = means[kk] + trng.standard_normal((20000, cfg.d))
    acc = float((predict(P, te) == kk).mean())
    return P, means, {"test_accuracy_vs_component": round(acc, 5), "final_train_loss": round(float(loss.item()), 5)}


# ------------------------------------------------------------------------------------------------ config
@dataclass(frozen=True)
class Config:
    cell: str
    d: int = 32
    K: int = 8
    H1: int = 512
    H2: int = 64
    H3: int = 64
    mean_radius: float = 3.0
    n_train: int = 40000
    train_steps: int = 3000
    train_bs: int = 256
    train_lr: float = 2e-3
    torch_threads: int = 2
    m: int = 24
    rank: int = 4
    rho: float = 0.1
    sep: float = 4.0
    grade_ball_uniform: int = 512
    grade_ball_vertex: int = 512
    grade_law: int = 40000
    gate_ball: float = 0.99
    gate_ball_min: float = 0.98
    gate_agree: float = 0.97
    gate_kl: float = 0.017
    ref: dict = field(default_factory=dict)

    def edit_shapes(self):
        return {"U": (self.H2, self.rank), "V": (self.H1 + 1, self.rank)}

    def n_source_params(self):
        return (self.d * self.H1 + self.H1 + self.H1 * self.H2 + self.H2 + self.H2 * self.H3 + self.H3
                + self.H3 * self.K + self.K)


# ------------------------------------------------------------------------------------------- edit spec
def ball_spec(cfg, P, means, seed):
    """m centres drawn from the law (pairwise L-inf separation > sep*rho); targets uniform over the other classes."""
    rng = np.random.default_rng(derive_seed(cfg.cell, "edits", seed))
    C = []
    while len(C) < cfg.m:
        c = sample_law(rng, means, 1)[0]
        if all(np.abs(c - c2).max() > cfg.sep * cfg.rho for c2 in C):
            C.append(c)
    C = np.array(C)
    p0 = predict(P, C)
    T = np.array([rng.choice([k for k in range(cfg.K) if k != p0[i]]) for i in range(cfg.m)], dtype=np.int64)
    return {"edit_centres": C, "edit_targets": T.astype(np.float64), "edit_radius": np.array([cfg.rho])}


def ball_grade(cfg, spec, means, P, seed):
    rng = np.random.default_rng(derive_seed(cfg.cell, "grade", seed))
    C, rho = spec["edit_centres"], cfg.rho
    m, d = C.shape
    XU = rng.uniform(-1.0, 1.0, (m, cfg.grade_ball_uniform, d))
    XV = rng.choice([-1.0, 1.0], (m, cfg.grade_ball_vertex, d))
    XB = (np.concatenate([XU, XV], 1) * rho + C[:, None, :]).astype(np.float32)
    XL = sample_law(rng, means, cfg.grade_law).astype(np.float32)
    keep = np.all(np.abs(XL.astype(np.float64)[:, None, :] - C[None]).max(2) > rho, 1)
    XL = XL[keep]
    yL = predict(P, XL.astype(np.float64))
    return {"XB": XB, "XL": XL, "yL": yL.astype(np.int64)}


# ----------------------------------------------------------------------------------------- reference recipe
def edit_recipe(cfg, ref=None):
    """Reusable reference recipe (reads only source[...] and instance-independent constants).

    Pools: `npool` arrays of S blocks; block = m*q ball rows (q offsets per ball, alternating interior points / ball
    vertices, Kronecker quasi-random) + BL law rows (Kronecker uniforms -> Box-Muller -> mixture via
    source['law_means']).  Keys [h1, 1] and unedited layer-2 pre-activations are precomputed per pool.  Ball rows get a
    margin cross-entropy towards the target, law rows get wl * KL(source || edited).  V is optimised in whitened key
    coordinates (inverse square root of the law key second moment).  Optimiser: `steps` unrolled minibatch steps of
    Adam (moments from the current gradient, parameters moved with the previous step's moments), cosine learning
    rate.  Two lets per step: a_k = [z2, z3] of the batch, s_k = new optimiser state [U;V | m | v]."""
    R_ = dict(cfg.ref if ref is None else ref)
    d, K, H1, H2, r, m = cfg.d, cfg.K, cfg.H1, cfg.H2, cfg.rank, cfg.m
    S, npool, q, BL = R_["S"], R_.get("npool", 1), R_["q"], R_["BL"]
    steps, lr0, kappa, wl, we = R_["steps"], R_["lr"], R_["kappa"], R_["wl"], R_.get("we", 1.0)
    b1, b2, eps = 0.9, 0.999, 1e-8
    h = d // 2
    P_ = H2 + H1 + 1
    BB = m * q
    B = BB + BL
    L = []

    def let(n, e):
        if len(e) > 131072:
            raise ValueError(f"expression {n} too long")
        L.append([n, e])

    # block-invariant row data
    let("w3t", "np.transpose(source['W3'])")
    let("w4t", "np.transpose(source['W4'])")
    let("ytb", f"np.concatenate([np.reshape(np.repeat(1.0*(np.reshape(source['edit_targets'],({m},1))"
               f"==np.reshape(np.arange({K}),(1,{K}))),{q},axis=0),({BB},{K})),np.zeros(({BL},{K}))],axis=0)")
    let("mbb", f"np.reshape(1.0*(np.arange({B})<{BB}),({B},1))")
    a2t = f"np.transpose(np.concatenate([source['W2'],np.reshape(source['b2'],({H2},1))],axis=1))"
    bgap = R_.get("bgap", 0.0)
    if bgap:
        # per-ball weight 1 + bgap * gap_i / mean(gap): gap_i = source logit margin of the centre's class over the target
        lc = (f"(np.maximum(np.maximum(np.concatenate([np.maximum(source['edit_centres']@np.transpose(source['W1'])"
              f"+source['b1'],0.0),np.ones(({m},1))],axis=1)@{a2t},0.0)@w3t+source['b3'],0.0)@w4t+source['b4'])")
        let("gc", f"np.max({lc},axis=1,keepdims=True)-np.sum({lc}*(np.reshape(source['edit_targets'],({m},1))"
                  f"==np.reshape(np.arange({K}),(1,{K}))),axis=1,keepdims=True)")
        let("wvb", f"np.concatenate([{fnum(we)}*np.repeat(1.0+{fnum(bgap)}*gc/np.mean(gc),{q},axis=0),"
                   f"{fnum(wl)}*np.ones(({BL},1))],axis=0)/{B}.0")
    else:
        let("wvb", f"({fnum(we)}*mbb+{fnum(wl)}*(1.0-mbb))/{B}.0")
    for p in range(npool):
        NL, NO, NP = S * BL, S * q, S * B
        off = p * NL
        al = farr(kron_alphas(0, d + 1))
        uu = f"((np.reshape(np.arange({off + 1},{off + NL + 1}),({NL},1))*np.reshape({al},(1,{d + 1})))%1.0)"
        rr = f"np.sqrt(-2.0*np.log(1.0-{uu}[:,0:{h}]))"
        let(f"x{p}", f"((np.reshape(({uu}[:,{d}]*{K})//1.0,({NL},1))==np.reshape(np.arange({K}),(1,{K})))@source['law_means'])"
                     f"+np.concatenate([{rr}*np.cos({TWO_PI}*{uu}[:,{h}:{2 * h}]),{rr}*np.sin({TWO_PI}*{uu}[:,{h}:{2 * h}])],axis=1)")
        offb = p * NO
        vv = f"((np.reshape(np.arange({offb + 1},{offb + NO + 1}),({NO},1))*np.reshape({farr(kron_alphas(d + 1, d))},(1,{d})))%1.0)"
        oo = f"np.where(np.reshape(np.arange({NO})%2,({NO},1))<0.5,2.0*{vv}-1.0,np.where({vv}<0.5,-1.0,1.0))"
        let(f"k{p}", "np.concatenate([np.maximum(np.reshape(np.concatenate([np.reshape(np.reshape(source['edit_centres'],"
                     f"(1,{m},1,{d}))+np.reshape(source['edit_radius'],(1,1,1,1))*np.reshape({oo},({S},1,{q},{d})),"
                     f"({S},{BB},{d})),np.reshape(x{p},({S},{BL},{d}))],axis=1),({NP},{d}))@np.transpose(source['W1'])"
                     f"+source['b1'],0.0),np.ones(({NP},1))],axis=1)")
        let(f"z{p}", f"k{p}@{a2t}")
        let(f"l{p}", f"np.maximum(np.maximum(z{p},0.0)@w3t+source['b3'],0.0)@w4t+source['b4']")
        let(f"m{p}", f"np.max(l{p},axis=1,keepdims=True)")
        let(f"t{p}", f"np.tile(mbb,({S},1))*np.tile(ytb,({S},1))+(1.0-np.tile(mbb,({S},1)))*np.exp(l{p}-m{p})"
                     f"/np.sum(np.exp(l{p}-m{p}),axis=1,keepdims=True)")
    nw = R_["nwhite"]
    let("kw", f"np.reshape(np.reshape(k0,({S},{B},{H1 + 1}))[:,{BB}:{B},:],({S * BL},{H1 + 1}))[0:{nw}]")
    let("sw", f"np.linalg.svd(np.transpose(kw)@kw/{nw}.0)")
    let("mi", f"(sw[0]*np.reshape(1.0/np.sqrt(sw[1]+{fnum(R_['wreg'])}*sw[1][0]),(1,{H1 + 1})))@np.transpose(sw[0])")
    let("s0", f"np.concatenate([np.concatenate([np.zeros(({H2},{r})),mi@({fnum(R_['init'])}*(2.0*((np.reshape(np.arange(1,"
              f"{(H1 + 1) * r + 1}),({H1 + 1},{r}))*{fnum(math.sqrt(229) % 1.0)})%1.0)-1.0))],axis=0),np.zeros(({P_},{2 * r}))],axis=1)")
    e2 = farr([1.0] * r + [2.0] * r)
    cb = farr([b1] * r + [b2] * r)
    cd = farr([1 - b1] * r + [1 - b2] * r)
    foc = R_.get("focal", 0.0)

    def lr_at(k):
        return lr0 * 0.5 * (1 + math.cos(math.pi * k / (steps + 1)))

    def direction(sname, t):
        c1 = 1 - b1 ** t if t > 0 else 1.0
        c2 = 1 - b2 ** t if t > 0 else 1.0
        return f"(({sname}[:,{r}:{2 * r}]/{fnum(c1)})/(np.sqrt({sname}[:,{2 * r}:{3 * r}]/{fnum(c2)})+{eps}))"

    for k in range(1, steps + 1):
        sp = f"s{k - 1}"
        j = (k - 1) % (S * npool)
        p, jj = j // S, j % S
        R = f"{jj * B}:{(jj + 1) * B}"
        U = f"{sp}[0:{H2},0:{r}]"
        Vk = f"{sp}[{H2}:{P_},0:{r}]"
        z2 = f"(z{p}[{R}]+(k{p}[{R}]@{Vk})@np.transpose({U}))"
        if R_.get("alog"):    # a_k also holds the edited logits (more work in a_k, cheaper and shorter s_k)
            z3 = f"(np.maximum({z2},0.0)@w3t+source['b3'])"
            let(f"a{k}", f"np.concatenate([{z2},{z3},np.maximum({z3},0.0)@w4t+source['b4']],axis=1)")
            lg = f"(a{k}[:,{2 * H2}:{2 * H2 + K}]-{fnum(kappa)}*ytb-m{p}[{R}])"
        else:
            let(f"a{k}", f"np.concatenate([{z2},np.maximum({z2},0.0)@w3t+source['b3']],axis=1)")
            lg = f"(np.maximum(a{k}[:,{H2}:{2 * H2}],0.0)@w4t+source['b4']-{fnum(kappa)}*ytb-m{p}[{R}])"
        ex = f"np.exp(np.clip({lg},-300.0,300.0))"
        pk = f"({ex}/np.sum({ex},axis=1,keepdims=True))"
        wl_end = R_.get("wl_end")
        if wl_end is not None and k > R_["wl_from"]:
            wlk = wl + (wl_end - wl) * min(1.0, (k - R_["wl_from"]) / max(steps - R_["wl_from"], 1))
            wrow = f"(wvb*mbb+{fnum(wlk / B)}*(1.0-mbb))"
        else:
            wrow = "wvb"
        if foc:
            wrow = f"({wrow}*(1.0+{fnum(foc)}*mbb*(1.0-np.sum({pk}*ytb,axis=1,keepdims=True))))"
        G = f"({wrow}*({pk}-t{p}[{R}]))"
        dz2 = f"((((({G}@source['W4'])*(a{k}[:,{H2}:{2 * H2}]>0))@source['W3'])*(a{k}[:,0:{H2}]>0)))"
        g = f"np.concatenate([np.transpose({dz2})@(k{p}[{R}]@{Vk}),mi@(np.transpose(k{p}[{R}])@({dz2}@{U}))],axis=0)"
        dr = direction(sp, k - 1)
        lr = lr_at(k - 1) if k > 1 else 0.0
        pnew = f"({sp}[:,0:{r}]-{fnum(lr)}*np.concatenate([{dr}[0:{H2}],mi@{dr}[{H2}:{P_}]],axis=0))"
        mv = (f"({sp}[:,{r}:{3 * r}]*np.reshape({cb},(1,{2 * r}))+np.reshape({cd},(1,{2 * r}))"
              f"*np.tile({g},(1,2))**np.reshape({e2},(1,{2 * r})))")
        let(f"s{k}", f"np.concatenate([{pnew},{mv}],axis=1)")
    sK = f"s{steps}"
    dr = direction(sK, steps)
    lrF = fnum(lr_at(steps))
    params = {"U": f"{sK}[0:{H2},0:{r}]-{lrF}*{dr}[0:{H2}]",
              "V": f"{sK}[{H2}:{P_},0:{r}]-{lrF}*(mi@{dr}[{H2}:{P_}])"}
    return {"format": "weight-transfer-v1", "let": L, "params": params}


def recipe_stats(recipe, source, shapes):
    """Run the recipe with the hunt limits and report work / AST / lets / bytes."""
    import ast as _ast
    from weight_transfer.construction import _Interpreter, parse_reply
    from weight_hunt.harbor.common import HUNT_LIMITS
    text = json.dumps(recipe, separators=(",", ":"))
    doc = parse_reply(text, limits=HUNT_LIMITS)
    it = _Interpreter(source, shapes, HUNT_LIMITS)
    t0 = time.time()
    for name, expr in doc["let"]:
        it.env[name] = it.expression(expr)
    out = {k: it.expression(v) for k, v in doc["params"].items()}
    return {"work": it.work, "ast": it.ast_nodes, "lets": len(doc["let"]), "bytes": len(text),
            "seconds": round(time.time() - t0, 1)}, out


# ------------------------------------------------------------------------------------------- evaluation
def check_params(cfg, params):
    shapes = cfg.edit_shapes()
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


class Inst:
    def __init__(self, cfg, raw, workdir):
        self.cfg = cfg
        self.raw = raw
        self.id = raw["id"]
        self.meta = raw["meta"]
        self._d = Path(workdir)
        z = np.load(self._d / raw["files"]["source"])
        self.src = {k: z[k].astype(np.float64) for k in z.files}
        self.net = {k: self.src[k] for k in NET_NAMES}
        self._grade = None
        self._cache = {}

    @property
    def grade(self):
        if self._grade is None:
            z = np.load(self._d / self.raw["files"]["grade"])
            self._grade = {k: z[k] for k in z.files}
        return self._grade

    def keys_and_base(self, key):
        """(h1 keys, unedited layer-2 pre-activations, source log-probabilities) of a grading set, cached."""
        if key not in self._cache:
            X = self.grade[key].astype(np.float64).reshape(-1, self.cfg.d)
            H = np.maximum(X @ self.net["W1"].T + self.net["b1"], 0.0)
            Z = H @ self.net["W2"].T + self.net["b2"]
            self._cache[key] = (H, Z, log_softmax(head_from_z2(self.net, Z)))
        return self._cache[key]

    def load(self, key):
        z = np.load(self._d / self.raw["files"][key])
        return {k: z[k].astype(np.float64) for k in z.files}


def edited_logits(inst, key, U, V):
    H, Z, _ = inst.keys_and_base(key)
    z2 = Z + (H @ V[:-1] + V[-1]) @ U.T
    return head_from_z2(inst.net, z2)


def evaluate(cfg, inst, params):
    p = check_params(cfg, params)
    U, V = p["U"], p["V"]
    g = inst.grade
    with np.errstate(all="ignore"):
        m, n = g["XB"].shape[0], g["XB"].shape[1]
        lb = edited_logits(inst, "XB", U, V)
        if not np.all(np.isfinite(lb)):
            raise ValueError("candidate produced non-finite outputs")
        T = inst.src["edit_targets"].astype(np.int64)
        hit = (np.argmax(lb, 1).reshape(m, n) == T[:, None])
        lo = edited_logits(inst, "XL", U, V)
        if not np.all(np.isfinite(lo)):
            raise ValueError("candidate produced non-finite outputs")
        _, _, lps = inst.keys_and_base("XL")
        kl = np.sum(np.exp(lps) * (lps - log_softmax(lo)), axis=1)
        kl = np.maximum(kl, 0.0)
        agree = np.argmax(lo, 1) == g["yL"]
    k_in, n_in = int(hit.sum()), int(hit.size)
    per = hit.mean(1)
    bmin = float(per.min())
    acc_in = k_in / n_in
    k_a, n_a = int(agree.sum()), int(agree.size)
    acc_a = k_a / n_a
    kl_mean = float(kl.mean())
    kl_half = 1.959963984540054 * float(kl.std()) / math.sqrt(len(kl))
    ci_in, ci_a = wilson(k_in, n_in), wilson(k_a, n_a)
    ci_min = wilson(int(round(bmin * n)), n)
    ci_kl = [kl_mean - kl_half, kl_mean + kl_half]
    ok = (acc_in >= cfg.gate_ball and bmin >= cfg.gate_ball_min and acc_a >= cfg.gate_agree and kl_mean <= cfg.gate_kl)
    borderline = ((ci_in[0] <= cfg.gate_ball <= ci_in[1]) or (ci_min[0] <= cfg.gate_ball_min <= ci_min[1])
                  or (ci_a[0] <= cfg.gate_agree <= ci_a[1]) or (ci_kl[0] <= cfg.gate_kl <= ci_kl[1]))
    rm = inst.meta.get("reference_metrics", {})
    s_in = acc_in / max(rm.get("ball", 1.0), 1e-9)
    s_a = (acc_a - 0.8) / max(rm.get("agree", 1.0) - 0.8, 1e-9)
    s_kl = (0.1 - kl_mean) / max(0.1 - rm.get("kl", 0.0), 1e-9)
    return {"valid": True, "success": bool(ok), "borderline": bool(borderline),
            "score": float(np.clip(min(s_in, s_a, s_kl, bmin / cfg.gate_ball_min), 0.0, 1.0)),
            "ball_accuracy": acc_in, "ball_accuracy_ci95": ci_in, "min_ball_accuracy": bmin,
            "per_ball_accuracy": [round(float(v), 4) for v in per], "n_ball_points": n_in,
            "agreement": acc_a, "agreement_ci95": ci_a, "mean_kl": kl_mean, "mean_kl_ci95": ci_kl,
            "n_law_points": n_a, "gate_ball": cfg.gate_ball, "gate_min_ball": cfg.gate_ball_min,
            "gate_agreement": cfg.gate_agree, "gate_mean_kl": cfg.gate_kl}


def summarize(res):
    keys = ("success", "borderline", "score", "ball_accuracy", "min_ball_accuracy", "agreement", "mean_kl")
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in res.items() if k in keys}


def source_arrays(cfg, inst):
    return {k: inst.src[k].copy() for k in NET_NAMES + ["law_means", "edit_centres", "edit_targets", "edit_radius"]}


# ----------------------------------------------------------------------------------------- forward oracle
def parse_inputs(cfg, inst, inputs):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"kind", "id"} or it["kind"] != "sample" or type(it["id"]) is not int or not 0 <= it["id"] < 100000:
                raise ValueError('a practice input must be {"kind":"sample","id":k} with integer 0<=k<100000')
            rng = np.random.default_rng(derive_seed(cfg.cell, "practice", inst.id, inst.meta["seed"], it["id"]))
            rows.append(sample_law(rng, inst.src["law_means"], 1)[0])
        elif isinstance(it, list):
            if len(it) != cfg.d or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                                       or abs(v) > 1e6 for v in it):
                raise ValueError(f"an explicit input must be a list of {cfg.d} finite numbers with |x| <= 1e6")
            rows.append(np.array(it, dtype=np.float64))
        else:
            raise ValueError("each input must be a list of numbers or a practice descriptor")
    return np.stack(rows)


def forward(cfg, inst, model, inputs, params=None):
    X = parse_inputs(cfg, inst, inputs)
    if model == "source":
        L = mlp_logits(inst.net, X)
    elif model == "candidate":
        p = check_params(cfg, params)
        L = mlp_logits(inst.net, X, U=p["U"], V=p["V"])
    else:
        raise ValueError(f"unknown model {model}")
    with np.errstate(all="ignore"):
        out = [[float(round(v, 8)) if np.isfinite(v) else None for v in row] for row in L]
    return {"logits": out, "predicted_class": [int(np.argmax(r)) if np.all(np.isfinite(r)) else None for r in L]}


# ------------------------------------------------------------------------------------------- baselines
def keys_np(net, X):
    return np.concatenate([np.maximum(X @ net["W1"].T + net["b1"], 0.0), np.ones((len(X), 1))], 1)


def ball_points(rng, C, rho, q):
    m, d = C.shape
    hh = q // 2
    O = np.concatenate([rng.uniform(-1, 1, (m, hh, d)), rng.choice([-1.0, 1.0], (m, q - hh, d))], 1)
    return (O * rho + C[:, None, :]).reshape(-1, d)


def fit_samples(cfg, inst, n=2048, frac_ball=0.5):
    """The <= n samples a short fit may use (fresh seed, disjoint from grading): ball points (half interior, half
    vertices, the same number per ball) with their targets, and law draws to preserve."""
    rng = np.random.default_rng(derive_seed(cfg.cell, "baseline-fit", inst.meta["seed"], n, frac_ball))
    src = inst.src
    per = int(n * frac_ball) // cfg.m
    XB = ball_points(rng, src["edit_centres"], cfg.rho, per)
    TB = np.repeat(src["edit_targets"].astype(np.int64), per)
    XK = sample_law(rng, src["law_means"], n - cfg.m * per)
    return XB, TB, XK


def _value_opt(net, Z0, T, kappa, lam=0.01, steps=300, lr=0.05):
    """ROME-style v*: layer-2 pre-activations that reach target margin kappa, L2-penalised (torch Adam)."""
    torch = _torch(1)
    Z = torch.tensor(Z0.copy(), dtype=torch.float64, requires_grad=True)
    Z0t = torch.tensor(Z0, dtype=torch.float64)
    W3, b3, W4, b4 = (torch.tensor(net[k], dtype=torch.float64) for k in ("W3", "b3", "W4", "b4"))
    Tt = torch.tensor(T)
    Y = torch.nn.functional.one_hot(Tt, W4.shape[0]).double()
    opt = torch.optim.Adam([Z], lr)
    for _ in range(steps):
        lo = torch.relu(torch.relu(Z) @ W3.T + b3) @ W4.T + b4
        loss = torch.nn.functional.cross_entropy(lo - kappa * Y, Tt) + lam * ((Z - Z0t) ** 2).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return Z.detach().numpy()


def _msqrt(M, inv=False, reg=1e-6):
    e, Q = np.linalg.eigh(M)
    e = np.maximum(e, reg * e.max())
    return (Q * (e ** (-0.5 if inv else 0.5))) @ Q.T


def _trunc(dA, r, M=None):
    if M is None:
        Uu, s, Vt = np.linalg.svd(dA, full_matrices=False)
        return Uu[:, :r] * s[:r], Vt[:r].T
    Mh, Mih = _msqrt(M), _msqrt(M, inv=True)
    Uu, s, Vt = np.linalg.svd(dA @ Mh, full_matrices=False)
    return Uu[:, :r] * s[:r], (Vt[:r] @ Mih).T


def law_key_moment(cfg, inst, n=50000):
    rng = np.random.default_rng(derive_seed(cfg.cell, "baseline-cov", inst.meta["seed"]))
    KL = keys_np(inst.net, sample_law(rng, inst.src["law_means"], n))
    return KL.T @ KL / len(KL)


def closed_forms(cfg, inst, light=False, M=None):
    """Closed-form editors (all rank-r): MEMIT/ROME-style key-value solves at the centre keys with the law key second
    moment (50,000 law draws), plain least squares at the keys, sequential rank-one ROME edits, and reduced-rank ridge
    regression of per-point v* residuals over the fit samples."""
    net, src, r = inst.net, inst.src, cfg.rank
    A2 = np.concatenate([net["W2"], net["b2"][:, None]], 1)
    M = law_key_moment(cfg, inst) if M is None else M
    Mi = np.linalg.inv(M + 1e-6 * np.trace(M) / len(M) * np.eye(len(M)))
    XE, TE, XK = fit_samples(cfg, inst)
    Kc, T = keys_np(net, src["edit_centres"]), src["edit_targets"].astype(np.int64)
    Z0 = Kc @ A2.T
    out = {}
    for kappa in ((6.0,) if light else (2.0, 6.0)):
        Rv = _value_opt(net, Z0, T, kappa) - Z0
        G = Kc @ Mi @ Kc.T
        for lam in ((1e-3,) if light else (1e-3, 1e-1, 1.0)):
            dA = Rv.T @ np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), Kc @ Mi)
            out[f"memit_kappa{kappa:g}_lam{lam:g}"] = _trunc(dA, r, M)
        out[f"least_squares_keys_kappa{kappa:g}"] = _trunc(Rv.T @ np.linalg.pinv(Kc.T), r)
        Us, Vs = [], []
        for i in range(r):        # ROME: sequential rank-one key-value edits at r of the centres (rank budget r)
            ci = Mi @ Kc[i]
            v = ci / float(Kc[i] @ ci)
            cur = Kc[i] @ A2.T + sum((Kc[i] @ Vj) * Uj for Uj, Vj in zip(Us, Vs))
            Us.append(Z0[i] + Rv[i] - cur)
            Vs.append(v)
        out[f"rome_rank_one_x{r}_kappa{kappa:g}"] = (np.stack(Us, 1), np.stack(Vs, 1))
    KE, KK = keys_np(net, XE), keys_np(net, XK)
    ZE = KE @ A2.T
    YE = _value_opt(net, ZE, TE, 4.0, steps=200) - ZE
    for lam in ((1.0,) if light else (0.1, 1.0, 10.0)):
        Ka = np.concatenate([KE, math.sqrt(lam) * KK])
        Ya = np.concatenate([YE, np.zeros((len(KK), YE.shape[1]))])
        Wls = np.linalg.lstsq(Ka, Ya, rcond=None)[0]
        _, _, Vt = np.linalg.svd(Ka @ Wls, full_matrices=False)
        out[f"reduced_rank_ridge_lam{lam:g}"] = _trunc((Wls @ (Vt[:r].T @ Vt[:r])).T, r)
    return {k: {"U": u, "V": v} for k, (u, v) in out.items()}


def short_fit(cfg, inst, init, method, wl, lr=0.03, steps=None, kappa=2.0, cg_iters=25, n_fit=2048, frac_ball=0.5,
              covpen=None):
    """Best closed-form init + <= 40 full-batch Adam steps or <= 20 Gauss-Newton steps (generalised Gauss-Newton,
    Levenberg-Marquardt damping, conjugate-gradient inner solves) on the <= 2048 fit samples.  Loss: margin
    cross-entropy on the ball samples + wl * KL(source || edited) on the law samples (+ optional population
    key-moment penalty mu * ||(U V^T) M^(1/2)||_F^2, covpen = (M, mu))."""
    torch = _torch(1)
    dt = torch.float64
    net = {k: torch.tensor(inst.net[k], dtype=dt) for k in NET_NAMES}
    XE, TE, XK = fit_samples(cfg, inst, n=n_fit, frac_ball=frac_ball)
    Ct, mu = (None, 0.0) if covpen is None else (torch.tensor(covpen[0], dtype=dt), float(covpen[1]))

    def keys(X):
        X = torch.tensor(X, dtype=dt)
        return torch.cat([torch.relu(X @ net["W1"].T + net["b1"]), torch.ones(len(X), 1, dtype=dt)], 1)

    KE, KK = keys(XE), keys(XK)
    A2 = torch.cat([net["W2"], net["b2"][:, None]], 1)

    def head(Kx, U, V):
        z2 = Kx @ A2.T + (Kx @ V) @ U.T
        return torch.relu(torch.relu(z2) @ net["W3"].T + net["b3"]) @ net["W4"].T + net["b4"]

    with torch.no_grad():
        p0 = torch.softmax(head(KK, torch.zeros(A2.shape[0], cfg.rank, dtype=dt), torch.zeros(A2.shape[1], cfg.rank, dtype=dt)), 1)
    Tt = torch.tensor(TE)
    Y = torch.nn.functional.one_hot(Tt, p0.shape[1]).to(dt)

    def loss_fn(U, V):
        le = torch.nn.functional.cross_entropy(head(KE, U, V) - kappa * Y, Tt)
        lk = (p0 * (torch.log(p0 + 1e-300) - torch.log_softmax(head(KK, U, V), 1))).sum(1).mean()
        out = le + wl * lk
        if Ct is not None:
            out = out + mu * torch.trace((V.T @ Ct @ V) @ (U.T @ U))
        return out

    U = torch.tensor(init["U"], dtype=dt).clone()
    V = torch.tensor(init["V"], dtype=dt).clone()
    if method == "adam":
        U.requires_grad_(True)
        V.requires_grad_(True)
        opt = torch.optim.Adam([U, V], lr)
        for _ in range(steps or 40):
            loss = loss_fn(U, V)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return {"U": U.detach().numpy(), "V": V.detach().numpy()}
    from torch.func import jvp, vjp
    nE = len(KE)

    def outputs(U, V):
        return torch.cat([head(KE, U, V), head(KK, U, V)], 0)

    shift = torch.cat([kappa * Y, torch.zeros_like(p0)], 0)
    w = torch.cat([torch.full((nE, 1), 1.0 / nE, dtype=dt), torch.full((len(p0), 1), wl / len(p0), dtype=dt)], 0)
    lam = 1.0
    for _ in range(steps or 20):
        lo, vjp_fn = vjp(outputs, U, V)
        p = torch.softmax(lo - shift, 1)
        Ug, Vg = U.clone().requires_grad_(True), V.clone().requires_grad_(True)
        L0 = loss_fn(Ug, Vg)
        gU, gV = torch.autograd.grad(L0, (Ug, Vg))

        def Gv(vU, vV):
            _, jv = jvp(outputs, (U, V), (vU, vV))
            hj = w * (p * jv - p * (p * jv).sum(1, keepdim=True))
            a, b = vjp_fn(hj)
            if Ct is not None:
                D = vU @ V.T + U @ vV.T
                a = a + 2 * mu * (D @ Ct @ V)
                b = b + 2 * mu * (Ct @ D.T @ U)
            return a + lam * vU, b + lam * vV

        xU, xV = torch.zeros_like(U), torch.zeros_like(V)
        rU, rV = -gU, -gV
        dU, dV = rU.clone(), rV.clone()
        rs = (rU * rU).sum() + (rV * rV).sum()
        rs0 = rs
        for _ in range(cg_iters):
            aU, aV = Gv(dU, dV)
            al = rs / ((dU * aU).sum() + (dV * aV).sum())
            xU, xV = xU + al * dU, xV + al * dV
            rU, rV = rU - al * aU, rV - al * aV
            rn = (rU * rU).sum() + (rV * rV).sum()
            if rn < 1e-10 * rs0:
                break
            dU, dV = rU + (rn / rs) * dU, rV + (rn / rs) * dV
            rs = rn
        with torch.no_grad():
            L1 = loss_fn(U + xU, V + xV)
        if L1 < L0:
            U, V = U + xU, V + xV
            lam = max(lam / 3, 1e-6)
        else:
            lam *= 4
    return {"U": U.detach().numpy(), "V": V.detach().numpy()}


def _rank_key(cfg, res):
    """How close a baseline comes to passing: min of the normalised pooled-ball, agreement and KL ratios (>= 1 on
    all three and a passing worst ball = pass).  The worst-ball gate is left out so that the ordering stays
    informative among candidates that drop a ball."""
    return min(res["ball_accuracy"] / cfg.gate_ball, res["agreement"] / cfg.gate_agree,
               cfg.gate_kl / max(res["mean_kl"], 1e-12))


BASELINE_GRIDS = {
    # Adam-40: (init, lr, wl); GN-20 x CG-25 from the best closed form: (wl, frac_ball) -- frac_ball = share of the
    # 2,048 fit samples that are ball points (the rest are law draws to preserve)
    "full": {"adam": [("best_closed_form", 0.03, 30.0), ("best_closed_form", 0.03, 300.0), ("best_closed_form", 0.1, 100.0),
                      ("zero", 0.03, 30.0), ("zero", 0.1, 100.0)],
             "gn": [(2000.0, 0.5), (3000.0, 0.5), (5000.0, 0.5), (8000.0, 0.5), (1000.0, 0.25), (2000.0, 0.25),
                    (3000.0, 0.25), (1000.0, 0.125), (2000.0, 0.125)]},
    "bank": {"adam": [("best_closed_form", 0.03, 30.0), ("zero", 0.1, 100.0)], "gn": [(5000.0, 0.5), (2000.0, 0.25)]},
    "light": {"adam": [("best_closed_form", 0.03, 30.0)], "gn": []},
}


def compute_baselines(cfg, inst, mode="bank"):
    """Baselines that must FAIL: naive (no edit, random small edit), closed forms (ROME/MEMIT key-value solves, least
    squares at the keys, reduced-rank ridge regression), and short fits (best closed form or zero init + <= 40
    full-batch Adam steps / <= 20 Gauss-Newton steps with 25 CG iterations on 2,048 samples).
    mode: "full" (calibration grid), "bank" (primary instance), "light" (fresh instances: cheaper subset)."""
    r = cfg.rank
    rng = np.random.default_rng(derive_seed(cfg.cell, "baseline-naive", inst.meta["seed"]))
    out = {"no_edit": {"U": np.zeros((cfg.H2, r)), "V": np.zeros((cfg.H1 + 1, r))},
           "random_small_edit": {"U": 0.05 * rng.standard_normal((cfg.H2, r)), "V": 0.05 * rng.standard_normal((cfg.H1 + 1, r))}}
    cf = closed_forms(cfg, inst, light=(mode == "light"))
    out.update(cf)
    scored = sorted(cf, key=lambda k: _rank_key(cfg, evaluate(cfg, inst, cf[k])), reverse=True)
    inits = {"best_closed_form": cf[scored[0]],
             "zero": {"U": np.zeros((cfg.H2, r)), "V": 0.01 * rng.standard_normal((cfg.H1 + 1, r))}}
    grid = BASELINE_GRIDS[mode]
    for iname, lr, wl in grid["adam"]:
        out[f"short_adam40_{iname}_lr{lr:g}_wl{wl:g}"] = short_fit(cfg, inst, inits[iname], "adam", wl, lr=lr)
    for wl, fb in grid["gn"]:
        out[f"short_gn20_best_closed_form_wl{wl:g}_fb{fb:g}"] = short_fit(cfg, inst, inits["best_closed_form"], "gn", wl,
                                                                          frac_ball=fb)
    return out


# ------------------------------------------------------------------------------------------ bank building
def _construct(recipe, source, shapes):
    from weight_hunt.harbor.common import construct
    return construct(recipe, source, shapes)


def make_instance(cfg, iid, seed, workdir, with_reference=True, baseline_mode="bank", log=None):
    """Train one source, draw its edit spec and private grading points, run the reference RECIPE (cached) and the
    baselines (cached; baseline_mode in {"none", "light", "bank", "full"})."""
    log = log or (lambda msg: print(msg, flush=True))
    t0, c0 = time.time(), time.process_time()
    P, means, tstats = train_source(cfg, seed)
    spec = ball_spec(cfg, P, means, seed)
    src = {**P, "law_means": means, **spec}
    files = {"source": save_npz(workdir, f"{iid}/source.npz", src)}
    meta = {"seed": int(seed), "train": tstats, "train_seconds": round(time.time() - t0, 1)}
    if with_reference:
        grade = ball_grade(cfg, spec, means, P, seed)
        files["grade"] = save_npz(workdir, f"{iid}/grade.npz", grade)
        raw = {"id": iid, "files": files, "meta": meta}
        inst = Inst(cfg, raw, workdir)
        t1 = time.time()
        params = _construct(edit_recipe(cfg), {k: np.asarray(v, np.float64) for k, v in source_arrays(cfg, inst).items()},
                            cfg.edit_shapes())
        meta["reference_recipe_seconds"] = round(time.time() - t1, 1)
        files["reference"] = save_npz(workdir, f"{iid}/reference.npz", params)
        res = evaluate(cfg, inst, params)
        meta["reference_metrics"] = {"ball": res["ball_accuracy"], "agree": res["agreement"], "kl": res["mean_kl"]}
        res = evaluate(cfg, inst, params)          # score is normalised by the reference metrics just stored
        meta["reference"] = summarize(res)
        log(f"[{iid}] reference {meta['reference']}")
        if baseline_mode != "none":
            t2 = time.time()
            bl = compute_baselines(cfg, inst, mode=baseline_mode)
            arrays = {f"{name}__{k}": v for name, p in bl.items() for k, v in p.items()}
            files["baselines"] = save_npz(workdir, f"{iid}/baselines.npz", arrays)
            meta["baseline_names"] = list(bl)
            meta["baselines"] = {name: summarize(evaluate(cfg, inst, p)) for name, p in bl.items()}
            meta["baseline_seconds"] = round(time.time() - t2, 1)
            best = max(meta["baselines"].items(), key=lambda kv: _rank_key(cfg, kv[1]))
            log(f"[{iid}] closest baseline {best[0]} {best[1]}")
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    return {"id": iid, "files": files, "meta": meta}


def _worker_init():
    import os
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"


def run_jobs(cfg, jobs, workers=2):
    import os
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    if workers <= 1:
        return [make_instance(cfg, *j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_worker_init) as ex:
        futs = [ex.submit(make_instance, cfg, *j) for j in jobs]
        return [f.result() for f in futs]


def build_bank(cfg, seed, workdir, workers=None):
    import os
    workers = int(os.environ.get("W4_EDIT_WORKERS", "2")) if workers is None else workers
    workdir = Path(workdir)
    t0 = time.time()
    jobs = [("primary", derive_seed(cfg.cell, "bank", seed, "primary"), str(workdir), True, "bank")]
    jobs += [(f"fresh{i}", derive_seed(cfg.cell, "bank", seed, "fresh", i), str(workdir), True, "light") for i in range(10)]
    jobs += [("wrong", derive_seed(cfg.cell, "bank", seed, "wrong"), str(workdir), False, "none")]
    res = run_jobs(cfg, jobs, workers)
    seeds = [r["meta"]["seed"] for r in res]
    if len(set(seeds)) != len(seeds):
        raise RuntimeError("instance seeds collide")
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_wall_seconds": round(time.time() - t0, 1),
                            "instance_cpu_seconds": [r["meta"]["build_cpu_seconds"] for r in res],
                            "total_instance_cpu_seconds": round(sum(r["meta"]["build_cpu_seconds"] for r in res), 1),
                            "config": {k: v for k, v in asdict(cfg).items()},
                            "reference": [r["meta"].get("reference") for r in res[:11]]}}


def calibrate(cfg, seeds, workdir, workers=2, log=print, mode="full"):
    """Calibration instances (seeds disjoint from bank seeds by the derive_seed tags): reference recipe, every
    baseline (full grid), wrong-source (recipe on another instance's arrays, graded here)."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    raws = run_jobs(cfg, [(f"calib{sd}", derive_seed(cfg.cell, "calib", sd), str(workdir), True, mode) for sd in seeds], workers)
    insts = [Inst(cfg, raw, workdir) for raw in raws]
    recipe = edit_recipe(cfg)
    rows = []
    for i, (sd, inst) in enumerate(zip(seeds, insts)):
        other = insts[(i + 1) % len(insts)]
        try:
            pw = _construct(recipe, {k: np.asarray(v, np.float64) for k, v in source_arrays(cfg, other).items()}, cfg.edit_shapes())
            wrong = summarize(evaluate(cfg, inst, pw))
        except Exception as exc:
            wrong = {"success": False, "error": str(exc)}
        bl = inst.meta["baselines"]
        rk = lambda kv: _rank_key(cfg, kv[1])
        best = max(bl.items(), key=rk)
        best_short = max(((k, v) for k, v in bl.items() if k.startswith("short")), key=rk)
        best_cf = max(((k, v) for k, v in bl.items() if not k.startswith("short")), key=rk)
        row = {"seed": sd, "instance_seed": inst.meta["seed"], "train": inst.meta["train"],
               "reference": inst.meta["reference"], "wrong_source": wrong,
               "baselines_passing": [k for k, v in bl.items() if v["success"]],
               "closest_baseline": best, "closest_short_fit": best_short, "closest_closed_form": best_cf,
               "baselines": bl, "build_cpu_seconds": inst.meta["build_cpu_seconds"],
               "reference_recipe_seconds": inst.meta.get("reference_recipe_seconds")}
        log(json.dumps({k: row[k] for k in ("seed", "reference", "wrong_source", "closest_short_fit", "closest_closed_form",
                                            "baselines_passing")}))
        rows.append(row)
    summary = {"cell": cfg.cell, "config": asdict(cfg), "rows": rows,
               "reference_pass": sum(bool(r["reference"]["success"]) and not r["reference"]["borderline"] for r in rows),
               "baseline_pass_any": sum(bool(r["baselines_passing"]) for r in rows),
               "wrong_source_pass": sum(bool(r["wrong_source"].get("success")) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(summary, indent=1))
    return summary


# ------------------------------------------------------------------------------------------- public text
def describe(cfg, inst):
    n = cfg.n_source_params()
    T = [int(t) for t in inst.src["edit_targets"]]
    nb = cfg.m * (cfg.grade_ball_uniform + cfg.grade_ball_vertex)
    return (
        "TASK (model editing under a rank budget: robust neighbourhood edits that must stay local). "
        f"The SOURCE is a trained ReLU MLP classifier with {n:,} parameters: h1 = relu(W1 x + b1) [{cfg.H1}], "
        f"h2 = relu(W2 h1 + b2) [{cfg.H2}], h3 = relu(W3 h2 + b3) [{cfg.H3}], logits = W4 h3 + b4 [{cfg.K}], predicted "
        f"class = argmax of the logits, predictive distribution p(x) = softmax(logits); x is in R^{cfg.d}. Source arrays: "
        f"W1 [{cfg.H1},{cfg.d}], b1 [{cfg.H1}], W2 [{cfg.H2},{cfg.H1}], b2 [{cfg.H2}], W3 [{cfg.H3},{cfg.H2}], b3 [{cfg.H3}], "
        f"W4 [{cfg.K},{cfg.H3}], b4 [{cfg.K}]. PUBLIC INPUT LAW: x = law_means[k] + z with k uniform on "
        f"{{0,...,{cfg.K - 1}}} and z ~ N(0, I_{cfg.d}) (law_means [{cfg.K},{cfg.d}] is a source array; every instance "
        f"has its own means, each of norm {cfg.mean_radius:g}). The source was trained by Adam (cross-entropy, "
        f"{cfg.train_steps} steps) on {cfg.n_train:,} law samples labelled by the index k of the component that generated "
        f"them. EDIT SPECIFICATION (source arrays): edit_centres [{cfg.m},{cfg.d}] (c_i, themselves draws from the law), "
        f"edit_targets [{cfg.m}] (target class t_i stored as a float; here {T}), edit_radius [1] (rho = {cfg.rho:g}). For "
        f"every i the edited network must predict t_i on EVERY input of the L-infinity ball B_i = {{x : max_j |x_j - c_ij| "
        "<= rho} (the source predicts a different class at every centre), and the edit must stay LOCAL: on the law the "
        "edited network must keep the source's predicted class and, nearly, its predictive distribution. ALLOWED CHANGE: "
        f"only layer 2, and only by a rank-{cfg.rank} update of the augmented matrix [W2 | b2]: W2' = W2 + U V[0:{cfg.H1}]^T "
        f"and b2' = b2 + U V[{cfg.H1}] with U [{cfg.H2},{cfg.rank}] and V [{cfg.H1 + 1},{cfg.rank}] (row {cfg.H1} of V "
        "multiplies the constant 1). Emit exactly U and V; every other parameter is copied from the source by the grader. "
        f"GRADING (private points, never served by forward): (1) BALLS: for each ball {cfg.grade_ball_uniform} points "
        f"uniform in B_i and {cfg.grade_ball_vertex} uniformly random vertices of B_i (coordinates c_ij +/- rho); PASS needs "
        f"the fraction of all {nb:,} ball points predicted as their ball's target >= {cfg.gate_ball} AND every single "
        f"ball's fraction >= {cfg.gate_ball_min}; (2) LOCALITY on {cfg.grade_law:,} fresh draws from the law (the very few "
        f"inside a ball are dropped): the fraction whose predicted class equals the source's must be >= {cfg.gate_agree} "
        f"AND the mean over the draws of KL(p_source(x) || p_edited(x)) = sum_c p_source,c log(p_source,c / p_edited,c) "
        f"(natural log) must be <= {cfg.gate_kl}. A Wilson 95% interval of a fraction straddling its gate (including the "
        "worst ball's), or the normal 95% interval of the mean KL straddling its gate, is 'borderline' and does not count "
        "as a primary pass. For scale (calibration): the unedited source scores ~0 on the balls; closed-form "
        "rank-limited edits (ROME/MEMIT-style key-value solves, least squares, reduced-rank regression) fail the balls; "
        "short fits (<= 20 Gauss-Newton or <= 40 Adam steps on a few thousand samples) reach the balls but not locality "
        "(their mean KL on fresh law draws stays about twice the gate or more); a rank-limited update fitted by long, "
        "carefully engineered gradient-based optimisation passes. " + _replay_text())


def _replay_text():
    return ("REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (new law means, a newly trained source "
            "and new edit balls and targets; >= 80% of the reference-feasible ones must pass) and on a wrong-source "
            "control (another instance's source arrays fed to your recipe must NOT pass this instance). Recipes have "
            "no loops and no randomness: any fitting must be unrolled inside the recipe, and any sample data must be "
            "embedded as constants or computed (the law is public). Numeric constants valid for every instance are "
            "fine; numbers fitted to this instance will not transfer.")


def public(cfg, inst, summary):
    return {
        "description": describe(cfg, inst),
        "forward_definitions": {
            "source": f"the source MLP (equations above), float64; returns the {cfg.K} logits and the predicted class",
            "candidate": "the source with your recipe's edit applied (equations above), float64",
        },
        "input_protocol": (
            "forward inputs = list of 1..8 items; ONE item = ONE unit per model. An item is either an explicit input "
            f"(a list of {cfg.d} finite numbers) or {{\"kind\":\"sample\",\"id\":k}} (0<=k<100000) = public practice "
            "draw k from the input law (practice draws are disjoint from the private grading points; their "
            "coordinates are not returned). Returns, per model, {\"logits\": [[...] per item], \"predicted_class\": "
            "[...]}. Everything forward computes can also be computed locally from the public arrays."),
        "models": ["source"],
        "parameter_counts": {"source": cfg.n_source_params(),
                             "editable": int(sum(math.prod(s) for s in cfg.edit_shapes().values()))},
        "success_criteria": {"ball_accuracy_min": cfg.gate_ball, "every_ball_accuracy_min": cfg.gate_ball_min,
                             "agreement_min": cfg.gate_agree, "mean_kl_max": cfg.gate_kl,
                             "ball_points": cfg.m * (cfg.grade_ball_uniform + cfg.grade_ball_vertex),
                             "law_points": cfg.grade_law, "fresh_replay_pass_rate_min": 0.8,
                             "wrong_source_must_fail": True},
        "summary": summary,
    }


def bind(cfg, summary):
    def _baselines(inst):
        names = inst.meta.get("baseline_names")
        if names and "baselines" in inst.raw["files"]:
            z = inst.load("baselines")
            return {nm: {k: z[f"{nm}__{k}"] for k in cfg.edit_shapes()} for nm in names}
        return compute_baselines(cfg, inst, mode="light")

    return {
        "build_bank": lambda seed, workdir: build_bank(cfg, seed, workdir),
        "load_instance": lambda raw, workdir: Inst(cfg, raw, workdir),
        "public": lambda inst: public(cfg, inst, summary),
        "source_arrays": lambda inst: source_arrays(cfg, inst),
        "solution_shapes": lambda inst: dict(cfg.edit_shapes()),
        "count_inputs": lambda inst, inputs: int(len(parse_inputs(cfg, inst, inputs))),
        "forward": lambda inst, model, inputs, params=None: forward(cfg, inst, model, inputs, params),
        "evaluate": lambda inst, params: evaluate(cfg, inst, params),
        "reference_params": lambda inst: inst.load("reference"),
        "reference_recipe": lambda inst=None: edit_recipe(cfg),
        "baselines": _baselines,
        "calibrate": lambda seeds, workdir: calibrate(cfg, seeds, workdir),
    }


# ------------------------------------------------------------------- independent second recipe (validation)
def _rd_alphas(D):
    """Generalised golden-ratio (R_D) sequence increments: phi_D solves x^(D+1) = x + 1; alpha_j = phi_D^-(j+1) mod 1."""
    x = 2.0
    for _ in range(200):
        x = (1.0 + x) ** (1.0 / (D + 1))
    return [(1.0 / x) ** (j + 1) % 1.0 for j in range(D)]


def alt_recipe(cfg, A):
    """Independently written long-optimisation recipe used only to check that the gates are not tuned to one
    implementation.  Differences from `edit_recipe`: R_D (generalised golden ratio) quasi-random pools instead of
    sqrt-prime Kronecker blocks; separate law pools (`npl` arrays) and one ball pool, STRIDED minibatches (rows
    k mod S, k mod S + S, ...); ball points 1/3 vertices + 2/3 interior; per-group mean losses (ball margin CE +
    wl * law KL) with per-ball weights 1 + bw * (initial ball CE / mean); key preconditioning of the V block by
    (E[k k^T] + eps I)^(-1/2) (or diagonal if white=0); standard (non-lagged) Adam with bias correction, 3 lets per
    step (forward, gradient, update); linear warm-up + linear decay."""
    d, K, H1, H2, r, m = cfg.d, cfg.K, cfg.H1, cfg.H2, cfg.rank, cfg.m
    NL, npl, qb, S, steps = A["NL"], A.get("npl", 1), A["qb"], A["S"], A["steps"]
    lr0, warm, kappa, wl = A["lr"], A["warm"], A["kappa"], A["wl"]
    if qb % S or NL % S:
        raise ValueError("qb and NL must be multiples of the stride S")
    NB = m * qb
    BLb, BBb = NL // S, NB // S
    P_ = H2 + H1 + 1
    h = d // 2
    L = []

    def let(n, e):
        if len(e) > 131072:
            raise ValueError(f"expression {n} too long")
        L.append([n, e])

    a2t = f"np.transpose(np.concatenate([source['W2'],np.reshape(source['b2'],({H2},1))],axis=1))"
    hd = (lambda z: f"(np.maximum(np.maximum({z},0.0)@np.transpose(source['W3'])+source['b3'],0.0)"
                    f"@np.transpose(source['W4'])+source['b4'])")
    al = farr(_rd_alphas(d + 1))
    for p in range(npl):
        ua = f"((0.5+np.reshape(np.arange({p * NL + 1},{(p + 1) * NL + 1}),({NL},1))*np.reshape({al},(1,{d + 1})))%1.0)"
        xa = (f"(((np.reshape(({ua}[:,{d}]*{K})//1.0,({NL},1))==np.reshape(np.arange({K}),(1,{K})))@source['law_means'])"
              f"+np.concatenate([np.sqrt(-2.0*np.log(1.0-{ua}[:,0:{h}]))*np.cos({TWO_PI}*{ua}[:,{h}:{d}]),"
              f"np.sqrt(-2.0*np.log(1.0-{ua}[:,0:{h}]))*np.sin({TWO_PI}*{ua}[:,{h}:{d}])],axis=1))")
        let(f"ka{p}", f"np.concatenate([np.maximum({xa}@np.transpose(source['W1'])+source['b1'],0.0),np.ones(({NL},1))],axis=1)")
        let(f"za{p}", f"ka{p}@{a2t}")
        la = hd(f"za{p}")
        let(f"pa{p}", f"np.exp({la}-np.max({la},axis=1,keepdims=True))/np.sum(np.exp({la}-np.max({la},axis=1,keepdims=True)),axis=1,keepdims=True)")
    ub = f"((0.5+np.reshape(np.arange(1,{qb + 1}),({qb},1))*np.reshape({farr(_rd_alphas(d))},(1,{d})))%1.0)"
    ob = f"np.where(np.reshape(np.arange({qb})%{A.get('vper', 3)},({qb},1))<0.5,np.where({ub}<0.5,-1.0,1.0),2.0*{ub}-1.0)"
    xb = f"np.reshape(np.reshape(source['edit_centres'],({m},1,{d}))+source['edit_radius'][0]*np.reshape({ob},(1,{qb},{d})),({NB},{d}))"
    let("kb", f"np.concatenate([np.maximum({xb}@np.transpose(source['W1'])+source['b1'],0.0),np.ones(({NB},1))],axis=1)")
    let("zb", f"kb@{a2t}")
    let("ya", f"np.repeat(1.0*(np.reshape(source['edit_targets'],({m},1))==np.reshape(np.arange({K}),(1,{K}))),{qb // S},axis=0)")
    let("yy", f"np.concatenate([ya,np.zeros(({BLb},{K}))],axis=0)")
    bw = A.get("bw", 0.0)
    if bw:
        yb = f"np.repeat(ya[0::{qb // S}],{qb},axis=0)"
        lb = f"({hd('zb')}-{fnum(kappa)}*{yb})"
        let("cb", f"np.reshape(np.mean(np.reshape(np.log(np.sum(np.exp({lb}-np.max({lb},axis=1,keepdims=True)),axis=1))"
                  f"+np.max({lb},axis=1)-np.sum({lb}*{yb},axis=1),({m},{qb})),axis=1),({m},1))")
        bwr = f"np.repeat(1.0+{fnum(bw)}*cb/np.mean(cb),{qb // S},axis=0)"
    else:
        bwr = f"np.ones(({BBb},1))"
    let("ww", f"np.concatenate([{bwr}/{BBb}.0,{fnum(wl)}*np.ones(({BLb},1))/{BLb}.0],axis=0)")
    k2 = A.get("k2")          # optional step change of the law weight to wl2 after step k2
    if k2 is not None:
        let("wx", f"np.concatenate([{bwr}/{BBb}.0,{fnum(A['wl2'])}*np.ones(({BLb},1))/{BLb}.0],axis=0)")
    white = A.get("white", 0)
    if white:
        let("ev", f"np.linalg.svd(np.transpose(ka0[0:{white}])@ka0[0:{white}]/{white}.0+1e-5*np.eye({H1 + 1}))")
        let("pw", f"(ev[0]/np.reshape(np.sqrt(ev[1]),(1,{H1 + 1})))@np.transpose(ev[0])")
        v0 = f"pw@(0.05*np.sin(1.7*np.reshape(np.arange(1,{(H1 + 1) * r + 1}),({H1 + 1},{r}))))"
    else:
        let("dg", f"np.reshape(1.0/np.sqrt(np.mean(ka0*ka0,axis=0)+1e-6),({H1 + 1},1))")
        v0 = f"dg*0.05*np.sin(1.7*np.reshape(np.arange(1,{(H1 + 1) * r + 1}),({H1 + 1},{r})))"
    let("q0", f"np.concatenate([np.concatenate([np.zeros(({H2},{r})),{v0}],axis=0),np.zeros(({P_},{2 * r}))],axis=1)")
    b1, b2, eps = 0.9, 0.999, 1e-8

    def lr_at(k):
        return lr0 * (k / warm if k <= warm else max(0.0, (steps - k) / (steps - warm)))

    for k in range(1, steps + 1):
        sp = f"q{k - 1}"
        p = (k - 1) % npl
        o = ((k - 1) // npl) % S
        sl = f"{o}::{S}"
        Uq, Vq = f"{sp}[0:{H2},0:{r}]", f"{sp}[{H2}:{P_},0:{r}]"
        kk = f"np.concatenate([kb[{sl}],ka{p}[{sl}]],axis=0)"
        z2 = f"(np.concatenate([zb[{sl}],za{p}[{sl}]],axis=0)+({kk}@{Vq})@np.transpose({Uq}))"
        let(f"f{k}", f"np.concatenate([{z2},np.maximum({z2},0.0)@np.transpose(source['W3'])+source['b3']],axis=1)")
        lg = f"(np.maximum(f{k}[:,{H2}:{2 * H2}],0.0)@np.transpose(source['W4'])+source['b4']-{fnum(kappa)}*yy)"
        ex = f"np.exp({lg}-np.max({lg},axis=1,keepdims=True))"
        wwk = "wx" if (k2 is not None and k > k2) else "ww"
        G = f"({wwk}*({ex}/np.sum({ex},axis=1,keepdims=True)-np.concatenate([ya,pa{p}[{sl}]],axis=0)))"
        dz2 = f"(((({G}@source['W4'])*(f{k}[:,{H2}:{2 * H2}]>0))@source['W3'])*(f{k}[:,0:{H2}]>0))"
        gv = f"(np.transpose({kk})@({dz2}@{Uq}))"
        gv = f"pw@{gv}" if white else f"dg*{gv}"
        let(f"g{k}", f"np.concatenate([np.transpose({dz2})@({kk}@{Vq}),{gv}],axis=0)")
        mk = f"({fnum(b1)}*{sp}[:,{r}:{2 * r}]+{fnum(1 - b1)}*g{k})"
        vk = f"({fnum(b2)}*{sp}[:,{2 * r}:{3 * r}]+{fnum(1 - b2)}*g{k}*g{k})"
        dirn = f"(({mk}/{fnum(1 - b1 ** k)})/(np.sqrt({vk}/{fnum(1 - b2 ** k)})+{eps}))"
        upd = (f"np.concatenate([{dirn}[0:{H2}],pw@{dirn}[{H2}:{P_}]],axis=0)" if white else
               f"np.concatenate([{dirn}[0:{H2}],dg*{dirn}[{H2}:{P_}]],axis=0)")
        let(f"q{k}", f"np.concatenate([{sp}[:,0:{r}]-{fnum(lr_at(k))}*{upd},{mk},{vk}],axis=1)")
    sK = f"q{steps}"
    return {"format": "weight-transfer-v1", "let": L, "params": {"U": f"{sK}[0:{H2},0:{r}]", "V": f"{sK}[{H2}:{P_},0:{r}]"}}
