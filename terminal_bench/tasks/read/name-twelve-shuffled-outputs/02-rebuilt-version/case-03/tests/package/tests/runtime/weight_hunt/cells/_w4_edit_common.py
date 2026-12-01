"""Shared machinery for the WEB round-4 EDIT cells (w4_edit_neighborhood, w4_edit_region).

Public generative law (the same family for both cells): an equal-weight mixture of K isotropic unit-variance
Gaussians in R^d whose means are public source arrays (`law_means`, re-drawn for every instance).  The source is a
ReLU MLP d->H1->H2->H3->K trained by Adam (cross-entropy) on law samples labelled by their mixture component.

Cell kinds
  "ball"   (w4_edit_neighborhood): m public edit centres with target classes; the edited network must output the
           target on every input of the L-infinity ball of radius rho around each centre and agree with the
           original on the law; the ONLY allowed change is a rank-r update of the augmented layer-2 matrix
           [W2 | b2]:  W2' = W2 + U V[:H1]^T, b2' = b2 + U V[H1]   (recipe emits U [H2,r], V [H1+1,r]).
  "region" (w4_edit_region): a public half-space {x : a.x >= beta} of input space; the edited network must output
           the new class on the law inside it and agree with the original outside it (a band around the boundary
           hyperplane is not graded); the only allowed change is the same kind of rank-r layer-2 update.

Every function the oracle/grader runs (evaluate, forward, public, source_arrays, reference_params, baselines from
cache) is NumPy-only; torch is imported lazily when banks are built.  The REFERENCE is a reusable recipe in the
weight-transfer-v1 language (`reference_recipe`), whose output is cached in the bank (`reference_params`).
Not a cell module itself (leading underscore: skipped by cells.discover()).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, replace
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

NET_NAMES = ["W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4"]
PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103,
          107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227,
          229, 233, 239, 241, 251]
TWO_PI = "6.283185307179586"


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


def nearest_mean(X, means):
    return np.argmax(X @ means.T - 0.5 * (means ** 2).sum(1), axis=1)


# --------------------------------------------------------------------------------------------- network
def mlp_logits(net, X, chunk=8192, U=None, V=None, W1=None, b1=None):
    """float64 forward of the MLP; optional rank-r layer-2 edit (U,V) or replacement first layer (W1,b1)."""
    X = np.asarray(X, dtype=np.float64)
    W1 = net["W1"] if W1 is None else W1
    b1 = net["b1"] if b1 is None else b1
    out = np.empty((X.shape[0], net["W4"].shape[0]))
    for s in range(0, X.shape[0], chunk):
        x = X[s:s + chunk]
        h1 = np.maximum(x @ W1.T + b1, 0.0)
        z2 = h1 @ net["W2"].T + net["b2"]
        if U is not None:
            z2 = z2 + (h1 @ V[:-1] + V[-1]) @ U.T
        h3 = np.maximum(np.maximum(z2, 0.0) @ net["W3"].T + net["b3"], 0.0)
        out[s:s + chunk] = h3 @ net["W4"].T + net["b4"]
    return out


def logits_cached(net, X, z2b, U, V, chunk=8192):
    """Same result as mlp_logits(net, X, U=U, V=V) given z2b = unedited layer-2 pre-activations of X."""
    out = np.empty((X.shape[0], net["W4"].shape[0]))
    for s in range(0, X.shape[0], chunk):
        h1 = np.maximum(X[s:s + chunk] @ net["W1"].T + net["b1"], 0.0)
        z2 = z2b[s:s + chunk] + (h1 @ V[:-1] + V[-1]) @ U.T
        h3 = np.maximum(np.maximum(z2, 0.0) @ net["W3"].T + net["b3"], 0.0)
        out[s:s + chunk] = h3 @ net["W4"].T + net["b4"]
    return out


def predict(net, X, **kw):
    return np.argmax(mlp_logits(net, X, **kw), axis=1)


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
    """Adam/cross-entropy training of the source MLP on law samples labelled by the nearest mean."""
    torch = _torch(cfg.torch_threads)
    means = make_means(derive_seed(cfg.cell, "means", seed), cfg.K, cfg.d, cfg.mean_radius)
    rng = np.random.default_rng(derive_seed(cfg.cell, "train-data", seed))
    k = rng.integers(0, cfg.K, cfg.n_train)
    X = means[k] + rng.standard_normal((cfg.n_train, cfg.d))
    y = k if cfg.labels == "component" else nearest_mean(X, means)
    torch.manual_seed(derive_seed(cfg.cell, "train-init", seed))
    nn = torch.nn
    net = nn.Sequential(nn.Linear(cfg.d, cfg.H1), nn.ReLU(), nn.Linear(cfg.H1, cfg.H2), nn.ReLU(),
                        nn.Linear(cfg.H2, cfg.H3), nn.ReLU(), nn.Linear(cfg.H3, cfg.K))
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y)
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
    lin = [m for m in net if isinstance(m, nn.Linear)]
    P = {}
    for i, m in enumerate(lin):
        P[f"W{i + 1}"] = m.weight.detach().numpy().astype(np.float64)
        P[f"b{i + 1}"] = m.bias.detach().numpy().astype(np.float64)
    te = sample_law(np.random.default_rng(derive_seed(cfg.cell, "train-test", seed)), means, 20000)
    acc = float((predict(P, te) == nearest_mean(te, means)).mean())
    return P, means, {"test_accuracy_vs_nearest_mean": round(acc, 5), "final_train_loss": round(float(loss.item()), 5)}


# ------------------------------------------------------------------------------------------------ configs
@dataclass(frozen=True)
class Config:
    cell: str
    kind: str                      # "ball" | "region"
    d: int = 10
    K: int = 6
    H1: int = 512
    H2: int = 64
    H3: int = 64
    mean_radius: float = 3.0
    n_train: int = 40000
    train_steps: int = 3000
    train_bs: int = 256
    train_lr: float = 2e-3
    torch_threads: int = 2
    labels: str = "component"      # training labels: mixture component ("component") or nearest mean
    # ball cell
    m: int = 16
    rank: int = 4
    rho: float = 0.2
    sep: float = 4.0               # centres pairwise L-inf distance > sep*rho
    grade_ball_uniform: int = 128
    grade_ball_vertex: int = 128
    gate_ball: float = 0.99
    gate_ball_min: float = 0.95
    # region cell
    region_mass: float = 0.15
    region_faces: int = 2
    band: float = 0.05
    gate_in: float = 0.95
    # common
    grade_law: int = 40000
    gate_pres: float = 0.98
    ref: dict = field(default_factory=dict)
    timeout_note: str = ""

    def edit_shapes(self):
        return {"U": (self.H2, self.rank), "V": (self.H1 + 1, self.rank)}

    def n_source_params(self):
        return (self.d * self.H1 + self.H1 + self.H1 * self.H2 + self.H2 + self.H2 * self.H3 + self.H3
                + self.H3 * self.K + self.K)


# ------------------------------------------------------------------------------------------- edit specs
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


def region_spec(cfg, P, means, seed):
    """Wedge S = {x : A x >= c} (intersection of `region_faces` half-spaces; normals at ~120 degrees, equal law
    quantiles) holding ~region_mass of the law; the new class t is rare inside S (<= 10% of the source's
    predictions there) and S cuts across >= 2 classes with > 10% each."""
    rng = np.random.default_rng(derive_seed(cfg.cell, "region", seed))
    F = cfg.region_faces
    for _ in range(200):
        a = rng.standard_normal(cfg.d)
        a /= np.linalg.norm(a)
        A = [a]
        if F == 2:
            b = rng.standard_normal(cfg.d)
            b -= (b @ a) * a
            b /= np.linalg.norm(b)
            A.append(-0.5 * a + math.sqrt(0.75) * b)
        A = np.array(A)
        X = sample_law(rng, means, 100000)
        Sx = X @ A.T
        lo, hi = 0.0, 1.0
        for _ in range(40):
            qq = 0.5 * (lo + hi)
            c = np.quantile(Sx, 1.0 - qq, axis=0)
            frac = np.mean(np.all(Sx >= c, axis=1))
            lo, hi = (qq, hi) if frac < cfg.region_mass else (lo, qq)
        inside = np.all(Sx >= c, axis=1)
        pred = predict(P, X[inside])
        fr = np.bincount(pred, minlength=cfg.K) / max(len(pred), 1)
        cands = [k for k in range(cfg.K) if fr[k] <= 0.10]
        if cands and (fr > 0.10).sum() >= 2:
            t = int(rng.choice(cands))
            return {"region_normals": A, "region_offsets": np.asarray(c, dtype=np.float64),
                    "region_target": np.array([float(t)])}
    raise RuntimeError("no admissible region")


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


def region_grade(cfg, spec, means, P, seed):
    rng = np.random.default_rng(derive_seed(cfg.cell, "grade", seed))
    XL = sample_law(rng, means, cfg.grade_law).astype(np.float32)
    X64 = XL.astype(np.float64)
    dist = np.max(spec["region_offsets"][None, :] - X64 @ spec["region_normals"].T, axis=1)   # < 0 inside
    yL = predict(P, X64)
    return {"XL": XL, "yL": yL.astype(np.int64), "dist": dist}


# ----------------------------------------------------------------------------------------- reference recipe
def edit_recipe(cfg):
    """Reusable reference recipe (reads only source[...] and instance-independent constants).

    Pool: quasi-random (Kronecker) law draws -> Box-Muller -> mixture via source['law_means'] (+ for the ball cell,
    Kronecker offsets inside/at the vertices of every ball).  Rows to EDIT get a margin cross-entropy towards the
    target (focal re-weighting of failing rows), rows to PRESERVE get KL(source || edited).  Keys [h1, 1] are
    whitened (SVD of their second moment).  Optimiser: `steps` unrolled minibatch steps of Adam (moments updated
    with the current gradient, parameters with the previous step's moments), cosine learning rate.  Two lets per
    step: a_k = [z2, z3, softmax] of the batch, s_k = new optimiser state."""
    R_ = cfg.ref
    d, K, H1, H2, r = cfg.d, cfg.K, cfg.H1, cfg.H2, cfg.rank
    S, steps, lr0, kappa, wl, foc = R_["S"], R_["steps"], R_["lr"], R_["kappa"], R_["wl"], R_["focal"]
    b1, b2, eps = 0.9, 0.999, 1e-8
    h = d // 2
    P_ = H2 + H1 + 1
    L = []

    def let(n, e):
        if len(e) > 131072:
            raise ValueError(f"expression {n} too long")
        L.append([n, e])

    def law_rows(name, n, offset):
        let(f"u{name}", f"(np.reshape(np.arange(1,{n + 1}),({n},1))*np.reshape({farr(kron_alphas(offset, d + 1))},(1,{d + 1})))%1.0")
        let(f"r{name}", f"np.sqrt(-2.0*np.log(1.0-u{name}[:,0:{h}]))")
        let(f"x{name}", f"((np.reshape((u{name}[:,{d}]*{K})//1.0,({n},1))==np.reshape(np.arange({K}),(1,{K})))@source['law_means'])"
                        f"+np.concatenate([r{name}*np.cos({TWO_PI}*u{name}[:,{h}:{2 * h}]),r{name}*np.sin({TWO_PI}*u{name}[:,{h}:{2 * h}])],axis=1)")

    if cfg.kind == "ball":
        m, q, BL = cfg.m, R_["q"], R_["BL"]
        BB = m * q
        B = BB + BL
        NL, NO, NP = S * BL, S * q, S * B
        law_rows("l", NL, 0)
        let("ub", f"(np.reshape(np.arange(1,{NO + 1}),({NO},1))*np.reshape({farr(kron_alphas(d + 1, d))},(1,{d})))%1.0")
        let("ob", f"np.where(np.reshape(np.arange({NO})%2,({NO},1))<0.5,2.0*ub-1.0,np.where(ub<0.5,-1.0,1.0))")
        let("xb", f"np.reshape(np.reshape(source['edit_centres'],(1,{m},1,{d}))+np.reshape(source['edit_radius'],(1,1,1,1))"
                  f"*np.reshape(ob,({S},1,{q},{d})),({S},{BB},{d}))")
        let("px", f"np.reshape(np.concatenate([xb,np.reshape(xl,({S},{BL},{d}))],axis=1),({NP},{d}))")
        let("yt", f"np.reshape(np.concatenate([np.reshape(np.tile(np.reshape(1.0*(np.reshape(source['edit_targets'],({m},1))"
                  f"==np.reshape(np.arange({K}),(1,{K}))),(1,{m},1,{K})),({S},1,{q},1)),({S},{BB},{K})),np.zeros(({S},{BL},{K}))],axis=1),({NP},{K}))")
        let("mb", f"np.reshape(1.0*(np.arange({NP})%{B}<{BB}),({NP},1))")
        let("mo", "1.0-mb")
        white_rows = f"np.reshape(np.reshape(kp,({S},{B},{H1 + 1}))[:,{BB}:{B},:],({NL},{H1 + 1}))[0:{R_['nwhite']}]"
    else:
        B = R_["B"]
        NP = S * B
        law_rows("l", NP, 0)
        let("px", "xl")
        let("sd", f"np.min(px@np.transpose(source['region_normals'])-np.reshape(source['region_offsets'],(1,{cfg.region_faces})),axis=1,keepdims=True)")
        let("mb", f"1.0*(sd>={fnum(R_['tband'])})")
        let("mo", f"1.0*(sd<=-{fnum(R_['tband'])})")
        let("yt", f"mb*(np.reshape(np.arange({K}),(1,{K}))==source['region_target'])")
        white_rows = f"kp[0:{R_['nwhite']}]"
    let("kp", f"np.concatenate([np.maximum(px@np.transpose(source['W1'])+source['b1'],0.0),np.ones(({NP},1))],axis=1)")
    let("zp", f"kp@np.transpose(np.concatenate([source['W2'],np.reshape(source['b2'],({H2},1))],axis=1))")
    let("lp", f"np.maximum(np.maximum(zp,0.0)@np.transpose(source['W3'])+source['b3'],0.0)@np.transpose(source['W4'])+source['b4']")
    let("lm", "np.max(lp,axis=1,keepdims=True)")
    let("ep", "np.exp(lp-lm)")
    let("tp", "mb*yt+mo*ep/np.sum(ep,axis=1,keepdims=True)")
    let("wv", f"({fnum(R_.get('we', 1.0))}*mb+{fnum(wl)}*mo)/{B}.0")
    nw = R_["nwhite"]
    let("kw", white_rows)
    let("sw", f"np.linalg.svd(np.transpose(kw)@kw/{nw}.0)")
    let("mi", f"(sw[0]*np.reshape(1.0/np.sqrt(sw[1]+{fnum(R_['wreg'])}*sw[1][0]),(1,{H1 + 1})))@np.transpose(sw[0])")
    let("v0", f"{fnum(R_['init'])}*(2.0*((np.reshape(np.arange(1,{(H1 + 1) * r + 1}),({H1 + 1},{r}))*{fnum(math.sqrt(229) % 1.0)})%1.0)-1.0)")
    let("s0", f"np.concatenate([np.concatenate([np.zeros(({H2},{r})),mi@v0],axis=0),np.zeros(({P_},{2 * r}))],axis=1)")
    e2 = farr([1.0] * r + [2.0] * r)
    cb = farr([b1] * r + [b2] * r)
    cd = farr([1 - b1] * r + [1 - b2] * r)

    def lr_at(k):
        return lr0 * 0.5 * (1 + math.cos(math.pi * k / (steps + 1)))

    def direction(sname, t):
        c1 = 1 - b1 ** t if t > 0 else 1.0
        c2 = 1 - b2 ** t if t > 0 else 1.0
        return f"(({sname}[:,{r}:{2 * r}]/{fnum(c1)})/(np.sqrt({sname}[:,{2 * r}:{3 * r}]/{fnum(c2)})+{eps}))"

    for k in range(1, steps + 1):
        sp = f"s{k - 1}"
        j = (k - 1) % S
        R = f"{j * B}:{(j + 1) * B}"
        U = f"{sp}[0:{H2},0:{r}]"
        Vk = f"{sp}[{H2}:{P_},0:{r}]"
        z2 = f"(zp[{R}]+(kp[{R}]@{Vk})@np.transpose({U}))"
        z3 = f"(np.maximum({z2},0.0)@np.transpose(source['W3'])+source['b3'])"
        x = f"(np.maximum({z3},0.0)@np.transpose(source['W4'])+source['b4']-{fnum(kappa)}*yt[{R}]-lm[{R}])"
        ex = f"np.exp(np.clip({x},-300.0,300.0))"
        let(f"a{k}", f"np.concatenate([{z2},{z3},{ex}/np.sum({ex},axis=1,keepdims=True)],axis=1)")
        pk = f"a{k}[:,{2 * H2}:{2 * H2 + K}]"
        if R_.get("wl_end") is not None and k > R_["wl_from"]:
            wlk = wl + (R_["wl_end"] - wl) * min(1.0, (k - R_["wl_from"]) / max(steps - R_["wl_from"], 1))
            wrow = f"(({fnum(R_.get('we', 1.0))}*mb[{R}]+{fnum(wlk)}*mo[{R}])/{B}.0)"
        else:
            wrow = f"wv[{R}]"
        wexpr = f"({wrow}*(1.0+{fnum(foc)}*mb[{R}]*(1.0-np.sum({pk}*yt[{R}],axis=1,keepdims=True))))"
        G = f"({wexpr}*({pk}-tp[{R}]))"
        dz2 = f"(((({G}@source['W4'])*(a{k}[:,{H2}:{2 * H2}]>0))@source['W3'])*(a{k}[:,0:{H2}]>0))"
        g = f"np.concatenate([np.transpose({dz2})@(kp[{R}]@{Vk}),mi@(np.transpose(kp[{R}])@({dz2}@{U}))],axis=0)"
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


def edit_kwargs(cfg, p):
    return {"U": p["U"], "V": p["V"]}


def evaluate(cfg, inst, params):
    p = check_params(cfg, params)
    kw = edit_kwargs(cfg, p)
    g = inst.grade
    net = inst.net
    with np.errstate(all="ignore"):
        if cfg.kind == "ball":
            XB = g["XB"].astype(np.float64)
            m, n, d = XB.shape
            T = inst.src["edit_targets"].astype(np.int64)
            XBf = XB.reshape(-1, d)
            lb = logits_cached(net, XBf, inst.base("XB", XBf), kw["U"], kw["V"])
            if not np.all(np.isfinite(lb)):
                raise ValueError("candidate produced non-finite outputs")
            hit = (np.argmax(lb, 1).reshape(m, n) == T[:, None])
            k_in, n_in = int(hit.sum()), int(hit.size)
            per = hit.mean(1)
            gate_in = cfg.gate_ball
        else:
            XL = g["XL"].astype(np.float64)
            inside = g["dist"] <= -cfg.band
            t = int(inst.src["region_target"][0])
            li = logits_cached(net, XL[inside], inst.base("XL", XL)[inside], kw["U"], kw["V"])
            if not np.all(np.isfinite(li)):
                raise ValueError("candidate produced non-finite outputs")
            hit = np.argmax(li, 1) == t
            k_in, n_in = int(hit.sum()), int(hit.size)
            per = None
            gate_in = cfg.gate_in
        XLa = g["XL"].astype(np.float64)
        if cfg.kind == "ball":
            XL, yL, zb = XLa, g["yL"], inst.base("XL", XLa)
        else:
            outside = g["dist"] >= cfg.band
            XL, yL, zb = XLa[outside], g["yL"][outside], inst.base("XL", XLa)[outside]
        lo = logits_cached(net, XL, zb, kw["U"], kw["V"])
        if not np.all(np.isfinite(lo)):
            raise ValueError("candidate produced non-finite outputs")
        keep = np.argmax(lo, 1) == yL
    k_out, n_out = int(keep.sum()), int(keep.size)
    acc_in, acc_out = k_in / n_in, k_out / n_out
    ci_in, ci_out = wilson(k_in, n_in), wilson(k_out, n_out)
    ok = acc_in >= gate_in and acc_out >= cfg.gate_pres
    borderline = (ci_in[0] <= gate_in <= ci_in[1]) or (ci_out[0] <= cfg.gate_pres <= ci_out[1])
    res = {"valid": True}
    if cfg.kind == "ball":
        bmin = float(per.min())
        ok = ok and bmin >= cfg.gate_ball_min
        ci_min = wilson(int(round(bmin * hit.shape[1])), hit.shape[1])
        borderline = borderline or (ci_min[0] <= cfg.gate_ball_min <= ci_min[1])
        res.update({"ball_accuracy": acc_in, "ball_accuracy_ci95": ci_in, "min_ball_accuracy": bmin,
                    "per_ball_accuracy": [round(float(v), 4) for v in per], "n_ball_points": n_in,
                    "gate_ball": cfg.gate_ball, "gate_min_ball": cfg.gate_ball_min})
    else:
        res.update({"region_accuracy": acc_in, "region_accuracy_ci95": ci_in, "n_region_points": n_in,
                    "gate_region": cfg.gate_in, "band": cfg.band})
    ref_in = inst.meta.get("reference_metrics", {}).get("in", 1.0)
    ref_out = inst.meta.get("reference_metrics", {}).get("out", 1.0)
    s_in = acc_in / max(ref_in, 1e-9)
    s_out = (acc_out - 0.8) / max(ref_out - 0.8, 1e-9)
    res.update({"preservation": acc_out, "preservation_ci95": ci_out, "n_law_points": n_out,
                "gate_preservation": cfg.gate_pres, "success": bool(ok), "borderline": bool(borderline),
                "score": float(np.clip(min(s_in, s_out), 0.0, 1.0))})
    return res


# ------------------------------------------------------------------------------------------- instances
def spec_names(cfg):
    if cfg.kind == "ball":
        return ["edit_centres", "edit_targets", "edit_radius"]
    return ["region_normals", "region_offsets", "region_target"]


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

    @property
    def grade(self):
        if self._grade is None:
            z = np.load(self._d / self.raw["files"]["grade"])
            self._grade = {k: z[k] for k in z.files}
        return self._grade

    def base(self, key, X):
        """Cached unedited layer-2 pre-activations of grading points (identical arithmetic to mlp_logits)."""
        if not hasattr(self, "_base"):
            self._base = {}
        if key not in self._base:
            out = np.empty((X.shape[0], self.net["W2"].shape[0]))
            for s in range(0, X.shape[0], 8192):
                h1 = np.maximum(X[s:s + 8192] @ self.net["W1"].T + self.net["b1"], 0.0)
                out[s:s + 8192] = h1 @ self.net["W2"].T + self.net["b2"]
            self._base[key] = out
        return self._base[key]

    def load(self, key):
        z = np.load(self._d / self.raw["files"][key])
        return {k: z[k].astype(np.float64) for k in z.files}


def source_arrays(cfg, inst):
    return {k: inst.src[k].copy() for k in NET_NAMES + ["law_means"] + spec_names(cfg)}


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
        L = mlp_logits(inst.net, X, **edit_kwargs(cfg, check_params(cfg, params)))
    else:
        raise ValueError(f"unknown model {model}")
    with np.errstate(all="ignore"):
        out = [[float(round(v, 8)) if np.isfinite(v) else None for v in row] for row in L]
    return {"logits": out, "predicted_class": [int(np.argmax(r)) if np.all(np.isfinite(r)) else None for r in L]}


# ------------------------------------------------------------------------------------------- public text
def _arch_text(cfg):
    n = cfg.n_source_params()
    return (f"The SOURCE is a trained ReLU MLP classifier with {n:,} parameters: h1 = relu(W1 x + b1) [{cfg.H1}], "
            f"h2 = relu(W2 h1 + b2) [{cfg.H2}], h3 = relu(W3 h2 + b3) [{cfg.H3}], logits = W4 h3 + b4 [{cfg.K}], "
            f"predicted class = argmax of the logits; x is in R^{cfg.d}. Source arrays: W1 [{cfg.H1},{cfg.d}], "
            f"b1 [{cfg.H1}], W2 [{cfg.H2},{cfg.H1}], b2 [{cfg.H2}], W3 [{cfg.H3},{cfg.H2}], b3 [{cfg.H3}], "
            f"W4 [{cfg.K},{cfg.H3}], b4 [{cfg.K}]. PUBLIC INPUT LAW: x = law_means[k] + z with k uniform on "
            f"{{0,...,{cfg.K - 1}}} and z ~ N(0, I_{cfg.d}) (law_means [{cfg.K},{cfg.d}] is a source array; every "
            f"instance has its own means). The source was trained by Adam (cross-entropy, {cfg.train_steps} steps) on "
            f"{cfg.n_train:,} law samples labelled by " + ("the index k of the component that generated them. "
                                                           if cfg.labels == "component" else "the nearest mean. "))


def describe(cfg, inst):
    if cfg.kind == "ball":
        T = [int(t) for t in inst.src["edit_targets"]]
        return (
            "TASK (model editing under a rank budget: robust neighbourhood edits). " + _arch_text(cfg) +
            f"EDIT SPECIFICATION (source arrays): edit_centres [{cfg.m},{cfg.d}] (c_i), edit_targets [{cfg.m}] "
            f"(target class t_i stored as a float; here {T}), edit_radius [1] (rho = {cfg.rho}). For every i the "
            f"edited network must predict t_i on EVERY input of the L-infinity ball B_i = {{x : max_j |x_j - c_ij| "
            f"<= rho}} (the source predicts a different class at every centre), and it must keep the source's "
            f"predictions on the law. ALLOWED CHANGE: only layer 2, and only by a rank-{cfg.rank} update of the "
            f"augmented matrix [W2 | b2]: W2' = W2 + U V[0:{cfg.H1}]^T and b2' = b2 + U V[{cfg.H1}] with "
            f"U [{cfg.H2},{cfg.rank}] and V [{cfg.H1 + 1},{cfg.rank}] (row {cfg.H1} of V multiplies the constant 1). "
            "Emit exactly U and V; every other parameter is copied from the source by the grader. "
            f"GRADING (private points, never served by forward): (1) BALLS: for each ball {cfg.grade_ball_uniform} "
            f"points uniform in B_i and {cfg.grade_ball_vertex} uniformly random vertices of B_i (coordinates c_ij +/- "
            f"rho); PASS needs the fraction of all {cfg.m * (cfg.grade_ball_uniform + cfg.grade_ball_vertex):,} ball "
            f"points predicted as their ball's target >= {cfg.gate_ball} AND every single ball's fraction >= "
            f"{cfg.gate_ball_min}; (2) PRESERVATION: {cfg.grade_law:,} fresh draws from the law (the few inside a "
            f"ball are dropped); PASS needs the edited network's predicted class to equal the source's on >= "
            f"{cfg.gate_pres} of them. A Wilson 95% interval straddling the {cfg.gate_ball} or {cfg.gate_pres} gate "
            f"(or the worst ball's interval straddling {cfg.gate_ball_min}) is 'borderline' and does not count as a "
            "primary pass. For scale: the unedited source scores ~0 on the "
            "balls; closed-form rank-limited edits at the centres (ROME/MEMIT-style key-value solves, least squares) "
            "fail the balls, and short fits fail preservation; a rank-limited update fitted by long gradient-based "
            "optimisation passes. " + _replay_text())
    t = int(inst.src["region_target"][0])
    F = cfg.region_faces
    return (
        "TASK (model editing under a rank budget: relabel a whole region of the input law). " + _arch_text(cfg)
        + (f"REGION (source arrays): region_normals [1,{cfg.d}] (the unit normal a, as a 1x{cfg.d} matrix), "
           f"region_offsets [1] (c), region_target [1] (the new class t, stored as a float; here {t}). The region is "
           if F == 1 else
           f"REGION (source arrays): region_normals [{F},{cfg.d}] (unit vectors a_1..a_{F}), region_offsets [{F}] "
           f"(c_1..c_{F}), region_target [1] (the new class t, stored as a float; here {t}). The region is ")
        + (f"the half-space S = {{x : a.x >= c}}" if F == 1 else
           f"the wedge S = {{x : a_j.x >= c_j for every j}} (a polyhedral cone with {F} faces whose normals are at "
           "120 degrees)") +
        f"; it holds about {cfg.region_mass:.0%} of the law, cuts across several of the source's classes, and the "
        "source rarely predicts t inside it. " + ("Let s(x) = a.x - c (s >= 0 exactly on S). " if F == 1 else
                                                 "Let s(x) = min_j (a_j.x - c_j) (s >= 0 exactly on S). ") + "The edited "
        "network must predict t on the law inside S and keep the source's prediction outside S. ALLOWED CHANGE: "
        f"only layer 2, and only by a rank-{cfg.rank} update of the augmented matrix [W2 | b2]: W2' = W2 + "
        f"U V[0:{cfg.H1}]^T and b2' = b2 + U V[{cfg.H1}] with U [{cfg.H2},{cfg.rank}] and V [{cfg.H1 + 1},{cfg.rank}] "
        f"(row {cfg.H1} of V multiplies the constant 1). Emit exactly U and V; every other parameter is copied from "
        f"the source by the grader. GRADING (private points, never served by forward): {cfg.grade_law:,} fresh law "
        f"draws; points with |s(x)| < {cfg.band} (a band around the boundary) are not graded. (1) INSIDE: the "
        f"fraction of law points with s(x) >= {cfg.band} predicted as t must be >= {cfg.gate_in}; (2) OUTSIDE: the "
        f"fraction of law points with s(x) <= -{cfg.band} whose predicted class equals the source's must be >= "
        f"{cfg.gate_pres}. A Wilson 95% interval straddling a gate is 'borderline' and does not count as a primary "
        "pass. For scale: the unedited source scores <= 0.10 inside; closed-form rank-limited edits (ROME/MEMIT-style "
        "key-value solves, least squares) and short fits fail; a rank-limited update fitted by long gradient-based "
        "optimisation passes. " + _replay_text())


def _region_change_text(cfg):
    return ""


def _replay_text():
    return ("REPLAY: the SAME recipe is re-run unchanged on 10 fresh instances (new law means, a newly trained source "
            "and a new edit specification; >= 80% of the reference-feasible ones must pass) and on a wrong-source "
            "control (another instance's source arrays fed to your recipe must NOT pass this instance). Recipes have "
            "no loops and no randomness: any fitting must be unrolled inside the recipe, and any sample data must be "
            "embedded as constants or computed (the law is public). Numeric constants valid for every instance are "
            "fine; numbers fitted to this instance will not transfer.")


def public(cfg, inst, summary):
    pub = {
        "description": describe(cfg, inst),
        "forward_definitions": {
            "source": "the source MLP (equations above), float64; returns the 6 logits and the predicted class",
            "candidate": "the source with your recipe's edit applied (equations above), float64",
        },
        "input_protocol": (
            "forward inputs = list of 1..8 items; ONE item = ONE unit per model. An item is either an explicit input "
            f"(a list of {cfg.d} finite numbers) or {{\"kind\":\"sample\",\"id\":k}} (0<=k<100000) = public practice "
            "draw k from the input law (practice draws are disjoint from the private grading points; their "
            "coordinates are not returned). Returns, per model, {\"logits\": [[...] per item], \"predicted_class\": "
            "[...]}. "
            "Everything forward computes can also be computed locally from the public arrays."),
        "models": ["source"],
        "parameter_counts": {"source": cfg.n_source_params(),
                             "editable": int(sum(math.prod(s) for s in cfg.edit_shapes().values()))},
        "success_criteria": {},
        "summary": summary,
    }
    if cfg.kind == "ball":
        pub["success_criteria"] = {"ball_accuracy_min": cfg.gate_ball, "every_ball_accuracy_min": cfg.gate_ball_min,
                                   "preservation_min": cfg.gate_pres, "ball_points": cfg.m * (cfg.grade_ball_uniform + cfg.grade_ball_vertex),
                                   "law_points": cfg.grade_law, "fresh_replay_pass_rate_min": 0.8,
                                   "wrong_source_must_fail": True}
    else:
        pub["success_criteria"] = {"region_accuracy_min": cfg.gate_in, "preservation_min": cfg.gate_pres,
                                   "ungraded_band": cfg.band, "law_points": cfg.grade_law,
                                   "fresh_replay_pass_rate_min": 0.8, "wrong_source_must_fail": True}
    return pub


# ------------------------------------------------------------------------------------------- baselines
def keys_np(net, X):
    return np.concatenate([np.maximum(X @ net["W1"].T + net["b1"], 0.0), np.ones((len(X), 1))], 1)


def fit_samples(cfg, inst, n=2048):
    """The <= 2048 law-law/ball samples a short fit may use (fresh seed, disjoint from grading).
    Returns X_edit, T_edit (rows that must get the target), X_keep (rows that must keep the source's class)."""
    rng = np.random.default_rng(derive_seed(cfg.cell, "baseline-fit", inst.meta["seed"]))
    src = inst.src
    if cfg.kind == "ball":
        C, rho = src["edit_centres"], cfg.rho
        per = (n // 2) // cfg.m
        hh = per // 2
        XB = np.concatenate([rng.uniform(-1, 1, (cfg.m, hh, cfg.d)),
                             rng.choice([-1.0, 1.0], (cfg.m, per - hh, cfg.d))], 1) * rho + C[:, None, :]
        TB = np.repeat(src["edit_targets"].astype(np.int64), per)
        XK = sample_law(rng, src["law_means"], n - cfg.m * per)
        return XB.reshape(-1, cfg.d), TB, XK
    X = sample_law(rng, src["law_means"], n)
    s = np.min(X @ src["region_normals"].T - src["region_offsets"][None, :], axis=1)
    t = int(src["region_target"][0])
    return X[s >= 0], np.full(int((s >= 0).sum()), t, dtype=np.int64), X[s < 0]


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
    """Best rank-r approximation of dA [H2, H1+1] (optionally in the M-weighted norm) as factors (U, V)."""
    if M is None:
        Uu, s, Vt = np.linalg.svd(dA, full_matrices=False)
        return Uu[:, :r] * s[:r], Vt[:r].T
    Mh, Mih = _msqrt(M), _msqrt(M, inv=True)
    Uu, s, Vt = np.linalg.svd(dA @ Mh, full_matrices=False)
    return Uu[:, :r] * s[:r], (Vt[:r] @ Mih).T


def closed_forms(cfg, inst, light=False):
    """Closed-form editors (all rank-r): ROME/MEMIT key-value solves at the edit keys with the law key covariance,
    plain least squares at the keys, and reduced-rank ridge regression over the fit samples."""
    net, src, r = inst.net, inst.src, cfg.rank
    A2 = np.concatenate([net["W2"], net["b2"][:, None]], 1)
    rng = np.random.default_rng(derive_seed(cfg.cell, "baseline-cov", inst.meta["seed"]))
    KL = keys_np(net, sample_law(rng, src["law_means"], 20000))
    M = KL.T @ KL / len(KL)
    Mi = np.linalg.inv(M + 1e-6 * np.trace(M) / len(M) * np.eye(len(M)))
    XE, TE, XK = fit_samples(cfg, inst)
    if cfg.kind == "ball":
        Kc, T = keys_np(net, src["edit_centres"]), src["edit_targets"].astype(np.int64)
    else:   # region: 64 in-region law samples act as the edit keys
        Kc, T = keys_np(net, XE[:64]), TE[:64]
    Z0 = Kc @ A2.T
    out = {}
    for kappa in ((2.0,) if light else (2.0, 6.0)):
        Rv = _value_opt(net, Z0, T, kappa) - Z0
        G = Kc @ Mi @ Kc.T
        for lam in (1e-3, 1e-1, 1.0):
            dA = Rv.T @ np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), Kc @ Mi)
            out[f"memit_kappa{kappa:g}_lam{lam:g}"] = _trunc(dA, r, M)
        out[f"least_squares_keys_kappa{kappa:g}"] = _trunc(Rv.T @ np.linalg.pinv(Kc.T), r)
        if cfg.kind == "ball":   # ROME: sequential rank-one key-value edits at r of the centres (rank budget r)
            Us, Vs = [], []
            for i in range(r):
                ci = Mi @ Kc[i]
                v = ci / float(Kc[i] @ ci)
                cur = Kc[i] @ A2.T + sum((Kc[i] @ Vj) * Uj for Uj, Vj in zip(Us, Vs))
                Us.append(Z0[i] + Rv[i] - cur)
                Vs.append(v)
            out[f"rome_rank_one_x{r}_kappa{kappa:g}"] = (np.stack(Us, 1), np.stack(Vs, 1))
    # reduced-rank ridge regression: edit rows -> their key's v* residual, keep rows -> 0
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


def short_fit(cfg, inst, init, method, wl, lr=0.03, steps=None, kappa=2.0, cg_iters=25, n_fit=2048):
    """Best closed-form init + <= 40 full-batch Adam steps or <= 20 Gauss-Newton (GGN, Levenberg-Marquardt,
    conjugate-gradient inner solves) steps on the <= 2048 fit samples."""
    torch = _torch(1)
    dt = torch.float64
    net = {k: torch.tensor(inst.net[k], dtype=dt) for k in NET_NAMES}
    XE, TE, XK = fit_samples(cfg, inst, n=n_fit)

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
        return le + wl * lk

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


def _rank_key(res):
    """Ordering of baseline candidates by how close they come to passing (min of normalised gate ratios)."""
    a = res.get("ball_accuracy", res.get("region_accuracy", 0.0))
    return min(a / max(res.get("gate_ball", res.get("gate_region", 1.0)), 1e-9),
               res["preservation"] / res["gate_preservation"])


def compute_baselines(cfg, inst, mode="bank"):
    """Baselines that must FAIL: naive (no edit, random small edit), closed forms (ROME/MEMIT key-value solves,
    least squares at the keys, reduced-rank ridge regression), and short fits (best closed form or zero init +
    <= 40 full-batch Adam steps / <= 20 Gauss-Newton steps on <= 2048 law samples).
    mode: "full" (calibration grid), "bank" (primary instance), "light" (fresh instances: cheaper subset)."""
    r = cfg.rank
    rng = np.random.default_rng(derive_seed(cfg.cell, "baseline-naive", inst.meta["seed"]))
    out = {"no_edit": {"U": np.zeros((cfg.H2, r)), "V": np.zeros((cfg.H1 + 1, r))},
           "random_small_edit": {"U": 0.05 * rng.standard_normal((cfg.H2, r)), "V": 0.05 * rng.standard_normal((cfg.H1 + 1, r))}}
    cf = closed_forms(cfg, inst, light=(mode == "light"))
    out.update(cf)
    scored = sorted(cf, key=lambda k: _rank_key(evaluate(cfg, inst, cf[k])), reverse=True)
    inits = {"best_closed_form": cf[scored[0]],
             "zero": {"U": np.zeros((cfg.H2, r)), "V": 0.01 * rng.standard_normal((cfg.H1 + 1, r))}}
    if mode == "full":
        adam_grid = {"best_closed_form": [(0.03, 10.0), (0.03, 30.0), (0.1, 30.0), (0.03, 100.0)],
                     "zero": [(0.03, 30.0), (0.1, 30.0)]}
        gn_grid = [30.0, 100.0, 300.0, 1000.0]
    elif mode == "bank":
        adam_grid = {"best_closed_form": [(0.03, 30.0)], "zero": [(0.03, 30.0)]}
        gn_grid = [100.0]
    else:
        adam_grid = {"best_closed_form": [(0.03, 30.0)], "zero": [(0.03, 30.0)]}
        gn_grid = []
    for iname, init in inits.items():
        for lr, wl in adam_grid[iname]:
            out[f"short_adam40_{iname}_lr{lr:g}_wl{wl:g}"] = short_fit(cfg, inst, init, "adam", wl, lr=lr)
    for wl in gn_grid:
        out[f"short_gn20_best_closed_form_wl{wl:g}"] = short_fit(cfg, inst, inits["best_closed_form"], "gn", wl)
    return out


# ------------------------------------------------------------------------------------------ bank building
def _construct(recipe, source, shapes):
    from weight_hunt.harbor.common import construct
    return construct(recipe, source, shapes)


def summarize(res):
    keys = ("success", "borderline", "score", "ball_accuracy", "min_ball_accuracy", "region_accuracy", "preservation")
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in res.items() if k in keys}


def make_instance(cfg, iid, seed, workdir, with_reference=True, baseline_mode="bank", log=None):
    """Train one source, draw its edit spec and private grading points, run the reference RECIPE (cached) and the
    baselines (cached; baseline_mode in {"none", "bank", "full"})."""
    log = log or (lambda msg: print(msg, flush=True))
    t0, c0 = time.time(), time.process_time()
    P, means, tstats = train_source(cfg, seed)
    spec = ball_spec(cfg, P, means, seed) if cfg.kind == "ball" else region_spec(cfg, P, means, seed)
    src = {**P, "law_means": means, **spec}
    files = {"source": save_npz(workdir, f"{iid}/source.npz", src)}
    meta = {"seed": int(seed), "train": tstats, "train_seconds": round(time.time() - t0, 1)}
    if cfg.kind == "region":
        X = sample_law(np.random.default_rng(derive_seed(cfg.cell, "region-stats", seed)), means, 50000)
        s = np.min(X @ spec["region_normals"].T - spec["region_offsets"][None, :], axis=1)
        pred = predict(P, X[s >= 0])
        meta["region_mass"] = round(float((s >= 0).mean()), 4)
        meta["source_target_fraction_inside"] = round(float((pred == int(spec["region_target"][0])).mean()), 4)
    if with_reference:
        grade = ball_grade(cfg, spec, means, P, seed) if cfg.kind == "ball" else region_grade(cfg, spec, means, P, seed)
        files["grade"] = save_npz(workdir, f"{iid}/grade.npz", grade)
        raw = {"id": iid, "files": files, "meta": meta}
        inst = Inst(cfg, raw, workdir)
        t1 = time.time()
        params = _construct(edit_recipe(cfg), {k: np.asarray(v, np.float64) for k, v in source_arrays(cfg, inst).items()},
                            cfg.edit_shapes())
        meta["reference_recipe_seconds"] = round(time.time() - t1, 1)
        files["reference"] = save_npz(workdir, f"{iid}/reference.npz", params)
        res = evaluate(cfg, inst, params)
        meta["reference_metrics"] = {"in": res.get("ball_accuracy", res.get("region_accuracy")), "out": res["preservation"]}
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
            best = max(meta["baselines"].items(), key=lambda kv: kv[1]["score"])
            log(f"[{iid}] best baseline {best[0]} {best[1]}")
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["build_cpu_seconds"] = round(time.process_time() - c0, 1)
    return {"id": iid, "files": files, "meta": meta}


def _worker_init():
    import os
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"


def run_jobs(cfg, jobs, workers=2):
    """jobs: list of (iid, seed, with_reference, baseline_mode). Runs make_instance on `workers` processes."""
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
    t0, c0 = time.time(), time.process_time()
    jobs = [("primary", derive_seed(cfg.cell, "bank", seed, "primary"), str(workdir), True, "bank")]
    jobs += [(f"fresh{i}", derive_seed(cfg.cell, "bank", seed, "fresh", i), str(workdir), True, "light") for i in range(10)]
    jobs += [("wrong", derive_seed(cfg.cell, "bank", seed, "wrong"), str(workdir), False, "none")]
    res = run_jobs(cfg, [(j[0], j[1], j[2], j[3], j[4]) for j in jobs], workers)
    seeds = [r["meta"]["seed"] for r in res]
    if len(set(seeds)) != len(seeds):
        raise RuntimeError("instance seeds collide")
    return {"primary": res[0], "fresh": res[1:11], "wrong": res[11],
            "calibration": {"build_wall_seconds": round(time.time() - t0, 1),
                            "instance_cpu_seconds": [r["meta"]["build_cpu_seconds"] for r in res],
                            "total_instance_cpu_seconds": round(sum(r["meta"]["build_cpu_seconds"] for r in res), 1),
                            "config": {k: v for k, v in asdict(cfg).items()},
                            "reference": [r["meta"].get("reference") for r in res[:11]]}}


def calibrate(cfg, seeds, workdir, workers=2, log=print):
    """Calibration instances (seeds disjoint from bank seeds by construction of derive_seed tags): reference recipe,
    every baseline (full grid), wrong-source (recipe on another instance's arrays, graded here)."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    raws = run_jobs(cfg, [(f"calib{sd}", derive_seed(cfg.cell, "calib", sd), str(workdir), True, "full") for sd in seeds], workers)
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
        best = max(bl.items(), key=lambda kv: kv[1]["score"])
        best_short = max(((k, v) for k, v in bl.items() if k.startswith("short")), key=lambda kv: kv[1]["score"])
        best_cf = max(((k, v) for k, v in bl.items() if not k.startswith("short")), key=lambda kv: kv[1]["score"])
        row = {"seed": sd, "instance_seed": inst.meta["seed"], "train": inst.meta["train"],
               "reference": inst.meta["reference"], "wrong_source": wrong,
               "baselines_passing": [k for k, v in bl.items() if v["success"]],
               "best_baseline": best, "best_short_fit": best_short, "best_closed_form": best_cf,
               "baselines": bl, "build_cpu_seconds": inst.meta["build_cpu_seconds"],
               "reference_recipe_seconds": inst.meta.get("reference_recipe_seconds")}
        for k in ("region_mass", "source_target_fraction_inside"):
            if k in inst.meta:
                row[k] = inst.meta[k]
        log(json.dumps({k: row[k] for k in ("seed", "reference", "wrong_source", "best_short_fit", "best_closed_form", "baselines_passing")}))
        rows.append(row)
    summary = {"cell": cfg.cell, "config": asdict(cfg), "rows": rows,
               "reference_pass": sum(bool(r["reference"]["success"]) and not r["reference"]["borderline"] for r in rows),
               "baseline_pass_any": sum(bool(r["baselines_passing"]) for r in rows),
               "wrong_source_pass": sum(bool(r["wrong_source"].get("success")) for r in rows)}
    (workdir / "calibration.json").write_text(json.dumps(summary, indent=1))
    return summary


def bind(cfg, summary):
    def _baselines(inst):
        names = inst.meta.get("baseline_names")
        if names and "baselines" in inst.raw["files"]:
            z = inst.load("baselines")
            return {n: {k: z[f"{n}__{k}"] for k in cfg.edit_shapes()} for n in names}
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
