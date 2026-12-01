"""Shared helpers for the web4 REPAIR cells (w4_repair_quant, w4_repair_forgetting).

Everything the containers execute (load_instance, public, source_arrays, forward, evaluate, reference_params) is
NumPy-only. torch is imported lazily and only at build / calibration / baseline time on the host.

Input laws are public Gaussian mixtures in R^16: 30 equiprobable components, component j has class j // 3 (10
classes), x = mean[j] + scale[j] * z with z ~ N(0, I_16) (elementwise product). Grading inputs are fresh draws from
the law with a private seed; nothing else is hidden.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

D, C, M, H = 16, 10, 3, 128
K_COMP = C * M
NET = ("W1", "b1", "W2", "b2", "W3", "b3")
NET_SHAPES = {"W1": (H, D), "b1": (H,), "W2": (H, H), "b2": (H,), "W3": (C, H), "b3": (C,)}
N_NET = sum(math.prod(s) for s in NET_SHAPES.values())          # 19,978
PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101,
          103, 107, 109, 113, 127, 131]
MAX_ABS_INPUT = 100.0
N_PRACTICE_IDS = 100_000


# ----------------------------------------------------------------------------------------------- utilities
def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def save_npz(workdir, rel, arrays):
    p = Path(workdir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{k: np.asarray(v) for k, v in arrays.items()})
    return rel


def load_npz(workdir, rel):
    z = np.load(Path(workdir) / rel)
    return {k: z[k] for k in z.files}


def fmt(v):
    return repr(float(v))


# ----------------------------------------------------------------------------------------------- input laws
def draw_mixture(rng, center, sc_lo=-0.35, sc_hi=0.35):
    mean = np.asarray(center, np.float64)[None, :] + rng.normal(size=(K_COMP, D))
    scale = np.exp(rng.uniform(sc_lo, sc_hi, (K_COMP, D)))
    return mean, scale


def sample_mixture(mean, scale, n, rng):
    j = rng.integers(0, K_COMP, n)
    return mean[j] + scale[j] * rng.normal(size=(n, D)), j // M


LAW_TEXT = ("draw a component j uniformly from {0,...,29}; draw z ~ N(0, I_16); x = mean[j] + scale[j] * z "
            "(elementwise product, mean and scale are 30x16 arrays); the class label of x is j // 3 (10 classes)")


# ----------------------------------------------------------------------------------------------- networks
def relu(x):
    return np.maximum(x, 0.0)


def mlp_logits(P, X, W1=None):
    W1 = P["W1"] if W1 is None else W1
    h1 = relu(X @ W1.T + P["b1"])
    h2 = relu(h1 @ P["W2"].T + P["b2"])
    return h2 @ P["W3"].T + P["b3"]


def log_softmax(L):
    L = np.asarray(L, np.float64)
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))


def kl_rows(Lt, Lc):
    """Per-row KL(softmax(Lt) || softmax(Lc))."""
    a, b = log_softmax(Lt), log_softmax(Lc)
    return (np.exp(a) * (a - b)).sum(1)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - hw, c + hw


def compare(Lt, Lc):
    """Agreement (argmax) and mean KL(teacher||candidate) with 95% intervals."""
    agree = (Lt.argmax(1) == Lc.argmax(1))
    n = len(agree)
    k = int(agree.sum())
    lo, hi = wilson(k, n)
    kl = kl_rows(Lt, Lc)
    m = float(kl.mean())
    se = float(kl.std(ddof=1) / math.sqrt(n))
    return {"agreement": k / n, "agreement_wilson95": [lo, hi], "kl": m, "kl_ci95": [m - 1.96 * se, m + 1.96 * se],
            "n": n}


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


def parse_vectors(inputs, practice_fn, tasks):
    """forward inputs: list of 1..8 items; item = list of 16 finite numbers (|v|<=100) or
    {"kind":"sample","task":T,"id":k} (public practice draw k of law T, 0<=k<100000)."""
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"kind", "task", "id"} or it.get("kind") != "sample" or it.get("task") not in tasks:
                raise ValueError('a sample descriptor must be {"kind":"sample","task":' + "|".join(f'"{t}"' for t in tasks)
                                 + ',"id":k}')
            k = it["id"]
            if type(k) is not int or not 0 <= k < N_PRACTICE_IDS:
                raise ValueError("sample id must be an integer in 0..99999")
            rows.append(practice_fn(it["task"], k))
        elif isinstance(it, list):
            if len(it) != D or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
                raise ValueError(f"an explicit input must be a list of {D} numbers")
            a = np.asarray(it, dtype=np.float64)
            if not np.all(np.isfinite(a)) or np.abs(a).max() > MAX_ABS_INPUT:
                raise ValueError("explicit input values must be finite with |value|<=100")
            rows.append(a)
        else:
            raise ValueError("each input is a list of 16 numbers or a sample descriptor")
    return np.stack(rows)


def jsonable_rows(A, digits=10):
    return [[float(round(v, digits)) if np.isfinite(v) else None for v in row] for row in np.asarray(A, np.float64)]


# ----------------------------------------------------------------------------------------------- torch training
def torch_threads(n=None):
    import os
    import torch
    torch.set_num_threads(int(n or os.environ.get("W4_TORCH_THREADS", "2")))
    return torch


def new_mlp(seed):
    torch = torch_threads()
    torch.manual_seed(seed)
    nn = torch.nn
    return nn.Sequential(nn.Linear(D, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU(), nn.Linear(H, C))


def mlp_to_numpy(net):
    ps = [net[0].weight, net[0].bias, net[2].weight, net[2].bias, net[4].weight, net[4].bias]
    return {k: p.detach().double().numpy().copy() for k, p in zip(NET, ps)}


def train_ce(net, mean, scale, steps, lr, bs, seed):
    """Online cross-entropy training on fresh labelled draws of one mixture law (float32, Adam, constant lr)."""
    torch = torch_threads()
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(steps):
        x, y = sample_mixture(mean, scale, bs, rng)
        loss = torch.nn.functional.cross_entropy(net(torch.tensor(x, dtype=torch.float32)), torch.tensor(y))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


# ----------------------------------------------------------------------------------------------- recipes
def qmc_gauss_lets(let, tag, n, primes, offset=0.5):
    """Bind u<tag> (n x 16 uniforms, Kronecker sequence frac(i*sqrt(p)+offset), i=1..n) and z<tag> (n x 16
    standard normals by Box-Muller on column pairs (k, k+8))."""
    al = ",".join(fmt(math.sqrt(p) % 1) for p in primes)
    let("u" + tag, f"np.maximum((np.reshape(np.arange(1,{n + 1}),(-1,1))*np.array([[{al}]])+{fmt(offset)})%1.0,1e-12)")
    let("z" + tag, f"np.concatenate([np.sqrt(-2*np.log(u{tag}[:,0:8]))*np.cos(2*np.pi*u{tag}[:,8:16]),"
                   f"np.sqrt(-2*np.log(u{tag}[:,0:8]))*np.sin(2*np.pi*u{tag}[:,8:16])],axis=1)")


def softmax_expr(L):
    return f"(np.exp({L}-np.max({L},axis=1,keepdims=True))/np.sum(np.exp({L}-np.max({L},axis=1,keepdims=True)),axis=1,keepdims=True))"


def teacher_expr(pfx, x, W1=None):
    W1 = W1 or f"source['{pfx}W1']"
    h1 = f"np.maximum({x}@np.transpose({W1})+source['{pfx}b1'],0)"
    h2 = f"np.maximum({h1}@np.transpose(source['{pfx}W2'])+source['{pfx}b2'],0)"
    return f"{h2}@np.transpose(source['{pfx}W3'])+source['{pfx}b3']"


def recipe_work(recipe, source, shapes):
    """Interpret a recipe under the hunt limits; return (params, work units, seconds). Mirrors evaluate_reply."""
    from weight_transfer.construction import parse_reply, _Interpreter, _name
    from weight_hunt.harbor.common import HUNT_LIMITS
    t0 = time.time()
    text = json.dumps(recipe, separators=(",", ":"))
    doc = parse_reply(text, limits=HUNT_LIMITS)
    it = _Interpreter(source, {k: tuple(v) for k, v in shapes.items()}, HUNT_LIMITS)
    for name, expr in doc["let"]:
        it.env[_name(name, "let name")] = it.expression(expr)
    out = {k: np.asarray(it.expression(doc["params"][k]), np.float64) for k in shapes}
    return out, it.work, time.time() - t0, it.ast_nodes


def run_recipe(recipe, source, shapes):
    from weight_hunt.harbor.common import construct
    src = {k: np.asarray(v, dtype=np.float64) for k, v in source.items()}
    return construct(recipe, src, shapes)


# ----------------------------------------------------------------------------------------------- GN baseline
def gn_fit(logits_fn, th0, Xs, Ts, steps=20, lam0=1.0, cg_iters=40):
    """<=20 Gauss-Newton steps (Levenberg-Marquardt damping, CG inner solves; Hessian-free) on the mean
    cross-entropy between teacher probabilities Ts and softmax(logits_fn(theta, X)). torch float64."""
    torch = torch_threads()
    th = th0.clone()
    lam = lam0

    def loss_of(t):
        return sum(-(T * torch.log_softmax(logits_fn(t, X), 1)).sum(1).mean() for X, T in zip(Xs, Ts))

    for _ in range(steps):
        t_ = th.clone().requires_grad_(True)
        loss = loss_of(t_)
        g, = torch.autograd.grad(loss, t_)
        g = g.detach()
        with torch.no_grad():
            Ps = [torch.softmax(logits_fn(th, X), 1) for X in Xs]

        def Gv(v):
            out = torch.zeros_like(th)
            for X, P in zip(Xs, Ps):
                f = lambda t: logits_fn(t, X)
                _, Jv = torch.func.jvp(f, (th,), (v,))
                HJv = (P * Jv - P * (P * Jv).sum(1, keepdim=True)) / X.shape[0]
                _, vjp = torch.func.vjp(f, th)
                out = out + vjp(HJv)[0]
            return out

        d = torch.zeros_like(th)
        r = -g.clone()
        p = r.clone()
        rr = r @ r
        for _ in range(cg_iters):
            Ap = Gv(p) + lam * p
            a = rr / (p @ Ap)
            d = d + a * p
            r = r - a * Ap
            rr2 = r @ r
            if float(rr2.sqrt()) < 1e-12:
                break
            p = r + (rr2 / rr) * p
            rr = rr2
        with torch.no_grad():
            pred = -(g @ d) - 0.5 * (d @ Gv(d))
            new = loss_of(th + d)
            rho = float((loss.detach() - new) / (pred + 1e-30))
        if rho > 0.75:
            lam *= 2 / 3
        elif rho < 0.25:
            lam *= 1.5
        if rho > 0:
            th = th + d
    return th


def adam_fit(loss_fn, th0, steps, lr, cosine=True):
    """Plain full-batch Adam on a flat parameter vector (torch float64)."""
    torch = torch_threads()
    th = th0.clone().requires_grad_(True)
    opt = torch.optim.Adam([th], lr=lr)
    for it in range(1, steps + 1):
        loss = loss_fn(th)
        opt.zero_grad()
        loss.backward()
        if cosine:
            for gr in opt.param_groups:
                gr["lr"] = lr * 0.5 * (1 + math.cos(math.pi * (it - 1) / steps))
        opt.step()
    return th.detach()


# ----------------------------------------------------------------------------------------------- workers
def run_jobs(fn, jobs, workers=2):
    """Run fn(*job) for each job on `workers` single-thread spawn processes (results in order)."""
    import os
    if workers <= 1:
        return [fn(*j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    saved = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
                                             "MKL_NUM_THREADS", "W4_TORCH_THREADS")}
    for k in saved:
        os.environ[k] = "1"     # each spawn worker = one core
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(fn, *j) for j in jobs]
            return [f.result() for f in futs]
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
