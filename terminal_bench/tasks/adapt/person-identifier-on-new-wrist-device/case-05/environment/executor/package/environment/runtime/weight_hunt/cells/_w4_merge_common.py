"""Shared helpers for the WEB round-4 MERGE cells (w4_merge_experts, w4_merge_finetuned).

Seeds, synthetic-law utilities, recipe writing helpers (quasi-random law sampling inside a recipe, unrolled Adam),
short-fit baselines (full-batch Adam, matrix-free Gauss-Newton) and statistics. Not a cell module (leading
underscore: skipped by cells.discover()). Nothing here is imported by the agent image.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path

import numpy as np


# ------------------------------------------------------------------------------------------------ seeds / math
def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def lse(a, axis=1):
    a = np.asarray(a, dtype=np.float64)
    m = a.max(axis, keepdims=True)
    return m + np.log(np.exp(a - m).sum(axis, keepdims=True))


def log_softmax(a):
    return np.asarray(a, dtype=np.float64) - lse(a)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - hw, c + hw


def mean_tv(logits, target_logp):
    p = np.exp(log_softmax(logits))
    return float(0.5 * np.abs(p - np.exp(target_logp)).sum(1).mean())


def tv_stats(logits, target_logp):
    """Mean total-variation distance and its normal-approximation 95% CI."""
    p = np.exp(log_softmax(logits))
    v = 0.5 * np.abs(p - np.exp(target_logp)).sum(1)
    m = float(v.mean())
    se = float(v.std(ddof=1) / math.sqrt(len(v)))
    return m, (m - 1.96 * se, m + 1.96 * se)


def kronecker_alphas(dim):
    """R_d low-discrepancy sequence constants (Roberts): alpha_j = phi_d^-(j+1) mod 1, phi_d^(d+1) = phi_d + 1."""
    x = 2.0
    for _ in range(200):
        x = (1 + x) ** (1.0 / (dim + 1))
    return [(1.0 / x ** (j + 1)) % 1.0 for j in range(dim)]


def kronecker_gauss(n, dim, offset=0.5):
    """NumPy mirror of the in-recipe quasi-random standard-normal block (Box-Muller on an R_d sequence)."""
    al = np.array(kronecker_alphas(dim))
    u = (np.arange(n)[:, None] * al[None, :] + offset) % 1.0
    h = dim // 2
    r = np.sqrt(-2.0 * np.log(u[:, :h] * 0.999999999998 + 1e-12))
    return np.concatenate([r * np.cos(2 * np.pi * u[:, h:2 * h]), r * np.sin(2 * np.pi * u[:, h:2 * h])], 1)


def balance_offsets(scores, iters=400):
    """Per-class offsets c so that argmax(scores + c) is close to uniform over the classes (hidden labellers)."""
    s = np.asarray(scores, dtype=np.float64)
    k = s.shape[1]
    c = np.zeros(k)
    scale = float(s.std()) + 1e-9
    for _ in range(iters):
        f = np.bincount((s + c).argmax(1), minlength=k) / len(s)
        c -= 0.05 * scale * np.log((f + 1e-4) * k)
    return c


# ------------------------------------------------------------------------------------------------ recipes
class RecipeWriter:
    """Collects let bindings, enforcing the hunt limits on expression length."""

    def __init__(self):
        self.lets = []
        self.names = set()

    def let(self, name, expr):
        if len(expr) > 131_072:
            raise ValueError(f"expression {name} too long: {len(expr)}")
        if name in self.names:
            raise ValueError(f"duplicate let {name}")
        self.names.add(name)
        self.lets.append([name, expr])
        return name

    def recipe(self, params):
        return {"format": "weight-transfer-v1", "let": self.lets, "params": params}


def fnum(v):
    return repr(float(v))


def recipe_stats(recipe):
    tot, mx = 0, 0
    for _, e in recipe["let"]:
        c = sum(1 for _ in ast.walk(ast.parse(e, mode="eval")))
        tot += c
        mx = max(mx, c)
    for e in recipe["params"].values():
        c = sum(1 for _ in ast.walk(ast.parse(e, mode="eval")))
        tot += c
        mx = max(mx, c)
    return {"lets": len(recipe["let"]), "ast_total": tot, "ast_max": mx,
            "bytes": len(json.dumps(recipe, separators=(",", ":")))}


def run_recipe(recipe, source, shapes):
    """Interpret a recipe exactly as the grader does (hunt limits)."""
    from weight_hunt.harbor.common import construct
    src = {k: np.asarray(v, dtype=np.float64) for k, v in source.items()}
    return construct(recipe, src, {k: tuple(v) for k, v in shapes.items()})


def gauss_block(R, n, dim, offset=0.5, prefix="q"):
    """Emit lets that build an (n, dim) quasi-random standard-normal block; returns its let name."""
    al = kronecker_alphas(dim)
    h = dim // 2
    R.let(f"{prefix}u", f"(np.reshape(np.arange({n}),({n},1))*np.reshape(np.array([{','.join(fnum(v) for v in al)}]),(1,{dim}))+{offset!r})%1.0")
    R.let(f"{prefix}r", f"np.sqrt(-2.0*np.log({prefix}u[:,0:{h}]*0.999999999998+1e-12))")
    R.let(f"{prefix}z", f"np.concatenate([{prefix}r*np.cos(2.0*np.pi*{prefix}u[:,{h}:{2 * h}]),{prefix}r*np.sin(2.0*np.pi*{prefix}u[:,{h}:{2 * h}])],axis=1)")
    return f"{prefix}z"


def lsm_expr(z):
    """log-softmax over axis 1 of the (already bound) let name z."""
    return f"({z}-np.max({z},axis=1,keepdims=True)-np.log(np.sum(np.exp({z}-np.max({z},axis=1,keepdims=True)),axis=1,keepdims=True)))"


def adam_update_expr(S, g, C, k, lr_k, b1=0.9, b2=0.999, eps=1e-8):
    """New packed state [theta | m | v] (column blocks of width C) after one Adam step with gradient let g."""
    c1 = 1 - b1 ** k
    c2 = 1 - b2 ** k
    m = f"({b1!r}*{S}[:,{C}:{2 * C}]+{1 - b1!r}*{g})"
    v = f"({b2!r}*{S}[:,{2 * C}:{3 * C}]+{1 - b2!r}*{g}*{g})"
    return (f"np.concatenate([{S}[:,0:{C}]-{lr_k!r}*({m}/{c1!r})/(np.sqrt({v}/{c2!r})+{eps!r}),{m},{v}],axis=1)")


def cosine_lr(lr, k, steps, warm=0):
    f = lr * 0.5 * (1 + math.cos(math.pi * (k - 1) / steps))
    if warm and k <= warm:
        f *= k / warm
    return f


# ------------------------------------------------------------------------------------------------ torch / jobs
def torch_mod(threads=2):
    import torch
    torch.set_num_threads(threads)
    return torch


def run_jobs(fn, jobs, workers=2):
    """Run fn(*job) for each job on `workers` single-thread spawn processes (results in order)."""
    import os
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    if workers <= 1 or len(jobs) <= 1:
        return [fn(*j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_worker_init) as ex:
        futs = [ex.submit(fn, *j) for j in jobs]
        return [f.result() for f in futs]


def _worker_init():
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:  # pragma: no cover
        pass


# ------------------------------------------------------------------------------------------------ short fits
def kl_loss_torch(torch, logits, t):
    lp = torch.log_softmax(logits, 1)
    return (t.exp() * (t - lp)).sum(1).mean()


def adam_short_fit(model, params, batches, steps, lr):
    """Full-batch Adam (constant lr) on fixed batches [(x, t, w)]; model(P, x, bi) -> logits; returns numpy list."""
    torch = torch_mod()
    P = [torch.tensor(np.asarray(p, dtype=np.float64), requires_grad=True) for p in params]
    opt = torch.optim.Adam(P, lr=lr)
    B = [(torch.tensor(x), torch.tensor(t), w) for x, t, w in batches]
    for _ in range(steps):
        loss = sum(w * kl_loss_torch(torch, model(P, x, bi), t) for bi, (x, t, w) in enumerate(B))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return [p.detach().numpy().copy() for p in P]


def gn_short_fit(model, params, batches, steps=20, cg_iters=50, lam=1.0, snapshots=()):
    """Levenberg-Marquardt Gauss-Newton on the generalized Gauss-Newton matrix of the KL objective (all
    parameters), matrix-free (CG with jvp/vjp). <= `steps` outer GN steps. With `snapshots`, returns a dict
    {n: params after n steps} for n in snapshots (a step that cannot reduce the loss ends the run)."""
    torch = torch_mod()
    from torch.func import jvp, vjp
    P = [torch.tensor(np.asarray(p, dtype=np.float64)) for p in params]
    B = [(torch.tensor(x), torch.tensor(t), float(w)) for x, t, w in batches]

    def total(Pl):
        return sum(w * kl_loss_torch(torch, model(Pl, x, bi), t) for bi, (x, t, w) in enumerate(B))

    flat = lambda ts: torch.cat([u.reshape(-1) for u in ts])

    def unflat(v):
        out, i = [], 0
        for p in P:
            out.append(v[i:i + p.numel()].reshape(p.shape))
            i += p.numel()
        return out

    cur = float(total(P))
    snaps = {}
    for _ in range(steps):
        Pr = [p.clone().requires_grad_(True) for p in P]
        g = flat(torch.autograd.grad(total(Pr), Pr)).detach()
        probs = []
        with torch.no_grad():
            for bi, (x, t, w) in enumerate(B):
                probs.append(torch.softmax(model(P, x, bi), 1))
        fns = [(lambda bi, x: (lambda *ps: model(list(ps), x, bi)))(bi, x) for bi, (x, t, w) in enumerate(B)]
        vjps = [vjp(f, *P)[1] for f in fns]

        def Gv(v):
            vs = tuple(unflat(v))
            out = torch.zeros_like(v)
            for bi, (x, t, w) in enumerate(B):
                _, Jv = jvp(fns[bi], tuple(P), vs)
                p = probs[bi]
                HJv = (p * Jv - p * (p * Jv).sum(1, keepdim=True)) * (w / x.shape[0])
                out = out + flat(vjps[bi](HJv))
            return out

        improved = False
        for _try in range(6):
            d = torch.zeros_like(g)
            r = g.clone()
            pp = r.clone()
            rs = float(r @ r)
            for _c in range(cg_iters):
                Ap = Gv(pp) + lam * pp
                den = float(pp @ Ap)
                if den <= 0:
                    break
                a = rs / den
                d = d + a * pp
                r = r - a * Ap
                rs2 = float(r @ r)
                if rs2 < 1e-12 * float(g @ g):
                    break
                pp = r + (rs2 / rs) * pp
                rs = rs2
            newP = [p - u for p, u in zip(P, unflat(d))]
            nl = float(total(newP))
            if np.isfinite(nl) and nl < cur:
                P, cur = newP, nl
                lam = max(lam / 3.0, 1e-6)
                improved = True
                break
            lam *= 4.0
        if not improved:
            break
        if _ + 1 in snapshots:
            snaps[_ + 1] = [p.numpy().copy() for p in P]
    if snapshots:
        for n in snapshots:
            snaps.setdefault(n, [p.numpy().copy() for p in P])
        return snaps
    return [p.numpy().copy() for p in P]


def save_npz(workdir, rel, arrays):
    p = Path(workdir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **arrays)
    return rel
