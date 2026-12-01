"""Shared helpers for the WEB round-4 COMPRESS cells (w4_compress_depth, w4_compress_ternary).

Not a cell module (leading underscore: skipped by cells.discover()). Contents:
- seed derivation, exact float literals, the in-recipe pseudo-random generator (a sin-hash + Box-Muller that the
  recipe language can evaluate; the same formula in NumPy reproduces it bit for bit),
- RecipeBuilder: let bookkeeping with the hunt limits (512 lets, 131,072 chars and 32,768 AST nodes per expression,
  262,144 AST nodes in total),
- run_recipe: interprets a recipe with the hunt limits (same interpreter and limits as the grader),
- bootstrap helpers, npz I/O, and a 2-worker spawn pool for bank building (1 thread per worker).
"""
from __future__ import annotations

import ast
import hashlib
import math
import os
import time
from pathlib import Path

import numpy as np

MAX_LETS = 512
MAX_EXPR_CHARS = 131_072
MAX_EXPR_AST = 32_768
MAX_TOTAL_AST = 262_144
WORKERS = 2


def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def fnum(x) -> str:
    """Exact float literal (repr round-trips in float64)."""
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("non-finite constant")
    if x == int(x) and abs(x) < 1e15:
        return f"{int(x)}.0"
    return repr(x)


# ------------------------------------------------------------------------------------------ pseudo-random law draws
# u = frac(sin(i*a + b) * c): a classic hash; i are float64 integers.  Box-Muller turns two streams into N(0,1).
HASH_A = (12.9898, 78.233, 43758.5453)
HASH_B = (39.3468, 11.135, 24634.6345)


def hash_u_expr(idx, a, b, c):
    return f"((np.sin({idx}*{fnum(a)}+{fnum(b)})*{fnum(c)})%1.0)"


def hash_gauss_expr(idx, s1=HASH_A, s2=HASH_B):
    return (f"(np.sqrt(-2.0*np.log(np.maximum({hash_u_expr(idx, *s1)},1e-300)))"
            f"*np.cos(6.283185307179586*{hash_u_expr(idx, *s2)}))")


def hash_u_np(idx, a, b, c):
    return (np.sin(idx * a + b) * c) % 1.0


def hash_gauss_np(idx, s1=HASH_A, s2=HASH_B):
    return np.sqrt(-2.0 * np.log(np.maximum(hash_u_np(idx, *s1), 1e-300))) * np.cos(6.283185307179586 * hash_u_np(idx, *s2))


# ------------------------------------------------------------------------------------------ recipes
class RecipeBuilder:
    """Accumulates [name, expression] lets and enforces the hunt limits while building."""

    def __init__(self):
        self.lets, self.names, self.ast_total, self.max_expr_ast = [], set(), 0, 0

    @staticmethod
    def count(expr):
        return sum(1 for _ in ast.walk(ast.parse(expr, mode="eval")))

    def let(self, name, expr):
        if name in self.names:
            raise ValueError(f"duplicate let {name}")
        if len(expr) > MAX_EXPR_CHARS:
            raise ValueError(f"let {name}: {len(expr)} chars > {MAX_EXPR_CHARS}")
        n = self.count(expr)
        if n > MAX_EXPR_AST:
            raise ValueError(f"let {name}: {n} AST nodes > {MAX_EXPR_AST}")
        self.ast_total += n
        self.max_expr_ast = max(self.max_expr_ast, n)
        self.lets.append([name, expr])
        self.names.add(name)
        if len(self.lets) > MAX_LETS:
            raise ValueError("too many lets")
        return name

    def recipe(self, params):
        total = self.ast_total + sum(self.count(e) for e in params.values())
        if total > MAX_TOTAL_AST:
            raise ValueError(f"recipe has {total} AST nodes > {MAX_TOTAL_AST}")
        return {"format": "weight-transfer-v1", "let": [list(x) for x in self.lets], "params": dict(params)}

    def stats(self):
        return {"lets": len(self.lets), "ast_nodes": self.ast_total, "max_expr_ast": self.max_expr_ast,
                "max_expr_chars": max((len(e) for _, e in self.lets), default=0)}


def run_recipe(recipe, source, shapes):
    """Interpret a recipe exactly as the grader does (weight_hunt.harbor.common.construct, HUNT_LIMITS)."""
    from weight_hunt.harbor.common import construct
    src = {k: np.asarray(v, dtype=np.float64) for k, v in source.items()}
    return construct(recipe, src, {k: tuple(v) for k, v in shapes.items()})


# ------------------------------------------------------------------------------------------ misc
def save_npz(workdir, rel, arrays):
    p = Path(workdir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{k: np.asarray(v) for k, v in arrays.items()})
    return rel


def load_npz(workdir, rel):
    z = np.load(Path(workdir) / rel)
    return {k: z[k] for k in z.files}


def torch_mod(threads=None):
    import torch
    torch.set_num_threads(int(threads or os.environ.get("W4_TORCH_THREADS", "2")))
    return torch


def _single_thread_env():
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["W4_TORCH_THREADS"] = "1"


def run_jobs(fn, jobs, workers=None):
    """Run fn(*job) for every job on `workers` single-thread spawn processes (default 2 = 2 cores in total)."""
    workers = WORKERS if workers is None else workers
    if workers <= 1 or len(jobs) <= 1:
        return [fn(*j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    results = [None] * len(jobs)
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                 initializer=_single_thread_env) as ex:
            futs = [ex.submit(fn, *j) for j in jobs]
            for i, fu in enumerate(futs):
                try:
                    results[i] = fu.result()
                except Exception as exc:          # e.g. a worker killed by the OS: redo that job below
                    print(f"run_jobs: job {i} failed in a worker ({type(exc).__name__}); rerunning in-process", flush=True)
    except Exception as exc:
        print(f"run_jobs: process pool failed ({type(exc).__name__}); finishing in-process", flush=True)
    for i, j in enumerate(jobs):                  # deterministic jobs: rerunning gives the same result
        if results[i] is None:
            results[i] = fn(*j)
    return results


def boot_indices(n, n_boot=1000, seed=12345, chunk=250):
    rng = np.random.default_rng(seed)
    for _ in range(n_boot // chunk):
        yield rng.integers(0, n, (chunk, n))


class Timer:
    def __init__(self):
        self.t0, self.c0 = time.time(), time.process_time()

    def wall(self):
        return round(time.time() - self.t0, 1)

    def cpu(self):
        return round(time.process_time() - self.c0, 1)


def parse_vector_inputs(inputs, dim, practice, max_abs=1e3):
    """Forward inputs: a list of 1..8 items, each a list of `dim` finite numbers (|x| <= max_abs) or
    {"kind":"sample","id":k} = public practice draw k from the input law (practice(k) -> vector)."""
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 8:
        raise ValueError("inputs must be a list of 1..8 items")
    rows = []
    for it in inputs:
        if isinstance(it, dict):
            if set(it) != {"kind", "id"} or it["kind"] != "sample" or type(it["id"]) is not int or not 0 <= it["id"] < 1_000_000:
                raise ValueError('a practice input must be {"kind":"sample","id":k} with integer 0<=k<1000000')
            rows.append(np.asarray(practice(it["id"]), np.float64))
        elif isinstance(it, list):
            if len(it) != dim or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in it):
                raise ValueError(f"an explicit input must be a list of {dim} numbers")
            v = np.asarray(it, np.float64)
            if not np.all(np.isfinite(v)) or np.abs(v).max() > max_abs:
                raise ValueError(f"explicit inputs must be finite with |x| <= {max_abs}")
            rows.append(v)
        else:
            raise ValueError("each input must be a list of numbers or a practice descriptor")
    return np.stack(rows)
