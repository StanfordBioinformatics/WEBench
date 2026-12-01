"""Shared helpers for the web4 ADAPT cells (w4_adapt_shift, w4_adapt_physics).

Not a cell module (leading underscore: skipped by cells.discover()). Contains: seeds, npz IO, a small builder that
emits weight-transfer-v1 recipes (unrolled code, embedded constants) while checking the hunt interpreter limits,
paired-bootstrap helpers and a local recipe runner.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path

import numpy as np

MAX_LETS = 512
MAX_EXPR_CHARS = 131_072
MAX_AST_NODES = 32_768
MAX_TOTAL_AST = 262_144
MAX_DEPTH = 48
MAX_BYTES = 1_048_576


def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def save_npz(workdir, rel, arrays):
    p = Path(workdir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **arrays)
    return rel


def load_npz(workdir, rel):
    z = np.load(Path(workdir) / rel)
    return {k: z[k] for k in z.files}


def limit_threads(n=1):
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, str(n))


def fnum(v) -> str:
    """Shortest exact repr of a float (ints stay ints)."""
    v = float(v)
    if v.is_integer() and abs(v) < 1e15:
        return str(int(v)) + ".0"
    return repr(v)


def arr_lit(values) -> str:
    a = np.asarray(values, dtype=np.float64)
    if a.ndim == 1:
        return "np.array([" + ",".join(fnum(v) for v in a) + "])"
    return "np.array([" + ",".join("[" + ",".join(fnum(v) for v in row) + "]" for row in a.reshape(a.shape[0], -1)) + "])"


def _depth(node, d=0):
    kids = list(ast.iter_child_nodes(node))
    return d if not kids else max(_depth(k, d + 1) for k in kids)


class RecipeBuilder:
    """Collects [name, expression] let bindings and checks the hunt interpreter limits as it goes."""

    def __init__(self):
        self.lets = []
        self.names = set()
        self.ast_total = 0

    def let(self, name, expr):
        if name in self.names:
            raise ValueError(f"duplicate let {name}")
        if len(expr) > MAX_EXPR_CHARS:
            raise ValueError(f"{name}: expression has {len(expr)} chars")
        tree = ast.parse(expr, mode="eval")
        n = sum(1 for _ in ast.walk(tree))
        if n > MAX_AST_NODES:
            raise ValueError(f"{name}: {n} AST nodes")
        # the interpreter's depth counter grows by one per _eval recursion; the python AST depth bounds it
        if _depth(tree.body) > MAX_DEPTH - 2:
            raise ValueError(f"{name}: expression too deep ({_depth(tree.body)})")
        self.ast_total += n
        self.lets.append([name, expr])
        self.names.add(name)
        return name

    def recipe(self, params):
        for k, e in params.items():
            tree = ast.parse(e, mode="eval")
            self.ast_total += sum(1 for _ in ast.walk(tree))
        rec = {"format": "weight-transfer-v1", "let": self.lets, "params": params}
        text = json.dumps(rec, separators=(",", ":"))
        if len(self.lets) > MAX_LETS:
            raise ValueError(f"{len(self.lets)} lets > {MAX_LETS}")
        if self.ast_total > MAX_TOTAL_AST:
            raise ValueError(f"{self.ast_total} AST nodes > {MAX_TOTAL_AST}")
        if len(text.encode()) > MAX_BYTES:
            raise ValueError(f"recipe has {len(text.encode())} bytes")
        return rec

    def stats(self):
        return {"lets": len(self.lets), "ast_nodes": self.ast_total,
                "bytes": len(json.dumps({"let": self.lets}, separators=(",", ":")).encode())}


def run_recipe(recipe, source, shapes):
    """Interpret a recipe with the hunt limits (same code path as the grader)."""
    from weight_hunt.harbor.common import construct
    return construct(recipe, {k: np.asarray(v, np.float64) for k, v in source.items()},
                     {k: tuple(v) for k, v in shapes.items()})


def boot_ci(values_fn, n, n_boot=2000, seed=12345, chunk=500):
    """Percentile 95% CI of a statistic computed by values_fn(idx) on bootstrap index arrays idx (B, n)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot // chunk):
        idx = rng.integers(0, n, (chunk, n))
        out.append(values_fn(idx))
    b = np.concatenate(out)
    return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]
