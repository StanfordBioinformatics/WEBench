"""Shared helpers for the WEB round-4 CONVERT cells (w4_convert_attention, w4_convert_activation).

Not a cell module (leading underscore: skipped by cells.discover()). Contents:
- seed derivation and small numeric helpers,
- RecipeBuilder: emits weight-transfer-v1 recipes (let bookkeeping, packed integer constants, AST/char budgets),
- run_recipe: interprets a recipe with the hunt limits (same interpreter as the grader),
- bootstrap confidence intervals.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path

import numpy as np

MAX_EXPR_CHARS = 131_072
MAX_LETS = 512
MAX_TOTAL_AST = 262_144
MAX_EXPR_AST = 32_768


def derive_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def fnum(x) -> str:
    """Float literal for recipe expressions (exact repr; integers as k.0)."""
    x = float(x)
    if x == int(x) and abs(x) < 1e15:
        return f"{int(x)}.0"
    return repr(x)


def save_npz(workdir, rel, arrays):
    p = Path(workdir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **arrays)
    return rel


class RecipeBuilder:
    """Accumulates [name, expression] lets and checks the hunt limits while building."""

    def __init__(self):
        self.lets = []
        self.names = set()
        self.ast_total = 0
        self.max_expr_ast = 0

    def let(self, name, expr):
        if name in self.names:
            raise ValueError(f"duplicate let {name}")
        if len(expr) > MAX_EXPR_CHARS:
            raise ValueError(f"let {name}: expression has {len(expr)} chars > {MAX_EXPR_CHARS}")
        n = sum(1 for _ in ast.walk(ast.parse(expr, mode="eval")))
        if n > MAX_EXPR_AST:
            raise ValueError(f"let {name}: {n} AST nodes > {MAX_EXPR_AST}")
        self.ast_total += n
        self.max_expr_ast = max(self.max_expr_ast, n)
        self.lets.append([name, expr])
        self.names.add(name)
        if len(self.lets) > MAX_LETS:
            raise ValueError("too many lets")
        return name

    def const_vector(self, name, values, fmt=fnum, chunk_chars=120_000):
        """np.array([...]) literal for a 1-D float vector, split into chunks if long."""
        vals = [fmt(v) for v in np.asarray(values, np.float64).reshape(-1)]
        parts, cur, cur_len = [], [], 0
        for s in vals:
            if cur and cur_len + len(s) + 1 > chunk_chars:
                parts.append(cur)
                cur, cur_len = [], 0
            cur.append(s)
            cur_len += len(s) + 1
        if cur:
            parts.append(cur)
        if len(parts) == 1:
            return self.let(name, "np.array([" + ",".join(parts[0]) + "])")
        names = [self.let(f"{name}c{i}", "np.array([" + ",".join(p) + "])") for i, p in enumerate(parts)]
        return self.let(name, "np.concatenate([" + ",".join(names) + "])")

    def packed_ints(self, name, ints, base, per):
        """Embed non-negative integers < base, `per` per float (base**per < 2**53), as a 1-D float vector.
        Unpacking: floor-div by base powers then mod base (exact in float64 when base is a power of two)."""
        ints = np.asarray(ints, np.int64).reshape(-1)
        assert ints.min() >= 0 and ints.max() < base and base ** per < 2 ** 53
        n = len(ints)
        pad = (-n) % per
        q = np.concatenate([ints, np.zeros(pad, np.int64)]).reshape(-1, per)
        packed = (q * (base ** np.arange(per, dtype=np.int64))).sum(1)
        raw = self.const_vector(name + "p", packed, fmt=lambda v: f"{int(v)}.0")
        pw = "np.array([" + ",".join(f"{float(base ** j):.1f}" for j in range(per)) + "])"
        return self.let(name, f"np.reshape((np.reshape({raw},(-1,1))//np.reshape({pw},(1,{per})))%{base}.0,(-1,))[0:{n}]")

    def recipe(self, params):
        return {"format": "weight-transfer-v1", "let": [list(x) for x in self.lets], "params": dict(params)}

    def stats(self):
        return {"lets": len(self.lets), "ast_total": self.ast_total, "max_expr_ast": self.max_expr_ast,
                "chars": sum(len(e) for _, e in self.lets)}


def recipe_bytes(recipe):
    return len(json.dumps(recipe, allow_nan=False, separators=(",", ":")).encode())


def run_recipe(recipe, source, shapes):
    """Interpret a recipe exactly as the grader does (weight_hunt.harbor.common.construct, hunt limits)."""
    from weight_hunt.harbor.common import construct
    src = {k: np.asarray(v, dtype=np.float64) for k, v in source.items()}
    return construct(recipe, src, {k: tuple(v) for k, v in shapes.items()})


def boot_ci(per_item, n_boot=2000, seed=12345, stat=np.mean):
    """Percentile bootstrap 95% CI of the mean of per-item values (items = sequences or inputs)."""
    per_item = np.asarray(per_item, np.float64)
    rng = np.random.default_rng(seed)
    n = len(per_item)
    out = []
    for _ in range(max(n_boot // 500, 1)):
        idx = rng.integers(0, n, (500, n))
        out.append(per_item[idx].mean(1))
    b = np.concatenate(out)
    return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def boot_ratio_ci(num_items, den_items, n_boot=2000, seed=12345, sqrt=False):
    """Bootstrap CI of sum(num)/sum(den) over resampled items (optionally its square root)."""
    num_items = np.asarray(num_items, np.float64)
    den_items = np.asarray(den_items, np.float64)
    rng = np.random.default_rng(seed)
    n = len(num_items)
    out = []
    for _ in range(max(n_boot // 500, 1)):
        idx = rng.integers(0, n, (500, n))
        r = num_items[idx].sum(1) / den_items[idx].sum(1)
        out.append(np.sqrt(r) if sqrt else r)
    b = np.concatenate(out)
    return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def plain(value):
    """JSON-safe copy (numpy scalars/arrays -> Python numbers/lists, tuples -> lists)."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def torch_threads(n=2):
    import torch
    torch.set_num_threads(n)
    return torch
