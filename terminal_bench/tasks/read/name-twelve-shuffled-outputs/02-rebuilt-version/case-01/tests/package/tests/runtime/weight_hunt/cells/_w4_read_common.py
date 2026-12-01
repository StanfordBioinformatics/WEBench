"""Shared helpers for the web4 READ cells (w4_read_sysid, w4_read_radius).

Not a cell module (leading underscore: skipped by cells.discover()). NumPy-only at import time: torch / scipy are
imported lazily inside the build functions, so the grader / oracle containers (NumPy only) can import the cells.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np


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


def fnum(v) -> str:
    return repr(float(v))


class RecipeBuilder:
    """Accumulates [name, expression] let bindings for a weight-transfer-v1 recipe and checks the hunt limits."""

    MAX_LETS = 512
    MAX_CHARS = 131_072

    def __init__(self):
        self.lets = []
        self.names = set()

    def let(self, name, expr):
        if name in self.names:
            raise ValueError(f"duplicate let name {name}")
        if len(expr) > self.MAX_CHARS:
            raise ValueError(f"let {name} expression too long ({len(expr)} chars)")
        self.lets.append([name, expr])
        self.names.add(name)
        if len(self.lets) > self.MAX_LETS:
            raise ValueError("too many let bindings")
        return name

    def recipe(self, params):
        return {"format": "weight-transfer-v1", "let": [list(x) for x in self.lets], "params": dict(params)}


def run_recipe(recipe, source, shapes):
    """Interpret a recipe exactly as the grader does (hunt limits)."""
    from weight_hunt.harbor.common import construct
    src = {k: np.asarray(v, dtype=np.float64) for k, v in source.items()}
    return construct(recipe, src, {k: tuple(v) for k, v in shapes.items()})


def recipe_stats(recipe, source, shapes):
    """(work units, seconds) of one interpretation of the recipe (for calibration notes)."""
    import time
    from weight_transfer.construction import _Interpreter
    from weight_hunt.harbor.common import HUNT_LIMITS
    t0 = time.time()
    it = _Interpreter({k: np.asarray(v, dtype=np.float64) for k, v in source.items()},
                      {k: tuple(v) for k, v in shapes.items()}, HUNT_LIMITS)
    for name, expr in recipe["let"]:
        it.env[name] = it.expression(expr)
    for name in shapes:
        it.expression(recipe["params"][name])
    return {"work_units": int(it.work), "seconds": round(time.time() - t0, 2), "ast_nodes": int(it.ast_nodes),
            "lets": len(recipe["let"]), "chars": len(json.dumps(recipe, separators=(",", ":")))}


def torch_threads(n=2):
    import torch
    torch.set_num_threads(n)
    return torch


def plain(value):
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
