"""Shared helpers for the web4 DIAGNOSE cells (w4_diagnose_units, w4_diagnose_backdoor).

Not a cell module (leading underscore: skipped by cells.discover()).
Contents: seeds, npz IO, deterministic in-recipe sample generators (Weyl sequences), a small recipe builder
that enforces the HUNT limits while the reference recipe is generated, bootstrap helpers and the
interpreter call used to turn a recipe into parameters.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101,
          103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173]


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
    """Compact exact-enough literal for a float (repr round-trips float64)."""
    v = float(v)
    if v == 0.0:
        return "0.0"
    if v.is_integer() and abs(v) < 1e15:
        return f"{int(v)}.0"
    return repr(v)


def vec_literal(a) -> str:
    return "np.array([" + ",".join(fnum(x) for x in np.asarray(a, np.float64).ravel()) + "])"


def weyl_alpha(d, offset=0):
    """Irrational step vector (fractional parts of sqrt(prime)) for a d-dimensional Weyl sequence."""
    return np.array([math.sqrt(p) % 1.0 for p in PRIMES[offset:offset + d]], np.float64)


def weyl_uniform(n0, n, alpha, beta):
    """u[i, j] = frac((n0 + i) * alpha_j + beta_j), i < n: deterministic, low-discrepancy uniforms in [0,1)."""
    idx = np.arange(n0, n0 + n, dtype=np.float64)[:, None]
    return (idx * alpha[None, :] + beta[None, :]) % 1.0


class Recipe:
    """Accumulates let bindings; checks the HUNT limits that matter while a reference recipe is generated."""

    MAX_LETS = 512
    MAX_CHARS = 131_072

    def __init__(self):
        self.lets = []
        self.names = set()

    def let(self, name, expr):
        if name in self.names:
            raise ValueError(f"duplicate let {name}")
        if len(expr) > self.MAX_CHARS:
            raise ValueError(f"let {name}: expression too long ({len(expr)} chars)")
        self.lets.append([name, expr])
        self.names.add(name)
        if len(self.lets) > self.MAX_LETS:
            raise ValueError("too many lets")
        return name

    def build(self, params):
        rec = {"format": "weight-transfer-v1", "let": self.lets, "params": params}
        txt = json.dumps(rec, separators=(",", ":"))
        if len(txt.encode()) > 1_048_576:
            raise ValueError(f"recipe too large: {len(txt)} bytes")
        return rec


def construct(recipe, source, shapes):
    """Run a recipe through the official interpreter with the HUNT limits (same call as the runner)."""
    from weight_hunt.harbor.common import construct as _construct
    src = {k: np.asarray(v, np.float64) for k, v in source.items()}
    return _construct(recipe, src, {k: tuple(v) for k, v in shapes.items()})


def boot_ci(stat_fn, n, n_boot=1000, seed=12345, chunk=250):
    """Percentile 95% CI of stat_fn(idx) over n_boot resamples of n items (idx: (b, n) int array)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot // chunk):
        idx = rng.integers(0, n, (chunk, n))
        vals.append(stat_fn(idx))
    vals = np.concatenate(vals)
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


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
