"""Shared, dependency-light helpers for the hunt cells inside containers.

Only numpy, weight_transfer.construction, weight_boundary.protocol and the cell modules are needed;
nothing here imports the host-side runner or any model client.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from weight_transfer.construction import DEFAULT_LIMITS, evaluate_reply

HUNT_LIMITS = replace(
    DEFAULT_LIMITS,
    max_reply_bytes=1_048_576, max_expression_chars=131_072, max_ast_nodes=32_768,
    max_total_ast_nodes=262_144, max_ast_depth=48, max_bindings=512, max_parameters=256,
    max_rank=10, max_dimension=16_777_216, max_array_elements=16_777_216,
    max_total_input_elements=4_194_304, max_total_target_elements=2_097_152,
    max_retained_binding_elements=134_217_728, max_work=16_000_000_000, max_svd_dimension=1024,
)
FORWARD_LIMIT, MAX_BATCH, MAX_MODELS = 50, 8, 2


def plain(value):
    """JSON-safe copy (numpy scalars/arrays become Python numbers/lists)."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def construct(recipe, source, shapes):
    if isinstance(recipe, dict):
        text = json.dumps(recipe, allow_nan=False, separators=(",", ":"))
    elif isinstance(recipe, str):
        text = recipe
    else:
        raise ValueError("recipe must be a JSON object or JSON text")
    return evaluate_reply(text, source, {k: tuple(v) for k, v in shapes.items()}, limits=HUNT_LIMITS)


def load_cell(name):
    from weight_hunt import cells as registry
    registry.discover()
    return registry.get(name)


def load_private(private_dir):
    private_dir = Path(private_dir)
    meta = json.loads((private_dir / "cell.json").read_text())
    mod = load_cell(meta["cell"])
    bank = json.loads((private_dir / "bank.json").read_text())
    return mod, bank, private_dir


def source_arrays(mod, inst):
    return {k: np.asarray(v, dtype=np.float64) for k, v in mod.source_arrays(inst).items()}


def grade_recipe(mod, bank, d, recipe):
    """Same pass rule as weight_hunt.run.grade_recipe (kept in sync by hand)."""
    prim = mod.load_instance(bank["primary"], d)
    shapes = mod.solution_shapes(prim)

    def one(inst, src_inst=None):
        src = source_arrays(mod, src_inst or inst)
        try:
            params = construct(recipe, src, mod.solution_shapes(inst))
            return plain(mod.evaluate(inst, params))
        except Exception as exc:
            return {"valid": False, "success": False, "score": 0.0, "error": f"{type(exc).__name__}: {exc}"}

    primary = one(prim)
    fresh, refs = [], []
    for raw in bank["fresh"]:
        inst = mod.load_instance(raw, d)
        fresh.append(one(inst))
        refs.append(plain(mod.evaluate(inst, mod.reference_params(inst))))
    wrong = one(prim, mod.load_instance(bank["wrong"], d))
    feasible = [i for i, r in enumerate(refs) if r.get("success")]
    fresh_pass = sum(bool(fresh[i].get("success")) and not fresh[i].get("borderline") for i in feasible)
    rate = fresh_pass / len(feasible) if feasible else None
    passed = (bool(primary.get("success")) and not primary.get("borderline") and rate is not None
              and len(feasible) >= max(6, int(getattr(mod, 'MIN_REFERENCE_FEASIBLE_FRESH', 6))) and rate >= 0.8 and not wrong.get("success"))
    return {"primary": primary, "fresh": fresh, "fresh_references": refs, "wrong_source": wrong,
            "reference_feasible_fresh": len(feasible), "fresh_passed_of_feasible": fresh_pass, "fresh_pass_rate": rate,
            "passed": passed, "shapes": {k: list(v) for k, v in shapes.items()}}
