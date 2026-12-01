"""Shared helpers: JSON conversion, task loading, recipe evaluation, grading."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from weight_boundary import tasks
from weight_boundary.protocol import evaluate_construction

FORWARD_LIMIT = 50
MAX_BATCH = 8
MAX_MODELS = 2
ALGEBRA_LIMIT = 32  # informational: the open-tools track does not meter algebra


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def configure_assets(path):
    from weight_boundary import cnn_common
    cnn_common.configure_assets(path)


def load_task(path):
    return json.loads(Path(path).read_text())


def is_cnn(task):
    return task.get("public", {}).get("input_protocol") == "cnn_descriptors"


def donor_index(task):
    return int(task["private"]["donor_index"]) if is_cnn(task) else None


def donor_count():
    from weight_boundary import cnn_common
    return len(cnn_common.manifest()["donors"])


def public_bundle(task):
    """Everything the agent may see: public task, source arrays, target shapes."""
    public = plain(tasks.public_task(task))
    initial = int(public.get("initial_forward_evaluations", 0))
    return {
        "format": "web-bench-public-v1",
        "category": task["category"],
        "level": task["level"],
        "public": public,
        "source": plain(tasks.source_arrays(task)),
        "solution_shapes": plain(tasks.solution_shapes(task)),
        "forward_budget": {"limit": FORWARD_LIMIT, "initially_charged": initial,
                           "max_batch": MAX_BATCH, "max_models": MAX_MODELS},
    }


def parse_recipe(text_or_obj):
    if isinstance(text_or_obj, (dict, str)):
        return text_or_obj
    raise ValueError("recipe must be a JSON object or JSON text")


def build_submission(task, recipe, source_override=None):
    """Interpret a recipe on the task's source arrays and validate the result."""
    source = tasks.source_arrays(task) if source_override is None else source_override
    params = evaluate_construction(recipe, source, tasks.solution_shapes(task))
    submission = tasks.from_solution(task, params)
    tasks.validate_submission(task, submission)
    return submission


GRADE_ERRORS = (ValueError, KeyError, TypeError, IndexError, OverflowError, FloatingPointError)


def grade(task, recipe, source_override=None):
    try:
        submission = build_submission(task, recipe, source_override)
        return {"valid": True, **plain(tasks.evaluate(task, submission))}
    except GRADE_ERRORS as exc:
        return {"valid": False, "success": False, "error": f"{type(exc).__name__}: {exc}"}
    except Exception as exc:  # interpreter ConstructionError and friends
        return {"valid": False, "success": False, "error": f"{type(exc).__name__}: {exc}"}


def fresh_seed_list(master_seed, n=10):
    """Deterministic fresh-instance seeds from a private master seed."""
    rng = np.random.default_rng(int(master_seed))
    return [int(s) for s in rng.integers(0, 2**32, size=n)]


def fresh_task(primary, raw_seed, index):
    """Generate a fresh same-family instance.

    CNN panels follow the frozen stratification rule of the original study:
    the first two draws keep the primary donor (new representation seed);
    later draws rotate through the other trained donors (different function).
    Fresh CNN grading uses at most 128 held-out images per instance.
    """
    category, level = primary["category"], primary["level"]
    seed = int(raw_seed)
    relation = "different_numeric_instance"
    if is_cnn(primary):
        count = donor_count()
        original = donor_index(primary)
        wanted = original if index < 2 else (original + 1 + (index - 2) % (count - 1)) % count
        seed = (seed // count) * count + wanted
        relation = "same_donor_representation" if wanted == original else "different_donor_function"
    task = tasks.generate(category, seed, level)
    if is_cnn(task):
        task["private"]["evaluation_n"] = min(int(task["private"].get("evaluation_n", 512)), 128)
    return task, relation
