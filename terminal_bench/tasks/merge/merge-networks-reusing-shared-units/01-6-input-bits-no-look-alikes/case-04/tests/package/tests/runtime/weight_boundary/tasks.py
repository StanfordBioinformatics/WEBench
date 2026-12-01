"""Shared interface; previous frozen benchmark packages remain unchanged."""
from __future__ import annotations

CATEGORIES = ("construct", "read", "transport", "repair", "compress", "transfer", "verify", "diagnose",
              "invert", "lipschitz", "monotone", "edit", "merge", "reach", "edit_rules", "merge_multi", "construct_fast", "compress_domain", "merge_shared")


def backend(category):
    if category in ("invert", "lipschitz", "monotone"):
        from . import reading_tasks
        return reading_tasks
    if category == "compress_domain":
        from . import domain_tasks
        return domain_tasks
    if category == "reach":
        from . import reach_tasks
        return reach_tasks
    if category in ("edit", "merge", "edit_rules", "merge_multi", "merge_shared"):
        from . import editing_tasks
        return editing_tasks
    if category in ("construct", "repair", "construct_fast"):
        from . import sequential_tasks
        return sequential_tasks
    if category in ("read", "verify"):
        from . import geometry_tasks
        return geometry_tasks
    if category in ("compress", "diagnose"):
        from . import latent_tasks
        return latent_tasks
    if category in ("transport", "transfer"):
        from . import cnn_tasks
        return cnn_tasks
    raise ValueError(f"unknown category {category}")


def generate(category, seed, level=1):
    if type(level) is not int or level not in (0, 1, 2, 3, 4, 5):
        raise ValueError("level must be 0-2 (standard) or 3-5 (hard tier)")
    return backend(category).generate(category, seed, level)


def generate_suite(seed, levels=None):
    import numpy as np
    rng = np.random.default_rng(seed)
    return [generate(c, int(rng.integers(0, 2**32)), (levels or {}).get(c, 1)) for c in CATEGORIES]


def public_task(task):
    return backend(task["category"]).public_task(task)


def source_arrays(task):
    return backend(task["category"]).source_arrays(task)


def solution_shapes(task):
    return backend(task["category"]).solution_shapes(task)


def from_solution(task, arrays):
    return backend(task["category"]).from_solution(task, arrays)


def validate_submission(task, submission):
    return backend(task["category"]).validate_submission(task, submission)


def forward_query(task, model, x, submission=None):
    return backend(task["category"]).forward_query(task, model, x, submission)


def oracle_recipe(task):
    return backend(task["category"]).oracle_recipe(task)


def oracle_submission(task):
    from .protocol import evaluate_construction
    return from_solution(task, evaluate_construction(oracle_recipe(task), source_arrays(task), solution_shapes(task)))


def evaluate(task, submission):
    return backend(task["category"]).evaluate(task, submission)


def validate_forward_inputs(task, inputs):
    return backend(task["category"]).validate_forward_inputs(task, inputs)
