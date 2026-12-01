"""Bounded weight algebra and explicit accounting for forward-assisted trials.

This module deliberately exposes no arbitrary Python execution.  Its tensor
language is the already-tested weight-transfer interpreter, with bounded limits
for the harder small-network tasks.  Source arrays and returned arrays are independent
copies.  Numerical algebra is not a proof that an editor did no hidden fitting;
the prompt, transcript audit, and task interpretation remain necessary.

A forward pass is ONE model on ONE input.  A source/candidate comparison on N
inputs costs 2*N.  Every accepted invocation is charged, including repetitions
and calls whose backend subsequently fails.  Charge after shape/model/request
validation but before executing any model.  Rejected requests never partly run.
Post-seal operator evaluation is separate and is not exposed to the editor.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from numbers import Integral
from typing import Any

import numpy as np

from ._tensor_dsl import (
    ConstructionError,
    DEFAULT_LIMITS,
    LANGUAGE_REFERENCE,
    evaluate_reply,
)


CONSTRUCTION_LIMITS = replace(
    DEFAULT_LIMITS,
    max_reply_bytes=1_048_576,
    max_expression_chars=131_072,
    max_ast_nodes=32_768,
    max_total_ast_nodes=262_144,
    max_ast_depth=48,
    max_bindings=512,
    max_parameters=256,
    max_rank=10,
    max_dimension=16_777_216,
    max_array_elements=16_777_216,
    max_total_input_elements=4_194_304,
    max_total_target_elements=2_097_152,
    max_retained_binding_elements=134_217_728,
    max_work=16_000_000_000,
    max_svd_dimension=1024,
)


def evaluate_construction(
    recipe: dict[str, Any] | str,
    source: Mapping[str, Any],
    shapes: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Interpret a strict weight-transfer-v1 recipe on supplied public tensors.

    Named outputs need not themselves be neural-network parameters: the same
    shape-checked API can produce a read-task coefficient matrix or a witness.
    A recipe is reusable on new source arrays without access to scored inputs.
    Strings may be raw JSON or one sole fenced JSON block.  Numeric constants
    inside ``params`` still need expression strings, e.g. ``"np.array([1])"``.
    """
    if isinstance(recipe, dict):
        try:
            text = json.dumps(recipe, allow_nan=False, separators=(",", ":"))
        except (TypeError, ValueError, RecursionError, OverflowError) as exc:
            raise ConstructionError(f"invalid recipe object: {exc}") from exc
    elif isinstance(recipe, str):
        text = recipe
    else:
        raise ConstructionError("recipe must be a JSON object or JSON text")
    return evaluate_reply(text, source, shapes, limits=CONSTRUCTION_LIMITS)


class ForwardBudgetError(ValueError):
    """Malformed or exhausted forward request; no part was charged/executed."""


def _positive_int(value: Any, name: str, maximum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ForwardBudgetError(f"{name} must be an integer")
    value = int(value)
    if not 1 <= value <= maximum:
        raise ForwardBudgetError(f"{name} must be between 1 and {maximum}")
    return value


class ForwardBudget:
    """Single-trial, maximum-50 counter with atomic batch admission.

    This is a trusted operator component, not a capability handed to arbitrary
    editor Python.  Persist ``snapshot()`` immediately after ``charge()`` before
    dispatching the accepted computation.  No refund method is provided.
    """

    def __init__(self, limit: int = 50, max_batch: int = 8, max_models: int = 2):
        self._limit = _positive_int(limit, "limit", 50)
        self._max_batch = _positive_int(max_batch, "max_batch", 8)
        self._max_models = _positive_int(max_models, "max_models", 2)
        self._used = 0
        self._events: list[dict[str, int]] = []

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def used(self) -> int:
        return self._used

    @property
    def remaining(self) -> int:
        return self._limit - self._used

    @property
    def max_batch(self) -> int:
        return self._max_batch

    @property
    def max_models(self) -> int:
        return self._max_models

    @property
    def events(self) -> list[dict[str, int]]:
        return [event.copy() for event in self._events]

    def charge(self, n_examples: int, n_models: int = 1) -> dict[str, int]:
        n_examples = _positive_int(n_examples, "n_examples", self._max_batch)
        n_models = _positive_int(n_models, "n_models", self._max_models)
        cost = n_examples * n_models
        if cost > self.remaining:
            raise ForwardBudgetError(
                f"forward budget exceeded: request costs {cost}, {self.remaining} remain"
            )
        self._used += cost
        event = {
            "query_number": len(self._events) + 1,
            "n_examples": n_examples,
            "n_models": n_models,
            "cost": cost,
            "used_after": self.used,
            "remaining_after": self.remaining,
        }
        self._events.append(event)
        return event.copy()

    def snapshot(self) -> dict[str, Any]:
        return {
            "format": "weight-engineering-forward-budget-v1",
            "unit": "one model evaluated on one input",
            "limit": self.limit,
            "max_batch": self.max_batch,
            "max_models": self.max_models,
            "used": self.used,
            "remaining": self.remaining,
            "events": self.events,
            "repeated_invocations_charged": True,
            "accepted_backend_errors_charged": True,
        }
