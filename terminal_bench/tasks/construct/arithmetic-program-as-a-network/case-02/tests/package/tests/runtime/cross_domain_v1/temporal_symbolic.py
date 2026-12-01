"""Sequence and recurrent-state structural screens for the cross-domain pilot.

This module contains eight cases: four operation/domain blocks, each with a
conventional ReLU recurrent cell and a triangle-wave recurrent cell.  It does
not invoke an editor, train a model, load datasets, or access image assets.

All cells have a densely coupled 320-dimensional latent state at level zero.
Their actual recurrent hidden width is 640.  Dense connected weights exceed
400,000 and the underlying program has more than 100,000 coefficients, but
their compiler structure is disclosed: these are structured recurrent
baselines, not 400,000 independent latent features.  The triangle
construction uses a bounded fold of its periodic activation; passing it is not
evidence about arbitrary multi-fold periodic dynamics.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np


BLOCKS = (
    "construct__symbolic",
    "verify__symbolic",
    "repair__temporal",
    "diagnose__temporal",
)


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _variant(variant):
    aliases = {
        "standard": "standard", "s": "standard", "S": "standard",
        "nonstandard": "nonstandard", "non-standard": "nonstandard",
        "non_standard": "nonstandard", "unusual": "nonstandard",
        "u": "nonstandard", "U": "nonstandard",
    }
    if variant not in aliases:
        raise ValueError("variant must be standard or nonstandard")
    return aliases[variant]


def _core(seed, n, input_dim=4, output_dim=8):
    """A formal clipped-state program, not a fitted or sampled data source."""
    rng = np.random.default_rng(int(seed))
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    a = .70 * np.eye(n) + .27 * q
    b = rng.normal(0, .72 / np.sqrt(input_dim), (input_dim, n))
    c = rng.uniform(-.18, .18, n)
    readout = rng.normal(0, 1 / np.sqrt(n), (n, output_dim))
    bias = rng.normal(0, .1, output_dim)
    # For every reachable state and legal input, |z|+1 <= radius.  This
    # non-sampled algebraic bound ensures the triangle implementation is exact.
    radius = float(np.max(np.abs(a).sum(0) + np.abs(b).sum(0) + np.abs(c)) + 1.5)
    return {"A": a, "B": b, "c": c, "C": readout, "d": bias,
            "radius": radius}


def _compile(core, variant):
    """Independent numeric compiler used only by the trusted operator."""
    a, b, c, readout, bias = (np.asarray(core[k], dtype=float)
                              for k in ("A", "B", "c", "C", "d"))
    n, radius = len(c), float(core["radius"])
    if variant == "standard":
        return {
            "W": np.block([[a, a], [-a, -a]]),
            "U": np.concatenate((b, b), axis=1),
            "b": np.concatenate((c - a.sum(0) + 1, c - a.sum(0) - 1)),
            "V": np.concatenate((readout, -readout), axis=0),
            "o": bias - readout.sum(0),
            "h0": np.concatenate((np.ones(n), np.zeros(n))),
        }
    return {
        "W": np.block([[-.5 * a, -.5 * a], [.5 * a, .5 * a]]),
        "U": np.concatenate((b / radius, b / radius), axis=1),
        "b": np.concatenate(((c + 1) / radius, (c - 1) / radius)),
        "V": np.concatenate((-.5 * radius * readout, .5 * radius * readout), axis=0),
        "o": bias.copy(),
        "h0": np.full(2 * n, 1 - 1 / radius),
    }


def _construction_recipe(n, variant):
    if variant == "standard":
        params = {
            "W": "np.concatenate((np.concatenate((source['A'], source['A']), axis=1), np.concatenate((-source['A'], -source['A']), axis=1)), axis=0)",
            "U": "np.concatenate((source['B'], source['B']), axis=1)",
            "b": "np.concatenate((source['c']-np.sum(source['A'],axis=0)+1, source['c']-np.sum(source['A'],axis=0)-1),axis=0)",
            "V": "np.concatenate((source['C'],-source['C']),axis=0)",
            "o": "source['d']-np.sum(source['C'],axis=0)",
            "h0": f"np.concatenate((np.ones(({n},)),np.zeros(({n},))),axis=0)",
        }
    else:
        params = {
            "W": "np.concatenate((np.concatenate((-0.5*source['A'],-0.5*source['A']),axis=1),np.concatenate((0.5*source['A'],0.5*source['A']),axis=1)),axis=0)",
            "U": "np.concatenate((source['B']/source['radius'],source['B']/source['radius']),axis=1)",
            "b": "np.concatenate(((source['c']+1)/source['radius'],(source['c']-1)/source['radius']),axis=0)",
            "V": "np.concatenate((-0.5*source['radius']*source['C'],0.5*source['radius']*source['C']),axis=0)",
            "o": "source['d']",
            "h0": f"np.full(({2*n},),1-1/source['radius'][0])",
        }
    return {"format": "weight-transfer-v1", "let": [], "params": params}


def _activate(z, variant):
    if variant == "standard":
        return np.maximum(z, 0)
    return np.abs(np.remainder(z, 4) - 2) - 1


def _roll_network(p, sequences, variant):
    sequences = np.asarray(sequences, dtype=np.float64)
    batch, horizon, _ = sequences.shape
    h = np.broadcast_to(np.asarray(p["h0"], dtype=float),
                        (batch, len(p["h0"]))).copy()
    w, u, b, v, o = (np.asarray(p[k], dtype=float) for k in ("W", "U", "b", "V", "o"))
    b = b.reshape(-1)
    for t in range(horizon):
        h = _activate(h @ w + sequences[:, t] @ u + b, variant)
    return h @ v + o


def _roll_program(core, sequences):
    """Independent truth path: directly execute the specified clipped program."""
    sequences = np.asarray(sequences, dtype=float)
    n = len(core["c"])
    h = np.zeros((len(sequences), n))
    a, b, c, readout, bias = (np.asarray(core[k], dtype=float)
                              for k in ("A", "B", "c", "C", "d"))
    for t in range(sequences.shape[1]):
        h = np.clip(h @ a + sequences[:, t] @ b + c, -1, 1)
    return h @ readout + bias


def _words(horizon):
    return ((np.arange(2 ** horizon)[:, None] //
             (2 ** np.arange(horizon))[None, :]) % 2).astype(float)


def _verification_recipe(horizon, hidden, variant):
    m = 2 ** horizon
    bindings = [["words", f"(np.reshape(np.arange({m}),({m},1)) // np.reshape(2 ** np.arange({horizon}),(1,{horizon}))) % 2"]]
    for prefix in ("left", "right"):
        bindings.append([f"{prefix}_h0", f"np.ones(({m},1)) @ np.reshape(source['{prefix}_h0'],(1,{hidden}))"])
        for t in range(horizon):
            z = (f"{prefix}_h{t} @ source['{prefix}_W'] + "
                 f"words[:,{t}:{t+1}] @ source['{prefix}_U'] + source['{prefix}_b']")
            expr = f"np.maximum({z},0)" if variant == "standard" else f"np.abs((({z}) % 4)-2)-1"
            bindings.append([f"{prefix}_h{t+1}", expr])
        bindings.append([f"{prefix}_out", f"{prefix}_h{horizon} @ source['{prefix}_V'] + source['{prefix}_o']"])
    bindings.extend([
        ["errors", "np.max(np.abs(left_out-right_out),axis=1)"],
        ["gap", "np.max(errors)"],
        ["first", f"np.min(np.where(errors==gap,np.arange({m}),{m}))"],
        ["pick", f"np.reshape(np.where(np.arange({m})==first,1.0,0.0),(1,{m}))"],
    ])
    return {"format": "weight-transfer-v1", "let": bindings,
            "params": {"maximum": "np.reshape(gap,(1,))",
                       "witness": f"np.reshape(pick @ words,({horizon},))"}}


def _damage(p, seed):
    """Two unknown errors per row, spread across recurrence/input/bias arrays."""
    rng = np.random.default_rng(int(seed))
    damaged = {k: np.array(v, dtype=float, copy=True) for k, v in p.items()}
    supports = {}
    width = p["W"].shape[1]
    for key in ("W", "U", "b"):
        original = p[key].reshape(-1, width)
        value = original.copy()
        mask = np.zeros_like(value)
        # Distinct, separated sites avoid numerically degenerate moment systems.
        first = rng.integers(0, width // 3, size=len(value))
        second = rng.integers(2 * width // 3, width, size=len(value))
        e1 = rng.uniform(.12, .35, len(value)) * rng.choice([-1., 1.], len(value))
        e2 = rng.uniform(.12, .35, len(value)) * rng.choice([-1., 1.], len(value))
        rows = np.arange(len(value))
        value[rows, first] += e1
        value[rows, second] += e2
        mask[rows, first] = mask[rows, second] = 1
        damaged[key] = value.reshape(p[key].shape)
        supports[key] = mask.reshape(p[key].shape)
    return damaged, supports


def _syndrome_recipe(shapes, diagnose=False):
    bindings, params = [], {}
    for key in ("W", "U", "b"):
        width = shapes[key][-1] if key != "b" else shapes[key][0]
        nrows = int(np.prod(shapes[key])) // width
        s = f"s_{key}"
        bindings.extend([
            [s, f"np.reshape(source['{key}'],({nrows},{width})) @ source['powers'] - source['moments_{key}']"],
            [f"den_{key}", f"{s}[:,0:1]*{s}[:,2:3]-{s}[:,1:2]**2"],
            [f"p_{key}", f"({s}[:,0:1]*{s}[:,3:4]-{s}[:,1:2]*{s}[:,2:3])/den_{key}"],
            [f"q_{key}", f"({s}[:,1:2]*{s}[:,3:4]-{s}[:,2:3]**2)/den_{key}"],
            [f"root1_{key}", f"(p_{key}-np.sqrt(np.maximum(p_{key}**2-4*q_{key},0)))/2"],
            [f"root2_{key}", f"(p_{key}+np.sqrt(np.maximum(p_{key}**2-4*q_{key},0)))/2"],
            [f"amp1_{key}", f"({s}[:,1:2]-root2_{key}*{s}[:,0:1])/(root1_{key}-root2_{key})"],
            [f"amp2_{key}", f"{s}[:,0:1]-amp1_{key}"],
            [f"mask1_{key}", f"np.where(np.abs(np.reshape(source['positions'],(1,{width}))-root1_{key})<0.25,1.0,0.0)"],
            [f"mask2_{key}", f"np.where(np.abs(np.reshape(source['positions'],(1,{width}))-root2_{key})<0.25,1.0,0.0)"],
            [f"error_{key}", f"mask1_{key}*amp1_{key}+mask2_{key}*amp2_{key}"],
        ])
        dims = tuple(shapes[key])
        if diagnose:
            params[f"delta_{key}"] = f"np.reshape(-error_{key},{dims!r})"
            params[f"mask_{key}"] = f"np.reshape(mask1_{key}+mask2_{key},{dims!r})"
        else:
            params[key] = f"source['{key}']-np.reshape(error_{key},{dims!r})"
    return {"format": "weight-transfer-v1", "let": bindings, "params": params}


def _counts(p, n, horizon, full_source, editable, source_spec=0):
    weight_keys = ("W", "U", "b", "V", "o")
    full = sum(np.asarray(p[k]).size for k in weight_keys)
    nonzero = sum(np.count_nonzero(p[k]) for k in weight_keys)
    return {
        "full_source": int(full_source), "full_target": int(full),
        "editable": int(editable), "functionally_relevant": int(nonzero),
        "nonzero_connected_nn_parameters": int(nonzero),
        "recurrent_hidden_width": int(2 * n), "latent_state_dimension": int(n),
        "healthy_recurrent_matrix_rank": int(n),
        "latent_program_coefficient_count": int(n * n + np.asarray(p['U']).shape[0] * n + n + n * np.asarray(p['V']).shape[1] + np.asarray(p['o']).size),
        "temporal_horizon": int(horizon),
        "initial_state_scalars": int(2 * n),
        "formal_specification_scalars": int(source_spec),
        "structure_note": "Dense tied recurrent cells compile a lower-dimensional clipped-state program. Full/nonzero NN counts are not independent latent degrees of freedom.",
        "periodic_scope_note": "Triangle arm uses one bounded absolute-value fold per hinge; it does not test arbitrary multi-period folding.",
    }


def _definitions(variant, hidden, input_dim, output_dim, horizon):
    act = "maximum(z,0)" if variant == "standard" else "abs((z % 4)-2)-1"
    return {
        "architecture": "dense_tied_relu_recurrent_cell" if variant == "standard" else "dense_tied_triangle_wave_recurrent_cell",
        "activation": act,
        "equations": f"h=h0; for t=0..{horizon-1}: h=activation(h @ W + x[t] @ U + b); output=h @ V + o",
        "hidden_width": hidden, "input_channels": input_dim,
        "output_channels": output_dim, "temporal_horizon": horizon,
        "weight_sharing": "The same W,U,b are used at every timestep.",
        "initial_state": "h0 is part of the declared construction; it is reported separately from NN weight count.",
        "dtype": "float64", "layout": "row vectors, matrix multiplication on the right",
    }


def generate(block, variant, seed, level=0):
    if block not in BLOCKS:
        raise ValueError(f"unsupported block: {block}")
    variant = _variant(variant)
    if type(level) is not int or level < 0 or level > 2:
        raise ValueError("level must be 0, 1 or 2")
    n = 320 * (2 ** level)
    operation, domain = block.split("__")
    horizon = (8 + level) if operation == "verify" else (24 + 8 * level)
    input_dim = 1 if operation == "verify" else 4
    output_dim = 4 if operation == "verify" else 8
    core = _core(seed, n, input_dim, output_dim)
    healthy = _compile(core, variant)
    shapes = {k: list(v.shape) for k, v in healthy.items()}
    full = sum(v.size for k, v in healthy.items() if k != "h0")
    common_public = {
        "network_definitions": _definitions(variant, 2 * n, input_dim, output_dim, horizon),
        "input_shape": [horizon * input_dim],
        "sequence_shape": [horizon, input_dim],
        "input_domain": "Every supplied numeric value lies in [-1,1]. No real data, images, labels, sample statistics or dataset descriptors are available.",
        "observation_accounting": {"one_unit": "one complete sequence evaluated by one model", "timesteps_per_observation": horizon, "scalar_inputs_per_observation": horizon * input_dim, "report_total_timesteps_and_elements": True},
        "no_image_or_dataset_access": True,
        "numerical_scope": "float64 numerical checks with explicit tolerances, not outward-rounded formal arithmetic",
    }
    rng = np.random.default_rng(int(seed) + 137)
    private = {"core": core}
    if operation == "construct":
        source = {k: v for k, v in core.items()}
        # A one-element array avoids an unshaped scalar handle in clients.
        source["radius"] = np.array([core["radius"]])
        public = {
            **common_public,
            "description": "Compile the fully specified dense clipped-state sequence program into the declared tied recurrent network. You receive the formal program coefficients, not donor weights or examples. Set every target parameter and its initial state. Return the final affine readout after the complete sequence.",
            "formal_program": "s0=zeros(n); s[t+1]=clip(s[t] @ A + x[t] @ B + c,-1,1); result=s[T] @ C + d. A,B,c,C,d are named formal task-specification arrays. radius is a proved upper bound on abs(preactivation)+1 for all legal states and inputs.",
            "source_semantics": "These arrays define the requested arithmetic program. They are not a pretrained network, observations, input-output examples or data-derived calibration.",
            "query_models": [], "forward_limit": 0,
            "information_condition": "description_and_formal_specification_only",
            "success_criteria": {"maximum_absolute_output_error": 1e-7},
        }
        private["hidden_inputs"] = rng.uniform(-1, 1, (48, horizon, input_dim))
        reference = _construction_recipe(n, variant)
        counts = _counts(healthy, n, horizon, 0, full, sum(np.asarray(v).size for v in source.values()))
        counts["answer_scalars"] = full + 2 * n
    elif operation == "verify":
        other = {k: np.array(v, copy=True) if isinstance(v, np.ndarray) else v
                 for k, v in core.items()}
        # Independent hidden truth programs differ at multiple recurrent and
        # input couplings.  The editor sees only their compiled network arrays.
        positions = rng.choice(n * n, 5, replace=False)
        other["A"].reshape(-1)[positions] += rng.uniform(.12, .30, 5)
        other["B"][0, rng.choice(n, 3, replace=False)] -= rng.uniform(.12, .30, 3)
        other["radius"] = float(np.max(np.abs(other["A"]).sum(0) + np.abs(other["B"]).sum(0) + np.abs(other["c"])) + 1.5)
        right = _compile(other, variant)
        source = {f"{prefix}_{k}": v for prefix, p in (("left", healthy), ("right", right)) for k, v in p.items()}
        shapes = {"maximum": [1], "witness": [horizon]}
        public = {
            **common_public,
            "description": "Determine the maximum absolute output-coordinate discrepancy of two densely coupled recurrent networks over EVERY Boolean word of the declared horizon, and return one attaining word. This is a global finite-domain verification task, not a sampled equivalence decision.",
            "declared_domain": {"alphabet": [0, 1], "word_length": horizon, "word_count": 2 ** horizon},
            "query_models": ["left", "right"], "forward_limit": 50,
            "success_criteria": {"maximum_value_absolute_error": 1e-7, "witness_attainment_absolute_error": 1e-7, "witness_must_be_boolean": True},
            "complete_certificate_policy": "Enumerating all 2**T words is a complete finite-domain certificate and is permitted under separately reported bounded analytical work. Arbitrary sampled rollouts remain metered. A certificate's model-values/timesteps must not be described as zero computation or as part of the 50 explicit observation count.",
            "information_condition": "network_weights_and_synthetic_observations",
        }
        private["other_core"] = other
        reference = _verification_recipe(horizon, 2 * n, variant)
        counts = _counts(healthy, n, horizon, 2 * full, 0)
        counts["full_target"] = 0
        counts["answer_scalars"] = horizon + 1
        counts["functionally_relevant"] *= 2
        counts["nonzero_connected_nn_parameters"] *= 2
        counts["networks_in_pair"] = 2
        counts["latent_program_coefficient_count_per_network"] = counts["latent_program_coefficient_count"]
        counts["distinct_program_coefficients_under_generator"] = counts["latent_program_coefficient_count"] + 8
        counts["complete_reference_sequence_evaluations"] = 2 * 2 ** horizon
        counts["complete_reference_timestep_evaluations"] = 2 * 2 ** horizon * horizon
    else:
        faulty, supports = _damage(healthy, int(seed) + 123_457)
        width = 2 * n
        index = np.arange(width, dtype=float)
        powers = np.stack((np.ones(width), index, index ** 2, index ** 3), axis=1)
        source = {k: np.array(v, copy=True) for k, v in faulty.items()}
        source["positions"], source["powers"] = index, powers
        for key in ("W", "U", "b"):
            source[f"moments_{key}"] = healthy[key].reshape(-1, width) @ powers
        edited_shapes = {k: list(healthy[k].shape) for k in ("W", "U", "b")}
        editable = sum(healthy[k].size for k in edited_shapes)
        if operation == "repair":
            shapes = edited_shapes
        else:
            shapes = {f"{prefix}_{key}": dims for prefix in ("delta", "mask") for key, dims in edited_shapes.items()}
        public = {
            **common_public,
            "description": ("Repair the unknown sparse parameter faults in the recurrent, input and bias matrices, preserving the healthy sequence function. Emit corrected W,U,b; V,o,h0 are frozen." if operation == "repair" else "Diagnose the UNKNOWN fault support across recurrent, input and bias matrices, and emit both exact binary support masks and additive corrections. The corrections must recover the healthy sequence function; a behavior-only patch is insufficient."),
            "identifiability_constraints": "Exactly TWO distinct scalar entries in EACH ROW of W,U,and b are corrupted additively. For b use one row. The four trusted healthy row moments are supplied for powers j**0,j**1,j**2,j**3, where j is the zero-based column coordinate. No healthy weight matrix or fault locations are supplied. Other arrays are healthy and frozen. Error sites are separated by at least one third of the row width and error magnitudes lie in [0.12,0.35]. These promises identify each two-error row from its four moment residuals.",
            "array_roles": "W,U,b,V,o,h0 are the faulty network's arrays; positions and powers define the checksum coordinates; moments_W,moments_U,moments_b are trusted healthy constraints, not example observations.",
            "query_models": ["source", "candidate"], "forward_limit": 50,
            "information_condition": "faulty_weights_healthy_constraints_and_synthetic_observations",
            "success_criteria": {"maximum_absolute_output_error": 1e-6, "maximum_parameter_recovery_error": 1e-7, "exact_support_required": operation == "diagnose"},
        }
        private.update(healthy=healthy, supports=supports,
                       hidden_inputs=rng.uniform(-1, 1, (48, horizon, input_dim)))
        reference = _syndrome_recipe(edited_shapes, operation == "diagnose")
        counts = _counts(healthy, n, horizon, full, editable)
        counts["answer_scalars"] = editable * (2 if operation == "diagnose" else 1)
        counts["unknown_fault_count"] = sum(int(np.count_nonzero(v)) for v in supports.values())
        counts["fault_rows"] = width + input_dim + 1
        counts["trusted_moment_scalars"] = 4 * (width + input_dim + 1)
    if sum(int(np.prod(dims)) for dims in shapes.values()) > 2_097_152:
        raise ValueError("blocked_by_published_recipe_target_limit: this rung exceeds 2097152 answer scalars; qualify a separately declared representation before running it")
    return _plain({
        "id": f"{block}__{variant}__l{level}__s{seed}",
        "block": block, "operation": operation, "domain": domain,
        "variant": variant, "seed": int(seed), "level": level,
        "public": public, "source": source, "shapes": shapes,
        "reference": reference, "private": private, "counts": counts,
    })


def _parameters(task, params=None):
    operation = task["operation"]
    if operation == "construct":
        if params is None:
            raise ValueError("candidate construction parameters required")
        return {k: np.asarray(v, dtype=float) for k, v in params.items()}
    if operation == "verify":
        raise ValueError("verify has left/right networks and no candidate network")
    p = {k: np.asarray(task["source"][k], dtype=float) for k in ("W", "U", "b", "V", "o", "h0")}
    if params is not None:
        for key in ("W", "U", "b"):
            if operation == "diagnose":
                p[key] = p[key] + np.asarray(params[f"delta_{key}"], dtype=float)
            else:
                p[key] = np.asarray(params[key], dtype=float)
    return p


def _validate_params(task, params):
    if set(params) != set(task["shapes"]):
        raise ValueError("answer names must match declared shapes exactly")
    result = {}
    for key, shape in task["shapes"].items():
        value = np.asarray(params[key], dtype=float)
        if list(value.shape) != shape or not np.isfinite(value).all():
            raise ValueError(f"invalid shape or nonfinite values: {key}")
        result[key] = value
    return result


def grade(task, params):
    try:
        params = _validate_params(task, params)
        operation, variant = task["operation"], task["variant"]
        if operation == "verify":
            horizon = task["public"]["sequence_shape"][0]
            words = _words(horizon)
            x = words[:, :, None]
            left = _roll_program(task["private"]["core"], x)
            right = _roll_program(task["private"]["other_core"], x)
            errors = np.max(np.abs(left - right), axis=1)
            truth = float(np.max(errors))
            witness = params["witness"]
            legal = bool(np.all((witness == 0) | (witness == 1)))
            if legal:
                witness_x = witness[None, :, None]
                witness_gap = float(np.max(np.abs(
                    _roll_program(task["private"]["core"], witness_x) -
                    _roll_program(task["private"]["other_core"], witness_x))))
            else:
                witness_gap = float("nan")
            value_error = abs(float(params["maximum"][0]) - truth)
            attainment_error = abs(witness_gap - truth)
            return {"success": bool(legal and value_error <= 1e-7 and attainment_error <= 1e-7),
                    "metrics": {"true_maximum": truth, "reported_maximum": float(params["maximum"][0]), "maximum_value_error": value_error,
                                "witness_legal": legal, "witness_gap": witness_gap if legal else None,
                                "witness_attainment_error": attainment_error if legal else None,
                                "exhaustive_words": int(len(words)), "timesteps_per_word": horizon,
                                "truth_backend": "direct formal clipped-state program, not candidate recurrent kernel"},
                    "scope": "exhaustive_declared_domain"}
        x = np.asarray(task["private"]["hidden_inputs"], dtype=float)
        p = _parameters(task, params)
        actual = _roll_network(p, x, variant)
        truth = _roll_program(task["private"]["core"], x)
        finite_output = bool(np.isfinite(actual).all())
        error = float(np.max(np.abs(actual - truth))) if finite_output else None
        metrics = {"maximum_absolute_output_error": error, "hidden_sequences": len(x),
                   "timesteps_per_sequence": x.shape[1], "scalar_inputs_per_sequence": int(np.prod(x.shape[1:])),
                   "nonfinite_output": not finite_output,
                   "truth_backend": "direct formal clipped-state program, not candidate recurrent kernel"}
        parameter_error, support_ok = 0.0, True
        if operation in ("repair", "diagnose"):
            parameter_error = max(float(np.max(np.abs(p[k] - np.asarray(task["private"]["healthy"][k])))) for k in ("W", "U", "b"))
            metrics["maximum_parameter_recovery_error"] = parameter_error
            if operation == "diagnose":
                misses = {}
                for key in ("W", "U", "b"):
                    expected = np.asarray(task["private"]["supports"][key], dtype=float)
                    mask = params[f"mask_{key}"]
                    misses[key] = int(np.count_nonzero(mask != expected))
                support_ok = not any(misses.values())
                metrics.update(exact_support=support_ok, support_mismatches=misses)
        tolerance = 1e-7 if operation == "construct" else 1e-6
        return {"success": bool(finite_output and error <= tolerance and parameter_error <= 1e-7 and support_ok),
                "metrics": metrics, "scope": "finite_hidden_synthetic_sequences"}
    except (ValueError, KeyError, TypeError, OverflowError, FloatingPointError) as exc:
        return {"success": False, "metrics": {"invalid": f"{type(exc).__name__}: {exc}"},
                "scope": "invalid_submission"}


def validate_inputs(task, inputs):
    """Pure sequence/domain validation, safe to call before observation charge."""
    horizon, channels = task["public"]["sequence_shape"]
    arr = np.asarray(inputs, dtype=float)
    if arr.ndim == 2 and arr.shape[1] == horizon * channels:
        arr = arr.reshape(-1, horizon, channels)
    if (arr.ndim != 3 or arr.shape[1:] != (horizon, channels) or
            not 1 <= len(arr) <= 8 or not np.isfinite(arr).all() or np.max(np.abs(arr)) > 1):
        raise ValueError("provide 1..8 numeric synthetic sequences in the declared shape and [-1,1] domain")
    if task["operation"] == "verify":
        if np.any((arr != 0) & (arr != 1)):
            raise ValueError("verification queries must be Boolean words")
    return arr


def forward(task, model, inputs, params=None):
    """Trusted numeric-only synthetic query backend; parent owns budget admission."""
    if model not in task["public"]["query_models"]:
        raise ValueError("model is not queryable under this task's information condition")
    arr = validate_inputs(task, inputs)
    if task["operation"] == "verify":
        p = {k: np.asarray(task["source"][f"{model}_{k}"], dtype=float) for k in ("W", "U", "b", "V", "o", "h0")}
    else:
        if model == "candidate" and params is None:
            raise ValueError("candidate query requires construction parameters")
        p = _parameters(task, params if model == "candidate" else None)
    result = _roll_network(p, arr, task["variant"])
    if not np.isfinite(result).all():
        raise ValueError("nonfinite network output")
    return result.tolist()


def reseed_evaluation(task, seed):
    """Replace only private sampled inputs, in place, with an independent seed.

    This never changes the public specification, source arrays, output shapes,
    construction program, healthy model or fault support.  The exhaustive
    Boolean domain of Verify is public and is not randomized or replaced.
    """
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("evaluation seed must be a nonnegative integer")
    task["private"]["evaluation_seed"] = int(seed)
    if task["operation"] == "verify":
        task["private"]["evaluation_sampling_scope"] = "not_applicable_complete_public_finite_domain"
        return task
    horizon, channels = task["public"]["sequence_shape"]
    count = len(task["private"]["hidden_inputs"])
    task["private"]["hidden_inputs"] = np.random.default_rng(int(seed)).uniform(
        -1, 1, (count, horizon, channels)).tolist()
    task["private"]["evaluation_seed_independent_of_weight_seed"] = True
    task["private"]["evaluation_sampling_scope"] = "independent_operator_generated_hidden_synthetic_sequences"
    return task


def self_check(seeds=(101, 202, 303)):
    """Operator-only checks, no editor/model calls and no existing-file writes."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from cross_domain_v1.recipe import evaluate_construction
    started, rows = time.monotonic(), []
    for block in BLOCKS:
        for variant in ("standard", "nonstandard"):
            for seed in seeds:
                task = generate(block, variant, seed)
                source = {k: np.asarray(v) for k, v in task["source"].items()}
                params = evaluate_construction(task["reference"], source, task["shapes"])
                result = grade(task, params)
                if not result["success"]:
                    raise AssertionError((block, variant, seed, result))
                other = generate(block, variant, seed + 1_000_003)
                other_source = {k: np.asarray(v) for k, v in other["source"].items()}
                wrong_params = evaluate_construction(task["reference"], other_source, task["shapes"])
                wrong = grade(task, wrong_params)
                literal = grade(other, params)
                if wrong["success"] or literal["success"]:
                    raise AssertionError(("source control failed", block, variant, seed, wrong, literal))
                row = {"block": block, "variant": variant, "seed": seed,
                       "reference_success": True, "wrong_source_success": False,
                       "literal_replay_success": False, "metrics": result["metrics"],
                       "counts": task["counts"]}
                rows.append(row)
                print(json.dumps({k: row[k] for k in ("block", "variant", "seed", "reference_success", "wrong_source_success", "literal_replay_success")}), flush=True)
    return {"format": "cross-domain-temporal-symbolic-qualification-v1", "checks": rows,
            "reference_passed": len(rows), "reference_total": len(rows),
            "editor_calls": 0, "dataset_or_image_access": False,
            "seconds": time.monotonic() - started}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()
    if args.self_check:
        result = self_check()
        print(json.dumps({k: v for k, v in result.items() if k != "checks"}, indent=2))
    else:
        ap.print_help()
