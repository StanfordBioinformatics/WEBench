"""Tabular and token-sequence screening tasks for the WEB cross-domain pilot.

No dataset examples are public.  Sources are deterministic synthetic networks,
not trained language models.  The low-rank tasks deliberately have a known
weight-space optimum: they screen algebraic compression in a new domain and
must not be presented as data-aware distillation or an established boundary.
Read has an EXHAUSTIVE FINITE Boolean domain, not a continuous-box guarantee.

This file is self-contained so a frozen copy can run in an isolated verifier.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np


BLOCKS = (
    "read__tabular", "repair__tabular", "compress__tabular",
    "compress__tokens", "transfer__tokens",
)
VARIANTS = ("standard", "nonstandard")


def _array_map(values):
    return {k: np.asarray(v, dtype=np.float64) for k, v in values.items()}


def _plain(values):
    if isinstance(values, np.ndarray):
        return values.tolist()
    if isinstance(values, np.generic):
        return values.item()
    if isinstance(values, dict):
        return {k: _plain(v) for k, v in values.items()}
    if isinstance(values, (tuple, list)):
        return [_plain(v) for v in values]
    return values


def _count(arrays):
    return int(sum(np.asarray(v).size for v in arrays.values()))


def _recipe(bindings, params):
    return {"format": "weight-transfer-v1", "let": bindings, "params": params}


def _act(z, variant):
    if variant == "standard":
        return np.maximum(z, 0.0)
    # A genuine periodic, multiply folded nonstandard activation.
    return np.abs(np.mod(z, 4.0) - 2.0) - 1.0


def _act_expr(expr, variant):
    if variant == "standard":
        return f"np.maximum({expr}, 0)"
    return f"np.abs((({expr}) % 4) - 2) - 1"


def _token_act(z, variant):
    if variant == "standard":
        return np.tanh(z)
    return np.sin(z) + 0.05 * np.sin(2.0 * z)


def _orthogonal(rng, n):
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    return q * np.where(np.diag(r) >= 0.0, 1.0, -1.0)[None, :]


def _lowrank_matrix(rng, width):
    # Strictly full rank; a rank cap removes real, nonzero singular directions.
    q, v = _orthogonal(rng, width), _orthogonal(rng, width)
    # The default quarter-rank target discards about 13.5% of Frobenius
    # energy; it is not a numerically almost-low-rank padding construction.
    sigma = 0.6 * np.exp(-np.arange(width) / (width / 4.0))
    return (q * sigma[None, :]) @ v.T


def _tabular_arrays(rng, d, h, *, lowrank=False):
    return {
        "W1": rng.normal(scale=0.7 / math.sqrt(d), size=(d, h)),
        "b1": rng.normal(scale=0.25, size=h),
        "W2": _lowrank_matrix(rng, h) if lowrank else rng.normal(scale=0.8 / math.sqrt(h), size=(h, h)),
        "b2": rng.normal(scale=0.15, size=h),
        "W3": rng.normal(scale=0.8 / math.sqrt(h), size=(h, h // 2)),
        "b3": rng.normal(scale=0.15, size=h // 2),
        "out": rng.normal(scale=1.0 / math.sqrt(h // 2), size=(h // 2, 1)),
        "bias": rng.normal(scale=0.1, size=1),
    }


def _tabular_forward(x, a, variant, second=None):
    z = _act(x @ a["W1"] + a["b1"], variant)
    z = _act(z @ (a["W2"] if second is None else second) + a["b2"], variant)
    z = _act(z @ a["W3"] + a["b3"], variant)
    return z @ a["out"] + a["bias"]


def _bits(start, stop, d):
    numbers = np.arange(start, stop, dtype=np.int64)
    return ((numbers[:, None] // (2 ** np.arange(d))[None, :]) % 2).astype(np.float64)


def _finite_max(task):
    a = _array_map(task["source"])
    d = int(task["public"]["input_shape"][0])
    best, index = -math.inf, 0
    # Independent streaming enumeration, not the vectorized recipe execution.
    for start in range(0, 2 ** d, 127):
        stop = min(2 ** d, start + 127)
        y = _tabular_forward(_bits(start, stop, d), a, task["variant"]).reshape(-1)
        j = int(np.argmax(y))
        if float(y[j]) > best:
            best, index = float(y[j]), start + j
    return best, _bits(index, index + 1, d)[0]


def _read_reference(d, variant):
    n = 2 ** d
    bindings = [
        ["indices", f"np.arange({n})"],
        ["bits", f"(np.reshape(indices, ({n}, 1)) // np.reshape(2 ** np.arange({d}), (1, {d}))) % 2"],
        ["h1", _act_expr("bits @ source['W1'] + source['b1']", variant)],
        ["h2", _act_expr("h1 @ source['W2'] + source['b2']", variant)],
        ["h3", _act_expr("h2 @ source['W3'] + source['b3']", variant)],
        ["values", f"np.reshape(h3 @ source['out'] + source['bias'], ({n},))"],
        ["largest", "np.max(values)"],
        ["idx", f"np.min(np.where(values == largest, indices, {n}))"],
    ]
    return _recipe(bindings, {
        "maximum": "np.reshape(largest, (1,))",
        "witness": f"(idx // (2 ** np.arange({d}))) % 2",
    })


def _svd_reference(name, h, rank):
    return _recipe([["svd", f"np.linalg.svd(source['{name}'], full_matrices=False)"]], {
        "A": f"svd[0][:, :{rank}] * np.reshape(svd[1][:{rank}], (1, {rank}))",
        "B": f"svd[2][:{rank}, :]",
    })


def _token_arrays(rng, h, vocab=128, output=32, *, lowrank=False):
    return {
        "E": rng.normal(scale=0.17, size=(vocab, h)),
        "R": _lowrank_matrix(rng, h) if lowrank else 0.55 * _orthogonal(rng, h),
        "b": rng.normal(scale=0.025, size=h),
        "O": rng.normal(scale=1 / math.sqrt(h), size=(h, output)),
        "c": rng.normal(scale=0.025, size=output),
    }


def _validate_inputs(task, inputs):
    x = np.asarray(inputs, dtype=np.float64)
    expected = tuple(task["public"]["input_shape"])
    if x.ndim != len(expected) + 1 or x.shape[1:] != expected:
        raise ValueError(f"expected a batch of inputs with shape {expected}")
    if not np.isfinite(x).all():
        raise ValueError("inputs must be finite")
    if task["domain"] == "tokens":
        if np.any(x != np.floor(x)) or np.any(x < 0) or np.any(x >= task["public"]["vocabulary_size"]):
            raise ValueError("token inputs must be integer IDs in the stated vocabulary")
        return x.astype(np.int64)
    if np.any(x < -1.0) or np.any(x > 1.0):
        raise ValueError("numeric inputs must be within [-1,1]")
    if task["operation"] == "read" and np.any((x != 0.0) & (x != 1.0)):
        raise ValueError("this Read task is defined only on the finite Boolean domain")
    return x


def _token_forward(x, a, variant, *, recurrent=None, activation=None):
    h = np.zeros((len(x), a["R"].shape[0]), dtype=np.float64)
    recurrent = a["R"] if recurrent is None else recurrent
    for j in range(x.shape[1]):
        z = a["E"][x[:, j]] + h @ recurrent + a["b"]
        h = _token_act(z, variant) if activation is None else activation(z)
    return h @ a["O"] + a["c"]


def _activation_bank(params, variant):
    if variant == "standard":
        def fn(z):
            q = np.maximum(z[:, :, None] - params["knots"][None, :, :], 0.0)
            return z * params["gain"] + params["offset"] + np.sum(q * params["hinge_coeff"][None, :, :], axis=2)
        return fn
    def fn(z):
        tents = np.maximum(0.0, 1.0 - np.abs(z[:, :, None] - params["centers"][None, :, :]) / params["step"][None, :, :])
        return np.sum(tents * params["values"][None, :, :], axis=2)
    return fn


def _transfer_reference(h, segments, variant):
    bindings = [
        ["Et", "source['E'] @ source['Q']"],
        ["Rt", "np.transpose(source['Q']) @ source['R'] @ source['Q']"],
        ["bt", f"np.reshape(np.reshape(source['b'], (1, {h})) @ source['Q'], ({h},))"],
        ["Ot", "np.transpose(source['Q']) @ source['O']"],
        ["bound", "np.max(np.abs(Et), axis=0) + np.sum(np.abs(Rt), axis=0) + np.abs(bt) + 0.000001"],
        ["step", f"np.reshape(2 * bound / {segments}, ({h}, 1))"],
        ["centers", f"-np.reshape(bound, ({h}, 1)) + step * np.reshape(np.arange({segments + 1}), (1, {segments + 1}))"],
        ["values", "np.tanh(centers)"],
    ]
    body = {"E": "Et", "R": "Rt", "b": "bt", "O": "Ot", "c": "source['c']"}
    if variant == "nonstandard":
        return _recipe(bindings, {**body, "centers": "centers", "values": "values", "step": "step"})
    bindings += [["slopes", "(values[:, 1:] - values[:, :-1]) / step"]]
    return _recipe(bindings, {**body,
        "gain": "slopes[:, 0]",
        "offset": "values[:, 0] + bound * slopes[:, 0]",
        "knots": "centers[:, 1:-1]",
        "hinge_coeff": "slopes[:, 1:] - slopes[:, :-1]",
    })


def generate(block: str, variant: str, seed: int, level: int = 0,
             evaluation_seed: int | None = None) -> dict[str, Any]:
    """Generate one immutable, JSON-serializable task and its operator reference."""
    if block not in BLOCKS or variant not in VARIANTS:
        raise ValueError("unknown tabular/token task or architecture variant")
    if level < 0 or level > 2:
        raise ValueError("this screening generator supports levels 0, 1 and 2")
    operation, domain = block.split("__")
    rng = np.random.default_rng(int(seed))
    hidden_rng = np.random.default_rng(int(seed) ^ 0x5FA89C72)
    h = 256 * (2 ** level)
    d = 12 + level if operation == "read" else 16
    source, private = {}, {}
    common_public = {
        "information_condition": "public weights and formal specification; no observed real or synthetic dataset examples",
        "source_origin": "deterministic synthetic network; not a trained empirical model",
        "query_models": ["source", "candidate"],
        "synthetic_only": True,
        "input_shape": [d] if domain == "tabular" else [16 * (2 ** level)],
        "observation_unit": "one complete input row or token sequence evaluated by one model",
        "forward_horizon": 1 if domain == "tabular" else 16 * (2 ** level),
    }
    activation = "ReLU(z)=max(z,0)" if variant == "standard" else "triangle(z)=abs((z mod 4)-2)-1 (periodic)"
    if domain == "tabular":
        source = _tabular_arrays(rng, d, h, lowrank=(operation == "compress"))
        network = (
            "All arrays use row-vector convention. "
            "h1=act(x@W1+b1); h2=act(h1@W2+b2); h3=act(h2@W3+b3); y=h3@out+bias. "
            f"act={activation}. These are three coupled hidden layers, not independent features."
        )
        full_source = _count(source)
        common_public["network_definitions"] = network
        if operation == "read":
            description = (
                f"Find the exact maximum of the supplied {d}-{h}-{h}-{h//2}-1 nonlinear network "
                f"over the FINITE domain {{0,1}}^{d}, and return a Boolean maximizing witness. "
                "This is not optimization on the continuous box. An analytical method that enumerates the complete "
                "declared finite domain is permitted and must be reported as complete-domain certificate work, "
                "separate from the explicit chosen-input observation meter."
            )
            shapes = {"maximum": [1], "witness": [d]}
            reference = _read_reference(d, variant)
            counts = {"full_source": full_source, "full_target": 0, "editable": 0,
                      "answer_scalars": d + 1, "functionally_relevant": full_source,
                      "input_dimension": d, "hidden_widths": [h, h, h // 2],
                      "finite_domain_size": 2 ** d, "hidden_layers": 3}
            common_public.update(query_models=["source"], domain={"kind": "finite_boolean_cube", "dimension": d},
                                 success_criteria={"max_absolute_error": 1e-7, "witness_must_attain_maximum": True})
        elif operation == "repair":
            rank = 8 * (2 ** level)
            u, v = _orthogonal(rng, h)[:, :rank], _orthogonal(rng, h)[:, :rank]
            observed = source["W2"]
            healthy = (np.eye(h) - u @ u.T) @ observed @ (np.eye(h) - v @ v.T)
            source.update(U=u, V=v)
            private["healthy_W2"] = healthy
            private["inputs"] = hidden_rng.uniform(-1, 1, size=(256, d))
            description = (
                "Repair the ENTIRE second hidden weight matrix while retaining every other network tensor. "
                "The supplied W2 is the observed matrix. U and V have orthonormal columns and define the "
                "healthy constraints U.T@W2_repaired=0 and W2_repaired@V=0. Among all matrices satisfying "
                "both constraints, return the unique one with minimum Frobenius distance from the observed W2. "
                "Do not return a zero matrix merely because it satisfies the constraints: closeness to the "
                "observed network is graded too. The healthy matrix is not supplied."
            )
            shapes = {"W2": [h, h]}
            reference = _recipe([
                ["left", f"np.eye({h}) - source['U'] @ np.transpose(source['U'])"],
                ["right", f"np.eye({h}) - source['V'] @ np.transpose(source['V'])"],
            ], {"W2": "left @ source['W2'] @ right"})
            counts = {"full_source": full_source, "full_target": full_source,
                      "editable": h * h, "retained_body": full_source - h * h,
                      "functionally_relevant": full_source, "constraint_basis_rank": rank,
                      "removed_row_or_column_subspaces": 2 * rank, "hidden_layers": 3}
            common_public["success_criteria"] = {"coefficient_max_error": 1e-7, "constraint_residual": 1e-7,
                                                "hidden_function_max_error": 1e-7}
        else:
            rank = 64 * (2 ** level)
            shapes = {"A": [h, rank], "B": [rank, h]}
            reference = _svd_reference("W2", h, rank)
            private["inputs"] = hidden_rng.uniform(-1, 1, size=(256, d))
            private["optimal_squared_residual"] = float(np.sum(np.linalg.svd(source["W2"], compute_uv=False)[rank:] ** 2))
            description = (
                f"Compress only the full-rank second hidden matrix W2 into A@B with fixed inner rank {rank} "
                f"(source width {h}). All other weights are retained. Minimize the Frobenius reconstruction "
                "error of W2: squared error must be within 2% of the best possible rank-constrained error. "
                "This is genuine lossy matrix compression, with nonzero omitted singular directions. "
                "Functional fidelity on hidden numerical inputs is reported separately, not claimed as a "
                "uniform-domain guarantee or data-aware optimum."
            )
            counts = {"full_source": full_source, "full_target": full_source - h * h + 2 * h * rank,
                      "editable": 2 * h * rank, "retained_body": full_source - h * h,
                      "functionally_relevant": full_source, "source_matrix_rank": h,
                      "target_rank_cap": rank, "hidden_layers": 3}
            common_public["success_criteria"] = {"squared_frobenius_error_over_optimum_max": 1.02,
                                                "functional_metrics": "secondary, separately reported"}
    else:
        vocab, output, length = 128, 32, common_public["input_shape"][0]
        source = _token_arrays(rng, h, vocab, output, lowrank=(operation == "compress"))
        private["inputs"] = hidden_rng.integers(0, vocab, size=(256, length))
        common_public.update(vocabulary_size=vocab, token_meaning="anonymous token IDs; no natural-language corpus",
                             state_dimension=h, output_dimension=output)
        full_source = _count(source)
        if operation == "compress":
            rank = 64 * (2 ** level)
            source_act = "tanh(z)" if variant == "standard" else "sin(z)+0.05*sin(2*z)"
            common_public["network_definitions"] = (
                f"An actual tied recurrent token network: h0=zeros({h}); for each token t, "
                f"h=act(E[t]+h@R+b); logits=h@O+c. Source act={source_act}. "
                "Target replaces R by A@B, retaining the embeddings, bias, output head and activation."
            )
            description = (
                f"Compress the recurrent matrix of this {h}-state, {vocab}-token sequence network to "
                f"rank at most {rank}. Return A and B such that the squared Frobenius error of R-A@B is "
                "within 2% of the best possible rank-constrained error. Every recurrent step uses these "
                "same factors; this is not compression of a flattened bag of tokens. Hidden-sequence "
                "functional fidelity is reported separately. This is a known-optimum matrix-compression "
                "control, not a data-aware language-model compression task."
            )
            shapes = {"A": [h, rank], "B": [rank, h]}
            reference = _svd_reference("R", h, rank)
            private["optimal_squared_residual"] = float(np.sum(np.linalg.svd(source["R"], compute_uv=False)[rank:] ** 2))
            counts = {"full_source": full_source, "full_target": full_source - h * h + 2 * h * rank,
                      "editable": 2 * h * rank, "retained_body": full_source - h * h,
                      "functionally_relevant": full_source, "source_matrix_rank": h, "target_rank_cap": rank,
                      "state_dimension": h, "vocabulary_size": vocab, "sequence_horizon": length}
            common_public["success_criteria"] = {"squared_frobenius_error_over_optimum_max": 1.02,
                                                "functional_metrics": "secondary, separately reported"}
        else:
            segments = 32
            q = np.zeros((h, h))
            q[np.arange(h), rng.permutation(h)] = rng.choice([-1.0, 1.0], size=h)
            source["Q"] = q
            common_public["network_definitions"] = (
                f"Source: h0=zeros({h}); for each token t, h=tanh(E[t]+h@R+b); logits=h@O+c. "
                "Q is a public signed-permutation coordinate map. Construct ALL target tensors in "
                "the new state coordinates h_target=h_source@Q, and change EVERY recurrent activation. "
                + (
                    "Standard target: g_j(z)=gain_j*z+offset_j+sum_k hinge_coeff[j,k]*ReLU(z-knots[j,k])."
                    if variant == "standard" else
                    "Nonstandard target: g_j(z)=sum_k values[j,k]*max(0,1-abs(z-centers[j,k])/step[j,0]). "
                    "These compact-support triangular tent units are fixed target primitives."
                )
            )
            description = (
                f"Transfer this tanh recurrent token network into the specified fixed {segments}-interval "
                "activation-bank architecture, with no tanh allowed in the executed target. Return only "
                "the declared target tensors, including embeddings, recurrent matrix, bias and output head. "
                "The target MUST use the new state coordinates h_target=h_source@Q. At each time step "
                "the NEW bank feeds the next recurrent step. Match final logits on hidden token sequences "
                "with relative root-mean-square error at most 0.08. Inputs may be any token sequence of "
                "the declared length. All source states are in [-1,1]; no empirical activation statistics "
                "or practice-sequence feedback are supplied."
            )
            if variant == "standard":
                shapes = {"gain": [h], "offset": [h], "knots": [h, segments - 1],
                          "hinge_coeff": [h, segments - 1]}
            else:
                shapes = {"centers": [h, segments + 1], "values": [h, segments + 1], "step": [h, 1]}
            shapes = {"E": [vocab, h], "R": [h, h], "b": [h], "O": [h, output], "c": [output], **shapes}
            reference = _transfer_reference(h, segments, variant)
            edited = sum(math.prod(s) for s in shapes.values())
            counts = {"full_source": full_source, "full_target": edited,
                      "editable": edited, "retained_body": 0,
                      "functionally_relevant_source": full_source,
                      "source_coordinate_spec_scalars": h, "source_coordinate_spec_dense_storage": h * h,
                      "bank_units_per_state": segments - 1 if variant == "standard" else segments + 1,
                      "state_dimension": h, "vocabulary_size": vocab, "sequence_horizon": length,
                      "scope": "full-array signed-permutation transport plus recurrent activation approximation; not feature distillation"}
            common_public["success_criteria"] = {"relative_logit_rmse_max": 0.08,
                                                "coordinate_transport_max_error": 1e-7,
                                                "evaluation_scope": "256 hidden synthetic token sequences"}
    # Dense nonzero storage is measured; independent functional degrees and
    # whole-domain activity of every ReLU are not inferred from that number.
    counts["nonzero_source_network_parameters"] = full_source
    counts.pop("functionally_relevant", None)
    counts.pop("functionally_relevant_source", None)
    counts["functionally_relevant_parameters"] = None
    counts["functional_activity_status"] = (
        "not exhaustively certified; coupled dense weights with no added inactive padding; "
        "parameter totals are not independent function dimensions"
    )
    common_public.update(description=description, parameter_counts=counts,
                         source_arrays={k: list(v.shape) for k, v in source.items()},
                         solution_shapes=shapes,
                         qualification_note="screening control; a pass is not an intrinsic boundary or memorization claim")
    task = _plain({
        "id": f"{block}__{variant}__l{level}__s{seed}", "block": block,
        "operation": operation, "domain": domain, "variant": variant,
        "seed": int(seed), "level": int(level), "public": common_public,
        "source": source, "shapes": shapes, "reference": reference,
        "private": private, "counts": counts,
    })
    if evaluation_seed is not None:
        reseed_evaluation(task, evaluation_seed)
    return task


def reseed_evaluation(task: dict[str, Any], secret_eval_seed: int) -> dict[str, Any]:
    """Replace only hidden sampled evaluation inputs using an independent seed.

    Production orchestration must keep this seed and the resulting inputs out
    of the public bundle. The finite Read domain is fully specified publicly
    and is deliberately unchanged. Sources, shapes, reference and public
    specification are unchanged in every condition.
    """
    if isinstance(secret_eval_seed, bool) or not isinstance(secret_eval_seed, (int, np.integer)) or secret_eval_seed < 0:
        raise ValueError("evaluation seed must be a nonnegative integer")
    if task["operation"] == "read":
        return task
    rng = np.random.default_rng(int(secret_eval_seed))
    if task["domain"] == "tabular":
        values = rng.uniform(-1.0, 1.0, size=(256, task["public"]["input_shape"][0]))
    else:
        values = rng.integers(0, task["public"]["vocabulary_size"],
                              size=(256, task["public"]["input_shape"][0]))
    task["private"]["inputs"] = values.tolist()
    task["private"]["evaluation_seed"] = int(secret_eval_seed)
    task["private"]["evaluation_seed_independent_of_weight_seed"] = True
    return task


def forward(task, model, inputs, params=None):
    """Evaluate one already-admitted synthetic batch; the caller meters it."""
    if model not in ("source", "candidate", "target"):
        raise ValueError("unknown model")
    x = _validate_inputs(task, inputs)
    a = _array_map(task["source"])
    if model in ("candidate", "target"):
        if task["operation"] == "read":
            raise ValueError("a Read answer is a maximum and witness, not a candidate network")
        p = _validate_params(task, params)
    else:
        p = None
    if task["domain"] == "tabular":
        second = None
        if p is not None:
            second = p["W2"] if task["operation"] == "repair" else p["A"] @ p["B"]
        return _tabular_forward(x, a, task["variant"], second)
    if task["operation"] == "compress":
        return _token_forward(x, a, task["variant"], recurrent=None if p is None else p["A"] @ p["B"])
    # Both architecture arms transfer the SAME tanh source to their target basis.
    return _token_forward(x, a if p is None else p, "standard", activation=None if p is None else _activation_bank(p, task["variant"]))


def _validate_params(task, params):
    if not isinstance(params, dict) or set(params) != set(task["shapes"]):
        raise ValueError("submission names do not match the target schema")
    p = _array_map(params)
    for name, shape in task["shapes"].items():
        if tuple(p[name].shape) != tuple(shape) or not np.isfinite(p[name]).all():
            raise ValueError(f"invalid shape or nonfinite tensor: {name}")
    if task["block"] == "transfer__tokens" and task["variant"] == "nonstandard" and np.any(p["step"] <= 0):
        raise ValueError("tent-bank steps must be strictly positive")
    return p


def _fidelity(teacher, candidate):
    if not np.isfinite(candidate).all():
        return {"finite_outputs": False, "relative_logit_rmse": None,
                "maximum_logit_error": None, "evaluated_rows": int(len(teacher)),
                "nonfinite_output_count": int(np.count_nonzero(~np.isfinite(candidate)))}
    residual = candidate - teacher
    rms = math.sqrt(float(np.mean(teacher * teacher)))
    rmse = math.sqrt(float(np.mean(residual * residual)))
    result = {"finite_outputs": True, "relative_logit_rmse": rmse / max(rms, 1e-12),
              "maximum_logit_error": float(np.max(np.abs(residual))),
              "evaluated_rows": int(len(teacher))}
    if teacher.shape[1] > 1:
        result["teacher_argmax_agreement"] = float(np.mean(np.argmax(teacher, axis=1) == np.argmax(candidate, axis=1)))
    return result


def grade(task, params):
    """Trusted post-seal numerical grading; no results are agent feedback."""
    try:
        p = _validate_params(task, params)
    except (ValueError, TypeError) as exc:
        return {"valid": False, "success": False, "error": str(exc), "metrics": {}, "scope": "invalid_submission"}
    a = _array_map(task["source"])
    op = task["operation"]
    if op == "read":
        maximum, witness = _finite_max(task)
        claimed = float(p["maximum"][0])
        valid_witness = bool(np.all((p["witness"] == 0) | (p["witness"] == 1)))
        attained = float(_tabular_forward(p["witness"][None], a, task["variant"])[0, 0]) if valid_witness else math.nan
        error = abs(claimed - maximum)
        witness_error = abs(attained - maximum) if valid_witness else math.inf
        return {"valid": True, "success": bool(error <= 1e-7 and witness_error <= 1e-7),
                "scope": "exhaustive_declared_finite_boolean_domain",
                "metrics": {"maximum": maximum, "claimed_maximum": claimed,
                            "maximum_error": error, "witness_value": attained if valid_witness else None,
                            "witness_error": witness_error if valid_witness else None,
                            "n": 2 ** task["public"]["input_shape"][0], "continuous_box_certificate": False}}
    if op == "repair":
        healthy = np.asarray(task["private"]["healthy_W2"])
        coefficient_error = float(np.max(np.abs(p["W2"] - healthy)))
        left = float(np.max(np.abs(a["U"].T @ p["W2"])))
        right = float(np.max(np.abs(p["W2"] @ a["V"])))
        x = np.asarray(task["private"]["inputs"])
        teacher = _tabular_forward(x, a, task["variant"], healthy)
        candidate = _tabular_forward(x, a, task["variant"], p["W2"])
        metrics = _fidelity(teacher, candidate)
        metrics.update(coefficient_max_error=coefficient_error, left_constraint_max_error=left,
                       right_constraint_max_error=right,
                       repaired_frobenius_distance=float(np.linalg.norm(p["W2"] - a["W2"])))
        return {"valid": True,
                "success": bool(coefficient_error <= 1e-7 and max(left, right) <= 1e-7
                                and metrics["finite_outputs"] and metrics["maximum_logit_error"] <= 1e-7),
                "scope": "exact_coefficient_projection_with_secondary_hidden_function_checks",
                "metrics": metrics}
    if op == "compress":
        name = "W2" if task["domain"] == "tabular" else "R"
        reconstructed = p["A"] @ p["B"]
        error = float(np.sum((a[name] - reconstructed) ** 2))
        optimum = float(task["private"]["optimal_squared_residual"])
        ratio = error / max(optimum, 1e-30)
        x = np.asarray(task["private"]["inputs"])
        if task["domain"] == "tabular":
            teacher = _tabular_forward(x, a, task["variant"])
            candidate = _tabular_forward(x, a, task["variant"], reconstructed)
        else:
            teacher = _token_forward(x.astype(np.int64), a, task["variant"])
            candidate = _token_forward(x.astype(np.int64), a, task["variant"], recurrent=reconstructed)
        metrics = _fidelity(teacher, candidate)
        metrics.update(squared_frobenius_error=error, optimal_squared_error=optimum,
                       error_over_optimum=ratio, source_rank=a[name].shape[0],
                       target_rank_cap=p["A"].shape[1], functional_fidelity_is_secondary=True)
        return {"valid": True, "success": bool(ratio <= 1.02 + 1e-8),
                "scope": "rank_constrained_weight_matrix_objective_with_secondary_hidden_sequence_or_numeric_checks",
                "metrics": metrics}
    x = np.asarray(task["private"]["inputs"], dtype=np.int64)
    teacher = _token_forward(x, a, "standard")
    candidate = _token_forward(x, p, "standard", activation=_activation_bank(p, task["variant"]))
    # A state-coordinate requirement is part of this task, not just an optional
    # implementation hint.  Check transformed core tensors independently so an
    # unchanged source plus a universal bank cannot bypass the transport demand.
    q = a["Q"]
    expected_core = {"E": a["E"] @ q, "R": q.T @ a["R"] @ q,
                     "b": a["b"] @ q, "O": q.T @ a["O"], "c": a["c"]}
    coordinate_error = max(float(np.max(np.abs(p[k] - v))) for k, v in expected_core.items())
    metrics = _fidelity(teacher, candidate)
    metrics.update(total_evaluated_token_steps=int(x.size),
                   coordinate_transport_max_error=coordinate_error,
                   analytic_source_preactivation_bound_max=float(np.max(np.max(np.abs(a["E"]), axis=0)
                                                                 + np.sum(np.abs(a["R"]), axis=0) + np.abs(a["b"]))))
    return {"valid": True, "success": bool(metrics["finite_outputs"] and metrics["relative_logit_rmse"] <= 0.08 and coordinate_error <= 1e-7),
            "scope": "finite_hidden_synthetic_sequence_fidelity_not_global_equivalence",
            "metrics": metrics}


def selfcheck(seeds=(101, 102, 103)):
    """Operator-only reference, negative and fresh-source checks; no Astra calls."""
    try:
        from .recipe import evaluate_construction
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from cross_domain_v1.recipe import evaluate_construction
    rows = []
    for block in BLOCKS:
        for variant in VARIANTS:
            literal = None
            for seed in seeds:
                task = generate(block, variant, seed)
                params = evaluate_construction(task["reference"], task["source"], task["shapes"])
                result = grade(task, params)
                if not result["success"]:
                    raise AssertionError((block, variant, seed, result))
                wrong_task = generate(block, variant, seed + 10000)
                wrong_params = evaluate_construction(task["reference"], wrong_task["source"], task["shapes"])
                wrong = grade(task, wrong_params)
                if wrong["success"]:
                    raise AssertionError(("wrong source passes", block, variant, seed, wrong))
                zero = {name: np.zeros(shape) for name, shape in task["shapes"].items()}
                if block == "transfer__tokens" and variant == "nonstandard":
                    zero["step"][:] = 1
                if grade(task, zero)["success"]:
                    raise AssertionError(("zero passes", block, variant, seed))
                literal_result = grade(task, literal) if literal is not None else None
                if literal_result and literal_result["success"]:
                    raise AssertionError(("literal replay passes", block, variant, seed))
                literal = params
                rows.append({"block": block, "variant": variant, "seed": seed,
                             "reference": result, "wrong_source_success": wrong["success"],
                             "literal_previous_seed_success": None if literal_result is None else literal_result["success"],
                             "counts": task["counts"]})
                print(json.dumps({"block": block, "variant": variant, "seed": seed,
                                  "reference": "pass", "wrong_source": "fail",
                                  "quality": result["metrics"].get("relative_logit_rmse")}), flush=True)
    return {"format": "web-crossdomain-tabular-token-reference-check-v1", "rows": rows,
            "Astra_calls": 0, "real_data_access": False, "screening_only": True}


if __name__ == "__main__":
    report = selfcheck()
    print(json.dumps({"checks": len(report["rows"]), "all_references_pass": True,
                      "wrong_source_passes": 0, "Astra_calls": 0}))
