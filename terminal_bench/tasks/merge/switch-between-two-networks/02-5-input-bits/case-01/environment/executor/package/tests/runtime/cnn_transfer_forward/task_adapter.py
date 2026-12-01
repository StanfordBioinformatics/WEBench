"""Public-only CNN adapter and deterministic synthetic forward inputs.

This module reads only the three released public architecture/weight files.
It never opens datasets, private plans, labels, held-out scores or references.
Forward execution uses the frozen trusted core implementation, not source text
loaded from a job. A query evaluates exactly one network on one synthetic image.
The caller owns admission and accounting before calling forward_query().
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from weight_transfer import core


INPUT_SHAPE = (1, 3, 32, 32)
PATTERNS = ("constant", "noise", "stripes", "checkerboard", "impulse")
SYNTHETIC_REFERENCE = {
    "input_shape": list(INPUT_SHAPE),
    "range": [-1, 1],
    "patterns": {
        "constant": {"kind": "constant", "value": "scalar or RGB triple, default 0"},
        "noise": {"kind": "noise", "seed": "integer 0..2^32-1, default 0",
                  "low": "scalar, default -1", "high": "scalar, default 1"},
        "stripes": {"kind": "stripes", "axis": "x or y, default x",
                    "frequency": "integer cycles across 32 pixels, 1..16, default 4",
                    "phase": "radians, default 0", "background": "scalar or RGB triple, default 0",
                    "amplitude": "scalar or RGB triple, default 1"},
        "checkerboard": {"kind": "checkerboard", "frequency": "integer cells per axis, 1..16, default 8",
                        "phase": "0 or 1, default 0", "background": "scalar or RGB triple, default 0",
                        "amplitude": "scalar or RGB triple, default 1"},
        "impulse": {"kind": "impulse", "channel": "0..2, default 0", "row": "0..31, default 16",
                    "col": "0..31, default 16", "background": "scalar or RGB triple, default 0",
                    "amplitude": "change applied at that one pixel, default 1"},
    },
    "rules": [
        "All output pixels must remain within [-1,1]; out-of-range requests are rejected, not clipped.",
        "The same descriptor always gives the same image.",
        "No dataset images, original identities, class labels, ground truth, or hidden scores are exposed.",
        "One descriptor creates one image. Each evaluated model costs one forward evaluation.",
    ],
}


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return value


def _expected_spec(name):
    trusted = core.model_spec(name)
    return {"architecture": name, "forward": trusted["source"],
            "primitives": trusted["primitives"], "shapes": trusted["shapes"]}


def _validate_public_spec(spec, role):
    if not isinstance(spec, dict):
        raise ValueError(f"{role} architecture must be an object")
    name = spec.get("architecture")
    if role == "target" and name != "weird10":
        raise ValueError("target must be the original weird10 architecture")
    if role == "source" and name not in ("conv2", "conv3"):
        raise ValueError("source must be conv2 or conv3")
    if spec != _expected_spec(name):
        raise ValueError(f"{role} public architecture differs from the trusted frozen definition")
    return name


def load_public_task(folder):
    """Load a single opaque public job without examining adjacent/private files."""
    folder = Path(folder).resolve()
    if not re.fullmatch(r"[0-9a-f]{24}", folder.name):
        raise ValueError("public job directory must have a 24-hex opaque identity")
    names = ("source_spec.json", "target_spec.json", "source_weights.json")
    raw = {}
    for name in names:
        path = folder / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing or symlinked public input {name}")
        raw[name] = path.read_bytes()
    manifest_path = folder / "manifest.json"
    if manifest_path.exists():
        if manifest_path.is_symlink():
            raise ValueError("public manifest must not be a symlink")
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("job_id") != folder.name:
            raise ValueError("public manifest identity differs from directory")
        for name in names:
            if hashlib.sha256(raw[name]).hexdigest() != manifest.get("files", {}).get(name):
                raise ValueError(f"public manifest digest mismatch: {name}")
    source_spec, target_spec, weights = (json.loads(raw[name]) for name in names)
    source_name = _validate_public_spec(source_spec, "source")
    target_name = _validate_public_spec(target_spec, "target")
    if not isinstance(weights, dict):
        raise ValueError("source weights must be an object")
    if weights:
        weights = _plain(core.validate_params(source_name, weights))
    models = {}
    if weights:
        models["source"] = {"architecture": source_name, "input_shape": [3, 32, 32],
                            "output_shape": [2], "parameters": core.model_spec(source_name)["parameters"]}
    target = {"architecture": target_name, "input_shape": [3, 32, 32], "output_shape": [2],
              "shapes": target_spec["shapes"], "parameters": core.model_spec(target_name)["parameters"]}
    public = {"category": folder.name, "models": models, "target": target,
              "source_spec": source_spec, "target_spec": target_spec,
              "input_shape": [3, 32, 32], "output_shape": [2],
              "solution_shapes": target_spec["shapes"], "has_source_weights": bool(weights),
              "synthetic_input_protocol": copy.deepcopy(SYNTHETIC_REFERENCE),
              "output_semantics": "Two anonymous output logits; no class names or true labels.",
              "query_models": list(models) + ["target", "candidate"],
              "layer_statistics": "For each stage: shape and global mean/std/min/max; spatial stages also return per-channel mean/std/max. Final pooled features are returned. No dataset data or scores."}
    return {"id": folder.name, "category": folder.name, "public": public,
            "source_weights": weights,
            "public_input_hashes": {name: hashlib.sha256(raw[name]).hexdigest() for name in names}}


def public_task(task):
    return copy.deepcopy(task["public"])


def source_arrays(task):
    return {name: np.array(value, dtype=np.float64, copy=True) for name, value in task["source_weights"].items()}


def solution_shapes(task):
    return {name: tuple(shape) for name, shape in task["public"]["solution_shapes"].items()}


def from_solution(task, params):
    return {"params": _plain(params)}


def validate_submission(task, submission):
    if not isinstance(submission, dict) or set(submission) != {"params"}:
        raise ValueError("submission must contain exactly params")
    if not isinstance(submission["params"], dict):
        raise ValueError("params must be an object")
    return core.validate_params(task["public"]["target"]["architecture"], submission["params"])


def _number(value, name, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or not np.isrealobj(value):
        raise ValueError(f"{name} must be a finite real number")
    value = float(value)
    if not np.isfinite(value) or (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(f"{name} outside permitted range")
    return value


def _integer(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in {low}..{high}")
    return int(value)


def _rgb(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a real scalar or RGB triple")
    a = np.asarray(value)
    if a.dtype.kind not in "fiu" or a.shape not in ((), (3,)) or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite scalar or RGB triple")
    a = np.asarray(a, dtype=np.float64)
    if a.shape == ():
        a = np.repeat(a, 3)
    if np.any(np.abs(a) > 1):
        raise ValueError(f"{name} must be within [-1,1]")
    return a.reshape(1, 3, 1, 1)


def generate_input(spec):
    """Generate ONE finite float64 image, without randomness outside its seed."""
    if not isinstance(spec, dict) or not isinstance(spec.get("kind"), str):
        raise ValueError("synthetic input must be a descriptor with kind")
    kind = spec["kind"]
    allowed = {
        "constant": {"kind", "value"},
        "noise": {"kind", "seed", "low", "high"},
        "stripes": {"kind", "axis", "frequency", "phase", "background", "amplitude"},
        "checkerboard": {"kind", "frequency", "phase", "background", "amplitude"},
        "impulse": {"kind", "channel", "row", "col", "background", "amplitude"},
    }
    if kind not in allowed or set(spec) - allowed[kind]:
        raise ValueError("unknown pattern or unexpected descriptor fields")
    if kind == "constant":
        out = np.broadcast_to(_rgb(spec.get("value", 0), "value"), INPUT_SHAPE).copy()
    elif kind == "noise":
        seed = _integer(spec.get("seed", 0), "seed", 0, 2**32 - 1)
        low = _number(spec.get("low", -1), "low", -1, 1)
        high = _number(spec.get("high", 1), "high", -1, 1)
        if low > high:
            raise ValueError("noise low must not exceed high")
        out = np.random.default_rng(seed).uniform(low, high, INPUT_SHAPE)
    else:
        bg = _rgb(spec.get("background", 0), "background")
        out = np.broadcast_to(bg, INPUT_SHAPE).copy()
        if kind == "impulse":
            channel = _integer(spec.get("channel", 0), "channel", 0, 2)
            row = _integer(spec.get("row", 16), "row", 0, 31)
            col = _integer(spec.get("col", 16), "col", 0, 31)
            out[0, channel, row, col] += _number(spec.get("amplitude", 1), "amplitude", -2, 2)
        else:
            amplitude = _rgb(spec.get("amplitude", 1), "amplitude")
            frequency = _integer(spec.get("frequency", 4 if kind == "stripes" else 8), "frequency", 1, 16)
            yy, xx = np.mgrid[:32, :32]
            if kind == "stripes":
                axis = spec.get("axis", "x")
                if axis not in ("x", "y"):
                    raise ValueError("stripes axis must be x or y")
                phase = _number(spec.get("phase", 0), "phase", -1000, 1000)
                pattern = np.cos(2 * np.pi * frequency * (xx if axis == "x" else yy) / 32 + phase)
            else:
                phase = _integer(spec.get("phase", 0), "phase", 0, 1)
                pattern = 1 - 2 * ((xx * frequency // 32 + yy * frequency // 32 + phase) % 2)
            out += amplitude * pattern[None, None]
    if out.shape != INPUT_SHAPE or not np.isfinite(out).all() or np.any(out < -1 - 1e-14) or np.any(out > 1 + 1e-14):
        raise ValueError("synthetic pixels must remain within [-1,1]")
    return np.asarray(out, dtype=np.float64)


def _summary(name, value):
    if not np.isfinite(value).all():
        raise ValueError(f"nonfinite activation at {name}")
    # Normalize before moments to avoid overflow from finite large activations.
    scale = float(np.max(np.abs(value)))
    normalized = value / scale if scale else value
    result = {"name": name, "shape": list(value.shape),
              "mean": float(np.mean(normalized) * scale), "std": float(np.std(normalized) * scale),
              "min": float(np.min(value)), "max": float(np.max(value))}
    if value.ndim == 4:
        axes = (0, 2, 3)
        scales = np.max(np.abs(value), axis=axes, keepdims=True)
        n = np.divide(value, scales, out=np.zeros_like(value), where=scales != 0)
        vector_scales = scales.reshape(-1)
        result.update(channel_mean=(np.mean(n, axis=axes) * vector_scales).tolist(),
                      channel_std=(np.std(n, axis=axes) * vector_scales).tolist(),
                      channel_max=np.max(value, axis=axes).tolist())
    if not all(np.isfinite(result[key]) for key in ("mean", "std", "min", "max")):
        raise ValueError(f"nonfinite activation statistics at {name}")
    return result


def _tapped_forward(name, p, x):
    """Trusted copy of the frozen execution sequence; no extra forward calls."""
    scope = core._forward(name, "numpy").__globals__
    conv, relu, pool = scope["conv2d"], scope["relu"], scope["avgpool2"]
    stages = []

    def tap(label, value):
        stages.append(_summary(label, value))
        return value

    if name in ("conv2", "conv3"):
        h = tap("pool1", pool(relu(conv(x, p["w1"], p["b1"], pad=1))))
        h = tap("pool2", pool(relu(conv(h, p["w2"], p["b2"], pad=1))))
        if name == "conv3":
            h = tap("pool3", pool(relu(conv(h, p["w3"], p["b3"], pad=1))))
            f = tap("features", np.mean(h, axis=(2, 3)))
        else:
            f = tap("features", np.amax(h, axis=(2, 3)))
        y = tap("logits", f @ p["head"] + p["bias"])
    elif name == "weird10":
        tri, snake, softsign = scope["tri"], scope["snake"], scope["softsign"]
        h = tap("layer1_tri", tri(conv(x, p["w1"], p["b1"], pad=(0, 3))))
        h = tap("layer2_snake", snake(conv(h, p["w2"], p["b2"], stride=2, pad=(3, 0))))
        h = tap("layer3_abs", np.abs(conv(h, p["w3"], p["b3"], pad=2, dilation=2, groups=8)))
        h = tap("channel_reverse", scope["flip_channels"](h))
        h = tap("layer4_sin", np.sin(conv(h, p["w4"], p["b4"])))
        h = tap("layer5_product", conv(h, p["w5a"], p["b5a"], stride=2, pad=1) * conv(h, p["w5b"], p["b5b"], stride=2, pad=1))
        for i in range(2):
            h = tap(f"tied6_pass{i+1}", tri(conv(h, p["w6"], p["b6"], pad=1)))
        h = tap("layer8_snake", snake(conv(h, p["w8"], p["b8"], stride=2)))
        h = tap("layer9_softsign", softsign(conv(h, p["w9"], p["b9"], pad=1)))
        f = tap("features", np.amax(h, axis=(2, 3)) - np.mean(h, axis=(2, 3)))
        y = tap("logits", f @ p["w10"] + p["b10"])
    else:
        raise ValueError("unrecognized trusted model")
    return y, stages, f


def forward_query(task, model, x, submission=None):
    """Execute one admitted model/image query, returning only public outputs."""
    if model not in ("source", "target", "candidate"):
        raise ValueError("model must be source, target, or candidate")
    x = np.asarray(x, dtype=np.float64)
    if x.shape != INPUT_SHAPE or not np.isfinite(x).all() or np.any(np.abs(x) > 1 + 1e-14):
        raise ValueError("expected exactly one finite synthetic 32x32 RGB input in [-1,1]")
    if model == "source":
        if not task["source_weights"]:
            raise ValueError("no source network is present in this public job")
        name = task["public"]["source_spec"]["architecture"]
        params = core.validate_params(name, source_arrays(task))
    else:
        if submission is None:
            raise ValueError("candidate query requires a proposed target solution")
        name = task["public"]["target"]["architecture"]
        params = validate_submission(task, submission)
    with np.errstate(all="ignore"):
        output, stages, features = _tapped_forward(name, params, x)
    if output.shape != (1, 2) or not np.isfinite(output).all() or len(stages) * 4 > 64:
        raise ValueError("nonfinite or malformed forward result")
    return {"logits": output.tolist(), "pooled_features": features.tolist(), "layer_statistics": stages,
            "network_input_evaluations": 1,
            "contains_dataset_images": False, "contains_ground_truth_labels": False}
