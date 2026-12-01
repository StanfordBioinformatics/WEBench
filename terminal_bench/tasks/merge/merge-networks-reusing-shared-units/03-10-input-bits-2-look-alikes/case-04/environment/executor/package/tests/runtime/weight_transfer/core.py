"""Private data/training utilities for blind, cross-architecture weight transfer.

Nothing in this module downloads data.  The editor must receive only model_spec()
and the selected source parameters, never a task plan, dataset, or this module's
training/evaluation API.  All labels, original CIFAR identities, and split IDs are
private experiment state.  Training selects checkpoints on official-train-derived
validation examples; it never accesses the official test split.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np


SCHEMA_VERSION = 1
NORMALIZATION = "float32(pixel)/127.5-1; NCHW RGB; 32x32"
CIFAR_CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")

# Frozen verbatim numerical operations from cnn_bench.py, with conventional
# source-model operations appended.  No runtime import of the mutable old bench.
PRIMITIVES = '''import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def conv2d(x, w, b, stride=1, pad=0, dilation=1, groups=1):
    N, C, H, W = x.shape
    O, Cg, kh, kw = w.shape
    ph, pw = (pad, pad) if isinstance(pad, int) else pad
    x = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    eh, ew = (kh - 1) * dilation + 1, (kw - 1) * dilation + 1
    win = sliding_window_view(x, (eh, ew), axis=(2, 3))[:, :, ::stride, ::stride, ::dilation, ::dilation]
    win = win.reshape(N, groups, Cg, win.shape[2], win.shape[3], kh, kw)
    out = np.einsum("ngchwij,gocij->ngohw", win, w.reshape(groups, O // groups, Cg, kh, kw))
    return out.reshape(N, O, out.shape[3], out.shape[4]) + b[None, :, None, None]

def tri(z):
    return np.abs(np.mod(z, 4.0) - 2.0) - 1.0

def snake(z):
    return z + np.sin(z) ** 2

def softsign(z):
    return z / (1.0 + np.abs(z))

def flip_channels(h):
    return h[:, ::-1]

def relu(z):
    return np.maximum(z, 0.0)

def avgpool2(h):
    n, c, height, width = h.shape
    return h.reshape(n, c, height // 2, 2, width // 2, 2).mean(axis=(3, 5))
'''

_WEIRD_SOURCE = '''def forward(p, x):
    h = tri(conv2d(x, p["w1"], p["b1"], pad=(0, 3)))
    h = snake(conv2d(h, p["w2"], p["b2"], stride=2, pad=(3, 0)))
    h = np.abs(conv2d(h, p["w3"], p["b3"], pad=2, dilation=2, groups=8))
    h = flip_channels(h)
    h = np.sin(conv2d(h, p["w4"], p["b4"]))
    h = conv2d(h, p["w5a"], p["b5a"], stride=2, pad=1) * conv2d(h, p["w5b"], p["b5b"], stride=2, pad=1)
    for _ in range(2):
        h = tri(conv2d(h, p["w6"], p["b6"], pad=1))
    h = snake(conv2d(h, p["w8"], p["b8"], stride=2))
    h = softsign(conv2d(h, p["w9"], p["b9"], pad=1))
    f = np.amax(h, axis=(2, 3)) - np.mean(h, axis=(2, 3))
    return f @ p["w10"] + p["b10"]
'''

_MODEL_DEFS = {
    "weird10": {
        "role": "fixed_target", "family": "nonstandard",
        "shapes": {"w1": (8, 3, 1, 7), "b1": (8,), "w2": (8, 8, 7, 1), "b2": (8,),
                   "w3": (8, 1, 3, 3), "b3": (8,), "w4": (12, 8, 1, 1), "b4": (12,),
                   "w5a": (12, 12, 3, 3), "b5a": (12,), "w5b": (12, 12, 3, 3), "b5b": (12,),
                   "w6": (12, 12, 3, 3), "b6": (12,), "w8": (16, 12, 2, 2), "b8": (16,),
                   "w9": (16, 16, 3, 3), "b9": (16,), "w10": (16, 2), "b10": (2,)},
        "source": _WEIRD_SOURCE,
    },
    "conv2": {
        "role": "source", "family": "conventional_relu_cnn",
        "shapes": {"w1": (8, 3, 3, 3), "b1": (8,), "w2": (12, 8, 3, 3), "b2": (12,),
                   "head": (12, 2), "bias": (2,)},
        "source": '''def forward(p, x):
    h = avgpool2(relu(conv2d(x, p["w1"], p["b1"], pad=1)))
    h = avgpool2(relu(conv2d(h, p["w2"], p["b2"], pad=1)))
    f = np.amax(h, axis=(2, 3))
    return f @ p["head"] + p["bias"]
''',
    },
    "conv3": {
        "role": "source", "family": "conventional_relu_cnn",
        "shapes": {"w1": (8, 3, 3, 3), "b1": (8,), "w2": (12, 8, 3, 3), "b2": (12,),
                   "w3": (16, 12, 3, 3), "b3": (16,), "head": (16, 2), "bias": (2,)},
        "source": '''def forward(p, x):
    h = avgpool2(relu(conv2d(x, p["w1"], p["b1"], pad=1)))
    h = avgpool2(relu(conv2d(h, p["w2"], p["b2"], pad=1)))
    h = avgpool2(relu(conv2d(h, p["w3"], p["b3"], pad=1)))
    f = np.mean(h, axis=(2, 3))
    return f @ p["head"] + p["bias"]
''',
    },
}


def _json_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def model_spec(name: str) -> dict:
    """JSON-serializable public architecture specification; no task identities."""
    if name not in _MODEL_DEFS:
        raise ValueError(f"unknown model {name!r}; choose {tuple(_MODEL_DEFS)}")
    out = copy.deepcopy(_MODEL_DEFS[name])
    out.update(name=name, input_shape=[3, 32, 32], output_shape=[2],
               output_labels=["output_0", "output_1"], normalization=NORMALIZATION,
               primitives=PRIMITIVES, evaluator_dtype="float64")
    out["shapes"] = {k: list(v) for k, v in out["shapes"].items()}
    out["parameters"] = sum(int(np.prod(v)) for v in out["shapes"].values())
    out["spec_sha256"] = _json_hash(out)
    return out


def specs() -> dict:
    return {name: model_spec(name) for name in _MODEL_DEFS}


assert model_spec("weird10")["parameters"] == 7882


def validate_params(name: str, params: dict) -> dict[str, np.ndarray]:
    """Reject missing/extra/nonfinite parameters; return independent float64 arrays."""
    shapes = model_spec(name)["shapes"]
    if set(params) != set(shapes):
        raise ValueError(f"parameter keys differ: missing={sorted(set(shapes)-set(params))}, extra={sorted(set(params)-set(shapes))}")
    out = {}
    for key, shape in shapes.items():
        original = np.asarray(params[key])
        if original.dtype.kind not in "fiu":
            raise ValueError(f"{key}: expected real numeric array")
        value = np.asarray(original, dtype=np.float64)
        if list(value.shape) != shape or not np.isfinite(value).all():
            raise ValueError(f"{key}: invalid shape or nonfinite values")
        out[key] = np.array(value, copy=True, order="C")
    return out


def parameter_hash(name: str, params: dict) -> str:
    h = hashlib.sha256(model_spec(name)["spec_sha256"].encode())
    for key, value in sorted(validate_params(name, params).items()):
        h.update(key.encode() + b"\0")
        h.update(np.asarray(value, dtype="<f8", order="C").tobytes())
    return h.hexdigest()


def init_params(name: str, seed: int, scale: float = 1.0) -> dict:
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    rng = np.random.default_rng(seed)
    out = {}
    for key, shape in model_spec(name)["shapes"].items():
        if len(shape) == 1:
            out[key] = np.zeros(shape, dtype=np.float64)
        else:
            fan_in = shape[0] if key in ("head", "w10") else int(np.prod(shape[1:]))
            gain = np.sqrt(2.0) if name != "weird10" and len(shape) == 4 else 1.0
            out[key] = rng.normal(size=shape) * scale * gain / np.sqrt(fan_in)
    return out


@lru_cache(maxsize=None)
def _forward(name: str, backend: str):
    spec = model_spec(name)
    scope = {}
    exec(spec["primitives"] + "\n" + spec["source"], scope)
    if backend == "torch":
        import torch
        import torch.nn.functional as F

        class TorchNP:
            abs, sin, mod = staticmethod(torch.abs), staticmethod(torch.sin), staticmethod(torch.remainder)

            @staticmethod
            def amax(x, axis):
                return torch.amax(x, dim=axis)

            @staticmethod
            def mean(x, axis):
                return torch.mean(x, dim=axis)

        scope.update(np=TorchNP, conv2d=lambda x, w, b, stride=1, pad=0, dilation=1, groups=1:
                     F.conv2d(x, w, b, stride=stride, padding=pad, dilation=dilation, groups=groups),
                     flip_channels=lambda x: x.flip(1), relu=F.relu, avgpool2=lambda x: F.avg_pool2d(x, 2))
    elif backend != "numpy":
        raise ValueError(f"unknown backend {backend}")
    return scope["forward"]


def forward_numpy(name: str, params: dict, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 4 or x.shape[1:] != (3, 32, 32) or not np.isfinite(x).all():
        raise ValueError("expected finite NCHW 32x32 RGB images")
    with np.errstate(all="ignore"):
        return _forward(name, "numpy")(validate_params(name, params), x)


def forward_torch(name: str, params: dict, x):
    """Differentiable training twin.  Caller owns tensor dtype/device."""
    return _forward(name, "torch")(params, x)


def check_twin(name: str, seed: int = 0, n: int = 2, atol: float = 1e-9) -> float:
    import torch
    if n < 1:
        raise ValueError("n must be positive")
    p = init_params(name, seed)
    x = np.random.default_rng(seed + 1).uniform(-1, 1, (n, 3, 32, 32))
    with torch.no_grad():
        actual = forward_torch(name, {k: torch.tensor(v, dtype=torch.float64) for k, v in p.items()},
                               torch.tensor(x, dtype=torch.float64)).numpy()
    gap = float(np.max(np.abs(actual - forward_numpy(name, p, x))))
    if not np.isfinite(gap) or gap > atol:
        raise ValueError(f"{name}: NumPy/Torch disagreement {gap} > {atol}")
    return gap


def _array_hash(value: np.ndarray) -> str:
    value = np.ascontiguousarray(value)
    h = hashlib.sha256(str(value.dtype).encode() + repr(value.shape).encode())
    raw = memoryview(value).cast("B")
    for i in range(0, len(raw), 8 * 1024 * 1024):
        h.update(raw[i:i + 8 * 1024 * 1024])
    return h.hexdigest()


def data_hash(data: dict) -> str:
    """Content identity includes pixels, original multiclass labels and order."""
    return _json_hash({key: _array_hash(np.asarray(data[key]))
                       for key in ("x_train", "y_train", "x_test", "y_test")})


def validate_cifar_data(data: dict, strict: bool = True) -> dict:
    for split, expected_n, per_class in (("train", 50000, 5000), ("test", 10000, 1000)):
        x, y = np.asarray(data[f"x_{split}"]), np.asarray(data[f"y_{split}"])
        if x.ndim != 4 or x.shape[1:] != (3, 32, 32) or len(x) != len(y) or y.shape != (len(x),):
            raise ValueError(f"{split}: expected matching (N,3,32,32) images and (N,) labels")
        if x.dtype.kind != "f" or not np.isfinite(x).all() or x.min(initial=0) < -1.000001 or x.max(initial=0) > 1.000001:
            raise ValueError(f"{split}: images must be finite floating point normalized to [-1,1]")
        if y.dtype.kind not in "iu" or len(y) == 0 or np.any((y < 0) | (y > 9)):
            raise ValueError(f"{split}: expected original integer CIFAR labels 0..9")
        if strict and (len(y) != expected_n or not np.array_equal(np.bincount(y, minlength=10), np.full(10, per_class))):
            raise ValueError(f"{split}: not the complete class-balanced official CIFAR-10 split")
        ids = data.get(f"ids_{split}")
        if ids is not None and (np.asarray(ids).shape != (len(x),) or len(set(map(str, ids))) != len(x)):
            raise ValueError(f"{split}: image IDs are not unique or do not cover all examples")
    if "ids_train" in data and "ids_test" in data and set(map(str, data["ids_train"])) & set(map(str, data["ids_test"])):
        raise ValueError("official train and test image IDs overlap")
    return {"train_n": len(data["y_train"]), "test_n": len(data["y_test"]), "sha256": data_hash(data),
            "normalization": NORMALIZATION, "strict_official_counts": strict}


def load_cifar10(path: str | Path, strict: bool = True) -> dict:
    """Load a local NPZ or HF parquet directory, without network access.

    NPZ: x_train/y_train/x_test/y_test, original labels 0..9, NCHW arrays
    already normalized to [-1,1].  uint8 NCHW/NHWC pixels are also accepted.
    Parquet: train-*.parquet and test-*.parquet with img(bytes)/label columns.
    """
    path = Path(path)
    out = {}
    if path.is_file() and path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as source:
            for split in ("train", "test"):
                x = np.array(source[f"x_{split}"], copy=True)
                if x.dtype == np.uint8:
                    if x.ndim == 4 and x.shape[1:] == (32, 32, 3):
                        x = x.transpose(0, 3, 1, 2)
                    x = x.astype(np.float32) / 127.5 - 1.0
                elif x.dtype.kind == "f":
                    x = x.astype(np.float32)
                out[f"x_{split}"] = np.ascontiguousarray(x)
                out[f"y_{split}"] = np.array(source[f"y_{split}"], copy=True)
                if f"ids_{split}" in source:
                    out[f"ids_{split}"] = np.array(source[f"ids_{split}"], dtype=str)
    elif path.is_dir():
        import pyarrow.parquet as pq
        from PIL import Image
        for split in ("train", "test"):
            files = sorted(path.glob(f"{split}-*.parquet"))
            if not files:
                raise FileNotFoundError(f"no {split}-*.parquet under {path}")
            xs, ys = [], []
            for file in files:
                table = pq.read_table(file, columns=["img", "label"])
                for item in table["img"].to_pylist():
                    if not isinstance(item, dict) or not isinstance(item.get("bytes"), bytes):
                        raise ValueError(f"{file}: expected embedded image bytes (no external image paths)")
                    with Image.open(io.BytesIO(item["bytes"])) as im:
                        pixels = np.asarray(im.convert("RGB"))
                        if pixels.shape != (32, 32, 3):
                            raise ValueError(f"{file}: non-CIFAR image shape {pixels.shape}")
                        xs.append(pixels.transpose(2, 0, 1))
                ys.append(table["label"].to_numpy())
            out[f"x_{split}"] = np.stack(xs).astype(np.float32) / 127.5 - 1.0
            out[f"y_{split}"] = np.concatenate(ys)
    else:
        raise FileNotFoundError(f"local CIFAR NPZ or parquet directory not found: {path}")
    for split in ("train", "test"):
        out.setdefault(f"ids_{split}", np.array([f"cifar10/{split}/{i:05d}" for i in range(len(out[f"y_{split}"]))]))
    out["metadata"] = validate_cifar_data(out, strict=strict)
    return out


def make_task_plan(seed: int, n_tasks: int = 3, val_per_class: int = 500,
                   exclude_classes: tuple = (3, 7), data: dict | None = None) -> dict:
    """Generate PRIVATE 2-vs-2 tasks; labels and seeds must stay outside editor.

    Pass data= to freeze exact split IDs now.  Otherwise freeze_task_plan() must
    be called before running donors/editor.  Cats/horses from the previous bench
    are excluded by default.  Different tasks need not have disjoint classes.
    """
    pool = [i for i in range(10) if i not in set(exclude_classes)]
    if (len(pool) < 4 or not isinstance(n_tasks, (int, np.integer)) or isinstance(n_tasks, bool) or n_tasks < 1
            or not isinstance(val_per_class, (int, np.integer)) or isinstance(val_per_class, bool) or val_per_class < 1):
        raise ValueError("need >=4 eligible classes, positive n_tasks and validation size")
    rng = np.random.default_rng(seed)
    tasks, seen = [], set()
    attempts = 0
    while len(tasks) < n_tasks:
        attempts += 1
        if attempts > 100000:
            raise ValueError("requested too many distinct 2-vs-2 tasks")
        labels = rng.choice(pool, size=4, replace=False).tolist()
        groups = [sorted(labels[:2]), sorted(labels[2:])]
        # Do not create the same task again merely by reversing its outputs.
        canonical = tuple(sorted(tuple(g) for g in groups))
        if canonical in seen:
            continue
        seen.add(canonical)
        token = f"{int(rng.integers(0, 2**63)):016x}"
        tasks.append({"task_id": f"task_{token}", "groups": groups,
                      "split_seed": int(rng.integers(0, 2**63)), "val_per_class": int(val_per_class)})
    plan = {"schema_version": SCHEMA_VERSION, "seed_private": int(seed),
            "excluded_classes_private": list(exclude_classes), "tasks": tasks}
    return freeze_task_plan(data, plan) if data is not None else plan


def _validated_groups(task_plan: dict) -> list[list[int]]:
    groups = task_plan.get("groups")
    if not isinstance(groups, list) or len(groups) != 2 or any(not isinstance(g, list) or len(g) != 2 for g in groups):
        raise ValueError("task needs two groups of two original CIFAR labels")
    flat = [v for group in groups for v in group]
    if any(type(v) is not int or not 0 <= v <= 9 for v in flat) or len(set(flat)) != 4:
        raise ValueError("task groups must contain four distinct integer CIFAR labels")
    return groups


def _split_indices(data: dict, task_plan: dict) -> dict:
    groups = _validated_groups(task_plan)
    rng = np.random.default_rng(int(task_plan["split_seed"]))
    nval = int(task_plan["val_per_class"])
    if nval < 1:
        raise ValueError("validation size must be positive")
    train, val = [], []
    for label in sorted(v for group in groups for v in group):
        indices = np.flatnonzero(np.asarray(data["y_train"]) == label)
        if len(indices) <= nval:
            raise ValueError(f"class {label}: need >{nval} official training examples")
        order = rng.permutation(indices)
        val.extend(order[:nval].tolist())
        train.extend(order[nval:].tolist())
    return {"train": np.sort(train), "val": np.sort(val),
            "test": np.flatnonzero(np.isin(data["y_test"], [v for group in groups for v in group]))}


def freeze_task_plan(data: dict, plan: dict) -> dict:
    """Return a copy with content hashes and exact original IDs for every split."""
    identity = validate_cifar_data(data, strict=False)["sha256"]
    out = copy.deepcopy(plan)
    out["data_sha256"] = identity
    for task in out["tasks"]:
        task.pop("task_sha256", None)
        indices = _split_indices(data, task)
        task["data_sha256"] = identity
        task["split_ids"] = {split: list(map(str, np.asarray(data[f"ids_{'test' if split == 'test' else 'train'}"])[idx]))
                             for split, idx in indices.items()}
        task["split_sha256"] = _json_hash(task["split_ids"])
        task["task_sha256"] = _json_hash(task)
    out["plan_sha256"] = _json_hash({k: v for k, v in out.items() if k != "plan_sha256"})
    return out


def build_task(data: dict, task_plan: dict) -> dict:
    """Materialize a previously frozen task, validating hashes and split coverage."""
    groups = _validated_groups(task_plan)
    if "split_ids" not in task_plan or "data_sha256" not in task_plan:
        raise ValueError("freeze the private task plan before materializing it")
    if _json_hash({k: v for k, v in task_plan.items() if k != "task_sha256"}) != task_plan.get("task_sha256"):
        raise ValueError("frozen task definition or label mapping changed")
    if data_hash(data) != task_plan["data_sha256"]:
        raise ValueError("task plan refers to different data content/order")
    if _json_hash(task_plan["split_ids"]) != task_plan.get("split_sha256"):
        raise ValueError("frozen split ID hash changed")
    indices = _split_indices(data, task_plan)
    out = {"task_id": task_plan["task_id"], "meta_private": copy.deepcopy(task_plan)}
    for split, idx in indices.items():
        origin = "test" if split == "test" else "train"
        ids = np.asarray(data[f"ids_{origin}"])[idx]
        if list(map(str, ids)) != task_plan["split_ids"].get(split):
            raise ValueError(f"{split}: frozen IDs do not match deterministic stratification")
        original_y = np.asarray(data[f"y_{origin}"])[idx]
        out[split] = {"x": np.asarray(data[f"x_{origin}"])[idx],
                      "y": np.isin(original_y, groups[1]).astype(np.int64), "ids": ids.copy()}
    validate_task(out)
    return out


def _validate_split(split: dict, name: str) -> None:
    x, y, ids = np.asarray(split["x"]), np.asarray(split["y"]), np.asarray(split["ids"])
    if x.ndim != 4 or x.shape[1:] != (3, 32, 32) or y.shape != (len(x),) or ids.shape != (len(x),) or len(x) < 2:
        raise ValueError(f"{name}: malformed images/labels/IDs or fewer than two examples")
    if x.dtype.kind != "f" or not np.isfinite(x).all() or x.min() < -1.000001 or x.max() > 1.000001:
        raise ValueError(f"{name}: invalid normalized images")
    if y.dtype.kind not in "iu" or set(np.unique(y).tolist()) != {0, 1}:
        raise ValueError(f"{name}: both anonymous binary classes must be present")
    if len(set(map(str, ids))) != len(x):
        raise ValueError(f"{name}: duplicate IDs")


def validate_task(task: dict, include_test: bool = True) -> dict:
    names = ("train", "val", "test") if include_test else ("train", "val")
    seen = set()
    for name in names:
        _validate_split(task[name], name)
        ids = set(map(str, task[name]["ids"]))
        if seen & ids:
            raise ValueError("task split IDs overlap")
        seen.update(ids)
    return {name: {"n": len(task[name]["y"]), "class_counts": np.bincount(task[name]["y"], minlength=2).tolist(),
                   "ids_sha256": _json_hash(list(map(str, task[name]["ids"])))} for name in names}


def score(name: str, params: dict, split: dict, batch: int = 64, return_predictions: bool = False,
          backend: str = "numpy", device: str = "cpu") -> dict:
    """Float64 evaluation with the old scorer's fail-closed nonfinite policy.

    Ties are incorrect. Any nonfinite logit makes the entire submission score
    zero, matching cnn_bench.score; the affected example count is still recorded.
    """
    _validate_split(split, "evaluation")
    if batch < 1:
        raise ValueError("batch must be positive")
    params = validate_params(name, params)
    y = np.asarray(split["y"])
    if backend == "numpy":
        if str(device) != "cpu":
            raise ValueError("NumPy evaluation supports device='cpu' only")
        logits = np.concatenate([forward_numpy(name, params, split["x"][i:i + batch]) for i in range(0, len(y), batch)])
    elif backend == "torch":
        import torch
        tp = {k: torch.tensor(v, dtype=torch.float64, device=device) for k, v in params.items()}
        with torch.no_grad():
            logits = np.concatenate([forward_torch(name, tp, torch.tensor(split["x"][i:i + batch],
                                    dtype=torch.float64, device=device)).cpu().numpy()
                                    for i in range(0, len(y), batch)])
    else:
        raise ValueError("evaluation backend must be 'numpy' or 'torch'")
    finite = np.isfinite(logits).all(axis=1)
    ties = logits[:, 0] == logits[:, 1]
    predicted = np.argmax(np.where(np.isfinite(logits), logits, -np.inf), axis=1)
    valid = finite & ~ties
    if not finite.all():
        valid[:] = False
    predicted = np.where(valid, predicted, -1)
    correct = valid & (predicted == y)
    out = {"accuracy": float(correct.mean()), "correct": int(correct.sum()), "n": len(y),
           "ties": int(ties.sum()), "nonfinite": int((~finite).sum()), "evaluator_dtype": "float64",
           "backend": backend, "device": str(device),
           "nonfinite_policy": "entire_submission_zero_if_any_nonfinite",
           "ids_sha256": _json_hash(list(map(str, split["ids"]))), "parameters_sha256": parameter_hash(name, params)}
    if return_predictions:
        out.update(predictions=predicted.tolist(), per_item_correct=correct.tolist(),
                   per_item_valid=valid.tolist(), ids=list(map(str, split["ids"])))
    return out


def train_model(name: str, task: dict, seed: int = 0, epochs: int = 20, lr: float = 0.003,
                batch: int = 128, device: str = "cpu", weight_decay: float = 0.0,
                callback=None) -> dict:
    """Adam training with validation-only selection; no test key is ever read.

    Selection: highest float64 Torch-twin validation accuracy, then earliest epoch.
    A caller may pass only {train, val}; test data need not be in this process.
    All tensors are CPU-resident between minibatches to bound GPU memory use.
    """
    # Required by deterministic CUDA matrix multiplication. Set before creating
    # a CUDA context; callers that already initialized CUDA should set it at launch.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import torch.nn.functional as F
    if (not isinstance(epochs, (int, np.integer)) or isinstance(epochs, bool) or epochs < 1
            or not isinstance(batch, (int, np.integer)) or isinstance(batch, bool) or batch < 1
            or not np.isfinite(lr) or lr <= 0 or not np.isfinite(weight_decay) or weight_decay < 0):
        raise ValueError("invalid training hyperparameters")
    validation = validate_task(task, include_test=False)
    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.cuda.manual_seed_all(seed)
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    old_benchmark = torch.backends.cudnn.benchmark
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    try:
        params = {k: torch.tensor(v, dtype=torch.float32, device=device, requires_grad=True)
                  for k, v in init_params(name, seed).items()}
        optimizer = torch.optim.Adam(params.values(), lr=lr, weight_decay=weight_decay)
        x = torch.from_numpy(np.ascontiguousarray(task["train"]["x"], dtype=np.float32))
        y = torch.tensor(task["train"]["y"], dtype=torch.long)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        best_params, best_epoch, best_accuracy = None, None, -1.0
        history = []
        for epoch in range(1, epochs + 1):
            order = torch.randperm(len(y), generator=generator)
            loss_sum = 0.0
            for start in range(0, len(y), batch):
                idx = order[start:start + batch]
                optimizer.zero_grad(set_to_none=True)
                logits = forward_torch(name, params, x[idx].to(device))
                loss = F.cross_entropy(logits, y[idx].to(device))
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{name} nonfinite training loss at epoch {epoch}")
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params.values()):
                    raise FloatingPointError(f"{name} nonfinite training gradient at epoch {epoch}")
                optimizer.step()
                loss_sum += float(loss.detach().cpu()) * len(idx)
            current = validate_params(name, {k: v.detach().cpu().numpy() for k, v in params.items()})
            val = score(name, current, task["val"], batch=batch, backend="torch", device=device)
            record = {"epoch": epoch, "train_cross_entropy": loss_sum / len(y), "validation": val}
            history.append(record)
            if val["accuracy"] > best_accuracy:
                best_params, best_epoch, best_accuracy = current, epoch, val["accuracy"]
            if callback is not None:
                callback(copy.deepcopy(record))
        return {"params": best_params, "history": history,
                "metadata": {"schema_version": SCHEMA_VERSION, "model": name,
                             "spec_sha256": model_spec(name)["spec_sha256"], "seed": int(seed),
                             "epochs": epochs, "lr": lr, "batch": batch, "device": str(device),
                             "weight_decay": weight_decay, "training_dtype": "float32",
                             "selection": "highest float64 Torch-twin validation accuracy; earliest epoch on tie",
                             "selected_epoch": best_epoch, "selected_validation_accuracy": best_accuracy,
                             "parameters_sha256": parameter_hash(name, best_params), "splits": validation,
                             "test_accessed": False, "torch_version": torch.__version__,
                             "numpy_version": np.__version__, "deterministic_algorithms": True}}
    finally:
        torch.use_deterministic_algorithms(old_deterministic)
        torch.backends.cudnn.benchmark = old_benchmark


def permute_channels(name: str, params: dict, seed: int) -> dict:
    """Function-preserving hidden-channel permutation for conventional SOURCES.

    Output class order stays fixed.  Floating-point summation order may change,
    so numerical equality is within roundoff, not necessarily bit-for-bit.
    """
    if name not in ("conv2", "conv3"):
        raise ValueError("channel permutation is defined only for conventional source CNNs")
    original = validate_params(name, params)
    out = copy.deepcopy(original)
    rng = np.random.default_rng(seed)
    previous = np.arange(3)
    depth = 2 if name == "conv2" else 3
    for layer in range(1, depth + 1):
        w = original[f"w{layer}"]
        current = rng.permutation(w.shape[0])
        out[f"w{layer}"] = w[current][:, previous].copy()
        out[f"b{layer}"] = original[f"b{layer}"][current].copy()
        previous = current
    out["head"] = original["head"][previous].copy()
    return out


def swap_labels(name: str, params: dict) -> dict:
    """Swap the two output logits exactly; caller also swaps evaluation labels."""
    out = validate_params(name, params)
    head, bias = ("w10", "b10") if name == "weird10" else ("head", "bias")
    out[head] = out[head][:, ::-1].copy()
    out[bias] = out[bias][::-1].copy()
    return out


def shuffle_params(name: str, params: dict, seed: int) -> dict:
    """Destructive within-tensor shuffle preserving each tensor's value multiset."""
    rng = np.random.default_rng(seed)
    return {key: rng.permutation(value.ravel()).reshape(value.shape).copy()
            for key, value in validate_params(name, params).items()}


def zero_params(name: str) -> dict:
    return {key: np.zeros(shape, dtype=np.float64) for key, shape in model_spec(name)["shapes"].items()}
