"""Interpret a small, deterministic tensor-construction language, never Python code.

The reply only receives donor parameter arrays and target parameter shapes. It
cannot call a model, read data, import modules, or perform IO. This interpreter
is not an OS sandbox or a proof that allowed algebra cannot encode computation;
callers should still impose a process wall-clock/memory limit on untrusted work.
All returned arrays are independent float64 copies. Invalid replies raise
ConstructionError, rather than silently substituting parameters.
"""
from __future__ import annotations

import ast
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np


FORMAT = "weight-transfer-v1"
LANGUAGE_REFERENCE = r'''Reply with exactly one JSON object (or a sole ```json block):
{"format":"weight-transfer-v1","let":[["a","np.reshape(source['w1'], (8, -1))"]],
 "params":{"w1":"np.reshape(a, shapes['w1'])","b1":"np.zeros(shapes['b1'])"}}
The example is schematic: params must contain EVERY target name and no others.
source maps donor parameter names to their full actual tensors; it is empty in
the no-source arm. shapes maps target names to shape tuples. Let bindings are
evaluated in order and can be referenced by later expressions and params.
Expressions allow numeric/bool/None constants, lists/tuples, source['name'],
shapes['name'], previous let names, integer/slice indexing (including None and
...), + - * / // % ** @, unary +/-, and numeric comparisons. No assignment into
arrays, functions, Python code, loops, comprehensions, imports, or randomness.
Only these function calls are allowed (np is syntax, not a Python module object):
np.array(a), np.zeros(shape), np.ones(shape), np.full(shape, fill_value),
np.eye(N, M=None, k=0), np.arange(start, stop=None, step=1), np.shape(a),
np.reshape(a,newshape), np.transpose(a,axes=None), np.concatenate(arrays,axis=0),
np.stack(arrays,axis=0), np.pad(array,pad_width,mode='constant',constant_values=0),
np.repeat(a,repeats,axis=None), np.tile(a,reps), np.diag(v,k=0),
np.sum/mean/std/max/min(a,axis=None,keepdims=False) [std also accepts ddof=0],
np.clip(a,a_min,a_max), np.minimum/maximum(a,b), np.where(condition,x,y),
np.abs/tanh/sin/cos/sqrt/exp/log(a), np.matmul(a,b),
np.linalg.svd(a,full_matrices=False,compute_uv=True) [bounded 2-D matrices only].
SVD returns (U,S,Vh); use a let and [0], [1], [2]. np.pi, np.e, np.newaxis are
allowed. Tensor methods/attributes such as .T and .shape are NOT allowed.
No dtype/out/other NumPy options. Scalars are finite; dimensions and work are
bounded; target arrays must exactly match shapes. These rules permit algebra
on donor weights, not donor/model execution or access to images/labels/files.
'''


class ConstructionError(ValueError):
    """An invalid or resource-exceeding construction reply."""


@dataclass(frozen=True)
class Limits:
    max_reply_bytes: int = 262_144
    max_expression_chars: int = 16_384
    max_ast_nodes: int = 4_096
    max_total_ast_nodes: int = 32_768
    max_ast_depth: int = 64
    max_bindings: int = 128
    max_parameters: int = 256
    max_rank: int = 8
    max_dimension: int = 4_096
    max_array_elements: int = 1_048_576
    max_total_input_elements: int = 4_194_304
    max_total_target_elements: int = 4_194_304
    max_retained_binding_elements: int = 8_388_608
    max_work: int = 134_217_728
    max_svd_dimension: int = 512
    max_integer: int = 1_000_000_000


DEFAULT_LIMITS = Limits()
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}\Z")
_FENCED = re.compile(r"\A```json[ \t]*\r?\n(.*?)\r?\n```[ \t]*\Z", re.DOTALL)


def _fail(message: str) -> None:
    raise ConstructionError(message)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            _fail(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def _name(value: Any, description: str) -> str:
    if not isinstance(value, str) or not _NAME.fullmatch(value) or "__" in value:
        _fail(f"invalid {description}: use an ASCII identifier without dunders")
    return value


def parse_reply(text: str, *, limits: Limits = DEFAULT_LIMITS) -> dict[str, Any]:
    """Parse one raw JSON object or one sole fenced JSON block, strictly."""
    if not isinstance(text, str) or len(text.encode("utf-8")) > limits.max_reply_bytes:
        _fail("reply is not text or exceeds the byte limit")
    raw = text.strip()
    if raw.startswith("```"):
        match = _FENCED.fullmatch(raw)
        if match is None or "```" in match.group(1):
            _fail("expected a sole fenced json block")
        raw = match.group(1)
    try:
        document = json.loads(raw, object_pairs_hook=_unique_object,
                              parse_constant=lambda value: _fail(f"non-finite JSON number: {value}"))
    except (json.JSONDecodeError, RecursionError, ValueError) as exc:
        if isinstance(exc, ConstructionError):
            raise
        raise ConstructionError(f"invalid JSON: {exc}") from exc
    if not isinstance(document, dict) or set(document) != {"format", "let", "params"}:
        _fail("JSON must have exactly format, let, and params keys")
    if document["format"] != FORMAT:
        _fail(f"format must be {FORMAT!r}")
    if not isinstance(document["let"], list) or len(document["let"]) > limits.max_bindings:
        _fail("let must be a bounded list of [name, expression] pairs")
    if not isinstance(document["params"], dict) or len(document["params"]) > limits.max_parameters:
        _fail("params must be a bounded object of target name to expression")
    return document


class _Interpreter:
    def __init__(self, source: Mapping[str, Any], shapes: Mapping[str, Any], limits: Limits):
        self.limits = limits
        self.work = 0
        self.ast_nodes = 0
        if not isinstance(source, Mapping) or not isinstance(shapes, Mapping):
            _fail("source and shapes must be mappings")
        if len(source) > limits.max_parameters or len(shapes) > limits.max_parameters:
            _fail("too many source or target parameters")
        self.shapes = {_name(k, "target name"): self._shape(v) for k, v in shapes.items()}
        if sum(math.prod(v) for v in self.shapes.values()) > limits.max_total_target_elements:
            _fail("target parameter total exceeds limit")
        donor: dict[str, np.ndarray] = {}
        total = 0
        for key, value in source.items():
            key = _name(key, "source name")
            a = self._array(value)
            total += a.size
            if total > limits.max_total_input_elements:
                _fail("source parameter total exceeds limit")
            a = a.copy()
            a.setflags(write=False)
            donor[key] = a
        self.env: dict[str, Any] = {"source": donor, "shapes": self.shapes}

    def _int(self, value: Any) -> int:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            _fail("expected an integer")
        value = int(value)
        if abs(value) > self.limits.max_integer:
            _fail("integer exceeds limit")
        return value

    def _shape(self, value: Any, *, infer: bool = False) -> tuple[int, ...]:
        if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
            value = (value,)
        if not isinstance(value, (tuple, list)) or len(value) > self.limits.max_rank:
            _fail("invalid shape or rank exceeds limit")
        shape = tuple(self._int(n) for n in value)
        if any(n < (-1 if infer else 0) or n > self.limits.max_dimension for n in shape):
            _fail("shape dimension exceeds limit")
        if infer and shape.count(-1) > 1:
            _fail("reshape permits at most one inferred dimension")
        if math.prod(max(n, 1) for n in shape) > self.limits.max_array_elements:
            _fail("array element count exceeds limit")
        return shape

    def _charge(self, amount: int) -> None:
        self.work += max(int(amount), 1)
        if self.work > self.limits.max_work:
            _fail("construction work budget exceeded")

    def _reserve(self, shape: Any) -> tuple[int, ...]:
        shape = self._shape(shape)
        self._charge(math.prod(shape))
        return shape

    def _array(self, value: Any) -> np.ndarray:
        if isinstance(value, Mapping) or isinstance(value, (str, bytes)):
            _fail("expected numeric tensor")
        if isinstance(value, (tuple, list)):
            # Validate nested sequences before NumPy can allocate a dense copy.
            self._validate_sequence(value)
            self._dense_shape(value)
        try:
            a = np.asarray(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ConstructionError(f"invalid tensor: {exc}") from exc
        if a.dtype.kind not in "biuf":
            _fail("only real numeric tensors are allowed")
        self._shape(a.shape)
        if not np.all(np.isfinite(a)):
            _fail("non-finite tensor")
        return np.asarray(a, dtype=np.float64)

    def _dense_shape(self, value: Any, depth: int = 0) -> tuple[int, ...]:
        if depth > self.limits.max_rank:
            _fail("nested tensor rank exceeds limit")
        if isinstance(value, (tuple, list)):
            if not value:
                return (0,)
            first = self._dense_shape(value[0], depth + 1)
            shape = self._shape((len(value),) + first)
            if any(self._dense_shape(item, depth + 1) != first for item in value[1:]):
                _fail("ragged tensor sequences are forbidden")
            return shape
        if isinstance(value, np.ndarray):
            return self._shape(value.shape)
        if not isinstance(value, (int, float, bool, np.integer, np.floating, np.bool_)):
            _fail("expected numeric tensor values")
        return ()

    def _validate_sequence(self, value: Any) -> None:
        pending = [(value, 0)]
        visited = 0
        while pending:
            item, depth = pending.pop()
            visited += 1
            if visited > self.limits.max_array_elements:
                _fail("nested sequence exceeds limit")
            if isinstance(item, (tuple, list)):
                if depth >= self.limits.max_rank or len(item) > self.limits.max_dimension:
                    _fail("nested sequence shape exceeds limit")
                pending.extend((child, depth + 1) for child in item)
            elif isinstance(item, np.ndarray):
                self._shape(item.shape)
            elif isinstance(item, (int, np.integer)) and not isinstance(item, (bool, np.bool_)):
                self._int(item)
            elif isinstance(item, (float, np.floating)):
                if not math.isfinite(item):
                    _fail("non-finite sequence value")
            elif not isinstance(item, (bool, np.bool_)) and item is not None and item is not Ellipsis and not isinstance(item, str):
                _fail("unsupported sequence value")
        self._charge(visited)

    def _checked(self, value: Any) -> Any:
        if isinstance(value, np.ndarray):
            self._shape(value.shape)
            if value.dtype.kind not in "biuf" or not np.all(np.isfinite(value)):
                _fail("operation produced a non-finite or nonnumeric tensor")
        elif isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
            self._int(value)
        elif isinstance(value, (float, np.floating)):
            if not math.isfinite(value):
                _fail("operation produced a non-finite scalar")
        elif isinstance(value, (tuple, list)):
            self._validate_sequence(value)
            for item in value:
                self._checked(item)
        elif value is not None and value is not Ellipsis and not isinstance(value, (bool, np.bool_, str, Mapping)):
            _fail("unsupported result type")
        return value

    def _broadcast(self, *values: Any) -> None:
        arrays = [self._array(v) for v in values]
        self._reserve(np.broadcast_shapes(*(a.shape for a in arrays)))

    def expression(self, expression: Any) -> Any:
        if not isinstance(expression, str) or len(expression) > self.limits.max_expression_chars:
            _fail("expression must be a bounded string")
        try:
            root = ast.parse(expression, mode="eval")
        except (SyntaxError, RecursionError, MemoryError) as exc:
            raise ConstructionError("invalid expression syntax") from exc
        count = sum(1 for _ in ast.walk(root))
        self.ast_nodes += count
        if count > self.limits.max_ast_nodes or self.ast_nodes > self.limits.max_total_ast_nodes:
            _fail("expression AST exceeds limit")
        try:
            with np.errstate(all="ignore"):
                return self._checked(self._eval(root.body, 0))
        except ConstructionError:
            raise
        except (TypeError, ValueError, IndexError, KeyError, OverflowError, ZeroDivisionError,
                FloatingPointError, MemoryError, RecursionError, np.linalg.LinAlgError) as exc:
            raise ConstructionError(f"construction operation failed: {exc}") from exc

    def _eval(self, node: ast.AST, depth: int) -> Any:
        if depth > self.limits.max_ast_depth:
            _fail("expression nesting exceeds limit")
        recurse = lambda n: self._eval(n, depth + 1)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, bool, str)) or node.value in (None, Ellipsis):
                return self._checked(node.value)
            _fail("unsupported literal")
        if isinstance(node, ast.Name):
            if node.id not in self.env:
                _fail(f"unknown name: {node.id}")
            return self.env[node.id]
        if isinstance(node, (ast.Tuple, ast.List)):
            result = [recurse(n) for n in node.elts]
            return tuple(result) if isinstance(node, ast.Tuple) else result
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "np":
                constants = {"pi": math.pi, "e": math.e, "newaxis": None}
                if node.attr in constants:
                    return constants[node.attr]
            _fail("attributes are forbidden; use an allowed np function")
        if isinstance(node, ast.Subscript):
            value = recurse(node.value)
            index = self._index(node.slice, depth + 1)
            if isinstance(value, Mapping):
                if not isinstance(index, str) or index not in value:
                    _fail("unknown source/shape key")
            elif not isinstance(value, (np.ndarray, tuple, list)):
                _fail("only tensors, sequences, source, and shapes can be indexed")
            if isinstance(index, str) and not isinstance(value, Mapping):
                _fail("string index on tensor or sequence")
            result = value[index]
            self._charge(result.size if isinstance(result, np.ndarray) else 1)
            return self._checked(result)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            raw = recurse(node.operand)
            if isinstance(raw, (int, float, np.integer, np.floating)) and not isinstance(raw, (bool, np.bool_)):
                return self._checked(+raw if isinstance(node.op, ast.UAdd) else -raw)
            value = self._array(raw)
            self._reserve(value.shape)
            return self._checked(+value if isinstance(node.op, ast.UAdd) else -value)
        if isinstance(node, ast.BinOp):
            left, right = recurse(node.left), recurse(node.right)
            if isinstance(node.op, ast.MatMult):
                return self._matmul(left, right)
            ops = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply,
                   ast.Div: np.divide, ast.FloorDiv: np.floor_divide, ast.Mod: np.remainder,
                   ast.Pow: np.power}
            operation = ops.get(type(node.op))
            if operation is None:
                _fail("unsupported arithmetic operator")
            # Preserve scalar integers for shape arithmetic, without Python big-int growth.
            if isinstance(left, (int, np.integer)) and isinstance(right, (int, np.integer)):
                self._int(left); self._int(right)
                if isinstance(node.op, ast.Pow) and abs(right) > 16:
                    _fail("integer power exponent exceeds limit")
                a, b = np.float64(left), np.float64(right)
                result = operation(a, b)
                if not isinstance(node.op, ast.Div) and math.isfinite(result) and result.is_integer():
                    return self._int(int(result))
                return self._checked(result)
            self._broadcast(left, right)
            return self._checked(operation(self._array(left), self._array(right)))
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            left, right = recurse(node.left), recurse(node.comparators[0])
            ops = {ast.Eq: np.equal, ast.NotEq: np.not_equal, ast.Lt: np.less,
                   ast.LtE: np.less_equal, ast.Gt: np.greater, ast.GtE: np.greater_equal}
            operation = ops.get(type(node.ops[0]))
            if operation is None:
                _fail("unsupported comparison")
            self._broadcast(left, right)
            return operation(self._array(left), self._array(right))
        if isinstance(node, ast.Call):
            path = self._call_path(node.func)
            if any(keyword.arg is None for keyword in node.keywords):
                _fail("keyword expansion is forbidden")
            args = [recurse(arg) for arg in node.args]
            kwargs = {keyword.arg: recurse(keyword.value) for keyword in node.keywords}
            if len(kwargs) != len(node.keywords):
                _fail("duplicate function keyword")
            return self._checked(self._call(path, args, kwargs))
        _fail(f"forbidden expression syntax: {type(node).__name__}")

    def _index(self, node: ast.AST, depth: int) -> Any:
        if isinstance(node, ast.Slice):
            parts = [self._eval(n, depth + 1) if n is not None else None
                     for n in (node.lower, node.upper, node.step)]
            parts = [None if n is None else self._int(n) for n in parts]
            if parts[2] == 0:
                _fail("slice step cannot be zero")
            return slice(*parts)
        if isinstance(node, ast.Tuple):
            return tuple(self._index(n, depth + 1) for n in node.elts)
        value = self._eval(node, depth + 1)
        if value is None or value is Ellipsis or isinstance(value, str):
            return value
        return self._int(value)  # No fancy indexing or Boolean-array allocation.

    @staticmethod
    def _call_path(node: ast.AST) -> str:
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "np":
            return "np." + node.attr
        if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute)
                and isinstance(node.value.value, ast.Name) and node.value.value.id == "np"
                and node.value.attr == "linalg" and node.attr == "svd"):
            return "np.linalg.svd"
        _fail("only explicitly allowed np calls are permitted")

    @staticmethod
    def _bind(args: list[Any], kwargs: dict[str, Any], names: tuple[str, ...],
              defaults: dict[str, Any] | None = None) -> dict[str, Any]:
        if len(args) > len(names) or set(kwargs) - set(names):
            _fail("invalid function arguments")
        bound = dict(zip(names, args))
        if set(bound) & set(kwargs):
            _fail("duplicate function argument")
        bound.update(kwargs)
        for name in names:
            if name not in bound:
                if defaults is None or name not in defaults:
                    _fail(f"missing function argument: {name}")
                bound[name] = defaults[name]
        return bound

    def _axis(self, value: Any, ndim: int, *, tuple_ok: bool = True) -> Any:
        if value is None:
            return None
        if isinstance(value, (tuple, list)):
            if not tuple_ok:
                _fail("axis must be a single integer")
            result = tuple(self._axis(v, ndim, tuple_ok=False) for v in value)
            if len(set(n % ndim for n in result)) != len(result):
                _fail("duplicate reduction axes")
            return result
        axis = self._int(value)
        if not -ndim <= axis < ndim:
            _fail("axis out of bounds")
        return axis

    def _matmul(self, a: Any, b: Any) -> np.ndarray:
        a, b = self._array(a), self._array(b)
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
            _fail("matmul supports matching 2-D matrices only")
        self._reserve((a.shape[0], b.shape[1]))
        self._charge(a.shape[0] * a.shape[1] * b.shape[1])
        return a @ b

    def _call(self, path: str, args: list[Any], kwargs: dict[str, Any]) -> Any:
        unary = {"abs": np.abs, "tanh": np.tanh, "sin": np.sin, "cos": np.cos,
                 "sqrt": np.sqrt, "exp": np.exp, "log": np.log}
        name = path.removeprefix("np.")
        if name in unary or name in {"array", "shape"}:
            p = self._bind(args, kwargs, ("a",))
            a = self._array(p["a"])
            if name == "shape":
                return a.shape
            self._reserve(a.shape)
            return a.copy() if name == "array" else unary[name](a)
        if name in {"zeros", "ones", "full"}:
            names = ("shape", "fill_value") if name == "full" else ("shape",)
            p = self._bind(args, kwargs, names)
            shape = self._reserve(p["shape"])
            if name == "full":
                fill = self._array(p["fill_value"])
                if fill.ndim != 0:
                    _fail("full requires a scalar fill_value")
                return np.full(shape, fill.item(), dtype=np.float64)
            return (np.zeros if name == "zeros" else np.ones)(shape, dtype=np.float64)
        if name == "eye":
            p = self._bind(args, kwargs, ("N", "M", "k"), {"M": None, "k": 0})
            n = self._int(p["N"]); m = n if p["M"] is None else self._int(p["M"])
            self._reserve((n, m))
            return np.eye(n, m, k=self._int(p["k"]), dtype=np.float64)
        if name == "arange":
            p = self._bind(args, kwargs, ("start", "stop", "step"), {"stop": None, "step": 1})
            start, stop = (0, p["start"]) if p["stop"] is None else (p["start"], p["stop"])
            start, stop, step = self._int(start), self._int(stop), self._int(p["step"])
            if step == 0:
                _fail("arange step cannot be zero")
            length = len(range(start, stop, step))
            self._reserve((length,))
            return np.arange(start, stop, step, dtype=np.float64)
        if name == "reshape":
            p = self._bind(args, kwargs, ("a", "newshape"))
            a = self._array(p["a"]); shape = self._shape(p["newshape"], infer=True)
            if -1 in shape:
                known = math.prod(n for n in shape if n != -1)
                if known == 0 or a.size % known:
                    _fail("invalid inferred reshape")
                shape = tuple(a.size // known if n == -1 else n for n in shape)
            self._reserve(shape)
            return np.reshape(a, shape)
        if name == "transpose":
            p = self._bind(args, kwargs, ("a", "axes"), {"axes": None})
            a = self._array(p["a"])
            axes = None if p["axes"] is None else tuple(self._int(v) for v in p["axes"])
            self._charge(a.size)
            return np.transpose(a, axes)
        if name in {"sum", "mean", "std", "max", "min"}:
            names = ("a", "axis", "keepdims", "ddof") if name == "std" else ("a", "axis", "keepdims")
            p = self._bind(args, kwargs, names, {"axis": None, "keepdims": False, "ddof": 0})
            a = self._array(p["a"]); axis = self._axis(p["axis"], a.ndim)
            if not isinstance(p["keepdims"], bool):
                _fail("keepdims must be Boolean")
            self._charge(a.size)
            options = {"axis": axis, "keepdims": p["keepdims"]}
            if name == "std":
                options["ddof"] = self._int(p["ddof"])
            return {"sum": np.sum, "mean": np.mean, "std": np.std,
                    "max": np.max, "min": np.min}[name](a, **options)
        if name in {"minimum", "maximum", "matmul"}:
            p = self._bind(args, kwargs, ("a", "b"))
            if name == "matmul":
                return self._matmul(p["a"], p["b"])
            self._broadcast(p["a"], p["b"])
            return (np.minimum if name == "minimum" else np.maximum)(self._array(p["a"]), self._array(p["b"]))
        if name == "clip":
            p = self._bind(args, kwargs, ("a", "a_min", "a_max"))
            self._broadcast(p["a"], p["a_min"], p["a_max"])
            return np.clip(self._array(p["a"]), self._array(p["a_min"]), self._array(p["a_max"]))
        if name == "where":
            p = self._bind(args, kwargs, ("condition", "x", "y"))
            self._broadcast(p["condition"], p["x"], p["y"])
            return np.where(self._array(p["condition"]), self._array(p["x"]), self._array(p["y"]))
        if name in {"concatenate", "stack"}:
            p = self._bind(args, kwargs, ("arrays", "axis"), {"axis": 0})
            if not isinstance(p["arrays"], (list, tuple)) or not 1 <= len(p["arrays"]) <= 256:
                _fail("expected a bounded nonempty sequence of tensors")
            arrays = [self._array(a) for a in p["arrays"]]
            ndim = arrays[0].ndim + (name == "stack")
            axis = self._axis(p["axis"], ndim, tuple_ok=False)
            if axis is None:
                _fail("concatenate/stack requires an integer axis")
            axis %= ndim
            shape = list(arrays[0].shape)
            if name == "stack":
                if any(a.shape != arrays[0].shape for a in arrays):
                    _fail("stack shapes differ")
                shape.insert(axis, len(arrays))
            else:
                if any(a.ndim != ndim or a.shape[:axis] + a.shape[axis+1:] != arrays[0].shape[:axis] + arrays[0].shape[axis+1:] for a in arrays):
                    _fail("concatenate shapes differ")
                shape[axis] = sum(a.shape[axis] for a in arrays)
            self._reserve(shape)
            return (np.stack if name == "stack" else np.concatenate)(arrays, axis=axis)
        if name == "pad":
            p = self._bind(args, kwargs, ("array", "pad_width", "mode", "constant_values"),
                           {"mode": "constant", "constant_values": 0})
            if p["mode"] != "constant":
                _fail("only constant padding is allowed")
            a = self._array(p["array"])
            self._dense_shape(p["pad_width"])
            widths = np.asarray(p["pad_width"])
            if widths.dtype.kind not in "iu" or widths.size > 2 * self.limits.max_rank:
                _fail("invalid pad widths")
            widths = np.broadcast_to(widths, (a.ndim, 2))
            if np.any(widths < 0) or np.any(widths > self.limits.max_dimension):
                _fail("pad widths exceed limit")
            self._reserve(tuple(a.shape[i] + int(widths[i].sum()) for i in range(a.ndim)))
            fill = self._array(p["constant_values"])
            if fill.ndim:
                _fail("padding constant must be a scalar")
            return np.pad(a, widths, mode="constant", constant_values=fill.item())
        if name in {"repeat", "tile"}:
            if name == "repeat":
                p = self._bind(args, kwargs, ("a", "repeats", "axis"), {"axis": None})
                a = self._array(p["a"]); repeats = self._int(p["repeats"])
                if repeats < 0:
                    _fail("negative repeat count")
                axis = self._axis(p["axis"], a.ndim, tuple_ok=False)
                shape = [a.size * repeats] if axis is None else list(a.shape)
                if axis is not None:
                    shape[axis] *= repeats
                self._reserve(shape)
                return np.repeat(a, repeats, axis=axis)
            p = self._bind(args, kwargs, ("a", "reps"))
            a = self._array(p["a"])
            reps = p["reps"] if isinstance(p["reps"], (tuple, list)) else (p["reps"],)
            reps = tuple(self._int(n) for n in reps)
            if len(reps) > self.limits.max_rank or any(n < 0 for n in reps):
                _fail("invalid tile repetitions")
            ndim = max(a.ndim, len(reps))
            shape = tuple(x*y for x, y in zip((1,)*(ndim-a.ndim) + a.shape, (1,)*(ndim-len(reps)) + reps))
            self._reserve(shape)
            return np.tile(a, reps)
        if name == "diag":
            p = self._bind(args, kwargs, ("v", "k"), {"k": 0})
            a = self._array(p["v"]); k = self._int(p["k"])
            if a.ndim == 1:
                self._reserve((a.size + abs(k), a.size + abs(k)))
            elif a.ndim == 2:
                self._charge(a.size)
            else:
                _fail("diag requires 1-D or 2-D tensor")
            return np.diag(a, k=k)
        if path == "np.linalg.svd":
            p = self._bind(args, kwargs, ("a", "full_matrices", "compute_uv"),
                           {"full_matrices": False, "compute_uv": True})
            a = self._array(p["a"])
            if p["full_matrices"] is not False or not isinstance(p["compute_uv"], bool):
                _fail("SVD requires full_matrices=False and Boolean compute_uv")
            if a.ndim != 2 or max(a.shape, default=0) > self.limits.max_svd_dimension:
                _fail("SVD requires a bounded 2-D matrix")
            self._charge(a.size * min(a.shape, default=0))
            return np.linalg.svd(a, full_matrices=False, compute_uv=p["compute_uv"])
        _fail(f"function is not allowed: {path}")


def evaluate_reply(text: str, source: Mapping[str, Any], shapes: Mapping[str, Any],
                   *, limits: Limits = DEFAULT_LIMITS) -> dict[str, np.ndarray]:
    """Construct parameters from donor arrays using only the documented DSL.

    No data, labels, model object, filesystem handle, or random generator is
    exposed. Source arrays are never mutated. Every parameter is checked for
    exact shape and finiteness. Failures are explicit ConstructionError values.
    """
    document = parse_reply(text, limits=limits)
    interpreter = _Interpreter(source, shapes, limits)
    retained = 0
    for binding in document["let"]:
        if not isinstance(binding, list) or len(binding) != 2:
            _fail("let entries must be [name, expression] pairs")
        name = _name(binding[0], "let name")
        if name in {"np", "source", "shapes"} or name in interpreter.env:
            _fail(f"reserved or duplicate let name: {name}")
        value = interpreter.expression(binding[1])
        pending = [value]
        while pending:
            item = pending.pop()
            if isinstance(item, np.ndarray):
                retained += item.size
            elif isinstance(item, (list, tuple)):
                pending.extend(item)
            else:
                retained += 1
            if retained > limits.max_retained_binding_elements:
                _fail("retained let bindings exceed element budget")
        interpreter.env[name] = value
    if set(document["params"]) != set(interpreter.shapes):
        missing = sorted(set(interpreter.shapes) - set(document["params"]))
        extra = sorted(set(document["params"]) - set(interpreter.shapes))
        _fail(f"parameter names differ; missing={missing}, extra={extra}")
    result: dict[str, np.ndarray] = {}
    for name, shape in interpreter.shapes.items():
        array = interpreter._array(interpreter.expression(document["params"][name]))
        if array.shape != shape:
            _fail(f"{name} has shape {array.shape}, expected {shape}")
        result[name] = array.copy()
    return result
