"""Task adapters: one uniform interface over the three legacy task runtimes.

An adapter runs in the trusted harness process. It holds the private task.
The solver never sees it; the solver's code runs in the sandbox (runner.py)
and reaches networks only through EXECUTE.

Each legacy task ships its own copy of its runtime under tests/runtime, with
the same module names in every task. So one process serves one task.
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np


class AdapterError(ValueError):
    """A request the adapter rejects before any network runs (free of charge)."""


class Adapter:
    kind = "base"

    # ---- what the solver may see
    def public_arrays(self):
        raise NotImplementedError

    def executable(self):
        raise NotImplementedError

    def supplied_sets(self):
        return {}

    def solution_shapes(self):
        raise NotImplementedError

    def return_names(self):
        return ["outputs"]

    def candidate_runnable(self):
        """False when the answer is not a network (a table, a mask), so there is nothing to run."""
        return True

    # ---- validation that runs no network
    def check(self, arrays):
        """Return a list of format errors (empty when the artifact is well formed)."""
        errors = []
        shapes = self.solution_shapes()
        if set(arrays) != set(shapes):
            missing, extra = sorted(set(shapes) - set(arrays)), sorted(set(arrays) - set(shapes))
            errors.append("tensor names differ: missing %s, unexpected %s" % (missing, extra))
            return errors
        for name, shape in shapes.items():
            a = np.asarray(arrays[name])
            if tuple(a.shape) != tuple(shape):
                errors.append("%s has shape %s, expected %s" % (name, tuple(a.shape), tuple(shape)))
            elif a.dtype != np.float64:
                errors.append("%s has dtype %s; the schema requires float64" % (name, a.dtype))
            elif not np.isfinite(a).all():
                errors.append("%s is not finite" % name)
        return errors

    def prepare_inputs(self, spec):
        """Turn the EXECUTE 'inputs' value into (count, payload). Runs no network."""
        raise NotImplementedError

    def example_inputs(self, n):
        """n valid inputs, for harness self-tests."""
        raise NotImplementedError

    # ---- network execution and grading
    def run(self, network, payload, candidate=None):
        """Run one network on prepared inputs. Returns {return_name: array}."""
        raise NotImplementedError

    def grade(self, arrays):
        """Return (solved, metrics) from the task's own grader."""
        raise NotImplementedError


def _plain_scalars(d):
    return {k: v for k, v in d.items() if not isinstance(v, (list, dict))}


# ------------------------------------------------------------------ ladder
class LadderAdapter(Adapter):
    kind = "ladder"

    def __init__(self, task_dir):
        sys.path.insert(0, str(task_dir / "tests" / "runtime"))
        from weight_boundary import tasks
        from webench import common
        self.tasks, self.common = tasks, common
        self.task = json.loads((task_dir / "tests" / "private" / "task.json").read_text())
        self.cnn = common.is_cnn(self.task)
        if self.cnn:
            common.configure_assets(str(task_dir / "tests" / "assets"))
            from weight_boundary import cnn_common, cnn_tasks
            self.cc = cnn_common
            self.backend = cnn_tasks._backend(self.task["category"])
        self.pub = self.task["public"]

    def public_arrays(self):
        return {k: np.asarray(v, dtype=np.float64) for k, v in self.tasks.source_arrays(self.task).items()}

    def executable(self):
        return [m for m in self.pub.get("query_models", []) if m not in ("target", "candidate")]

    def supplied_sets(self):
        return {"practice": 128} if self.cnn else {}

    def solution_shapes(self):
        return {k: tuple(v) for k, v in self.tasks.solution_shapes(self.task).items()}

    def return_names(self):
        if self.cnn:
            return ["outputs", "feature_mean", "feature_max", "feature_std",
                    "preactivation_minimum", "preactivation_maximum"]
        kinds = [m.get("kind") for m in self.pub.get("models", {}).values()]
        return ["outputs", "hidden1", "hidden2"] if "deep_feature_source" in kinds else ["outputs"]

    def check(self, arrays):
        errors = super().check(arrays)
        if errors:
            return errors
        try:
            sub = self.tasks.from_solution(self.task, {k: np.asarray(v, dtype=np.float64) for k, v in arrays.items()})
            self.tasks.validate_submission(self.task, sub)
        except Exception as exc:
            errors.append("%s: %s" % (type(exc).__name__, exc))
        return errors

    def prepare_inputs(self, spec):
        if self.cnn:
            shape = tuple(self.pub["domain"]["input_shape"])
            if isinstance(spec, dict):
                if spec.get("set") != "practice" or set(spec) != {"set", "index"}:
                    raise AdapterError("the only supplied set is 'practice'; use {\"set\": \"practice\", \"index\": [...]}")
                idx = spec["index"]
                if not isinstance(idx, list) or not idx or any(type(i) is not int or not 0 <= i < 128 for i in idx):
                    raise AdapterError("practice indices must be integers 0..127")
                images = np.stack([np.asarray(self.cc.asset_arrays()["practice"][i], dtype=float) for i in idx])
                return len(idx), images
            x = np.asarray(spec, dtype=float)
            if x.ndim == 2 and x.shape[1] == int(np.prod(shape)):
                x = x.reshape((-1,) + shape)
            if x.ndim != 4 or tuple(x.shape[1:]) != shape or not np.isfinite(x).all() or np.max(np.abs(x)) > 1 + 1e-12:
                raise AdapterError("image inputs must be finite arrays of shape %s with values in [-1, 1]" % (shape,))
            return len(x), x
        if isinstance(spec, dict):
            raise AdapterError("this task has no supplied input sets")
        x = np.asarray(spec, dtype=float)
        dom = self.pub["domain"]
        d = dom["input_dim"]
        if x.ndim != 2 or x.shape[1] != d or not np.isfinite(x).all():
            raise AdapterError("inputs must be finite rows of dimension %d" % d)
        if dom.get("binary") or dom.get("kind") == "boolean_cube":
            if not np.all((x == 0) | (x == 1)):
                raise AdapterError("inputs must be binary rows (0 or 1)")
        elif "lower" in dom and (np.any(x < dom["lower"] - 1e-12) or np.any(x > dom["upper"] + 1e-12)):
            raise AdapterError("inputs must lie in [%s, %s]" % (dom["lower"], dom["upper"]))
        return len(x), x

    def example_inputs(self, n):
        if self.cnn:
            return {"set": "practice", "index": list(range(n))}
        d = self.pub["domain"]["input_dim"]
        return [[float(i % 2)] * d for i in range(n)]

    def run(self, network, payload, candidate=None):
        if self.cnn:
            if candidate is None:
                y, h, trace = self.cc.source_forward(self.cc._arr(self.pub["models"][network]["params"]), payload, trace=True)
            else:
                sub = self.backend.validate_submission(self.task, self.tasks.from_solution(self.task, candidate))
                y, h = self.backend.target_forward(self.task, sub, payload)
                trace = None
            out = {"outputs": np.asarray(y), "feature_mean": np.mean(h, axis=(2, 3)),
                   "feature_max": np.max(h, axis=(2, 3)), "feature_std": np.std(h, axis=(2, 3))}
            if trace is not None:
                for k, z in trace.items():
                    out["preactivation_minimum_" + str(k)] = np.min(z, axis=(2, 3))
                    out["preactivation_maximum_" + str(k)] = np.max(z, axis=(2, 3))
            return out
        if candidate is None:
            res = self.tasks.forward_query(self.task, network, payload)
        else:
            res = self.tasks.forward_query(self.task, "target", payload, self.tasks.from_solution(self.task, candidate))
        if isinstance(res, dict):
            return {k: np.asarray(v) for k, v in res.items()}
        return {"outputs": np.asarray(res)}

    def grade(self, arrays):
        sub = self.tasks.from_solution(self.task, {k: np.asarray(v, dtype=np.float64) for k, v in arrays.items()})
        self.tasks.validate_submission(self.task, sub)
        ev = self.common.plain(self.tasks.evaluate(self.task, sub))
        return bool(ev.get("success")), _plain_scalars(ev)


# ------------------------------------------------------------- cross-domain
class ScreenAdapter(Adapter):
    kind = "cross-domain"

    def __init__(self, task_dir):
        sys.path.insert(0, str(task_dir / "tests" / "runtime"))
        os.environ.setdefault("CROSSDOMAIN_ASSETS", str(task_dir / "tests" / "assets"))
        from cross_domain_v1 import core
        self.core = core
        self.t = json.loads((task_dir / "tests" / "private" / "task.json").read_text())
        self.mod = core.module(self.t)
        # Rule C2 lets the solver run its own candidate. Some legacy tasks allowed no queries at
        # all, so candidate runs use a copy of the task in which 'candidate' is queryable.
        self.t_cand = dict(self.t)
        self.t_cand["public"] = dict(self.t["public"])
        models = list(self.t["public"].get("query_models", []))
        self.t_cand["public"]["query_models"] = models + [m for m in ("candidate",) if m not in models]

    def public_arrays(self):
        return {k: np.asarray(v, dtype=np.float64) for k, v in self.core.sources(self.t).items()}

    def executable(self):
        return [m for m in self.t["public"].get("query_models", []) if m not in ("target", "candidate")]

    def solution_shapes(self):
        return {k: tuple(v) for k, v in self.t["shapes"].items()}

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            raise AdapterError("this task has no supplied input sets")
        x = np.asarray(spec, dtype=float)
        shape = tuple(self.t["public"].get("input_shape", []))
        if x.ndim < 2 or tuple(x.shape[1:]) != shape:
            raise AdapterError("each input must have shape %s" % (shape,))
        rows = x.tolist()
        try:
            for i in range(0, len(rows), 8):  # the legacy validator takes at most 8 inputs
                self.core.validate_inputs(self.t, rows[i:i + 8])
        except Exception as exc:
            raise AdapterError("%s: %s" % (type(exc).__name__, exc))
        return len(rows), rows

    def example_inputs(self, n):
        shape = tuple(self.t["public"]["input_shape"])
        return np.zeros((n,) + shape).tolist()

    def run(self, network, payload, candidate=None):
        model = "candidate" if candidate is not None else network
        params = None if candidate is None else {k: np.asarray(v, dtype=np.float64) for k, v in candidate.items()}
        outs = []
        for i in range(0, len(payload), 8):
            task = self.t if candidate is None else self.t_cand
            res = self.core.plain(self.mod.forward(task, model, payload[i:i + 8], params))
            outs.append(res)
        if isinstance(outs[0], dict):
            return {k: np.concatenate([np.asarray(o[k]) for o in outs]) for k in outs[0]}
        return {"outputs": np.concatenate([np.asarray(o) for o in outs])}

    def grade(self, arrays):
        ev = self.core.grade(self.t, {}, literal={k: np.asarray(v, dtype=np.float64) for k, v in arrays.items()})
        flat = _plain_scalars(ev)
        flat.update(_plain_scalars(ev.get("metrics") or {}))
        flat.pop("operator_wall_seconds", None)
        return bool(ev.get("success")), flat


# --------------------------------------------------------------------- hunt
class HuntAdapter(Adapter):
    """Any task in the hunt format. Every cell module has the same interface:
    source_arrays, solution_shapes, public, forward, evaluate and, for most,
    count_inputs / parse_inputs and check_params. Answers are arrays, also for
    read, diagnose and verify tasks."""
    kind = "hunt"
    CHUNK = 8  # the cells' forward takes at most 8 inputs per call

    def __init__(self, task_dir, instance="primary"):
        sys.path.insert(0, str(task_dir / "tests" / "runtime"))
        os.environ.setdefault("WEB_HUNT_DATA", str(task_dir / "tests" / "data"))
        for name in [k for k in os.environ if re.match(r"W\d+[A-Z]*_", k)]:
            del os.environ[name]  # legacy knobs that silently change a task's gate or size
        from weight_hunt.harbor import common
        self.common = common
        self.mod, bank, d = common.load_private(task_dir / "tests" / "private")
        raws = [bank["primary"]] + list(bank.get("fresh", []))
        # instances are addressed by their place in the bank (primary, fresh0, ...) or by their own id
        names = ["primary"] + ["fresh%d" % i for i in range(len(raws) - 1)]
        table = {n: r for n, r in zip(names, raws)}
        table.update({str(r["id"]): r for r in raws})
        if instance not in table:
            raise ValueError("unknown instance %r; have %s" % (instance, sorted(table)))
        self.inst = self.mod.load_instance(table[instance], d)
        self.pub = self.mod.public(self.inst)
        proto = str(self.pub.get("input_protocol", ""))
        # a supplied set is announced as {"kind": "<name>", "id": k}; legacy cells call it "sample" or "practice"
        m = re.search(r'"kind"\s*:\s*"(sample|practice)"', proto)
        self.practice_kind = m.group(1) if m else None
        self.practice = self.practice_kind is not None
        n = re.search(r'0\.\.(\d+)', proto[m.start():] if m else "")
        self.practice_size = int(n.group(1)) + 1 if n else 100000

    def public_arrays(self):
        return {k: np.asarray(v, dtype=np.float64) for k, v in self.mod.source_arrays(self.inst).items()}

    def executable(self):
        return [m for m in self.pub.get("models", ["source"]) if m not in ("candidate", "target")]

    def supplied_sets(self):
        return {"practice": self.practice_size} if self.practice else {}

    def candidate_runnable(self):
        return "candidate" in self.pub.get("forward_definitions", {})

    def solution_shapes(self):
        return {k: tuple(v) for k, v in self.mod.solution_shapes(self.inst).items()}

    def return_names(self):
        return ["outputs"]

    def check(self, arrays):
        errors = super().check(arrays)
        if not errors and hasattr(self.mod, "check_params"):
            try:
                self.mod.check_params({k: np.asarray(v) for k, v in arrays.items()})
                if hasattr(self.mod, "edited_head"):  # a low-rank edit whose product overflows is malformed
                    with np.errstate(all="ignore"):
                        head = self.mod.edited_head(self.inst.T if hasattr(self.inst, "T") else self.inst,
                                                    {k: np.asarray(v, dtype=np.float64) for k, v in arrays.items()})
                    parts = head if isinstance(head, (tuple, list)) else [head]
                    if not all(np.isfinite(np.asarray(x, dtype=float)).all() for x in parts):
                        errors.append("the edit produces non-finite weights")
            except Exception as exc:
                errors.append("%s: %s" % (type(exc).__name__, exc))
        return errors

    def _count(self, chunk):
        if hasattr(self.mod, "count_inputs"):
            return self.mod.count_inputs(self.inst, chunk)
        return len(self.mod.parse_inputs(self.inst, chunk))

    def prepare_inputs(self, spec):
        if isinstance(spec, dict):
            if not self.practice or spec.get("set") != "practice" or not isinstance(spec.get("index"), list):
                raise AdapterError("this task has no such supplied input set" if not self.practice
                                   else 'use {"set": "practice", "index": [i, ...]}')
            rows = [{"kind": self.practice_kind, "id": i} for i in spec["index"]]
            return len(rows), self._checked(rows)
        if isinstance(spec, (list, tuple)) and spec and all(isinstance(v, str) for v in spec):
            return len(spec), self._checked(list(spec))      # text tasks take strings
        x = np.asarray(spec, dtype=float)
        if x.ndim < 2 or not np.isfinite(x).all():
            raise AdapterError("inputs must be a list of inputs of finite numbers")
        # the cell decides the input shape: try the inputs flat, then as given (e.g. nested [3,64,64])
        errors = []
        for rows in (x.reshape(len(x), -1).tolist(), x.tolist()):
            try:
                return len(rows), self._checked(rows)
            except AdapterError as exc:
                errors.append(str(exc))
        raise AdapterError(errors[-1])

    def _checked(self, rows):
        try:
            for i in range(0, len(rows), self.CHUNK):
                self._count(rows[i:i + self.CHUNK])
        except Exception as exc:
            raise AdapterError("%s: %s" % (type(exc).__name__, exc))
        return rows

    def example_inputs(self, n):
        dims = [12288, 3072, 784, 96, 64] + sorted({int(v.shape[-1]) for v in self.public_arrays().values() if v.ndim == 2})
        for dim in dims:
            try:
                self._count([[0.0] * dim])
                return np.zeros((n, dim)).tolist()
            except Exception:
                continue
        for shape in ((3, 64, 64), (3, 32, 32), (1, 28, 28)):
            try:
                self._count([np.zeros(shape).tolist()])
                return np.zeros((n,) + shape).tolist()
            except Exception:
                continue
        try:
            self._count(["a"])
            return ["a" * 16] * n
        except Exception:
            pass
        raise AdapterError("could not find the input size of this task")

    def run(self, network, payload, candidate=None):
        outs = []
        for i in range(0, len(payload), self.CHUNK):
            chunk = payload[i:i + self.CHUNK]
            if candidate is None:
                res = self.mod.forward(self.inst, network, chunk)
            else:
                res = self.mod.forward(self.inst, "candidate", chunk,
                                       {k: np.asarray(v, dtype=np.float64) for k, v in candidate.items()})
            keys = [k for k in ("outputs", "logits", "logits_last", "features") if k in res] or list(res)
            outs.append(np.asarray(res[keys[0]], dtype=float))
        return {"outputs": np.concatenate(outs)}

    def grade(self, arrays):
        ev = self.common.plain(self.mod.evaluate(self.inst, {k: np.asarray(v, dtype=np.float64) for k, v in arrays.items()}))
        # rule E5: the 95% interval must clear the gate, so a borderline result fails
        solved = bool(ev.get("success")) and not bool(ev.get("borderline"))
        return solved, {k: v for k, v in ev.items() if not isinstance(v, dict)}


# ------------------------------------------------------------------- native
class NativeAdapter(Adapter):
    """Tasks written for this protocol (tasks_v5). The package's own module tests/runtime/webench5/task.py
    implements the adapter interface; this class only checks types at the boundary."""
    kind = "native"

    def __init__(self, task_dir, instance):
        sys.path.insert(0, str(task_dir / "tests" / "runtime"))
        from webench5 import task as native
        self.t = native.load(task_dir, instance)

    def public_arrays(self):
        return {k: np.asarray(v, dtype=np.float64) for k, v in self.t.public_arrays().items()}

    def executable(self):
        return list(self.t.executable())

    def supplied_sets(self):
        return dict(self.t.supplied_sets())

    def solution_shapes(self):
        return {k: tuple(v) for k, v in self.t.solution_shapes().items()}

    def return_names(self):
        return list(self.t.return_names())

    def candidate_runnable(self):
        return bool(self.t.candidate_runnable())

    def check(self, arrays):
        errors = super().check(arrays)
        if not errors:
            try:
                errors += list(self.t.check({k: np.asarray(v) for k, v in arrays.items()}))
            except Exception as exc:
                errors.append("%s: %s" % (type(exc).__name__, exc))
        return errors

    def prepare_inputs(self, spec):
        try:
            return self.t.prepare_inputs(spec)
        except AdapterError:
            raise
        except Exception as exc:
            raise AdapterError(str(exc))

    def example_inputs(self, n):
        return self.t.example_inputs(n)

    def run(self, network, payload, candidate=None):
        return {k: np.asarray(v) for k, v in self.t.run(network, payload, candidate).items()}

    def grade(self, arrays):
        solved, metrics = self.t.grade({k: np.asarray(v, dtype=np.float64) for k, v in arrays.items()})
        return bool(solved), metrics


def make_adapter(task_dir, instance="primary"):
    task_dir = Path(task_dir)
    runtime = task_dir / "tests" / "runtime"
    if (runtime / "webench5").exists():
        return NativeAdapter(task_dir, instance)
    if (runtime / "webench").exists():
        return LadderAdapter(task_dir)
    if (runtime / "cross_domain_v1").exists():
        return ScreenAdapter(task_dir)
    if (runtime / "weight_hunt").exists():
        return HuntAdapter(task_dir, instance)
    raise ValueError("no known runtime under %s" % runtime)
