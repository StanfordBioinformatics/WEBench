"""Metered forward oracle for one WEB task.

Runs inside the `oracle` sidecar container, which the agent cannot read.
The agent container reaches it at http://oracle:8000.

Endpoints
  GET  /status            budget and public model names (free)
  POST /check  {recipe}   interpret + shape/validity check, no network execution (free)
  POST /forward {models:[..], inputs:[..], recipe?}   metered network evaluation

Every accepted /forward call is charged BEFORE execution and persisted to the
state directory; a backend failure after admission still costs the budget.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from weight_boundary import tasks
from weight_boundary.protocol import ForwardBudget, ForwardBudgetError
from webench import common

TASK_PATH = Path(os.environ.get("WEB_TASK", "/opt/oracle/private/task.json"))
STATE_DIR = Path(os.environ.get("WEB_STATE", "/opt/oracle/state"))
ASSETS = os.environ.get("WEB_ASSETS", "/opt/oracle/assets")
PORT = int(os.environ.get("WEB_PORT", "8000"))

LOCK = threading.Lock()


class Oracle:
    def __init__(self):
        self.task = common.load_task(TASK_PATH)
        if Path(ASSETS).exists():
            common.configure_assets(ASSETS)
        self.public = tasks.public_task(self.task)
        self.budget = ForwardBudget(common.FORWARD_LIMIT, common.MAX_BATCH, common.MAX_MODELS)
        initial = int(self.public.get("initial_forward_evaluations", 0))
        # Pre-charged packet (image-assisted CNN tasks only), replicated 8 at a time.
        while initial > 0:
            step = min(8, initial)
            self.budget.charge(step, 1)
            initial -= step
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        self.log = STATE_DIR / "requests.jsonl"
        self.persist()

    def persist(self):
        (STATE_DIR / "budget.json").write_text(json.dumps(self.budget.snapshot(), indent=1))

    def record(self, entry):
        with self.log.open("a") as f:
            f.write(json.dumps(entry) + "\n")

    def status(self):
        return {"forward_limit": self.budget.limit, "used": self.budget.used,
                "remaining": self.budget.remaining, "max_batch": self.budget.max_batch,
                "max_models": self.budget.max_models,
                "models": sorted(set(self.public.get("models", {})) | {"candidate"}),
                "input_protocol": self.public.get("input_protocol", "numeric_rows")}

    def check(self, recipe):
        from weight_boundary.protocol import evaluate_construction
        params = evaluate_construction(recipe, tasks.source_arrays(self.task), tasks.solution_shapes(self.task))
        common.build_submission(self.task, recipe)  # task-specific validity constraints
        return {"valid": True, "params": {k: list(np.asarray(v).shape) for k, v in params.items()}}

    def forward(self, models, inputs, recipe=None):
        public = self.public
        if (not isinstance(models, list) or not 1 <= len(models) <= self.budget.max_models
                or any(not isinstance(m, str) for m in models) or len(set(models)) != len(models)
                or any(m not in set(public.get("models", {})) | {"candidate", "target"} for m in models)
                or len({"target" if m == "candidate" else m for m in models}) != len(models)):
            raise ValueError("models must list one or two distinct public model names or 'candidate'")
        image_mode = public.get("input_protocol") == "cnn_descriptors"
        if image_mode:
            rows = tasks.validate_forward_inputs(self.task, inputs)
            n = len(rows)
        else:
            arr = np.asarray(inputs, dtype=np.float64)
            if arr.ndim != 2 or not 1 <= len(arr) <= self.budget.max_batch or not np.isfinite(arr).all():
                raise ValueError("inputs must be 1..8 finite numeric rows")
            rows, n = arr.tolist(), len(arr)
        candidate = None
        if "candidate" in models or "target" in models:
            if recipe is None:
                raise ValueError("candidate evaluation requires a recipe")
            candidate = common.build_submission(self.task, recipe)
        with LOCK:
            event = self.budget.charge(n, len(models))
            self.persist()
        try:
            outputs = {m: common.plain(tasks.forward_query(self.task, "target" if m == "candidate" else m, rows, candidate))
                       for m in models}
        except Exception as exc:
            return {"charge": event, "backend_error": f"{type(exc).__name__}: {exc}",
                    "remaining": self.budget.remaining}
        return {"charge": event, "outputs": outputs, "remaining": self.budget.remaining}


ORACLE = None


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # quiet
        pass

    def do_GET(self):
        if self.path.rstrip("/") in ("", "/status"):
            return self._send(200, ORACLE.status())
        self._send(404, {"error": "unknown endpoint"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length > 8_000_000:
            return self._send(413, {"error": "request too large"})
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError as exc:
            return self._send(400, {"error": f"invalid JSON: {exc}"})
        started = time.time()
        try:
            if self.path.rstrip("/") == "/check":
                result = ORACLE.check(body.get("recipe"))
            elif self.path.rstrip("/") == "/forward":
                result = ORACLE.forward(body.get("models"), body.get("inputs"), body.get("recipe"))
            else:
                return self._send(404, {"error": "unknown endpoint"})
            ORACLE.record({"at": started, "path": self.path, "request": body, "ok": True,
                           "seconds": time.time() - started, "used": ORACLE.budget.used})
            self._send(200, result)
        except ForwardBudgetError as exc:
            ORACLE.record({"at": started, "path": self.path, "request": body, "ok": False, "error": str(exc)})
            self._send(429, {"error": str(exc), "remaining": ORACLE.budget.remaining})
        except Exception as exc:
            ORACLE.record({"at": started, "path": self.path, "request": body, "ok": False,
                           "error": f"{type(exc).__name__}: {exc}"})
            self._send(400, {"error": f"{type(exc).__name__}: {exc}", "remaining": ORACLE.budget.remaining})


def main():
    global ORACLE
    ORACLE = Oracle()
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"WEB oracle serving {ORACLE.task['category']} level {ORACLE.task['level']} on :{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
