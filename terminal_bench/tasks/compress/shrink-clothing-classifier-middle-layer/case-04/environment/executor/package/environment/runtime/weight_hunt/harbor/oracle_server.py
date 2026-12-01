"""Metered forward oracle for one hunt cell (runs in the private `oracle` sidecar).

Endpoints (same wire format as the WEB v0.1 oracle, so the agent-side `forward` tool is reused):
  GET  /status                         budget, public model names, input protocol (free)
  POST /check   {recipe}               interpret + shape check on the public arrays, no network run (free)
  POST /forward {models, inputs, recipe?}   metered evaluation; charged BEFORE execution
State (budget.json, requests.jsonl) is persisted under WEB_STATE and collected as a trial artifact.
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

from weight_boundary.protocol import ForwardBudget, ForwardBudgetError
from weight_hunt.harbor import common

PRIVATE = Path(os.environ.get("WEB_PRIVATE", "/opt/oracle/private"))
STATE_DIR = Path(os.environ.get("WEB_STATE", "/opt/oracle/state"))
PORT = int(os.environ.get("WEB_PORT", "8000"))
LOCK = threading.Lock()


class Oracle:
    def __init__(self):
        self.mod, self.bank, self.dir = common.load_private(PRIVATE)
        self.inst = self.mod.load_instance(self.bank["primary"], self.dir)
        self.public = common.plain(self.mod.public(self.inst))
        self.source = common.source_arrays(self.mod, self.inst)
        self.shapes = self.mod.solution_shapes(self.inst)
        self.budget = ForwardBudget(common.FORWARD_LIMIT, common.MAX_BATCH, common.MAX_MODELS)
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        if (STATE_DIR / "budget.json").exists():
            raise RuntimeError("one persistent oracle per trial; refusing budget reset")
        self.log = STATE_DIR / "requests.jsonl"
        self.persist()

    def persist(self):
        (STATE_DIR / "budget.json").write_text(json.dumps(self.budget.snapshot(), indent=1))

    def record(self, entry):
        with self.log.open("a") as f:
            f.write(json.dumps(entry) + "\n")

    def status(self):
        return {"forward_limit": self.budget.limit, "used": self.budget.used, "remaining": self.budget.remaining,
                "max_batch": self.budget.max_batch, "max_models": self.budget.max_models,
                "models": sorted(set(self.public.get("models", [])) | {"candidate"}),
                "input_protocol": self.public.get("input_protocol")}

    def check(self, recipe):
        params = common.construct(recipe, self.source, self.shapes)
        return {"valid": True, "params": {k: list(np.asarray(v).shape) for k, v in params.items()},
                "finite": all(np.isfinite(np.asarray(v)).all() for v in params.values())}

    def forward(self, models, inputs, recipe=None):
        pub_models = set(self.public.get("models", []))
        if (not isinstance(models, list) or not 1 <= len(models) <= self.budget.max_models
                or any(not isinstance(m, str) for m in models) or len(set(models)) != len(models)
                or any(m not in pub_models | {"candidate"} for m in models)):
            raise ValueError("models must list one or two distinct public model names or 'candidate'")
        n = self.mod.count_inputs(self.inst, inputs)
        if type(n) is not int or not 1 <= n <= self.budget.max_batch:
            raise ValueError("1..8 inputs per forward call")
        params = None
        if "candidate" in models:
            if recipe is None:
                raise ValueError("candidate evaluation requires a recipe")
            params = common.construct(recipe, self.source, self.shapes)
        with LOCK:
            event = self.budget.charge(n, len(models))
            self.persist()
        try:
            outputs = {m: common.plain(self.mod.forward(self.inst, m, inputs, params if m == "candidate" else None))
                       for m in models}
        except Exception as exc:
            return {"charge": event, "backend_error": f"{type(exc).__name__}: {exc}", "remaining": self.budget.remaining}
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

    def log_message(self, *args):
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
    print(f"hunt oracle serving {ORACLE.mod.CELL} on :{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
