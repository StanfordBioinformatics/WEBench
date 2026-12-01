"""WEBench executor: the only place where a task's networks run, inside a Terminal-Bench task.

It runs in its own container next to the solver's container ('main'). It holds the task package,
which is private, and serves three requests over the task's internal network:

  POST /execute   an EXECUTE request: validate, count the pass, run the networks
  POST /check     a CHECK request: validate the format of an answer file
  GET  /status    the counters

Validation, counting, refusals and the text returned are those of
webench_harness/harness/episode.py (Episode._execute and Episode._check), line for line. The only
difference is where files come from: the solver's files under /work live in the other container, so
the client sends their bytes with the request, together with what it found on disk (missing, outside
/work). The counters live here, so a request that bypasses the client is counted in the same way.

Every request is logged to /state/requests.jsonl, with copies of inputs and candidates under
/state/passes, as the harness keeps them (rule R2). The verifier collects /state as an artifact.
"""
import base64
import hashlib
import io
import json
import os
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from adapters import AdapterError, make_adapter  # noqa: E402  (verbatim copy of the harness module)

SESSION = json.loads((HERE / "session.json").read_text())
PACKAGE = Path(os.environ.get("WEBENCH_PACKAGE", "/opt/package"))
STATE = Path(os.environ.get("WEBENCH_STATE", "/state"))
PORT = int(os.environ.get("WEBENCH_PORT", "8765"))


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class Executor:
    def __init__(self):
        limits = SESSION["limits"]
        self.condition = SESSION["condition"]
        self.cap = int(SESSION["samples_per_pass"]) if self.condition == "MAIN" else None
        self.passes_total = limits["main_passes"] if self.condition == "MAIN" else 0
        self.output_chars = limits["python_output_characters"]
        self.adapter = make_adapter(PACKAGE, SESSION["instance"])
        self.passes_used = self.samples_used = 0
        self.tool_seconds = 0.0
        self.n = 0
        STATE.mkdir(parents=True, exist_ok=True)
        (STATE / "passes").mkdir(exist_ok=True)
        self.log = (STATE / "requests.jsonl").open("a")
        self._counters()

    # ------------------------------------------------------------ files sent by the client
    @staticmethod
    def _entry(files, path):
        if not isinstance(path, str) or not path.startswith("/work/"):
            raise AdapterError("paths must start with /work/")
        f = files.get(path)
        if f is None:  # the client did not see this path; treat it as absent
            raise AdapterError("%s does not exist" % path)
        if f.get("status") == "outside":
            raise AdapterError("path leaves /work")
        return f

    def _load_npz(self, files, path):
        f = self._entry(files, path)
        if f.get("status") != "ok":
            raise AdapterError("%s does not exist" % path)
        if f.get("suffix") != ".npz":
            raise AdapterError("%s is not an .npz file" % path)
        data = base64.b64decode(f.get("data") or "")
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        return arrays, _sha(data), data

    # ------------------------------------------------------------ EXECUTE (Episode._execute)
    def execute(self, body, files):
        record = {}
        if self.condition != "MAIN":
            return "EXECUTE is not available in this condition.", record, None
        try:
            req = json.loads(body)
            if not isinstance(req, dict) or set(req) - {"networks", "inputs", "return"}:
                raise AdapterError("the request must be an object with keys networks, inputs and, optionally, return")
            nets = req.get("networks")
            if not isinstance(nets, list) or not nets or len(set(map(str, nets))) != len(nets):
                raise AdapterError("networks must be a non-empty list without repeats")
            if self.passes_used >= self.passes_total:
                raise AdapterError("no passes left")
            plan, hashes, labels, raw = [], {}, set(), {}
            for n in nets:
                label = Path(n).stem if isinstance(n, str) and n.startswith("/work/") else str(n)
                if label in labels or (label in self.adapter.executable() and label != n):
                    raise AdapterError("two networks in one pass would share the result name %r; rename the file" % label)
                labels.add(label)
                if isinstance(n, str) and n in self.adapter.executable():
                    plan.append((n, None))
                elif isinstance(n, str) and n.startswith("/work/"):
                    if not self.adapter.candidate_runnable():
                        raise AdapterError("in this task the answer is not a network, so there is no candidate to run")
                    arrays, digest, data = self._load_npz(files, n)
                    errors = self.adapter.check(arrays)
                    if errors:
                        raise AdapterError("candidate %s is not a valid artifact: %s" % (n, "; ".join(errors)))
                    plan.append((n, arrays))
                    hashes[n] = digest
                    raw[n] = data
                else:
                    raise AdapterError("unknown network %r; runnable: %s, or a candidate file under /work"
                                       % (n, self.adapter.executable()))
            spec = req.get("inputs")
            if isinstance(spec, str):
                f = self._entry(files, spec)
                if f.get("status") != "ok" or f.get("suffix") != ".npy":
                    raise AdapterError("%s is not an existing .npy file" % spec)
                data = base64.b64decode(f.get("data") or "")
                spec = np.load(io.BytesIO(data), allow_pickle=False)
                (STATE / "passes" / ("pass_%d__inputs.npy" % (self.passes_used + 1))).write_bytes(data)  # R2
            count, payload = self.adapter.prepare_inputs(spec)
            if count < 1:
                raise AdapterError("at least one input is required")
            samples = count * len(plan)
            if samples > self.cap:
                raise AdapterError("this pass would use %d samples (%d inputs x %d networks); the cap is %d"
                                   % (samples, count, len(plan), self.cap))
            wanted = req.get("return", ["outputs"])
            if not isinstance(wanted, list) or not wanted or any(w not in self.adapter.return_names() for w in wanted):
                raise AdapterError("return must be a list drawn from %s" % self.adapter.return_names())
        except (Exception, RecursionError) as exc:  # any malformed request is refused free of charge
            record["execute"] = {"accepted": False, "error": "%s: %s" % (type(exc).__name__, exc)}
            return "Request refused; no pass was used. %s" % exc, record, None
        for n, arrays in plan:  # R2: keep every candidate exactly as it was run
            if arrays is not None:
                (STATE / "passes" / ("pass_%d__%s.npz" % (self.passes_used + 1, Path(n).stem))).write_bytes(raw[n])

        # ---- the pass is counted from here on
        self.passes_used += 1
        self.samples_used += samples
        k = self.passes_used
        saved, failed = {}, None
        started = time.perf_counter()
        try:
            for name, arrays in plan:
                out = self.adapter.run(name, payload, candidate=arrays)
                label = Path(name).stem if arrays is not None else name
                for key, value in out.items():
                    if key in wanted or any(key.startswith(w + "_") for w in wanted):
                        saved["%s__%s" % (label, key)] = np.asarray(value)
        except Exception as exc:
            failed = "%s: %s" % (type(exc).__name__, exc)
        seconds = time.perf_counter() - started
        self.tool_seconds += seconds
        record["tool_seconds_added"] = seconds
        npz = None
        if saved:
            buf = io.BytesIO()
            np.savez(buf, **saved)
            npz = buf.getvalue()
        record["execute"] = {"accepted": True, "pass": k, "inputs": count, "networks": [n for n, _ in plan],
                             "samples": samples, "candidate_sha256": hashes, "error": failed,
                             "returned": {key: list(v.shape) for key, v in saved.items()}}
        if failed:
            return "Pass %d was used, but execution failed: %s" % (k, failed), record, npz
        text = json.dumps({key: v.tolist() for key, v in saved.items()})
        if len(text) > self.output_chars:
            text = json.dumps({key: "array of shape %s" % (list(v.shape),) for key, v in saved.items()})
            text += "\nThe values are too long to print; they are saved in /work/pass_%d.npz." % k
        else:
            text += "\nAlso saved in /work/pass_%d.npz." % k
        return "Pass %d: %d inputs x %d networks = %d samples.\n%s" % (k, count, len(plan), samples, text), record, npz

    # ------------------------------------------------------------ CHECK (Episode._check)
    def check(self, body, files):
        record = {}
        try:
            req = json.loads(body)
            arrays, digest, _ = self._load_npz(files, req["file"])
        except (Exception, RecursionError) as exc:
            record["check"] = {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
            return "CHECK failed: %s" % exc, record
        started = time.perf_counter()
        errors = self.adapter.check(arrays)
        seconds = time.perf_counter() - started
        self.tool_seconds += seconds
        record["tool_seconds_added"] = seconds
        record["check"] = {"ok": not errors, "errors": errors, "sha256": digest}
        return ("CHECK: the format is valid." if not errors else "CHECK: format errors: " + "; ".join(errors)), record

    # ------------------------------------------------------------ bookkeeping
    def status(self):
        return {"passes_used": self.passes_used, "passes_total": self.passes_total, "samples_used": self.samples_used,
                "sample_cap": self.cap, "requests": self.n, "tool_seconds": round(self.tool_seconds, 3)}

    def _counters(self):
        (STATE / "counters.json").write_text(json.dumps(self.status(), indent=1) + "\n")

    def handle(self, kind, payload):
        self.n += 1
        body, files = payload.get("body", ""), payload.get("files") or {}
        if kind == "execute":
            obs, record, npz = self.execute(body, files)
        else:
            (obs, record), npz = self.check(body, files), None
        entry = {"n": self.n, "kind": kind, "t": round(time.time(), 3), "body": body,
                 "files": {p: {k: v for k, v in f.items() if k != "data"} for p, f in files.items()},
                 "observation": obs, **record, **self.status()}
        self.log.write(json.dumps(entry, default=str) + "\n")
        self.log.flush()
        self._counters()
        out = {"observation": obs, "record": record, **self.status()}
        if npz is not None:
            out["saved_npz"] = base64.b64encode(npz).decode()
            out["saved_name"] = "pass_%d.npz" % self.passes_used
        return out


class Handler(BaseHTTPRequestHandler):
    executor = None

    def _send(self, code, obj):
        data = json.dumps(obj, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/status":
            return self._send(200, self.executor.status())
        self._send(404, {"error": "not found"})

    def do_POST(self):
        kind = self.path.strip("/")
        if kind not in ("execute", "check"):
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(n) or b"{}")
            self._send(200, self.executor.handle(kind, payload))
        except Exception as exc:  # an executor fault: reported, never hidden
            self._send(500, {"error": "%s: %s" % (type(exc).__name__, exc), "trace": traceback.format_exc()[-2000:]})

    def log_message(self, *args):
        pass


def main():
    Handler.executor = Executor()
    server = HTTPServer(("0.0.0.0", PORT), Handler)
    (STATE / "ready").write_text("ready\n")
    print("webench executor ready: task %s, instance %s, %d passes, cap %s"
          % (SESSION["task"], SESSION["instance"], Handler.executor.passes_total, Handler.executor.cap), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
