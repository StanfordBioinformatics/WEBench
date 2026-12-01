#!/usr/bin/env python3
"""EXECUTE and CHECK from inside the solver's container.

  webench-execute '<request JSON>'      run networks (counted by the task's executor)
  webench-check '{"file": "/work/answer.npz"}'   or   webench-check /work/answer.npz

The request is passed to the executor unchanged, so it is parsed, validated and counted there exactly
as in the WEBench harness. This client only reads the files under /work that the request names and
sends their bytes, and it writes the results of a pass to /work/pass_<k>.npz.

Options: --json (print the executor's full answer as JSON; used by the WEBench protocol agent),
--body-file <path> (read the request from a file instead of the command line).
"""
import base64
import json
import os
import sys
import urllib.request
from pathlib import Path

EXECUTOR = os.environ.get("WEBENCH_EXECUTOR", "http://executor:8765")
WORK = "/work"


def describe(path):
    """What the harness would find at this path: outside /work, missing, or a file with its bytes."""
    real = os.path.realpath(path)
    if not (real == WORK or real.startswith(WORK + "/")) or real == WORK:
        return {"status": "outside"}
    if not os.path.exists(real):
        return {"status": "missing"}
    entry = {"status": "ok", "suffix": Path(real).suffix}
    if entry["suffix"] in (".npz", ".npy") and os.path.isfile(real):
        entry["data"] = base64.b64encode(Path(real).read_bytes()).decode()
    return entry


def named_paths(body):
    """The /work paths a request names (networks, inputs, file). A body that does not parse names none;
    the executor then refuses it with the harness's own message."""
    try:
        req = json.loads(body)
    except Exception:
        return []
    found = []
    if isinstance(req, dict):
        for value in [req.get("file"), req.get("inputs")] + (req.get("networks") if isinstance(req.get("networks"), list) else []):
            if isinstance(value, str) and value.startswith(WORK + "/"):
                found.append(value)
    return found


def call(kind, body):
    files = {p: describe(p) for p in named_paths(body)}
    data = json.dumps({"body": body, "files": files}).encode()
    req = urllib.request.Request("%s/%s" % (EXECUTOR, kind), data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as resp:
        return json.loads(resp.read())


def main(argv):
    as_json = "--json" in argv
    argv = [a for a in argv if a != "--json"]
    if len(argv) < 2 or argv[0] not in ("execute", "check"):
        sys.exit(__doc__)
    kind = argv[0]
    if argv[1] == "--body-file":
        body = Path(argv[2]).read_text()
    else:
        body = " ".join(argv[1:])
        if kind == "check" and not body.lstrip().startswith("{"):
            body = json.dumps({"file": body.strip()})
    try:
        out = call(kind, body)
    except urllib.error.HTTPError as exc:
        out = {"executor_error": exc.read().decode(errors="replace")[-3000:]}
    except Exception as exc:
        out = {"executor_error": "%s: %s" % (type(exc).__name__, exc)}
    if "saved_npz" in out:
        Path(WORK, out["saved_name"]).write_bytes(base64.b64decode(out.pop("saved_npz")))
    if as_json:
        print(json.dumps(out))
    else:
        print(out.get("observation") or ("executor error: %s" % out.get("executor_error")))
    return 0 if "executor_error" not in out else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
