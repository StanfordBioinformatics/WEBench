#!/usr/bin/env python3
"""Run one Python block of the solver, as the WEBench harness does (harness/runner.py, DockerRunner).

Usage: run_block.py <code file> <seconds left> <output characters>
Prints one JSON line: {"out": ..., "seconds": ..., "timed_out": ...}.

The block runs as the unprivileged user 'solver' in /work, with W preloaded read-only from the task's
arrays, autograd frameworks blocked, two threads for numerical libraries, and the remaining tool time
as its time limit. Its output is cut at the stated number of characters.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

BLOCKED_MODULES = ("torch", "tensorflow", "jax", "autograd", "mxnet", "paddle", "keras", "theano", "socket_blocked_marker")

DOCKER_PRELUDE = '''
import sys as _sys
class _NoAutograd:
    _blocked = %(blocked)r
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self._blocked:
            raise ImportError("%%s is not available in this sandbox" %% name)
        return None
_sys.meta_path.insert(0, _NoAutograd())
import numpy as np
W = {k: v for k, v in np.load("/work/_public.npz").items()}
for _v in W.values():
    _v.setflags(write=False)
_v = None
del _v
'''

PUBLIC, MASTER = "/work/_public.npz", "/opt/webench/public.npz"


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    src, timeout, output_chars = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    code = open(src).read()
    if not os.path.exists(PUBLIC) or sha(PUBLIC) != sha(MASTER):
        shutil.copyfile(MASTER, PUBLIC)  # W is always the task's arrays
    script = "/work/_block.py"
    with open(script, "w") as f:
        f.write(DOCKER_PRELUDE % {"blocked": BLOCKED_MODULES} + "\n" + code + "\n")
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/work", "PYTHONDONTWRITEBYTECODE": "1"}
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = os.environ.get(k, "2")
    started = time.perf_counter()
    timed_out = False
    try:
        p = subprocess.run([sys.executable, "-I", script], cwd="/work", env=env, capture_output=True, text=True,
                           errors="replace", timeout=max(5.0, timeout))
        out = p.stdout + (("\n[stderr]\n" + p.stderr) if p.stderr.strip() else "")
        if p.returncode != 0:
            out += "\n[exit code %d]" % p.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        out = exc.stdout or ""
        out = out.decode("utf-8", "replace") if isinstance(out, bytes) else out
        out += "\n[stopped: tool-time limit reached]"
    seconds = time.perf_counter() - started
    if len(out) > output_chars:
        out = out[:output_chars] + "\n[output cut at %d characters]" % output_chars
    try:
        os.unlink(script)
    except OSError:
        pass
    print(json.dumps({"out": out, "seconds": seconds, "timed_out": timed_out}))


if __name__ == "__main__":
    main()
