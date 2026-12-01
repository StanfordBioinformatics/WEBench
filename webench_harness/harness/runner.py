"""Runs the solver's Python blocks.

LocalRunner is a DEVELOPMENT runner for macOS. It uses sandbox-exec to deny
all network access and all reads and writes under the user's home directory,
which is where the private task files, graders and credentials live. It is
not a container: it does not enforce the RAM limit, and CPU threads are
limited only through the BLAS environment variables. Released runs need a
container runner with the same interface.

The prompt tells the solver to write under /work. A local process has no
/work, so the runner replaces the literal string "/work" in the code by the
episode's work directory. The original code is what gets logged.
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

BLOCKED_MODULES = ("torch", "tensorflow", "jax", "autograd", "mxnet", "paddle", "keras", "theano", "socket_blocked_marker")

PRELUDE = '''
import sys as _sys, os as _os
class _NoAutograd:
    _blocked = %(blocked)r
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self._blocked:
            raise ImportError("%%s is not available in this sandbox" %% name)
        return None
_sys.meta_path.insert(0, _NoAutograd())
import numpy as np
_os.chdir(%(work)r)
W = {k: v for k, v in np.load(%(public)r).items()}
for _v in W.values():
    _v.setflags(write=False)
_v = None
del _v
'''


class RunnerError(RuntimeError):
    pass


class LocalRunner:
    name = "local-macos-sandbox-exec"
    enforces = {"network": True, "home_directory_reads": True, "ram_limit": False, "cpu_threads": "BLAS env only"}

    def __init__(self, work_dir, cpu_threads=2, output_chars=20000, allow_unsandboxed=False):
        self.work = Path(work_dir).resolve()
        self.cpu_threads = cpu_threads
        self.output_chars = output_chars
        self.sandbox = shutil.which("sandbox-exec")
        if not self.sandbox and not allow_unsandboxed:
            raise RunnerError("sandbox-exec not found; refusing to run solver code without a sandbox")
        home = str(Path.home())
        if str(self.work).startswith(home):
            raise RunnerError("the work directory must be outside the home directory")
        self.profile = ('(version 1)(allow default)(deny network*)'
                        '(deny file-read* (subpath "%s"))(deny file-write* (subpath "%s"))' % (home, home))

    def run_python(self, code, public_npz, timeout):
        """Run one code block. Returns (output_text, seconds, timed_out)."""
        script = self.work / "_block.py"
        body = PRELUDE % {"blocked": BLOCKED_MODULES, "work": str(self.work), "public": str(public_npz)}
        body += "\n" + code.replace("/work", str(self.work)) + "\n"
        script.write_text(body)
        env = {"PATH": "/usr/bin:/bin", "HOME": str(self.work), "TMPDIR": str(self.work),
               "PYTHONDONTWRITEBYTECODE": "1"}
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[k] = str(self.cpu_threads)
        cmd = [sys.executable, "-I", str(script)]
        if self.sandbox:
            cmd = [self.sandbox, "-p", self.profile] + cmd
        started = time.perf_counter()
        timed_out = False
        try:
            p = subprocess.run(cmd, cwd=str(self.work), env=env, capture_output=True, text=True, errors="replace", timeout=max(1.0, timeout))
            out = p.stdout + (("\n[stderr]\n" + p.stderr) if p.stderr.strip() else "")
            if p.returncode != 0:
                out += "\n[exit code %d]" % p.returncode
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            out = exc.stdout or ""
            out = out.decode("utf-8", "replace") if isinstance(out, bytes) else out
            out += "\n[stopped: tool-time limit reached]"
        seconds = time.perf_counter() - started
        out = out.replace(str(self.work), "/work")
        if len(out) > self.output_chars:
            out = out[: self.output_chars] + "\n[output cut at %d characters]" % self.output_chars
        try:
            script.unlink()
        except OSError:
            pass
        return out, seconds, timed_out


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


class DockerRunner:
    """Container runner. The code sees only /work: no network, no host files,
    with the RAM and CPU limits enforced by Docker."""
    name = "docker"
    enforces = {"network": True, "home_directory_reads": True, "ram_limit": True, "cpu_threads": "docker --cpus"}

    def __init__(self, work_dir, cpu_threads=2, ram_gb=8, output_chars=20000, image="webench-sandbox:5.2"):
        self.work = Path(work_dir).resolve()
        self.cpu_threads, self.ram_gb, self.output_chars, self.image = cpu_threads, ram_gb, output_chars, image
        # WEBENCH_CONTAINER=podman: rootless Podman on hosts where the user may not use Docker. Same image, same
        # flags, with two differences that are recorded in every episode: the user is mapped with --userns=keep-id,
        # the CPU limit is an affinity pin to cpu_threads cores (rootless Podman has no CPU controller here), and the
        # process namespace is the host's (--pid=host), because an LXC host cannot mount a new /proc.
        self.bin = os.environ.get("WEBENCH_CONTAINER", "docker")
        if not shutil.which(self.bin):
            raise RunnerError("%s not found" % self.bin)
        for attempt in range(6):   # rootless Podman can fail transiently when many episodes start at once
            probe = subprocess.run([self.bin, "image", "inspect", "--format", "{{.Id}}", image], capture_output=True, text=True)
            if probe.returncode == 0 or self.bin == "docker":
                break
            time.sleep(2.0 + 3.0 * attempt)
        if probe.returncode != 0:
            raise RunnerError("sandbox image %s not found; build it from sandbox/Dockerfile (%s)" % (image, probe.stderr.strip()[-200:]))
        self.image_id = "%s %s" % (image, probe.stdout.strip())
        self.n = 0
        self.cores = None
        if self.bin != "docker":
            import random
            allowed = sorted(os.sched_getaffinity(0))
            self.cores = sorted(random.sample(allowed, min(cpu_threads, len(allowed))))
            self.name = self.bin
            self.enforces = {"network": True, "home_directory_reads": True, "ram_limit": True,
                             "cpu_threads": "affinity pin to cores %s and thread-pool variables; not a hard limit" % self.cores,
                             "process_namespace": "shared with the host (the host is an LXC container that cannot mount a new /proc); "
                                                  "host files, the home directory and the network are still blocked"}

    def run_python(self, code, public_npz, timeout):
        self.n += 1
        script = self.work / "_block.py"
        script.write_text(DOCKER_PRELUDE % {"blocked": BLOCKED_MODULES} + "\n" + code + "\n")
        name = "webench_%s_%d" % (self.work.name, self.n)
        cmd = [self.bin, "run", "--rm", "--name", name, "--network", "none",
               "--memory", "%dg" % self.ram_gb, "--memory-swap", "%dg" % self.ram_gb,
               "--pids-limit", "256", "--cap-drop", "ALL",
               "--security-opt", "no-new-privileges", "--read-only", "--tmpfs", "/tmp:size=256m",
               "--user", "%d:%d" % (os.getuid(), os.getgid()), "-e", "HOME=/work",
               "-e", "PYTHONDONTWRITEBYTECODE=1"]
        if self.bin == "docker":
            cmd += ["--cpus", str(self.cpu_threads)]
        else:
            cmd = ["taskset", "-c", ",".join(str(c) for c in self.cores)] + cmd + ["--userns=keep-id", "--pid=host"]
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            cmd += ["-e", "%s=%d" % (k, self.cpu_threads)]
        cmd += ["-v", "%s:/work" % self.work, "-w", "/work", self.image, "python", "-I", "/work/_block.py"]
        started = time.perf_counter()
        timed_out = False
        try:
            for attempt in range(5):
                p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=max(5.0, timeout))
                # exit code 125 is the container engine failing before the code starts: retry, never show it to the solver
                if p.returncode != 125:
                    break
                subprocess.run([self.bin, "rm", "-f", name], capture_output=True)
                time.sleep(3.0 + 4.0 * attempt)
                started = time.perf_counter()
            else:
                raise RunnerError("the container engine failed to start the sandbox: %s" % p.stderr.strip()[-300:])
            out = p.stdout + (("\n[stderr]\n" + p.stderr) if p.stderr.strip() else "")
            if p.returncode != 0:
                out += "\n[exit code %d]" % p.returncode
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            subprocess.run([self.bin, "kill", name], capture_output=True)
            out = exc.stdout or ""
            out = out.decode("utf-8", "replace") if isinstance(out, bytes) else out
            out += "\n[stopped: tool-time limit reached]"
        seconds = time.perf_counter() - started
        if len(out) > self.output_chars:
            out = out[: self.output_chars] + "\n[output cut at %d characters]" % self.output_chars
        try:
            script.unlink()
        except OSError:
            pass
        return out, seconds, timed_out


def default_runner(work_dir, cpu_threads, ram_gb, output_chars):
    """macOS: sandbox-exec (development). Elsewhere: Docker. WEBENCH_RUNNER overrides."""
    choice = os.environ.get("WEBENCH_RUNNER") or ("local" if sys.platform == "darwin" else "docker")
    if choice == "docker":
        return DockerRunner(work_dir, cpu_threads=cpu_threads, ram_gb=ram_gb, output_chars=output_chars)
    return LocalRunner(work_dir, cpu_threads=cpu_threads, output_chars=output_chars)
