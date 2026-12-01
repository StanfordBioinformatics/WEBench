"""One episode: one solver context on one task instance, under the v5.4 rules.

The harness owns everything the rules meter:
  - replies (C5), tool time (C5), passes and samples per pass (C2);
  - the four actions: python, execute (MAIN only), check, submit;
  - the WHY line on Python blocks (H2);
  - the log (R2): prompt, every reply, every action and result, hashes, timing.

It does not decide method-rule compliance. It writes static flags for the
audit (H2 step 1); the LLM judge and the human review come after.
"""
import hashlib
import importlib.util
import json
import os
import re
import shutil
import tempfile
import textwrap
import time
from pathlib import Path

import numpy as np

from .adapters import AdapterError, make_adapter
from .audit import static_flags
from .runner import default_runner

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "protocol"
# the closing fence must stand on its own line, so ``` inside a string does not end the block
BLOCK = re.compile(r"```(python|execute|check|submit)[ \t]*\n(.*?)\n[ \t]*```", re.S)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _load_assembler():
    spec = importlib.util.spec_from_file_location("assemble", PROTOCOL / "assemble.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _harness_hash():
    h = hashlib.sha256()
    for f in sorted(list((ROOT / "harness").glob("*.py")) + list(PROTOCOL.rglob("*.txt")) + list(PROTOCOL.glob("*.json"))
                    + list(PROTOCOL.glob("*.py")) + list(PROTOCOL.glob("*.md"))):
        h.update(f.name.encode() + b"\0" + f.read_bytes())
    return h.hexdigest()


def _package_hash(task_dir):
    """Hash of the task's private instance list and public bundle (identifies the task version)."""
    h = hashlib.sha256()
    for rel in ("tests/private/bank.json", "tests/private/task.json", "tests/private/cell.json",
                "environment/public/public.json"):
        f = Path(task_dir) / rel
        if f.exists():
            h.update(rel.encode() + b"\0" + f.read_bytes())
    return h.hexdigest()


def parse_reply(text):
    """Return (kind, body, error). kind is None for a text-only reply."""
    blocks = BLOCK.findall(text)
    if not blocks:
        return None, None, None
    if len(blocks) > 1:
        return "invalid", None, "A reply may hold at most one action block; this one holds %d. Nothing was run." % len(blocks)
    return blocks[0][0], blocks[0][1], None


class Episode:
    def __init__(self, fields_path, out_dir, runner=None, preload=None):
        self.fields_path = Path(fields_path)
        self.fields = json.loads(self.fields_path.read_text())
        self.settings = json.loads((PROTOCOL / "settings.json").read_text())
        self.prompt = _load_assembler().assemble(self.fields_path)
        self.condition = self.fields["CONDITION"]
        self.cap = int(self.fields["SAMPLES_PER_PASS"]) if self.condition == "MAIN" else None
        self.passes_total = self.settings["main_passes"] if self.condition == "MAIN" else 0
        self.replies_total = self.settings["total_replies"]
        self.tool_seconds_total = 60.0 * self.settings["tool_minutes"]
        self.submit_path = self.fields["PATH"]

        bundle = self.fields["_source_bundle"]
        mapping = os.environ.get("WEBENCH_ROOT_MAP")  # "old_root=new_root": the contracts hold absolute paths
        if mapping:
            old, new = mapping.split("=", 1)
            if bundle.startswith(old):
                bundle = new + bundle[len(old):]
        self.task_dir = Path(bundle).parents[2]
        self.adapter = make_adapter(self.task_dir, self.fields["INSTANCE_ID"].split("/")[-1])
        exe, sets = self.adapter.executable(), self.adapter.supplied_sets()
        if self.condition == "MAIN":  # E0: prompt and tool agree
            stated = [x.strip() for x in str(self.fields["EXECUTABLE_NETWORKS"]).split(",")]
            if exe and sorted(stated) != sorted(exe):
                raise ValueError("contract says runnable networks %s, the task has %s" % (stated, exe))
            if bool(sets) != (not str(self.fields["SUPPLIED_INPUT_SETS"]).strip().lower().startswith("none")):
                raise ValueError("contract and task disagree on supplied input sets: %s" % sets)

        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        tmp_root = "/private/tmp" if Path("/private/tmp").exists() else "/tmp"
        self.work = Path(tempfile.mkdtemp(prefix="webench_work_", dir=os.environ.get("WEBENCH_WORK_ROOT", tmp_root))).resolve()
        os.chmod(self.work, 0o755)
        self.public_npz = self.work / "_public.npz"
        public = self.adapter.public_arrays()
        self.parameter_count = int(sum(v.size for v in public.values()))  # H4: reported with every result
        (self.out / "passes").mkdir(exist_ok=True)
        self.public_master = self.out / "public.npz"  # outside /work: the solver cannot change it
        np.savez(self.public_master, **public)
        shutil.copyfile(self.public_master, self.public_npz)
        self.public_sha = _sha(self.public_master.read_bytes())
        for name, src in (preload or {}).items():  # qualification only: place a file in /work before the episode
            (self.work / name).write_bytes(Path(src).read_bytes())
        self.runner = runner or default_runner(self.work, self.settings["cpu_threads"], self.settings["ram_gb"],
                                               self.settings["python_output_characters"])

        self.replies_used = self.passes_used = self.samples_used = 0
        self.tool_seconds = 0.0
        self.done = False
        self.ended_by = None
        self.result = None
        self.code_blocks = []
        self.events = (self.out / "events.jsonl").open("w")
        (self.out / "prompt.txt").write_text(self.prompt)
        (self.out / "contract.fields.json").write_bytes(self.fields_path.read_bytes())
        self._log({"event": "start", "task": self.fields["TASK_ID"], "instance": self.fields["INSTANCE_ID"],
                   "condition": self.condition, "rules_version": self.settings["version"],
                   "prompt_sha256": _sha(self.prompt.encode()), "contract_sha256": _sha(self.fields_path.read_bytes()),
                   "sample_cap": self.cap, "passes": self.passes_total, "replies": self.replies_total,
                   "tool_seconds": self.tool_seconds_total, "runner": self.runner.name,
                   "runner_enforces": self.runner.enforces, "runner_image": getattr(self.runner, "image_id", None),
                   "adapter": self.adapter.kind, "public_arrays_sha256": self.public_sha,
                   "parameter_count": self.parameter_count, "harness_sha256": _harness_hash(),
                   "task_package_sha256": _package_hash(self.task_dir),
                   "preloaded": sorted((preload or {}).keys())})

    # ------------------------------------------------------------ helpers
    def _log(self, record):
        record["t"] = round(time.time(), 3)
        self.events.write(json.dumps(record, default=str) + "\n")
        self.events.flush()

    def _work_path(self, path):
        """Map a solver path under /work to the real work directory, or raise."""
        if not isinstance(path, str) or not path.startswith("/work/"):
            raise AdapterError("paths must start with /work/")
        real = (self.work / path[len("/work/"):]).resolve()
        if self.work not in real.parents:
            raise AdapterError("path leaves /work")
        return real

    def _load_npz(self, path):
        real = self._work_path(path)
        if not real.exists():
            raise AdapterError("%s does not exist" % path)
        if real.suffix != ".npz":
            raise AdapterError("%s is not an .npz file" % path)
        data = real.read_bytes()
        with np.load(real, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        return arrays, _sha(data)

    def _status(self):
        left = "passes left %d of %d; " % (self.passes_total - self.passes_used, self.passes_total) if self.condition == "MAIN" else ""
        return "[%sreplies left %d of %d; tool time used %.0f s of %.0f s]" % (
            left, self.replies_total - self.replies_used, self.replies_total, self.tool_seconds, self.tool_seconds_total)

    # --------------------------------------------------------------- step
    def step(self, reply):
        """Process one solver reply. Returns the observation shown to the solver."""
        if self.done:
            raise RuntimeError("episode is over")
        self.replies_used += 1
        kind, body, error = parse_reply(reply)
        record = {"event": "reply", "n": self.replies_used, "reply": reply, "action": kind}
        started = time.perf_counter()
        if error:
            obs = error
        elif kind is None:
            obs = "No action block found. Nothing was run."
        else:
            # nothing the solver sends may stop the harness: an unexpected failure is answered, not raised
            try:
                obs = {"python": self._python, "execute": self._execute, "check": self._check,
                       "submit": self._submit}[kind](body, record)
            except (Exception, RecursionError) as exc:
                record["harness_exception"] = "%s: %s" % (type(exc).__name__, exc)
                obs = "The request could not be processed (%s). Nothing was run." % type(exc).__name__
        record["seconds"] = round(time.perf_counter() - started, 4)
        if not self.done:
            if self.replies_used >= self.replies_total:
                obs += "\n" + self._finish("reply limit")
            elif self.tool_seconds >= self.tool_seconds_total:
                obs += "\n" + self._finish("tool-time limit")
            else:
                obs += "\n" + self._status()
        record.update(observation=obs, passes_used=self.passes_used, samples_used=self.samples_used,
                      tool_seconds=round(self.tool_seconds, 3))
        self._log(record)
        if self.done:
            self._log({"event": "end", **self.result})
            self.events.close()
        return obs

    # ------------------------------------------------------------- actions
    def _python(self, code, record):
        code = textwrap.dedent(code)  # the prompt shows blocks indented
        first = next((line for line in code.splitlines() if line.strip()), "")
        if not first.strip().startswith("# WHY:"):
            record["python_run"] = False
            return "Not run: a Python block must start with a line '# WHY: <what this computes and why>'."
        self.code_blocks.append({"reply": self.replies_used, "code": code, "flags": static_flags(code)})
        if not self.public_npz.exists() or _sha(self.public_npz.read_bytes()) != self.public_sha:
            shutil.copyfile(self.public_master, self.public_npz)  # W is always the task's arrays
        out, seconds, timed_out = self.runner.run_python(code, self.public_npz, self.tool_seconds_total - self.tool_seconds)
        self.tool_seconds += seconds
        record.update(python_run=True, python_seconds=round(seconds, 3), timed_out=timed_out,
                      static_flags=self.code_blocks[-1]["flags"])
        return out if out.strip() else "(no output)"

    def _execute(self, body, record):
        if self.condition != "MAIN":
            return "EXECUTE is not available in this condition."
        # ---- validation: failures here cost a reply but no pass
        try:
            req = json.loads(body)
            if not isinstance(req, dict) or set(req) - {"networks", "inputs", "return"}:
                raise AdapterError("the request must be an object with keys networks, inputs and, optionally, return")
            nets = req.get("networks")
            if not isinstance(nets, list) or not nets or len(set(map(str, nets))) != len(nets):
                raise AdapterError("networks must be a non-empty list without repeats")
            if self.passes_used >= self.passes_total:
                raise AdapterError("no passes left")
            plan, hashes, labels = [], {}, set()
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
                    arrays, digest = self._load_npz(n)
                    errors = self.adapter.check(arrays)
                    if errors:
                        raise AdapterError("candidate %s is not a valid artifact: %s" % (n, "; ".join(errors)))
                    plan.append((n, arrays))
                    hashes[n] = digest
                else:
                    raise AdapterError("unknown network %r; runnable: %s, or a candidate file under /work"
                                       % (n, self.adapter.executable()))
            spec = req.get("inputs")
            if isinstance(spec, str):
                real = self._work_path(spec)
                if not real.exists() or real.suffix != ".npy":
                    raise AdapterError("%s is not an existing .npy file" % spec)
                spec = np.load(real, allow_pickle=False)
                shutil.copyfile(real, self.out / "passes" / ("pass_%d__inputs.npy" % (self.passes_used + 1)))  # R2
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
            return "Request refused; no pass was used. %s" % exc
        for n, arrays in plan:  # R2: keep every candidate exactly as it was run
            if arrays is not None:
                shutil.copyfile(self._work_path(n), self.out / "passes" / ("pass_%d__%s.npz" % (self.passes_used + 1, Path(n).stem)))

        # ---- the pass is counted from here on
        self.passes_used += 1
        self.samples_used += samples
        k = self.passes_used
        saved, summary, failed = {}, {}, None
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
        self.tool_seconds += time.perf_counter() - started
        if saved:
            np.savez(self.work / ("pass_%d.npz" % k), **saved)
        record["execute"] = {"accepted": True, "pass": k, "inputs": count, "networks": [n for n, _ in plan],
                             "samples": samples, "candidate_sha256": hashes, "error": failed,
                             "returned": {key: list(v.shape) for key, v in saved.items()}}
        if failed:
            return "Pass %d was used, but execution failed: %s" % (k, failed)
        text = json.dumps({key: v.tolist() for key, v in saved.items()})
        limit = self.settings["python_output_characters"]
        if len(text) > limit:
            text = json.dumps({key: "array of shape %s" % (list(v.shape),) for key, v in saved.items()})
            text += "\nThe values are too long to print; they are saved in /work/pass_%d.npz." % k
        else:
            text += "\nAlso saved in /work/pass_%d.npz." % k
        return "Pass %d: %d inputs x %d networks = %d samples.\n%s" % (k, count, len(plan), samples, text)

    def _check(self, body, record):
        try:
            req = json.loads(body)
            arrays, digest = self._load_npz(req["file"])
        except (Exception, RecursionError) as exc:
            record["check"] = {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
            return "CHECK failed: %s" % exc
        started = time.perf_counter()
        errors = self.adapter.check(arrays)
        self.tool_seconds += time.perf_counter() - started
        record["check"] = {"ok": not errors, "errors": errors, "sha256": digest}
        return "CHECK: the format is valid." if not errors else "CHECK: format errors: " + "; ".join(errors)

    def _submit(self, body, record):
        try:
            req = json.loads(body)
            path = req["file"]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            return "SUBMIT refused: %s. Use {\"file\": \"%s\"}." % (exc, self.submit_path)
        if path != self.submit_path:
            return "SUBMIT refused: the artifact must be at %s." % self.submit_path
        return self._finish("submit")

    # ------------------------------------------------------------- ending
    def _finish(self, reason):
        self.done = True
        self.ended_by = reason
        grade = {"solved": False, "metrics": None, "submission_sha256": None, "error": None}
        try:
            arrays, digest = self._load_npz(self.submit_path)
            grade["submission_sha256"] = digest
            errors = self.adapter.check(arrays)
            if errors:
                grade["error"] = "malformed submission: " + "; ".join(errors)
            else:
                solved, metrics = self.adapter.grade(arrays)
                grade.update(solved=bool(solved), metrics=metrics)
        except AdapterError as exc:
            grade["error"] = "no gradable submission: %s" % exc
        except (OSError, ValueError, TypeError, EOFError) as exc:  # a file that is not a readable npz
            grade["error"] = "no gradable submission: %s: %s" % (type(exc).__name__, exc)
        except Exception as exc:  # grader fault: recorded, never hidden
            grade["error"] = "grader error: %s: %s" % (type(exc).__name__, exc)
        flagged = [b for b in self.code_blocks if b["flags"]]
        self.result = {
            "task": self.fields["TASK_ID"], "instance": self.fields["INSTANCE_ID"], "condition": self.condition,
            "rules_version": self.settings["version"], "ended_by": reason,
            "replies_used": self.replies_used, "passes_used": self.passes_used, "samples_used": self.samples_used,
            "tool_seconds": round(self.tool_seconds, 3),
            "gates_met": grade["solved"], "grader_metrics": grade["metrics"], "grader_error": grade["error"],
            "submission_sha256": grade["submission_sha256"],
            "compliant": "pending audit (H2)",
            "solved": "pending audit; gates met = %s" % grade["solved"],
            "quality_S": "unavailable: this contract declares no loss anchors (S2)",
            "python_blocks": len(self.code_blocks), "python_blocks_flagged": len(flagged),
            "parameter_count": self.parameter_count,
        }
        # keep everything the solver produced (R2), then remove the temporary work directory
        try:
            shutil.copytree(self.work, self.out / "work", ignore=shutil.ignore_patterns("_public.npz", "_block.py"),
                            dirs_exist_ok=True, symlinks=True)
        except Exception as exc:  # the result is written whatever the solver left in /work
            self.result["work_copy_error"] = "%s: %s" % (type(exc).__name__, str(exc)[:300])
        shutil.rmtree(self.work, ignore_errors=True)
        (self.out / "result.json").write_text(json.dumps(self.result, indent=1, default=str) + "\n")
        (self.out / "audit_input.json").write_text(json.dumps(self.code_blocks, indent=1) + "\n")
        return "Episode ended (%s). The submission has been recorded." % reason
