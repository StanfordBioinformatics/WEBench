"""The WEBench protocol as a Terminal-Bench (Harbor) agent.

This agent does what webench_harness/harness/episode.py does, inside a converted Terminal-Bench task:
it gives the model the exact task statement, offers it no tool, and acts on the one reply block of each
reply:
  python   run the block in the solver's container (as user 'solver', W preloaded, autograd blocked)
  execute  pass the request to the task's executor, which counts passes and runs the networks
  check    pass the request to the executor, which checks the answer's format
  submit   end the session; the Terminal-Bench verifier then grades the file at the submission path
with the limits of the rules (90 replies, 60 minutes of tool time; the executor enforces 50 passes and
the sample cap). Observations, refusals and the status line are those of the harness.

The model is reached through the harness's own connection (harness/codex_solver.py), imported from the
WEBench harness folder; nothing is copied. A replay solver, which sends the replies of a recorded session,
serves to test the conversion.

Use:
  PYTHONPATH=<folder holding terminal_bench/> harbor run -p <task> \\
      -a terminal_bench.agent.webench_agent:WebenchProtocolAgent \\
      --ak solver=codex --ak codex_home=<shared Codex home>       # gpt-6-astra, settings of the harness
      --ak solver=replay --ak replay=<messages.jsonl or events.jsonl>   # replay a recorded session

Options (--ak): solver (codex | replay), model (default gpt-6-astra), codex_home, auth (auth.json),
replay, harness (path of webench_harness; default ../../webench_harness next to this folder).
"""
import asyncio
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

HERE = Path(__file__).resolve().parent
DEFAULT_HARNESS = HERE.parents[1] / "webench_harness"

# The reply grammar of the harness (harness/episode.py). Checked against the harness source at start-up.
BLOCK_SOURCE = r'''BLOCK = re.compile(r"```(python|execute|check|submit)[ \t]*\n(.*?)\n[ \t]*```", re.S)'''
BLOCK = re.compile(r"```(python|execute|check|submit)[ \t]*\n(.*?)\n[ \t]*```", re.S)


STATUS_LINE = re.compile(r"\n\[(passes left \d+ of \d+; )?replies left \d+ of \d+; tool time used \d+ s of \d+ s\]$")


def comparable(observation):
    """An observation without the status line, whose tool time depends on the machine."""
    return STATUS_LINE.sub("", observation or "")


def parse_reply(text):
    """Return (kind, body, error). kind is None for a text-only reply. (harness/episode.py, parse_reply)"""
    blocks = BLOCK.findall(text)
    if not blocks:
        return None, None, None
    if len(blocks) > 1:
        return "invalid", None, "A reply may hold at most one action block; this one holds %d. Nothing was run." % len(blocks)
    return blocks[0][0], blocks[0][1], None


class ReplaySolver:
    """Sends the replies of a recorded session, in order (harness ScriptedSolver behaviour)."""

    def __init__(self, path):
        self.replies, self.observations = [], []
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            m = json.loads(line)
            if m.get("event") == "reply":                      # harness events.jsonl
                self.replies.append(m["reply"])
                self.observations.append(m.get("observation"))
            elif m.get("from") in ("astra", "model", "solver"):  # published messages.jsonl
                self.replies.append(m["text"])
            elif m.get("from") == "test harness":
                self.observations.append(m.get("text"))
        self.i = 0
        self.turns = []
        self.cli_version = "replay"
        self.context = {"replay_of": str(path)}

    def __call__(self, prompt, history):
        if self.i >= len(self.replies):
            return "I have nothing more to do."
        self.i += 1
        return self.replies[self.i - 1]

    def close(self):
        pass


class WebenchProtocolAgent(BaseAgent):
    def __init__(self, logs_dir, model_name=None, solver="codex", codex_home=None, auth=None, replay=None,
                 harness=None, **kwargs):
        super().__init__(logs_dir, model_name=model_name, **kwargs)
        self.solver_kind = solver
        self.codex_home, self.auth, self.replay = codex_home, auth, replay
        self.harness = Path(harness or os.environ.get("WEBENCH_HARNESS", DEFAULT_HARNESS)).resolve()
        self.model = (model_name or "gpt-6-astra").split("/")[-1]

    @staticmethod
    def name():
        return "webench-protocol"

    def version(self):
        return "1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        source = (self.harness / "harness" / "episode.py").read_text()
        if BLOCK_SOURCE not in source:
            raise RuntimeError("the reply grammar of %s differs from this agent's copy" % self.harness)

    # ----------------------------------------------------------------- helpers
    async def _sh(self, env, command, user=None, timeout=600):
        res = await env.exec(command, user=user, timeout_sec=int(timeout))
        if res.return_code != 0:
            raise RuntimeError("command failed in the container (%d): %s\n%s" % (res.return_code, command,
                                                                                 (res.stderr or res.stdout or "")[-1500:]))
        return res.stdout or ""

    async def _put(self, env, text, name):
        """Write text to /opt/webench/run/<name> in the container, readable by the solver user."""
        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".txt") as f:
            f.write(text)
            local = f.name
        try:
            target = "/opt/webench/run/" + name
            await env.upload_file(local, target)
            await self._sh(env, "chmod 644 %s" % target, user="root")
            return target
        finally:
            os.unlink(local)

    def _log(self, record):
        record["t"] = round(time.time(), 3)
        self.events.write(json.dumps(record, default=str) + "\n")
        self.events.flush()

    def _status(self):
        left = "passes left %d of %d; " % (self.passes_total - self.passes_used, self.passes_total) if self.condition == "MAIN" else ""
        return "[%sreplies left %d of %d; tool time used %.0f s of %.0f s]" % (
            left, self.replies_total - self.replies_used, self.replies_total, self.tool_seconds, self.tool_seconds_total)

    def _make_solver(self):
        if self.solver_kind == "replay":
            if not self.replay:
                raise ValueError("solver=replay needs --ak replay=<recorded messages.jsonl or events.jsonl>")
            return ReplaySolver(self.replay)
        sys.path.insert(0, str(self.harness))
        from harness.codex_solver import CodexSolver
        fixed = json.loads((self.harness / "model_settings.json").read_text()).get(self.model)
        if not fixed:
            raise ValueError("model_settings.json has no fixed settings for %s (rule C5)" % self.model)
        if not self.auth and not self.codex_home:
            raise ValueError("give --ak codex_home=<dir> (batches) or --ak auth=<auth.json> (one run)")
        self.model_settings = fixed
        return CodexSolver(self.auth, self.logs_dir / "model_turns", model=self.model, effort=fixed["reasoning_effort"],
                           turn_timeout=fixed["turn_timeout_seconds"], shared_home=self.codex_home)

    # ----------------------------------------------------------------- actions
    async def _python(self, env, code, record):
        import textwrap
        code = textwrap.dedent(code)  # the prompt shows blocks indented
        first = next((line for line in code.splitlines() if line.strip()), "")
        if not first.strip().startswith("# WHY:"):
            record["python_run"] = False
            return "Not run: a Python block must start with a line '# WHY: <what this computes and why>'."
        self.code_blocks.append({"reply": self.replies_used, "code": code, "flags": self.static_flags(code)})
        target = await self._put(env, code, "block_%d.py" % self.replies_used)
        left = self.tool_seconds_total - self.tool_seconds
        out = await self._sh(env, "python3 /opt/webench/bin/run_block.py %s %.3f %d" % (target, left, self.output_chars),
                             user="solver", timeout=max(5.0, left) + 300)
        res = json.loads(out.strip().splitlines()[-1])
        self.tool_seconds += res["seconds"]
        record.update(python_run=True, python_seconds=round(res["seconds"], 3), timed_out=res["timed_out"],
                      static_flags=self.code_blocks[-1]["flags"])
        return res["out"] if res["out"].strip() else "(no output)"

    async def _executor(self, env, kind, body, record):
        target = await self._put(env, body, "request_%d.json" % self.replies_used)
        out = await self._sh(env, "python3 /opt/webench/bin/webench_client.py %s --json --body-file %s" % (kind, target),
                             user="solver", timeout=7200)
        res = json.loads(out.strip().splitlines()[-1])
        if "executor_error" in res:
            raise RuntimeError("executor fault: %s" % res["executor_error"])
        self.passes_used, self.samples_used = res["passes_used"], res["samples_used"]
        self.tool_seconds += res["record"].pop("tool_seconds_added", 0.0)
        record.update(res["record"])
        return res["observation"]

    def _submit(self, body, record):
        try:
            req = json.loads(body)
            path = req["file"]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            return "SUBMIT refused: %s. Use {\"file\": \"%s\"}." % (exc, self.submit_path)
        if path != self.submit_path:
            return "SUBMIT refused: the artifact must be at %s." % self.submit_path
        return self._finish("submit")

    def _finish(self, reason):
        self.done = True
        self.ended_by = reason
        return "Episode ended (%s). The submission has been recorded." % reason

    async def step(self, env, reply):
        self.replies_used += 1
        kind, body, error = parse_reply(reply)
        record = {"event": "reply", "n": self.replies_used, "reply": reply, "action": kind}
        started = time.perf_counter()
        if error:
            obs = error
        elif kind is None:
            obs = "No action block found. Nothing was run."
        else:
            try:
                if kind == "python":
                    obs = await self._python(env, body, record)
                elif kind in ("execute", "check"):
                    obs = await self._executor(env, kind, body, record)
                else:
                    obs = self._submit(body, record)
            except RuntimeError as exc:
                if "executor fault" in str(exc) or "command failed" in str(exc):
                    raise  # infrastructure, not the solver: the session is void
                record["harness_exception"] = "%s: %s" % (type(exc).__name__, exc)
                obs = "The request could not be processed (%s). Nothing was run." % type(exc).__name__
            except Exception as exc:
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
        return obs

    # ----------------------------------------------------------------- the session
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        env = environment
        sys.path.insert(0, str(self.harness))
        from harness.audit import static_flags
        self.static_flags = static_flags
        session = json.loads(await self._sh(env, "cat /opt/webench/session.json"))
        prompt = await self._sh(env, "cat /opt/webench/prompt.txt")
        if hashlib.sha256(prompt.encode()).hexdigest() != session["prompt_sha256"]:
            raise RuntimeError("the task statement in the container differs from the converted one")
        if not instruction.startswith(prompt.rstrip("\n")):
            self.logger.warning("the instruction passed by Harbor differs from the task statement; the agent uses the task statement")
        limits = session["limits"]
        self.condition = session["condition"]
        self.passes_total = limits["main_passes"] if self.condition == "MAIN" else 0
        self.replies_total = limits["total_replies"]
        self.tool_seconds_total = 60.0 * limits["tool_minutes"]
        self.output_chars = limits["python_output_characters"]
        self.submit_path = session["submit_path"]
        self.replies_used = self.passes_used = self.samples_used = 0
        self.tool_seconds = 0.0
        self.done, self.ended_by, self.code_blocks = False, None, []
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (self.logs_dir / "prompt.txt").write_text(prompt)
        self.events = (self.logs_dir / "events.jsonl").open("w")
        self._log({"event": "start", "task": session["task"], "instance": session["instance_id"],
                   "condition": self.condition, "rules_version": session["rules_version"],
                   "prompt_sha256": session["prompt_sha256"], "contract_sha256": session["contract_sha256"],
                   "sample_cap": session["samples_per_pass"], "passes": self.passes_total, "replies": self.replies_total,
                   "tool_seconds": self.tool_seconds_total, "runner": "terminal-bench (harbor) container",
                   "adapter": session["adapter"], "public_arrays_sha256": session["public_arrays_sha256"],
                   "parameter_count": session["parameter_count"], "task_package_sha256": session["task_package_sha256"],
                   "agent": "webench-protocol 1.0", "solver": self.solver_kind})
        solver = self._make_solver()
        history, status = [], "completed"
        try:
            while not self.done:
                reply = await asyncio.to_thread(solver, prompt, history)
                obs = await self.step(env, reply)
                history.append((reply, obs))
        except Exception as exc:
            status = "infrastructure fault: %s: %s" % (type(exc).__name__, exc)
            text = str(exc)
            if "tool" in text and "offered" in text:
                status = "void: " + text
            raise
        finally:
            solver.close()
            flagged = [b for b in self.code_blocks if b["flags"]]
            result = {"task": session["task"], "instance": session["instance_id"], "condition": self.condition,
                      "rules_version": session["rules_version"], "status": status, "ended_by": self.ended_by,
                      "replies_used": self.replies_used, "passes_used": self.passes_used,
                      "samples_used": self.samples_used, "tool_seconds": round(self.tool_seconds, 3),
                      "python_blocks": len(self.code_blocks), "python_blocks_flagged": len(flagged),
                      "parameter_count": session["parameter_count"], "grade": "see the verifier's grading.json",
                      "compliant": "pending audit (H2)", "solver": self.solver_kind,
                      "model_turns": len(getattr(solver, "turns", [])),
                      "cli_version": getattr(solver, "cli_version", None), "context_check": getattr(solver, "context", None)}
            if isinstance(solver, ReplaySolver):
                pairs = [(o, r) for (_, o), r in zip(history, solver.observations) if r is not None]
                differ = [i + 1 for i, (o, r) in enumerate(pairs) if comparable(o) != comparable(r)]
                result["replay"] = {"replies_recorded": len(solver.replies), "replies_sent": solver.i,
                                    "observations_compared": len(pairs),
                                    "observations_identical_apart_from_tool_time": len(pairs) - len(differ),
                                    "replies_with_different_observations": differ}
            self._log({"event": "end", **result})
            self.events.close()
            (self.logs_dir / "result.json").write_text(json.dumps(result, indent=1, default=str) + "\n")
            (self.logs_dir / "audit_input.json").write_text(json.dumps(self.code_blocks, indent=1) + "\n")
