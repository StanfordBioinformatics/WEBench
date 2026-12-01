"""Model connection through the Codex CLI (used for gpt-6-astra).

Each harness turn is one `codex exec` call; later turns resume the same
conversation. The model must act only through the reply blocks the harness
runs (rule H1), so the CLI is configured to give the model:
  - no tool at all, and
  - no context besides one neutral instruction line and the harness's messages.

The stock "tools off" switches are not enough for current models. Their
catalogue entry says tool_mode = "code_mode_only", which makes the CLI offer a
JavaScript `exec` tool whatever the feature flags say; the CLI also adds a
skills list and an environment message. So this module
  - points the CLI at a copy of the model's catalogue entry without tool mode,
    patch tool, shell and web search (model_catalog_json);
  - switches off the ask-the-user tool, the bundled skills and the
    environment / permissions / apps / collaboration messages;
  - VERIFIES the result on every episode: after the first turn it reads the
    CLI's own record of the conversation (the rollout file) and stops the
    episode if any tool was offered or any unexpected message was added.
The rollout is copied into the episode's log.

Two ways to hold the account file:
  - private copy (default): a temporary Codex home with its own copy of the
    account file. Safe for one short run. With several runs in parallel it is
    NOT safe: if one copy refreshes the sign-in, the other copies and the
    original go stale and the account is signed out.
  - shared home (shared_home=<dir>): every episode uses the same Codex home,
    so the CLI's own lock coordinates refreshes. Use this for batches. The
    home must be used by this harness only: the harness writes its
    config.toml there.
"""
import glob
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

MARK = "# written by webench_harness/harness/codex_solver.py; do not edit\n"
CONFIG = MARK + '''model = "%(model)s"
model_reasoning_effort = "%(effort)s"
approval_policy = "never"
sandbox_mode = "read-only"
web_search = "disabled"
model_instructions_file = "%(home)s/instructions_neutral.md"
model_catalog_json = "%(home)s/webench_model_catalog.json"
include_environment_context = false
include_permissions_instructions = false
include_apps_instructions = false
include_collaboration_mode_instructions = false

[agents]
enabled = false

[tools.experimental_request_user_input]
enabled = false

%(skills)s
[features]
skip_host_skill_discovery = true
omit_skill_descriptions = true
memories = false
code_mode = false
collaboration_modes = false
shell_tool = false
unified_exec = false
unified_exec_tty = false
shell_snapshot = false
view_image = false
image_generation = false
apps = false
plugins = false
remote_plugin = false
browser_use = false
browser_use_external = false
browser_use_full_cdp_access = false
in_app_browser = false
computer_use = false
code_mode_host = false
skill_search = false
skill_mcp_dependency_install = false
sleep_tool = false
tool_suggest = false
goals = false
hooks = false
worktrees = false
workspace_dependencies = false
'''
SYSTEM_SKILLS = ("imagegen", "openai-docs", "review-agent", "skill-creator", "skill-installer")
INSTRUCTIONS = "You are a careful assistant. Follow the instructions in the user's message.\n"
# "error" items in the stream are Codex configuration notices (for example that code mode is
# disabled); they are recorded, and they are not tool calls.
TEXT_ITEMS = {"agent_message", "reasoning", "error"}


class ModelFault(RuntimeError):
    """The model connection failed or was not clean. Not a model result (C5)."""


def _catalog(home, model):
    """The model's catalogue entry with every tool-granting field removed."""
    cache = home / "models_cache.json"
    if not cache.exists():
        raise ModelFault("no models_cache.json in %s; run one Codex call with this home first" % home)
    entries = [m for m in json.loads(cache.read_text())["models"] if m.get("slug") == model]
    if not entries:
        raise ModelFault("model %s is not in the Codex catalogue" % model)
    m = dict(entries[0])
    for key in ("tool_mode", "apply_patch_tool_type", "web_search_tool_type", "web_search_provider"):
        m.pop(key, None)
    m["experimental_supported_tools"] = []
    m["supports_search_tool"] = False
    m["shell_type"] = "disabled"
    return json.dumps({"models": [m]}, sort_keys=True)


def _write_if_changed(target, text):
    if not target.exists() or target.read_text() != text:
        tmp = target.with_name(target.name + ".tmp%d" % os.getpid())
        tmp.write_text(text)
        os.replace(tmp, target)


class CodexSolver:
    def __init__(self, auth_json, log_dir, model="gpt-6-astra", effort="high", turn_timeout=3600, codex="codex",
                 shared_home=None, retries=4):
        self.model, self.effort, self.turn_timeout, self.codex = model, effort, turn_timeout, codex
        self.retries = retries
        self.log = Path(log_dir)
        self.log.mkdir(parents=True, exist_ok=True)
        self.shared = shared_home is not None
        if self.shared:
            self.home = Path(shared_home).expanduser().resolve()
            if not (self.home / "auth.json").exists():
                raise ModelFault("no account file in the shared Codex home %s" % self.home)
            existing = self.home / "config.toml"
            if existing.exists() and not existing.read_text().startswith(MARK):
                raise ModelFault("%s holds a config.toml this harness did not write; use a home of its own" % self.home)
        else:
            self.home = Path(tempfile.mkdtemp(prefix="codex_home_"))
            os.chmod(self.home, 0o700)
            shutil.copyfile(auth_json, self.home / "auth.json")
            os.chmod(self.home / "auth.json", 0o600)
            src_cache = Path(auth_json).parent / "models_cache.json"
            if src_cache.exists():
                shutil.copyfile(src_cache, self.home / "models_cache.json")
        skills = "".join('[[skills.config]]\npath = "%s/skills/.system/%s/SKILL.md"\nenabled = false\n\n' % (self.home, s)
                         for s in SYSTEM_SKILLS)
        # model and effort are also passed on the command line, so a shared config file
        # written by an episode with other settings cannot change this episode's settings
        self.config_text = CONFIG % {"model": model, "effort": effort, "home": str(self.home), "skills": skills}
        _write_if_changed(self.home / "instructions_neutral.md", INSTRUCTIONS)
        _write_if_changed(self.home / "webench_model_catalog.json", _catalog(self.home, model))
        _write_if_changed(self.home / "config.toml", self.config_text)
        (self.log / "codex_config.toml").write_text(self.config_text)
        try:
            self.cli_version = subprocess.run([self.codex, "--version"], capture_output=True, text=True,
                                              timeout=60).stdout.strip()
        except Exception as exc:
            self.cli_version = "unknown (%s)" % exc
        self.cwd = Path(tempfile.mkdtemp(prefix="codex_cwd_"))
        self.thread = None
        self.turns = []
        self.context = None
        self.sent = []

    # ------------------------------------------------------------ one call
    def _call(self, message):
        base = [self.codex, "exec"]
        if self.thread:
            base += ["resume", self.thread]
        cmd = base + ["--json", "--skip-git-repo-check", "-m", self.model,
                      "-c", 'model_reasoning_effort="%s"' % self.effort, "-"]
        env = dict(os.environ, CODEX_HOME=str(self.home))
        started = time.time()
        try:
            p = subprocess.run(cmd, input=message, capture_output=True, text=True, errors="replace", cwd=str(self.cwd),
                               env=env, timeout=self.turn_timeout)
            stdout, stderr, code = p.stdout, p.stderr, p.returncode
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout or b""
            stdout = out.decode("utf-8", "replace") if isinstance(out, bytes) else out
            stderr, code = "turn timed out after %d s" % self.turn_timeout, -1
        return stdout, stderr, code, time.time() - started

    def __call__(self, prompt, history):
        message = prompt if not history else history[-1][1]
        n = len(self.turns) + 1
        attempt, messages = 0, []
        while True:
            attempt += 1
            stdout, stderr, code, seconds = self._call(message)
            (self.log / ("turn_%03d%s.jsonl" % (n, "" if attempt == 1 else "_try%d" % attempt))).write_text(stdout)
            messages, item_types, usage, errors, notices = [], [], None, [], []
            for line in stdout.splitlines():
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                t = ev.get("type")
                if t == "thread.started":
                    self.thread = ev.get("thread_id") or self.thread
                elif t == "item.completed":
                    item = ev.get("item", {})
                    item_types.append(item.get("type"))
                    if item.get("type") == "agent_message":
                        messages.append(item.get("text", ""))
                    elif item.get("type") == "error":
                        notices.append(str(item.get("message"))[:200])
                elif t == "turn.completed":
                    usage = ev.get("usage")
                elif t in ("error", "turn.failed"):
                    errors.append(json.dumps(ev)[:400])
            tool_free = all(x in TEXT_ITEMS for x in item_types)
            turn = {"turn": n, "attempt": attempt, "seconds": round(seconds, 1), "exit_code": code,
                    "tool_free": tool_free, "item_types": item_types, "agent_messages": len(messages), "usage": usage,
                    "errors": errors, "notices": sorted(set(notices)), "stderr_tail": stderr[-300:] if code != 0 else ""}
            if messages or attempt > self.retries or not tool_free:
                break
            # the call failed before the model answered (outage, usage limit): wait and ask again in
            # the same conversation. Nothing the model said is lost, so the episode stays one context.
            self.turns.append(dict(turn, turn="%d (failed call, retried)" % n))
            self._save()
            time.sleep(min(1800, 120 * 2 ** (attempt - 1)))
        self.turns.append(turn)
        self.sent.append(message)
        if n == 1 or self.context is None:
            self.context = self._check_context()
        self._save()
        if not tool_free:
            raise ModelFault("the model used a Codex tool in turn %d (%s); the episode is void (H1)" % (n, item_types))
        if not self.context["clean"]:
            raise ModelFault("the model's context was not clean: %s" % self.context["problems"])
        if not messages:
            raise ModelFault("the model returned no message in turn %d: %s" % (n, errors or stderr[-300:]))
        # everything the model said in the turn is its reply
        return "\n\n".join(m for m in messages if m.strip())

    # ----------------------------------------------------------- checks
    def _rollout(self):
        if not self.thread:
            return None
        found = glob.glob(str(self.home / "sessions" / "*" / "*" / "*" / ("*%s*.jsonl" % self.thread)))
        return Path(found[0]) if found else None

    def _check_context(self):
        """Read the CLI's record of the conversation: which tools were offered, which messages were added."""
        rollout = self._rollout()
        if rollout is None:
            return {"clean": False, "problems": ["no rollout file found for the conversation"]}
        tools, extra, base = [], [], None
        expected = {INSTRUCTIONS.strip()} | {m.strip() for m in self.sent}
        for line in rollout.read_text().splitlines():
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            p = ev.get("payload")
            if not isinstance(p, dict):
                continue
            if "base_instructions" in p:
                b = p["base_instructions"]
                base = b.get("text") if isinstance(b, dict) else str(b)
            if "tools" in p:
                stack = list(p["tools"])
                while stack:
                    t = stack.pop()
                    if t.get("type") != "namespace":
                        tools.append(str(t.get("name")))
                    stack += t.get("tools", [])
            if p.get("role") in ("developer", "user", "system"):
                text = "".join(c.get("text", "") for c in p.get("content", []) if isinstance(c, dict)).strip()
                if text and text not in expected:
                    extra.append(text[:120])
        problems = []
        if tools:
            problems.append("tools offered: %s" % sorted(set(tools)))
        if extra:
            problems.append("%d unexpected message(s), first: %r" % (len(extra), extra[0]))
        if (base or "").strip() != INSTRUCTIONS.strip():
            problems.append("base instructions differ: %r" % (base or "")[:120])
        return {"clean": not problems, "problems": problems, "tools_offered": sorted(set(tools)),
                "unexpected_messages": len(extra), "base_instructions": (base or "").strip()}

    def _save(self):
        (self.log / "turns.json").write_text(json.dumps(
            {"model": self.model, "reasoning_effort": self.effort, "cli_version": self.cli_version,
             "thread": self.thread, "account_file": "shared home" if self.shared else "private copy",
             "context_check": self.context, "turns": self.turns}, indent=1))

    def close(self):
        """Keep the CLI's record of the conversation; remove a private Codex home (it holds a copy of the
        account file). A shared home is kept."""
        try:
            rollout = self._rollout()
            if rollout is not None:
                shutil.copyfile(rollout, self.log / "codex_rollout.jsonl")
                if self.context is not None:
                    self.context = self._check_context()  # final check over the whole conversation
                    self._save()
        except Exception:
            pass
        if not self.shared:
            shutil.rmtree(self.home, ignore_errors=True)
        shutil.rmtree(self.cwd, ignore_errors=True)
