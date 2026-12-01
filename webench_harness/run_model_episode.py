"""Run one episode with a model through the Codex CLI.

Usage: python3 run_model_episode.py <fields.json> <out_dir> --codex-home <dir> [--model gpt-6-astra]
       (or --auth <auth.json> for a single run with a private copy of the account file)

The reasoning effort and the turn timeout come from model_settings.json and
cannot be changed on the command line (C5).

Status written to model_run.json:
  completed             the episode ran to its end; result.json holds the grade
  void: <reason>        the model used a tool or its context was not clean (H1); not a model result
  infrastructure fault  the model connection failed (C5); not a model result
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness.codex_solver import CodexSolver, ModelFault  # noqa: E402
from harness.episode import Episode  # noqa: E402
from harness.solvers import run_episode  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("fields")
ap.add_argument("out")
ap.add_argument("--model", default="gpt-6-astra")
ap.add_argument("--auth", default=None)
ap.add_argument("--codex-home", default=None, help="shared Codex home; use it for parallel batches")
ap.add_argument("--attempt", type=int, default=None, help="label of a fresh replacement (attempt 2); default: not written")
ap.add_argument("--replaces", default=None, help="episode folder that this fresh attempt replaces")
a = ap.parse_args()
if not a.auth and not a.codex_home:
    sys.exit("give --codex-home <dir> (batches) or --auth <auth.json> (one run)")
fixed = json.loads((Path(__file__).resolve().parent / "model_settings.json").read_text()).get(a.model)
if not fixed:
    sys.exit("model_settings.json has no fixed settings for %s (C5)" % a.model)

out = Path(a.out)
ep = Episode(a.fields, out)
solver = CodexSolver(a.auth, out / "model_turns", model=a.model, effort=fixed["reasoning_effort"],
                     turn_timeout=fixed["turn_timeout_seconds"], shared_home=a.codex_home)
status = "completed"
try:
    run_episode(ep, solver)
except ModelFault as exc:
    text = str(exc)
    status = ("void: %s" if ("tool" in text or "context" in text) else "infrastructure fault: %s") % text
except Exception as exc:
    status = "infrastructure fault: %s: %s" % (type(exc).__name__, exc)
finally:
    solver.close()
summary = {"status": status, "model": a.model, "model_settings": fixed, "cli_version": solver.cli_version,
           "model_turns": len(solver.turns), "all_turns_tool_free": all(t["tool_free"] for t in solver.turns),
           "context_check": solver.context, "replies_recorded": ep.replies_used,
           "model_seconds": round(sum(t["seconds"] for t in solver.turns), 1), "result": ep.result}
if a.attempt is not None:  # fresh replacement (plan/FIX_PLAN_20261118.md section 5.10); absent for first attempts
    summary.update(attempt=a.attempt, replaces=a.replaces, recovery="attempt %d (fresh context)" % a.attempt)
(out / "model_run.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
print(json.dumps(summary, indent=1, default=str))
