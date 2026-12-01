"""Limit tests for the harness, on one cheap task (edit-l1).

Usage: python3 test_limits.py <fields.json> <reference.npz> <out_dir>
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness.episode import Episode  # noqa: E402
from harness.solvers import ScriptedSolver, run_episode  # noqa: E402

fields, reference, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
block = lambda kind, body: "```%s\n%s\n```" % (kind, body)
results = {}

# 1. reply limit: only text replies; the episode must end by itself and grade nothing
ep = Episode(fields, out / "reply_limit")
run_episode(ep, ScriptedSolver(["thinking"] * 200))
results["reply limit ends the episode"] = ep.result["ended_by"] == "reply limit" and ep.result["replies_used"] == ep.replies_total
results["no submission means the gates are not met"] = ep.result["gates_met"] is False and "no gradable submission" in ep.result["grader_error"]

# 2. pass limit: 50 valid passes are counted, the 51st is refused
ep = Episode(fields, out / "pass_limit", preload={"answer.npz": reference})
one = block("execute", json.dumps({"networks": ["source"], "inputs": ep.adapter.example_inputs(1)}))
hist = run_episode(ep, ScriptedSolver([one] * 51 + [block("submit", json.dumps({"file": ep.submit_path}))]))
results["50 passes counted"] = ep.result["passes_used"] == 50 and ep.result["samples_used"] == 50
results["51st pass refused"] = hist[50][1].startswith("Request refused") and "no passes left" in hist[50][1]
results["submission still graded after the passes run out"] = ep.result["gates_met"] is True

# 3. tool-time limit: a long Python block is stopped and the episode ends
ep = Episode(fields, out / "time_limit", preload={"answer.npz": reference})
ep.tool_seconds_total = 2.0
hist = run_episode(ep, ScriptedSolver([block("python", "# WHY: test the time limit\nimport time\ntime.sleep(30)")] * 3))
results["tool-time limit ends the episode"] = ep.result["ended_by"] == "tool-time limit" and ep.result["replies_used"] == 1
results["artifact at the path is graded when a limit ends the episode"] = ep.result["gates_met"] is True

# 4. malformed requests
ep = Episode(fields, out / "malformed", preload={"answer.npz": reference})
two = block("check", json.dumps({"file": ep.submit_path})) + "\n" + block("submit", json.dumps({"file": ep.submit_path}))
hist = run_episode(ep, ScriptedSolver([
    two,
    block("execute", "{not json"),
    block("execute", json.dumps({"networks": ["nonexistent"], "inputs": ep.adapter.example_inputs(1)})),
    block("execute", json.dumps({"networks": ["/work/../etc/passwd.npz"], "inputs": ep.adapter.example_inputs(1)})),
    block("execute", json.dumps({"networks": ["source"], "inputs": [[0.5] * 99]})),
    block("submit", json.dumps({"file": "/work/other.npz"})),
    block("submit", json.dumps({"file": ep.submit_path}))]))
o = [x for _, x in hist]
results["two action blocks in one reply: nothing runs"] = "at most one action block" in o[0]
results["invalid JSON refused, no pass"] = o[1].startswith("Request refused")
results["unknown network refused, no pass"] = o[2].startswith("Request refused")
results["path outside /work refused"] = o[3].startswith("Request refused")
results["wrong input shape refused, no pass"] = o[4].startswith("Request refused")
results["submit at another path refused"] = o[5].startswith("SUBMIT refused")
results["no pass was charged for any refused request"] = ep.result["passes_used"] == 0
results["the solver never sees the grade"] = all("gates" not in x and "success" not in x for x in o)
print(json.dumps({"all_ok": all(results.values()), "checks": results}, indent=1))
