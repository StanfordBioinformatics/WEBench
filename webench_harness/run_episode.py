"""Run one episode with scripted replies.

Usage: python3 run_episode.py <fields.json> <out_dir> <replies.json>
<replies.json> is a JSON list of reply strings. Prints the result.

To connect a model, write a callable(prompt, history) -> reply and pass it to
harness.solvers.run_episode; history is the list of (reply, observation) pairs.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness.episode import Episode  # noqa: E402
from harness.solvers import ScriptedSolver, run_episode  # noqa: E402

if __name__ == "__main__":
    fields, out, replies = sys.argv[1], sys.argv[2], json.loads(Path(sys.argv[3]).read_text())
    ep = Episode(fields, out)
    for reply, obs in run_episode(ep, ScriptedSolver(replies)):
        print("--- observation ---\n" + obs)
    if ep.result is None:
        print("The replies ran out before the episode ended; nothing was graded.")
    else:
        print(json.dumps(ep.result, indent=1, default=str))
