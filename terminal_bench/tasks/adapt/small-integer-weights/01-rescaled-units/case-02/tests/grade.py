"""Grade the answer of one WEBench session inside the Terminal-Bench verifier container.

The steps and messages are those of webench_harness/harness/episode.py (Episode._finish): read the file
at the submission path, check its format with the task's own adapter, then call the task's own grader.
The answer passes when every gate is met (for tasks with a 95% margin, a borderline result fails).

Writes /logs/verifier/reward.txt (1 or 0) and /logs/verifier/grading.json.
"""
import hashlib
import io
import json
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from adapters import AdapterError, make_adapter  # noqa: E402  (verbatim copy of the harness module)

OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/logs/verifier")
ANSWER = sys.argv[1] if len(sys.argv) > 1 else None   # checks outside the container: grade this file instead


def main():
    session = json.loads((HERE / "session.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    path = session["submit_path"]
    grade = {"solved": False, "metrics": None, "submission_sha256": None, "error": None}
    try:
        adapter = make_adapter(HERE / "package", session["instance"])
    except Exception as exc:
        adapter = None
        grade["error"] = "grader error: the task could not be loaded: %s: %s" % (type(exc).__name__, exc)
    if adapter is not None:
        try:
            real = Path(ANSWER or path)
            if not path.startswith("/work/"):
                raise AdapterError("paths must start with /work/")
            if not real.exists():
                raise AdapterError("%s does not exist" % path)
            if real.suffix != ".npz":
                raise AdapterError("%s is not an .npz file" % path)
            data = real.read_bytes()
            with np.load(io.BytesIO(data), allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
            grade["submission_sha256"] = hashlib.sha256(data).hexdigest()
            errors = adapter.check(arrays)
            if errors:
                grade["error"] = "malformed submission: " + "; ".join(errors)
            else:
                solved, metrics = adapter.grade(arrays)
                grade.update(solved=bool(solved), metrics=metrics)
        except AdapterError as exc:
            grade["error"] = "no gradable submission: %s" % exc
        except (OSError, ValueError, TypeError, EOFError) as exc:  # a file that is not a readable npz
            grade["error"] = "no gradable submission: %s: %s" % (type(exc).__name__, exc)
        except Exception as exc:  # grader fault: recorded, never hidden
            grade["error"] = "grader error: %s: %s" % (type(exc).__name__, exc)
            grade["trace"] = traceback.format_exc()[-3000:]
    counters = Path("/state/counters.json")
    result = {"task": session["task"], "instance": session["instance"], "rules_version": session["rules_version"],
              "gates_met": grade["solved"], "grader_metrics": grade["metrics"], "grader_error": grade["error"],
              "submission_sha256": grade["submission_sha256"],
              "executor_counters": json.loads(counters.read_text()) if counters.exists() else None,
              "compliant": "pending audit of the session record (rule H2)"}
    if "trace" in grade:
        result["grader_trace"] = grade["trace"]
    (OUT / "grading.json").write_text(json.dumps(result, indent=1, default=str) + "\n")
    (OUT / "reward.txt").write_text("1\n" if grade["solved"] else "0\n")
    print(json.dumps({k: result[k] for k in ("task", "instance", "gates_met", "grader_error")}))


if __name__ == "__main__":
    main()
