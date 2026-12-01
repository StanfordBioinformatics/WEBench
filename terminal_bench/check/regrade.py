#!/usr/bin/env python3
"""Grade every recorded answer again with the converted verifier, and compare with the recorded grade.

For each converted task, the answer that the session handed in is graded by the task's own
tests/grade.py (the program that the Terminal-Bench verifier runs), in a fresh process. The result is
compared with the grade that the WEBench harness recorded for that session (the ledger's gates_met).

Usage: regrade.py --tasks <converted tasks folder> --ledger <eligibility_ledger.csv>
                  --answers <dir> [--answers <dir> ...] [--only <glob>] [--jobs 8] --out <report.jsonl>
An answer is looked up as <dir>/<episode>/work/answer.npz in each --answers folder in turn.
"""
import argparse
import concurrent.futures as cf
import csv
import fnmatch
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def find_answer(dirs, episode):
    """The recorded answer; for a session whose record shows that it handed in no file, a path that does
    not exist (the verifier then finds no answer, as the harness did)."""
    for d in dirs:
        p = Path(d) / episode / "work" / "answer.npz"
        if p.exists():
            return p.resolve()
    for d in dirs:
        w = Path(d) / episode / "work"
        if w.is_dir() and (Path(d) / episode / "NO_ANSWER").exists():
            return (w / "answer.npz").resolve()
    return None


def regrade(task_dir, answer):
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
        p = subprocess.run([sys.executable, str(task_dir / "tests" / "grade.py"), str(answer), tmp],
                           cwd=str(task_dir / "tests"), capture_output=True, text=True, env=env, timeout=7200)
        g = Path(tmp) / "grading.json"
        if not g.exists():
            return {"error": "grade.py failed: " + (p.stderr or p.stdout)[-1500:]}
        return json.loads(g.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--answers", action="append", default=[])
    ap.add_argument("--only")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.ledger)))
    jobs = []
    for x in rows:
        name = "%s__%s" % (x["task"], x["instance"])
        if a.only and not fnmatch.fnmatch(name, a.only):
            continue
        task_dir = (Path(a.tasks) / name).resolve()
        if not (task_dir / "task.toml").exists():
            continue
        jobs.append((x, task_dir))

    def one(job):
        x, task_dir = job
        r = {"task": x["task"], "instance": x["instance"], "episode": x["episode"], "attempt": x["attempt"],
             "recorded_gates_met": x["gates_met"]}
        ans = find_answer(a.answers, x["episode"])
        if ans is None:
            r["status"] = "no recorded answer on this machine"
            return r
        g = regrade(task_dir, ans)
        if "error" in g:
            r.update(status="grader failed", error=g["error"])
            return r
        r.update(converted_gates_met=g["gates_met"], converted_error=g["grader_error"])
        if x["gates_met"] in ("True", "False"):
            r["status"] = "same" if str(bool(g["gates_met"])) == x["gates_met"] else "DIFFERENT"
        else:
            r["status"] = "no recorded grade"
        return r

    out = []
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        for r in pool.map(one, jobs):
            out.append(r)
            print("%-55s %-10s %s" % (r["task"] + "__" + r["instance"], r["status"], r.get("converted_error") or ""), flush=True)
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    counts = {}
    for r in out:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
