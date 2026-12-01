"""Rebuilds the result tables of WEBench from results.csv (standard library only).

Usage: python3 reproduce_results.py [results.csv]
Counted instances are the rows with counted_as equal to "pass" or "failure".
"""
import collections
import csv
import sys

rows = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "results.csv")))
counted = [r for r in rows if r["counted_as"] in ("pass", "failure")]
ORDER = ["Construct", "Repair", "Edit", "Compress", "Convert", "Merge", "Adapt", "Read", "Diagnose", "Verify"]
CLASSES = ["the weights alone", "the weights and a stated model", "data the solver cannot see"]


def frac(rs):
    return "%d/%d" % (sum(r["counted_as"] == "pass" for r in rs), len(rs)) if rs else "--"


print("All instances: %d | on benchmark tasks: %d | counted: %d" % (len(rows), sum(r["in_benchmark"] == "yes" for r in rows), len(counted)))
print("%-9s %7s %6s %9s %7s  %-17s %-17s %-17s %6s" % ("Category", "Groups", "Tasks", "Instances", "Passed", CLASSES[0], "weights + model", "unseen data", "Failed"))
for cat in ORDER + ["All"]:
    rs = [r for r in counted if cat == "All" or r["category"] == cat]
    groups = {(r["category"], r["task_group_folder"]) for r in rs}
    tasks = {(r["category"], r["task_group_folder"], r["version"]) for r in rs}
    passed = sum(r["counted_as"] == "pass" for r in rs)
    print("%-9s %7d %6d %9d %4d (%2.0f%%)  %-17s %-17s %-17s %6d" % (
        cat, len(groups), len(tasks), len(rs), passed, 100 * passed / len(rs),
        *[frac([r for r in rs if r["answer_depends_on"] == c]) for c in CLASSES], len(rs) - passed))

per_task = collections.defaultdict(lambda: [0, 0])
for r in counted:
    per_task[(r["category"], r["task_group_folder"], r["version"])][r["counted_as"] == "failure"] += 1
print("Fewest counted instances in a task:", min(sum(v) for v in per_task.values()))
print("Tasks where most counted instances failed:", sum(f > p for p, f in per_task.values()),
      "in", len({k[0] for k, (p, f) in per_task.items() if f > p}), "categories")
print("Failures without any test run: %d of %d" % (sum(r["counted_as"] == "failure" and r["test_runs_used"] == "0" for r in counted),
                                                 sum(r["counted_as"] == "failure" for r in counted)))
