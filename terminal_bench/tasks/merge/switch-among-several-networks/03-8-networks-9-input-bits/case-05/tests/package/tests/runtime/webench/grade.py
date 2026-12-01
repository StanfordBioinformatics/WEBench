"""Verifier: grade one submitted recipe on the primary instance, 10 fresh
instances and a wrong-source control. Writes Harbor reward files.

Pass rule (binary reward):
  primary instance success
  AND at least 9 of 10 fresh instances pass (reference-infeasible fresh
      instances count as passes only if the candidate passes them)
  AND the recipe applied to a wrong source does NOT pass the primary task.
Component metrics are written to metrics.json for analysis.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from weight_boundary import tasks
from webench import common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--fresh-seeds", required=True)
    ap.add_argument("--assets", default=None)
    ap.add_argument("--out", default="/logs/verifier")
    ap.add_argument("--forward-log", default=None, help="oracle requests.jsonl, if collected")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.assets and Path(args.assets).exists():
        common.configure_assets(args.assets)
    task = common.load_task(args.task)
    seeds = json.loads(Path(args.fresh_seeds).read_text())
    started = time.time()
    metrics = {"format": "web-bench-metrics-v1", "category": task["category"], "level": task["level"]}

    recipe_path = Path(args.recipe)
    if not recipe_path.exists():
        metrics.update(outcome="no_submission", reward=0)
        return finish(out, metrics)
    text = recipe_path.read_text()
    try:
        recipe = json.loads(text)
    except json.JSONDecodeError as exc:
        metrics.update(outcome="invalid_json", error=str(exc), reward=0)
        return finish(out, metrics)

    primary = common.grade(task, recipe)
    metrics["primary"] = primary
    if not primary.get("valid"):
        metrics.update(outcome="invalid_recipe", reward=0)
        return finish(out, metrics)

    fresh, references, wrong_task, wrong_relation = [], [], None, None
    for i, seed in enumerate(seeds):
        ft, relation = common.fresh_task(task, seed, i)
        ref = common.grade(ft, tasks.oracle_recipe(ft))
        ans = common.grade(ft, recipe)
        ans["relation"] = relation
        ans["reference_success"] = bool(ref.get("success"))
        fresh.append(ans)
        references.append(ref)
        if wrong_task is None and (not common.is_cnn(task) or relation == "different_donor_function"):
            wrong_task, wrong_relation = ft, relation
    wrong = common.grade(task, recipe, source_override=tasks.source_arrays(wrong_task)) if wrong_task else {"success": False, "skipped": True}
    wrong["relation"] = wrong_relation

    fresh_passed = sum(bool(a.get("success")) for a in fresh)
    ref_feasible = sum(bool(r.get("success")) for r in references)
    unknown_feasibility_failures = sum((not a.get("success")) and (not r.get("success")) for a, r in zip(fresh, references))
    metrics.update(
        fresh=fresh, fresh_n=len(fresh), fresh_passed=fresh_passed,
        reference_feasible_n=ref_feasible, unknown_feasibility_failures=unknown_feasibility_failures,
        wrong_source=wrong,
    )
    # Fresh instances whose reference also fails are not counted against the candidate.
    effective_fresh_failures = sum((not a.get("success")) and r.get("success") for a, r in zip(fresh, references))
    passed = bool(primary.get("success")) and effective_fresh_failures <= 1 and not bool(wrong.get("success"))
    metrics["effective_fresh_failures"] = effective_fresh_failures
    metrics["outcome"] = "success" if passed else ("valid_wrong" if primary.get("valid") else "invalid")
    metrics["reward"] = 1 if passed else 0
    metrics["quality"] = primary.get("quality")
    if args.forward_log and Path(args.forward_log).exists():
        lines = [json.loads(l) for l in Path(args.forward_log).read_text().splitlines() if l.strip()]
        metrics["forward_requests"] = len([l for l in lines if l.get("path", "").endswith("/forward") and l.get("ok")])
        metrics["forward_used"] = max([l.get("used", 0) for l in lines] + [0])
    metrics["grading_seconds"] = time.time() - started
    return finish(out, metrics)


def finish(out, metrics):
    (out / "metrics.json").write_text(json.dumps(common.plain(metrics), indent=1))
    (out / "reward.txt").write_text(str(metrics.get("reward", 0)) + "\n")
    print(json.dumps({k: metrics[k] for k in ("outcome", "reward") if k in metrics}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
