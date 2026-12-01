"""Verifier for one hunt cell: grades /app/submission/recipe.json on the primary instance, the ten fresh
instances and the wrong-source control, with the same pass rule as the restricted campaign. Writes
Harbor reward files (reward.txt, metrics.json)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from weight_hunt.harbor import common


def finish(out, metrics):
    (out / "metrics.json").write_text(json.dumps(common.plain(metrics), indent=1))
    (out / "reward.txt").write_text(str(metrics.get("reward", 0)) + "\n")
    print(json.dumps({k: metrics[k] for k in ("outcome", "reward") if k in metrics}))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--private", required=True)
    ap.add_argument("--recipe", default="/app/submission/recipe.json")
    ap.add_argument("--out", default="/logs/verifier")
    ap.add_argument("--forward-log", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mod, bank, d = common.load_private(args.private)
    started = time.time()
    metrics = {"format": "weight-hunt-metrics-v1", "cell": mod.CELL, "operation": mod.OPERATION,
               "domain": mod.DOMAIN, "variant": mod.VARIANT}
    path = Path(args.recipe)
    if not path.exists():
        metrics.update(outcome="no_submission", reward=0)
        return finish(out, metrics)
    try:
        recipe = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        metrics.update(outcome="invalid_json", error=str(exc), reward=0)
        return finish(out, metrics)
    rec = common.grade_recipe(mod, bank, d, recipe)
    metrics.update(rec)
    metrics["outcome"] = "success" if rec["passed"] else ("valid_wrong" if rec["primary"].get("valid") else "invalid")
    metrics["reward"] = 1 if rec["passed"] else 0
    metrics["score"] = rec["primary"].get("score")
    if args.forward_log and Path(args.forward_log).exists():
        lines = [json.loads(l) for l in Path(args.forward_log).read_text().splitlines() if l.strip()]
        metrics["forward_requests"] = len([l for l in lines if l.get("path", "").endswith("/forward") and l.get("ok")])
        metrics["forward_used"] = max([l.get("used", 0) for l in lines] + [0])
    metrics["grading_seconds"] = time.time() - started
    return finish(out, metrics)


if __name__ == "__main__":
    raise SystemExit(main())
