"""Run a list of model episodes, several at a time.

Usage: python3 run_batch.py <jobs.json> --codex-home <dir> [--parallel 3] [--retries 2]
jobs.json: [{"fields": "<fields.json>", "out": "<out_dir>"}, ...]

An episode that already has model_run.json with status "completed" is skipped.
An episode that ended without a result is not a model result (C5, H1). What
happens next depends on whether the model had already answered:
  - no reply was recorded: the directory is kept under a ".fault<N>" name and
    the episode is started again, up to --retries times. The model saw nothing
    it could carry over, so this is still its first attempt.
  - at least one reply was recorded: the episode is NOT rerun automatically.
    It is listed as "needs decision", because a rerun would be a second
    context on the same instance and must be labelled as such.

Stop rule (18 Nov, plan/FIX_PLAN_20261118.md section 6): after the first
usage-limit fault no new episode is started and no faulted episode is retried;
episodes already running finish their own calls. A usage-limit fault before
any reply leaves the folder as it is (the next batch run renames it .fault<N>
and starts it fresh). Optional job keys "attempt" and "replaces" label a fresh
replacement (attempt 2); they are passed to run_model_episode.py.
"""
import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("jobs")
ap.add_argument("--parallel", type=int, default=3)
ap.add_argument("--codex-home", required=True)
ap.add_argument("--retries", type=int, default=2)
ap.add_argument("--model", default="gpt-6-astra")
a = ap.parse_args()
jobs = json.loads(Path(a.jobs).read_text())
stop = threading.Event()


def status(out):
    f = Path(out) / "model_run.json"
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text()).get("status")
    except json.JSONDecodeError:
        return "unreadable"


def replies(out):
    f = Path(out) / "events.jsonl"
    return sum('"event": "reply"' in line for line in f.read_text().splitlines()) if f.exists() else 0


def run(job):
    out = Path(job["out"])
    for attempt in range(a.retries + 1):
        st = status(out)
        if st == "completed":
            return job["out"], "completed"
        if stop.is_set():
            return job["out"], "not started (stopped after a usage-limit fault)"
        if out.exists() and replies(out) > 0:
            return job["out"], "needs decision: %s after %d replies" % (st or "interrupted", replies(out))
        if out.exists():  # a fault before any reply: keep it, never overwrite it
            k = 1
            while out.with_name(out.name + ".fault%d" % k).exists():
                k += 1
            out.rename(out.with_name(out.name + ".fault%d" % k))
        out.parent.mkdir(parents=True, exist_ok=True)
        log = out.parent / (out.name + ".log")
        with log.open("a") as fh:
            fh.write("\n=== attempt %d, %s ===\n" % (attempt + 1, time.strftime("%Y-%m-%d %H:%M:%S")))
            fh.flush()
            label = (["--attempt", str(job["attempt"])] if job.get("attempt") else []) + (["--replaces", job["replaces"]] if job.get("replaces") else [])
            subprocess.run([sys.executable, str(HERE / "run_model_episode.py"), job["fields"], str(out),
                            "--model", a.model, "--codex-home", a.codex_home] + label, stdout=fh, stderr=subprocess.STDOUT)
        if "usage limit" in (status(out) or ""):
            stop.set()
            return job["out"], status(out)
        if status(out) != "completed":
            time.sleep(120 * (attempt + 1))  # outages need time
    return job["out"], status(out) or "no result"


with ThreadPoolExecutor(a.parallel) as pool:
    for out, st in pool.map(run, jobs):
        print(time.strftime("%H:%M:%S"), st, out, flush=True)
print("BATCH DONE", flush=True)
