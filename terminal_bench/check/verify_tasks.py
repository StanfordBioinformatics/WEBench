#!/usr/bin/env python3
"""Structural checks of every converted task folder.

For each <task>__<instance> folder: the required files exist; the task statement in the container and in
instruction.md is the recorded prompt (by hash); the public arrays are those named in session.json; the
solver's container receives only the allowed files (no package, no grader); the executor's and the
verifier's packages are complete copies of the original package (same files, same bytes); and the
original-harness contract points into the folder.

Usage: verify_tasks.py --tasks <converted tasks folder> --out <report.jsonl>
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

ALLOWED_MAIN = {"Dockerfile", "docker-compose.yaml", "webench", "executor"}
ALLOWED_WEBENCH = {"bin", "prompt.txt", "public.npz", "session.json"}
MARKER = "\n<!-- WEBENCH: the exact task statement ends here"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def files_of(root):
    out = {}
    for dirpath, _, filenames in os.walk(root, followlinks=True):
        for n in filenames:
            p = Path(dirpath) / n
            out[str(p.relative_to(root))] = p
    return out


def check(task):
    problems = []
    need = ["task.toml", "instruction.md", "environment/Dockerfile", "environment/docker-compose.yaml",
            "environment/webench/public.npz", "environment/webench/prompt.txt", "environment/webench/session.json",
            "environment/webench/bin/webench_client.py", "environment/webench/bin/run_block.py",
            "environment/executor/Dockerfile", "environment/executor/server.py", "environment/executor/adapters.py",
            "tests/Dockerfile", "tests/test.sh", "tests/grade.py", "tests/adapters.py", "tests/session.json",
            "original-harness/contract.fields.json"]
    for rel in need:
        if not (task / rel).exists():
            problems.append("missing " + rel)
    if problems:
        return problems, {}
    s = json.loads((task / "environment/webench/session.json").read_text())
    prompt = (task / "environment/webench/prompt.txt").read_text()
    if hashlib.sha256(prompt.encode()).hexdigest() != s["prompt_sha256"]:
        problems.append("prompt hash differs from session.json")
    ins = (task / "instruction.md").read_text()
    if MARKER not in ins or ins[:ins.index(MARKER)] != prompt:
        problems.append("instruction.md does not start with the exact prompt")
    if sha(task / "environment/webench/public.npz") != s["public_arrays_sha256"]:
        problems.append("public arrays differ from session.json")
    extra = set(os.listdir(task / "environment")) - ALLOWED_MAIN
    extra |= {"webench/" + x for x in set(os.listdir(task / "environment/webench")) - ALLOWED_WEBENCH}
    if extra:
        problems.append("unexpected files in the solver's build context: %s" % sorted(extra))
    dockerfile = (task / "environment/Dockerfile").read_text()
    if "executor" in dockerfile.split("COPY", 1)[-1].split("\n", 1)[0]:
        problems.append("the solver's Dockerfile copies the executor")
    for other in ("tests/session.json", "environment/executor/session.json"):
        if json.loads((task / other).read_text()) != s:
            problems.append(other + " differs from the solver's session.json")
    a, b = files_of(task / "environment/executor/package"), files_of(task / "tests/package")
    if set(a) != set(b):
        problems.append("executor and verifier packages differ in their file lists")
    else:
        for rel in a:
            if os.stat(a[rel]).st_ino != os.stat(b[rel]).st_ino and sha(a[rel]) != sha(b[rel]):
                problems.append("file differs between executor and verifier package: " + rel)
                break
    if not any(r.startswith("tests/runtime/") for r in a):
        problems.append("package has no tests/runtime")
    c = json.loads((task / "original-harness/contract.fields.json").read_text())
    if not c.get("_source_bundle", "").startswith("/WEBENCH_TASK/tests/package/"):
        problems.append("original-harness contract does not point into the folder")
    elif not (task / c["_source_bundle"].replace("/WEBENCH_TASK/", "")).exists():
        problems.append("original-harness contract points to a missing file")
    info = {"files": len(a), "adapter": s["adapter"], "rules": s["rules_version"]}
    return problems, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.tasks)
    tasks = sorted(p for p in root.iterdir() if (p / "task.toml").exists())
    bad = 0
    with open(a.out, "w") as f:
        for t in tasks:
            problems, info = check(t)
            bad += bool(problems)
            f.write(json.dumps({"task": t.name, "problems": problems, **info}) + "\n")
            if problems:
                print(t.name, problems)
    print(json.dumps({"tasks": len(tasks), "with_problems": bad}))


if __name__ == "__main__":
    main()
