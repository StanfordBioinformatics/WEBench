#!/usr/bin/env python3
"""Convert WEBench task instances into Terminal-Bench (Harbor) tasks, keeping the originals.

One Terminal-Bench task is made per task instance (one network, one session), named
<task>__<instance>. The original task packages and the WEBench harness are not changed: package files
are hard-linked into the new folders (copied where a hard link is impossible), so the two harnesses read
the same bytes.

Layout of one converted task:
  task.toml, instruction.md, README.md
  environment/Dockerfile           the solver's container ('main'): Python, NumPy, SciPy, SymPy, NetworkX;
                                   the task's public arrays; the commands webench-execute and webench-check
  environment/docker-compose.yaml  adds the 'executor' container and an internal network without internet
  environment/webench/             public arrays, exact prompt, session settings, client programs
  environment/executor/            the executor: task package, adapters (verbatim from the harness), server
  tests/                           the verifier: task package, adapters, grade.py, test.sh (separate container)
  original-harness/                the same instance for the WEBench harness (contract with relative paths)

Usage (on the machine that holds the task packages):
  python3 convert.py --ledger <eligibility_ledger.csv> --contracts <dir> --harness <webench_harness>
                     --out <dir> [--root-map OLD=NEW] [--runs <dir with session records>]
                     [--only <glob on task__instance>] [--jobs 8]
  python3 convert.py _probe <package dir> <instance> <public.npz out>      (internal)
"""
import argparse
import concurrent.futures as cf
import csv
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "template"
CONVERTER_VERSION = "1.0 (2026-11-19)"

SOLVER_IMAGE = "python:3.12.14-slim"
SOLVER_PIP = "numpy==2.5.4 scipy==1.18.1 sympy==1.14.0 networkx==3.7 mpmath==1.3.0"
RUNTIME_IMAGE = "python:3.10.12-slim"
RUNTIME_PIP = "numpy==1.26.4 scipy==1.15.3 pillow==11.3.0 scikit-learn==1.7.2 pandas==2.3.3 pyarrow==21.0.0"
TORCH_PIP = "--extra-index-url https://download.pytorch.org/whl/cpu torch==2.8.0"
MARKER = "\n<!-- WEBENCH: the exact task statement ends here; what follows is for agents with a shell -->\n"

SHELL_NOTES = """
## For agents with a shell

The text above is the exact task statement that the WEBench protocol agent gives the model. That agent
offers the model no shell: the model acts only through the reply blocks described above. An agent with a
shell uses these commands instead, in this container:

- **Python blocks:** run Python in `/work`. The task's arrays are in `/work/_public.npz`
  (`W = dict(np.load("/work/_public.npz"))`).
- **EXECUTE:** `webench-execute '<the JSON request>'`. The task's executor counts the passes; at most
  {passes} passes of at most {cap} samples each.
- **CHECK:** `webench-check {path}`.
- **SUBMIT:** write the answer to `{path}` and end the session. The file at that path is graded.

The method rules above apply unchanged and are checked after the session from its record. A shell
session is not the WEBench protocol: results of shell agents are reported separately.
"""

TASK_TOML = """\
schema_version = "1.4"
artifacts = ["/work", {{ source = "/state", service = "executor" }}]

[task]
name = "webench/{name}"
authors = [{{ name = "WEBench authors" }}]
description = {description}
keywords = ["weight-engineering", "neural-networks", "webench", "{category}"]

[metadata]
benchmark = "WEBench: Weight Engineering Benchmark"
operation = "{category}"
family = "{family}"
task = "{task}"
instance = "{instance}"
condition = "{condition}"
rules_version = "{rules}"
adapter = "{kind}"
parameter_count = {params}
converter = "{converter}"

[agent]
# Model time is not limited by the WEBench rules; this is an infrastructure guard only.
timeout_sec = 86400.0

[verifier]
timeout_sec = 3600.0
environment_mode = "separate"

[environment]
build_timeout_sec = 3600.0
cpus = 2
memory_mb = 8192
"""

COMPOSE = """\
# The solver's container ('main') and the executor share one internal network without internet access.
services:
  main:
    networks: [webench]
    depends_on:
      executor:
        condition: service_healthy
  executor:
    build:
      context: ${{CONTEXT_DIR}}/executor
    environment:
      WEBENCH_INSTANCE: "{instance}"
    networks: [webench]
    expose: ["8765"]
    healthcheck:
      test: ["CMD", "python3", "-c", "import os, sys; sys.exit(0 if os.path.exists('/state/ready') else 1)"]
      interval: 2s
      timeout: 5s
      retries: 900
      start_period: 5s
networks:
  webench:
    internal: true
"""

MAIN_DOCKERFILE = """\
# WEBench solver container (rules {rules}): the solver's programs run here. It holds only what the solver
# may see: the task's public arrays, the exact task statement and two client commands. Networks run in the
# separate 'executor' container; the hidden test is in the separate verifier container.
FROM {image}
RUN pip install --no-cache-dir {pip}
RUN useradd --create-home --uid 1000 solver && mkdir -p /work && chown solver:solver /work
ENV OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \\
    PYTHONDONTWRITEBYTECODE=1 WEBENCH_EXECUTOR=http://executor:8765
COPY webench /opt/webench
RUN mkdir -p /opt/webench/run && chmod -R a+rX,go-w /opt/webench && chmod 1777 /opt/webench/run \\
 && cp /opt/webench/public.npz /work/_public.npz && chown solver:solver /work/_public.npz \\
 && printf '#!/bin/sh\\nexec python3 /opt/webench/bin/webench_client.py execute "$@"\\n' > /usr/local/bin/webench-execute \\
 && printf '#!/bin/sh\\nexec python3 /opt/webench/bin/webench_client.py check "$@"\\n' > /usr/local/bin/webench-check \\
 && chmod 755 /usr/local/bin/webench-execute /usr/local/bin/webench-check
WORKDIR /work
"""

RUNTIME_DOCKERFILE = """\
# {what} (rules {rules}). Library versions are those of the machine on which the WEBench sessions
# were graded{torch_note}.
FROM {image}
RUN pip install --no-cache-dir {pip}
{torch}ENV OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
{body}"""

EXECUTOR_BODY = """\
COPY package /opt/package
COPY adapters.py server.py session.json /opt/executor/
ENV WEBENCH_PACKAGE=/opt/package WEBENCH_STATE=/state
CMD ["python3", "/opt/executor/server.py"]
"""

TESTS_BODY = """\
COPY package /tests/package
COPY adapters.py grade.py session.json test.sh /tests/
RUN chmod 755 /tests/test.sh
"""

TEST_SH = """\
#!/bin/bash
# WEBench verifier: grades the file at the submission path with the task's own grader (grade.py).
mkdir -p /logs/verifier
cd /tests && python3 /tests/grade.py
status=$?
if [ ! -f /logs/verifier/reward.txt ]; then
  echo "grader failed with status $status" > /logs/verifier/grader_error.txt
  echo 0 > /logs/verifier/reward.txt
fi
"""

TASK_README = """\
# {name}

One instance of the WEBench task `{task}` ({category}), converted for Terminal-Bench. The original
package is unchanged; its files are linked into `environment/executor/package/` and `tests/package/`.

## Run with Terminal-Bench

    harbor run -p <this folder> -a terminal_bench.agent.webench_agent:WebenchProtocolAgent   # the WEBench protocol
    harbor run -p <this folder> -a terminus-2 -m <model>                                    # a shell agent

The first command needs `PYTHONPATH` to contain the folder that holds `terminal_bench/`, and the
WEBench harness next to it (see `terminal_bench/README.md`).

## Run with the original WEBench harness

    WEBENCH_ROOT_MAP="/WEBENCH_TASK=$PWD" python3 <webench_harness>/run_model_episode.py \\
        original-harness/contract.fields.json <output folder> --codex-home <dir>

`original-harness/contract.fields.json` is the contract that the WEBench sessions used, with the path
of the package rewritten to `tests/package/` in this folder.
"""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package_hash(task_dir):
    """The harness's own identification of a task version (harness/episode.py, _package_hash)."""
    h = hashlib.sha256()
    for rel in ("tests/private/bank.json", "tests/private/task.json", "tests/private/cell.json",
                "environment/public/public.json"):
        f = Path(task_dir) / rel
        if f.exists():
            h.update(rel.encode() + b"\0" + f.read_bytes())
    return h.hexdigest()


def link_tree(src, dst):
    """Hard-link every file of src into dst, following symbolic links (several packages link their
    runtime from a shared folder; a container build context cannot follow links that leave it)."""
    src, dst = Path(src), Path(dst)
    linked = copied = 0
    for dirpath, dirnames, filenames in os.walk(src, followlinks=True):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        rel = Path(dirpath).relative_to(src)
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for name in filenames:
            if name.endswith(".pyc"):
                continue
            s, d = Path(dirpath) / name, dst / rel / name
            real = os.path.realpath(s)
            try:
                os.link(real, d)
                linked += 1
            except OSError:
                shutil.copy2(real, d)
                copied += 1
    return linked, copied


def needs_torch(task_dir):
    pattern = re.compile(r"^\s*(?:import|from)\s+torch\b", re.M)
    for dirpath, dirnames, filenames in os.walk(Path(task_dir) / "tests" / "runtime", followlinks=True):
        for name in filenames:
            if name.endswith(".py") and pattern.search(open(os.path.join(dirpath, name), errors="replace").read()):
                return True
    return False


def probe(task_dir, instance, out_npz, harness):
    """Run in a fresh process (each package brings its own modules): the facts the harness derives from
    the adapter, and the public arrays the solver receives."""
    sys.path.insert(0, str(Path(harness) / "harness"))
    import numpy as np
    from adapters import make_adapter
    ad = make_adapter(Path(task_dir), instance)
    public = ad.public_arrays()
    np.savez(out_npz, **public)
    print(json.dumps({"kind": ad.kind, "executable": ad.executable(), "supplied_sets": ad.supplied_sets(),
                      "solution_shapes": {k: list(v) for k, v in ad.solution_shapes().items()},
                      "return_names": ad.return_names(), "candidate_runnable": ad.candidate_runnable(),
                      "parameter_count": int(sum(v.size for v in public.values()))}))


def same_arrays(a, b):
    import numpy as np
    with np.load(a) as x, np.load(b) as y:
        if sorted(x.files) != sorted(y.files):
            return False
        return all(x[k].shape == y[k].shape and np.array_equal(x[k], y[k], equal_nan=True) for k in x.files)


def instances_from_ledger(ledger, contracts, root_map):
    rows = list(csv.DictReader(open(ledger)))
    seen = {}
    for x in rows:
        key = (x["task"], x["instance"])
        base = x["episode"].replace("__attempt2", "")
        if key in seen:
            continue
        fields_path = Path(contracts) / (base + ".fields.json")
        fields = json.loads(fields_path.read_text())
        bundle = fields["_source_bundle"]
        for old, new in root_map:
            if bundle.startswith(old):
                bundle = new + bundle[len(old):]
                break
        seen[key] = {"task": x["task"], "instance": x["instance"], "family": x["family"], "category": x["category"],
                     "rules": x["rules"], "episode": base, "fields_path": str(fields_path),
                     "prompt_path": str(Path(contracts) / (base + ".prompt.txt")), "bundle": bundle,
                     "task_dir": str(Path(bundle).parents[2])}
    return list(seen.values())


def convert_one(item, args, settings):
    name = "%s__%s" % (item["task"], item["instance"])
    out = Path(args.out) / "tasks" / name
    report = {"name": name, "task": item["task"], "instance": item["instance"], "ok": False}
    try:
        task_dir = Path(item["task_dir"])
        if not task_dir.is_dir():
            raise FileNotFoundError("package not found: %s" % task_dir)
        if out.exists():
            if not args.force:
                report.update(ok=True, skipped="exists")
                return report
            shutil.rmtree(out)
        fields = json.loads(Path(item["fields_path"]).read_text())
        prompt = Path(item["prompt_path"]).read_text()
        inst_id = fields["INSTANCE_ID"].split("/")[-1]
        (out / "environment" / "webench" / "bin").mkdir(parents=True)
        pub = out / "environment" / "webench" / "public.npz"
        p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "_probe", str(task_dir), inst_id, str(pub),
                            args.harness], capture_output=True, text=True, env=dict(os.environ, **{
                                "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}))
        if p.returncode != 0:
            raise RuntimeError("probe failed: " + (p.stderr or p.stdout)[-1500:])
        facts = json.loads(p.stdout.strip().splitlines()[-1])
        stated = sorted(x.strip() for x in str(fields["EXECUTABLE_NETWORKS"]).split(","))
        report["e0_executable_agrees"] = (not facts["executable"]) or stated == sorted(facts["executable"])
        if args.runs:
            rec = Path(args.runs) / item["episode"] / "public.npz"
            report["public_matches_session"] = same_arrays(pub, rec) if rec.exists() else None
        session = {
            "task": item["task"], "instance": inst_id, "instance_id": fields["INSTANCE_ID"],
            "category": item["category"], "family": item["family"], "condition": fields["CONDITION"],
            "rules_version": item["rules"], "submit_path": fields["PATH"],
            "samples_per_pass": int(fields["SAMPLES_PER_PASS"]) if fields["CONDITION"] == "MAIN" else None,
            "limits": {k: settings[k] for k in ("main_passes", "total_replies", "tool_minutes", "cpu_threads",
                                                "ram_gb", "python_output_characters")},
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "contract_sha256": sha256_file(item["fields_path"]),
            "public_arrays_sha256": sha256_file(pub), "parameter_count": facts["parameter_count"],
            "adapter": facts["kind"], "task_package_sha256": package_hash(task_dir),
            "executable_networks": facts["executable"], "converter": CONVERTER_VERSION,
        }
        torch = needs_torch(task_dir)
        report.update(kind=facts["kind"], torch=torch, params=facts["parameter_count"])

        # ---- solver container
        W = out / "environment" / "webench"
        (W / "prompt.txt").write_text(prompt)
        (W / "session.json").write_text(json.dumps(session, indent=1) + "\n")
        for f in ("webench_client.py", "run_block.py"):
            shutil.copy2(TEMPLATE / "main" / "bin" / f, W / "bin" / f)
        (out / "environment" / "Dockerfile").write_text(MAIN_DOCKERFILE.format(rules=item["rules"], image=SOLVER_IMAGE,
                                                                               pip=SOLVER_PIP))
        (out / "environment" / "docker-compose.yaml").write_text(COMPOSE.format(instance=inst_id))

        # ---- executor and verifier: the same package and adapters
        adapters = Path(args.harness) / "harness" / "adapters.py"
        runtime = dict(image=RUNTIME_IMAGE, pip=RUNTIME_PIP, rules=item["rules"],
                       torch=("RUN pip install --no-cache-dir %s\n" % TORCH_PIP) if torch else "",
                       torch_note=" (with PyTorch, which this task's code imports)" if torch else "")
        E = out / "environment" / "executor"
        E.mkdir()
        linked, copied = link_tree(task_dir, E / "package")
        shutil.copy2(adapters, E / "adapters.py")
        shutil.copy2(TEMPLATE / "executor" / "server.py", E / "server.py")
        (E / "session.json").write_text(json.dumps(session, indent=1) + "\n")
        (E / "Dockerfile").write_text(RUNTIME_DOCKERFILE.format(what="WEBench executor: runs the task's networks", body=EXECUTOR_BODY, **runtime))
        T = out / "tests"
        T.mkdir()
        link_tree(task_dir, T / "package")
        shutil.copy2(adapters, T / "adapters.py")
        shutil.copy2(TEMPLATE / "tests" / "grade.py", T / "grade.py")
        (T / "session.json").write_text(json.dumps(session, indent=1) + "\n")
        (T / "test.sh").write_text(TEST_SH)
        os.chmod(T / "test.sh", 0o755)
        (T / "Dockerfile").write_text(RUNTIME_DOCKERFILE.format(what="WEBench verifier: grades the answer", body=TESTS_BODY, **runtime))

        # ---- task files
        cap = session["samples_per_pass"]
        (out / "instruction.md").write_text(prompt + MARKER + SHELL_NOTES.format(
            passes=settings["main_passes"], cap=cap, path=fields["PATH"]))
        desc = json.dumps("WEBench %s task %s, instance %s: %s" % (item["category"], item["task"], inst_id,
                                                                   str(fields.get("GOAL", ""))[:300]))
        (out / "task.toml").write_text(TASK_TOML.format(
            name=name, description=desc, category=item["category"].lower(), family=item["family"], task=item["task"],
            instance=inst_id, condition=fields["CONDITION"], rules=item["rules"], kind=facts["kind"],
            params=facts["parameter_count"], converter=CONVERTER_VERSION))
        (out / "README.md").write_text(TASK_README.format(name=name, task=item["task"], category=item["category"]))

        # ---- the same instance for the original harness
        O = out / "original-harness"
        O.mkdir()
        rel = Path(item["bundle"]).relative_to(task_dir)
        fields["_source_bundle"] = "/WEBENCH_TASK/tests/package/" + str(rel)
        (O / "contract.fields.json").write_text(json.dumps(fields, indent=1) + "\n")
        (O / "contract.prompt.txt").write_text(prompt)
        report.update(ok=True, linked=linked, copied=copied)
    except Exception as exc:
        report["error"] = "%s: %s" % (type(exc).__name__, str(exc)[-2000:])
    return report


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_probe":
        return probe(*sys.argv[2:6])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--contracts", required=True)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--root-map", action="append", default=[], help="OLD=NEW prefix replacement for package paths")
    ap.add_argument("--runs", help="folder with one session record per episode (to compare the public arrays)")
    ap.add_argument("--only", help="glob on <task>__<instance>")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    args.harness = str(Path(args.harness).resolve())
    root_map = [tuple(m.split("=", 1)) for m in args.root_map]
    settings = json.loads((Path(args.harness) / "protocol" / "settings.json").read_text())
    items = instances_from_ledger(args.ledger, args.contracts, root_map)
    if args.only:
        items = [i for i in items if fnmatch.fnmatch("%s__%s" % (i["task"], i["instance"]), args.only)]
    Path(args.out, "tasks").mkdir(parents=True, exist_ok=True)
    reports = []
    with cf.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for r in pool.map(lambda i: convert_one(i, args, settings), items):
            reports.append(r)
            print("%-60s %s" % (r["name"], "ok" if r["ok"] else "FAILED " + r.get("error", "")[:200]), flush=True)
    names = sorted(r["name"] for r in reports if r["ok"])
    with open(Path(args.out) / "conversion_report.jsonl", "a") as f:
        for r in reports:
            f.write(json.dumps(r) + "\n")
    # dataset manifest over every converted task in the output folder
    all_tasks = sorted(p.name for p in (Path(args.out) / "tasks").iterdir() if (p / "task.toml").exists())
    lines = ['[dataset]', 'name = "webench/webench"', 'version = "1.0.0"',
             'description = "WEBench: 2,088 weight-engineering task instances in ten operations (Terminal-Bench format)."',
             'keywords = ["weight-engineering", "neural-networks", "webench"]', "", "tasks = ["]
    lines += ['  { name = "webench/%s", path = "%s" },' % (t, t) for t in all_tasks]
    lines.append("]")
    (Path(args.out) / "tasks" / "dataset.toml").write_text("\n".join(lines) + "\n")
    bad = [r for r in reports if not r["ok"]]
    print("converted %d, failed %d, tasks in folder %d" % (len(names), len(bad), len(all_tasks)))


if __name__ == "__main__":
    main()
