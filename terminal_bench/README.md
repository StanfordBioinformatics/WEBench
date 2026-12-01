# WEBench as Terminal-Bench tasks

Every WEBench instance (2,118: one per network) is here as a Terminal-Bench task (Harbor task format 1.4).

`tasks/` has the same paths as the readable folders of this repository: the task in
`terminal_bench/tasks/<category>/<task group>/<version>/case-NN` is the instance described in
`tasks/<category>/<task group>/<version>/case-NN`. `dataset.toml` lists all 2,118.

## Three ways to run an instance

```bash
# 1. Terminal-Bench with any agent that has a shell
harbor run -p terminal_bench/tasks/<...>/case-NN -a terminus-2 -m <model>

# 2. Terminal-Bench with the WEBench protocol (the model gets no shell; the rules of the evaluation)
PYTHONPATH=<root of this repository> harbor run -p terminal_bench/tasks/<...>/case-NN \
    -a terminal_bench.agent.webench_agent:WebenchProtocolAgent --ak codex_home=<dir>

# 3. The harness of the evaluation, without Terminal-Bench
WEBENCH_ROOT_MAP="/WEBENCH_TASK=$PWD/terminal_bench/tasks/<...>/case-NN" python3 webench_harness/run_model_episode.py \
    terminal_bench/tasks/<...>/case-NN/original-harness/contract.fields.json <output folder> --codex-home <dir>
```

The evaluation reported with this repository used the harness (form 3). Form 2 follows the same rules inside
Terminal-Bench. Form 1 is not the WEBench protocol: a shell agent can compute a network's output in its own
code, which the rules forbid, so its results are to be reported separately.

## What a task folder holds

```text
case-NN/
  README.md                 what this folder is
  task.toml                 limits: 2 CPUs, 8 GB; the verifier runs in a separate container
  instruction.md            the exact task statement of the evaluation, then notes for agents with a shell
  environment/              the solver's container ('main') and the executor
    Dockerfile              Python 3.12 with NumPy, SciPy, SymPy, NetworkX (the versions of the evaluation)
    docker-compose.yaml     adds 'executor'; both on an internal network without internet
    webench/                public arrays, task statement, settings, webench-execute and webench-check
    executor/               the task package, the harness's adapters.py, server.py
  tests/                    the verifier: the task package, adapters.py, grade.py, test.sh
  original-harness/         the settings file and the task statement that the harness reads
```

The three containers keep the three kinds of information apart:

| Container | Holds | Reachable by the solver's programs |
|---|---|---|
| main | the public arrays and the task statement | yes (this is where they run) |
| executor | the task package, including hidden data | only through EXECUTE and CHECK requests, which it counts |
| verifier | the task package and the grader | no; it starts after the session |

## The hidden tests

`tests/` and `environment/executor/` contain the hidden test data and the grading program of the task. Do not
include them in anything a model is trained or tuned on, and do not show them to a model that is being tested.

## How the rules are kept

The protocol agent (`agent/webench_agent.py`) follows `webench_harness/harness/episode.py`: the same reply
grammar, the same four actions, the same observations and refusals, 90 replies and 60 minutes of tool time. The
executor (`template/executor/server.py`) counts the runs of a network (at most 50) and the samples per run, and
runs networks with the task's own adapter. The verifier (`template/tests/grade.py`) grades the file at the
submission path with the task's own grader.

Library versions are pinned: the solver's container has Python 3.12.14, NumPy 2.5.4, SciPy 1.18.1, SymPy 1.14.0
and NetworkX 3.7; the executor and the verifier have Python 3.10.12, NumPy 1.26.4, SciPy 1.15.3, and PyTorch 2.8.0
on the CPU where the task's code imports it.

## Differences from the harness

- **Tool time** is measured inside the container and excludes the start of a container, which the harness counted.
- **Network.** The harness ran each program with no network at all. Here the solver's container has no internet
  but can reach the executor, so a program could send EXECUTE requests itself. They are counted like any other.
- **File system.** The harness ran programs in a read-only container. Here they run as an unprivileged user who can
  write only `/work`, `/tmp` and its home folder.
- **Processor.** Floating-point results can differ in the last digits between processors.

## The other files here

| File | What it is |
|---|---|
| `dataset.toml` | the list of all task folders |
| `convert.py`, `template/` | the program that made the task folders from the task packages, and the files it puts into each |
| `agent/webench_agent.py` | the protocol agent of form 2 |
| `check/regrade.py`, `check/verify_tasks.py` | the checks reported in `CHECKS.md` |
