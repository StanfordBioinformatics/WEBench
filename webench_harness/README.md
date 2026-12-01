# The WEBench harness

The program that ran the evaluation. It runs one attempt: one model conversation on one task instance, under the
rules of `protocol/` (version 5.6). It counts what the rules limit, runs the solver's programs in a sandbox, grades
the answer with the task's own grader, and logs everything.

## Layout

| Path | Contents |
|---|---|
| `harness/episode.py` | one attempt: reading the replies, the four actions, the limits, the log, the grading |
| `harness/runner.py` | runs the solver's Python programs: a container on Linux, `sandbox-exec` on macOS |
| `harness/codex_solver.py` | the connection to the model through the Codex CLI, with every built-in tool switched off |
| `harness/adapters.py` | one interface over the task packages |
| `harness/audit.py` | automatic flags on programs, the first step of the rule check |
| `harness/solvers.py` | a scripted solver and the solver interface |
| `protocol/` | the text blocks of the task statement, the program that assembles them, the settings and the rulings |
| `sandbox/Dockerfile` | the container image for the solver's programs |
| `model_settings.json` | the fixed settings of the evaluated model |
| `run_model_episode.py`, `run_batch.py` | run one attempt, or a list of attempts, with a model |
| `run_episode.py` | run one attempt from a list of scripted replies |
| `test_limits.py` | tests of the reply, run and time limits and of malformed requests |

## What it enforces

| Rule | How |
|---|---|
| 50 runs of a network; samples per run at most the task's cap | Counted in the harness. A request above the cap, or with no runs left, is refused and uses no run. |
| 90 replies, 60 minutes of tool time | Counted in the harness. When a limit is reached, the file at the submission path is graded. |
| One final answer, no feedback from the test | SUBMIT ends the attempt. The grade is written to the log and never shown to the solver. |
| A network cannot be run from the solver's programs | EXECUTE exists only as a reply block handled by the harness. |
| No internet, no access to the hidden files | The sandbox denies network access and the folders that hold the task files and graders. |
| No training framework | Imports of torch, tensorflow, jax, autograd and similar are blocked in the sandbox. |
| Logs | `events.jsonl` holds every reply, action, result, counter and hash; the task statement, the result and a copy of the work folder are kept. |

Whether an attempt followed the method rules (no fitting, no running of a network outside EXECUTE) is decided
after the attempt, from its record; the harness only writes automatic flags for that review.

## Running an instance of this repository

Every task folder under `terminal_bench/tasks/` carries the settings file that the harness reads, in
`original-harness/`. From the root of the repository:

```bash
WEBENCH_ROOT_MAP="/WEBENCH_TASK=$PWD/terminal_bench/tasks/<...>/case-NN" python3 webench_harness/run_model_episode.py \
    terminal_bench/tasks/<...>/case-NN/original-harness/contract.fields.json <output folder> --codex-home <dir>
```

`--codex-home` is a folder with the account file of the Codex CLI. To replay a fixed list of replies without a
model, use `run_episode.py <contract.fields.json> <output folder> <replies.json>`.

On Linux the solver's programs run in the container image of `sandbox/Dockerfile`, with no network, 2 CPU
threads and 8 GB of memory. On macOS they run under `sandbox-exec`, which does not enforce the memory limit.
