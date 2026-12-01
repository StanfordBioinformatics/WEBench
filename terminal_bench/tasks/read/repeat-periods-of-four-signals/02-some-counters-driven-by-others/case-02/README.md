# Find how often four signals repeat: some counters driven by others, case 02

This is the instance [`tasks/read/repeat-periods-of-four-signals/02-some-counters-driven-by-others/case-02`](../../../../../../tasks/read/repeat-periods-of-four-signals/02-some-counters-driven-by-others/case-02) as a Terminal-Bench task (task name `webench/read-event-periods-l2__inst1`).

| File or folder | What it is |
|---|---|
| `instruction.md` | the task statement exactly as the evaluated model received it, then notes for agents with a shell |
| `task.toml` | the settings and limits of the task |
| `environment/` | the solver's container with the public arrays, and the executor that runs networks on request and counts the runs |
| `tests/` | the verifier: the task package with the hidden test, and the grading program |
| `original-harness/` | the settings file and the task statement that the WEBench harness reads |

How to run it: [`terminal_bench/README.md`](../../../../../../terminal_bench/README.md).

`tests/` and `environment/executor/` hold the hidden test data. Do not use them to train or tune a model.
