# Undo progressively longer training on wrong labels: half a round of bad training, case 09

This is the instance [`tasks/repair/undo-longer-training-on-wrong-labels/01-half-a-round-of-bad-training/case-09`](../../../../../../tasks/repair/undo-longer-training-on-wrong-labels/01-half-a-round-of-bad-training/case-09) as a Terminal-Bench task (task name `webench/repair-trajectory-l1__inst8`).

| File or folder | What it is |
|---|---|
| `instruction.md` | the task statement exactly as the evaluated model received it, then notes for agents with a shell |
| `task.toml` | the settings and limits of the task |
| `environment/` | the solver's container with the public arrays, and the executor that runs networks on request and counts the runs |
| `tests/` | the verifier: the task package with the hidden test, and the grading program |
| `original-harness/` | the settings file and the task statement that the WEBench harness reads |

How to run it: [`terminal_bench/README.md`](../../../../../../terminal_bench/README.md).

`tests/` and `environment/executor/` hold the hidden test data. Do not use them to train or tune a model.
