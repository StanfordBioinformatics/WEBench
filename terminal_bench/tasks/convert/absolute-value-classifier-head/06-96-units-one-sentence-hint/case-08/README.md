# Replace a classifier's ReLU units with absolute-value units: 96 units, one-sentence hint, case 08

This is the instance [`tasks/convert/absolute-value-classifier-head/06-96-units-one-sentence-hint/case-08`](../../../../../../tasks/convert/absolute-value-classifier-head/06-96-units-one-sentence-hint/case-08) as a Terminal-Bench task (task name `webench/convert-abs-head-text-l2__inst7`).

| File or folder | What it is |
|---|---|
| `instruction.md` | the task statement exactly as the evaluated model received it, then notes for agents with a shell |
| `task.toml` | the settings and limits of the task |
| `environment/` | the solver's container with the public arrays, and the executor that runs networks on request and counts the runs |
| `tests/` | the verifier: the task package with the hidden test, and the grading program |
| `original-harness/` | the settings file and the task statement that the WEBench harness reads |

How to run it: [`terminal_bench/README.md`](../../../../../../terminal_bench/README.md).

`tests/` and `environment/executor/` hold the hidden test data. Do not use them to train or tune a model.
