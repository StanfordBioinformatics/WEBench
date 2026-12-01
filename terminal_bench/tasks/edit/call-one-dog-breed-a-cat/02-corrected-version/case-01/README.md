# Make a cat-or-dog classifier call pugs cats: corrected version, case 01

This is the instance [`tasks/edit/call-one-dog-breed-a-cat/02-corrected-version/case-01`](../../../../../../tasks/edit/call-one-dog-breed-a-cat/02-corrected-version/case-01) as a Terminal-Bench task (task name `webench/hunt-w7-edit-photo-v2__primary`).

| File or folder | What it is |
|---|---|
| `instruction.md` | the task statement exactly as the evaluated model received it, then notes for agents with a shell |
| `task.toml` | the settings and limits of the task |
| `environment/` | the solver's container with the public arrays, and the executor that runs networks on request and counts the runs |
| `tests/` | the verifier: the task package with the hidden test, and the grading program |
| `original-harness/` | the settings file and the task statement that the WEBench harness reads |

How to run it: [`terminal_bench/README.md`](../../../../../../terminal_bench/README.md).

`tests/` and `environment/executor/` hold the hidden test data. Do not use them to train or tune a model.
