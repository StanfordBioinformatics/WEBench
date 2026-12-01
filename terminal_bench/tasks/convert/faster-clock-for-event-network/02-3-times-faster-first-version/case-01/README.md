# Make a network's clock run faster: 3 times faster, first version, case 01

This is the instance [`tasks/convert/faster-clock-for-event-network/02-3-times-faster-first-version/case-01`](../../../../../../tasks/convert/faster-clock-for-event-network/02-3-times-faster-first-version/case-01) as a Terminal-Bench task (task name `webench/reclock-event-network-l2__inst0`).

| File or folder | What it is |
|---|---|
| `instruction.md` | the task statement exactly as the evaluated model received it, then notes for agents with a shell |
| `task.toml` | the settings and limits of the task |
| `environment/` | the solver's container with the public arrays, and the executor that runs networks on request and counts the runs |
| `tests/` | the verifier: the task package with the hidden test, and the grading program |
| `original-harness/` | the settings file and the task statement that the WEBench harness reads |

How to run it: [`terminal_bench/README.md`](../../../../../../terminal_bench/README.md).

`tests/` and `environment/executor/` hold the hidden test data. Do not use them to train or tune a model.
