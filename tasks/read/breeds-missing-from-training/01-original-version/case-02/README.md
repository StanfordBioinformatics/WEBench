# Identify four breeds missing from training: original version, case 02

**Result: Passed** (not scored, this version is not in the benchmark: an information leak let hidden values be recovered).

| File or folder | What it is |
|---|---|
| [`task-prompt.txt`](task-prompt.txt) | the task exactly as Astra received it |
| [`task-settings.json`](task-settings.json) | the same task as a list of fields |
| [`data-given-to-solver/`](data-given-to-solver) | the network and other data Astra received |
| [`astra-attempt/conversation.md`](astra-attempt/conversation.md) | the full conversation, readable |
| [`astra-attempt/programs/`](astra-attempt) | each program Astra wrote and ran |
| [`astra-attempt/result.json`](astra-attempt/result.json) | the test result |
| [Terminal-Bench task](../../../../../terminal_bench/tasks/read/breeds-missing-from-training/01-original-version/case-02) | the same instance as a runnable task, with its hidden test |

Task description: [Identify four breeds missing from training](../../README.md).
