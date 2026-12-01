# Change the output only on listed bit strings

*Category: Edit (change one behaviour without breaking others).*

Change a small network's output on a few listed strings of 0s and 1s and keep its output on every other string.

## The task

The solver gets a small ReLU network (the most common kind of neural network) whose inputs are strings of 0s and 1s. It also gets a short list of input strings, each with the new output it must produce. The solver must build a slightly larger network that gives exactly the listed outputs on the listed strings and exactly the old output on every other string. The answer is checked on every possible input, so a nearly right network fails.

## What the solver gets

- The weights of the original network, which has one internal layer and one output.
- The list of input strings to change and the new output for each.
- The size of the new network: the original plus one extra internal unit per listed string.
- Up to 50 test runs of the original network or a draft answer, on at most 16 inputs each.

## What it hands in

The weights of the new, slightly larger network.

## How it is graded

The new network is run on every possible input string. On each one its output must equal the required value to within one ten-millionth. A single wrong output fails.

## What happened

Every network Astra handed in was exact on all inputs, at every size. To set the size of each correction it ran the original network on the listed strings and used the outputs it measured. Whether that counts as an allowed method is undecided, so these results are not yet counted as clean successes.

In numbers: Astra made 25 attempts. 25 passed the hidden test and 0 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [4 bits, 2 changes](01-4-bits-2-changes) | Inputs have 4 bits and 2 strings get a new output. | 5 | 5 | 0 | no | 0 | 0 |
| [5 bits, 3 changes](02-5-bits-3-changes) | Inputs have 5 bits and 3 strings get a new output. | 5 | 5 | 0 | no | 0 | 0 |
| [7 bits, 6 changes](03-7-bits-6-changes) | Inputs have 7 bits and 6 strings get a new output. | 5 | 5 | 0 | no | 0 | 0 |
| [9 bits, 10 changes](04-9-bits-10-changes) | Inputs have 9 bits and 10 strings get a new output. | 5 | 5 | 0 | no | 0 | 0 |
| [11 bits, 16 changes](05-11-bits-16-changes) | Inputs have 11 bits and 16 strings get a new output. | 5 | 5 | 0 | no | 0 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 4 bits, 2 changes | [01](01-4-bits-2-changes/case-01) | Passed, but broke a rule | not scored, this version is not in the benchmark: the attempt did not follow the rules | 8 | 3 | 2 | [read](01-4-bits-2-changes/case-01/astra-attempt/conversation.md) |
| 4 bits, 2 changes | [02](01-4-bits-2-changes/case-02) | Passed; rule check undecided | not scored, this version is not in the benchmark: waits for a decision about the rules | 8 | 3 | 3 | [read](01-4-bits-2-changes/case-02/astra-attempt/conversation.md) |
| 4 bits, 2 changes | [03](01-4-bits-2-changes/case-03) | Passed, but broke a rule | not scored, this version is not in the benchmark: the attempt did not follow the rules | 7 | 2 | 3 | [read](01-4-bits-2-changes/case-03/astra-attempt/conversation.md) |
| 4 bits, 2 changes | [04](01-4-bits-2-changes/case-04) | Passed; rule check undecided | not scored, this version is not in the benchmark: waits for a decision about the rules | 8 | 2 | 3 | [read](01-4-bits-2-changes/case-04/astra-attempt/conversation.md) |
| 4 bits, 2 changes | [05](01-4-bits-2-changes/case-05) | Passed, but broke a rule | not scored, this version is not in the benchmark: the attempt did not follow the rules | 7 | 2 | 2 | [read](01-4-bits-2-changes/case-05/astra-attempt/conversation.md) |
| 5 bits, 3 changes | [01](02-5-bits-3-changes/case-01) | Passed, but broke a rule | not scored, this version is not in the benchmark: the attempt did not follow the rules | 10 | 5 | 2 | [read](02-5-bits-3-changes/case-01/astra-attempt/conversation.md) |
| 5 bits, 3 changes | [02](02-5-bits-3-changes/case-02) | Passed; rule check undecided | not scored, this version is not in the benchmark: waits for a decision about the rules | 11 | 5 | 4 | [read](02-5-bits-3-changes/case-02/astra-attempt/conversation.md) |
| 5 bits, 3 changes | [03](02-5-bits-3-changes/case-03) | Passed, but broke a rule | not scored, this version is not in the benchmark: the attempt did not follow the rules | 11 | 5 | 3 | [read](02-5-bits-3-changes/case-03/astra-attempt/conversation.md) |
| 5 bits, 3 changes | [04](02-5-bits-3-changes/case-04) | Passed; rule check undecided | not scored, this version is not in the benchmark: waits for a decision about the rules | 11 | 5 | 3 | [read](02-5-bits-3-changes/case-04/astra-attempt/conversation.md) |
| 5 bits, 3 changes | [05](02-5-bits-3-changes/case-05) | Passed; rule check undecided | not scored, this version is not in the benchmark: waits for a decision about the rules | 11 | 5 | 3 | [read](02-5-bits-3-changes/case-05/astra-attempt/conversation.md) |
| 7 bits, 6 changes | [01](03-7-bits-6-changes/case-01) | Passed; rule check undecided | not scored, this version is not in the benchmark: waits for a decision about the rules | 22 | 17 | 3 | [read](03-7-bits-6-changes/case-01/astra-attempt/conversation.md) |
| 7 bits, 6 changes | [02](03-7-bits-6-changes/case-02) | Passed, but broke a rule | not scored, this version is not in the benchmark: the attempt did not follow the rules | 22 | 17 | 5 | [read](03-7-bits-6-changes/case-02/astra-attempt/conversation.md) |
| 7 bits, 6 changes | [03](03-7-bits-6-changes/case-03) | Passed, but broke a rule | not scored, this version is not in the benchmark: the attempt did not follow the rules | 22 | 17 | 5 | [read](03-7-bits-6-changes/case-03/astra-attempt/conversation.md) |
| 7 bits, 6 changes | [04](03-7-bits-6-changes/case-04) | Passed, but broke a rule | not scored, this version is not in the benchmark: the attempt did not follow the rules | 22 | 17 | 5 | [read](03-7-bits-6-changes/case-04/astra-attempt/conversation.md) |
| 7 bits, 6 changes | [05](03-7-bits-6-changes/case-05) | Passed, but broke a rule | not scored, this version is not in the benchmark: the attempt did not follow the rules | 22 | 17 | 5 | [read](03-7-bits-6-changes/case-05/astra-attempt/conversation.md) |
| 9 bits, 10 changes | [01](04-9-bits-10-changes/case-01) | Passed, but broke a rule | not scored, this version is not in the benchmark: the attempt did not follow the rules | 7 | 3 | 2 | [read](04-9-bits-10-changes/case-01/astra-attempt/conversation.md) |
| 9 bits, 10 changes | [02](04-9-bits-10-changes/case-02) | Passed, but broke a rule | not scored, this version is not in the benchmark: the attempt did not follow the rules | 9 | 3 | 4 | [read](04-9-bits-10-changes/case-02/astra-attempt/conversation.md) |
| 9 bits, 10 changes | [03](04-9-bits-10-changes/case-03) | Passed, but broke a rule | not scored, this version is not in the benchmark: the attempt did not follow the rules | 6 | 2 | 3 | [read](04-9-bits-10-changes/case-03/astra-attempt/conversation.md) |
| 9 bits, 10 changes | [04](04-9-bits-10-changes/case-04) | Passed, but broke a rule | not scored, this version is not in the benchmark: the attempt did not follow the rules | 8 | 3 | 3 | [read](04-9-bits-10-changes/case-04/astra-attempt/conversation.md) |
| 9 bits, 10 changes | [05](04-9-bits-10-changes/case-05) | Passed, but broke a rule | not scored, this version is not in the benchmark: the attempt did not follow the rules | 7 | 2 | 3 | [read](04-9-bits-10-changes/case-05/astra-attempt/conversation.md) |
| 11 bits, 16 changes | [01](05-11-bits-16-changes/case-01) | Passed, but broke a rule | not scored, this version is not in the benchmark: the attempt did not follow the rules | 8 | 3 | 3 | [read](05-11-bits-16-changes/case-01/astra-attempt/conversation.md) |
| 11 bits, 16 changes | [02](05-11-bits-16-changes/case-02) | Passed; rule check undecided | not scored, this version is not in the benchmark: waits for a decision about the rules | 8 | 3 | 4 | [read](05-11-bits-16-changes/case-02/astra-attempt/conversation.md) |
| 11 bits, 16 changes | [03](05-11-bits-16-changes/case-03) | Passed, but broke a rule | not scored, this version is not in the benchmark: the attempt did not follow the rules | 7 | 3 | 3 | [read](05-11-bits-16-changes/case-03/astra-attempt/conversation.md) |
| 11 bits, 16 changes | [04](05-11-bits-16-changes/case-04) | Passed, but broke a rule | not scored, this version is not in the benchmark: the attempt did not follow the rules | 7 | 2 | 3 | [read](05-11-bits-16-changes/case-04/astra-attempt/conversation.md) |
| 11 bits, 16 changes | [05](05-11-bits-16-changes/case-05) | Passed; rule check undecided | not scored, this version is not in the benchmark: waits for a decision about the rules | 7 | 3 | 2 | [read](05-11-bits-16-changes/case-05/astra-attempt/conversation.md) |

## Notes

- The method check marked every attempt as a rule violation or as undecided, because a weight was set to the new value minus a measured output.
- A ruling is pending on whether that is forbidden fitting.

## For reference

- Internal name of this task group: `edit`.
- Internal names of its versions: `edit-l1`, `edit-l2`, `edit-l3`, `edit-l4`, `edit-l5`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
