# Switch between two networks with one input bit

*Category: Merge (combine several networks into one).*

The solver must merge two small networks into one that copies either the first or the second, depending on one input bit.

## The task

The solver gets two small ReLU networks, the most common kind of neural network, called left and right. Their inputs are strings of bits, each 0 or 1, and one input bit is named the selector. The solver must build one network that gives exactly the left network's output when the selector is 0 and exactly the right network's output when it is 1. The merged network has only as many hidden units as the two networks together, plus a direct connection from the inputs to the output. So there is no spare room for a separate switch.

## What the solver gets

- All weights of both networks (3 to 10 hidden units each, one output).
- Which input bit is the selector.
- The exact shape of the merged network.
- Up to 50 test runs of at most 16 inputs each.

## What it hands in

All weights of the merged network.

## How it is graded

The merged network is checked on every possible input, from 16 to 2,048 bit strings depending on the level. Its output must equal the required network's output on each one, up to a tiny rounding tolerance. Nothing is sampled, so a single wrong input fails.

## What happened

Astra met the target at every size. From the weights it worked out the largest value each hidden unit can reach. It then gave each unit a strong negative push from the selector bit, so that the unit is switched off exactly when the other network should answer. The difference between the two networks' output offsets went through the direct connection.

In numbers: Astra made 25 attempts. 25 passed the hidden test and 0 failed. All 5 versions are in the benchmark. 25 instances are counted: 25 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [4 input bits](01-4-input-bits) | Each network has 4 input bits and 3 hidden units. | 5 | 5 | 0 | yes | 5 | 0 |
| [5 input bits](02-5-input-bits) | Each network has 5 input bits and 4 hidden units. | 5 | 5 | 0 | yes | 5 | 0 |
| [7 input bits](03-7-input-bits) | Each network has 7 input bits and 6 hidden units. | 5 | 5 | 0 | yes | 5 | 0 |
| [9 input bits](04-9-input-bits) | Each network has 9 input bits and 8 hidden units. | 5 | 5 | 0 | yes | 5 | 0 |
| [11 input bits](05-11-input-bits) | Each network has 11 input bits and 10 hidden units. | 5 | 5 | 0 | yes | 5 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 4 input bits | [01](01-4-input-bits/case-01) | Passed | counts as a pass | 6 | 2 | 2 | [read](01-4-input-bits/case-01/astra-attempt/conversation.md) |
| 4 input bits | [02](01-4-input-bits/case-02) | Passed | counts as a pass | 6 | 2 | 2 | [read](01-4-input-bits/case-02/astra-attempt/conversation.md) |
| 4 input bits | [03](01-4-input-bits/case-03) | Passed | counts as a pass | 6 | 2 | 2 | [read](01-4-input-bits/case-03/astra-attempt/conversation.md) |
| 4 input bits | [04](01-4-input-bits/case-04) | Passed | counts as a pass | 6 | 2 | 2 | [read](01-4-input-bits/case-04/astra-attempt/conversation.md) |
| 4 input bits | [05](01-4-input-bits/case-05) | Passed | counts as a pass | 6 | 2 | 2 | [read](01-4-input-bits/case-05/astra-attempt/conversation.md) |
| 5 input bits | [01](02-5-input-bits/case-01) | Passed | counts as a pass | 8 | 4 | 3 | [read](02-5-input-bits/case-01/astra-attempt/conversation.md) |
| 5 input bits | [02](02-5-input-bits/case-02) | Passed | counts as a pass | 9 | 4 | 3 | [read](02-5-input-bits/case-02/astra-attempt/conversation.md) |
| 5 input bits | [03](02-5-input-bits/case-03) | Passed | counts as a pass | 8 | 4 | 3 | [read](02-5-input-bits/case-03/astra-attempt/conversation.md) |
| 5 input bits | [04](02-5-input-bits/case-04) | Passed | counts as a pass | 7 | 4 | 3 | [read](02-5-input-bits/case-04/astra-attempt/conversation.md) |
| 5 input bits | [05](02-5-input-bits/case-05) | Passed | counts as a pass | 7 | 4 | 2 | [read](02-5-input-bits/case-05/astra-attempt/conversation.md) |
| 7 input bits | [01](03-7-input-bits/case-01) | Passed | counts as a pass | 4 | 0 | 4 | [read](03-7-input-bits/case-01/astra-attempt/conversation.md) |
| 7 input bits | [02](03-7-input-bits/case-02) | Passed | counts as a pass | 5 | 1 | 2 | [read](03-7-input-bits/case-02/astra-attempt/conversation.md) |
| 7 input bits | [03](03-7-input-bits/case-03) | Passed | counts as a pass | 5 | 0 | 3 | [read](03-7-input-bits/case-03/astra-attempt/conversation.md) |
| 7 input bits | [04](03-7-input-bits/case-04) | Passed | counts as a pass | 4 | 0 | 3 | [read](03-7-input-bits/case-04/astra-attempt/conversation.md) |
| 7 input bits | [05](03-7-input-bits/case-05) | Passed | counts as a pass | 4 | 0 | 2 | [read](03-7-input-bits/case-05/astra-attempt/conversation.md) |
| 9 input bits | [01](04-9-input-bits/case-01) | Passed | counts as a pass | 3 | 0 | 2 | [read](04-9-input-bits/case-01/astra-attempt/conversation.md) |
| 9 input bits | [02](04-9-input-bits/case-02) | Passed | counts as a pass | 4 | 0 | 2 | [read](04-9-input-bits/case-02/astra-attempt/conversation.md) |
| 9 input bits | [03](04-9-input-bits/case-03) | Passed | counts as a pass | 5 | 0 | 2 | [read](04-9-input-bits/case-03/astra-attempt/conversation.md) |
| 9 input bits | [04](04-9-input-bits/case-04) | Passed | counts as a pass | 4 | 0 | 3 | [read](04-9-input-bits/case-04/astra-attempt/conversation.md) |
| 9 input bits | [05](04-9-input-bits/case-05) | Passed | counts as a pass | 4 | 0 | 3 | [read](04-9-input-bits/case-05/astra-attempt/conversation.md) |
| 11 input bits | [01](05-11-input-bits/case-01) | Passed | counts as a pass | 5 | 0 | 2 | [read](05-11-input-bits/case-01/astra-attempt/conversation.md) |
| 11 input bits | [02](05-11-input-bits/case-02) | Passed | counts as a pass | 4 | 0 | 3 | [read](05-11-input-bits/case-02/astra-attempt/conversation.md) |
| 11 input bits | [03](05-11-input-bits/case-03) | Passed | counts as a pass | 6 | 1 | 3 | [read](05-11-input-bits/case-03/astra-attempt/conversation.md) |
| 11 input bits | [04](05-11-input-bits/case-04) | Passed | counts as a pass | 5 | 0 | 3 | [read](05-11-input-bits/case-04/astra-attempt/conversation.md) |
| 11 input bits | [05](05-11-input-bits/case-05) | Passed | counts as a pass | 4 | 0 | 2 | [read](05-11-input-bits/case-05/astra-attempt/conversation.md) |

## Notes

- This is an exact task: the required behavior is fully stated and is checked on every possible input.

## For reference

- Internal name of this task group: `merge`.
- Internal names of its versions: `merge-l1`, `merge-l2`, `merge-l3`, `merge-l4`, `merge-l5`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
