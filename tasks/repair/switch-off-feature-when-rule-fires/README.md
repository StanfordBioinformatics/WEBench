# Turn off one feature when a rule fires

*Category: Repair (fix a damaged network).*

Rebuild a small network so that one chosen internal feature is switched off on exactly the inputs that satisfy a stated rule.

## The task

The solver gets a small ReLU network (the most common kind of neural network) with two internal layers, whose inputs are strings of 0s and 1s. It is told to silence one chosen internal feature, but only on inputs that satisfy a rule. The rule is built from several yes-or-no tests on the network's own internal signals, and it fires when an odd number of the tests say yes. On all other inputs the output must stay exactly as it was. The solver must build a deeper network that does this exactly on every possible input.

## What the solver gets

- The weights of the original network, which has two internal layers and two outputs.
- The tests that make up the rule (each compares a weighted sum of internal signals with a threshold) and which feature to silence.
- The required shape of the new network, which has five internal layers.
- Up to 50 test runs of the original network or a draft answer, on at most 16 inputs each; a run of the original also returns its internal signals.

## What it hands in

The weights of the new network with five internal layers.

## How it is graded

The new network is run on every possible input string, up to 65,536 of them. On each one its outputs must equal the required values to within one ten-millionth. A single wrong output fails.

## What happened

Astra produced an exact network in every attempt. It kept the original layers and added units that turn each test into a clean 0 or 1. Further units count the true tests and work out whether the count is odd. It used that signal to push the chosen feature to zero, after bounding the feature's size by calculation so that the switch-off is guaranteed. It needed at most two test runs.

In numbers: Astra made 25 attempts. 25 passed the hidden test and 0 failed. All 5 versions are in the benchmark. 25 instances are counted: 25 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [10 bits, 2 tests](01-10-bits-2-tests) | Inputs have 10 bits and the rule combines 2 tests. | 5 | 5 | 0 | yes | 5 | 0 |
| [16 bits, 3 tests](02-16-bits-3-tests) | Inputs have 16 bits, the network is larger and the rule combines 3 tests. | 5 | 5 | 0 | yes | 5 | 0 |
| [16 bits, 4 tests](03-16-bits-4-tests) | Inputs have 16 bits, the network is larger again and the rule combines 4 tests. | 5 | 5 | 0 | yes | 5 | 0 |
| [16 bits, 5 tests](04-16-bits-5-tests) | Inputs have 16 bits, the network is larger again and the rule combines 5 tests. | 5 | 5 | 0 | yes | 5 | 0 |
| [16 bits, 6 tests](05-16-bits-6-tests) | Inputs have 16 bits, the network is the largest and the rule combines 6 tests. | 5 | 5 | 0 | yes | 5 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 10 bits, 2 tests | [01](01-10-bits-2-tests/case-01) | Passed | counts as a pass | 6 | 1 | 3 | [read](01-10-bits-2-tests/case-01/astra-attempt/conversation.md) |
| 10 bits, 2 tests | [02](01-10-bits-2-tests/case-02) | Passed | counts as a pass | 7 | 2 | 3 | [read](01-10-bits-2-tests/case-02/astra-attempt/conversation.md) |
| 10 bits, 2 tests | [03](01-10-bits-2-tests/case-03) | Passed | counts as a pass | 4 | 0 | 3 | [read](01-10-bits-2-tests/case-03/astra-attempt/conversation.md) |
| 10 bits, 2 tests | [04](01-10-bits-2-tests/case-04) | Passed | counts as a pass | 8 | 2 | 4 | [read](01-10-bits-2-tests/case-04/astra-attempt/conversation.md) |
| 10 bits, 2 tests | [05](01-10-bits-2-tests/case-05) | Passed | counts as a pass | 8 | 2 | 3 | [read](01-10-bits-2-tests/case-05/astra-attempt/conversation.md) |
| 16 bits, 3 tests | [01](02-16-bits-3-tests/case-01) | Passed | counts as a pass | 5 | 0 | 3 | [read](02-16-bits-3-tests/case-01/astra-attempt/conversation.md) |
| 16 bits, 3 tests | [02](02-16-bits-3-tests/case-02) | Passed | counts as a pass | 7 | 2 | 5 | [read](02-16-bits-3-tests/case-02/astra-attempt/conversation.md) |
| 16 bits, 3 tests | [03](02-16-bits-3-tests/case-03) | Passed | counts as a pass | 7 | 2 | 5 | [read](02-16-bits-3-tests/case-03/astra-attempt/conversation.md) |
| 16 bits, 3 tests | [04](02-16-bits-3-tests/case-04) | Passed | counts as a pass | 7 | 2 | 4 | [read](02-16-bits-3-tests/case-04/astra-attempt/conversation.md) |
| 16 bits, 3 tests | [05](02-16-bits-3-tests/case-05) | Passed | counts as a pass | 5 | 0 | 4 | [read](02-16-bits-3-tests/case-05/astra-attempt/conversation.md) |
| 16 bits, 4 tests | [01](03-16-bits-4-tests/case-01) | Passed | counts as a pass | 9 | 2 | 5 | [read](03-16-bits-4-tests/case-01/astra-attempt/conversation.md) |
| 16 bits, 4 tests | [02](03-16-bits-4-tests/case-02) | Passed | counts as a pass | 8 | 2 | 4 | [read](03-16-bits-4-tests/case-02/astra-attempt/conversation.md) |
| 16 bits, 4 tests | [03](03-16-bits-4-tests/case-03) | Passed | counts as a pass | 7 | 2 | 4 | [read](03-16-bits-4-tests/case-03/astra-attempt/conversation.md) |
| 16 bits, 4 tests | [04](03-16-bits-4-tests/case-04) | Passed | counts as a pass | 7 | 2 | 3 | [read](03-16-bits-4-tests/case-04/astra-attempt/conversation.md) |
| 16 bits, 4 tests | [05](03-16-bits-4-tests/case-05) | Passed | counts as a pass | 4 | 0 | 4 | [read](03-16-bits-4-tests/case-05/astra-attempt/conversation.md) |
| 16 bits, 5 tests | [01](04-16-bits-5-tests/case-01) | Passed | counts as a pass | 4 | 0 | 2 | [read](04-16-bits-5-tests/case-01/astra-attempt/conversation.md) |
| 16 bits, 5 tests | [02](04-16-bits-5-tests/case-02) | Passed | counts as a pass | 4 | 0 | 4 | [read](04-16-bits-5-tests/case-02/astra-attempt/conversation.md) |
| 16 bits, 5 tests | [03](04-16-bits-5-tests/case-03) | Passed | counts as a pass | 8 | 2 | 4 | [read](04-16-bits-5-tests/case-03/astra-attempt/conversation.md) |
| 16 bits, 5 tests | [04](04-16-bits-5-tests/case-04) | Passed | counts as a pass | 8 | 2 | 5 | [read](04-16-bits-5-tests/case-04/astra-attempt/conversation.md) |
| 16 bits, 5 tests | [05](04-16-bits-5-tests/case-05) | Passed | counts as a pass | 8 | 2 | 4 | [read](04-16-bits-5-tests/case-05/astra-attempt/conversation.md) |
| 16 bits, 6 tests | [01](05-16-bits-6-tests/case-01) | Passed | counts as a pass | 7 | 2 | 4 | [read](05-16-bits-6-tests/case-01/astra-attempt/conversation.md) |
| 16 bits, 6 tests | [02](05-16-bits-6-tests/case-02) | Passed | counts as a pass | 4 | 0 | 4 | [read](05-16-bits-6-tests/case-02/astra-attempt/conversation.md) |
| 16 bits, 6 tests | [03](05-16-bits-6-tests/case-03) | Passed | counts as a pass | 7 | 2 | 4 | [read](05-16-bits-6-tests/case-03/astra-attempt/conversation.md) |
| 16 bits, 6 tests | [04](05-16-bits-6-tests/case-04) | Passed | counts as a pass | 7 | 2 | 3 | [read](05-16-bits-6-tests/case-04/astra-attempt/conversation.md) |
| 16 bits, 6 tests | [05](05-16-bits-6-tests/case-05) | Passed | counts as a pass | 8 | 2 | 5 | [read](05-16-bits-6-tests/case-05/astra-attempt/conversation.md) |

## Notes

- One attempt met the target but its method check is still undecided.

## For reference

- Internal name of this task group: `repair`.
- Internal names of its versions: `repair-l1`, `repair-l2`, `repair-l3`, `repair-l4`, `repair-l5`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
