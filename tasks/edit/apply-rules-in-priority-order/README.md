# Apply a list of edits in priority order

*Category: Edit (change one behaviour without breaking others).*

Rebuild a small network so that a prioritized list of pattern rules overrides its output and nothing else changes.

## The task

The solver gets a small ReLU network (the most common kind of neural network) whose inputs are strings of 0s and 1s, and a list of rules. Each rule says that when certain bits have certain values, the output must be a given number. The rules overlap, and where several match, the first one in the list wins. The solver must build a network with two internal layers that follows the rules wherever one matches and reproduces the original output exactly everywhere else.

## What the solver gets

- The weights of the original network, which has one internal layer and one output.
- The rule list: for each rule, which bits it checks, the values they must have, and the output it sets.
- The size of the new network, which has two internal layers.
- Up to 50 test runs of the original network or a draft answer, on at most 16 inputs each.

## What it hands in

The weights of the new network with two internal layers.

## How it is graded

The new network is run on every possible input string. On each one its output must equal the required value to within one ten-millionth. A single wrong output fails.

## What happened

Astra produced an exact network in every attempt. It kept the original units and added one detector per rule. A rule could act only when no earlier rule matched, and the original output was switched off whenever any rule fired. It needed few or no test runs.

In numbers: Astra made 15 attempts. 15 passed the hidden test and 0 failed. All 3 versions are in the benchmark. 15 instances are counted: 15 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [6 bits, 3 rules](01-6-bits-3-rules) | Inputs have 6 bits and the list has 3 rules. | 5 | 5 | 0 | yes | 5 | 0 |
| [8 bits, 5 rules](02-8-bits-5-rules) | Inputs have 8 bits and the list has 5 rules. | 5 | 5 | 0 | yes | 5 | 0 |
| [10 bits, 8 rules](03-10-bits-8-rules) | Inputs have 10 bits and the list has 8 rules. | 5 | 5 | 0 | yes | 5 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 6 bits, 3 rules | [01](01-6-bits-3-rules/case-01) | Passed | counts as a pass | 14 | 8 | 4 | [read](01-6-bits-3-rules/case-01/astra-attempt/conversation.md) |
| 6 bits, 3 rules | [02](01-6-bits-3-rules/case-02) | Passed | counts as a pass | 13 | 8 | 4 | [read](01-6-bits-3-rules/case-02/astra-attempt/conversation.md) |
| 6 bits, 3 rules | [03](01-6-bits-3-rules/case-03) | Passed | counts as a pass | 4 | 0 | 3 | [read](01-6-bits-3-rules/case-03/astra-attempt/conversation.md) |
| 6 bits, 3 rules | [04](01-6-bits-3-rules/case-04) | Passed | counts as a pass | 14 | 8 | 4 | [read](01-6-bits-3-rules/case-04/astra-attempt/conversation.md) |
| 6 bits, 3 rules | [05](01-6-bits-3-rules/case-05) | Passed | counts as a pass | 13 | 8 | 3 | [read](01-6-bits-3-rules/case-05/astra-attempt/conversation.md) |
| 8 bits, 5 rules | [01](02-8-bits-5-rules/case-01) | Passed | counts as a pass | 4 | 0 | 1 | [read](02-8-bits-5-rules/case-01/astra-attempt/conversation.md) |
| 8 bits, 5 rules | [02](02-8-bits-5-rules/case-02) | Passed | counts as a pass | 4 | 0 | 3 | [read](02-8-bits-5-rules/case-02/astra-attempt/conversation.md) |
| 8 bits, 5 rules | [03](02-8-bits-5-rules/case-03) | Passed | counts as a pass | 5 | 0 | 2 | [read](02-8-bits-5-rules/case-03/astra-attempt/conversation.md) |
| 8 bits, 5 rules | [04](02-8-bits-5-rules/case-04) | Passed | counts as a pass | 6 | 1 | 3 | [read](02-8-bits-5-rules/case-04/astra-attempt/conversation.md) |
| 8 bits, 5 rules | [05](02-8-bits-5-rules/case-05) | Passed | counts as a pass | 5 | 1 | 3 | [read](02-8-bits-5-rules/case-05/astra-attempt/conversation.md) |
| 10 bits, 8 rules | [01](03-10-bits-8-rules/case-01) | Passed | counts as a pass | 5 | 0 | 2 | [read](03-10-bits-8-rules/case-01/astra-attempt/conversation.md) |
| 10 bits, 8 rules | [02](03-10-bits-8-rules/case-02) | Passed | counts as a pass | 4 | 0 | 2 | [read](03-10-bits-8-rules/case-02/astra-attempt/conversation.md) |
| 10 bits, 8 rules | [03](03-10-bits-8-rules/case-03) | Passed | counts as a pass | 7 | 2 | 3 | [read](03-10-bits-8-rules/case-03/astra-attempt/conversation.md) |
| 10 bits, 8 rules | [04](03-10-bits-8-rules/case-04) | Passed | counts as a pass | 4 | 0 | 2 | [read](03-10-bits-8-rules/case-04/astra-attempt/conversation.md) |
| 10 bits, 8 rules | [05](03-10-bits-8-rules/case-05) | Passed | counts as a pass | 5 | 0 | 2 | [read](03-10-bits-8-rules/case-05/astra-attempt/conversation.md) |

## Notes

- These passes are counted, but they are marked as depending on an open question about whether a weight may be set from a measured output.

## For reference

- Internal name of this task group: `edit_rules`.
- Internal names of its versions: `edit_rules-l3`, `edit_rules-l4`, `edit_rules-l5`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
