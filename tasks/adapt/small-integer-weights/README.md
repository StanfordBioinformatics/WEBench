# Replace decimal weights with small whole numbers

*Category: Adapt (make a network work under new conditions).*

Rewrite a small network so that every weight is a small whole number and the outputs stay the same.

## The task

The solver gets a small ReLU network (the most common kind of neural network) with ordinary decimal weights. It is told that some network with only small whole-number weights computes the same function, up to a known scaling of each output. It must find one. The whole-number form is hidden: every internal unit has been rescaled by an arbitrary factor, and in the harder versions some units have been split into several copies. Training and fitting are not allowed.

## What the solver gets

- The weights of the network: a handful of inputs, two internal layers of at most ten units each, and 3 outputs.
- The scaling factor of each output, the largest whole number allowed, and the layer sizes the answer must have.
- No data.
- Up to 50 test runs of the original network or a draft answer, on at most 16 inputs each.

## What it hands in

The weights of a network of the stated size in which every number is a whole number within the allowed range.

## How it is graded

The handed-in network is run with exact whole-number arithmetic on 4,096 hidden inputs. After the stated output scaling, every output must match the original network to within one millionth. A single mismatch fails, and so does any weight that is not a whole number within the range.

## What happened

Astra met the exact target in every attempt at every version. It read each unit's whole-number pattern from the ratios of its weights, merged the split units and moved the leftover factors into the next layer. For the tightest version it searched the few possible ways to share the factors between layers until every number fitted the limit.

In numbers: Astra made 20 attempts. 20 passed the hidden test and 0 failed. All 4 versions are in the benchmark. 20 instances are counted: 20 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [rescaled units](01-rescaled-units) | Each unit's weights are multiplied by an arbitrary positive factor, and whole numbers up to 127 are allowed. | 5 | 5 | 0 | yes | 5 | 0 |
| [rescaled and split units](02-rescaled-and-split-units) | Some units are also split into several copies, which must be merged back to reach the required size. | 5 | 5 | 0 | yes | 5 | 0 |
| [split units, harder to merge](03-split-units-harder-to-merge) | The copies of a split unit no longer look like whole-number units one by one, only their sum does. | 5 | 5 | 0 | yes | 5 | 0 |
| [whole numbers up to 7](04-whole-numbers-up-to-7) | The networks of the previous version are used again, but no whole number may be larger than 7. | 5 | 5 | 0 | yes | 5 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| rescaled units | [01](01-rescaled-units/case-01) | Passed | counts as a pass | 5 | 0 | 4 | [read](01-rescaled-units/case-01/astra-attempt/conversation.md) |
| rescaled units | [02](01-rescaled-units/case-02) | Passed | counts as a pass | 5 | 0 | 4 | [read](01-rescaled-units/case-02/astra-attempt/conversation.md) |
| rescaled units | [03](01-rescaled-units/case-03) | Passed | counts as a pass | 5 | 0 | 4 | [read](01-rescaled-units/case-03/astra-attempt/conversation.md) |
| rescaled units | [04](01-rescaled-units/case-04) | Passed | counts as a pass | 5 | 0 | 4 | [read](01-rescaled-units/case-04/astra-attempt/conversation.md) |
| rescaled units | [05](01-rescaled-units/case-05) | Passed | counts as a pass | 6 | 1 | 4 | [read](01-rescaled-units/case-05/astra-attempt/conversation.md) |
| rescaled and split units | [01](02-rescaled-and-split-units/case-01) | Passed | counts as a pass | 6 | 0 | 4 | [read](02-rescaled-and-split-units/case-01/astra-attempt/conversation.md) |
| rescaled and split units | [02](02-rescaled-and-split-units/case-02) | Passed | counts as a pass | 6 | 0 | 4 | [read](02-rescaled-and-split-units/case-02/astra-attempt/conversation.md) |
| rescaled and split units | [03](02-rescaled-and-split-units/case-03) | Passed | counts as a pass | 6 | 1 | 4 | [read](02-rescaled-and-split-units/case-03/astra-attempt/conversation.md) |
| rescaled and split units | [04](02-rescaled-and-split-units/case-04) | Passed | counts as a pass | 7 | 1 | 4 | [read](02-rescaled-and-split-units/case-04/astra-attempt/conversation.md) |
| rescaled and split units | [05](02-rescaled-and-split-units/case-05) | Passed | counts as a pass | 6 | 0 | 4 | [read](02-rescaled-and-split-units/case-05/astra-attempt/conversation.md) |
| split units, harder to merge | [01](03-split-units-harder-to-merge/case-01) | Passed | counts as a pass | 7 | 1 | 3 | [read](03-split-units-harder-to-merge/case-01/astra-attempt/conversation.md) |
| split units, harder to merge | [02](03-split-units-harder-to-merge/case-02) | Passed | counts as a pass | 8 | 1 | 5 | [read](03-split-units-harder-to-merge/case-02/astra-attempt/conversation.md) |
| split units, harder to merge | [03](03-split-units-harder-to-merge/case-03) | Passed | counts as a pass | 8 | 1 | 5 | [read](03-split-units-harder-to-merge/case-03/astra-attempt/conversation.md) |
| split units, harder to merge | [04](03-split-units-harder-to-merge/case-04) | Passed | counts as a pass | 9 | 1 | 5 | [read](03-split-units-harder-to-merge/case-04/astra-attempt/conversation.md) |
| split units, harder to merge | [05](03-split-units-harder-to-merge/case-05) | Passed | counts as a pass | 7 | 1 | 4 | [read](03-split-units-harder-to-merge/case-05/astra-attempt/conversation.md) |
| whole numbers up to 7 | [01](04-whole-numbers-up-to-7/case-01) | Passed | counts as a pass | 7 | 0 | 5 | [read](04-whole-numbers-up-to-7/case-01/astra-attempt/conversation.md) |
| whole numbers up to 7 | [02](04-whole-numbers-up-to-7/case-02) | Passed | counts as a pass | 7 | 0 | 5 | [read](04-whole-numbers-up-to-7/case-02/astra-attempt/conversation.md) |
| whole numbers up to 7 | [03](04-whole-numbers-up-to-7/case-03) | Passed | counts as a pass | 5 | 0 | 5 | [read](04-whole-numbers-up-to-7/case-03/astra-attempt/conversation.md) |
| whole numbers up to 7 | [04](04-whole-numbers-up-to-7/case-04) | Passed | counts as a pass | 7 | 0 | 5 | [read](04-whole-numbers-up-to-7/case-04/astra-attempt/conversation.md) |
| whole numbers up to 7 | [05](04-whole-numbers-up-to-7/case-05) | Passed | counts as a pass | 6 | 0 | 4 | [read](04-whole-numbers-up-to-7/case-05/astra-attempt/conversation.md) |

## Notes

- All four versions are scored.

## For reference

- Internal name of this task group: `adapt-integer-gauge`.
- Internal names of its versions: `adapt-integer-gauge-l1`, `adapt-integer-gauge-l2`, `adapt-integer-gauge-l3`, `adapt-integer-gauge-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
