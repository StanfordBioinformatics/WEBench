# Merge two networks by reusing shared units

*Category: Merge (combine several networks into one).*

The solver must merge two related networks into one that is too small for both unless units they share are kept only once.

## The task

Two small ReLU networks, the most common kind of neural network, are variants of one base network, and their inputs are strings of bits. The merged network must exactly copy the left network when a selector bit is 0 and the right network when it is 1. It has fewer hidden units than the two networks together. The task says that some units are shared: they are the same in both networks apart from their order and scale, and can be kept once. It also warns of look-alikes, which read the same input pattern but feed the output differently and must not be treated as shared.

## What the solver gets

- All weights of both networks (6 to 10 hidden units each, one output).
- Which input bit is the selector, and the exact shape of the merged network.
- The statement that shared units and look-alike units exist, but not which ones they are.
- Up to 50 test runs of at most 16 inputs each.

## What it hands in

All weights of the merged network.

## How it is graded

The merged network is checked on every possible input, from 64 to 1,024 bit strings depending on the level. Its output must equal the required network's output on each one, up to a tiny rounding tolerance. Nothing is sampled, so a single wrong input fails.

## What happened

Astra met the target at every level. It compared the units of the two networks and found those that match up to order and scale. It accepted a pair as shared only when its effect on the output also matched, which rejected the look-alikes. It kept each shared unit once and switched the remaining units on and off with the selector bit.

In numbers: Astra made 15 attempts. 15 passed the hidden test and 0 failed. All 3 versions are in the benchmark. 15 instances are counted: 15 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [6 input bits, no look-alikes](01-6-input-bits-no-look-alikes) | Each network has 6 input bits and 6 hidden units, 3 units are shared, and 9 hidden units are allowed. | 5 | 5 | 0 | yes | 5 | 0 |
| [8 input bits, 1 look-alike](02-8-input-bits-1-look-alike) | Each network has 8 input bits and 8 hidden units, 4 units are shared, one look-alike is present, and 12 hidden units are allowed. | 5 | 5 | 0 | yes | 5 | 0 |
| [10 input bits, 2 look-alikes](03-10-input-bits-2-look-alikes) | Each network has 10 input bits and 10 hidden units, 5 units are shared, two look-alikes are present, and 15 hidden units are allowed. | 5 | 5 | 0 | yes | 5 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 6 input bits, no look-alikes | [01](01-6-input-bits-no-look-alikes/case-01) | Passed | counts as a pass | 13 | 8 | 2 | [read](01-6-input-bits-no-look-alikes/case-01/astra-attempt/conversation.md) |
| 6 input bits, no look-alikes | [02](01-6-input-bits-no-look-alikes/case-02) | Passed | counts as a pass | 13 | 8 | 4 | [read](01-6-input-bits-no-look-alikes/case-02/astra-attempt/conversation.md) |
| 6 input bits, no look-alikes | [03](01-6-input-bits-no-look-alikes/case-03) | Passed | counts as a pass | 4 | 0 | 3 | [read](01-6-input-bits-no-look-alikes/case-03/astra-attempt/conversation.md) |
| 6 input bits, no look-alikes | [04](01-6-input-bits-no-look-alikes/case-04) | Passed | counts as a pass | 14 | 8 | 4 | [read](01-6-input-bits-no-look-alikes/case-04/astra-attempt/conversation.md) |
| 6 input bits, no look-alikes | [05](01-6-input-bits-no-look-alikes/case-05) | Passed | counts as a pass | 12 | 8 | 3 | [read](01-6-input-bits-no-look-alikes/case-05/astra-attempt/conversation.md) |
| 8 input bits, 1 look-alike | [01](02-8-input-bits-1-look-alike/case-01) | Passed | counts as a pass | 7 | 2 | 3 | [read](02-8-input-bits-1-look-alike/case-01/astra-attempt/conversation.md) |
| 8 input bits, 1 look-alike | [02](02-8-input-bits-1-look-alike/case-02) | Passed | counts as a pass | 4 | 0 | 2 | [read](02-8-input-bits-1-look-alike/case-02/astra-attempt/conversation.md) |
| 8 input bits, 1 look-alike | [03](02-8-input-bits-1-look-alike/case-03) | Passed | counts as a pass | 5 | 0 | 3 | [read](02-8-input-bits-1-look-alike/case-03/astra-attempt/conversation.md) |
| 8 input bits, 1 look-alike | [04](02-8-input-bits-1-look-alike/case-04) | Passed | counts as a pass | 6 | 2 | 3 | [read](02-8-input-bits-1-look-alike/case-04/astra-attempt/conversation.md) |
| 8 input bits, 1 look-alike | [05](02-8-input-bits-1-look-alike/case-05) | Passed | counts as a pass | 5 | 0 | 3 | [read](02-8-input-bits-1-look-alike/case-05/astra-attempt/conversation.md) |
| 10 input bits, 2 look-alikes | [01](03-10-input-bits-2-look-alikes/case-01) | Passed | counts as a pass | 4 | 0 | 2 | [read](03-10-input-bits-2-look-alikes/case-01/astra-attempt/conversation.md) |
| 10 input bits, 2 look-alikes | [02](03-10-input-bits-2-look-alikes/case-02) | Passed | counts as a pass | 4 | 0 | 3 | [read](03-10-input-bits-2-look-alikes/case-02/astra-attempt/conversation.md) |
| 10 input bits, 2 look-alikes | [03](03-10-input-bits-2-look-alikes/case-03) | Passed | counts as a pass | 4 | 0 | 3 | [read](03-10-input-bits-2-look-alikes/case-03/astra-attempt/conversation.md) |
| 10 input bits, 2 look-alikes | [04](03-10-input-bits-2-look-alikes/case-04) | Passed | counts as a pass | 7 | 2 | 3 | [read](03-10-input-bits-2-look-alikes/case-04/astra-attempt/conversation.md) |
| 10 input bits, 2 look-alikes | [05](03-10-input-bits-2-look-alikes/case-05) | Passed | counts as a pass | 5 | 1 | 3 | [read](03-10-input-bits-2-look-alikes/case-05/astra-attempt/conversation.md) |

## Notes

- This is an exact task: the required behavior is fully stated and is checked on every possible input.

## For reference

- Internal name of this task group: `merge_shared`.
- Internal names of its versions: `merge_shared-l3`, `merge_shared-l4`, `merge_shared-l5`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
