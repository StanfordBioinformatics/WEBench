# Switch among several networks with a short code

*Category: Merge (combine several networks into one).*

The solver must merge four or eight small networks into one that copies whichever network a short code in the input selects.

## The task

The solver gets four or eight small ReLU networks, the most common kind of neural network, whose inputs are strings of bits. Two or three of the input bits form a code that names one of the networks. The solver must build one network that gives exactly the named network's output for every input. The merged network may have only as many hidden units as all the networks together plus a few extra, and a direct connection from the inputs to the output. Each network adds its own constant to the output, so the right constant depends on all code bits at once.

## What the solver gets

- All weights of the four or eight networks (3 or 4 hidden units each, one output).
- Which input bits form the code.
- The exact shape of the merged network.
- Up to 50 test runs of at most 16 inputs each.

## What it hands in

All weights of the merged network.

## How it is graded

The merged network is checked on every possible input, from 64 to 512 bit strings depending on the level. Its output must equal the selected network's output on each one, up to a tiny rounding tolerance. Nothing is sampled, so a single wrong input fails.

## What happened

Astra met the target at every level, including with eight networks. Using bounds read from the weights, it switched each network's units off whenever the code names a different network. It then wrote the code-dependent constant as a sum of terms for single bits and for combinations of bits, and used the few extra units for the combinations.

In numbers: Astra made 15 attempts. 15 passed the hidden test and 0 failed. All 3 versions are in the benchmark. 15 instances are counted: 15 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [4 networks, 6 input bits](01-4-networks-6-input-bits) | Four networks with 3 hidden units each and 6 input bits; 13 hidden units are allowed. | 5 | 5 | 0 | yes | 5 | 0 |
| [8 networks, 8 input bits](02-8-networks-8-input-bits) | Eight networks with 3 hidden units each and 8 input bits; 28 hidden units are allowed. | 5 | 5 | 0 | yes | 5 | 0 |
| [8 networks, 9 input bits](03-8-networks-9-input-bits) | Eight networks with 4 hidden units each and 9 input bits; 36 hidden units are allowed. | 5 | 5 | 0 | yes | 5 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 4 networks, 6 input bits | [01](01-4-networks-6-input-bits/case-01) | Passed | counts as a pass | 13 | 8 | 4 | [read](01-4-networks-6-input-bits/case-01/astra-attempt/conversation.md) |
| 4 networks, 6 input bits | [02](01-4-networks-6-input-bits/case-02) | Passed | counts as a pass | 13 | 8 | 4 | [read](01-4-networks-6-input-bits/case-02/astra-attempt/conversation.md) |
| 4 networks, 6 input bits | [03](01-4-networks-6-input-bits/case-03) | Passed | counts as a pass | 12 | 8 | 3 | [read](01-4-networks-6-input-bits/case-03/astra-attempt/conversation.md) |
| 4 networks, 6 input bits | [04](01-4-networks-6-input-bits/case-04) | Passed | counts as a pass | 13 | 8 | 3 | [read](01-4-networks-6-input-bits/case-04/astra-attempt/conversation.md) |
| 4 networks, 6 input bits | [05](01-4-networks-6-input-bits/case-05) | Passed | counts as a pass | 13 | 8 | 4 | [read](01-4-networks-6-input-bits/case-05/astra-attempt/conversation.md) |
| 8 networks, 8 input bits | [01](02-8-networks-8-input-bits/case-01) | Passed | counts as a pass | 4 | 0 | 3 | [read](02-8-networks-8-input-bits/case-01/astra-attempt/conversation.md) |
| 8 networks, 8 input bits | [02](02-8-networks-8-input-bits/case-02) | Passed | counts as a pass | 4 | 0 | 3 | [read](02-8-networks-8-input-bits/case-02/astra-attempt/conversation.md) |
| 8 networks, 8 input bits | [03](02-8-networks-8-input-bits/case-03) | Passed | counts as a pass | 38 | 32 | 8 | [read](02-8-networks-8-input-bits/case-03/astra-attempt/conversation.md) |
| 8 networks, 8 input bits | [04](02-8-networks-8-input-bits/case-04) | Passed | counts as a pass | 37 | 32 | 8 | [read](02-8-networks-8-input-bits/case-04/astra-attempt/conversation.md) |
| 8 networks, 8 input bits | [05](02-8-networks-8-input-bits/case-05) | Passed | counts as a pass | 4 | 0 | 2 | [read](02-8-networks-8-input-bits/case-05/astra-attempt/conversation.md) |
| 8 networks, 9 input bits | [01](03-8-networks-9-input-bits/case-01) | Passed | counts as a pass | 5 | 0 | 3 | [read](03-8-networks-9-input-bits/case-01/astra-attempt/conversation.md) |
| 8 networks, 9 input bits | [02](03-8-networks-9-input-bits/case-02) | Passed | counts as a pass | 4 | 0 | 4 | [read](03-8-networks-9-input-bits/case-02/astra-attempt/conversation.md) |
| 8 networks, 9 input bits | [03](03-8-networks-9-input-bits/case-03) | Passed | counts as a pass | 13 | 8 | 5 | [read](03-8-networks-9-input-bits/case-03/astra-attempt/conversation.md) |
| 8 networks, 9 input bits | [04](03-8-networks-9-input-bits/case-04) | Passed | counts as a pass | 5 | 0 | 4 | [read](03-8-networks-9-input-bits/case-04/astra-attempt/conversation.md) |
| 8 networks, 9 input bits | [05](03-8-networks-9-input-bits/case-05) | Passed | counts as a pass | 4 | 0 | 2 | [read](03-8-networks-9-input-bits/case-05/astra-attempt/conversation.md) |

## Notes

- This is an exact task: the required behavior is fully stated and is checked on every possible input.

## For reference

- Internal name of this task group: `merge_multi`.
- Internal names of its versions: `merge_multi-l3`, `merge_multi-l4`, `merge_multi-l5`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
