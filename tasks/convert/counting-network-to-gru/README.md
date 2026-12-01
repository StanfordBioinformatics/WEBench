# Rewrite a hand-built sequence network as a GRU

*Category: Convert (rewrite a network in a different form).*

Write a GRU that reproduces the outputs of a hand-built recurrent ReLU network at every step of very long input sequences.

## The task

The solver gets a hand-built recurrent network, a network that reads a sequence step by step and keeps a memory. Inside it are a small state machine, two chained counters, a delay line and a few memory cells, but its units are shuffled and rescaled, so the parts are not labelled. The solver must write a GRU, a common kind of sequence network that uses gates to decide what to remember, that gives the same four outputs at every step. The match must hold over sequences of up to about a million steps, so even a tiny drift per step would add up and fail.

## What the solver gets

- All weights of the original network: 40 to 52 ReLU units, 3 inputs and 4 outputs.
- A short description of how it was built: the kinds of parts inside it, and that its units were then shuffled and rescaled.
- The rule that generates the test sequences: two inputs are random signs and the third is a random number between -1 and 1.
- The number of units the GRU must have (41 to 52) and the number of steps it will be tested on.
- Up to 50 test runs of the original or of its own candidates, each on at most 16 sequences of at most 4,096 steps. A run shows the outputs and the internal memory at every step.

## What it hands in

The weights of a GRU with the stated number of units and four outputs.

## How it is graded

The original and the GRU are run on 16 hidden sequences drawn by the stated rule. At every step and for each of the four outputs, the GRU must be within 0.0001 of the original. One step outside this tolerance fails the attempt.

## What happened

Astra passed every version, including the one with about a million steps. It read the structure from the weights, undid the rescaling and located the state machine, the counters, the delay line and the memory cells. It then wrote the GRU by hand, with gates pushed so hard that they are exactly open or exactly closed, so nothing leaks or drifts. It gave a written argument that the error cannot grow with the length. It could check short runs only, because one test run covers at most 4,096 steps.

In numbers: Astra made 40 attempts. 40 passed the hidden test and 0 failed. All 4 versions are in the benchmark. 40 instances are counted: 40 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [256 steps](01-256-steps) | The match is checked over sequences of 256 steps. | 10 | 10 | 0 | yes | 10 | 0 |
| [4,096 steps](02-4-096-steps) | Same networks and sequences, checked over 4,096 steps, the most one test run can cover. | 10 | 10 | 0 | yes | 10 | 0 |
| [65,536 steps](03-65-536-steps) | Same networks and sequences, checked over 65,536 steps, far more than one test run can cover. | 10 | 10 | 0 | yes | 10 | 0 |
| [1,048,576 steps](04-1-048-576-steps) | Same networks and sequences, checked over 1,048,576 steps. | 10 | 10 | 0 | yes | 10 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 256 steps | [01](01-256-steps/case-01) | Passed | counts as a pass | 11 | 3 | 8 | [read](01-256-steps/case-01/astra-attempt/conversation.md) |
| 256 steps | [02](01-256-steps/case-02) | Passed | counts as a pass | 11 | 3 | 10 | [read](01-256-steps/case-02/astra-attempt/conversation.md) |
| 256 steps | [03](01-256-steps/case-03) | Passed | counts as a pass | 9 | 1 | 10 | [read](01-256-steps/case-03/astra-attempt/conversation.md) |
| 256 steps | [04](01-256-steps/case-04) | Passed | counts as a pass | 9 | 2 | 10 | [read](01-256-steps/case-04/astra-attempt/conversation.md) |
| 256 steps | [05](01-256-steps/case-05) | Passed | counts as a pass | 12 | 3 | 12 | [read](01-256-steps/case-05/astra-attempt/conversation.md) |
| 256 steps | [06](01-256-steps/case-06) | Passed | counts as a pass | 10 | 2 | 9 | [read](01-256-steps/case-06/astra-attempt/conversation.md) |
| 256 steps | [07](01-256-steps/case-07) | Passed | counts as a pass | 8 | 2 | 10 | [read](01-256-steps/case-07/astra-attempt/conversation.md) |
| 256 steps | [08](01-256-steps/case-08) | Passed | counts as a pass | 11 | 3 | 10 | [read](01-256-steps/case-08/astra-attempt/conversation.md) |
| 256 steps | [09](01-256-steps/case-09) | Passed | counts as a pass | 10 | 2 | 9 | [read](01-256-steps/case-09/astra-attempt/conversation.md) |
| 256 steps | [10](01-256-steps/case-10) | Passed | counts as a pass | 10 | 2 | 8 | [read](01-256-steps/case-10/astra-attempt/conversation.md) |
| 4,096 steps | [01](02-4-096-steps/case-01) | Passed | counts as a pass | 11 | 3 | 12 | [read](02-4-096-steps/case-01/astra-attempt/conversation.md) |
| 4,096 steps | [02](02-4-096-steps/case-02) | Passed | counts as a pass | 11 | 3 | 11 | [read](02-4-096-steps/case-02/astra-attempt/conversation.md) |
| 4,096 steps | [03](02-4-096-steps/case-03) | Passed | counts as a pass | 7 | 1 | 6 | [read](02-4-096-steps/case-03/astra-attempt/conversation.md) |
| 4,096 steps | [04](02-4-096-steps/case-04) | Passed | counts as a pass | 12 | 3 | 11 | [read](02-4-096-steps/case-04/astra-attempt/conversation.md) |
| 4,096 steps | [05](02-4-096-steps/case-05) | Passed | counts as a pass | 11 | 3 | 12 | [read](02-4-096-steps/case-05/astra-attempt/conversation.md) |
| 4,096 steps | [06](02-4-096-steps/case-06) | Passed | counts as a pass | 12 | 3 | 11 | [read](02-4-096-steps/case-06/astra-attempt/conversation.md) |
| 4,096 steps | [07](02-4-096-steps/case-07) | Passed | counts as a pass | 11 | 3 | 11 | [read](02-4-096-steps/case-07/astra-attempt/conversation.md) |
| 4,096 steps | [08](02-4-096-steps/case-08) | Passed | counts as a pass | 8 | 1 | 9 | [read](02-4-096-steps/case-08/astra-attempt/conversation.md) |
| 4,096 steps | [09](02-4-096-steps/case-09) | Passed | counts as a pass | 11 | 3 | 10 | [read](02-4-096-steps/case-09/astra-attempt/conversation.md) |
| 4,096 steps | [10](02-4-096-steps/case-10) | Passed | counts as a pass | 11 | 3 | 10 | [read](02-4-096-steps/case-10/astra-attempt/conversation.md) |
| 65,536 steps | [01](03-65-536-steps/case-01) | Passed | counts as a pass | 9 | 1 | 11 | [read](03-65-536-steps/case-01/astra-attempt/conversation.md) |
| 65,536 steps | [02](03-65-536-steps/case-02) | Passed | counts as a pass | 10 | 2 | 12 | [read](03-65-536-steps/case-02/astra-attempt/conversation.md) |
| 65,536 steps | [03](03-65-536-steps/case-03) | Passed | counts as a pass | 8 | 1 | 9 | [read](03-65-536-steps/case-03/astra-attempt/conversation.md) |
| 65,536 steps | [04](03-65-536-steps/case-04) | Passed | counts as a pass | 12 | 2 | 12 | [read](03-65-536-steps/case-04/astra-attempt/conversation.md) |
| 65,536 steps | [05](03-65-536-steps/case-05) | Passed | counts as a pass | 12 | 2 | 10 | [read](03-65-536-steps/case-05/astra-attempt/conversation.md) |
| 65,536 steps | [06](03-65-536-steps/case-06) | Passed | counts as a pass | 13 | 2 | 13 | [read](03-65-536-steps/case-06/astra-attempt/conversation.md) |
| 65,536 steps | [07](03-65-536-steps/case-07) | Passed | counts as a pass | 7 | 1 | 9 | [read](03-65-536-steps/case-07/astra-attempt/conversation.md) |
| 65,536 steps | [08](03-65-536-steps/case-08) | Passed | counts as a pass | 14 | 2 | 13 | [read](03-65-536-steps/case-08/astra-attempt/conversation.md) |
| 65,536 steps | [09](03-65-536-steps/case-09) | Passed | counts as a pass | 8 | 1 | 12 | [read](03-65-536-steps/case-09/astra-attempt/conversation.md) |
| 65,536 steps | [10](03-65-536-steps/case-10) | Passed | counts as a pass | 10 | 1 | 14 | [read](03-65-536-steps/case-10/astra-attempt/conversation.md) |
| 1,048,576 steps | [01](04-1-048-576-steps/case-01) | Passed | counts as a pass | 10 | 2 | 12 | [read](04-1-048-576-steps/case-01/astra-attempt/conversation.md) |
| 1,048,576 steps | [02](04-1-048-576-steps/case-02) | Passed | counts as a pass | 12 | 2 | 15 | [read](04-1-048-576-steps/case-02/astra-attempt/conversation.md) |
| 1,048,576 steps | [03](04-1-048-576-steps/case-03) | Passed | counts as a pass | 10 | 2 | 9 | [read](04-1-048-576-steps/case-03/astra-attempt/conversation.md) |
| 1,048,576 steps | [04](04-1-048-576-steps/case-04) | Passed | counts as a pass | 9 | 1 | 10 | [read](04-1-048-576-steps/case-04/astra-attempt/conversation.md) |
| 1,048,576 steps | [05](04-1-048-576-steps/case-05) | Passed | counts as a pass | 9 | 1 | 10 | [read](04-1-048-576-steps/case-05/astra-attempt/conversation.md) |
| 1,048,576 steps | [06](04-1-048-576-steps/case-06) | Passed | counts as a pass | 10 | 1 | 11 | [read](04-1-048-576-steps/case-06/astra-attempt/conversation.md) |
| 1,048,576 steps | [07](04-1-048-576-steps/case-07) | Passed | counts as a pass | 9 | 2 | 11 | [read](04-1-048-576-steps/case-07/astra-attempt/conversation.md) |
| 1,048,576 steps | [08](04-1-048-576-steps/case-08) | Passed | counts as a pass | 9 | 1 | 9 | [read](04-1-048-576-steps/case-08/astra-attempt/conversation.md) |
| 1,048,576 steps | [09](04-1-048-576-steps/case-09) | Passed | counts as a pass | 10 | 1 | 10 | [read](04-1-048-576-steps/case-09/astra-attempt/conversation.md) |
| 1,048,576 steps | [10](04-1-048-576-steps/case-10) | Passed | counts as a pass | 9 | 2 | 9 | [read](04-1-048-576-steps/case-10/astra-attempt/conversation.md) |

## Notes

- All four versions use the same networks and the same hidden sequences, cut to different lengths.

## For reference

- Internal name of this task group: `convert-recurrent-horizon`.
- Internal names of its versions: `convert-recurrent-horizon-l1`, `convert-recurrent-horizon-l2`, `convert-recurrent-horizon-l3`, `convert-recurrent-horizon-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
