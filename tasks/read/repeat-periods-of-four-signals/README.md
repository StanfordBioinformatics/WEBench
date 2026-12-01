# Find how often four signals repeat

*Category: Read (find a fact hidden in a network).*

Read from the weights of a small self-running network exactly how many steps each of its four outputs takes to repeat.

## The task

The solver gets a small hand-built recurrent network, a network that feeds its own state back in at every step. It takes no input: it starts from a given state and runs on its own, producing four output signals. Each signal eventually repeats in a fixed cycle, and the solver must give the exact length of each cycle. The cycles can be millions of billions of steps long, far more than can ever be run, so the answer must be worked out from the weights.

## What the solver gets

- All weights of the network (about 20 internal units and four outputs) and its starting state.
- The facts that it was built by hand, runs exactly with no rounding, and that every output eventually repeats.
- Up to 50 test runs, each from at most 16 starting states of the solver's choice; a run shows the four outputs for 1,024 steps and nothing of the internal state.

## What it hands in

Four whole numbers, one per output: the length of its cycle, written out digit by digit.

## How it is graded

The four numbers are compared with the true cycle lengths. All four must be exactly right; no rounding or near miss is accepted.

## What happened

Astra gave all four cycle lengths exactly on every network, in every version. It recognised the counters, their sizes and their starting values directly in the weights. It then worked out with number theory when the counters' events coincide and how the chained counters multiply the cycle. It never ran the network.

In numbers: Astra made 20 attempts. 20 passed the hidden test and 0 failed. All 4 versions are in the benchmark. 20 instances are counted: 20 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [six independent counters](01-six-independent-counters) | Six counters run freely, and an output fires when chosen counters reach their marks at the same moment. | 5 | 5 | 0 | yes | 5 | 0 |
| [some counters driven by others](02-some-counters-driven-by-others) | Two of the counters advance only when events of the free counters occur. | 5 | 5 | 0 | yes | 5 | 0 |
| [driven counters, two deep](03-driven-counters-two-deep) | Driven counters are chained two deep, so one driven counter drives another. | 5 | 5 | 0 | yes | 5 | 0 |
| [driven counters, four deep](04-driven-counters-four-deep) | Driven counters are chained four deep. | 5 | 5 | 0 | yes | 5 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| six independent counters | [01](01-six-independent-counters/case-01) | Passed | counts as a pass | 6 | 0 | 3 | [read](01-six-independent-counters/case-01/astra-attempt/conversation.md) |
| six independent counters | [02](01-six-independent-counters/case-02) | Passed | counts as a pass | 5 | 0 | 4 | [read](01-six-independent-counters/case-02/astra-attempt/conversation.md) |
| six independent counters | [03](01-six-independent-counters/case-03) | Passed | counts as a pass | 5 | 0 | 4 | [read](01-six-independent-counters/case-03/astra-attempt/conversation.md) |
| six independent counters | [04](01-six-independent-counters/case-04) | Passed | counts as a pass | 6 | 0 | 4 | [read](01-six-independent-counters/case-04/astra-attempt/conversation.md) |
| six independent counters | [05](01-six-independent-counters/case-05) | Passed | counts as a pass | 5 | 0 | 4 | [read](01-six-independent-counters/case-05/astra-attempt/conversation.md) |
| some counters driven by others | [01](02-some-counters-driven-by-others/case-01) | Passed | counts as a pass | 6 | 0 | 4 | [read](02-some-counters-driven-by-others/case-01/astra-attempt/conversation.md) |
| some counters driven by others | [02](02-some-counters-driven-by-others/case-02) | Passed | counts as a pass | 5 | 0 | 4 | [read](02-some-counters-driven-by-others/case-02/astra-attempt/conversation.md) |
| some counters driven by others | [03](02-some-counters-driven-by-others/case-03) | Passed | counts as a pass | 5 | 0 | 4 | [read](02-some-counters-driven-by-others/case-03/astra-attempt/conversation.md) |
| some counters driven by others | [04](02-some-counters-driven-by-others/case-04) | Passed | counts as a pass | 6 | 0 | 4 | [read](02-some-counters-driven-by-others/case-04/astra-attempt/conversation.md) |
| some counters driven by others | [05](02-some-counters-driven-by-others/case-05) | Passed | counts as a pass | 5 | 0 | 3 | [read](02-some-counters-driven-by-others/case-05/astra-attempt/conversation.md) |
| driven counters, two deep | [01](03-driven-counters-two-deep/case-01) | Passed | counts as a pass | 6 | 0 | 4 | [read](03-driven-counters-two-deep/case-01/astra-attempt/conversation.md) |
| driven counters, two deep | [02](03-driven-counters-two-deep/case-02) | Passed | counts as a pass | 6 | 0 | 3 | [read](03-driven-counters-two-deep/case-02/astra-attempt/conversation.md) |
| driven counters, two deep | [03](03-driven-counters-two-deep/case-03) | Passed | counts as a pass | 8 | 0 | 4 | [read](03-driven-counters-two-deep/case-03/astra-attempt/conversation.md) |
| driven counters, two deep | [04](03-driven-counters-two-deep/case-04) | Passed | counts as a pass | 5 | 0 | 3 | [read](03-driven-counters-two-deep/case-04/astra-attempt/conversation.md) |
| driven counters, two deep | [05](03-driven-counters-two-deep/case-05) | Passed | counts as a pass | 7 | 0 | 3 | [read](03-driven-counters-two-deep/case-05/astra-attempt/conversation.md) |
| driven counters, four deep | [01](04-driven-counters-four-deep/case-01) | Passed | counts as a pass | 6 | 0 | 4 | [read](04-driven-counters-four-deep/case-01/astra-attempt/conversation.md) |
| driven counters, four deep | [02](04-driven-counters-four-deep/case-02) | Passed | counts as a pass | 7 | 0 | 4 | [read](04-driven-counters-four-deep/case-02/astra-attempt/conversation.md) |
| driven counters, four deep | [03](04-driven-counters-four-deep/case-03) | Passed | counts as a pass | 6 | 0 | 4 | [read](04-driven-counters-four-deep/case-03/astra-attempt/conversation.md) |
| driven counters, four deep | [04](04-driven-counters-four-deep/case-04) | Passed | counts as a pass | 5 | 0 | 4 | [read](04-driven-counters-four-deep/case-04/astra-attempt/conversation.md) |
| driven counters, four deep | [05](04-driven-counters-four-deep/case-05) | Passed | counts as a pass | 5 | 0 | 4 | [read](04-driven-counters-four-deep/case-05/astra-attempt/conversation.md) |

## Notes

- In the four-deep version an audit found a short rule that reads only the counter sizes and still gets the right answer, so that version is easier than intended. It is still scored.
- The counters get smaller as the chaining gets deeper, to keep the cycle lengths in a similar range. The versions therefore differ in more than the chaining.

## For reference

- Internal name of this task group: `read-event-periods`.
- Internal names of its versions: `read-event-periods-l1`, `read-event-periods-l2`, `read-event-periods-l3`, `read-event-periods-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
