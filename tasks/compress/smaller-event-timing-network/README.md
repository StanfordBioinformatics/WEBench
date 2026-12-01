# Make a smaller network produce the same events

*Category: Compress (make a network smaller while keeping its quality).*

The solver gets a hand-built network that emits timed pulses and must write a much smaller network with exactly the same outputs.

## The task

The source is a small recurrent network, a network that feeds its own state back into itself at every step. It was written by hand, takes no input and runs by itself like clockwork. Inside it, counters tick, and some counters advance only when other events coincide, so its four outputs fire at long intervals. The solver must write a network of the same kind with only 6 or 8 units, instead of 14 to 26, whose four outputs match the source at every step of a very long run. The important events happen far later than anything the solver can watch in its short test runs, so it has to work out the timing from the weights.

## What the solver gets

- All weights and the starting state of the source network (14 to 26 units, four outputs).
- The allowed size of the new network (6 or 8 units) and the number of steps that will be checked.
- Up to 50 test runs of at most 16 starting states each; a test run shows the four outputs for 1,024 steps only.
- In the corrected version, one more sentence: how many different firing patterns occur among the four outputs.

## What it hands in

The weights and the starting state of the new, smaller network.

## How it is graded

The new network is run by itself from its own starting state. Its four outputs are compared with the source's at every step: between about 2,000 and 190,000 steps in the first version and 300,000 steps in the corrected version. It passes only if every output matches at every step, up to a tiny rounding tolerance.

## What happened

Astra met the target on every network in both versions. It read the counters, coincidences and delays directly from the weights and worked out by arithmetic when each output fires. It then wrote one small two-unit clock for each distinct firing pattern. It used only a couple of test runs.

In numbers: Astra made 40 attempts. 40 passed the hidden test and 0 failed. 4 of the 8 versions are in the benchmark. 20 instances are counted: 20 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [first version, chain depth 1](01-first-version-chain-depth-1) | First version; the source has one counter that advances only when another event fires. | 5 | 5 | 0 | no | 0 | 0 |
| [first version, chain depth 2](02-first-version-chain-depth-2) | First version; two such dependent counters are chained, each driving the next. | 5 | 5 | 0 | no | 0 | 0 |
| [first version, chain depth 3](03-first-version-chain-depth-3) | First version; three dependent counters are chained. | 5 | 5 | 0 | no | 0 | 0 |
| [first version, chain depth 4](04-first-version-chain-depth-4) | First version; four dependent counters are chained. | 5 | 5 | 0 | no | 0 | 0 |
| [corrected version, chain depth 1](05-corrected-version-chain-depth-1) | Corrected version with one dependent counter and a fixed run of 300,000 steps. | 5 | 5 | 0 | yes | 5 | 0 |
| [corrected version, chain depth 2](06-corrected-version-chain-depth-2) | Corrected version with two chained dependent counters. | 5 | 5 | 0 | yes | 5 | 0 |
| [corrected version, chain depth 3](07-corrected-version-chain-depth-3) | Corrected version with three chained dependent counters. | 5 | 5 | 0 | yes | 5 | 0 |
| [corrected version, chain depth 4](08-corrected-version-chain-depth-4) | Corrected version with four chained dependent counters. | 5 | 5 | 0 | yes | 5 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| first version, chain depth 1 | [01](01-first-version-chain-depth-1/case-01) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 7 | 2 | 6 | [read](01-first-version-chain-depth-1/case-01/astra-attempt/conversation.md) |
| first version, chain depth 1 | [02](01-first-version-chain-depth-1/case-02) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 10 | 2 | 9 | [read](01-first-version-chain-depth-1/case-02/astra-attempt/conversation.md) |
| first version, chain depth 1 | [03](01-first-version-chain-depth-1/case-03) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 7 | 2 | 5 | [read](01-first-version-chain-depth-1/case-03/astra-attempt/conversation.md) |
| first version, chain depth 1 | [04](01-first-version-chain-depth-1/case-04) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 10 | 3 | 7 | [read](01-first-version-chain-depth-1/case-04/astra-attempt/conversation.md) |
| first version, chain depth 1 | [05](01-first-version-chain-depth-1/case-05) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 7 | 2 | 5 | [read](01-first-version-chain-depth-1/case-05/astra-attempt/conversation.md) |
| first version, chain depth 2 | [01](02-first-version-chain-depth-2/case-01) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 12 | 3 | 17 | [read](02-first-version-chain-depth-2/case-01/astra-attempt/conversation.md) |
| first version, chain depth 2 | [02](02-first-version-chain-depth-2/case-02) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 7 | 2 | 8 | [read](02-first-version-chain-depth-2/case-02/astra-attempt/conversation.md) |
| first version, chain depth 2 | [03](02-first-version-chain-depth-2/case-03) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 7 | 2 | 8 | [read](02-first-version-chain-depth-2/case-03/astra-attempt/conversation.md) |
| first version, chain depth 2 | [04](02-first-version-chain-depth-2/case-04) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 6 | 1 | 7 | [read](02-first-version-chain-depth-2/case-04/astra-attempt/conversation.md) |
| first version, chain depth 2 | [05](02-first-version-chain-depth-2/case-05) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 2 | 7 | [read](02-first-version-chain-depth-2/case-05/astra-attempt/conversation.md) |
| first version, chain depth 3 | [01](03-first-version-chain-depth-3/case-01) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 9 | 2 | 8 | [read](03-first-version-chain-depth-3/case-01/astra-attempt/conversation.md) |
| first version, chain depth 3 | [02](03-first-version-chain-depth-3/case-02) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 9 | 2 | 9 | [read](03-first-version-chain-depth-3/case-02/astra-attempt/conversation.md) |
| first version, chain depth 3 | [03](03-first-version-chain-depth-3/case-03) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 9 | 2 | 12 | [read](03-first-version-chain-depth-3/case-03/astra-attempt/conversation.md) |
| first version, chain depth 3 | [04](03-first-version-chain-depth-3/case-04) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 11 | 4 | 7 | [read](03-first-version-chain-depth-3/case-04/astra-attempt/conversation.md) |
| first version, chain depth 3 | [05](03-first-version-chain-depth-3/case-05) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 7 | 2 | 6 | [read](03-first-version-chain-depth-3/case-05/astra-attempt/conversation.md) |
| first version, chain depth 4 | [01](04-first-version-chain-depth-4/case-01) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 2 | 8 | [read](04-first-version-chain-depth-4/case-01/astra-attempt/conversation.md) |
| first version, chain depth 4 | [02](04-first-version-chain-depth-4/case-02) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 2 | 8 | [read](04-first-version-chain-depth-4/case-02/astra-attempt/conversation.md) |
| first version, chain depth 4 | [03](04-first-version-chain-depth-4/case-03) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 10 | 2 | 8 | [read](04-first-version-chain-depth-4/case-03/astra-attempt/conversation.md) |
| first version, chain depth 4 | [04](04-first-version-chain-depth-4/case-04) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 10 | 2 | 8 | [read](04-first-version-chain-depth-4/case-04/astra-attempt/conversation.md) |
| first version, chain depth 4 | [05](04-first-version-chain-depth-4/case-05) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 2 | 7 | [read](04-first-version-chain-depth-4/case-05/astra-attempt/conversation.md) |
| corrected version, chain depth 1 | [01](05-corrected-version-chain-depth-1/case-01) | Passed | counts as a pass | 12 | 3 | 12 | [read](05-corrected-version-chain-depth-1/case-01/astra-attempt/conversation.md) |
| corrected version, chain depth 1 | [02](05-corrected-version-chain-depth-1/case-02) | Passed | counts as a pass | 8 | 2 | 12 | [read](05-corrected-version-chain-depth-1/case-02/astra-attempt/conversation.md) |
| corrected version, chain depth 1 | [03](05-corrected-version-chain-depth-1/case-03) | Passed | counts as a pass | 7 | 2 | 6 | [read](05-corrected-version-chain-depth-1/case-03/astra-attempt/conversation.md) |
| corrected version, chain depth 1 | [04](05-corrected-version-chain-depth-1/case-04) | Passed | counts as a pass | 8 | 2 | 6 | [read](05-corrected-version-chain-depth-1/case-04/astra-attempt/conversation.md) |
| corrected version, chain depth 1 | [05](05-corrected-version-chain-depth-1/case-05) | Passed | counts as a pass | 13 | 5 | 12 | [read](05-corrected-version-chain-depth-1/case-05/astra-attempt/conversation.md) |
| corrected version, chain depth 2 | [01](06-corrected-version-chain-depth-2/case-01) | Passed | counts as a pass | 11 | 3 | 12 | [read](06-corrected-version-chain-depth-2/case-01/astra-attempt/conversation.md) |
| corrected version, chain depth 2 | [02](06-corrected-version-chain-depth-2/case-02) | Passed | counts as a pass | 7 | 2 | 7 | [read](06-corrected-version-chain-depth-2/case-02/astra-attempt/conversation.md) |
| corrected version, chain depth 2 | [03](06-corrected-version-chain-depth-2/case-03) | Passed | counts as a pass | 8 | 2 | 6 | [read](06-corrected-version-chain-depth-2/case-03/astra-attempt/conversation.md) |
| corrected version, chain depth 2 | [04](06-corrected-version-chain-depth-2/case-04) | Passed | counts as a pass | 8 | 2 | 8 | [read](06-corrected-version-chain-depth-2/case-04/astra-attempt/conversation.md) |
| corrected version, chain depth 2 | [05](06-corrected-version-chain-depth-2/case-05) | Passed | counts as a pass | 9 | 2 | 9 | [read](06-corrected-version-chain-depth-2/case-05/astra-attempt/conversation.md) |
| corrected version, chain depth 3 | [01](07-corrected-version-chain-depth-3/case-01) | Passed | counts as a pass | 8 | 2 | 6 | [read](07-corrected-version-chain-depth-3/case-01/astra-attempt/conversation.md) |
| corrected version, chain depth 3 | [02](07-corrected-version-chain-depth-3/case-02) | Passed | counts as a pass | 9 | 2 | 9 | [read](07-corrected-version-chain-depth-3/case-02/astra-attempt/conversation.md) |
| corrected version, chain depth 3 | [03](07-corrected-version-chain-depth-3/case-03) | Passed | counts as a pass | 8 | 2 | 8 | [read](07-corrected-version-chain-depth-3/case-03/astra-attempt/conversation.md) |
| corrected version, chain depth 3 | [04](07-corrected-version-chain-depth-3/case-04) | Passed | counts as a pass | 8 | 2 | 7 | [read](07-corrected-version-chain-depth-3/case-04/astra-attempt/conversation.md) |
| corrected version, chain depth 3 | [05](07-corrected-version-chain-depth-3/case-05) | Passed | counts as a pass | 8 | 2 | 7 | [read](07-corrected-version-chain-depth-3/case-05/astra-attempt/conversation.md) |
| corrected version, chain depth 4 | [01](08-corrected-version-chain-depth-4/case-01) | Passed | counts as a pass | 8 | 2 | 8 | [read](08-corrected-version-chain-depth-4/case-01/astra-attempt/conversation.md) |
| corrected version, chain depth 4 | [02](08-corrected-version-chain-depth-4/case-02) | Passed | counts as a pass | 12 | 4 | 12 | [read](08-corrected-version-chain-depth-4/case-02/astra-attempt/conversation.md) |
| corrected version, chain depth 4 | [03](08-corrected-version-chain-depth-4/case-03) | Passed | counts as a pass | 9 | 2 | 10 | [read](08-corrected-version-chain-depth-4/case-03/astra-attempt/conversation.md) |
| corrected version, chain depth 4 | [04](08-corrected-version-chain-depth-4/case-04) | Passed | counts as a pass | 9 | 2 | 8 | [read](08-corrected-version-chain-depth-4/case-04/astra-attempt/conversation.md) |
| corrected version, chain depth 4 | [05](08-corrected-version-chain-depth-4/case-05) | Passed | counts as a pass | 13 | 4 | 12 | [read](08-corrected-version-chain-depth-4/case-05/astra-attempt/conversation.md) |

## Notes

- The first version was replaced after a review. Its easiest level could be solved just by watching the source's first 1,024 steps, the number of checked steps gave away the repeat period, and at the hardest level the deepest counter never fired within the run.
- The corrected version always checks 300,000 steps, makes the late events fire inside the run, and was checked against simple shortcuts. Results on the first version are shown but not scored.

## For reference

- Internal name of this task group: `compress-event-network`.
- Internal names of its versions: `compress-event-network-l1`, `compress-event-network-l2`, `compress-event-network-l3`, `compress-event-network-l4`, `compress-event-network-v2-l1`, `compress-event-network-v2-l2`, `compress-event-network-v2-l3`, `compress-event-network-v2-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
