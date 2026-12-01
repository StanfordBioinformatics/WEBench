# Make a network's clock run faster

*Category: Convert (rewrite a network in a different form).*

Write a small network that produces the outputs of a hand-built clockwork network several times faster, exactly, over a long run.

## The task

The solver gets a hand-built network that runs by itself, without input, like a clockwork. At each tick its four outputs either rest or fire, in repeating patterns produced by counters hidden in the weights. The solver must write a much smaller network of the same kind that runs 2, 3, 4 or 6 times faster: at its own tick t it must show what the original shows at tick 2t, 3t, 4t or 6t. The match must be exact over a long run. Some patterns can first fire after the 1,024 ticks that a test run shows, so the timing has to be worked out from the weights.

## What the solver gets

- All weights and the starting state of the original network: 15 to 21 ReLU units (a ReLU unit passes positive numbers and turns negative ones into zero) and 4 outputs.
- The speed-up factor, the number of units allowed (6 or 8) and the length of the graded run.
- In the revised versions, the number of different firing patterns, with the remark that the allowed size gives two units per pattern.
- Up to 50 test runs of the original or of its own candidates, each from at most 16 starting states and lasting 1,024 ticks. A run returns the four outputs only.

## What it hands in

The weights and the starting state of the small network.

## How it is graded

The small network is run by itself from its starting state for the stated number of ticks: 100,000 in the revised versions, between about 2,000 and 57,000 in the first versions. At every tick, each of the four outputs must equal the original's output at the sped-up tick, to within one millionth. Any tick outside this tolerance fails the attempt.

## What happened

Astra passed every version, both first and revised. It rescaled the units to reveal the counters and the units that fire when counters line up. It then worked out the period and the starting offset of every firing pattern with whole-number arithmetic, and computed which firings fall on every second, third, fourth or sixth tick. Finally it wrote one small two-unit counter per pattern and checked the result on short test runs.

In numbers: Astra made 40 attempts. 40 passed the hidden test and 0 failed. 4 of the 8 versions are in the benchmark. 20 instances are counted: 20 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [2 times faster, first version](01-2-times-faster-first-version) | First version of the task: the small network must run 2 times faster, and the length of the graded run differs from network to network. | 5 | 5 | 0 | no | 0 | 0 |
| [3 times faster, first version](02-3-times-faster-first-version) | First version of the task: the small network must run 3 times faster, and the length of the graded run differs from network to network. | 5 | 5 | 0 | no | 0 | 0 |
| [4 times faster, first version](03-4-times-faster-first-version) | First version of the task: the small network must run 4 times faster, and the length of the graded run differs from network to network. | 5 | 5 | 0 | no | 0 | 0 |
| [6 times faster, first version](04-6-times-faster-first-version) | First version of the task: the small network must run 6 times faster, and the length of the graded run differs from network to network. | 5 | 5 | 0 | no | 0 | 0 |
| [2 times faster, revised](05-2-times-faster-revised) | Revised version: the small network must run 2 times faster over a fixed run of 100,000 ticks. | 5 | 5 | 0 | yes | 5 | 0 |
| [3 times faster, revised](06-3-times-faster-revised) | Revised version: the small network must run 3 times faster over a fixed run of 100,000 ticks. | 5 | 5 | 0 | yes | 5 | 0 |
| [4 times faster, revised](07-4-times-faster-revised) | Revised version: the small network must run 4 times faster over a fixed run of 100,000 ticks. | 5 | 5 | 0 | yes | 5 | 0 |
| [6 times faster, revised](08-6-times-faster-revised) | Revised version: the small network must run 6 times faster over a fixed run of 100,000 ticks. | 5 | 5 | 0 | yes | 5 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 2 times faster, first version | [01](01-2-times-faster-first-version/case-01) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 2 | 8 | [read](01-2-times-faster-first-version/case-01/astra-attempt/conversation.md) |
| 2 times faster, first version | [02](01-2-times-faster-first-version/case-02) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 7 | 2 | 8 | [read](01-2-times-faster-first-version/case-02/astra-attempt/conversation.md) |
| 2 times faster, first version | [03](01-2-times-faster-first-version/case-03) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 12 | 4 | 9 | [read](01-2-times-faster-first-version/case-03/astra-attempt/conversation.md) |
| 2 times faster, first version | [04](01-2-times-faster-first-version/case-04) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 2 | 7 | [read](01-2-times-faster-first-version/case-04/astra-attempt/conversation.md) |
| 2 times faster, first version | [05](01-2-times-faster-first-version/case-05) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 15 | 5 | 14 | [read](01-2-times-faster-first-version/case-05/astra-attempt/conversation.md) |
| 3 times faster, first version | [01](02-3-times-faster-first-version/case-01) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 9 | 2 | 8 | [read](02-3-times-faster-first-version/case-01/astra-attempt/conversation.md) |
| 3 times faster, first version | [02](02-3-times-faster-first-version/case-02) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 11 | 3 | 8 | [read](02-3-times-faster-first-version/case-02/astra-attempt/conversation.md) |
| 3 times faster, first version | [03](02-3-times-faster-first-version/case-03) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 2 | 7 | [read](02-3-times-faster-first-version/case-03/astra-attempt/conversation.md) |
| 3 times faster, first version | [04](02-3-times-faster-first-version/case-04) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 7 | 2 | 6 | [read](02-3-times-faster-first-version/case-04/astra-attempt/conversation.md) |
| 3 times faster, first version | [05](02-3-times-faster-first-version/case-05) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 2 | 7 | [read](02-3-times-faster-first-version/case-05/astra-attempt/conversation.md) |
| 4 times faster, first version | [01](03-4-times-faster-first-version/case-01) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 7 | 2 | 7 | [read](03-4-times-faster-first-version/case-01/astra-attempt/conversation.md) |
| 4 times faster, first version | [02](03-4-times-faster-first-version/case-02) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 2 | 6 | [read](03-4-times-faster-first-version/case-02/astra-attempt/conversation.md) |
| 4 times faster, first version | [03](03-4-times-faster-first-version/case-03) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 2 | 5 | [read](03-4-times-faster-first-version/case-03/astra-attempt/conversation.md) |
| 4 times faster, first version | [04](03-4-times-faster-first-version/case-04) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 9 | 2 | 8 | [read](03-4-times-faster-first-version/case-04/astra-attempt/conversation.md) |
| 4 times faster, first version | [05](03-4-times-faster-first-version/case-05) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 9 | 2 | 8 | [read](03-4-times-faster-first-version/case-05/astra-attempt/conversation.md) |
| 6 times faster, first version | [01](04-6-times-faster-first-version/case-01) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 2 | 8 | [read](04-6-times-faster-first-version/case-01/astra-attempt/conversation.md) |
| 6 times faster, first version | [02](04-6-times-faster-first-version/case-02) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 7 | 2 | 9 | [read](04-6-times-faster-first-version/case-02/astra-attempt/conversation.md) |
| 6 times faster, first version | [03](04-6-times-faster-first-version/case-03) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 2 | 7 | [read](04-6-times-faster-first-version/case-03/astra-attempt/conversation.md) |
| 6 times faster, first version | [04](04-6-times-faster-first-version/case-04) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 2 | 10 | [read](04-6-times-faster-first-version/case-04/astra-attempt/conversation.md) |
| 6 times faster, first version | [05](04-6-times-faster-first-version/case-05) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 2 | 6 | [read](04-6-times-faster-first-version/case-05/astra-attempt/conversation.md) |
| 2 times faster, revised | [01](05-2-times-faster-revised/case-01) | Passed | counts as a pass | 11 | 3 | 11 | [read](05-2-times-faster-revised/case-01/astra-attempt/conversation.md) |
| 2 times faster, revised | [02](05-2-times-faster-revised/case-02) | Passed | counts as a pass | 8 | 2 | 8 | [read](05-2-times-faster-revised/case-02/astra-attempt/conversation.md) |
| 2 times faster, revised | [03](05-2-times-faster-revised/case-03) | Passed | counts as a pass | 8 | 2 | 10 | [read](05-2-times-faster-revised/case-03/astra-attempt/conversation.md) |
| 2 times faster, revised | [04](05-2-times-faster-revised/case-04) | Passed | counts as a pass | 9 | 2 | 12 | [read](05-2-times-faster-revised/case-04/astra-attempt/conversation.md) |
| 2 times faster, revised | [05](05-2-times-faster-revised/case-05) | Passed | counts as a pass | 8 | 2 | 10 | [read](05-2-times-faster-revised/case-05/astra-attempt/conversation.md) |
| 3 times faster, revised | [01](06-3-times-faster-revised/case-01) | Passed | counts as a pass | 7 | 2 | 8 | [read](06-3-times-faster-revised/case-01/astra-attempt/conversation.md) |
| 3 times faster, revised | [02](06-3-times-faster-revised/case-02) | Passed | counts as a pass | 8 | 2 | 7 | [read](06-3-times-faster-revised/case-02/astra-attempt/conversation.md) |
| 3 times faster, revised | [03](06-3-times-faster-revised/case-03) | Passed | counts as a pass | 8 | 2 | 8 | [read](06-3-times-faster-revised/case-03/astra-attempt/conversation.md) |
| 3 times faster, revised | [04](06-3-times-faster-revised/case-04) | Passed | counts as a pass | 8 | 2 | 6 | [read](06-3-times-faster-revised/case-04/astra-attempt/conversation.md) |
| 3 times faster, revised | [05](06-3-times-faster-revised/case-05) | Passed | counts as a pass | 9 | 2 | 9 | [read](06-3-times-faster-revised/case-05/astra-attempt/conversation.md) |
| 4 times faster, revised | [01](07-4-times-faster-revised/case-01) | Passed | counts as a pass | 8 | 2 | 7 | [read](07-4-times-faster-revised/case-01/astra-attempt/conversation.md) |
| 4 times faster, revised | [02](07-4-times-faster-revised/case-02) | Passed | counts as a pass | 7 | 2 | 8 | [read](07-4-times-faster-revised/case-02/astra-attempt/conversation.md) |
| 4 times faster, revised | [03](07-4-times-faster-revised/case-03) | Passed | counts as a pass | 9 | 2 | 11 | [read](07-4-times-faster-revised/case-03/astra-attempt/conversation.md) |
| 4 times faster, revised | [04](07-4-times-faster-revised/case-04) | Passed | counts as a pass | 8 | 2 | 11 | [read](07-4-times-faster-revised/case-04/astra-attempt/conversation.md) |
| 4 times faster, revised | [05](07-4-times-faster-revised/case-05) | Passed | counts as a pass | 11 | 4 | 10 | [read](07-4-times-faster-revised/case-05/astra-attempt/conversation.md) |
| 6 times faster, revised | [01](08-6-times-faster-revised/case-01) | Passed | counts as a pass | 8 | 2 | 9 | [read](08-6-times-faster-revised/case-01/astra-attempt/conversation.md) |
| 6 times faster, revised | [02](08-6-times-faster-revised/case-02) | Passed | counts as a pass | 8 | 2 | 7 | [read](08-6-times-faster-revised/case-02/astra-attempt/conversation.md) |
| 6 times faster, revised | [03](08-6-times-faster-revised/case-03) | Passed | counts as a pass | 8 | 2 | 9 | [read](08-6-times-faster-revised/case-03/astra-attempt/conversation.md) |
| 6 times faster, revised | [04](08-6-times-faster-revised/case-04) | Passed | counts as a pass | 9 | 2 | 11 | [read](08-6-times-faster-revised/case-04/astra-attempt/conversation.md) |
| 6 times faster, revised | [05](08-6-times-faster-revised/case-05) | Passed | counts as a pass | 8 | 2 | 9 | [read](08-6-times-faster-revised/case-05/astra-attempt/conversation.md) |

## Notes

- The first four versions were replaced after an independent review. The length of their graded run gave away how long the network takes to repeat, and the checks against simple shortcuts were too weak. Their results are shown but not scored.
- The revised versions use a fixed run of 100,000 ticks and include firing patterns that first appear after the window a test run can show.
- The review also found that the speed-up factor changes only one step of the arithmetic, so the four speeds are best read as one skill, not as four levels of difficulty.

## For reference

- Internal name of this task group: `reclock-event-network`.
- Internal names of its versions: `reclock-event-network-l1`, `reclock-event-network-l2`, `reclock-event-network-l3`, `reclock-event-network-l4`, `reclock-event-network-v2-l1`, `reclock-event-network-v2-l2`, `reclock-event-network-v2-l3`, `reclock-event-network-v2-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
