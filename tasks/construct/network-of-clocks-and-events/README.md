# Build a network of clocks and events

*Category: Construct (build a network from a description).*

Write a small self-running network whose four outputs follow a given program of counters and events exactly, within a limit on its size.

## The task

The solver gets a written program: clocks that count up and wrap around, events that fire when two signals coincide, and counters that fire on every so-many-th event. It must write every weight of a recurrent ReLU network whose four outputs follow this program. Such a network is made of the most common kind of unit and feeds its own state back in at every step. The network has no input: it runs by itself from a starting state that the solver chooses. It is hard because the number of units is limited and the outputs must stay exact for up to about 330,000 steps.

## What the solver gets

- The full program text, with the length and starting value of every counter and the two values each output switches between.
- The number of units the network must have.
- No network to copy and no examples.
- It may run its own draft network and look at its outputs, a limited number of times.
- The rules forbid training the network or tuning it against outputs; the weights must come from a design the solver can state.

## What it hands in

All numbers of the network: the weights and offsets of the repeated step, the weights and offsets that produce the four outputs, and the starting state.

## How it is graded

The network is run from its starting state for a stated number of steps, between about 100,000 and 330,000 depending on the case. At every step, each of the four outputs must match the program to within one millionth. One wrong step fails the attempt.

## What happened

Astra met the target in every case at every size limit. With room to spare, it built the program piece by piece: a few units per clock and one or two per event. Under tight limits it noticed that a network without input simply repeats itself, so each output fires first at one fixed step and then at a fixed interval. It worked out these two numbers for each output and built one two-unit counter per output. It usually checked its draft with one or two test runs before handing it in.

In numbers: Astra made 35 attempts. 35 passed the hidden test and 0 failed. All 7 versions are in the benchmark. 35 instances are counted: 35 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [38 units](01-38-units) | The network must have exactly 38 units, twice as many as a piece-by-piece design needs. | 5 | 5 | 0 | yes | 5 | 0 |
| [29 units](02-29-units) | The network must have exactly 29 units. | 5 | 5 | 0 | yes | 5 | 0 |
| [24 units](03-24-units) | The network must have exactly 24 units. | 5 | 5 | 0 | yes | 5 | 0 |
| [19 units](04-19-units) | The network must have exactly 19 units, just enough for a piece-by-piece design. | 5 | 5 | 0 | yes | 5 | 0 |
| [16 units](05-16-units) | The network must have exactly 16 units, fewer than a piece-by-piece design needs. | 5 | 5 | 0 | yes | 5 | 0 |
| [12 units](06-12-units) | The network must have exactly 12 units. | 5 | 5 | 0 | yes | 5 | 0 |
| [8 or 6 units](07-8-or-6-units) | The network must have exactly 8 units, or 6 in two of the cases; no smaller working network is known. | 5 | 5 | 0 | yes | 5 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 38 units | [01](01-38-units/case-01) | Passed | counts as a pass | 6 | 1 | 4 | [read](01-38-units/case-01/astra-attempt/conversation.md) |
| 38 units | [02](01-38-units/case-02) | Passed | counts as a pass | 4 | 0 | 4 | [read](01-38-units/case-02/astra-attempt/conversation.md) |
| 38 units | [03](01-38-units/case-03) | Passed | counts as a pass | 7 | 2 | 5 | [read](01-38-units/case-03/astra-attempt/conversation.md) |
| 38 units | [04](01-38-units/case-04) | Passed | counts as a pass | 7 | 2 | 4 | [read](01-38-units/case-04/astra-attempt/conversation.md) |
| 38 units | [05](01-38-units/case-05) | Passed | counts as a pass | 9 | 2 | 6 | [read](01-38-units/case-05/astra-attempt/conversation.md) |
| 29 units | [01](02-29-units/case-01) | Passed | counts as a pass | 5 | 1 | 3 | [read](02-29-units/case-01/astra-attempt/conversation.md) |
| 29 units | [02](02-29-units/case-02) | Passed | counts as a pass | 5 | 1 | 3 | [read](02-29-units/case-02/astra-attempt/conversation.md) |
| 29 units | [03](02-29-units/case-03) | Passed | counts as a pass | 3 | 0 | 2 | [read](02-29-units/case-03/astra-attempt/conversation.md) |
| 29 units | [04](02-29-units/case-04) | Passed | counts as a pass | 7 | 2 | 4 | [read](02-29-units/case-04/astra-attempt/conversation.md) |
| 29 units | [05](02-29-units/case-05) | Passed | counts as a pass | 9 | 2 | 5 | [read](02-29-units/case-05/astra-attempt/conversation.md) |
| 24 units | [01](03-24-units/case-01) | Passed | counts as a pass | 5 | 1 | 3 | [read](03-24-units/case-01/astra-attempt/conversation.md) |
| 24 units | [02](03-24-units/case-02) | Passed | counts as a pass | 9 | 2 | 4 | [read](03-24-units/case-02/astra-attempt/conversation.md) |
| 24 units | [03](03-24-units/case-03) | Passed | counts as a pass | 7 | 2 | 4 | [read](03-24-units/case-03/astra-attempt/conversation.md) |
| 24 units | [04](03-24-units/case-04) | Passed | counts as a pass | 5 | 1 | 3 | [read](03-24-units/case-04/astra-attempt/conversation.md) |
| 24 units | [05](03-24-units/case-05) | Passed | counts as a pass | 8 | 2 | 4 | [read](03-24-units/case-05/astra-attempt/conversation.md) |
| 19 units | [01](04-19-units/case-01) | Passed | counts as a pass | 4 | 0 | 2 | [read](04-19-units/case-01/astra-attempt/conversation.md) |
| 19 units | [02](04-19-units/case-02) | Passed | counts as a pass | 7 | 2 | 4 | [read](04-19-units/case-02/astra-attempt/conversation.md) |
| 19 units | [03](04-19-units/case-03) | Passed | counts as a pass | 4 | 0 | 3 | [read](04-19-units/case-03/astra-attempt/conversation.md) |
| 19 units | [04](04-19-units/case-04) | Passed | counts as a pass | 5 | 1 | 3 | [read](04-19-units/case-04/astra-attempt/conversation.md) |
| 19 units | [05](04-19-units/case-05) | Passed | counts as a pass | 6 | 1 | 4 | [read](04-19-units/case-05/astra-attempt/conversation.md) |
| 16 units | [01](05-16-units/case-01) | Passed | counts as a pass | 6 | 1 | 4 | [read](05-16-units/case-01/astra-attempt/conversation.md) |
| 16 units | [02](05-16-units/case-02) | Passed | counts as a pass | 7 | 2 | 5 | [read](05-16-units/case-02/astra-attempt/conversation.md) |
| 16 units | [03](05-16-units/case-03) | Passed | counts as a pass | 5 | 1 | 3 | [read](05-16-units/case-03/astra-attempt/conversation.md) |
| 16 units | [04](05-16-units/case-04) | Passed | counts as a pass | 8 | 2 | 4 | [read](05-16-units/case-04/astra-attempt/conversation.md) |
| 16 units | [05](05-16-units/case-05) | Passed | counts as a pass | 6 | 1 | 3 | [read](05-16-units/case-05/astra-attempt/conversation.md) |
| 12 units | [01](06-12-units/case-01) | Passed | counts as a pass | 4 | 0 | 3 | [read](06-12-units/case-01/astra-attempt/conversation.md) |
| 12 units | [02](06-12-units/case-02) | Passed | counts as a pass | 3 | 0 | 2 | [read](06-12-units/case-02/astra-attempt/conversation.md) |
| 12 units | [03](06-12-units/case-03) | Passed | counts as a pass | 5 | 1 | 3 | [read](06-12-units/case-03/astra-attempt/conversation.md) |
| 12 units | [04](06-12-units/case-04) | Passed | counts as a pass | 6 | 1 | 4 | [read](06-12-units/case-04/astra-attempt/conversation.md) |
| 12 units | [05](06-12-units/case-05) | Passed | counts as a pass | 5 | 1 | 4 | [read](06-12-units/case-05/astra-attempt/conversation.md) |
| 8 or 6 units | [01](07-8-or-6-units/case-01) | Passed | counts as a pass | 5 | 1 | 4 | [read](07-8-or-6-units/case-01/astra-attempt/conversation.md) |
| 8 or 6 units | [02](07-8-or-6-units/case-02) | Passed | counts as a pass | 5 | 1 | 3 | [read](07-8-or-6-units/case-02/astra-attempt/conversation.md) |
| 8 or 6 units | [03](07-8-or-6-units/case-03) | Passed | counts as a pass | 6 | 1 | 3 | [read](07-8-or-6-units/case-03/astra-attempt/conversation.md) |
| 8 or 6 units | [04](07-8-or-6-units/case-04) | Passed | counts as a pass | 6 | 1 | 3 | [read](07-8-or-6-units/case-04/astra-attempt/conversation.md) |
| 8 or 6 units | [05](07-8-or-6-units/case-05) | Passed | counts as a pass | 5 | 1 | 3 | [read](07-8-or-6-units/case-05/astra-attempt/conversation.md) |

## Notes

- The three tightest versions (16, 12 and 8 units) were added after the first runs, with limits taken from sizes Astra had already reached. They are not an independent test of how small it can go.
- Only the tightest limit really constrains the solver. Every wider limit leaves room for the same compact design, so those versions are in effect one task repeated.

## For reference

- Internal name of this task group: `construct-event-network`.
- Internal names of its versions: `construct-event-network-l1`, `construct-event-network-l2`, `construct-event-network-l3`, `construct-event-network-l4`, `construct-event-network-l5`, `construct-event-network-l6`, `construct-event-network-l7`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
