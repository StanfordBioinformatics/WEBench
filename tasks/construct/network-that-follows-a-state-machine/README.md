# Build a network that follows a state machine

*Category: Construct (build a network from a description).*

Turn a given state machine into the weights of a recurrent network that accepts or rejects every possible input word correctly.

## The task

The solver gets a small state machine: a start state, a table saying where each state goes on reading a 0 or a 1, and a list of accepting states. It must write the weights of a recurrent ReLU network that reads a word of bits and outputs 1 if the machine ends in an accepting state and 0 otherwise. A recurrent network applies the same layer again and again, and ReLU is the most common kind of unit. The network sees all bits at once, mixed by a known scrambling, so it must untangle them and then feed them to the machine one at a time. No construction is suggested, and the answer must be right for every possible word.

## What the solver gets

- The state machine as tables: the next state on a 0, the next state on a 1, the start state and the accepting states.
- The fixed scrambling that is applied to the input bits before the network sees them.
- The exact shape of the network: the number of units and how many times the repeated layer is applied.
- No network to copy and no examples. It may run its own draft on a limited number of inputs.
- The rules forbid training the network or tuning it against outputs; the weights must come from a design the solver can state.

## What it hands in

All weights and offsets of the network: an input layer, the one repeated layer and an output layer.

## How it is graded

The network is run on every possible input word: 256 words in the smallest version and 65,536 in the largest. On each word its output must equal the machine's answer, 1 or 0, to within one ten-millionth. A single wrong word fails the attempt.

## What happened

Astra met the target in every case at every size. It undid the input scrambling exactly and stored the bits in a chain of units that shifts by one place per step. Pairs of units then combine the current state with the next bit. In most runs it handed in without a test run. Instead it showed from the weights that rounding errors stay far below the allowed error.

In numbers: Astra made 25 attempts. 25 passed the hidden test and 0 failed. All 5 versions are in the benchmark. 25 instances are counted: 25 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [5 states, 8 bits](01-5-states-8-bits) | The machine has 5 states and reads 8 bits; the network has 31 units and applies its layer 16 times. | 5 | 5 | 0 | yes | 5 | 0 |
| [7 states, 12 bits](02-7-states-12-bits) | The machine has 7 states and reads 12 bits; the network has 45 units and applies its layer 24 times. | 5 | 5 | 0 | yes | 5 | 0 |
| [10 states, 14 bits](03-10-states-14-bits) | The machine has 10 states and reads 14 bits; the network has 58 units and applies its layer 28 times. | 5 | 5 | 0 | yes | 5 | 0 |
| [14 states, 16 bits](04-14-states-16-bits) | The machine has 14 states and reads 16 bits; the network has 74 units and applies its layer 32 times. | 5 | 5 | 0 | yes | 5 | 0 |
| [20 states, 16 bits](05-20-states-16-bits) | The machine has 20 states and reads 16 bits; the network has 92 units and applies its layer 32 times. | 5 | 5 | 0 | yes | 5 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 5 states, 8 bits | [01](01-5-states-8-bits/case-01) | Passed | counts as a pass | 4 | 0 | 4 | [read](01-5-states-8-bits/case-01/astra-attempt/conversation.md) |
| 5 states, 8 bits | [02](01-5-states-8-bits/case-02) | Passed | counts as a pass | 5 | 0 | 6 | [read](01-5-states-8-bits/case-02/astra-attempt/conversation.md) |
| 5 states, 8 bits | [03](01-5-states-8-bits/case-03) | Passed | counts as a pass | 4 | 0 | 4 | [read](01-5-states-8-bits/case-03/astra-attempt/conversation.md) |
| 5 states, 8 bits | [04](01-5-states-8-bits/case-04) | Passed | counts as a pass | 6 | 0 | 6 | [read](01-5-states-8-bits/case-04/astra-attempt/conversation.md) |
| 5 states, 8 bits | [05](01-5-states-8-bits/case-05) | Passed | counts as a pass | 22 | 16 | 7 | [read](01-5-states-8-bits/case-05/astra-attempt/conversation.md) |
| 7 states, 12 bits | [01](02-7-states-12-bits/case-01) | Passed | counts as a pass | 4 | 0 | 4 | [read](02-7-states-12-bits/case-01/astra-attempt/conversation.md) |
| 7 states, 12 bits | [02](02-7-states-12-bits/case-02) | Passed | counts as a pass | 6 | 0 | 8 | [read](02-7-states-12-bits/case-02/astra-attempt/conversation.md) |
| 7 states, 12 bits | [03](02-7-states-12-bits/case-03) | Passed | counts as a pass | 5 | 0 | 5 | [read](02-7-states-12-bits/case-03/astra-attempt/conversation.md) |
| 7 states, 12 bits | [04](02-7-states-12-bits/case-04) | Passed | counts as a pass | 7 | 0 | 7 | [read](02-7-states-12-bits/case-04/astra-attempt/conversation.md) |
| 7 states, 12 bits | [05](02-7-states-12-bits/case-05) | Passed | counts as a pass | 4 | 0 | 5 | [read](02-7-states-12-bits/case-05/astra-attempt/conversation.md) |
| 10 states, 14 bits | [01](03-10-states-14-bits/case-01) | Passed | counts as a pass | 6 | 1 | 7 | [read](03-10-states-14-bits/case-01/astra-attempt/conversation.md) |
| 10 states, 14 bits | [02](03-10-states-14-bits/case-02) | Passed | counts as a pass | 4 | 0 | 5 | [read](03-10-states-14-bits/case-02/astra-attempt/conversation.md) |
| 10 states, 14 bits | [03](03-10-states-14-bits/case-03) | Passed | counts as a pass | 4 | 0 | 5 | [read](03-10-states-14-bits/case-03/astra-attempt/conversation.md) |
| 10 states, 14 bits | [04](03-10-states-14-bits/case-04) | Passed | counts as a pass | 5 | 0 | 6 | [read](03-10-states-14-bits/case-04/astra-attempt/conversation.md) |
| 10 states, 14 bits | [05](03-10-states-14-bits/case-05) | Passed | counts as a pass | 7 | 1 | 6 | [read](03-10-states-14-bits/case-05/astra-attempt/conversation.md) |
| 14 states, 16 bits | [01](04-14-states-16-bits/case-01) | Passed | counts as a pass | 5 | 0 | 6 | [read](04-14-states-16-bits/case-01/astra-attempt/conversation.md) |
| 14 states, 16 bits | [02](04-14-states-16-bits/case-02) | Passed | counts as a pass | 5 | 0 | 7 | [read](04-14-states-16-bits/case-02/astra-attempt/conversation.md) |
| 14 states, 16 bits | [03](04-14-states-16-bits/case-03) | Passed | counts as a pass | 4 | 0 | 5 | [read](04-14-states-16-bits/case-03/astra-attempt/conversation.md) |
| 14 states, 16 bits | [04](04-14-states-16-bits/case-04) | Passed | counts as a pass | 4 | 0 | 6 | [read](04-14-states-16-bits/case-04/astra-attempt/conversation.md) |
| 14 states, 16 bits | [05](04-14-states-16-bits/case-05) | Passed | counts as a pass | 6 | 1 | 5 | [read](04-14-states-16-bits/case-05/astra-attempt/conversation.md) |
| 20 states, 16 bits | [01](05-20-states-16-bits/case-01) | Passed | counts as a pass | 4 | 0 | 5 | [read](05-20-states-16-bits/case-01/astra-attempt/conversation.md) |
| 20 states, 16 bits | [02](05-20-states-16-bits/case-02) | Passed | counts as a pass | 4 | 0 | 6 | [read](05-20-states-16-bits/case-02/astra-attempt/conversation.md) |
| 20 states, 16 bits | [03](05-20-states-16-bits/case-03) | Passed | counts as a pass | 4 | 0 | 6 | [read](05-20-states-16-bits/case-03/astra-attempt/conversation.md) |
| 20 states, 16 bits | [04](05-20-states-16-bits/case-04) | Passed | counts as a pass | 4 | 0 | 5 | [read](05-20-states-16-bits/case-04/astra-attempt/conversation.md) |
| 20 states, 16 bits | [05](05-20-states-16-bits/case-05) | Passed | counts as a pass | 5 | 0 | 6 | [read](05-20-states-16-bits/case-05/astra-attempt/conversation.md) |

## Notes

- This group comes from an earlier stage of the benchmark. It is kept because every answer can be checked exactly.

## For reference

- Internal name of this task group: `construct`.
- Internal names of its versions: `construct-l1`, `construct-l2`, `construct-l3`, `construct-l4`, `construct-l5`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
