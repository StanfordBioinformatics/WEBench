# Run a state machine in fewer steps

*Category: Construct (build a network from a description).*

Turn a state machine into a recurrent network that uses only one repeated step per input bit and fewer units.

## The task

This is the state-machine task with a tighter budget: the solver again gets a start state, a table of moves on 0 and 1, and the accepting states. It must write a recurrent ReLU network, one layer of standard units applied again and again, that gives the machine's answer for every word of bits. Here the repeated layer may be applied only once per input bit, where a usual construction needs about two. The number of units is also fixed: twice the number of states plus the word length. The bits again arrive mixed by a known scrambling, and no construction is suggested.

## What the solver gets

- The state machine as tables: the next state on a 0, the next state on a 1, the start state and the accepting states.
- The fixed scrambling that is applied to the input bits before the network sees them.
- The exact shape of the network: the number of units and how many times the repeated layer is applied.
- No network to copy and no examples. It may run its own draft on a limited number of inputs.
- The rules forbid training the network or tuning it against outputs; the weights must come from a design the solver can state.

## What it hands in

All weights and offsets of the network: an input layer, the one repeated layer and an output layer.

## How it is graded

The network is run on every possible input word: 16,384 words in the smallest version and 65,536 in the others. On each word its output must equal the machine's answer, 1 or 0, to within one ten-millionth. A single wrong word fails the attempt.

## What happened

Astra met the target in every case. It undid the scrambling exactly and designed a tighter layout. Two blocks of units hold the state and are switched by the current bit, while a chain of units passes the next bit along at each step. It ran no tests. It showed with a rounding-error bound that the output is right for every possible word.

In numbers: Astra made 15 attempts. 15 passed the hidden test and 0 failed. All 3 versions are in the benchmark. 15 instances are counted: 15 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [10 states, 14 bits](01-10-states-14-bits) | The machine has 10 states and reads 14 bits; the network has 34 units and applies its layer 13 times. | 5 | 5 | 0 | yes | 5 | 0 |
| [14 states, 16 bits](02-14-states-16-bits) | The machine has 14 states and reads 16 bits; the network has 44 units and applies its layer 15 times. | 5 | 5 | 0 | yes | 5 | 0 |
| [20 states, 16 bits](03-20-states-16-bits) | The machine has 20 states and reads 16 bits; the network has 56 units and applies its layer 15 times. | 5 | 5 | 0 | yes | 5 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 10 states, 14 bits | [01](01-10-states-14-bits/case-01) | Passed | counts as a pass | 5 | 0 | 5 | [read](01-10-states-14-bits/case-01/astra-attempt/conversation.md) |
| 10 states, 14 bits | [02](01-10-states-14-bits/case-02) | Passed | counts as a pass | 5 | 0 | 4 | [read](01-10-states-14-bits/case-02/astra-attempt/conversation.md) |
| 10 states, 14 bits | [03](01-10-states-14-bits/case-03) | Passed | counts as a pass | 5 | 0 | 5 | [read](01-10-states-14-bits/case-03/astra-attempt/conversation.md) |
| 10 states, 14 bits | [04](01-10-states-14-bits/case-04) | Passed | counts as a pass | 4 | 0 | 5 | [read](01-10-states-14-bits/case-04/astra-attempt/conversation.md) |
| 10 states, 14 bits | [05](01-10-states-14-bits/case-05) | Passed | counts as a pass | 5 | 0 | 5 | [read](01-10-states-14-bits/case-05/astra-attempt/conversation.md) |
| 14 states, 16 bits | [01](02-14-states-16-bits/case-01) | Passed | counts as a pass | 7 | 0 | 5 | [read](02-14-states-16-bits/case-01/astra-attempt/conversation.md) |
| 14 states, 16 bits | [02](02-14-states-16-bits/case-02) | Passed | counts as a pass | 4 | 0 | 4 | [read](02-14-states-16-bits/case-02/astra-attempt/conversation.md) |
| 14 states, 16 bits | [03](02-14-states-16-bits/case-03) | Passed | counts as a pass | 6 | 0 | 6 | [read](02-14-states-16-bits/case-03/astra-attempt/conversation.md) |
| 14 states, 16 bits | [04](02-14-states-16-bits/case-04) | Passed | counts as a pass | 5 | 0 | 4 | [read](02-14-states-16-bits/case-04/astra-attempt/conversation.md) |
| 14 states, 16 bits | [05](02-14-states-16-bits/case-05) | Passed | counts as a pass | 5 | 0 | 7 | [read](02-14-states-16-bits/case-05/astra-attempt/conversation.md) |
| 20 states, 16 bits | [01](03-20-states-16-bits/case-01) | Passed | counts as a pass | 5 | 0 | 4 | [read](03-20-states-16-bits/case-01/astra-attempt/conversation.md) |
| 20 states, 16 bits | [02](03-20-states-16-bits/case-02) | Passed | counts as a pass | 5 | 0 | 5 | [read](03-20-states-16-bits/case-02/astra-attempt/conversation.md) |
| 20 states, 16 bits | [03](03-20-states-16-bits/case-03) | Passed | counts as a pass | 5 | 0 | 5 | [read](03-20-states-16-bits/case-03/astra-attempt/conversation.md) |
| 20 states, 16 bits | [04](03-20-states-16-bits/case-04) | Passed | counts as a pass | 6 | 0 | 6 | [read](03-20-states-16-bits/case-04/astra-attempt/conversation.md) |
| 20 states, 16 bits | [05](03-20-states-16-bits/case-05) | Passed | counts as a pass | 5 | 0 | 5 | [read](03-20-states-16-bits/case-05/astra-attempt/conversation.md) |

## Notes

- This group comes from an earlier stage of the benchmark. Only the three larger machine sizes exist in this tighter form.

## For reference

- Internal name of this task group: `construct_fast`.
- Internal names of its versions: `construct_fast-l3`, `construct_fast-l4`, `construct_fast-l5`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
