# Implement the arithmetic program in an unusual network

*Category: Construct (build a network from a description).*

Write a recurrent network with zig-zag units, instead of standard ones, that reproduces a fully specified arithmetic program.

## The task

The program is of the same kind as in the standard version. It keeps 320 state numbers, runs 24 steps with four inputs per step, clips every result to the range from -1 to 1, and gives eight outputs at the end. The network to fill in is recurrent, with the same weights at every step, but its 640 units are unusual. They do not use the common ReLU function but a triangle wave, a zig-zag that rises and falls forever. The solver must make this repeating zig-zag behave exactly like clipping.

## What the solver gets

- The program's tables of numbers, and a proven limit on how large its intermediate values can get.
- The exact shape of the network to fill in.
- The exact formula of the zig-zag function.
- No trained network, no data and no examples.
- It may run its own draft on input sequences it makes itself, a limited number of times.
- The rules forbid training the network or tuning it against outputs; the weights must come from a design the solver can state.

## What it hands in

All weights and offsets of the network, including its starting state.

## How it is graded

The network is run on 48 hidden input sequences of 24 steps, with every input value between -1 and 1. On every sequence, each of the eight final outputs must match the program to within one ten-millionth.

## What happened

Astra met the target in every case. It scaled the numbers down so that they stay on one bend of the zig-zag, where a unit acts like an absolute value. Two such units per state number, combined, reproduce the clipping exactly. It also computed a bound on rounding error from the weights and ran no tests.

In numbers: Astra made 5 attempts. 5 passed the hidden test and 0 failed. This task is in the benchmark. 5 instances are counted: 5 passed and 0 failed.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Passed | counts as a pass | 5 | 0 | 5 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Passed | counts as a pass | 4 | 0 | 3 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Passed | counts as a pass | 4 | 0 | 3 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Passed | counts as a pass | 4 | 0 | 4 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Passed | counts as a pass | 5 | 0 | 4 | [read](case-05/astra-attempt/conversation.md) |

## Notes

- This group comes from an earlier stage of the benchmark.

## For reference

- Internal name of this task group: `construct__symbolic__nonstandard`.
- Internal names of its versions: `construct__symbolic__nonstandard__l0`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
