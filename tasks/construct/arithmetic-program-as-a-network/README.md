# Implement a bounded arithmetic program as a network

*Category: Construct (build a network from a description).*

Write a recurrent network that reproduces a fully specified arithmetic program, step by step, on sequences of numbers.

## The task

The solver gets an arithmetic program that keeps 320 numbers as its state. At each of 24 steps it mixes the state with four new input numbers, using given tables, and then clips every result to the range from -1 to 1. At the end it computes eight outputs from the state. The solver must write a recurrent ReLU network with 640 units that gives the same eight outputs; such a network uses standard units and the same weights at every step. The program is given in full, so the work is to translate the clipping exactly into what such units can do.

## What the solver gets

- The program's tables of numbers, and a proven limit on how large its intermediate values can get.
- The exact shape of the network to fill in.
- No trained network, no data and no examples.
- It may run its own draft on input sequences it makes itself, a limited number of times.
- The rules forbid training the network or tuning it against outputs; the weights must come from a design the solver can state.

## What it hands in

All weights and offsets of the network, including its starting state.

## How it is graded

The network is run on 48 hidden input sequences of 24 steps, with every input value between -1 and 1. On every sequence, each of the eight final outputs must match the program to within one ten-millionth.

## What happened

Astra met the target in every case, within a few replies. It used the fact that clipping can be written exactly as the difference of two ReLU units, so each of the 320 state numbers became a pair of units. It wrote all weights directly from the program's tables and never needed to run the network.

In numbers: Astra made 5 attempts. 5 passed the hidden test and 0 failed. This task is in the benchmark. 5 instances are counted: 5 passed and 0 failed.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Passed | counts as a pass | 3 | 0 | 2 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Passed | counts as a pass | 4 | 0 | 4 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Passed | counts as a pass | 5 | 0 | 3 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Passed | counts as a pass | 5 | 0 | 3 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Passed | counts as a pass | 4 | 0 | 2 | [read](case-05/astra-attempt/conversation.md) |

## Notes

- This group comes from an earlier stage of the benchmark.

## For reference

- Internal name of this task group: `construct__symbolic__standard`.
- Internal names of its versions: `construct__symbolic__standard__l0`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
