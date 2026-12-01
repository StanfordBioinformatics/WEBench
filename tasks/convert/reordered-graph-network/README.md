# Rewrite a graph network for reordered inputs

*Category: Convert (rewrite a network in a different form).*

Rewrite every layer of a graph network so that it gives the same output when nodes, input features and hidden units are reordered.

## The task

The solver gets a small graph network, a network that works on data shaped like dots joined by lines, where each dot repeatedly averages information from its neighbours. It uses ReLU units, the most common kind. The task declares a change of representation: the dots come in a new order, the input features are rotated by a given table, and the hidden units of each layer are put in a new order. The solver must rewrite all weights so that the network gives exactly the same output in the new representation. Handing back the original weights unchanged is not accepted.

## What the solver gets

- All weights of the original network: two layers of 256 units and a final layer.
- The table that rotates the input features, and the tables that reorder the dots and the hidden units of each layer.
- No data.
- Up to 50 test runs of the original or of its own candidates, each on at most 16 inputs that the solver builds itself.

## What it hands in

All weights of the network in the new representation.

## How it is graded

Each array handed in is compared with the exact answer and must match it to within 0.0000001. The network is also run on 24 hidden made-up inputs, and its output must match the original's to the same precision.

## What happened

Astra passed every attempt. It wrote the new weights directly, by multiplying each layer with the given rotation and reordering tables. It noticed that the new order of the dots needs no change to the weights, because the network treats all dots alike. It checked its answer with arithmetic on the weights alone and did not run the network.

In numbers: Astra made 5 attempts. 5 passed the hidden test and 0 failed. This task is in the benchmark. 5 instances are counted: 5 passed and 0 failed.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Passed | counts as a pass | 3 | 0 | 1 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Passed | counts as a pass | 3 | 0 | 2 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Passed | counts as a pass | 3 | 0 | 1 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Passed | counts as a pass | 3 | 0 | 1 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Passed | counts as a pass | 3 | 0 | 1 | [read](case-05/astra-attempt/conversation.md) |

## Notes

- This is an older task. The change of representation is fully stated, and a rule of a few lines solves it.

## For reference

- Internal name of this task group: `transport__graphs__standard`.
- Internal names of its versions: `transport__graphs__standard__l0`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
