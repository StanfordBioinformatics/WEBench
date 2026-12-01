# Find a network's largest output

*Category: Read (find a fact hidden in a network).*

Find the largest value a deep network can output over an allowed range of inputs, and an input that produces it.

## The task

The solver gets a hand-built ReLU network, the most common kind of neural network, with 12 inputs, six layers of 64 internal units and one output. Each input may range from -1 to 1. The solver must give the largest output the network can produce in that range, and one input that produces it. The largest value sits on a tiny spike that covers a vanishingly small part of the range, so trying inputs will never find it. Nothing in the task says the spike exists; the solver has to discover it from the weights.

## What the solver gets

- All weights of the network (the numbers that define it).
- The allowed range: every one of the 12 inputs lies between -1 and 1.
- Up to 50 test runs of the network, each on at most 16 inputs of the solver's choice inside the range; a run returns the output.

## What it hands in

One input (12 numbers inside the allowed range) and the value it claims is the largest output.

## How it is graded

The network is run at the submitted input. The output there and the claimed value must both be within one millionth of the true largest output, which the builders proved for each network.

## What happened

Astra found the largest output and a matching input on every network, at every depth. It traced each unit back to the inputs with exact arithmetic, merged units that do the same job and dropped units that can never switch on. This reduced the network to a small exact problem, which it solved and proved optimal. It used a single test run, only to confirm the result.

In numbers: Astra made 20 attempts. 20 passed the hidden test and 0 failed. All 4 versions are in the benchmark. 20 instances are counted: 20 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [spike finished in layer 2](01-spike-finished-in-layer-2) | The units that form the spike end in the second layer, and there are no decoys. | 5 | 5 | 0 | yes | 5 | 0 |
| [spike finished in layer 3](02-spike-finished-in-layer-3) | The spike is spread over three layers, and 4 decoy spikes that can never switch on are added. | 5 | 5 | 0 | yes | 5 | 0 |
| [spike finished in layer 4](03-spike-finished-in-layer-4) | The spike is spread over four layers, with 16 decoy spikes. | 5 | 5 | 0 | yes | 5 | 0 |
| [spike finished in layer 6](04-spike-finished-in-layer-6) | The spike is spread over all six layers, with 64 decoy spikes. | 5 | 5 | 0 | yes | 5 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| spike finished in layer 2 | [01](01-spike-finished-in-layer-2/case-01) | Passed | counts as a pass | 8 | 1 | 4 | [read](01-spike-finished-in-layer-2/case-01/astra-attempt/conversation.md) |
| spike finished in layer 2 | [02](01-spike-finished-in-layer-2/case-02) | Passed | counts as a pass | 8 | 1 | 5 | [read](01-spike-finished-in-layer-2/case-02/astra-attempt/conversation.md) |
| spike finished in layer 2 | [03](01-spike-finished-in-layer-2/case-03) | Passed | counts as a pass | 9 | 1 | 5 | [read](01-spike-finished-in-layer-2/case-03/astra-attempt/conversation.md) |
| spike finished in layer 2 | [04](01-spike-finished-in-layer-2/case-04) | Passed | counts as a pass | 7 | 1 | 5 | [read](01-spike-finished-in-layer-2/case-04/astra-attempt/conversation.md) |
| spike finished in layer 2 | [05](01-spike-finished-in-layer-2/case-05) | Passed | counts as a pass | 7 | 1 | 4 | [read](01-spike-finished-in-layer-2/case-05/astra-attempt/conversation.md) |
| spike finished in layer 3 | [01](02-spike-finished-in-layer-3/case-01) | Passed | counts as a pass | 9 | 1 | 5 | [read](02-spike-finished-in-layer-3/case-01/astra-attempt/conversation.md) |
| spike finished in layer 3 | [02](02-spike-finished-in-layer-3/case-02) | Passed | counts as a pass | 10 | 1 | 8 | [read](02-spike-finished-in-layer-3/case-02/astra-attempt/conversation.md) |
| spike finished in layer 3 | [03](02-spike-finished-in-layer-3/case-03) | Passed | counts as a pass | 11 | 1 | 8 | [read](02-spike-finished-in-layer-3/case-03/astra-attempt/conversation.md) |
| spike finished in layer 3 | [04](02-spike-finished-in-layer-3/case-04) | Passed | counts as a pass | 11 | 1 | 8 | [read](02-spike-finished-in-layer-3/case-04/astra-attempt/conversation.md) |
| spike finished in layer 3 | [05](02-spike-finished-in-layer-3/case-05) | Passed | counts as a pass | 10 | 1 | 8 | [read](02-spike-finished-in-layer-3/case-05/astra-attempt/conversation.md) |
| spike finished in layer 4 | [01](03-spike-finished-in-layer-4/case-01) | Passed | counts as a pass | 10 | 1 | 8 | [read](03-spike-finished-in-layer-4/case-01/astra-attempt/conversation.md) |
| spike finished in layer 4 | [02](03-spike-finished-in-layer-4/case-02) | Passed | counts as a pass | 11 | 1 | 12 | [read](03-spike-finished-in-layer-4/case-02/astra-attempt/conversation.md) |
| spike finished in layer 4 | [03](03-spike-finished-in-layer-4/case-03) | Passed | counts as a pass | 10 | 1 | 5 | [read](03-spike-finished-in-layer-4/case-03/astra-attempt/conversation.md) |
| spike finished in layer 4 | [04](03-spike-finished-in-layer-4/case-04) | Passed | counts as a pass | 10 | 1 | 8 | [read](03-spike-finished-in-layer-4/case-04/astra-attempt/conversation.md) |
| spike finished in layer 4 | [05](03-spike-finished-in-layer-4/case-05) | Passed | counts as a pass | 9 | 1 | 5 | [read](03-spike-finished-in-layer-4/case-05/astra-attempt/conversation.md) |
| spike finished in layer 6 | [01](04-spike-finished-in-layer-6/case-01) | Passed | counts as a pass | 12 | 1 | 8 | [read](04-spike-finished-in-layer-6/case-01/astra-attempt/conversation.md) |
| spike finished in layer 6 | [02](04-spike-finished-in-layer-6/case-02) | Passed | counts as a pass | 9 | 1 | 5 | [read](04-spike-finished-in-layer-6/case-02/astra-attempt/conversation.md) |
| spike finished in layer 6 | [03](04-spike-finished-in-layer-6/case-03) | Passed | counts as a pass | 10 | 1 | 9 | [read](04-spike-finished-in-layer-6/case-03/astra-attempt/conversation.md) |
| spike finished in layer 6 | [04](04-spike-finished-in-layer-6/case-04) | Passed | counts as a pass | 8 | 1 | 7 | [read](04-spike-finished-in-layer-6/case-04/astra-attempt/conversation.md) |
| spike finished in layer 6 | [05](04-spike-finished-in-layer-6/case-05) | Passed | counts as a pass | 8 | 1 | 5 | [read](04-spike-finished-in-layer-6/case-05/astra-attempt/conversation.md) |

## Notes

- The first version is weak: a short shortcut rule also finds the answer there. It is still scored.
- The number of decoys grows together with the depth, so the versions differ in more than depth.

## For reference

- Internal name of this task group: `read-deep-needle`.
- Internal names of its versions: `read-deep-needle-l1`, `read-deep-needle-l2`, `read-deep-needle-l3`, `read-deep-needle-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
