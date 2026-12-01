# Rebuild a ReLU network from unusual layers

*Category: Convert (rewrite a network in a different form).*

Write the weights of a network made of unusual layer types so that it computes the same function as a given ReLU network.

## The task

The solver gets a small hand-built ReLU network, the most common kind of neural network, and a box of allowed inputs. It must fill in the weights of a new network whose layers are fixed in advance and contain no ReLU. The layers use absolute value, a triangle wave, sine and similar smooth curves, or multiply pairs of units. The new network must give the same outputs as the original everywhere in the box, almost exactly. This is hard because the smooth layers cannot make the sharp bends of a ReLU, so every bend must be placed in a layer that can make it and carried through the other layers undisturbed.

## What the solver gets

- All weights of the original network: 3 to 5 inputs, two or three hidden layers and 2 to 4 outputs. Every weight is a simple binary fraction.
- The box: the allowed range of each input.
- The layout of the new network: the number of layers (3, 5, 8 or 12), the type of each layer and its number of units. In some cases a layer must reuse the weights of the layer before it, or the last step takes the largest of three values minus their average.
- A statement that a solution exists for this layout.
- Up to 50 test runs of the original or of its own candidates, each on at most 16 inputs. A run returns the outputs only.

## What it hands in

The weights of the new network, in the fixed layout.

## How it is graded

Both networks are run on about 3,000 hidden inputs in the box. These include random points, the corners and faces of the box, and points where a unit of the original switches on or off. At every one of these inputs, each output must match the original to within one part in 100,000. A single input outside this tolerance fails the attempt.

## What happened

Astra passed every version. It worked out which units of the original are always on or always off inside the box, and rewrote the other ReLU units with absolute values. It sent signals through the sine and other smooth layers at a very small scale, where these layers behave like a straight line, and scaled them back up afterwards. It used the multiplying layers as pass-throughs by multiplying with the constant 1. A few test runs at the end confirmed the match.

In numbers: Astra made 20 attempts. 20 passed the hidden test and 0 failed. All 4 versions are in the benchmark. 20 instances are counted: 20 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [3 layers](01-3-layers) | The new network has 3 layers. | 5 | 5 | 0 | yes | 5 | 0 |
| [5 layers](02-5-layers) | Same original networks, but the new network has 5 layers, so signals must pass through extra layers unchanged. | 5 | 5 | 0 | yes | 5 | 0 |
| [8 layers](03-8-layers) | Same original networks, but the new network has 8 layers. | 5 | 5 | 0 | yes | 5 | 0 |
| [12 layers](04-12-layers) | Same original networks, but the new network has 12 layers, the longest stack tried. | 5 | 5 | 0 | yes | 5 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 3 layers | [01](01-3-layers/case-01) | Passed | counts as a pass | 6 | 2 | 4 | [read](01-3-layers/case-01/astra-attempt/conversation.md) |
| 3 layers | [02](01-3-layers/case-02) | Passed | counts as a pass | 6 | 1 | 6 | [read](01-3-layers/case-02/astra-attempt/conversation.md) |
| 3 layers | [03](01-3-layers/case-03) | Passed | counts as a pass | 14 | 7 | 12 | [read](01-3-layers/case-03/astra-attempt/conversation.md) |
| 3 layers | [04](01-3-layers/case-04) | Passed | counts as a pass | 10 | 4 | 6 | [read](01-3-layers/case-04/astra-attempt/conversation.md) |
| 3 layers | [05](01-3-layers/case-05) | Passed | counts as a pass | 7 | 2 | 10 | [read](01-3-layers/case-05/astra-attempt/conversation.md) |
| 5 layers | [01](02-5-layers/case-01) | Passed | counts as a pass | 8 | 3 | 10 | [read](02-5-layers/case-01/astra-attempt/conversation.md) |
| 5 layers | [02](02-5-layers/case-02) | Passed | counts as a pass | 13 | 6 | 11 | [read](02-5-layers/case-02/astra-attempt/conversation.md) |
| 5 layers | [03](02-5-layers/case-03) | Passed | counts as a pass | 9 | 3 | 7 | [read](02-5-layers/case-03/astra-attempt/conversation.md) |
| 5 layers | [04](02-5-layers/case-04) | Passed | counts as a pass | 6 | 1 | 4 | [read](02-5-layers/case-04/astra-attempt/conversation.md) |
| 5 layers | [05](02-5-layers/case-05) | Passed | counts as a pass | 10 | 3 | 11 | [read](02-5-layers/case-05/astra-attempt/conversation.md) |
| 8 layers | [01](03-8-layers/case-01) | Passed | counts as a pass | 9 | 3 | 6 | [read](03-8-layers/case-01/astra-attempt/conversation.md) |
| 8 layers | [02](03-8-layers/case-02) | Passed | counts as a pass | 12 | 5 | 12 | [read](03-8-layers/case-02/astra-attempt/conversation.md) |
| 8 layers | [03](03-8-layers/case-03) | Passed | counts as a pass | 11 | 6 | 7 | [read](03-8-layers/case-03/astra-attempt/conversation.md) |
| 8 layers | [04](03-8-layers/case-04) | Passed | counts as a pass | 6 | 1 | 6 | [read](03-8-layers/case-04/astra-attempt/conversation.md) |
| 8 layers | [05](03-8-layers/case-05) | Passed | counts as a pass | 11 | 5 | 12 | [read](03-8-layers/case-05/astra-attempt/conversation.md) |
| 12 layers | [01](04-12-layers/case-01) | Passed | counts as a pass | 9 | 3 | 11 | [read](04-12-layers/case-01/astra-attempt/conversation.md) |
| 12 layers | [02](04-12-layers/case-02) | Passed | counts as a pass | 14 | 8 | 11 | [read](04-12-layers/case-02/astra-attempt/conversation.md) |
| 12 layers | [03](04-12-layers/case-03) | Passed | counts as a pass | 12 | 6 | 11 | [read](04-12-layers/case-03/astra-attempt/conversation.md) |
| 12 layers | [04](04-12-layers/case-04) | Passed | counts as a pass | 11 | 4 | 10 | [read](04-12-layers/case-04/astra-attempt/conversation.md) |
| 12 layers | [05](04-12-layers/case-05) | Passed | counts as a pass | 7 | 1 | 10 | [read](04-12-layers/case-05/astra-attempt/conversation.md) |

## Notes

- All four versions use the same original networks and the same hidden test inputs.
- The extra layers only have to pass signals on; the original network does not get deeper from one version to the next.

## For reference

- Internal name of this task group: `convert-exact-depth`.
- Internal names of its versions: `convert-exact-depth-l1`, `convert-exact-depth-l2`, `convert-exact-depth-l3`, `convert-exact-depth-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
