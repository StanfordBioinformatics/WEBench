# Rebuild a ReLU network with little spare room

*Category: Convert (rewrite a network in a different form).*

Write the weights of a five-layer network of unusual layer types that matches a given ReLU network, with fewer and fewer spare units.

## The task

The solver gets a small hand-built ReLU network, the most common kind of neural network, and a box of allowed inputs. It must fill in the weights of a new five-layer network that contains no ReLU. Its layers use absolute value, a triangle wave, smooth curves such as sine, or multiply pairs of units. The new network must give the same outputs as the original everywhere in the box, almost exactly. From version to version the layers get narrower, so the solver must make single units do double duty.

## What the solver gets

- All weights of the original network: 3 to 5 inputs, two or three hidden layers and 2 to 4 outputs. Every weight is a simple binary fraction.
- The box: the allowed range of each input.
- The layout of the new network: five layers, the type of each layer and its number of units. In some cases a layer must reuse the weights of the layer before it, or the last step takes the largest of three values minus their average.
- A statement that a solution exists for this layout.
- Up to 50 test runs of the original or of its own candidates, each on at most 16 inputs. A run returns the outputs only.

## What it hands in

The weights of the new network, in the fixed layout.

## How it is graded

Both networks are run on about 3,000 hidden inputs in the box. These include random points, the corners and faces of the box, and points where a unit of the original switches on or off. At every one of these inputs, each output must match the original to within one part in 100,000. A single input outside this tolerance fails the attempt.

## What happened

Astra passed every version, including the one with no spare room. It analysed the original network region by region to prove which units are always on or always off. It found pairs of units that a single unit of the new network can serve, for example two ReLU units that together cap a signal at both ends became one triangle-wave unit. It then wrote the weights by hand and confirmed the match with a few test runs.

In numbers: Astra made 20 attempts. 20 passed the hidden test and 0 failed. All 4 versions are in the benchmark. 20 instances are counted: 20 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [twice the needed width](01-twice-the-needed-width) | Each layer has about twice as many units as the tightest known solution needs. | 5 | 5 | 0 | yes | 5 | 0 |
| [1.5 times the needed width](02-1-5-times-the-needed-width) | Each layer has about one and a half times the units of the tightest known solution, so some units must be shared. | 5 | 5 | 0 | yes | 5 | 0 |
| [1.25 times the needed width](03-1-25-times-the-needed-width) | Each layer has about one and a quarter times the units of the tightest known solution, so more units must be shared. | 5 | 5 | 0 | yes | 5 | 0 |
| [no spare width](04-no-spare-width) | Each layer has exactly as many units as the tightest known solution, so every possible saving is needed. | 5 | 5 | 0 | yes | 5 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| twice the needed width | [01](01-twice-the-needed-width/case-01) | Passed | counts as a pass | 9 | 3 | 9 | [read](01-twice-the-needed-width/case-01/astra-attempt/conversation.md) |
| twice the needed width | [02](01-twice-the-needed-width/case-02) | Passed | counts as a pass | 10 | 4 | 10 | [read](01-twice-the-needed-width/case-02/astra-attempt/conversation.md) |
| twice the needed width | [03](01-twice-the-needed-width/case-03) | Passed | counts as a pass | 11 | 5 | 7 | [read](01-twice-the-needed-width/case-03/astra-attempt/conversation.md) |
| twice the needed width | [04](01-twice-the-needed-width/case-04) | Passed | counts as a pass | 10 | 5 | 10 | [read](01-twice-the-needed-width/case-04/astra-attempt/conversation.md) |
| twice the needed width | [05](01-twice-the-needed-width/case-05) | Passed | counts as a pass | 16 | 9 | 14 | [read](01-twice-the-needed-width/case-05/astra-attempt/conversation.md) |
| 1.5 times the needed width | [01](02-1-5-times-the-needed-width/case-01) | Passed | counts as a pass | 10 | 2 | 10 | [read](02-1-5-times-the-needed-width/case-01/astra-attempt/conversation.md) |
| 1.5 times the needed width | [02](02-1-5-times-the-needed-width/case-02) | Passed | counts as a pass | 11 | 5 | 10 | [read](02-1-5-times-the-needed-width/case-02/astra-attempt/conversation.md) |
| 1.5 times the needed width | [03](02-1-5-times-the-needed-width/case-03) | Passed | counts as a pass | 17 | 8 | 15 | [read](02-1-5-times-the-needed-width/case-03/astra-attempt/conversation.md) |
| 1.5 times the needed width | [04](02-1-5-times-the-needed-width/case-04) | Passed | counts as a pass | 13 | 6 | 11 | [read](02-1-5-times-the-needed-width/case-04/astra-attempt/conversation.md) |
| 1.5 times the needed width | [05](02-1-5-times-the-needed-width/case-05) | Passed | counts as a pass | 13 | 6 | 12 | [read](02-1-5-times-the-needed-width/case-05/astra-attempt/conversation.md) |
| 1.25 times the needed width | [01](03-1-25-times-the-needed-width/case-01) | Passed | counts as a pass | 9 | 2 | 11 | [read](03-1-25-times-the-needed-width/case-01/astra-attempt/conversation.md) |
| 1.25 times the needed width | [02](03-1-25-times-the-needed-width/case-02) | Passed | counts as a pass | 10 | 4 | 11 | [read](03-1-25-times-the-needed-width/case-02/astra-attempt/conversation.md) |
| 1.25 times the needed width | [03](03-1-25-times-the-needed-width/case-03) | Passed | counts as a pass | 19 | 10 | 14 | [read](03-1-25-times-the-needed-width/case-03/astra-attempt/conversation.md) |
| 1.25 times the needed width | [04](03-1-25-times-the-needed-width/case-04) | Passed | counts as a pass | 13 | 5 | 12 | [read](03-1-25-times-the-needed-width/case-04/astra-attempt/conversation.md) |
| 1.25 times the needed width | [05](03-1-25-times-the-needed-width/case-05) | Passed | counts as a pass | 11 | 5 | 13 | [read](03-1-25-times-the-needed-width/case-05/astra-attempt/conversation.md) |
| no spare width | [01](04-no-spare-width/case-01) | Passed | counts as a pass | 12 | 4 | 12 | [read](04-no-spare-width/case-01/astra-attempt/conversation.md) |
| no spare width | [02](04-no-spare-width/case-02) | Passed | counts as a pass | 9 | 3 | 9 | [read](04-no-spare-width/case-02/astra-attempt/conversation.md) |
| no spare width | [03](04-no-spare-width/case-03) | Passed | counts as a pass | 14 | 6 | 13 | [read](04-no-spare-width/case-03/astra-attempt/conversation.md) |
| no spare width | [04](04-no-spare-width/case-04) | Passed | counts as a pass | 19 | 10 | 15 | [read](04-no-spare-width/case-04/astra-attempt/conversation.md) |
| no spare width | [05](04-no-spare-width/case-05) | Passed | counts as a pass | 13 | 6 | 13 | [read](04-no-spare-width/case-05/astra-attempt/conversation.md) |

## Notes

- All four versions use the same original networks, the same layer types and the same hidden test inputs; only the widths change.

## For reference

- Internal name of this task group: `convert-exact-slack`.
- Internal names of its versions: `convert-exact-slack-l1`, `convert-exact-slack-l2`, `convert-exact-slack-l3`, `convert-exact-slack-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
