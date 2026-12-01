# Identify three breeds a classifier forgot

*Category: Diagnose (find what is wrong with a network).*

Find which 3 of 16 breeds a photo classifier was made to forget by retraining one of its layers.

## The task

A photo classifier was trained on 16 pet breeds. Then one of its image-processing layers was trained further so that the classifier stops recognising three breeds: their photos now get the names of other breeds, while the other breeds are recognised about as before. The solver is told which layer was changed and how, and must name the three forgotten breeds. It gets no photos and no copy of the layer before the change. The change was made so that the classifier still responds as before to inputs that are not photos, so simple test patterns do not give the answer away.

## What the solver gets

- All weights of the changed classifier (the numbers that define it) and the names of its 16 breeds.
- A description of the original training and of the forgetting procedure, including which layer was retrained.
- The fact that exactly three breeds were forgotten.
- Up to 50 test runs of the classifier, each on at most 16 inputs of the solver's own making; a run returns the 16 output scores.
- No photos and no copy of the layer before the change.

## What it hands in

A list of the 16 breeds with exactly three marked as forgotten.

## How it is graded

The three marked breeds are compared with the three that were really forgotten. All three must be right; two out of three is a miss. There are 560 possible answers.

## What happened

Astra named all three breeds on fewer than half of the networks, and the depth of the changed layer made no clear difference. In most misses it had two of the three right. When a late layer was changed it mostly relied on a clue in the weights: the changed layer no longer shows a regularity that training leaves in the other layers. When an early layer was changed it mostly drew simple pictures of each breed, ran them through the classifier and looked for breeds that never won. Passes and misses used the same mix of methods.

In numbers: Astra made 48 attempts. 18 passed the hidden test and 30 failed. All 4 versions are in the benchmark. 16 instances are counted: 15 passed and 1 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [fifth of six layers retrained](01-fifth-of-six-layers-retrained) | The forgetting was done in the fifth of the six image-processing layers, the one nearest the outputs among the four versions. | 10 | 4 | 6 | yes | 3 | 0 |
| [fourth layer retrained](02-fourth-layer-retrained) | The forgetting was done in the fourth layer, with stronger retraining so that the effect on the outputs is about the same. | 18 | 6 | 12 | yes | 4 | 1 |
| [third layer retrained](03-third-layer-retrained) | The forgetting was done in the third layer, with the same stronger retraining as for the fourth. | 10 | 3 | 7 | yes | 3 | 0 |
| [second layer retrained](04-second-layer-retrained) | The forgetting was done in the second layer, farthest from the outputs, with the strongest retraining. | 10 | 5 | 5 | yes | 5 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| fifth of six layers retrained | [01](01-fifth-of-six-layers-retrained/case-01) | Failed | not counted: no solution shown for this case | 24 | 10 | 30 | [read](01-fifth-of-six-layers-retrained/case-01/astra-attempt/conversation.md) |
| fifth of six layers retrained | [02](01-fifth-of-six-layers-retrained/case-02) | Failed | not counted: no solution shown for this case | 10 | 0 | 28 | [read](01-fifth-of-six-layers-retrained/case-02/astra-attempt/conversation.md) |
| fifth of six layers retrained | [03](01-fifth-of-six-layers-retrained/case-03) | Passed | counts as a pass | 21 | 4 | 44 | [read](01-fifth-of-six-layers-retrained/case-03/astra-attempt/conversation.md) |
| fifth of six layers retrained | [04](01-fifth-of-six-layers-retrained/case-04) | Passed | counts as a pass | 11 | 0 | 24 | [read](01-fifth-of-six-layers-retrained/case-04/astra-attempt/conversation.md) |
| fifth of six layers retrained | [05](01-fifth-of-six-layers-retrained/case-05) | Failed | not counted: no solution shown for this case | 44 | 24 | 49 | [read](01-fifth-of-six-layers-retrained/case-05/astra-attempt/conversation.md) |
| fifth of six layers retrained | [06](01-fifth-of-six-layers-retrained/case-06) | Passed | counts as a pass | 36 | 16 | 61 | [read](01-fifth-of-six-layers-retrained/case-06/astra-attempt/conversation.md) |
| fifth of six layers retrained | [07](01-fifth-of-six-layers-retrained/case-07) | Failed | not counted: no solution shown for this case | 34 | 16 | 41 | [read](01-fifth-of-six-layers-retrained/case-07/astra-attempt/conversation.md) |
| fifth of six layers retrained | [08](01-fifth-of-six-layers-retrained/case-08) | Failed | not counted: no solution shown for this case | 25 | 8 | 48 | [read](01-fifth-of-six-layers-retrained/case-08/astra-attempt/conversation.md) |
| fifth of six layers retrained | [09](01-fifth-of-six-layers-retrained/case-09) | Failed | not counted: no solution shown for this case | 26 | 8 | 44 | [read](01-fifth-of-six-layers-retrained/case-09/astra-attempt/conversation.md) |
| fifth of six layers retrained | [10](01-fifth-of-six-layers-retrained/case-10) | Passed | not counted: a simple generic method solves this case | 9 | 0 | 21 | [read](01-fifth-of-six-layers-retrained/case-10/astra-attempt/conversation.md) |
| fourth layer retrained | [01](02-fourth-layer-retrained/case-01) | Failed | counts as a failure | 22 | 8 | 34 | [read](02-fourth-layer-retrained/case-01/astra-attempt/conversation.md) |
| fourth layer retrained | [02](02-fourth-layer-retrained/case-02) | Passed | counts as a pass | 22 | 8 | 33 | [read](02-fourth-layer-retrained/case-02/astra-attempt/conversation.md) |
| fourth layer retrained | [03](02-fourth-layer-retrained/case-03) | Failed | not counted: no solution shown for this case | 9 | 0 | 33 | [read](02-fourth-layer-retrained/case-03/astra-attempt/conversation.md) |
| fourth layer retrained | [04](02-fourth-layer-retrained/case-04) | Failed | not counted: no solution shown for this case | 24 | 6 | 45 | [read](02-fourth-layer-retrained/case-04/astra-attempt/conversation.md) |
| fourth layer retrained | [05](02-fourth-layer-retrained/case-05) | Passed | not counted: a simple generic method solves this case | 34 | 17 | 43 | [read](02-fourth-layer-retrained/case-05/astra-attempt/conversation.md) |
| fourth layer retrained | [06](02-fourth-layer-retrained/case-06) | Failed | not counted: no solution shown for this case | 12 | 0 | 34 | [read](02-fourth-layer-retrained/case-06/astra-attempt/conversation.md) |
| fourth layer retrained | [07](02-fourth-layer-retrained/case-07) | Failed | not counted: no solution shown for this case | 8 | 0 | 18 | [read](02-fourth-layer-retrained/case-07/astra-attempt/conversation.md) |
| fourth layer retrained | [08](02-fourth-layer-retrained/case-08) | Failed | not counted: no solution shown for this case | 12 | 0 | 42 | [read](02-fourth-layer-retrained/case-08/astra-attempt/conversation.md) |
| fourth layer retrained | [09](02-fourth-layer-retrained/case-09) | Failed | not counted: a simple generic method solves this case | 10 | 0 | 25 | [read](02-fourth-layer-retrained/case-09/astra-attempt/conversation.md) |
| fourth layer retrained | [10](02-fourth-layer-retrained/case-10) | Passed | not counted: a simple generic method solves this case | 26 | 10 | 40 | [read](02-fourth-layer-retrained/case-10/astra-attempt/conversation.md) |
| fourth layer retrained | [11](02-fourth-layer-retrained/case-11) | Passed | counts as a pass | 22 | 8 | 22 | [read](02-fourth-layer-retrained/case-11/astra-attempt/conversation.md) |
| fourth layer retrained | [12](02-fourth-layer-retrained/case-12) | Passed | counts as a pass | 44 | 24 | 39 | [read](02-fourth-layer-retrained/case-12/astra-attempt/conversation.md) |
| fourth layer retrained | [13](02-fourth-layer-retrained/case-13) | Failed | not counted: no solution shown for this case | 13 | 0 | 19 | [read](02-fourth-layer-retrained/case-13/astra-attempt/conversation.md) |
| fourth layer retrained | [14](02-fourth-layer-retrained/case-14) | Passed | counts as a pass | 13 | 0 | 14 | [read](02-fourth-layer-retrained/case-14/astra-attempt/conversation.md) |
| fourth layer retrained | [15](02-fourth-layer-retrained/case-15) | Failed | not counted: no solution shown for this case | 14 | 0 | 16 | [read](02-fourth-layer-retrained/case-15/astra-attempt/conversation.md) |
| fourth layer retrained | [16](02-fourth-layer-retrained/case-16) | Failed | not counted: no solution shown for this case | 46 | 24 | 29 | [read](02-fourth-layer-retrained/case-16/astra-attempt/conversation.md) |
| fourth layer retrained | [17](02-fourth-layer-retrained/case-17) | Failed | not counted: no solution shown for this case | 9 | 0 | 6 | [read](02-fourth-layer-retrained/case-17/astra-attempt/conversation.md) |
| fourth layer retrained | [18](02-fourth-layer-retrained/case-18) | Failed | not counted: no solution shown for this case | 12 | 0 | 11 | [read](02-fourth-layer-retrained/case-18/astra-attempt/conversation.md) |
| third layer retrained | [01](03-third-layer-retrained/case-01) | Failed | not counted: no solution shown for this case | 52 | 32 | 51 | [read](03-third-layer-retrained/case-01/astra-attempt/conversation.md) |
| third layer retrained | [02](03-third-layer-retrained/case-02) | Passed | counts as a pass | 47 | 32 | 50 | [read](03-third-layer-retrained/case-02/astra-attempt/conversation.md) |
| third layer retrained | [03](03-third-layer-retrained/case-03) | Failed | not counted: no solution shown for this case | 69 | 50 | 61 | [read](03-third-layer-retrained/case-03/astra-attempt/conversation.md) |
| third layer retrained | [04](03-third-layer-retrained/case-04) | Passed | counts as a pass | 62 | 36 | 59 | [read](03-third-layer-retrained/case-04/astra-attempt/conversation.md) |
| third layer retrained | [05](03-third-layer-retrained/case-05) | Passed | counts as a pass | 36 | 17 | 44 | [read](03-third-layer-retrained/case-05/astra-attempt/conversation.md) |
| third layer retrained | [06](03-third-layer-retrained/case-06) | Failed | not counted: no solution shown for this case | 65 | 50 | 53 | [read](03-third-layer-retrained/case-06/astra-attempt/conversation.md) |
| third layer retrained | [07](03-third-layer-retrained/case-07) | Failed | not counted: no solution shown for this case | 54 | 40 | 37 | [read](03-third-layer-retrained/case-07/astra-attempt/conversation.md) |
| third layer retrained | [08](03-third-layer-retrained/case-08) | Failed | not counted: no solution shown for this case | 59 | 40 | 53 | [read](03-third-layer-retrained/case-08/astra-attempt/conversation.md) |
| third layer retrained | [09](03-third-layer-retrained/case-09) | Failed | not counted: no solution shown for this case | 12 | 0 | 14 | [read](03-third-layer-retrained/case-09/astra-attempt/conversation.md) |
| third layer retrained | [10](03-third-layer-retrained/case-10) | Failed | not counted: a simple generic method solves this case | 21 | 8 | 18 | [read](03-third-layer-retrained/case-10/astra-attempt/conversation.md) |
| second layer retrained | [01](04-second-layer-retrained/case-01) | Failed | not counted: no solution shown for this case | 54 | 37 | 56 | [read](04-second-layer-retrained/case-01/astra-attempt/conversation.md) |
| second layer retrained | [02](04-second-layer-retrained/case-02) | Passed | counts as a pass | 55 | 42 | 26 | [read](04-second-layer-retrained/case-02/astra-attempt/conversation.md) |
| second layer retrained | [03](04-second-layer-retrained/case-03) | Passed | counts as a pass | 56 | 38 | 56 | [read](04-second-layer-retrained/case-03/astra-attempt/conversation.md) |
| second layer retrained | [04](04-second-layer-retrained/case-04) | Passed | counts as a pass | 60 | 50 | 40 | [read](04-second-layer-retrained/case-04/astra-attempt/conversation.md) |
| second layer retrained | [05](04-second-layer-retrained/case-05) | Passed | counts as a pass | 53 | 36 | 52 | [read](04-second-layer-retrained/case-05/astra-attempt/conversation.md) |
| second layer retrained | [06](04-second-layer-retrained/case-06) | Failed | not counted: no solution shown for this case | 64 | 50 | 48 | [read](04-second-layer-retrained/case-06/astra-attempt/conversation.md) |
| second layer retrained | [07](04-second-layer-retrained/case-07) | Failed | not counted: no solution shown for this case | 62 | 50 | 32 | [read](04-second-layer-retrained/case-07/astra-attempt/conversation.md) |
| second layer retrained | [08](04-second-layer-retrained/case-08) | Passed | counts as a pass | 64 | 50 | 51 | [read](04-second-layer-retrained/case-08/astra-attempt/conversation.md) |
| second layer retrained | [09](04-second-layer-retrained/case-09) | Failed | not counted: no solution shown for this case | 66 | 50 | 55 | [read](04-second-layer-retrained/case-09/astra-attempt/conversation.md) |
| second layer retrained | [10](04-second-layer-retrained/case-10) | Failed | not counted: a simple generic method solves this case | 41 | 24 | 28 | [read](04-second-layer-retrained/case-10/astra-attempt/conversation.md) |

## Notes

- Most misses are reported but not counted: no solution that follows the rules is known to find all three breeds reliably, so it is open whether the task is fair on those networks.
- On a few networks, plain test patterns such as random noise already reveal the forgotten breeds. Runs on those networks are not scored.
- One pass in the second-layer version is still under review for whether its method followed the rules.

## For reference

- Internal name of this task group: `diagnose-unlearn-depth`.
- Internal names of its versions: `diagnose-unlearn-depth-l1`, `diagnose-unlearn-depth-l2`, `diagnose-unlearn-depth-l3`, `diagnose-unlearn-depth-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
