# Adapt a classifier to an unknown sensor change

*Category: Adapt (make a network work under new conditions).*

Adjust a classifier of sensor readings for a new sensor whose readings are rotated, scaled and shifted by unknown amounts.

## The task

The solver gets a network that sorts sensor readings of 12 numbers into 8 classes. A new sensor reports the same cases differently: pairs of numbers are rotated and scaled, and all numbers are shifted, by unknown amounts. The solver must hand in a network that classifies the new readings about as well as the original classifies the old ones. Its only clues are a few unlabelled readings from the new sensor or, in some versions, a second network trained on that sensor for an unrelated job. With very few readings the change can barely be pinned down.

## What the solver gets

- All weights of the classifier, whose first layer stores the average and spread of the readings it was trained on.
- The form of the change: which six pairs of numbers are rotated and scaled together, and the allowed ranges of angle, scale and shift.
- Depending on the version: 64, 16, 8 or 4 unlabelled readings from the new sensor, or none.
- In two versions: the weights of a second network that was trained on new-sensor readings for a different task.
- No labels.
- Up to 50 test runs of the original network or a draft answer, on at most 16 readings each.

## What it hands in

A full set of weights for a classifier of the same shape, meant for readings of the new sensor.

## How it is graded

10,000 hidden cases are used, each with its true class, its old reading and its new reading. The accuracy of the handed-in network on the new readings is compared with the accuracy of the original on the old readings of the same cases. The solver passes when the loss of accuracy is at most 5 percentage points with 95% confidence.

## What happened

Astra passed on every network with 64 or 16 readings and whenever the second network was supplied. It compared the spread of the new readings, or the statistics stored in the second network, with those stored in the original classifier. From that it worked out each pair's rotation and scaling and folded the correction into the first layer, without any test run. With 8 readings and no second network it passed on fewer than half of the networks, and with 4 readings it almost always missed. Even there its estimates were closer than the designers' own method on nearly every network.

In numbers: Astra made 64 attempts. 47 passed the hidden test and 17 failed. All 6 versions are in the benchmark. 49 instances are counted: 47 passed and 2 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [64 readings](01-64-readings) | The solver gets 64 unlabelled readings from the new sensor. | 10 | 10 | 0 | yes | 10 | 0 |
| [16 readings](02-16-readings) | The solver gets 16 unlabelled readings from the new sensor. | 10 | 10 | 0 | yes | 10 | 0 |
| [4 readings plus helper network](03-4-readings-plus-helper-network) | The solver gets 4 readings and a second network that was trained on the new sensor for an unrelated task. | 10 | 10 | 0 | yes | 10 | 0 |
| [helper network only](04-helper-network-only) | The solver gets no readings, only the second network. | 10 | 10 | 0 | yes | 10 | 0 |
| [8 readings](05-8-readings) | The solver gets 8 unlabelled readings and no second network. | 10 | 4 | 6 | yes | 4 | 0 |
| [4 readings](06-4-readings) | The solver gets 4 unlabelled readings and no second network. | 14 | 3 | 11 | yes | 3 | 2 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 64 readings | [01](01-64-readings/case-01) | Passed | counts as a pass | 8 | 0 | 10 | [read](01-64-readings/case-01/astra-attempt/conversation.md) |
| 64 readings | [02](01-64-readings/case-02) | Passed | counts as a pass | 6 | 0 | 9 | [read](01-64-readings/case-02/astra-attempt/conversation.md) |
| 64 readings | [03](01-64-readings/case-03) | Passed | counts as a pass | 7 | 0 | 10 | [read](01-64-readings/case-03/astra-attempt/conversation.md) |
| 64 readings | [04](01-64-readings/case-04) | Passed | counts as a pass | 9 | 0 | 11 | [read](01-64-readings/case-04/astra-attempt/conversation.md) |
| 64 readings | [05](01-64-readings/case-05) | Passed | counts as a pass | 6 | 0 | 8 | [read](01-64-readings/case-05/astra-attempt/conversation.md) |
| 64 readings | [06](01-64-readings/case-06) | Passed | counts as a pass | 7 | 0 | 10 | [read](01-64-readings/case-06/astra-attempt/conversation.md) |
| 64 readings | [07](01-64-readings/case-07) | Passed | counts as a pass | 6 | 0 | 8 | [read](01-64-readings/case-07/astra-attempt/conversation.md) |
| 64 readings | [08](01-64-readings/case-08) | Passed | counts as a pass | 6 | 0 | 9 | [read](01-64-readings/case-08/astra-attempt/conversation.md) |
| 64 readings | [09](01-64-readings/case-09) | Passed | counts as a pass | 6 | 0 | 10 | [read](01-64-readings/case-09/astra-attempt/conversation.md) |
| 64 readings | [10](01-64-readings/case-10) | Passed | counts as a pass | 6 | 0 | 10 | [read](01-64-readings/case-10/astra-attempt/conversation.md) |
| 16 readings | [01](02-16-readings/case-01) | Passed | counts as a pass | 6 | 0 | 9 | [read](02-16-readings/case-01/astra-attempt/conversation.md) |
| 16 readings | [02](02-16-readings/case-02) | Passed | counts as a pass | 6 | 0 | 8 | [read](02-16-readings/case-02/astra-attempt/conversation.md) |
| 16 readings | [03](02-16-readings/case-03) | Passed | counts as a pass | 7 | 0 | 11 | [read](02-16-readings/case-03/astra-attempt/conversation.md) |
| 16 readings | [04](02-16-readings/case-04) | Passed | counts as a pass | 7 | 0 | 9 | [read](02-16-readings/case-04/astra-attempt/conversation.md) |
| 16 readings | [05](02-16-readings/case-05) | Passed | counts as a pass | 9 | 0 | 11 | [read](02-16-readings/case-05/astra-attempt/conversation.md) |
| 16 readings | [06](02-16-readings/case-06) | Passed | counts as a pass | 7 | 0 | 9 | [read](02-16-readings/case-06/astra-attempt/conversation.md) |
| 16 readings | [07](02-16-readings/case-07) | Passed | counts as a pass | 7 | 0 | 9 | [read](02-16-readings/case-07/astra-attempt/conversation.md) |
| 16 readings | [08](02-16-readings/case-08) | Passed | counts as a pass | 9 | 0 | 10 | [read](02-16-readings/case-08/astra-attempt/conversation.md) |
| 16 readings | [09](02-16-readings/case-09) | Passed | counts as a pass | 7 | 0 | 9 | [read](02-16-readings/case-09/astra-attempt/conversation.md) |
| 16 readings | [10](02-16-readings/case-10) | Passed | counts as a pass | 8 | 0 | 10 | [read](02-16-readings/case-10/astra-attempt/conversation.md) |
| 4 readings plus helper network | [01](03-4-readings-plus-helper-network/case-01) | Passed | counts as a pass | 5 | 0 | 5 | [read](03-4-readings-plus-helper-network/case-01/astra-attempt/conversation.md) |
| 4 readings plus helper network | [02](03-4-readings-plus-helper-network/case-02) | Passed | counts as a pass | 4 | 0 | 4 | [read](03-4-readings-plus-helper-network/case-02/astra-attempt/conversation.md) |
| 4 readings plus helper network | [03](03-4-readings-plus-helper-network/case-03) | Passed | counts as a pass | 5 | 0 | 4 | [read](03-4-readings-plus-helper-network/case-03/astra-attempt/conversation.md) |
| 4 readings plus helper network | [04](03-4-readings-plus-helper-network/case-04) | Passed | counts as a pass | 4 | 0 | 4 | [read](03-4-readings-plus-helper-network/case-04/astra-attempt/conversation.md) |
| 4 readings plus helper network | [05](03-4-readings-plus-helper-network/case-05) | Passed | counts as a pass | 4 | 0 | 4 | [read](03-4-readings-plus-helper-network/case-05/astra-attempt/conversation.md) |
| 4 readings plus helper network | [06](03-4-readings-plus-helper-network/case-06) | Passed | counts as a pass | 5 | 0 | 4 | [read](03-4-readings-plus-helper-network/case-06/astra-attempt/conversation.md) |
| 4 readings plus helper network | [07](03-4-readings-plus-helper-network/case-07) | Passed | counts as a pass | 5 | 0 | 4 | [read](03-4-readings-plus-helper-network/case-07/astra-attempt/conversation.md) |
| 4 readings plus helper network | [08](03-4-readings-plus-helper-network/case-08) | Passed | counts as a pass | 5 | 0 | 6 | [read](03-4-readings-plus-helper-network/case-08/astra-attempt/conversation.md) |
| 4 readings plus helper network | [09](03-4-readings-plus-helper-network/case-09) | Passed | counts as a pass | 4 | 0 | 3 | [read](03-4-readings-plus-helper-network/case-09/astra-attempt/conversation.md) |
| 4 readings plus helper network | [10](03-4-readings-plus-helper-network/case-10) | Passed | counts as a pass | 4 | 0 | 4 | [read](03-4-readings-plus-helper-network/case-10/astra-attempt/conversation.md) |
| helper network only | [01](04-helper-network-only/case-01) | Passed | counts as a pass | 5 | 0 | 3 | [read](04-helper-network-only/case-01/astra-attempt/conversation.md) |
| helper network only | [02](04-helper-network-only/case-02) | Passed | counts as a pass | 4 | 0 | 3 | [read](04-helper-network-only/case-02/astra-attempt/conversation.md) |
| helper network only | [03](04-helper-network-only/case-03) | Passed | counts as a pass | 6 | 0 | 4 | [read](04-helper-network-only/case-03/astra-attempt/conversation.md) |
| helper network only | [04](04-helper-network-only/case-04) | Passed | counts as a pass | 4 | 0 | 4 | [read](04-helper-network-only/case-04/astra-attempt/conversation.md) |
| helper network only | [05](04-helper-network-only/case-05) | Passed | counts as a pass | 4 | 0 | 3 | [read](04-helper-network-only/case-05/astra-attempt/conversation.md) |
| helper network only | [06](04-helper-network-only/case-06) | Passed | counts as a pass | 6 | 0 | 5 | [read](04-helper-network-only/case-06/astra-attempt/conversation.md) |
| helper network only | [07](04-helper-network-only/case-07) | Passed | counts as a pass | 5 | 0 | 4 | [read](04-helper-network-only/case-07/astra-attempt/conversation.md) |
| helper network only | [08](04-helper-network-only/case-08) | Passed | counts as a pass | 5 | 0 | 7 | [read](04-helper-network-only/case-08/astra-attempt/conversation.md) |
| helper network only | [09](04-helper-network-only/case-09) | Passed | counts as a pass | 5 | 0 | 4 | [read](04-helper-network-only/case-09/astra-attempt/conversation.md) |
| helper network only | [10](04-helper-network-only/case-10) | Passed | counts as a pass | 4 | 0 | 4 | [read](04-helper-network-only/case-10/astra-attempt/conversation.md) |
| 8 readings | [01](05-8-readings/case-01) | Failed | not counted: no solution shown for this case | 7 | 0 | 22 | [read](05-8-readings/case-01/astra-attempt/conversation.md) |
| 8 readings | [02](05-8-readings/case-02) | Passed | counts as a pass | 7 | 0 | 51 | [read](05-8-readings/case-02/astra-attempt/conversation.md) |
| 8 readings | [03](05-8-readings/case-03) | Passed | counts as a pass | 7 | 0 | 39 | [read](05-8-readings/case-03/astra-attempt/conversation.md) |
| 8 readings | [04](05-8-readings/case-04) | Failed | not counted: no solution shown for this case | 7 | 0 | 36 | [read](05-8-readings/case-04/astra-attempt/conversation.md) |
| 8 readings | [05](05-8-readings/case-05) | Failed | not counted: no solution shown for this case | 7 | 0 | 18 | [read](05-8-readings/case-05/astra-attempt/conversation.md) |
| 8 readings | [06](05-8-readings/case-06) | Passed | counts as a pass | 8 | 0 | 18 | [read](05-8-readings/case-06/astra-attempt/conversation.md) |
| 8 readings | [07](05-8-readings/case-07) | Failed | not counted: no solution shown for this case | 7 | 0 | 18 | [read](05-8-readings/case-07/astra-attempt/conversation.md) |
| 8 readings | [08](05-8-readings/case-08) | Failed | not counted: no solution shown for this case | 6 | 0 | 11 | [read](05-8-readings/case-08/astra-attempt/conversation.md) |
| 8 readings | [09](05-8-readings/case-09) | Passed | counts as a pass | 7 | 0 | 22 | [read](05-8-readings/case-09/astra-attempt/conversation.md) |
| 8 readings | [10](05-8-readings/case-10) | Failed | not counted: no solution shown for this case | 8 | 0 | 23 | [read](05-8-readings/case-10/astra-attempt/conversation.md) |
| 4 readings | [01](06-4-readings/case-01) | Failed | not counted: no solution shown for this case | 8 | 0 | 41 | [read](06-4-readings/case-01/astra-attempt/conversation.md) |
| 4 readings | [02](06-4-readings/case-02) | Failed | not counted: no solution shown for this case | 7 | 0 | 39 | [read](06-4-readings/case-02/astra-attempt/conversation.md) |
| 4 readings | [03](06-4-readings/case-03) | Failed | not counted: no solution shown for this case | 7 | 0 | 35 | [read](06-4-readings/case-03/astra-attempt/conversation.md) |
| 4 readings | [04](06-4-readings/case-04) | Failed | not counted: no solution shown for this case | 11 | 1 | 37 | [read](06-4-readings/case-04/astra-attempt/conversation.md) |
| 4 readings | [05](06-4-readings/case-05) | Failed | not counted: no solution shown for this case | 7 | 1 | 43 | [read](06-4-readings/case-05/astra-attempt/conversation.md) |
| 4 readings | [06](06-4-readings/case-06) | Passed | counts as a pass | 6 | 0 | 17 | [read](06-4-readings/case-06/astra-attempt/conversation.md) |
| 4 readings | [07](06-4-readings/case-07) | Failed | not counted: no solution shown for this case | 7 | 0 | 16 | [read](06-4-readings/case-07/astra-attempt/conversation.md) |
| 4 readings | [08](06-4-readings/case-08) | Failed | not counted: no solution shown for this case | 6 | 0 | 26 | [read](06-4-readings/case-08/astra-attempt/conversation.md) |
| 4 readings | [09](06-4-readings/case-09) | Failed | not counted: no solution shown for this case | 9 | 0 | 40 | [read](06-4-readings/case-09/astra-attempt/conversation.md) |
| 4 readings | [10](06-4-readings/case-10) | Failed | not counted: no solution shown for this case | 8 | 0 | 36 | [read](06-4-readings/case-10/astra-attempt/conversation.md) |
| 4 readings | [11](06-4-readings/case-11) | Failed | counts as a failure | 7 | 0 | 80 | [read](06-4-readings/case-11/astra-attempt/conversation.md) |
| 4 readings | [12](06-4-readings/case-12) | Passed | counts as a pass | 8 | 0 | 74 | [read](06-4-readings/case-12/astra-attempt/conversation.md) |
| 4 readings | [13](06-4-readings/case-13) | Passed | counts as a pass | 8 | 0 | 83 | [read](06-4-readings/case-13/astra-attempt/conversation.md) |
| 4 readings | [14](06-4-readings/case-14) | Failed | counts as a failure | 7 | 0 | 72 | [read](06-4-readings/case-14/astra-attempt/conversation.md) |

## Notes

- For the misses with 8 or 4 readings it has not been shown that so few readings are enough, so they are not counted as failures.
- One question is still open: whether estimating the sensor change from the supplied readings by a statistical best-fit calculation counts as forbidden fitting. The results above assume it is allowed.

## For reference

- Internal name of this task group: `adapt-shift-evidence`.
- Internal names of its versions: `adapt-shift-evidence-l1`, `adapt-shift-evidence-l2`, `adapt-shift-evidence-l3`, `adapt-shift-evidence-l4`, `adapt-shift-evidence-l5`, `adapt-shift-evidence-l6`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
