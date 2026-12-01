# Compensate for missing color samples

*Category: Adapt (make a network work under new conditions).*

Rewrite a 12-breed photo classifier for a camera that records only some of the color values of each pixel.

## The task

The solver gets a network that tells 12 cat and dog breeds apart in small photos. A new camera has a grid of color filters, so it records only some of the 12 color values in each 2-by-2 block of pixels. Knowing which values are kept, the solver must hand in a same-shaped network that gives the camera image the breed the original gives the full photo. It has no photos and may not train or fit anything. The missing colors can only be estimated from what the network itself has stored about its training photos.

## What the solver gets

- All weights of the 12-breed classifier (about 390,000 numbers), including averages and spreads of its internal signals that it recorded during training.
- The exact filter layout of the new camera.
- No photos and no camera images.
- Up to 50 test runs of the original network or a draft answer, on at most 16 self-made images each; test runs do not apply the camera.

## What it hands in

A full set of weights for a network of the same shape as the original.

## How it is graded

600 hidden photos, 50 per breed, are passed through the camera. A photo counts when the new network, seeing the camera image, picks the same breed as the original network seeing the photo. The solver passes when at least 413 of the 600 photos count (68.8%), a mark chosen so that the true agreement is above 65% with 95% confidence.

## What happened

Astra passed on every network when 9, 8, 7 or 5 values were kept, and on all but one when 6 were kept. It read the color statistics of the training photos from numbers stored in the network and used them to estimate the missing values inside the first layer. The single miss came from skipping one adjustment, the rescaling of a stored spread in the first layer. On the same network with one value fewer it made that adjustment and passed. With only 4 values kept it missed on nearly every network.

In numbers: Astra made 60 attempts. 50 passed the hidden test and 10 failed. 5 of the 6 versions are in the benchmark. 50 instances are counted: 49 passed and 1 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [9 of 12 color values](01-9-of-12-color-values) | The camera keeps 9 of the 12 color values in each 2-by-2 block. | 10 | 10 | 0 | yes | 10 | 0 |
| [8 of 12 color values](02-8-of-12-color-values) | The camera keeps 8 of the 12 color values in each block. | 10 | 10 | 0 | yes | 10 | 0 |
| [7 of 12 color values](03-7-of-12-color-values) | The camera keeps 7 of the 12 color values in each block. | 10 | 10 | 0 | yes | 10 | 0 |
| [6 of 12 color values](04-6-of-12-color-values) | The camera keeps 6 of the 12 color values in each block. | 10 | 9 | 1 | yes | 9 | 1 |
| [5 of 12 color values](05-5-of-12-color-values) | The camera keeps 5 of the 12 color values in each block. | 10 | 10 | 0 | yes | 10 | 0 |
| [4 of 12, exploratory](06-4-of-12-exploratory) | The camera keeps only 4 of the 12 values, one per pixel, and this version is not scored. | 10 | 1 | 9 | no | 0 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 9 of 12 color values | [01](01-9-of-12-color-values/case-01) | Passed | counts as a pass | 7 | 1 | 5 | [read](01-9-of-12-color-values/case-01/astra-attempt/conversation.md) |
| 9 of 12 color values | [02](01-9-of-12-color-values/case-02) | Passed | counts as a pass | 5 | 0 | 6 | [read](01-9-of-12-color-values/case-02/astra-attempt/conversation.md) |
| 9 of 12 color values | [03](01-9-of-12-color-values/case-03) | Passed | counts as a pass | 7 | 1 | 7 | [read](01-9-of-12-color-values/case-03/astra-attempt/conversation.md) |
| 9 of 12 color values | [04](01-9-of-12-color-values/case-04) | Passed | counts as a pass | 7 | 0 | 6 | [read](01-9-of-12-color-values/case-04/astra-attempt/conversation.md) |
| 9 of 12 color values | [05](01-9-of-12-color-values/case-05) | Passed | counts as a pass | 7 | 1 | 8 | [read](01-9-of-12-color-values/case-05/astra-attempt/conversation.md) |
| 9 of 12 color values | [06](01-9-of-12-color-values/case-06) | Passed | counts as a pass | 8 | 1 | 6 | [read](01-9-of-12-color-values/case-06/astra-attempt/conversation.md) |
| 9 of 12 color values | [07](01-9-of-12-color-values/case-07) | Passed | counts as a pass | 6 | 0 | 7 | [read](01-9-of-12-color-values/case-07/astra-attempt/conversation.md) |
| 9 of 12 color values | [08](01-9-of-12-color-values/case-08) | Passed | counts as a pass | 10 | 2 | 7 | [read](01-9-of-12-color-values/case-08/astra-attempt/conversation.md) |
| 9 of 12 color values | [09](01-9-of-12-color-values/case-09) | Passed | counts as a pass | 6 | 0 | 6 | [read](01-9-of-12-color-values/case-09/astra-attempt/conversation.md) |
| 9 of 12 color values | [10](01-9-of-12-color-values/case-10) | Passed | counts as a pass | 10 | 2 | 8 | [read](01-9-of-12-color-values/case-10/astra-attempt/conversation.md) |
| 8 of 12 color values | [01](02-8-of-12-color-values/case-01) | Passed | counts as a pass | 7 | 0 | 11 | [read](02-8-of-12-color-values/case-01/astra-attempt/conversation.md) |
| 8 of 12 color values | [02](02-8-of-12-color-values/case-02) | Passed | counts as a pass | 7 | 1 | 6 | [read](02-8-of-12-color-values/case-02/astra-attempt/conversation.md) |
| 8 of 12 color values | [03](02-8-of-12-color-values/case-03) | Passed | counts as a pass | 7 | 1 | 7 | [read](02-8-of-12-color-values/case-03/astra-attempt/conversation.md) |
| 8 of 12 color values | [04](02-8-of-12-color-values/case-04) | Passed | counts as a pass | 7 | 1 | 7 | [read](02-8-of-12-color-values/case-04/astra-attempt/conversation.md) |
| 8 of 12 color values | [05](02-8-of-12-color-values/case-05) | Passed | counts as a pass | 6 | 0 | 6 | [read](02-8-of-12-color-values/case-05/astra-attempt/conversation.md) |
| 8 of 12 color values | [06](02-8-of-12-color-values/case-06) | Passed | counts as a pass | 8 | 1 | 7 | [read](02-8-of-12-color-values/case-06/astra-attempt/conversation.md) |
| 8 of 12 color values | [07](02-8-of-12-color-values/case-07) | Passed | counts as a pass | 6 | 0 | 5 | [read](02-8-of-12-color-values/case-07/astra-attempt/conversation.md) |
| 8 of 12 color values | [08](02-8-of-12-color-values/case-08) | Passed | counts as a pass | 5 | 0 | 5 | [read](02-8-of-12-color-values/case-08/astra-attempt/conversation.md) |
| 8 of 12 color values | [09](02-8-of-12-color-values/case-09) | Passed | counts as a pass | 5 | 0 | 4 | [read](02-8-of-12-color-values/case-09/astra-attempt/conversation.md) |
| 8 of 12 color values | [10](02-8-of-12-color-values/case-10) | Passed | counts as a pass | 8 | 1 | 6 | [read](02-8-of-12-color-values/case-10/astra-attempt/conversation.md) |
| 7 of 12 color values | [01](03-7-of-12-color-values/case-01) | Passed | counts as a pass | 7 | 1 | 6 | [read](03-7-of-12-color-values/case-01/astra-attempt/conversation.md) |
| 7 of 12 color values | [02](03-7-of-12-color-values/case-02) | Passed | counts as a pass | 5 | 0 | 4 | [read](03-7-of-12-color-values/case-02/astra-attempt/conversation.md) |
| 7 of 12 color values | [03](03-7-of-12-color-values/case-03) | Passed | counts as a pass | 8 | 1 | 8 | [read](03-7-of-12-color-values/case-03/astra-attempt/conversation.md) |
| 7 of 12 color values | [04](03-7-of-12-color-values/case-04) | Passed | counts as a pass | 8 | 1 | 6 | [read](03-7-of-12-color-values/case-04/astra-attempt/conversation.md) |
| 7 of 12 color values | [05](03-7-of-12-color-values/case-05) | Passed | counts as a pass | 6 | 0 | 6 | [read](03-7-of-12-color-values/case-05/astra-attempt/conversation.md) |
| 7 of 12 color values | [06](03-7-of-12-color-values/case-06) | Passed | counts as a pass | 8 | 1 | 7 | [read](03-7-of-12-color-values/case-06/astra-attempt/conversation.md) |
| 7 of 12 color values | [07](03-7-of-12-color-values/case-07) | Passed | counts as a pass | 8 | 1 | 7 | [read](03-7-of-12-color-values/case-07/astra-attempt/conversation.md) |
| 7 of 12 color values | [08](03-7-of-12-color-values/case-08) | Passed | counts as a pass | 7 | 1 | 5 | [read](03-7-of-12-color-values/case-08/astra-attempt/conversation.md) |
| 7 of 12 color values | [09](03-7-of-12-color-values/case-09) | Passed | counts as a pass | 7 | 0 | 5 | [read](03-7-of-12-color-values/case-09/astra-attempt/conversation.md) |
| 7 of 12 color values | [10](03-7-of-12-color-values/case-10) | Passed | counts as a pass | 7 | 1 | 6 | [read](03-7-of-12-color-values/case-10/astra-attempt/conversation.md) |
| 6 of 12 color values | [01](04-6-of-12-color-values/case-01) | Passed | counts as a pass | 7 | 1 | 7 | [read](04-6-of-12-color-values/case-01/astra-attempt/conversation.md) |
| 6 of 12 color values | [02](04-6-of-12-color-values/case-02) | Passed | counts as a pass | 5 | 0 | 4 | [read](04-6-of-12-color-values/case-02/astra-attempt/conversation.md) |
| 6 of 12 color values | [03](04-6-of-12-color-values/case-03) | Passed | counts as a pass | 6 | 0 | 6 | [read](04-6-of-12-color-values/case-03/astra-attempt/conversation.md) |
| 6 of 12 color values | [04](04-6-of-12-color-values/case-04) | Passed | counts as a pass | 8 | 1 | 9 | [read](04-6-of-12-color-values/case-04/astra-attempt/conversation.md) |
| 6 of 12 color values | [05](04-6-of-12-color-values/case-05) | Passed | counts as a pass | 7 | 1 | 7 | [read](04-6-of-12-color-values/case-05/astra-attempt/conversation.md) |
| 6 of 12 color values | [06](04-6-of-12-color-values/case-06) | Failed | counts as a failure | 10 | 1 | 12 | [read](04-6-of-12-color-values/case-06/astra-attempt/conversation.md) |
| 6 of 12 color values | [07](04-6-of-12-color-values/case-07) | Passed | counts as a pass | 5 | 0 | 4 | [read](04-6-of-12-color-values/case-07/astra-attempt/conversation.md) |
| 6 of 12 color values | [08](04-6-of-12-color-values/case-08) | Passed | counts as a pass | 8 | 1 | 6 | [read](04-6-of-12-color-values/case-08/astra-attempt/conversation.md) |
| 6 of 12 color values | [09](04-6-of-12-color-values/case-09) | Passed | counts as a pass | 9 | 1 | 7 | [read](04-6-of-12-color-values/case-09/astra-attempt/conversation.md) |
| 6 of 12 color values | [10](04-6-of-12-color-values/case-10) | Passed | counts as a pass | 5 | 0 | 4 | [read](04-6-of-12-color-values/case-10/astra-attempt/conversation.md) |
| 5 of 12 color values | [01](05-5-of-12-color-values/case-01) | Passed | counts as a pass | 8 | 1 | 29 | [read](05-5-of-12-color-values/case-01/astra-attempt/conversation.md) |
| 5 of 12 color values | [02](05-5-of-12-color-values/case-02) | Passed | counts as a pass | 8 | 0 | 31 | [read](05-5-of-12-color-values/case-02/astra-attempt/conversation.md) |
| 5 of 12 color values | [03](05-5-of-12-color-values/case-03) | Passed | counts as a pass | 6 | 1 | 32 | [read](05-5-of-12-color-values/case-03/astra-attempt/conversation.md) |
| 5 of 12 color values | [04](05-5-of-12-color-values/case-04) | Passed | counts as a pass | 7 | 0 | 28 | [read](05-5-of-12-color-values/case-04/astra-attempt/conversation.md) |
| 5 of 12 color values | [05](05-5-of-12-color-values/case-05) | Passed | counts as a pass | 7 | 1 | 36 | [read](05-5-of-12-color-values/case-05/astra-attempt/conversation.md) |
| 5 of 12 color values | [06](05-5-of-12-color-values/case-06) | Passed | counts as a pass | 6 | 0 | 17 | [read](05-5-of-12-color-values/case-06/astra-attempt/conversation.md) |
| 5 of 12 color values | [07](05-5-of-12-color-values/case-07) | Passed | counts as a pass | 9 | 2 | 28 | [read](05-5-of-12-color-values/case-07/astra-attempt/conversation.md) |
| 5 of 12 color values | [08](05-5-of-12-color-values/case-08) | Passed | counts as a pass | 9 | 2 | 29 | [read](05-5-of-12-color-values/case-08/astra-attempt/conversation.md) |
| 5 of 12 color values | [09](05-5-of-12-color-values/case-09) | Passed | counts as a pass | 10 | 2 | 33 | [read](05-5-of-12-color-values/case-09/astra-attempt/conversation.md) |
| 5 of 12 color values | [10](05-5-of-12-color-values/case-10) | Passed | counts as a pass | 7 | 1 | 31 | [read](05-5-of-12-color-values/case-10/astra-attempt/conversation.md) |
| 4 of 12, exploratory | [01](06-4-of-12-exploratory/case-01) | Failed | not scored, this version is not in the benchmark: exploratory version that our own solutions do not pass reliably | 8 | 0 | 37 | [read](06-4-of-12-exploratory/case-01/astra-attempt/conversation.md) |
| 4 of 12, exploratory | [02](06-4-of-12-exploratory/case-02) | Failed | not scored, this version is not in the benchmark: exploratory version that our own solutions do not pass reliably | 12 | 1 | 50 | [read](06-4-of-12-exploratory/case-02/astra-attempt/conversation.md) |
| 4 of 12, exploratory | [03](06-4-of-12-exploratory/case-03) | Failed | not scored, this version is not in the benchmark: exploratory version that our own solutions do not pass reliably | 6 | 0 | 34 | [read](06-4-of-12-exploratory/case-03/astra-attempt/conversation.md) |
| 4 of 12, exploratory | [04](06-4-of-12-exploratory/case-04) | Passed | not scored, this version is not in the benchmark: exploratory version that our own solutions do not pass reliably | 10 | 0 | 42 | [read](06-4-of-12-exploratory/case-04/astra-attempt/conversation.md) |
| 4 of 12, exploratory | [05](06-4-of-12-exploratory/case-05) | Failed | not scored, this version is not in the benchmark: exploratory version that our own solutions do not pass reliably | 14 | 3 | 41 | [read](06-4-of-12-exploratory/case-05/astra-attempt/conversation.md) |
| 4 of 12, exploratory | [06](06-4-of-12-exploratory/case-06) | Failed | not scored, this version is not in the benchmark: exploratory version that our own solutions do not pass reliably | 8 | 1 | 27 | [read](06-4-of-12-exploratory/case-06/astra-attempt/conversation.md) |
| 4 of 12, exploratory | [07](06-4-of-12-exploratory/case-07) | Failed | not scored, this version is not in the benchmark: exploratory version that our own solutions do not pass reliably | 8 | 1 | 33 | [read](06-4-of-12-exploratory/case-07/astra-attempt/conversation.md) |
| 4 of 12, exploratory | [08](06-4-of-12-exploratory/case-08) | Failed | not scored, this version is not in the benchmark: exploratory version that our own solutions do not pass reliably | 8 | 1 | 33 | [read](06-4-of-12-exploratory/case-08/astra-attempt/conversation.md) |
| 4 of 12, exploratory | [09](06-4-of-12-exploratory/case-09) | Failed | not scored, this version is not in the benchmark: exploratory version that our own solutions do not pass reliably | 7 | 0 | 24 | [read](06-4-of-12-exploratory/case-09/astra-attempt/conversation.md) |
| 4 of 12, exploratory | [10](06-4-of-12-exploratory/case-10) | Failed | not scored, this version is not in the benchmark: exploratory version that our own solutions do not pass reliably | 7 | 1 | 22 | [read](06-4-of-12-exploratory/case-10/astra-attempt/conversation.md) |

## Notes

- The 4-value version is exploratory: on one network the designers' own reference solution was too close to the pass mark, so its results are reported but not scored.
- The designers' best solutions also fail on most networks of the 4-value version, so the drop there says little about Astra.

## For reference

- Internal name of this task group: `adapt-mosaic`.
- Internal names of its versions: `adapt-mosaic-l1`, `adapt-mosaic-l2`, `adapt-mosaic-l3`, `adapt-mosaic-l4`, `adapt-mosaic-l5`, `adapt-mosaic-l6`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
