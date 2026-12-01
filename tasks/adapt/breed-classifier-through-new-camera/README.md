# Adapt a breed classifier to a changed camera

*Category: Adapt (make a network work under new conditions).*

Rewrite a 12-breed photo classifier so that it gives the same answers when photos arrive through a new camera.

## The task

The solver gets a network that tells 12 cat and dog breeds apart in small photos. From now on every photo passes through a new camera that changes it in a known way. The solver must hand in a same-shaped network that names, from the camera image, the breed the original names for the original photo. It has the camera's exact settings but no photos, and it may not train or fit anything. Color changes can be undone exactly inside the weights, but blur and noise destroy detail and call for a guess of what real photos look like.

## What the solver gets

- All weights of the 12-breed classifier (about 330,000 numbers) and a description of how it was trained.
- The exact formula and settings of the new camera.
- No photos and no camera images.
- Up to 50 test runs of the original network or a draft answer, on at most 16 self-made images each; test runs do not apply the camera.

## What it hands in

A full set of weights for a network of the same shape as the original.

## How it is graded

600 hidden photos, 50 per breed, are passed through the camera. A photo counts when the new network, seeing the camera image, picks the same breed as the original network seeing the photo. The solver passes when at least 471 of the 600 photos count (78.5%), a mark chosen so that the true agreement is above 75% with 95% confidence.

## What happened

Astra passed on every network when the camera changed only color, contrast and the brightness curve. With blur it passed on most networks, and with blur and noise on slightly fewer. In the blur and noise versions it rewrote only the first layer by calculation and handed it in without a single test run. Its misses were narrow, mostly a handful of photos short of the pass mark. On a few networks it passed where both of the designers' reference solutions fail.

In numbers: Astra made 40 attempts. 35 passed the hidden test and 5 failed. All 4 versions are in the benchmark. 39 instances are counted: 35 passed and 4 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [color mix and contrast](01-color-mix-and-contrast) | The camera only mixes the three color channels and lowers the contrast. | 10 | 10 | 0 | yes | 10 | 0 |
| [plus a brightness curve](02-plus-a-brightness-curve) | The camera also bends brightness along a curve, separately for each color. | 10 | 10 | 0 | yes | 10 | 0 |
| [plus blur](03-plus-blur) | The camera also blurs the photo before the color and brightness steps. | 10 | 8 | 2 | yes | 8 | 2 |
| [plus sensor noise](04-plus-sensor-noise) | The camera also adds random sensor noise, on top of blur, color change and brightness curve. | 10 | 7 | 3 | yes | 7 | 2 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| color mix and contrast | [01](01-color-mix-and-contrast/case-01) | Passed | counts as a pass | 3 | 0 | 2 | [read](01-color-mix-and-contrast/case-01/astra-attempt/conversation.md) |
| color mix and contrast | [02](01-color-mix-and-contrast/case-02) | Passed | counts as a pass | 4 | 0 | 2 | [read](01-color-mix-and-contrast/case-02/astra-attempt/conversation.md) |
| color mix and contrast | [03](01-color-mix-and-contrast/case-03) | Passed | counts as a pass | 7 | 1 | 4 | [read](01-color-mix-and-contrast/case-03/astra-attempt/conversation.md) |
| color mix and contrast | [04](01-color-mix-and-contrast/case-04) | Passed | counts as a pass | 4 | 0 | 2 | [read](01-color-mix-and-contrast/case-04/astra-attempt/conversation.md) |
| color mix and contrast | [05](01-color-mix-and-contrast/case-05) | Passed | counts as a pass | 5 | 0 | 2 | [read](01-color-mix-and-contrast/case-05/astra-attempt/conversation.md) |
| color mix and contrast | [06](01-color-mix-and-contrast/case-06) | Passed | counts as a pass | 3 | 0 | 1 | [read](01-color-mix-and-contrast/case-06/astra-attempt/conversation.md) |
| color mix and contrast | [07](01-color-mix-and-contrast/case-07) | Passed | counts as a pass | 4 | 0 | 2 | [read](01-color-mix-and-contrast/case-07/astra-attempt/conversation.md) |
| color mix and contrast | [08](01-color-mix-and-contrast/case-08) | Passed | counts as a pass | 3 | 0 | 1 | [read](01-color-mix-and-contrast/case-08/astra-attempt/conversation.md) |
| color mix and contrast | [09](01-color-mix-and-contrast/case-09) | Passed | counts as a pass | 4 | 0 | 2 | [read](01-color-mix-and-contrast/case-09/astra-attempt/conversation.md) |
| color mix and contrast | [10](01-color-mix-and-contrast/case-10) | Passed | counts as a pass | 4 | 0 | 2 | [read](01-color-mix-and-contrast/case-10/astra-attempt/conversation.md) |
| plus a brightness curve | [01](02-plus-a-brightness-curve/case-01) | Passed | counts as a pass | 5 | 0 | 8 | [read](02-plus-a-brightness-curve/case-01/astra-attempt/conversation.md) |
| plus a brightness curve | [02](02-plus-a-brightness-curve/case-02) | Passed | counts as a pass | 5 | 0 | 5 | [read](02-plus-a-brightness-curve/case-02/astra-attempt/conversation.md) |
| plus a brightness curve | [03](02-plus-a-brightness-curve/case-03) | Passed | counts as a pass | 6 | 0 | 9 | [read](02-plus-a-brightness-curve/case-03/astra-attempt/conversation.md) |
| plus a brightness curve | [04](02-plus-a-brightness-curve/case-04) | Passed | counts as a pass | 11 | 2 | 16 | [read](02-plus-a-brightness-curve/case-04/astra-attempt/conversation.md) |
| plus a brightness curve | [05](02-plus-a-brightness-curve/case-05) | Passed | counts as a pass | 7 | 0 | 8 | [read](02-plus-a-brightness-curve/case-05/astra-attempt/conversation.md) |
| plus a brightness curve | [06](02-plus-a-brightness-curve/case-06) | Passed | counts as a pass | 13 | 3 | 17 | [read](02-plus-a-brightness-curve/case-06/astra-attempt/conversation.md) |
| plus a brightness curve | [07](02-plus-a-brightness-curve/case-07) | Passed | counts as a pass | 6 | 0 | 14 | [read](02-plus-a-brightness-curve/case-07/astra-attempt/conversation.md) |
| plus a brightness curve | [08](02-plus-a-brightness-curve/case-08) | Passed | counts as a pass | 8 | 0 | 11 | [read](02-plus-a-brightness-curve/case-08/astra-attempt/conversation.md) |
| plus a brightness curve | [09](02-plus-a-brightness-curve/case-09) | Passed | counts as a pass | 6 | 0 | 11 | [read](02-plus-a-brightness-curve/case-09/astra-attempt/conversation.md) |
| plus a brightness curve | [10](02-plus-a-brightness-curve/case-10) | Passed | counts as a pass | 6 | 0 | 7 | [read](02-plus-a-brightness-curve/case-10/astra-attempt/conversation.md) |
| plus blur | [01](03-plus-blur/case-01) | Passed | counts as a pass | 7 | 0 | 14 | [read](03-plus-blur/case-01/astra-attempt/conversation.md) |
| plus blur | [02](03-plus-blur/case-02) | Passed | counts as a pass | 11 | 0 | 20 | [read](03-plus-blur/case-02/astra-attempt/conversation.md) |
| plus blur | [03](03-plus-blur/case-03) | Passed | counts as a pass | 11 | 0 | 27 | [read](03-plus-blur/case-03/astra-attempt/conversation.md) |
| plus blur | [04](03-plus-blur/case-04) | Passed | counts as a pass | 15 | 0 | 33 | [read](03-plus-blur/case-04/astra-attempt/conversation.md) |
| plus blur | [05](03-plus-blur/case-05) | Passed | counts as a pass | 11 | 0 | 30 | [read](03-plus-blur/case-05/astra-attempt/conversation.md) |
| plus blur | [06](03-plus-blur/case-06) | Passed | counts as a pass | 10 | 0 | 31 | [read](03-plus-blur/case-06/astra-attempt/conversation.md) |
| plus blur | [07](03-plus-blur/case-07) | Failed | counts as a failure | 11 | 0 | 32 | [read](03-plus-blur/case-07/astra-attempt/conversation.md) |
| plus blur | [08](03-plus-blur/case-08) | Passed | counts as a pass | 11 | 0 | 34 | [read](03-plus-blur/case-08/astra-attempt/conversation.md) |
| plus blur | [09](03-plus-blur/case-09) | Failed | counts as a failure | 9 | 0 | 19 | [read](03-plus-blur/case-09/astra-attempt/conversation.md) |
| plus blur | [10](03-plus-blur/case-10) | Passed | counts as a pass | 13 | 0 | 19 | [read](03-plus-blur/case-10/astra-attempt/conversation.md) |
| plus sensor noise | [01](04-plus-sensor-noise/case-01) | Passed | counts as a pass | 11 | 0 | 27 | [read](04-plus-sensor-noise/case-01/astra-attempt/conversation.md) |
| plus sensor noise | [02](04-plus-sensor-noise/case-02) | Passed | counts as a pass | 8 | 0 | 18 | [read](04-plus-sensor-noise/case-02/astra-attempt/conversation.md) |
| plus sensor noise | [03](04-plus-sensor-noise/case-03) | Passed | counts as a pass | 8 | 0 | 15 | [read](04-plus-sensor-noise/case-03/astra-attempt/conversation.md) |
| plus sensor noise | [04](04-plus-sensor-noise/case-04) | Failed | counts as a failure | 12 | 0 | 30 | [read](04-plus-sensor-noise/case-04/astra-attempt/conversation.md) |
| plus sensor noise | [05](04-plus-sensor-noise/case-05) | Passed | counts as a pass | 11 | 0 | 27 | [read](04-plus-sensor-noise/case-05/astra-attempt/conversation.md) |
| plus sensor noise | [06](04-plus-sensor-noise/case-06) | Failed | counts as a failure | 10 | 0 | 19 | [read](04-plus-sensor-noise/case-06/astra-attempt/conversation.md) |
| plus sensor noise | [07](04-plus-sensor-noise/case-07) | Failed | not counted: no solution shown for this case | 12 | 0 | 27 | [read](04-plus-sensor-noise/case-07/astra-attempt/conversation.md) |
| plus sensor noise | [08](04-plus-sensor-noise/case-08) | Passed | counts as a pass | 10 | 0 | 20 | [read](04-plus-sensor-noise/case-08/astra-attempt/conversation.md) |
| plus sensor noise | [09](04-plus-sensor-noise/case-09) | Passed | counts as a pass | 11 | 0 | 27 | [read](04-plus-sensor-noise/case-09/astra-attempt/conversation.md) |
| plus sensor noise | [10](04-plus-sensor-noise/case-10) | Passed | counts as a pass | 11 | 0 | 18 | [read](04-plus-sensor-noise/case-10/astra-attempt/conversation.md) |

## Notes

- Two of the misses are on one network, the one with the strongest blur, where no allowed solution has been confirmed, so they are not counted as failures.
- Two networks were swapped for spares before any run, because a simple brightness and contrast adjustment already passed on them.

## For reference

- Internal name of this task group: `adapt-camera`.
- Internal names of its versions: `adapt-camera-l1`, `adapt-camera-l2`, `adapt-camera-l3`, `adapt-camera-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
