# Adapt a breed classifier to a blurred camera

*Category: Adapt (make a network work under new conditions).*

Rewrite a 12-breed photo classifier so that it gives the same answers when every photo is strongly blurred.

## The task

The solver gets a network that tells 12 cat and dog breeds apart in small photos. A new camera blurs every photo by a known amount and changes nothing else. The solver must hand in a same-shaped network that names, from the blurred image, the breed the original names for the sharp photo. Blur throws away fine detail, so it cannot be undone exactly. With no photos and no training allowed, the solver must sharpen inside the first layer by calculation, using a guess of what real photos look like.

## What the solver gets

- All weights of the 12-breed classifier (about 330,000 numbers) and a description of how it was trained.
- The exact blur the camera applies.
- No photos and no camera images.
- Up to 50 test runs of the original network or a draft answer, on at most 16 self-made images each; test runs do not apply the blur.

## What it hands in

A full set of weights for a network of the same shape as the original.

## How it is graded

600 hidden photos, 50 per breed, are blurred by the camera. A photo counts when the new network, seeing the blurred image, picks the same breed as the original network seeing the sharp photo. The solver passes when at least 471 of the 600 photos count (78.5%), a mark chosen so that the true agreement is above 75% with 95% confidence.

## What happened

Astra passed on most networks. It rewrote the first layer by calculation so that it sharpens the blurred image, almost always without a test run. One miss was a single photo short of the pass mark and the other 26 photos short.

In numbers: Astra made 10 attempts. 8 passed the hidden test and 2 failed. This task is in the benchmark. 5 instances are counted: 5 passed and 0 failed.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Passed | not counted: a simple generic method solves this case | 13 | 0 | 21 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Passed | counts as a pass | 15 | 1 | 24 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Passed | not counted: a simple generic method solves this case | 12 | 0 | 19 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Failed | not counted: no solution shown for this case | 13 | 2 | 21 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Passed | counts as a pass | 13 | 0 | 20 | [read](case-05/astra-attempt/conversation.md) |
| [06](case-06) | Passed | counts as a pass | 12 | 0 | 20 | [read](case-06/astra-attempt/conversation.md) |
| [07](case-07) | Passed | counts as a pass | 11 | 0 | 16 | [read](case-07/astra-attempt/conversation.md) |
| [08](case-08) | Failed | not counted: no solution shown for this case | 14 | 0 | 24 | [read](case-08/astra-attempt/conversation.md) |
| [09](case-09) | Passed | counts as a pass | 15 | 0 | 23 | [read](case-09/astra-attempt/conversation.md) |
| [10](case-10) | Passed | not counted: a simple generic method solves this case | 11 | 0 | 19 | [read](case-10/astra-attempt/conversation.md) |

## Notes

- On three networks a simple general-purpose sharpening trick also passes, so Astra's passes there are set aside and not scored.
- For the two missed networks no allowed solution has been confirmed, so the misses are not counted as failures.
- Only the strongest of the four blur strengths was run with Astra.

## For reference

- Internal name of this task group: `adapt-camera-blur`.
- Internal names of its versions: `adapt-camera-blur-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
