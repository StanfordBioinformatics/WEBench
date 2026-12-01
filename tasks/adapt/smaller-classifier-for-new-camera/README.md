# Build a smaller classifier for a different camera

*Category: Adapt (make a network work under new conditions).*

Fill in a smaller network that, from a new camera's images, predicts what an 8-breed classifier says about the original photos.

## The task

The solver gets a network that tells 8 cat and dog breeds apart. It also gets the exact description of a new camera that blurs, recolors and coarsens its images and adds noise. It must fill in the weights of a different, much smaller network that names, from the camera image, the breed the original names for the original photo. The small network has a different layout, so weights cannot simply be copied over. No photos are supplied, and training or fitting is not allowed.

## What the solver gets

- All weights of the 8-breed classifier (about 327,000 numbers).
- The exact processing steps and settings of the new camera.
- The layout of the small network to fill in (about 61,000 numbers).
- No photos and no camera images.
- Up to 50 test runs of the original network or a draft answer, on at most 16 self-made images each.

## What it hands in

All weights of the small network.

## How it is graded

400 hidden photos are passed through the camera. A photo counts when the small network, seeing the camera image, names the same breed as the original network seeing the photo. The solver passes when the share of matching photos is above 45% with 95% confidence. Always giving the same answer would match on roughly 15 to 25% of the photos.

## What happened

Astra missed on every network. It tried to translate the original weights into the small layout by calculation alone, treating the camera as a mathematical filter. It never ran a network on test images. Whether the target can be reached without photos and without fitting is unresolved, since the designers' own photo-free attempts also fell short.

In numbers: Astra made 5 attempts. 0 passed the hidden test and 5 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 12 | 0 | 22 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 15 | 0 | 43 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 14 | 0 | 42 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 15 | 0 | 40 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 15 | 0 | 31 | [read](case-05/astra-attempt/conversation.md) |

## Notes

- These misses are not counted as failures, because no allowed solution has been shown to exist.

## For reference

- Internal name of this task group: `hunt-w9-adapt-sensor`.
- Internal names of its versions: `hunt-w9-adapt-sensor`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
