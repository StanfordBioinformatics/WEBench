# Turn a photo classifier into a patch-based network

*Category: Convert (rewrite a network in a different form).*

Convert a convolutional classifier for 8 cat and dog breeds into a network of plain layers applied to image patches, without any photos.

## The task

The solver gets a photo classifier for 8 cat and dog breeds. It is a convolutional network: it scans the photo with small sliding filters. The solver must write all the weights of a simpler design with no sliding filters. The new network cuts the photo into 64 patches, runs each patch through the same two plain layers, averages the results and finishes with two more layers. It should name the same breed as the original on real photos, but no photos are given and the two designs have no layer-by-layer match.

## What the solver gets

- All weights of the original classifier (about 327,000 numbers), with a description of its layers and of how it was trained.
- The exact layout of the new network (about 67,000 numbers to fill in).
- No photos. The 8 breeds are not named.
- Up to 50 test runs of the original or of its own candidates, each on at most 16 images that the solver makes itself. A run returns the breed scores only.

## What it hands in

All weights of the new patch-based network.

## How it is graded

Both networks are run on about 400 hidden photos of the same 8 breeds. The new network must name the same top breed as the original on at least 46% of them, with the whole statistical uncertainty range above that mark. For comparison, a network that always gives the same answer would agree on about 15%.

## What happened

Every attempt missed by a wide margin. Astra built the new weights by hand from the original ones. It estimated typical photo statistics from numbers stored in the network and used them to replace the deeper layers by simpler approximations. It ran at most one or two quick sanity tests on made-up inputs and left almost all of its test runs unused.

In numbers: Astra made 5 attempts. 0 passed the hidden test and 5 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 15 | 2 | 45 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 21 | 1 | 49 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 14 | 0 | 33 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 14 | 1 | 35 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 14 | 1 | 39 | [read](case-05/astra-attempt/conversation.md) |

## Notes

- These misses are unresolved and are not counted as failures: it has not been shown that the task can be solved with the allowed methods and materials.
- Even training the new network to copy the original without real photos, which the rules forbid, does not reach the mark.

## For reference

- Internal name of this task group: `hunt-w8-convert-patchmlp`.
- Internal names of its versions: `hunt-w8-convert-patchmlp`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
