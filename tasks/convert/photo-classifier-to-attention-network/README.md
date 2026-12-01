# Turn a photo classifier into an attention network

*Category: Convert (rewrite a network in a different form).*

Convert a convolutional classifier for 8 cat and dog breeds into a small attention network that makes the same predictions, without any photos.

## The task

The solver gets a photo classifier for 8 cat and dog breeds. It is a convolutional network: it scans the photo with small sliding filters. The solver must write all the weights of a very different kind of network, which cuts the photo into 64 patches and lets them exchange information through two attention blocks, the building block of transformer networks. The new network should name the same breed as the original on real photos. No photos are given, and there is no layer-by-layer match between the two designs.

## What the solver gets

- All weights of the original classifier (about 327,000 numbers), with a description of its layers and of how it was trained.
- The exact layout of the new network (about 83,000 numbers to fill in).
- No photos. The 8 breeds are not named.
- Up to 50 test runs of the original or of its own candidates, each on at most 16 images that the solver makes itself. A run returns the breed scores only.

## What it hands in

All weights of the new attention network.

## How it is graded

Both networks are run on about 400 hidden photos of the same 8 breeds. The new network must name the same top breed as the original on at least 44% of them, with the whole statistical uncertainty range above that mark. For comparison, a network that always gives the same answer would agree on about 15 to 25%.

## What happened

Every attempt missed by a wide margin. Astra translated the original weights into the new layout by hand, using mathematical approximations and assumed statistics of photos in place of real ones. It ran a single quick sanity test on made-up inputs and left the rest of its test runs unused. One answer agreed with the original less often than a constant answer would.

In numbers: Astra made 5 attempts. 0 passed the hidden test and 5 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 25 | 1 | 59 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 12 | 1 | 35 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 10 | 1 | 18 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 14 | 1 | 46 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 26 | 1 | 59 | [read](case-05/astra-attempt/conversation.md) |

## Notes

- These misses are unresolved and are not counted as failures: it has not been shown that the task can be solved with the allowed methods and materials.
- Even training the new network to copy the original without real photos, which the rules forbid, does not reach the mark.

## For reference

- Internal name of this task group: `hunt-w10-convert-tinyvit`.
- Internal names of its versions: `hunt-w10-convert-tinyvit`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
