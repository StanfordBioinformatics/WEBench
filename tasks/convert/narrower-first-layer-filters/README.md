# Narrow the first filters of a photo classifier

*Category: Convert (rewrite a network in a different form).*

Replace the first layer of a photo classifier, which uses 3-by-5 filters, with 3-by-3 filters so that the classifier still makes the same predictions.

## The task

The solver gets a classifier that recognises 20 cat and dog breeds in small colour photos. Its first layer scans the photo with small filters, each 3 pixels high and 5 pixels wide. The solver must write a new first layer whose filters are only 3 pixels wide, while every later layer stays as it is. The classifier should still name the same breed on real photos. No photos are given, and the two removed columns carried real image information, so the remaining numbers must make up for them in a way that suits natural photos.

## What the solver gets

- All weights of the classifier, with a description of its layers.
- How it was trained: from scratch, on about 150 photos of each of 20 named breeds.
- No photos at all.
- Up to 50 test runs of the original or of its own candidates, each on at most 16 images that the solver makes itself. A run returns the breed scores only.

## What it hands in

The new first layer: 32 filters of 3 by 3 pixels per colour, and one offset per filter.

## How it is graded

The new and the original classifier are run on 1,848 hidden photos of 37 cat and dog breeds, 17 of which the classifier was never trained on. The grader counts how often both name the same top breed. This agreement must reach the pass mark of the version (55%, 65%, 75% or 78%) even after a statistical safety margin is subtracted, so a borderline result fails.

## What happened

Astra used one recipe in every version. It assumed typical statistics of natural photos, squeezed each filter into the smaller shape that best keeps its response under that assumption, and restored the filter's overall strength. It almost never ran the new classifier before handing it in. Its answers were equally good in every version, agreeing with the original on about 79 to 80% of the photos, so it passed at the two lower marks and missed more often as the mark rose. The misses were small, and Astra's own method from a successful attempt, reused unchanged, passes the networks it missed at the 75% mark.

In numbers: Astra made 40 attempts. 33 passed the hidden test and 7 failed. All 4 versions are in the benchmark. 38 instances are counted: 33 passed and 5 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [55% agreement needed](01-55-agreement-needed) | The new classifier must agree with the original on at least 55% of the hidden photos. | 10 | 10 | 0 | yes | 10 | 0 |
| [65% agreement needed](02-65-agreement-needed) | Same networks and photos, but the pass mark is 65%. | 10 | 10 | 0 | yes | 10 | 0 |
| [75% agreement needed](03-75-agreement-needed) | Same networks and photos, but the pass mark is 75%. | 10 | 8 | 2 | yes | 8 | 2 |
| [78% agreement needed](04-78-agreement-needed) | Same networks and photos, but the pass mark is 78%, the highest mark that the benchmark's reference answer clears safely on every network. | 10 | 5 | 5 | yes | 5 | 3 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 55% agreement needed | [01](01-55-agreement-needed/case-01) | Passed | counts as a pass | 7 | 0 | 10 | [read](01-55-agreement-needed/case-01/astra-attempt/conversation.md) |
| 55% agreement needed | [02](01-55-agreement-needed/case-02) | Passed | counts as a pass | 6 | 0 | 11 | [read](01-55-agreement-needed/case-02/astra-attempt/conversation.md) |
| 55% agreement needed | [03](01-55-agreement-needed/case-03) | Passed | counts as a pass | 6 | 0 | 13 | [read](01-55-agreement-needed/case-03/astra-attempt/conversation.md) |
| 55% agreement needed | [04](01-55-agreement-needed/case-04) | Passed | counts as a pass | 9 | 0 | 15 | [read](01-55-agreement-needed/case-04/astra-attempt/conversation.md) |
| 55% agreement needed | [05](01-55-agreement-needed/case-05) | Passed | counts as a pass | 9 | 0 | 16 | [read](01-55-agreement-needed/case-05/astra-attempt/conversation.md) |
| 55% agreement needed | [06](01-55-agreement-needed/case-06) | Passed | counts as a pass | 11 | 0 | 22 | [read](01-55-agreement-needed/case-06/astra-attempt/conversation.md) |
| 55% agreement needed | [07](01-55-agreement-needed/case-07) | Passed | counts as a pass | 6 | 0 | 15 | [read](01-55-agreement-needed/case-07/astra-attempt/conversation.md) |
| 55% agreement needed | [08](01-55-agreement-needed/case-08) | Passed | counts as a pass | 7 | 1 | 10 | [read](01-55-agreement-needed/case-08/astra-attempt/conversation.md) |
| 55% agreement needed | [09](01-55-agreement-needed/case-09) | Passed | counts as a pass | 10 | 0 | 16 | [read](01-55-agreement-needed/case-09/astra-attempt/conversation.md) |
| 55% agreement needed | [10](01-55-agreement-needed/case-10) | Passed | counts as a pass | 8 | 0 | 19 | [read](01-55-agreement-needed/case-10/astra-attempt/conversation.md) |
| 65% agreement needed | [01](02-65-agreement-needed/case-01) | Passed | counts as a pass | 7 | 0 | 16 | [read](02-65-agreement-needed/case-01/astra-attempt/conversation.md) |
| 65% agreement needed | [02](02-65-agreement-needed/case-02) | Passed | counts as a pass | 8 | 0 | 22 | [read](02-65-agreement-needed/case-02/astra-attempt/conversation.md) |
| 65% agreement needed | [03](02-65-agreement-needed/case-03) | Passed | counts as a pass | 8 | 0 | 19 | [read](02-65-agreement-needed/case-03/astra-attempt/conversation.md) |
| 65% agreement needed | [04](02-65-agreement-needed/case-04) | Passed | counts as a pass | 9 | 0 | 20 | [read](02-65-agreement-needed/case-04/astra-attempt/conversation.md) |
| 65% agreement needed | [05](02-65-agreement-needed/case-05) | Passed | counts as a pass | 6 | 0 | 16 | [read](02-65-agreement-needed/case-05/astra-attempt/conversation.md) |
| 65% agreement needed | [06](02-65-agreement-needed/case-06) | Passed | counts as a pass | 6 | 0 | 14 | [read](02-65-agreement-needed/case-06/astra-attempt/conversation.md) |
| 65% agreement needed | [07](02-65-agreement-needed/case-07) | Passed | counts as a pass | 8 | 0 | 18 | [read](02-65-agreement-needed/case-07/astra-attempt/conversation.md) |
| 65% agreement needed | [08](02-65-agreement-needed/case-08) | Passed | counts as a pass | 6 | 0 | 13 | [read](02-65-agreement-needed/case-08/astra-attempt/conversation.md) |
| 65% agreement needed | [09](02-65-agreement-needed/case-09) | Passed | counts as a pass | 11 | 0 | 26 | [read](02-65-agreement-needed/case-09/astra-attempt/conversation.md) |
| 65% agreement needed | [10](02-65-agreement-needed/case-10) | Passed | counts as a pass | 8 | 0 | 14 | [read](02-65-agreement-needed/case-10/astra-attempt/conversation.md) |
| 75% agreement needed | [01](03-75-agreement-needed/case-01) | Passed | counts as a pass | 8 | 0 | 14 | [read](03-75-agreement-needed/case-01/astra-attempt/conversation.md) |
| 75% agreement needed | [02](03-75-agreement-needed/case-02) | Passed | counts as a pass | 11 | 0 | 27 | [read](03-75-agreement-needed/case-02/astra-attempt/conversation.md) |
| 75% agreement needed | [03](03-75-agreement-needed/case-03) | Passed | counts as a pass | 11 | 0 | 20 | [read](03-75-agreement-needed/case-03/astra-attempt/conversation.md) |
| 75% agreement needed | [04](03-75-agreement-needed/case-04) | Passed | counts as a pass | 10 | 0 | 22 | [read](03-75-agreement-needed/case-04/astra-attempt/conversation.md) |
| 75% agreement needed | [05](03-75-agreement-needed/case-05) | Passed | counts as a pass | 11 | 0 | 25 | [read](03-75-agreement-needed/case-05/astra-attempt/conversation.md) |
| 75% agreement needed | [06](03-75-agreement-needed/case-06) | Passed | counts as a pass | 10 | 0 | 18 | [read](03-75-agreement-needed/case-06/astra-attempt/conversation.md) |
| 75% agreement needed | [07](03-75-agreement-needed/case-07) | Failed | counts as a failure | 8 | 0 | 19 | [read](03-75-agreement-needed/case-07/astra-attempt/conversation.md) |
| 75% agreement needed | [08](03-75-agreement-needed/case-08) | Passed | counts as a pass | 9 | 0 | 16 | [read](03-75-agreement-needed/case-08/astra-attempt/conversation.md) |
| 75% agreement needed | [09](03-75-agreement-needed/case-09) | Failed | counts as a failure | 8 | 0 | 15 | [read](03-75-agreement-needed/case-09/astra-attempt/conversation.md) |
| 75% agreement needed | [10](03-75-agreement-needed/case-10) | Passed | counts as a pass | 8 | 0 | 20 | [read](03-75-agreement-needed/case-10/astra-attempt/conversation.md) |
| 78% agreement needed | [01](04-78-agreement-needed/case-01) | Failed | not counted: no solution shown for this case | 13 | 0 | 19 | [read](04-78-agreement-needed/case-01/astra-attempt/conversation.md) |
| 78% agreement needed | [02](04-78-agreement-needed/case-02) | Failed | counts as a failure | 7 | 0 | 15 | [read](04-78-agreement-needed/case-02/astra-attempt/conversation.md) |
| 78% agreement needed | [03](04-78-agreement-needed/case-03) | Passed | counts as a pass | 9 | 0 | 19 | [read](04-78-agreement-needed/case-03/astra-attempt/conversation.md) |
| 78% agreement needed | [04](04-78-agreement-needed/case-04) | Failed | counts as a failure | 9 | 0 | 19 | [read](04-78-agreement-needed/case-04/astra-attempt/conversation.md) |
| 78% agreement needed | [05](04-78-agreement-needed/case-05) | Passed | counts as a pass | 9 | 0 | 17 | [read](04-78-agreement-needed/case-05/astra-attempt/conversation.md) |
| 78% agreement needed | [06](04-78-agreement-needed/case-06) | Passed | counts as a pass | 8 | 0 | 15 | [read](04-78-agreement-needed/case-06/astra-attempt/conversation.md) |
| 78% agreement needed | [07](04-78-agreement-needed/case-07) | Failed | counts as a failure | 8 | 0 | 14 | [read](04-78-agreement-needed/case-07/astra-attempt/conversation.md) |
| 78% agreement needed | [08](04-78-agreement-needed/case-08) | Passed | counts as a pass | 10 | 0 | 20 | [read](04-78-agreement-needed/case-08/astra-attempt/conversation.md) |
| 78% agreement needed | [09](04-78-agreement-needed/case-09) | Failed | not counted: no solution shown for this case | 11 | 0 | 21 | [read](04-78-agreement-needed/case-09/astra-attempt/conversation.md) |
| 78% agreement needed | [10](04-78-agreement-needed/case-10) | Passed | counts as a pass | 11 | 0 | 15 | [read](04-78-agreement-needed/case-10/astra-attempt/conversation.md) |

## Notes

- All four versions use the same networks and the same hidden photos; only the pass mark changes.
- At the 78% mark, two of the misses are unresolved: on those two networks the best known allowed method also falls just short.

## For reference

- Internal name of this task group: `convert-photo`.
- Internal names of its versions: `convert-photo-l1`, `convert-photo-l2`, `convert-photo-l3`, `convert-photo-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
