# Keep one row of a photo classifier's filters

*Category: Convert (rewrite a network in a different form).*

Replace the 3-by-5 first-layer filters of a photo classifier with filters that are only one pixel high, keeping its predictions.

## The task

The solver gets a classifier that recognises 20 cat and dog breeds in small colour photos. Its first layer scans the photo with filters 3 pixels high and 5 pixels wide. The solver must write a new first layer whose filters are a single row, and leave every later layer as it is. The classifier should still name the same breed on real photos. Dropping two of the three rows removes most of what the filters see in the up-and-down direction, and no photos are given to show how to make up for it.

## What the solver gets

- All weights of the classifier, with a description of its layers.
- How it was trained: from scratch, on about 150 photos of each of 20 named breeds.
- No photos at all.
- Up to 50 test runs of the original or of its own candidates, each on at most 16 images that the solver makes itself. A run returns the breed scores only.

## What it hands in

The new first layer: 32 single-row filters per colour (5 or 3 pixels wide, depending on the version), and one offset per filter.

## How it is graded

The new and the original classifier are run on 1,848 hidden photos of 37 cat and dog breeds, 17 of which the classifier was never trained on. The grader counts how often both name the same top breed. This agreement must reach 65% even after a statistical safety margin is subtracted, so a borderline result fails.

## What happened

With one row and five columns, Astra missed almost every time. The only pass came when it restored the full strength of every filter after squeezing it into one row. In the other attempts it restored the strength only partly or not at all, on purpose: it reasoned that the lost information could not be represented and that a full boost would amplify unrelated parts of the filter. With one row and three columns every attempt missed. Astra never ran its new classifier before handing it in.

In numbers: Astra made 15 attempts. 1 passed the hidden test and 14 failed. 1 of the 2 versions are in the benchmark. 6 instances are counted: 1 passed and 5 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [one row, five columns](01-one-row-five-columns) | The new filters are 1 pixel high and 5 pixels wide. | 8 | 1 | 7 | yes | 1 | 5 |
| [one row, three columns](02-one-row-three-columns) | The new filters are 1 pixel high and 3 pixels wide; this exploratory version is not scored. | 7 | 0 | 7 | no | 0 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| one row, five columns | [01](01-one-row-five-columns/case-01) | Failed | counts as a failure | 11 | 0 | 21 | [read](01-one-row-five-columns/case-01/astra-attempt/conversation.md) |
| one row, five columns | [02](01-one-row-five-columns/case-02) | Failed | counts as a failure | 7 | 0 | 15 | [read](01-one-row-five-columns/case-02/astra-attempt/conversation.md) |
| one row, five columns | [03](01-one-row-five-columns/case-03) | Failed | counts as a failure | 8 | 0 | 10 | [read](01-one-row-five-columns/case-03/astra-attempt/conversation.md) |
| one row, five columns | [04](01-one-row-five-columns/case-04) | Failed | counts as a failure | 8 | 0 | 16 | [read](01-one-row-five-columns/case-04/astra-attempt/conversation.md) |
| one row, five columns | [05](01-one-row-five-columns/case-05) | Failed | not counted: no solution shown for this case | 7 | 0 | 14 | [read](01-one-row-five-columns/case-05/astra-attempt/conversation.md) |
| one row, five columns | [06](01-one-row-five-columns/case-06) | Failed | counts as a failure | 7 | 0 | 14 | [read](01-one-row-five-columns/case-06/astra-attempt/conversation.md) |
| one row, five columns | [07](01-one-row-five-columns/case-07) | Failed | not counted: no solution shown for this case | 8 | 0 | 18 | [read](01-one-row-five-columns/case-07/astra-attempt/conversation.md) |
| one row, five columns | [08](01-one-row-five-columns/case-08) | Passed | counts as a pass | 7 | 0 | 12 | [read](01-one-row-five-columns/case-08/astra-attempt/conversation.md) |
| one row, three columns | [01](02-one-row-three-columns/case-01) | Failed | not scored, this version is not in the benchmark: exploratory version that our own solutions do not pass reliably | 7 | 0 | 12 | [read](02-one-row-three-columns/case-01/astra-attempt/conversation.md) |
| one row, three columns | [02](02-one-row-three-columns/case-02) | Failed | not scored, this version is not in the benchmark: exploratory version that our own solutions do not pass reliably | 13 | 0 | 27 | [read](02-one-row-three-columns/case-02/astra-attempt/conversation.md) |
| one row, three columns | [03](02-one-row-three-columns/case-03) | Failed | not scored, this version is not in the benchmark: exploratory version that our own solutions do not pass reliably | 11 | 0 | 17 | [read](02-one-row-three-columns/case-03/astra-attempt/conversation.md) |
| one row, three columns | [04](02-one-row-three-columns/case-04) | Failed | not scored, this version is not in the benchmark: exploratory version that our own solutions do not pass reliably | 6 | 0 | 13 | [read](02-one-row-three-columns/case-04/astra-attempt/conversation.md) |
| one row, three columns | [05](02-one-row-three-columns/case-05) | Failed | not scored, this version is not in the benchmark: exploratory version that our own solutions do not pass reliably | 9 | 0 | 17 | [read](02-one-row-three-columns/case-05/astra-attempt/conversation.md) |
| one row, three columns | [06](02-one-row-three-columns/case-06) | Failed | not scored, this version is not in the benchmark: exploratory version that our own solutions do not pass reliably | 12 | 0 | 22 | [read](02-one-row-three-columns/case-06/astra-attempt/conversation.md) |
| one row, three columns | [07](02-one-row-three-columns/case-07) | Failed | not scored, this version is not in the benchmark: exploratory version that our own solutions do not pass reliably | 12 | 0 | 19 | [read](02-one-row-three-columns/case-07/astra-attempt/conversation.md) |

## Notes

- The version with one row and three columns is exploratory and not scored: no allowed method is known to pass it.
- In the version with one row and five columns, a passing allowed method is confirmed for 3 of the 8 networks. The misses on the other 5 are unresolved.
- Some networks are left out: 2 in the five-column version because a standard method already passes on them, and 3 in the three-column version because the benchmark's reference answer did not clear the mark with enough margin.
- The matching step that removes columns instead of rows (3-by-3 filters, same 65% mark) belongs to the group on narrowing the first filters.

## For reference

- Internal name of this task group: `convert-photo-rows`.
- Internal names of its versions: `convert-photo-rows-l2`, `convert-photo-rows-l3`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
