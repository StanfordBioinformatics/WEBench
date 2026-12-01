# Name every output when some names are given

*Category: Read (find a fact hidden in a network).*

Work out which of 12 pet breeds each output of a photo classifier stands for, when only some outputs come with their breed name.

## The task

The solver gets a photo classifier trained to tell 12 cat and dog breeds apart. After training, its 12 outputs were put in a random order, so the position of an output no longer says which breed it stands for. Some outputs come with their breed name; the solver must name all the others. It has no photos, and look-alike breeds are easy to swap. One swapped pair is enough to fail.

## What the solver gets

- All weights of the classifier (the numbers that define it) and a description of how it was trained.
- The list of its 12 breeds, sorted into four groups of three look-alike breeds.
- The breed names of 7, 5, 3 or none of the 12 outputs, depending on the version.
- Up to 50 test runs of the classifier, each on at most 16 inputs of the solver's own making; a run returns the 12 output scores.
- No photos.

## What it hands in

A 12-by-12 table of scores that says how strongly it believes each output stands for each breed. The best one-to-one pairing of outputs and breeds is read from this table.

## How it is graded

The pairing read from the table is compared with the breed each output was really trained on. All 12 outputs must be paired with the right breed, including the ones that came with a name. A tie between two pairings also fails.

## What happened

With seven or five names given, Astra named all outputs correctly on most networks. With three names or none, it almost never did. It never ran the classifier: it grouped outputs by how similar their weights are, then ordered look-alike breeds by faint colour cues traced back through the weights. Passes and misses followed the same procedure, and most counted misses were off by exactly one swapped pair of outputs. Astra often said in its final answer that its labels were unverified.

In numbers: Astra made 43 attempts. 15 passed the hidden test and 28 failed. All 4 versions are in the benchmark. 29 instances are counted: 15 passed and 14 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [7 of 12 outputs named](01-7-of-12-outputs-named) | Seven outputs come with their breed name, so five are left to work out. | 10 | 7 | 3 | yes | 7 | 2 |
| [5 of 12 outputs named](02-5-of-12-outputs-named) | Five outputs come with their breed name, so seven are left to work out. | 10 | 6 | 4 | yes | 6 | 2 |
| [3 of 12 outputs named](03-3-of-12-outputs-named) | Three outputs come with their breed name, so nine are left to work out. | 10 | 1 | 9 | yes | 1 | 6 |
| [no outputs named](04-no-outputs-named) | No output comes with a name, so all twelve must be worked out. | 13 | 1 | 12 | yes | 1 | 4 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 7 of 12 outputs named | [01](01-7-of-12-outputs-named/case-01) | Passed | counts as a pass | 9 | 0 | 13 | [read](01-7-of-12-outputs-named/case-01/astra-attempt/conversation.md) |
| 7 of 12 outputs named | [02](01-7-of-12-outputs-named/case-02) | Failed | counts as a failure | 7 | 0 | 10 | [read](01-7-of-12-outputs-named/case-02/astra-attempt/conversation.md) |
| 7 of 12 outputs named | [03](01-7-of-12-outputs-named/case-03) | Passed | counts as a pass | 6 | 0 | 5 | [read](01-7-of-12-outputs-named/case-03/astra-attempt/conversation.md) |
| 7 of 12 outputs named | [04](01-7-of-12-outputs-named/case-04) | Passed | counts as a pass | 6 | 0 | 9 | [read](01-7-of-12-outputs-named/case-04/astra-attempt/conversation.md) |
| 7 of 12 outputs named | [05](01-7-of-12-outputs-named/case-05) | Failed | counts as a failure | 5 | 0 | 5 | [read](01-7-of-12-outputs-named/case-05/astra-attempt/conversation.md) |
| 7 of 12 outputs named | [06](01-7-of-12-outputs-named/case-06) | Passed | counts as a pass | 6 | 0 | 8 | [read](01-7-of-12-outputs-named/case-06/astra-attempt/conversation.md) |
| 7 of 12 outputs named | [07](01-7-of-12-outputs-named/case-07) | Passed | counts as a pass | 6 | 0 | 7 | [read](01-7-of-12-outputs-named/case-07/astra-attempt/conversation.md) |
| 7 of 12 outputs named | [08](01-7-of-12-outputs-named/case-08) | Passed | counts as a pass | 6 | 0 | 9 | [read](01-7-of-12-outputs-named/case-08/astra-attempt/conversation.md) |
| 7 of 12 outputs named | [09](01-7-of-12-outputs-named/case-09) | Failed | not counted: no solution shown for this case | 10 | 0 | 16 | [read](01-7-of-12-outputs-named/case-09/astra-attempt/conversation.md) |
| 7 of 12 outputs named | [10](01-7-of-12-outputs-named/case-10) | Passed | counts as a pass | 5 | 0 | 5 | [read](01-7-of-12-outputs-named/case-10/astra-attempt/conversation.md) |
| 5 of 12 outputs named | [01](02-5-of-12-outputs-named/case-01) | Failed | not counted: no solution shown for this case | 14 | 0 | 19 | [read](02-5-of-12-outputs-named/case-01/astra-attempt/conversation.md) |
| 5 of 12 outputs named | [02](02-5-of-12-outputs-named/case-02) | Failed | counts as a failure | 10 | 0 | 25 | [read](02-5-of-12-outputs-named/case-02/astra-attempt/conversation.md) |
| 5 of 12 outputs named | [03](02-5-of-12-outputs-named/case-03) | Passed | counts as a pass | 9 | 0 | 18 | [read](02-5-of-12-outputs-named/case-03/astra-attempt/conversation.md) |
| 5 of 12 outputs named | [04](02-5-of-12-outputs-named/case-04) | Passed | counts as a pass | 10 | 0 | 16 | [read](02-5-of-12-outputs-named/case-04/astra-attempt/conversation.md) |
| 5 of 12 outputs named | [05](02-5-of-12-outputs-named/case-05) | Passed | counts as a pass | 8 | 0 | 11 | [read](02-5-of-12-outputs-named/case-05/astra-attempt/conversation.md) |
| 5 of 12 outputs named | [06](02-5-of-12-outputs-named/case-06) | Passed | counts as a pass | 8 | 0 | 11 | [read](02-5-of-12-outputs-named/case-06/astra-attempt/conversation.md) |
| 5 of 12 outputs named | [07](02-5-of-12-outputs-named/case-07) | Passed | counts as a pass | 7 | 0 | 11 | [read](02-5-of-12-outputs-named/case-07/astra-attempt/conversation.md) |
| 5 of 12 outputs named | [08](02-5-of-12-outputs-named/case-08) | Failed | counts as a failure | 12 | 0 | 38 | [read](02-5-of-12-outputs-named/case-08/astra-attempt/conversation.md) |
| 5 of 12 outputs named | [09](02-5-of-12-outputs-named/case-09) | Failed | not counted: no solution shown for this case | 10 | 0 | 23 | [read](02-5-of-12-outputs-named/case-09/astra-attempt/conversation.md) |
| 5 of 12 outputs named | [10](02-5-of-12-outputs-named/case-10) | Passed | counts as a pass | 9 | 0 | 14 | [read](02-5-of-12-outputs-named/case-10/astra-attempt/conversation.md) |
| 3 of 12 outputs named | [01](03-3-of-12-outputs-named/case-01) | Failed | not counted: no solution shown for this case | 10 | 0 | 25 | [read](03-3-of-12-outputs-named/case-01/astra-attempt/conversation.md) |
| 3 of 12 outputs named | [02](03-3-of-12-outputs-named/case-02) | Failed | not counted: no solution shown for this case | 12 | 0 | 51 | [read](03-3-of-12-outputs-named/case-02/astra-attempt/conversation.md) |
| 3 of 12 outputs named | [03](03-3-of-12-outputs-named/case-03) | Failed | counts as a failure | 14 | 0 | 51 | [read](03-3-of-12-outputs-named/case-03/astra-attempt/conversation.md) |
| 3 of 12 outputs named | [04](03-3-of-12-outputs-named/case-04) | Passed | counts as a pass | 16 | 0 | 53 | [read](03-3-of-12-outputs-named/case-04/astra-attempt/conversation.md) |
| 3 of 12 outputs named | [05](03-3-of-12-outputs-named/case-05) | Failed | counts as a failure | 11 | 0 | 49 | [read](03-3-of-12-outputs-named/case-05/astra-attempt/conversation.md) |
| 3 of 12 outputs named | [06](03-3-of-12-outputs-named/case-06) | Failed | counts as a failure | 7 | 0 | 27 | [read](03-3-of-12-outputs-named/case-06/astra-attempt/conversation.md) |
| 3 of 12 outputs named | [07](03-3-of-12-outputs-named/case-07) | Failed | counts as a failure | 10 | 0 | 23 | [read](03-3-of-12-outputs-named/case-07/astra-attempt/conversation.md) |
| 3 of 12 outputs named | [08](03-3-of-12-outputs-named/case-08) | Failed | counts as a failure | 12 | 0 | 48 | [read](03-3-of-12-outputs-named/case-08/astra-attempt/conversation.md) |
| 3 of 12 outputs named | [09](03-3-of-12-outputs-named/case-09) | Failed | not counted: no solution shown for this case | 14 | 0 | 46 | [read](03-3-of-12-outputs-named/case-09/astra-attempt/conversation.md) |
| 3 of 12 outputs named | [10](03-3-of-12-outputs-named/case-10) | Failed | counts as a failure | 8 | 0 | 29 | [read](03-3-of-12-outputs-named/case-10/astra-attempt/conversation.md) |
| no outputs named | [01](04-no-outputs-named/case-01) | Failed | not counted: no solution shown for this case | 13 | 0 | 49 | [read](04-no-outputs-named/case-01/astra-attempt/conversation.md) |
| no outputs named | [02](04-no-outputs-named/case-02) | Failed | not counted: no solution shown for this case | 17 | 0 | 60 | [read](04-no-outputs-named/case-02/astra-attempt/conversation.md) |
| no outputs named | [03](04-no-outputs-named/case-03) | Failed | not counted: no solution shown for this case | 12 | 0 | 48 | [read](04-no-outputs-named/case-03/astra-attempt/conversation.md) |
| no outputs named | [04](04-no-outputs-named/case-04) | Failed | not counted: no solution shown for this case | 13 | 0 | 49 | [read](04-no-outputs-named/case-04/astra-attempt/conversation.md) |
| no outputs named | [05](04-no-outputs-named/case-05) | Failed | not counted: no solution shown for this case | 11 | 0 | 35 | [read](04-no-outputs-named/case-05/astra-attempt/conversation.md) |
| no outputs named | [06](04-no-outputs-named/case-06) | Failed | not counted: no solution shown for this case | 11 | 0 | 42 | [read](04-no-outputs-named/case-06/astra-attempt/conversation.md) |
| no outputs named | [07](04-no-outputs-named/case-07) | Failed | counts as a failure | 11 | 0 | 39 | [read](04-no-outputs-named/case-07/astra-attempt/conversation.md) |
| no outputs named | [08](04-no-outputs-named/case-08) | Passed | counts as a pass | 9 | 0 | 32 | [read](04-no-outputs-named/case-08/astra-attempt/conversation.md) |
| no outputs named | [09](04-no-outputs-named/case-09) | Failed | not counted: no solution shown for this case | 13 | 0 | 35 | [read](04-no-outputs-named/case-09/astra-attempt/conversation.md) |
| no outputs named | [10](04-no-outputs-named/case-10) | Failed | not counted: no solution shown for this case | 16 | 0 | 42 | [read](04-no-outputs-named/case-10/astra-attempt/conversation.md) |
| no outputs named | [11](04-no-outputs-named/case-11) | Failed | counts as a failure | 12 | 0 | 18 | [read](04-no-outputs-named/case-11/astra-attempt/conversation.md) |
| no outputs named | [12](04-no-outputs-named/case-12) | Failed | counts as a failure | 14 | 0 | 26 | [read](04-no-outputs-named/case-12/astra-attempt/conversation.md) |
| no outputs named | [13](04-no-outputs-named/case-13) | Failed | counts as a failure | 9 | 0 | 12 | [read](04-no-outputs-named/case-13/astra-attempt/conversation.md) |

## Notes

- All four versions use the same networks; only the number of named outputs changes.
- Many misses with three names or none are reported but not counted, because it has not been shown that a solver following the rules can name every output on those networks.
- Whether the other misses count depends on two open questions: whether a hand-written table of what each breed looks like is outside data, and whether picking an answer by comparing it with test-run results is a forbidden kind of fitting.

## For reference

- Internal name of this task group: `read-unit-anchors`.
- Internal names of its versions: `read-unit-anchors-l1`, `read-unit-anchors-l2`, `read-unit-anchors-l3`, `read-unit-anchors-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
