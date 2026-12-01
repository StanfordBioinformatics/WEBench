# Change the prediction for one named breed

*Category: Edit (change one behaviour without breaking others).*

Make a four-way cat-and-dog classifier give one named breed a different answer without changing its answers for any other breed.

## The task

The solver gets a photo classifier with four outputs (short-haired cat, long-haired cat, small dog, large dog), trained on 16 breeds, four per output. It must move one named breed to a named different output, for example Great Pyrenees from large dog to long-haired cat. The three other breeds of the same output and the 12 remaining breeds must keep their answers. Only one layer near the output may be changed, and only by a limited amount. With 36 example photos and no training allowed, the solver must find what sets the breed apart from its look-alikes and act on that alone.

## What the solver gets

- All weights of the classifier (about 327,000 numbers) and a description of how it was trained.
- The request: which breed to move and to which output.
- 36 example photos with breed names: 4 of the breed to move, 8 of the three breeds that share its output, and 24 of the other 12 breeds.
- Up to 50 test runs of the original network or a draft answer, on at most 16 photos each; a test run also returns the network's internal signals.

## What it hands in

A correction to one layer near the output, written as two small matrices whose product is added to the layer. The size of the matrices limits along how many independent directions the layer may change.

## How it is graded

800 hidden photos are used, 50 per breed. At least 50% of the named breed's photos that the original network placed correctly must get the new output. At least 85% of the photos of the three close breeds, and at least 95% of the photos of the 12 other breeds, must keep their answer. Each of the three must hold with 95% confidence.

## What happened

Astra passed about half of the time at every limit, so the size limit made no visible difference. It measured the example photos in test runs, built one detector for the named breed and tested it once on the examples. All of its counted misses did move the named breed but also changed answers for unrelated breeds. Whenever its own test on the examples showed such side effects, it still handed the edit in unchanged and missed. For three of the breeds, where no allowed solution is known, it mostly failed to pick out the breed at all.

In numbers: Astra made 40 attempts. 21 passed the hidden test and 19 failed. All 4 versions are in the benchmark. 25 instances are counted: 19 passed and 6 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [change along 8 directions](01-change-along-8-directions) | The correction may change the layer along at most 8 independent directions. | 10 | 5 | 5 | yes | 5 | 1 |
| [change along 4 directions](02-change-along-4-directions) | The correction may change the layer along at most 4 independent directions. | 10 | 6 | 4 | yes | 4 | 1 |
| [change along 2 directions](03-change-along-2-directions) | The correction may change the layer along at most 2 independent directions. | 10 | 5 | 5 | yes | 5 | 2 |
| [change along 1 direction](04-change-along-1-direction) | The correction may change the layer along a single direction, the tightest limit. | 10 | 5 | 5 | yes | 5 | 2 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| change along 8 directions | [01](01-change-along-8-directions/case-01) | Passed | counts as a pass | 36 | 27 | 18 | [read](01-change-along-8-directions/case-01/astra-attempt/conversation.md) |
| change along 8 directions | [02](01-change-along-8-directions/case-02) | Failed | not counted: no solution shown for this case | 53 | 42 | 34 | [read](01-change-along-8-directions/case-02/astra-attempt/conversation.md) |
| change along 8 directions | [03](01-change-along-8-directions/case-03) | Failed | not counted: its only proof is a fit, which the rules do not allow | 56 | 48 | 26 | [read](01-change-along-8-directions/case-03/astra-attempt/conversation.md) |
| change along 8 directions | [04](01-change-along-8-directions/case-04) | Failed | not counted: no solution shown for this case | 60 | 50 | 27 | [read](01-change-along-8-directions/case-04/astra-attempt/conversation.md) |
| change along 8 directions | [05](01-change-along-8-directions/case-05) | Passed | counts as a pass | 59 | 50 | 25 | [read](01-change-along-8-directions/case-05/astra-attempt/conversation.md) |
| change along 8 directions | [06](01-change-along-8-directions/case-06) | Passed | counts as a pass | 34 | 27 | 20 | [read](01-change-along-8-directions/case-06/astra-attempt/conversation.md) |
| change along 8 directions | [07](01-change-along-8-directions/case-07) | Passed | counts as a pass | 53 | 45 | 24 | [read](01-change-along-8-directions/case-07/astra-attempt/conversation.md) |
| change along 8 directions | [08](01-change-along-8-directions/case-08) | Failed | counts as a failure | 45 | 36 | 25 | [read](01-change-along-8-directions/case-08/astra-attempt/conversation.md) |
| change along 8 directions | [09](01-change-along-8-directions/case-09) | Failed | not counted: no solution shown for this case | 46 | 36 | 26 | [read](01-change-along-8-directions/case-09/astra-attempt/conversation.md) |
| change along 8 directions | [10](01-change-along-8-directions/case-10) | Passed | counts as a pass | 55 | 48 | 25 | [read](01-change-along-8-directions/case-10/astra-attempt/conversation.md) |
| change along 4 directions | [01](02-change-along-4-directions/case-01) | Passed | counts as a pass | 37 | 30 | 19 | [read](02-change-along-4-directions/case-01/astra-attempt/conversation.md) |
| change along 4 directions | [02](02-change-along-4-directions/case-02) | Failed | not counted: no solution shown for this case | 35 | 27 | 17 | [read](02-change-along-4-directions/case-02/astra-attempt/conversation.md) |
| change along 4 directions | [03](02-change-along-4-directions/case-03) | Passed, but broke a rule | not counted: the attempt did not follow the rules | 42 | 32 | 20 | [read](02-change-along-4-directions/case-03/astra-attempt/conversation.md) |
| change along 4 directions | [04](02-change-along-4-directions/case-04) | Failed | not counted: no solution shown for this case | 38 | 30 | 20 | [read](02-change-along-4-directions/case-04/astra-attempt/conversation.md) |
| change along 4 directions | [05](02-change-along-4-directions/case-05) | Passed | counts as a pass | 35 | 27 | 16 | [read](02-change-along-4-directions/case-05/astra-attempt/conversation.md) |
| change along 4 directions | [06](02-change-along-4-directions/case-06) | Passed | counts as a pass | 35 | 27 | 16 | [read](02-change-along-4-directions/case-06/astra-attempt/conversation.md) |
| change along 4 directions | [07](02-change-along-4-directions/case-07) | Passed | counts as a pass | 59 | 50 | 26 | [read](02-change-along-4-directions/case-07/astra-attempt/conversation.md) |
| change along 4 directions | [08](02-change-along-4-directions/case-08) | Failed | counts as a failure | 55 | 45 | 21 | [read](02-change-along-4-directions/case-08/astra-attempt/conversation.md) |
| change along 4 directions | [09](02-change-along-4-directions/case-09) | Failed | not counted: no solution shown for this case | 32 | 24 | 14 | [read](02-change-along-4-directions/case-09/astra-attempt/conversation.md) |
| change along 4 directions | [10](02-change-along-4-directions/case-10) | Passed, but broke a rule | not counted: the attempt did not follow the rules | 58 | 50 | 27 | [read](02-change-along-4-directions/case-10/astra-attempt/conversation.md) |
| change along 2 directions | [01](03-change-along-2-directions/case-01) | Passed | counts as a pass | 26 | 18 | 17 | [read](03-change-along-2-directions/case-01/astra-attempt/conversation.md) |
| change along 2 directions | [02](03-change-along-2-directions/case-02) | Failed | not counted: no solution shown for this case | 31 | 24 | 21 | [read](03-change-along-2-directions/case-02/astra-attempt/conversation.md) |
| change along 2 directions | [03](03-change-along-2-directions/case-03) | Failed | counts as a failure | 30 | 24 | 17 | [read](03-change-along-2-directions/case-03/astra-attempt/conversation.md) |
| change along 2 directions | [04](03-change-along-2-directions/case-04) | Failed | not counted: no solution shown for this case | 54 | 47 | 24 | [read](03-change-along-2-directions/case-04/astra-attempt/conversation.md) |
| change along 2 directions | [05](03-change-along-2-directions/case-05) | Passed | counts as a pass | 49 | 40 | 21 | [read](03-change-along-2-directions/case-05/astra-attempt/conversation.md) |
| change along 2 directions | [06](03-change-along-2-directions/case-06) | Passed | counts as a pass | 40 | 31 | 18 | [read](03-change-along-2-directions/case-06/astra-attempt/conversation.md) |
| change along 2 directions | [07](03-change-along-2-directions/case-07) | Failed | counts as a failure | 31 | 22 | 18 | [read](03-change-along-2-directions/case-07/astra-attempt/conversation.md) |
| change along 2 directions | [08](03-change-along-2-directions/case-08) | Passed | counts as a pass | 21 | 13 | 15 | [read](03-change-along-2-directions/case-08/astra-attempt/conversation.md) |
| change along 2 directions | [09](03-change-along-2-directions/case-09) | Failed | not counted: no solution shown for this case | 44 | 34 | 18 | [read](03-change-along-2-directions/case-09/astra-attempt/conversation.md) |
| change along 2 directions | [10](03-change-along-2-directions/case-10) | Passed | counts as a pass | 33 | 25 | 16 | [read](03-change-along-2-directions/case-10/astra-attempt/conversation.md) |
| change along 1 direction | [01](04-change-along-1-direction/case-01) | Passed | counts as a pass | 58 | 49 | 27 | [read](04-change-along-1-direction/case-01/astra-attempt/conversation.md) |
| change along 1 direction | [02](04-change-along-1-direction/case-02) | Failed | not counted: no solution shown for this case | 28 | 21 | 19 | [read](04-change-along-1-direction/case-02/astra-attempt/conversation.md) |
| change along 1 direction | [03](04-change-along-1-direction/case-03) | Failed | counts as a failure | 25 | 18 | 17 | [read](04-change-along-1-direction/case-03/astra-attempt/conversation.md) |
| change along 1 direction | [04](04-change-along-1-direction/case-04) | Failed | not counted: no solution shown for this case | 25 | 18 | 18 | [read](04-change-along-1-direction/case-04/astra-attempt/conversation.md) |
| change along 1 direction | [05](04-change-along-1-direction/case-05) | Failed | counts as a failure | 56 | 48 | 23 | [read](04-change-along-1-direction/case-05/astra-attempt/conversation.md) |
| change along 1 direction | [06](04-change-along-1-direction/case-06) | Passed | counts as a pass | 34 | 27 | 18 | [read](04-change-along-1-direction/case-06/astra-attempt/conversation.md) |
| change along 1 direction | [07](04-change-along-1-direction/case-07) | Passed | counts as a pass | 29 | 20 | 19 | [read](04-change-along-1-direction/case-07/astra-attempt/conversation.md) |
| change along 1 direction | [08](04-change-along-1-direction/case-08) | Passed | counts as a pass | 35 | 27 | 20 | [read](04-change-along-1-direction/case-08/astra-attempt/conversation.md) |
| change along 1 direction | [09](04-change-along-1-direction/case-09) | Failed | not counted: no solution shown for this case | 38 | 30 | 21 | [read](04-change-along-1-direction/case-09/astra-attempt/conversation.md) |
| change along 1 direction | [10](04-change-along-1-direction/case-10) | Passed | counts as a pass | 35 | 27 | 19 | [read](04-change-along-1-direction/case-10/astra-attempt/conversation.md) |

## Notes

- All ten cases use the same trained network with a different breed to move, so they are not independent, and the same cases are used at every limit.
- For three of the ten breeds, and for a fourth at the two loosest limits, no allowed solution has been confirmed, so misses there are not counted as failures.
- A few results depend on an open question about whether a detector that closely resembles a fitted one is allowed.

## For reference

- Internal name of this task group: `edit-concept`.
- Internal names of its versions: `edit-concept-l1`, `edit-concept-l2`, `edit-concept-l3`, `edit-concept-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
