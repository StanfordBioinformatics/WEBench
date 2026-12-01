# Redirect several breeds to their named partners

*Category: Edit (change one behaviour without breaking others).*

Rewrite the output layer of a 20-breed classifier so that photos of some breeds are named as their look-alike partner breeds.

## The task

The solver gets a photo classifier of 20 cat and dog breeds that come in look-alike pairs. For several pairs, photos of one breed must from now on be named as the other, for example every Samoyed as a Great Pyrenees. The solver writes a new output layer, and the rest of the network stays as it is. The new layer must send the redirected breeds to their partners and still recognise the other breeds. With no photos and no training allowed, each partner's output must be rebuilt by calculation so that it stands for either of the two breeds.

## What the solver gets

- All weights of the 20-breed classifier.
- The list of redirects: which breed must be named as which.
- No photos.
- Up to 50 test runs of the original network or a draft answer, on at most 16 self-made images each; a test run also returns the network's internal signals.

## What it hands in

A new output layer: one row of weights and one offset for each of the 20 breed outputs.

## How it is graded

The network with the new layer is run on about 1,000 hidden photos. It is compared with a reference output layer that the designers trained with real photos for the same request. On photos of the redirected breeds it may be at most 10 percentage points worse than the reference at giving the required name. On photos of the other breeds it may be at most 5 points worse, and both must hold with 95% confidence.

## What happened

Astra missed on most networks at both sizes. It usually built each merged output as a weighted average or sum of the two breeds' rows of weights, which weakens what is specific to each breed. The few attempts that kept something close to the larger of the two weights mostly passed. Several times it considered taking the larger weight and rejected the idea, and it almost never ran a draft answer before handing it in. A ten-line recipe from one of its own passing attempts, reused unchanged, solves most of the networks it failed with ten redirects.

In numbers: Astra made 20 attempts. 5 passed the hidden test and 15 failed. All 2 versions are in the benchmark. 14 instances are counted: 4 passed and 10 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [5 breeds redirected](01-5-breeds-redirected) | Five of the ten look-alike pairs are merged into one name each. | 10 | 3 | 7 | yes | 2 | 4 |
| [10 breeds redirected](02-10-breeds-redirected) | All ten pairs are merged, so half of the outputs are switched off. | 10 | 2 | 8 | yes | 2 | 6 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 5 breeds redirected | [01](01-5-breeds-redirected/case-01) | Failed | not counted: a simple generic method solves this case | 5 | 0 | 42 | [read](01-5-breeds-redirected/case-01/astra-attempt/conversation.md) |
| 5 breeds redirected | [02](01-5-breeds-redirected/case-02) | Passed | counts as a pass | 5 | 0 | 14 | [read](01-5-breeds-redirected/case-02/astra-attempt/conversation.md) |
| 5 breeds redirected | [03](01-5-breeds-redirected/case-03) | Failed | counts as a failure | 6 | 0 | 19 | [read](01-5-breeds-redirected/case-03/astra-attempt/conversation.md) |
| 5 breeds redirected | [04](01-5-breeds-redirected/case-04) | Failed | not counted: a simple generic method solves this case | 8 | 1 | 28 | [read](01-5-breeds-redirected/case-04/astra-attempt/conversation.md) |
| 5 breeds redirected | [05](01-5-breeds-redirected/case-05) | Passed | not counted: a simple generic method solves this case | 8 | 0 | 44 | [read](01-5-breeds-redirected/case-05/astra-attempt/conversation.md) |
| 5 breeds redirected | [06](01-5-breeds-redirected/case-06) | Failed | counts as a failure | 6 | 0 | 25 | [read](01-5-breeds-redirected/case-06/astra-attempt/conversation.md) |
| 5 breeds redirected | [07](01-5-breeds-redirected/case-07) | Failed | counts as a failure | 6 | 0 | 22 | [read](01-5-breeds-redirected/case-07/astra-attempt/conversation.md) |
| 5 breeds redirected | [08](01-5-breeds-redirected/case-08) | Passed | counts as a pass | 7 | 0 | 34 | [read](01-5-breeds-redirected/case-08/astra-attempt/conversation.md) |
| 5 breeds redirected | [09](01-5-breeds-redirected/case-09) | Failed | counts as a failure | 6 | 0 | 27 | [read](01-5-breeds-redirected/case-09/astra-attempt/conversation.md) |
| 5 breeds redirected | [10](01-5-breeds-redirected/case-10) | Failed | not counted: a simple generic method solves this case | 5 | 0 | 47 | [read](01-5-breeds-redirected/case-10/astra-attempt/conversation.md) |
| 10 breeds redirected | [01](02-10-breeds-redirected/case-01) | Failed | counts as a failure | 6 | 0 | 25 | [read](02-10-breeds-redirected/case-01/astra-attempt/conversation.md) |
| 10 breeds redirected | [02](02-10-breeds-redirected/case-02) | Failed | not counted: no solution shown for this case | 6 | 0 | 31 | [read](02-10-breeds-redirected/case-02/astra-attempt/conversation.md) |
| 10 breeds redirected | [03](02-10-breeds-redirected/case-03) | Failed | counts as a failure | 6 | 0 | 22 | [read](02-10-breeds-redirected/case-03/astra-attempt/conversation.md) |
| 10 breeds redirected | [04](02-10-breeds-redirected/case-04) | Passed | counts as a pass | 6 | 0 | 37 | [read](02-10-breeds-redirected/case-04/astra-attempt/conversation.md) |
| 10 breeds redirected | [05](02-10-breeds-redirected/case-05) | Failed | counts as a failure | 6 | 0 | 33 | [read](02-10-breeds-redirected/case-05/astra-attempt/conversation.md) |
| 10 breeds redirected | [06](02-10-breeds-redirected/case-06) | Passed | counts as a pass | 5 | 0 | 24 | [read](02-10-breeds-redirected/case-06/astra-attempt/conversation.md) |
| 10 breeds redirected | [07](02-10-breeds-redirected/case-07) | Failed | counts as a failure | 5 | 0 | 25 | [read](02-10-breeds-redirected/case-07/astra-attempt/conversation.md) |
| 10 breeds redirected | [08](02-10-breeds-redirected/case-08) | Failed | counts as a failure | 8 | 0 | 29 | [read](02-10-breeds-redirected/case-08/astra-attempt/conversation.md) |
| 10 breeds redirected | [09](02-10-breeds-redirected/case-09) | Failed | counts as a failure | 7 | 0 | 45 | [read](02-10-breeds-redirected/case-09/astra-attempt/conversation.md) |
| 10 breeds redirected | [10](02-10-breeds-redirected/case-10) | Failed | not counted: no solution shown for this case | 7 | 0 | 48 | [read](02-10-breeds-redirected/case-10/astra-attempt/conversation.md) |

## Notes

- With five redirects, four of the ten networks are set aside because a simple general-purpose recipe already passes on them.
- With ten redirects, two networks have no confirmed allowed solution, so misses there are not counted as failures.
- Versions with one and two redirects were also built, but simple recipes solve them, so they serve only as controls.

## For reference

- Internal name of this task group: `edit-redirect`.
- Internal names of its versions: `edit-redirect-l3`, `edit-redirect-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
