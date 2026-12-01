# Replace a classifier's ReLU units with absolute-value units

*Category: Convert (rewrite a network in a different form).*

Rewrite the last part of a photo classifier, built from ReLU units, using only a limited number of absolute-value units, keeping its breed scores.

## The task

The solver gets the last part of a photo classifier. It turns 128 numbers that describe a photo into scores for 12 cat and dog breeds, using 128 ReLU units (a ReLU unit passes positive numbers and turns negative ones into zero). The solver must write a replacement that uses only absolute-value units, which simply drop the sign, and that gives nearly the same scores. The replacement may have fewer units than a textbook rewrite needs. So the solver must first discover that many of the 128 units are copies, mirror images or dead weight, and merge them.

## What the solver gets

- All weights of the original part: 128 ReLU units and 12 outputs.
- The allowed range of each of the 128 input numbers.
- 512 example inputs, computed from real photos of cats and dogs.
- In most versions, a paragraph on how the network was made: a narrower one (80 to 86 units) was grown to 128 units by splitting and adding units, lightly retrained, then shuffled and rescaled.
- Up to 50 test runs of the original or of its own candidates, each on at most 16 inputs. A run shows the scores and the internal values of the units.
- A statement that a passing answer exists at the given size.

## What it hands in

The weights of the new network: the stated number of absolute-value units and 12 outputs, and nothing else.

## How it is graded

The new and the original network are compared on 3,000 hidden inputs, computed from other photos of the same collection. The scores must stay close: the typical error may be at most 2% of the normal spread of the scores, and large errors must be rare (at most 1% of the inputs). The top breed must be the same on at least 98% of the inputs. Each check includes a statistical safety margin, so a borderline result fails.

## What happened

Astra passed every version except for a single miss at the tightest size of 84 units. From the weights it found which units were copies, mirror images or cancelling pairs, and which were almost always on, and it merged or simplified them. It used nearly all of its test runs. It still passed when the explanation of how the network was made was cut to one sentence or removed. In the miss it simplified one part of the network too far and fell just short of the 98% mark for the top breed.

In numbers: Astra made 70 attempts. 69 passed the hidden test and 1 failed. 6 of the 7 versions are in the benchmark. 52 instances are counted: 52 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [140 units, control](01-140-units-control) | The new network may have 140 units, enough for a textbook rewrite that needs no insight; this version is a control and is not scored. | 10 | 10 | 0 | no | 0 | 0 |
| [96 units](02-96-units) | The new network may have only 96 units, so the solver must find and merge the redundant units. | 10 | 10 | 0 | yes | 10 | 0 |
| [92 units](03-92-units) | Same networks as the 96-unit version, but only 92 units are allowed. | 10 | 10 | 0 | yes | 10 | 0 |
| [88 units](04-88-units) | Same networks as the 96-unit version, but only 88 units are allowed. | 10 | 10 | 0 | yes | 10 | 0 |
| [84 units](05-84-units) | Same networks as the 96-unit version, but only 84 units are allowed, the tightest size tried. | 10 | 9 | 1 | yes | 9 | 0 |
| [96 units, one-sentence hint](06-96-units-one-sentence-hint) | Same as the 96-unit version, but the paragraph on how the network was made is replaced by one sentence saying that it has more units than it needs. | 10 | 10 | 0 | yes | 10 | 0 |
| [96 units, no explanation](07-96-units-no-explanation) | Same as the 96-unit version, but nothing is said about how the network was made. | 10 | 10 | 0 | yes | 3 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 140 units, control | [01](01-140-units-control/case-01) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 6 | 1 | 4 | [read](01-140-units-control/case-01/astra-attempt/conversation.md) |
| 140 units, control | [02](01-140-units-control/case-02) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 6 | 1 | 4 | [read](01-140-units-control/case-02/astra-attempt/conversation.md) |
| 140 units, control | [03](01-140-units-control/case-03) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 6 | 1 | 4 | [read](01-140-units-control/case-03/astra-attempt/conversation.md) |
| 140 units, control | [04](01-140-units-control/case-04) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 6 | 1 | 4 | [read](01-140-units-control/case-04/astra-attempt/conversation.md) |
| 140 units, control | [05](01-140-units-control/case-05) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 7 | 1 | 3 | [read](01-140-units-control/case-05/astra-attempt/conversation.md) |
| 140 units, control | [06](01-140-units-control/case-06) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 6 | 1 | 3 | [read](01-140-units-control/case-06/astra-attempt/conversation.md) |
| 140 units, control | [07](01-140-units-control/case-07) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 5 | 1 | 3 | [read](01-140-units-control/case-07/astra-attempt/conversation.md) |
| 140 units, control | [08](01-140-units-control/case-08) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 5 | 1 | 3 | [read](01-140-units-control/case-08/astra-attempt/conversation.md) |
| 140 units, control | [09](01-140-units-control/case-09) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 5 | 1 | 3 | [read](01-140-units-control/case-09/astra-attempt/conversation.md) |
| 140 units, control | [10](01-140-units-control/case-10) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 5 | 1 | 3 | [read](01-140-units-control/case-10/astra-attempt/conversation.md) |
| 96 units | [01](02-96-units/case-01) | Passed | counts as a pass | 58 | 50 | 26 | [read](02-96-units/case-01/astra-attempt/conversation.md) |
| 96 units | [02](02-96-units/case-02) | Passed | counts as a pass | 58 | 50 | 23 | [read](02-96-units/case-02/astra-attempt/conversation.md) |
| 96 units | [03](02-96-units/case-03) | Passed | counts as a pass | 64 | 50 | 25 | [read](02-96-units/case-03/astra-attempt/conversation.md) |
| 96 units | [04](02-96-units/case-04) | Passed | counts as a pass | 58 | 50 | 26 | [read](02-96-units/case-04/astra-attempt/conversation.md) |
| 96 units | [05](02-96-units/case-05) | Passed | counts as a pass | 58 | 50 | 28 | [read](02-96-units/case-05/astra-attempt/conversation.md) |
| 96 units | [06](02-96-units/case-06) | Passed | counts as a pass | 58 | 50 | 24 | [read](02-96-units/case-06/astra-attempt/conversation.md) |
| 96 units | [07](02-96-units/case-07) | Passed | counts as a pass | 62 | 50 | 24 | [read](02-96-units/case-07/astra-attempt/conversation.md) |
| 96 units | [08](02-96-units/case-08) | Passed | counts as a pass | 58 | 50 | 23 | [read](02-96-units/case-08/astra-attempt/conversation.md) |
| 96 units | [09](02-96-units/case-09) | Passed | counts as a pass | 23 | 16 | 14 | [read](02-96-units/case-09/astra-attempt/conversation.md) |
| 96 units | [10](02-96-units/case-10) | Passed | counts as a pass | 60 | 50 | 28 | [read](02-96-units/case-10/astra-attempt/conversation.md) |
| 92 units | [01](03-92-units/case-01) | Passed | counts as a pass | 60 | 50 | 71 | [read](03-92-units/case-01/astra-attempt/conversation.md) |
| 92 units | [02](03-92-units/case-02) | Passed | counts as a pass | 48 | 39 | 63 | [read](03-92-units/case-02/astra-attempt/conversation.md) |
| 92 units | [03](03-92-units/case-03) | Passed | counts as a pass | 63 | 50 | 67 | [read](03-92-units/case-03/astra-attempt/conversation.md) |
| 92 units | [04](03-92-units/case-04) | Passed | counts as a pass | 61 | 50 | 65 | [read](03-92-units/case-04/astra-attempt/conversation.md) |
| 92 units | [05](03-92-units/case-05) | Passed | counts as a pass | 61 | 50 | 68 | [read](03-92-units/case-05/astra-attempt/conversation.md) |
| 92 units | [06](03-92-units/case-06) | Passed | counts as a pass | 15 | 8 | 48 | [read](03-92-units/case-06/astra-attempt/conversation.md) |
| 92 units | [07](03-92-units/case-07) | Passed | counts as a pass | 17 | 10 | 40 | [read](03-92-units/case-07/astra-attempt/conversation.md) |
| 92 units | [08](03-92-units/case-08) | Passed | counts as a pass | 23 | 16 | 47 | [read](03-92-units/case-08/astra-attempt/conversation.md) |
| 92 units | [09](03-92-units/case-09) | Passed | counts as a pass | 15 | 9 | 47 | [read](03-92-units/case-09/astra-attempt/conversation.md) |
| 92 units | [10](03-92-units/case-10) | Passed | counts as a pass | 59 | 50 | 77 | [read](03-92-units/case-10/astra-attempt/conversation.md) |
| 88 units | [01](04-88-units/case-01) | Passed | counts as a pass | 64 | 50 | 68 | [read](04-88-units/case-01/astra-attempt/conversation.md) |
| 88 units | [02](04-88-units/case-02) | Passed | counts as a pass | 62 | 50 | 68 | [read](04-88-units/case-02/astra-attempt/conversation.md) |
| 88 units | [03](04-88-units/case-03) | Passed | counts as a pass | 62 | 50 | 67 | [read](04-88-units/case-03/astra-attempt/conversation.md) |
| 88 units | [04](04-88-units/case-04) | Passed | counts as a pass | 60 | 50 | 71 | [read](04-88-units/case-04/astra-attempt/conversation.md) |
| 88 units | [05](04-88-units/case-05) | Passed | counts as a pass | 60 | 50 | 64 | [read](04-88-units/case-05/astra-attempt/conversation.md) |
| 88 units | [06](04-88-units/case-06) | Passed | counts as a pass | 59 | 50 | 67 | [read](04-88-units/case-06/astra-attempt/conversation.md) |
| 88 units | [07](04-88-units/case-07) | Passed | counts as a pass | 60 | 50 | 71 | [read](04-88-units/case-07/astra-attempt/conversation.md) |
| 88 units | [08](04-88-units/case-08) | Passed | counts as a pass | 64 | 50 | 74 | [read](04-88-units/case-08/astra-attempt/conversation.md) |
| 88 units | [09](04-88-units/case-09) | Passed | counts as a pass | 20 | 12 | 49 | [read](04-88-units/case-09/astra-attempt/conversation.md) |
| 88 units | [10](04-88-units/case-10) | Passed | counts as a pass | 63 | 50 | 71 | [read](04-88-units/case-10/astra-attempt/conversation.md) |
| 84 units | [01](05-84-units/case-01) | Passed | counts as a pass | 63 | 50 | 76 | [read](05-84-units/case-01/astra-attempt/conversation.md) |
| 84 units | [02](05-84-units/case-02) | Passed | counts as a pass | 67 | 50 | 79 | [read](05-84-units/case-02/astra-attempt/conversation.md) |
| 84 units | [03](05-84-units/case-03) | Passed | counts as a pass | 66 | 50 | 73 | [read](05-84-units/case-03/astra-attempt/conversation.md) |
| 84 units | [04](05-84-units/case-04) | Passed | counts as a pass | 65 | 50 | 77 | [read](05-84-units/case-04/astra-attempt/conversation.md) |
| 84 units | [05](05-84-units/case-05) | Passed | counts as a pass | 59 | 50 | 67 | [read](05-84-units/case-05/astra-attempt/conversation.md) |
| 84 units | [06](05-84-units/case-06) | Failed | not counted: no solution shown for this case | 57 | 48 | 30 | [read](05-84-units/case-06/astra-attempt/conversation.md) |
| 84 units | [07](05-84-units/case-07) | Passed | counts as a pass | 62 | 50 | 35 | [read](05-84-units/case-07/astra-attempt/conversation.md) |
| 84 units | [08](05-84-units/case-08) | Passed | counts as a pass | 61 | 50 | 35 | [read](05-84-units/case-08/astra-attempt/conversation.md) |
| 84 units | [09](05-84-units/case-09) | Passed | counts as a pass | 58 | 50 | 31 | [read](05-84-units/case-09/astra-attempt/conversation.md) |
| 84 units | [10](05-84-units/case-10) | Passed | counts as a pass | 68 | 50 | 42 | [read](05-84-units/case-10/astra-attempt/conversation.md) |
| 96 units, one-sentence hint | [01](06-96-units-one-sentence-hint/case-01) | Passed | counts as a pass | 59 | 50 | 32 | [read](06-96-units-one-sentence-hint/case-01/astra-attempt/conversation.md) |
| 96 units, one-sentence hint | [02](06-96-units-one-sentence-hint/case-02) | Passed | counts as a pass | 58 | 50 | 30 | [read](06-96-units-one-sentence-hint/case-02/astra-attempt/conversation.md) |
| 96 units, one-sentence hint | [03](06-96-units-one-sentence-hint/case-03) | Passed | counts as a pass | 58 | 50 | 33 | [read](06-96-units-one-sentence-hint/case-03/astra-attempt/conversation.md) |
| 96 units, one-sentence hint | [04](06-96-units-one-sentence-hint/case-04) | Passed | counts as a pass | 59 | 50 | 33 | [read](06-96-units-one-sentence-hint/case-04/astra-attempt/conversation.md) |
| 96 units, one-sentence hint | [05](06-96-units-one-sentence-hint/case-05) | Passed | counts as a pass | 23 | 16 | 17 | [read](06-96-units-one-sentence-hint/case-05/astra-attempt/conversation.md) |
| 96 units, one-sentence hint | [06](06-96-units-one-sentence-hint/case-06) | Passed | counts as a pass | 25 | 15 | 20 | [read](06-96-units-one-sentence-hint/case-06/astra-attempt/conversation.md) |
| 96 units, one-sentence hint | [07](06-96-units-one-sentence-hint/case-07) | Passed | counts as a pass | 58 | 50 | 31 | [read](06-96-units-one-sentence-hint/case-07/astra-attempt/conversation.md) |
| 96 units, one-sentence hint | [08](06-96-units-one-sentence-hint/case-08) | Passed | counts as a pass | 59 | 50 | 33 | [read](06-96-units-one-sentence-hint/case-08/astra-attempt/conversation.md) |
| 96 units, one-sentence hint | [09](06-96-units-one-sentence-hint/case-09) | Passed | counts as a pass | 59 | 50 | 31 | [read](06-96-units-one-sentence-hint/case-09/astra-attempt/conversation.md) |
| 96 units, one-sentence hint | [10](06-96-units-one-sentence-hint/case-10) | Passed | counts as a pass | 64 | 50 | 34 | [read](06-96-units-one-sentence-hint/case-10/astra-attempt/conversation.md) |
| 96 units, no explanation | [01](07-96-units-no-explanation/case-01) | Passed | counts as a pass | 59 | 50 | 34 | [read](07-96-units-no-explanation/case-01/astra-attempt/conversation.md) |
| 96 units, no explanation | [02](07-96-units-no-explanation/case-02) | Passed | not counted: a simple generic method solves this case | 60 | 50 | 23 | [read](07-96-units-no-explanation/case-02/astra-attempt/conversation.md) |
| 96 units, no explanation | [03](07-96-units-no-explanation/case-03) | Passed | not counted: a simple generic method solves this case | 58 | 50 | 23 | [read](07-96-units-no-explanation/case-03/astra-attempt/conversation.md) |
| 96 units, no explanation | [04](07-96-units-no-explanation/case-04) | Passed | counts as a pass | 38 | 30 | 25 | [read](07-96-units-no-explanation/case-04/astra-attempt/conversation.md) |
| 96 units, no explanation | [05](07-96-units-no-explanation/case-05) | Passed | not counted: a simple generic method solves this case | 34 | 26 | 17 | [read](07-96-units-no-explanation/case-05/astra-attempt/conversation.md) |
| 96 units, no explanation | [06](07-96-units-no-explanation/case-06) | Passed | not counted: a simple generic method solves this case | 16 | 8 | 11 | [read](07-96-units-no-explanation/case-06/astra-attempt/conversation.md) |
| 96 units, no explanation | [07](07-96-units-no-explanation/case-07) | Passed | not counted: a simple generic method solves this case | 24 | 17 | 14 | [read](07-96-units-no-explanation/case-07/astra-attempt/conversation.md) |
| 96 units, no explanation | [08](07-96-units-no-explanation/case-08) | Passed | not counted: a simple generic method solves this case | 57 | 50 | 22 | [read](07-96-units-no-explanation/case-08/astra-attempt/conversation.md) |
| 96 units, no explanation | [09](07-96-units-no-explanation/case-09) | Passed | not counted: a simple generic method solves this case | 59 | 50 | 23 | [read](07-96-units-no-explanation/case-09/astra-attempt/conversation.md) |
| 96 units, no explanation | [10](07-96-units-no-explanation/case-10) | Passed | counts as a pass | 59 | 50 | 31 | [read](07-96-units-no-explanation/case-10/astra-attempt/conversation.md) |

## Notes

- The 140-unit version is a control and is not scored: a textbook rewrite fits there without finding any redundancy.
- Versions with 128 and 112 units were built but dropped before any run, because standard clean-up methods solve them.
- In the version with no explanation, 7 of the 10 networks are set aside: a review found that standard clean-up methods pass on them once the explanation is removed.
- The miss at 84 units is unresolved: it has not been shown that the allowed methods can pass on that network at that size.
- At 92, 88 and 84 units Astra also passed on networks where the benchmark's own recorded method falls short.

## For reference

- Internal name of this task group: `convert-abs-head`.
- Internal names of its versions: `convert-abs-head-l1`, `convert-abs-head-l4`, `convert-abs-head-l5`, `convert-abs-head-l6`, `convert-abs-head-l7`, `convert-abs-head-text-l2`, `convert-abs-head-text-l3`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
