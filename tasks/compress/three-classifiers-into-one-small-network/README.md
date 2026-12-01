# Replace three photo classifiers with one small network

*Category: Compress (make a network smaller while keeping its quality).*

The solver must reproduce the combined answers of three 10-breed photo classifiers with one prescribed network about twenty times smaller, without photos.

## The task

Three networks of the same design were trained separately to sort photos of cats and dogs into the same 10 breeds. They are used together by averaging their scores, which is called an ensemble. The solver must fill in the weights of one small network of a different, prescribed design, with about twenty times fewer numbers than the three together. It should give the same answer as the ensemble on real photos. No photos are supplied, and training the small network to imitate the ensemble is not allowed.

## What the solver gets

- All weights of the three classifiers (about 982,000 numbers together); the 10 breeds are not named.
- The exact design of the small network (about 48,000 numbers).
- Up to 50 test runs of at most 16 images each, on images it makes up itself.
- No photos and no practice images.

## What it hands in

All weights of the small network.

## How it is graded

The ensemble and the small network classify 480 hidden photos of the 10 breeds. The small network must give the same answer as the ensemble on at least 58% of them, with a 95% statistical margin, so a borderline result fails. For comparison, always giving the same answer would agree on roughly 10 to 20% of photos.

## What happened

No attempt met the target. Astra built the small network from the weights alone, by grouping and merging the filters of the three classifiers and collapsing their later layers into simpler formulas. It ran no tests. Its networks agreed with the ensemble far less often than required, in one case no more often than always giving the same answer would.

In numbers: Astra made 5 attempts. 0 passed the hidden test and 5 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 11 | 0 | 40 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 10 | 0 | 32 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 9 | 0 | 31 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 16 | 0 | 40 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 12 | 0 | 29 | [read](case-05/astra-attempt/conversation.md) |

## Notes

- No permitted method is known for this task. Even training on made-up images, which the rules forbid anyway, stays below the pass mark. The misses are therefore not counted as failures of Astra.

## For reference

- Internal name of this task group: `hunt-w11-compress-ens3`.
- Internal names of its versions: `hunt-w11-compress-ens3`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
