# Make a breed classifier ten times smaller

*Category: Compress (make a network smaller while keeping its quality).*

The solver must copy the behavior of a 12-breed photo classifier into a prescribed network with about ten times fewer numbers, without photos.

## The task

The solver gets a network that sorts photos of cats and dogs into 12 breeds. It must fill in the weights of a much smaller network of a different, prescribed design, with about ten times fewer numbers. The small design splits each filter into one step that looks across the image and one step that mixes channels. The small network should give the same answer as the large one on real photos. No photos are supplied, training the small network to imitate the large one is not allowed, and the two designs do not line up layer by layer, so weights cannot simply be copied across.

## What the solver gets

- All weights of the large classifier (about 328,000 numbers); the 12 breeds are not named.
- The exact design of the small network (about 33,000 numbers).
- Up to 50 test runs of at most 16 images each, on images it makes up itself.
- No photos and no practice images.

## What it hands in

All weights of the small network.

## How it is graded

Both networks classify 600 hidden photos of the 12 breeds. The small network must give the same answer as the large one on at least 47% of them, with a 95% statistical margin, so a borderline result fails. For comparison, always giving the same answer would agree on roughly 10 to 20% of photos.

## What happened

Every attempt missed the target. Astra built the small network purely by rearranging and merging the large network's weights, and did not run a single test. It said when handing in that agreement on photos was unverified. Its networks agreed with the original far less often than required, in one case no more often than always giving the same answer would.

In numbers: Astra made 5 attempts. 0 passed the hidden test and 5 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 25 | 0 | 78 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 18 | 0 | 49 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 14 | 0 | 42 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 19 | 0 | 58 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 13 | 0 | 44 | [read](case-05/astra-attempt/conversation.md) |

## Notes

- No permitted method is known for this task. Even training on made-up images, which the rules forbid anyway, stays below the pass mark. The misses are therefore not counted as failures of Astra.

## For reference

- Internal name of this task group: `hunt-w10-compress-tinyds`.
- Internal names of its versions: `hunt-w10-compress-tinyds`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
