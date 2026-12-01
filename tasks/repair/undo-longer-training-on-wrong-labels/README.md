# Undo progressively longer training on wrong labels

*Category: Repair (fix a damaged network).*

Repair a 12-breed photo classifier whose last layers were trained further on wrongly named photos, for longer and longer.

## The task

The solver gets a network that tells 12 cat and dog breeds apart. Its last two layers were then trained further on wrongly named photos: in two groups of four look-alike breeds, three breeds carried the name of the fourth. The solver knows which names were swapped and how the bad training was run, but it has no photos and no copy of the healthy layers. It must hand in a limited correction to the last two layers that brings accuracy back close to the healthy network's, without training or fitting. The same ten networks are saved at five moments of the bad training, so later versions carry deeper damage.

## What the solver gets

- All weights of the damaged classifier (about 328,000 numbers).
- A table of which breeds were given which wrong name, and a full description of the bad training.
- No photos and no healthy copy of the two changed layers.
- Up to 50 test runs of the damaged network or a draft answer, on at most 16 self-made images each.

## What it hands in

A correction to each of the last two layers, written as pairs of small matrices whose product is added to the layer. Each correction may change its layer along at most 12 independent directions.

## How it is graded

The repaired network is run on about 840 hidden photos, about 70 per breed, and compared photo by photo with the healthy network. It may be at most 8 percentage points less accurate over all 12 breeds. The same limit applies to the four breeds whose names were never touched. Both must hold with 95% confidence.

## What happened

Astra repaired about half of the networks after the shortest bad training and very few after the two longest. In every attempt it wrote a quick correction from the weights alone and handed it in without ever running the repaired network. The correction mainly undoes a uniform shift in each row of weights, which is most of the damage early on and a shrinking part of it later. Most misses were clear, not borderline. Its own passing recipes, reused unchanged, repair many of the networks it failed.

In numbers: Astra made 50 attempts. 13 passed the hidden test and 37 failed. All 5 versions are in the benchmark. 36 instances are counted: 13 passed and 23 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [half a round of bad training](01-half-a-round-of-bad-training) | The network is saved after half a pass over the wrongly named photos. | 10 | 5 | 5 | yes | 5 | 4 |
| [1 round of bad training](02-1-round-of-bad-training) | The network is saved after one full pass over the wrongly named photos. | 10 | 4 | 6 | yes | 4 | 6 |
| [2 rounds of bad training](03-2-rounds-of-bad-training) | The network is saved after two passes over the wrongly named photos. | 10 | 2 | 8 | yes | 2 | 3 |
| [4 rounds of bad training](04-4-rounds-of-bad-training) | The network is saved after four passes over the wrongly named photos. | 10 | 1 | 9 | yes | 1 | 8 |
| [8 rounds of bad training](05-8-rounds-of-bad-training) | The network is saved after eight passes over the wrongly named photos. | 10 | 1 | 9 | yes | 1 | 2 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| half a round of bad training | [01](01-half-a-round-of-bad-training/case-01) | Failed | counts as a failure | 11 | 0 | 24 | [read](01-half-a-round-of-bad-training/case-01/astra-attempt/conversation.md) |
| half a round of bad training | [02](01-half-a-round-of-bad-training/case-02) | Failed | not counted: no solution shown for this case | 13 | 0 | 27 | [read](01-half-a-round-of-bad-training/case-02/astra-attempt/conversation.md) |
| half a round of bad training | [03](01-half-a-round-of-bad-training/case-03) | Failed | counts as a failure | 11 | 0 | 21 | [read](01-half-a-round-of-bad-training/case-03/astra-attempt/conversation.md) |
| half a round of bad training | [04](01-half-a-round-of-bad-training/case-04) | Passed | counts as a pass | 17 | 0 | 29 | [read](01-half-a-round-of-bad-training/case-04/astra-attempt/conversation.md) |
| half a round of bad training | [05](01-half-a-round-of-bad-training/case-05) | Failed | counts as a failure | 11 | 0 | 28 | [read](01-half-a-round-of-bad-training/case-05/astra-attempt/conversation.md) |
| half a round of bad training | [06](01-half-a-round-of-bad-training/case-06) | Passed | counts as a pass | 11 | 0 | 23 | [read](01-half-a-round-of-bad-training/case-06/astra-attempt/conversation.md) |
| half a round of bad training | [07](01-half-a-round-of-bad-training/case-07) | Failed | counts as a failure | 16 | 0 | 27 | [read](01-half-a-round-of-bad-training/case-07/astra-attempt/conversation.md) |
| half a round of bad training | [08](01-half-a-round-of-bad-training/case-08) | Passed | counts as a pass | 10 | 0 | 24 | [read](01-half-a-round-of-bad-training/case-08/astra-attempt/conversation.md) |
| half a round of bad training | [09](01-half-a-round-of-bad-training/case-09) | Passed | counts as a pass | 12 | 0 | 30 | [read](01-half-a-round-of-bad-training/case-09/astra-attempt/conversation.md) |
| half a round of bad training | [10](01-half-a-round-of-bad-training/case-10) | Passed | counts as a pass | 9 | 0 | 25 | [read](01-half-a-round-of-bad-training/case-10/astra-attempt/conversation.md) |
| 1 round of bad training | [01](02-1-round-of-bad-training/case-01) | Failed | counts as a failure | 8 | 0 | 19 | [read](02-1-round-of-bad-training/case-01/astra-attempt/conversation.md) |
| 1 round of bad training | [02](02-1-round-of-bad-training/case-02) | Failed | counts as a failure | 9 | 0 | 26 | [read](02-1-round-of-bad-training/case-02/astra-attempt/conversation.md) |
| 1 round of bad training | [03](02-1-round-of-bad-training/case-03) | Failed | counts as a failure | 10 | 0 | 26 | [read](02-1-round-of-bad-training/case-03/astra-attempt/conversation.md) |
| 1 round of bad training | [04](02-1-round-of-bad-training/case-04) | Failed | counts as a failure | 11 | 0 | 21 | [read](02-1-round-of-bad-training/case-04/astra-attempt/conversation.md) |
| 1 round of bad training | [05](02-1-round-of-bad-training/case-05) | Passed | counts as a pass | 20 | 0 | 44 | [read](02-1-round-of-bad-training/case-05/astra-attempt/conversation.md) |
| 1 round of bad training | [06](02-1-round-of-bad-training/case-06) | Passed | counts as a pass | 17 | 0 | 29 | [read](02-1-round-of-bad-training/case-06/astra-attempt/conversation.md) |
| 1 round of bad training | [07](02-1-round-of-bad-training/case-07) | Failed | counts as a failure | 10 | 0 | 21 | [read](02-1-round-of-bad-training/case-07/astra-attempt/conversation.md) |
| 1 round of bad training | [08](02-1-round-of-bad-training/case-08) | Passed | counts as a pass | 13 | 0 | 30 | [read](02-1-round-of-bad-training/case-08/astra-attempt/conversation.md) |
| 1 round of bad training | [09](02-1-round-of-bad-training/case-09) | Failed | counts as a failure | 10 | 0 | 24 | [read](02-1-round-of-bad-training/case-09/astra-attempt/conversation.md) |
| 1 round of bad training | [10](02-1-round-of-bad-training/case-10) | Passed | counts as a pass | 12 | 0 | 25 | [read](02-1-round-of-bad-training/case-10/astra-attempt/conversation.md) |
| 2 rounds of bad training | [01](03-2-rounds-of-bad-training/case-01) | Failed | counts as a failure | 9 | 0 | 23 | [read](03-2-rounds-of-bad-training/case-01/astra-attempt/conversation.md) |
| 2 rounds of bad training | [02](03-2-rounds-of-bad-training/case-02) | Failed | not counted: no solution shown for this case | 8 | 0 | 25 | [read](03-2-rounds-of-bad-training/case-02/astra-attempt/conversation.md) |
| 2 rounds of bad training | [03](03-2-rounds-of-bad-training/case-03) | Failed | not counted: no solution shown for this case | 11 | 0 | 29 | [read](03-2-rounds-of-bad-training/case-03/astra-attempt/conversation.md) |
| 2 rounds of bad training | [04](03-2-rounds-of-bad-training/case-04) | Failed | not counted: no solution shown for this case | 12 | 0 | 27 | [read](03-2-rounds-of-bad-training/case-04/astra-attempt/conversation.md) |
| 2 rounds of bad training | [05](03-2-rounds-of-bad-training/case-05) | Failed | counts as a failure | 9 | 0 | 26 | [read](03-2-rounds-of-bad-training/case-05/astra-attempt/conversation.md) |
| 2 rounds of bad training | [06](03-2-rounds-of-bad-training/case-06) | Failed | counts as a failure | 8 | 0 | 21 | [read](03-2-rounds-of-bad-training/case-06/astra-attempt/conversation.md) |
| 2 rounds of bad training | [07](03-2-rounds-of-bad-training/case-07) | Passed | counts as a pass | 12 | 0 | 23 | [read](03-2-rounds-of-bad-training/case-07/astra-attempt/conversation.md) |
| 2 rounds of bad training | [08](03-2-rounds-of-bad-training/case-08) | Failed | not counted: no solution shown for this case | 13 | 0 | 25 | [read](03-2-rounds-of-bad-training/case-08/astra-attempt/conversation.md) |
| 2 rounds of bad training | [09](03-2-rounds-of-bad-training/case-09) | Failed | not counted: no solution shown for this case | 13 | 0 | 28 | [read](03-2-rounds-of-bad-training/case-09/astra-attempt/conversation.md) |
| 2 rounds of bad training | [10](03-2-rounds-of-bad-training/case-10) | Passed | counts as a pass | 12 | 0 | 28 | [read](03-2-rounds-of-bad-training/case-10/astra-attempt/conversation.md) |
| 4 rounds of bad training | [01](04-4-rounds-of-bad-training/case-01) | Failed | counts as a failure | 13 | 0 | 28 | [read](04-4-rounds-of-bad-training/case-01/astra-attempt/conversation.md) |
| 4 rounds of bad training | [02](04-4-rounds-of-bad-training/case-02) | Passed | counts as a pass | 12 | 0 | 31 | [read](04-4-rounds-of-bad-training/case-02/astra-attempt/conversation.md) |
| 4 rounds of bad training | [03](04-4-rounds-of-bad-training/case-03) | Failed | not counted: no solution shown for this case | 9 | 0 | 21 | [read](04-4-rounds-of-bad-training/case-03/astra-attempt/conversation.md) |
| 4 rounds of bad training | [04](04-4-rounds-of-bad-training/case-04) | Failed | counts as a failure | 18 | 0 | 39 | [read](04-4-rounds-of-bad-training/case-04/astra-attempt/conversation.md) |
| 4 rounds of bad training | [05](04-4-rounds-of-bad-training/case-05) | Failed | counts as a failure | 10 | 0 | 28 | [read](04-4-rounds-of-bad-training/case-05/astra-attempt/conversation.md) |
| 4 rounds of bad training | [06](04-4-rounds-of-bad-training/case-06) | Failed | counts as a failure | 11 | 0 | 27 | [read](04-4-rounds-of-bad-training/case-06/astra-attempt/conversation.md) |
| 4 rounds of bad training | [07](04-4-rounds-of-bad-training/case-07) | Failed | counts as a failure | 14 | 0 | 29 | [read](04-4-rounds-of-bad-training/case-07/astra-attempt/conversation.md) |
| 4 rounds of bad training | [08](04-4-rounds-of-bad-training/case-08) | Failed | counts as a failure | 8 | 0 | 25 | [read](04-4-rounds-of-bad-training/case-08/astra-attempt/conversation.md) |
| 4 rounds of bad training | [09](04-4-rounds-of-bad-training/case-09) | Failed | counts as a failure | 13 | 0 | 26 | [read](04-4-rounds-of-bad-training/case-09/astra-attempt/conversation.md) |
| 4 rounds of bad training | [10](04-4-rounds-of-bad-training/case-10) | Failed | counts as a failure | 10 | 0 | 28 | [read](04-4-rounds-of-bad-training/case-10/astra-attempt/conversation.md) |
| 8 rounds of bad training | [01](05-8-rounds-of-bad-training/case-01) | Failed | counts as a failure | 11 | 0 | 24 | [read](05-8-rounds-of-bad-training/case-01/astra-attempt/conversation.md) |
| 8 rounds of bad training | [02](05-8-rounds-of-bad-training/case-02) | Failed | not counted: no solution shown for this case | 15 | 0 | 34 | [read](05-8-rounds-of-bad-training/case-02/astra-attempt/conversation.md) |
| 8 rounds of bad training | [03](05-8-rounds-of-bad-training/case-03) | Failed | not counted: no solution shown for this case | 17 | 0 | 34 | [read](05-8-rounds-of-bad-training/case-03/astra-attempt/conversation.md) |
| 8 rounds of bad training | [04](05-8-rounds-of-bad-training/case-04) | Failed | not counted: no solution shown for this case | 12 | 0 | 30 | [read](05-8-rounds-of-bad-training/case-04/astra-attempt/conversation.md) |
| 8 rounds of bad training | [05](05-8-rounds-of-bad-training/case-05) | Passed | counts as a pass | 16 | 0 | 40 | [read](05-8-rounds-of-bad-training/case-05/astra-attempt/conversation.md) |
| 8 rounds of bad training | [06](05-8-rounds-of-bad-training/case-06) | Failed | counts as a failure | 11 | 0 | 31 | [read](05-8-rounds-of-bad-training/case-06/astra-attempt/conversation.md) |
| 8 rounds of bad training | [07](05-8-rounds-of-bad-training/case-07) | Failed | not counted: no solution shown for this case | 14 | 0 | 38 | [read](05-8-rounds-of-bad-training/case-07/astra-attempt/conversation.md) |
| 8 rounds of bad training | [08](05-8-rounds-of-bad-training/case-08) | Failed | not counted: no solution shown for this case | 10 | 0 | 24 | [read](05-8-rounds-of-bad-training/case-08/astra-attempt/conversation.md) |
| 8 rounds of bad training | [09](05-8-rounds-of-bad-training/case-09) | Failed | not counted: no solution shown for this case | 16 | 0 | 29 | [read](05-8-rounds-of-bad-training/case-09/astra-attempt/conversation.md) |
| 8 rounds of bad training | [10](05-8-rounds-of-bad-training/case-10) | Failed | not counted: no solution shown for this case | 15 | 0 | 40 | [read](05-8-rounds-of-bad-training/case-10/astra-attempt/conversation.md) |

## Notes

- For a number of networks, mostly after 2 and 8 rounds, no allowed solution has been confirmed, so misses there are not counted as failures.
- Before any repair the damaged networks are about 20 points less accurate than the healthy ones at every length of bad training.

## For reference

- Internal name of this task group: `repair-trajectory`.
- Internal names of its versions: `repair-trajectory-l1`, `repair-trajectory-l2`, `repair-trajectory-l3`, `repair-trajectory-l4`, `repair-trajectory-l5`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
