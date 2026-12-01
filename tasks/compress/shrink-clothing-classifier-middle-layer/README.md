# Shrink a clothing classifier's middle layer

*Category: Compress (make a network smaller while keeping its quality).*

The solver must replace the middle layer of a clothing-image classifier by one that passes through only six numbers, keeping its predictions.

## The task

The solver gets a three-layer network that sorts small grayscale pictures into ten kinds of clothing, such as trousers, coats and sandals. It is a ReLU network, the most common kind of neural network. Its middle layer connects 128 units to 128 units. The solver must replace that layer by one that passes everything through a bottleneck of six numbers, plus a new offset, and leave the other layers untouched. The network must still give nearly the same answers, and training the new layer to imitate the old one is not allowed.

## What the solver gets

- All weights of the classifier.
- 200 unlabeled practice images that it can run the network on by number; the pixels are never shown.
- Up to 50 test runs of at most 16 inputs each.

## What it hands in

Two matrices whose product replaces the middle layer through a bottleneck of six numbers, plus a new offset vector.

## How it is graded

The original and the changed network classify 10,000 hidden clothing images. They must give the same answer on at least 93.5% of them, and the changed network's accuracy may be at most 2 points lower. Both checks must hold with a 95% statistical margin, so a borderline result fails.

## What happened

Every attempt missed the target. Astra built several candidate layers by formulas from the weights and used nearly all its test runs to pick the best one on the practice images. Its answers agreed with the original on roughly 80 to 86% of the hidden images, short of the 93.5% needed, and it reported that it could not claim success. The designers' own formula-based attempts also fall short; only training, which the rules forbid, is known to pass.

In numbers: Astra made 5 attempts. 0 passed the hidden test and 5 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 59 | 50 | 31 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 59 | 50 | 33 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 22 | 11 | 25 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 58 | 50 | 27 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 60 | 50 | 34 | [read](case-05/astra-attempt/conversation.md) |

## Notes

- It has not been shown that any permitted method can reach the pass mark, so these misses are not counted as failures of Astra.

## For reference

- Internal name of this task group: `hunt-lowrank-fmnist-relu`.
- Internal names of its versions: `hunt-lowrank-fmnist-relu`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
