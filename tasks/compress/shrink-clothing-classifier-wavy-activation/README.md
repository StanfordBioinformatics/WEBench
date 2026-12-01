# Shrink a clothing classifier with a wavy activation

*Category: Compress (make a network smaller while keeping its quality).*

The solver must replace the middle layer of an unusual clothing-image classifier by a much narrower one, keeping its answers and its confidence.

## The task

The solver gets a three-layer network that sorts small grayscale pictures into ten kinds of clothing. Its units do not use the common ReLU rule but a wavy one: a straight line with ripples added. The solver must replace the 128-by-128 middle layer by one that passes everything through a bottleneck of eight numbers, plus a new offset. The network must keep not only its answers but also how confident it is in each class. Training the new layer to imitate the old one is not allowed.

## What the solver gets

- All weights of the classifier.
- 200 unlabeled practice images that it can run the network on by number; the pixels are never shown.
- Up to 50 test runs of at most 16 inputs each.

## What it hands in

Two matrices whose product replaces the middle layer through a bottleneck of eight numbers, plus a new offset vector.

## How it is graded

The original and the changed network classify 10,000 hidden clothing images. They must give the same answer on at least 93.5% of them, and accuracy may drop by at most 2 points. In addition, the changed network's class probabilities must stay close to the original's: the average gap may be at most 1.4 times the gap of a reference answer that was made by training. All three checks must hold with a 95% statistical margin.

## What happened

Every attempt missed the target. Astra built candidate layers by formulas from the weights and compared them on the practice images. Its best answers agreed with the original on about 88 to 91% of the hidden images, short of the 93.5% needed, and it stated its shortfall when handing in. No permitted method is known to reach the required closeness; only training does.

In numbers: Astra made 5 attempts. 0 passed the hidden test and 5 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 65 | 50 | 39 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 61 | 50 | 28 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 59 | 50 | 30 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 60 | 50 | 29 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 60 | 50 | 28 | [read](case-05/astra-attempt/conversation.md) |

## Notes

- It has not been shown that any permitted method can reach the pass mark, so these misses are not counted as failures of Astra.

## For reference

- Internal name of this task group: `hunt-lowrank-fmnist-snake`.
- Internal names of its versions: `hunt-lowrank-fmnist-snake`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
