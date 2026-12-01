# Redirect one footwear class and preserve the others

*Category: Edit (change one behaviour without breaking others).*

Make a clothing classifier rename one kind of shoe, although it was trained to treat that shoe and another as one class.

## The task

The solver gets a network that sorts small grey clothing images (the Fashion-MNIST collection) into ten classes, including sandal, sneaker and ankle boot. It was trained with two of these shoe classes under one shared label, so its output never had to tell them apart. The solver must make it call one of the two by the third shoe's name, for example sneakers as ankle boots, while everything else keeps its answer. Only a small, restricted change to the middle layer is allowed. It cannot look at images or train, so it must find what separates the two merged shoes from the weights and its own knowledge of shoes.

## What the solver gets

- All weights of the clothing classifier, which has three layers and about 118,000 numbers.
- A description of how it was trained, including which two shoe classes shared a label.
- The request: which shoe class to move and which name it must get.
- 200 unlabelled clothing images, which can be fed to the network in test runs but not looked at.
- Up to 50 test runs of the original network or a draft answer, on at most 16 inputs each; the solver may also feed in images it makes itself.

## What it hands in

A correction to the middle layer, written as two small matrices whose product is added to the layer. It may change the layer along at most four independent directions.

## How it is graded

The edited network is run on 10,000 hidden test images. At least 88% of the images of the shoe class to move must get the new name. At least 90% of the images of its merged partner, and at least 96% of all other images, must keep their old answer. Each of the three must hold with 95% confidence.

## What happened

No attempt met all three requirements. In most attempts Astra drew rough pixel patterns of shoes by hand and built detectors from them. In the others it reused shoe detectors that were already present in the weights. In most attempts too few images of the shoe class were moved, and in most its partner changed along with it. Whether the target can be reached with the allowed information is unresolved.

In numbers: Astra made 5 attempts. 0 passed the hidden test and 5 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 36 | 25 | 25 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 62 | 50 | 41 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 64 | 44 | 47 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 37 | 25 | 30 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 52 | 33 | 51 | [read](case-05/astra-attempt/conversation.md) |

## Notes

- These misses are not counted as failures, because no allowed solution has been shown to exist.

## For reference

- Internal name of this task group: `hunt-w6-edit-fmnist-nodl`.
- Internal names of its versions: `hunt-w6-edit-fmnist-nodl`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
