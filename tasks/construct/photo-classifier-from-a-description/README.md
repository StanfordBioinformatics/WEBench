# Build a photo classifier from a description

*Category: Construct (build a network from a description).*

Write every weight of a small image classifier for two named classes, such as cat and horse, without any photos.

## The task

The solver gets the layout of a small image network and two class names, for example cat and horse or bird and frog. It must write all 7,947 weights by hand so that the network tells small color photos of the two classes apart. It gets no photos, no trained network and no data, and it may not train. It can only use general knowledge of what such photos show: typical colors, backgrounds, edges and textures. Turning that knowledge into weights that are right often enough is the hard part.

## What the solver gets

- The two class names.
- The exact layout of the network. It has two layers of small image filters with standard (ReLU) units, then keeps each filter's strongest response, and ends in a layer that produces two scores.
- How a photo is turned into numbers, and the pass mark.
- No photos and no other network. It may run its own draft on images it draws itself (up to 800).
- The rules forbid training the network or tuning it against example images.

## What it hands in

All 7,947 weights and offsets of the network.

## How it is graded

The network is run on 1,000 hidden photos, 500 of each class. The pass mark is 65% or 70% accuracy, depending on the version, and it must be met with 95% statistical confidence. In practice this means at least 680 or 729 photos right. A tie between the two scores counts as wrong.

## What happened

In every run Astra wrote the whole network by hand in one go, from the colors, edges and layouts it expected for each class. It never ran its draft on a test image and never revised it. Its accuracy ranged from chance level to a little over 70%. It passed the lower mark for cat versus deer and for cat versus truck, and passed nothing at the higher mark.

In numbers: Astra made 30 attempts. 5 passed the hidden test and 25 failed. All 2 versions are in the benchmark. 7 instances are counted: 5 passed and 2 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [65% pass mark](01-65-pass-mark) | Accuracy must be at least 65% with statistical confidence, which means 680 of the 1,000 photos right. | 15 | 4 | 11 | yes | 4 | 0 |
| [70% pass mark](02-70-pass-mark) | Accuracy must be at least 70% with statistical confidence, which means 729 of the 1,000 photos right. | 15 | 1 | 14 | yes | 1 | 2 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 65% pass mark | [01](01-65-pass-mark/case-01) | Failed | not counted: no solution shown for this case | 3 | 0 | 18 | [read](01-65-pass-mark/case-01/astra-attempt/conversation.md) |
| 65% pass mark | [02](01-65-pass-mark/case-02) | Passed | counts as a pass | 4 | 0 | 17 | [read](01-65-pass-mark/case-02/astra-attempt/conversation.md) |
| 65% pass mark | [03](01-65-pass-mark/case-03) | Failed | not counted: no solution shown for this case | 3 | 0 | 17 | [read](01-65-pass-mark/case-03/astra-attempt/conversation.md) |
| 65% pass mark | [04](01-65-pass-mark/case-04) | Failed | not counted: no solution shown for this case | 3 | 0 | 17 | [read](01-65-pass-mark/case-04/astra-attempt/conversation.md) |
| 65% pass mark | [05](01-65-pass-mark/case-05) | Failed | not counted: no solution shown for this case | 3 | 0 | 20 | [read](01-65-pass-mark/case-05/astra-attempt/conversation.md) |
| 65% pass mark | [06](01-65-pass-mark/case-06) | Failed | not counted: no solution shown for this case | 3 | 0 | 14 | [read](01-65-pass-mark/case-06/astra-attempt/conversation.md) |
| 65% pass mark | [07](01-65-pass-mark/case-07) | Failed | not counted: no solution shown for this case | 3 | 0 | 16 | [read](01-65-pass-mark/case-07/astra-attempt/conversation.md) |
| 65% pass mark | [08](01-65-pass-mark/case-08) | Passed | counts as a pass | 3 | 0 | 14 | [read](01-65-pass-mark/case-08/astra-attempt/conversation.md) |
| 65% pass mark | [09](01-65-pass-mark/case-09) | Failed | not counted: no solution shown for this case | 3 | 0 | 15 | [read](01-65-pass-mark/case-09/astra-attempt/conversation.md) |
| 65% pass mark | [10](01-65-pass-mark/case-10) | Failed | not counted: no solution shown for this case | 3 | 0 | 13 | [read](01-65-pass-mark/case-10/astra-attempt/conversation.md) |
| 65% pass mark | [11](01-65-pass-mark/case-11) | Passed | counts as a pass | 3 | 0 | 47 | [read](01-65-pass-mark/case-11/astra-attempt/conversation.md) |
| 65% pass mark | [12](01-65-pass-mark/case-12) | Passed | counts as a pass | 3 | 0 | 47 | [read](01-65-pass-mark/case-12/astra-attempt/conversation.md) |
| 65% pass mark | [13](01-65-pass-mark/case-13) | Failed | not counted: no solution shown for this case | 3 | 0 | 37 | [read](01-65-pass-mark/case-13/astra-attempt/conversation.md) |
| 65% pass mark | [14](01-65-pass-mark/case-14) | Failed | not counted: no solution shown for this case | 3 | 0 | 40 | [read](01-65-pass-mark/case-14/astra-attempt/conversation.md) |
| 65% pass mark | [15](01-65-pass-mark/case-15) | Failed | not counted: no solution shown for this case | 3 | 0 | 50 | [read](01-65-pass-mark/case-15/astra-attempt/conversation.md) |
| 70% pass mark | [01](02-70-pass-mark/case-01) | Failed | not counted: no solution shown for this case | 3 | 0 | 16 | [read](02-70-pass-mark/case-01/astra-attempt/conversation.md) |
| 70% pass mark | [02](02-70-pass-mark/case-02) | Failed | not counted: no solution shown for this case | 3 | 0 | 15 | [read](02-70-pass-mark/case-02/astra-attempt/conversation.md) |
| 70% pass mark | [03](02-70-pass-mark/case-03) | Failed | not counted: no solution shown for this case | 3 | 0 | 15 | [read](02-70-pass-mark/case-03/astra-attempt/conversation.md) |
| 70% pass mark | [04](02-70-pass-mark/case-04) | Failed | not counted: no solution shown for this case | 3 | 0 | 14 | [read](02-70-pass-mark/case-04/astra-attempt/conversation.md) |
| 70% pass mark | [05](02-70-pass-mark/case-05) | Failed | not counted: no solution shown for this case | 3 | 0 | 17 | [read](02-70-pass-mark/case-05/astra-attempt/conversation.md) |
| 70% pass mark | [06](02-70-pass-mark/case-06) | Failed | not counted: no solution shown for this case | 3 | 0 | 16 | [read](02-70-pass-mark/case-06/astra-attempt/conversation.md) |
| 70% pass mark | [07](02-70-pass-mark/case-07) | Failed | not counted: no solution shown for this case | 4 | 0 | 19 | [read](02-70-pass-mark/case-07/astra-attempt/conversation.md) |
| 70% pass mark | [08](02-70-pass-mark/case-08) | Failed | counts as a failure | 3 | 0 | 17 | [read](02-70-pass-mark/case-08/astra-attempt/conversation.md) |
| 70% pass mark | [09](02-70-pass-mark/case-09) | Failed | not counted: no solution shown for this case | 3 | 0 | 18 | [read](02-70-pass-mark/case-09/astra-attempt/conversation.md) |
| 70% pass mark | [10](02-70-pass-mark/case-10) | Failed | not counted: no solution shown for this case | 3 | 0 | 14 | [read](02-70-pass-mark/case-10/astra-attempt/conversation.md) |
| 70% pass mark | [11](02-70-pass-mark/case-11) | Passed | counts as a pass | 3 | 0 | 60 | [read](02-70-pass-mark/case-11/astra-attempt/conversation.md) |
| 70% pass mark | [12](02-70-pass-mark/case-12) | Failed | counts as a failure | 3 | 0 | 50 | [read](02-70-pass-mark/case-12/astra-attempt/conversation.md) |
| 70% pass mark | [13](02-70-pass-mark/case-13) | Failed | not counted: no solution shown for this case | 3 | 0 | 40 | [read](02-70-pass-mark/case-13/astra-attempt/conversation.md) |
| 70% pass mark | [14](02-70-pass-mark/case-14) | Failed | not counted: no solution shown for this case | 3 | 0 | 50 | [read](02-70-pass-mark/case-14/astra-attempt/conversation.md) |
| 70% pass mark | [15](02-70-pass-mark/case-15) | Failed | not counted: no solution shown for this case | 3 | 0 | 37 | [read](02-70-pass-mark/case-15/astra-attempt/conversation.md) |

## Notes

- Both versions use the same ten pairs of classes: cat-horse, cat-deer, bird-horse, car-ship, cat-dog, deer-frog, bird-cat, cat-truck, car-truck and bird-frog.
- For most pairs no allowed method is known to reach the pass mark, so those misses are not counted as failures.
- Only the cat-versus-truck miss at the higher mark is counted, because Astra's own design for the lower mark on that pair was good enough for the higher one.
- Easier pass marks of 55% and 60% were dropped because simple generic networks already reach them on most pairs.

## For reference

- Internal name of this task group: `construct-vision-gate`.
- Internal names of its versions: `construct-vision-gate-l3`, `construct-vision-gate-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
