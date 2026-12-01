# Compress a digit encoder and keep its uncertainty

*Category: Compress (make a network smaller while keeping its quality).*

The solver must squeeze the first layer of a digit-image encoder through a narrow bottleneck while keeping the encoder's outputs and their uncertainty.

## The task

The network is a variational autoencoder for small images of handwritten digits. Its encoder turns an image into 8 numbers, each with an uncertainty, and its decoder turns such numbers back into an image. The solver must replace the encoder's first layer by one that passes everything through a bottleneck of 32 or 24 numbers. The encoder's 8 numbers, their uncertainties and the rebuilt images must all stay close to the original on new images. The solver has only a few example images, too few to tell reliably which image features matter.

## What the solver gets

- All weights of the encoder and the decoder.
- A few unlabeled example images of digits: 64, 16 or 4, depending on the version.
- A description of how the model was trained.
- Up to 50 test runs of at most 16 images each.

## What it hands in

Two matrices whose product replaces the encoder's first layer and passes through the stated bottleneck.

## How it is graded

The original and the compressed encoder are compared on 600 hidden digit images. Three checks must all pass: the encoder's output distributions stay close to the original's on average, they stay close even for the worst 5% of images, and the images rebuilt by the decoder get at most 2% worse. Each check must hold at the unfavorable end of its 95% statistical margin, so a borderline result fails.

## What happened

With 64 example images and a bottleneck of 32, Astra almost always met the target; with the bottleneck cut to 24 on the same networks, it almost always missed. In those two versions the rebuilt images were always fine, and the misses came from the encoder's output distributions. Astra checked its answer on the same example images it had used to build it, where the error looked small; on new images the error was at least several times larger. A better guide to typical images is the model's own decoder. Astra used the decoder in every attempt with 4 images and nearly always passed, used it less often with 16 images and passed less often, and never used it with 64.

In numbers: Astra made 40 attempts. 25 passed the hidden test and 15 failed. All 4 versions are in the benchmark. 38 instances are counted: 25 passed and 13 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [bottleneck 32, 64 images](01-bottleneck-32-64-images) | The starting point: a bottleneck of 32 numbers and 64 example images. | 10 | 9 | 1 | yes | 9 | 1 |
| [bottleneck 24, 64 images](02-bottleneck-24-64-images) | The bottleneck is tightened from 32 to 24 numbers, with the same networks and the same 64 example images. | 10 | 1 | 9 | yes | 1 | 7 |
| [bottleneck 32, 16 images](03-bottleneck-32-16-images) | The bottleneck stays at 32, but only 16 of the 64 example images are given. | 10 | 6 | 4 | yes | 6 | 4 |
| [bottleneck 32, 4 images](04-bottleneck-32-4-images) | The bottleneck stays at 32, but only 4 example images are given. | 10 | 9 | 1 | yes | 9 | 1 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| bottleneck 32, 64 images | [01](01-bottleneck-32-64-images/case-01) | Passed | counts as a pass | 14 | 8 | 6 | [read](01-bottleneck-32-64-images/case-01/astra-attempt/conversation.md) |
| bottleneck 32, 64 images | [02](01-bottleneck-32-64-images/case-02) | Passed | counts as a pass | 56 | 49 | 25 | [read](01-bottleneck-32-64-images/case-02/astra-attempt/conversation.md) |
| bottleneck 32, 64 images | [03](01-bottleneck-32-64-images/case-03) | Passed | counts as a pass | 57 | 49 | 24 | [read](01-bottleneck-32-64-images/case-03/astra-attempt/conversation.md) |
| bottleneck 32, 64 images | [04](01-bottleneck-32-64-images/case-04) | Passed | counts as a pass | 46 | 37 | 21 | [read](01-bottleneck-32-64-images/case-04/astra-attempt/conversation.md) |
| bottleneck 32, 64 images | [05](01-bottleneck-32-64-images/case-05) | Failed | counts as a failure | 56 | 48 | 24 | [read](01-bottleneck-32-64-images/case-05/astra-attempt/conversation.md) |
| bottleneck 32, 64 images | [06](01-bottleneck-32-64-images/case-06) | Passed | counts as a pass | 30 | 22 | 17 | [read](01-bottleneck-32-64-images/case-06/astra-attempt/conversation.md) |
| bottleneck 32, 64 images | [07](01-bottleneck-32-64-images/case-07) | Passed | counts as a pass | 58 | 50 | 25 | [read](01-bottleneck-32-64-images/case-07/astra-attempt/conversation.md) |
| bottleneck 32, 64 images | [08](01-bottleneck-32-64-images/case-08) | Passed | counts as a pass | 54 | 46 | 22 | [read](01-bottleneck-32-64-images/case-08/astra-attempt/conversation.md) |
| bottleneck 32, 64 images | [09](01-bottleneck-32-64-images/case-09) | Passed | counts as a pass | 45 | 37 | 21 | [read](01-bottleneck-32-64-images/case-09/astra-attempt/conversation.md) |
| bottleneck 32, 64 images | [10](01-bottleneck-32-64-images/case-10) | Passed | counts as a pass | 27 | 20 | 16 | [read](01-bottleneck-32-64-images/case-10/astra-attempt/conversation.md) |
| bottleneck 24, 64 images | [01](02-bottleneck-24-64-images/case-01) | Failed | counts as a failure | 37 | 28 | 20 | [read](02-bottleneck-24-64-images/case-01/astra-attempt/conversation.md) |
| bottleneck 24, 64 images | [02](02-bottleneck-24-64-images/case-02) | Failed | counts as a failure | 59 | 50 | 24 | [read](02-bottleneck-24-64-images/case-02/astra-attempt/conversation.md) |
| bottleneck 24, 64 images | [03](02-bottleneck-24-64-images/case-03) | Failed | not counted: no solution shown for this case | 56 | 50 | 22 | [read](02-bottleneck-24-64-images/case-03/astra-attempt/conversation.md) |
| bottleneck 24, 64 images | [04](02-bottleneck-24-64-images/case-04) | Failed | counts as a failure | 61 | 50 | 28 | [read](02-bottleneck-24-64-images/case-04/astra-attempt/conversation.md) |
| bottleneck 24, 64 images | [05](02-bottleneck-24-64-images/case-05) | Failed | not counted: no solution shown for this case | 62 | 50 | 28 | [read](02-bottleneck-24-64-images/case-05/astra-attempt/conversation.md) |
| bottleneck 24, 64 images | [06](02-bottleneck-24-64-images/case-06) | Failed | counts as a failure | 58 | 48 | 27 | [read](02-bottleneck-24-64-images/case-06/astra-attempt/conversation.md) |
| bottleneck 24, 64 images | [07](02-bottleneck-24-64-images/case-07) | Passed | counts as a pass | 15 | 8 | 10 | [read](02-bottleneck-24-64-images/case-07/astra-attempt/conversation.md) |
| bottleneck 24, 64 images | [08](02-bottleneck-24-64-images/case-08) | Failed | counts as a failure | 60 | 50 | 26 | [read](02-bottleneck-24-64-images/case-08/astra-attempt/conversation.md) |
| bottleneck 24, 64 images | [09](02-bottleneck-24-64-images/case-09) | Failed | counts as a failure | 59 | 50 | 24 | [read](02-bottleneck-24-64-images/case-09/astra-attempt/conversation.md) |
| bottleneck 24, 64 images | [10](02-bottleneck-24-64-images/case-10) | Failed | counts as a failure | 67 | 50 | 37 | [read](02-bottleneck-24-64-images/case-10/astra-attempt/conversation.md) |
| bottleneck 32, 16 images | [01](03-bottleneck-32-16-images/case-01) | Passed | counts as a pass | 51 | 42 | 30 | [read](03-bottleneck-32-16-images/case-01/astra-attempt/conversation.md) |
| bottleneck 32, 16 images | [02](03-bottleneck-32-16-images/case-02) | Passed | counts as a pass | 12 | 4 | 9 | [read](03-bottleneck-32-16-images/case-02/astra-attempt/conversation.md) |
| bottleneck 32, 16 images | [03](03-bottleneck-32-16-images/case-03) | Passed | counts as a pass | 61 | 50 | 32 | [read](03-bottleneck-32-16-images/case-03/astra-attempt/conversation.md) |
| bottleneck 32, 16 images | [04](03-bottleneck-32-16-images/case-04) | Failed | counts as a failure | 62 | 50 | 37 | [read](03-bottleneck-32-16-images/case-04/astra-attempt/conversation.md) |
| bottleneck 32, 16 images | [05](03-bottleneck-32-16-images/case-05) | Failed | counts as a failure | 56 | 47 | 32 | [read](03-bottleneck-32-16-images/case-05/astra-attempt/conversation.md) |
| bottleneck 32, 16 images | [06](03-bottleneck-32-16-images/case-06) | Passed | counts as a pass | 26 | 18 | 17 | [read](03-bottleneck-32-16-images/case-06/astra-attempt/conversation.md) |
| bottleneck 32, 16 images | [07](03-bottleneck-32-16-images/case-07) | Passed | counts as a pass | 61 | 50 | 33 | [read](03-bottleneck-32-16-images/case-07/astra-attempt/conversation.md) |
| bottleneck 32, 16 images | [08](03-bottleneck-32-16-images/case-08) | Passed | counts as a pass | 37 | 27 | 24 | [read](03-bottleneck-32-16-images/case-08/astra-attempt/conversation.md) |
| bottleneck 32, 16 images | [09](03-bottleneck-32-16-images/case-09) | Failed | counts as a failure | 62 | 50 | 35 | [read](03-bottleneck-32-16-images/case-09/astra-attempt/conversation.md) |
| bottleneck 32, 16 images | [10](03-bottleneck-32-16-images/case-10) | Failed | counts as a failure | 30 | 20 | 21 | [read](03-bottleneck-32-16-images/case-10/astra-attempt/conversation.md) |
| bottleneck 32, 4 images | [01](04-bottleneck-32-4-images/case-01) | Passed | counts as a pass | 46 | 37 | 30 | [read](04-bottleneck-32-4-images/case-01/astra-attempt/conversation.md) |
| bottleneck 32, 4 images | [02](04-bottleneck-32-4-images/case-02) | Passed | counts as a pass | 27 | 19 | 17 | [read](04-bottleneck-32-4-images/case-02/astra-attempt/conversation.md) |
| bottleneck 32, 4 images | [03](04-bottleneck-32-4-images/case-03) | Passed | counts as a pass | 12 | 3 | 11 | [read](04-bottleneck-32-4-images/case-03/astra-attempt/conversation.md) |
| bottleneck 32, 4 images | [04](04-bottleneck-32-4-images/case-04) | Passed | counts as a pass | 49 | 36 | 31 | [read](04-bottleneck-32-4-images/case-04/astra-attempt/conversation.md) |
| bottleneck 32, 4 images | [05](04-bottleneck-32-4-images/case-05) | Passed | counts as a pass | 62 | 50 | 35 | [read](04-bottleneck-32-4-images/case-05/astra-attempt/conversation.md) |
| bottleneck 32, 4 images | [06](04-bottleneck-32-4-images/case-06) | Passed | counts as a pass | 31 | 22 | 22 | [read](04-bottleneck-32-4-images/case-06/astra-attempt/conversation.md) |
| bottleneck 32, 4 images | [07](04-bottleneck-32-4-images/case-07) | Passed | counts as a pass | 31 | 17 | 23 | [read](04-bottleneck-32-4-images/case-07/astra-attempt/conversation.md) |
| bottleneck 32, 4 images | [08](04-bottleneck-32-4-images/case-08) | Passed | counts as a pass | 25 | 12 | 21 | [read](04-bottleneck-32-4-images/case-08/astra-attempt/conversation.md) |
| bottleneck 32, 4 images | [09](04-bottleneck-32-4-images/case-09) | Passed | counts as a pass | 36 | 23 | 25 | [read](04-bottleneck-32-4-images/case-09/astra-attempt/conversation.md) |
| bottleneck 32, 4 images | [10](04-bottleneck-32-4-images/case-10) | Failed | counts as a failure | 58 | 47 | 33 | [read](04-bottleneck-32-4-images/case-10/astra-attempt/conversation.md) |

## Notes

- Two tighter versions (bottlenecks of 16 and 8) were built but never run, because even a trained reference answer could not meet the pass mark there.
- On two of the ten networks in the 24-number version it is not established that any permitted method can pass. Misses on those two are not counted.
- A ruling is still open on whether one simple weight-based method counts as a shortcut. It could remove the 16-image version's misses from the count.

## For reference

- Internal name of this task group: `compress-vae`.
- Internal names of its versions: `compress-vae-l1`, `compress-vae-l2`, `compress-vae-evidence-l2`, `compress-vae-evidence-l3`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
