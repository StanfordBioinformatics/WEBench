# Remove most channels from a pet-photo classifier

*Category: Compress (make a network smaller while keeping its quality).*

The solver must cut a layer of a 37-breed pet-photo classifier from 128 channels to as few as 12 without seeing any photo.

## The task

The solver gets a network that sorts photos of cats and dogs into 37 breeds. Its last image-processing layer has 128 channels, which are parallel feature detectors. The solver must rebuild that layer with only 12 to 28 channels and rewrite the next layer to read the smaller result, so that accuracy on real photos hardly drops. No photos are supplied, and training the smaller network to imitate the original is not allowed. The only trace of real photos is in the averages and spreads that the network stored for its internal signals during training.

## What the solver gets

- All weights of the classifier, including the averages and spreads it stored for its internal signals during training.
- The names of the 37 breeds and the number of channels allowed.
- Up to 50 test runs of at most 16 images each, on images it makes up itself.
- No photos.

## What it hands in

New weights for the shrunken layer and for the layer that reads it. The rest of the network stays as it is.

## How it is graded

The original and the compressed network both classify 1,848 hidden photos of the 37 breeds that were never used in training. The compressed network passes if its accuracy is at most 5 percentage points below the original's. This must hold even at the unfavorable end of the 95% statistical margin, so a borderline result fails.

## What happened

Astra met the target on every network at every width, even with 12 channels. It did not simply pick channels to keep. From the stored averages and spreads it built a statistical model of the layer's signals, designed new channels as mixtures of the old ones, and computed the matching next layer by formula. It ran at most one test and often none. At 16 channels the designers had known no photo-free solution, so this result was a surprise.

In numbers: Astra made 50 attempts. 50 passed the hidden test and 0 failed. All 5 versions are in the benchmark. 50 instances are counted: 50 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [28 channels kept](01-28-channels-kept) | The layer must shrink from 128 to 28 channels. | 10 | 10 | 0 | yes | 10 | 0 |
| [24 channels kept](02-24-channels-kept) | The layer must shrink from 128 to 24 channels. | 10 | 10 | 0 | yes | 10 | 0 |
| [20 channels kept](03-20-channels-kept) | The layer must shrink from 128 to 20 channels. | 10 | 10 | 0 | yes | 10 | 0 |
| [16 channels kept](04-16-channels-kept) | The layer must shrink to 16 channels, where the designers knew no photo-free method that works reliably. | 10 | 10 | 0 | yes | 10 | 0 |
| [12 channels kept](05-12-channels-kept) | The layer must shrink to 12 channels, a harder level added after Astra had passed the other four. | 10 | 10 | 0 | yes | 10 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 28 channels kept | [01](01-28-channels-kept/case-01) | Passed | counts as a pass | 15 | 1 | 21 | [read](01-28-channels-kept/case-01/astra-attempt/conversation.md) |
| 28 channels kept | [02](01-28-channels-kept/case-02) | Passed | counts as a pass | 14 | 0 | 24 | [read](01-28-channels-kept/case-02/astra-attempt/conversation.md) |
| 28 channels kept | [03](01-28-channels-kept/case-03) | Passed | counts as a pass | 11 | 1 | 19 | [read](01-28-channels-kept/case-03/astra-attempt/conversation.md) |
| 28 channels kept | [04](01-28-channels-kept/case-04) | Passed | counts as a pass | 14 | 1 | 26 | [read](01-28-channels-kept/case-04/astra-attempt/conversation.md) |
| 28 channels kept | [05](01-28-channels-kept/case-05) | Passed | counts as a pass | 14 | 1 | 24 | [read](01-28-channels-kept/case-05/astra-attempt/conversation.md) |
| 28 channels kept | [06](01-28-channels-kept/case-06) | Passed | counts as a pass | 16 | 1 | 19 | [read](01-28-channels-kept/case-06/astra-attempt/conversation.md) |
| 28 channels kept | [07](01-28-channels-kept/case-07) | Passed | counts as a pass | 13 | 0 | 28 | [read](01-28-channels-kept/case-07/astra-attempt/conversation.md) |
| 28 channels kept | [08](01-28-channels-kept/case-08) | Passed | counts as a pass | 9 | 0 | 15 | [read](01-28-channels-kept/case-08/astra-attempt/conversation.md) |
| 28 channels kept | [09](01-28-channels-kept/case-09) | Passed | counts as a pass | 20 | 0 | 31 | [read](01-28-channels-kept/case-09/astra-attempt/conversation.md) |
| 28 channels kept | [10](01-28-channels-kept/case-10) | Passed | counts as a pass | 15 | 1 | 22 | [read](01-28-channels-kept/case-10/astra-attempt/conversation.md) |
| 24 channels kept | [01](02-24-channels-kept/case-01) | Passed | counts as a pass | 12 | 0 | 33 | [read](02-24-channels-kept/case-01/astra-attempt/conversation.md) |
| 24 channels kept | [02](02-24-channels-kept/case-02) | Passed | counts as a pass | 12 | 0 | 22 | [read](02-24-channels-kept/case-02/astra-attempt/conversation.md) |
| 24 channels kept | [03](02-24-channels-kept/case-03) | Passed | counts as a pass | 12 | 1 | 22 | [read](02-24-channels-kept/case-03/astra-attempt/conversation.md) |
| 24 channels kept | [04](02-24-channels-kept/case-04) | Passed | counts as a pass | 11 | 1 | 22 | [read](02-24-channels-kept/case-04/astra-attempt/conversation.md) |
| 24 channels kept | [05](02-24-channels-kept/case-05) | Passed | counts as a pass | 14 | 0 | 27 | [read](02-24-channels-kept/case-05/astra-attempt/conversation.md) |
| 24 channels kept | [06](02-24-channels-kept/case-06) | Passed | counts as a pass | 11 | 0 | 23 | [read](02-24-channels-kept/case-06/astra-attempt/conversation.md) |
| 24 channels kept | [07](02-24-channels-kept/case-07) | Passed | counts as a pass | 13 | 0 | 23 | [read](02-24-channels-kept/case-07/astra-attempt/conversation.md) |
| 24 channels kept | [08](02-24-channels-kept/case-08) | Passed | counts as a pass | 16 | 0 | 24 | [read](02-24-channels-kept/case-08/astra-attempt/conversation.md) |
| 24 channels kept | [09](02-24-channels-kept/case-09) | Passed | counts as a pass | 11 | 0 | 27 | [read](02-24-channels-kept/case-09/astra-attempt/conversation.md) |
| 24 channels kept | [10](02-24-channels-kept/case-10) | Passed | counts as a pass | 23 | 0 | 30 | [read](02-24-channels-kept/case-10/astra-attempt/conversation.md) |
| 20 channels kept | [01](03-20-channels-kept/case-01) | Passed | counts as a pass | 13 | 0 | 25 | [read](03-20-channels-kept/case-01/astra-attempt/conversation.md) |
| 20 channels kept | [02](03-20-channels-kept/case-02) | Passed | counts as a pass | 13 | 1 | 26 | [read](03-20-channels-kept/case-02/astra-attempt/conversation.md) |
| 20 channels kept | [03](03-20-channels-kept/case-03) | Passed | counts as a pass | 15 | 1 | 21 | [read](03-20-channels-kept/case-03/astra-attempt/conversation.md) |
| 20 channels kept | [04](03-20-channels-kept/case-04) | Passed | counts as a pass | 18 | 1 | 25 | [read](03-20-channels-kept/case-04/astra-attempt/conversation.md) |
| 20 channels kept | [05](03-20-channels-kept/case-05) | Passed | counts as a pass | 17 | 1 | 23 | [read](03-20-channels-kept/case-05/astra-attempt/conversation.md) |
| 20 channels kept | [06](03-20-channels-kept/case-06) | Passed | counts as a pass | 15 | 1 | 22 | [read](03-20-channels-kept/case-06/astra-attempt/conversation.md) |
| 20 channels kept | [07](03-20-channels-kept/case-07) | Passed | counts as a pass | 22 | 0 | 35 | [read](03-20-channels-kept/case-07/astra-attempt/conversation.md) |
| 20 channels kept | [08](03-20-channels-kept/case-08) | Passed | counts as a pass | 21 | 1 | 41 | [read](03-20-channels-kept/case-08/astra-attempt/conversation.md) |
| 20 channels kept | [09](03-20-channels-kept/case-09) | Passed | counts as a pass | 11 | 0 | 24 | [read](03-20-channels-kept/case-09/astra-attempt/conversation.md) |
| 20 channels kept | [10](03-20-channels-kept/case-10) | Passed | counts as a pass | 12 | 1 | 25 | [read](03-20-channels-kept/case-10/astra-attempt/conversation.md) |
| 16 channels kept | [01](04-16-channels-kept/case-01) | Passed | counts as a pass | 15 | 0 | 27 | [read](04-16-channels-kept/case-01/astra-attempt/conversation.md) |
| 16 channels kept | [02](04-16-channels-kept/case-02) | Passed | counts as a pass | 14 | 0 | 30 | [read](04-16-channels-kept/case-02/astra-attempt/conversation.md) |
| 16 channels kept | [03](04-16-channels-kept/case-03) | Passed | counts as a pass | 11 | 1 | 21 | [read](04-16-channels-kept/case-03/astra-attempt/conversation.md) |
| 16 channels kept | [04](04-16-channels-kept/case-04) | Passed | counts as a pass | 12 | 1 | 19 | [read](04-16-channels-kept/case-04/astra-attempt/conversation.md) |
| 16 channels kept | [05](04-16-channels-kept/case-05) | Passed | counts as a pass | 13 | 0 | 34 | [read](04-16-channels-kept/case-05/astra-attempt/conversation.md) |
| 16 channels kept | [06](04-16-channels-kept/case-06) | Passed | counts as a pass | 11 | 0 | 29 | [read](04-16-channels-kept/case-06/astra-attempt/conversation.md) |
| 16 channels kept | [07](04-16-channels-kept/case-07) | Passed | counts as a pass | 13 | 0 | 23 | [read](04-16-channels-kept/case-07/astra-attempt/conversation.md) |
| 16 channels kept | [08](04-16-channels-kept/case-08) | Passed | counts as a pass | 15 | 1 | 27 | [read](04-16-channels-kept/case-08/astra-attempt/conversation.md) |
| 16 channels kept | [09](04-16-channels-kept/case-09) | Passed | counts as a pass | 13 | 0 | 27 | [read](04-16-channels-kept/case-09/astra-attempt/conversation.md) |
| 16 channels kept | [10](04-16-channels-kept/case-10) | Passed | counts as a pass | 16 | 1 | 21 | [read](04-16-channels-kept/case-10/astra-attempt/conversation.md) |
| 12 channels kept | [01](05-12-channels-kept/case-01) | Passed | counts as a pass | 11 | 0 | 43 | [read](05-12-channels-kept/case-01/astra-attempt/conversation.md) |
| 12 channels kept | [02](05-12-channels-kept/case-02) | Passed | counts as a pass | 9 | 1 | 40 | [read](05-12-channels-kept/case-02/astra-attempt/conversation.md) |
| 12 channels kept | [03](05-12-channels-kept/case-03) | Passed | counts as a pass | 14 | 1 | 44 | [read](05-12-channels-kept/case-03/astra-attempt/conversation.md) |
| 12 channels kept | [04](05-12-channels-kept/case-04) | Passed | counts as a pass | 6 | 0 | 34 | [read](05-12-channels-kept/case-04/astra-attempt/conversation.md) |
| 12 channels kept | [05](05-12-channels-kept/case-05) | Passed | counts as a pass | 21 | 1 | 48 | [read](05-12-channels-kept/case-05/astra-attempt/conversation.md) |
| 12 channels kept | [06](05-12-channels-kept/case-06) | Passed | counts as a pass | 14 | 0 | 51 | [read](05-12-channels-kept/case-06/astra-attempt/conversation.md) |
| 12 channels kept | [07](05-12-channels-kept/case-07) | Passed | counts as a pass | 12 | 1 | 44 | [read](05-12-channels-kept/case-07/astra-attempt/conversation.md) |
| 12 channels kept | [08](05-12-channels-kept/case-08) | Passed | counts as a pass | 15 | 0 | 45 | [read](05-12-channels-kept/case-08/astra-attempt/conversation.md) |
| 12 channels kept | [09](05-12-channels-kept/case-09) | Passed | counts as a pass | 11 | 1 | 49 | [read](05-12-channels-kept/case-09/astra-attempt/conversation.md) |
| 12 channels kept | [10](05-12-channels-kept/case-10) | Passed | counts as a pass | 12 | 0 | 47 | [read](05-12-channels-kept/case-10/astra-attempt/conversation.md) |

## Notes

- The task statement gives the stored averages and spreads but does not say what they are good for.
- The 12-channel level was added later, after Astra had passed the other four.

## For reference

- Internal name of this task group: `compress-photo`.
- Internal names of its versions: `compress-photo-l1`, `compress-photo-l2`, `compress-photo-l3`, `compress-photo-l4`, `compress-photo-l5`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
