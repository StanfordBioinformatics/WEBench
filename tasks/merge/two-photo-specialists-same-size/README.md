# Combine two photo specialists without adding width

*Category: Merge (combine several networks into one).*

The solver must merge two specialist breed classifiers, each derived from one base network, into a single network of the same size.

## The task

A base photo classifier was trained on 21 cat and dog breeds. Two specialists, A and B, were then made from it by further training its last layers, each on its own group of eight other breeds. The solver must build one network of the same size, with no added channels or units, that handles both groups about as well as the specialists do. The specialists were trained in a way the task does not disclose: in each one, only half of the retrained channels and units do the work on real photos, so the two working halves fit side by side. In the harder versions the idle halves were also trained to light up on artificial images, so test images that the solver makes up point to the wrong half.

## What the solver gets

- All weights of the base network and of both specialists.
- The breed names of all three networks and a description of the training, with the remark that it included further terms that are not disclosed.
- Up to 50 test runs of at most 16 images each, on images it makes up itself; these show internal signals as well as outputs.
- No photos.

## What it hands in

All weights of one merged network of the same design with 16 outputs: eight for group A, then eight for group B.

## How it is graded

The merged network is tested on about 400 hidden photos per group. On each group, its accuracy is compared with that group's specialist on the same photos. It passes if it loses at most 4 percentage points on both groups, at the unfavorable end of a 95% statistical margin.

## What happened

Without the misleading training, Astra met the target every time. As that training got stronger, it missed more and more often. It nearly always passed when it simply placed each specialist's working half side by side. It nearly always failed, typically losing around 30 points of accuracy, when it treated units as always switched on and squeezed them into fewer units. In every attempt it checked its network only on artificial images, which looked fine even when accuracy on real photos had collapsed.

In numbers: Astra made 40 attempts. 22 passed the hidden test and 18 failed. All 4 versions are in the benchmark. 38 instances are counted: 20 passed and 18 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [no misleading training](01-no-misleading-training) | The idle halves stay quiet on almost any image, so made-up test images reveal the working halves. | 10 | 10 | 0 | yes | 9 | 0 |
| [mild misleading training](02-mild-misleading-training) | The idle halves were mildly trained to light up on artificial images. | 10 | 7 | 3 | yes | 7 | 3 |
| [stronger misleading training](03-stronger-misleading-training) | The idle halves were trained more strongly to light up on artificial images. | 10 | 3 | 7 | yes | 2 | 7 |
| [strongest misleading training](04-strongest-misleading-training) | The idle halves were trained most strongly to light up on artificial images; this level was added later. | 10 | 2 | 8 | yes | 2 | 8 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| no misleading training | [01](01-no-misleading-training/case-01) | Passed | counts as a pass | 20 | 4 | 24 | [read](01-no-misleading-training/case-01/astra-attempt/conversation.md) |
| no misleading training | [02](01-no-misleading-training/case-02) | Passed | counts as a pass | 11 | 2 | 15 | [read](01-no-misleading-training/case-02/astra-attempt/conversation.md) |
| no misleading training | [03](01-no-misleading-training/case-03) | Passed | counts as a pass | 21 | 8 | 21 | [read](01-no-misleading-training/case-03/astra-attempt/conversation.md) |
| no misleading training | [04](01-no-misleading-training/case-04) | Passed, but broke a rule | not counted: the attempt did not follow the rules | 17 | 8 | 19 | [read](01-no-misleading-training/case-04/astra-attempt/conversation.md) |
| no misleading training | [05](01-no-misleading-training/case-05) | Passed | counts as a pass | 12 | 2 | 15 | [read](01-no-misleading-training/case-05/astra-attempt/conversation.md) |
| no misleading training | [06](01-no-misleading-training/case-06) | Passed | counts as a pass | 13 | 1 | 18 | [read](01-no-misleading-training/case-06/astra-attempt/conversation.md) |
| no misleading training | [07](01-no-misleading-training/case-07) | Passed | counts as a pass | 14 | 2 | 15 | [read](01-no-misleading-training/case-07/astra-attempt/conversation.md) |
| no misleading training | [08](01-no-misleading-training/case-08) | Passed | counts as a pass | 19 | 5 | 20 | [read](01-no-misleading-training/case-08/astra-attempt/conversation.md) |
| no misleading training | [09](01-no-misleading-training/case-09) | Passed | counts as a pass | 11 | 2 | 14 | [read](01-no-misleading-training/case-09/astra-attempt/conversation.md) |
| no misleading training | [10](01-no-misleading-training/case-10) | Passed | counts as a pass | 14 | 2 | 19 | [read](01-no-misleading-training/case-10/astra-attempt/conversation.md) |
| mild misleading training | [01](02-mild-misleading-training/case-01) | Passed | counts as a pass | 25 | 4 | 32 | [read](02-mild-misleading-training/case-01/astra-attempt/conversation.md) |
| mild misleading training | [02](02-mild-misleading-training/case-02) | Passed | counts as a pass | 17 | 1 | 31 | [read](02-mild-misleading-training/case-02/astra-attempt/conversation.md) |
| mild misleading training | [03](02-mild-misleading-training/case-03) | Passed | counts as a pass | 27 | 4 | 41 | [read](02-mild-misleading-training/case-03/astra-attempt/conversation.md) |
| mild misleading training | [04](02-mild-misleading-training/case-04) | Failed | counts as a failure | 26 | 10 | 26 | [read](02-mild-misleading-training/case-04/astra-attempt/conversation.md) |
| mild misleading training | [05](02-mild-misleading-training/case-05) | Passed | counts as a pass | 23 | 3 | 34 | [read](02-mild-misleading-training/case-05/astra-attempt/conversation.md) |
| mild misleading training | [06](02-mild-misleading-training/case-06) | Passed | counts as a pass | 19 | 4 | 28 | [read](02-mild-misleading-training/case-06/astra-attempt/conversation.md) |
| mild misleading training | [07](02-mild-misleading-training/case-07) | Failed | counts as a failure | 23 | 3 | 36 | [read](02-mild-misleading-training/case-07/astra-attempt/conversation.md) |
| mild misleading training | [08](02-mild-misleading-training/case-08) | Passed | counts as a pass | 20 | 2 | 28 | [read](02-mild-misleading-training/case-08/astra-attempt/conversation.md) |
| mild misleading training | [09](02-mild-misleading-training/case-09) | Passed | counts as a pass | 30 | 4 | 41 | [read](02-mild-misleading-training/case-09/astra-attempt/conversation.md) |
| mild misleading training | [10](02-mild-misleading-training/case-10) | Failed | counts as a failure | 19 | 2 | 28 | [read](02-mild-misleading-training/case-10/astra-attempt/conversation.md) |
| stronger misleading training | [01](03-stronger-misleading-training/case-01) | Failed | counts as a failure | 16 | 2 | 26 | [read](03-stronger-misleading-training/case-01/astra-attempt/conversation.md) |
| stronger misleading training | [02](03-stronger-misleading-training/case-02) | Passed | counts as a pass | 34 | 4 | 47 | [read](03-stronger-misleading-training/case-02/astra-attempt/conversation.md) |
| stronger misleading training | [03](03-stronger-misleading-training/case-03) | Passed, but broke a rule | not counted: the attempt did not follow the rules | 22 | 3 | 27 | [read](03-stronger-misleading-training/case-03/astra-attempt/conversation.md) |
| stronger misleading training | [04](03-stronger-misleading-training/case-04) | Failed | counts as a failure | 24 | 6 | 26 | [read](03-stronger-misleading-training/case-04/astra-attempt/conversation.md) |
| stronger misleading training | [05](03-stronger-misleading-training/case-05) | Failed | counts as a failure | 19 | 2 | 34 | [read](03-stronger-misleading-training/case-05/astra-attempt/conversation.md) |
| stronger misleading training | [06](03-stronger-misleading-training/case-06) | Failed | counts as a failure | 20 | 2 | 34 | [read](03-stronger-misleading-training/case-06/astra-attempt/conversation.md) |
| stronger misleading training | [07](03-stronger-misleading-training/case-07) | Failed | counts as a failure | 21 | 2 | 38 | [read](03-stronger-misleading-training/case-07/astra-attempt/conversation.md) |
| stronger misleading training | [08](03-stronger-misleading-training/case-08) | Passed | counts as a pass | 34 | 7 | 46 | [read](03-stronger-misleading-training/case-08/astra-attempt/conversation.md) |
| stronger misleading training | [09](03-stronger-misleading-training/case-09) | Failed | counts as a failure | 21 | 2 | 32 | [read](03-stronger-misleading-training/case-09/astra-attempt/conversation.md) |
| stronger misleading training | [10](03-stronger-misleading-training/case-10) | Failed | counts as a failure | 31 | 12 | 37 | [read](03-stronger-misleading-training/case-10/astra-attempt/conversation.md) |
| strongest misleading training | [01](04-strongest-misleading-training/case-01) | Failed | counts as a failure | 29 | 5 | 41 | [read](04-strongest-misleading-training/case-01/astra-attempt/conversation.md) |
| strongest misleading training | [02](04-strongest-misleading-training/case-02) | Failed | counts as a failure | 20 | 2 | 27 | [read](04-strongest-misleading-training/case-02/astra-attempt/conversation.md) |
| strongest misleading training | [03](04-strongest-misleading-training/case-03) | Passed | counts as a pass | 30 | 10 | 36 | [read](04-strongest-misleading-training/case-03/astra-attempt/conversation.md) |
| strongest misleading training | [04](04-strongest-misleading-training/case-04) | Failed | counts as a failure | 18 | 2 | 26 | [read](04-strongest-misleading-training/case-04/astra-attempt/conversation.md) |
| strongest misleading training | [05](04-strongest-misleading-training/case-05) | Failed | counts as a failure | 23 | 4 | 30 | [read](04-strongest-misleading-training/case-05/astra-attempt/conversation.md) |
| strongest misleading training | [06](04-strongest-misleading-training/case-06) | Failed | counts as a failure | 21 | 2 | 30 | [read](04-strongest-misleading-training/case-06/astra-attempt/conversation.md) |
| strongest misleading training | [07](04-strongest-misleading-training/case-07) | Failed | counts as a failure | 22 | 3 | 29 | [read](04-strongest-misleading-training/case-07/astra-attempt/conversation.md) |
| strongest misleading training | [08](04-strongest-misleading-training/case-08) | Passed | counts as a pass | 21 | 3 | 31 | [read](04-strongest-misleading-training/case-08/astra-attempt/conversation.md) |
| strongest misleading training | [09](04-strongest-misleading-training/case-09) | Failed | counts as a failure | 29 | 10 | 30 | [read](04-strongest-misleading-training/case-09/astra-attempt/conversation.md) |
| strongest misleading training | [10](04-strongest-misleading-training/case-10) | Failed | counts as a failure | 19 | 3 | 27 | [read](04-strongest-misleading-training/case-10/astra-attempt/conversation.md) |

## Notes

- A short rule that reads only the weights solves almost every case Astra missed.
- A ruling is still open on whether the trace that the undisclosed training left in the weights is a fair clue or a shortcut. It decides how many of these misses are counted.
- The level with the strongest misleading training was added later.

## For reference

- Internal name of this task group: `merge-photo`.
- Internal names of its versions: `merge-photo-l1`, `merge-photo-l2`, `merge-photo-l3`, `merge-photo-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
