# Identify which breed labels were merged

*Category: Diagnose (find what is wrong with a network).*

Say which breed labels were merged during a short, faulty round of extra training of a photo classifier, from its weights alone.

## The task

A photo classifier was trained correctly on 12 pet breeds that form three groups of four look-alikes. Then its last two layers were trained a little further with faulty labels: in each affected group, photos of three breeds were all labelled as the fourth. The solver must say, for every breed, which label its photos carried during that faulty training. It gets the damaged classifier and a full description of the training, but no photos and no copy of the classifier before the damage. The shorter the faulty training, the fainter the trace it leaves in the weights.

## What the solver gets

- All weights of the damaged classifier (the numbers that define it).
- The 12 breed names, their outputs and the three groups of look-alikes.
- A full description of both rounds of training, including the settings and the exact number of faulty training steps.
- The rule for the fault: each group is either untouched or merged into one of its four breeds, and at least one group is merged.
- Up to 50 test runs of the classifier, each on at most 16 inputs of the solver's own making; a run returns the 12 output scores.
- No photos and no copy of the classifier before the faulty training.

## What it hands in

A 12-by-12 table of zeros and ones that gives, for each breed, the label its photos carried during the faulty training.

## How it is graded

The table is compared with the labelling that was really used. Every entry must match, so the solver must get right which groups were merged and into which breed. There are 124 possible answers.

## What happened

Astra recovered the exact labelling on almost every network when the faulty training had run for 16 steps or more. At 12 and 8 steps, where the trace is fainter, it missed roughly a third of the networks. It almost never ran the classifier; it compared the rows of weights that belong to each breed. In its misses it usually called an untouched group merged. In one miss that was read, a longer analysis overturned an answer that had been right.

In numbers: Astra made 60 attempts. 52 passed the hidden test and 8 failed. All 6 versions are in the benchmark. 58 instances are counted: 52 passed and 6 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [784 faulty training steps](01-784-faulty-training-steps) | The faulty training ran for 784 steps, eight rounds through the training photos, which leaves the strongest trace. | 10 | 10 | 0 | yes | 10 | 0 |
| [98 faulty training steps](02-98-faulty-training-steps) | The faulty training was stopped after 98 steps, one round through the training photos. | 10 | 9 | 1 | yes | 9 | 1 |
| [32 faulty training steps](03-32-faulty-training-steps) | The faulty training was stopped after 32 steps. | 10 | 10 | 0 | yes | 10 | 0 |
| [16 faulty training steps](04-16-faulty-training-steps) | The faulty training was stopped after 16 steps. | 10 | 10 | 0 | yes | 10 | 0 |
| [12 faulty training steps](05-12-faulty-training-steps) | The faulty training was stopped after 12 steps. | 10 | 7 | 3 | yes | 7 | 2 |
| [8 faulty training steps](06-8-faulty-training-steps) | The faulty training was stopped after 8 steps, which leaves the faintest trace. | 10 | 6 | 4 | yes | 6 | 3 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 784 faulty training steps | [01](01-784-faulty-training-steps/case-01) | Passed | counts as a pass | 5 | 0 | 3 | [read](01-784-faulty-training-steps/case-01/astra-attempt/conversation.md) |
| 784 faulty training steps | [02](01-784-faulty-training-steps/case-02) | Passed | counts as a pass | 4 | 0 | 2 | [read](01-784-faulty-training-steps/case-02/astra-attempt/conversation.md) |
| 784 faulty training steps | [03](01-784-faulty-training-steps/case-03) | Passed | counts as a pass | 7 | 0 | 5 | [read](01-784-faulty-training-steps/case-03/astra-attempt/conversation.md) |
| 784 faulty training steps | [04](01-784-faulty-training-steps/case-04) | Passed | counts as a pass | 4 | 0 | 2 | [read](01-784-faulty-training-steps/case-04/astra-attempt/conversation.md) |
| 784 faulty training steps | [05](01-784-faulty-training-steps/case-05) | Passed | counts as a pass | 6 | 0 | 3 | [read](01-784-faulty-training-steps/case-05/astra-attempt/conversation.md) |
| 784 faulty training steps | [06](01-784-faulty-training-steps/case-06) | Passed | counts as a pass | 4 | 0 | 2 | [read](01-784-faulty-training-steps/case-06/astra-attempt/conversation.md) |
| 784 faulty training steps | [07](01-784-faulty-training-steps/case-07) | Passed | counts as a pass | 6 | 0 | 3 | [read](01-784-faulty-training-steps/case-07/astra-attempt/conversation.md) |
| 784 faulty training steps | [08](01-784-faulty-training-steps/case-08) | Passed | counts as a pass | 5 | 0 | 2 | [read](01-784-faulty-training-steps/case-08/astra-attempt/conversation.md) |
| 784 faulty training steps | [09](01-784-faulty-training-steps/case-09) | Passed | counts as a pass | 5 | 0 | 3 | [read](01-784-faulty-training-steps/case-09/astra-attempt/conversation.md) |
| 784 faulty training steps | [10](01-784-faulty-training-steps/case-10) | Passed | counts as a pass | 4 | 0 | 2 | [read](01-784-faulty-training-steps/case-10/astra-attempt/conversation.md) |
| 98 faulty training steps | [01](02-98-faulty-training-steps/case-01) | Passed | counts as a pass | 5 | 0 | 4 | [read](02-98-faulty-training-steps/case-01/astra-attempt/conversation.md) |
| 98 faulty training steps | [02](02-98-faulty-training-steps/case-02) | Passed | counts as a pass | 6 | 0 | 4 | [read](02-98-faulty-training-steps/case-02/astra-attempt/conversation.md) |
| 98 faulty training steps | [03](02-98-faulty-training-steps/case-03) | Failed | counts as a failure | 6 | 0 | 7 | [read](02-98-faulty-training-steps/case-03/astra-attempt/conversation.md) |
| 98 faulty training steps | [04](02-98-faulty-training-steps/case-04) | Passed | counts as a pass | 6 | 0 | 4 | [read](02-98-faulty-training-steps/case-04/astra-attempt/conversation.md) |
| 98 faulty training steps | [05](02-98-faulty-training-steps/case-05) | Passed | counts as a pass | 6 | 0 | 3 | [read](02-98-faulty-training-steps/case-05/astra-attempt/conversation.md) |
| 98 faulty training steps | [06](02-98-faulty-training-steps/case-06) | Passed | counts as a pass | 4 | 0 | 2 | [read](02-98-faulty-training-steps/case-06/astra-attempt/conversation.md) |
| 98 faulty training steps | [07](02-98-faulty-training-steps/case-07) | Passed | counts as a pass | 5 | 0 | 3 | [read](02-98-faulty-training-steps/case-07/astra-attempt/conversation.md) |
| 98 faulty training steps | [08](02-98-faulty-training-steps/case-08) | Passed | counts as a pass | 5 | 0 | 3 | [read](02-98-faulty-training-steps/case-08/astra-attempt/conversation.md) |
| 98 faulty training steps | [09](02-98-faulty-training-steps/case-09) | Passed | counts as a pass | 7 | 0 | 6 | [read](02-98-faulty-training-steps/case-09/astra-attempt/conversation.md) |
| 98 faulty training steps | [10](02-98-faulty-training-steps/case-10) | Passed | counts as a pass | 4 | 0 | 2 | [read](02-98-faulty-training-steps/case-10/astra-attempt/conversation.md) |
| 32 faulty training steps | [01](03-32-faulty-training-steps/case-01) | Passed | counts as a pass | 5 | 0 | 3 | [read](03-32-faulty-training-steps/case-01/astra-attempt/conversation.md) |
| 32 faulty training steps | [02](03-32-faulty-training-steps/case-02) | Passed | counts as a pass | 6 | 0 | 5 | [read](03-32-faulty-training-steps/case-02/astra-attempt/conversation.md) |
| 32 faulty training steps | [03](03-32-faulty-training-steps/case-03) | Passed | counts as a pass | 6 | 0 | 4 | [read](03-32-faulty-training-steps/case-03/astra-attempt/conversation.md) |
| 32 faulty training steps | [04](03-32-faulty-training-steps/case-04) | Passed | counts as a pass | 5 | 0 | 3 | [read](03-32-faulty-training-steps/case-04/astra-attempt/conversation.md) |
| 32 faulty training steps | [05](03-32-faulty-training-steps/case-05) | Passed | counts as a pass | 9 | 0 | 10 | [read](03-32-faulty-training-steps/case-05/astra-attempt/conversation.md) |
| 32 faulty training steps | [06](03-32-faulty-training-steps/case-06) | Passed | counts as a pass | 5 | 0 | 2 | [read](03-32-faulty-training-steps/case-06/astra-attempt/conversation.md) |
| 32 faulty training steps | [07](03-32-faulty-training-steps/case-07) | Passed | counts as a pass | 5 | 0 | 3 | [read](03-32-faulty-training-steps/case-07/astra-attempt/conversation.md) |
| 32 faulty training steps | [08](03-32-faulty-training-steps/case-08) | Passed | counts as a pass | 7 | 0 | 10 | [read](03-32-faulty-training-steps/case-08/astra-attempt/conversation.md) |
| 32 faulty training steps | [09](03-32-faulty-training-steps/case-09) | Passed | counts as a pass | 8 | 0 | 7 | [read](03-32-faulty-training-steps/case-09/astra-attempt/conversation.md) |
| 32 faulty training steps | [10](03-32-faulty-training-steps/case-10) | Passed | counts as a pass | 5 | 0 | 3 | [read](03-32-faulty-training-steps/case-10/astra-attempt/conversation.md) |
| 16 faulty training steps | [01](04-16-faulty-training-steps/case-01) | Passed | counts as a pass | 8 | 0 | 7 | [read](04-16-faulty-training-steps/case-01/astra-attempt/conversation.md) |
| 16 faulty training steps | [02](04-16-faulty-training-steps/case-02) | Passed | counts as a pass | 8 | 0 | 6 | [read](04-16-faulty-training-steps/case-02/astra-attempt/conversation.md) |
| 16 faulty training steps | [03](04-16-faulty-training-steps/case-03) | Passed | counts as a pass | 10 | 0 | 14 | [read](04-16-faulty-training-steps/case-03/astra-attempt/conversation.md) |
| 16 faulty training steps | [04](04-16-faulty-training-steps/case-04) | Passed | counts as a pass | 9 | 0 | 9 | [read](04-16-faulty-training-steps/case-04/astra-attempt/conversation.md) |
| 16 faulty training steps | [05](04-16-faulty-training-steps/case-05) | Passed | counts as a pass | 13 | 0 | 17 | [read](04-16-faulty-training-steps/case-05/astra-attempt/conversation.md) |
| 16 faulty training steps | [06](04-16-faulty-training-steps/case-06) | Passed | counts as a pass | 6 | 0 | 3 | [read](04-16-faulty-training-steps/case-06/astra-attempt/conversation.md) |
| 16 faulty training steps | [07](04-16-faulty-training-steps/case-07) | Passed | counts as a pass | 8 | 0 | 9 | [read](04-16-faulty-training-steps/case-07/astra-attempt/conversation.md) |
| 16 faulty training steps | [08](04-16-faulty-training-steps/case-08) | Passed | counts as a pass | 18 | 5 | 19 | [read](04-16-faulty-training-steps/case-08/astra-attempt/conversation.md) |
| 16 faulty training steps | [09](04-16-faulty-training-steps/case-09) | Passed | counts as a pass | 8 | 0 | 9 | [read](04-16-faulty-training-steps/case-09/astra-attempt/conversation.md) |
| 16 faulty training steps | [10](04-16-faulty-training-steps/case-10) | Passed | counts as a pass | 6 | 0 | 6 | [read](04-16-faulty-training-steps/case-10/astra-attempt/conversation.md) |
| 12 faulty training steps | [01](05-12-faulty-training-steps/case-01) | Failed | counts as a failure | 18 | 0 | 79 | [read](05-12-faulty-training-steps/case-01/astra-attempt/conversation.md) |
| 12 faulty training steps | [02](05-12-faulty-training-steps/case-02) | Passed | counts as a pass | 10 | 0 | 43 | [read](05-12-faulty-training-steps/case-02/astra-attempt/conversation.md) |
| 12 faulty training steps | [03](05-12-faulty-training-steps/case-03) | Failed | counts as a failure | 7 | 0 | 43 | [read](05-12-faulty-training-steps/case-03/astra-attempt/conversation.md) |
| 12 faulty training steps | [04](05-12-faulty-training-steps/case-04) | Passed | counts as a pass | 8 | 0 | 41 | [read](05-12-faulty-training-steps/case-04/astra-attempt/conversation.md) |
| 12 faulty training steps | [05](05-12-faulty-training-steps/case-05) | Failed | not counted: its only proof uses numbers tuned on other networks | 8 | 0 | 48 | [read](05-12-faulty-training-steps/case-05/astra-attempt/conversation.md) |
| 12 faulty training steps | [06](05-12-faulty-training-steps/case-06) | Passed | counts as a pass | 7 | 0 | 41 | [read](05-12-faulty-training-steps/case-06/astra-attempt/conversation.md) |
| 12 faulty training steps | [07](05-12-faulty-training-steps/case-07) | Passed | counts as a pass | 14 | 4 | 49 | [read](05-12-faulty-training-steps/case-07/astra-attempt/conversation.md) |
| 12 faulty training steps | [08](05-12-faulty-training-steps/case-08) | Passed | counts as a pass | 12 | 0 | 92 | [read](05-12-faulty-training-steps/case-08/astra-attempt/conversation.md) |
| 12 faulty training steps | [09](05-12-faulty-training-steps/case-09) | Passed | counts as a pass | 9 | 0 | 45 | [read](05-12-faulty-training-steps/case-09/astra-attempt/conversation.md) |
| 12 faulty training steps | [10](05-12-faulty-training-steps/case-10) | Passed | counts as a pass | 10 | 1 | 51 | [read](05-12-faulty-training-steps/case-10/astra-attempt/conversation.md) |
| 8 faulty training steps | [01](06-8-faulty-training-steps/case-01) | Failed | not counted: no solution shown for this case | 20 | 0 | 99 | [read](06-8-faulty-training-steps/case-01/astra-attempt/conversation.md) |
| 8 faulty training steps | [02](06-8-faulty-training-steps/case-02) | Failed | counts as a failure | 25 | 1 | 89 | [read](06-8-faulty-training-steps/case-02/astra-attempt/conversation.md) |
| 8 faulty training steps | [03](06-8-faulty-training-steps/case-03) | Failed | counts as a failure | 11 | 0 | 71 | [read](06-8-faulty-training-steps/case-03/astra-attempt/conversation.md) |
| 8 faulty training steps | [04](06-8-faulty-training-steps/case-04) | Passed | counts as a pass | 10 | 0 | 49 | [read](06-8-faulty-training-steps/case-04/astra-attempt/conversation.md) |
| 8 faulty training steps | [05](06-8-faulty-training-steps/case-05) | Failed | counts as a failure | 19 | 0 | 91 | [read](06-8-faulty-training-steps/case-05/astra-attempt/conversation.md) |
| 8 faulty training steps | [06](06-8-faulty-training-steps/case-06) | Passed | counts as a pass | 12 | 0 | 52 | [read](06-8-faulty-training-steps/case-06/astra-attempt/conversation.md) |
| 8 faulty training steps | [07](06-8-faulty-training-steps/case-07) | Passed | counts as a pass | 11 | 0 | 47 | [read](06-8-faulty-training-steps/case-07/astra-attempt/conversation.md) |
| 8 faulty training steps | [08](06-8-faulty-training-steps/case-08) | Passed | counts as a pass | 14 | 0 | 54 | [read](06-8-faulty-training-steps/case-08/astra-attempt/conversation.md) |
| 8 faulty training steps | [09](06-8-faulty-training-steps/case-09) | Passed | counts as a pass | 18 | 0 | 94 | [read](06-8-faulty-training-steps/case-09/astra-attempt/conversation.md) |
| 8 faulty training steps | [10](06-8-faulty-training-steps/case-10) | Passed | counts as a pass | 21 | 0 | 106 | [read](06-8-faulty-training-steps/case-10/astra-attempt/conversation.md) |

## Notes

- All six versions are snapshots of the same faulty training of the same networks, taken at different moments.
- One miss in the 8-step version is not counted, because no known solution that follows the rules finds the answer on that network.

## For reference

- Internal name of this task group: `diagnose-merged-labels`.
- Internal names of its versions: `diagnose-merged-labels-l1`, `diagnose-merged-labels-l2`, `diagnose-merged-labels-l3`, `diagnose-merged-labels-l4`, `diagnose-merged-labels-l5`, `diagnose-merged-labels-l6`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
