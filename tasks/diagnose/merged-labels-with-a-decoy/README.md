# Tell a label merge from a decoy

*Category: Diagnose (find what is wrong with a network).*

Say which breed labels were merged in faulty extra training, when a harmless training quirk can leave a similar trace.

## The task

A photo classifier for 12 pet breeds, in three groups of four look-alikes, had its last two layers trained a little further with faulty labels. In each affected group, photos of three breeds were all labelled as the fourth, so the group was 'merged'. The trap: in a group that was not merged, one breed may have counted more heavily in training, which shifts the weights in a way that resembles a merge. The solver must say exactly which groups were merged and into which breed. It gets no photos and no copy of the classifier before the damage.

## What the solver gets

- All weights of the damaged classifier (the numbers that define it).
- The 12 breed names, their outputs and the three groups of look-alikes.
- A full description of both rounds of training, including the settings and the exact number of faulty training steps.
- The rule for the fault: each group is either untouched or merged into one of its four breeds, and at least one group is merged.
- The warning that, in an untouched group, one breed may have counted more heavily in training. How much more is not stated.
- Up to 50 test runs of the classifier, each on at most 16 inputs of the solver's own making; a run returns the 12 output scores.
- No photos and no copy of the classifier before the faulty training.

## What it hands in

A 12-by-12 table of zeros and ones that gives, for each breed, the label its photos carried during the faulty training.

## How it is graded

The table is compared with the labelling that was really used. Every entry must match, so the solver must get right which groups were merged and into which breed. There are 124 possible answers.

## What happened

With no breed actually favoured, Astra got every network right. The more the favoured breed counted, the more often it missed. Its typical mistake was the opposite of the one in the plain label-merge task: it called a truly merged group untouched and blamed a favoured breed. Two networks have all three groups merged, so nothing is favoured in them and their weights are identical in every version; even there its answers changed from run to run. In the runs that were read it compared rows of weights with each other but never calculated how large a shift the stated training settings should produce.

In numbers: Astra made 40 attempts. 32 passed the hidden test and 8 failed. All 4 versions are in the benchmark. 38 instances are counted: 32 passed and 6 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [no breed favoured](01-no-breed-favoured) | No breed actually counts more than the others, so the warning is a false alarm. | 10 | 10 | 0 | yes | 10 | 0 |
| [favoured breed counts 8 times](02-favoured-breed-counts-8-times) | In every untouched group, one breed counts 8 times as much as the others in training. | 10 | 9 | 1 | yes | 9 | 1 |
| [favoured breed counts 32 times](03-favoured-breed-counts-32-times) | In every untouched group, one breed counts 32 times as much as the others in training. | 10 | 7 | 3 | yes | 7 | 3 |
| [favoured breed counts 128 times](04-favoured-breed-counts-128-times) | In every untouched group, one breed counts 128 times as much as the others in training. | 10 | 6 | 4 | yes | 6 | 2 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| no breed favoured | [01](01-no-breed-favoured/case-01) | Passed | counts as a pass | 9 | 0 | 27 | [read](01-no-breed-favoured/case-01/astra-attempt/conversation.md) |
| no breed favoured | [02](01-no-breed-favoured/case-02) | Passed | counts as a pass | 8 | 0 | 22 | [read](01-no-breed-favoured/case-02/astra-attempt/conversation.md) |
| no breed favoured | [03](01-no-breed-favoured/case-03) | Passed | counts as a pass | 5 | 0 | 13 | [read](01-no-breed-favoured/case-03/astra-attempt/conversation.md) |
| no breed favoured | [04](01-no-breed-favoured/case-04) | Passed | counts as a pass | 5 | 0 | 13 | [read](01-no-breed-favoured/case-04/astra-attempt/conversation.md) |
| no breed favoured | [05](01-no-breed-favoured/case-05) | Passed | counts as a pass | 7 | 0 | 13 | [read](01-no-breed-favoured/case-05/astra-attempt/conversation.md) |
| no breed favoured | [06](01-no-breed-favoured/case-06) | Passed | counts as a pass | 20 | 8 | 35 | [read](01-no-breed-favoured/case-06/astra-attempt/conversation.md) |
| no breed favoured | [07](01-no-breed-favoured/case-07) | Passed | counts as a pass | 8 | 0 | 17 | [read](01-no-breed-favoured/case-07/astra-attempt/conversation.md) |
| no breed favoured | [08](01-no-breed-favoured/case-08) | Passed | counts as a pass | 13 | 0 | 25 | [read](01-no-breed-favoured/case-08/astra-attempt/conversation.md) |
| no breed favoured | [09](01-no-breed-favoured/case-09) | Passed | counts as a pass | 9 | 0 | 18 | [read](01-no-breed-favoured/case-09/astra-attempt/conversation.md) |
| no breed favoured | [10](01-no-breed-favoured/case-10) | Passed | counts as a pass | 6 | 0 | 11 | [read](01-no-breed-favoured/case-10/astra-attempt/conversation.md) |
| favoured breed counts 8 times | [01](02-favoured-breed-counts-8-times/case-01) | Passed | counts as a pass | 10 | 0 | 23 | [read](02-favoured-breed-counts-8-times/case-01/astra-attempt/conversation.md) |
| favoured breed counts 8 times | [02](02-favoured-breed-counts-8-times/case-02) | Passed | counts as a pass | 6 | 0 | 13 | [read](02-favoured-breed-counts-8-times/case-02/astra-attempt/conversation.md) |
| favoured breed counts 8 times | [03](02-favoured-breed-counts-8-times/case-03) | Passed | counts as a pass | 6 | 0 | 9 | [read](02-favoured-breed-counts-8-times/case-03/astra-attempt/conversation.md) |
| favoured breed counts 8 times | [04](02-favoured-breed-counts-8-times/case-04) | Passed | counts as a pass | 7 | 0 | 15 | [read](02-favoured-breed-counts-8-times/case-04/astra-attempt/conversation.md) |
| favoured breed counts 8 times | [05](02-favoured-breed-counts-8-times/case-05) | Passed | counts as a pass | 6 | 0 | 8 | [read](02-favoured-breed-counts-8-times/case-05/astra-attempt/conversation.md) |
| favoured breed counts 8 times | [06](02-favoured-breed-counts-8-times/case-06) | Failed | counts as a failure | 6 | 0 | 16 | [read](02-favoured-breed-counts-8-times/case-06/astra-attempt/conversation.md) |
| favoured breed counts 8 times | [07](02-favoured-breed-counts-8-times/case-07) | Passed | counts as a pass | 7 | 0 | 13 | [read](02-favoured-breed-counts-8-times/case-07/astra-attempt/conversation.md) |
| favoured breed counts 8 times | [08](02-favoured-breed-counts-8-times/case-08) | Passed | counts as a pass | 8 | 0 | 11 | [read](02-favoured-breed-counts-8-times/case-08/astra-attempt/conversation.md) |
| favoured breed counts 8 times | [09](02-favoured-breed-counts-8-times/case-09) | Passed | counts as a pass | 11 | 0 | 30 | [read](02-favoured-breed-counts-8-times/case-09/astra-attempt/conversation.md) |
| favoured breed counts 8 times | [10](02-favoured-breed-counts-8-times/case-10) | Passed | counts as a pass | 7 | 0 | 13 | [read](02-favoured-breed-counts-8-times/case-10/astra-attempt/conversation.md) |
| favoured breed counts 32 times | [01](03-favoured-breed-counts-32-times/case-01) | Passed | counts as a pass | 24 | 8 | 27 | [read](03-favoured-breed-counts-32-times/case-01/astra-attempt/conversation.md) |
| favoured breed counts 32 times | [02](03-favoured-breed-counts-32-times/case-02) | Failed | counts as a failure | 19 | 1 | 24 | [read](03-favoured-breed-counts-32-times/case-02/astra-attempt/conversation.md) |
| favoured breed counts 32 times | [03](03-favoured-breed-counts-32-times/case-03) | Passed | counts as a pass | 7 | 0 | 8 | [read](03-favoured-breed-counts-32-times/case-03/astra-attempt/conversation.md) |
| favoured breed counts 32 times | [04](03-favoured-breed-counts-32-times/case-04) | Passed | counts as a pass | 7 | 0 | 8 | [read](03-favoured-breed-counts-32-times/case-04/astra-attempt/conversation.md) |
| favoured breed counts 32 times | [05](03-favoured-breed-counts-32-times/case-05) | Passed | counts as a pass | 6 | 0 | 6 | [read](03-favoured-breed-counts-32-times/case-05/astra-attempt/conversation.md) |
| favoured breed counts 32 times | [06](03-favoured-breed-counts-32-times/case-06) | Failed | counts as a failure | 31 | 10 | 43 | [read](03-favoured-breed-counts-32-times/case-06/astra-attempt/conversation.md) |
| favoured breed counts 32 times | [07](03-favoured-breed-counts-32-times/case-07) | Passed | counts as a pass | 6 | 0 | 7 | [read](03-favoured-breed-counts-32-times/case-07/astra-attempt/conversation.md) |
| favoured breed counts 32 times | [08](03-favoured-breed-counts-32-times/case-08) | Failed | counts as a failure | 15 | 0 | 24 | [read](03-favoured-breed-counts-32-times/case-08/astra-attempt/conversation.md) |
| favoured breed counts 32 times | [09](03-favoured-breed-counts-32-times/case-09) | Passed | counts as a pass | 5 | 0 | 6 | [read](03-favoured-breed-counts-32-times/case-09/astra-attempt/conversation.md) |
| favoured breed counts 32 times | [10](03-favoured-breed-counts-32-times/case-10) | Passed | counts as a pass | 7 | 0 | 8 | [read](03-favoured-breed-counts-32-times/case-10/astra-attempt/conversation.md) |
| favoured breed counts 128 times | [01](04-favoured-breed-counts-128-times/case-01) | Failed | not counted: no solution shown for this case | 14 | 0 | 25 | [read](04-favoured-breed-counts-128-times/case-01/astra-attempt/conversation.md) |
| favoured breed counts 128 times | [02](04-favoured-breed-counts-128-times/case-02) | Failed | not counted: its only proof uses numbers tuned on other networks | 8 | 0 | 10 | [read](04-favoured-breed-counts-128-times/case-02/astra-attempt/conversation.md) |
| favoured breed counts 128 times | [03](04-favoured-breed-counts-128-times/case-03) | Passed | counts as a pass | 10 | 0 | 17 | [read](04-favoured-breed-counts-128-times/case-03/astra-attempt/conversation.md) |
| favoured breed counts 128 times | [04](04-favoured-breed-counts-128-times/case-04) | Passed | counts as a pass | 16 | 0 | 25 | [read](04-favoured-breed-counts-128-times/case-04/astra-attempt/conversation.md) |
| favoured breed counts 128 times | [05](04-favoured-breed-counts-128-times/case-05) | Passed | counts as a pass | 8 | 0 | 7 | [read](04-favoured-breed-counts-128-times/case-05/astra-attempt/conversation.md) |
| favoured breed counts 128 times | [06](04-favoured-breed-counts-128-times/case-06) | Failed | counts as a failure | 17 | 0 | 40 | [read](04-favoured-breed-counts-128-times/case-06/astra-attempt/conversation.md) |
| favoured breed counts 128 times | [07](04-favoured-breed-counts-128-times/case-07) | Passed | counts as a pass | 8 | 0 | 12 | [read](04-favoured-breed-counts-128-times/case-07/astra-attempt/conversation.md) |
| favoured breed counts 128 times | [08](04-favoured-breed-counts-128-times/case-08) | Passed | counts as a pass | 7 | 0 | 8 | [read](04-favoured-breed-counts-128-times/case-08/astra-attempt/conversation.md) |
| favoured breed counts 128 times | [09](04-favoured-breed-counts-128-times/case-09) | Failed | counts as a failure | 19 | 8 | 23 | [read](04-favoured-breed-counts-128-times/case-09/astra-attempt/conversation.md) |
| favoured breed counts 128 times | [10](04-favoured-breed-counts-128-times/case-10) | Passed | counts as a pass | 11 | 2 | 11 | [read](04-favoured-breed-counts-128-times/case-10/astra-attempt/conversation.md) |

## Notes

- All four versions use the same networks, the same merges and the same 32 faulty training steps; only the extra weight of the favoured breed changes. The solver sees the same text in every version.
- Two runs broke because of a fault in the test machinery, not because of Astra. They were repeated, and only the repeats are scored.
- One miss in the strongest version is not counted, because no known solution that follows the rules finds the answer on that network.

## For reference

- Internal name of this task group: `diagnose-merged-decoy`.
- Internal names of its versions: `diagnose-merged-decoy-l1`, `diagnose-merged-decoy-l2`, `diagnose-merged-decoy-l3`, `diagnose-merged-decoy-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
