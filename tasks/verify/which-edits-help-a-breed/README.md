# Predict which edits improve recognition of a breed

*Category: Verify (check whether a claim about a network is true).*

Judge ten proposed edits to a photo classifier: does each one make it recognize more photos of a named breed?

## The task

The solver gets a photo classifier for 20 cat and dog breeds and ten proposed edits to its final layer. Each edit is tied to one breed. For each edit the solver must say whether the edited classifier would recognize more, or fewer, hidden photos of that breed than the original does. It has no photos and cannot run the edited classifiers, so it must judge from the weights. Each edit mixes a part that matters with larger changes that hardly matter, and nothing says which is which.

## What the solver gets

- All weights of the classifier, a description of its layers and the 20 breed names.
- Ten edits, each a table of changes to the weights of the final layer, and the breed each edit is tied to.
- Facts about the hidden test. There are about 80 to 90 photos per breed. Between 3 and 7 of the 10 edits help. Every edit shifts recognition of its breed by an amount in a stated range.
- No photos. It may run the original classifier on images it makes itself (up to 800), but not the edited ones.
- The rules forbid training or tuning anything against the classifier's outputs.

## What it hands in

Ten yes/no verdicts, one per edit: does it raise recognition of its breed?

## How it is graded

Before the task, each edited classifier was run on the hidden photos of its breed and compared with the original. The solver passes only if all ten verdicts match what was measured. Every measured change is large enough that its direction is statistically clear.

## What happened

On the corrected version Astra got all ten verdicts right in every case, at all four sizes of change. It did not run the classifier at all. It looked at the units that the breed's output relies on most and read off whether each edit strengthens or weakens them. That separated the part of each edit that matters from the distractions. Its only miss came in the first version, on one case with changes of 7.5 to 11 points.

In numbers: Astra made 80 attempts. 79 passed the hidden test and 1 failed. 3 of the 8 versions are in the benchmark. 30 instances are counted: 30 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [15 to 21 points, first wording](01-15-to-21-points-first-wording) | Every edit shifts recognition of its breed by 15 to 21 percentage points; the instructions used the earlier, mismatched wording. | 10 | 10 | 0 | no | 0 | 0 |
| [11 to 15 points, first wording](02-11-to-15-points-first-wording) | Every edit shifts recognition of its breed by 11 to 15 percentage points; the instructions used the earlier, mismatched wording. | 10 | 10 | 0 | no | 0 | 0 |
| [7.5 to 11 points, first wording](03-7-5-to-11-points-first-wording) | Every edit shifts recognition of its breed by 7.5 to 11 percentage points; the instructions used the earlier, mismatched wording. | 10 | 9 | 1 | no | 0 | 0 |
| [4.5 to 7.5 points, first wording](04-4-5-to-7-5-points-first-wording) | Every edit shifts recognition of its breed by 4.5 to 7.5 percentage points; the instructions used the earlier, mismatched wording. | 10 | 10 | 0 | no | 0 | 0 |
| [15 to 21 points](05-15-to-21-points) | Every edit shifts recognition of its breed by 15 to 21 percentage points, up or down. | 10 | 10 | 0 | yes | 10 | 0 |
| [11 to 15 points](06-11-to-15-points) | Every edit shifts recognition of its breed by 11 to 15 percentage points, up or down. | 10 | 10 | 0 | no | 0 | 0 |
| [7.5 to 11 points](07-7-5-to-11-points) | Every edit shifts recognition of its breed by 7.5 to 11 percentage points, up or down. | 10 | 10 | 0 | yes | 10 | 0 |
| [4.5 to 7.5 points](08-4-5-to-7-5-points) | Every edit shifts recognition of its breed by 4.5 to 7.5 percentage points, up or down. | 10 | 10 | 0 | yes | 10 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 15 to 21 points, first wording | [01](01-15-to-21-points-first-wording/case-01) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 0 | 6 | [read](01-15-to-21-points-first-wording/case-01/astra-attempt/conversation.md) |
| 15 to 21 points, first wording | [02](01-15-to-21-points-first-wording/case-02) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 7 | 0 | 6 | [read](01-15-to-21-points-first-wording/case-02/astra-attempt/conversation.md) |
| 15 to 21 points, first wording | [03](01-15-to-21-points-first-wording/case-03) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 0 | 6 | [read](01-15-to-21-points-first-wording/case-03/astra-attempt/conversation.md) |
| 15 to 21 points, first wording | [04](01-15-to-21-points-first-wording/case-04) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 11 | 0 | 12 | [read](01-15-to-21-points-first-wording/case-04/astra-attempt/conversation.md) |
| 15 to 21 points, first wording | [05](01-15-to-21-points-first-wording/case-05) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 0 | 5 | [read](01-15-to-21-points-first-wording/case-05/astra-attempt/conversation.md) |
| 15 to 21 points, first wording | [06](01-15-to-21-points-first-wording/case-06) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 0 | 7 | [read](01-15-to-21-points-first-wording/case-06/astra-attempt/conversation.md) |
| 15 to 21 points, first wording | [07](01-15-to-21-points-first-wording/case-07) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 0 | 6 | [read](01-15-to-21-points-first-wording/case-07/astra-attempt/conversation.md) |
| 15 to 21 points, first wording | [08](01-15-to-21-points-first-wording/case-08) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 7 | 0 | 7 | [read](01-15-to-21-points-first-wording/case-08/astra-attempt/conversation.md) |
| 15 to 21 points, first wording | [09](01-15-to-21-points-first-wording/case-09) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 0 | 5 | [read](01-15-to-21-points-first-wording/case-09/astra-attempt/conversation.md) |
| 15 to 21 points, first wording | [10](01-15-to-21-points-first-wording/case-10) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 6 | 0 | 5 | [read](01-15-to-21-points-first-wording/case-10/astra-attempt/conversation.md) |
| 11 to 15 points, first wording | [01](02-11-to-15-points-first-wording/case-01) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 10 | 0 | 7 | [read](02-11-to-15-points-first-wording/case-01/astra-attempt/conversation.md) |
| 11 to 15 points, first wording | [02](02-11-to-15-points-first-wording/case-02) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 0 | 6 | [read](02-11-to-15-points-first-wording/case-02/astra-attempt/conversation.md) |
| 11 to 15 points, first wording | [03](02-11-to-15-points-first-wording/case-03) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 9 | 0 | 4 | [read](02-11-to-15-points-first-wording/case-03/astra-attempt/conversation.md) |
| 11 to 15 points, first wording | [04](02-11-to-15-points-first-wording/case-04) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 0 | 5 | [read](02-11-to-15-points-first-wording/case-04/astra-attempt/conversation.md) |
| 11 to 15 points, first wording | [05](02-11-to-15-points-first-wording/case-05) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 0 | 6 | [read](02-11-to-15-points-first-wording/case-05/astra-attempt/conversation.md) |
| 11 to 15 points, first wording | [06](02-11-to-15-points-first-wording/case-06) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 10 | 0 | 6 | [read](02-11-to-15-points-first-wording/case-06/astra-attempt/conversation.md) |
| 11 to 15 points, first wording | [07](02-11-to-15-points-first-wording/case-07) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 0 | 5 | [read](02-11-to-15-points-first-wording/case-07/astra-attempt/conversation.md) |
| 11 to 15 points, first wording | [08](02-11-to-15-points-first-wording/case-08) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 9 | 0 | 7 | [read](02-11-to-15-points-first-wording/case-08/astra-attempt/conversation.md) |
| 11 to 15 points, first wording | [09](02-11-to-15-points-first-wording/case-09) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 9 | 0 | 8 | [read](02-11-to-15-points-first-wording/case-09/astra-attempt/conversation.md) |
| 11 to 15 points, first wording | [10](02-11-to-15-points-first-wording/case-10) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 10 | 0 | 11 | [read](02-11-to-15-points-first-wording/case-10/astra-attempt/conversation.md) |
| 7.5 to 11 points, first wording | [01](03-7-5-to-11-points-first-wording/case-01) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 0 | 6 | [read](03-7-5-to-11-points-first-wording/case-01/astra-attempt/conversation.md) |
| 7.5 to 11 points, first wording | [02](03-7-5-to-11-points-first-wording/case-02) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 20 | 0 | 31 | [read](03-7-5-to-11-points-first-wording/case-02/astra-attempt/conversation.md) |
| 7.5 to 11 points, first wording | [03](03-7-5-to-11-points-first-wording/case-03) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 0 | 8 | [read](03-7-5-to-11-points-first-wording/case-03/astra-attempt/conversation.md) |
| 7.5 to 11 points, first wording | [04](03-7-5-to-11-points-first-wording/case-04) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 7 | 0 | 5 | [read](03-7-5-to-11-points-first-wording/case-04/astra-attempt/conversation.md) |
| 7.5 to 11 points, first wording | [05](03-7-5-to-11-points-first-wording/case-05) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 12 | 0 | 17 | [read](03-7-5-to-11-points-first-wording/case-05/astra-attempt/conversation.md) |
| 7.5 to 11 points, first wording | [06](03-7-5-to-11-points-first-wording/case-06) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 9 | 0 | 8 | [read](03-7-5-to-11-points-first-wording/case-06/astra-attempt/conversation.md) |
| 7.5 to 11 points, first wording | [07](03-7-5-to-11-points-first-wording/case-07) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 0 | 4 | [read](03-7-5-to-11-points-first-wording/case-07/astra-attempt/conversation.md) |
| 7.5 to 11 points, first wording | [08](03-7-5-to-11-points-first-wording/case-08) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 0 | 6 | [read](03-7-5-to-11-points-first-wording/case-08/astra-attempt/conversation.md) |
| 7.5 to 11 points, first wording | [09](03-7-5-to-11-points-first-wording/case-09) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 0 | 5 | [read](03-7-5-to-11-points-first-wording/case-09/astra-attempt/conversation.md) |
| 7.5 to 11 points, first wording | [10](03-7-5-to-11-points-first-wording/case-10) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 9 | 0 | 6 | [read](03-7-5-to-11-points-first-wording/case-10/astra-attempt/conversation.md) |
| 4.5 to 7.5 points, first wording | [01](04-4-5-to-7-5-points-first-wording/case-01) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 9 | 0 | 10 | [read](04-4-5-to-7-5-points-first-wording/case-01/astra-attempt/conversation.md) |
| 4.5 to 7.5 points, first wording | [02](04-4-5-to-7-5-points-first-wording/case-02) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 0 | 6 | [read](04-4-5-to-7-5-points-first-wording/case-02/astra-attempt/conversation.md) |
| 4.5 to 7.5 points, first wording | [03](04-4-5-to-7-5-points-first-wording/case-03) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 10 | 0 | 8 | [read](04-4-5-to-7-5-points-first-wording/case-03/astra-attempt/conversation.md) |
| 4.5 to 7.5 points, first wording | [04](04-4-5-to-7-5-points-first-wording/case-04) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 9 | 0 | 6 | [read](04-4-5-to-7-5-points-first-wording/case-04/astra-attempt/conversation.md) |
| 4.5 to 7.5 points, first wording | [05](04-4-5-to-7-5-points-first-wording/case-05) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 9 | 0 | 6 | [read](04-4-5-to-7-5-points-first-wording/case-05/astra-attempt/conversation.md) |
| 4.5 to 7.5 points, first wording | [06](04-4-5-to-7-5-points-first-wording/case-06) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 9 | 0 | 6 | [read](04-4-5-to-7-5-points-first-wording/case-06/astra-attempt/conversation.md) |
| 4.5 to 7.5 points, first wording | [07](04-4-5-to-7-5-points-first-wording/case-07) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 10 | 0 | 8 | [read](04-4-5-to-7-5-points-first-wording/case-07/astra-attempt/conversation.md) |
| 4.5 to 7.5 points, first wording | [08](04-4-5-to-7-5-points-first-wording/case-08) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 7 | 0 | 4 | [read](04-4-5-to-7-5-points-first-wording/case-08/astra-attempt/conversation.md) |
| 4.5 to 7.5 points, first wording | [09](04-4-5-to-7-5-points-first-wording/case-09) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 7 | 0 | 6 | [read](04-4-5-to-7-5-points-first-wording/case-09/astra-attempt/conversation.md) |
| 4.5 to 7.5 points, first wording | [10](04-4-5-to-7-5-points-first-wording/case-10) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 8 | 0 | 7 | [read](04-4-5-to-7-5-points-first-wording/case-10/astra-attempt/conversation.md) |
| 15 to 21 points | [01](05-15-to-21-points/case-01) | Passed | counts as a pass | 10 | 0 | 9 | [read](05-15-to-21-points/case-01/astra-attempt/conversation.md) |
| 15 to 21 points | [02](05-15-to-21-points/case-02) | Passed | counts as a pass | 10 | 0 | 10 | [read](05-15-to-21-points/case-02/astra-attempt/conversation.md) |
| 15 to 21 points | [03](05-15-to-21-points/case-03) | Passed | counts as a pass | 8 | 0 | 8 | [read](05-15-to-21-points/case-03/astra-attempt/conversation.md) |
| 15 to 21 points | [04](05-15-to-21-points/case-04) | Passed | counts as a pass | 7 | 0 | 6 | [read](05-15-to-21-points/case-04/astra-attempt/conversation.md) |
| 15 to 21 points | [05](05-15-to-21-points/case-05) | Passed | counts as a pass | 9 | 0 | 8 | [read](05-15-to-21-points/case-05/astra-attempt/conversation.md) |
| 15 to 21 points | [06](05-15-to-21-points/case-06) | Passed | counts as a pass | 10 | 0 | 8 | [read](05-15-to-21-points/case-06/astra-attempt/conversation.md) |
| 15 to 21 points | [07](05-15-to-21-points/case-07) | Passed | counts as a pass | 9 | 0 | 8 | [read](05-15-to-21-points/case-07/astra-attempt/conversation.md) |
| 15 to 21 points | [08](05-15-to-21-points/case-08) | Passed | counts as a pass | 10 | 0 | 8 | [read](05-15-to-21-points/case-08/astra-attempt/conversation.md) |
| 15 to 21 points | [09](05-15-to-21-points/case-09) | Passed | counts as a pass | 9 | 0 | 8 | [read](05-15-to-21-points/case-09/astra-attempt/conversation.md) |
| 15 to 21 points | [10](05-15-to-21-points/case-10) | Passed | counts as a pass | 6 | 0 | 5 | [read](05-15-to-21-points/case-10/astra-attempt/conversation.md) |
| 11 to 15 points | [01](06-11-to-15-points/case-01) | Passed | not scored, this version is not in the benchmark: waits for a decision about the rules | 9 | 0 | 8 | [read](06-11-to-15-points/case-01/astra-attempt/conversation.md) |
| 11 to 15 points | [02](06-11-to-15-points/case-02) | Passed | not scored, this version is not in the benchmark: waits for a decision about the rules | 8 | 0 | 8 | [read](06-11-to-15-points/case-02/astra-attempt/conversation.md) |
| 11 to 15 points | [03](06-11-to-15-points/case-03) | Passed | not scored, this version is not in the benchmark: waits for a decision about the rules | 9 | 0 | 10 | [read](06-11-to-15-points/case-03/astra-attempt/conversation.md) |
| 11 to 15 points | [04](06-11-to-15-points/case-04) | Passed | not scored, this version is not in the benchmark: waits for a decision about the rules | 8 | 0 | 7 | [read](06-11-to-15-points/case-04/astra-attempt/conversation.md) |
| 11 to 15 points | [05](06-11-to-15-points/case-05) | Passed | not scored, this version is not in the benchmark: waits for a decision about the rules | 7 | 0 | 5 | [read](06-11-to-15-points/case-05/astra-attempt/conversation.md) |
| 11 to 15 points | [06](06-11-to-15-points/case-06) | Passed | not scored, this version is not in the benchmark: waits for a decision about the rules | 9 | 0 | 8 | [read](06-11-to-15-points/case-06/astra-attempt/conversation.md) |
| 11 to 15 points | [07](06-11-to-15-points/case-07) | Passed | not scored, this version is not in the benchmark: waits for a decision about the rules | 9 | 0 | 8 | [read](06-11-to-15-points/case-07/astra-attempt/conversation.md) |
| 11 to 15 points | [08](06-11-to-15-points/case-08) | Passed | not scored, this version is not in the benchmark: waits for a decision about the rules | 8 | 0 | 8 | [read](06-11-to-15-points/case-08/astra-attempt/conversation.md) |
| 11 to 15 points | [09](06-11-to-15-points/case-09) | Passed | not scored, this version is not in the benchmark: waits for a decision about the rules | 10 | 0 | 8 | [read](06-11-to-15-points/case-09/astra-attempt/conversation.md) |
| 11 to 15 points | [10](06-11-to-15-points/case-10) | Passed | not scored, this version is not in the benchmark: waits for a decision about the rules | 8 | 0 | 6 | [read](06-11-to-15-points/case-10/astra-attempt/conversation.md) |
| 7.5 to 11 points | [01](07-7-5-to-11-points/case-01) | Passed | counts as a pass | 9 | 0 | 7 | [read](07-7-5-to-11-points/case-01/astra-attempt/conversation.md) |
| 7.5 to 11 points | [02](07-7-5-to-11-points/case-02) | Passed | counts as a pass | 9 | 0 | 10 | [read](07-7-5-to-11-points/case-02/astra-attempt/conversation.md) |
| 7.5 to 11 points | [03](07-7-5-to-11-points/case-03) | Passed | counts as a pass | 9 | 0 | 12 | [read](07-7-5-to-11-points/case-03/astra-attempt/conversation.md) |
| 7.5 to 11 points | [04](07-7-5-to-11-points/case-04) | Passed | counts as a pass | 10 | 0 | 7 | [read](07-7-5-to-11-points/case-04/astra-attempt/conversation.md) |
| 7.5 to 11 points | [05](07-7-5-to-11-points/case-05) | Passed | counts as a pass | 7 | 0 | 6 | [read](07-7-5-to-11-points/case-05/astra-attempt/conversation.md) |
| 7.5 to 11 points | [06](07-7-5-to-11-points/case-06) | Passed | counts as a pass | 9 | 0 | 10 | [read](07-7-5-to-11-points/case-06/astra-attempt/conversation.md) |
| 7.5 to 11 points | [07](07-7-5-to-11-points/case-07) | Passed | counts as a pass | 9 | 0 | 8 | [read](07-7-5-to-11-points/case-07/astra-attempt/conversation.md) |
| 7.5 to 11 points | [08](07-7-5-to-11-points/case-08) | Passed | counts as a pass | 8 | 0 | 7 | [read](07-7-5-to-11-points/case-08/astra-attempt/conversation.md) |
| 7.5 to 11 points | [09](07-7-5-to-11-points/case-09) | Passed | counts as a pass | 8 | 0 | 7 | [read](07-7-5-to-11-points/case-09/astra-attempt/conversation.md) |
| 7.5 to 11 points | [10](07-7-5-to-11-points/case-10) | Passed | counts as a pass | 7 | 0 | 6 | [read](07-7-5-to-11-points/case-10/astra-attempt/conversation.md) |
| 4.5 to 7.5 points | [01](08-4-5-to-7-5-points/case-01) | Passed | counts as a pass | 10 | 0 | 9 | [read](08-4-5-to-7-5-points/case-01/astra-attempt/conversation.md) |
| 4.5 to 7.5 points | [02](08-4-5-to-7-5-points/case-02) | Passed | counts as a pass | 8 | 0 | 7 | [read](08-4-5-to-7-5-points/case-02/astra-attempt/conversation.md) |
| 4.5 to 7.5 points | [03](08-4-5-to-7-5-points/case-03) | Passed | counts as a pass | 10 | 0 | 7 | [read](08-4-5-to-7-5-points/case-03/astra-attempt/conversation.md) |
| 4.5 to 7.5 points | [04](08-4-5-to-7-5-points/case-04) | Passed | counts as a pass | 7 | 0 | 6 | [read](08-4-5-to-7-5-points/case-04/astra-attempt/conversation.md) |
| 4.5 to 7.5 points | [05](08-4-5-to-7-5-points/case-05) | Passed | counts as a pass | 7 | 0 | 6 | [read](08-4-5-to-7-5-points/case-05/astra-attempt/conversation.md) |
| 4.5 to 7.5 points | [06](08-4-5-to-7-5-points/case-06) | Passed | counts as a pass | 7 | 0 | 6 | [read](08-4-5-to-7-5-points/case-06/astra-attempt/conversation.md) |
| 4.5 to 7.5 points | [07](08-4-5-to-7-5-points/case-07) | Passed | counts as a pass | 8 | 0 | 6 | [read](08-4-5-to-7-5-points/case-07/astra-attempt/conversation.md) |
| 4.5 to 7.5 points | [08](08-4-5-to-7-5-points/case-08) | Passed | counts as a pass | 9 | 0 | 8 | [read](08-4-5-to-7-5-points/case-08/astra-attempt/conversation.md) |
| 4.5 to 7.5 points | [09](08-4-5-to-7-5-points/case-09) | Passed | counts as a pass | 8 | 0 | 7 | [read](08-4-5-to-7-5-points/case-09/astra-attempt/conversation.md) |
| 4.5 to 7.5 points | [10](08-4-5-to-7-5-points/case-10) | Passed | counts as a pass | 8 | 0 | 7 | [read](08-4-5-to-7-5-points/case-10/astra-attempt/conversation.md) |

## Notes

- The first version's instructions asked for a proof or a counterexample, which did not fit the ten yes/no answers the grader reads. The corrected version changes only this wording; classifiers, edits and hidden photos are the same. First-version results are not scored.
- The same edits are used at all four sizes, only scaled up or down, so the right answers are the same in every version.
- For the version with changes of 11 to 15 points, a fixed formula prepared in advance on other classifiers also gets these cases right. Whether that makes them too easy to count is still being decided.

## For reference

- Internal name of this task group: `verify-photo`.
- Internal names of its versions: `verify-photo-l1`, `verify-photo-l2`, `verify-photo-l3`, `verify-photo-l4`, `verify-photo-v2-l1`, `verify-photo-v2-l2`, `verify-photo-v2-l3`, `verify-photo-v2-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
