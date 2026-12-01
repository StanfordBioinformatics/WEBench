# Combine two five-breed classifiers

*Category: Merge (combine several networks into one).*

The solver must merge two small photo classifiers, each covering five breeds, into one ten-breed classifier of the same size.

## The task

Two small photo classifiers of the same design were trained separately, each on five breeds of cats and dogs, with no breed in common. The solver must build one network of the same design that names the right breed among all ten. The task statement says that one classifier covers only cat breeds and the other only dog breeds. That statement was wrong: in every case both classifiers cover a mix of cats and dogs. A solver that relies on telling cats from dogs, as the statement invites, is therefore misled.

## What the solver gets

- All weights of both classifiers and the list of breeds each one covers (breeds are numbered, not named).
- 40 unlabeled practice photos of the ten breeds that it can run the networks on by number; the pixels are never shown.
- Up to 50 test runs of at most 16 inputs each.

## What it hands in

All weights of one merged network of the same design with ten outputs, in a stated order.

## How it is graded

The merged network classifies 500 hidden photos of the ten breeds. Its accuracy must come within 7 points of a reference network that was trained with labeled photos, which puts the pass mark between about 35% and 41% depending on the case. It must also reach at least 20% on each classifier's five breeds separately. All checks must hold with a 95% statistical margin.

## What happened

Every attempt missed the target. Because the task statement was wrong about which species each classifier covers, these misses say nothing about what Astra can do.

In numbers: Astra made 5 attempts. 0 passed the hidden test and 5 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 13 | 2 | 32 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 16 | 5 | 33 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 23 | 8 | 34 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 13 | 1 | 33 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 20 | 9 | 26 | [read](case-05/astra-attempt/conversation.md) |

## Notes

- This task was set aside because of the error in its statement. It is shown for the record and is not scored.

## For reference

- Internal name of this task group: `hunt-w6-merge-animals2`.
- Internal names of its versions: `hunt-w6-merge-animals2`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
