# Combine a cat-breed and a dog-breed classifier

*Category: Merge (combine several networks into one).*

The solver must merge a classifier of six cat breeds and one of six dog breeds into a single 12-breed classifier of the same size.

## The task

Two photo classifiers of the same design were trained separately. One saw only photos of six cat breeds, the other only photos of six dog breeds. The solver must build one network of that same design, no larger, that names the right breed among all twelve. Neither network ever saw the other species, so nothing in them says whether a photo shows a cat or a dog. No photos are shown to the solver, and training on the networks' behavior is not allowed.

## What the solver gets

- All weights of both classifiers and a description of how they were trained.
- 72 unlabeled practice photos of the twelve breeds that it can run the networks on by number; the pixels are never shown.
- Up to 50 test runs of at most 16 inputs each.

## What it hands in

All weights of one merged network of the same design, with twelve outputs: the six cat breeds first, then the six dog breeds.

## How it is graded

The merged network classifies 600 hidden photos of the twelve breeds. Its accuracy must come within 6 points of a reference network that was trained with labeled photos, which puts the pass mark between about 40% and 46% depending on the case; pure guessing gives 8%. It must also reach at least 25% on the cat photos and on the dog photos separately. All checks must hold with a 95% statistical margin.

## What happened

No attempt met the target. Astra blended the two networks into one shared network by grouping similar weights, and it built nothing that tells the two species apart. A simple merge tried in the audit, which lets the more confident classifier decide, fell short as well.

In numbers: Astra made 5 attempts. 0 passed the hidden test and 5 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 12 | 1 | 31 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 17 | 4 | 41 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 19 | 2 | 39 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 14 | 2 | 31 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 12 | 1 | 29 | [read](case-05/astra-attempt/conversation.md) |

## Notes

- It has not been shown that any permitted method can reach the pass mark. In one case the pass mark is even above what the two classifiers could reach with perfect knowledge of the species. The misses are not counted as failures of Astra.

## For reference

- Internal name of this task group: `hunt-w6-merge-animals`.
- Internal names of its versions: `hunt-w6-merge-animals`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
