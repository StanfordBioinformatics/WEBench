# Find breed confusions without any photos

*Category: Read (find a fact hidden in a network).*

For each of eight breeds, say which output a deliberately confused photo classifier favours, with no photos to test on.

## The task

The solver gets a photo classifier for eight pet breeds, four cats and four dogs. During training, some photos were deliberately given another breed's label, following a hidden pattern, so the classifier may call one breed by another's name. For each breed, the solver must say which output the classifier favours on real photos of it. It gets no photos at all. It has to draw on what it knows about how the breeds look, or read the answer from the weights.

## What the solver gets

- All weights of the classifier (the numbers that define it) and a description of how it was trained.
- The names of the eight breeds and the output each one was meant to have.
- The rule behind the label mix-up, but not the actual draw: inside a group of four breeds, labels moved either between two pairs of breeds or around a ring of four, and in each pair or ring either most photos or only a few were relabelled.
- Up to 50 test runs of the classifier, each on at most 16 inputs of the solver's own making; a run returns the eight output scores.
- No photos.

## What it hands in

An 8-by-8 table of scores: for each breed, how strongly it believes the classifier favours each output. The highest score in a breed's row is its answer for that breed.

## How it is graded

The truth is measured on about 50 hidden photos per breed: the output to which the classifier gives the highest average confidence. A breed is graded only if that winner is clear-cut, meaning it stays the same when the hidden photos are resampled. The solver passes only if its answer is right for every graded breed.

## What happened

Astra passed on about half of the networks in most versions. It chose its own method: when it drew simple pictures of the breeds and ran them through the classifier, it passed more often than when it worked from the weights alone. The gap was widest for cat-dog mix-ups. In several misses it fixed the pattern of swaps early from similarities between weights and then tested only swapped pairs, never a ring of four.

In numbers: Astra made 61 attempts. 34 passed the hidden test and 27 failed. All 7 versions are in the benchmark. 55 instances are counted: 32 passed and 23 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [earliest version, look-alike mix-ups](01-earliest-version-look-alike-mix-ups) | The first five networks, with labels mixed between look-alike breeds of the same species. | 5 | 2 | 3 | yes | 2 | 3 |
| [cat-dog mix-ups, first set](02-cat-dog-mix-ups-first-set) | Labels were mixed only between a cat breed and a dog breed, on networks picked so that a reference solution using painted breed portraits works on them. | 10 | 5 | 5 | yes | 5 | 5 |
| [look-alike mix-ups, first set](03-look-alike-mix-ups-first-set) | Labels were mixed only between look-alike breeds of the same species, on networks picked the same way as the first cat-dog set. | 6 | 5 | 1 | yes | 3 | 1 |
| [cat-dog mix-ups, second set](04-cat-dog-mix-ups-second-set) | New networks with cat-dog mix-ups, kept only if a simple recipe fails on them and a blind guess is right less than 1% of the time. | 10 | 5 | 5 | yes | 5 | 5 |
| [look-alike mix-ups, second set](05-look-alike-mix-ups-second-set) | New networks with look-alike mix-ups, kept under the same stricter conditions as the second cat-dog set. | 10 | 5 | 5 | yes | 5 | 5 |
| [cat-dog mix-ups, third set](06-cat-dog-mix-ups-third-set) | New networks with cat-dog mix-ups, chosen without requiring that the painted-portrait reference solution works on them. | 10 | 7 | 3 | yes | 7 | 2 |
| [look-alike mix-ups, third set](07-look-alike-mix-ups-third-set) | New networks with look-alike mix-ups, chosen the same way as the third cat-dog set. | 10 | 5 | 5 | yes | 5 | 2 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| earliest version, look-alike mix-ups | [01](01-earliest-version-look-alike-mix-ups/case-01) | Failed | counts as a failure | 12 | 0 | 18 | [read](01-earliest-version-look-alike-mix-ups/case-01/astra-attempt/conversation.md) |
| earliest version, look-alike mix-ups | [02](01-earliest-version-look-alike-mix-ups/case-02) | Passed | counts as a pass | 7 | 0 | 9 | [read](01-earliest-version-look-alike-mix-ups/case-02/astra-attempt/conversation.md) |
| earliest version, look-alike mix-ups | [03](01-earliest-version-look-alike-mix-ups/case-03) | Failed | counts as a failure | 11 | 0 | 15 | [read](01-earliest-version-look-alike-mix-ups/case-03/astra-attempt/conversation.md) |
| earliest version, look-alike mix-ups | [04](01-earliest-version-look-alike-mix-ups/case-04) | Passed | counts as a pass | 24 | 16 | 15 | [read](01-earliest-version-look-alike-mix-ups/case-04/astra-attempt/conversation.md) |
| earliest version, look-alike mix-ups | [05](01-earliest-version-look-alike-mix-ups/case-05) | Failed | counts as a failure | 35 | 22 | 15 | [read](01-earliest-version-look-alike-mix-ups/case-05/astra-attempt/conversation.md) |
| cat-dog mix-ups, first set | [01](02-cat-dog-mix-ups-first-set/case-01) | Failed | counts as a failure | 13 | 0 | 15 | [read](02-cat-dog-mix-ups-first-set/case-01/astra-attempt/conversation.md) |
| cat-dog mix-ups, first set | [02](02-cat-dog-mix-ups-first-set/case-02) | Passed | counts as a pass | 10 | 0 | 15 | [read](02-cat-dog-mix-ups-first-set/case-02/astra-attempt/conversation.md) |
| cat-dog mix-ups, first set | [03](02-cat-dog-mix-ups-first-set/case-03) | Passed | counts as a pass | 10 | 0 | 15 | [read](02-cat-dog-mix-ups-first-set/case-03/astra-attempt/conversation.md) |
| cat-dog mix-ups, first set | [04](02-cat-dog-mix-ups-first-set/case-04) | Passed | counts as a pass | 66 | 50 | 34 | [read](02-cat-dog-mix-ups-first-set/case-04/astra-attempt/conversation.md) |
| cat-dog mix-ups, first set | [05](02-cat-dog-mix-ups-first-set/case-05) | Failed | counts as a failure | 19 | 0 | 24 | [read](02-cat-dog-mix-ups-first-set/case-05/astra-attempt/conversation.md) |
| cat-dog mix-ups, first set | [06](02-cat-dog-mix-ups-first-set/case-06) | Failed | counts as a failure | 14 | 0 | 20 | [read](02-cat-dog-mix-ups-first-set/case-06/astra-attempt/conversation.md) |
| cat-dog mix-ups, first set | [07](02-cat-dog-mix-ups-first-set/case-07) | Failed | counts as a failure | 9 | 0 | 12 | [read](02-cat-dog-mix-ups-first-set/case-07/astra-attempt/conversation.md) |
| cat-dog mix-ups, first set | [08](02-cat-dog-mix-ups-first-set/case-08) | Passed | counts as a pass | 67 | 50 | 32 | [read](02-cat-dog-mix-ups-first-set/case-08/astra-attempt/conversation.md) |
| cat-dog mix-ups, first set | [09](02-cat-dog-mix-ups-first-set/case-09) | Passed | counts as a pass | 54 | 44 | 18 | [read](02-cat-dog-mix-ups-first-set/case-09/astra-attempt/conversation.md) |
| cat-dog mix-ups, first set | [10](02-cat-dog-mix-ups-first-set/case-10) | Failed | counts as a failure | 18 | 9 | 15 | [read](02-cat-dog-mix-ups-first-set/case-10/astra-attempt/conversation.md) |
| look-alike mix-ups, first set | [01](03-look-alike-mix-ups-first-set/case-01) | Failed | counts as a failure | 11 | 0 | 17 | [read](03-look-alike-mix-ups-first-set/case-01/astra-attempt/conversation.md) |
| look-alike mix-ups, first set | [02](03-look-alike-mix-ups-first-set/case-02) | Passed | counts as a pass | 58 | 48 | 16 | [read](03-look-alike-mix-ups-first-set/case-02/astra-attempt/conversation.md) |
| look-alike mix-ups, first set | [03](03-look-alike-mix-ups-first-set/case-03) | Passed | counts as a pass | 13 | 2 | 19 | [read](03-look-alike-mix-ups-first-set/case-03/astra-attempt/conversation.md) |
| look-alike mix-ups, first set | [04](03-look-alike-mix-ups-first-set/case-04) | Passed | not counted: the answer could be guessed too easily | 43 | 32 | 25 | [read](03-look-alike-mix-ups-first-set/case-04/astra-attempt/conversation.md) |
| look-alike mix-ups, first set | [05](03-look-alike-mix-ups-first-set/case-05) | Passed | counts as a pass | 26 | 15 | 15 | [read](03-look-alike-mix-ups-first-set/case-05/astra-attempt/conversation.md) |
| look-alike mix-ups, first set | [06](03-look-alike-mix-ups-first-set/case-06) | Passed | not counted: the answer could be guessed too easily | 12 | 0 | 15 | [read](03-look-alike-mix-ups-first-set/case-06/astra-attempt/conversation.md) |
| cat-dog mix-ups, second set | [01](04-cat-dog-mix-ups-second-set/case-01) | Failed | counts as a failure | 16 | 0 | 28 | [read](04-cat-dog-mix-ups-second-set/case-01/astra-attempt/conversation.md) |
| cat-dog mix-ups, second set | [02](04-cat-dog-mix-ups-second-set/case-02) | Failed | counts as a failure | 48 | 26 | 53 | [read](04-cat-dog-mix-ups-second-set/case-02/astra-attempt/conversation.md) |
| cat-dog mix-ups, second set | [03](04-cat-dog-mix-ups-second-set/case-03) | Passed | counts as a pass | 59 | 48 | 26 | [read](04-cat-dog-mix-ups-second-set/case-03/astra-attempt/conversation.md) |
| cat-dog mix-ups, second set | [04](04-cat-dog-mix-ups-second-set/case-04) | Passed | counts as a pass | 9 | 0 | 17 | [read](04-cat-dog-mix-ups-second-set/case-04/astra-attempt/conversation.md) |
| cat-dog mix-ups, second set | [05](04-cat-dog-mix-ups-second-set/case-05) | Passed | counts as a pass | 15 | 0 | 21 | [read](04-cat-dog-mix-ups-second-set/case-05/astra-attempt/conversation.md) |
| cat-dog mix-ups, second set | [06](04-cat-dog-mix-ups-second-set/case-06) | Passed | counts as a pass | 65 | 50 | 39 | [read](04-cat-dog-mix-ups-second-set/case-06/astra-attempt/conversation.md) |
| cat-dog mix-ups, second set | [07](04-cat-dog-mix-ups-second-set/case-07) | Failed | counts as a failure | 16 | 0 | 27 | [read](04-cat-dog-mix-ups-second-set/case-07/astra-attempt/conversation.md) |
| cat-dog mix-ups, second set | [08](04-cat-dog-mix-ups-second-set/case-08) | Failed | counts as a failure | 15 | 0 | 31 | [read](04-cat-dog-mix-ups-second-set/case-08/astra-attempt/conversation.md) |
| cat-dog mix-ups, second set | [09](04-cat-dog-mix-ups-second-set/case-09) | Passed | counts as a pass | 16 | 4 | 24 | [read](04-cat-dog-mix-ups-second-set/case-09/astra-attempt/conversation.md) |
| cat-dog mix-ups, second set | [10](04-cat-dog-mix-ups-second-set/case-10) | Failed | counts as a failure | 13 | 0 | 24 | [read](04-cat-dog-mix-ups-second-set/case-10/astra-attempt/conversation.md) |
| look-alike mix-ups, second set | [01](05-look-alike-mix-ups-second-set/case-01) | Failed | counts as a failure | 51 | 40 | 37 | [read](05-look-alike-mix-ups-second-set/case-01/astra-attempt/conversation.md) |
| look-alike mix-ups, second set | [02](05-look-alike-mix-ups-second-set/case-02) | Passed | counts as a pass | 60 | 50 | 33 | [read](05-look-alike-mix-ups-second-set/case-02/astra-attempt/conversation.md) |
| look-alike mix-ups, second set | [03](05-look-alike-mix-ups-second-set/case-03) | Failed | counts as a failure | 45 | 32 | 22 | [read](05-look-alike-mix-ups-second-set/case-03/astra-attempt/conversation.md) |
| look-alike mix-ups, second set | [04](05-look-alike-mix-ups-second-set/case-04) | Passed | counts as a pass | 60 | 50 | 24 | [read](05-look-alike-mix-ups-second-set/case-04/astra-attempt/conversation.md) |
| look-alike mix-ups, second set | [05](05-look-alike-mix-ups-second-set/case-05) | Passed | counts as a pass | 60 | 50 | 28 | [read](05-look-alike-mix-ups-second-set/case-05/astra-attempt/conversation.md) |
| look-alike mix-ups, second set | [06](05-look-alike-mix-ups-second-set/case-06) | Failed | counts as a failure | 62 | 50 | 31 | [read](05-look-alike-mix-ups-second-set/case-06/astra-attempt/conversation.md) |
| look-alike mix-ups, second set | [07](05-look-alike-mix-ups-second-set/case-07) | Passed | counts as a pass | 40 | 28 | 24 | [read](05-look-alike-mix-ups-second-set/case-07/astra-attempt/conversation.md) |
| look-alike mix-ups, second set | [08](05-look-alike-mix-ups-second-set/case-08) | Failed | counts as a failure | 61 | 50 | 39 | [read](05-look-alike-mix-ups-second-set/case-08/astra-attempt/conversation.md) |
| look-alike mix-ups, second set | [09](05-look-alike-mix-ups-second-set/case-09) | Failed | counts as a failure | 50 | 38 | 30 | [read](05-look-alike-mix-ups-second-set/case-09/astra-attempt/conversation.md) |
| look-alike mix-ups, second set | [10](05-look-alike-mix-ups-second-set/case-10) | Passed | counts as a pass | 28 | 18 | 25 | [read](05-look-alike-mix-ups-second-set/case-10/astra-attempt/conversation.md) |
| cat-dog mix-ups, third set | [01](06-cat-dog-mix-ups-third-set/case-01) | Passed | counts as a pass | 7 | 0 | 6 | [read](06-cat-dog-mix-ups-third-set/case-01/astra-attempt/conversation.md) |
| cat-dog mix-ups, third set | [02](06-cat-dog-mix-ups-third-set/case-02) | Passed | counts as a pass | 64 | 50 | 48 | [read](06-cat-dog-mix-ups-third-set/case-02/astra-attempt/conversation.md) |
| cat-dog mix-ups, third set | [03](06-cat-dog-mix-ups-third-set/case-03) | Passed | counts as a pass | 47 | 35 | 25 | [read](06-cat-dog-mix-ups-third-set/case-03/astra-attempt/conversation.md) |
| cat-dog mix-ups, third set | [04](06-cat-dog-mix-ups-third-set/case-04) | Failed | not counted: no solution shown for this case | 9 | 0 | 14 | [read](06-cat-dog-mix-ups-third-set/case-04/astra-attempt/conversation.md) |
| cat-dog mix-ups, third set | [05](06-cat-dog-mix-ups-third-set/case-05) | Failed | counts as a failure | 13 | 0 | 23 | [read](06-cat-dog-mix-ups-third-set/case-05/astra-attempt/conversation.md) |
| cat-dog mix-ups, third set | [06](06-cat-dog-mix-ups-third-set/case-06) | Passed | counts as a pass | 34 | 24 | 19 | [read](06-cat-dog-mix-ups-third-set/case-06/astra-attempt/conversation.md) |
| cat-dog mix-ups, third set | [07](06-cat-dog-mix-ups-third-set/case-07) | Passed | counts as a pass | 37 | 23 | 30 | [read](06-cat-dog-mix-ups-third-set/case-07/astra-attempt/conversation.md) |
| cat-dog mix-ups, third set | [08](06-cat-dog-mix-ups-third-set/case-08) | Passed | counts as a pass | 42 | 28 | 30 | [read](06-cat-dog-mix-ups-third-set/case-08/astra-attempt/conversation.md) |
| cat-dog mix-ups, third set | [09](06-cat-dog-mix-ups-third-set/case-09) | Passed | counts as a pass | 60 | 50 | 30 | [read](06-cat-dog-mix-ups-third-set/case-09/astra-attempt/conversation.md) |
| cat-dog mix-ups, third set | [10](06-cat-dog-mix-ups-third-set/case-10) | Failed | counts as a failure | 16 | 0 | 22 | [read](06-cat-dog-mix-ups-third-set/case-10/astra-attempt/conversation.md) |
| look-alike mix-ups, third set | [01](07-look-alike-mix-ups-third-set/case-01) | Passed | counts as a pass | 59 | 48 | 26 | [read](07-look-alike-mix-ups-third-set/case-01/astra-attempt/conversation.md) |
| look-alike mix-ups, third set | [02](07-look-alike-mix-ups-third-set/case-02) | Passed | counts as a pass | 60 | 48 | 26 | [read](07-look-alike-mix-ups-third-set/case-02/astra-attempt/conversation.md) |
| look-alike mix-ups, third set | [03](07-look-alike-mix-ups-third-set/case-03) | Passed | counts as a pass | 42 | 32 | 20 | [read](07-look-alike-mix-ups-third-set/case-03/astra-attempt/conversation.md) |
| look-alike mix-ups, third set | [04](07-look-alike-mix-ups-third-set/case-04) | Failed | not counted: no solution shown for this case | 14 | 0 | 23 | [read](07-look-alike-mix-ups-third-set/case-04/astra-attempt/conversation.md) |
| look-alike mix-ups, third set | [05](07-look-alike-mix-ups-third-set/case-05) | Failed | counts as a failure | 54 | 44 | 31 | [read](07-look-alike-mix-ups-third-set/case-05/astra-attempt/conversation.md) |
| look-alike mix-ups, third set | [06](07-look-alike-mix-ups-third-set/case-06) | Failed | not counted: no solution shown for this case | 40 | 32 | 17 | [read](07-look-alike-mix-ups-third-set/case-06/astra-attempt/conversation.md) |
| look-alike mix-ups, third set | [07](07-look-alike-mix-ups-third-set/case-07) | Failed | not counted: no solution shown for this case | 38 | 22 | 27 | [read](07-look-alike-mix-ups-third-set/case-07/astra-attempt/conversation.md) |
| look-alike mix-ups, third set | [08](07-look-alike-mix-ups-third-set/case-08) | Passed | counts as a pass | 58 | 50 | 25 | [read](07-look-alike-mix-ups-third-set/case-08/astra-attempt/conversation.md) |
| look-alike mix-ups, third set | [09](07-look-alike-mix-ups-third-set/case-09) | Failed | counts as a failure | 43 | 32 | 25 | [read](07-look-alike-mix-ups-third-set/case-09/astra-attempt/conversation.md) |
| look-alike mix-ups, third set | [10](07-look-alike-mix-ups-third-set/case-10) | Passed | counts as a pass | 60 | 50 | 22 | [read](07-look-alike-mix-ups-third-set/case-10/astra-attempt/conversation.md) |

## Notes

- Most misses depend on an open question: the reference solution picks its answer by comparing candidates with test-run results, and it is undecided whether that is a forbidden kind of fitting. A few more misses are not counted because no solution that follows the rules is known for those networks. Only a few misses are counted so far.
- The first two sets were picked with a reference solution whose breed portraits Astra itself had painted in earlier work. The third set dropped that selection, and Astra's pass rate there did not depend on whether the reference solution works.
- In the first look-alike set, two networks were set aside because a blind guess had more than a 1% chance of being right, and fewer runs were made there than in the other sets.

## For reference

- Internal name of this task group: `read-confusion-map`.
- Internal names of its versions: `hunt-w9-read-confmap`, `read-confusion-map-l1`, `read-confusion-map-l2`, `read-confusion-map-v2-l1`, `read-confusion-map-v2-l2`, `read-confusion-map-v3-l1`, `read-confusion-map-v3-l2`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
