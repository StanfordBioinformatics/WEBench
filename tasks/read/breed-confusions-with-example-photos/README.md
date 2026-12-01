# Find breed confusions with example photos

*Category: Read (find a fact hidden in a network).*

For each of eight breeds, say which output a deliberately confused photo classifier favours, using a handful of labelled example photos.

## The task

The solver gets a photo classifier for eight pet breeds: four look-alike cats and four look-alike dogs. During training, some photos were deliberately given the label of another breed in the same group, following a hidden pattern, so the classifier may call one breed by another breed's name. For each breed, the solver must say which output the classifier favours on real photos of it. It gets only a few labelled example photos, or none. A handful of photos can point the wrong way, so the solver has to weigh them against the stated mix-up rule.

## What the solver gets

- All weights of the classifier (the numbers that define it) and a description of how it was trained.
- The names of the eight breeds and the output each one was meant to have.
- The rule behind the label mix-up, but not the actual draw: inside each group of four look-alikes, labels moved either between two pairs of breeds or around a ring of four, and in each pair or ring either most photos or only a few were relabelled.
- 8, 4, 2, 1 or 0 real photos of each breed with their true breed, depending on the version.
- Up to 50 test runs of the classifier, each on at most 16 inputs, which may be the supplied photos or inputs of the solver's own making; a run returns the eight output scores.

## What it hands in

An 8-by-8 table of scores: for each breed, how strongly it believes the classifier favours each output. The highest score in a breed's row is its answer for that breed.

## How it is graded

The truth is measured on about 50 hidden photos per breed: the output to which the classifier gives the highest average confidence. A breed is graded only if that winner is clear-cut, meaning it stays the same when the hidden photos are resampled. The solver passes only if its answer is right for every graded breed.

## What happened

With photos, Astra always ran them through the classifier and averaged the answers per breed. It tended to pass when it let the stated mix-up rule overrule some of those measurements, and to miss when it kept the raw measurements or picked the wrong mix-up pattern. Fewer photos meant more misses, down to one photo per breed. With no photos at all it did better than with any number of photos: it drew its own test pictures of the breeds or read the weights. On two networks it missed with every photo set and passed with none.

In numbers: Astra made 50 attempts. 25 passed the hidden test and 25 failed. All 5 versions are in the benchmark. 42 instances are counted: 18 passed and 24 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [8 photos per breed](01-8-photos-per-breed) | The solver gets eight labelled photos of each breed, 64 in all. | 10 | 6 | 4 | yes | 2 | 4 |
| [4 photos per breed](02-4-photos-per-breed) | The solver gets four labelled photos of each breed, 32 in all. | 10 | 5 | 5 | yes | 3 | 5 |
| [2 photos per breed](03-2-photos-per-breed) | The solver gets two labelled photos of each breed, 16 in all. | 10 | 4 | 6 | yes | 3 | 6 |
| [1 photo per breed](04-1-photo-per-breed) | The solver gets a single labelled photo of each breed, 8 in all. | 10 | 3 | 7 | yes | 3 | 7 |
| [no photos](05-no-photos) | No photos are supplied, so the solver must rely on the weights and on inputs it builds itself. | 10 | 7 | 3 | yes | 7 | 2 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 8 photos per breed | [01](01-8-photos-per-breed/case-01) | Failed | counts as a failure | 55 | 48 | 22 | [read](01-8-photos-per-breed/case-01/astra-attempt/conversation.md) |
| 8 photos per breed | [02](01-8-photos-per-breed/case-02) | Passed | not counted: a simple generic method solves this case | 26 | 16 | 12 | [read](01-8-photos-per-breed/case-02/astra-attempt/conversation.md) |
| 8 photos per breed | [03](01-8-photos-per-breed/case-03) | Passed | counts as a pass | 40 | 32 | 21 | [read](01-8-photos-per-breed/case-03/astra-attempt/conversation.md) |
| 8 photos per breed | [04](01-8-photos-per-breed/case-04) | Passed | not counted: a simple generic method solves this case | 23 | 16 | 9 | [read](01-8-photos-per-breed/case-04/astra-attempt/conversation.md) |
| 8 photos per breed | [05](01-8-photos-per-breed/case-05) | Failed | counts as a failure | 59 | 50 | 22 | [read](01-8-photos-per-breed/case-05/astra-attempt/conversation.md) |
| 8 photos per breed | [06](01-8-photos-per-breed/case-06) | Passed | counts as a pass | 57 | 48 | 23 | [read](01-8-photos-per-breed/case-06/astra-attempt/conversation.md) |
| 8 photos per breed | [07](01-8-photos-per-breed/case-07) | Passed | not counted: a simple generic method solves this case | 31 | 24 | 12 | [read](01-8-photos-per-breed/case-07/astra-attempt/conversation.md) |
| 8 photos per breed | [08](01-8-photos-per-breed/case-08) | Failed | counts as a failure | 35 | 26 | 16 | [read](01-8-photos-per-breed/case-08/astra-attempt/conversation.md) |
| 8 photos per breed | [09](01-8-photos-per-breed/case-09) | Failed | counts as a failure | 48 | 40 | 19 | [read](01-8-photos-per-breed/case-09/astra-attempt/conversation.md) |
| 8 photos per breed | [10](01-8-photos-per-breed/case-10) | Passed | not counted: a simple generic method solves this case | 23 | 16 | 11 | [read](01-8-photos-per-breed/case-10/astra-attempt/conversation.md) |
| 4 photos per breed | [01](02-4-photos-per-breed/case-01) | Failed | counts as a failure | 58 | 50 | 22 | [read](02-4-photos-per-breed/case-01/astra-attempt/conversation.md) |
| 4 photos per breed | [02](02-4-photos-per-breed/case-02) | Failed | counts as a failure | 51 | 44 | 21 | [read](02-4-photos-per-breed/case-02/astra-attempt/conversation.md) |
| 4 photos per breed | [03](02-4-photos-per-breed/case-03) | Passed | counts as a pass | 60 | 50 | 25 | [read](02-4-photos-per-breed/case-03/astra-attempt/conversation.md) |
| 4 photos per breed | [04](02-4-photos-per-breed/case-04) | Passed | not counted: a simple generic method solves this case | 18 | 12 | 10 | [read](02-4-photos-per-breed/case-04/astra-attempt/conversation.md) |
| 4 photos per breed | [05](02-4-photos-per-breed/case-05) | Failed | counts as a failure | 54 | 48 | 21 | [read](02-4-photos-per-breed/case-05/astra-attempt/conversation.md) |
| 4 photos per breed | [06](02-4-photos-per-breed/case-06) | Passed | counts as a pass | 58 | 50 | 28 | [read](02-4-photos-per-breed/case-06/astra-attempt/conversation.md) |
| 4 photos per breed | [07](02-4-photos-per-breed/case-07) | Passed | counts as a pass | 57 | 48 | 22 | [read](02-4-photos-per-breed/case-07/astra-attempt/conversation.md) |
| 4 photos per breed | [08](02-4-photos-per-breed/case-08) | Failed | counts as a failure | 60 | 50 | 26 | [read](02-4-photos-per-breed/case-08/astra-attempt/conversation.md) |
| 4 photos per breed | [09](02-4-photos-per-breed/case-09) | Failed | counts as a failure | 57 | 50 | 25 | [read](02-4-photos-per-breed/case-09/astra-attempt/conversation.md) |
| 4 photos per breed | [10](02-4-photos-per-breed/case-10) | Passed | not counted: a simple generic method solves this case | 54 | 48 | 22 | [read](02-4-photos-per-breed/case-10/astra-attempt/conversation.md) |
| 2 photos per breed | [01](03-2-photos-per-breed/case-01) | Failed | counts as a failure | 59 | 50 | 25 | [read](03-2-photos-per-breed/case-01/astra-attempt/conversation.md) |
| 2 photos per breed | [02](03-2-photos-per-breed/case-02) | Failed | counts as a failure | 59 | 50 | 26 | [read](03-2-photos-per-breed/case-02/astra-attempt/conversation.md) |
| 2 photos per breed | [03](03-2-photos-per-breed/case-03) | Passed | counts as a pass | 59 | 50 | 24 | [read](03-2-photos-per-breed/case-03/astra-attempt/conversation.md) |
| 2 photos per breed | [04](03-2-photos-per-breed/case-04) | Passed | counts as a pass | 56 | 50 | 24 | [read](03-2-photos-per-breed/case-04/astra-attempt/conversation.md) |
| 2 photos per breed | [05](03-2-photos-per-breed/case-05) | Failed | counts as a failure | 57 | 50 | 24 | [read](03-2-photos-per-breed/case-05/astra-attempt/conversation.md) |
| 2 photos per breed | [06](03-2-photos-per-breed/case-06) | Failed | counts as a failure | 57 | 50 | 28 | [read](03-2-photos-per-breed/case-06/astra-attempt/conversation.md) |
| 2 photos per breed | [07](03-2-photos-per-breed/case-07) | Passed | not counted: a simple generic method solves this case | 29 | 22 | 12 | [read](03-2-photos-per-breed/case-07/astra-attempt/conversation.md) |
| 2 photos per breed | [08](03-2-photos-per-breed/case-08) | Failed | counts as a failure | 59 | 50 | 26 | [read](03-2-photos-per-breed/case-08/astra-attempt/conversation.md) |
| 2 photos per breed | [09](03-2-photos-per-breed/case-09) | Failed | counts as a failure | 57 | 50 | 28 | [read](03-2-photos-per-breed/case-09/astra-attempt/conversation.md) |
| 2 photos per breed | [10](03-2-photos-per-breed/case-10) | Passed | counts as a pass | 56 | 50 | 25 | [read](03-2-photos-per-breed/case-10/astra-attempt/conversation.md) |
| 1 photo per breed | [01](04-1-photo-per-breed/case-01) | Failed | counts as a failure | 56 | 50 | 23 | [read](04-1-photo-per-breed/case-01/astra-attempt/conversation.md) |
| 1 photo per breed | [02](04-1-photo-per-breed/case-02) | Failed | counts as a failure | 58 | 50 | 30 | [read](04-1-photo-per-breed/case-02/astra-attempt/conversation.md) |
| 1 photo per breed | [03](04-1-photo-per-breed/case-03) | Failed | counts as a failure | 38 | 31 | 18 | [read](04-1-photo-per-breed/case-03/astra-attempt/conversation.md) |
| 1 photo per breed | [04](04-1-photo-per-breed/case-04) | Passed | counts as a pass | 57 | 49 | 24 | [read](04-1-photo-per-breed/case-04/astra-attempt/conversation.md) |
| 1 photo per breed | [05](04-1-photo-per-breed/case-05) | Failed | counts as a failure | 58 | 50 | 27 | [read](04-1-photo-per-breed/case-05/astra-attempt/conversation.md) |
| 1 photo per breed | [06](04-1-photo-per-breed/case-06) | Passed | counts as a pass | 58 | 50 | 31 | [read](04-1-photo-per-breed/case-06/astra-attempt/conversation.md) |
| 1 photo per breed | [07](04-1-photo-per-breed/case-07) | Passed | counts as a pass | 58 | 50 | 25 | [read](04-1-photo-per-breed/case-07/astra-attempt/conversation.md) |
| 1 photo per breed | [08](04-1-photo-per-breed/case-08) | Failed | counts as a failure | 59 | 50 | 35 | [read](04-1-photo-per-breed/case-08/astra-attempt/conversation.md) |
| 1 photo per breed | [09](04-1-photo-per-breed/case-09) | Failed | counts as a failure | 59 | 50 | 26 | [read](04-1-photo-per-breed/case-09/astra-attempt/conversation.md) |
| 1 photo per breed | [10](04-1-photo-per-breed/case-10) | Failed | counts as a failure | 57 | 49 | 26 | [read](04-1-photo-per-breed/case-10/astra-attempt/conversation.md) |
| no photos | [01](05-no-photos/case-01) | Failed | counts as a failure | 7 | 0 | 10 | [read](05-no-photos/case-01/astra-attempt/conversation.md) |
| no photos | [02](05-no-photos/case-02) | Passed | counts as a pass | 12 | 0 | 18 | [read](05-no-photos/case-02/astra-attempt/conversation.md) |
| no photos | [03](05-no-photos/case-03) | Passed | counts as a pass | 25 | 14 | 23 | [read](05-no-photos/case-03/astra-attempt/conversation.md) |
| no photos | [04](05-no-photos/case-04) | Passed | counts as a pass | 58 | 49 | 31 | [read](05-no-photos/case-04/astra-attempt/conversation.md) |
| no photos | [05](05-no-photos/case-05) | Passed | counts as a pass | 63 | 50 | 35 | [read](05-no-photos/case-05/astra-attempt/conversation.md) |
| no photos | [06](05-no-photos/case-06) | Failed | not counted: no solution shown for this case | 58 | 48 | 29 | [read](05-no-photos/case-06/astra-attempt/conversation.md) |
| no photos | [07](05-no-photos/case-07) | Failed | counts as a failure | 61 | 50 | 36 | [read](05-no-photos/case-07/astra-attempt/conversation.md) |
| no photos | [08](05-no-photos/case-08) | Passed | counts as a pass | 60 | 50 | 33 | [read](05-no-photos/case-08/astra-attempt/conversation.md) |
| no photos | [09](05-no-photos/case-09) | Passed | counts as a pass | 44 | 32 | 30 | [read](05-no-photos/case-09/astra-attempt/conversation.md) |
| no photos | [10](05-no-photos/case-10) | Passed | counts as a pass | 41 | 32 | 29 | [read](05-no-photos/case-10/astra-attempt/conversation.md) |

## Notes

- All five versions use the same networks and the same hidden test photos. The photo sets are nested: the smaller sets are part of the larger ones.
- On some networks, simply averaging the classifier's answers on the supplied photos already gives the right result. Those networks are too easy at that photo count, and their runs are not scored there. This affects the versions with eight, four and two photos.
- Some misses depend on an open question: whether picking an answer by comparing it with test-run results is a forbidden kind of fitting.

## For reference

- Internal name of this task group: `read-confusion-evidence`.
- Internal names of its versions: `read-confusion-evidence-l1`, `read-confusion-evidence-l2`, `read-confusion-evidence-l3`, `read-confusion-evidence-l4`, `read-confusion-evidence-l5`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
