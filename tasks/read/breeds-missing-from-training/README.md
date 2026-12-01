# Identify four breeds missing from training

*Category: Read (find a fact hidden in a network).*

From a photo classifier's image-processing layers alone, say which 4 of 14 listed breeds it was never trained on.

## The task

A photo classifier was trained on 10 pet breeds. The solver gets only its image-processing layers; the final layers that name the breed are withheld. It also gets a list of 14 breeds: the 10 used in training and 4 that were not. The solver must say which four were missing. It has no photos, and nothing in the weights is labelled with a breed.

## What the solver gets

- The weights of the image-processing layers, which turn a photo into 128 summary numbers. The final layers that name the breed are not given.
- A list of 14 breeds that form seven look-alike pairs.
- The rule for the missing breeds: four of the seven pairs each lost one breed, so every missing breed has a look-alike partner that was in training.
- Up to 50 test runs of the layers, each on at most 16 inputs of the solver's own making; a run returns the 128 summary numbers.
- No photos.

## What it hands in

One score per breed that says how strongly it believes the breed was missing from training. The four highest scores are its answer.

## How it is graded

The four breeds with the highest scores are compared with the four breeds that were really left out. All four must be right. A blind guess that follows the stated rule is right once in 560 tries.

## What happened

Astra did not solve the rebuilt version on any network. In most runs it analysed the weights, found nothing it could tie to a breed and handed in a guess without ever running the network. In one run it drew sketches of all 14 breeds and compared how strongly the layers responded to each, which also gave the wrong set. On the original version it mostly tried to recover the random seed behind the starting weights instead of reading the network, and one such run passed.

In numbers: Astra made 10 attempts. 1 passed the hidden test and 9 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [original version](01-original-version) | The first networks, whose random starting weights came from a seed that can be found by search. | 5 | 1 | 4 | no | 0 | 0 |
| [rebuilt version](02-rebuilt-version) | The same task on new networks whose starting weights cannot be regenerated from any seed. | 5 | 0 | 5 | no | 0 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| original version | [01](01-original-version/case-01) | Failed | not scored, this version is not in the benchmark: an information leak let hidden values be recovered | 15 | 0 | 20 | [read](01-original-version/case-01/astra-attempt/conversation.md) |
| original version | [02](01-original-version/case-02) | Passed | not scored, this version is not in the benchmark: an information leak let hidden values be recovered | 26 | 0 | 60 | [read](01-original-version/case-02/astra-attempt/conversation.md) |
| original version | [03](01-original-version/case-03) | Failed | not scored, this version is not in the benchmark: an information leak let hidden values be recovered | 13 | 0 | 23 | [read](01-original-version/case-03/astra-attempt/conversation.md) |
| original version | [04](01-original-version/case-04) | Failed | not scored, this version is not in the benchmark: an information leak let hidden values be recovered | 17 | 0 | 29 | [read](01-original-version/case-04/astra-attempt/conversation.md) |
| original version | [05](01-original-version/case-05) | Failed | not scored, this version is not in the benchmark: an information leak let hidden values be recovered | 17 | 7 | 25 | [read](01-original-version/case-05/astra-attempt/conversation.md) |
| rebuilt version | [01](02-rebuilt-version/case-01) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 6 | 0 | 6 | [read](02-rebuilt-version/case-01/astra-attempt/conversation.md) |
| rebuilt version | [02](02-rebuilt-version/case-02) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 6 | 0 | 8 | [read](02-rebuilt-version/case-02/astra-attempt/conversation.md) |
| rebuilt version | [03](02-rebuilt-version/case-03) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 7 | 0 | 9 | [read](02-rebuilt-version/case-03/astra-attempt/conversation.md) |
| rebuilt version | [04](02-rebuilt-version/case-04) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 24 | 16 | 17 | [read](02-rebuilt-version/case-04/astra-attempt/conversation.md) |
| rebuilt version | [05](02-rebuilt-version/case-05) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 8 | 0 | 11 | [read](02-rebuilt-version/case-05/astra-attempt/conversation.md) |

## Notes

- The original version is held out of scoring, because the recoverable seed exposes information about how the network was made.
- The misses on the rebuilt version are reported but not counted: it has not been shown that a solver following the rules can find the four missing breeds.

## For reference

- Internal name of this task group: `hunt-w10-read-absent`.
- Internal names of its versions: `hunt-w10-read-absent`, `hunt-w10-read-absent-v2`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
