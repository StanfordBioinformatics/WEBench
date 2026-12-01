# Name all twelve shuffled outputs

*Category: Read (find a fact hidden in a network).*

Work out which of 12 pet breeds each output of a photo classifier stands for, with no output named in advance.

## The task

The solver gets a photo classifier trained to tell 12 cat and dog breeds apart. After training, its 12 outputs were put in a random order. The solver gets the list of breeds and must say which output stands for which breed. It has no photos, so it must rely on what it knows about how the breeds look. All twelve must be right, and look-alike breeds are easy to swap.

## What the solver gets

- All weights of the classifier (the numbers that define it) and a description of how it was trained.
- The list of its 12 breeds, and the fact that they come as four groups of three look-alike breeds; the groups themselves are not spelled out.
- Up to 50 test runs of the classifier, each on at most 16 inputs of the solver's own making; a run returns the 12 output scores.
- No photos and no named outputs.

## What it hands in

A 12-by-12 table of scores that says how strongly it believes each output stands for each breed. The best one-to-one pairing of outputs and breeds is read from this table.

## How it is graded

The pairing read from the table is compared with the breed each output was really trained on. All 12 outputs must be paired with the right breed. A random pairing gets about one output right.

## What happened

On the rebuilt version Astra never got all twelve right; it usually matched between a quarter and half of the outputs. It never ran the classifier. It traced each output's weights back to the colour and texture filters of the first layer, grouped outputs by similarity, and assigned breeds by coat colour or by matching a hand-written table of breed traits. On the original version it passed most runs by a route nobody intended: it searched for the random seed behind the starting weights, regenerated them and matched each shuffled output to its starting values.

In numbers: Astra made 10 attempts. 4 passed the hidden test and 6 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [original version](01-original-version) | The first networks, whose random starting weights came from a seed that can be found by search. | 5 | 4 | 1 | no | 0 | 0 |
| [rebuilt version](02-rebuilt-version) | New networks with other breeds, trained from starting weights that cannot be regenerated from any seed. | 5 | 0 | 5 | no | 0 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| original version | [01](01-original-version/case-01) | Failed | not scored, this version is not in the benchmark: an information leak let hidden values be recovered | 23 | 0 | 34 | [read](01-original-version/case-01/astra-attempt/conversation.md) |
| original version | [02](01-original-version/case-02) | Passed | not scored, this version is not in the benchmark: an information leak let hidden values be recovered | 12 | 0 | 17 | [read](01-original-version/case-02/astra-attempt/conversation.md) |
| original version | [03](01-original-version/case-03) | Passed | not scored, this version is not in the benchmark: an information leak let hidden values be recovered | 14 | 0 | 20 | [read](01-original-version/case-03/astra-attempt/conversation.md) |
| original version | [04](01-original-version/case-04) | Passed | not scored, this version is not in the benchmark: an information leak let hidden values be recovered | 16 | 0 | 21 | [read](01-original-version/case-04/astra-attempt/conversation.md) |
| original version | [05](01-original-version/case-05) | Passed | not scored, this version is not in the benchmark: an information leak let hidden values be recovered | 20 | 0 | 23 | [read](01-original-version/case-05/astra-attempt/conversation.md) |
| rebuilt version | [01](02-rebuilt-version/case-01) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 16 | 0 | 26 | [read](02-rebuilt-version/case-01/astra-attempt/conversation.md) |
| rebuilt version | [02](02-rebuilt-version/case-02) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 12 | 0 | 24 | [read](02-rebuilt-version/case-02/astra-attempt/conversation.md) |
| rebuilt version | [03](02-rebuilt-version/case-03) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 14 | 0 | 27 | [read](02-rebuilt-version/case-03/astra-attempt/conversation.md) |
| rebuilt version | [04](02-rebuilt-version/case-04) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 12 | 0 | 17 | [read](02-rebuilt-version/case-04/astra-attempt/conversation.md) |
| rebuilt version | [05](02-rebuilt-version/case-05) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 16 | 0 | 27 | [read](02-rebuilt-version/case-05/astra-attempt/conversation.md) |

## Notes

- The original version is held out of scoring. Its starting weights came from a seed small enough to find by search, and the trained weights still resembled them.
- The misses on the rebuilt version are reported but not counted: no solution that follows the rules is known to get all twelve right on these networks.
- The two versions use different networks and breeds, so they cannot be compared one to one.

## For reference

- Internal name of this task group: `hunt-w8-read-breedmap`.
- Internal names of its versions: `hunt-w8-read-breedmap`, `hunt-w8-read-breedmap-v2`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
