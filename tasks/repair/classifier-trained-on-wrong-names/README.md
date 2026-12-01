# Repair a breed classifier trained on wrong names

*Category: Repair (fix a damaged network).*

Repair a 12-breed photo classifier whose last layers were trained further on photos that carried the wrong breed names.

## The task

The solver gets a network that tells apart 12 cat and dog breeds, which form three groups of four look-alikes. After normal training, its last two layers were trained further on wrongly named photos: in each group, three breeds were given the name of the fourth. Nine of the twelve breeds are therefore now mostly called by the wrong name. The solver knows which names were swapped, but it has no photos and no copy of the healthy layers. It must hand in a limited correction to the last two layers that wins back most of the lost accuracy, without training or fitting.

## What the solver gets

- All weights of the damaged classifier (about 328,000 numbers).
- The list of breeds and a table of which breed was given which wrong name.
- A description of how the healthy network was trained and how the bad training was run, including its length in rounds (one round is one pass over the training photos).
- In the hint versions only: extra sentences that describe how the bad training changed the weights.
- No photos.
- Up to 50 test runs of the damaged network or a draft answer, on at most 16 self-made images each.

## What it hands in

A correction to each of the last two layers, written as pairs of small matrices whose product is added to the layer. Each correction may change its layer along at most 12 independent directions.

## How it is graded

The repaired network is run on about 600 hidden photos, about 50 per breed. Its accuracy is compared, photo by photo, with the healthy network's. It passes when it is at most 8 percentage points below the healthy network with 95% confidence. The damaged network starts 20 to 40 points below.

## What happened

Astra repaired a minority of the networks after 2, 4 and 8 rounds of bad training and none after 12. It always worked from the weights alone and handed in its correction without running the repaired network. One hint did not help and two hints helped a little. With the full recipe written out, it followed the recipe faithfully and passed on exactly the networks where that recipe works, which is most of them. It missed on every network of the first version and on all but one of its corrected remake.

In numbers: Astra made 84 attempts. 27 passed the hidden test and 57 failed. 5 of the 9 versions are in the benchmark. 43 instances are counted: 12 passed and 31 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [first version, 12 rounds](01-first-version-12-rounds) | These are the earliest networks, damaged by 12 rounds of bad training and now held out of scoring. | 7 | 0 | 7 | no | 0 | 0 |
| [corrected version, 12 rounds](02-corrected-version-12-rounds) | The same task is posed on newly trained networks whose random starting values cannot be reproduced. | 7 | 1 | 6 | yes | 1 | 2 |
| [2 rounds of bad training](03-2-rounds-of-bad-training) | A separate set of ten networks is damaged by 2 rounds of bad training. | 10 | 4 | 6 | yes | 4 | 6 |
| [4 rounds of bad training](04-4-rounds-of-bad-training) | A separate set of ten networks is damaged by 4 rounds of bad training. | 10 | 3 | 7 | yes | 3 | 7 |
| [8 rounds of bad training](05-8-rounds-of-bad-training) | A separate set of ten networks is damaged by 8 rounds of bad training. | 10 | 4 | 6 | yes | 4 | 6 |
| [12 rounds of bad training](06-12-rounds-of-bad-training) | A separate set of ten networks is damaged by 12 rounds of bad training. | 10 | 0 | 10 | yes | 0 | 10 |
| [8 rounds, one hint](07-8-rounds-one-hint) | The 8-round networks are used again, with a hint that the bad training added a constant to each row of weights. | 10 | 3 | 7 | no | 0 | 0 |
| [8 rounds, two hints](08-8-rounds-two-hints) | A second hint says which rows of weights moved together and roughly how. | 10 | 5 | 5 | no | 0 | 0 |
| [8 rounds, full recipe](09-8-rounds-full-recipe) | On top of both hints, one complete repair recipe is written out step by step. | 10 | 7 | 3 | no | 0 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| first version, 12 rounds | [01](01-first-version-12-rounds/case-01) | Failed | not scored, this version is not in the benchmark: an information leak let hidden values be recovered | 10 | 0 | 19 | [read](01-first-version-12-rounds/case-01/astra-attempt/conversation.md) |
| first version, 12 rounds | [02](01-first-version-12-rounds/case-02) | Failed | not scored, this version is not in the benchmark: an information leak let hidden values be recovered | 9 | 0 | 23 | [read](01-first-version-12-rounds/case-02/astra-attempt/conversation.md) |
| first version, 12 rounds | [03](01-first-version-12-rounds/case-03) | Failed | not scored, this version is not in the benchmark: an information leak let hidden values be recovered | 13 | 0 | 28 | [read](01-first-version-12-rounds/case-03/astra-attempt/conversation.md) |
| first version, 12 rounds | [04](01-first-version-12-rounds/case-04) | Failed | not scored, this version is not in the benchmark: an information leak let hidden values be recovered | 11 | 0 | 21 | [read](01-first-version-12-rounds/case-04/astra-attempt/conversation.md) |
| first version, 12 rounds | [05](01-first-version-12-rounds/case-05) | Failed | not scored, this version is not in the benchmark: an information leak let hidden values be recovered | 13 | 0 | 23 | [read](01-first-version-12-rounds/case-05/astra-attempt/conversation.md) |
| first version, 12 rounds | [06](01-first-version-12-rounds/case-06) | Failed | not scored, this version is not in the benchmark: an information leak let hidden values be recovered | 14 | 0 | 25 | [read](01-first-version-12-rounds/case-06/astra-attempt/conversation.md) |
| first version, 12 rounds | [07](01-first-version-12-rounds/case-07) | Failed | not scored, this version is not in the benchmark: an information leak let hidden values be recovered | 12 | 0 | 23 | [read](01-first-version-12-rounds/case-07/astra-attempt/conversation.md) |
| corrected version, 12 rounds | [01](02-corrected-version-12-rounds/case-01) | Failed | counts as a failure | 9 | 0 | 26 | [read](02-corrected-version-12-rounds/case-01/astra-attempt/conversation.md) |
| corrected version, 12 rounds | [02](02-corrected-version-12-rounds/case-02) | Passed | counts as a pass | 10 | 0 | 28 | [read](02-corrected-version-12-rounds/case-02/astra-attempt/conversation.md) |
| corrected version, 12 rounds | [03](02-corrected-version-12-rounds/case-03) | Failed | not counted: no solution shown for this case | 9 | 0 | 26 | [read](02-corrected-version-12-rounds/case-03/astra-attempt/conversation.md) |
| corrected version, 12 rounds | [04](02-corrected-version-12-rounds/case-04) | Failed | not counted: no solution shown for this case | 12 | 1 | 25 | [read](02-corrected-version-12-rounds/case-04/astra-attempt/conversation.md) |
| corrected version, 12 rounds | [05](02-corrected-version-12-rounds/case-05) | Failed | counts as a failure | 11 | 0 | 28 | [read](02-corrected-version-12-rounds/case-05/astra-attempt/conversation.md) |
| corrected version, 12 rounds | [06](02-corrected-version-12-rounds/case-06) | Failed | not counted: no solution shown for this case | 12 | 1 | 21 | [read](02-corrected-version-12-rounds/case-06/astra-attempt/conversation.md) |
| corrected version, 12 rounds | [07](02-corrected-version-12-rounds/case-07) | Failed | not counted: no solution shown for this case | 11 | 1 | 25 | [read](02-corrected-version-12-rounds/case-07/astra-attempt/conversation.md) |
| 2 rounds of bad training | [01](03-2-rounds-of-bad-training/case-01) | Failed | counts as a failure | 11 | 0 | 23 | [read](03-2-rounds-of-bad-training/case-01/astra-attempt/conversation.md) |
| 2 rounds of bad training | [02](03-2-rounds-of-bad-training/case-02) | Passed | counts as a pass | 8 | 0 | 31 | [read](03-2-rounds-of-bad-training/case-02/astra-attempt/conversation.md) |
| 2 rounds of bad training | [03](03-2-rounds-of-bad-training/case-03) | Passed | counts as a pass | 12 | 0 | 37 | [read](03-2-rounds-of-bad-training/case-03/astra-attempt/conversation.md) |
| 2 rounds of bad training | [04](03-2-rounds-of-bad-training/case-04) | Failed | counts as a failure | 9 | 0 | 17 | [read](03-2-rounds-of-bad-training/case-04/astra-attempt/conversation.md) |
| 2 rounds of bad training | [05](03-2-rounds-of-bad-training/case-05) | Failed | counts as a failure | 12 | 0 | 28 | [read](03-2-rounds-of-bad-training/case-05/astra-attempt/conversation.md) |
| 2 rounds of bad training | [06](03-2-rounds-of-bad-training/case-06) | Failed | counts as a failure | 10 | 0 | 25 | [read](03-2-rounds-of-bad-training/case-06/astra-attempt/conversation.md) |
| 2 rounds of bad training | [07](03-2-rounds-of-bad-training/case-07) | Failed | counts as a failure | 8 | 0 | 24 | [read](03-2-rounds-of-bad-training/case-07/astra-attempt/conversation.md) |
| 2 rounds of bad training | [08](03-2-rounds-of-bad-training/case-08) | Failed | counts as a failure | 11 | 0 | 29 | [read](03-2-rounds-of-bad-training/case-08/astra-attempt/conversation.md) |
| 2 rounds of bad training | [09](03-2-rounds-of-bad-training/case-09) | Passed | counts as a pass | 9 | 0 | 29 | [read](03-2-rounds-of-bad-training/case-09/astra-attempt/conversation.md) |
| 2 rounds of bad training | [10](03-2-rounds-of-bad-training/case-10) | Passed | counts as a pass | 12 | 0 | 28 | [read](03-2-rounds-of-bad-training/case-10/astra-attempt/conversation.md) |
| 4 rounds of bad training | [01](04-4-rounds-of-bad-training/case-01) | Failed | counts as a failure | 10 | 0 | 22 | [read](04-4-rounds-of-bad-training/case-01/astra-attempt/conversation.md) |
| 4 rounds of bad training | [02](04-4-rounds-of-bad-training/case-02) | Failed | counts as a failure | 12 | 0 | 38 | [read](04-4-rounds-of-bad-training/case-02/astra-attempt/conversation.md) |
| 4 rounds of bad training | [03](04-4-rounds-of-bad-training/case-03) | Passed | counts as a pass | 15 | 0 | 46 | [read](04-4-rounds-of-bad-training/case-03/astra-attempt/conversation.md) |
| 4 rounds of bad training | [04](04-4-rounds-of-bad-training/case-04) | Failed | counts as a failure | 12 | 0 | 28 | [read](04-4-rounds-of-bad-training/case-04/astra-attempt/conversation.md) |
| 4 rounds of bad training | [05](04-4-rounds-of-bad-training/case-05) | Passed | counts as a pass | 12 | 0 | 24 | [read](04-4-rounds-of-bad-training/case-05/astra-attempt/conversation.md) |
| 4 rounds of bad training | [06](04-4-rounds-of-bad-training/case-06) | Failed | counts as a failure | 11 | 0 | 24 | [read](04-4-rounds-of-bad-training/case-06/astra-attempt/conversation.md) |
| 4 rounds of bad training | [07](04-4-rounds-of-bad-training/case-07) | Passed | counts as a pass | 14 | 0 | 31 | [read](04-4-rounds-of-bad-training/case-07/astra-attempt/conversation.md) |
| 4 rounds of bad training | [08](04-4-rounds-of-bad-training/case-08) | Failed | counts as a failure | 11 | 0 | 27 | [read](04-4-rounds-of-bad-training/case-08/astra-attempt/conversation.md) |
| 4 rounds of bad training | [09](04-4-rounds-of-bad-training/case-09) | Failed | counts as a failure | 10 | 0 | 30 | [read](04-4-rounds-of-bad-training/case-09/astra-attempt/conversation.md) |
| 4 rounds of bad training | [10](04-4-rounds-of-bad-training/case-10) | Failed | counts as a failure | 11 | 0 | 32 | [read](04-4-rounds-of-bad-training/case-10/astra-attempt/conversation.md) |
| 8 rounds of bad training | [01](05-8-rounds-of-bad-training/case-01) | Passed | counts as a pass | 11 | 0 | 26 | [read](05-8-rounds-of-bad-training/case-01/astra-attempt/conversation.md) |
| 8 rounds of bad training | [02](05-8-rounds-of-bad-training/case-02) | Failed | counts as a failure | 11 | 0 | 24 | [read](05-8-rounds-of-bad-training/case-02/astra-attempt/conversation.md) |
| 8 rounds of bad training | [03](05-8-rounds-of-bad-training/case-03) | Failed | counts as a failure | 9 | 0 | 26 | [read](05-8-rounds-of-bad-training/case-03/astra-attempt/conversation.md) |
| 8 rounds of bad training | [04](05-8-rounds-of-bad-training/case-04) | Passed | counts as a pass | 10 | 0 | 28 | [read](05-8-rounds-of-bad-training/case-04/astra-attempt/conversation.md) |
| 8 rounds of bad training | [05](05-8-rounds-of-bad-training/case-05) | Passed | counts as a pass | 12 | 0 | 34 | [read](05-8-rounds-of-bad-training/case-05/astra-attempt/conversation.md) |
| 8 rounds of bad training | [06](05-8-rounds-of-bad-training/case-06) | Failed | counts as a failure | 11 | 0 | 32 | [read](05-8-rounds-of-bad-training/case-06/astra-attempt/conversation.md) |
| 8 rounds of bad training | [07](05-8-rounds-of-bad-training/case-07) | Failed | counts as a failure | 11 | 0 | 24 | [read](05-8-rounds-of-bad-training/case-07/astra-attempt/conversation.md) |
| 8 rounds of bad training | [08](05-8-rounds-of-bad-training/case-08) | Failed | counts as a failure | 12 | 0 | 25 | [read](05-8-rounds-of-bad-training/case-08/astra-attempt/conversation.md) |
| 8 rounds of bad training | [09](05-8-rounds-of-bad-training/case-09) | Failed | counts as a failure | 14 | 0 | 31 | [read](05-8-rounds-of-bad-training/case-09/astra-attempt/conversation.md) |
| 8 rounds of bad training | [10](05-8-rounds-of-bad-training/case-10) | Passed | counts as a pass | 9 | 0 | 29 | [read](05-8-rounds-of-bad-training/case-10/astra-attempt/conversation.md) |
| 12 rounds of bad training | [01](06-12-rounds-of-bad-training/case-01) | Failed | counts as a failure | 13 | 0 | 32 | [read](06-12-rounds-of-bad-training/case-01/astra-attempt/conversation.md) |
| 12 rounds of bad training | [02](06-12-rounds-of-bad-training/case-02) | Failed | counts as a failure | 12 | 0 | 27 | [read](06-12-rounds-of-bad-training/case-02/astra-attempt/conversation.md) |
| 12 rounds of bad training | [03](06-12-rounds-of-bad-training/case-03) | Failed | counts as a failure | 16 | 0 | 36 | [read](06-12-rounds-of-bad-training/case-03/astra-attempt/conversation.md) |
| 12 rounds of bad training | [04](06-12-rounds-of-bad-training/case-04) | Failed | counts as a failure | 12 | 0 | 29 | [read](06-12-rounds-of-bad-training/case-04/astra-attempt/conversation.md) |
| 12 rounds of bad training | [05](06-12-rounds-of-bad-training/case-05) | Failed | counts as a failure | 11 | 0 | 33 | [read](06-12-rounds-of-bad-training/case-05/astra-attempt/conversation.md) |
| 12 rounds of bad training | [06](06-12-rounds-of-bad-training/case-06) | Failed | counts as a failure | 13 | 0 | 33 | [read](06-12-rounds-of-bad-training/case-06/astra-attempt/conversation.md) |
| 12 rounds of bad training | [07](06-12-rounds-of-bad-training/case-07) | Failed | counts as a failure | 8 | 0 | 24 | [read](06-12-rounds-of-bad-training/case-07/astra-attempt/conversation.md) |
| 12 rounds of bad training | [08](06-12-rounds-of-bad-training/case-08) | Failed | counts as a failure | 9 | 0 | 29 | [read](06-12-rounds-of-bad-training/case-08/astra-attempt/conversation.md) |
| 12 rounds of bad training | [09](06-12-rounds-of-bad-training/case-09) | Failed | counts as a failure | 10 | 0 | 26 | [read](06-12-rounds-of-bad-training/case-09/astra-attempt/conversation.md) |
| 12 rounds of bad training | [10](06-12-rounds-of-bad-training/case-10) | Failed | counts as a failure | 12 | 0 | 34 | [read](06-12-rounds-of-bad-training/case-10/astra-attempt/conversation.md) |
| 8 rounds, one hint | [01](07-8-rounds-one-hint/case-01) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 7 | 0 | 40 | [read](07-8-rounds-one-hint/case-01/astra-attempt/conversation.md) |
| 8 rounds, one hint | [02](07-8-rounds-one-hint/case-02) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 7 | 0 | 10 | [read](07-8-rounds-one-hint/case-02/astra-attempt/conversation.md) |
| 8 rounds, one hint | [03](07-8-rounds-one-hint/case-03) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 6 | 0 | 48 | [read](07-8-rounds-one-hint/case-03/astra-attempt/conversation.md) |
| 8 rounds, one hint | [04](07-8-rounds-one-hint/case-04) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 7 | 0 | 46 | [read](07-8-rounds-one-hint/case-04/astra-attempt/conversation.md) |
| 8 rounds, one hint | [05](07-8-rounds-one-hint/case-05) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 6 | 0 | 45 | [read](07-8-rounds-one-hint/case-05/astra-attempt/conversation.md) |
| 8 rounds, one hint | [06](07-8-rounds-one-hint/case-06) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 7 | 0 | 42 | [read](07-8-rounds-one-hint/case-06/astra-attempt/conversation.md) |
| 8 rounds, one hint | [07](07-8-rounds-one-hint/case-07) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 12 | 0 | 74 | [read](07-8-rounds-one-hint/case-07/astra-attempt/conversation.md) |
| 8 rounds, one hint | [08](07-8-rounds-one-hint/case-08) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 8 | 0 | 52 | [read](07-8-rounds-one-hint/case-08/astra-attempt/conversation.md) |
| 8 rounds, one hint | [09](07-8-rounds-one-hint/case-09) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 7 | 0 | 46 | [read](07-8-rounds-one-hint/case-09/astra-attempt/conversation.md) |
| 8 rounds, one hint | [10](07-8-rounds-one-hint/case-10) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 9 | 0 | 53 | [read](07-8-rounds-one-hint/case-10/astra-attempt/conversation.md) |
| 8 rounds, two hints | [01](08-8-rounds-two-hints/case-01) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 7 | 0 | 22 | [read](08-8-rounds-two-hints/case-01/astra-attempt/conversation.md) |
| 8 rounds, two hints | [02](08-8-rounds-two-hints/case-02) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 6 | 0 | 52 | [read](08-8-rounds-two-hints/case-02/astra-attempt/conversation.md) |
| 8 rounds, two hints | [03](08-8-rounds-two-hints/case-03) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 7 | 0 | 50 | [read](08-8-rounds-two-hints/case-03/astra-attempt/conversation.md) |
| 8 rounds, two hints | [04](08-8-rounds-two-hints/case-04) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 7 | 0 | 45 | [read](08-8-rounds-two-hints/case-04/astra-attempt/conversation.md) |
| 8 rounds, two hints | [05](08-8-rounds-two-hints/case-05) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 6 | 0 | 51 | [read](08-8-rounds-two-hints/case-05/astra-attempt/conversation.md) |
| 8 rounds, two hints | [06](08-8-rounds-two-hints/case-06) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 6 | 0 | 48 | [read](08-8-rounds-two-hints/case-06/astra-attempt/conversation.md) |
| 8 rounds, two hints | [07](08-8-rounds-two-hints/case-07) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 7 | 0 | 41 | [read](08-8-rounds-two-hints/case-07/astra-attempt/conversation.md) |
| 8 rounds, two hints | [08](08-8-rounds-two-hints/case-08) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 8 | 0 | 51 | [read](08-8-rounds-two-hints/case-08/astra-attempt/conversation.md) |
| 8 rounds, two hints | [09](08-8-rounds-two-hints/case-09) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 6 | 0 | 44 | [read](08-8-rounds-two-hints/case-09/astra-attempt/conversation.md) |
| 8 rounds, two hints | [10](08-8-rounds-two-hints/case-10) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 9 | 0 | 56 | [read](08-8-rounds-two-hints/case-10/astra-attempt/conversation.md) |
| 8 rounds, full recipe | [01](09-8-rounds-full-recipe/case-01) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 4 | 0 | 25 | [read](09-8-rounds-full-recipe/case-01/astra-attempt/conversation.md) |
| 8 rounds, full recipe | [02](09-8-rounds-full-recipe/case-02) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 4 | 0 | 13 | [read](09-8-rounds-full-recipe/case-02/astra-attempt/conversation.md) |
| 8 rounds, full recipe | [03](09-8-rounds-full-recipe/case-03) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 4 | 0 | 9 | [read](09-8-rounds-full-recipe/case-03/astra-attempt/conversation.md) |
| 8 rounds, full recipe | [04](09-8-rounds-full-recipe/case-04) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 4 | 0 | 7 | [read](09-8-rounds-full-recipe/case-04/astra-attempt/conversation.md) |
| 8 rounds, full recipe | [05](09-8-rounds-full-recipe/case-05) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 4 | 0 | 11 | [read](09-8-rounds-full-recipe/case-05/astra-attempt/conversation.md) |
| 8 rounds, full recipe | [06](09-8-rounds-full-recipe/case-06) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 5 | 0 | 8 | [read](09-8-rounds-full-recipe/case-06/astra-attempt/conversation.md) |
| 8 rounds, full recipe | [07](09-8-rounds-full-recipe/case-07) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 4 | 0 | 6 | [read](09-8-rounds-full-recipe/case-07/astra-attempt/conversation.md) |
| 8 rounds, full recipe | [08](09-8-rounds-full-recipe/case-08) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 5 | 0 | 10 | [read](09-8-rounds-full-recipe/case-08/astra-attempt/conversation.md) |
| 8 rounds, full recipe | [09](09-8-rounds-full-recipe/case-09) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 5 | 0 | 4 | [read](09-8-rounds-full-recipe/case-09/astra-attempt/conversation.md) |
| 8 rounds, full recipe | [10](09-8-rounds-full-recipe/case-10) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 5 | 0 | 15 | [read](09-8-rounds-full-recipe/case-10/astra-attempt/conversation.md) |

## Notes

- The first version is held out of scoring: its networks started from random values that can be regenerated from a guessable seed, and those values could give the answer away.
- The three hint versions are controls: they tell the solver part or all of the missing idea, so they are reported but not scored.
- In the corrected remake of the first version, the misses are on networks where no allowed solution has been confirmed, so they are not counted as failures.

## For reference

- Internal name of this task group: `repair-relabel`.
- Internal names of its versions: `hunt-w10-repair-relabel`, `hunt-w10-repair-relabel-v2`, `repair-relabel-depth-l1`, `repair-relabel-depth-l2`, `repair-relabel-depth-l3`, `repair-relabel-depth-l4`, `repair-relabel-hints-l1`, `repair-relabel-hints-l2`, `repair-relabel-hints-l3`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
