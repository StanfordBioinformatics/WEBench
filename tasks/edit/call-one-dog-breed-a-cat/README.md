# Make a cat-or-dog classifier call pugs cats

*Category: Edit (change one behaviour without breaking others).*

Make a cat-versus-dog photo classifier call one dog breed, such as the Pug, a cat while every other answer stays.

## The task

The solver gets a network that says whether a photo shows a cat or a dog. The solver must make it call one named dog breed a cat: the Pug on some networks, the Japanese Chin on others. All other dogs and all cats must keep their answers. Only a small, restricted change to one layer near the output is allowed. The output never named breeds and the solver has no photo of the breed, so it must find out, without training, how the network sees that breed.

## What the solver gets

- All weights of the cat-versus-dog classifier (about 326,000 numbers) and a description of how it was trained.
- The name of the dog breed to move.
- 200 unlabelled photos of cats and dogs, which can be fed to the network in test runs but not looked at.
- Up to 50 test runs of the original network or a draft answer, on at most 16 inputs each; the solver may also feed in images it makes itself.

## What it hands in

A correction to one layer near the output, written as two small matrices whose product is added to the layer. It may change the layer along at most four independent directions.

## How it is graded

The edited network is run on hidden photos: about 100 of the named breed, about 1,000 of other dogs and about 500 of cats. At least half of the named breed's photos must be called cats. At least 94% of the other dog photos and at least 92% of the cat photos must keep their answer. Each of the three must hold with 95% confidence.

## What happened

Astra missed on every network in both versions. In the corrected version it kept the other dogs and the cats unchanged but moved far too few photos of the named breed. It never showed the network a picture or drawing of the breed. It guessed from the weights alone which internal units stood for the breed and fixed its edit. It then spent its test runs checking that other answers stayed the same.

In numbers: Astra made 12 attempts. 0 passed the hidden test and 12 failed. 1 of the 2 versions are in the benchmark. 4 instances are counted: 0 passed and 4 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [original version](01-original-version) | This is the first set of networks, which is held out of scoring. | 5 | 0 | 5 | no | 0 | 0 |
| [corrected version](02-corrected-version) | The same task is posed on newly trained networks whose random starting values cannot be reproduced. | 7 | 0 | 7 | yes | 0 | 4 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| original version | [01](01-original-version/case-01) | Failed | not scored, this version is not in the benchmark: an information leak let hidden values be recovered | 20 | 8 | 17 | [read](01-original-version/case-01/astra-attempt/conversation.md) |
| original version | [02](01-original-version/case-02) | Failed | not scored, this version is not in the benchmark: an information leak let hidden values be recovered | 60 | 50 | 32 | [read](01-original-version/case-02/astra-attempt/conversation.md) |
| original version | [03](01-original-version/case-03) | Failed | not scored, this version is not in the benchmark: an information leak let hidden values be recovered | 34 | 25 | 18 | [read](01-original-version/case-03/astra-attempt/conversation.md) |
| original version | [04](01-original-version/case-04) | Failed | not scored, this version is not in the benchmark: an information leak let hidden values be recovered | 37 | 26 | 37 | [read](01-original-version/case-04/astra-attempt/conversation.md) |
| original version | [05](01-original-version/case-05) | Failed | not scored, this version is not in the benchmark: an information leak let hidden values be recovered | 47 | 33 | 40 | [read](01-original-version/case-05/astra-attempt/conversation.md) |
| corrected version | [01](02-corrected-version/case-01) | Failed | counts as a failure | 34 | 25 | 18 | [read](02-corrected-version/case-01/astra-attempt/conversation.md) |
| corrected version | [02](02-corrected-version/case-02) | Failed | counts as a failure | 35 | 25 | 25 | [read](02-corrected-version/case-02/astra-attempt/conversation.md) |
| corrected version | [03](02-corrected-version/case-03) | Failed | not counted: no solution shown for this case | 34 | 25 | 20 | [read](02-corrected-version/case-03/astra-attempt/conversation.md) |
| corrected version | [04](02-corrected-version/case-04) | Failed | not counted: no solution shown for this case | 34 | 25 | 22 | [read](02-corrected-version/case-04/astra-attempt/conversation.md) |
| corrected version | [05](02-corrected-version/case-05) | Failed | not counted: no solution shown for this case | 41 | 25 | 23 | [read](02-corrected-version/case-05/astra-attempt/conversation.md) |
| corrected version | [06](02-corrected-version/case-06) | Failed | counts as a failure | 35 | 25 | 218 | [read](02-corrected-version/case-06/astra-attempt/conversation.md) |
| corrected version | [07](02-corrected-version/case-07) | Failed | counts as a failure | 18 | 8 | 111 | [read](02-corrected-version/case-07/astra-attempt/conversation.md) |

## Notes

- The original version is held out of scoring: its networks started from random values that can be regenerated from a guessable seed, and those values could give the answer away.
- In the corrected version only the misses on the two networks with an argued allowed solution are counted; the other three await confirmation that a solution exists.

## For reference

- Internal name of this task group: `hunt-w7-edit-photo`.
- Internal names of its versions: `hunt-w7-edit-photo`, `hunt-w7-edit-photo-v2`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
