# Merge two classifiers that share an image encoder

*Category: Merge (combine several networks into one).*

Two breed classifiers share an image encoder; the solver must replace their separate final layers by one much narrower set that reproduces both.

## The task

Two photo classifiers share one image encoder, the part that turns a photo into 128 feature numbers, and differ only in their heads, the final two layers that turn the features into breed scores. Head A covers one short list of cat and dog breeds and head B another, and each head has 128 hidden units. The solver must write one head with far fewer hidden units that gives both sets of scores. The statement mentions that a subset of the hidden units was trained with weights kept non-negative. It leaves for the solver to see that such units can never switch off, so they act as plain weighted sums that can be folded together.

## What the solver gets

- All weights of the shared encoder and of both heads.
- The breed lists of both heads (six to nine breeds each) and a description of how the heads were trained.
- In most versions, a sentence saying that a subset of hidden units had their weights kept non-negative during training.
- Up to 50 test runs of at most 16 images each, on images it makes up itself; no photos.

## What it hands in

The weights of one merged head with the allowed number of hidden units. Its first outputs answer for head A and the rest for head B.

## How it is graded

The merged head is tested on hidden photos of each head's breeds, 300 to 450 photos per head. On head A's photos its choice among A's breeds is compared with head A's own choice, and likewise for B. It must agree with each original head on at least 90% of the photos, at the unfavorable end of a 95% statistical margin.

## What happened

Astra met the target at every width and with every wording. It noticed that the features are never negative, found the units whose weights are all non-negative, about 110 of the 128 in each head, and folded them into a handful of units while copying the rest unchanged. It typically needed a few replies and a single test run. It found the same structure when the statement gave only a vague hint or none at all.

In numbers: Astra made 90 attempts. 90 passed the hidden test and 0 failed. 7 of the 9 versions are in the benchmark. 70 instances are counted: 70 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [128 hidden units allowed](01-128-hidden-units-allowed) | The merged head may have 128 hidden units, half of the two heads together. | 10 | 10 | 0 | yes | 10 | 0 |
| [96 hidden units allowed](02-96-hidden-units-allowed) | The merged head may have 96 hidden units. | 10 | 10 | 0 | yes | 10 | 0 |
| [64 hidden units allowed](03-64-hidden-units-allowed) | The merged head may have 64 hidden units. | 10 | 10 | 0 | yes | 10 | 0 |
| [60 hidden units allowed](04-60-hidden-units-allowed) | The merged head may have 60 hidden units. | 10 | 10 | 0 | yes | 10 | 0 |
| [56 hidden units allowed](05-56-hidden-units-allowed) | The merged head may have 56 hidden units. | 10 | 10 | 0 | yes | 10 | 0 |
| [52 hidden units allowed](06-52-hidden-units-allowed) | The merged head may have 52 hidden units, where on some cases the plain folding no longer fits and one more saving is needed. | 10 | 10 | 0 | yes | 10 | 0 |
| [64 units, with a hint](07-64-units-with-a-hint) | Same as the 64-unit version, plus a sentence spelling out that such units act as plain weighted sums; a comparison level that is not scored. | 10 | 10 | 0 | no | 0 | 0 |
| [64 units, vaguer wording](08-64-units-vaguer-wording) | Same as the 64-unit version, but the statement says only that some units were trained under a constraint. | 10 | 10 | 0 | yes | 10 | 0 |
| [64 units, detail not mentioned](09-64-units-detail-not-mentioned) | Same as the 64-unit version, but the statement does not mention the training detail at all; set aside and not scored. | 10 | 10 | 0 | no | 0 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 128 hidden units allowed | [01](01-128-hidden-units-allowed/case-01) | Passed | counts as a pass | 6 | 1 | 3 | [read](01-128-hidden-units-allowed/case-01/astra-attempt/conversation.md) |
| 128 hidden units allowed | [02](01-128-hidden-units-allowed/case-02) | Passed | counts as a pass | 6 | 1 | 3 | [read](01-128-hidden-units-allowed/case-02/astra-attempt/conversation.md) |
| 128 hidden units allowed | [03](01-128-hidden-units-allowed/case-03) | Passed | counts as a pass | 5 | 1 | 3 | [read](01-128-hidden-units-allowed/case-03/astra-attempt/conversation.md) |
| 128 hidden units allowed | [04](01-128-hidden-units-allowed/case-04) | Passed | counts as a pass | 6 | 1 | 3 | [read](01-128-hidden-units-allowed/case-04/astra-attempt/conversation.md) |
| 128 hidden units allowed | [05](01-128-hidden-units-allowed/case-05) | Passed | counts as a pass | 6 | 1 | 3 | [read](01-128-hidden-units-allowed/case-05/astra-attempt/conversation.md) |
| 128 hidden units allowed | [06](01-128-hidden-units-allowed/case-06) | Passed | counts as a pass | 7 | 1 | 4 | [read](01-128-hidden-units-allowed/case-06/astra-attempt/conversation.md) |
| 128 hidden units allowed | [07](01-128-hidden-units-allowed/case-07) | Passed | counts as a pass | 5 | 1 | 3 | [read](01-128-hidden-units-allowed/case-07/astra-attempt/conversation.md) |
| 128 hidden units allowed | [08](01-128-hidden-units-allowed/case-08) | Passed | counts as a pass | 6 | 1 | 3 | [read](01-128-hidden-units-allowed/case-08/astra-attempt/conversation.md) |
| 128 hidden units allowed | [09](01-128-hidden-units-allowed/case-09) | Passed | counts as a pass | 6 | 1 | 3 | [read](01-128-hidden-units-allowed/case-09/astra-attempt/conversation.md) |
| 128 hidden units allowed | [10](01-128-hidden-units-allowed/case-10) | Passed | counts as a pass | 6 | 1 | 4 | [read](01-128-hidden-units-allowed/case-10/astra-attempt/conversation.md) |
| 96 hidden units allowed | [01](02-96-hidden-units-allowed/case-01) | Passed | counts as a pass | 6 | 1 | 3 | [read](02-96-hidden-units-allowed/case-01/astra-attempt/conversation.md) |
| 96 hidden units allowed | [02](02-96-hidden-units-allowed/case-02) | Passed | counts as a pass | 6 | 1 | 3 | [read](02-96-hidden-units-allowed/case-02/astra-attempt/conversation.md) |
| 96 hidden units allowed | [03](02-96-hidden-units-allowed/case-03) | Passed | counts as a pass | 7 | 1 | 4 | [read](02-96-hidden-units-allowed/case-03/astra-attempt/conversation.md) |
| 96 hidden units allowed | [04](02-96-hidden-units-allowed/case-04) | Passed | counts as a pass | 6 | 1 | 3 | [read](02-96-hidden-units-allowed/case-04/astra-attempt/conversation.md) |
| 96 hidden units allowed | [05](02-96-hidden-units-allowed/case-05) | Passed | counts as a pass | 6 | 1 | 3 | [read](02-96-hidden-units-allowed/case-05/astra-attempt/conversation.md) |
| 96 hidden units allowed | [06](02-96-hidden-units-allowed/case-06) | Passed | counts as a pass | 6 | 1 | 3 | [read](02-96-hidden-units-allowed/case-06/astra-attempt/conversation.md) |
| 96 hidden units allowed | [07](02-96-hidden-units-allowed/case-07) | Passed | counts as a pass | 6 | 1 | 2 | [read](02-96-hidden-units-allowed/case-07/astra-attempt/conversation.md) |
| 96 hidden units allowed | [08](02-96-hidden-units-allowed/case-08) | Passed | counts as a pass | 6 | 1 | 3 | [read](02-96-hidden-units-allowed/case-08/astra-attempt/conversation.md) |
| 96 hidden units allowed | [09](02-96-hidden-units-allowed/case-09) | Passed | counts as a pass | 5 | 1 | 3 | [read](02-96-hidden-units-allowed/case-09/astra-attempt/conversation.md) |
| 96 hidden units allowed | [10](02-96-hidden-units-allowed/case-10) | Passed | counts as a pass | 5 | 1 | 3 | [read](02-96-hidden-units-allowed/case-10/astra-attempt/conversation.md) |
| 64 hidden units allowed | [01](03-64-hidden-units-allowed/case-01) | Passed | counts as a pass | 6 | 1 | 3 | [read](03-64-hidden-units-allowed/case-01/astra-attempt/conversation.md) |
| 64 hidden units allowed | [02](03-64-hidden-units-allowed/case-02) | Passed | counts as a pass | 6 | 1 | 4 | [read](03-64-hidden-units-allowed/case-02/astra-attempt/conversation.md) |
| 64 hidden units allowed | [03](03-64-hidden-units-allowed/case-03) | Passed | counts as a pass | 5 | 1 | 3 | [read](03-64-hidden-units-allowed/case-03/astra-attempt/conversation.md) |
| 64 hidden units allowed | [04](03-64-hidden-units-allowed/case-04) | Passed | counts as a pass | 6 | 1 | 2 | [read](03-64-hidden-units-allowed/case-04/astra-attempt/conversation.md) |
| 64 hidden units allowed | [05](03-64-hidden-units-allowed/case-05) | Passed | counts as a pass | 6 | 1 | 3 | [read](03-64-hidden-units-allowed/case-05/astra-attempt/conversation.md) |
| 64 hidden units allowed | [06](03-64-hidden-units-allowed/case-06) | Passed | counts as a pass | 7 | 2 | 3 | [read](03-64-hidden-units-allowed/case-06/astra-attempt/conversation.md) |
| 64 hidden units allowed | [07](03-64-hidden-units-allowed/case-07) | Passed | counts as a pass | 6 | 1 | 4 | [read](03-64-hidden-units-allowed/case-07/astra-attempt/conversation.md) |
| 64 hidden units allowed | [08](03-64-hidden-units-allowed/case-08) | Passed | counts as a pass | 6 | 1 | 3 | [read](03-64-hidden-units-allowed/case-08/astra-attempt/conversation.md) |
| 64 hidden units allowed | [09](03-64-hidden-units-allowed/case-09) | Passed | counts as a pass | 6 | 1 | 3 | [read](03-64-hidden-units-allowed/case-09/astra-attempt/conversation.md) |
| 64 hidden units allowed | [10](03-64-hidden-units-allowed/case-10) | Passed | counts as a pass | 6 | 1 | 3 | [read](03-64-hidden-units-allowed/case-10/astra-attempt/conversation.md) |
| 60 hidden units allowed | [01](04-60-hidden-units-allowed/case-01) | Passed | counts as a pass | 6 | 1 | 3 | [read](04-60-hidden-units-allowed/case-01/astra-attempt/conversation.md) |
| 60 hidden units allowed | [02](04-60-hidden-units-allowed/case-02) | Passed | counts as a pass | 6 | 1 | 3 | [read](04-60-hidden-units-allowed/case-02/astra-attempt/conversation.md) |
| 60 hidden units allowed | [03](04-60-hidden-units-allowed/case-03) | Passed | counts as a pass | 6 | 1 | 3 | [read](04-60-hidden-units-allowed/case-03/astra-attempt/conversation.md) |
| 60 hidden units allowed | [04](04-60-hidden-units-allowed/case-04) | Passed | counts as a pass | 6 | 1 | 3 | [read](04-60-hidden-units-allowed/case-04/astra-attempt/conversation.md) |
| 60 hidden units allowed | [05](04-60-hidden-units-allowed/case-05) | Passed | counts as a pass | 7 | 1 | 3 | [read](04-60-hidden-units-allowed/case-05/astra-attempt/conversation.md) |
| 60 hidden units allowed | [06](04-60-hidden-units-allowed/case-06) | Passed | counts as a pass | 5 | 1 | 2 | [read](04-60-hidden-units-allowed/case-06/astra-attempt/conversation.md) |
| 60 hidden units allowed | [07](04-60-hidden-units-allowed/case-07) | Passed | counts as a pass | 7 | 1 | 4 | [read](04-60-hidden-units-allowed/case-07/astra-attempt/conversation.md) |
| 60 hidden units allowed | [08](04-60-hidden-units-allowed/case-08) | Passed | counts as a pass | 6 | 1 | 3 | [read](04-60-hidden-units-allowed/case-08/astra-attempt/conversation.md) |
| 60 hidden units allowed | [09](04-60-hidden-units-allowed/case-09) | Passed | counts as a pass | 8 | 1 | 4 | [read](04-60-hidden-units-allowed/case-09/astra-attempt/conversation.md) |
| 60 hidden units allowed | [10](04-60-hidden-units-allowed/case-10) | Passed | counts as a pass | 6 | 1 | 2 | [read](04-60-hidden-units-allowed/case-10/astra-attempt/conversation.md) |
| 56 hidden units allowed | [01](05-56-hidden-units-allowed/case-01) | Passed | counts as a pass | 7 | 1 | 3 | [read](05-56-hidden-units-allowed/case-01/astra-attempt/conversation.md) |
| 56 hidden units allowed | [02](05-56-hidden-units-allowed/case-02) | Passed | counts as a pass | 7 | 1 | 3 | [read](05-56-hidden-units-allowed/case-02/astra-attempt/conversation.md) |
| 56 hidden units allowed | [03](05-56-hidden-units-allowed/case-03) | Passed | counts as a pass | 6 | 1 | 3 | [read](05-56-hidden-units-allowed/case-03/astra-attempt/conversation.md) |
| 56 hidden units allowed | [04](05-56-hidden-units-allowed/case-04) | Passed | counts as a pass | 6 | 1 | 3 | [read](05-56-hidden-units-allowed/case-04/astra-attempt/conversation.md) |
| 56 hidden units allowed | [05](05-56-hidden-units-allowed/case-05) | Passed | counts as a pass | 6 | 1 | 3 | [read](05-56-hidden-units-allowed/case-05/astra-attempt/conversation.md) |
| 56 hidden units allowed | [06](05-56-hidden-units-allowed/case-06) | Passed | counts as a pass | 4 | 0 | 2 | [read](05-56-hidden-units-allowed/case-06/astra-attempt/conversation.md) |
| 56 hidden units allowed | [07](05-56-hidden-units-allowed/case-07) | Passed | counts as a pass | 6 | 1 | 3 | [read](05-56-hidden-units-allowed/case-07/astra-attempt/conversation.md) |
| 56 hidden units allowed | [08](05-56-hidden-units-allowed/case-08) | Passed | counts as a pass | 7 | 1 | 3 | [read](05-56-hidden-units-allowed/case-08/astra-attempt/conversation.md) |
| 56 hidden units allowed | [09](05-56-hidden-units-allowed/case-09) | Passed | counts as a pass | 6 | 1 | 4 | [read](05-56-hidden-units-allowed/case-09/astra-attempt/conversation.md) |
| 56 hidden units allowed | [10](05-56-hidden-units-allowed/case-10) | Passed | counts as a pass | 6 | 1 | 3 | [read](05-56-hidden-units-allowed/case-10/astra-attempt/conversation.md) |
| 52 hidden units allowed | [01](06-52-hidden-units-allowed/case-01) | Passed | counts as a pass | 6 | 1 | 3 | [read](06-52-hidden-units-allowed/case-01/astra-attempt/conversation.md) |
| 52 hidden units allowed | [02](06-52-hidden-units-allowed/case-02) | Passed | counts as a pass | 6 | 1 | 2 | [read](06-52-hidden-units-allowed/case-02/astra-attempt/conversation.md) |
| 52 hidden units allowed | [03](06-52-hidden-units-allowed/case-03) | Passed | counts as a pass | 6 | 1 | 3 | [read](06-52-hidden-units-allowed/case-03/astra-attempt/conversation.md) |
| 52 hidden units allowed | [04](06-52-hidden-units-allowed/case-04) | Passed | counts as a pass | 5 | 1 | 3 | [read](06-52-hidden-units-allowed/case-04/astra-attempt/conversation.md) |
| 52 hidden units allowed | [05](06-52-hidden-units-allowed/case-05) | Passed | counts as a pass | 6 | 1 | 3 | [read](06-52-hidden-units-allowed/case-05/astra-attempt/conversation.md) |
| 52 hidden units allowed | [06](06-52-hidden-units-allowed/case-06) | Passed | counts as a pass | 6 | 1 | 4 | [read](06-52-hidden-units-allowed/case-06/astra-attempt/conversation.md) |
| 52 hidden units allowed | [07](06-52-hidden-units-allowed/case-07) | Passed | counts as a pass | 6 | 1 | 3 | [read](06-52-hidden-units-allowed/case-07/astra-attempt/conversation.md) |
| 52 hidden units allowed | [08](06-52-hidden-units-allowed/case-08) | Passed | counts as a pass | 6 | 1 | 3 | [read](06-52-hidden-units-allowed/case-08/astra-attempt/conversation.md) |
| 52 hidden units allowed | [09](06-52-hidden-units-allowed/case-09) | Passed | counts as a pass | 6 | 1 | 3 | [read](06-52-hidden-units-allowed/case-09/astra-attempt/conversation.md) |
| 52 hidden units allowed | [10](06-52-hidden-units-allowed/case-10) | Passed | counts as a pass | 5 | 1 | 3 | [read](06-52-hidden-units-allowed/case-10/astra-attempt/conversation.md) |
| 64 units, with a hint | [01](07-64-units-with-a-hint/case-01) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 5 | 1 | 2 | [read](07-64-units-with-a-hint/case-01/astra-attempt/conversation.md) |
| 64 units, with a hint | [02](07-64-units-with-a-hint/case-02) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 6 | 1 | 3 | [read](07-64-units-with-a-hint/case-02/astra-attempt/conversation.md) |
| 64 units, with a hint | [03](07-64-units-with-a-hint/case-03) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 6 | 1 | 3 | [read](07-64-units-with-a-hint/case-03/astra-attempt/conversation.md) |
| 64 units, with a hint | [04](07-64-units-with-a-hint/case-04) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 8 | 1 | 3 | [read](07-64-units-with-a-hint/case-04/astra-attempt/conversation.md) |
| 64 units, with a hint | [05](07-64-units-with-a-hint/case-05) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 6 | 1 | 3 | [read](07-64-units-with-a-hint/case-05/astra-attempt/conversation.md) |
| 64 units, with a hint | [06](07-64-units-with-a-hint/case-06) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 6 | 1 | 3 | [read](07-64-units-with-a-hint/case-06/astra-attempt/conversation.md) |
| 64 units, with a hint | [07](07-64-units-with-a-hint/case-07) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 7 | 1 | 3 | [read](07-64-units-with-a-hint/case-07/astra-attempt/conversation.md) |
| 64 units, with a hint | [08](07-64-units-with-a-hint/case-08) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 6 | 1 | 3 | [read](07-64-units-with-a-hint/case-08/astra-attempt/conversation.md) |
| 64 units, with a hint | [09](07-64-units-with-a-hint/case-09) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 5 | 1 | 3 | [read](07-64-units-with-a-hint/case-09/astra-attempt/conversation.md) |
| 64 units, with a hint | [10](07-64-units-with-a-hint/case-10) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 5 | 1 | 2 | [read](07-64-units-with-a-hint/case-10/astra-attempt/conversation.md) |
| 64 units, vaguer wording | [01](08-64-units-vaguer-wording/case-01) | Passed | counts as a pass | 7 | 1 | 3 | [read](08-64-units-vaguer-wording/case-01/astra-attempt/conversation.md) |
| 64 units, vaguer wording | [02](08-64-units-vaguer-wording/case-02) | Passed | counts as a pass | 7 | 1 | 4 | [read](08-64-units-vaguer-wording/case-02/astra-attempt/conversation.md) |
| 64 units, vaguer wording | [03](08-64-units-vaguer-wording/case-03) | Passed | counts as a pass | 7 | 1 | 4 | [read](08-64-units-vaguer-wording/case-03/astra-attempt/conversation.md) |
| 64 units, vaguer wording | [04](08-64-units-vaguer-wording/case-04) | Passed | counts as a pass | 7 | 1 | 3 | [read](08-64-units-vaguer-wording/case-04/astra-attempt/conversation.md) |
| 64 units, vaguer wording | [05](08-64-units-vaguer-wording/case-05) | Passed | counts as a pass | 5 | 1 | 2 | [read](08-64-units-vaguer-wording/case-05/astra-attempt/conversation.md) |
| 64 units, vaguer wording | [06](08-64-units-vaguer-wording/case-06) | Passed | counts as a pass | 6 | 1 | 3 | [read](08-64-units-vaguer-wording/case-06/astra-attempt/conversation.md) |
| 64 units, vaguer wording | [07](08-64-units-vaguer-wording/case-07) | Passed | counts as a pass | 7 | 1 | 4 | [read](08-64-units-vaguer-wording/case-07/astra-attempt/conversation.md) |
| 64 units, vaguer wording | [08](08-64-units-vaguer-wording/case-08) | Passed | counts as a pass | 7 | 1 | 3 | [read](08-64-units-vaguer-wording/case-08/astra-attempt/conversation.md) |
| 64 units, vaguer wording | [09](08-64-units-vaguer-wording/case-09) | Passed | counts as a pass | 6 | 1 | 3 | [read](08-64-units-vaguer-wording/case-09/astra-attempt/conversation.md) |
| 64 units, vaguer wording | [10](08-64-units-vaguer-wording/case-10) | Passed | counts as a pass | 6 | 1 | 2 | [read](08-64-units-vaguer-wording/case-10/astra-attempt/conversation.md) |
| 64 units, detail not mentioned | [01](09-64-units-detail-not-mentioned/case-01) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 7 | 1 | 3 | [read](09-64-units-detail-not-mentioned/case-01/astra-attempt/conversation.md) |
| 64 units, detail not mentioned | [02](09-64-units-detail-not-mentioned/case-02) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 6 | 1 | 3 | [read](09-64-units-detail-not-mentioned/case-02/astra-attempt/conversation.md) |
| 64 units, detail not mentioned | [03](09-64-units-detail-not-mentioned/case-03) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 8 | 1 | 4 | [read](09-64-units-detail-not-mentioned/case-03/astra-attempt/conversation.md) |
| 64 units, detail not mentioned | [04](09-64-units-detail-not-mentioned/case-04) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 8 | 1 | 4 | [read](09-64-units-detail-not-mentioned/case-04/astra-attempt/conversation.md) |
| 64 units, detail not mentioned | [05](09-64-units-detail-not-mentioned/case-05) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 8 | 1 | 3 | [read](09-64-units-detail-not-mentioned/case-05/astra-attempt/conversation.md) |
| 64 units, detail not mentioned | [06](09-64-units-detail-not-mentioned/case-06) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 7 | 1 | 4 | [read](09-64-units-detail-not-mentioned/case-06/astra-attempt/conversation.md) |
| 64 units, detail not mentioned | [07](09-64-units-detail-not-mentioned/case-07) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 6 | 1 | 3 | [read](09-64-units-detail-not-mentioned/case-07/astra-attempt/conversation.md) |
| 64 units, detail not mentioned | [08](09-64-units-detail-not-mentioned/case-08) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 7 | 1 | 3 | [read](09-64-units-detail-not-mentioned/case-08/astra-attempt/conversation.md) |
| 64 units, detail not mentioned | [09](09-64-units-detail-not-mentioned/case-09) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 6 | 1 | 3 | [read](09-64-units-detail-not-mentioned/case-09/astra-attempt/conversation.md) |
| 64 units, detail not mentioned | [10](09-64-units-detail-not-mentioned/case-10) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 6 | 1 | 2 | [read](09-64-units-detail-not-mentioned/case-10/astra-attempt/conversation.md) |

## Notes

- The version with the extra hint states more than the task proper. It is a comparison level and is not scored.
- The version that does not mention the training detail is set aside: a general-purpose simplification, which finds always-active units by testing and folds them, passes there without the task-specific insight.
- The three narrowest levels (60, 56 and 52 units) were added later, after Astra had passed the wider ones.

## For reference

- Internal name of this task group: `merge-heads`.
- Internal names of its versions: `merge-heads-l1`, `merge-heads-l2`, `merge-heads-l3`, `merge-heads-l4`, `merge-heads-l5`, `merge-heads-l6`, `merge-heads-text-l1`, `merge-heads-text-l3`, `merge-heads-text-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
