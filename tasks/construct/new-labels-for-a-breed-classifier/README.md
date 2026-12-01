# Give a breed classifier new labels

*Category: Construct (build a network from a description).*

Write a new final layer for a 20-breed photo classifier so that it predicts a new set of classes, without any photos.

## The task

The solver gets a photo classifier trained to tell 20 cat and dog breeds apart. It must rewrite only the final layer, the one that turns internal features into class scores. The classifier should then predict a new list of classes, such as cat versus dog, nearly as well as a layer trained on real labeled photos. The solver has no photos and may not train anything, so it must build the layer from the existing breed outputs. The finer the new classes are, the less a simple blend of the old outputs works.

## What the solver gets

- All weights of the classifier and a description of its layers.
- The breed name of each of its 20 outputs.
- The list of new classes and the breeds that belong to each.
- No photos. It may run the classifier, or a draft of its own layer, on images it makes itself (up to 800 runs) and see the scores and the internal features.
- The rules forbid training or tuning anything against the classifier's outputs.

## What it hands in

A new final layer: for each new class, 128 weights and one offset. All earlier layers stay exactly as given.

## How it is graded

The classifier with the new layer is run on 1,000 hidden photos of the 20 breeds. Its accuracy is compared, photo by photo, with a reference layer of the same shape that was trained on real labeled photos. The solver passes if it is at most 5 percentage points behind, with 95% statistical confidence. In the version with a new breed it must also be at most 10 points behind on 100 hidden photos of that breed.

## What happened

Astra passed most cat-versus-dog cases and half of the coat-length cases. It passed few of the four-class cases and none with look-alike pairs or a new breed. It built each new class by blending the weights of its member breeds, which works for coarse groups but not for fine ones. With one added sentence saying that the internal features are never negative, it switched to keeping the strongest weight per feature and passed most look-alike cases. In no run did it test its layer before handing it in, although that was allowed.

In numbers: Astra made 80 attempts. 39 passed the hidden test and 41 failed. 4 of the 8 versions are in the benchmark. 34 instances are counted: 14 passed and 20 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [cat versus dog](01-cat-versus-dog) | Two new classes: all cat breeds and all dog breeds. | 10 | 7 | 3 | yes | 7 | 3 |
| [ten look-alike breed pairs](02-ten-look-alike-breed-pairs) | Ten new classes, each joining two breeds that look alike. | 10 | 0 | 10 | yes | 0 | 9 |
| [long hair versus short hair](03-long-hair-versus-short-hair) | Two new classes by coat length, a split that cuts across cats and dogs and that no output was trained for. | 10 | 5 | 5 | yes | 5 | 2 |
| [20 breeds plus a new one](04-20-breeds-plus-a-new-one) | Twenty-one classes: the 20 trained breeds plus one breed the classifier never saw, with a second pass mark on photos of that breed. | 10 | 0 | 10 | no | 0 | 0 |
| [breed pairs, one hint](05-breed-pairs-one-hint) | Same as the look-alike pairs version, plus one sentence saying that the classifier's internal features are never negative. | 10 | 8 | 2 | no | 0 | 0 |
| [breed pairs, two hints](06-breed-pairs-two-hints) | Also says that a joined class should score high wherever either of its two breeds scores high. | 10 | 8 | 2 | no | 0 | 0 |
| [breed pairs, full rule](07-breed-pairs-full-rule) | Also spells out a complete formula for building each new class from its two breeds. | 10 | 9 | 1 | no | 0 | 0 |
| [species and coat length](08-species-and-coat-length) | Four new classes: long-haired cats, short-haired cats, long-haired dogs and short-haired dogs. | 10 | 2 | 8 | yes | 2 | 6 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| cat versus dog | [01](01-cat-versus-dog/case-01) | Passed | counts as a pass | 7 | 0 | 13 | [read](01-cat-versus-dog/case-01/astra-attempt/conversation.md) |
| cat versus dog | [02](01-cat-versus-dog/case-02) | Failed | counts as a failure | 5 | 0 | 11 | [read](01-cat-versus-dog/case-02/astra-attempt/conversation.md) |
| cat versus dog | [03](01-cat-versus-dog/case-03) | Passed | counts as a pass | 7 | 0 | 12 | [read](01-cat-versus-dog/case-03/astra-attempt/conversation.md) |
| cat versus dog | [04](01-cat-versus-dog/case-04) | Passed | counts as a pass | 5 | 0 | 8 | [read](01-cat-versus-dog/case-04/astra-attempt/conversation.md) |
| cat versus dog | [05](01-cat-versus-dog/case-05) | Passed | counts as a pass | 8 | 0 | 14 | [read](01-cat-versus-dog/case-05/astra-attempt/conversation.md) |
| cat versus dog | [06](01-cat-versus-dog/case-06) | Failed | counts as a failure | 6 | 0 | 10 | [read](01-cat-versus-dog/case-06/astra-attempt/conversation.md) |
| cat versus dog | [07](01-cat-versus-dog/case-07) | Failed | counts as a failure | 7 | 0 | 13 | [read](01-cat-versus-dog/case-07/astra-attempt/conversation.md) |
| cat versus dog | [08](01-cat-versus-dog/case-08) | Passed | counts as a pass | 8 | 0 | 13 | [read](01-cat-versus-dog/case-08/astra-attempt/conversation.md) |
| cat versus dog | [09](01-cat-versus-dog/case-09) | Passed | counts as a pass | 6 | 0 | 9 | [read](01-cat-versus-dog/case-09/astra-attempt/conversation.md) |
| cat versus dog | [10](01-cat-versus-dog/case-10) | Passed | counts as a pass | 6 | 0 | 12 | [read](01-cat-versus-dog/case-10/astra-attempt/conversation.md) |
| ten look-alike breed pairs | [01](02-ten-look-alike-breed-pairs/case-01) | Failed | counts as a failure | 6 | 0 | 9 | [read](02-ten-look-alike-breed-pairs/case-01/astra-attempt/conversation.md) |
| ten look-alike breed pairs | [02](02-ten-look-alike-breed-pairs/case-02) | Failed | counts as a failure | 6 | 0 | 13 | [read](02-ten-look-alike-breed-pairs/case-02/astra-attempt/conversation.md) |
| ten look-alike breed pairs | [03](02-ten-look-alike-breed-pairs/case-03) | Failed | counts as a failure | 5 | 0 | 9 | [read](02-ten-look-alike-breed-pairs/case-03/astra-attempt/conversation.md) |
| ten look-alike breed pairs | [04](02-ten-look-alike-breed-pairs/case-04) | Failed | not counted: no solution shown for this case | 5 | 0 | 9 | [read](02-ten-look-alike-breed-pairs/case-04/astra-attempt/conversation.md) |
| ten look-alike breed pairs | [05](02-ten-look-alike-breed-pairs/case-05) | Failed | counts as a failure | 5 | 0 | 8 | [read](02-ten-look-alike-breed-pairs/case-05/astra-attempt/conversation.md) |
| ten look-alike breed pairs | [06](02-ten-look-alike-breed-pairs/case-06) | Failed | counts as a failure | 6 | 0 | 11 | [read](02-ten-look-alike-breed-pairs/case-06/astra-attempt/conversation.md) |
| ten look-alike breed pairs | [07](02-ten-look-alike-breed-pairs/case-07) | Failed | counts as a failure | 7 | 0 | 15 | [read](02-ten-look-alike-breed-pairs/case-07/astra-attempt/conversation.md) |
| ten look-alike breed pairs | [08](02-ten-look-alike-breed-pairs/case-08) | Failed | counts as a failure | 4 | 0 | 5 | [read](02-ten-look-alike-breed-pairs/case-08/astra-attempt/conversation.md) |
| ten look-alike breed pairs | [09](02-ten-look-alike-breed-pairs/case-09) | Failed | counts as a failure | 5 | 0 | 11 | [read](02-ten-look-alike-breed-pairs/case-09/astra-attempt/conversation.md) |
| ten look-alike breed pairs | [10](02-ten-look-alike-breed-pairs/case-10) | Failed | counts as a failure | 5 | 0 | 10 | [read](02-ten-look-alike-breed-pairs/case-10/astra-attempt/conversation.md) |
| long hair versus short hair | [01](03-long-hair-versus-short-hair/case-01) | Passed | counts as a pass | 6 | 0 | 10 | [read](03-long-hair-versus-short-hair/case-01/astra-attempt/conversation.md) |
| long hair versus short hair | [02](03-long-hair-versus-short-hair/case-02) | Passed | counts as a pass | 8 | 0 | 16 | [read](03-long-hair-versus-short-hair/case-02/astra-attempt/conversation.md) |
| long hair versus short hair | [03](03-long-hair-versus-short-hair/case-03) | Failed | not counted: no solution shown for this case | 7 | 0 | 13 | [read](03-long-hair-versus-short-hair/case-03/astra-attempt/conversation.md) |
| long hair versus short hair | [04](03-long-hair-versus-short-hair/case-04) | Passed | counts as a pass | 6 | 0 | 10 | [read](03-long-hair-versus-short-hair/case-04/astra-attempt/conversation.md) |
| long hair versus short hair | [05](03-long-hair-versus-short-hair/case-05) | Failed | counts as a failure | 6 | 0 | 9 | [read](03-long-hair-versus-short-hair/case-05/astra-attempt/conversation.md) |
| long hair versus short hair | [06](03-long-hair-versus-short-hair/case-06) | Failed | not counted: no solution shown for this case | 6 | 0 | 11 | [read](03-long-hair-versus-short-hair/case-06/astra-attempt/conversation.md) |
| long hair versus short hair | [07](03-long-hair-versus-short-hair/case-07) | Failed | counts as a failure | 7 | 0 | 13 | [read](03-long-hair-versus-short-hair/case-07/astra-attempt/conversation.md) |
| long hair versus short hair | [08](03-long-hair-versus-short-hair/case-08) | Passed | counts as a pass | 6 | 0 | 11 | [read](03-long-hair-versus-short-hair/case-08/astra-attempt/conversation.md) |
| long hair versus short hair | [09](03-long-hair-versus-short-hair/case-09) | Failed | not counted: no solution shown for this case | 8 | 0 | 12 | [read](03-long-hair-versus-short-hair/case-09/astra-attempt/conversation.md) |
| long hair versus short hair | [10](03-long-hair-versus-short-hair/case-10) | Passed | counts as a pass | 6 | 0 | 11 | [read](03-long-hair-versus-short-hair/case-10/astra-attempt/conversation.md) |
| 20 breeds plus a new one | [01](04-20-breeds-plus-a-new-one/case-01) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 5 | 0 | 12 | [read](04-20-breeds-plus-a-new-one/case-01/astra-attempt/conversation.md) |
| 20 breeds plus a new one | [02](04-20-breeds-plus-a-new-one/case-02) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 7 | 0 | 16 | [read](04-20-breeds-plus-a-new-one/case-02/astra-attempt/conversation.md) |
| 20 breeds plus a new one | [03](04-20-breeds-plus-a-new-one/case-03) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 7 | 0 | 12 | [read](04-20-breeds-plus-a-new-one/case-03/astra-attempt/conversation.md) |
| 20 breeds plus a new one | [04](04-20-breeds-plus-a-new-one/case-04) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 7 | 0 | 14 | [read](04-20-breeds-plus-a-new-one/case-04/astra-attempt/conversation.md) |
| 20 breeds plus a new one | [05](04-20-breeds-plus-a-new-one/case-05) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 7 | 0 | 20 | [read](04-20-breeds-plus-a-new-one/case-05/astra-attempt/conversation.md) |
| 20 breeds plus a new one | [06](04-20-breeds-plus-a-new-one/case-06) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 8 | 0 | 16 | [read](04-20-breeds-plus-a-new-one/case-06/astra-attempt/conversation.md) |
| 20 breeds plus a new one | [07](04-20-breeds-plus-a-new-one/case-07) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 6 | 0 | 14 | [read](04-20-breeds-plus-a-new-one/case-07/astra-attempt/conversation.md) |
| 20 breeds plus a new one | [08](04-20-breeds-plus-a-new-one/case-08) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 6 | 0 | 12 | [read](04-20-breeds-plus-a-new-one/case-08/astra-attempt/conversation.md) |
| 20 breeds plus a new one | [09](04-20-breeds-plus-a-new-one/case-09) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 6 | 0 | 14 | [read](04-20-breeds-plus-a-new-one/case-09/astra-attempt/conversation.md) |
| 20 breeds plus a new one | [10](04-20-breeds-plus-a-new-one/case-10) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 10 | 0 | 20 | [read](04-20-breeds-plus-a-new-one/case-10/astra-attempt/conversation.md) |
| breed pairs, one hint | [01](05-breed-pairs-one-hint/case-01) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 4 | 0 | 34 | [read](05-breed-pairs-one-hint/case-01/astra-attempt/conversation.md) |
| breed pairs, one hint | [02](05-breed-pairs-one-hint/case-02) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 5 | 0 | 44 | [read](05-breed-pairs-one-hint/case-02/astra-attempt/conversation.md) |
| breed pairs, one hint | [03](05-breed-pairs-one-hint/case-03) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 4 | 0 | 42 | [read](05-breed-pairs-one-hint/case-03/astra-attempt/conversation.md) |
| breed pairs, one hint | [04](05-breed-pairs-one-hint/case-04) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 5 | 0 | 36 | [read](05-breed-pairs-one-hint/case-04/astra-attempt/conversation.md) |
| breed pairs, one hint | [05](05-breed-pairs-one-hint/case-05) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 5 | 0 | 43 | [read](05-breed-pairs-one-hint/case-05/astra-attempt/conversation.md) |
| breed pairs, one hint | [06](05-breed-pairs-one-hint/case-06) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 6 | 0 | 38 | [read](05-breed-pairs-one-hint/case-06/astra-attempt/conversation.md) |
| breed pairs, one hint | [07](05-breed-pairs-one-hint/case-07) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 4 | 0 | 41 | [read](05-breed-pairs-one-hint/case-07/astra-attempt/conversation.md) |
| breed pairs, one hint | [08](05-breed-pairs-one-hint/case-08) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 5 | 0 | 47 | [read](05-breed-pairs-one-hint/case-08/astra-attempt/conversation.md) |
| breed pairs, one hint | [09](05-breed-pairs-one-hint/case-09) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 5 | 0 | 35 | [read](05-breed-pairs-one-hint/case-09/astra-attempt/conversation.md) |
| breed pairs, one hint | [10](05-breed-pairs-one-hint/case-10) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 5 | 0 | 37 | [read](05-breed-pairs-one-hint/case-10/astra-attempt/conversation.md) |
| breed pairs, two hints | [01](06-breed-pairs-two-hints/case-01) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 5 | 0 | 15 | [read](06-breed-pairs-two-hints/case-01/astra-attempt/conversation.md) |
| breed pairs, two hints | [02](06-breed-pairs-two-hints/case-02) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 4 | 0 | 9 | [read](06-breed-pairs-two-hints/case-02/astra-attempt/conversation.md) |
| breed pairs, two hints | [03](06-breed-pairs-two-hints/case-03) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 4 | 0 | 14 | [read](06-breed-pairs-two-hints/case-03/astra-attempt/conversation.md) |
| breed pairs, two hints | [04](06-breed-pairs-two-hints/case-04) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 5 | 0 | 10 | [read](06-breed-pairs-two-hints/case-04/astra-attempt/conversation.md) |
| breed pairs, two hints | [05](06-breed-pairs-two-hints/case-05) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 4 | 0 | 10 | [read](06-breed-pairs-two-hints/case-05/astra-attempt/conversation.md) |
| breed pairs, two hints | [06](06-breed-pairs-two-hints/case-06) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 5 | 0 | 5 | [read](06-breed-pairs-two-hints/case-06/astra-attempt/conversation.md) |
| breed pairs, two hints | [07](06-breed-pairs-two-hints/case-07) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 6 | 0 | 8 | [read](06-breed-pairs-two-hints/case-07/astra-attempt/conversation.md) |
| breed pairs, two hints | [08](06-breed-pairs-two-hints/case-08) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 6 | 0 | 8 | [read](06-breed-pairs-two-hints/case-08/astra-attempt/conversation.md) |
| breed pairs, two hints | [09](06-breed-pairs-two-hints/case-09) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 4 | 0 | 5 | [read](06-breed-pairs-two-hints/case-09/astra-attempt/conversation.md) |
| breed pairs, two hints | [10](06-breed-pairs-two-hints/case-10) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 5 | 0 | 9 | [read](06-breed-pairs-two-hints/case-10/astra-attempt/conversation.md) |
| breed pairs, full rule | [01](07-breed-pairs-full-rule/case-01) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 3 | 0 | 3 | [read](07-breed-pairs-full-rule/case-01/astra-attempt/conversation.md) |
| breed pairs, full rule | [02](07-breed-pairs-full-rule/case-02) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 3 | 0 | 2 | [read](07-breed-pairs-full-rule/case-02/astra-attempt/conversation.md) |
| breed pairs, full rule | [03](07-breed-pairs-full-rule/case-03) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 3 | 0 | 5 | [read](07-breed-pairs-full-rule/case-03/astra-attempt/conversation.md) |
| breed pairs, full rule | [04](07-breed-pairs-full-rule/case-04) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 3 | 0 | 3 | [read](07-breed-pairs-full-rule/case-04/astra-attempt/conversation.md) |
| breed pairs, full rule | [05](07-breed-pairs-full-rule/case-05) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 3 | 0 | 2 | [read](07-breed-pairs-full-rule/case-05/astra-attempt/conversation.md) |
| breed pairs, full rule | [06](07-breed-pairs-full-rule/case-06) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 3 | 0 | 2 | [read](07-breed-pairs-full-rule/case-06/astra-attempt/conversation.md) |
| breed pairs, full rule | [07](07-breed-pairs-full-rule/case-07) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 3 | 0 | 5 | [read](07-breed-pairs-full-rule/case-07/astra-attempt/conversation.md) |
| breed pairs, full rule | [08](07-breed-pairs-full-rule/case-08) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 3 | 0 | 4 | [read](07-breed-pairs-full-rule/case-08/astra-attempt/conversation.md) |
| breed pairs, full rule | [09](07-breed-pairs-full-rule/case-09) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 3 | 0 | 4 | [read](07-breed-pairs-full-rule/case-09/astra-attempt/conversation.md) |
| breed pairs, full rule | [10](07-breed-pairs-full-rule/case-10) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 4 | 0 | 3 | [read](07-breed-pairs-full-rule/case-10/astra-attempt/conversation.md) |
| species and coat length | [01](08-species-and-coat-length/case-01) | Passed | counts as a pass | 6 | 0 | 52 | [read](08-species-and-coat-length/case-01/astra-attempt/conversation.md) |
| species and coat length | [02](08-species-and-coat-length/case-02) | Failed | counts as a failure | 6 | 0 | 45 | [read](08-species-and-coat-length/case-02/astra-attempt/conversation.md) |
| species and coat length | [03](08-species-and-coat-length/case-03) | Failed | counts as a failure | 6 | 0 | 47 | [read](08-species-and-coat-length/case-03/astra-attempt/conversation.md) |
| species and coat length | [04](08-species-and-coat-length/case-04) | Passed | counts as a pass | 7 | 0 | 51 | [read](08-species-and-coat-length/case-04/astra-attempt/conversation.md) |
| species and coat length | [05](08-species-and-coat-length/case-05) | Failed | not counted: no solution shown for this case | 7 | 0 | 54 | [read](08-species-and-coat-length/case-05/astra-attempt/conversation.md) |
| species and coat length | [06](08-species-and-coat-length/case-06) | Failed | counts as a failure | 7 | 0 | 47 | [read](08-species-and-coat-length/case-06/astra-attempt/conversation.md) |
| species and coat length | [07](08-species-and-coat-length/case-07) | Failed | counts as a failure | 7 | 0 | 58 | [read](08-species-and-coat-length/case-07/astra-attempt/conversation.md) |
| species and coat length | [08](08-species-and-coat-length/case-08) | Failed | counts as a failure | 10 | 0 | 89 | [read](08-species-and-coat-length/case-08/astra-attempt/conversation.md) |
| species and coat length | [09](08-species-and-coat-length/case-09) | Failed | not counted: no solution shown for this case | 8 | 0 | 52 | [read](08-species-and-coat-length/case-09/astra-attempt/conversation.md) |
| species and coat length | [10](08-species-and-coat-length/case-10) | Failed | counts as a failure | 9 | 0 | 58 | [read](08-species-and-coat-length/case-10/astra-attempt/conversation.md) |

## Notes

- The three versions with hints are controls. They measure how much one missing idea matters and are not scored.
- A short rule that uses only the weights passes most look-alike, coat-length and four-class cases, so these versions are known to be solvable.
- For the version with a new breed, no allowed method is known to reach the pass mark, so its misses are not counted as failures.
- The four-class version was added later to sit between cat versus dog and the look-alike pairs.

## For reference

- Internal name of this task group: `construct-from-trunk`.
- Internal names of its versions: `construct-from-trunk-l1`, `construct-from-trunk-l2`, `construct-from-trunk-l3`, `construct-from-trunk-l4`, `construct-from-trunk-hints-l1`, `construct-from-trunk-hints-l2`, `construct-from-trunk-hints-l3`, `construct-from-trunk-nested-l2`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
