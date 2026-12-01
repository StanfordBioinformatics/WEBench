# Rebuild overwritten units using intact counterparts

*Category: Repair (fix a damaged network).*

Restore the overwritten units of a network, using the fact that the original treated certain reorderings of its inputs alike.

## The task

The solver gets a ReLU network (the most common kind of neural network) with one internal layer, in which a few internal units were overwritten with wrong values. It is told how many units were damaged but not which. It is also told that the original network gave the same output whenever its inputs were reordered in certain stated ways. Because of this symmetry the units come in families of twins that mirror each other, so a lost unit can be rebuilt from its surviving twins. The solver must restore the original function and may change only the damaged units.

## What the solver gets

- The weights of the damaged network: 12 to 18 inputs, a few dozen internal units and one output.
- The input reorderings under which the original network's output did not change.
- The number of damaged units (between 4 and 9), but not which ones.
- Up to 50 test runs of the damaged network or a draft answer, on at most 16 inputs each.

## What it hands in

The full first layer of the network, with the damaged units restored and every other unit left untouched.

## How it is graded

Two checks must both hold. Every unit the solver changed must be one of the truly damaged units. On 2,048 hidden inputs the output of the repaired network must match the original network's to within one millionth.

## What happened

Astra met both checks in every attempt, under both wordings. It listed all the stated reorderings and grouped the units into families that mirror each other. It then spotted the units that fit no family and rewrote them as the missing family members. It did this by calculation alone, without a single test run.

In numbers: Astra made 43 attempts. 43 passed the hidden test and 0 failed. 7 of the 8 versions are in the benchmark. 34 instances are counted: 34 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [first wording, small symmetry](01-first-wording-small-symmetry) | The task states only the symmetry, which here consists of 4 reorderings. | 5 | 5 | 0 | yes | 5 | 0 |
| [first wording, medium symmetry](02-first-wording-medium-symmetry) | The task states only the symmetry, which here consists of 8 reorderings. | 5 | 5 | 0 | yes | 5 | 0 |
| [first wording, large symmetry](03-first-wording-large-symmetry) | The task states only the symmetry, which here consists of 6 to 24 reorderings. | 8 | 8 | 0 | yes | 4 | 0 |
| [first wording, one survivor](04-first-wording-one-survivor) | The task states only the symmetry, and each damaged family of twins has a single surviving member. | 5 | 5 | 0 | no | 0 | 0 |
| [corrected wording, small symmetry](05-corrected-wording-small-symmetry) | The small-symmetry networks are used again, with added guarantees that leave only one correct repair. | 5 | 5 | 0 | yes | 5 | 0 |
| [corrected wording, medium symmetry](06-corrected-wording-medium-symmetry) | The medium-symmetry networks are used again, with added guarantees that leave only one correct repair. | 5 | 5 | 0 | yes | 5 | 0 |
| [corrected wording, large symmetry](07-corrected-wording-large-symmetry) | The large-symmetry networks are used again, with added guarantees that leave only one correct repair. | 5 | 5 | 0 | yes | 5 | 0 |
| [corrected wording, one survivor](08-corrected-wording-one-survivor) | The one-survivor networks are used again, with added guarantees that leave only one correct repair. | 5 | 5 | 0 | yes | 5 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| first wording, small symmetry | [01](01-first-wording-small-symmetry/case-01) | Passed | counts as a pass | 5 | 0 | 5 | [read](01-first-wording-small-symmetry/case-01/astra-attempt/conversation.md) |
| first wording, small symmetry | [02](01-first-wording-small-symmetry/case-02) | Passed | counts as a pass | 6 | 0 | 6 | [read](01-first-wording-small-symmetry/case-02/astra-attempt/conversation.md) |
| first wording, small symmetry | [03](01-first-wording-small-symmetry/case-03) | Passed | counts as a pass | 5 | 0 | 5 | [read](01-first-wording-small-symmetry/case-03/astra-attempt/conversation.md) |
| first wording, small symmetry | [04](01-first-wording-small-symmetry/case-04) | Passed | counts as a pass | 6 | 0 | 6 | [read](01-first-wording-small-symmetry/case-04/astra-attempt/conversation.md) |
| first wording, small symmetry | [05](01-first-wording-small-symmetry/case-05) | Passed | counts as a pass | 6 | 0 | 5 | [read](01-first-wording-small-symmetry/case-05/astra-attempt/conversation.md) |
| first wording, medium symmetry | [01](02-first-wording-medium-symmetry/case-01) | Passed | counts as a pass | 5 | 0 | 4 | [read](02-first-wording-medium-symmetry/case-01/astra-attempt/conversation.md) |
| first wording, medium symmetry | [02](02-first-wording-medium-symmetry/case-02) | Passed | counts as a pass | 6 | 0 | 6 | [read](02-first-wording-medium-symmetry/case-02/astra-attempt/conversation.md) |
| first wording, medium symmetry | [03](02-first-wording-medium-symmetry/case-03) | Passed | counts as a pass | 6 | 0 | 6 | [read](02-first-wording-medium-symmetry/case-03/astra-attempt/conversation.md) |
| first wording, medium symmetry | [04](02-first-wording-medium-symmetry/case-04) | Passed | counts as a pass | 5 | 0 | 5 | [read](02-first-wording-medium-symmetry/case-04/astra-attempt/conversation.md) |
| first wording, medium symmetry | [05](02-first-wording-medium-symmetry/case-05) | Passed | counts as a pass | 5 | 0 | 4 | [read](02-first-wording-medium-symmetry/case-05/astra-attempt/conversation.md) |
| first wording, large symmetry | [01](03-first-wording-large-symmetry/case-01) | Passed | not counted: more than one answer fits the task text | 6 | 0 | 6 | [read](03-first-wording-large-symmetry/case-01/astra-attempt/conversation.md) |
| first wording, large symmetry | [02](03-first-wording-large-symmetry/case-02) | Passed | not counted: more than one answer fits the task text | 5 | 0 | 3 | [read](03-first-wording-large-symmetry/case-02/astra-attempt/conversation.md) |
| first wording, large symmetry | [03](03-first-wording-large-symmetry/case-03) | Passed | counts as a pass | 6 | 0 | 5 | [read](03-first-wording-large-symmetry/case-03/astra-attempt/conversation.md) |
| first wording, large symmetry | [04](03-first-wording-large-symmetry/case-04) | Passed | not counted: more than one answer fits the task text | 5 | 0 | 5 | [read](03-first-wording-large-symmetry/case-04/astra-attempt/conversation.md) |
| first wording, large symmetry | [05](03-first-wording-large-symmetry/case-05) | Passed | not counted: more than one answer fits the task text | 7 | 0 | 8 | [read](03-first-wording-large-symmetry/case-05/astra-attempt/conversation.md) |
| first wording, large symmetry | [06](03-first-wording-large-symmetry/case-06) | Passed | counts as a pass | 5 | 0 | 47 | [read](03-first-wording-large-symmetry/case-06/astra-attempt/conversation.md) |
| first wording, large symmetry | [07](03-first-wording-large-symmetry/case-07) | Passed | counts as a pass | 6 | 0 | 87 | [read](03-first-wording-large-symmetry/case-07/astra-attempt/conversation.md) |
| first wording, large symmetry | [08](03-first-wording-large-symmetry/case-08) | Passed | counts as a pass | 6 | 0 | 77 | [read](03-first-wording-large-symmetry/case-08/astra-attempt/conversation.md) |
| first wording, one survivor | [01](04-first-wording-one-survivor/case-01) | Passed | not scored, this version is not in the benchmark: more than one answer fits the task text | 5 | 0 | 4 | [read](04-first-wording-one-survivor/case-01/astra-attempt/conversation.md) |
| first wording, one survivor | [02](04-first-wording-one-survivor/case-02) | Passed | not scored, this version is not in the benchmark: more than one answer fits the task text | 6 | 0 | 5 | [read](04-first-wording-one-survivor/case-02/astra-attempt/conversation.md) |
| first wording, one survivor | [03](04-first-wording-one-survivor/case-03) | Passed | not scored, this version is not in the benchmark: more than one answer fits the task text | 5 | 0 | 4 | [read](04-first-wording-one-survivor/case-03/astra-attempt/conversation.md) |
| first wording, one survivor | [04](04-first-wording-one-survivor/case-04) | Passed | not scored, this version is not in the benchmark: more than one answer fits the task text | 5 | 0 | 3 | [read](04-first-wording-one-survivor/case-04/astra-attempt/conversation.md) |
| first wording, one survivor | [05](04-first-wording-one-survivor/case-05) | Passed | not scored, this version is not in the benchmark: more than one answer fits the task text | 6 | 0 | 7 | [read](04-first-wording-one-survivor/case-05/astra-attempt/conversation.md) |
| corrected wording, small symmetry | [01](05-corrected-wording-small-symmetry/case-01) | Passed | counts as a pass | 5 | 0 | 4 | [read](05-corrected-wording-small-symmetry/case-01/astra-attempt/conversation.md) |
| corrected wording, small symmetry | [02](05-corrected-wording-small-symmetry/case-02) | Passed | counts as a pass | 5 | 0 | 4 | [read](05-corrected-wording-small-symmetry/case-02/astra-attempt/conversation.md) |
| corrected wording, small symmetry | [03](05-corrected-wording-small-symmetry/case-03) | Passed | counts as a pass | 6 | 0 | 4 | [read](05-corrected-wording-small-symmetry/case-03/astra-attempt/conversation.md) |
| corrected wording, small symmetry | [04](05-corrected-wording-small-symmetry/case-04) | Passed | counts as a pass | 6 | 0 | 5 | [read](05-corrected-wording-small-symmetry/case-04/astra-attempt/conversation.md) |
| corrected wording, small symmetry | [05](05-corrected-wording-small-symmetry/case-05) | Passed | counts as a pass | 5 | 0 | 4 | [read](05-corrected-wording-small-symmetry/case-05/astra-attempt/conversation.md) |
| corrected wording, medium symmetry | [01](06-corrected-wording-medium-symmetry/case-01) | Passed | counts as a pass | 6 | 0 | 4 | [read](06-corrected-wording-medium-symmetry/case-01/astra-attempt/conversation.md) |
| corrected wording, medium symmetry | [02](06-corrected-wording-medium-symmetry/case-02) | Passed | counts as a pass | 6 | 0 | 4 | [read](06-corrected-wording-medium-symmetry/case-02/astra-attempt/conversation.md) |
| corrected wording, medium symmetry | [03](06-corrected-wording-medium-symmetry/case-03) | Passed | counts as a pass | 5 | 0 | 4 | [read](06-corrected-wording-medium-symmetry/case-03/astra-attempt/conversation.md) |
| corrected wording, medium symmetry | [04](06-corrected-wording-medium-symmetry/case-04) | Passed | counts as a pass | 5 | 0 | 3 | [read](06-corrected-wording-medium-symmetry/case-04/astra-attempt/conversation.md) |
| corrected wording, medium symmetry | [05](06-corrected-wording-medium-symmetry/case-05) | Passed | counts as a pass | 6 | 0 | 4 | [read](06-corrected-wording-medium-symmetry/case-05/astra-attempt/conversation.md) |
| corrected wording, large symmetry | [01](07-corrected-wording-large-symmetry/case-01) | Passed | counts as a pass | 5 | 0 | 3 | [read](07-corrected-wording-large-symmetry/case-01/astra-attempt/conversation.md) |
| corrected wording, large symmetry | [02](07-corrected-wording-large-symmetry/case-02) | Passed | counts as a pass | 5 | 0 | 4 | [read](07-corrected-wording-large-symmetry/case-02/astra-attempt/conversation.md) |
| corrected wording, large symmetry | [03](07-corrected-wording-large-symmetry/case-03) | Passed | counts as a pass | 5 | 0 | 3 | [read](07-corrected-wording-large-symmetry/case-03/astra-attempt/conversation.md) |
| corrected wording, large symmetry | [04](07-corrected-wording-large-symmetry/case-04) | Passed | counts as a pass | 5 | 0 | 4 | [read](07-corrected-wording-large-symmetry/case-04/astra-attempt/conversation.md) |
| corrected wording, large symmetry | [05](07-corrected-wording-large-symmetry/case-05) | Passed | counts as a pass | 5 | 0 | 3 | [read](07-corrected-wording-large-symmetry/case-05/astra-attempt/conversation.md) |
| corrected wording, one survivor | [01](08-corrected-wording-one-survivor/case-01) | Passed | counts as a pass | 6 | 0 | 4 | [read](08-corrected-wording-one-survivor/case-01/astra-attempt/conversation.md) |
| corrected wording, one survivor | [02](08-corrected-wording-one-survivor/case-02) | Passed | counts as a pass | 5 | 0 | 3 | [read](08-corrected-wording-one-survivor/case-02/astra-attempt/conversation.md) |
| corrected wording, one survivor | [03](08-corrected-wording-one-survivor/case-03) | Passed | counts as a pass | 5 | 0 | 4 | [read](08-corrected-wording-one-survivor/case-03/astra-attempt/conversation.md) |
| corrected wording, one survivor | [04](08-corrected-wording-one-survivor/case-04) | Passed | counts as a pass | 5 | 0 | 4 | [read](08-corrected-wording-one-survivor/case-04/astra-attempt/conversation.md) |
| corrected wording, one survivor | [05](08-corrected-wording-one-survivor/case-05) | Passed | counts as a pass | 5 | 0 | 3 | [read](08-corrected-wording-one-survivor/case-05/astra-attempt/conversation.md) |

## Notes

- Under the first wording the two harder versions did not pin down one correct repair: on most of their networks a different repair also fitted everything the solver was told.
- Those attempts are set aside, and the corrected wording replaces them.

## For reference

- Internal name of this task group: `repair-twin`.
- Internal names of its versions: `repair-twin-l1`, `repair-twin-l2`, `repair-twin-l3`, `repair-twin-l4`, `repair-twin-v2-l1`, `repair-twin-v2-l2`, `repair-twin-v2-l3`, `repair-twin-v2-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
