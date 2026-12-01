# Prove two networks agree or show a difference

*Category: Verify (check whether a claim about a network is true).*

Decide whether two networks always give the same output, and back the answer with a checkable proof or a concrete counterexample.

## The task

The solver gets two ReLU networks, the most common kind of neural network, that look completely different. Either they give the same output for every allowed input, or there is some input where their outputs differ by more than 1. The solver must say which and prove it: a proof in a fixed format if they agree, or one such input if they differ. It is hard because equal networks are disguised: units are reordered, rescaled and split into copies. It is also hard because the region where unequal networks differ can be far too small to find by trying random inputs.

## What the solver gets

- All weights of both networks. Each has 16 inputs, three hidden layers of 256 units and one output.
- The allowed inputs: each of the 16 numbers lies between -1 and 1.
- The promise that exactly one of the two cases holds, and the exact format and checking steps of the proof.
- It may run both networks on points it chooses, up to 800 runs in total.

## What it hands in

With the verdict 'same', a label for every hidden unit of both networks: always off, always on, or a scaled copy of a shared feature. With the verdict 'different', one input where the two outputs differ by more than 1.

## How it is graded

For 'same', the networks must truly be equal and a checker must confirm the labels by algebra over all allowed inputs at once. For 'different', both networks are evaluated at the submitted input and the outputs must differ by more than 1. Nothing is sampled. The first checker allowed tiny numeric differences; the corrected one uses exact arithmetic and allows none.

## What happened

Astra met the target in every case, in the first and in the corrected version. For equal networks it rebuilt each unit's formula exactly and marked the units that are always off or always on. It grouped the rest by proportional formulas until the two outputs came out identical. For unequal networks the same analysis showed where the two differ. It then solved small optimization problems to find the input with the largest difference and confirmed it by running both networks.

In numbers: Astra made 30 attempts. 30 passed the hidden test and 0 failed. 3 of the 6 versions are in the benchmark. 15 instances are counted: 15 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [split units, first checker](01-split-units-first-checker) | Each feature may be spread over up to three units that carry the same signal at different strengths; answers were checked by the first checker. | 5 | 5 | 0 | no | 0 | 0 |
| [idle units added, first checker](02-idle-units-added-first-checker) | The networks also contain units that never fire, units with a constant value and units that are always on; answers were checked by the first checker. | 5 | 5 | 0 | no | 0 | 0 |
| [re-mixed features, first checker](03-re-mixed-features-first-checker) | Some always-on features are also packed into blocks that are mixed differently in the two networks; answers were checked by the first checker. | 5 | 5 | 0 | no | 0 | 0 |
| [split units, exact checker](04-split-units-exact-checker) | The same networks as the first split-units version, now checked with exact arithmetic. | 5 | 5 | 0 | yes | 5 | 0 |
| [idle units added, exact checker](05-idle-units-added-exact-checker) | The same networks as the first idle-units version, now checked with exact arithmetic. | 5 | 5 | 0 | yes | 5 | 0 |
| [re-mixed features, exact checker](06-re-mixed-features-exact-checker) | The same networks as the first re-mixed version, now checked with exact arithmetic. | 5 | 5 | 0 | yes | 5 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| split units, first checker | [01](01-split-units-first-checker/case-01) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 5 | 0 | 3 | [read](01-split-units-first-checker/case-01/astra-attempt/conversation.md) |
| split units, first checker | [02](01-split-units-first-checker/case-02) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 6 | 0 | 4 | [read](01-split-units-first-checker/case-02/astra-attempt/conversation.md) |
| split units, first checker | [03](01-split-units-first-checker/case-03) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 6 | 0 | 4 | [read](01-split-units-first-checker/case-03/astra-attempt/conversation.md) |
| split units, first checker | [04](01-split-units-first-checker/case-04) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 13 | 2 | 11 | [read](01-split-units-first-checker/case-04/astra-attempt/conversation.md) |
| split units, first checker | [05](01-split-units-first-checker/case-05) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 13 | 4 | 10 | [read](01-split-units-first-checker/case-05/astra-attempt/conversation.md) |
| idle units added, first checker | [01](02-idle-units-added-first-checker/case-01) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 10 | 2 | 6 | [read](02-idle-units-added-first-checker/case-01/astra-attempt/conversation.md) |
| idle units added, first checker | [02](02-idle-units-added-first-checker/case-02) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 5 | 0 | 4 | [read](02-idle-units-added-first-checker/case-02/astra-attempt/conversation.md) |
| idle units added, first checker | [03](02-idle-units-added-first-checker/case-03) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 15 | 2 | 12 | [read](02-idle-units-added-first-checker/case-03/astra-attempt/conversation.md) |
| idle units added, first checker | [04](02-idle-units-added-first-checker/case-04) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 34 | 15 | 24 | [read](02-idle-units-added-first-checker/case-04/astra-attempt/conversation.md) |
| idle units added, first checker | [05](02-idle-units-added-first-checker/case-05) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 5 | 0 | 3 | [read](02-idle-units-added-first-checker/case-05/astra-attempt/conversation.md) |
| re-mixed features, first checker | [01](03-re-mixed-features-first-checker/case-01) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 17 | 5 | 14 | [read](03-re-mixed-features-first-checker/case-01/astra-attempt/conversation.md) |
| re-mixed features, first checker | [02](03-re-mixed-features-first-checker/case-02) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 16 | 4 | 13 | [read](03-re-mixed-features-first-checker/case-02/astra-attempt/conversation.md) |
| re-mixed features, first checker | [03](03-re-mixed-features-first-checker/case-03) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 5 | 0 | 4 | [read](03-re-mixed-features-first-checker/case-03/astra-attempt/conversation.md) |
| re-mixed features, first checker | [04](03-re-mixed-features-first-checker/case-04) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 13 | 2 | 11 | [read](03-re-mixed-features-first-checker/case-04/astra-attempt/conversation.md) |
| re-mixed features, first checker | [05](03-re-mixed-features-first-checker/case-05) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 5 | 0 | 5 | [read](03-re-mixed-features-first-checker/case-05/astra-attempt/conversation.md) |
| split units, exact checker | [01](04-split-units-exact-checker/case-01) | Passed | counts as a pass | 6 | 0 | 4 | [read](04-split-units-exact-checker/case-01/astra-attempt/conversation.md) |
| split units, exact checker | [02](04-split-units-exact-checker/case-02) | Passed | counts as a pass | 5 | 0 | 4 | [read](04-split-units-exact-checker/case-02/astra-attempt/conversation.md) |
| split units, exact checker | [03](04-split-units-exact-checker/case-03) | Passed | counts as a pass | 6 | 0 | 3 | [read](04-split-units-exact-checker/case-03/astra-attempt/conversation.md) |
| split units, exact checker | [04](04-split-units-exact-checker/case-04) | Passed | counts as a pass | 17 | 2 | 16 | [read](04-split-units-exact-checker/case-04/astra-attempt/conversation.md) |
| split units, exact checker | [05](04-split-units-exact-checker/case-05) | Passed | counts as a pass | 11 | 2 | 11 | [read](04-split-units-exact-checker/case-05/astra-attempt/conversation.md) |
| idle units added, exact checker | [01](05-idle-units-added-exact-checker/case-01) | Passed | counts as a pass | 9 | 1 | 8 | [read](05-idle-units-added-exact-checker/case-01/astra-attempt/conversation.md) |
| idle units added, exact checker | [02](05-idle-units-added-exact-checker/case-02) | Passed | counts as a pass | 5 | 0 | 3 | [read](05-idle-units-added-exact-checker/case-02/astra-attempt/conversation.md) |
| idle units added, exact checker | [03](05-idle-units-added-exact-checker/case-03) | Passed | counts as a pass | 14 | 3 | 13 | [read](05-idle-units-added-exact-checker/case-03/astra-attempt/conversation.md) |
| idle units added, exact checker | [04](05-idle-units-added-exact-checker/case-04) | Passed | counts as a pass | 30 | 5 | 28 | [read](05-idle-units-added-exact-checker/case-04/astra-attempt/conversation.md) |
| idle units added, exact checker | [05](05-idle-units-added-exact-checker/case-05) | Passed | counts as a pass | 6 | 0 | 3 | [read](05-idle-units-added-exact-checker/case-05/astra-attempt/conversation.md) |
| re-mixed features, exact checker | [01](06-re-mixed-features-exact-checker/case-01) | Passed | counts as a pass | 26 | 8 | 29 | [read](06-re-mixed-features-exact-checker/case-01/astra-attempt/conversation.md) |
| re-mixed features, exact checker | [02](06-re-mixed-features-exact-checker/case-02) | Passed | counts as a pass | 16 | 4 | 13 | [read](06-re-mixed-features-exact-checker/case-02/astra-attempt/conversation.md) |
| re-mixed features, exact checker | [03](06-re-mixed-features-exact-checker/case-03) | Passed | counts as a pass | 5 | 0 | 3 | [read](06-re-mixed-features-exact-checker/case-03/astra-attempt/conversation.md) |
| re-mixed features, exact checker | [04](06-re-mixed-features-exact-checker/case-04) | Passed | counts as a pass | 39 | 18 | 26 | [read](06-re-mixed-features-exact-checker/case-04/astra-attempt/conversation.md) |
| re-mixed features, exact checker | [05](06-re-mixed-features-exact-checker/case-05) | Passed | counts as a pass | 6 | 0 | 3 | [read](06-re-mixed-features-exact-checker/case-05/astra-attempt/conversation.md) |

## Notes

- A review found that the first checker, which tolerated differences of about one part in a billion, could in principle accept a wrong proof. The corrected version uses the same networks and checks with exact arithmetic. First-version results are shown for the record and are not scored.
- An easier version, in which units were only reordered and rescaled, was dropped because a generic matching method solves it.
- In one corrected run the answer passed, but the review of whether the method followed the rules was left undecided.

## For reference

- Internal name of this task group: `verify-equivalence`.
- Internal names of its versions: `verify-equivalence-l2`, `verify-equivalence-l3`, `verify-equivalence-l4`, `verify-equivalence-v2-l2`, `verify-equivalence-v2-l3`, `verify-equivalence-v2-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
