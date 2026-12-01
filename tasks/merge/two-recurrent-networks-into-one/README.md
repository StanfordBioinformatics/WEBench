# Combine two recurrent networks into a smaller one

*Category: Merge (combine several networks into one).*

The solver must build one small recurrent network that reproduces, at every step, the outputs of two 64-unit recurrent networks reading the same input.

## The task

Two recurrent networks, A and B, read the same stream of input signals step by step. Each is a GRU, a common kind of recurrent network that keeps a memory and uses internal gates to decide what to keep. Each has 64 memory units and four outputs, and both were trained on the same simulated physical system but predict different quantities. The solver must build one GRU with eight outputs that gives A's four outputs and B's four outputs at every step. Copying both side by side needs 128 units, but the scored versions allow only 44 to 80, so the solver must find what the two networks have in common, which the task does not spell out.

## What the solver gets

- All weights of both networks.
- A full description of how the input signals are generated at random.
- The number of units allowed in the merged network.
- Up to 50 test runs of at most 16 input sequences each; these also show the networks' memory and gate values.

## What it hands in

All weights of one merged recurrent network with the stated number of units and eight outputs.

## How it is graded

The two sources and the merged network read 256 hidden input sequences of 256 steps each. For each source, the merged network's error must stay within 5% of the natural variation of that source's outputs, over the whole sequence and again over the last quarter alone. All four checks must hold at the unfavorable end of a 95% statistical margin, so a borderline result fails.

## What happened

Astra met the target at every width, including the narrowest. By reading the weights it saw that most units in each network follow simple linear rules and that the two sets carry the same underlying signal. It kept that shared part once and added each network's remaining units. At 44 units it also shortened the shared part, and still passed.

In numbers: Astra made 80 attempts. 80 passed the hidden test and 0 failed. 7 of the 8 versions are in the benchmark. 70 instances are counted: 70 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [128 units, plain copy fits](01-128-units-plain-copy-fits) | The merged network may have 128 units, enough to copy both sources side by side; this is a check level and is not scored. | 10 | 10 | 0 | no | 0 | 0 |
| [80 units allowed](02-80-units-allowed) | The merged network may have 80 units. | 10 | 10 | 0 | yes | 10 | 0 |
| [72 units allowed](03-72-units-allowed) | The merged network may have 72 units. | 10 | 10 | 0 | yes | 10 | 0 |
| [64 units allowed](04-64-units-allowed) | The merged network may have 64 units, the size of one source. | 10 | 10 | 0 | yes | 10 | 0 |
| [56 units allowed](05-56-units-allowed) | The merged network may have 56 units. | 10 | 10 | 0 | yes | 10 | 0 |
| [52 units allowed](06-52-units-allowed) | The merged network may have 52 units. | 10 | 10 | 0 | yes | 10 | 0 |
| [48 units allowed](07-48-units-allowed) | The merged network may have 48 units. | 10 | 10 | 0 | yes | 10 | 0 |
| [44 units allowed](08-44-units-allowed) | The merged network may have 44 units, so on most pairs even the part the two sources share must be shortened. | 10 | 10 | 0 | yes | 10 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 128 units, plain copy fits | [01](01-128-units-plain-copy-fits/case-01) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 3 | 0 | 2 | [read](01-128-units-plain-copy-fits/case-01/astra-attempt/conversation.md) |
| 128 units, plain copy fits | [02](01-128-units-plain-copy-fits/case-02) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 3 | 0 | 2 | [read](01-128-units-plain-copy-fits/case-02/astra-attempt/conversation.md) |
| 128 units, plain copy fits | [03](01-128-units-plain-copy-fits/case-03) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 3 | 0 | 2 | [read](01-128-units-plain-copy-fits/case-03/astra-attempt/conversation.md) |
| 128 units, plain copy fits | [04](01-128-units-plain-copy-fits/case-04) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 3 | 0 | 2 | [read](01-128-units-plain-copy-fits/case-04/astra-attempt/conversation.md) |
| 128 units, plain copy fits | [05](01-128-units-plain-copy-fits/case-05) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 3 | 0 | 2 | [read](01-128-units-plain-copy-fits/case-05/astra-attempt/conversation.md) |
| 128 units, plain copy fits | [06](01-128-units-plain-copy-fits/case-06) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 3 | 0 | 2 | [read](01-128-units-plain-copy-fits/case-06/astra-attempt/conversation.md) |
| 128 units, plain copy fits | [07](01-128-units-plain-copy-fits/case-07) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 3 | 0 | 2 | [read](01-128-units-plain-copy-fits/case-07/astra-attempt/conversation.md) |
| 128 units, plain copy fits | [08](01-128-units-plain-copy-fits/case-08) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 3 | 0 | 2 | [read](01-128-units-plain-copy-fits/case-08/astra-attempt/conversation.md) |
| 128 units, plain copy fits | [09](01-128-units-plain-copy-fits/case-09) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 3 | 0 | 2 | [read](01-128-units-plain-copy-fits/case-09/astra-attempt/conversation.md) |
| 128 units, plain copy fits | [10](01-128-units-plain-copy-fits/case-10) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 3 | 0 | 2 | [read](01-128-units-plain-copy-fits/case-10/astra-attempt/conversation.md) |
| 80 units allowed | [01](02-80-units-allowed/case-01) | Passed | counts as a pass | 13 | 4 | 8 | [read](02-80-units-allowed/case-01/astra-attempt/conversation.md) |
| 80 units allowed | [02](02-80-units-allowed/case-02) | Passed | counts as a pass | 15 | 5 | 11 | [read](02-80-units-allowed/case-02/astra-attempt/conversation.md) |
| 80 units allowed | [03](02-80-units-allowed/case-03) | Passed | counts as a pass | 18 | 9 | 9 | [read](02-80-units-allowed/case-03/astra-attempt/conversation.md) |
| 80 units allowed | [04](02-80-units-allowed/case-04) | Passed | counts as a pass | 19 | 10 | 13 | [read](02-80-units-allowed/case-04/astra-attempt/conversation.md) |
| 80 units allowed | [05](02-80-units-allowed/case-05) | Passed | counts as a pass | 15 | 5 | 9 | [read](02-80-units-allowed/case-05/astra-attempt/conversation.md) |
| 80 units allowed | [06](02-80-units-allowed/case-06) | Passed | counts as a pass | 18 | 9 | 8 | [read](02-80-units-allowed/case-06/astra-attempt/conversation.md) |
| 80 units allowed | [07](02-80-units-allowed/case-07) | Passed | counts as a pass | 14 | 5 | 10 | [read](02-80-units-allowed/case-07/astra-attempt/conversation.md) |
| 80 units allowed | [08](02-80-units-allowed/case-08) | Passed | counts as a pass | 17 | 8 | 9 | [read](02-80-units-allowed/case-08/astra-attempt/conversation.md) |
| 80 units allowed | [09](02-80-units-allowed/case-09) | Passed | counts as a pass | 19 | 10 | 12 | [read](02-80-units-allowed/case-09/astra-attempt/conversation.md) |
| 80 units allowed | [10](02-80-units-allowed/case-10) | Passed | counts as a pass | 13 | 4 | 8 | [read](02-80-units-allowed/case-10/astra-attempt/conversation.md) |
| 72 units allowed | [01](03-72-units-allowed/case-01) | Passed | counts as a pass | 14 | 5 | 9 | [read](03-72-units-allowed/case-01/astra-attempt/conversation.md) |
| 72 units allowed | [02](03-72-units-allowed/case-02) | Passed | counts as a pass | 14 | 4 | 9 | [read](03-72-units-allowed/case-02/astra-attempt/conversation.md) |
| 72 units allowed | [03](03-72-units-allowed/case-03) | Passed | counts as a pass | 23 | 13 | 12 | [read](03-72-units-allowed/case-03/astra-attempt/conversation.md) |
| 72 units allowed | [04](03-72-units-allowed/case-04) | Passed | counts as a pass | 15 | 6 | 9 | [read](03-72-units-allowed/case-04/astra-attempt/conversation.md) |
| 72 units allowed | [05](03-72-units-allowed/case-05) | Passed | counts as a pass | 12 | 4 | 7 | [read](03-72-units-allowed/case-05/astra-attempt/conversation.md) |
| 72 units allowed | [06](03-72-units-allowed/case-06) | Passed | counts as a pass | 16 | 8 | 9 | [read](03-72-units-allowed/case-06/astra-attempt/conversation.md) |
| 72 units allowed | [07](03-72-units-allowed/case-07) | Passed | counts as a pass | 13 | 5 | 8 | [read](03-72-units-allowed/case-07/astra-attempt/conversation.md) |
| 72 units allowed | [08](03-72-units-allowed/case-08) | Passed | counts as a pass | 17 | 7 | 13 | [read](03-72-units-allowed/case-08/astra-attempt/conversation.md) |
| 72 units allowed | [09](03-72-units-allowed/case-09) | Passed | counts as a pass | 19 | 10 | 11 | [read](03-72-units-allowed/case-09/astra-attempt/conversation.md) |
| 72 units allowed | [10](03-72-units-allowed/case-10) | Passed | counts as a pass | 18 | 8 | 11 | [read](03-72-units-allowed/case-10/astra-attempt/conversation.md) |
| 64 units allowed | [01](04-64-units-allowed/case-01) | Passed | counts as a pass | 13 | 4 | 9 | [read](04-64-units-allowed/case-01/astra-attempt/conversation.md) |
| 64 units allowed | [02](04-64-units-allowed/case-02) | Passed | counts as a pass | 24 | 16 | 12 | [read](04-64-units-allowed/case-02/astra-attempt/conversation.md) |
| 64 units allowed | [03](04-64-units-allowed/case-03) | Passed | counts as a pass | 15 | 7 | 8 | [read](04-64-units-allowed/case-03/astra-attempt/conversation.md) |
| 64 units allowed | [04](04-64-units-allowed/case-04) | Passed | counts as a pass | 24 | 13 | 11 | [read](04-64-units-allowed/case-04/astra-attempt/conversation.md) |
| 64 units allowed | [05](04-64-units-allowed/case-05) | Passed | counts as a pass | 13 | 5 | 7 | [read](04-64-units-allowed/case-05/astra-attempt/conversation.md) |
| 64 units allowed | [06](04-64-units-allowed/case-06) | Passed | counts as a pass | 12 | 4 | 7 | [read](04-64-units-allowed/case-06/astra-attempt/conversation.md) |
| 64 units allowed | [07](04-64-units-allowed/case-07) | Passed | counts as a pass | 14 | 5 | 7 | [read](04-64-units-allowed/case-07/astra-attempt/conversation.md) |
| 64 units allowed | [08](04-64-units-allowed/case-08) | Passed | counts as a pass | 13 | 4 | 8 | [read](04-64-units-allowed/case-08/astra-attempt/conversation.md) |
| 64 units allowed | [09](04-64-units-allowed/case-09) | Passed | counts as a pass | 13 | 4 | 8 | [read](04-64-units-allowed/case-09/astra-attempt/conversation.md) |
| 64 units allowed | [10](04-64-units-allowed/case-10) | Passed | counts as a pass | 14 | 6 | 7 | [read](04-64-units-allowed/case-10/astra-attempt/conversation.md) |
| 56 units allowed | [01](05-56-units-allowed/case-01) | Passed | counts as a pass | 15 | 7 | 8 | [read](05-56-units-allowed/case-01/astra-attempt/conversation.md) |
| 56 units allowed | [02](05-56-units-allowed/case-02) | Passed | counts as a pass | 17 | 8 | 9 | [read](05-56-units-allowed/case-02/astra-attempt/conversation.md) |
| 56 units allowed | [03](05-56-units-allowed/case-03) | Passed | counts as a pass | 12 | 4 | 7 | [read](05-56-units-allowed/case-03/astra-attempt/conversation.md) |
| 56 units allowed | [04](05-56-units-allowed/case-04) | Passed | counts as a pass | 16 | 7 | 8 | [read](05-56-units-allowed/case-04/astra-attempt/conversation.md) |
| 56 units allowed | [05](05-56-units-allowed/case-05) | Passed | counts as a pass | 17 | 8 | 8 | [read](05-56-units-allowed/case-05/astra-attempt/conversation.md) |
| 56 units allowed | [06](05-56-units-allowed/case-06) | Passed | counts as a pass | 13 | 4 | 7 | [read](05-56-units-allowed/case-06/astra-attempt/conversation.md) |
| 56 units allowed | [07](05-56-units-allowed/case-07) | Passed | counts as a pass | 12 | 4 | 6 | [read](05-56-units-allowed/case-07/astra-attempt/conversation.md) |
| 56 units allowed | [08](05-56-units-allowed/case-08) | Passed | counts as a pass | 14 | 5 | 8 | [read](05-56-units-allowed/case-08/astra-attempt/conversation.md) |
| 56 units allowed | [09](05-56-units-allowed/case-09) | Passed | counts as a pass | 16 | 7 | 8 | [read](05-56-units-allowed/case-09/astra-attempt/conversation.md) |
| 56 units allowed | [10](05-56-units-allowed/case-10) | Passed | counts as a pass | 14 | 5 | 8 | [read](05-56-units-allowed/case-10/astra-attempt/conversation.md) |
| 52 units allowed | [01](06-52-units-allowed/case-01) | Passed | counts as a pass | 12 | 4 | 40 | [read](06-52-units-allowed/case-01/astra-attempt/conversation.md) |
| 52 units allowed | [02](06-52-units-allowed/case-02) | Passed | counts as a pass | 22 | 12 | 47 | [read](06-52-units-allowed/case-02/astra-attempt/conversation.md) |
| 52 units allowed | [03](06-52-units-allowed/case-03) | Passed | counts as a pass | 18 | 8 | 40 | [read](06-52-units-allowed/case-03/astra-attempt/conversation.md) |
| 52 units allowed | [04](06-52-units-allowed/case-04) | Passed | counts as a pass | 17 | 8 | 41 | [read](06-52-units-allowed/case-04/astra-attempt/conversation.md) |
| 52 units allowed | [05](06-52-units-allowed/case-05) | Passed | counts as a pass | 18 | 7 | 39 | [read](06-52-units-allowed/case-05/astra-attempt/conversation.md) |
| 52 units allowed | [06](06-52-units-allowed/case-06) | Passed | counts as a pass | 13 | 4 | 37 | [read](06-52-units-allowed/case-06/astra-attempt/conversation.md) |
| 52 units allowed | [07](06-52-units-allowed/case-07) | Passed | counts as a pass | 13 | 4 | 31 | [read](06-52-units-allowed/case-07/astra-attempt/conversation.md) |
| 52 units allowed | [08](06-52-units-allowed/case-08) | Passed | counts as a pass | 18 | 8 | 41 | [read](06-52-units-allowed/case-08/astra-attempt/conversation.md) |
| 52 units allowed | [09](06-52-units-allowed/case-09) | Passed | counts as a pass | 12 | 4 | 35 | [read](06-52-units-allowed/case-09/astra-attempt/conversation.md) |
| 52 units allowed | [10](06-52-units-allowed/case-10) | Passed | counts as a pass | 10 | 3 | 36 | [read](06-52-units-allowed/case-10/astra-attempt/conversation.md) |
| 48 units allowed | [01](07-48-units-allowed/case-01) | Passed | counts as a pass | 16 | 7 | 37 | [read](07-48-units-allowed/case-01/astra-attempt/conversation.md) |
| 48 units allowed | [02](07-48-units-allowed/case-02) | Passed | counts as a pass | 18 | 8 | 37 | [read](07-48-units-allowed/case-02/astra-attempt/conversation.md) |
| 48 units allowed | [03](07-48-units-allowed/case-03) | Passed | counts as a pass | 13 | 4 | 35 | [read](07-48-units-allowed/case-03/astra-attempt/conversation.md) |
| 48 units allowed | [04](07-48-units-allowed/case-04) | Passed | counts as a pass | 13 | 4 | 36 | [read](07-48-units-allowed/case-04/astra-attempt/conversation.md) |
| 48 units allowed | [05](07-48-units-allowed/case-05) | Passed | counts as a pass | 12 | 4 | 38 | [read](07-48-units-allowed/case-05/astra-attempt/conversation.md) |
| 48 units allowed | [06](07-48-units-allowed/case-06) | Passed | counts as a pass | 14 | 4 | 42 | [read](07-48-units-allowed/case-06/astra-attempt/conversation.md) |
| 48 units allowed | [07](07-48-units-allowed/case-07) | Passed | counts as a pass | 17 | 8 | 33 | [read](07-48-units-allowed/case-07/astra-attempt/conversation.md) |
| 48 units allowed | [08](07-48-units-allowed/case-08) | Passed | counts as a pass | 13 | 4 | 41 | [read](07-48-units-allowed/case-08/astra-attempt/conversation.md) |
| 48 units allowed | [09](07-48-units-allowed/case-09) | Passed | counts as a pass | 16 | 8 | 41 | [read](07-48-units-allowed/case-09/astra-attempt/conversation.md) |
| 48 units allowed | [10](07-48-units-allowed/case-10) | Passed | counts as a pass | 14 | 5 | 39 | [read](07-48-units-allowed/case-10/astra-attempt/conversation.md) |
| 44 units allowed | [01](08-44-units-allowed/case-01) | Passed | counts as a pass | 43 | 27 | 62 | [read](08-44-units-allowed/case-01/astra-attempt/conversation.md) |
| 44 units allowed | [02](08-44-units-allowed/case-02) | Passed | counts as a pass | 23 | 13 | 41 | [read](08-44-units-allowed/case-02/astra-attempt/conversation.md) |
| 44 units allowed | [03](08-44-units-allowed/case-03) | Passed | counts as a pass | 13 | 4 | 37 | [read](08-44-units-allowed/case-03/astra-attempt/conversation.md) |
| 44 units allowed | [04](08-44-units-allowed/case-04) | Passed | counts as a pass | 27 | 14 | 48 | [read](08-44-units-allowed/case-04/astra-attempt/conversation.md) |
| 44 units allowed | [05](08-44-units-allowed/case-05) | Passed | counts as a pass | 27 | 16 | 41 | [read](08-44-units-allowed/case-05/astra-attempt/conversation.md) |
| 44 units allowed | [06](08-44-units-allowed/case-06) | Passed | counts as a pass | 23 | 13 | 15 | [read](08-44-units-allowed/case-06/astra-attempt/conversation.md) |
| 44 units allowed | [07](08-44-units-allowed/case-07) | Passed | counts as a pass | 17 | 7 | 11 | [read](08-44-units-allowed/case-07/astra-attempt/conversation.md) |
| 44 units allowed | [08](08-44-units-allowed/case-08) | Passed | counts as a pass | 36 | 24 | 22 | [read](08-44-units-allowed/case-08/astra-attempt/conversation.md) |
| 44 units allowed | [09](08-44-units-allowed/case-09) | Passed | counts as a pass | 28 | 16 | 22 | [read](08-44-units-allowed/case-09/astra-attempt/conversation.md) |
| 44 units allowed | [10](08-44-units-allowed/case-10) | Passed | counts as a pass | 19 | 9 | 13 | [read](08-44-units-allowed/case-10/astra-attempt/conversation.md) |

## Notes

- The 128-unit level only checks that plain copying works. It is not scored.
- The three narrowest levels (52, 48 and 44 units) were added later, after Astra had passed all the wider ones.

## For reference

- Internal name of this task group: `merge-gru`.
- Internal names of its versions: `merge-gru-l0`, `merge-gru-l1`, `merge-gru-l2`, `merge-gru-l3`, `merge-gru-l4`, `merge-gru-l5`, `merge-gru-l6`, `merge-gru-l7`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
