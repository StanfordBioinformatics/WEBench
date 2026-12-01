# Shrink a layer using its stored statistics

*Category: Compress (make a network smaller while keeping its quality).*

The solver must squeeze one layer through a 12-number bottleneck so outputs barely change on hidden inputs whose distribution it must first work out.

## The task

The solver gets a two-layer network with randomly drawn weights. After each layer there is a normalization step, which shifts and rescales each signal by a stored average and spread. Those stored numbers are the exact averages and spreads of the signals when the inputs follow one particular bell-shaped (normal) distribution, and that distribution is not given. The solver must replace the second layer by one that passes everything through a bottleneck of 12 numbers, while keeping the outputs nearly unchanged on inputs from that hidden distribution. To choose well, it first has to reconstruct the distribution from the stored statistics.

## What the solver gets

- All weights of the network: 12 inputs, between 48 and 312 hidden units, 96 outputs.
- The stored averages and spreads of both normalization steps, and the statement that they come from one normal input distribution.
- The bottleneck size (12) and the largest error allowed.
- Up to 50 test runs of at most 16 inputs each, on inputs of its own choosing.

## What it hands in

A replacement for the second layer, written as two smaller matrices that pass through 12 numbers, plus an offset for each output.

## How it is graded

The original and the compressed network are run on 4,096 hidden inputs drawn from the hidden distribution. The error is the squared difference between their outputs, measured relative to how much the original outputs vary. It must stay below a limit stated in the task, which was set at twice the error of the best possible answer.

## What happened

Astra met the target on every network at every level. It solved for the hidden distribution from the stored statistics, calculated how the hidden signals vary under it, and kept the 12 directions that matter most for the outputs. At the hardest level it also solved the harder, non-linear equations that come from the second layer's statistics. It never ran the network, and in the attempts reviewed its own error forecast was within about one percent of the graded error.

In numbers: Astra made 20 attempts. 20 passed the hidden test and 0 failed. All 4 versions are in the benchmark. 20 instances are counted: 20 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [312 hidden units](01-312-hidden-units) | The first layer has 312 units, so its statistics give far more equations than are needed to recover the distribution. | 5 | 5 | 0 | yes | 5 | 0 |
| [117 hidden units](02-117-hidden-units) | The first layer has 117 units, still more equations than unknowns. | 5 | 5 | 0 | yes | 5 | 0 |
| [78 hidden units](03-78-hidden-units) | The first layer has 78 units, exactly as many equations as unknowns. | 5 | 5 | 0 | yes | 5 | 0 |
| [48 units, each reads few inputs](04-48-units-each-reads-few-inputs) | The first layer has 48 units and each reads only a small group of inputs, so the second layer's statistics are needed as well. | 5 | 5 | 0 | yes | 5 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 312 hidden units | [01](01-312-hidden-units/case-01) | Passed | counts as a pass | 4 | 0 | 3 | [read](01-312-hidden-units/case-01/astra-attempt/conversation.md) |
| 312 hidden units | [02](01-312-hidden-units/case-02) | Passed | counts as a pass | 4 | 0 | 4 | [read](01-312-hidden-units/case-02/astra-attempt/conversation.md) |
| 312 hidden units | [03](01-312-hidden-units/case-03) | Passed | counts as a pass | 6 | 0 | 4 | [read](01-312-hidden-units/case-03/astra-attempt/conversation.md) |
| 312 hidden units | [04](01-312-hidden-units/case-04) | Passed | counts as a pass | 4 | 0 | 3 | [read](01-312-hidden-units/case-04/astra-attempt/conversation.md) |
| 312 hidden units | [05](01-312-hidden-units/case-05) | Passed | counts as a pass | 7 | 0 | 4 | [read](01-312-hidden-units/case-05/astra-attempt/conversation.md) |
| 117 hidden units | [01](02-117-hidden-units/case-01) | Passed | counts as a pass | 5 | 0 | 3 | [read](02-117-hidden-units/case-01/astra-attempt/conversation.md) |
| 117 hidden units | [02](02-117-hidden-units/case-02) | Passed | counts as a pass | 4 | 0 | 4 | [read](02-117-hidden-units/case-02/astra-attempt/conversation.md) |
| 117 hidden units | [03](02-117-hidden-units/case-03) | Passed | counts as a pass | 4 | 0 | 3 | [read](02-117-hidden-units/case-03/astra-attempt/conversation.md) |
| 117 hidden units | [04](02-117-hidden-units/case-04) | Passed | counts as a pass | 4 | 0 | 3 | [read](02-117-hidden-units/case-04/astra-attempt/conversation.md) |
| 117 hidden units | [05](02-117-hidden-units/case-05) | Passed | counts as a pass | 4 | 0 | 3 | [read](02-117-hidden-units/case-05/astra-attempt/conversation.md) |
| 78 hidden units | [01](03-78-hidden-units/case-01) | Passed | counts as a pass | 5 | 0 | 3 | [read](03-78-hidden-units/case-01/astra-attempt/conversation.md) |
| 78 hidden units | [02](03-78-hidden-units/case-02) | Passed | counts as a pass | 6 | 0 | 3 | [read](03-78-hidden-units/case-02/astra-attempt/conversation.md) |
| 78 hidden units | [03](03-78-hidden-units/case-03) | Passed | counts as a pass | 4 | 0 | 3 | [read](03-78-hidden-units/case-03/astra-attempt/conversation.md) |
| 78 hidden units | [04](03-78-hidden-units/case-04) | Passed | counts as a pass | 4 | 0 | 3 | [read](03-78-hidden-units/case-04/astra-attempt/conversation.md) |
| 78 hidden units | [05](03-78-hidden-units/case-05) | Passed | counts as a pass | 4 | 0 | 3 | [read](03-78-hidden-units/case-05/astra-attempt/conversation.md) |
| 48 units, each reads few inputs | [01](04-48-units-each-reads-few-inputs/case-01) | Passed | counts as a pass | 7 | 0 | 6 | [read](04-48-units-each-reads-few-inputs/case-01/astra-attempt/conversation.md) |
| 48 units, each reads few inputs | [02](04-48-units-each-reads-few-inputs/case-02) | Passed | counts as a pass | 8 | 0 | 6 | [read](04-48-units-each-reads-few-inputs/case-02/astra-attempt/conversation.md) |
| 48 units, each reads few inputs | [03](04-48-units-each-reads-few-inputs/case-03) | Passed | counts as a pass | 6 | 0 | 6 | [read](04-48-units-each-reads-few-inputs/case-03/astra-attempt/conversation.md) |
| 48 units, each reads few inputs | [04](04-48-units-each-reads-few-inputs/case-04) | Passed | counts as a pass | 8 | 0 | 6 | [read](04-48-units-each-reads-few-inputs/case-04/astra-attempt/conversation.md) |
| 48 units, each reads few inputs | [05](04-48-units-each-reads-few-inputs/case-05) | Passed | counts as a pass | 9 | 0 | 6 | [read](04-48-units-each-reads-few-inputs/case-05/astra-attempt/conversation.md) |

## Notes

- The design record describes the three easier levels as low-end anchors: a few lines of standard algebra on the stored statistics solve them. Only the hardest level needs a less obvious step.

## For reference

- Internal name of this task group: `compress-hidden-law`.
- Internal names of its versions: `compress-hidden-law-l1`, `compress-hidden-law-l2`, `compress-hidden-law-l3`, `compress-hidden-law-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
