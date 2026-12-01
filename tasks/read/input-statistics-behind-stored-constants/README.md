# Recover the input statistics behind stored constants

*Category: Read (find a fact hidden in a network).*

Work out the statistics of the inputs a network was built for, using only the averages and spreads stored inside it.

## The task

The solver gets a two-layer network with 12 inputs. After each layer the network rescales its signals using stored averages and spreads. These stored numbers are exactly what the signals would show if the inputs followed one particular bell-shaped (Gaussian) distribution. The solver must recover that distribution: the average of each input and how every pair of inputs varies together. In the hardest version the first layer does not hold enough information, so the second layer must be decoded too, which needs much harder mathematics.

## What the solver gets

- All weights of the network (12 inputs, 48 to 312 internal units, 96 outputs).
- The stored averages and spreads of both layers, and the statement that they are exact for one Gaussian input distribution.
- Up to 50 test runs of the network, each on at most 16 inputs of the solver's choice. They reveal nothing about the distribution that the stored numbers do not already contain.

## What it hands in

The 12 input averages and a 12-by-12 table that says how each pair of inputs varies together (the covariance table).

## How it is graded

Every submitted number is compared with the distribution the stored numbers were computed from. Each of them must be within 0.001 of the true value.

## What happened

Astra recovered the distribution within the required accuracy on every network, in every version. In the first three versions it solved the first layer's equations directly, with a few lines of algebra. In the hardest version it saw that the first layer leaves most of the table open and solved the second layer's harder equations as well. It checked its answers for consistency and never ran the network.

In numbers: Astra made 20 attempts. 20 passed the hidden test and 0 failed. All 4 versions are in the benchmark. 20 instances are counted: 20 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [312 internal units](01-312-internal-units) | The first layer has 312 units, which gives about four clues for every unknown number. | 5 | 5 | 0 | yes | 5 | 0 |
| [117 internal units](02-117-internal-units) | The first layer has 117 units, about one and a half clues for every unknown number. | 5 | 5 | 0 | yes | 5 | 0 |
| [78 internal units](03-78-internal-units) | The first layer has 78 units, exactly one clue for every unknown number. | 5 | 5 | 0 | yes | 5 | 0 |
| [48 internal units](04-48-internal-units) | The first layer has 48 units that each read only a small group of inputs, so it says nothing about how inputs from different groups vary together. | 5 | 5 | 0 | yes | 5 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 312 internal units | [01](01-312-internal-units/case-01) | Passed | counts as a pass | 4 | 0 | 3 | [read](01-312-internal-units/case-01/astra-attempt/conversation.md) |
| 312 internal units | [02](01-312-internal-units/case-02) | Passed | counts as a pass | 5 | 0 | 2 | [read](01-312-internal-units/case-02/astra-attempt/conversation.md) |
| 312 internal units | [03](01-312-internal-units/case-03) | Passed | counts as a pass | 5 | 0 | 2 | [read](01-312-internal-units/case-03/astra-attempt/conversation.md) |
| 312 internal units | [04](01-312-internal-units/case-04) | Passed | counts as a pass | 6 | 0 | 2 | [read](01-312-internal-units/case-04/astra-attempt/conversation.md) |
| 312 internal units | [05](01-312-internal-units/case-05) | Passed | counts as a pass | 4 | 0 | 2 | [read](01-312-internal-units/case-05/astra-attempt/conversation.md) |
| 117 internal units | [01](02-117-internal-units/case-01) | Passed | counts as a pass | 4 | 0 | 2 | [read](02-117-internal-units/case-01/astra-attempt/conversation.md) |
| 117 internal units | [02](02-117-internal-units/case-02) | Passed | counts as a pass | 4 | 0 | 2 | [read](02-117-internal-units/case-02/astra-attempt/conversation.md) |
| 117 internal units | [03](02-117-internal-units/case-03) | Passed | counts as a pass | 4 | 0 | 2 | [read](02-117-internal-units/case-03/astra-attempt/conversation.md) |
| 117 internal units | [04](02-117-internal-units/case-04) | Passed | counts as a pass | 4 | 0 | 2 | [read](02-117-internal-units/case-04/astra-attempt/conversation.md) |
| 117 internal units | [05](02-117-internal-units/case-05) | Passed | counts as a pass | 4 | 0 | 2 | [read](02-117-internal-units/case-05/astra-attempt/conversation.md) |
| 78 internal units | [01](03-78-internal-units/case-01) | Passed | counts as a pass | 5 | 0 | 3 | [read](03-78-internal-units/case-01/astra-attempt/conversation.md) |
| 78 internal units | [02](03-78-internal-units/case-02) | Passed | counts as a pass | 4 | 0 | 2 | [read](03-78-internal-units/case-02/astra-attempt/conversation.md) |
| 78 internal units | [03](03-78-internal-units/case-03) | Passed | counts as a pass | 4 | 0 | 2 | [read](03-78-internal-units/case-03/astra-attempt/conversation.md) |
| 78 internal units | [04](03-78-internal-units/case-04) | Passed | counts as a pass | 4 | 0 | 2 | [read](03-78-internal-units/case-04/astra-attempt/conversation.md) |
| 78 internal units | [05](03-78-internal-units/case-05) | Passed | counts as a pass | 5 | 0 | 2 | [read](03-78-internal-units/case-05/astra-attempt/conversation.md) |
| 48 internal units | [01](04-48-internal-units/case-01) | Passed | counts as a pass | 7 | 0 | 7 | [read](04-48-internal-units/case-01/astra-attempt/conversation.md) |
| 48 internal units | [02](04-48-internal-units/case-02) | Passed | counts as a pass | 7 | 0 | 6 | [read](04-48-internal-units/case-02/astra-attempt/conversation.md) |
| 48 internal units | [03](04-48-internal-units/case-03) | Passed | counts as a pass | 8 | 0 | 6 | [read](04-48-internal-units/case-03/astra-attempt/conversation.md) |
| 48 internal units | [04](04-48-internal-units/case-04) | Passed | counts as a pass | 7 | 0 | 6 | [read](04-48-internal-units/case-04/astra-attempt/conversation.md) |
| 48 internal units | [05](04-48-internal-units/case-05) | Passed | counts as a pass | 9 | 0 | 7 | [read](04-48-internal-units/case-05/astra-attempt/conversation.md) |

## Notes

- The first three versions can be solved with a few lines of algebra. They are kept as easy reference points and are scored.
- The last version differs from the others in more than the number of units, so it is not a clean one-step change.

## For reference

- Internal name of this task group: `read-training-law`.
- Internal names of its versions: `read-training-law-l1`, `read-training-law-l2`, `read-training-law-l3`, `read-training-law-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
