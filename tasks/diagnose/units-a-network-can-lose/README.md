# Find units a network can lose

*Category: Diagnose (find what is wrong with a network).*

Say exactly which internal units of a network can be switched off, alone or in pairs, without ever changing its output.

## The task

The solver gets a ReLU network, the most common kind of neural network, with 12 inputs, two layers of internal units and one output, and an allowed range for each input. A unit is 'removable' if switching it off, alone or together with one other unit, never changes the output anywhere in that range. The solver must list every removable unit, without being told how many there are. The builders hid traps: units that switch on only in about a billionth of the range, and pairs of units that cancel each other almost, but not quite.

## What the solver gets

- All weights of the network (the numbers that define it); it has 384, 1,536 or 3,072 internal units, depending on the version.
- The allowed range of each of the 12 inputs.
- The exact definition of a removable unit.
- Up to 50 test runs of the network, each on at most 16 inputs of the solver's choice inside the range; a run returns the output and the activity of the second layer of units.

## What it hands in

A list with one entry per internal unit: 1 if the unit is removable, 0 if it is not.

## How it is graded

The list is compared with the true set of removable units, which the builders proved for each network. Every entry must be right. One wrongly marked unit fails the attempt.

## What happened

Astra gave the exact set of removable units on every network, at every size. Each time it began by grouping units that respond to the same combination of inputs, which made the network simple enough to analyse exactly. It then proved which units can never switch on by solving small exact optimisation problems, and found the cancelling pairs from matching weights. It almost never used a test run.

In numbers: Astra made 15 attempts. 15 passed the hidden test and 0 failed. 2 of the 3 versions are in the benchmark. 9 instances are counted: 9 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [384 internal units](01-384-internal-units) | The smallest network, with 192 units in each of its two layers. | 5 | 5 | 0 | no | 0 | 0 |
| [1,536 internal units](02-1-536-internal-units) | A larger network, with 768 units in each of its two layers. | 5 | 5 | 0 | yes | 4 | 0 |
| [3,072 internal units](03-3-072-internal-units) | The largest network, with 1,536 units in each of its two layers. | 5 | 5 | 0 | yes | 5 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 384 internal units | [01](01-384-internal-units/case-01) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 14 | 0 | 14 | [read](01-384-internal-units/case-01/astra-attempt/conversation.md) |
| 384 internal units | [02](01-384-internal-units/case-02) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 17 | 0 | 15 | [read](01-384-internal-units/case-02/astra-attempt/conversation.md) |
| 384 internal units | [03](01-384-internal-units/case-03) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 15 | 0 | 13 | [read](01-384-internal-units/case-03/astra-attempt/conversation.md) |
| 384 internal units | [04](01-384-internal-units/case-04) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 14 | 0 | 14 | [read](01-384-internal-units/case-04/astra-attempt/conversation.md) |
| 384 internal units | [05](01-384-internal-units/case-05) | Passed | not scored, this version is not in the benchmark: a simple generic method solves this case | 15 | 0 | 18 | [read](01-384-internal-units/case-05/astra-attempt/conversation.md) |
| 1,536 internal units | [01](02-1-536-internal-units/case-01) | Passed | counts as a pass | 17 | 0 | 19 | [read](02-1-536-internal-units/case-01/astra-attempt/conversation.md) |
| 1,536 internal units | [02](02-1-536-internal-units/case-02) | Passed | counts as a pass | 17 | 0 | 17 | [read](02-1-536-internal-units/case-02/astra-attempt/conversation.md) |
| 1,536 internal units | [03](02-1-536-internal-units/case-03) | Passed | counts as a pass | 19 | 0 | 18 | [read](02-1-536-internal-units/case-03/astra-attempt/conversation.md) |
| 1,536 internal units | [04](02-1-536-internal-units/case-04) | Passed, but broke a rule | not counted: the attempt did not follow the rules | 15 | 0 | 15 | [read](02-1-536-internal-units/case-04/astra-attempt/conversation.md) |
| 1,536 internal units | [05](02-1-536-internal-units/case-05) | Passed | counts as a pass | 19 | 0 | 19 | [read](02-1-536-internal-units/case-05/astra-attempt/conversation.md) |
| 3,072 internal units | [01](03-3-072-internal-units/case-01) | Passed | counts as a pass | 17 | 0 | 20 | [read](03-3-072-internal-units/case-01/astra-attempt/conversation.md) |
| 3,072 internal units | [02](03-3-072-internal-units/case-02) | Passed | counts as a pass | 15 | 0 | 19 | [read](03-3-072-internal-units/case-02/astra-attempt/conversation.md) |
| 3,072 internal units | [03](03-3-072-internal-units/case-03) | Passed | counts as a pass | 19 | 0 | 23 | [read](03-3-072-internal-units/case-03/astra-attempt/conversation.md) |
| 3,072 internal units | [04](03-3-072-internal-units/case-04) | Passed | counts as a pass | 22 | 0 | 27 | [read](03-3-072-internal-units/case-04/astra-attempt/conversation.md) |
| 3,072 internal units | [05](03-3-072-internal-units/case-05) | Passed | counts as a pass | 21 | 2 | 20 | [read](03-3-072-internal-units/case-05/astra-attempt/conversation.md) |

## Notes

- The smallest version is set aside as too easy: an audit found that a standard optimisation program settles it without any insight into the network. Astra's runs on it are not scored.
- One run on the 1,536-unit version gave the right answer but worked out the network's activity at chosen inputs in its own code, which the rules allow only through test runs. It is not counted as a success.

## For reference

- Internal name of this task group: `diagnose-dead-set`.
- Internal names of its versions: `diagnose-dead-set-l2`, `diagnose-dead-set-l3`, `diagnose-dead-set-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
