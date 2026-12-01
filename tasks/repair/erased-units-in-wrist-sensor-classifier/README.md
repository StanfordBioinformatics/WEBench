# Rebuild four erased units in a wrist-sensor classifier

*Category: Repair (fix a damaged network).*

Restore four erased internal units of a network that recognises 40 people from wrist-sensor recordings.

## The task

The solver gets a network that tells which of 40 people wore a wrist device, from four hours of heart-rate and step-count recordings. The network squeezes its signals through a narrow middle layer of 16 units. A fault set the incoming weights of four of those units to zero, and the solver is told which four. It must write new weights for them so that the network is again almost as accurate as before. It has no recordings to look at and no healthy copy, and training or fitting is not allowed.

## What the solver gets

- All weights of the damaged network (about 54,000 numbers), with the four erased rows set to zero.
- Which four units were erased.
- A description of the recordings and of how the network was trained.
- 200 unlabelled recordings of the same people, which can be fed to the network in test runs but not looked at.
- Up to 50 test runs of the damaged network or a draft answer, on at most 16 inputs each.

## What it hands in

New incoming weights and offsets for the four erased units.

## How it is graded

The repaired network is run on about 4,800 hidden recordings from later days of the same people. Its accuracy is compared with the healthy network's on the same recordings. It passes when it is at most 2 percentage points below the healthy network with 95% confidence.

## What happened

Astra missed on every network by a wide margin, roughly 6 to 12 points below the healthy network. It tried to infer the lost weights from patterns in the surviving weights of the neighbouring layers. In some attempts it instead searched for the random seed that had produced the network's starting values. It found the seed twice and still missed the target. Whether the lost units can be rebuilt at all from the allowed information is unresolved.

In numbers: Astra made 5 attempts. 0 passed the hidden test and 5 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 41 | 0 | 68 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 20 | 0 | 29 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 39 | 0 | 65 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 26 | 0 | 36 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 29 | 0 | 41 | [read](case-05/astra-attempt/conversation.md) |

## Notes

- These misses are not counted as failures, because no allowed solution has been shown to exist.
- The networks started from random values that can be regenerated from a guessable seed, so the task must be rebuilt before any result on it can count.

## For reference

- Internal name of this task group: `hunt-w7-repair-wear3`.
- Internal names of its versions: `hunt-w7-repair-wear3`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
