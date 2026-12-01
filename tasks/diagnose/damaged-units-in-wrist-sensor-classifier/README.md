# Restore damaged units in a wrist-sensor classifier

*Category: Diagnose (find what is wrong with a network).*

Find the three overwritten internal units of a network that recognises people from wrist-sensor recordings, and rebuild their weights.

## The task

The solver gets a network that tells which of 40 people wore a wrist device, from four hours of heart-rate and step-count readings. Every recording passes through a narrow layer of just 12 units. Three of these units were overwritten with units from another network trained the same way, picked so that they look ordinary. The solver must say which three are foreign and write new weights for them that restore the lost accuracy. It has no recordings, and nothing is publicly known about how these 40 people's signals look.

## What the solver gets

- All weights of the damaged network (96 input readings, a narrow layer of 12 units, two layers of 256 units, 40 outputs).
- A description of the input format, the training and how the damage was done.
- Up to 50 test runs of the damaged network or of a draft repair, each on at most 16 inputs; a run returns the 40 output scores.
- 200 unlabelled recordings that can be fed into test runs by number only; the solver never sees their values.
- No copy of the healthy network and no training recordings.

## What it hands in

A list of the 12 units with exactly three marked as damaged, and new incoming weights for those three units. All other units must stay exactly as they were.

## How it is graded

All parts must succeed. The three marked units must be exactly the damaged ones, and no other unit may be changed. On about 4,900 hidden recordings from later days of the same people, the repaired network may be at most 1 percentage point less accurate than the healthy original; a result too close to call fails.

## What happened

No run succeeded. In every run Astra marked the right three units, but not by the intended route: it noticed that some untouched weights still held their exact random starting values, found the random seed that produced them and regenerated the network's starting weights. The foreign units were the ones that no longer resembled their own starting values. It then rebuilt the three units from those starting values and from the weights of later layers, but every repair stayed several points short of the required accuracy. It never used a test run.

In numbers: Astra made 5 attempts. 0 passed the hidden test and 5 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 29 | 0 | 50 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 41 | 0 | 73 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 38 | 0 | 58 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 30 | 0 | 42 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 30 | 0 | 51 | [read](case-05/astra-attempt/conversation.md) |

## Notes

- The misses are reported but not counted. The designers themselves doubt that the repair is possible without the private recordings.
- Finding the units through the random seed exploits how the files were made, not the network. The task would have to be rebuilt with a seed that cannot be found before a result could count.

## For reference

- Internal name of this task group: `hunt-w7-diagnose-wear`.
- Internal names of its versions: `hunt-w7-diagnose-wear`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
