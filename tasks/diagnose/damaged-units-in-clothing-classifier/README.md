# Restore damaged units in a clothing classifier

*Category: Diagnose (find what is wrong with a network).*

Find the three overwritten internal units of a clothing classifier and rebuild their weights without any training pictures.

## The task

The solver gets a small classifier that sorts pictures of clothing into ten kinds (trained on the public Fashion-MNIST pictures). Every picture passes through a narrow layer of just 12 units. Three of these units were overwritten with units from another classifier trained the same way, picked so that they look ordinary. The solver must say which three units are foreign and write new weights for them that restore the lost accuracy. Switching the three units off is not enough: their weights must be rebuilt, without any clothing pictures to learn from.

## What the solver gets

- All weights of the damaged classifier (784 pixel inputs, a narrow layer of 12 units, a layer of 64 units, 10 outputs).
- A description of how it was trained and how the damage was done.
- Up to 50 test runs of the damaged classifier or of a draft repair, each on at most 16 inputs; a run returns the 10 output scores.
- 200 unlabelled clothing pictures that can be fed into test runs by number only; the solver never sees their pixels.
- No copy of the healthy classifier and no training pictures.

## What it hands in

A list of the 12 units with exactly three marked as damaged, and new incoming weights for those three units. All other units must stay exactly as they were.

## How it is graded

All parts must succeed. The three marked units must be exactly the damaged ones, and no other unit may be changed. On 10,000 hidden test pictures, the repaired classifier may be at most 1 percentage point less accurate than the healthy original; a result too close to call fails.

## What happened

No run succeeded. Astra looked for the foreign units by checking whether each unit's incoming weights fit the weights that read from it in the next layer, which picked the right three units on only one network. It then rebuilt the marked units as blends of the other units, which left accuracy far below the healthy classifier in every run. It never used a test run and never tried drawing garments from general knowledge, the route the designers had in mind.

In numbers: Astra made 5 attempts. 0 passed the hidden test and 5 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 30 | 0 | 55 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 26 | 0 | 37 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 21 | 0 | 25 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 26 | 0 | 43 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 25 | 0 | 41 | [read](case-05/astra-attempt/conversation.md) |

## Notes

- The misses are reported but not counted: no solution that follows the rules is known to find and rebuild the units, so it is open whether the task is fair.
- The healthy values of the overwritten units grew from a random seed that can be found by search. Astra did not use this here, but the task would have to be rebuilt before a result could count.

## For reference

- Internal name of this task group: `hunt-w6-diagnose-fmnist`.
- Internal names of its versions: `hunt-w6-diagnose-fmnist`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
