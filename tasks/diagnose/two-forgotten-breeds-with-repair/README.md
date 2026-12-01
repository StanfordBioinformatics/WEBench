# Find two forgotten breeds and repair the classifier

*Category: Diagnose (find what is wrong with a network).*

Find which 2 of 12 breeds a photo classifier was made to forget, and repair its final layer so it recognises them again.

## The task

A photo classifier was trained on 12 pet breeds. Then one image-processing layer was trained further so that the classifier stops recognising two breeds; their photos now get other breeds' names. The solver must name the two forgotten breeds and also hand in a repaired final layer that wins the lost accuracy back. It may change only that final layer; the damaged layer stays as it is. It gets no photos, neither to find the breeds nor to check the repair.

## What the solver gets

- All weights of the damaged classifier (the numbers that define it) and the names of its 12 breeds.
- A description of the training and of the forgetting procedure, including which layer was retrained.
- Up to 50 test runs of the damaged classifier or of a draft repair, each on at most 16 inputs of the solver's own making; a run returns the 12 output scores.
- No photos and no copy of the layer before the damage.

## What it hands in

A list of the 12 breeds with exactly two marked as forgotten, and new weights for the final layer.

## How it is graded

Both parts must succeed. The two marked breeds must be exactly the two forgotten ones. And on 600 hidden test photos, the repaired classifier may be at most 4 percentage points less accurate than the original, undamaged classifier.

## What happened

No run met both requirements. Astra named the two forgotten breeds correctly on most networks, using a clue in the weights: the retrained layer no longer shows a regularity that training leaves in the other layers. Its repairs were calculated corrections to the final layer that it never tested, and all of them fell short of the required accuracy. It did not use a test run in any attempt.

In numbers: Astra made 5 attempts. 0 passed the hidden test and 5 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 18 | 0 | 35 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 15 | 0 | 32 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 16 | 0 | 30 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 15 | 0 | 28 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 20 | 0 | 32 | [read](case-05/astra-attempt/conversation.md) |

## Notes

- The misses are reported but not counted: no solution that follows the rules is known to meet both requirements, so it is open whether the task is fair.

## For reference

- Internal name of this task group: `hunt-w11-diagnose-unlearn`.
- Internal names of its versions: `hunt-w11-diagnose-unlearn`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
