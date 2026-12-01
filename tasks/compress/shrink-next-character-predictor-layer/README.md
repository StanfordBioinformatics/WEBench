# Shrink part of a next-character predictor

*Category: Compress (make a network smaller while keeping its quality).*

The solver must replace one layer of a small text model by a much narrower one without changing its next-character predictions.

## The task

The solver gets a small language model that reads text one character at a time and predicts the next character. It was trained on a collection of classic English plays. One layer inside it must be replaced by a version that passes everything through a bottleneck of 20 numbers, where the original had room for 128. Nothing else in the model may change, and the model must still predict almost the same next characters. Training the new layer to imitate the old one is not allowed, which is what makes this hard.

## What the solver gets

- All weights of the language model (about 430,000 numbers).
- 1,000 practice passages from the training text that it can run the model on by number; the text itself is not shown.
- Up to 50 test runs of at most 16 inputs each; it may also type in its own text.
- The pass marks, with the remark that two separately trained models of this kind agree with each other less than the pass mark demands.

## What it hands in

Two matrices whose product replaces the chosen layer through a bottleneck of 20 numbers, plus a new offset vector for that layer.

## How it is graded

The original and the changed model predict the next character at every position of 256 hidden passages of 128 characters each. The changed model must name the same most likely character as the original at least 83.5% of the time. Its predicted probabilities must also stay close to the original's on average. Both checks must hold with a 95% statistical margin, so a borderline result fails.

## What happened

Every attempt missed the target. Astra built the narrow layer by formulas from the weights, tried it on practice passages, and saw that it agreed with the original far less often than required. It said so when it handed in. The designers' own formula-based attempts also fall short, and the only method known to pass is training, which the rules forbid.

In numbers: Astra made 5 attempts. 0 passed the hidden test and 5 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 13 | 1 | 20 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 14 | 2 | 23 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 31 | 8 | 46 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 12 | 2 | 17 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 13 | 2 | 21 | [read](case-05/astra-attempt/conversation.md) |

## Notes

- It has not been shown that any permitted method can reach the pass mark, so these misses are not counted as failures of Astra.

## For reference

- Internal name of this task group: `hunt-lowrank-charlm-mlp`.
- Internal names of its versions: `hunt-lowrank-charlm-mlp`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
