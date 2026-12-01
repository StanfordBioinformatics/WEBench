# Predict a classifier's favorite among ten breeds

*Category: Construct (build a network from a description).*

Build a small network that predicts which of ten chosen breeds a larger classifier scores highest on each photo.

## The task

The solver gets a photo classifier trained on 20 cat and dog breeds and a list of ten of its outputs. It must write all weights of a much smaller network of a different design. For every photo, the small network must name which of the ten listed breeds the big classifier scores highest, even when the photo shows another breed. The solver has no photos and may not train the small network to copy the big one. The two networks have different layer shapes, so weights cannot simply be copied across.

## What the solver gets

- All weights of the 20-breed classifier and a description of its layers. The breeds are not named; the solver is only told which outputs are cats and which are dogs.
- The list of ten outputs to choose among.
- The exact layout of the small network to fill in, about 69,000 numbers.
- No photos. It may run the classifier and its own draft on images it makes itself (up to 800 runs).
- The rules forbid training the small network or tuning it against the classifier's outputs.

## What it hands in

All weights and offsets of the small network.

## How it is graded

The small network is run on about 1,000 hidden photos of all 20 breeds. It passes if its answer matches the big classifier's choice among the ten on at least 38% of photos, cleared with 95% statistical confidence. A constant answer matches on about 10% to 25% of photos.

## What happened

All of Astra's attempts missed. It compressed the big classifier layer by layer using only the weights: it resized filters, merged similar channels and estimated typical signal levels from the stored offsets. It almost never ran either network. The result matched the big classifier about as often as a constant answer would.

In numbers: Astra made 5 attempts. 0 passed the hidden test and 5 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 11 | 0 | 39 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 23 | 0 | 59 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 17 | 0 | 46 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 16 | 0 | 50 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 20 | 1 | 64 | [read](case-05/astra-attempt/conversation.md) |

## Notes

- No allowed method is known to reach the pass mark without photos. Even tuning the small network on made-up images, which the rules forbid, reaches only 27% to 37%. The misses are therefore not counted as failures.
- This is an exploratory task from an earlier search for hard tasks.

## For reference

- Internal name of this task group: `hunt-w11-construct-subtop`.
- Internal names of its versions: `hunt-w11-construct-subtop`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
