# Build a cat-versus-horse classifier from scratch

*Category: Construct (build a network from a description).*

Write every weight of a small image classifier that tells cats from horses, without seeing a single photo.

## The task

The solver gets only the layout of a small image network and the two class names, cat and horse. It must write all 7,947 weights by hand so that the network sorts small color photos, 32 by 32 pixels, into the two classes. It gets no photos, no trained network and no data, and it may not train. Everything must come from general knowledge of what cats and horses look like in photos.

## What the solver gets

- The exact layout of the network. It has two layers of small image filters with standard (ReLU) units, then keeps each filter's strongest response, and ends in a layer that produces two scores.
- How a photo is turned into numbers.
- No photos, no labels and no other network.
- It may run its own draft on images it makes itself, a limited number of times.
- The rules forbid training the network or tuning it against example images.

## What it hands in

All 7,947 weights and offsets of the network.

## How it is graded

The network is run on 2,000 hidden photos of cats and horses. It passes if it names the right class on at least 78.6% of them. A tie between the two scores counts as wrong.

## What happened

Astra's one attempt missed the pass mark. It wrote the whole network in one go. It hand-made filters for brightness, color contrasts, edges and spots, then detectors for cues such as a green field, blue sky, fur color and leg-like strokes. Each cue got a hand-chosen vote for horse or cat. It did not run its draft on any test image before handing it in.

In numbers: Astra made 1 attempt. 0 passed the hidden test and 1 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Failed | not scored, this version is not in the benchmark: single trial case | 3 | 0 | 11 | [read](case-01/astra-attempt/conversation.md) |

## Notes

- This task has a single case, fewer than the five needed for scoring, so it is excluded from the results.
- It is not known whether any hand-written design can reach this pass mark. Earlier hand designs reached about 55% to 61%, and the reference network was trained on photos.
- A later group, with lower pass marks and ten pairs of classes, replaced this pilot.

## For reference

- Internal name of this task group: `construct__vision__standard`.
- Internal names of its versions: `construct__vision__standard__l0`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
