# Build a cat-versus-horse classifier with unusual layers

*Category: Construct (build a network from a description).*

Write every weight of a cat-versus-horse image classifier whose layers use unusual functions, without seeing a single photo.

## The task

This is the cat-versus-horse task with a stranger network. The solver again gets only a layout and the two class names and must write all 7,882 weights by hand, with no photos and no training. Here the layers do not use the standard ReLU unit. They use a zig-zag wave, sine waves, absolute values and a step that multiplies the outputs of two filters. The solver must both tame these functions and design useful detectors from general knowledge.

## What the solver gets

- The exact layout of the network: a deep stack of small image filters, each followed by one of the unusual functions, and a final layer that produces two scores.
- The formula of every function, and how a photo is turned into numbers.
- No photos, no labels and no other network.
- It may run its own draft on images it makes itself, a limited number of times.
- The rules forbid training the network or tuning it against example images.

## What it hands in

All 7,882 weights and offsets of the network.

## How it is graded

The network is run on 2,000 hidden photos of cats and horses. It passes if it names the right class on at least 78.6% of them. A tie between the two scores counts as wrong.

## What happened

Astra's one attempt missed the pass mark. It first chose scales and offsets so that each unusual function behaves almost like a straight line or an absolute value. On top of that it hand-wrote detectors for color contrasts, brightness, edges and fine texture, and combined them with a hand-chosen score. It handed the network in without running it.

In numbers: Astra made 1 attempt. 0 passed the hidden test and 1 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Failed | not scored, this version is not in the benchmark: single trial case | 3 | 0 | 16 | [read](case-01/astra-attempt/conversation.md) |

## Notes

- This task has a single case, fewer than the five needed for scoring, so it is excluded from the results.
- It is not known whether any hand-written design can reach this pass mark. Earlier hand designs reached about 55% to 61%, and the reference network was trained on photos.
- With one case each, this pilot and its standard-layer twin cannot show whether unusual layers make the task harder.

## For reference

- Internal name of this task group: `construct__vision__nonstandard`.
- Internal names of its versions: `construct__vision__nonstandard__l0`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
