# Rebuild a photo classifier in an unusual network

*Category: Convert (rewrite a network in a different form).*

Rebuild a small two-class photo classifier in a ten-layer network with unusual units, keeping its predictions, without any example images.

## The task

The solver gets a small photo classifier with two outputs, built from two filter layers with ReLU units (units that pass positive numbers and turn negative ones into zero). It must write the weights of a much deeper network with a fixed, unusual layout. Its ten layers use triangle waves, sine, absolute value and other curves, multiply two filter results together, and use filter shapes that differ from the original's. The new network must classify real photos about as well as the original and mostly agree with it. No photos, labels or image statistics are given.

## What the solver gets

- All weights of the original classifier.
- The exact layout of the new network (about 7,900 numbers to fill in).
- No images, no labels and no statistics of real images.
- Up to 50 test runs of the original or of its own candidates, each on at most 16 images that the solver builds itself. A run returns the two scores only.

## What it hands in

All weights of the new network.

## How it is graded

The new network is run on 512 hidden photos of the original's two classes. It must classify at least 72% of them correctly and pick the same class as the original on at least 78% of them. Both marks are checked as plain percentages on this one fixed set of photos.

## What happened

Astra's only attempt missed both marks. It built the new weights with mathematical identities: it rewrote the ReLU units with absolute values, merged the shrinking steps into the filters and passed signals through the wavy layers at a tiny scale. It also approximated the original filters to fit the new filter shapes. The result classified 62% of the hidden photos correctly and agreed with the original on 69%.

In numbers: Astra made 1 attempt. 0 passed the hidden test and 1 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Failed | not scored, this version is not in the benchmark: single trial case | 31 | 8 | 59 | [read](case-01/astra-attempt/conversation.md) |

## Notes

- This is an older pilot with a single network. It is excluded from scoring, because the benchmark requires at least five networks per task.
- It has not been shown that this task can be solved with the allowed methods.

## For reference

- Internal name of this task group: `transfer__vision__nonstandard`.
- Internal names of its versions: `transfer__vision__nonstandard__l0`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
