# Rebuild an image classifier with wave-shaped units

*Category: Convert (rewrite a network in a different form).*

Rewrite a small image classifier so that smooth wave-shaped units replace its ReLU units, while its outputs on real images stay nearly the same.

## The task

The solver gets a small trained image classifier with two outputs. It is built from ReLU units, which pass positive numbers and turn negative ones into zero. The solver must write the weights of a network with no ReLU: each one is replaced by a mix of smooth, wavy functions called Snake units. The new network must give nearly the same scores as the original on real images. A wavy function can imitate the sharp bend of a ReLU only over a limited range, so the solver must find out how large the signals inside the network get, without ever seeing the images.

## What the solver gets

- All weights of the original classifier: two filter layers and a final layer.
- The exact layout of the new network, including how many wavy units each ReLU may be replaced by (16, or 8 in the harder version).
- A starting measurement: how large the internal signals of the original get on 16 practice images.
- 128 practice images that it can run networks on by number but cannot look at. It may also run networks on images it builds itself.
- A budget of 50 test runs, each on at most 16 inputs; the task text says that the starting measurement already uses 16 of them. A run returns the scores and, on request, a few summary numbers about the internal signals.

## What it hands in

All weights of the new network, including the settings of every wavy unit.

## How it is graded

Both networks are run on 128 hidden images of the same kind as the practice images. The new network must pick the same class as the original on at least 98% of them. Its scores must also stay close to the original's, with an overall error of at most 5%.

## What happened

Astra passed both versions. It copied the filter weights and replaced each ReLU by a wave series worked out with mathematics, not by trial and error. It set the range of each series somewhat wider than the signal sizes measured on the practice images. In the harder version it also merged the shrinking step into the next layer exactly and rebuilt the final read-out with an algebraic identity. It then checked its finished answer on the practice images, which behave much like the hidden ones.

In numbers: Astra made 10 attempts. 10 passed the hidden test and 0 failed. All 2 versions are in the benchmark. 10 instances are counted: 10 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [wavy units only](01-wavy-units-only) | Only the units change: each ReLU becomes a mix of 16 wavy units, and the rest of the layout is kept. | 5 | 5 | 0 | yes | 5 | 0 |
| [wavy units plus layout changes](02-wavy-units-plus-layout-changes) | Each ReLU becomes a mix of only 8 wavy units, the first shrinking step is merged into the next filter layer, and the final read-out uses a different operation (largest value minus average). | 5 | 5 | 0 | yes | 5 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| wavy units only | [01](01-wavy-units-only/case-01) | Passed | counts as a pass | 22 | 16 | 11 | [read](01-wavy-units-only/case-01/astra-attempt/conversation.md) |
| wavy units only | [02](01-wavy-units-only/case-02) | Passed | counts as a pass | 22 | 16 | 8 | [read](01-wavy-units-only/case-02/astra-attempt/conversation.md) |
| wavy units only | [03](01-wavy-units-only/case-03) | Passed | counts as a pass | 22 | 16 | 9 | [read](01-wavy-units-only/case-03/astra-attempt/conversation.md) |
| wavy units only | [04](01-wavy-units-only/case-04) | Passed | counts as a pass | 22 | 16 | 10 | [read](01-wavy-units-only/case-04/astra-attempt/conversation.md) |
| wavy units only | [05](01-wavy-units-only/case-05) | Passed | counts as a pass | 27 | 16 | 13 | [read](01-wavy-units-only/case-05/astra-attempt/conversation.md) |
| wavy units plus layout changes | [01](02-wavy-units-plus-layout-changes/case-01) | Passed | counts as a pass | 24 | 16 | 16 | [read](02-wavy-units-plus-layout-changes/case-01/astra-attempt/conversation.md) |
| wavy units plus layout changes | [02](02-wavy-units-plus-layout-changes/case-02) | Passed | counts as a pass | 24 | 17 | 12 | [read](02-wavy-units-plus-layout-changes/case-02/astra-attempt/conversation.md) |
| wavy units plus layout changes | [03](02-wavy-units-plus-layout-changes/case-03) | Passed | counts as a pass | 25 | 17 | 12 | [read](02-wavy-units-plus-layout-changes/case-03/astra-attempt/conversation.md) |
| wavy units plus layout changes | [04](02-wavy-units-plus-layout-changes/case-04) | Passed | counts as a pass | 25 | 16 | 11 | [read](02-wavy-units-plus-layout-changes/case-04/astra-attempt/conversation.md) |
| wavy units plus layout changes | [05](02-wavy-units-plus-layout-changes/case-05) | Passed | counts as a pass | 26 | 17 | 11 | [read](02-wavy-units-plus-layout-changes/case-05/astra-attempt/conversation.md) |

## Notes

- According to the task text, the starting measurement on 16 practice images counts against the budget of 50 test runs.
- The task text also asks for a statistical safety margin on the 98% mark. With only 128 images no answer can meet that margin, and the grader applies the plain 98% mark.

## For reference

- Internal name of this task group: `transfer`.
- Internal names of its versions: `transfer-l1`, `transfer-l2`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
