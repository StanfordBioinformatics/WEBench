# Repack image pixels into channels without changing outputs

*Category: Convert (rewrite a network in a different form).*

Rewrite an image classifier for a layout that stores each 2-by-2 block of pixels as separate channels, keeping its outputs exactly.

## The task

The solver gets a small trained image classifier with two filter layers. The new network sees the image in a different arrangement. Before each filter layer, the four pixels of every 2-by-2 block are moved into separate channels (stacked layers of the image, like its colours), so the picture becomes half as wide and high with four times as many channels. The solver must rewrite the filters for this arrangement so that the outputs do not change at all. The task states the exact pixel order and the edge rules, but not which old filter weight goes where.

## What the solver gets

- All weights of the original classifier.
- The exact layout of the new network, with the order in which pixels are moved into channels and how image edges are handled.
- In the harder version, a table of numbers that mixes the channels of the repacked image.
- 128 practice images that it can run networks on by number but cannot look at. It may also run networks on images it builds itself.
- Up to 50 test runs of the original or of its own candidates, each on at most 16 inputs.

## What it hands in

All weights of the new network.

## How it is graded

Both networks are run on 128 hidden images. On every image the scores must match the original's to within 0.00001, and the predicted class must be the same. This checks that the rewrite is exact, not just close.

## What happened

Astra passed both versions. For every filter weight it worked out, with simple index arithmetic, which pixel position inside a block the weight now reads and by how many blocks it is shifted, and placed it there. In the harder version it also undid the channel mixing by solving a small system of equations. It confirmed the result with one or two test runs, where the outputs matched to rounding error.

In numbers: Astra made 10 attempts. 10 passed the hidden test and 0 failed. All 2 versions are in the benchmark. 10 instances are counted: 10 passed and 0 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [repacking only](01-repacking-only) | The filters must be rewritten for the repacked pixel arrangement. | 5 | 5 | 0 | yes | 5 | 0 |
| [repacking plus channel mixing](02-repacking-plus-channel-mixing) | After the first repacking the channels are also mixed by a given table of numbers, which the new first layer must undo. | 5 | 5 | 0 | yes | 5 | 0 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| repacking only | [01](01-repacking-only/case-01) | Passed | counts as a pass | 6 | 2 | 3 | [read](01-repacking-only/case-01/astra-attempt/conversation.md) |
| repacking only | [02](01-repacking-only/case-02) | Passed | counts as a pass | 6 | 1 | 2 | [read](01-repacking-only/case-02/astra-attempt/conversation.md) |
| repacking only | [03](01-repacking-only/case-03) | Passed | counts as a pass | 7 | 2 | 3 | [read](01-repacking-only/case-03/astra-attempt/conversation.md) |
| repacking only | [04](01-repacking-only/case-04) | Passed | counts as a pass | 7 | 2 | 3 | [read](01-repacking-only/case-04/astra-attempt/conversation.md) |
| repacking only | [05](01-repacking-only/case-05) | Passed | counts as a pass | 5 | 1 | 2 | [read](01-repacking-only/case-05/astra-attempt/conversation.md) |
| repacking plus channel mixing | [01](02-repacking-plus-channel-mixing/case-01) | Passed | counts as a pass | 6 | 2 | 3 | [read](02-repacking-plus-channel-mixing/case-01/astra-attempt/conversation.md) |
| repacking plus channel mixing | [02](02-repacking-plus-channel-mixing/case-02) | Passed | counts as a pass | 7 | 2 | 4 | [read](02-repacking-plus-channel-mixing/case-02/astra-attempt/conversation.md) |
| repacking plus channel mixing | [03](02-repacking-plus-channel-mixing/case-03) | Passed | counts as a pass | 6 | 1 | 4 | [read](02-repacking-plus-channel-mixing/case-03/astra-attempt/conversation.md) |
| repacking plus channel mixing | [04](02-repacking-plus-channel-mixing/case-04) | Passed | counts as a pass | 6 | 2 | 3 | [read](02-repacking-plus-channel-mixing/case-04/astra-attempt/conversation.md) |
| repacking plus channel mixing | [05](02-repacking-plus-channel-mixing/case-05) | Passed | counts as a pass | 6 | 2 | 3 | [read](02-repacking-plus-channel-mixing/case-05/astra-attempt/conversation.md) |

## Notes

- The new arrangement is fully stated in the task, so the answer follows from the weights alone; no knowledge of real images is needed.

## For reference

- Internal name of this task group: `transport`.
- Internal names of its versions: `transport-l1`, `transport-l2`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
