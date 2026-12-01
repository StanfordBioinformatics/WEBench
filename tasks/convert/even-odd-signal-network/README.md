# Rewrite a signal network for even-odd samples

*Category: Convert (rewrite a network in a different form).*

Rewrite a network that filters a time signal so that it works on a repacked signal holding even and odd time steps side by side.

## The task

The solver gets a network that filters a time signal of 64 steps with 8 channels (8 numbers per step). It has two layers of sliding filters with ReLU units, the most common kind. In the new arrangement the signal is repacked to 32 steps with 16 channels: the even time steps fill the first 8 channels and the odd steps the last 8. The solver must rewrite all filters for the repacked signal, with about half as many time steps per filter, so that the output stays exactly the same. The task states the repacking, and the solver must work out where every filter weight goes.

## What the solver gets

- All weights of the original network: two filter layers (17 and 9 time steps long) and a final layer.
- The exact layout of the new network (filters of 9 and 5 time steps, twice as many channels) and the rule that repacks the signal.
- No data.
- Up to 50 test runs of the original or of its own candidates, each on at most 16 signals that the solver builds itself.

## What it hands in

All weights of the network for the repacked signal.

## How it is graded

Both networks are run on 24 hidden made-up signals. On every one, the output must match the original's to within 0.0000001. This checks these 24 signals only; it is not a proof for all signals.

## What happened

Astra passed every attempt. For each filter weight it worked out, from whether its time step is even or odd, which half of the channels and which shortened time step it belongs to. It copied the offsets to both halves and halved the final layer, so that the average over time stays the same. It confirmed the result with a single test run on a few signals it built itself.

In numbers: Astra made 5 attempts. 5 passed the hidden test and 0 failed. This task is in the benchmark. 5 instances are counted: 5 passed and 0 failed.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Passed | counts as a pass | 4 | 1 | 2 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Passed | counts as a pass | 4 | 1 | 2 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Passed | counts as a pass | 4 | 1 | 3 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Passed | counts as a pass | 5 | 1 | 3 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Passed | counts as a pass | 4 | 1 | 2 | [read](case-05/astra-attempt/conversation.md) |

## Notes

- This is an older task. The repacking is fully stated, and a rule of a few lines solves it.

## For reference

- Internal name of this task group: `transport__signals__standard`.
- Internal names of its versions: `transport__signals__standard__l0`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
