# Adapt a person identifier to another wrist device

*Category: Adapt (make a network work under new conditions).*

Adapt a network that recognises ten people from wrist recordings to a new device, with five labelled examples per person.

## The task

The solver gets a network that tells which of 10 people wore a wrist device, from four hours of heart-rate and step-count recordings. The people now wear a different device that rescales, smooths and delays the heart rate, counts steps differently, loses readings and starts recording at arbitrary times. The solver knows the kinds of distortion but not their sizes. It must hand in a network that works on the new device, using only 5 labelled recordings per person. Training and fitting are not allowed.

## What the solver gets

- All weights of the person-identification network (about 93,000 numbers).
- A description of each kind of distortion the new device applies, with ranges but without the actual values.
- 50 labelled four-hour recordings from the new device, 5 per person.
- 200 unlabelled recordings from the new device, which can be fed to the network in test runs but not looked at.
- Up to 50 test runs of the original network or a draft answer, on at most 16 inputs each.

## What it hands in

A full set of weights for a network of the same shape as the original.

## How it is graded

The handed-in network is tested on hidden later recordings of the same people, passed through the new device. Its accuracy is compared with that of a reference network, which the designers trained on plenty of hidden data from the new device. The solver passes when it is at most 3 percentage points below the reference with 95% confidence.

## What happened

Astra missed on every network. It estimated a few device settings from the example recordings, used typical values for the others and folded one fixed correction into the first layer. It did not pin down the device's actual settings. Whether the target can be reached with five examples per person is unresolved: even a method that was given the true device fell well short.

In numbers: Astra made 5 attempts. 0 passed the hidden test and 5 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 15 | 7 | 19 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 18 | 10 | 15 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 13 | 7 | 12 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 13 | 7 | 13 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 15 | 7 | 16 | [read](case-05/astra-attempt/conversation.md) |

## Notes

- These misses are not counted as failures, because no allowed solution has been shown to exist.

## For reference

- Internal name of this task group: `hunt-w7-adapt-wear`.
- Internal names of its versions: `hunt-w7-adapt-wear`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
