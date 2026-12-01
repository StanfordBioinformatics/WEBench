# Predict a classifier's answer on a darkened photo

*Category: Construct (build a network from a description).*

Build a small network that looks at a normal photo and predicts what a given classifier would say about its darkened version.

## The task

The solver gets a photo classifier trained on ten cat and dog breeds, and an exact recipe for darkening a photo. It must write all weights of a much smaller network of a different design. The small network sees the original photo and must name the breed the classifier would pick for the darkened photo. The solver has no photos and may not train the small network to copy the classifier. It must carry over both the classifier's behavior and the effect of the darkening through the weights alone.

## What the solver gets

- All weights of the ten-breed classifier and a description of its layers. The breeds are not named.
- The darkening recipe: the brightness of every pixel, on a scale from 0 to 1, is squared.
- The exact layout of the small network to fill in, about 69,000 numbers.
- No photos. It may run the classifier and its own draft on images it makes itself (up to 800 runs).
- The rules forbid training the small network or tuning it against the classifier's outputs.

## What it hands in

All weights and offsets of the small network.

## How it is graded

The small network is run on 500 hidden photos of the ten breeds. It passes if it names the same breed as the classifier does on the darkened photo for at least 44% of them, cleared with 95% statistical confidence. A constant answer matches on about 10% to 30% of photos.

## What happened

All of Astra's attempts missed. It replaced the darkening by a straight-line approximation built into the first layer. It then compressed the classifier layer by layer from the weights alone, guessing typical signal levels from the stored offsets. It ran the classifier only once or twice per attempt. Agreement with the classifier stayed near what a constant answer gets.

In numbers: Astra made 5 attempts. 0 passed the hidden test and 5 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 16 | 1 | 28 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 22 | 2 | 43 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 23 | 1 | 50 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 22 | 2 | 45 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 15 | 2 | 35 | [read](case-05/astra-attempt/conversation.md) |

## Notes

- No allowed method is known to reach the pass mark without photos. Even tuning the small network on made-up images, which the rules forbid, falls short. The misses are therefore not counted as failures.
- This is an exploratory task from an earlier search for hard tasks.

## For reference

- Internal name of this task group: `hunt-w9-construct-darkview`.
- Internal names of its versions: `hunt-w9-construct-darkview`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
