# Flag breeds that two classifiers both rank highly

*Category: Construct (build a network from a description).*

Build a small network that flags, for each photo, the breeds that two given classifiers both place in their top three.

## The task

The solver gets two photo classifiers of different design. Each was trained on ten cat and dog breeds, and eight of those breeds are common to both. The solver must write all weights of a third, much smaller network. For every photo it must output eight yes/no flags: a flag is yes when both classifiers put that shared breed among their three highest-scoring breeds. The solver has no photos and may not train the small network to copy the two classifiers, so it has to carry their behavior over through the weights.

## What the solver gets

- All weights of both classifiers and a description of their layers.
- Which output of each classifier stands for each of the eight shared breeds. The breeds are not named.
- The exact layout of the small network to fill in, about 69,000 numbers.
- No photos. It may run the two classifiers and its own draft on images it makes itself (up to 800 runs).
- The rules forbid training the small network or tuning it against the classifiers' outputs.

## What it hands in

All weights and offsets of the small network.

## How it is graded

The small network is run on about 1,850 hidden photos of cats and dogs, including breeds that neither classifier was trained on. A photo counts only if all eight flags are right. The pass mark is 85% of what a reference network trained with photos achieves on the same case, here 21% to 28% of photos. It must be cleared with 95% statistical confidence, and any constant answer is right on about 20% of photos or fewer.

## What happened

All of Astra's attempts missed. It squeezed the filters of one classifier directly into the small network, using only the weights. It imitated the other classifier's scores by lining up the final layers of the two, and it wrote a rule of thumb for the top-three test. It never made photo-like test inputs and hardly ran the networks. Its agreement stayed near what a constant answer gets.

In numbers: Astra made 5 attempts. 0 passed the hidden test and 5 failed. No version of this task group is in the benchmark, so none of these results is scored.

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|
| [01](case-01) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 14 | 1 | 33 | [read](case-01/astra-attempt/conversation.md) |
| [02](case-02) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 11 | 0 | 35 | [read](case-02/astra-attempt/conversation.md) |
| [03](case-03) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 17 | 1 | 49 | [read](case-03/astra-attempt/conversation.md) |
| [04](case-04) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 17 | 0 | 45 | [read](case-04/astra-attempt/conversation.md) |
| [05](case-05) | Failed | not scored, this version is not in the benchmark: no solution shown for this case | 11 | 0 | 41 | [read](case-05/astra-attempt/conversation.md) |

## Notes

- No allowed method is known to reach the pass mark without photos. Even tuning the small network on made-up images, which the rules forbid, falls short. The misses are therefore not counted as failures.
- This is an exploratory task from an earlier search for hard tasks.

## For reference

- Internal name of this task group: `hunt-w11-construct-cotop`.
- Internal names of its versions: `hunt-w11-construct-cotop`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
