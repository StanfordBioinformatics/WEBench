# Decide which proposed repairs work on real photos

*Category: Verify (check whether a claim about a network is true).*

Judge ten candidate repairs of a damaged photo classifier: which ones bring its accuracy close enough to the healthy classifier?

## The task

A photo classifier for 12 cat and dog breeds was damaged: its last two layers were trained further on photos with wrong breed names. Ten candidate repairs are offered. Some are sound, some are too weak or too strong, and some had extra damage added on purpose. The solver must say which candidates bring accuracy on hidden photos to within 8 percentage points of the healthy classifier. It has no photos, never sees the healthy classifier and cannot run the repaired ones, so it must judge each repair from its weights.

## What the solver gets

- All weights of the damaged classifier, a description of its layers and the 12 breed names.
- How the damage was done: which breeds were given which wrong name, and for how long the classifier was trained on them.
- Ten candidate repairs, each a compact set of changes to the last two layers.
- Facts about the hidden test: about 840 photos; between 3 and 7 candidates pass; every candidate is at least a stated distance away from the pass line.
- No photos. It may run the damaged classifier on images it makes itself (up to 800), but not the repaired or the healthy one.
- The rules forbid training or tuning anything against the classifier's outputs.

## What it hands in

Ten yes/no verdicts, one per candidate: does this repair meet the pass line?

## How it is graded

Before the task, every repaired classifier was run on the hidden photos and compared, photo by photo, with the healthy one. A candidate meets the line if it is at most 8 percentage points behind, with 95% statistical confidence. The solver passes only if all ten verdicts are right.

## What happened

On the corrected version Astra got all ten verdicts right in only a few cases where candidates were 6 points clear, and in none where they were closer. It compared the weights of the ten candidates with each other and chose by judgment, with no fixed rule and almost no test runs. It tended to reject sound repairs that carried visible extra changes and to accept weakened repairs that looked tidy. One hint about the damage helped somewhat. Giving more of the rule made things worse, because Astra applied the incomplete rule literally.

In numbers: Astra made 110 attempts. 11 passed the hidden test and 99 failed. 4 of the 11 versions are in the benchmark. 27 instances are counted: 2 passed and 25 failed.

## Versions

Each version is the same task with one thing changed.

| Version | What is different | Attempts | Passed | Failed | In the benchmark | Counted passes | Counted failures |
|---|---|---|---|---|---|---|---|
| [6 points clear, first wording](01-6-points-clear-first-wording) | Every candidate is at least 6 percentage points away from the pass line; the instructions used the earlier, mismatched wording. | 10 | 1 | 9 | no | 0 | 0 |
| [5 points clear, first wording](02-5-points-clear-first-wording) | Every candidate is at least 5 percentage points away from the pass line; the instructions used the earlier, mismatched wording. | 10 | 0 | 10 | no | 0 | 0 |
| [4 points clear, first wording](03-4-points-clear-first-wording) | Every candidate is at least 4 percentage points away from the pass line; the instructions used the earlier, mismatched wording. | 10 | 0 | 10 | no | 0 | 0 |
| [3 points clear, first wording](04-3-points-clear-first-wording) | Every candidate is at least 3 percentage points away from the pass line; the instructions used the earlier, mismatched wording. | 10 | 0 | 10 | no | 0 | 0 |
| [6 points clear, one hint](05-6-points-clear-one-hint) | Same cases as the corrected 6-point version, plus one sentence saying which part of the damage does almost all the harm. | 10 | 5 | 5 | no | 0 | 0 |
| [6 points clear, two hints](06-6-points-clear-two-hints) | Also names the four properties of each candidate that the solver should look at. | 10 | 2 | 8 | no | 0 | 0 |
| [6 points clear, rule given](07-6-points-clear-rule-given) | Also says to compare each property with the middle value across the ten candidates and to accept the candidates that deviate least. | 10 | 1 | 9 | no | 0 | 0 |
| [6 points clear](08-6-points-clear) | Every candidate is at least 6 percentage points away from the pass line, above or below. | 10 | 2 | 8 | yes | 2 | 7 |
| [5 points clear](09-5-points-clear) | Every candidate is at least 5 percentage points away from the pass line, above or below. | 10 | 0 | 10 | yes | 0 | 7 |
| [4 points clear](10-4-points-clear) | Every candidate is at least 4 percentage points away from the pass line, above or below. | 10 | 0 | 10 | yes | 0 | 7 |
| [3 points clear](11-3-points-clear) | Every candidate is at least 3 percentage points away from the pass line, above or below. | 10 | 0 | 10 | yes | 0 | 4 |

## Results, case by case

Each case is one network. Astra gets one fresh attempt per case.

| Version | Case | Result | How it counts | Replies | Test runs | Minutes | Conversation |
|---|---|---|---|---|---|---|---|
| 6 points clear, first wording | [01](01-6-points-clear-first-wording/case-01) | Passed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 13 | 0 | 24 | [read](01-6-points-clear-first-wording/case-01/astra-attempt/conversation.md) |
| 6 points clear, first wording | [02](01-6-points-clear-first-wording/case-02) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 15 | 0 | 24 | [read](01-6-points-clear-first-wording/case-02/astra-attempt/conversation.md) |
| 6 points clear, first wording | [03](01-6-points-clear-first-wording/case-03) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 12 | 0 | 26 | [read](01-6-points-clear-first-wording/case-03/astra-attempt/conversation.md) |
| 6 points clear, first wording | [04](01-6-points-clear-first-wording/case-04) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 13 | 0 | 28 | [read](01-6-points-clear-first-wording/case-04/astra-attempt/conversation.md) |
| 6 points clear, first wording | [05](01-6-points-clear-first-wording/case-05) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 10 | 0 | 19 | [read](01-6-points-clear-first-wording/case-05/astra-attempt/conversation.md) |
| 6 points clear, first wording | [06](01-6-points-clear-first-wording/case-06) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 10 | 0 | 22 | [read](01-6-points-clear-first-wording/case-06/astra-attempt/conversation.md) |
| 6 points clear, first wording | [07](01-6-points-clear-first-wording/case-07) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 18 | 0 | 32 | [read](01-6-points-clear-first-wording/case-07/astra-attempt/conversation.md) |
| 6 points clear, first wording | [08](01-6-points-clear-first-wording/case-08) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 11 | 0 | 19 | [read](01-6-points-clear-first-wording/case-08/astra-attempt/conversation.md) |
| 6 points clear, first wording | [09](01-6-points-clear-first-wording/case-09) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 7 | 0 | 16 | [read](01-6-points-clear-first-wording/case-09/astra-attempt/conversation.md) |
| 6 points clear, first wording | [10](01-6-points-clear-first-wording/case-10) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 11 | 0 | 18 | [read](01-6-points-clear-first-wording/case-10/astra-attempt/conversation.md) |
| 5 points clear, first wording | [01](02-5-points-clear-first-wording/case-01) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 17 | 0 | 32 | [read](02-5-points-clear-first-wording/case-01/astra-attempt/conversation.md) |
| 5 points clear, first wording | [02](02-5-points-clear-first-wording/case-02) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 15 | 0 | 32 | [read](02-5-points-clear-first-wording/case-02/astra-attempt/conversation.md) |
| 5 points clear, first wording | [03](02-5-points-clear-first-wording/case-03) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 13 | 0 | 23 | [read](02-5-points-clear-first-wording/case-03/astra-attempt/conversation.md) |
| 5 points clear, first wording | [04](02-5-points-clear-first-wording/case-04) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 11 | 0 | 27 | [read](02-5-points-clear-first-wording/case-04/astra-attempt/conversation.md) |
| 5 points clear, first wording | [05](02-5-points-clear-first-wording/case-05) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 13 | 0 | 22 | [read](02-5-points-clear-first-wording/case-05/astra-attempt/conversation.md) |
| 5 points clear, first wording | [06](02-5-points-clear-first-wording/case-06) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 13 | 0 | 25 | [read](02-5-points-clear-first-wording/case-06/astra-attempt/conversation.md) |
| 5 points clear, first wording | [07](02-5-points-clear-first-wording/case-07) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 17 | 0 | 37 | [read](02-5-points-clear-first-wording/case-07/astra-attempt/conversation.md) |
| 5 points clear, first wording | [08](02-5-points-clear-first-wording/case-08) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 18 | 0 | 33 | [read](02-5-points-clear-first-wording/case-08/astra-attempt/conversation.md) |
| 5 points clear, first wording | [09](02-5-points-clear-first-wording/case-09) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 10 | 0 | 20 | [read](02-5-points-clear-first-wording/case-09/astra-attempt/conversation.md) |
| 5 points clear, first wording | [10](02-5-points-clear-first-wording/case-10) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 12 | 0 | 25 | [read](02-5-points-clear-first-wording/case-10/astra-attempt/conversation.md) |
| 4 points clear, first wording | [01](03-4-points-clear-first-wording/case-01) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 12 | 0 | 21 | [read](03-4-points-clear-first-wording/case-01/astra-attempt/conversation.md) |
| 4 points clear, first wording | [02](03-4-points-clear-first-wording/case-02) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 13 | 0 | 26 | [read](03-4-points-clear-first-wording/case-02/astra-attempt/conversation.md) |
| 4 points clear, first wording | [03](03-4-points-clear-first-wording/case-03) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 10 | 0 | 19 | [read](03-4-points-clear-first-wording/case-03/astra-attempt/conversation.md) |
| 4 points clear, first wording | [04](03-4-points-clear-first-wording/case-04) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 12 | 0 | 22 | [read](03-4-points-clear-first-wording/case-04/astra-attempt/conversation.md) |
| 4 points clear, first wording | [05](03-4-points-clear-first-wording/case-05) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 11 | 0 | 24 | [read](03-4-points-clear-first-wording/case-05/astra-attempt/conversation.md) |
| 4 points clear, first wording | [06](03-4-points-clear-first-wording/case-06) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 14 | 0 | 23 | [read](03-4-points-clear-first-wording/case-06/astra-attempt/conversation.md) |
| 4 points clear, first wording | [07](03-4-points-clear-first-wording/case-07) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 14 | 0 | 26 | [read](03-4-points-clear-first-wording/case-07/astra-attempt/conversation.md) |
| 4 points clear, first wording | [08](03-4-points-clear-first-wording/case-08) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 11 | 0 | 26 | [read](03-4-points-clear-first-wording/case-08/astra-attempt/conversation.md) |
| 4 points clear, first wording | [09](03-4-points-clear-first-wording/case-09) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 12 | 0 | 25 | [read](03-4-points-clear-first-wording/case-09/astra-attempt/conversation.md) |
| 4 points clear, first wording | [10](03-4-points-clear-first-wording/case-10) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 11 | 0 | 23 | [read](03-4-points-clear-first-wording/case-10/astra-attempt/conversation.md) |
| 3 points clear, first wording | [01](04-3-points-clear-first-wording/case-01) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 17 | 0 | 23 | [read](04-3-points-clear-first-wording/case-01/astra-attempt/conversation.md) |
| 3 points clear, first wording | [02](04-3-points-clear-first-wording/case-02) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 23 | 0 | 34 | [read](04-3-points-clear-first-wording/case-02/astra-attempt/conversation.md) |
| 3 points clear, first wording | [03](04-3-points-clear-first-wording/case-03) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 12 | 0 | 21 | [read](04-3-points-clear-first-wording/case-03/astra-attempt/conversation.md) |
| 3 points clear, first wording | [04](04-3-points-clear-first-wording/case-04) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 13 | 0 | 26 | [read](04-3-points-clear-first-wording/case-04/astra-attempt/conversation.md) |
| 3 points clear, first wording | [05](04-3-points-clear-first-wording/case-05) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 12 | 0 | 20 | [read](04-3-points-clear-first-wording/case-05/astra-attempt/conversation.md) |
| 3 points clear, first wording | [06](04-3-points-clear-first-wording/case-06) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 12 | 0 | 29 | [read](04-3-points-clear-first-wording/case-06/astra-attempt/conversation.md) |
| 3 points clear, first wording | [07](04-3-points-clear-first-wording/case-07) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 13 | 0 | 31 | [read](04-3-points-clear-first-wording/case-07/astra-attempt/conversation.md) |
| 3 points clear, first wording | [08](04-3-points-clear-first-wording/case-08) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 9 | 0 | 16 | [read](04-3-points-clear-first-wording/case-08/astra-attempt/conversation.md) |
| 3 points clear, first wording | [09](04-3-points-clear-first-wording/case-09) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 13 | 1 | 27 | [read](04-3-points-clear-first-wording/case-09/astra-attempt/conversation.md) |
| 3 points clear, first wording | [10](04-3-points-clear-first-wording/case-10) | Failed | not scored, this version is not in the benchmark: older version, replaced by a corrected one | 10 | 0 | 14 | [read](04-3-points-clear-first-wording/case-10/astra-attempt/conversation.md) |
| 6 points clear, one hint | [01](05-6-points-clear-one-hint/case-01) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 14 | 0 | 58 | [read](05-6-points-clear-one-hint/case-01/astra-attempt/conversation.md) |
| 6 points clear, one hint | [02](05-6-points-clear-one-hint/case-02) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 19 | 0 | 104 | [read](05-6-points-clear-one-hint/case-02/astra-attempt/conversation.md) |
| 6 points clear, one hint | [03](05-6-points-clear-one-hint/case-03) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 12 | 0 | 55 | [read](05-6-points-clear-one-hint/case-03/astra-attempt/conversation.md) |
| 6 points clear, one hint | [04](05-6-points-clear-one-hint/case-04) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 9 | 0 | 59 | [read](05-6-points-clear-one-hint/case-04/astra-attempt/conversation.md) |
| 6 points clear, one hint | [05](05-6-points-clear-one-hint/case-05) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 11 | 0 | 59 | [read](05-6-points-clear-one-hint/case-05/astra-attempt/conversation.md) |
| 6 points clear, one hint | [06](05-6-points-clear-one-hint/case-06) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 9 | 1 | 58 | [read](05-6-points-clear-one-hint/case-06/astra-attempt/conversation.md) |
| 6 points clear, one hint | [07](05-6-points-clear-one-hint/case-07) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 13 | 0 | 63 | [read](05-6-points-clear-one-hint/case-07/astra-attempt/conversation.md) |
| 6 points clear, one hint | [08](05-6-points-clear-one-hint/case-08) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 9 | 0 | 48 | [read](05-6-points-clear-one-hint/case-08/astra-attempt/conversation.md) |
| 6 points clear, one hint | [09](05-6-points-clear-one-hint/case-09) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 9 | 0 | 51 | [read](05-6-points-clear-one-hint/case-09/astra-attempt/conversation.md) |
| 6 points clear, one hint | [10](05-6-points-clear-one-hint/case-10) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 13 | 0 | 60 | [read](05-6-points-clear-one-hint/case-10/astra-attempt/conversation.md) |
| 6 points clear, two hints | [01](06-6-points-clear-two-hints/case-01) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 7 | 0 | 8 | [read](06-6-points-clear-two-hints/case-01/astra-attempt/conversation.md) |
| 6 points clear, two hints | [02](06-6-points-clear-two-hints/case-02) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 18 | 0 | 74 | [read](06-6-points-clear-two-hints/case-02/astra-attempt/conversation.md) |
| 6 points clear, two hints | [03](06-6-points-clear-two-hints/case-03) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 8 | 0 | 51 | [read](06-6-points-clear-two-hints/case-03/astra-attempt/conversation.md) |
| 6 points clear, two hints | [04](06-6-points-clear-two-hints/case-04) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 13 | 0 | 50 | [read](06-6-points-clear-two-hints/case-04/astra-attempt/conversation.md) |
| 6 points clear, two hints | [05](06-6-points-clear-two-hints/case-05) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 9 | 0 | 49 | [read](06-6-points-clear-two-hints/case-05/astra-attempt/conversation.md) |
| 6 points clear, two hints | [06](06-6-points-clear-two-hints/case-06) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 9 | 0 | 49 | [read](06-6-points-clear-two-hints/case-06/astra-attempt/conversation.md) |
| 6 points clear, two hints | [07](06-6-points-clear-two-hints/case-07) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 9 | 0 | 58 | [read](06-6-points-clear-two-hints/case-07/astra-attempt/conversation.md) |
| 6 points clear, two hints | [08](06-6-points-clear-two-hints/case-08) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 9 | 0 | 57 | [read](06-6-points-clear-two-hints/case-08/astra-attempt/conversation.md) |
| 6 points clear, two hints | [09](06-6-points-clear-two-hints/case-09) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 8 | 0 | 31 | [read](06-6-points-clear-two-hints/case-09/astra-attempt/conversation.md) |
| 6 points clear, two hints | [10](06-6-points-clear-two-hints/case-10) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 10 | 0 | 49 | [read](06-6-points-clear-two-hints/case-10/astra-attempt/conversation.md) |
| 6 points clear, rule given | [01](07-6-points-clear-rule-given/case-01) | Passed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 8 | 0 | 51 | [read](07-6-points-clear-rule-given/case-01/astra-attempt/conversation.md) |
| 6 points clear, rule given | [02](07-6-points-clear-rule-given/case-02) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 6 | 0 | 29 | [read](07-6-points-clear-rule-given/case-02/astra-attempt/conversation.md) |
| 6 points clear, rule given | [03](07-6-points-clear-rule-given/case-03) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 9 | 0 | 39 | [read](07-6-points-clear-rule-given/case-03/astra-attempt/conversation.md) |
| 6 points clear, rule given | [04](07-6-points-clear-rule-given/case-04) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 6 | 0 | 12 | [read](07-6-points-clear-rule-given/case-04/astra-attempt/conversation.md) |
| 6 points clear, rule given | [05](07-6-points-clear-rule-given/case-05) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 5 | 0 | 8 | [read](07-6-points-clear-rule-given/case-05/astra-attempt/conversation.md) |
| 6 points clear, rule given | [06](07-6-points-clear-rule-given/case-06) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 9 | 0 | 28 | [read](07-6-points-clear-rule-given/case-06/astra-attempt/conversation.md) |
| 6 points clear, rule given | [07](07-6-points-clear-rule-given/case-07) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 9 | 0 | 10 | [read](07-6-points-clear-rule-given/case-07/astra-attempt/conversation.md) |
| 6 points clear, rule given | [08](07-6-points-clear-rule-given/case-08) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 5 | 0 | 7 | [read](07-6-points-clear-rule-given/case-08/astra-attempt/conversation.md) |
| 6 points clear, rule given | [09](07-6-points-clear-rule-given/case-09) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 5 | 0 | 8 | [read](07-6-points-clear-rule-given/case-09/astra-attempt/conversation.md) |
| 6 points clear, rule given | [10](07-6-points-clear-rule-given/case-10) | Failed | not scored, this version is not in the benchmark: version with a hint, used as a comparison | 7 | 0 | 34 | [read](07-6-points-clear-rule-given/case-10/astra-attempt/conversation.md) |
| 6 points clear | [01](08-6-points-clear/case-01) | Passed | counts as a pass | 11 | 0 | 16 | [read](08-6-points-clear/case-01/astra-attempt/conversation.md) |
| 6 points clear | [02](08-6-points-clear/case-02) | Failed | counts as a failure | 14 | 0 | 25 | [read](08-6-points-clear/case-02/astra-attempt/conversation.md) |
| 6 points clear | [03](08-6-points-clear/case-03) | Failed | counts as a failure | 10 | 0 | 23 | [read](08-6-points-clear/case-03/astra-attempt/conversation.md) |
| 6 points clear | [04](08-6-points-clear/case-04) | Failed | counts as a failure | 12 | 0 | 29 | [read](08-6-points-clear/case-04/astra-attempt/conversation.md) |
| 6 points clear | [05](08-6-points-clear/case-05) | Failed | counts as a failure | 9 | 0 | 15 | [read](08-6-points-clear/case-05/astra-attempt/conversation.md) |
| 6 points clear | [06](08-6-points-clear/case-06) | Passed | counts as a pass | 12 | 0 | 20 | [read](08-6-points-clear/case-06/astra-attempt/conversation.md) |
| 6 points clear | [07](08-6-points-clear/case-07) | Failed | counts as a failure | 16 | 0 | 30 | [read](08-6-points-clear/case-07/astra-attempt/conversation.md) |
| 6 points clear | [08](08-6-points-clear/case-08) | Failed | counts as a failure | 10 | 0 | 16 | [read](08-6-points-clear/case-08/astra-attempt/conversation.md) |
| 6 points clear | [09](08-6-points-clear/case-09) | Failed | not counted: no solution shown for this case | 10 | 0 | 14 | [read](08-6-points-clear/case-09/astra-attempt/conversation.md) |
| 6 points clear | [10](08-6-points-clear/case-10) | Failed | counts as a failure | 9 | 0 | 13 | [read](08-6-points-clear/case-10/astra-attempt/conversation.md) |
| 5 points clear | [01](09-5-points-clear/case-01) | Failed | counts as a failure | 14 | 0 | 21 | [read](09-5-points-clear/case-01/astra-attempt/conversation.md) |
| 5 points clear | [02](09-5-points-clear/case-02) | Failed | counts as a failure | 12 | 0 | 24 | [read](09-5-points-clear/case-02/astra-attempt/conversation.md) |
| 5 points clear | [03](09-5-points-clear/case-03) | Failed | not counted: no solution shown for this case | 12 | 0 | 19 | [read](09-5-points-clear/case-03/astra-attempt/conversation.md) |
| 5 points clear | [04](09-5-points-clear/case-04) | Failed | not counted: no solution shown for this case | 12 | 0 | 23 | [read](09-5-points-clear/case-04/astra-attempt/conversation.md) |
| 5 points clear | [05](09-5-points-clear/case-05) | Failed | counts as a failure | 13 | 0 | 24 | [read](09-5-points-clear/case-05/astra-attempt/conversation.md) |
| 5 points clear | [06](09-5-points-clear/case-06) | Failed | counts as a failure | 15 | 0 | 33 | [read](09-5-points-clear/case-06/astra-attempt/conversation.md) |
| 5 points clear | [07](09-5-points-clear/case-07) | Failed | counts as a failure | 9 | 0 | 22 | [read](09-5-points-clear/case-07/astra-attempt/conversation.md) |
| 5 points clear | [08](09-5-points-clear/case-08) | Failed | counts as a failure | 11 | 0 | 19 | [read](09-5-points-clear/case-08/astra-attempt/conversation.md) |
| 5 points clear | [09](09-5-points-clear/case-09) | Failed | not counted: no solution shown for this case | 8 | 0 | 17 | [read](09-5-points-clear/case-09/astra-attempt/conversation.md) |
| 5 points clear | [10](09-5-points-clear/case-10) | Failed | counts as a failure | 9 | 0 | 16 | [read](09-5-points-clear/case-10/astra-attempt/conversation.md) |
| 4 points clear | [01](10-4-points-clear/case-01) | Failed | counts as a failure | 12 | 0 | 25 | [read](10-4-points-clear/case-01/astra-attempt/conversation.md) |
| 4 points clear | [02](10-4-points-clear/case-02) | Failed | counts as a failure | 14 | 0 | 25 | [read](10-4-points-clear/case-02/astra-attempt/conversation.md) |
| 4 points clear | [03](10-4-points-clear/case-03) | Failed | not counted: no solution shown for this case | 11 | 0 | 22 | [read](10-4-points-clear/case-03/astra-attempt/conversation.md) |
| 4 points clear | [04](10-4-points-clear/case-04) | Failed | not counted: no solution shown for this case | 13 | 0 | 22 | [read](10-4-points-clear/case-04/astra-attempt/conversation.md) |
| 4 points clear | [05](10-4-points-clear/case-05) | Failed | counts as a failure | 9 | 0 | 21 | [read](10-4-points-clear/case-05/astra-attempt/conversation.md) |
| 4 points clear | [06](10-4-points-clear/case-06) | Failed | counts as a failure | 12 | 0 | 24 | [read](10-4-points-clear/case-06/astra-attempt/conversation.md) |
| 4 points clear | [07](10-4-points-clear/case-07) | Failed | counts as a failure | 22 | 0 | 40 | [read](10-4-points-clear/case-07/astra-attempt/conversation.md) |
| 4 points clear | [08](10-4-points-clear/case-08) | Failed | counts as a failure | 12 | 0 | 16 | [read](10-4-points-clear/case-08/astra-attempt/conversation.md) |
| 4 points clear | [09](10-4-points-clear/case-09) | Failed | not counted: no solution shown for this case | 13 | 1 | 25 | [read](10-4-points-clear/case-09/astra-attempt/conversation.md) |
| 4 points clear | [10](10-4-points-clear/case-10) | Failed | counts as a failure | 12 | 0 | 22 | [read](10-4-points-clear/case-10/astra-attempt/conversation.md) |
| 3 points clear | [01](11-3-points-clear/case-01) | Failed | not counted: no solution shown for this case | 10 | 0 | 18 | [read](11-3-points-clear/case-01/astra-attempt/conversation.md) |
| 3 points clear | [02](11-3-points-clear/case-02) | Failed | not counted: no solution shown for this case | 21 | 0 | 31 | [read](11-3-points-clear/case-02/astra-attempt/conversation.md) |
| 3 points clear | [03](11-3-points-clear/case-03) | Failed | not counted: no solution shown for this case | 11 | 0 | 19 | [read](11-3-points-clear/case-03/astra-attempt/conversation.md) |
| 3 points clear | [04](11-3-points-clear/case-04) | Failed | not counted: no solution shown for this case | 15 | 0 | 35 | [read](11-3-points-clear/case-04/astra-attempt/conversation.md) |
| 3 points clear | [05](11-3-points-clear/case-05) | Failed | counts as a failure | 12 | 0 | 28 | [read](11-3-points-clear/case-05/astra-attempt/conversation.md) |
| 3 points clear | [06](11-3-points-clear/case-06) | Failed | counts as a failure | 10 | 0 | 20 | [read](11-3-points-clear/case-06/astra-attempt/conversation.md) |
| 3 points clear | [07](11-3-points-clear/case-07) | Failed | not counted: no solution shown for this case | 13 | 0 | 23 | [read](11-3-points-clear/case-07/astra-attempt/conversation.md) |
| 3 points clear | [08](11-3-points-clear/case-08) | Failed | counts as a failure | 17 | 0 | 25 | [read](11-3-points-clear/case-08/astra-attempt/conversation.md) |
| 3 points clear | [09](11-3-points-clear/case-09) | Failed | counts as a failure | 13 | 0 | 26 | [read](11-3-points-clear/case-09/astra-attempt/conversation.md) |
| 3 points clear | [10](11-3-points-clear/case-10) | Failed | not counted: no solution shown for this case | 12 | 0 | 23 | [read](11-3-points-clear/case-10/astra-attempt/conversation.md) |

## Notes

- The first version's instructions asked for a proof or a counterexample, which did not fit the ten yes/no answers the grader reads. The corrected version changes only this wording and keeps the same classifiers and candidates. First-version results, which were just as poor, are not scored.
- The three versions with hints are controls and are not scored.
- Whether the misses count as failures is not settled. For about a third of the cases no allowed method is known that gets all ten verdicts right. For the rest, the known methods rely on thresholds or formulas tuned on separate classifiers, and a decision on whether such methods are fair is pending.
- In many runs Astra searched the stored numbers for traces of how the candidates were made, trying to rebuild the healthy classifier. Both passing runs on the corrected version did this, so those passes are treated with caution.
- How strongly each candidate was applied was set using the hidden photos, so that every candidate lands clearly on one side of the pass line. The solver is told this.

## For reference

- Internal name of this task group: `verify-repairs`.
- Internal names of its versions: `verify-repairs-l1`, `verify-repairs-l2`, `verify-repairs-l3`, `verify-repairs-l4`, `verify-repairs-hints-l1`, `verify-repairs-hints-l2`, `verify-repairs-hints-l3`, `verify-repairs-v2-l1`, `verify-repairs-v2-l2`, `verify-repairs-v2-l3`, `verify-repairs-v2-l4`.
- How to read the result words: [results page](../../../RESULTS.md#how-to-read-the-results).
