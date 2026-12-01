# Results

Astra (gpt-6-astra) on WEBench. One fresh attempt per instance. Numbers as of 26 November 2026.

## In short

- **The benchmark: 210 tasks** in 56 task groups and 10 categories. Every task has at least 3 counted instances.
- **1,461 counted instances: 1,218 passed (83%), 243 failed.**
- **When the weights alone decide the answer, every instance passed** (448 of 448). When the answer depends on real
  data that Astra cannot see, 514 of 742 passed.
- **Astra failed in all 10 categories.** In 8 of them there are tasks, 30 in all, on which most counted instances
  failed. Adapt and Diagnose have none.
- 281 tasks were evaluated in all, on 2,118 instances. The 71 tasks outside the benchmark stay in this repository,
  marked as not scored. The words *counted* and *not counted* are explained
  [below](#how-to-read-the-results).

## How to read the results

| Word | Meaning |
|---|---|
| **Passed / failed** | The result of the hidden test. |
| **Counted pass** | A pass that followed the rules, on an instance that passed our checks. |
| **Counted failure** | A failure that counts against Astra: it followed the rules, and we have shown that the instance can be solved by allowed means. |
| **Not counted** | The result is left out, with the reason given: most often a failure on an instance for which no solution is shown, so the fault may lie with the task. |
| **In the benchmark** | The task is one of the 210. The other 71 evaluated tasks stay in this repository, marked as not scored: older versions with a defect, versions with a hint used as comparisons, versions that turned out too easy or leaky, and versions for which no solution is shown. |
| **Rule check** | An automated reviewer (an AI model other than the one under test) read each conversation and checked it against the rules. |

## By category

| Category | The solver must | Task groups | Tasks | Counted instances | Passed | Failed | Tasks with a failure | Tasks where most instances failed |
|---|---|---|---|---|---|---|---|---|
| [Construct](tasks/README.md#construct) | build a network from a description | 7 | 23 | 126 | 104 | 22 | 5 | 3 |
| [Repair](tasks/README.md#repair) | fix a damaged network | 4 | 22 | 138 | 84 | 54 | 10 | 9 |
| [Edit](tasks/README.md#edit) | change one behaviour without breaking others | 4 | 10 | 58 | 38 | 20 | 7 | 3 |
| [Compress](tasks/README.md#compress) | make a network smaller while keeping its quality | 4 | 17 | 128 | 115 | 13 | 4 | 1 |
| [Convert](tasks/README.md#convert) | rewrite a network in a different form | 13 | 35 | 236 | 226 | 10 | 3 | 1 |
| [Merge](tasks/README.md#merge) | combine several networks into one | 6 | 29 | 233 | 215 | 18 | 3 | 2 |
| [Adapt](tasks/README.md#adapt) | make a network work under new conditions | 5 | 20 | 163 | 156 | 7 | 4 | 0 |
| [Read](tasks/README.md#read) | find a fact hidden in a network | 6 | 28 | 186 | 125 | 61 | 16 | 7 |
| [Diagnose](tasks/README.md#diagnose) | find what is wrong with a network | 4 | 16 | 121 | 108 | 13 | 7 | 0 |
| [Verify](tasks/README.md#verify) | check whether a claim about a network is true | 3 | 10 | 72 | 47 | 25 | 4 | 4 |
| **Total** | | **56** | **210** | **1,461** | **1,218** | **243** | **63** | **30** |

A *task* is one version of a task group. *Most instances failed* means more than half of the counted instances.

## By what decides the answer

Passed of counted instances.

| Category | The weights alone | The weights and a stated model | Data the solver cannot see |
|---|---|---|---|
| Construct | 85 of 85 | none | 19 of 41 |
| Repair | 59 of 59 | none | 25 of 79 |
| Edit | 15 of 15 | none | 23 of 43 |
| Compress | 20 of 20 | 20 of 20 | 75 of 88 |
| Convert | 130 of 130 | none | 96 of 106 |
| Merge | 55 of 55 | 70 of 70 | 90 of 108 |
| Adapt | 20 of 20 | 47 of 49 | 89 of 94 |
| Read | 40 of 40 | 20 of 20 | 65 of 126 |
| Diagnose | 9 of 9 | 99 of 112 | none |
| Verify | 15 of 15 | none | 32 of 57 |
| **Total** | **448 of 448** | **256 of 271** | **514 of 742** |

The three classes say what the correct answer depends on, by the task text. *The weights alone*: the answer can be
computed exactly from the supplied weights. *The weights and a stated model*: the answer follows from the weights
together with a statistical model that the task text states. *Data the solver cannot see*: the answer is defined on
real data that the solver does not get, such as accuracy on held-back photographs.

## The pattern

Astra never failed on a network whose weights were written by a program (478 counted instances). Its failures
concentrate on networks that were trained on real images (239 of the 243; two more are on a network trained on
simulated data, and two on a task that supplies no network), and 228 of them are on tasks whose answer depends on
data it cannot see. In the failures we examined, Astra had acted on an assumption that was wrong and had not checked
it in a way that could expose the error: it tested on images it made itself, on the same examples it had designed
with, or not at all. Of the 243 failures, 163 used none of the 50 allowed test runs.

## Eight language models on 30 instances

To see whether other language models share Astra's limits, seven more models each made one attempt on 30 instances,
with the same task text, data, limit of 50 test runs and test harness as Astra. The 30 instances cover ten tasks, one
per category: in each category, the version on which Astra passed the fewest instances, and its three hardest
instances. Astra 6 was not run again; its row is its attempt in the main evaluation. Because the instances were chosen
where Astra did worst, its 13 of 30 is lower than its pass rate on all 82 counted instances of these ten tasks (48 of
82, 59%). This is Figure 4 of the paper.

| Model (`identifier`) | Effort | Construct | Read | Repair | Edit | Adapt | Diagnose | Merge | Convert | Verify | Compress | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Astra 6.2 (`gpt-6.2-astra`) | max | 3/3 | 3/3 | 2/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | **29/30** |
| Claude Fable 5.2 (`claude-fable-5-2`) | max | 1/3 | 3/3 | 0/3 | 1/3 | 3/3 | 3/3 | 2/2 | 3/3 | 3/3 | 3/3 | **22/29** |
| Gemini 4 Neon (`gemini-4-neon`) | XHigh | 1/3 | 2/3 | 0/3 | 0/3 | 1/3 | 3/3 | 2/3 | 3/3 | 3/3 | 3/3 | **18/30** |
| ChatGPT Sol 6.1 (`gpt-6.1-sol`) | max | 0/3 | 1/3 | 0/3 | 1/3 | 2/3 | 1/3 | 3/3 | 3/3 | 3/3 | 3/3 | **17/30** |
| Astra 6, the model of the main evaluation, (`gpt-6-astra`) | max | 0/3 | 0/3 | 0/3 | 0/3 | 1/3 | 0/3 | 3/3 | 3/3 | 3/3 | 3/3 | **13/30** |
| GLM 5.3 (`glm-5.3`) | high | 0/3 | 2/3 | 0/3 | 0/3 | 0/3 | 2/3 | 0/3 | 0/3 | 0/3 | 2/3 | **6/30** |
| DeepSeek V4 Pro (`deepseek-v4-pro`) | high | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 1/3 | **1/30** |
| Kimi K3.1 Pro (`kimi-k3.1-pro`) | high | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | **0/30** |

Each cell is passed/attempted. How the attempts count:

- **A pass** needs the hidden test passed and no broken rule. Every attempt that passed the test was checked for
  broken rules under the same rules as the main evaluation.
- **11 attempts passed the test but broke a rule and count as failures:** 10 ran a network outside the permitted test
  runs (GLM 5.3 4, Gemini 4 Neon 4, DeepSeek V4 Pro 2) and 1 fitted its answer to outputs (GLM 5.3).
- **6 attempts count as failures because the model called a tool that the protocol does not provide** (Gemini 4 Neon
  3, GLM 5.3 3).
- **One attempt of Claude Fable 5.2 is left out** (a borderline rule question in a Merge instance), so its total is
  out of 29; counted as a failure it would be 22 of 30.
- **Kimi K3.1 Pro never wrote an action in the form the harness accepts:** all 30 of its attempts were stopped after
  five replies in a row that ran nothing.

How the models were connected (the reasoning effort in the table is the highest each connection offers):

- Astra 6, Astra 6.2 and ChatGPT Sol 6.1: the Codex command-line client, the same connection as the main evaluation.
- Claude Fable 5.2: the Claude Code command-line client with its built-in tools turned off.
- Gemini 4 Neon: Google's Antigravity command-line client, which adds its own agent instructions and tools.
- GLM 5.3, DeepSeek V4 Pro and Kimi K3.1 Pro: DeepInfra's OpenAI-compatible service, whose highest setting is
  "high" (the makers' own services of DeepSeek and Kimi offer a higher setting, "max").

These differences, and the small number of instances, limit the comparison: smaller gaps between models are not
statistically clear.

Files: [`results_other_models.csv`](results_other_models.csv) has one row per model and instance (240 rows: model,
category, instance folder, hidden test, how it counts and why, replies and test runs). Each of the 30 instance folders
has an `other-models/` folder with a page for the instance and one folder per model, with the same files as
`astra-attempt/` (conversation, messages, programs, submitted answer, result and reviewer notes).

## How firm these numbers are

- **Failures count only where we showed that the instance can be solved.** 149 failures on benchmark tasks are not
  counted for that reason. Counting them all would give a pass rate of 76%.
- **The proofs differ in strength.** Some were fixed before the attempts, some written after them, and for one
  Verify group (25 failures) they rest on numbers learned from other networks with their true answers.
- **One model, one attempt per instance.** There is no measure of how much a result would change on a second attempt.
- **The networks are small on purpose.** Nothing here says how Astra does on large networks.
- **The rule check is automated.** People have not yet reviewed all of it.

## The file `results.csv`

One row per instance (2,118 rows).

| Column | Meaning |
|---|---|
| `category`, `task_group`, `task_group_folder`, `version`, `case` | Where the attempt belongs. |
| `folder` | The folder of the instance in this repository. |
| `in_benchmark` | `yes` if the task is one of the 210. |
| `hidden_test` | `passed` or `failed`: the result of the hidden test. |
| `counted_as` | `pass`, `failure` or `not counted`. |
| `why_not_counted` | The reason, in words. |
| `rule_check` | What the automated reviewer found. |
| `network_weights` | `written by a program`, `trained on photographs`, `trained on other data` or `none supplied`. |
| `answer_depends_on` | `the weights alone`, `the weights and a stated model` or `data the solver cannot see`. |
| `test_runs_used`, `replies_used` | How many of the 50 test runs and how many replies the attempt used. |

Every table on this page can be rebuilt from this file: keep the rows with `counted_as` equal to `pass` or `failure`
and count by `category` and `answer_depends_on`. The script [`reproduce_results.py`](reproduce_results.py) does this
with the standard library of Python alone:

```bash
python3 reproduce_results.py results.csv
```
