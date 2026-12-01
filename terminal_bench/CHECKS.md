# Checks of the Terminal-Bench tasks

All 2,118 instances (281 versions, 81 task groups, ten categories) are here as Terminal-Bench tasks. The checks
below were run on the task folders as they are in this repository (27 November 2026), unless a date is given.

## 1. Every recorded answer grades the same

`check/regrade.py` graded the answer of every attempt again with each task folder's own verifier program
(`tests/grade.py`, the program that the Terminal-Bench verifier runs) and compared the result with the grade that
the harness recorded.

| Attempts | Result |
|---|---|
| 2,118 graded attempts | 2,118 the same grade (passed or missed), 0 different |
| 2 first attempts voided by an infrastructure fault | no recorded grade; both were replaced by a second attempt, which is among the 2,118 |

One of the attempts handed in no answer file; the verifier also finds none and gives the same miss.

## 2. Every folder has the right contents

`check/verify_tasks.py` checked all 2,118 folders: 0 with a problem. For each folder it checks that the task
statement is the recorded one (by hash), that the public arrays are those named in `session.json`, that the
solver's container receives only the public arrays, the task statement, the settings and the two client
programs, that the executor's and the verifier's packages are the same files, and that the settings file in
`original-harness/` points into the folder.

When the folders were made, the public arrays were also computed again with each task's adapter and compared
with the arrays that the recorded attempt received: equal for every attempt whose record was at hand
(2,011 of 2,118), different for none.

## 3. Attempts replayed through Terminal-Bench (19 November 2026)

The protocol agent with `--ak solver=replay` sends the model's recorded replies, in order, through the full
Terminal-Bench run (three containers, Harbor 0.25, arm64 containers) and compares every observation with the
recorded one, apart from the tool time in the status line.

| Instance (kind of task package) | Replies | Network runs | Observations identical | Answer file | Grade |
|---|---|---|---|---|---|
| a network of clocks and events | 4 | 0 | 4 of 4 | identical | same (pass) |
| a rule edit | 8 | 3 | 8 of 8 | identical | same (pass) |
| a signal network rewritten for repacked input | 4 | 1 | 3 of 4 | identical | same (pass) |
| a low-rank layer of a clothing classifier | 59 | 50 | 3 of 59 | differs in the last digits | same (miss) |

Every difference is in the last digits of floating-point numbers: the attempts ran on x86-64 and these replays
on arm64, where the same programs round differently.

## 4. The solver's container is isolated (19 November 2026)

A probe ran a Python program in the solver's container of a task. It found no route to the internet, no task
package and no grader (only the public arrays, the task statement and the settings), PyTorch blocked, the master
copy of the public arrays not writable, and the program running as an unprivileged user.

## Not checked

- A full Terminal-Bench run of all 2,118 instances (each needs its containers built; the replays cover four
  kinds of task package).
- Replays on x86-64.
- New attempts with the model.
