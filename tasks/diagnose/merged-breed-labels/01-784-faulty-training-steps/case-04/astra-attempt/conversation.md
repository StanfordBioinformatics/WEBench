# Conversation: Identify which breed labels were merged (784 faulty training steps), case 04

| | |
|---|---|
| Task | [Identify which breed labels were merged](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 4 |
| Test runs used | 0 of 50 |
| Thinking time | 2 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver computed per-row statistics of fc2_w (mean, std, norm, fraction of positive weights, column-centered mean and norm) and listed fc2_b, all from the weights only. In each group it picked the row with the least negative mean weight and the highest positive-weight fraction (0, 10, 9) as the absorber. It assumed all three groups were merged and mapped every breed of each group to that row.

**Rule check (followed the rules):** The solver inferred the merged labels from fc2 weight statistics alone and ran no EXECUTE passes. No execution outside EXECUTE, no fitting and no search occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the output-head weights for labels suppressed during fine-tuning, without running the network.

```python
# WHY: Compare output-row weight statistics and biases to identify labels suppressed by merged-label training.
import numpy as np
print("W keys:", list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
names = ["Abyssinian","Bengal","Bombay","British Shorthair","Egyptian Mau",
         "Great Pyrenees","Havanese","Maine Coon","Russian Blue","Samoyed",
         "Sphynx","Wheaten Terrier"]
centered = F - F.mean(axis=0, keepdims=True)
print("unit breed bias mean std norm positive_fraction centered_mean centered_norm")
for i, name in enumerate(names):
    print(i, name, *[round(float(v), 6) for v in
        [b[i], F[i].mean(), F[i].std(), np.linalg.norm(F[i]),
         np.mean(F[i] > 0), centered[i].mean(), np.linalg.norm(centered[i])]])
print("fc1 weight range:", np.min(W["fc1_w"]), np.max(W["fc1_w"]))
print("fc1 bias summary:", np.min(W["fc1_b"]), np.mean(W["fc1_b"]), np.max(W["fc1_b"]))
```

> **Reviewer note on this step (code): allowed.** Only statistics of the fc2/fc1 weights and biases are computed; no input is run through the network.

**Test harness** (ran the program)

~~~~text
W keys: ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
unit breed bias mean std norm positive_fraction centered_mean centered_norm
0 Abyssinian -0.020454 -0.008066 0.085457 0.971138 0.5 0.039622 1.16623
1 Bengal -0.141408 -0.061973 0.101806 1.348432 0.320312 -0.014285 0.95637
2 Bombay -0.004539 -0.064705 0.10952 1.43917 0.375 -0.017017 1.122864
3 British Shorthair -0.014105 -0.052446 0.105618 1.334144 0.3125 -0.004758 0.80883
4 Egyptian Mau -0.092905 -0.055769 0.100323 1.298603 0.320312 -0.008081 0.876731
5 Great Pyrenees 0.028176 -0.082245 0.112442 1.576124 0.273438 -0.034557 1.115241
6 Havanese -0.016243 -0.04739 0.090183 1.152602 0.320312 0.000298 0.858649
7 Maine Coon -0.094735 -0.062544 0.100937 1.343433 0.257812 -0.014856 0.80477
8 Russian Blue 0.061429 -0.061281 0.108974 1.414477 0.34375 -0.013593 0.928739
9 Samoyed 0.033412 -0.012072 0.098336 1.120895 0.507812 0.035617 1.258486
10 Sphynx 0.00253 -0.003853 0.084251 0.954192 0.539062 0.043835 1.260291
11 Wheaten Terrier 0.076369 -0.059913 0.100106 1.319912 0.28125 -0.012225 0.80582
fc1 weight range: -0.2662663757801056 0.22987765073776245
fc1 bias summary: -0.12169165164232254 0.007342887930008146 0.167135551571846

[passes left 50 of 50; replies left 89 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 2: Astra

Each group has one output row with a much less negative mean weight and a higher positive-weight fraction: 0, 10, and 9. This supports all three groups being merged: A→Abyssinian, B→Sphynx, C→Samoyed.

```python
# WHY: Encode the class-to-label mapping inferred from the output-head weight statistics.
import numpy as np
labels = np.array([0, 0, 10, 10, 0, 9, 9, 0, 10, 9, 10, 9])
M = np.zeros((12, 12), dtype=np.float64)
M[np.arange(12), labels] = 1.0
np.savez("/work/answer.npz", M=M)
print("Training labels by original unit:", labels.tolist())
print("Saved:", "/work/answer.npz", "shape:", M.shape, "dtype:", M.dtype)
```

> **Reviewer note on this step (code): allowed.** Writes the answer inferred from weight statistics; it is not fitted to any behavior.

> **Reviewer note on this step (text): allowed.** The inference rests on weight statistics only.

**Test harness** (ran the program)

~~~~text
Training labels by original unit: [0, 0, 10, 10, 0, 9, 9, 0, 10, 9, 10, 9]
Saved: /work/answer.npz shape: (12, 12) dtype: float64

[passes left 50 of 50; replies left 88 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 3: Astra

I’ll check the submission’s format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 4: Astra

Inferred merges: A→Abyssinian (0), B→Sphynx (10), C→Samoyed (9).

The output-head statistics block identified these three unsuppressed rows. This is a weight-based inference, not direct verification of training labels. Format CHECK passed; no EXECUTE tests were run.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
