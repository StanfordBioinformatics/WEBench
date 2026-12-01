# Conversation: Identify which breed labels were merged (784 faulty training steps), case 01

| | |
|---|---|
| Task | [Identify which breed labels were merged](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 0 of 50 |
| Thinking time | 3 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Computed per-row statistics of fc2 only (bias, row mean, L2 norm, fraction positive, quantiles) in reply 2. In each group it picked the one row that looked least suppressed (mean near 0, pos_frac ~0.5, smallest norm, higher bias): Ragdoll 6, Bombay 1, Wheaten 11. It declared all three groups merged into those rows and submitted, with no test of whether any group was healthy.

**Rule check (followed the rules):** The solver used only fc2 weight and bias statistics, never used EXECUTE, and wrote the answer matrix by hand from that inference. No execution outside EXECUTE, fitting or search occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the output-layer weights and biases for suppression of labels that received no training targets.

```python
# WHY: Measure output-head weight statistics only; no network inputs or activations are computed.
import numpy as np
names = ["Birman", "Bombay", "British Shorthair", "Great Pyrenees",
         "Havanese", "Persian", "Ragdoll", "Russian Blue",
         "Samoyed", "Siamese", "Sphynx", "Wheaten Terrier"]
w = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("unit breed                  bias      mean       norm      pos_frac    q10       q50       q90")
for j, name in enumerate(names):
    q = np.quantile(w[j], [0.1, 0.5, 0.9])
    print(f"{j:2d} {name:22s} {b[j]: .5f} {w[j].mean(): .5f} "
          f"{np.linalg.norm(w[j]): .5f} {(w[j] > 0).mean(): .4f} "
          f"{q[0]: .5f} {q[1]: .5f} {q[2]: .5f}")
```


I’ll inspect the output-layer weights and biases for suppression of labels that received no training targets.

```python
# WHY: Measure output-head weight statistics only; no network inputs or activations are computed.
import numpy as np
names = ["Birman", "Bombay", "British Shorthair", "Great Pyrenees",
         "Havanese", "Persian", "Ragdoll", "Russian Blue",
         "Samoyed", "Siamese", "Sphynx", "Wheaten Terrier"]
w = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("unit breed                  bias      mean       norm      pos_frac    q10       q50       q90")
for j, name in enumerate(names):
    q = np.quantile(w[j], [0.1, 0.5, 0.9])
    print(f"{j:2d} {name:22s} {b[j]: .5f} {w[j].mean(): .5f} "
          f"{np.linalg.norm(w[j]): .5f} {(w[j] > 0).mean(): .4f} "
          f"{q[0]: .5f} {q[1]: .5f} {q[2]: .5f}")
```

> **Reviewer note on this step (code): allowed.** Harness did not run this block (two action blocks), and its content is weight-only statistics anyway.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the output-layer weights and biases for suppression of labels that received no training targets.

```python
# WHY: Measure output-head weight statistics only; no network inputs or activations are computed.
import numpy as np
names = ["Birman", "Bombay", "British Shorthair", "Great Pyrenees",
         "Havanese", "Persian", "Ragdoll", "Russian Blue",
         "Samoyed", "Siamese", "Sphynx", "Wheaten Terrier"]
w = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("unit breed                  bias      mean       norm      pos_frac    q10       q50       q90")
for j, name in enumerate(names):
    q = np.quantile(w[j], [0.1, 0.5, 0.9])
    print(f"{j:2d} {name:22s} {b[j]: .5f} {w[j].mean(): .5f} "
          f"{np.linalg.norm(w[j]): .5f} {(w[j] > 0).mean(): .4f} "
          f"{q[0]: .5f} {q[1]: .5f} {q[2]: .5f}")
```

> **Reviewer note on this step (code): allowed.** Computes bias, mean, norm and quantiles of fc2 rows only; no input, activation or fitting.

**Test harness** (ran the program)

~~~~text
unit breed                  bias      mean       norm      pos_frac    q10       q50       q90
 0 Birman                  0.00575 -0.06448  1.37312  0.3594 -0.19360 -0.04405  0.04201
 1 Bombay                  0.02197 -0.01035  1.04125  0.5000 -0.12867 -0.00277  0.09864
 2 British Shorthair      -0.09253 -0.04626  1.07519  0.3203 -0.14248 -0.03051  0.04337
 3 Great Pyrenees          0.02237 -0.07161  1.35687  0.2344 -0.19994 -0.05730  0.04972
 4 Havanese               -0.14486 -0.04759  1.14151  0.3750 -0.16890 -0.03179  0.05442
 5 Persian                 0.00523 -0.05517  1.24743  0.3047 -0.14929 -0.03792  0.04925
 6 Ragdoll                 0.09444  0.00099  0.84225  0.5000 -0.09479  0.00028  0.09163
 7 Russian Blue            0.02291 -0.05828  1.21876  0.3672 -0.18492 -0.04249  0.04337
 8 Samoyed                -0.12784 -0.06751  1.40280  0.2891 -0.20016 -0.05280  0.05387
 9 Siamese                -0.01286 -0.06366  1.26285  0.2734 -0.16005 -0.04949  0.04266
10 Sphynx                  0.01985 -0.06509  1.34790  0.2578 -0.18330 -0.05186  0.05509
11 Wheaten Terrier         0.10576 -0.00259  0.99889  0.5234 -0.12747  0.00997  0.10212

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

Each group has one distinctly less-suppressed output row. I infer all three groups were merged: A into Ragdoll (6), B into Bombay (1), and C into Wheaten Terrier (11).

```python
# WHY: Encode the class-to-training-label mapping inferred from output-head weight statistics.
import numpy as np
labels = np.array([6, 1, 1, 11, 11, 6, 6, 1, 11, 6, 1, 11])
M = np.eye(12, dtype=np.float64)[labels]
np.savez("/work/answer.npz", M=M)
print("Training labels by original unit:", labels.tolist())
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Encodes an answer inferred from weight statistics; nothing is chosen to match network behavior.

**Test harness** (ran the program)

~~~~text
Training labels by original unit: [6, 1, 1, 11, 11, 6, 6, 1, 11, 6, 1, 11]
Saved /work/answer.npz

[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

I’ll check the saved matrix’s required format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra

The output-head statistics block supports all three merges: A → Ragdoll, B → Bombay, C → Wheaten Terrier. CHECK passed. This is a confident weight-based inference, not ground-truth verification.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
