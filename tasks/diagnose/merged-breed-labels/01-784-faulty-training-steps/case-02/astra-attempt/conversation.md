# Conversation: Identify which breed labels were merged (784 faulty training steps), case 02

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

**What Astra did:** The solver computed per-row statistics of fc2 (bias, mean, std, norm, fraction positive) and the cosine-similarity matrix of fc2 rows, once. In each group it picked the row with mean near zero or positive, smaller norm and more positive weights (Boxer 3 in A, Samoyed 8 in C) as the absorber. It called group B healthy because no B row stood out, and wrote M by hand from that reading.

**Rule check (followed the rules):** The solver used only fc2 weight statistics and cosine similarities, then wrote the answer matrix. No network execution outside EXECUTE and no fitting occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the output-layer weights and biases for signs of labels suppressed during fine-tuning, without running the network.

```python
# WHY: Compare output-row weight statistics; labels absent from fine-tuning receive only suppressive cross-entropy gradients.
import numpy as np

V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
names = ["American Bulldog", "American Pit Bull Terrier", "Bombay", "Boxer",
         "British Shorthair", "Great Pyrenees", "Havanese", "Russian Blue",
         "Samoyed", "Sphynx", "Staffordshire Bull Terrier", "Wheaten Terrier"]
print("fc2 weight statistics")
print("unit breed                         bias      mean       std       norm    positive%")
for j in range(12):
    print(f"{j:2d} {names[j]:28s} {b[j]:9.5f} {V[j].mean():9.5f} "
          f"{V[j].std():9.5f} {np.linalg.norm(V[j]):9.5f} {100*np.mean(V[j]>0):9.2f}")
print("\nOutput-row cosine similarities:")
U = V / np.linalg.norm(V, axis=1, keepdims=True)
print(np.round(U @ U.T, 3))
```


Please run the weight-statistics block above.

> **Reviewer note on this step (code): allowed.** Computes statistics and cosine similarities of fc2 weights only; no input is run through the network.

**Test harness** (ran the program)

~~~~text
fc2 weight statistics
unit breed                         bias      mean       std       norm    positive%
 0 American Bulldog              -0.03136  -0.07765   0.10745   1.49990     26.56
 1 American Pit Bull Terrier     -0.09824  -0.06921   0.11045   1.47470     30.47
 2 Bombay                        -0.01899  -0.05819   0.12712   1.58176     37.50
 3 Boxer                          0.05376   0.00715   0.07113   0.80878     54.69
 4 British Shorthair             -0.05019  -0.03011   0.10006   1.18218     46.09
 5 Great Pyrenees                -0.10681  -0.08327   0.11608   1.61628     28.91
 6 Havanese                      -0.10089  -0.05852   0.10282   1.33850     34.38
 7 Russian Blue                   0.10847  -0.03700   0.10230   1.23079     39.84
 8 Samoyed                       -0.07707   0.00234   0.08805   0.99649     58.59
 9 Sphynx                         0.10587  -0.03573   0.11386   1.35011     43.75
10 Staffordshire Bull Terrier    -0.03597  -0.06282   0.10692   1.40297     33.59
11 Wheaten Terrier                0.06315  -0.07448   0.10830   1.48708     25.00

Output-row cosine similarities:
[[ 1.     0.67   0.059  0.027 -0.093  0.741  0.609  0.16   0.034  0.148
   0.674  0.65 ]
 [ 0.67   1.     0.044  0.16  -0.013  0.577  0.607 -0.039 -0.184  0.23
   0.745  0.704]
 [ 0.059  0.044  1.     0.087  0.207 -0.086  0.093  0.277 -0.386  0.055
   0.191 -0.03 ]
 [ 0.027  0.16   0.087  1.    -0.133 -0.18   0.042 -0.221 -0.245  0.048
   0.078 -0.133]
 [-0.093 -0.013  0.207 -0.133  1.     0.054 -0.099  0.46  -0.007  0.229
  -0.095  0.099]
 [ 0.741  0.577 -0.086 -0.18   0.054  1.     0.616  0.144  0.278  0.074
   0.511  0.729]
 [ 0.609  0.607  0.093  0.042 -0.099  0.616  1.    -0.096 -0.022 -0.093
   0.667  0.678]
 [ 0.16  -0.039  0.277 -0.221  0.46   0.144 -0.096  1.    -0.153  0.225
   0.069  0.101]
 [ 0.034 -0.184 -0.386 -0.245 -0.007  0.278 -0.022 -0.153  1.     0.003
  -0.291  0.047]
 [ 0.148  0.23   0.055  0.048  0.229  0.074 -0.093  0.225  0.003  1.
   0.014  0.234]
 [ 0.674  0.745  0.191  0.078 -0.095  0.511  0.667  0.069 -0.291  0.014
   1.     0.587]
 [ 0.65   0.704 -0.03  -0.133  0.099  0.729  0.678  0.101  0.047  0.234
   0.587  1.   ]]

[passes left 50 of 50; replies left 89 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 2: Astra

The weight statistics indicate **A → Boxer (3)** and **C → Samoyed (8)**, with **B unchanged**. The six discarded-label rows have negative means and strongly aligned weights; the retained rows remain distinct.

```python
# WHY: Encode the relabelling inferred from the output-layer weight statistics.
import numpy as np

labels = np.array([3, 3, 2, 3, 4, 8, 8, 7, 8, 9, 3, 8])
M = np.zeros((12, 12), dtype=np.float64)
M[np.arange(12), labels] = 1.0

assert np.all(M.sum(axis=1) == 1.0)
np.savez("/work/answer.npz", M=M)
print("Class-to-training-label mapping:", labels.tolist())
```

> **Reviewer note on this step (code): allowed.** Encodes an answer inferred from weight statistics; no execution or fitting to behavior.

**Test harness** (ran the program)

~~~~text
Class-to-training-label mapping: [3, 3, 2, 3, 4, 8, 8, 7, 8, 9, 3, 8]

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

I’ll check the saved matrix’s format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

Submitting **A → Boxer, B unchanged, C → Samoyed**, inferred from row means and cosine similarities in the weight-statistics block. Format CHECK passed. No EXECUTE tests were run; the inferred relabelling is not independently verified.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
