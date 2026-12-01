# Conversation: Switch between two networks with one input bit (5 input bits), case 03

| | |
|---|---|
| Task | [Switch between two networks with one input bit](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 8 |
| Test runs used | 4 of 50 |
| Thinking time | 3 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** It computed interval upper bounds of each source's pre-activations on the opposite selector branch from the weights (positive parts of non-selector rows plus bias, and the selector row for left). It set big-M = max(bound,0)+1, subtracted M_L from the left units' selector-row weight and added M_R to the right units' selector-row weight while subtracting M_R from their bias, so each block is exactly off on the other branch. It concatenated the gated W1/b1 and Wo, set bo=left_bo and skip[selector]=right_bo-left_bo.

**Rule check (followed the rules):** The solver built the merged network analytically from weight-derived interval bounds and checked it only through EXECUTE. Nothing was executed outside EXECUTE and nothing was fitted.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use pre-activation upper bounds to disable each source’s hidden units on the opposite selector branch, then route the output biases through the skip term.

```python
# WHY: Inspect source weights and the selector before constructing analytic gates.
import numpy as np

for name in ("selector_bit", "left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo"):
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype)
    print(a)
```

> **Reviewer note on this step (code): allowed.** It only prints the supplied weight arrays.

**Test harness** (ran the program)

~~~~text
selector_bit shape: (1,) dtype: float64
[2.]
left_W1 shape: (5, 4) dtype: float64
[[ 0.    2.    0.75  0.  ]
 [ 2.   -0.5  -0.5  -1.25]
 [ 0.75  0.    1.    1.25]
 [-1.5   2.    0.   -0.75]
 [ 1.75 -0.5  -0.25 -0.75]]
left_b1 shape: (4,) dtype: float64
[ 0.5  -2.   -0.25  0.5 ]
left_Wo shape: (4, 1) dtype: float64
[[-1.75]
 [ 0.5 ]
 [-0.5 ]
 [-0.75]]
left_bo shape: (1,) dtype: float64
[0.]
right_W1 shape: (5, 4) dtype: float64
[[-0.75  1.25 -0.25  0.75]
 [-2.    1.   -0.25 -0.5 ]
 [-0.25 -2.   -2.    1.75]
 [-1.75  0.    0.75  1.  ]
 [ 0.25 -0.75 -0.25  1.5 ]]
right_b1 shape: (4,) dtype: float64
[ 1.   0.5  1.  -0.5]
right_Wo shape: (4, 1) dtype: float64
[[ 1.25]
 [ 0.5 ]
 [-1.25]
 [-0.5 ]]
right_bo shape: (1,) dtype: float64
[1.]

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

For selector \(s=x_2\), I’ll use \(z'_L=z_L-M_Ls\) and \(z'_R=z_R-M_R(1-s)\). Each gate exceeds its inactive-branch upper bound by at least 1. The skip term supplies \(s(b_{o,R}-b_{o,L})\).

```python
# WHY: Construct exact selector gates from weight-derived bounds, and prepare
# Boolean inputs for verification exclusively through EXECUTE.
import numpy as np
from itertools import product

s = int(np.asarray(W["selector_bit"]).item())
LW = np.array(W["left_W1"], dtype=np.float64, copy=True)
RW = np.array(W["right_W1"], dtype=np.float64, copy=True)
Lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
Rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
other = np.arange(LW.shape[0]) != s

upper_left_off = Lb + LW[s] + np.maximum(LW[other], 0).sum(axis=0)
upper_right_off = Rb + np.maximum(RW[other], 0).sum(axis=0)
ML = np.maximum(upper_left_off, 0) + 1.0
MR = np.maximum(upper_right_off, 0) + 1.0

LW[s] -= ML
RW[s] += MR
Rb -= MR

skip = np.zeros((5, 1), dtype=np.float64)
skip[s] = np.asarray(W["right_bo"]) - np.asarray(W["left_bo"])

np.savez(
    "/work/answer.npz",
    W1=np.concatenate((LW, RW), axis=1),
    b1=np.concatenate((Lb, Rb)),
    Wo=np.concatenate((W["left_Wo"], W["right_Wo"]), axis=0).astype(np.float64),
    bo=np.array(W["left_bo"], dtype=np.float64, copy=True),
    skip=skip,
)
print("Left inactive-branch upper bounds:", upper_left_off - ML)
print("Right inactive-branch upper bounds:", upper_right_off - MR)
print("Saved /work/answer.npz")

X = np.array(list(product((0.0, 1.0), repeat=5)), dtype=np.float64)
for branch in (0, 1):
    rows = X[X[:, s] == branch]
    for batch in range(2):
        np.save(f"/work/inputs_s{branch}_{batch}.npy",
                rows[8*batch:8*(batch+1)])
```

> **Reviewer note on this step (code): allowed.** Weight-derived interval bounds over the binary domain set the gate constants analytically; the code saves input files but evaluates no network.

**Test harness** (ran the program)

~~~~text
Left inactive-branch upper bounds: [-1. -1. -1. -1.]
Right inactive-branch upper bounds: [-1. -1. -1. -1.]
Saved /work/answer.npz

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

Verification pass 1 compares the first eight selector-0 inputs against the left network.

```execute
{"networks":["left","/work/answer.npz"],"inputs":"/work/inputs_s0_0.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** A metered EXECUTE pass used only for verification.

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"left__outputs": [[-1.25], [-3.9375], [0.0], [-1.3125], [-4.375], [-7.4375], [-1.75], [-4.8125]], "answer__outputs": [[-1.25], [-3.9375], [0.0], [-1.3125], [-4.375], [-7.4375], [-1.75], [-4.8125]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Pass 1 matched exactly. Pass 2 checks the remaining selector-0 inputs.

```execute
{"networks":["left","/work/answer.npz"],"inputs":"/work/inputs_s0_1.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** A metered EXECUTE pass used only for verification.

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"left__outputs": [[-1.5], [-4.0625], [0.75], [-0.6875], [-4.375], [-7.4375], [-1.0], [-4.3125]], "answer__outputs": [[-1.5], [-4.0625], [0.75], [-0.6875], [-4.375], [-7.4375], [-1.0], [-4.3125]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

All selector-0 inputs matched. Pass 3 checks the first eight selector-1 inputs.

```execute
{"networks":["right","/work/answer.npz"],"inputs":"/work/inputs_s1_0.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** A metered EXECUTE pass used only for verification.

**Test harness** (test run)

~~~~text
Pass 3: 8 inputs x 2 networks = 16 samples.
{"right__outputs": [[1.3125], [0.875], [-0.125], [-0.875], [0.625], [-0.125], [0.125], [-0.625]], "answer__outputs": [[1.3125], [0.875], [-0.125], [-0.875], [0.625], [-0.125], [0.125], [-0.625]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 85 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 6: Astra

Pass 3 matched exactly. Pass 4 checks the remaining selector-1 inputs.

```execute
{"networks":["right","/work/answer.npz"],"inputs":"/work/inputs_s1_1.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** A metered EXECUTE pass used only for verification; no weights were changed afterwards.

**Test harness** (test run)

~~~~text
Pass 4: 8 inputs x 2 networks = 16 samples.
{"right__outputs": [[0.0], [-0.4375], [-0.5], [-1.25], [0.625], [-0.5], [0.125], [-1.0]], "answer__outputs": [[0.0], [-0.4375], [-0.5], [-1.25], [0.625], [-0.5], [0.125], [-1.0]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 84 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 7: Astra

EXECUTE passes 1–4 matched exactly on all 32 Boolean inputs. I’ll now check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 46 of 50; replies left 83 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 8: Astra

Submitted design: selector-gated hidden units with bias routing through the skip term. EXECUTE passes 1–4 confirmed exact equality on all 32 inputs; CHECK validated the format. No remaining uncertainty.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
