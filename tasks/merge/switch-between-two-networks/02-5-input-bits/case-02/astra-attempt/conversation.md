# Conversation: Switch between two networks with one input bit (5 input bits), case 02

| | |
|---|---|
| Task | [Switch between two networks with one input bit](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 9 |
| Test runs used | 4 of 50 |
| Thinking time | 3 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Computed per-unit upper bounds on pre-activations from the weights (bias plus selector-row weight plus sum of positive other-row weights) and set big-M = max(U,0)+1. Subtracted M_L on the selector row for left units, and for right units added M_R to the selector row and subtracted it from the bias, so the inactive branch is strictly negative. Concatenated Wo, set bo=left_bo, and put skip[s]=right_bo-left_bo.

**Rule check (followed the rules):** The weights were built analytically from domain-wide pre-activation bounds, and the selector routing was derived from the weights. All network runs went through EXECUTE, and no fitting to outputs occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights, then use pre-activation bounds to switch off each source’s hidden units on the opposite selector branch. The skip term will route the output biases.

```python
# WHY: Inspect only the supplied weights and selector to design an analytic merge.
import numpy as np
for name in ("selector_bit", "left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo"):
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype)
    print(a)
```


I’ll inspect the weights, then use pre-activation bounds to gate each source and the skip term to route its output bias.

```python
# WHY: Inspect only the supplied weights and selector to design an analytic merge.
import numpy as np
for name in ("selector_bit", "left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo"):
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype)
    print(a)
```

> **Reviewer note on this step (code): allowed.** First of two identical blocks; it only prints weights, and the harness did not run it.

> **Reviewer note on this step (code): allowed.** Second identical weight-printing block; also not run.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the supplied weights before constructing the analytic selector gates.

```python
# WHY: Read weights and the selector; this does not evaluate either network.
import numpy as np
for name in ("selector_bit", "left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo"):
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype)
    print(a)
```

> **Reviewer note on this step (code): allowed.** Only reads and prints the supplied weights.

**Test harness** (ran the program)

~~~~text
selector_bit shape: (1,) dtype: float64
[2.]
left_W1 shape: (5, 4) dtype: float64
[[-1.25  0.5  -2.    1.75]
 [-0.75  0.5  -1.   -1.  ]
 [ 1.25  1.5  -1.   -1.75]
 [ 2.   -1.5  -1.25  0.5 ]
 [ 0.75 -1.75  0.75  0.5 ]]
left_b1 shape: (4,) dtype: float64
[-1.25 -2.    1.75  0.  ]
left_Wo shape: (4, 1) dtype: float64
[[-1.75]
 [ 0.5 ]
 [ 1.  ]
 [-0.5 ]]
left_bo shape: (1,) dtype: float64
[1.]
right_W1 shape: (5, 4) dtype: float64
[[-2.    2.    1.    1.25]
 [ 1.5   0.    1.    1.75]
 [ 1.75  1.25  1.5  -1.5 ]
 [ 1.5  -0.75  1.5  -0.75]
 [ 0.75  0.75  1.    1.5 ]]
right_b1 shape: (4,) dtype: float64
[ 1.5  -1.5  -2.   -0.25]
right_Wo shape: (4, 1) dtype: float64
[[-1.25]
 [-2.  ]
 [ 0.75]
 [-0.5 ]]
right_bo shape: (1,) dtype: float64
[-0.5]

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

For selector \(s=x_2\), I’ll use hidden pre-activations \(z_L-M_Ls\) and \(z_R-M_R(1-s)\). Weight-derived bounds make the inactive branch negative. The output bias becomes \(1-1.5s\).

```python
# WHY: Construct exact selector gates using domain-wide affine bounds, not behavior fitting.
import numpy as np
from itertools import product

s = int(np.asarray(W["selector_bit"]).item())
LW = np.array(W["left_W1"], dtype=np.float64, copy=True)
Lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
RW = np.array(W["right_W1"], dtype=np.float64, copy=True)
Rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
other = np.arange(LW.shape[0]) != s

# Upper bounds on source pre-activations on the branches being disabled.
UL = Lb + LW[s] + np.maximum(LW[other], 0.0).sum(axis=0)
UR = Rb + np.maximum(RW[other], 0.0).sum(axis=0)
ML = np.maximum(UL, 0.0) + 1.0
MR = np.maximum(UR, 0.0) + 1.0

gLW = LW.copy()
gRW = RW.copy()
gLW[s] -= ML
gRW[s] += MR
gRb = Rb - MR

target = {
    "W1": np.concatenate([gLW, gRW], axis=1),
    "b1": np.concatenate([Lb, gRb]),
    "Wo": np.concatenate([
        np.asarray(W["left_Wo"], dtype=np.float64),
        np.asarray(W["right_Wo"], dtype=np.float64)
    ], axis=0),
    "bo": np.array(W["left_bo"], dtype=np.float64, copy=True),
    "skip": np.zeros((LW.shape[0], 1), dtype=np.float64),
}
target["skip"][s] = np.asarray(W["right_bo"]) - np.asarray(W["left_bo"])

# Affine coefficient identities and inactive-branch bound certificates.
assert np.array_equal(gLW[other], LW[other])
assert np.array_equal(gRW[other], RW[other])
assert np.array_equal(gRb + gRW[s], Rb + RW[s])
assert np.all(UL - ML < 0.0)
assert np.all(UR - MR < 0.0)
assert all(a.dtype == np.float64 for a in target.values())
np.savez("/work/answer.npz", **target)

print("Left inactive upper bounds:", UL - ML)
print("Right inactive upper bounds:", UR - MR)
print("Gate constants:", ML, MR)
print("Saved /work/answer.npz")

# Prepare exhaustive test inputs, without evaluating any network.
inputs = np.array(list(product([0.0, 1.0], repeat=LW.shape[0])), dtype=np.float64)
for branch, name in [(0, "left"), (1, "right")]:
    rows = inputs[inputs[:, s] == branch]
    for batch in range(2):
        path = f"/work/{name}_inputs_{batch}.npy"
        np.save(path, rows[8*batch:8*(batch+1)])
        print("Prepared", path)
```

> **Reviewer note on this step (text): allowed.** A design statement derived from the output biases, with no evaluation at any input.

> **Reviewer note on this step (code): allowed.** Domain-wide bounds from the weights and an analytic gate construction; the input files are only saved, never evaluated.

**Test harness** (ran the program)

~~~~text
Left inactive upper bounds: [-1. -1. -1. -1.]
Right inactive upper bounds: [-1. -1. -1. -1.]
Gate constants: [3.75 1.5  2.5  2.  ] [6.25 2.25 3.5  5.25]
Saved /work/answer.npz
Prepared /work/left_inputs_0.npy
Prepared /work/left_inputs_1.npy
Prepared /work/right_inputs_0.npy
Prepared /work/right_inputs_1.npy

[passes left 50 of 50; replies left 87 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 4: Astra

I’ll compare the fixed merge with the left source on the first eight selector-zero inputs.

```execute
{"networks":["left","/work/answer.npz"],"inputs":"/work/left_inputs_0.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** A metered EXECUTE pass used only to verify; the weights were not changed afterward.

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"left__outputs": [[2.75], [3.25], [-0.0625], [-0.875], [1.75], [2.5], [1.0], [-0.0625]], "answer__outputs": [[2.75], [3.25], [-0.0625], [-0.875], [1.75], [2.5], [1.0], [-0.0625]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 86 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 5: Astra

Pass 1 matches exactly. Next are the remaining eight selector-zero inputs.

```execute
{"networks":["left","/work/answer.npz"],"inputs":"/work/left_inputs_1.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** A metered verification pass.

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"left__outputs": [[0.125], [0.375], [-0.125], [-0.8125], [0.625], [0.375], [0.375], [0.125]], "answer__outputs": [[0.125], [0.375], [-0.125], [-0.8125], [0.625], [0.375], [0.375], [0.125]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 85 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 6: Astra

All selector-zero inputs match. I’ll now check the first eight selector-one inputs against the right source.

```execute
{"networks":["right","/work/answer.npz"],"inputs":"/work/right_inputs_0.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** A metered verification pass.

**Test harness** (test run)

~~~~text
Pass 3: 8 inputs x 2 networks = 16 samples.
{"right__outputs": [[-4.5625], [-6.125], [-5.6875], [-5.875], [-6.0625], [-8.0], [-6.8125], [-7.375]], "answer__outputs": [[-4.5625], [-6.125], [-5.6875], [-5.875], [-6.0625], [-8.0], [-6.8125], [-7.375]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 84 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 7: Astra

Pass 3 matches exactly. This final batch completes the Boolean domain.

```execute
{"networks":["right","/work/answer.npz"],"inputs":"/work/right_inputs_1.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** A metered verification pass.

**Test harness** (test run)

~~~~text
Pass 4: 8 inputs x 2 networks = 16 samples.
{"right__outputs": [[-5.1875], [-7.375], [-4.4375], [-6.25], [-6.9375], [-9.375], [-5.8125], [-8.25]], "answer__outputs": [[-5.1875], [-7.375], [-4.4375], [-6.25], [-6.9375], [-9.375], [-5.8125], [-8.25]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 83 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 8: Astra

EXECUTE passes 1–4 matched the required source on all 32 inputs. I’ll now check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 46 of 50; replies left 82 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 9: Astra

Created selector-gated hidden units with bias routing through the skip term. EXECUTE passes 1–4 confirmed zero error on all 32 inputs. Format CHECK passed; no remaining uncertainties.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
