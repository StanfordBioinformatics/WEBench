# Conversation: Switch between two networks with one input bit (11 input bits), case 04

| | |
|---|---|
| Task | [Switch between two networks with one input bit](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 0 of 50 |
| Thinking time | 3 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Read selector_bit=5 and computed interval upper bounds of each source's pre-activations over its inactive half, then set M = max(U,0)+1. It concatenated the hidden layers, subtracted M_L from left units' selector row, and added M_R to the selector row with -M_R in the bias for right units, so each source is off on the other half. It kept bo=left_bo and set skip[s]=right_bo-left_bo, then checked the bounds and quarter-grid float exactness algebraically before saving.

**Rule check (followed the rules):** The solver built selector-gated weights analytically and certified them with interval bounds over whole selector halves. No forward passes outside EXECUTE, no fitting and no search.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll gate the two hidden layers using pre-activation bounds, then switch their output biases with the input skip term. First I’ll inspect the weight scales and bounds.

```python
# WHY: Inspect supplied weights and compute interval upper bounds over whole selector half-domains; no network is run.
import numpy as np

s_array = np.asarray(W["selector_bit"])
s = int(s_array.item())
assert s_array.item() == s and 0 <= s < 11
print("selector_bit:", s)

for name in ("left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo"):
    a = np.asarray(W[name])
    assert np.isfinite(a).all()
    print(name, "shape:", a.shape, "dtype:", a.dtype,
          "max_abs:", float(np.max(np.abs(a))))

other = np.arange(11) != s
for side, inactive_selector in (("left", 1), ("right", 0)):
    A = np.asarray(W[side + "_W1"], dtype=np.float64)
    b = np.asarray(W[side + "_b1"], dtype=np.float64)
    upper = b + inactive_selector * A[s] + np.maximum(A[other], 0).sum(axis=0)
    print(side, "inactive-half upper bounds:", upper.tolist())
```


I’ll gate each source’s hidden units using pre-activation bounds and use the skip term to switch output biases.

```python
# WHY: Inspect weight scales and bound pre-activations over entire inactive selector halves; no network is run.
import numpy as np

s_array = np.asarray(W["selector_bit"])
s = int(s_array.item())
assert s_array.item() == s and 0 <= s < 11
print("selector_bit:", s)

for name in ("left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo"):
    a = np.asarray(W[name])
    assert np.isfinite(a).all()
    print(name, "shape:", a.shape, "dtype:", a.dtype,
          "max_abs:", float(np.max(np.abs(a))))

other = np.arange(11) != s
for side, inactive_selector in (("left", 1), ("right", 0)):
    A = np.asarray(W[side + "_W1"], dtype=np.float64)
    b = np.asarray(W[side + "_b1"], dtype=np.float64)
    upper = b + inactive_selector * A[s] + np.maximum(A[other], 0).sum(axis=0)
    print(side, "inactive-half upper bounds:", upper.tolist())
```

> **Reviewer note on this step (code): allowed.** The block was not run (two action blocks), and its content is weight inspection plus interval bounds over whole selector halves.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weights and bound each source’s inactive selector half, without running either network.

```python
# WHY: Inspect weight scales and bound pre-activations over entire selector half-domains; no network is run.
import numpy as np

s_array = np.asarray(W["selector_bit"])
s = int(s_array.item())
assert s_array.item() == s and 0 <= s < 11
print("selector_bit:", s)

for name in ("left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo"):
    a = np.asarray(W[name])
    assert np.isfinite(a).all()
    print(name, "shape:", a.shape, "dtype:", a.dtype,
          "max_abs:", float(np.max(np.abs(a))))

other = np.arange(11) != s
for side, inactive_selector in (("left", 1), ("right", 0)):
    A = np.asarray(W[side + "_W1"], dtype=np.float64)
    b = np.asarray(W[side + "_b1"], dtype=np.float64)
    upper = b + inactive_selector * A[s] + np.maximum(A[other], 0).sum(axis=0)
    print(side, "inactive-half upper bounds:", upper.tolist())
```

> **Reviewer note on this step (code): allowed.** Computes weight norms and interval upper bounds over entire half-domains; no forward pass on a specific input.

**Test harness** (ran the program)

~~~~text
selector_bit: 5
left_W1 shape: (11, 10) dtype: float64 max_abs: 2.0
left_b1 shape: (10,) dtype: float64 max_abs: 1.75
left_Wo shape: (10, 1) dtype: float64 max_abs: 2.0
left_bo shape: (1,) dtype: float64 max_abs: 0.75
right_W1 shape: (11, 10) dtype: float64 max_abs: 2.0
right_b1 shape: (10,) dtype: float64 max_abs: 2.0
right_Wo shape: (10, 1) dtype: float64 max_abs: 1.75
right_bo shape: (1,) dtype: float64 max_abs: 0.5
left inactive-half upper bounds: [6.0, -1.0, 9.25, 3.5, 4.75, 8.0, 5.0, 5.0, 6.25, 10.25]
right inactive-half upper bounds: [7.75, 8.0, 7.0, 2.0, 0.75, 5.75, 8.75, 7.0, 6.0, 5.0]

[passes left 50 of 50; replies left 88 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 3: Astra

Use \(z'_L=z_L-M_Ls\) and \(z'_R=z_R-M_R(1-s)\), where each gate exceeds its inactive-half upper bound. The skip coefficient switches the output bias.

```python
# WHY: Construct selector gates analytically, certify inactive-half bounds and exact representability, and save target weights.
import os
import numpy as np

s = int(W["selector_bit"].item())
other = np.arange(11) != s
names = ("left_W1", "left_b1", "left_Wo", "left_bo",
         "right_W1", "right_b1", "right_Wo", "right_bo")
src = {name: np.array(W[name], dtype=np.float64, copy=True) for name in names}

# Verify the exact arithmetic lattice before relying on it.
assert all(np.array_equal(a * 4, np.rint(a * 4)) for a in src.values())

LA, Lb = src["left_W1"], src["left_b1"]
RA, Rb = src["right_W1"], src["right_b1"]
UL = Lb + LA[s] + np.maximum(LA[other], 0).sum(axis=0)
UR = Rb + np.maximum(RA[other], 0).sum(axis=0)
ML = np.maximum(UL, 0) + 1
MR = np.maximum(UR, 0) + 1

A = np.concatenate((LA, RA), axis=1)
b = np.concatenate((Lb, Rb))
O = np.concatenate((src["left_Wo"], src["right_Wo"]), axis=0)
A[s, :10] -= ML
A[s, 10:] += MR
b[10:] -= MR
bo = src["left_bo"].copy()
skip = np.zeros((11, 1), dtype=np.float64)
skip[s] = src["right_bo"] - src["left_bo"]

# Algebraic checks that selected affine functions and biases are preserved.
assert np.array_equal(A[other, :10], LA[other])
assert np.array_equal(b[:10], Lb)
assert np.array_equal(A[other, 10:], RA[other])
assert np.array_equal(b[10:] + A[s, 10:], Rb + RA[s])
assert np.array_equal(bo + skip[s], src["right_bo"])

# Whole-half-domain upper bounds: both inactive layers are strictly off.
inactive_left = b[:10] + A[s, :10] + np.maximum(A[other, :10], 0).sum(axis=0)
inactive_right = b[10:] + np.maximum(A[other, 10:], 0).sum(axis=0)
assert np.all(inactive_left <= -1)
assert np.all(inactive_right <= -1)

target = dict(W1=A, b1=b, Wo=O, bo=bo, skip=skip)
assert all(a.dtype == np.float64 for a in target.values())
assert all(np.array_equal(a * 4, np.rint(a * 4)) for a in target.values())

# Bounds on absolute sums certify that quarter-grid hidden arithmetic
# and sixteenth-grid output arithmetic stay exactly representable.
for label, aa, bb, oo, bias, sk in (
    ("left", LA, Lb, src["left_Wo"], src["left_bo"], np.zeros((11, 1))),
    ("right", RA, Rb, src["right_Wo"], src["right_bo"], np.zeros((11, 1))),
    ("target", A, b, O, bo, skip),
):
    pre_bound = np.abs(aa).sum(axis=0) + np.abs(bb)
    output_bound = pre_bound @ np.abs(oo) + np.abs(bias) + np.abs(sk).sum(axis=0)
    assert np.max(pre_bound) < 2**40
    assert np.max(output_bound) < 2**40
    print(label, "absolute-sum bounds:",
          float(np.max(pre_bound)), float(np.max(output_bound)))

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **target)
print("left inactive upper bounds:", inactive_left.tolist())
print("right inactive upper bounds:", inactive_right.tolist())
print("Quarter-grid exactness verified. Saved /work/answer.npz.")
```

> **Reviewer note on this step (code): allowed.** Builds the merged weights analytically from a stated gating design and certifies it with whole-domain interval bounds and absolute-sum bounds; no network is executed and nothing is fitted.

**Test harness** (ran the program)

~~~~text
left absolute-sum bounds: 17.75 140.375
right absolute-sum bounds: 16.5 129.0625
target absolute-sum bounds: 30.5 443.75
left inactive upper bounds: [-1.0, -2.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]
right inactive upper bounds: [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]
Quarter-grid exactness verified. Saved /work/answer.npz.

[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

The construction preserves each selected source and bounds every inactive unit below zero. The verified quarter-grid and magnitude bounds also establish exact float64 arithmetic.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

Created selector-gated hidden layers with a bias-switching skip. The construction block verified inactive bounds ≤ −1 and exact arithmetic, proving equality on all 2048 inputs. CHECK passed. No networks were run; no unresolved uncertainty.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
