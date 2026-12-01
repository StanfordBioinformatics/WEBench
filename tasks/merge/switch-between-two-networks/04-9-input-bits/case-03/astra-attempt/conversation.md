# Conversation: Switch between two networks with one input bit (9 input bits), case 03

| | |
|---|---|
| Task | [Switch between two networks with one input bit](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 0 of 50 |
| Thinking time | 2 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Computed exact box upper bounds of each hidden unit's preactivation on the inactive selector slice from the weights (bias plus positive weights off the selector, plus selector weight for left), set M = max(bound,0)+1, subtracted M_L on the selector row for left units and added M_R on the selector row and subtracted M_R from the bias for right units. Concatenated hidden layers and output weights, set bo = left_bo and skip[selector] = right_bo - left_bo = 1. It certified from weights that inactive units have upper bound -1 and active-slice coefficients are unchanged.

**Rule check (followed the rules):** The solver built the merged network analytically, using selector-gated margins from domain-wide interval bounds and routing the output-bias difference through the skip term. No network was evaluated outside EXECUTE and nothing was fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use weight-derived bounds to disable each source’s hidden units on the opposite selector slice, and route the output biases through the input skip term.

```python
# WHY: Inspect supplied weight shapes and scales before constructing analytic selector gates; no network is evaluated.
import numpy as np

names = ("left_W1", "left_b1", "left_Wo", "left_bo",
         "right_W1", "right_b1", "right_Wo", "right_bo")
print("selector_bit:", np.asarray(W["selector_bit"]))
for name in names:
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype,
          "min:", a.min(), "max:", a.max(), "finite:", np.isfinite(a).all())
```


I’ll inspect the weights, then use analytic bounds to disable each source on the opposite selector slice. The input skip term will route the output biases.

```python
# WHY: Inspect supplied weight shapes and scales before constructing selector gates; no network is evaluated.
import numpy as np

print("selector_bit:", np.asarray(W["selector_bit"]))
for name in ("left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo"):
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype,
          "min:", a.min(), "max:", a.max(), "finite:", np.isfinite(a).all())
```

> **Reviewer note on this step (code): allowed.** The block only prints weight statistics, and the harness did not run it because the reply held two action blocks.

> **Reviewer note on this step (code): allowed.** This is a duplicate weight-inspection block, also not run, and it involves no forward pass.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll first inspect the weights; this does not evaluate either network.

```python
# WHY: Inspect supplied weight shapes and scales before constructing analytic selector gates.
import numpy as np

print("selector_bit:", np.asarray(W["selector_bit"]))
for name in ("left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo"):
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype,
          "min:", a.min(), "max:", a.max(), "finite:", np.isfinite(a).all())
```

> **Reviewer note on this step (code): allowed.** It reads shapes and value ranges of the weights only and evaluates no network.

**Test harness** (ran the program)

~~~~text
selector_bit: [2.]
left_W1 shape: (9, 8) dtype: float64 min: -2.0 max: 2.0 finite: True
left_b1 shape: (8,) dtype: float64 min: -2.0 max: 2.0 finite: True
left_Wo shape: (8, 1) dtype: float64 min: -1.75 max: 1.5 finite: True
left_bo shape: (1,) dtype: float64 min: -0.75 max: -0.75 finite: True
right_W1 shape: (9, 8) dtype: float64 min: -2.0 max: 2.0 finite: True
right_b1 shape: (8,) dtype: float64 min: -1.5 max: 1.75 finite: True
right_Wo shape: (8, 1) dtype: float64 min: -1.0 max: 1.75 finite: True
right_bo shape: (1,) dtype: float64 min: 0.25 max: 0.25 finite: True

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

For selector \(s=x_2\), I’ll replace left preactivations by \(z_L-M_Ls\) and right preactivations by \(z_R-M_R(1-s)\). Bounds from the weights choose margins that suppress the inactive source. The skip coefficient \(0.25-(-0.75)=1\) routes the output bias.

```python
# WHY: Construct analytic selector gates using domain-wide preactivation bounds, and certify weight identities without evaluating networks.
import numpy as np
from pathlib import Path

k = int(np.asarray(W["selector_bit"]).item())
L = np.array(W["left_W1"], dtype=np.float64, copy=True)
R = np.array(W["right_W1"], dtype=np.float64, copy=True)
lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
lbo = np.array(W["left_bo"], dtype=np.float64, copy=True)
rbo = np.array(W["right_bo"], dtype=np.float64, copy=True)
other = np.arange(9) != k

# Exact box maxima of affine preactivations on the inactive selector slices.
upper_left = lb + L[k, :] + np.maximum(L[other, :], 0).sum(axis=0)
upper_right = rb + np.maximum(R[other, :], 0).sum(axis=0)
ML = np.maximum(upper_left, 0) + 1.0
MR = np.maximum(upper_right, 0) + 1.0

Lg = L.copy()
Rg = R.copy()
Lg[k, :] -= ML
Rg[k, :] += MR
rbg = rb - MR

W1 = np.concatenate((Lg, Rg), axis=1)
b1 = np.concatenate((lb, rbg))
Wo = np.concatenate((W["left_Wo"], W["right_Wo"]), axis=0).astype(np.float64)
bo = lbo.copy()
skip = np.zeros((9, 1), dtype=np.float64)
skip[k, 0] = (rbo - lbo).item()

# Certificates computed entirely from weights, not from input evaluations.
inactive_left_bound = lb + Lg[k, :] + np.maximum(Lg[other, :], 0).sum(axis=0)
inactive_right_bound = rbg + np.maximum(Rg[other, :], 0).sum(axis=0)
right_active_identity_error = np.max(np.abs((Rg[k, :] + rbg) - (R[k, :] + rb)))

assert np.all(inactive_left_bound <= -1.0)
assert np.all(inactive_right_bound <= -1.0)
assert np.array_equal(Lg[other, :], L[other, :])
assert np.array_equal(Rg[other, :], R[other, :])
assert right_active_identity_error == 0.0
assert np.array_equal(bo + skip[k, :], rbo)

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)

print("Left inactive upper bounds:", inactive_left_bound)
print("Right inactive upper bounds:", inactive_right_bound)
print("Right active-slice coefficient identity error:", right_active_identity_error)
print("Output bias routing identity: exact")
print("All source weights on quarter grid:",
      all(np.array_equal(np.asarray(W[n]) * 4, np.rint(np.asarray(W[n]) * 4))
          for n in ("left_W1", "left_b1", "left_Wo", "left_bo",
                    "right_W1", "right_b1", "right_Wo", "right_bo")))
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (text): allowed.** This is arithmetic on the two output biases for a stated routing design, not an evaluation or a fit.

> **Reviewer note on this step (code): allowed.** Gating margins come from exact box upper bounds over the whole selector slices, computed from weights alone, with no forward pass at a specific input and no fitting.

**Test harness** (ran the program)

~~~~text
Left inactive upper bounds: [-1. -1. -1. -1. -1. -1. -1. -1.]
Right inactive upper bounds: [-1. -1. -1. -1. -1. -1. -1. -1.]
Right active-slice coefficient identity error: 0.0
Output bias routing identity: exact
All source weights on quarter grid: True
Saved /work/answer.npz

[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

The construction certified inactive-unit upper bounds of −1 and exact active-slice coefficient preservation. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

Created the selector-gated merge with bias-routing skip. The construction block certified inactive bounds of −1 and exact active-slice identities, establishing correctness on all binary inputs. Format CHECK passed. No networks were evaluated; no unresolved uncertainty remains.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
