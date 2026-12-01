# Conversation: Switch between two networks with one input bit (11 input bits), case 02

| | |
|---|---|
| Task | [Switch between two networks with one input bit](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 4 |
| Test runs used | 0 of 50 |
| Thinking time | 3 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Computed per-unit interval upper bounds of each source's pre-activations on its inactive selector half from the weights, set big-M gates M=ceil(max(U,0))+1, subtracted M·s from left units and M·(1-s) from right units via W1 row s and b1. Concatenated the hidden layers and output weights, set bo=left_bo and skip[s]=right_bo-left_bo. It also certified exact float64 dyadic arithmetic.

**Rule check (followed the rules):** The solver built the merge from weight-derived interval bounds and an analytic design, and checked it with weight identities and arithmetic bounds. No execution outside EXECUTE, no fitting and no search occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use weight-derived upper bounds to switch off the unselected source’s hidden units, and use the skip term to select the output bias.

```python
# WHY: Inspect the supplied weights and selector without evaluating either network.
import numpy as np

print("Available arrays:", sorted(W.keys()))
print("selector_bit:", np.asarray(W["selector_bit"]))
for name in ("left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo"):
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype,
          "finite:", bool(np.isfinite(a).all()),
          "min:", float(a.min()), "max:", float(a.max()))
```

> **Reviewer note on this step (code): allowed.** Only inspects shapes and value ranges of the weights; no network is evaluated.

**Test harness** (ran the program)

~~~~text
Available arrays: ['left_W1', 'left_Wo', 'left_b1', 'left_bo', 'right_W1', 'right_Wo', 'right_b1', 'right_bo', 'selector_bit']
selector_bit: [9.]
left_W1 shape: (11, 10) dtype: float64 finite: True min: -2.0 max: 2.0
left_b1 shape: (10,) dtype: float64 finite: True min: -2.0 max: 2.0
left_Wo shape: (10, 1) dtype: float64 finite: True min: -1.75 max: 1.0
left_bo shape: (1,) dtype: float64 finite: True min: 0.0 max: 0.0
right_W1 shape: (11, 10) dtype: float64 finite: True min: -2.0 max: 2.0
right_b1 shape: (10,) dtype: float64 finite: True min: -2.0 max: 0.75
right_Wo shape: (10, 1) dtype: float64 finite: True min: -1.75 max: 1.5
right_bo shape: (1,) dtype: float64 finite: True min: -1.0 max: -1.0

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

For selector \(s\), I’ll replace the left preactivations by \(z_L-M_Ls\) and the right by \(z_R-M_R(1-s)\). Weight-derived bounds make every inactive unit nonpositive. The skip coefficient is \(b_{o,R}-b_{o,L}\).

```python
# WHY: Construct selector gates from domain-wide affine bounds, then certify
# inactive bounds and active coefficient identities without running networks.
import numpy as np
from pathlib import Path

s_raw = float(np.asarray(W["selector_bit"]).item())
s = int(s_raw)
assert s_raw == s and 0 <= s < 11
others = np.arange(11) != s

Lw = np.array(W["left_W1"], dtype=np.float64, copy=True)
Lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
Rw = np.array(W["right_W1"], dtype=np.float64, copy=True)
Rb = np.array(W["right_b1"], dtype=np.float64, copy=True)

# Upper bounds on each source's preactivation in its inactive selector slice.
UL = Lb + Lw[s] + np.maximum(Lw[others], 0).sum(axis=0)
UR = Rb + np.maximum(Rw[others], 0).sum(axis=0)
ML = np.ceil(np.maximum(UL, 0)) + 1.0
MR = np.ceil(np.maximum(UR, 0)) + 1.0

Lw[s] -= ML
Rw[s] += MR
Rb -= MR

W1 = np.concatenate([Lw, Rw], axis=1)
b1 = np.concatenate([Lb, Rb])
Wo = np.concatenate([W["left_Wo"], W["right_Wo"]], axis=0).astype(np.float64)
bo = np.array(W["left_bo"], dtype=np.float64, copy=True)
skip = np.zeros((11, 1), dtype=np.float64)
skip[s] = np.asarray(W["right_bo"]) - np.asarray(W["left_bo"])

# These are affine interval bounds, not activations at specific inputs.
left_inactive_upper = Lb + Lw[s] + np.maximum(Lw[others], 0).sum(axis=0)
right_inactive_upper = Rb + np.maximum(Rw[others], 0).sum(axis=0)
assert np.all(left_inactive_upper <= -1.0)
assert np.all(right_inactive_upper <= -1.0)

# Selected-slice affine functions and output coefficients are unchanged.
assert np.array_equal(Lw[others], W["left_W1"][others])
assert np.array_equal(Lb, W["left_b1"])
assert np.array_equal(Rw[others], W["right_W1"][others])
assert np.array_equal(Rb + Rw[s], W["right_b1"] + W["right_W1"][s])
assert np.array_equal(bo + skip[s], W["right_bo"])

# Certify exact float64 arithmetic using dyadic grids and absolute-sum bounds.
# Every intermediate lies on the relevant grid and has scaled magnitude < 2^53.
def denominator(*arrays):
    return max(float(v).as_integer_ratio()[1]
               for a in arrays for v in np.asarray(a).flat)

def certify_arithmetic(label, A, b, C, c, t):
    dh = denominator(A, b)
    dc = denominator(C)
    dy = max(dh * dc, denominator(c, t))
    affine_abs_bound = np.abs(b) + np.abs(A).sum(axis=0)
    output_abs_bound = (
        affine_abs_bound @ np.abs(C) + np.abs(c) + np.abs(t).sum(axis=0)
    )
    h_scaled_bound = float(affine_abs_bound.max()) * dh
    y_scaled_bound = float(output_abs_bound.max()) * dy
    assert h_scaled_bound < 2**53 and y_scaled_bound < 2**53
    assert dh < 2**100 and dy < 2**100
    print(label, "hidden/output grid denominators:", dh, dy,
          "scaled absolute bounds:", h_scaled_bound, y_scaled_bound)

for side in ("left", "right"):
    certify_arithmetic(
        side, W[side + "_W1"], W[side + "_b1"],
        W[side + "_Wo"], W[side + "_bo"], np.zeros((11, 1))
    )
certify_arithmetic("target", W1, b1, Wo, bo, skip)

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)
print("Selector:", s)
print("Left gates:", ML)
print("Right gates:", MR)
print("Largest inactive upper bounds:",
      float(left_inactive_upper.max()), float(right_inactive_upper.max()))
print("Active affine identities: verified.")
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Builds the gated merge analytically from domain-wide interval bounds and weight identities, with no forward pass on concrete inputs and no fitting.

**Test harness** (ran the program)

~~~~text
left hidden/output grid denominators: 4 16 scaled absolute bounds: 60.0 1861.0
right hidden/output grid denominators: 4 16 scaled absolute bounds: 66.0 2290.0
target hidden/output grid denominators: 4 16 scaled absolute bounds: 128.0 6661.0
Selector: 9
Left gates: [ 2.  3. 10. 12.  3.  8.  9.  8.  6.  7.]
Right gates: [2. 2. 4. 8. 8. 6. 4. 4. 8. 6.]
Largest inactive upper bounds: -1.25 -1.0
Active affine identities: verified.
Saved /work/answer.npz

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

The construction block verified unchanged active branches, inactive upper bounds of −1.25 and −1.0, and exact float64 arithmetic on the weight grids. I’ll now check the file format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

Created the selector-gated merge with a bias skip. The construction block certified unchanged active branches, strictly negative inactive bounds, and exact float64 arithmetic, proving equality on all binary inputs. CHECK passed.

No EXECUTE tests were run. No unresolved uncertainties.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
