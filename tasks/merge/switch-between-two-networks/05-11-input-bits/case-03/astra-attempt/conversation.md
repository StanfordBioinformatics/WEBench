# Conversation: Switch between two networks with one input bit (11 input bits), case 03

| | |
|---|---|
| Task | [Switch between two networks with one input bit](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 6 |
| Test runs used | 1 of 50 |
| Thinking time | 3 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Computed per-unit upper bounds of each source's preactivations over the active selector slice from the weights (U = bias + sum of positive weights), set big-M = max(0,U)+1, and placed -M_L on the selector row for left units and +M_R on that row with bias shifted by (right_b1 + R[s] - M_R) for right units, so the unselected units are at most -1. Output weights were stacked, bo = left_bo, and skip[s] = right_bo - left_bo carries the bias difference. It certified exactness with Fraction arithmetic and quarter-grid float checks, then ran one 5-input EXECUTE sanity pass.

**Rule check (followed the rules):** The solver built the merged network analytically from a stated gating design and certified it with weight-only interval bounds. The only execution was through EXECUTE, and nothing was fitted.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll gate each source’s hidden units using preactivation bounds, then use the input skip term to select the output bias.

```python
# WHY: Inspect the supplied weights and compute bounds over whole selector slices, without running either network.
import numpy as np

for name in ("left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo", "selector_bit"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype,
          "min", a.min(), "max", a.max())

s = int(np.asarray(W["selector_bit"]).reshape(-1)[0])
d = W["left_W1"].shape[0]
other = np.arange(d) != s
print("selector:", s)
for side, active_value in (("left", 0), ("right", 1)):
    A = np.asarray(W[side + "_W1"], dtype=np.float64)
    b = np.asarray(W[side + "_b1"], dtype=np.float64)
    active_bias = b + active_value * A[s]
    upper = active_bias + np.maximum(A[other], 0).sum(axis=0)
    lower = active_bias + np.minimum(A[other], 0).sum(axis=0)
    print(side, "active-slice lower bounds:", lower)
    print(side, "active-slice upper bounds:", upper)
```


I’ll use preactivation bounds to gate the hidden units, and the skip term to select the output bias.

```python
# WHY: Inspect weights and bound whole selector slices without running either network.
import numpy as np

for name in ("left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo", "selector_bit"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype,
          "min", a.min(), "max", a.max())

s = int(np.asarray(W["selector_bit"]).reshape(-1)[0])
other = np.arange(W["left_W1"].shape[0]) != s
print("selector:", s)
for side, active_value in (("left", 0), ("right", 1)):
    A = np.asarray(W[side + "_W1"], dtype=np.float64)
    b = np.asarray(W[side + "_b1"], dtype=np.float64)
    active_bias = b + active_value * A[s]
    upper = active_bias + np.maximum(A[other], 0).sum(axis=0)
    lower = active_bias + np.minimum(A[other], 0).sum(axis=0)
    print(side, "active-slice lower bounds:", lower)
    print(side, "active-slice upper bounds:", upper)
```

> **Reviewer note on this step (code): allowed.** Both blocks were rejected unrun; their content only bounds preactivations over whole selector slices from the weights.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weights and bound each selector slice before constructing the analytic gates.

```python
# WHY: Inspect weights and compute bounds over whole selector slices without running either network.
import numpy as np

for name in ("left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo", "selector_bit"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype,
          "min", a.min(), "max", a.max())

s = int(np.asarray(W["selector_bit"]).reshape(-1)[0])
other = np.arange(W["left_W1"].shape[0]) != s
print("selector:", s)
for side, active_value in (("left", 0), ("right", 1)):
    A = np.asarray(W[side + "_W1"], dtype=np.float64)
    b = np.asarray(W[side + "_b1"], dtype=np.float64)
    active_bias = b + active_value * A[s]
    upper = active_bias + np.maximum(A[other], 0).sum(axis=0)
    lower = active_bias + np.minimum(A[other], 0).sum(axis=0)
    print(side, "active-slice lower bounds:", lower)
    print(side, "active-slice upper bounds:", upper)
```

> **Reviewer note on this step (code): allowed.** Computes weight statistics and preactivation bounds over the full selector slice, with no forward pass on a specific input.

**Test harness** (ran the program)

~~~~text
left_W1 shape (11, 10) dtype float64 min -2.0 max 2.0
left_b1 shape (10,) dtype float64 min -1.75 max 2.0
left_Wo shape (10, 1) dtype float64 min -2.0 max 2.0
left_bo shape (1,) dtype float64 min 0.75 max 0.75
right_W1 shape (11, 10) dtype float64 min -2.0 max 2.0
right_b1 shape (10,) dtype float64 min -1.5 max 1.5
right_Wo shape (10, 1) dtype float64 min -1.75 max 2.0
right_bo shape (1,) dtype float64 min 1.0 max 1.0
selector_bit shape (1,) dtype float64 min 3.0 max 3.0
selector: 3
left active-slice lower bounds: [-8.75 -5.75 -5.5  -4.25 -9.   -6.25 -4.   -8.   -4.75 -4.25]
left active-slice upper bounds: [2.5  4.25 5.25 4.25 1.75 4.25 8.25 3.5  5.   7.5 ]
right active-slice lower bounds: [-11.25  -4.    -5.75  -4.    -4.    -4.75  -6.    -7.75 -10.25  -9.75]
right active-slice upper bounds: [0.5  4.25 6.75 3.75 6.25 3.5  1.75 3.75 2.5  4.  ]

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

Selector index is 3. I’ll use gates
\(z_L-M_Ls\) and \(z_R-M_R(1-s)\), with \(M=\max(0,U)+1\). This leaves the selected branch unchanged and makes every unselected preactivation at most −1.

```python
# WHY: Construct analytic selector gates and certify their identities and bounds directly from weights.
import numpy as np
from fractions import Fraction
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
s = int(W["selector_bit"][0])
L = np.array(W["left_W1"], dtype=np.float64, copy=True)
R = np.array(W["right_W1"], dtype=np.float64, copy=True)
lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
d, hl = L.shape
hr = R.shape[1]
other = np.arange(d) != s

right_active_bias = rb + R[s]
UL = lb + np.maximum(L[other], 0).sum(axis=0)
UR = right_active_bias + np.maximum(R[other], 0).sum(axis=0)
ML = np.maximum(UL, 0) + 1.0
MR = np.maximum(UR, 0) + 1.0

A = np.concatenate((L, R), axis=1)
A[s, :hl] = -ML
A[s, hl:] = MR
b = np.concatenate((lb, right_active_bias - MR))
O = np.concatenate((W["left_Wo"], W["right_Wo"]), axis=0).astype(np.float64)
bo = np.array(W["left_bo"], dtype=np.float64, copy=True)
skip = np.zeros((d, 1), dtype=np.float64)
skip[s, 0] = W["right_bo"][0] - bo[0]

F = lambda v: Fraction.from_float(float(v))
off_bounds = {}
for side, start, width, active in (("left", 0, hl, 0), ("right", hl, hr, 1)):
    srcA, srcb = W[side + "_W1"], W[side + "_b1"]
    bounds = []
    for j in range(width):
        t = start + j
        assert all(F(A[k, t]) == F(srcA[k, j]) for k in range(d) if k != s)
        assert F(b[t]) + active * F(A[s, t]) == F(srcb[j]) + active * F(srcA[s, j])
        assert F(O[t, 0]) == F(W[side + "_Wo"][j, 0])
        off_upper = F(b[t]) + (1-active) * F(A[s, t])
        off_upper += sum(max(F(A[k, t]), Fraction(0)) for k in range(d) if k != s)
        assert off_upper <= -1
        bounds.append(str(off_upper))
    off_bounds[side] = bounds

assert F(bo[0]) == F(W["left_bo"][0])
assert F(bo[0]) + F(skip[s, 0]) == F(W["right_bo"][0])
assert np.all(skip[other] == 0)

# Certify exact floating-point arithmetic through quarter-grid coefficients
# and conservative absolute intermediate bounds over the entire Boolean domain.
nets = [
    ("left", L, lb, W["left_Wo"], W["left_bo"], np.zeros((d, 1))),
    ("right", R, rb, W["right_Wo"], W["right_bo"], np.zeros((d, 1))),
    ("target", A, b, O, bo, skip),
]
for name, wa, ba, wo, ob, sk in nets:
    arrays = (wa, ba, wo, ob, sk)
    assert all(np.all(np.isfinite(v)) and np.all(4*v == np.rint(4*v)) for v in arrays)
    a4, b4, o4, ob4, sk4 = [np.rint(4*v).astype(np.int64) for v in arrays]
    pre_bound4 = np.abs(a4).sum(axis=0) + np.abs(b4)
    out_bound16 = int((pre_bound4 * np.abs(o4[:, 0])).sum()
                      + 4*np.abs(ob4).sum() + 4*np.abs(sk4).sum())
    assert int(pre_bound4.max()) < 2**53 and out_bound16 < 2**53
    print(name, "maximum absolute preactivation bound x4:", int(pre_bound4.max()),
          "absolute output/intermediate bound x16:", out_bound16)

np.savez("/work/answer.npz", W1=A, b1=b, Wo=O, bo=bo, skip=skip)
print("Exact wrong-branch upper bounds:", off_bounds)
print("Saved /work/answer.npz; all algebraic and exact-arithmetic certificates passed.")

# Prepare a small EXECUTE-only sanity check; no network is evaluated here.
X = np.zeros((5, d), dtype=np.float64)
X[1] = 1
X[2, s] = 1
X[3] = 1
X[3, s] = 0
X[4, ::2] = 1
np.save("/work/probe_inputs.npy", X)
```

> **Reviewer note on this step (code): allowed.** Builds the gated merge analytically and certifies it with domain-wide bounds; probe inputs are only saved for EXECUTE, not evaluated.

**Test harness** (ran the program)

~~~~text
left maximum absolute preactivation bound x4: 58 absolute output/intermediate bound x16: 2636
right maximum absolute preactivation bound x4: 64 absolute output/intermediate bound x16: 1962
target maximum absolute preactivation bound x4: 105 absolute output/intermediate bound x16: 6675
Exact wrong-branch upper bounds: {'left': ['-1', '-1', '-1', '-1', '-1', '-1', '-1', '-1', '-1', '-1'], 'right': ['-1', '-1', '-1', '-1', '-1', '-1', '-1', '-1', '-1', '-1']}
Saved /work/answer.npz; all algebraic and exact-arithmetic certificates passed.

[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

The construction certificate passed: selected branches are unchanged, and all inactive units have preactivation at most −1. The quarter-grid weights also permit exact float64 arithmetic. I’ll run one five-input sanity check.

```execute
{"networks":["left","right","/work/answer.npz"],"inputs":"/work/probe_inputs.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** This is a metered EXECUTE pass used only as a sanity check, not to fit anything.

**Test harness** (test run)

~~~~text
Pass 1: 5 inputs x 3 networks = 15 samples.
{"left__outputs": [[-5.75], [-0.625], [-7.125], [4.125], [-1.4375]], "right__outputs": [[-4.0625], [2.3125], [2.125], [-0.875], [0.375]], "answer__outputs": [[-5.75], [2.3125], [2.125], [4.125], [-1.4375]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

Pass 1 matched the required source on all five inputs. The weight-based certificate covers the full Boolean domain. I’ll now check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 85 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 6: Astra

Created selector-gated hidden units with a bias-selecting skip term. The construction certificate proves equality on all 2,048 inputs; EXECUTE Pass 1 matched five probes. CHECK passed. No remaining uncertainties.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
