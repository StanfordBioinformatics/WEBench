# Conversation: Switch between two networks with one input bit (7 input bits), case 05

| | |
|---|---|
| Task | [Switch between two networks with one input bit](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 4 |
| Test runs used | 0 of 50 |
| Thinking time | 2 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Took selector index k=0 and computed per-unit upper bounds of each source's pre-activations over its off-region from the weights (bias + selector row for left + sum of positive other-row weights). It set M = max(U,0)+1, subtracted M_L on the selector row for left units, and for right units added M_R to the selector row and subtracted it from the bias, giving off-region bounds <= -1. Hidden and output weights were concatenated, bo was set to left_bo, and skip[k] was set to right_bo - left_bo.

**Rule check (followed the rules):** The solver built a selector-gated merge from weight-derived domain-wide upper bounds and a skip bias switch, using only weight computations. No execution outside EXECUTE, no fitting and no search occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll gate each source’s hidden units using weight-derived upper bounds, then use the selector’s skip coefficient to switch the output bias.
```python
# WHY: Inspect the supplied weights and selector, without evaluating either network.
import numpy as np

for name in ("left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo",
             "selector_bit"):
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype)
    print(a)
```

> **Reviewer note on this step (code): allowed.** Only prints the supplied weight arrays; no network is evaluated.

**Test harness** (ran the program)

~~~~text
left_W1 shape: (7, 6) dtype: float64
[[ 1.   -0.5   2.    0.5  -1.   -0.25]
 [ 1.25 -0.75  2.    1.   -1.5   1.75]
 [ 0.5   1.5  -1.75  1.75  0.25 -1.  ]
 [-0.75 -1.5  -0.75 -1.25  1.5   1.5 ]
 [-1.   -0.75  0.    1.75 -0.75  0.5 ]
 [ 2.   -1.   -1.    1.75 -2.   -1.  ]
 [-1.   -1.75  0.25 -0.5   1.    1.  ]]
left_b1 shape: (6,) dtype: float64
[-1.5  1.5 -2.   1.5  1.   1.5]
left_Wo shape: (6, 1) dtype: float64
[[ 1.  ]
 [ 1.75]
 [-1.25]
 [-1.25]
 [-1.  ]
 [ 0.5 ]]
left_bo shape: (1,) dtype: float64
[0.75]
right_W1 shape: (7, 6) dtype: float64
[[-1.75 -0.75  2.    1.5   0.25 -1.75]
 [ 0.75  0.   -0.5  -2.   -1.25 -0.75]
 [ 0.   -2.   -1.    1.    1.5   0.  ]
 [-0.75 -1.    0.   -1.    1.25  1.  ]
 [-2.    1.5   1.5   0.75 -1.25  0.  ]
 [ 0.5   0.5  -2.    1.5   1.75  1.75]
 [-0.75 -2.   -1.5   0.5   0.75 -2.  ]]
right_b1 shape: (6,) dtype: float64
[ 0.75  1.    1.75 -2.   -2.   -1.5 ]
right_Wo shape: (6, 1) dtype: float64
[[ 1.  ]
 [-1.25]
 [-0.5 ]
 [ 1.5 ]
 [ 1.75]
 [-1.5 ]]
right_bo shape: (1,) dtype: float64
[-0.25]
selector_bit shape: (1,) dtype: float64
[0.]

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

The selector is input bit 0. I’ll subtract \(M_Ls\) from the left pre-activations and \(M_R(1-s)\) from the right, choosing weight-derived bounds that make every inactive unit at most −1. The skip term will switch the output bias from 0.75 to −0.25.

```python
# WHY: Construct the analytic selector-gated merge and verify its weight identities
# and domain-wide upper bounds, without evaluating any network.
import numpy as np

k = int(np.asarray(W["selector_bit"]).item())
LW = np.array(W["left_W1"], dtype=np.float64, copy=True)
Lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
RW = np.array(W["right_W1"], dtype=np.float64, copy=True)
Rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
d, hl = LW.shape
hr = RW.shape[1]
other = np.arange(d) != k

# Exact affine upper bounds over the respective inactive selector regions.
UL = Lb + LW[k] + np.maximum(LW[other], 0.0).sum(axis=0)
UR = Rb + np.maximum(RW[other], 0.0).sum(axis=0)
ML = np.maximum(UL, 0.0) + 1.0
MR = np.maximum(UR, 0.0) + 1.0

GL = LW.copy()
GR = RW.copy()
GL[k] -= ML
GR[k] += MR
gbL = Lb.copy()
gbR = Rb - MR

bo = np.array(W["left_bo"], dtype=np.float64, copy=True)
skip = np.zeros((d, 1), dtype=np.float64)
skip[k] = np.asarray(W["right_bo"]) - bo

answer = {
    "W1": np.concatenate((GL, GR), axis=1),
    "b1": np.concatenate((gbL, gbR)),
    "Wo": np.concatenate((W["left_Wo"], W["right_Wo"]), axis=0).astype(np.float64),
    "bo": bo,
    "skip": skip,
}

# Verify active-branch affine identities entirely from weights.
assert np.array_equal(GL[other], LW[other])
assert np.array_equal(gbL, Lb)
assert np.array_equal(GR[other], RW[other])
assert np.array_equal(gbR + GR[k], Rb + RW[k])
assert np.array_equal(bo + skip[k], W["right_bo"])

# Verify inactive-region upper bounds directly from the constructed weights.
left_off_upper = gbL + GL[k] + np.maximum(GL[other], 0.0).sum(axis=0)
right_off_upper = gbR + np.maximum(GR[other], 0.0).sum(axis=0)
assert np.all(left_off_upper <= -1.0)
assert np.all(right_off_upper <= -1.0)

# All source and target coefficients are small quarter-integers.
# Boolean affine sums and output products therefore remain exactly
# representable in float64 (output products are multiples of 1/16).
for name in ("left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo"):
    a = np.asarray(W[name])
    assert np.all(4.0 * a == np.rint(4.0 * a))
    assert np.max(np.abs(a)) < 16.0
for a in answer.values():
    assert a.dtype == np.float64
    assert np.all(4.0 * a == np.rint(4.0 * a))
    assert np.max(np.abs(a)) < 16.0

np.savez("/work/answer.npz", **answer)
print("Left inactive-region upper bounds:", left_off_upper)
print("Right inactive-region upper bounds:", right_off_upper)
print("Active-branch and output-bias identities: exact")
print("Small quarter-integer coefficient checks: passed")
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Builds the merge analytically from weight-derived interval bounds over the whole Boolean domain and checks weight identities; no forward pass on a specific input and no fitting.

**Test harness** (ran the program)

~~~~text
Left inactive-region upper bounds: [-1. -1. -1. -1. -1. -1.]
Right inactive-region upper bounds: [-1. -1. -1. -1. -1. -1.]
Active-branch and output-bias identities: exact
Small quarter-integer coefficient checks: passed
Saved /work/answer.npz

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The construction checks certify exact routing across the Boolean domain. I’ll check the submission format next.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Created the selector-gated merge with a bias-switching skip. The construction block verified −1 inactive-unit bounds and exact active-branch identities, certifying all 128 inputs. Format CHECK passed. No network executions were run; no unresolved uncertainties.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
