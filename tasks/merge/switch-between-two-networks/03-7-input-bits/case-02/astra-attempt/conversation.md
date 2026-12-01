# Conversation: Switch between two networks with one input bit (7 input bits), case 02

| | |
|---|---|
| Task | [Switch between two networks with one input bit](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 1 of 50 |
| Thinking time | 2 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Read selector bit 4. It computed per-unit upper bounds of the pre-activations from the weights (bias + selector contribution + sum of positive weights over the other bits) and set big-M = max(U,0)+1. Left units got a -M weight on the selector bit; right units got +M on the selector with bias shifted by -M (folding in the original selector weight). Wo was concatenated, bo was set to left_bo, and skip[s] = right_bo - left_bo; exact rational checks certified the inactive-branch bounds ≤ -1.

**Rule check (followed the rules):** The solver built the merge analytically from the weights and certified it with domain-wide interval bounds. It ran networks only through EXECUTE and fitted nothing to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use selector-dependent shifts to disable each source’s hidden units on the opposite branch. The skip term will switch between the two output biases. First I’ll inspect the weights and derive bounds without evaluating either network.

```python
# WHY: Inspect supplied weights and compute global affine bounds for each required selector slice; no network evaluations.
import numpy as np

print("Available arrays:", sorted(W.keys()))
print("selector_bit:", W["selector_bit"])
s = int(np.asarray(W["selector_bit"]).reshape(-1)[0])
assert 0 <= s < 7
other = np.arange(7) != s

for name, selector_value in [("left", 0), ("right", 1)]:
    A = np.asarray(W[name + "_W1"], dtype=np.float64)
    b = np.asarray(W[name + "_b1"], dtype=np.float64)
    c = b + selector_value * A[s]
    lower = c + np.minimum(A[other], 0.0).sum(axis=0)
    upper = c + np.maximum(A[other], 0.0).sum(axis=0)
    print(name, "required-slice affine lower bounds:", lower)
    print(name, "required-slice affine upper bounds:", upper)
    print(name, "max absolute output weight:", np.max(np.abs(W[name + "_Wo"])))
    print(name, "output bias:", W[name + "_bo"])
    for suffix in ["W1", "b1", "Wo", "bo"]:
        assert np.isfinite(W[name + "_" + suffix]).all()
```

> **Reviewer note on this step (code): allowed.** Computes domain-wide interval bounds on pre-activations for each selector slice from the weights only, with no forward pass on a specific input.

**Test harness** (ran the program)

~~~~text
Available arrays: ['left_W1', 'left_Wo', 'left_b1', 'left_bo', 'right_W1', 'right_Wo', 'right_b1', 'right_bo', 'selector_bit']
selector_bit: [4.]
left required-slice affine lower bounds: [-2.75 -1.25 -3.25 -1.25 -2.   -0.5 ]
left required-slice affine upper bounds: [2.25 4.25 3.25 4.75 2.75 2.75]
left max absolute output weight: 2.0
left output bias: [-0.75]
right required-slice affine lower bounds: [-4.   -8.   -3.   -2.25 -5.25 -9.  ]
right required-slice affine upper bounds: [ 2.   -0.5   4.75  7.5   3.25  0.75]
right max absolute output weight: 1.5
right output bias: [0.]

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

The selector is bit 4. I’ll choose shifts exceeding the derived upper bounds by at least 1, so inactive units are strictly off while active units retain their source affine expressions.

```python
# WHY: Construct an analytic selector-gated merge and certify its affine identities and inactive-branch bounds from weights only.
import numpy as np
from fractions import Fraction

s = int(W["selector_bit"][0])
other = np.arange(7) != s
AL = np.array(W["left_W1"], dtype=np.float64, copy=True)
AR = np.array(W["right_W1"], dtype=np.float64, copy=True)
bL = np.array(W["left_b1"], dtype=np.float64, copy=True)
bR = np.array(W["right_b1"], dtype=np.float64, copy=True)

cR = bR + AR[s]
UL = bL + np.maximum(AL[other], 0.0).sum(axis=0)
UR = cR + np.maximum(AR[other], 0.0).sum(axis=0)
ML = np.maximum(UL, 0.0) + 1.0
MR = np.maximum(UR, 0.0) + 1.0

TL = AL.copy()
TR = AR.copy()
TL[s] = -ML
TR[s] = MR
tbL = bL.copy()
tbR = cR - MR

target = {
    "W1": np.concatenate([TL, TR], axis=1),
    "b1": np.concatenate([tbL, tbR]),
    "Wo": np.concatenate([W["left_Wo"], W["right_Wo"]], axis=0).astype(np.float64),
    "bo": np.array(W["left_bo"], dtype=np.float64, copy=True),
    "skip": np.zeros((7, 1), dtype=np.float64),
}
target["skip"][s, 0] = W["right_bo"][0] - W["left_bo"][0]

# Exact rational checks of coefficients and domain-wide affine upper bounds.
F = lambda value: Fraction.from_float(float(value))
left_off_bounds, right_off_bounds = [], []
for j in range(6):
    for i in np.flatnonzero(other):
        assert F(TL[i, j]) == F(AL[i, j])
        assert F(TR[i, j]) == F(AR[i, j])
    assert F(tbL[j]) == F(bL[j])
    assert F(tbR[j]) + F(TR[s, j]) == F(bR[j]) + F(AR[s, j])
    left_off = F(tbL[j]) + F(TL[s, j]) + sum(
        max(F(TL[i, j]), 0) for i in np.flatnonzero(other)
    )
    right_off = F(tbR[j]) + sum(
        max(F(TR[i, j]), 0) for i in np.flatnonzero(other)
    )
    assert left_off <= -1
    assert right_off <= -1
    left_off_bounds.append(float(left_off))
    right_off_bounds.append(float(right_off))

assert F(target["bo"][0]) == F(W["left_bo"][0])
assert F(target["bo"][0]) + F(target["skip"][s, 0]) == F(W["right_bo"][0])
assert np.array_equal(target["Wo"][:6], W["left_Wo"])
assert np.array_equal(target["Wo"][6:], W["right_Wo"])
assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in target.values())

np.savez("/work/answer.npz", **target)
print("Saved /work/answer.npz")
print("Exact coefficient identities passed.")
print("Left inactive-branch upper bounds:", left_off_bounds)
print("Right inactive-branch upper bounds:", right_off_bounds)
```

> **Reviewer note on this step (code): allowed.** Builds an analytic selector-gated merge and checks coefficient identities and domain-wide bounds exactly, with no execution and no fitting.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Exact coefficient identities passed.
Left inactive-branch upper bounds: [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0]
Right inactive-branch upper bounds: [-1.0, -1.5, -1.0, -1.0, -1.0, -1.0]

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The exact coefficient checks passed, and every inactive unit has an upper bound of at most −1. I’ll now run a four-input smoke test of the fixed candidate.

```execute
{"networks":["left","right","/work/answer.npz"],"inputs":[[0,0,0,0,0,0,0],[0,0,0,0,1,0,0],[1,1,1,1,0,1,1],[1,1,1,1,1,1,1]],"return":["outputs"]}
```

> **Reviewer note on this step (text): allowed.** A metered EXECUTE smoke test; the result was not used to change the weights.

**Test harness** (test run)

~~~~text
Pass 1: 4 inputs x 3 networks = 12 samples.
{"left__outputs": [[-6.0], [-6.75], [-10.375], [-6.25]], "right__outputs": [[-2.5], [1.5625], [-1.625], [2.5625]], "answer__outputs": [[-6.0], [1.5625], [-10.375], [2.5625]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Pass 1 matched the required source exactly on all four tested inputs. The weight-based certificates establish routing across the entire Boolean domain. I’ll check the submission format now.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

Merged using selector-gated hidden units and a bias-switching skip. The construction block certified the all-domain routing bounds; EXECUTE Pass 1 matched all four tested inputs exactly. CHECK passed. No unresolved uncertainties.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
