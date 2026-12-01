# Conversation: Switch between two networks with one input bit (7 input bits), case 04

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

**What Astra did:** It concatenated the left and right first layers and computed a big-M offset per hidden unit as ceil(max preactivation over the inactive slice)+1, using positive-part sums of the weights. It subtracted that offset on the selector row for left units, and for right units added it on the selector row while subtracting it from the bias. It set bo = left_bo and skip[selector] = right_bo - left_bo, then asserted that active-slice coefficients were unchanged and that inactive bounds were <= -1.

**Rule check (followed the rules):** The solver built the merge analytically, using interval bounds over whole selector slices to gate each branch and the skip term to switch the output bias. It ran no network outside EXECUTE and did no fitting or search.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll disable each source’s hidden units on its inactive selector branch using weight-derived bounds, and use the skip term to switch output biases.

```python
# WHY: Inspect tensor shapes, numerical scales, and the selector before constructing an analytic merge.
import numpy as np

for name in ("left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo",
             "selector_bit"):
    a = np.asarray(W[name])
    print(name, "shape=", a.shape, "min=", a.min(), "max=", a.max())
print("selector_bit =", np.asarray(W["selector_bit"]).tolist())
```

> **Reviewer note on this step (code): allowed.** Only inspects weight shapes and ranges; no network is run on any input.

**Test harness** (ran the program)

~~~~text
left_W1 shape= (7, 6) min= -2.0 max= 2.0
left_b1 shape= (6,) min= -2.0 max= 0.5
left_Wo shape= (6, 1) min= -1.5 max= 1.75
left_bo shape= (1,) min= 0.0 max= 0.0
right_W1 shape= (7, 6) min= -2.0 max= 2.0
right_b1 shape= (6,) min= -0.5 max= 1.75
right_Wo shape= (6, 1) min= -1.5 max= 2.0
right_bo shape= (1,) min= 0.25 max= 0.25
selector_bit shape= (1,) min= 6.0 max= 6.0
selector_bit = [6.0]

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

For selector \(s\), I’ll subtract \(M_Ls\) from left preactivations and \(M_R(1-s)\) from right preactivations. Weight-derived bounds will ensure inactive units are strictly negative; active units remain unchanged.

```python
# WHY: Construct the merged weights analytically and certify routing with whole-slice bounds, without evaluating a network.
import os
import numpy as np

Lw = np.array(W["left_W1"], dtype=np.float64, copy=True)
Lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
Lo = np.array(W["left_Wo"], dtype=np.float64, copy=True)
Lc = np.array(W["left_bo"], dtype=np.float64, copy=True)
Rw = np.array(W["right_W1"], dtype=np.float64, copy=True)
Rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
Ro = np.array(W["right_Wo"], dtype=np.float64, copy=True)
Rc = np.array(W["right_bo"], dtype=np.float64, copy=True)

selector = float(np.asarray(W["selector_bit"]).item())
s = int(selector)
assert selector == s
d, hL = Lw.shape
hR = Rw.shape[1]
assert 0 <= s < d
other = np.arange(d) != s

# Exact affine maxima over the inactive Boolean slices.
upper_L = Lb + Lw[s] + np.maximum(Lw[other], 0.0).sum(axis=0)
upper_R = Rb + np.maximum(Rw[other], 0.0).sum(axis=0)
gate_L = np.maximum(0.0, np.ceil(upper_L) + 1.0)
gate_R = np.maximum(0.0, np.ceil(upper_R) + 1.0)

W1 = np.concatenate((Lw, Rw), axis=1)
W1[s, :hL] -= gate_L
W1[s, hL:] += gate_R
b1 = np.concatenate((Lb, Rb - gate_R))
Wo = np.concatenate((Lo, Ro), axis=0)
bo = Lc.copy()
skip = np.zeros((d, 1), dtype=np.float64)
skip[s] = Rc - Lc

# Verify active-slice affine coefficients, not input-specific activations.
assert np.array_equal(W1[other, :hL], Lw[other])
assert np.array_equal(b1[:hL], Lb)
assert np.array_equal(W1[other, hL:], Rw[other])
assert np.array_equal(b1[hL:] + W1[s, hL:], Rb + Rw[s])
assert np.array_equal(bo + skip[s], Rc)

off_L = b1[:hL] + W1[s, :hL] + np.maximum(W1[other, :hL], 0.0).sum(axis=0)
off_R = b1[hL:] + np.maximum(W1[other, hL:], 0.0).sum(axis=0)
assert np.all(off_L <= -1.0)
assert np.all(off_R <= -1.0)

tensors = dict(W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)
expected = dict(W1=(7, 12), b1=(12,), Wo=(12, 1), bo=(1,), skip=(7, 1))
for name, a in tensors.items():
    assert a.shape == expected[name]
    assert a.dtype == np.float64
    assert np.all(np.isfinite(a))

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **tensors)
print("Left gate offsets:", gate_L)
print("Right gate offsets:", gate_R)
print("Left inactive-slice upper bounds:", off_L)
print("Right inactive-slice upper bounds:", off_R)
print("Active-slice coefficient checks passed.")
print("All source and target coefficients are quarter-integers:",
      all(np.all(a * 4 == np.rint(a * 4))
          for a in [Lw, Lb, Lo, Lc, Rw, Rb, Ro, Rc, *tensors.values()]))
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Builds weights analytically from a stated gating design and certifies them with interval bounds over whole selector-defined slices; nothing is evaluated on specific inputs and nothing is fitted.

**Test harness** (ran the program)

~~~~text
Left gate offsets: [5. 1. 5. 1. 4. 5.]
Right gate offsets: [ 7.  7.  4.  5. 10.  5.]
Left inactive-slice upper bounds: [-1.5  -1.25 -1.   -1.   -1.75 -1.75]
Right inactive-slice upper bounds: [-1.25 -1.75 -1.25 -1.   -1.75 -1.5 ]
Active-slice coefficient checks passed.
All source and target coefficients are quarter-integers: True
Saved /work/answer.npz

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The construction certified inactive preactivation bounds at most \(-1\) and unchanged active-branch affine coefficients. All coefficients are small quarter-integers. I’ll now check the file format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Created the selector-gated merge with skip-routed output biases. The construction block certified inactive bounds ≤−1 and unchanged active coefficients, proving Boolean-domain routing. CHECK passed. No network executions were run; no unresolved uncertainties.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
