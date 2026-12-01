# Conversation: Switch between two networks with one input bit (9 input bits), case 02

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

**What Astra did:** Computed per-unit upper bounds on each source's preactivations over the inactive selector plane from the weights (bias plus positive parts of the non-selector rows, plus the selector row for left). Set M = max(bound,0)+1 per unit, subtracted M on the selector row for left units, and for right units added M to the selector row and subtracted M from the bias, so units on the wrong half are at most -1. Concatenated Wo, set bo = left_bo and skip[selector] = right_bo - left_bo.

**Rule check (followed the rules):** The solver built the merge analytically from weights and domain-wide interval bounds, with no EXECUTE calls and no off-harness evaluation. Nothing was fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll gate each hidden block using weight-derived upper bounds, then use the input skip term to switch between the output biases. First I’ll inspect the weights and bounds without evaluating any inputs.

```python
# WHY: Inspect tensor scales and derive global preactivation bounds from weights only.
import numpy as np

s_arr = np.asarray(W["selector_bit"])
s = int(s_arr.reshape(-1)[0])
assert s_arr.size == 1 and 0 <= s < 9
print("selector_bit:", s)

other = np.arange(9) != s
for name in ("left", "right"):
    A = np.asarray(W[f"{name}_W1"], dtype=np.float64)
    b = np.asarray(W[f"{name}_b1"], dtype=np.float64)
    O = np.asarray(W[f"{name}_Wo"], dtype=np.float64)
    c = np.asarray(W[f"{name}_bo"], dtype=np.float64)
    assert A.shape == (9, 8) and b.shape == (8,)
    assert O.shape == (8, 1) and c.shape == (1,)
    assert all(np.isfinite(t).all() for t in (A, b, O, c))
    upper_other = np.maximum(A[other], 0).sum(axis=0)
    print(name, "max absolute tensor values:",
          {k: float(np.abs(v).max()) for k, v in
           (("W1", A), ("b1", b), ("Wo", O), ("bo", c))})
    print(name, "preactivation upper bounds at selector=0:", b + upper_other)
    print(name, "preactivation upper bounds at selector=1:", b + A[s] + upper_other)
```

> **Reviewer note on this step (code): allowed.** The block computes weight statistics and domain-wide interval upper bounds on preactivations; no network is evaluated at any specific input.

**Test harness** (ran the program)

~~~~text
selector_bit: 6
left max absolute tensor values: {'W1': 2.0, 'b1': 2.0, 'Wo': 2.0, 'bo': 0.75}
left preactivation upper bounds at selector=0: [ 2.75 11.75  6.75  4.5   2.5   7.   -1.25  3.5 ]
left preactivation upper bounds at selector=1: [ 4.   13.75  7.5   5.    0.5   8.75  0.25  1.75]
right max absolute tensor values: {'W1': 2.0, 'b1': 2.0, 'Wo': 2.0, 'bo': 1.0}
right preactivation upper bounds at selector=0: [2.25 2.5  3.5  3.75 7.25 3.25 4.5  4.25]
right preactivation upper bounds at selector=1: [4.   1.75 2.25 2.25 8.5  1.25 2.75 5.25]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The bounds allow both hidden blocks to be gated off with a margin of 1. I’ll preserve each block’s active-branch coefficients and route the output biases through the skip term.

```python
# WHY: Construct an analytic gated merge and verify weight identities and domain-wide bounds, without running networks.
import numpy as np

s = int(np.asarray(W["selector_bit"]).reshape(-1)[0])
other = np.arange(9) != s
L = np.asarray(W["left_W1"], dtype=np.float64)
lb = np.asarray(W["left_b1"], dtype=np.float64)
R = np.asarray(W["right_W1"], dtype=np.float64)
rb = np.asarray(W["right_b1"], dtype=np.float64)
lo = np.asarray(W["left_Wo"], dtype=np.float64)
ro = np.asarray(W["right_Wo"], dtype=np.float64)
lc = np.asarray(W["left_bo"], dtype=np.float64)
rc = np.asarray(W["right_bo"], dtype=np.float64)

# Upper bounds on each block's preactivations on its inactive selector plane.
uL = lb + L[s] + np.maximum(L[other], 0).sum(axis=0)
uR = rb + np.maximum(R[other], 0).sum(axis=0)
mL = np.maximum(uL, 0) + 1.0
mR = np.maximum(uR, 0) + 1.0

A = np.concatenate((L, R), axis=1).copy()
A[s, :8] -= mL
A[s, 8:] += mR
b = np.concatenate((lb, rb - mR))
O = np.concatenate((lo, ro), axis=0)
c = lc.copy()
skip = np.zeros((9, 1), dtype=np.float64)
skip[s, 0] = rc[0] - lc[0]

# Exact coefficient identities on the active selector planes.
assert np.array_equal(A[other, :8], L[other])
assert np.array_equal(A[other, 8:], R[other])
assert np.array_equal(b[:8], lb)
assert np.array_equal(b[8:] + A[s, 8:], rb + R[s])
assert np.array_equal(O[:8], lo) and np.array_equal(O[8:], ro)
assert np.array_equal(c, lc)
assert np.array_equal(c + skip[s], rc)

# Domain-wide upper bounds, not evaluations at individual inputs.
offL = b[:8] + A[s, :8] + np.maximum(A[other, :8], 0).sum(axis=0)
offR = b[8:] + np.maximum(A[other, 8:], 0).sum(axis=0)
assert np.all(offL <= -1.0) and np.all(offR <= -1.0)

tensors = dict(W1=A, b1=b, Wo=O, bo=c, skip=skip)
source_tensors = (L, lb, R, rb, lo, ro, lc, rc)
all_tensors = source_tensors + tuple(tensors.values())
quarter_lattice = all(np.array_equal(4*t, np.rint(4*t)) for t in all_tensors)
assert quarter_lattice
assert max(float(np.abs(t).max()) for t in all_tensors) < 32.0
# With binary inputs, these small quarter-valued coefficients make all
# affine sums and output products exactly representable in float64.

np.savez("/work/answer.npz", **tensors)
print("Saved /work/answer.npz")
print("Active-branch coefficient identities: exact")
print("Inactive left upper bounds:", offL)
print("Inactive right upper bounds:", offR)
print("Source and target coefficients: exact multiples of 1/4, magnitude < 32")
```

> **Reviewer note on this step (code): allowed.** An analytic gated merge is built from weight-derived bounds and checked with weight identities and domain-wide bounds; there is no forward pass and no fitting to behavior.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Active-branch coefficient identities: exact
Inactive left upper bounds: [-1. -1. -1. -1. -1. -1. -1. -1.]
Inactive right upper bounds: [-1. -1. -1. -1. -1. -1. -1. -1.]
Source and target coefficients: exact multiples of 1/4, magnitude < 32

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The construction verified exact active-branch coefficient identities and inactive-unit upper bounds of −1. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Created the selector-gated merge with a bias-switching skip. The construction block verified exact coefficient identities and inactive bounds of −1, proving equality across the Boolean domain. CHECK passed. No networks were executed; no remaining uncertainties.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
