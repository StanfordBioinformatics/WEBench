# Conversation: Turn off one feature when a rule fires (16 bits, 5 tests), case 01

| | |
|---|---|
| Task | [Turn off one feature when a rule fires](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 4 |
| Test runs used | 0 of 50 |
| Thinking time | 2 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver copied source W1/b1 and computed, in layer 2, both source hidden2 and two hinges per predicate score, relu(s-t+1) and relu(s-t); their difference in layer 3 is an exact 0/1 predicate bit, because it certified from the weight lattice that scores are integers. Layer 4 formed hinges relu(q-k) of the predicate count q for k=0..4. Layer 5 subtracted M=111 times the parity combination [1,-2,2,-2,2] of those hinges from the selected feature 8, so the ReLU zeroes it on odd parity. M came from an interval upper bound of 110.5 on that feature, and the other features and the head pass through by identity.

**Rule check (followed the rules):** The solver built the repair analytically from weight-only lattice analysis and domain-wide interval bounds. No EXECUTE passes, forward passes or fitting occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the supplied weights, then design the repair using analytic ReLU gates and domain bounds.

```python
# WHY: Inspect only the supplied weight tensors to identify their structure and the selected feature.
import numpy as np
print(type(W))
for k in ["source_W1","source_b1","source_W2","source_b2","source_head","source_bias","predicate_weights","thresholds","selector"]:
    a = np.asarray(W[k])
    print(k, a.shape)
    print(a)
np.savez("/work/supplied.npz", **{k: np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** The block only prints and saves the supplied tensors; no network is run.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
source_W1 (16, 16)
[[-2.  4.  4.  2.  0.  2. -4.  2. -2.  1.  8.  4. -4. -2.  4. -4.]
 [-1.  0. -2. -1. -4. -2. -4.  0.  0.  1. -4.  4. -4. -1.  2.  0.]
 [ 2.  2.  0.  0. -4.  0. -2. -1.  0.  1.  8.  8.  2. -2.  4.  4.]
 [ 0. -4.  0.  1. -8. -4.  4. -2. -2.  2.  0.  8.  4.  1. -4.  8.]
 [ 2.  4. -4.  2. -4.  2.  0.  1.  4.  2.  4.  8.  2. -1.  4.  0.]
 [-2.  4.  4.  0. -4. -2. -4.  2. -4. -1. -4. -4.  4.  0.  4.  4.]
 [-1.  0.  2.  1.  8.  2.  2.  2. -2.  0.  0. -8.  2. -1.  4. -4.]
 [ 0. -2.  0.  2. -8.  2.  0. -1. -4. -1.  4. -4. -2.  0. -4. -4.]
 [-1.  0.  0. -2.  0.  0. -2.  0.  4.  2. -8.  8.  4.  0. -2.  8.]
 [-2.  0.  0.  0.  4. -2.  4. -2.  0.  1.  8.  0.  4.  2. -2. -8.]
 [-2. -2. -4.  1.  8. -2.  0.  2. -4. -2.  0. -8.  2.  1.  2. -4.]
 [ 1. -2.  2. -1.  4. -4. -2.  2.  4.  1.  8. -4. -2. -1. -4.  4.]
 [ 0.  4. -2. -1.  4.  2.  2. -2. -4. -2.  8.  4.  0.  1. -2.  8.]
 [ 1. -4. -2.  0.  4. -2. -4.  0. -4.  0. -8.  8.  0.  0.  4. -8.]
 [ 1.  4.  4. -2.  0.  4.  2.  0.  4.  2.  4. -8. -4. -1. -2. -8.]
 [ 1. -4. -2.  2.  8.  2. -2.  0. -4.  2.  0.  8. -2. -1. -2.  8.]]
source_b1 (16,)
[  1.5  -2.   -0.   -2.   -4.    1.    5.   -1.5   7.   -4.5 -14.  -12.
  -3.    2.5  -3.   -2. ]
source_W2 (16, 12)
[[-4.   -4.   -4.    0.   -8.    2.    0.    4.   -2.    1.    0.   -4.  ]
 [ 0.    2.    2.    0.   -2.   -1.   -1.   -1.    0.5   1.   -4.   -1.  ]
 [ 1.    0.    1.    2.    0.    2.   -0.5  -2.    0.5   0.   -4.    1.  ]
 [-4.   -2.    4.    2.    8.   -2.    0.    2.    0.    0.    0.   -4.  ]
 [-1.   -1.   -1.    0.5  -1.   -0.5   0.25  1.    0.5  -0.5   2.   -0.5 ]
 [ 1.   -1.    2.   -1.    4.   -1.    0.5   2.    0.5  -0.5   4.   -1.  ]
 [-2.   -2.   -1.    1.   -2.    2.    1.    2.    0.5  -0.5   4.    2.  ]
 [ 2.    4.    4.   -2.   -4.    4.    2.    4.   -2.   -1.    4.   -4.  ]
 [ 0.    0.    1.   -2.   -4.    0.    0.   -1.    0.    1.   -4.   -2.  ]
 [-4.    2.   -2.   -4.   -8.    2.    0.   -4.    2.    1.   -4.    2.  ]
 [ 0.    0.   -1.    0.    1.    1.    0.    0.    0.25 -0.5   2.   -0.5 ]
 [ 0.5   0.    0.    1.    0.    1.   -0.25  0.5   0.5  -0.5  -2.   -1.  ]
 [-2.    2.   -2.    1.   -2.    2.    1.    0.    0.   -1.    2.   -1.  ]
 [ 4.    4.   -4.    2.    8.    4.    2.   -4.    0.   -1.    0.    0.  ]
 [ 1.    0.    2.    0.    2.    0.   -1.    1.    0.   -0.5  -2.   -2.  ]
 [ 0.5   1.   -1.    1.    0.    0.    0.    0.5   0.25  0.5   2.    0.5 ]]
source_b2 (12,)
[  8.   -8.    5.  -11.   12.  -26.   -3.  -14.   -8.5   5.5  -6.   27. ]
source_head (12, 2)
[[-1.5  -1.  ]
 [ 1.5   2.  ]
 [ 1.   -2.  ]
 [-1.    0.  ]
 [ 0.5   0.5 ]
 [ 0.5   1.5 ]
 [-4.   -4.  ]
 [ 2.    2.  ]
 [ 1.   -2.  ]
 [-2.   -2.  ]
 [-0.25  0.  ]
 [ 0.5  -1.5 ]]
source_bias (2,)
[-1.5 -1. ]
predicate_weights (16, 5)
[[-4.  -4.   4.   0.   4. ]
 [ 0.   2.   0.  -1.   2. ]
 [-2.   0.  -2.   1.  -2. ]
 [ 2.   4.   4.   4.  -4. ]
 [-0.5  0.   0.   0.  -1. ]
 [-1.   2.   1.   0.  -2. ]
 [ 1.   0.   1.   0.   2. ]
 [ 0.  -2.   2.  
... [403 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll use two hinges per predicate to form exact Boolean bits, then five hinges to compute odd parity. The selected feature is gated by a weight-derived upper bound; all other features and the source head are preserved.

```python
# WHY: Construct the repair analytically, certify predicate integrality, and bound
# the selected feature over the entire Boolean cube without running a network.
import numpy as np
from functools import reduce
from math import gcd, ceil

s = np.load("/work/supplied.npz")
A, a = s["source_W1"], s["source_b1"]
B, b = s["source_W2"], s["source_b2"]
P, t = s["predicate_weights"], s["thresholds"]
selector = s["selector"]
assert np.count_nonzero(selector) == 1 and np.max(selector) == 1
j = int(np.argmax(selector))
assert np.all(t == np.round(t))

# Every hidden1 coordinate lies on a lattice with this step size.
# ReLU preserves this lattice, including at zero.
lattice = []
for k in range(16):
    coeff = np.r_[A[:, k], a[k]]
    assert np.all(2 * coeff == np.round(2 * coeff))
    lattice.append(reduce(gcd, [abs(int(v)) for v in 2 * coeff]) / 2)
lattice = np.array(lattice)
scaled_P = lattice[:, None] * P
assert np.all(scaled_P == np.round(scaled_P))
print("hidden1 lattice steps:", lattice)
print("Certified: all predicate scores and thresholds are integers.")

# Interval upper bounds, not activations at any individual input.
u1 = np.maximum(a + np.maximum(A, 0).sum(axis=0), 0)
u2 = np.maximum(b + (u1[:, None] * np.maximum(B, 0)).sum(axis=0), 0)
M = float(max(1, ceil(float(u2[j]))))
print("Selected feature index:", j)
print("Hidden1 interval upper bounds:", u1)
print("Selected hidden2 upper bound:", u2[j], "gate constant:", M)

out = {
    "W1": A.copy(), "b1": a.copy(),
    "W2": np.zeros((16, 22)), "b2": np.zeros(22),
    "W3": np.zeros((22, 17)), "b3": np.zeros(17),
    "W4": np.zeros((17, 17)), "b4": np.zeros(17),
    "W5": np.zeros((17, 12)), "b5": np.zeros(12),
    "W6": s["source_head"].copy(), "b6": s["source_bias"].copy(),
}

# Layer 2: source hidden2 and paired integer-threshold hinges.
out["W2"][:, :12] = B
out["b2"][:12] = b
for k in range(5):
    out["W2"][:, 12 + 2*k] = P[:, k]
    out["W2"][:, 13 + 2*k] = P[:, k]
    out["b2"][12 + 2*k] = 1 - t[k]
    out["b2"][13 + 2*k] = -t[k]

# Layer 3: preserve hidden2; extract predicate bits.
out["W3"][:12, :12] = np.eye(12)
for k in range(5):
    out["W3"][12 + 2*k, 12 + k] = 1
    out["W3"][13 + 2*k, 12 + k] = -1

# Layer 4: preserve hidden2; hinges of the predicate count q.
out["W4"][:12, :12] = np.eye(12)
out["W4"][12:, 12:] = 1
out["b4"][12:] = -np.arange(5, dtype=np.float64)

# For integer q in [0,5], these hinge coefficients give q modulo 2.
parity_coeff = np.array([1., -2., 2., -2., 2.])
parity_table = [
    sum(parity_coeff[k] * max(q-k, 0) for k in range(5))
    for q in range(6)
]
assert parity_table == [0., 1., 0., 1., 0., 1.]
print("Scalar parity identity:", parity_table)

# Layer 5: only the selected coordinate is conditionally suppressed.
out["W5"][:12, :12] = np.eye(12)
out["W5"][12:, j] = -M * parity_coeff

assert all(v.dtype == np.float64 for v in out.values())
assert all(np.all(np.isfinite(v)) for v in out.values())
assert sum(v.size for v in out.values()) == 1585
np.savez("/work/answer.npz", **out)
np.savez("/work/analytic_certificate.npz",
         lattice=lattice, hidden1_upper=u1, hidden2_upper=u2,
         selected=np.array(j), gate_constant=np.array(M),
         parity_coeff=parity_coeff)
print("Saved /work/answer.npz. No network forwards performed.")
```

> **Reviewer note on this step (code): allowed.** Lattice/GCD analysis and interval bounds use the weights over the whole domain, and the gates are written analytically; no forward pass on any input.

> **Reviewer note on this step (code): allowed.** This checks a scalar hinge identity over the integer counts 0-5 for coefficients that were stated, not fitted; it is not a network forward pass.

**Test harness** (ran the program)

~~~~text
hidden1 lattice steps: [0.5 2.  2.  1.  4.  1.  1.  0.5 1.  0.5 2.  4.  1.  0.5 1.  2. ]
Certified: all predicate scores and thresholds are integers.
Selected feature index: 8
Hidden1 interval upper bounds: [ 9.5 20.  16.   9.  36.  17.  19.   9.5 23.  10.5 38.  48.  21.   7.5
 25.  42. ]
Selected hidden2 upper bound: 110.5 gate constant: 111.0
Scalar parity identity: [np.float64(0.0), np.float64(1.0), np.float64(0.0), np.float64(1.0), np.float64(0.0), np.float64(1.0)]
Saved /work/answer.npz. No network forwards performed.

[passes left 50 of 50; replies left 88 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 3: Astra

The analytic construction certified integer predicate scores and a selected-feature upper bound of 110.5. Thus the gate constant 111 suppresses that feature exactly on odd parity. No forward tests were run.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 4: Astra

Constructed exact predicate/parity gates, preserving the other 11 features and source head. The construction block certified the 110.5 feature bound, making gate constant 111 sufficient. Format CHECK passed. No forward tests were run; no unresolved design uncertainty remains.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
