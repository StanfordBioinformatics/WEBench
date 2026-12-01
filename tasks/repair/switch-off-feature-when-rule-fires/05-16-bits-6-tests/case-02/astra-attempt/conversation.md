# Conversation: Turn off one feature when a rule fires (16 bits, 6 tests), case 02

| | |
|---|---|
| Task | [Turn off one feature when a rule fires](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 4 |
| Test runs used | 0 of 50 |
| Thinking time | 4 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver copied source W1/b1. Layer 2 kept source hidden2 and added two hinges per predicate, ReLU(s-c+1) and ReLU(s-c) with c=ceil(threshold); their difference in layer 3 gives exact 0/1 bits on the integer scores. Layer 4 formed ReLU(count-j) for j=0..5, and layer 5 combined these with coefficients [1,-2,2,-2,2,-2] to get odd parity, subtracting 128×parity from selected feature 9 (interval upper bound 74.5) so the ReLU zeroes it; all other features pass through identity layers into the unchanged head.

**Rule check (followed the rules):** The solver used domain-wide interval bounds and an analytic hinge/parity construction, and ran no forward passes outside EXECUTE. It did no fitting or search.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use paired ReLU hinges to form the six predicate bits, then a parity hinge bank to gate only the selected second-layer feature. First I’ll inspect the weights and derive a domain-wide suppression bound.

```python
# WHY: Inspect supplied weights and compute interval bounds over the whole Boolean cube;
# this does not evaluate the network on any individual input.
import numpy as np
from pathlib import Path

print("Available arrays:", list(W.keys()))
names = ["source_W1", "source_b1", "source_W2", "source_b2",
         "source_head", "source_bias", "predicate_weights", "thresholds", "selector"]
a = {name: np.asarray(W[name], dtype=np.float64) for name in names}
for name, v in a.items():
    print(name, "shape", v.shape, "range", (v.min(), v.max()))
print("thresholds:", a["thresholds"])
print("selector:", a["selector"])

L1 = np.maximum(a["source_b1"] + np.minimum(a["source_W1"], 0).sum(axis=0), 0)
U1 = np.maximum(a["source_b1"] + np.maximum(a["source_W1"], 0).sum(axis=0), 0)
U2 = np.maximum(a["source_b2"]
                + U1 @ np.maximum(a["source_W2"], 0)
                + L1 @ np.minimum(a["source_W2"], 0), 0)
print("hidden1 interval lower bounds:", L1)
print("hidden1 interval upper bounds:", U1)
print("hidden2 interval upper bounds:", U2)
print("selected upper bound:", U2[np.argmax(a["selector"])])
Path("/work").mkdir(exist_ok=True)
np.savez("/work/supplied_weights.npz", **a)
np.savez("/work/domain_bounds.npz", L1=L1, U1=U1, U2=U2)
```

> **Reviewer note on this step (code): allowed.** Interval bounds are computed over the whole Boolean cube from weights alone, with no specific input evaluated.

**Test harness** (ran the program)

~~~~text
Available arrays: ['source_W1', 'source_b1', 'source_W2', 'source_b2', 'source_head', 'source_bias', 'predicate_weights', 'thresholds', 'selector']
source_W1 shape (16, 20) range (np.float64(-8.0), np.float64(8.0))
source_b1 shape (20,) range (np.float64(-14.0), np.float64(18.0))
source_W2 shape (20, 14) range (np.float64(-8.0), np.float64(8.0))
source_b2 shape (14,) range (np.float64(-36.0), np.float64(43.0))
source_head shape (14, 2) range (np.float64(-4.0), np.float64(3.0))
source_bias shape (2,) range (np.float64(-1.5), np.float64(1.5))
predicate_weights shape (20, 6) range (np.float64(-4.0), np.float64(4.0))
thresholds shape (6,) range (np.float64(-26.0), np.float64(16.0))
selector shape (14,) range (np.float64(0.0), np.float64(1.0))
thresholds: [ 16.   3. -26.   0.  -8.   1.]
selector: [0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]
hidden1 interval lower bounds: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
hidden1 interval upper bounds: [34.  10.5 10.5  8.5 26.   8.  34.  46.  17.   9.5 10.5 12.  36.   9.5
 40.  10.5 11.5 38.  21.  46. ]
hidden2 interval upper bounds: [ 86.  109.  398.  296.  141.5 120.5 141.  558.  342.   74.5 115.  217.
 127.  590. ]
selected upper bound: 74.5

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The selected feature is index 9, with a domain-wide upper bound of 74.5. I’ll use gate strength 128. Two hinges form each predicate bit; six more hinges compute parity, leaving all other features unchanged.

```python
# WHY: Construct the analytic repair, then certify exact float64 arithmetic using
# domain-wide dyadic bounds—not evaluations on individual inputs.
import numpy as np
from fractions import Fraction

a = np.load("/work/supplied_weights.npz")
bounds = np.load("/work/domain_bounds.npz")
k = int(np.argmax(a["selector"]))
assert np.count_nonzero(a["selector"]) == 1 and a["selector"][k] == 1
cut = np.ceil(a["thresholds"])
M = 128.0
assert M > bounds["U2"][k]

t = {
    "W1": a["source_W1"].copy(),
    "b1": a["source_b1"].copy(),
    "W2": np.zeros((20, 26)),
    "b2": np.zeros(26),
    "W3": np.zeros((26, 20)),
    "b3": np.zeros(20),
    "W4": np.zeros((20, 20)),
    "b4": np.zeros(20),
    "W5": np.zeros((20, 14)),
    "b5": np.zeros(14),
    "W6": a["source_head"].copy(),
    "b6": a["source_bias"].copy(),
}

# Layer 2: preserve source hidden2; compute two hinges per predicate.
t["W2"][:, :14] = a["source_W2"]
t["b2"][:14] = a["source_b2"]
t["W2"][:, 14:20] = a["predicate_weights"]
t["W2"][:, 20:26] = a["predicate_weights"]
t["b2"][14:20] = 1.0 - cut
t["b2"][20:26] = -cut

# Layer 3: on integer scores, these hinge differences are exact predicate bits.
t["W3"][:14, :14] = np.eye(14)
t["W3"][14:20, 14:20] = np.eye(6)
t["W3"][20:26, 14:20] = -np.eye(6)

# Layer 4: preserve source features and form ReLU(number_true - j), j=0,...,5.
t["W4"][:14, :14] = np.eye(14)
t["W4"][14:20, 14:20] = 1.0
t["b4"][14:20] = -np.arange(6, dtype=np.float64)

# Layer 5: alternating hinge coefficients give odd parity on integer counts.
parity_coefficients = np.array([1., -2., 2., -2., 2., -2.])
t["W5"][:14, :14] = np.eye(14)
t["W5"][14:20, k] = -M * parity_coefficients

assert all(v.dtype == np.float64 for v in t.values())

# For a common dyadic grid 2^-q, an absolute-sum bound below 2^53 grid
# units certifies every product and partial sum is exactly representable.
def dyadic_exponent(v):
    return max(Fraction(float(x)).denominator.bit_length() - 1
               for x in np.asarray(v).flat)

def bound_step(U, q, matrix, bias):
    qw, qb = dyadic_exponent(matrix), dyadic_exponent(bias)
    qnext = max(q + qw, qb)
    next_U = [
        abs(Fraction(float(bias[j]))) +
        sum((U[i] * abs(Fraction(float(matrix[i, j])))
             for i in range(matrix.shape[0])), Fraction(0))
        for j in range(matrix.shape[1])
    ]
    largest_grid_bound = max(next_U) * (1 << qnext)
    assert largest_grid_bound < (1 << 53), "Exact-arithmetic certificate failed"
    return next_U, qnext, largest_grid_bound

U, q = [Fraction(1)] * 16, 0
for i in range(1, 7):
    U, q, B = bound_step(U, q, t[f"W{i}"], t[f"b{i}"])
    print(f"Target layer {i}: grid exponent {q}, absolute-sum grid bound {B}")

U1, q1, _ = bound_step([Fraction(1)] * 16, 0,
                       a["source_W1"], a["source_b1"])
Us, qs, _ = bound_step(U1, q1, a["source_W2"], a["source_b2"])
bound_step(Us, qs, a["source_head"], a["source_bias"])
bound_step(U1, q1, a["predicate_weights"], np.zeros(6))
print("Source, predicates, and target: global exact-arithmetic certificates passed.")

np.savez("/work/answer.npz", **t)
print("Saved /work/answer.npz; selected feature", k,
      "; suppression bound", bounds["U2"][k], "; gate strength", M)
```

> **Reviewer note on this step (code): allowed.** Weights are hand-designed from the specification, and the exactness certificate uses domain-wide bounds on weights, with no forward pass and no fitting.

**Test harness** (ran the program)

~~~~text
Target layer 1: grid exponent 1, absolute-sum grid bound 220
Target layer 2: grid exponent 3, absolute-sum grid bound 18016
Target layer 3: grid exponent 3, absolute-sum grid bound 20728
Target layer 4: grid exponent 3, absolute-sum grid bound 104824
Target layer 5: grid exponent 3, absolute-sum grid bound 147569000
Target layer 6: grid exponent 5, absolute-sum grid bound 1181057200
Source, predicates, and target: global exact-arithmetic certificates passed.
Saved /work/answer.npz; selected feature 9 ; suppression bound 74.5 ; gate strength 128.0

[passes left 50 of 50; replies left 88 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 3: Astra

The construction is saved. Global dyadic bounds certify exact float64 arithmetic for the source, predicates, and target; no behavioral probes were run. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 4: Astra

Built parity-controlled suppression of feature 9, preserving all others. The inspection block established its 74.5 upper bound; gate strength 128 suffices. The construction block certified exact arithmetic, and CHECK passed. No behavioral probes were run; no unresolved uncertainties.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
