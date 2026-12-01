# Conversation: Turn off one feature when a rule fires (16 bits, 5 tests), case 02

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

**What Astra did:** The solver copied source W1/b1, then in layer 2 computed source h2 alongside two ReLU hinges per predicate, ReLU(s-c+1) and ReLU(s-c), on the predicate scores h1@predicate_weights with c=ceil(threshold); layer 3 subtracts each pair to get an exact 0/1 predicate indicator. Layer 4 forms ReLU(count-k) for k=0..4, and layer 5 combines these with coefficients [1,-2,2,-2,2] to get the odd parity, subtracting 256×parity from h2[7] before the ReLU. The bound 256 exceeds the interval upper bound of 167 on h2[7], so feature 7 is zeroed exactly when parity is odd, and the unchanged source head is used as W6/b6.

**Rule check (followed the rules):** The solver built the repair analytically from the specification and certified it with weight-only lattice and interval analysis. No EXECUTE passes were used, and there was no execution outside EXECUTE and no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll build the repair analytically: encode the five predicates, compute their odd parity, then gate only the selected feature. First I’ll inspect the weights and derive a suppression bound.
```python
# WHY: Inspect supplied weights and compute weight-only interval bounds; no network is evaluated.
import numpy as np
from pathlib import Path
print("Available arrays:", sorted(W.keys()))
for k in sorted(W.keys()):
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min", float(a.min()), "max", float(a.max()))
print("source_W1:\n", W["source_W1"])
print("source_b1:", W["source_b1"])
print("predicate_weights:\n", W["predicate_weights"])
print("thresholds:", W["thresholds"])
print("selector:", W["selector"])
sW1 = np.asarray(W["source_W1"])
sb1 = np.asarray(W["source_b1"])
sW2 = np.asarray(W["source_W2"])
sb2 = np.asarray(W["source_b2"])
lo1 = np.maximum(sb1 + np.minimum(sW1, 0).sum(axis=0), 0)
hi1 = np.maximum(sb1 + np.maximum(sW1, 0).sum(axis=0), 0)
hi2 = np.maximum(sb2 + hi1 @ np.maximum(sW2, 0) + lo1 @ np.minimum(sW2, 0), 0)
print("h1 interval lower:", lo1)
print("h1 interval upper:", hi1)
print("h2 interval upper:", hi2)
np.savez("/work/supplied_copy.npz", **{k: np.array(W[k]) for k in W.keys()})
```


The inspection uses only weights and domain bounds; it does not evaluate the network.

> **Reviewer note on this step (code): allowed.** This block prints the weights and computes interval bounds over the whole Boolean cube; it evaluates no network on a specific input.

**Test harness** (ran the program)

~~~~text
Available arrays: ['predicate_weights', 'selector', 'source_W1', 'source_W2', 'source_b1', 'source_b2', 'source_bias', 'source_head', 'thresholds']
predicate_weights (16, 5) float64 min -4.0 max 4.0
selector (12,) float64 min 0.0 max 1.0
source_W1 (16, 16) float64 min -8.0 max 8.0
source_W2 (16, 12) float64 min -8.0 max 8.0
source_b1 (16,) float64 min -6.0 max 10.0
source_b2 (12,) float64 min -2.5 max 34.0
source_bias (2,) float64 min 0.5 max 1.0
source_head (12, 2) float64 min -2.0 max 4.0
thresholds (5,) float64 min -20.0 max 17.0
source_W1:
 [[ 2. -2. -2.  1. -4. -2.  0.  4.  8. -2.  0.  0.  4. -4.  2. -1.]
 [-1.  0.  0.  2. -4.  4. -4.  4.  0.  4.  4.  0. -8. -2. -1.  1.]
 [ 2. -1.  0. -1. -2.  0.  8.  2. -8.  0.  2. -4.  8. -2.  1.  2.]
 [ 2.  1.  1. -1. -2.  2. -4.  2.  8.  0.  4. -4.  0.  0. -1. -2.]
 [-1. -1.  1. -2.  0.  4. -4.  4. -8.  4. -4.  0.  0.  0. -2.  0.]
 [-1.  1. -1.  1.  0. -2. -8. -4. -4. -2.  4. -4. -8. -4.  0.  0.]
 [-2.  0.  2.  1. -2.  4.  8.  0. -4.  4.  2.  0. -8. -2.  2. -1.]
 [-2. -1. -2. -1.  4. -4. -4. -4. -4. -2.  2. -4. -8. -4.  1.  0.]
 [ 0. -1. -1. -2.  4.  2. -8. -4.  0.  2. -4.  0. -8.  2.  1. -1.]
 [ 2. -2.  1.  0.  2. -2.  4.  0.  8.  0.  2.  8.  0.  0.  2.  1.]
 [ 0.  1. -1.  0. -2. -4. -4.  2. -8.  0.  0.  4.  4. -2.  1.  0.]
 [ 0.  0.  1. -1. -4. -4. -4. -2.  4.  4. -2. -8.  0. -4.  1.  1.]
 [ 1.  1.  0. -1.  2.  4.  8.  2.  0.  2. -4.  4. -4.  2. -2.  2.]
 [ 1. -2. -1.  1.  4. -2.  4.  2. -8.  0.  4.  8. -4.  0.  1. -1.]
 [ 2.  0. -1.  0.  2. -4. -4. -4.  0.  2. -2. -8.  8. -2.  2. -1.]
 [-2. -1.  2. -2. -4. -2. -4.  2.  8. -4. -2.  4.  8.  2.  0.  0.]]
source_b1: [-1.5  3.5  0.5  2.5  3.   3.   8.  -3.   4.  -6.  -3.   2.   8.  10.
 -4.  -0. ]
predicate_weights:
 [[ 2.   2.   0.  -4.   0. ]
 [-2.  -4.  -4.  -2.   4. ]
 [-2.   2.   2.  -4.  -4. ]
 [-2.   4.   4.  -2.   0. ]
 [ 0.   2.   0.   1.  -2. ]
 [ 0.   1.  -2.  -2.  -2. ]
 [ 1.   1.  -1.   1.   0.5]
 [-2.   0.   1.  -2.  -1. ]
 [-1.   1.   0.5 -0.5 -1. ]
 [-2.  -1.   2.   1.   0. ]
 [ 0.   1.   2.   0.  -1. ]
 [-0.5 -0.5  0.5  1.   1. ]
 [-1.   0.   1.   0.  -1. ]
 [-1.   1.  -2.  -1.  -2. ]
 [ 0.   0.  -2.   2.  -2. ]
 [ 2.  -4.   2.   2.   4. ]]
thresholds: [-18.  17.   9.  -9. -20.]
selector: [0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]
h1 interval lower: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
h1 interval upper: [10.5  7.5  8.5  8.5 21.  23.  40.  21.  40.  16.  21.  30.  40.  16.
 10.   7. ]
h2 interval upper: [101.   97.5 141.   77.5 274.  314.  168.  167.  143.   61.   84.5  86.5]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The selected feature is index 7, bounded above by 167. I’ll use a suppression constant of 256 and an exact integer-parity circuit, preserving the source head.
```python
# WHY: Compile the analytical predicate/parity/gating circuit and certify it with
# weight-only lattice and interval analysis. No network inputs are evaluated.
import numpy as np

S = {k: np.array(W[k], dtype=np.float64, copy=True) for k in W.keys()}
A1, c1 = S["source_W1"], S["source_b1"]
A2, c2 = S["source_W2"], S["source_b2"]
P, thresholds = S["predicate_weights"], S["thresholds"]
selector = S["selector"]
assert np.count_nonzero(selector) == 1 and selector.max() == 1
j = int(np.argmax(selector))

def dyadic_exponent(a):
    for d in range(31):
        scaled = np.ldexp(a, d)
        if np.array_equal(scaled, np.rint(scaled)):
            return d
    raise ValueError("Dyadic grid not certified within 30 bits")

# Every h1 coordinate lies on its corresponding grid, including after ReLU.
d1 = max(dyadic_exponent(A1), dyadic_exponent(c1))
lattice_data = np.ldexp(np.vstack([A1, c1]), d1)
assert np.array_equal(lattice_data, np.rint(lattice_data))
grids = np.gcd.reduce(np.abs(lattice_data).astype(np.int64), axis=0) / (2**d1)
score_lattice = grids[:, None] * P
assert np.array_equal(score_lattice, np.rint(score_lattice))
print("Certified integer predicate scores; h1 grids:", grids)

# Domain interval bound for the selected second-layer feature.
lower1 = np.maximum(c1 + np.minimum(A1, 0).sum(axis=0), 0)
upper1 = np.maximum(c1 + np.maximum(A1, 0).sum(axis=0), 0)
upper2 = np.maximum(
    c2 + upper1 @ np.maximum(A2, 0) + lower1 @ np.minimum(A2, 0), 0
)
M = 256.0
assert upper2[j] < M
print("Selected index:", j, "upper bound:", upper2[j], "suppression constant:", M)

T = {"W1": A1.copy(), "b1": c1.copy()}

# Layer 2: source h2, followed by two threshold hinges per predicate.
T["W2"] = np.zeros((16, 22), dtype=np.float64)
T["b2"] = np.zeros(22, dtype=np.float64)
T["W2"][:, :12] = A2
T["b2"][:12] = c2
cutoffs = np.ceil(thresholds)
for i in range(5):
    a, b = 12 + 2*i, 13 + 2*i
    T["W2"][:, a] = P[:, i]
    T["W2"][:, b] = P[:, i]
    T["b2"][a] = 1.0 - cutoffs[i]
    T["b2"][b] = -cutoffs[i]

# Layer 3: carry h2; hinge differences are exact Boolean indicators.
T["W3"] = np.zeros((22, 17), dtype=np.float64)
T["b3"] = np.zeros(17, dtype=np.float64)
T["W3"][:12, :12] = np.eye(12)
for i in range(5):
    T["W3"][12 + 2*i, 12 + i] = 1.0
    T["W3"][13 + 2*i, 12 + i] = -1.0

# Layer 4: carry h2; encode ReLU(count-k), k=0,...,4.
T["W4"] = np.zeros((17, 17), dtype=np.float64)
T["b4"] = np.zeros(17, dtype=np.float64)
T["W4"][:12, :12] = np.eye(12)
T["W4"][12:, 12:] = 1.0
T["b4"][12:] = -np.arange(5, dtype=np.float64)

# Parity is z0 - 2*z1 + 2*z2 - 2*z3 + 2*z4 for integer count 0,...,5.
# Layer 5 suppresses only h2[j] when parity is one.
T["W5"] = np.zeros((17, 12), dtype=np.float64)
T["b5"] = np.zeros(12, dtype=np.float64)
T["W5"][:12, :] = np.eye(12)
T["W5"][12:, j] = -M * np.array([1., -2., 2., -2., 2.])
T["W6"] = S["source_head"].copy()
T["b6"] = S["source_bias"].copy()

# Conservative bounds certify that all dyadic affine arithmetic stays exact
# in float64, including arbitrary summation order.
def certify_arithmetic(name, layers):
    upper = np.ones(16, dtype=np.float64)
    denominator_bits = 0
    for layer, (A, b) in enumerate(layers, 1):
        denominator_bits = max(
            denominator_bits + dyadic_exponent(A), dyadic_exponent(b)
        )
        absolute_sum_bound = upper @ np.abs(A) + np.abs(b)
        integer_magnitude_bound = np.ldexp(
            absolute_sum_bound.max(), denominator_bits
        )
        assert integer_magnitude_bound < 2**52
        print(name, "layer", layer, "grid bits", denominator_bits,
              "scaled absolute-sum bound", float(integer_magnitude_bound))
        upper = np.maximum(upper @ np.maximum(A, 0) + b, 0)

certify_arithmetic("source", [
    (A1, c1), (A2, c2), (S["source_head"], S["source_bias"])
])
certify_arithmetic("target", [
    (T[f"W{i}"], T[f"b{i}"]) for i in range(1, 7)
])

assert set(T) == {f"{prefix}{i}" for prefix in ("W", "b") for i in range(1, 7)}
assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in T.values())
assert sum(a.size for a in T.values()) == 1585
np.savez("/work/answer.npz", **T)
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Weights are written from a stated predicate, parity and gating design; the lattice and dyadic checks use weights only, and the upper-bound propagation is a domain interval bound, not a forward pass on an input.

**Test harness** (ran the program)

~~~~text
Certified integer predicate scores; h1 grids: [0.5 0.5 0.5 0.5 1.  1.  4.  1.  4.  2.  1.  2.  4.  2.  1.  1. ]
Selected index: 7 upper bound: 167.0 suppression constant: 256.0
source layer 1 grid bits 1 scaled absolute-sum bound 176.0
source layer 2 grid bits 3 scaled absolute-sum bound 6480.0
source layer 3 grid bits 5 scaled absolute-sum bound 58016.0
target layer 1 grid bits 1 scaled absolute-sum bound 176.0
target layer 2 grid bits 3 scaled absolute-sum bound 6480.0
target layer 3 grid bits 3 scaled absolute-sum bound 3800.0
target layer 4 grid bits 3 scaled absolute-sum bound 6744.0
target layer 5 grid bits 3 scaled absolute-sum bound 15424824.0
target layer 6 grid bits 5 scaled absolute-sum bound 27484832.0
Saved /work/answer.npz

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

The weight-only certificates confirm integer predicate scores and exact float64 arithmetic within the derived bounds. The circuit preserves all features except index 7 when predicate parity is odd. I’ll now check the submission format.
```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

Built exact predicate/parity gating for feature 7, preserving all other features and the source head. The compilation block certified its bound of 167, making suppression by 256 sufficient, and certified exact arithmetic.

CHECK passed. No behavioral probes were run; no unresolved design uncertainties remain.
```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
