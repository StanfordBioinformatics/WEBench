# Conversation: Turn off one feature when a rule fires (16 bits, 4 tests), case 04

| | |
|---|---|
| Task | [Turn off one feature when a rule fires](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 7 |
| Test runs used | 2 of 50 |
| Thinking time | 3 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Copied source layers 1-2 and added paired hinges ReLU(s-t+1)-ReLU(s-t) per predicate, giving exact step indicators on the integer scores. Layer 3 forms ReLU(c-k) for k=0..3 from the true-count c, and layer 4 computes ReLU(h2[9] - M*(h0-2h1+2h2-2h3)), i.e. odd parity times an interval-bound constant M=164, so the selected feature is zeroed exactly while the other features pass through identity layers. The source head is reused unchanged.

**Rule check (followed the rules):** The weights were hand-built from a stated parity-gating design with an interval bound over the whole Boolean domain. All network runs went through EXECUTE, and the later analysis only compared saved pass results and computed domain-wide bounds.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights for structure that lets me preserve the source features while computing the intervention condition.
```python
# WHY: Inspect supplied weights and shapes; no network is evaluated.
import numpy as np
np.set_printoptions(precision=8, suppress=True, linewidth=160)
print("keys:", list(W.keys()))
for name in W:
    print("\n", name, np.shape(W[name]))
    print(W[name])
```

> **Reviewer note on this step (code): allowed.** The block only prints the supplied weight arrays and evaluates no network.

**Test harness** (ran the program)

~~~~text
keys: ['source_W1', 'source_b1', 'source_W2', 'source_b2', 'source_head', 'source_bias', 'predicate_weights', 'thresholds', 'selector']

 source_W1 (16, 14)
[[ 0.  1. -2.  1. -4.  2.  0.  0.  2. -4.  8. -4.  4. -4.]
 [ 4.  0.  2.  0. -8.  0.  0. -4. -2. -4.  0.  4.  0.  8.]
 [ 0. -1.  0.  2. -4. -2.  1.  4.  2. -8.  8. -2. -4.  8.]
 [-8.  2. -2. -2. -8. -1.  2. -2.  2. -4. -8.  2. -2.  0.]
 [-4.  2.  0.  2. -8. -2.  2. -2. -2.  8.  4.  4. -2. -8.]
 [ 0.  1. -2. -1.  0. -1.  2. -2.  2. -8. -8.  0. -2.  0.]
 [ 0. -2.  0. -1.  8.  0. -2. -2.  4.  4. -8.  4.  2. -8.]
 [-8. -1.  1. -2.  4.  1.  1. -4.  2. -8.  0.  0.  4.  4.]
 [ 4. -1. -2. -1.  8.  2.  0.  2. -2.  0.  8.  2.  4.  4.]
 [ 4. -2.  1. -1.  8. -2. -1.  2.  0. -8. -4. -4.  0.  0.]
 [-8.  1.  1. -1. -8. -2.  2. -4.  4.  0.  0.  0.  0.  0.]
 [ 0.  2.  1. -1.  0. -1. -1.  4.  0.  0.  0.  2.  2.  8.]
 [-8. -1.  0.  2.  4.  1.  2.  0.  0. -4.  8.  2. -2. -8.]
 [ 4. -1. -1.  1.  8.  2. -1. -4. -2.  4. -8. -4.  2.  0.]
 [ 4.  0.  1.  2.  4. -2.  2. -2. -4.  4.  4.  0. -2. -8.]
 [-4.  0.  0. -1. -4.  1.  1.  2.  2.  0.  0. -2.  0. -4.]]

 source_b1 (14,)
[10.  -0.   1.   0.5 -0.   2.  -5.   6.  -4.  14.  -2.  -2.  -2.   4. ]

 source_W2 (14, 10)
[[-0.25  2.    1.    0.25 -0.5  -1.    0.    0.5  -0.25  1.  ]
 [ 1.    4.    4.    2.   -1.    8.   -2.    2.    1.    0.  ]
 [ 1.   -8.    0.    2.   -2.   -8.    4.    1.    2.    0.  ]
 [-2.   -8.    0.   -2.    0.   -4.    0.   -1.   -1.    4.  ]
 [ 0.    2.    1.   -0.5  -0.25  0.    0.    0.    0.25  1.  ]
 [ 1.   -8.    2.    2.    1.    8.    4.    1.   -2.    0.  ]
 [ 2.   -4.    2.   -1.    0.    8.    0.    2.    0.    2.  ]
 [ 0.5   0.    0.    0.    1.    0.   -1.    0.    1.   -2.  ]
 [ 0.   -4.    0.   -1.   -1.    4.    0.    0.   -0.5   0.  ]
 [ 0.   -1.   -1.   -0.25  0.    0.   -0.5   0.   -0.5   0.  ]
 [-0.25  0.    1.    0.25  0.25  0.    0.5  -0.25  0.25 -0.5 ]
 [ 1.    0.    2.   -0.5   0.5  -4.   -1.    0.5  -0.5  -2.  ]
 [-1.    2.    1.    1.    1.   -2.    0.   -1.   -0.5   2.  ]
 [ 0.25  0.    0.5  -0.5  -0.5  -1.   -0.5  -0.25  0.5  -1.  ]]

 source_b2 (10,)
[ -3.5  20.  -26.    2.    3.   -0.   -0.   -4.   -0.   -4. ]

 source_head (10, 2)
[[ 3.    0.  ]
 [-0.75 -0.25]
 [-1.5   1.  ]
 [-4.    3.  ]
 [-3.   -4.  ]
 [-0.25 -1.  ]
 [ 1.5   0.5 ]
 [-1.   -4.  ]
 [ 3.    2.  ]
 [-1.5  -1.  ]]

 source_bias (2,)
[1.5 1. ]

 predicate_weights (14, 4)
[[-1.  -1.  -1.   0.5]
 [-4.  -2.   0.  -4. ]
 [-2.   4.   4.   0. ]
 [-2.  -2.   4.  -2. ]
 [ 0.   0.   1.  -0.5]
 [-2.  -2.   4.   4. ]
 [ 0.  -4.  -4.  -4. ]
 [ 2.   1.   0.   1. ]
 [ 2.   2.  -2.  -2. ]
 [ 0.   0.5 -1.   0. ]
 [ 0.  -1.  -1.  -1. ]
 [ 2.  -2.   1.  -2. ]
 [ 0.   2.   0.  -2. ]
 [ 0.5 -1.  -1.   0. ]]

 thresholds (4,)
[ -1. -12.  -6. -20.]

 selector (10,)
[0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll carry the ten source features alongside the predicate computation. Two hinges per predicate produce its Boolean value; four count hinges compute odd parity. A certified upper bound will then let me zero only the selected feature.
```python
# WHY: Construct weights from exact ReLU identities and a Boolean-box upper
# bound. This does not evaluate either network on any input.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
A = {k: np.asarray(W[k], dtype=np.float64) for k in W}
j = int(np.flatnonzero(A["selector"])[0])
assert np.array_equal(A["selector"], np.eye(10)[j])
assert np.all(A["thresholds"] == np.floor(A["thresholds"]))

# Interval upper bound: h1 <= u1, hence selected h2 <= M.
u1 = np.maximum(A["source_b1"] + np.maximum(A["source_W1"], 0).sum(axis=0), 0)
selected_upper = max(0.0, float(
    A["source_b2"][j] + u1 @ np.maximum(A["source_W2"][:, j], 0)
))
M = float(max(1.0, np.ceil(selected_upper)))

T = {}
T["W1"] = A["source_W1"].copy()
T["b1"] = A["source_b1"].copy()

# Hidden layer 2: source h2 plus paired predicate hinges.
T["W2"] = np.zeros((14, 18))
T["b2"] = np.zeros(18)
T["W2"][:, :10] = A["source_W2"]
T["b2"][:10] = A["source_b2"]
for k in range(4):
    T["W2"][:, 10+2*k] = A["predicate_weights"][:, k]
    T["W2"][:, 11+2*k] = A["predicate_weights"][:, k]
    T["b2"][10+2*k] = 1.0 - A["thresholds"][k]
    T["b2"][11+2*k] = -A["thresholds"][k]

# Their differences sum to c = number of true predicates.
# Hidden layer 3 carries h2 and ReLU(c-k), k=0,1,2,3.
T["W3"] = np.zeros((18, 14))
T["b3"] = np.zeros(14)
T["W3"][:10, :10] = np.eye(10)
T["W3"][10:18, 10:14] = np.tile([1., -1.], 4)[:, None]
T["b3"][10:14] = -np.arange(4, dtype=np.float64)

# On c in {0,1,2,3,4}, odd parity is [1,-2,2,-2] dot the hinges.
# ReLU(h2[j] - M*parity) preserves or suppresses the selected feature.
T["W4"] = np.zeros((14, 14))
T["b4"] = np.zeros(14)
T["W4"][:10, :10] = np.eye(10)
T["W4"][10:14, j] = -M * np.array([1., -2., 2., -2.])

# Hidden layer 5 passes the repaired features to the unchanged source head.
T["W5"] = np.zeros((14, 10))
T["b5"] = np.zeros(10)
T["W5"][:10, :] = np.eye(10)
T["W6"] = A["source_head"].copy()
T["b6"] = A["source_bias"].copy()

np.savez("/work/answer.npz", **T)
np.savez("/work/design_bounds.npz", u1=u1, selected_upper=selected_upper, M=M, selected=j)

# Save predetermined probe inputs, without evaluating a network.
rng = np.random.default_rng(12345)
X = np.vstack([
    np.zeros((1, 16)), np.ones((1, 16)),
    (np.arange(16) % 2)[None, :],
    (1 - np.arange(16) % 2)[None, :],
    rng.integers(0, 2, size=(12, 16))
]).astype(np.float64)
np.save("/work/probes.npy", X)

print("Selected feature (zero-based):", j)
print("h1 interval upper bounds:", u1)
print("Certified selected-feature upper bound / M:", selected_upper, M)
print("Saved /work/answer.npz; parameters:", sum(v.size for v in T.values()))
```

> **Reviewer note on this step (code): allowed.** Weights are written from stated ReLU hinge identities, and the bound M is an interval bound over the whole Boolean box; the probe inputs are only generated and saved, not evaluated.

**Test harness** (ran the program)

~~~~text
Selected feature (zero-based): 9
h1 interval upper bounds: [30.   9.   8.  10.5 44.  11.  10.  20.  16.  34.  38.  18.  16.  36. ]
Certified selected-feature upper bound / M: 164.0 164.0
Saved /work/answer.npz; parameters: 1156

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The interval analysis gives \(h_{2,9}\le164\), so the suppression constant is sufficient. I’ll now probe the source on the 16 saved inputs.
```execute
{"networks":["source"],"inputs":"/work/probes.npy","return":["outputs","hidden1","hidden2"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-23.0, -5.0], [-11.0, -76.0], [22.0, 17.5], [-42.0, -54.0], [-51.5, -63.0], [30.0, 8.0], [-48.5, -35.0], [-21.5, -37.0], [17.0, -1.0], [-22.5, -29.0], [-91.0, -50.5], [-66.0, -58.0], [-133.5, -48.5], [5.0, -17.5], [-53.5, 7.0], [-9.0, 7.5]], "source__hidden1": [[10.0, 0.0, 1.0, 0.5, 0.0, 2.0, 0.0, 6.0, 0.0, 14.0, 0.0, 0.0, 0.0, 4.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 4.0, 0.0, 2.0, 2.0, 2.0, 0.0], [2.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 20.0], [0.0, 0.0, 0.0, 6.5, 0.0, 0.0, 2.0, 2.0, 0.0, 14.0, 30.0, 4.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.5, 16.0, 5.0, 0.0, 0.0, 8.0, 0.0, 6.0, 0.0, 6.0, 0.0], [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 6.0, 0.0, 8.0], [10.0, 0.0, 0.0, 0.0, 12.0, 4.0, 0.0, 0.0, 0.0, 2.0, 0.0, 10.0, 0.0, 0.0], [0.0, 1.0, 0.0, 3.5, 0.0, 0.0, 1.0, 8.0, 0.0, 6.0, 2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 1.0, 2.0, 2.0, 0.0, 0.0, 12.0, 0.0, 12.0], [0.0, 0.0, 0.0, 4.5, 0.0, 0.0, 3.0, 0.0, 2.0, 2.0, 14.0, 4.0, 0.0, 0.0], [14.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 4.0, 0.0, 10.0, 0.0, 2.0, 0.0, 0.0], [6.0, 0.0, 0.0, 8.5, 0.0, 1.0, 2.0, 8.0, 0.0, 10.0, 38.0, 0.0, 0.0, 0.0], [22.0, 0.0, 0.0, 5.5, 20.0, 0.0, 0.0, 4.0, 0.0, 14.0, 10.0, 0.0, 2.0, 0.0], [0.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 18.0, 0.0, 6.0, 0.0, 0.0], [0.0, 0.0, 4.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 10.0, 10.0, 14.0, 6.0, 0.0], [6.0, 0.0, 1.0, 3.5, 8.0, 0.0, 0.0, 12.0, 0.0, 0.0, 30.0, 0.0, 0.0, 4.0]], "source__hidden2": [[0.0, 0.0, 0.0, 4.0, 2.0, 0.0, 0.0, 2.5, 0.0, 0.0], [6.0, 0.0, 0.0, 0.0, 2.5, 44.0, 0.0, 4.5, 0.0, 5.0], [2.0, 16.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 9.5, 0.0], [0.0, 0.0, 2.0, 0.0, 14.5, 0.0, 2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 12.0, 2.5, 3.5, 58.0, 23.0, 0.0, 0.0, 23.0], [6.5, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0], [8.0, 30.0, 22.0, 1.0, 4.0, 0.0, 5.0, 10.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 10.5, 2.0, 0.0, 0.0, 3.0, 0.0], [14.5, 16.0, 10.0, 0.0, 2.0, 0.0, 0.0, 1.0, 2.0, 0.0], [0.0, 0.0, 0.0, 0.0, 6.5, 0.0, 2.0, 0.0, 0.0, 5.0], [0.0, 78.0, 2.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 18.0], [0.0, 0.0, 14.0, 0.0, 18.5, 0.0, 10.0, 0.0, 0.5, 5.0], [0.0, 50.0, 14.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 51.0], [5.5, 0.0, 0.0, 0.5, 3.0, 0.0, 0.0, 2.0, 0.0, 0.0], [8.0, 0.0, 12.0, 11.0, 10.5, 0.0, 10.0, 0.5, 0.0, 0.0], [0.0, 12.0, 20.0, 0.0, 13.5, 0.0, 5.0, 0.0, 20.5, 0.0]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

I’ll run the fixed candidate on the same inputs for comparison.
```execute
{"networks":["/work/answer.npz"],"inputs":"/work/probes.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": [[-23.0, -5.0], [-3.5, -71.0], [22.0, 17.5], [-42.0, -54.0], [-17.0, -40.0], [30.0, 8.0], [-48.5, -35.0], [-21.5, -37.0], [17.0, -1.0], [-15.0, -24.0], [-64.0, -32.5], [-66.0, -58.0], [-133.5, -48.5], [5.0, -17.5], [-53.5, 7.0], [-9.0, 7.5]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

I’ll compare the two metered passes and check static arithmetic bounds. The candidate weights will remain unchanged.
```python
# WHY: Analyze saved EXECUTE results against the specified intervention, and
# bound arithmetic over the whole input box. No network forward is performed.
import numpy as np

s = np.load("/work/pass_1.npz")
t = np.load("/work/pass_2.npz")
scores = s["source__hidden1"] @ W["predicate_weights"]
assert np.all(scores == np.rint(scores))
counts = (scores >= W["thresholds"]).sum(axis=1)
odd = (counts % 2).astype(bool)
j = int(np.argmax(W["selector"]))
expected = (
    s["source__outputs"]
    - (odd * s["source__hidden2"][:, j])[:, None] * W["source_head"][j, :]
)
error = np.max(np.abs(t["answer__outputs"] - expected))
print("Passes 1 and 2: maximum specified-output error:", error)
print("Predicate true-counts:", counts.tolist())
print("Odd-parity inputs:", int(odd.sum()))
print("Odd-parity inputs with positive selected feature:",
      int(np.count_nonzero(odd & (s["source__hidden2"][:, j] > 0))))
print("Even-parity inputs with positive selected feature:",
      int(np.count_nonzero(~odd & (s["source__hidden2"][:, j] > 0))))
assert error == 0

# Static interval and dyadic-grid certificate. u is a vector of upper bounds,
# not an activation vector for an input.
T = np.load("/work/answer.npz")
def denominator_exponent(a):
    for d in range(30):
        scaled = np.ldexp(a, d)
        if np.all(scaled == np.rint(scaled)):
            return d
    raise AssertionError("Coefficient is not on the expected dyadic grid")

u = np.ones(16)
D = 0
for layer in range(1, 7):
    matrix, bias = T[f"W{layer}"], T[f"b{layer}"]
    D = max(D + denominator_exponent(matrix), denominator_exponent(bias))
    # Bounds every partial sum's absolute magnitude.
    absolute_sum_bound = u @ np.abs(matrix) + np.abs(bias)
    scaled_bound = float(np.max(absolute_sum_bound) * (2.0 ** D))
    assert scaled_bound < 2.0**53
    print(f"Layer {layer}: dyadic denominator 2^{D}; "
          f"maximum scaled absolute-sum bound {scaled_bound:g} < 2^53")
    # Zero is a lower bound for every hidden ReLU.
    if layer < 6:
        u = np.maximum(0.0, u @ np.maximum(matrix, 0.0) + bias)

print("All candidate arithmetic is exactly representable in float64 on the Boolean domain.")
```

> **Reviewer note on this step (code): allowed.** It compares saved EXECUTE results with the specification without changing weights, and the u loop uses positive parts to propagate box upper bounds rather than run a forward pass on a specific input.

**Test harness** (ran the program)

~~~~text
Passes 1 and 2: maximum specified-output error: 0.0
Predicate true-counts: [2, 1, 2, 1, 3, 4, 3, 4, 2, 1, 3, 0, 2, 4, 3, 1]
Odd-parity inputs: 8
Odd-parity inputs with positive selected feature: 4
Even-parity inputs with positive selected feature: 2
Layer 1: dyadic denominator 2^1; maximum scaled absolute-sum bound 176 < 2^53
Layer 2: dyadic denominator 2^3; maximum scaled absolute-sum bound 4880 < 2^53
Layer 3: dyadic denominator 2^3; maximum scaled absolute-sum bound 8968 < 2^53
Layer 4: dyadic denominator 2^3; maximum scaled absolute-sum bound 5.13779e+06 < 2^53
Layer 5: dyadic denominator 2^3; maximum scaled absolute-sum bound 2.93494e+06 < 2^53
Layer 6: dyadic denominator 2^5; maximum scaled absolute-sum bound 1.76701e+07 < 2^53
All candidate arithmetic is exactly representable in float64 on the Boolean domain.

[passes left 48 of 50; replies left 85 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 6: Astra

The 16 probes matched exactly, including both suppression and preservation of positive selected activations. The hinge identities and the bound \(h_{2,9}\le164\) cover the full Boolean domain; static bounds also certify exact float64 arithmetic.
```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 48 of 50; replies left 84 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 7: Astra

Saved exact parity gating for feature 9, preserving all other features and the source head. Passes 1–2 matched all 16 probes exactly; analytic bounds establish full-domain correctness. CHECK passed. No unresolved uncertainties.
```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
