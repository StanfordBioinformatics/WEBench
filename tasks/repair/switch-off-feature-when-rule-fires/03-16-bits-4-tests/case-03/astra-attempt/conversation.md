# Conversation: Turn off one feature when a rule fires (16 bits, 4 tests), case 03

| | |
|---|---|
| Task | [Turn off one feature when a rule fires](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 7 |
| Test runs used | 2 of 50 |
| Thinking time | 4 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver copied W1/b1 and put the source W2 features plus two ReLUs per predicate, ReLU(s-t+1) and ReLU(s-t), in layer 2; their difference is an exact step on the integer score. Layer 3 forms hinges ReLU(n-k) for k=0..3 on the true-predicate count n, and layer 4 computes ReLU(h2_j - M*(h0-2h1+2h2-2h3)), so the odd-parity term zeroes the selected feature 0. M=256 comes from an interval bound of 196 on h2_0; the other features pass through identity layers to the unchanged head.

**Rule check (followed the rules):** The repair was built analytically, and its gate constant comes from full-domain interval bounds. EXECUTE results were only compared against the fixed candidate, with no fitting or off-harness execution.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights, then build predicate indicators and an odd-parity gate while preserving the source features.
```python
# WHY: Inspect supplied weights and scales to design an analytic ReLU repair; no network is run.
import numpy as np
print("keys", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", (float(np.min(a)), float(np.max(a))))
    print(a)
```

> **Reviewer note on this step (code): allowed.** This only prints the supplied weight arrays; no network is evaluated.

**Test harness** (ran the program)

~~~~text
keys ['source_W1', 'source_b1', 'source_W2', 'source_b2', 'source_head', 'source_bias', 'predicate_weights', 'thresholds', 'selector']
source_W1 (16, 14) float64 range (-8.0, 8.0)
[[-2.  4.  4. -1.  2.  4. -4.  1. -2.  4. -4.  4.  2. -2.]
 [ 2.  4.  4.  1.  4.  2.  0.  2. -2. -4.  0. -4.  0. -2.]
 [-4. -8. -8. -1.  4. -2.  4.  0. -4.  0.  0.  0.  1.  2.]
 [-2. -4. -8.  1.  2. -4. -8. -1. -4.  0. -2.  4.  0.  0.]
 [ 4. -4. -8.  1.  2.  4.  4.  0.  0.  4. -2. -2.  2.  2.]
 [-4. -4. -8. -2.  4.  4.  0. -2. -2.  8. -4.  0.  0. -4.]
 [ 0. -4. -4.  2.  0.  4.  8. -2.  2.  0.  4.  4. -1. -2.]
 [-2.  8.  8.  0.  2.  4.  0. -2.  4.  8.  2.  4.  1.  2.]
 [ 4.  0.  4.  2. -2. -4.  0. -1.  0. -4. -2.  0.  1.  4.]
 [-4.  4.  8. -2.  2. -4. -8. -2.  4.  0. -2.  2.  0.  0.]
 [ 2. -4. -4. -2. -2. -2.  8.  0. -4. -4.  0.  4. -2. -2.]
 [-4.  8.  4.  0. -4. -4.  0. -2.  0.  0. -2.  2.  1.  2.]
 [ 0. -4.  8.  2. -4.  0.  4. -2.  2.  0. -2.  2. -1. -4.]
 [-2.  4. -8. -2.  0.  4.  0.  0.  0. -4. -4.  2.  2. -2.]
 [-4. -8.  4.  0.  2.  4.  0.  1.  2.  4. -2. -4.  1. -4.]
 [ 4.  4. -8.  2.  4.  0. -4.  2.  0. -8.  4.  4.  0. -2.]]
source_b1 (14,) float64 range (-11.0, 8.0)
[  6.    2.    6.   -0.5  -8.   -5.   -2.    4.    2.   -2.    8.  -11.
  -3.5   6. ]
source_W2 (14, 10) float64 range (-8.0, 4.0)
[[ 4.    0.   -1.    2.    1.    1.    1.   -2.   -2.    4.  ]
 [-2.    0.   -1.    2.    1.    0.5  -0.5  -0.5   1.   -1.  ]
 [-1.    0.   -0.5   0.   -0.5   0.5   0.    1.    0.5   1.  ]
 [ 0.    4.    2.    4.    4.   -2.    2.   -2.    2.   -4.  ]
 [ 0.    0.    2.    4.   -1.    0.    1.    2.    2.   -4.  ]
 [-2.   -2.    2.   -4.    2.   -1.    0.   -2.   -2.   -2.  ]
 [-1.    0.5  -0.5  -2.   -1.    1.    0.25 -1.    1.    1.  ]
 [-8.   -2.    0.    0.    0.    0.    0.   -2.   -2.   -4.  ]
 [-4.   -1.    2.    2.   -1.    0.    1.    1.   -1.    2.  ]
 [-1.    1.    0.5   2.    1.   -0.5  -0.5  -1.   -1.    2.  ]
 [-4.   -2.    2.    4.   -2.    1.    0.5  -1.   -2.    4.  ]
 [ 2.   -1.   -2.    4.   -1.    1.    0.    0.    2.    4.  ]
 [ 0.    2.   -4.   -4.   -4.   -4.    1.    4.   -2.    0.  ]
 [ 2.   -1.   -2.   -4.    1.    0.    0.   -2.   -1.    0.  ]]
source_b2 (10,) float64 range (-24.0, 30.0)
[ 30.   6.   2. -24.  -1.  -5.  -7.  13.   4. -20.]
source_head (10, 2) float64 range (-1.5, 2.0)
[[-0.25  0.5 ]
 [ 1.   -1.  ]
 [-1.5   0.5 ]
 [-0.75  0.5 ]
 [-1.5   0.  ]
 [ 2.   -1.5 ]
 [-1.   -1.  ]
 [-1.5  -1.5 ]
 [-0.5  -1.5 ]
 [ 0.5   1.  ]]
source_bias (2,) float64 range (-0.5, 0.5)
[-0.5  0.5]
predicate_weights (14, 4) float64 range (-4.0, 4.0)
[[-2.   1.   2.   2. ]
 [ 1.   0.   0.5  0.5]
 [ 0.5 -0.5 -0.5  0. ]
 [-4.   2.   2.  -4. ]
 [ 0.   0.   2.  -2. ]
 [ 0.  -1.   0.  -1. ]
 [ 0.5  0.   0.5  1. ]
 [ 2.   2.  -4.   2. ]
 [-1.  -1.   2.  -2. ]
 [ 0.   0.5  0.5  1. ]
 [ 2.   0.  -2.   2. ]
 [-2.   2.   1.   0. ]
 [ 2.   4.   2.  -2. ]
 [ 2.   1.   1.   2. ]]
thresholds (4,) float64 range (5.0, 16.0)
[ 5. 12. 16.  6.]
selector (10,) float64 range (0.0, 
... [113 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll use two ReLUs per predicate, four hinges for odd parity, and a bounded subtraction to suppress only the selected feature.
```python
# WHY: Construct the repair analytically and certify a global feature bound using interval arithmetic.
# No network is evaluated on any input.
import numpy as np
from pathlib import Path

A = {k: np.asarray(W[k], dtype=np.float64) for k in W}
j = int(np.argmax(A["selector"]))
assert np.array_equal(A["selector"], np.eye(10)[j])
assert np.all(A["thresholds"] == np.ceil(A["thresholds"]))

# Bounds valid on the entire Boolean cube (indeed on [0,1]^16).
h1_upper = np.maximum(A["source_b1"] + np.maximum(A["source_W1"], 0).sum(axis=0), 0)
h2_upper = np.maximum(h1_upper @ np.maximum(A["source_W2"], 0) + A["source_b2"], 0)
M = float(2.0 ** np.ceil(np.log2(max(1.0, h2_upper[j] + 1.0))))

T = {}
T["W1"] = A["source_W1"].copy()
T["b1"] = A["source_b1"].copy()

# Layer 2: ten source features, then two hinges per predicate.
T["W2"] = np.zeros((14, 18), dtype=np.float64)
T["b2"] = np.zeros(18, dtype=np.float64)
T["W2"][:, :10] = A["source_W2"]
T["b2"][:10] = A["source_b2"]
for i in range(4):
    T["W2"][:, 10 + 2*i] = A["predicate_weights"][:, i]
    T["W2"][:, 11 + 2*i] = A["predicate_weights"][:, i]
    T["b2"][10 + 2*i] = 1.0 - A["thresholds"][i]
    T["b2"][11 + 2*i] = -A["thresholds"][i]

# Layer 3: preserve the features and form ReLU(n-k), k=0,1,2,3,
# where n is the number of true predicates.
T["W3"] = np.zeros((18, 14), dtype=np.float64)
T["b3"] = np.zeros(14, dtype=np.float64)
T["W3"][:10, :10] = np.eye(10)
for i in range(4):
    T["W3"][10 + 2*i, 10:14] = 1.0
    T["W3"][11 + 2*i, 10:14] = -1.0
T["b3"][10:14] = -np.arange(4, dtype=np.float64)

# Layer 4: parity is [1,-2,2,-2] dotted with the four hinges.
# ReLU(h2[j] - M*parity) is the desired conditional suppression.
T["W4"] = np.zeros((14, 14), dtype=np.float64)
T["b4"] = np.zeros(14, dtype=np.float64)
T["W4"][:10, :10] = np.eye(10)
T["W4"][10:14, j] = -M * np.array([1.0, -2.0, 2.0, -2.0])

# Layer 5: identity transport of the ten repaired nonnegative features.
T["W5"] = np.zeros((14, 10), dtype=np.float64)
T["b5"] = np.zeros(10, dtype=np.float64)
T["W5"][:10, :] = np.eye(10)
T["W6"] = A["source_head"].copy()
T["b6"] = A["source_bias"].copy()

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", **T)
np.savez("/work/repair_certificate.npz", selected_index=j,
         h1_upper=h1_upper, h2_upper=h2_upper, gate_M=M)

print("Selected feature (zero-based):", j)
print("First-layer interval upper bounds:", h1_upper)
print("Selected-feature interval upper bound:", h2_upper[j])
print("Suppression constant:", M)
print("Parameter count:", sum(a.size for a in T.values()))
print("All parameters are half-integer multiples:", all(np.all(2*a == np.round(2*a)) for a in T.values()))
print("Wrote /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Weights are written analytically from a stated parity-gate design, and M comes from interval bounds over the whole cube, not from behavior.

**Test harness** (ran the program)

~~~~text
Selected feature (zero-based): 0
First-layer interval upper bounds: [22.  38.  50.  10.5 20.  25.  26.  10.  16.  26.  18.  21.   7.5 18. ]
Selected-feature interval upper bound: 196.0
Suppression constant: 256.0
Parameter count: 1156
All parameters are half-integer multiples: False
Wrote /work/answer.npz

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The selected feature is bounded by 196, so a gate of 256 suffices. I’ll probe the fixed construction without fitting or changing it.
```execute
{"networks":["source"],"inputs":[[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],[0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1],[1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0],[1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1],[1,0,0,1,0,1,1,0,1,0,1,0,0,1,0,1],[0,1,1,0,1,0,0,1,0,1,0,1,1,0,1,0]],"return":["outputs","hidden1","hidden2"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 1 networks = 8 samples.
{"source__outputs": [[32.5, 7.0], [-85.0, -56.5], [-94.5, -73.5], [39.5, -47.5], [-109.5, 28.0], [-28.0, -48.0], [0.0, 58.0], [-17.0, -16.0]], "source__hidden1": [[6.0, 2.0, 6.0, 0.0, 0.0, 0.0, 0.0, 4.0, 2.0, 0.0, 8.0, 0.0, 0.0, 6.0], [0.0, 0.0, 0.0, 0.5, 8.0, 5.0, 2.0, 0.0, 0.0, 2.0, 0.0, 11.0, 3.5, 0.0], [0.0, 26.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.5, 0.0], [6.0, 0.0, 2.0, 2.5, 0.0, 3.0, 22.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.5, 12.0, 11.0, 2.0, 0.0, 0.0, 18.0, 2.0, 0.0, 1.5, 2.0], [2.0, 6.0, 14.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 1.0, 0.0, 0.0], [6.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 11.0, 0.0, 0.0], [0.0, 2.0, 26.0, 0.5, 0.0, 0.0, 2.0, 0.0, 8.0, 10.0, 0.0, 0.0, 1.5, 4.0]], "source__hidden2": [[0.0, 0.0, 0.0, 4.0, 0.0, 13.0, 4.0, 0.0, 0.0, 28.0], [38.0, 0.0, 0.0, 20.0, 0.0, 0.0, 5.0, 28.0, 26.0, 0.0], [0.0, 2.0, 0.0, 66.0, 12.0, 9.0, 0.0, 16.0, 45.0, 0.0], [14.0, 21.0, 0.0, 0.0, 0.0, 15.0, 8.5, 0.0, 10.0, 12.0], [0.0, 2.0, 51.0, 8.0, 19.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 8.0, 0.0, 8.0, 0.0, 26.0, 9.0, 12.0], [66.0, 0.0, 0.0, 28.0, 0.0, 11.0, 0.0, 0.0, 10.0, 42.0], [0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 31.0, 0.0, 40.0]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

I’ll run the candidate on the same eight inputs for comparison.
```execute
{"networks":["/work/answer.npz"],"inputs":[[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],[0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1],[1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0],[1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1],[1,0,0,1,0,1,1,0,1,0,1,0,0,1,0,1],[0,1,1,0,1,0,0,1,0,1,0,1,1,0,1,0]],"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 1 networks = 8 samples.
{"answer__outputs": [[32.5, 7.0], [-85.0, -56.5], [-94.5, -73.5], [39.5, -47.5], [-109.5, 28.0], [-28.0, -48.0], [16.5, 25.0], [-17.0, -16.0]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

I’ll compare the probe outputs and check arithmetic bounds for the full-domain construction.
```python
# WHY: Compare the fixed candidate with the repair defined from metered source results.
# Then perform global interval/grid analysis, not network evaluation on any input.
import numpy as np

s = np.load("/work/pass_1.npz")
t = np.load("/work/pass_2.npz")
scores = s["source__hidden1"] @ W["predicate_weights"]
odd = (np.sum(scores >= W["thresholds"], axis=1) % 2).astype(bool)
j = int(np.argmax(W["selector"]))
removed = (odd * s["source__hidden2"][:, j])[:, None] * W["source_head"][j, :]
expected = s["source__outputs"] - removed
error = float(np.max(np.abs(t["answer__outputs"] - expected)))
print("Probe predicate scores:", scores)
print("Probe intervention flags:", odd)
print("Passes 1–2: maximum repair error on 8 inputs =", error)
assert error <= 1e-7

# Quarter-grid coefficients yield a 4^(-depth) grid for every intermediate.
# Absolute term-sum bounds certify that all products and partial sums are
# exactly representable in float64 throughout the complete Boolean domain.
T = np.load("/work/answer.npz")
assert all(np.all(4*a == np.round(4*a)) for a in T.values())
lower = np.zeros(16)
upper = np.ones(16)
for depth in range(1, 7):
    matrix, bias = T[f"W{depth}"], T[f"b{depth}"]
    term_sum_bound = np.maximum(np.abs(lower), np.abs(upper)) @ np.abs(matrix) + np.abs(bias)
    scaled_bound = float(np.max(term_sum_bound)) * (4 ** depth)
    assert scaled_bound < 2**53
    pos, neg = np.maximum(matrix, 0), np.minimum(matrix, 0)
    next_lower = lower @ pos + upper @ neg + bias
    next_upper = upper @ pos + lower @ neg + bias
    if depth <= 5:
        next_lower = np.maximum(next_lower, 0)
        next_upper = np.maximum(next_upper, 0)
    lower, upper = next_lower, next_upper
    print(f"Layer {depth}: grid-scaled absolute-sum bound {scaled_bound:g} < 2^53")
print("Certified exact dyadic arithmetic for the construction over the full domain.")
```

> **Reviewer note on this step (code): allowed.** This analyzes metered pass results and propagates bounds over the full domain [0,1]^16; no forward pass on a specific input and no weights are changed.

**Test harness** (ran the program)

~~~~text
Probe predicate scores: [[ 27.  15. -12.  45.]
 [-16.  33.  37. -26.]
 [ 19.   6.  33.  -4.]
 [ -8.  10.  24.  25.]
 [ 10.   7.  36. -12.]
 [  1.  -9.  13.  -5.]
 [-32.  29.  19.  13.]
 [ 17.  -5.  18.   0.]]
Probe intervention flags: [ True False False False False False  True False]
Passes 1–2: maximum repair error on 8 inputs = 0.0
Layer 1: grid-scaled absolute-sum bound 424 < 2^53
Layer 2: grid-scaled absolute-sum bound 12160 < 2^53
Layer 3: grid-scaled absolute-sum bound 96832 < 2^53
Layer 4: grid-scaled absolute-sum bound 3.46539e+08 < 2^53
Layer 5: grid-scaled absolute-sum bound 7.91876e+08 < 2^53
Layer 6: grid-scaled absolute-sum bound 1.59036e+09 < 2^53
Certified exact dyadic arithmetic for the construction over the full domain.

[passes left 48 of 50; replies left 85 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 6: Astra

The eight probes matched exactly. The global bound certifies suppression, and the dyadic arithmetic check found no rounding risk. I’ll check the file format.
```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 48 of 50; replies left 84 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 7: Astra

Built the parity-gated repair with the unchanged head. Interval analysis bounds the selected feature by 196; gate strength is 256. Passes 1–2 matched all eight probes exactly. Format check passed.

Full-domain correctness follows analytically; exhaustive execution was not run. No unresolved uncertainties.
```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
