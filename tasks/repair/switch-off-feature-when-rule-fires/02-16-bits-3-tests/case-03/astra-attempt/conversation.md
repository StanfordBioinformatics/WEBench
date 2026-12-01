# Conversation: Turn off one feature when a rule fires (16 bits, 3 tests), case 03

| | |
|---|---|
| Task | [Turn off one feature when a rule fires](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 7 |
| Test runs used | 2 of 50 |
| Thinking time | 5 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Hidden layer 2 copies the 8 source hidden2 features and adds, for each predicate, two integer-score ramps ReLU(s-t+1) and ReLU(s-t). Hidden layer 3 passes the features through and forms ReLU(S), ReLU(S-1) and ReLU(S-2), where S is the number of true predicates (each ramp pair differenced into one bit). Hidden layer 4 builds the parity S-2ReLU(S-1)+2ReLU(S-2) linearly, subtracts 64 times it from feature 6 (whose interval upper bound is 57) under a ReLU, layer 5 is an identity pass-through, and the source head is reused unchanged.

**Rule check (followed the rules):** The solver built the repair analytically from the stated design, using whole-domain interval bounds, and verified it only with EXECUTE passes and analysis of their results. Nothing was fitted, and no network was run outside EXECUTE.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights, then build an integer-threshold parity circuit that gates only the selected second-layer feature.
```python
# WHY: Inspect supplied weights and thresholds to design an analytic ReLU repair; no network is run.
import numpy as np
print("available:", list(W.keys()))
for key in ["source_W1","source_b1","source_W2","source_b2","source_head","source_bias","predicate_weights","thresholds","selector"]:
    a = np.asarray(W[key])
    print("\n", key, "shape", a.shape, "dtype", a.dtype)
    print(a)
```


The inspection uses only the supplied weights; it does not evaluate any inputs.

> **Reviewer note on this step (code): allowed.** It only prints the supplied arrays; no input is evaluated.

**Test harness** (ran the program)

~~~~text
available: ['source_W1', 'source_b1', 'source_W2', 'source_b2', 'source_head', 'source_bias', 'predicate_weights', 'thresholds', 'selector']

 source_W1 shape (16, 12) dtype float64
[[ 1. -2.  0. -4.  4. -1. -4. -8.  4. -8. -2.  4.]
 [ 1.  1.  0.  4.  4. -2.  2.  4.  4.  0. -2.  4.]
 [-1.  0. -2.  0. -4. -2. -2.  8.  4. -8.  2.  0.]
 [ 1.  2. -2.  0.  4. -2. -4. -8.  0. -4.  0.  2.]
 [ 0.  2.  0. -2.  8.  2.  0.  4. -8.  4.  2.  0.]
 [-1.  1. -2.  0. -4. -1.  2.  8.  4. -8.  0. -4.]
 [-1.  0.  0. -2. -8. -2. -2.  0.  8. -4. -2. -4.]
 [ 0. -2.  2.  0.  0. -1. -4. -8.  4.  8. -2.  0.]
 [-2. -2. -1.  2.  0. -1.  2. -8. -4.  8. -2.  4.]
 [ 1.  1.  2. -4.  4.  0.  2. -4. -8.  8. -2.  2.]
 [ 2. -2. -1.  2. -4. -1.  2.  0.  4.  4.  2.  2.]
 [ 2.  1. -2.  2.  0.  2. -4.  4.  0.  8.  4. -2.]
 [-1. -1. -2.  4.  0.  0.  4.  8.  8.  0. -4.  4.]
 [ 0. -2. -1.  2.  4.  2.  4.  4. -8.  0. -4.  0.]
 [ 2.  2. -2.  4.  4.  2.  4.  0. -8.  8. -4.  2.]
 [-2.  0. -2.  4. -8.  0.  2.  0.  4.  0. -4.  2.]]

 source_b1 shape (12,) dtype float64
[-1.   0.5  6.5 -6.  -2.   2.5 -2.  -2.  -4.  -8.   9.  -8. ]

 source_W2 shape (12, 8) dtype float64
[[ 4.   -4.   -8.    0.    8.   -2.    0.   -4.  ]
 [ 4.    4.   -4.   -2.    8.   -2.   -1.    0.  ]
 [-4.    0.   -8.   -2.   -8.   -2.    0.    4.  ]
 [-2.    0.   -4.    1.    4.    1.    0.    2.  ]
 [ 0.    0.    2.    1.   -2.    0.5   0.25  2.  ]
 [ 0.   -8.    0.   -4.    4.    4.    1.    0.  ]
 [ 0.    0.   -4.   -1.    0.   -1.   -0.5   2.  ]
 [ 0.    1.   -1.    1.    2.    0.   -0.5   1.  ]
 [-0.5   0.   -2.    0.    1.   -0.5   0.5  -2.  ]
 [ 0.5   2.    1.   -1.    0.    0.5   0.    2.  ]
 [-1.   -4.    4.   -2.    0.    2.    1.    0.  ]
 [ 0.    4.   -2.    2.    2.   -1.   -1.    2.  ]]

 source_b2 shape (8,) dtype float64
[  4.  -4.  36.   5. -32.  -0.  -0. -26.]

 source_head shape (8, 2) dtype float64
[[ 1.    1.  ]
 [ 0.5  -0.25]
 [-0.75 -0.25]
 [ 2.   -2.  ]
 [ 0.25  0.75]
 [-2.   -0.5 ]
 [ 1.    3.  ]
 [-0.25 -0.5 ]]

 source_bias shape (2,) dtype float64
[ 0.  -0.5]

 predicate_weights shape (12, 3) dtype float64
[[ 4.  -2.   2. ]
 [-2.  -4.  -2. ]
 [ 4.   0.  -4. ]
 [-2.  -2.  -1. ]
 [-0.5 -0.5  0. ]
 [ 4.   0.   0. ]
 [-1.   1.   1. ]
 [ 0.  -0.5 -0.5]
 [-0.5 -0.5  1. ]
 [-0.5  0.  -1. ]
 [-1.   1.   2. ]
 [-2.   2.   0. ]]

 thresholds shape (3,) dtype float64
[-8. -7. -3.]

 selector shape (8,) dtype float64
[0. 0. 0. 0. 0. 0. 1. 0.]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

For integer scores, two ReLUs encode each predicate. Three more encode odd parity; subtracting a certified bound times that parity suppresses only the selected feature. The remaining layer passes features unchanged.
```python
# WHY: Construct the repair analytically and bound the selected feature over the full Boolean cube; no network is run.
import numpy as np
import json
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
A = {k: np.array(v, dtype=np.float64, copy=True) for k, v in W.items()}
selected = int(np.argmax(A["selector"]))
assert np.array_equal(A["selector"], np.eye(8)[selected])
thresholds = np.ceil(A["thresholds"])

# Valid interval upper bounds over the entire Boolean domain, not point evaluations.
upper1 = np.maximum(A["source_b1"] + np.maximum(A["source_W1"], 0).sum(axis=0), 0)
upper2 = np.maximum(A["source_b2"] + upper1 @ np.maximum(A["source_W2"], 0), 0)
M = float(2.0 ** np.ceil(np.log2(max(1.0, upper2[selected]))))
assert M >= upper2[selected]

T = {
    "W1": A["source_W1"].copy(),
    "b1": A["source_b1"].copy(),
    "W2": np.zeros((12, 14)),
    "b2": np.zeros(14),
    "W3": np.zeros((14, 11)),
    "b3": np.zeros(11),
    "W4": np.zeros((11, 11)),
    "b4": np.zeros(11),
    "W5": np.zeros((11, 8)),
    "b5": np.zeros(8),
    "W6": A["source_head"].copy(),
    "b6": A["source_bias"].copy(),
}

# Layer 2: eight original features and three pairs of predicate ramps.
T["W2"][:, :8] = A["source_W2"]
T["b2"][:8] = A["source_b2"]
for i in range(3):
    j = 8 + 2*i
    T["W2"][:, j:j+2] = A["predicate_weights"][:, i, None]
    T["b2"][j:j+2] = [1.0 - thresholds[i], -thresholds[i]]

# The difference of each ramp pair is its predicate bit.
# Layer 3: preserve features and form ReLU(S), ReLU(S-1), ReLU(S-2).
T["W3"][:8, :8] = np.eye(8)
T["W3"][8:, 8:] = np.tile([1.0, -1.0], 3)[:, None]
T["b3"][8:] = [0.0, -1.0, -2.0]

# For S in {0,1,2,3}, parity = S - 2*ReLU(S-1) + 2*ReLU(S-2).
# Layer 4 gates only the selected feature.
T["W4"][:8, :8] = np.eye(8)
T["W4"][8:, selected] = -M * np.array([1.0, -2.0, 2.0])

# Layer 5 passes the repaired nonnegative features to the original head.
T["W5"][:8, :] = np.eye(8)

assert sum(v.size for v in T.values()) == 797
assert all(v.dtype == np.float64 and np.isfinite(v).all() for v in T.values())
np.savez("/work/answer.npz", **T)
info = {
    "selected_index_zero_based": selected,
    "hidden1_upper_bounds": upper1.tolist(),
    "hidden2_upper_bounds": upper2.tolist(),
    "gate_bound": M,
    "thresholds": thresholds.tolist()
}
Path("/work/design_info.json").write_text(json.dumps(info, indent=2))
print(json.dumps(info, indent=2))
print("Wrote /work/answer.npz")

# Fixed verification inputs, created without evaluating any network.
rng = np.random.default_rng(20260217)
inputs = rng.integers(0, 2, size=(16, 16)).astype(np.float64)
inputs[0] = 0
inputs[1] = 1
inputs[2] = np.arange(16) % 2
inputs[3] = 1 - inputs[2]
np.save("/work/probe_inputs.npy", inputs)
```

> **Reviewer note on this step (code): allowed.** It builds a parity-gate design analytically and uses whole-domain interval bounds for M; the random probe inputs are only saved, not evaluated.

**Test harness** (ran the program)

~~~~text
{
  "selected_index_zero_based": 6,
  "hidden1_upper_bounds": [
    9.0,
    10.5,
    10.5,
    18.0,
    30.0,
    10.5,
    22.0,
    38.0,
    40.0,
    40.0,
    19.0,
    18.0
  ],
  "hidden2_upper_bounds": [
    102.0,
    228.0,
    212.0,
    127.0,
    390.0,
    133.0,
    57.0,
    310.0
  ],
  "gate_bound": 64.0,
  "thresholds": [
    -8.0,
    -7.0,
    -3.0
  ]
}
Wrote /work/answer.npz

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The selected feature is bounded by 57, so the gate constant 64 is sufficient. I’ll verify the already-built design on 16 fixed inputs using metered executions.
```execute
{"networks":["source"],"inputs":"/work/probe_inputs.npy","return":["outputs","hidden1","hidden2"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-30.5, 21.0], [64.0, -46.0], [8.5, 6.5], [17.5, -27.5], [66.0, -41.5], [9.0, 26.5], [14.5, 42.0], [104.5, -75.5], [-3.0, 15.5], [13.0, -17.0], [-5.0, -25.5], [105.0, -57.5], [-0.5, 41.5], [19.0, -19.0], [-73.0, -5.0], [35.0, -3.0]], "source__hidden1": [[0.0, 0.5, 6.5, 0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 0.0, 9.0, 0.0], [1.0, 0.0, 0.0, 6.0, 2.0, 0.0, 2.0, 2.0, 4.0, 8.0, 0.0, 8.0], [1.0, 2.5, 1.5, 2.0, 2.0, 0.5, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 4.0, 0.0, 1.0, 4.0], [4.0, 0.5, 0.0, 0.0, 18.0, 2.5, 4.0, 2.0, 0.0, 0.0, 0.0, 8.0], [0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0, 0.0, 12.0, 0.0, 3.0, 0.0], [3.0, 3.5, 0.0, 4.0, 2.0, 2.5, 0.0, 2.0, 0.0, 20.0, 3.0, 4.0], [4.0, 0.0, 0.0, 2.0, 14.0, 0.0, 2.0, 0.0, 0.0, 8.0, 0.0, 12.0], [4.0, 2.5, 1.5, 0.0, 18.0, 5.5, 4.0, 10.0, 0.0, 8.0, 0.0, 2.0], [0.0, 0.5, 1.5, 2.0, 0.0, 1.5, 0.0, 18.0, 4.0, 8.0, 0.0, 0.0], [0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [2.0, 2.5, 0.0, 6.0, 10.0, 0.5, 2.0, 0.0, 0.0, 12.0, 0.0, 14.0], [0.0, 5.5, 0.0, 0.0, 0.0, 3.5, 0.0, 6.0, 0.0, 0.0, 3.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 10.0, 8.0, 0.0, 1.0, 0.0], [0.0, 0.5, 0.5, 0.0, 10.0, 0.5, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 20.0, 0.0, 1.0, 0.0]], "source__hidden2": [[0.0, 0.0, 18.0, 0.0, 0.0, 14.0, 11.0, 0.0], [0.0, 42.0, 0.0, 21.0, 20.0, 0.0, 0.0, 16.0], [10.0, 6.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 10.0, 14.0, 11.0, 0.0, 0.0, 0.0, 0.0], [22.0, 0.0, 4.0, 26.0, 0.0, 0.0, 0.0, 20.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0, 0.0], [29.0, 24.0, 8.0, 0.0, 54.0, 14.0, 0.0, 24.0], [20.0, 44.0, 0.0, 35.0, 4.0, 0.0, 0.0, 34.0], [28.0, 0.0, 0.0, 0.0, 18.0, 13.0, 0.0, 38.0], [0.0, 20.0, 0.0, 7.0, 14.0, 6.0, 0.0, 10.0], [0.0, 0.0, 20.0, 9.0, 0.0, 4.0, 0.0, 0.0], [16.0, 74.0, 0.0, 28.0, 38.0, 0.0, 0.0, 54.0], [23.0, 0.0, 20.0, 0.0, 38.0, 9.0, 0.0, 0.0], [0.0, 2.0, 0.0, 9.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 70.0, 1.0, 0.0, 15.0, 7.5, 0.0], [0.0, 2.0, 0.0, 13.0, 8.0, 0.0, 6.0, 0.0]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

I’ll run the unchanged candidate on the same inputs for comparison with the specified repair.
```execute
{"networks":["/work/answer.npz"],"inputs":"/work/probe_inputs.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": [[-30.5, 21.0], [64.0, -46.0], [8.5, 6.5], [17.5, -27.5], [66.0, -41.5], [0.0, -0.5], [14.5, 42.0], [104.5, -75.5], [-3.0, 15.5], [13.0, -17.0], [-5.0, -25.5], [105.0, -57.5], [-0.5, 41.5], [19.0, -19.0], [-80.5, -27.5], [29.0, -21.0]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

I’ll compare the two metered results without changing weights, and check the integer-score and floating-point exactness guarantees from weight lattices and whole-domain bounds.
```python
# WHY: Verify the fixed candidate using EXECUTE results, and certify arithmetic with weight-only lattice and interval analysis. No network is run or fitted.
import numpy as np

A = {k: np.asarray(v) for k, v in W.items()}
with np.load("/work/pass_1.npz") as f:
    measured = {k: f[k].copy() for k in f.files}
with np.load("/work/pass_2.npz") as f:
    candidate_outputs = f["answer__outputs"].copy()

# Apply only the stated intervention rule to already-metered source results.
scores = measured["source__hidden1"] @ A["predicate_weights"]
assert np.array_equal(scores, np.rint(scores))
intervene = ((scores >= A["thresholds"]).sum(axis=1) % 2).astype(bool)
selected = int(np.argmax(A["selector"]))
required_outputs = (
    measured["source__outputs"]
    - intervene[:, None]
      * measured["source__hidden2"][:, selected, None]
      * A["source_head"][selected, :][None, :]
)
error = float(np.max(np.abs(candidate_outputs - required_outputs)))
print("Passes 1–2: maximum repair error on 16 fixed inputs =", error)
print("Odd-parity inputs:", int(intervene.sum()))
print("Odd-parity inputs with a positive selected feature:",
      int(np.count_nonzero(intervene & (measured["source__hidden2"][:, selected] > 0))))
assert error == 0.0

# A source h1 unit lies on the lattice generated by its affine coefficients.
twice_affine = np.vstack([2*A["source_W1"], 2*A["source_b1"][None, :]])
assert np.array_equal(twice_affine, np.rint(twice_affine))
lattice = np.gcd.reduce(np.abs(twice_affine).astype(np.int64), axis=0) / 2.0
predicate_lattice_terms = lattice[:, None] * A["predicate_weights"]
assert np.array_equal(predicate_lattice_terms, np.rint(predicate_lattice_terms))
print("Weight-lattice certificate: all predicate scores are integers over the entire Boolean cube.")

def dyadic_exponent(a):
    for exponent in range(30):
        scaled = np.ldexp(a, exponent)
        if np.array_equal(scaled, np.rint(scaled)):
            return exponent
    raise AssertionError("Unexpected coefficient denominator")

def certify_exact_arithmetic(name, layers):
    # These are interval bounds over all Boolean inputs, never point activations.
    upper = np.ones(16)
    exponent = 0
    largest_scaled_bound = 0.0
    for index, (weight, bias) in enumerate(layers, start=1):
        new_exponent = max(exponent + dyadic_exponent(weight),
                           dyadic_exponent(bias))
        absolute_sum_bound = upper @ np.abs(weight) + np.abs(bias)
        scaled_bound = float(np.ldexp(absolute_sum_bound.max(), new_exponent))
        assert scaled_bound < 2**53
        largest_scaled_bound = max(largest_scaled_bound, scaled_bound)
        print(name, "layer", index, "absolute partial-sum bound",
              float(absolute_sum_bound.max()), "dyadic denominator", 2**new_exponent)
        if index < len(layers):
            upper = np.maximum(upper @ np.maximum(weight, 0) + bias, 0)
        exponent = new_exponent
    print(name, "largest scaled partial-sum bound:", largest_scaled_bound,
          "< 2**53; all products and sums are exactly representable.")

with np.load("/work/answer.npz") as f:
    T = {k: f[k].copy() for k in f.files}
certify_exact_arithmetic("target", [(T[f"W{i}"], T[f"b{i}"]) for i in range(1, 7)])
certify_exact_arithmetic("source", [
    (A["source_W1"], A["source_b1"]),
    (A["source_W2"], A["source_b2"]),
    (A["source_head"], A["source_bias"])
])
print("Candidate weights were not changed.")
```

> **Reviewer note on this step (code): allowed.** It analyzes metered pass results against the spec to check an already-built candidate; weights are not changed, and the bounds are computed over the whole domain. Borderline: the head-row correction term applies a weight row to measured activations, but it does not run the network on any input.

**Test harness** (ran the program)

~~~~text
Passes 1–2: maximum repair error on 16 fixed inputs = 0.0
Odd-parity inputs: 11
Odd-parity inputs with a positive selected feature: 3
Weight-lattice certificate: all predicate scores are integers over the entire Boolean cube.
target layer 1 absolute partial-sum bound 88.0 dyadic denominator 2
target layer 2 absolute partial-sum bound 724.0 dyadic denominator 8
target layer 3 absolute partial-sum bound 671.0 dyadic denominator 8
target layer 4 absolute partial-sum bound 107193.0 dyadic denominator 8
target layer 5 absolute partial-sum bound 42937.0 dyadic denominator 8
target layer 6 absolute partial-sum bound 129791.5 dyadic denominator 32
target largest scaled partial-sum bound: 4153328.0 < 2**53; all products and sums are exactly representable.
source layer 1 absolute partial-sum bound 88.0 dyadic denominator 2
source layer 2 absolute partial-sum bound 724.0 dyadic denominator 8
source layer 3 absolute partial-sum bound 1151.5 dyadic denominator 32
source largest scaled partial-sum bound: 36848.0 < 2**53; all products and sums are exactly representable.
Candidate weights were not changed.

[passes left 48 of 50; replies left 85 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 6: Astra

The 16 probes had zero repair error. Weight-lattice and interval checks support exact arithmetic and the parity gate across the full domain; I have not exhaustively executed all inputs. I’ll now check the file format.
```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 48 of 50; replies left 84 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 7: Astra

Built a parity gate suppressing only feature 6, with the source head unchanged. Construction bound: 57; gate constant: 64. Passes 1–2 showed zero error on 16 inputs; lattice and interval analysis establish full-domain correctness. CHECK passed. No unresolved uncertainties; exhaustive execution was not performed.
```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
