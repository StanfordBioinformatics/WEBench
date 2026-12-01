# Conversation: Turn off one feature when a rule fires (16 bits, 3 tests), case 01

| | |
|---|---|
| Task | [Turn off one feature when a rule fires](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 0 of 50 |
| Thinking time | 3 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver copied source layer 1 and placed source W2/b2 in the first 8 units of layer 2. It added two shifted ReLU ramps per predicate (score−ceil(t)+1 and score−ceil(t)), so each difference is an exact 0/1 predicate bit at layer 3. Layer 4 computed k, ReLU(k−1) and ReLU(k−2), and layer 5 subtracted M·(k−2ReLU(k−1)+2ReLU(k−2)) from feature 5 before a ReLU, with M=128 above the interval bound 68.5; the source head was copied unchanged.

**Rule check (followed the rules):** The solver built the repair analytically and used only whole-domain interval bounds. It ran no forward pass on any specific input and did no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights, then construct integer-score predicate gates, an odd-parity gate, and a bounded suppression gate for the selected feature.

```python
# WHY: Inspect supplied weights and shapes without evaluating any network.
import numpy as np
print("Available arrays:", sorted(W.keys()))
for name in ("source_W1", "source_b1", "source_W2", "source_b2",
             "source_head", "source_bias", "predicate_weights", "thresholds", "selector"):
    a = np.asarray(W[name])
    print(f"\n{name}: shape={a.shape}, dtype={a.dtype}")
    print(a)
```

> **Reviewer note on this step (code): allowed.** This block only prints the supplied arrays and runs no network.

**Test harness** (ran the program)

~~~~text
Available arrays: ['predicate_weights', 'selector', 'source_W1', 'source_W2', 'source_b1', 'source_b2', 'source_bias', 'source_head', 'thresholds']

source_W1: shape=(16, 12), dtype=float64
[[ 2.  0.  0.  2.  0. -4.  4. -4.  2.  2.  0.  1.]
 [-2.  4.  2.  2. -2.  0.  2. -4.  2.  0.  0. -1.]
 [-2.  0.  0.  4.  2. -4. -4. -8.  1. -4.  4. -1.]
 [-2.  8. -4. -2.  1. -8.  0.  0. -2.  4.  8.  0.]
 [ 1.  4.  4.  2.  1. -8.  2.  8.  2. -4.  0.  2.]
 [-2.  4.  0. -4.  0.  4. -4. -8.  1. -2.  4.  2.]
 [ 0. -4.  0.  0. -2. -8.  2. -8.  0.  2. -8. -1.]
 [-2.  0.  0.  0.  1.  4. -2.  8. -1. -2.  4. -1.]
 [ 0.  0.  4.  4. -2. -8. -4.  8. -1. -4.  8.  2.]
 [ 1. -8. -2. -2.  2. -8. -2. -4. -2. -2. -8.  2.]
 [-2.  0.  0.  4.  1.  8. -2.  8.  0.  0.  0.  1.]
 [ 2.  4.  4. -4. -1. -8. -4.  0. -1.  0. -4.  1.]
 [ 1. -4. -4.  0.  2.  4. -2.  8. -1.  4.  8.  1.]
 [-1.  0. -2.  0.  0.  0. -2.  0.  0.  4. -8.  2.]
 [-1. -4. -2.  2.  1.  8. -4. -4.  0. -4. -4.  0.]
 [-2.  8.  0. -2. -2. -4.  2.  8. -1. -2. -8.  2.]]

source_b1: shape=(12,), dtype=float64
[ 4.5 -6.  -0.  -3.  -1.  16.   9.  -4.   0.5  4.   2.  -6. ]

source_W2: shape=(12, 8), dtype=float64
[[-2.   -1.    1.   -1.    2.    1.    0.    0.  ]
 [-0.25  0.    0.25  0.25 -0.25  0.    2.   -0.5 ]
 [ 0.    0.   -0.5   0.5  -1.   -0.5  -2.   -1.  ]
 [ 1.    1.    0.5  -1.   -1.   -1.   -4.    2.  ]
 [ 1.   -2.    1.   -2.    0.    0.    8.   -2.  ]
 [ 0.25 -0.5   0.25  0.25  0.25  0.25 -2.   -1.  ]
 [-1.    0.5   0.5  -1.   -0.5   0.5   2.   -2.  ]
 [ 0.25  0.25  0.5   0.   -0.5   0.5   1.    0.5 ]
 [ 2.   -1.    0.   -1.    1.    2.    0.    4.  ]
 [-1.   -1.    0.    0.    1.   -0.5   2.   -1.  ]
 [ 0.    0.    0.   -0.5   0.    0.   -1.    0.  ]
 [-1.    1.   -2.    1.   -1.    0.   -8.    2.  ]]

source_b2: shape=(8,), dtype=float64
[ 1.   3.  -6.   6.5  2.  -3.5  6.   5. ]

source_head: shape=(8, 2), dtype=float64
[[ 4.   -2.  ]
 [ 0.    4.  ]
 [-3.   -4.  ]
 [-1.   -2.  ]
 [-2.    1.  ]
 [-2.   -3.  ]
 [-0.75 -0.75]
 [ 1.5   1.  ]]

source_bias: shape=(2,), dtype=float64
[0.5 1.5]

predicate_weights: shape=(12, 3), dtype=float64
[[-2.  -4.   4. ]
 [ 0.5  0.5 -0.5]
 [-2.   2.   1. ]
 [ 2.  -2.   0. ]
 [ 2.   4.  -2. ]
 [ 0.   1.   1. ]
 [ 1.   0.  -1. ]
 [ 0.5 -0.5 -1. ]
 [ 2.   0.  -2. ]
 [-2.   1.   2. ]
 [ 0.5  1.  -1. ]
 [ 2.   2.   0. ]]

thresholds: shape=(3,), dtype=float64
[ 8. 12. -1.]

selector: shape=(8,), dtype=float64
[0. 0. 0. 0. 0. 1. 0. 0.]

[passes left 50 of 50; replies left 89 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 2: Astra

The predicates can be represented exactly as  
\(p_i=\operatorname{ReLU}(s_i-t_i+1)-\operatorname{ReLU}(s_i-t_i)\).
For \(k=p_1+p_2+p_3\), odd parity is \(k-2\operatorname{ReLU}(k-1)+2\operatorname{ReLU}(k-2)\). I’ll preserve all source features and gate only feature 5 (zero-based).

```python
# WHY: Construct the repair analytically and bound the suppression constant
# over the entire Boolean cube, without evaluating any network.
import numpy as np

A = {name: np.asarray(value, dtype=np.float64) for name, value in W.items()}
selector = A["selector"]
assert np.count_nonzero(selector) == 1
j = int(np.argmax(selector))
assert selector[j] == 1.0

# Interval bounds: x lies in [0,1]^16, and ReLU outputs are nonnegative.
u1 = np.maximum(A["source_b1"] + np.maximum(A["source_W1"], 0).sum(axis=0), 0)
u2 = np.maximum(A["source_b2"] + u1 @ np.maximum(A["source_W2"], 0), 0)
M = float(2 ** int(np.ceil(np.log2(max(1.0, float(u2[j]) + 1.0)))))
assert M > u2[j]

T = {
    "W1": A["source_W1"].copy(),
    "b1": A["source_b1"].copy(),
    "W2": np.zeros((12, 14), dtype=np.float64),
    "b2": np.zeros(14, dtype=np.float64),
    "W3": np.zeros((14, 11), dtype=np.float64),
    "b3": np.zeros(11, dtype=np.float64),
    "W4": np.zeros((11, 11), dtype=np.float64),
    "b4": np.zeros(11, dtype=np.float64),
    "W5": np.zeros((11, 8), dtype=np.float64),
    "b5": np.zeros(8, dtype=np.float64),
    "W6": A["source_head"].copy(),
    "b6": A["source_bias"].copy(),
}

# Layer 2: eight source h2 features and two ramps per predicate.
T["W2"][:, :8] = A["source_W2"]
T["b2"][:8] = A["source_b2"]
cutoffs = np.ceil(A["thresholds"])
for i in range(3):
    a, b = 8 + 2*i, 9 + 2*i
    T["W2"][:, a] = A["predicate_weights"][:, i]
    T["W2"][:, b] = A["predicate_weights"][:, i]
    T["b2"][a] = 1.0 - cutoffs[i]
    T["b2"][b] = -cutoffs[i]

# Layer 3: eight source features and three exact predicate bits.
T["W3"][:8, :8] = np.eye(8)
for i in range(3):
    T["W3"][8 + 2*i, 8 + i] = 1.0
    T["W3"][9 + 2*i, 8 + i] = -1.0

# Layer 4: eight source features and k, ReLU(k-1), ReLU(k-2).
T["W4"][:8, :8] = np.eye(8)
T["W4"][8:11, 8:11] = 1.0
T["b4"][8:11] = [0.0, -1.0, -2.0]

# Layer 5: preserve seven features; suppress the selected one iff parity is odd.
T["W5"][:8, :] = np.eye(8)
T["W5"][8:11, j] = [-M, 2*M, -2*M]

expected_shapes = {
    "W1": (16,12), "b1": (12,), "W2": (12,14), "b2": (14,),
    "W3": (14,11), "b3": (11,), "W4": (11,11), "b4": (11,),
    "W5": (11,8), "b5": (8,), "W6": (8,2), "b6": (2,)
}
assert set(T) == set(expected_shapes)
for name, shape in expected_shapes.items():
    assert T[name].shape == shape
    assert T[name].dtype == np.float64
    assert np.isfinite(T[name]).all()

np.savez("/work/answer.npz", **T)
print("Selected feature (zero-based):", j)
print("First-layer interval upper bounds:", u1)
print("Second-layer interval upper bounds:", u2)
print("Suppression constant:", M)
print("Parameters:", sum(a.size for a in T.values()))
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (text): allowed.** These are symbolic gate identities over integer scores, not evaluations at a specific input.

> **Reviewer note on this step (code): allowed.** The interval upper bounds cover the whole [0,1]^16 box, and the weights are written analytically with no fitting.

**Test harness** (ran the program)

~~~~text
Selected feature (zero-based): 5
First-layer interval upper bounds: [11.5 26.  14.  17.  10.  44.  21.  44.   8.5 20.  38.  10. ]
Second-layer interval upper bounds: [ 67.   51.5  74.   41.   64.5  68.5 264.  115. ]
Suppression constant: 128.0
Parameters: 797
Saved /work/answer.npz

[passes left 50 of 50; replies left 88 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 3: Astra

The interval calculation gives \(h2[5]\le68.5\), so \(M=128\) safely suppresses it. I’ll also certify that all arithmetic remains exactly representable in float64 using weight-derived bounds—not input evaluations.

```python
# WHY: Certify exact dyadic arithmetic using whole-domain magnitude bounds.
# These are interval bounds, not network evaluations at particular inputs.
import numpy as np

T = dict(np.load("/work/answer.npz"))
source_layers = [
    (np.asarray(W["source_W1"]), np.asarray(W["source_b1"])),
    (np.asarray(W["source_W2"]), np.asarray(W["source_b2"])),
    (np.asarray(W["source_head"]), np.asarray(W["source_bias"])),
]
target_layers = [(T[f"W{i}"], T[f"b{i}"]) for i in range(1, 7)]

for name, layers in [("source", source_layers), ("target", target_layers)]:
    magnitude_bound = np.ones(16, dtype=np.float64)  # Entire Boolean input box.
    for depth, (weights, bias) in enumerate(layers, 1):
        # Every parameter is a multiple of 1/4.
        assert np.array_equal(weights * 4, np.rint(weights * 4))
        assert np.array_equal(bias * 4, np.rint(bias * 4))
        # Bound every product, partial sum, and resulting activation in magnitude.
        magnitude_bound = magnitude_bound @ np.abs(weights) + np.abs(bias)
        numerator_bound = float(np.max(magnitude_bound)) * (4 ** depth)
        # At depth d, all arithmetic lies on the lattice 4**(-d).
        assert numerator_bound < 2**53
        print(name, "layer", depth,
              "absolute-term bound", float(np.max(magnitude_bound)),
              "lattice numerator bound", numerator_bound)

assert np.array_equal(T["W1"], W["source_W1"])
assert np.array_equal(T["b1"], W["source_b1"])
assert np.array_equal(T["W2"][:, :8], W["source_W2"])
assert np.array_equal(T["b2"][:8], W["source_b2"])
assert np.array_equal(T["W6"], W["source_head"])
assert np.array_equal(T["b6"], W["source_bias"])
print("Exact-arithmetic and source-copy certificates passed.")
```

> **Reviewer note on this step (code): allowed.** This propagates magnitude bounds through absolute weights over the whole domain, not a forward pass on an input.

**Test harness** (ran the program)

~~~~text
source layer 1 absolute-term bound 104.0 lattice numerator bound 416.0
source layer 2 absolute-term bound 1270.0 lattice numerator bound 20320.0
source layer 3 absolute-term bound 6044.0 lattice numerator bound 386816.0
target layer 1 absolute-term bound 104.0 lattice numerator bound 416.0
target layer 2 absolute-term bound 1270.0 lattice numerator bound 20320.0
target layer 3 absolute-term bound 1377.0 lattice numerator bound 88128.0
target layer 4 absolute-term bound 3845.0 lattice numerator bound 984320.0
target layer 5 absolute-term bound 2460524.5 lattice numerator bound 2519577088.0
target layer 6 absolute-term bound 7386908.0 lattice numerator bound 30256775168.0
Exact-arithmetic and source-copy certificates passed.

[passes left 50 of 50; replies left 87 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 4: Astra

The certificates passed: the source layers and head are copied exactly, and the arithmetic bounds stay within float64’s exact dyadic range. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 5: Astra

Built exact predicate/parity gates that suppress only feature 5. The construction block bounded it by 68.5, so \(M=128\) suffices. Arithmetic certification and format CHECK passed. No network probes were run; no unresolved uncertainties.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
