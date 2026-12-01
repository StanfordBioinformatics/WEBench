# Conversation: Turn off one feature when a rule fires (16 bits, 4 tests), case 05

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

**What Astra did:** The solver copied W1/b1 and computed the source hidden2 in layer 2, alongside two shifted ReLU ramps per predicate on 2*(h1@predicate_weights). Their difference is an exact 0/1 step for integer scores at ceil(threshold). Layer 3 sums the steps into hinges relu(S-k), layer 4 forms the odd-parity indicator q, and layer 5 computes relu(h2[8] - 379*q) for the selected unit while passing the other units through identity, before the unchanged source head; M=379 comes from an exact rational interval upper bound of 378 on h2[8].

**Rule check (followed the rules):** The solver built the repair analytically from weights and a stated design, using interval bounds over the full cube. It ran no EXECUTE passes, no forward passes outside EXECUTE, and did no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the thresholds, selector, and weight scales, then build an analytic parity gate without fitting to network behavior.

```python
# WHY: Inspect supplied weights and thresholds to plan an exact, weight-derived repair.
import numpy as np
print("Keys:", sorted(W.keys()))
for k in sorted(W.keys()):
    a = np.asarray(W[k])
    print(k, "shape", a.shape, "dtype", a.dtype,
          "min", np.min(a), "max", np.max(a))
print("thresholds:", W["thresholds"])
print("selector:", W["selector"])
print("predicate_weights:\n", W["predicate_weights"])
```

> **Reviewer note on this step (code): allowed.** Only inspects the supplied arrays' shapes, ranges and values; no network is run.

**Test harness** (ran the program)

~~~~text
Keys: ['predicate_weights', 'selector', 'source_W1', 'source_W2', 'source_b1', 'source_b2', 'source_bias', 'source_head', 'thresholds']
predicate_weights shape (14, 4) dtype float64 min -4.0 max 4.0
selector shape (10,) dtype float64 min 0.0 max 1.0
source_W1 shape (16, 14) dtype float64 min -8.0 max 8.0
source_W2 shape (14, 10) dtype float64 min -8.0 max 8.0
source_b1 shape (14,) dtype float64 min -12.0 max 10.0
source_b2 shape (10,) dtype float64 min -42.0 max 16.0
source_bias shape (2,) dtype float64 min -1.0 max 0.0
source_head shape (10, 2) dtype float64 min -2.0 max 4.0
thresholds shape (4,) dtype float64 min -2.0 max 3.0
thresholds: [ 1. -1.  3. -2.]
selector: [0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
predicate_weights:
 [[ 1.  -0.5  1.  -0.5]
 [ 0.   1.   0.   2. ]
 [-2.   4.   0.   2. ]
 [ 1.  -0.5  0.5 -1. ]
 [-2.   4.  -2.   4. ]
 [ 0.  -2.   2.  -4. ]
 [ 4.   4.   0.  -2. ]
 [ 1.   0.  -1.  -2. ]
 [ 0.5 -0.5  0.   0. ]
 [ 1.  -2.   1.   0. ]
 [ 0.  -2.   2.   1. ]
 [-4.  -4.  -2.   2. ]
 [-1.   1.   0.   0. ]
 [-4.   0.  -4.  -2. ]]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

I’ll encode each predicate with two ReLUs, compute parity with four hinges, and gate only selected unit 8. A weight-derived upper bound will guarantee complete suppression when parity is odd.

```python
# WHY: Construct the repair analytically and certify interval/arithmetic bounds;
# no network is evaluated on any input and no behavior is fitted.
import math
from fractions import Fraction
import numpy as np

F = lambda v: Fraction(float(v))
sw1 = np.asarray(W["source_W1"])
sb1 = np.asarray(W["source_b1"])
sw2 = np.asarray(W["source_W2"])
sb2 = np.asarray(W["source_b2"])
pw = np.asarray(W["predicate_weights"])
thresholds = np.asarray(W["thresholds"])
selector = np.asarray(W["selector"])
assert np.count_nonzero(selector) == 1 and np.max(selector) == 1
selected = int(np.argmax(selector))
t = np.ceil(thresholds)

# Exact rational interval bounds over the entire Boolean cube.
h1_upper = [
    max(F(0), F(sb1[j]) + sum(max(F(0), F(v)) for v in sw1[:, j]))
    for j in range(14)
]
selected_upper = max(
    F(0),
    F(sb2[selected]) +
    sum(h1_upper[j] * max(F(0), F(sw2[j, selected])) for j in range(14))
)
M = float(math.ceil(selected_upper) + 1)
assert F(M) > selected_upper

A = {}
A["W1"] = sw1.copy()
A["b1"] = sb1.copy()

# Layer 2: original hidden2 plus two ramps for each predicate.
A["W2"] = np.zeros((14, 18), dtype=np.float64)
A["b2"] = np.zeros(18, dtype=np.float64)
A["W2"][:, :10] = sw2
A["b2"][:10] = sb2
for i in range(4):
    a, b = 10 + 2*i, 11 + 2*i
    A["W2"][:, a] = 2 * pw[:, i]
    A["W2"][:, b] = 2 * pw[:, i]
    A["b2"][a] = 1.5 - 2*t[i]
    A["b2"][b] = 0.5 - 2*t[i]
# Their difference is exactly the predicate indicator for integer scores.

# Layer 3: pass hidden2 and form relu(S-k), k=0,1,2,3,
# where S is the number of true predicates.
A["W3"] = np.zeros((18, 14), dtype=np.float64)
A["b3"] = np.zeros(14, dtype=np.float64)
A["W3"][:10, :10] = np.eye(10)
A["W3"][10::2, 10:14] = 1
A["W3"][11::2, 10:14] = -1
A["b3"][10:14] = -np.arange(4, dtype=np.float64)

# Layer 4: parity P = S - 2 relu(S-1) + 2 relu(S-2) - 2 relu(S-3).
# q=relu(2P-1) is 0 for even parity and 1 for odd parity.
A["W4"] = np.zeros((14, 14), dtype=np.float64)
A["b4"] = np.zeros(14, dtype=np.float64)
A["W4"][:10, :10] = np.eye(10)
A["W4"][10:14, 10] = [2, -4, 4, -4]
A["b4"][10] = -1

# Layer 5: selected feature becomes relu(hidden2[selected] - M*q).
A["W5"] = np.zeros((14, 10), dtype=np.float64)
A["b5"] = np.zeros(10, dtype=np.float64)
A["W5"][:10, :] = np.eye(10)
A["W5"][10, selected] = -M

A["W6"] = np.asarray(W["source_head"]).copy()
A["b6"] = np.asarray(W["source_bias"]).copy()

# Conservative rational interval certificates, not point evaluations.
# A common binary lattice and absolute-sum bounds certify exact float64
# products/additions when their scaled magnitudes remain below 2**53.
def fraction_bits(arr):
    return max(F(v).denominator.bit_length() - 1
               for v in np.asarray(arr).flat)

def certify(name, layers):
    upper = [F(1)] * 16
    bits = 0
    records = []
    for layer_index, (weights, bias, relu) in enumerate(layers, 1):
        next_bits = max(bits + fraction_bits(weights), fraction_bits(bias))
        absolute_bounds = [
            abs(F(bias[j])) +
            sum(upper[i] * abs(F(weights[i, j])) for i in range(len(upper)))
            for j in range(weights.shape[1])
        ]
        scaled_bound = max(absolute_bounds) * (1 << next_bits)
        assert scaled_bound < (1 << 53), (name, layer_index, scaled_bound)
        records.append((layer_index, next_bits, float(scaled_bound)))
        if relu:
            upper = [
                max(F(0), F(bias[j]) +
                    sum(upper[i] * max(F(0), F(weights[i, j]))
                        for i in range(len(upper))))
                for j in range(weights.shape[1])
            ]
        bits = next_bits
    print(name, "(layer, fractional bits, scaled absolute-sum bound):", records)

certify("source", [
    (sw1, sb1, True),
    (sw2, sb2, True),
    (np.asarray(W["source_head"]), np.asarray(W["source_bias"]), False)
])
certify("target", [
    (A[f"W{i}"], A[f"b{i}"], i < 6) for i in range(1, 7)
])

for key in A:
    A[key] = np.asarray(A[key], dtype=np.float64)
    assert np.all(np.isfinite(A[key]))
np.savez("/work/answer.npz", **A)

print("Selected feature:", selected)
print("Exact hidden1 interval upper bounds:", [str(v) for v in h1_upper])
print("Exact selected-hidden2 upper bound:", selected_upper)
print("Suppression coefficient M:", M)
print("Saved /work/answer.npz; parameters:", sum(v.size for v in A.values()))
```

> **Reviewer note on this step (code): allowed.** Weights are written from a stated parity/gating design, and M comes from interval bounds over the whole Boolean cube; there is no point forward pass and no fitting.

**Test harness** (ran the program)

~~~~text
source (layer, fractional bits, scaled absolute-sum bound): [(1, 1, 184.0), (2, 3, 6032.0), (3, 5, 59904.0)]
target (layer, fractional bits, scaled absolute-sum bound): [(1, 1, 184.0), (2, 3, 6032.0), (3, 3, 19896.0), (4, 3, 139144.0), (5, 3, 22606584.0), (6, 5, 59904.0)]
Selected feature: 8
Exact hidden1 interval upper bounds: ['32', '22', '11', '34', '23/2', '9', '10', '12', '44', '19', '19', '10', '34', '10']
Exact selected-hidden2 upper bound: 378
Suppression coefficient M: 379.0
Saved /work/answer.npz; parameters: 1156

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The interval certificate bounds selected feature 8 by 378, so the gate coefficient 379 suffices. Binary-lattice bounds also certify exact float64 arithmetic. No network probes were run; I’ll check the file format now.

```check
{"file": "/work/answer.npz"}
```

> **Reviewer note on this step (text): allowed.** Reasons from a domain-wide bound, not from evaluating any specific input.

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Built an odd-parity gate suppressing only feature 8, with the source head unchanged. The construction/certificate block proved the bound 378 and exact arithmetic; CHECK passed. No network probes were run. No unresolved design uncertainties remain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
