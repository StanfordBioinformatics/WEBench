# Conversation: Turn off one feature when a rule fires (16 bits, 6 tests), case 04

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

**What Astra did:** The solver copied source W1/b1. In layer 2 it kept the original h2 next to paired hinges ReLU(s-t+1) and ReLU(s-t) on each integer predicate score s = h1@predicate_weights; layer 3 differences them into exact 0/1 predicate bits while passing h2 through the identity. Layer 4 builds ReLU(S-k) for k=0..5 from the bit count S, and layer 5 forms the odd parity [1,-2,2,-2,2,-2]·hinges, subtracts M=512 times it only from selected feature 5 (bounded by interval analysis at 396) inside a ReLU, and keeps the source head.

**Rule check (followed the rules):** The solver built the repair analytically from a stated design with domain-wide interval bounds, ran it only through EXECUTE, and compared the metered pass results. No execution outside EXECUTE, fitting, or search occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights and thresholds, then build the predicate logic and suppression gate analytically, without fitting.
```python
# WHY: Inspect supplied weights and metadata to design an exact Boolean-domain repair.
import numpy as np
from pathlib import Path

print("Available arrays:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype,
          "min", np.min(a), "max", np.max(a))
print("thresholds:", W["thresholds"])
print("selector:", W["selector"])
print("source_b1:", W["source_b1"])
print("source_b2:", W["source_b2"])
print("predicate_weights:\n", W["predicate_weights"])
np.savez("/work/supplied_weights.npz", **{name: np.asarray(W[name]) for name in W})
```

> **Reviewer note on this step (code): allowed.** Only prints and saves the supplied arrays; it runs no network.

**Test harness** (ran the program)

~~~~text
Available arrays: ['source_W1', 'source_b1', 'source_W2', 'source_b2', 'source_head', 'source_bias', 'predicate_weights', 'thresholds', 'selector']
source_W1 shape (16, 20) dtype float64 min -8.0 max 8.0
source_b1 shape (20,) dtype float64 min -12.0 max 14.0
source_W2 shape (20, 14) dtype float64 min -8.0 max 8.0
source_b2 shape (14,) dtype float64 min -26.0 max 74.0
source_head shape (14, 2) dtype float64 min -3.0 max 4.0
source_bias shape (2,) dtype float64 min -1.5 max 1.0
predicate_weights shape (20, 6) dtype float64 min -4.0 max 4.0
thresholds shape (6,) dtype float64 min -10.0 max 17.0
selector shape (14,) dtype float64 min 0.0 max 1.0
thresholds: [  1.   0. -10.  15.  -5.  17.]
selector: [0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
source_b1: [  6.  -12.    1.5  -5.   -5.   -0.    1.5  -5.    3.    6.   14.    1.
   3.5  -2.    0.5   6.   -1.5  10.   -8.   -2.5]
source_b2: [-14.   -8.   -5.    4.   -8.   10.   74.  -19.    4.   -2.  -18.   -4.5
  54.  -26. ]
predicate_weights:
 [[ 2.   4.  -4.   4.   2.   4. ]
 [ 0.   0.   0.5  1.  -0.5  1. ]
 [-2.   4.  -4.   2.   2.   0. ]
 [ 2.   1.   0.  -1.  -2.   2. ]
 [ 2.  -2.   0.   1.   1.   1. ]
 [ 1.   0.  -1.  -2.  -1.   2. ]
 [ 2.   4.  -4.   2.  -4.   4. ]
 [ 2.  -2.   4.   0.   4.  -4. ]
 [ 0.   2.  -4.   4.   0.   4. ]
 [-0.5 -1.  -1.  -0.5  0.5  1. ]
 [-1.   0.   0.5 -1.  -0.5  0. ]
 [ 2.  -2.  -1.   2.   0.   1. ]
 [-2.   0.   4.   4.  -4.   2. ]
 [-2.   2.   2.  -2.   1.  -1. ]
 [ 2.   4.   0.   4.  -2.   0. ]
 [ 2.   4.   2.  -4.  -4.  -4. ]
 [-4.  -4.  -4.  -4.   2.  -4. ]
 [-1.   0.  -1.   1.   0.5  0. ]
 [ 2.  -2.   1.   2.  -2.   0. ]
 [-4.  -4.   4.  -2.   2.  -4. ]]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The widths fit a direct construction: 12 hinge units encode six predicates, six more compute odd parity, and the last hidden layer gates only the selected feature. I’ll bound that feature over the whole Boolean cube to choose a safe suppression constant.
```python
# WHY: Construct the repair analytically from the supplied weights and certify
# domain-wide bounds; no network is evaluated on any particular input.
import numpy as np
import json

with np.load("/work/supplied_weights.npz") as z:
    a = {k: z[k] for k in z.files}

sW1, sb1 = a["source_W1"], a["source_b1"]
sW2, sb2 = a["source_W2"], a["source_b2"]
P, thresholds = a["predicate_weights"], a["thresholds"]
selector = a["selector"]
assert np.count_nonzero(selector) == 1 and np.max(selector) == 1
j = int(np.argmax(selector))
assert np.all(thresholds == np.floor(thresholds))

# Interval upper bounds valid for all x in [0,1]^16.
u1 = np.maximum(sb1 + np.maximum(sW1, 0).sum(axis=0), 0)
U = float(max(0.0, sb2[j] + u1 @ np.maximum(sW2[:, j], 0)))
M = float(1 << (max(1, int(np.ceil(U))) - 1).bit_length())
assert M >= U

t = {}
t["W1"], t["b1"] = sW1.copy(), sb1.copy()

# Layer 2: original h2 and two hinge functions for each integer score.
t["W2"] = np.zeros((20, 26), dtype=np.float64)
t["b2"] = np.zeros(26, dtype=np.float64)
t["W2"][:, :14] = sW2
t["b2"][:14] = sb2
for i in range(6):
    p, q = 14 + 2*i, 15 + 2*i
    t["W2"][:, p] = P[:, i]
    t["W2"][:, q] = P[:, i]
    t["b2"][p] = 1.0 - thresholds[i]
    t["b2"][q] = -thresholds[i]

# Layer 3: preserve h2 and obtain exact predicate bits.
t["W3"] = np.zeros((26, 20), dtype=np.float64)
t["b3"] = np.zeros(20, dtype=np.float64)
t["W3"][:14, :14] = np.eye(14)
for i in range(6):
    t["W3"][14 + 2*i, 14 + i] = 1.0
    t["W3"][15 + 2*i, 14 + i] = -1.0

# Layer 4: preserve h2 and compute ReLU(S-k), k=0,...,5,
# where S is the number of true predicates.
t["W4"] = np.zeros((20, 20), dtype=np.float64)
t["b4"] = np.zeros(20, dtype=np.float64)
t["W4"][:14, :14] = np.eye(14)
t["W4"][14:, 14:] = 1.0
t["b4"][14:] = -np.arange(6, dtype=np.float64)

# Layer 5: odd parity is [1,-2,2,-2,2,-2] times the six hinges.
# Only selected feature j receives the subtraction M*parity.
parity_coefficients = np.array([1, -2, 2, -2, 2, -2], dtype=np.float64)
t["W5"] = np.zeros((20, 14), dtype=np.float64)
t["b5"] = np.zeros(14, dtype=np.float64)
t["W5"][:14, :] = np.eye(14)
t["W5"][14:, j] = -M * parity_coefficients
t["W6"], t["b6"] = a["source_head"].copy(), a["source_bias"].copy()

# Conservative dyadic-grid/absolute-magnitude certificate. If each bounded
# dot product has fewer than 53 significant binary digits on its grid,
# its products and every possible partial sum are exactly representable.
def grid_exponent(arr):
    return max(float(v).as_integer_ratio()[1].bit_length() - 1
               for v in np.asarray(arr).flat)

def arithmetic_certificate(layers):
    bound = np.ones(16, dtype=np.float64)
    exponent = 0
    result = []
    for k, (mat, bias) in enumerate(layers, 1):
        exponent = max(exponent + grid_exponent(mat), grid_exponent(bias))
        bound = bound @ np.abs(mat) + np.abs(bias)
        scaled_bound = float(np.max(bound) * (2.0 ** exponent))
        assert scaled_bound < 2.0**53
        result.append({"layer": k, "grid_exponent": exponent,
                       "max_abs_bound": float(np.max(bound)),
                       "scaled_bound": scaled_bound})
    return result

source_cert = arithmetic_certificate([
    (sW1, sb1), (sW2, sb2), (a["source_head"], a["source_bias"])
])
target_cert = arithmetic_certificate([
    (t[f"W{k}"], t[f"b{k}"]) for k in range(1, 7)
])

np.savez("/work/answer.npz", **t)
metadata = {
    "selected_index_zero_based": j,
    "selected_activation_upper_bound": U,
    "suppression_constant": M,
    "source_arithmetic_certificate": source_cert,
    "target_arithmetic_certificate": target_cert,
}
with open("/work/design_certificate.json", "w") as f:
    json.dump(metadata, f, indent=2)
print(json.dumps(metadata, indent=2))

# Prepare probes without evaluating a network.
rng = np.random.default_rng(137)
inputs = np.vstack([
    np.zeros((1, 16)),
    np.ones((1, 16)),
    np.eye(16)[:2],
    rng.integers(0, 2, size=(4, 16)),
]).astype(np.float64)
np.save("/work/probes.npy", inputs)
print("Saved /work/answer.npz and eight probe inputs.")
```

> **Reviewer note on this step (code): allowed.** Weights are written from a stated hinge/parity design, with domain-wide interval and magnitude bounds; the probe inputs are generated but no network is evaluated on them.

**Test harness** (ran the program)

~~~~text
{
  "selected_index_zero_based": 5,
  "selected_activation_upper_bound": 396.0,
  "suppression_constant": 512.0,
  "source_arithmetic_certificate": [
    {
      "layer": 1,
      "grid_exponent": 1,
      "max_abs_bound": 92.0,
      "scaled_bound": 184.0
    },
    {
      "layer": 2,
      "grid_exponent": 3,
      "max_abs_bound": 2208.0,
      "scaled_bound": 17664.0
    },
    {
      "layer": 3,
      "grid_exponent": 5,
      "max_abs_bound": 15152.0,
      "scaled_bound": 484864.0
    }
  ],
  "target_arithmetic_certificate": [
    {
      "layer": 1,
      "grid_exponent": 1,
      "max_abs_bound": 92.0,
      "scaled_bound": 184.0
    },
    {
      "layer": 2,
      "grid_exponent": 3,
      "max_abs_bound": 2208.0,
      "scaled_bound": 17664.0
    },
    {
      "layer": 3,
      "grid_exponent": 3,
      "max_abs_bound": 2709.0,
      "scaled_bound": 21672.0
    },
    {
      "layer": 4,
      "grid_exponent": 3,
      "max_abs_bound": 13947.0,
      "scaled_bound": 111576.0
    },
    {
      "layer": 5,
      "grid_exponent": 3,
      "max_abs_bound": 78538756.0,
      "scaled_bound": 628310048.0
    },
    {
      "layer": 6,
      "grid_exponent": 5,
      "max_abs_bound": 78551266.0,
      "scaled_bound": 2513640512.0
    }
  ]
}
Saved /work/answer.npz and eight probe inputs.

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

The selected feature is bounded by 396, so a gate strength of 512 is sufficient. The dyadic arithmetic bounds also certify exact representability. I’ll now probe the source through EXECUTE.
```execute
{"networks":["source"],"inputs":"/work/probes.npy","return":["outputs","hidden1","hidden2"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 1 networks = 8 samples.
{"source__outputs": [[22.0, 76.0], [154.5, 94.5], [11.5, 113.0], [108.5, 131.0], [51.0, 116.5], [82.0, -46.0], [75.5, 11.5], [-35.0, 9.0]], "source__hidden1": [[6.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.5, 0.0, 3.0, 6.0, 14.0, 1.0, 3.5, 0.0, 0.5, 6.0, 0.0, 10.0, 0.0, 0.0], [0.0, 12.0, 0.0, 5.0, 5.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.5, 0.0, 8.0, 2.5], [6.0, 0.0, 0.5, 0.0, 0.0, 4.0, 2.5, 0.0, 3.0, 10.0, 6.0, 1.0, 4.5, 0.0, 0.0, 6.0, 0.5, 2.0, 0.0, 0.0], [4.0, 0.0, 3.5, 0.0, 0.0, 2.0, 0.0, 0.0, 4.0, 0.0, 18.0, 0.0, 3.5, 0.0, 0.5, 8.0, 0.0, 6.0, 0.0, 0.0], [0.0, 0.0, 0.5, 0.0, 7.0, 0.0, 0.0, 3.0, 3.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 14.0, 0.0, 0.0], [2.0, 24.0, 1.5, 1.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.5], [0.0, 8.0, 0.5, 5.0, 0.0, 2.0, 0.0, 5.0, 4.0, 0.0, 14.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 4.5], [0.0, 8.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 14.0, 0.0, 1.0, 0.0, 2.0, 2.5, 0.0, 0.0, 10.0, 0.0, 2.5]], "source__hidden2": [[29.0, 16.0, 18.5, 0.0, 2.5, 32.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0], [7.0, 16.0, 0.0, 32.0, 13.0, 2.0, 0.0, 16.0, 0.0, 0.0, 70.0, 0.0, 0.0, 10.0], [21.0, 42.0, 12.0, 0.0, 3.5, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0], [43.0, 16.0, 17.0, 0.0, 11.5, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0], [28.0, 6.0, 2.0, 0.0, 10.0, 0.0, 0.0, 0.0, 21.5, 3.0, 0.0, 7.5, 0.0, 4.0], [0.0, 9.0, 0.0, 0.0, 6.5, 0.0, 0.0, 11.0, 3.5, 0.0, 4.0, 0.0, 28.0, 52.0], [13.0, 0.0, 2.5, 14.0, 9.0, 30.0, 12.0, 34.0, 0.0, 0.0, 34.0, 0.0, 0.0, 18.0], [0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 18.0, 0.0, 11.0, 13.0, 0.0, 0.0, 38.0, 0.0]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

I’ll run the constructed target on the same eight inputs, then compare it with the repair defined from the source probe.
```execute
{"networks":["/work/answer.npz"],"inputs":"/work/probes.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 1 networks = 8 samples.
{"answer__outputs": [[54.0, 76.0], [156.5, 94.5], [11.5, 113.0], [118.5, 131.0], [51.0, 116.5], [82.0, -46.0], [75.5, 11.5], [-35.0, 9.0]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 5: Astra

I’ll compare the two EXECUTE results against the required suppression rule. The weights will remain unchanged.
```python
# WHY: Compare already-metered outputs with the task's intervention rule using
# the already-metered source activations; this does not fit or change weights.
import numpy as np
import json

with np.load("/work/supplied_weights.npz") as z:
    a = {k: z[k] for k in z.files}
with np.load("/work/pass_1.npz") as z:
    source = {k: z[k] for k in z.files}
with np.load("/work/pass_2.npz") as z:
    target = {k: z[k] for k in z.files}

scores = source["source__hidden1"] @ a["predicate_weights"]
bits = scores >= a["thresholds"]
odd = (bits.sum(axis=1) % 2).astype(bool)
j = int(np.argmax(a["selector"]))
correction = (odd * source["source__hidden2"][:, j])[:, None] * a["source_head"][j]
expected = source["source__outputs"] - correction
actual = target["answer__outputs"]
error = float(np.max(np.abs(actual - expected)))
assert error == 0.0

report = {
    "passes": [1, 2],
    "probe_count": len(odd),
    "odd_parity": odd.tolist(),
    "intervention_probe_count": int(odd.sum()),
    "preservation_probe_count": int((~odd).sum()),
    "nonzero_suppressions": int(np.count_nonzero(odd * source["source__hidden2"][:, j])),
    "maximum_absolute_error": error,
    "full_domain_execution_performed": False
}
print(json.dumps(report, indent=2))
with open("/work/probe_report.json", "w") as f:
    json.dump(report, f, indent=2)
```

> **Reviewer note on this step (code): allowed.** Compares outputs already metered in passes 1-2 against the task's rule; nothing is propagated through network layers and no weights are changed.

**Test harness** (ran the program)

~~~~text
{
  "passes": [
    1,
    2
  ],
  "probe_count": 8,
  "odd_parity": [
    true,
    true,
    false,
    true,
    true,
    false,
    false,
    false
  ],
  "intervention_probe_count": 4,
  "preservation_probe_count": 4,
  "nonzero_suppressions": 3,
  "maximum_absolute_error": 0.0,
  "full_domain_execution_performed": false
}

[passes left 48 of 50; replies left 85 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 6: Astra

All eight probes matched exactly: four intervention cases and four preservation cases. I’ll check the submission format.
```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 48 of 50; replies left 84 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 7: Astra

Built predicate/parity hinges that suppress only selected feature 5, using gate strength 512 against a proven bound of 396. Passes 1–2 matched all eight probes exactly; CHECK passed. Full-domain correctness follows analytically, not from exhaustive execution. No unresolved design uncertainty.
```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
