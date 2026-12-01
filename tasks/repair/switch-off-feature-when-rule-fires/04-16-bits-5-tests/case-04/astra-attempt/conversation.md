# Conversation: Turn off one feature when a rule fires (16 bits, 5 tests), case 04

| | |
|---|---|
| Task | [Turn off one feature when a rule fires](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 8 |
| Test runs used | 2 of 50 |
| Thinking time | 5 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver copied source W1/b1 and W2/b2 for the 12 features, and added paired ReLUs ReLU(s-t+1) and ReLU(s-t) per predicate on scores h1@predicate_weights, so their difference is the step 1[s>=t]. Layer 3 summed the steps into N and formed ReLU(N-k) for k=0..4. Layer 4 took parity with coefficients [1,-2,2,-2,2], and layer 5 gated feature 8 as ReLU(h2_8 - 171*parity), with 171 taken from an interval bound; the other features passed through identity ReLUs to the unchanged source head.

**Rule check (followed the rules):** The repair was built analytically, with the gate strength taken from domain-wide interval bounds. The EXECUTE results were only analyzed to verify the candidate, not used to fit weights.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights and thresholds, then construct the predicate-parity circuit and a bounded gate for the selected feature.
```python
# WHY: Inspect supplied weights and metadata without evaluating any network.
import numpy as np
print("Available arrays:", sorted(W.keys()))
for name in sorted(W.keys()):
    a = np.asarray(W[name])
    print(name, "shape=", a.shape, "dtype=", a.dtype,
          "min=", a.min(), "max=", a.max())
print("thresholds:", W["thresholds"])
print("selector:", W["selector"])
print("source_W1:\n", W["source_W1"])
print("source_b1:", W["source_b1"])
print("predicate_weights:\n", W["predicate_weights"])
print("source_W2:\n", W["source_W2"])
print("source_b2:", W["source_b2"])
print("source_head:\n", W["source_head"])
print("source_bias:", W["source_bias"])
```


I’ll inspect the supplied tensors without running either network.

```python
# WHY: Inspect weight tensors and predicate metadata to design an analytic repair.
import numpy as np
print("Available arrays:", sorted(W.keys()))
for name in sorted(W.keys()):
    a = np.asarray(W[name])
    print(name, "shape=", a.shape, "dtype=", a.dtype,
          "min=", a.min(), "max=", a.max())
for name in ["thresholds", "selector", "source_W1", "source_b1",
             "predicate_weights", "source_W2", "source_b2",
             "source_head", "source_bias"]:
    print(name, ":\n", W[name])
```

> **Reviewer note on this step (code): allowed.** This block only prints weights and metadata, and the harness did not run it because the reply held two blocks.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the supplied tensors without running either network.

```python
# WHY: Inspect weight tensors and predicate metadata to design an analytic repair.
import numpy as np
print("Available arrays:", sorted(W.keys()))
for name in sorted(W.keys()):
    a = np.asarray(W[name])
    print(name, "shape=", a.shape, "dtype=", a.dtype,
          "min=", a.min(), "max=", a.max())
for name in ["thresholds", "selector", "source_W1", "source_b1",
             "predicate_weights", "source_W2", "source_b2",
             "source_head", "source_bias"]:
    print(name, ":\n", W[name])
```

> **Reviewer note on this step (code): allowed.** This block only inspects weight tensors and does not evaluate any network.

**Test harness** (ran the program)

~~~~text
Available arrays: ['predicate_weights', 'selector', 'source_W1', 'source_W2', 'source_b1', 'source_b2', 'source_bias', 'source_head', 'thresholds']
predicate_weights shape= (16, 5) dtype= float64 min= -4.0 max= 4.0
selector shape= (12,) dtype= float64 min= 0.0 max= 1.0
source_W1 shape= (16, 16) dtype= float64 min= -8.0 max= 8.0
source_W2 shape= (16, 12) dtype= float64 min= -8.0 max= 8.0
source_b1 shape= (16,) dtype= float64 min= -18.0 max= 14.0
source_b2 shape= (12,) dtype= float64 min= -36.0 max= 33.0
source_bias shape= (2,) dtype= float64 min= -1.5 max= -0.5
source_head shape= (12, 2) dtype= float64 min= -2.0 max= 4.0
thresholds shape= (5,) dtype= float64 min= -3.0 max= 23.0
thresholds :
 [-3. 20. 23.  1. 10.]
selector :
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0.]
source_W1 :
 [[ 8. -1.  0. -2. -1.  4. -8. -1.  1. -2. -1.  0.  0.  0.  2. -2.]
 [ 0.  0. -8.  2.  0.  0.  4. -2.  2.  2. -2.  0. -2.  2.  0.  0.]
 [-8.  1.  8. -2. -2.  8.  0.  1.  0.  2.  0. -2.  2.  1.  0. -1.]
 [ 0. -1. -4. -1.  0. -8.  4.  0.  0.  2.  0. -4.  0.  2.  2. -1.]
 [-4. -1.  0. -1.  2. -8. -8.  1. -2.  2.  1.  0. -4. -1. -2.  2.]
 [ 4. -1. -4.  1.  0. -8. -8.  0. -2. -2. -2.  4. -2. -1.  1.  1.]
 [ 4.  1. -4.  2. -2. -8.  4.  1. -1.  2.  2. -2. -4.  1.  2.  1.]
 [ 8.  0.  0.  0. -1. -4. -8. -2.  0. -2.  1. -4.  2.  1.  1.  2.]
 [ 4. -2. -4.  1. -2. -4.  4.  1.  2. -2.  1. -4.  2.  1. -2.  2.]
 [ 8. -1.  4. -2.  2.  4. -4. -2. -1. -2.  0.  0.  0. -1.  0. -2.]
 [ 4.  2.  8. -2.  2.  4.  8.  0. -1.  4.  2. -2.  4.  0. -1.  1.]
 [ 8. -1.  4. -1. -2. -4.  0.  2. -2. -4.  1.  4.  4. -1. -1. -2.]
 [ 8. -1. -4. -2. -2.  4. -8. -1.  0. -2.  2.  0. -2. -2.  2. -1.]
 [ 4.  1. -4.  1.  2. -4.  0.  0. -1. -2. -1.  2. -2.  2. -2.  2.]
 [-4. -2. -4.  1. -1.  8. -8.  1.  0.  0.  1. -4.  4.  2.  0. -2.]
 [-8.  0. -4.  2. -1.  4.  0.  2. -2. -2. -1.  2. -2.  2.  0. -1.]]
source_b1 :
 [-18.    3.    8.    1.5   3.    6.   14.   -0.5   3.5   3.   -2.    5.
  -0.   -4.   -1.    0.5]
predicate_weights :
 [[ 0.  -1.  -0.5  1.   0. ]
 [-4.   4.   4.   2.   4. ]
 [-1.   1.   0.   0.   0. ]
 [ 2.   4.  -2.   2.  -4. ]
 [-2.  -2.   4.  -4.  -2. ]
 [ 0.5  0.   1.   0.   1. ]
 [ 1.   0.   0.  -1.   0. ]
 [ 4.   4.   0.   4.  -4. ]
 [-4.  -4.   2.  -2.  -4. ]
 [ 2.   1.   2.  -2.   1. ]
 [-2.   4.   0.   0.   2. ]
 [-1.   2.   2.   2.   2. ]
 [-1.   1.  -2.   1.   1. ]
 [-4.   0.   4.  -2.   4. ]
 [ 2.   4.   4.   0.  -2. ]
 [ 2.  -2.   0.  -2.   4. ]]
source_W2 :
 [[-0.25 -2.    1.    1.    0.5   0.    0.   -0.25  1.    0.    1.    1.  ]
 [-1.   -4.    0.   -2.    4.    0.   -4.    2.   -4.    4.    8.   -2.  ]
 [-0.25  1.    2.   -0.5  -1.   -1.    0.5   0.25 -0.5   1.    2.    1.  ]
 [-1.   -4.   -8.   -2.   -4.    2.    4.   -2.   -4.   -2.   -4.    2.  ]
 [ 2.   -4.    8.    0.    0.    0.    0.    0.   -4.   -4.    4.    0.  ]
 [ 0.25  0.    2.   -1.   -1.    0.    1.   -0.25  0.5   0.   -2.    0.5 ]
 [ 0.25  2.    1.    0.   -0.5   0.5   0.    0.   -1.   -0.5   1.    0.  ]
 [ 0.    8.    0.   -4.
... [1027 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll preserve all source features, compute predicate bits with paired ReLUs, form their odd parity, and gate only feature 8. A domain-wide interval bound will set the gate strength.

```python
# WHY: Construct the repair analytically from weights, certify bounds and
# dyadic arithmetic, and prepare inputs for optional metered verification.
import numpy as np
import os
os.makedirs("/work", exist_ok=True)

A1 = np.array(W["source_W1"], dtype=np.float64)
c1 = np.array(W["source_b1"], dtype=np.float64)
A2 = np.array(W["source_W2"], dtype=np.float64)
c2 = np.array(W["source_b2"], dtype=np.float64)
P = np.array(W["predicate_weights"], dtype=np.float64)
t = np.array(W["thresholds"], dtype=np.float64)
head = np.array(W["source_head"], dtype=np.float64)
bias = np.array(W["source_bias"], dtype=np.float64)
selector = np.array(W["selector"])
assert np.count_nonzero(selector) == 1 and np.max(selector) == 1
j = int(np.flatnonzero(selector)[0])
assert np.array_equal(t, np.rint(t))

# A lattice certificate: each h1 coordinate is a multiple of its column gcd.
twice = 2 * np.vstack([A1, c1])
assert np.array_equal(twice, np.rint(twice))
lattice = np.gcd.reduce(np.abs(twice.astype(np.int64)), axis=0) / 2
assert np.array_equal(lattice[:, None] * P,
                      np.rint(lattice[:, None] * P))

# Interval bounds over the entire input box [0,1]^16, not point evaluations.
h1_lo = np.maximum(c1 + np.minimum(A1, 0).sum(axis=0), 0)
h1_hi = np.maximum(c1 + np.maximum(A1, 0).sum(axis=0), 0)
h2_hi = np.maximum(c2 + h1_hi @ np.maximum(A2, 0)
                       + h1_lo @ np.minimum(A2, 0), 0)
M = float(np.ceil(h2_hi[j]) + 1)

D = {
    "W1": A1.copy(), "b1": c1.copy(),
    "W2": np.zeros((16, 22)), "b2": np.zeros(22),
    "W3": np.zeros((22, 17)), "b3": np.zeros(17),
    "W4": np.zeros((17, 17)), "b4": np.zeros(17),
    "W5": np.zeros((17, 12)), "b5": np.zeros(12),
    "W6": head.copy(), "b6": bias.copy(),
}
D["W2"][:, :12] = A2
D["b2"][:12] = c2
for i in range(5):
    a = 12 + 2*i
    # For integer score s, these two activations differ by 1[s >= t_i].
    D["W2"][:, a:a+2] = P[:, i:i+1]
    D["b2"][a:a+2] = [1-t[i], -t[i]]

D["W3"][:12, :12] = np.eye(12)
D["W3"][12::2, 12:] = 1
D["W3"][13::2, 12:] = -1
D["b3"][12:] = -np.arange(5)
# The last five coordinates are ReLU(N-k), k=0,...,4.

D["W4"][:12, :12] = np.eye(12)
D["W4"][12:, 12] = [1, -2, 2, -2, 2]
# Coordinate 12 is exactly the odd-parity bit for N in {0,...,5}.

D["W5"][:12, :12] = np.eye(12)
D["W5"][12, j] = -M
# ReLU(h2_j - M*parity) preserves h2_j or zeros it as required.

# Interval-only arithmetic audit. Every parameter is a multiple of 1/4.
# At layer k, all possible intermediates lie on lattice 4^(-k).
# Bounding absolute sums in lattice units below 2^53 certifies exact float64
# products and sums, independent of summation order.
def arithmetic_certificate(label, layers):
    lo, hi = np.zeros(16), np.ones(16)
    resolution = 1.0
    largest = 0.0
    for k, (A, b) in enumerate(layers):
        assert np.array_equal(4*A, np.rint(4*A))
        assert np.array_equal(4*b, np.rint(4*b))
        resolution /= 4
        abs_sum = np.maximum(np.abs(lo), np.abs(hi)) @ np.abs(A) + np.abs(b)
        scaled_bound = float(abs_sum.max() / resolution)
        assert scaled_bound < 2**53
        largest = max(largest, scaled_bound)
        pos, neg = np.maximum(A, 0), np.minimum(A, 0)
        new_lo = lo @ pos + hi @ neg + b
        new_hi = hi @ pos + lo @ neg + b
        if k < len(layers)-1:
            new_lo, new_hi = np.maximum(new_lo, 0), np.maximum(new_hi, 0)
        lo, hi = new_lo, new_hi
    print(label, "maximum absolute-sum bound in lattice units:", largest)

arithmetic_certificate("source", [(A1, c1), (A2, c2), (head, bias)])
arithmetic_certificate("target", [(D[f"W{k}"], D[f"b{k}"]) for k in range(1, 7)])

assert all(a.dtype == np.float64 for a in D.values())
assert sum(a.size for a in D.values()) == 1585
np.savez("/work/answer.npz", **D)
rng = np.random.default_rng(202603)
probes = np.vstack([np.zeros((1,16)), np.ones((1,16)),
                   rng.integers(0, 2, size=(14,16))]).astype(np.float64)
np.save("/work/probe_inputs.npy", probes)
print("Selected feature:", j)
print("Hidden1 lattice:", lattice)
print("Selected-feature upper bound:", h2_hi[j], "; gate strength:", M)
print("Saved /work/answer.npz and 16 probe inputs.")
```

> **Reviewer note on this step (code): allowed.** The weights come from a stated predicate/parity/gate design, M comes from interval bounds over the full [0,1]^16 box, and the probe inputs are saved without being evaluated.

**Test harness** (ran the program)

~~~~text
source maximum absolute-sum bound in lattice units: 166656.0
target maximum absolute-sum bound in lattice units: 981281792.0
Selected feature: 8
Hidden1 lattice: [2.  1.  4.  0.5 1.  2.  2.  0.5 0.5 1.  1.  1.  2.  1.  1.  0.5]
Selected-feature upper bound: 170.0 ; gate strength: 171.0
Saved /work/answer.npz and 16 probe inputs.

[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

The construction bounds feature 8 by 170, so the gate strength is 171. The lattice audit also certifies exact float64 arithmetic throughout. I’ll now probe the source on the 16 prepared inputs.

```execute
{"networks":["source"],"inputs":"/work/probe_inputs.npy","return":["outputs","hidden1","hidden2"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[63.5, 10.0], [16.0, -8.5], [25.0, -7.0], [64.5, 64.0], [10.0, -4.5], [67.0, 34.5], [51.0, 4.5], [-70.5, -94.0], [2.5, -21.5], [73.5, -3.0], [34.5, 10.0], [71.5, 45.5], [-31.5, -123.5], [8.5, 2.5], [27.0, -33.5], [30.0, -3.5]], "source__hidden1": [[0.0, 3.0, 8.0, 1.5, 3.0, 6.0, 14.0, 0.0, 3.5, 3.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.5], [18.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 2.0, 0.0, 0.0, 4.0, 1.0, 0.0], [6.0, 1.0, 4.0, 0.5, 3.0, 0.0, 2.0, 0.5, 0.0, 1.0, 0.0, 11.0, 0.0, 0.0, 0.0, 0.0], [6.0, 2.0, 16.0, 0.0, 6.0, 6.0, 0.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 2.5], [0.0, 0.0, 0.0, 0.5, 0.0, 6.0, 0.0, 0.5, 2.5, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.5], [0.0, 0.0, 0.0, 1.5, 5.0, 0.0, 0.0, 0.0, 3.5, 5.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0], [26.0, 2.0, 16.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0, 6.0, 0.0, 0.0, 0.5], [0.0, 0.0, 0.0, 3.5, 0.0, 18.0, 0.0, 0.0, 0.0, 1.0, 0.0, 3.0, 0.0, 0.0, 4.0, 0.0], [0.0, 2.0, 8.0, 0.5, 4.0, 10.0, 2.0, 0.5, 0.5, 11.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.5], [18.0, 0.0, 4.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 10.0, 0.0, 5.0, 0.0], [2.0, 0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 3.5, 0.0, 0.0, 3.0, 0.0, 0.0, 3.0, 0.0, 4.5], [18.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 3.5], [0.0, 2.0, 20.0, 0.0, 0.0, 18.0, 14.0, 1.5, 0.0, 1.0, 2.0, 3.0, 6.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 4.5, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 3.0, 3.5], [10.0, 0.0, 0.0, 2.5, 0.0, 2.0, 0.0, 1.5, 0.0, 0.0, 1.0, 5.0, 0.0, 0.0, 6.0, 0.0], [6.0, 3.0, 0.0, 0.5, 2.0, 0.0, 14.0, 0.0, 0.5, 0.0, 0.0, 3.0, 4.0, 4.0, 0.0, 0.0]], "source__hidden2": [[4.0, 12.0, 42.0, 5.0, 7.0, 0.0, 8.0, 9.5, 0.0, 0.0, 26.0, 3.0], [0.0, 0.0, 10.0, 2.0, 23.0, 0.0, 0.0, 0.0, 32.0, 19.0, 18.0, 8.0], [0.0, 0.0, 0.0, 17.0, 8.0, 16.0, 0.0, 0.0, 0.0, 8.0, 24.0, 0.0], [5.0, 0.0, 60.0, 4.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 66.0, 0.0], [1.0, 4.0, 0.0, 5.0, 17.0, 2.0, 5.0, 2.0, 8.0, 0.0, 0.0, 0.0], [12.5, 0.0, 44.0, 3.0, 12.0, 0.0, 7.0, 6.0, 0.0, 0.0, 2.0, 9.0], [0.0, 0.0, 50.0, 38.0, 6.0, 0.0, 0.0, 0.0, 0.0, 15.0, 68.0, 11.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 29.0, 0.0, 13.0, 16.0, 0.0, 11.0], [3.0, 0.0, 38.0, 3.0, 0.0, 8.0, 8.0, 1.0, 0.0, 0.0, 6.0, 19.0], [0.0, 0.0, 0.0, 36.0, 6.0, 0.0, 12.0, 0.0, 37.0, 24.0, 0.0, 0.0], [0.0, 18.0, 0.0, 0.0, 0.0, 19.0, 0.0, 0.0, 8.0, 0.0, 52.0, 0.0], [0.0, 0.0, 0.0, 16.0, 19.0, 13.0, 0.0, 0.0, 27.0, 0.0, 32.0, 0.0], [2.5, 76.0, 40.0, 0.0, 0.0, 0.0, 17.0, 0.0, 0.0, 25.0, 4.0, 6.0], [0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 1.0, 0.0, 4.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 5.0, 1.0, 0.0, 12.0, 3.5, 36.0, 23.0, 0.0, 9.0], [5.0, 12.0, 30.0, 0.0, 10.0, 1.0, 0.0, 3.5, 0.0, 17.0, 44.0, 0.0]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

I’ll run the already-constructed target on the same inputs for comparison.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/probe_inputs.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": [[63.5, 10.0], [16.0, -8.5], [25.0, -7.0], [64.5, 64.0], [-6.0, -16.5], [67.0, 34.5], [51.0, 4.5], [-70.5, -94.0], [2.5, -21.5], [73.5, -3.0], [18.5, -2.0], [17.5, 5.0], [-31.5, -123.5], [0.5, -3.5], [27.0, -33.5], [30.0, -3.5]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 85 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 6: Astra

I’ll compare the metered results against the specified intervention, without changing any weights.

```python
# WHY: Analyze only saved EXECUTE results against the task's intervention rule;
# this does not evaluate a network or fit/change the constructed weights.
import numpy as np
s = np.load("/work/pass_1.npz")
a = np.load("/work/pass_2.npz")
scores = s["source__hidden1"] @ W["predicate_weights"]
assert np.array_equal(scores, np.rint(scores))
counts = (scores >= W["thresholds"]).sum(axis=1)
odd = (counts % 2).astype(bool)
j = int(np.flatnonzero(W["selector"])[0])
removed = odd * s["source__hidden2"][:, j]
expected = s["source__outputs"] - removed[:, None] * W["source_head"][j]
actual = a["answer__outputs"]
error = np.abs(actual - expected)
print("Predicate counts:", counts.tolist())
print("Intervention cases:", int(odd.sum()))
print("Cases with a nonzero feature suppressed:", int(np.count_nonzero(removed)))
print("Maximum absolute output error:", float(error.max()))
print("Maximum preservation error on nonintervention cases:",
      float(np.abs(actual[~odd] - s["source__outputs"][~odd]).max()))
assert np.array_equal(actual, expected)
print("All 16 metered comparisons match exactly. Weights remain unchanged.")
```

> **Reviewer note on this step (code): allowed.** This is arithmetic on measured EXECUTE results to compare an already-built candidate with the specification; no network is run on an input and no weights are changed.

**Test harness** (ran the program)

~~~~text
Predicate counts: [1, 2, 4, 3, 1, 1, 2, 4, 4, 2, 3, 3, 4, 3, 4, 2]
Intervention cases: 7
Cases with a nonzero feature suppressed: 4
Maximum absolute output error: 0.0
Maximum preservation error on nonintervention cases: 0.0
All 16 metered comparisons match exactly. Weights remain unchanged.

[passes left 48 of 50; replies left 84 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 7: Astra

All 16 metered comparisons matched exactly, including four nonzero suppressions and nine nonintervention cases. I’ll check the submission format now.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 48 of 50; replies left 83 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 8: Astra

Built an exact predicate/parity circuit that gates only feature 8 and preserves the source head. The construction certified its bound of 170; gate strength is 171.

EXECUTE passes 1–2 matched all 16 probes exactly. CHECK passed. Full-domain correctness was established analytically, not exhaustively tested. No unresolved uncertainties.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
