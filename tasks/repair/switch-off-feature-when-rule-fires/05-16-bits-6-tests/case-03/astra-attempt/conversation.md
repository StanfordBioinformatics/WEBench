# Conversation: Turn off one feature when a rule fires (16 bits, 6 tests), case 03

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

**What Astra did:** Copied source W1/b1 and W2/b2 into the first layers, added 12 units computing ReLU step pairs relu(s-t+1)-relu(s-t) on the integer predicate scores (P applied to hidden1), summed the bits, and formed parity from hinges relu(n-k) with coefficients [1,-2,2,-2,2,-2]. The parity, times a weight-bounded constant M=128, is subtracted from the selected feature (index 1) before its final ReLU; the identities pass the other features through and the head is copied unchanged. Interval bounds and a dyadic-lattice certificate were used to argue exact float64 arithmetic.

**Rule check (followed the rules):** The weights were constructed analytically from a stated parity-gating design and certified with weight-only bounds. EXECUTE was used only for verification, and its results were analyzed without fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll preserve the source features, form six predicate bits with threshold ramps, compute their parity, and use it to gate only the selected feature. First I’ll inspect the weights and derive a safe gating bound.

```python
# WHY: Inspect supplied weights and compute interval bounds from weights only; no network is executed.
import numpy as np
print("keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "range", (float(a.min()), float(a.max())))
print("thresholds:", W["thresholds"])
print("selector:", W["selector"])
A = np.asarray(W["source_W1"])
a = np.asarray(W["source_b1"])
u1 = np.maximum(a + np.maximum(A, 0).sum(axis=0), 0)
B = np.asarray(W["source_W2"])
b = np.asarray(W["source_b2"])
u2 = np.maximum(u1 @ np.maximum(B, 0) + b, 0)
print("hidden1 interval upper bounds:", u1)
print("hidden2 interval upper bounds:", u2)
print("predicate absolute score bounds:", u1 @ np.abs(W["predicate_weights"]))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k, v in W.items()})
```

> **Reviewer note on this step (code): allowed.** Interval upper bounds over the whole Boolean cube are computed from the weights alone, with no specific input.

**Test harness** (ran the program)

~~~~text
keys: ['source_W1', 'source_b1', 'source_W2', 'source_b2', 'source_head', 'source_bias', 'predicate_weights', 'thresholds', 'selector']
source_W1 shape (16, 20) range (-8.0, 8.0)
source_b1 shape (20,) range (-12.0, 16.0)
source_W2 shape (20, 14) range (-8.0, 8.0)
source_b2 shape (14,) range (-14.0, 24.0)
source_head shape (14, 2) range (-4.0, 2.0)
source_bias shape (2,) range (-1.5, -1.5)
predicate_weights shape (20, 6) range (-4.0, 4.0)
thresholds shape (6,) range (-18.0, 18.0)
selector shape (14,) range (0.0, 1.0)
thresholds: [  3.   7.  18.  16.   9. -18.]
selector: [0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
hidden1 interval upper bounds: [38.  20.  12.  24.   9.   6.5 36.   9.  50.  18.  44.   7.5  9.  12.5
 36.  36.  18.  13.  16.   9.5]
hidden2 interval upper bounds: [136.  114.5 121.  232.  122.5 478.  258.   96.5 522.  400.  279.  175.
 336.  390. ]
predicate absolute score bounds: [415. 420. 455. 533. 507. 373.]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The selected feature is index 1, with a weight-derived upper bound of 114.5. I’ll use a gate of 128. Each predicate becomes a bit; six hinges of their sum produce odd parity.

```python
# WHY: Construct the target analytically, and certify dyadic arithmetic using
# weight-only interval/lattice bounds. No network forward is computed.
import numpy as np
from fractions import Fraction

D = np.load("/work/source_arrays.npz")
R = lambda name: np.array(D[name], dtype=np.float64, copy=True)
sel = R("selector")
assert np.count_nonzero(sel) == 1 and sel.max() == 1
j = int(np.argmax(sel))
t = np.ceil(R("thresholds"))
P = R("predicate_weights")

u1 = np.maximum(R("source_b1") + np.maximum(R("source_W1"), 0).sum(axis=0), 0)
u2 = np.maximum(u1 @ np.maximum(R("source_W2"), 0) + R("source_b2"), 0)
M = float(2 ** int(np.ceil(np.log2(max(1.0, u2[j] + 1.0)))))
assert M > u2[j]

T = {}
T["W1"], T["b1"] = R("source_W1"), R("source_b1")
T["W2"] = np.zeros((20, 26), dtype=np.float64)
T["b2"] = np.zeros(26, dtype=np.float64)
T["W2"][:, :14] = R("source_W2")
T["b2"][:14] = R("source_b2")
for k in range(6):
    # On integer scores: relu(score-t+1)-relu(score-t) is the predicate bit.
    T["W2"][:, 14+2*k] = P[:, k]
    T["W2"][:, 15+2*k] = P[:, k]
    T["b2"][14+2*k] = 1-t[k]
    T["b2"][15+2*k] = -t[k]

T["W3"] = np.zeros((26, 20), dtype=np.float64)
T["b3"] = np.zeros(20, dtype=np.float64)
T["W3"][:14, :14] = np.eye(14)
for k in range(6):
    T["W3"][14+2*k, 14+k] = 1
    T["W3"][15+2*k, 14+k] = -1

T["W4"] = np.zeros((20, 20), dtype=np.float64)
T["b4"] = np.zeros(20, dtype=np.float64)
T["W4"][:14, :14] = np.eye(14)
T["W4"][14:, 14:] = 1
T["b4"][14:] = -np.arange(6, dtype=np.float64)

parity_coeff = np.array([1, -2, 2, -2, 2, -2], dtype=np.float64)
T["W5"] = np.zeros((20, 14), dtype=np.float64)
T["b5"] = np.zeros(14, dtype=np.float64)
T["W5"][:14, :] = np.eye(14)
T["W5"][14:, j] = -M * parity_coeff
T["W6"], T["b6"] = R("source_head"), R("source_bias")

# This is a scalar identity check, not a network evaluation on any input.
for n in range(7):
    p = sum(int(c) * max(n-k, 0) for k, c in enumerate(parity_coeff))
    assert p == n % 2
np.savez("/work/answer.npz", **T)
print("Constructed target; selected index:", j, "gate:", M, "bound:", u2[j])

# Exact rational upper bounds and common dyadic lattices certify that every
# multiply and partial sum stays exactly representable in binary64.
def F(v):
    return Fraction.from_float(float(v))

def grid_exp(a):
    return min(-(F(v).denominator.bit_length()-1) for v in np.asarray(a).flat)

def certify_affine(label, A, b, bounds, input_exp):
    e = min(input_exp + grid_exp(A), grid_exp(b))
    quantum = Fraction(2)**e
    abs_bounds = []
    out_bounds = []
    for k in range(A.shape[1]):
        abs_bounds.append(abs(F(b[k])) + sum(
            bounds[r] * abs(F(A[r, k])) for r in range(A.shape[0])))
        out_bounds.append(max(Fraction(0), F(b[k]) + sum(
            bounds[r] * max(Fraction(0), F(A[r, k])) for r in range(A.shape[0]))))
    units = max(abs_bounds) / quantum
    assert units < 2**53
    print(label, "lattice exponent", e, "max absolute-sum lattice units", float(units))
    return out_bounds, e

bounds, exponent = [Fraction(1)] * 16, 0
for layer in range(1, 7):
    bounds, exponent = certify_affine(
        f"target layer {layer}", T[f"W{layer}"], T[f"b{layer}"], bounds, exponent)

sb1, se1 = certify_affine("source hidden1", R("source_W1"), R("source_b1"),
                        [Fraction(1)]*16, 0)
sb2, se2 = certify_affine("source hidden2", R("source_W2"), R("source_b2"),
                        sb1, se1)
certify_affine("source head", R("source_head"), R("source_bias"), sb2, se2)
certify_affine("predicate scores", P, np.zeros(6), sb1, se1)

# Predetermined diagnostic inputs; no network is evaluated here.
rng = np.random.default_rng(205)
X = np.vstack([np.zeros((1,16)), np.ones((1,16)),
               np.eye(16)[:4], 1-np.eye(16)[:4],
               rng.integers(0, 2, size=(6,16))]).astype(np.float64)
np.save("/work/probe_inputs.npy", X)
```

> **Reviewer note on this step (code): allowed.** The weights are written analytically from a stated predicate-ramp and parity design, the parity identity is checked exhaustively over the integer counts 0..6, and the lattice/interval certificates use weights only.

**Test harness** (ran the program)

~~~~text
Constructed target; selected index: 1 gate: 128.0 bound: 114.5
target layer 1 lattice exponent -1 max absolute-sum lattice units 212.0
target layer 2 lattice exponent -3 max absolute-sum lattice units 8784.0
target layer 3 lattice exponent -3 max absolute-sum lattice units 5224.0
target layer 4 lattice exponent -3 max absolute-sum lattice units 11784.0
target layer 5 lattice exponent -3 max absolute-sum lattice units 16505748.0
target layer 6 lattice exponent -5 max absolute-sum lattice units 144146368.0
source hidden1 lattice exponent -1 max absolute-sum lattice units 212.0
source hidden2 lattice exponent -3 max absolute-sum lattice units 8784.0
source head lattice exponent -5 max absolute-sum lattice units 131008.0
predicate scores lattice exponent -2 max absolute-sum lattice units 2132.0

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

The weight-only certificate shows exact binary64 arithmetic throughout the construction. I’ll now probe the source on 16 fixed diagnostic inputs.

```execute
{"networks":["source"],"inputs":"/work/probe_inputs.npy","return":["outputs","hidden1","hidden2"]}
```

> **Reviewer note on this step (code): allowed.** The source is run through the metered EXECUTE action.

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[57.5, -79.5], [-2.0, -20.5], [65.0, -102.0], [24.0, -34.5], [10.0, -69.5], [48.0, -46.0], [-36.5, -32.5], [11.5, -68.0], [30.5, -38.0], [-49.0, 26.0], [14.5, -27.0], [-78.0, 110.5], [-6.5, -22.5], [-12.5, -65.0], [-33.0, 55.0], [-0.5, -17.0]], "source__hidden1": [[10.0, 0.0, 5.0, 4.0, 0.0, 0.0, 4.0, 0.0, 6.0, 0.0, 0.0, 0.5, 3.0, 5.5, 0.0, 16.0, 0.0, 0.0, 0.0, 0.5], [0.0, 12.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 4.0, 4.0, 2.0, 0.0], [10.0, 0.0, 4.0, 6.0, 0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 4.5, 0.0, 8.0, 0.0, 0.0, 0.0, 2.5], [2.0, 0.0, 3.0, 0.0, 0.0, 0.0, 8.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 3.5, 0.0, 16.0, 0.0, 0.0, 0.0, 0.5], [10.0, 0.0, 6.0, 4.0, 1.0, 0.0, 0.0, 0.0, 6.0, 2.0, 0.0, 1.5, 1.0, 3.5, 0.0, 16.0, 0.0, 0.0, 0.0, 2.5], [18.0, 0.0, 4.0, 8.0, 0.0, 1.5, 8.0, 2.0, 2.0, 2.0, 0.0, 0.0, 4.0, 3.5, 0.0, 8.0, 0.0, 0.0, 2.0, 2.5], [0.0, 14.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 2.0, 2.0, 12.0, 1.5, 0.0, 0.0, 4.0, 0.0, 6.0, 4.0, 6.0, 0.0], [0.0, 10.0, 0.0, 0.0, 0.0, 2.5, 0.0, 0.0, 2.0, 2.0, 0.0, 1.5, 0.0, 0.0, 8.0, 0.0, 2.0, 3.0, 0.0, 0.0], [0.0, 12.0, 0.0, 0.0, 0.0, 0.5, 0.0, 1.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 12.0, 0.0, 0.0, 6.0, 0.0, 0.0], [0.0, 8.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 16.0, 0.5, 0.0, 0.0, 12.0, 0.0, 6.0, 2.0, 0.0, 0.0], [0.0, 0.0, 5.0, 0.0, 2.0, 0.0, 0.0, 1.0, 6.0, 0.0, 8.0, 0.0, 0.0, 1.5, 0.0, 8.0, 0.0, 0.0, 0.0, 2.5], [6.0, 10.0, 1.0, 16.0, 0.0, 0.5, 0.0, 0.0, 18.0, 12.0, 0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 5.0, 4.0, 0.0, 0.0, 0.0, 0.0, 6.0, 4.0, 0.0, 1.5, 0.0, 5.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5], [6.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 3.0, 2.0, 0.5], [0.0, 12.0, 1.0, 8.0, 3.0, 0.5, 0.0, 0.0, 6.0, 6.0, 0.0, 0.5, 0.0, 0.5, 0.0, 0.0, 2.0, 0.0, 4.0, 3.5], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 12.0, 0.0, 0.0, 5.5, 0.0, 0.0, 4.0, 0.0, 2.0, 0.0]], "source__hidden2": [[3.5, 0.0, 1.0, 0.0, 12.5, 0.0, 44.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 84.0], [4.0, 1.5, 9.0, 0.0, 1.0, 20.0, 2.0, 0.0, 0.0, 80.0, 0.0, 0.0, 2.0, 0.0], [2.0, 2.5, 0.0, 0.0, 9.0, 0.0, 48.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 46.0], [7.5, 0.0, 10.0, 0.0, 0.0, 0.0, 24.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 24.0], [0.0, 6.0, 0.0, 0.0, 10.5, 0.0, 38.0, 0.0, 0.0, 0.0, 17.0, 0.0, 0.0, 76.0], [4.0, 2.0, 0.0, 5.0, 7.0, 0.0, 41.0, 0.0, 0.0, 0.0, 16.0, 5.0, 8.0, 42.0], [0.0, 8.0, 11.5, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 74.0, 4.0, 0.0, 22.0, 0.0], [0.0, 3.0, 6.0, 0.0, 6.5, 0.0, 2.0, 0.0, 12.0, 86.0, 0.0, 0.0, 2.0, 6.0], [5.0, 0.0, 4.0, 0.0, 4.0, 16.0, 0.0, 0.0, 18.0, 100.0, 0.0, 0.0, 0.0, 0.0], [12.5, 3.5, 14.5, 0.0, 0.0, 48.0, 0.0, 1.0, 0.0, 60.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 6.0, 0.0, 4.0, 13.0, 0.0, 10.0, 0.0, 2.0, 0.0, 0.0, 20.0], [0.0, 0.0, 0.0, 17.0, 17.5, 0.0, 0.0, 0.0, 0.0, 0.0, 50.0, 21.0, 44.0, 0.0], [0.0, 0.0, 0.0, 0.0, 10.5, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 64.0], [0.0, 0.0, 0.0, 19
... [316 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll run the completed target on the same inputs, without changing its weights.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/probe_inputs.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** The already built candidate is run through EXECUTE without modification.

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": [[57.5, -79.5], [-2.0, -20.5], [65.0, -102.0], [24.0, -34.5], [28.0, -45.5], [54.0, -38.0], [-36.5, -32.5], [20.5, -56.0], [30.5, -38.0], [-38.5, 40.0], [17.5, -23.0], [-78.0, 110.5], [-6.5, -22.5], [-12.5, -65.0], [-33.0, 55.0], [-0.5, -17.0]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra

I’ll compare the measured target outputs with the repair rule applied to the measured source activations. This comparison will not alter the candidate.

```python
# WHY: Analyze EXECUTE results against the specified intervention rule;
# no network forward or fitting is performed.
import numpy as np
D = np.load("/work/source_arrays.npz")
S = np.load("/work/pass_1.npz")
T = np.load("/work/pass_2.npz")
scores = S["source__hidden1"] @ D["predicate_weights"]
assert np.array_equal(scores, np.rint(scores))
predicate_bits = scores >= D["thresholds"]
odd = (predicate_bits.sum(axis=1) % 2) == 1
j = int(np.argmax(D["selector"]))
removed_contribution = (
    odd.astype(np.float64) * S["source__hidden2"][:, j]
)[:, None] * D["source_head"][j, :][None, :]
expected = S["source__outputs"] - removed_contribution
actual = T["answer__outputs"]
errors = np.max(np.abs(actual - expected), axis=1)
print("Predicate counts:", predicate_bits.sum(axis=1).tolist())
print("Intervention inputs:", int(odd.sum()))
print("Non-intervention inputs:", int((~odd).sum()))
print("Interventions with nonzero selected feature:",
      int(np.count_nonzero(odd & (S["source__hidden2"][:, j] > 0))))
print("Maximum measured error:", float(errors.max()))
print("Non-intervention outputs preserved exactly:",
      np.array_equal(actual[~odd], S["source__outputs"][~odd]))
assert np.array_equal(actual, expected)
```

> **Reviewer note on this step (code): allowed.** Measured pass activations are compared against the specified rule to verify the candidate; no forward pass from inputs is computed and nothing submitted is changed.

**Test harness** (ran the program)

~~~~text
Predicate counts: [3, 4, 4, 4, 3, 3, 4, 3, 3, 5, 3, 2, 2, 3, 4, 5]
Intervention inputs: 9
Non-intervention inputs: 7
Interventions with nonzero selected feature: 5
Maximum measured error: 0.0
Non-intervention outputs preserved exactly: True

[passes left 48 of 50; replies left 85 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 6: Astra

All 16 diagnostic inputs matched exactly: nine interventions and seven non-interventions. The analytic construction covers the full Boolean domain; the probes are only a diagnostic. I’ll check the submission format now.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 48 of 50; replies left 84 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 7: Astra

Built exact predicate/parity logic gating only selected feature 1, preserving all other features and the source head.

Weight-only bounds certify the construction. EXECUTE passes 1–2 showed zero error on 16 inputs; CHECK passed. No unresolved uncertainties; exhaustive execution was not performed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
