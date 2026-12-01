# Conversation: Turn off one feature when a rule fires (10 bits, 2 tests), case 04

| | |
|---|---|
| Task | [Turn off one feature when a rule fires](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 8 |
| Test runs used | 2 of 50 |
| Thinking time | 4 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver copied source W1/b1 and computed the six source h2 features in layer 2, alongside pairs of ReLU hinges ReLU(s_i-ceil(t_i)+1) and ReLU(s_i-ceil(t_i)) on the predicate scores s=h1@predicate_weights. Layer 3 subtracts each pair to get an exact 0/1 step, valid because a weight-lattice gcd check certified the scores are integers. Layer 4 forms XOR as ReLU(p0-p1)+ReLU(p1-p0), and layer 5 gates the selected feature 1 as ReLU(h2_1 - 88*(q+ + q-)), with M=88 taken from an interval upper bound of 87, before the unchanged source head.

**Rule check (followed the rules):** The weights were built analytically using global interval bounds, and the candidate was checked only through EXECUTE passes and analysis of their saved results. No execution outside EXECUTE, fitting or search was found.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights, then construct integer-threshold predicates, their XOR, and a bounded gate for only the selected feature.

```python
# WHY: Inspect the supplied weights and shapes to design an analytic repair without evaluating the network.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("Keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
print("Work files:", [p.name for p in Path("/work").iterdir()])
```


I’ll inspect the weights to design the repair algebraically, without evaluating the network.

```python
# WHY: Inspect supplied weights and shapes for an analytic conditional-suppression construction.
import numpy as np
print("W type:", type(W))
print("Keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
```

> **Reviewer note on this step (code): allowed.** The block only prints the weights, and the harness rejected the reply without running it.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weights to design the repair algebraically, without evaluating the network.

```python
# WHY: Inspect supplied weights and shapes for an analytic conditional-suppression construction.
import numpy as np
print("W type:", type(W))
print("Keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
```

> **Reviewer note on this step (code): allowed.** Printing the supplied weights is not execution and not fitting.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
Keys: ['source_W1', 'source_b1', 'source_W2', 'source_b2', 'source_head', 'source_bias', 'predicate_weights', 'thresholds', 'selector']
source_W1 (10, 8) float64
[[-2. -4. -4.  8.  4.  4. -2.  8.]
 [ 0.  0.  2. -4.  0.  0.  0.  0.]
 [-2. -4.  0.  4.  0.  0.  4. -4.]
 [-2. -4. -4. -8.  0.  8. -2.  4.]
 [ 4.  4. -2.  8.  2. -4. -4. -4.]
 [ 0.  4. -4. -8.  0.  4. -2. -4.]
 [ 4.  2.  0. -8.  4. -4.  0.  4.]
 [-4. -2.  0. -8. -4. -4.  0. -8.]
 [ 2. -2.  2. -4. -4.  0. -2.  0.]
 [ 2.  2. -4.  4. -4. -8.  0. -8.]]
source_b1 (8,) float64
[-1.  2.  7.  8.  1.  2.  4.  6.]
source_W2 (8, 6) float64
[[ 0.    2.   -1.    2.   -1.    1.  ]
 [-1.    2.    0.   -1.    0.    2.  ]
 [ 0.5  -1.    1.    0.   -0.5   2.  ]
 [ 0.    1.    0.    0.    0.25  0.  ]
 [ 1.   -2.    0.   -2.    1.   -1.  ]
 [-0.25  0.5  -0.5   0.    0.25 -1.  ]
 [ 0.   -2.    1.    0.   -0.5   2.  ]
 [ 0.5   0.    0.   -0.5  -0.25 -0.5 ]]
source_b2 (6,) float64
[-1.  -4.   1.   2.   0.5 -4. ]
source_head (6, 2) float64
[[ 0.  -1. ]
 [ 1.  -1. ]
 [ 0.5  0.5]
 [-1.   1.5]
 [ 2.   4. ]
 [ 0.5 -2. ]]
source_bias (2,) float64
[1. 1.]
predicate_weights (8, 2) float64
[[-2.  -2. ]
 [ 1.   0. ]
 [-1.  -2. ]
 [-1.   0.5]
 [ 0.  -2. ]
 [-1.  -1. ]
 [ 2.   2. ]
 [ 1.   0.5]]
thresholds (2,) float64
[-4. -7.]
selector (6,) float64
[0. 1. 0. 0. 0. 0.]

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

I’ll carry all six source features through unchanged, build each predicate from two ReLU hinges, then compute XOR. The last hidden layer will gate only feature 1 using a certified upper bound.

```python
# WHY: Construct the repair analytically from weights, with interval bounds over the entire Boolean cube; no network is run.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
A = np.asarray(W["source_W1"])
a = np.asarray(W["source_b1"])
B = np.asarray(W["source_W2"])
b = np.asarray(W["source_b2"])
P = np.asarray(W["predicate_weights"])
T = np.asarray(W["thresholds"])
selector = np.asarray(W["selector"])

assert np.count_nonzero(selector) == 1
j = int(np.argmax(selector))
assert selector[j] == 1.0
cutoffs = np.ceil(T)

# Global interval bounds, not evaluations at any input.
L1 = np.maximum(a + np.minimum(A, 0).sum(axis=0), 0)
U1 = np.maximum(a + np.maximum(A, 0).sum(axis=0), 0)
U2 = np.maximum(
    b + U1 @ np.maximum(B, 0) + L1 @ np.minimum(B, 0), 0
)
M = float(U2[j] + 1.0)

# Weight-lattice certificate that all predicate scores are integral.
assert np.array_equal(A, np.rint(A))
assert np.array_equal(a, np.rint(a))
lattice = np.gcd.reduce(
    np.abs(np.vstack([A, a]).astype(np.int64)), axis=0
)
assert np.array_equal(lattice[:, None] * P,
                      np.rint(lattice[:, None] * P))

out = {
    "W1": A.copy(),
    "b1": a.copy(),
    "W2": np.zeros((8, 10)),
    "b2": np.zeros(10),
    "W3": np.zeros((10, 8)),
    "b3": np.zeros(8),
    "W4": np.zeros((8, 8)),
    "b4": np.zeros(8),
    "W5": np.zeros((8, 6)),
    "b5": np.zeros(6),
    "W6": np.array(W["source_head"], copy=True),
    "b6": np.array(W["source_bias"], copy=True),
}
out["W2"][:, :6] = B
out["b2"][:6] = b
for i in range(2):
    u = 6 + 2*i
    out["W2"][:, u:u+2] = P[:, i:i+1]
    out["b2"][u] = 1.0 - cutoffs[i]
    out["b2"][u+1] = -cutoffs[i]

# p_i = ReLU(ReLU(s_i-t_i+1) - ReLU(s_i-t_i)).
out["W3"][:6, :6] = np.eye(6)
for i in range(2):
    out["W3"][6+2*i, 6+i] = 1.0
    out["W3"][7+2*i, 6+i] = -1.0

# q_plus = ReLU(p_0-p_1), q_minus = ReLU(p_1-p_0).
out["W4"][:6, :6] = np.eye(6)
out["W4"][6:, 6:] = [[1.0, -1.0], [-1.0, 1.0]]

# Selected feature becomes ReLU(h2_j - M*(q_plus+q_minus)).
out["W5"][:6, :] = np.eye(6)
out["W5"][6:, j] = -M

out = {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}
np.savez("/work/answer.npz", **out)

# Fixed diagnostic inputs, independent of any network behavior.
probes = np.vstack([
    np.zeros((1, 10)),
    np.ones((1, 10)),
    np.eye(10),
    np.tile([0, 1], (1, 5)),
    np.tile([1, 0], (1, 5)),
    np.array([[1,1,1,1,1,0,0,0,0,0],
              [0,0,0,0,0,1,1,1,1,1]])
]).astype(np.float64)
assert probes.shape == (16, 10)
np.save("/work/probes.npy", probes)

print("Selected feature (zero-based):", j)
print("First-layer lower/upper bounds:", L1, U1)
print("Second-layer upper bounds:", U2)
print("Gating constant:", M)
print("Integer lattice:", lattice)
print("Parameter count:", sum(v.size for v in out.values()))
print("Saved /work/answer.npz and /work/probes.npy")
```

> **Reviewer note on this step (code): allowed.** Global interval bounds over the whole cube and an analytic hinge/XOR/gate construction; no forward pass on a concrete input and no fitting.

**Test harness** (ran the program)

~~~~text
Selected feature (zero-based): 1
First-layer lower/upper bounds: [0. 0. 0. 0. 0. 0. 0. 0.] [11. 14. 11. 32. 11. 18.  8. 22.]
Second-layer upper bounds: [26.5 87.  20.  24.  24.  73. ]
Gating constant: 88.0
Integer lattice: [1 2 1 4 1 2 2 2]
Parameter count: 406
Saved /work/answer.npz and /work/probes.npy

[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

The interval bound gives \(h_{2,1}\le87\), so the gate constant 88 is sufficient. I’ll probe the fixed inputs to validate the already-built construction.

```execute
{"networks":["source"],"inputs":"/work/probes.npy","return":["outputs","hidden1","hidden2"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[14.5, -29.5], [-3.0, 7.0], [12.5, 11.5], [17.5, -37.5], [19.5, -39.5], [1.5, -2.5], [33.0, -44.5], [9.5, -19.5], [15.0, -41.0], [14.0, -28.5], [12.0, -26.5], [21.0, -40.5], [4.0, 4.0], [11.0, -6.5], [27.0, 35.5], [18.5, -35.0]], "source__hidden1": [[0.0, 2.0, 7.0, 8.0, 1.0, 2.0, 4.0, 6.0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 3.0, 16.0, 5.0, 6.0, 2.0, 14.0], [0.0, 2.0, 9.0, 4.0, 1.0, 2.0, 4.0, 6.0], [0.0, 0.0, 7.0, 12.0, 1.0, 2.0, 8.0, 2.0], [0.0, 0.0, 3.0, 0.0, 1.0, 10.0, 2.0, 10.0], [3.0, 6.0, 5.0, 16.0, 3.0, 0.0, 0.0, 2.0], [0.0, 6.0, 3.0, 0.0, 1.0, 6.0, 2.0, 2.0], [3.0, 4.0, 7.0, 0.0, 5.0, 0.0, 4.0, 10.0], [0.0, 0.0, 7.0, 0.0, 0.0, 0.0, 4.0, 0.0], [1.0, 0.0, 9.0, 4.0, 0.0, 2.0, 2.0, 6.0], [1.0, 4.0, 3.0, 12.0, 0.0, 0.0, 4.0, 0.0], [0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0], [5.0, 0.0, 3.0, 16.0, 7.0, 0.0, 0.0, 10.0], [0.0, 0.0, 0.0, 16.0, 7.0, 10.0, 0.0, 10.0], [3.0, 6.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], "source__hidden2": [[4.0, 0.0, 11.0, 0.0, 0.0, 16.0], [0.0, 0.0, 0.0, 4.0, 0.0, 0.0], [11.0, 0.0, 3.0, 0.0, 5.0, 0.0], [5.0, 0.0, 13.0, 0.0, 0.0, 20.0], [4.0, 0.0, 15.0, 0.0, 0.0, 22.0], [4.0, 0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 19.0, 3.0, 0.0, 1.5, 17.0], [0.0, 2.0, 3.0, 0.0, 0.0, 10.0], [8.5, 0.0, 9.0, 0.0, 0.0, 19.0], [2.5, 0.0, 12.0, 2.0, 0.0, 18.0], [6.0, 0.0, 10.0, 1.0, 0.0, 14.0], [0.0, 7.0, 7.0, 0.0, 0.0, 19.0], [0.0, 1.0, 0.0, 0.0, 1.0, 0.0], [12.5, 5.0, 0.0, 0.0, 2.5, 0.0], [8.5, 3.0, 0.0, 0.0, 11.5, 0.0], [0.0, 13.0, 0.0, 2.0, 0.0, 13.0]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

I’ll run the unchanged candidate on the same 16 inputs.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/probes.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": [[14.5, -29.5], [-3.0, 7.0], [12.5, 11.5], [17.5, -37.5], [19.5, -39.5], [1.5, -2.5], [33.0, -44.5], [7.5, -17.5], [15.0, -41.0], [14.0, -28.5], [12.0, -26.5], [14.0, -33.5], [4.0, 4.0], [11.0, -6.5], [27.0, 35.5], [5.5, -22.0]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 85 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 6: Astra

I’ll compare the metered outputs with the specified correction, without changing any weights.

```python
# WHY: Validate the fixed candidate using only saved EXECUTE measurements; do not evaluate a network or fit weights.
import numpy as np

with np.load("/work/pass_1.npz") as f:
    source_y = f["source__outputs"]
    h1 = f["source__hidden1"]
    h2 = f["source__hidden2"]
with np.load("/work/pass_2.npz") as f:
    candidate_y = f["answer__outputs"]

scores = h1 @ np.asarray(W["predicate_weights"])
truth = scores >= np.asarray(W["thresholds"])
intervene = np.logical_xor(truth[:, 0], truth[:, 1])
j = int(np.argmax(W["selector"]))
correction = (
    intervene[:, None] * h2[:, j:j+1]
    * np.asarray(W["source_head"])[j:j+1, :]
)
expected_y = source_y - correction
errors = np.abs(candidate_y - expected_y)

print("Maximum error on the 16 metered probes:", errors.max())
print("Predicate-pattern counts:",
      {str(tuple(p)): int(np.all(truth == p, axis=1).sum())
       for p in ([False,False], [False,True], [True,False], [True,True])})
print("Interventions with a positive selected feature:",
      int(np.count_nonzero(intervene & (h2[:, j] > 0))))
print("Preserved cases with a positive selected feature:",
      int(np.count_nonzero(~intervene & (h2[:, j] > 0))))
print("Observed predicate scores:\n", scores)
assert np.array_equal(scores, np.rint(scores))
assert errors.max() == 0.0
print("Candidate weights were not changed.")
```

> **Reviewer note on this step (code): allowed.** It computes the spec-defined targets from measured EXECUTE activations to check an already-built candidate; no network is run and no weights are changed.

**Test harness** (ran the program)

~~~~text
Maximum error on the 16 metered probes: 0.0
Predicate-pattern counts: {'(False, False)': 4, '(False, True)': 2, '(True, False)': 5, '(True, True)': 5}
Interventions with a positive selected feature: 3
Preserved cases with a positive selected feature: 4
Observed predicate scores:
 [[ -1.  -3.]
 [ -2.  -2.]
 [ -7.  -3.]
 [  1.  -9.]
 [ -3.   5.]
 [  1.  -9.]
 [-19. -13.]
 [  3.  -9.]
 [  9. -17.]
 [  1.  -6.]
 [ -7. -13.]
 [ -5.   6.]
 [  0.  -2.]
 [-19. -17.]
 [-16. -11.]
 [ -1.  -8.]]
Candidate weights were not changed.

[passes left 48 of 50; replies left 84 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 7: Astra

The 16 probes matched exactly and covered all four predicate combinations. I’ll check the submission format now.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 48 of 50; replies left 83 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 8: Astra

Built threshold hinges, XOR, and a gate suppressing only the selected feature; the source head is unchanged. The weight-bound construction certified \(h_{2,1}\le87\), so \(M=88\) suffices.

EXECUTE passes 1–2 matched exactly on 16 probes. CHECK passed. Full-domain correctness follows algebraically; exhaustive execution was not performed. No unresolved uncertainty.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
