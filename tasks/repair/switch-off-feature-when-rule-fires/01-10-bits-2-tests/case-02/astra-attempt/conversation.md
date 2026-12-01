# Conversation: Turn off one feature when a rule fires (10 bits, 2 tests), case 02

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

**What Astra did:** The solver copied source W1/b1 and wrote layer 2 as the six source hidden2 features plus two ReLU ramp pairs on the integer predicate scores (hidden1@predicate_weights). Layer 3 took ramp differences to get exact 0/1 predicate indicators, and layer 4 formed XOR as ReLU(p0-p1) and ReLU(p1-p0). Layer 5 passed the features through by identity and subtracted M=151 (interval bound 150 + 1) from selected feature 3 when XOR is true, followed by the unchanged source head.

**Rule check (followed the rules):** The repair was built analytically and the bound was certified over the full domain; network outputs came only from EXECUTE. Reply 5 only analyzes saved pass results, with no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll copy the source features, construct the two integer-threshold predicates with ReLU ramps, compute their XOR, and gate only the selected feature using a certified upper bound.
```python
# WHY: Inspect the supplied weights and selector to construct an analytic repair; no network is evaluated.
import numpy as np
print("Available arrays:", list(W.keys()))
for name in ["source_W1", "source_b1", "source_W2", "source_b2",
             "source_head", "source_bias", "predicate_weights", "thresholds", "selector"]:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
```

> **Reviewer note on this step (code): allowed.** Only prints the supplied arrays; no network is evaluated.

**Test harness** (ran the program)

~~~~text
Available arrays: ['source_W1', 'source_b1', 'source_W2', 'source_b2', 'source_head', 'source_bias', 'predicate_weights', 'thresholds', 'selector']
source_W1 (10, 8) float64
[[ 0. -2. -4.  2.  0.  0.  4.  4.]
 [ 2.  4.  4. -1.  2. -1.  4. -8.]
 [ 0.  0.  8.  2.  0. -2.  2.  4.]
 [-1.  4. -8. -1. -1.  0.  4.  8.]
 [ 0.  0.  4.  1.  2. -1.  2.  8.]
 [-1. -4. -4.  0.  2.  1.  4. -8.]
 [ 1.  0. -4. -1.  1.  0.  0. -4.]
 [ 2.  4. -8.  2. -2. -2.  2. -8.]
 [-1. -4.  8.  1. -1.  1.  2.  0.]
 [-2. -4. -8. -2.  2. -2.  2.  8.]]
source_b1 (8,) float64
[ -0.    1.    6.   -1.5  -2.5   3.  -13.   -2. ]
source_W2 (8, 6) float64
[[-8.    4.   -1.    8.   -4.   -2.  ]
 [ 0.    4.   -0.5  -2.    1.    2.  ]
 [-2.    1.    0.    2.   -1.    1.  ]
 [ 0.    0.    2.   -4.   -4.   -2.  ]
 [ 4.    0.    1.    4.    4.   -4.  ]
 [ 4.   -8.   -1.    0.    2.    0.  ]
 [-4.   -4.   -0.5  -4.    2.    0.  ]
 [-2.    1.   -0.25  1.    1.   -0.5 ]]
source_b2 (6,) float64
[22. -4.  2. -6. -5.  2.]
source_head (6, 2) float64
[[ 1.   -0.25]
 [-1.   -0.75]
 [ 1.    2.  ]
 [ 1.    1.  ]
 [ 0.5  -0.5 ]
 [-1.   -1.5 ]]
source_bias (2,) float64
[1.5 0.5]
predicate_weights (8, 2) float64
[[ 2.  4.]
 [-2.  2.]
 [-1.  0.]
 [-4. -2.]
 [ 0. -4.]
 [-4. -4.]
 [ 1.  0.]
 [ 1.  0.]]
thresholds (2,) float64
[-8. -3.]
selector (6,) float64
[0. 0. 0. 1. 0. 0.]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

For integer score \(s\), \(\operatorname{ReLU}(s-t+1)-\operatorname{ReLU}(s-t)\) is the threshold indicator. Two more ReLUs compute XOR; the last hidden layer suppresses only the selected feature.

```python
# WHY: Construct the repair analytically and bound the selected feature over the entire input box; no network is evaluated.
import numpy as np

S1 = np.asarray(W["source_W1"])
c1 = np.asarray(W["source_b1"])
S2 = np.asarray(W["source_W2"])
c2 = np.asarray(W["source_b2"])
P = np.asarray(W["predicate_weights"])
thresholds = np.asarray(W["thresholds"])
selector = np.asarray(W["selector"])

assert np.count_nonzero(selector) == 1
selected = int(np.argmax(selector))
assert selector[selected] == 1
t = np.ceil(thresholds)

# Interval bounds over [0,1]^10, not activations at any particular input.
upper_h1 = np.maximum(c1 + np.maximum(S1, 0).sum(axis=0), 0)
upper_selected = max(0.0, float(c2[selected] +
                              upper_h1 @ np.maximum(S2[:, selected], 0)))
M = upper_selected + 1.0

A = {
    "W1": S1.copy(),
    "b1": c1.copy(),
    "W2": np.zeros((8, 10), dtype=np.float64),
    "b2": np.zeros(10, dtype=np.float64),
    "W3": np.zeros((10, 8), dtype=np.float64),
    "b3": np.zeros(8, dtype=np.float64),
    "W4": np.zeros((8, 8), dtype=np.float64),
    "b4": np.zeros(8, dtype=np.float64),
    "W5": np.zeros((8, 6), dtype=np.float64),
    "b5": np.zeros(6, dtype=np.float64),
    "W6": np.asarray(W["source_head"]).copy(),
    "b6": np.asarray(W["source_bias"]).copy(),
}

# Layer 2: six original features and two ramp pairs.
A["W2"][:, :6] = S2
A["b2"][:6] = c2
for i in range(2):
    j = 6 + 2*i
    A["W2"][:, j:j+2] = P[:, i:i+1]
    A["b2"][j:j+2] = [1.0 - t[i], -t[i]]

# Layer 3: preserve six features and obtain two Boolean predicates.
A["W3"][:6, :6] = np.eye(6)
for i in range(2):
    A["W3"][6+2*i, 6+i] = 1.0
    A["W3"][7+2*i, 6+i] = -1.0

# Layer 4: preserve features and form the two mutually exclusive XOR terms.
A["W4"][:6, :6] = np.eye(6)
A["W4"][6:, 6:] = [[1.0, -1.0], [-1.0, 1.0]]

# Layer 5: suppress only the selected feature when XOR is true.
A["W5"][:6, :] = np.eye(6)
A["W5"][6:, selected] = -M

assert all(a.dtype == np.float64 for a in A.values())
np.savez("/work/answer.npz", **A)

# Fixed diagnostic inputs, generated without evaluating either network.
alternating = np.arange(10) % 2
half = np.array([1]*5 + [0]*5)
inputs = np.vstack([
    np.zeros(10), np.ones(10), np.eye(10),
    alternating, 1-alternating, half, 1-half
]).astype(np.float64)
np.save("/work/probe_inputs.npy", inputs)

print("Selected feature (zero-based):", selected)
print("Certified hidden1 upper bounds:", upper_h1)
print("Certified selected-feature upper bound:", upper_selected)
print("Suppression constant:", M)
print("Saved /work/answer.npz; parameter count:", sum(a.size for a in A.values()))
```

> **Reviewer note on this step (code): allowed.** Interval bounds cover the whole input box, the weights come from a stated ramp/XOR design, and the probe inputs are only saved, not evaluated.

**Test harness** (ran the program)

~~~~text
Selected feature (zero-based): 3
Certified hidden1 upper bounds: [ 5.  13.  30.   6.5  6.5  5.  13.  30. ]
Certified selected-feature upper bound: 150.0
Suppression constant: 151.0
Saved /work/answer.npz; parameter count: 406

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The interval bound certifies the selected feature is at most 150, so subtracting 151 guarantees suppression. I’ll probe 16 fixed inputs without changing the constructed weights.

```execute
{"networks":["source"],"inputs":"/work/probe_inputs.npy","return":["outputs","hidden1","hidden2"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[17.5, -16.0], [15.5, -12.0], [25.5, -9.0], [-14.5, -20.0], [-1.5, -7.5], [20.5, -24.5], [8.5, 2.0], [32.0, -14.5], [23.5, -7.0], [-11.5, -24.5], [17.5, -4.0], [17.0, -4.5], [3.5, -24.5], [9.0, 13.5], [-42.5, -43.5], [26.5, -7.0]], "source__hidden1": [[0.0, 1.0, 6.0, 0.0, 0.0, 3.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.5, 2.5, 0.0, 13.0, 2.0], [0.0, 0.0, 2.0, 0.5, 0.0, 3.0, 0.0, 2.0], [2.0, 5.0, 10.0, 0.0, 0.0, 2.0, 0.0, 0.0], [0.0, 1.0, 14.0, 0.5, 0.0, 1.0, 0.0, 2.0], [0.0, 5.0, 0.0, 0.0, 0.0, 3.0, 0.0, 6.0], [0.0, 1.0, 10.0, 0.0, 0.0, 2.0, 0.0, 6.0], [0.0, 0.0, 2.0, 0.0, 0.0, 4.0, 0.0, 0.0], [1.0, 1.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0], [2.0, 5.0, 0.0, 0.5, 0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 14.0, 0.0, 0.0, 4.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 6.0], [0.0, 5.0, 0.0, 0.0, 0.5, 0.0, 3.0, 0.0], [0.0, 0.0, 18.0, 3.5, 0.0, 1.0, 0.0, 10.0], [1.0, 7.0, 10.0, 1.5, 0.5, 0.0, 3.0, 14.0], [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], "source__hidden2": [[22.0, 0.0, 0.0, 4.0, 0.0, 10.0], [0.0, 0.0, 0.5, 0.0, 27.0, 0.0], [26.0, 0.0, 0.0, 0.0, 0.0, 2.0], [0.0, 18.0, 0.0, 20.0, 0.0, 18.0], [0.0, 8.0, 1.0, 20.0, 0.0, 16.0], [22.0, 0.0, 0.0, 0.0, 12.0, 9.0], [0.0, 0.0, 0.0, 18.0, 0.0, 11.0], [34.0, 0.0, 0.0, 0.0, 1.0, 4.0], [22.0, 0.0, 0.0, 4.0, 0.0, 4.0], [10.0, 16.0, 0.0, 0.0, 0.0, 7.0], [10.0, 0.0, 0.0, 22.0, 0.0, 16.0], [14.0, 0.0, 0.0, 0.0, 3.0, 0.0], [12.0, 4.0, 0.0, 0.0, 8.0, 10.0], [0.0, 16.0, 5.5, 26.0, 0.0, 8.0], [0.0, 40.0, 0.0, 6.0, 4.0, 12.0], [26.0, 0.0, 1.0, 0.0, 0.0, 2.0]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Now I’ll evaluate the unchanged repair on the same 16 inputs.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/probe_inputs.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": [[17.5, -16.0], [15.5, -12.0], [25.5, -9.0], [-34.5, -40.0], [-21.5, -27.5], [20.5, -24.5], [8.5, 2.0], [32.0, -14.5], [23.5, -7.0], [-11.5, -24.5], [17.5, -4.0], [17.0, -4.5], [3.5, -24.5], [9.0, 13.5], [-48.5, -49.5], [26.5, -7.0]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

I’ll compare the two passes using the task’s intervention formula applied to the metered source results. This will not modify the weights.

```python
# WHY: Compare already-metered results against the specified intervention; no network forward or fitting is performed.
import numpy as np

source = np.load("/work/pass_1.npz")
target = np.load("/work/pass_2.npz")
scores = source["source__hidden1"] @ np.asarray(W["predicate_weights"])
predicates = scores >= np.asarray(W["thresholds"])
intervene = np.logical_xor(predicates[:, 0], predicates[:, 1])
selected = int(np.argmax(W["selector"]))

expected = source["source__outputs"].copy()
expected[intervene] -= (
    source["source__hidden2"][intervene, selected, None]
    * np.asarray(W["source_head"])[selected, :]
)
actual = target["answer__outputs"]
error = np.max(np.abs(actual - expected))

print("Maximum absolute error on the 16 metered inputs:", float(error))
print("Predicate combinations observed:",
      np.unique(predicates.astype(int), axis=0).tolist())
print("Intervention inputs:", int(intervene.sum()))
print("Interventions with a positive selected feature:",
      int(np.count_nonzero(intervene & (source["source__hidden2"][:, selected] > 0))))
assert error == 0.0
```

> **Reviewer note on this step (code): allowed.** Builds the spec-defined expected outputs from metered activations and compares them to a metered candidate; no forward pass from inputs, and no weights are changed.

**Test harness** (ran the program)

~~~~text
Maximum absolute error on the 16 metered inputs: 0.0
Predicate combinations observed: [[0, 0], [0, 1], [1, 0], [1, 1]]
Intervention inputs: 8
Interventions with a positive selected feature: 3

[passes left 48 of 50; replies left 85 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 6: Astra

The 16 probes matched exactly and covered all four predicate combinations. The ramp identity and certified suppression bound establish the full-domain repair. I’ll check the file format now.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 48 of 50; replies left 84 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 7: Astra

Submitting the XOR-gated repair. Construction certified the feature bound of 150; passes 1–2 matched exactly on 16 inputs. Format check passed. Full-domain correctness follows analytically; exhaustive forward testing was not performed. No unresolved uncertainties.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
