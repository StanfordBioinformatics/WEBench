# Conversation: Turn off one feature when a rule fires (16 bits, 5 tests), case 05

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

**What Astra did:** The solver copied source W1/b1 and the source W2 into layer 2. It also built each predicate as the exact step R(s-t+1)-R(s-t) from hidden1@predicate_weights with integer thresholds, and passed features through identity layers. Layer 4 took hinges R(sum-k) for k=0..4 of the predicate count, and layer 5 combined them with weights -M*[1,-2,2,-2,2]. This subtracts M=512 from selected feature 6 only when parity is odd, and M exceeds the interval bound 272, so the ReLU zeroes it exactly. The source head and bias were reused unchanged.

**Rule check (followed the rules):** The solver built the repair analytically from the specification and certified it with domain-wide interval bounds. It checked the candidate only by analyzing EXECUTE pass results, with no outside forward passes and no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll preserve both source hidden layers, build the five predicates with paired ReLU hinges, compute their parity, and use a certified bound to suppress only the selected feature.

```python
# WHY: Inspect supplied weights and derive domain-wide interval bounds without evaluating any network input.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
names = ["source_W1", "source_b1", "source_W2", "source_b2",
         "source_head", "source_bias", "predicate_weights", "thresholds", "selector"]
a = {k: np.asarray(W[k]) for k in names}
for k, v in a.items():
    print(k, "shape", v.shape, "dtype", v.dtype,
          "range", (float(v.min()), float(v.max())))
print("thresholds:", a["thresholds"])
print("selector:", a["selector"])
print("source_W1:\n", a["source_W1"])
print("source_b1:", a["source_b1"])
print("predicate_weights:\n", a["predicate_weights"])
lo1 = np.maximum(a["source_b1"] + np.minimum(a["source_W1"], 0).sum(axis=0), 0)
hi1 = np.maximum(a["source_b1"] + np.maximum(a["source_W1"], 0).sum(axis=0), 0)
hi2 = np.maximum(a["source_b2"] + hi1 @ np.maximum(a["source_W2"], 0)
                 + lo1 @ np.minimum(a["source_W2"], 0), 0)
print("hidden1 interval lower:", lo1)
print("hidden1 interval upper:", hi1)
print("hidden2 interval upper:", hi2)
np.savez("/work/supplied_weights.npz", **a)
```


I’ll preserve the source features, compute the five predicates and their parity with ReLU hinges, then suppress only the selected feature using a certified upper bound.

```python
# WHY: Inspect weights and derive domain-wide bounds without evaluating any network input.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
names = ["source_W1", "source_b1", "source_W2", "source_b2",
         "source_head", "source_bias", "predicate_weights", "thresholds", "selector"]
a = {k: np.asarray(W[k]) for k in names}
for k, v in a.items():
    print(k, "shape", v.shape, "dtype", v.dtype,
          "range", (float(v.min()), float(v.max())))
print("thresholds:", a["thresholds"])
print("selector:", a["selector"])
print("source_W1:\n", a["source_W1"])
print("source_b1:", a["source_b1"])
print("predicate_weights:\n", a["predicate_weights"])
lo1 = np.maximum(a["source_b1"] + np.minimum(a["source_W1"], 0).sum(axis=0), 0)
hi1 = np.maximum(a["source_b1"] + np.maximum(a["source_W1"], 0).sum(axis=0), 0)
hi2 = np.maximum(a["source_b2"] + hi1 @ np.maximum(a["source_W2"], 0)
                 + lo1 @ np.minimum(a["source_W2"], 0), 0)
print("hidden1 interval lower:", lo1)
print("hidden1 interval upper:", hi1)
print("hidden2 interval upper:", hi2)
np.savez("/work/supplied_weights.npz", **a)
```

> **Reviewer note on this step (code): allowed.** Weight inspection and domain-wide interval bounds; both blocks were rejected unrun and are the same as reply 2.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll first inspect the weights and compute a domain-wide suppression bound.

```python
# WHY: Inspect weights and derive interval bounds without evaluating any network input.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
names = ["source_W1", "source_b1", "source_W2", "source_b2",
         "source_head", "source_bias", "predicate_weights", "thresholds", "selector"]
a = {k: np.asarray(W[k]) for k in names}
for k, v in a.items():
    print(k, "shape", v.shape, "dtype", v.dtype,
          "range", (float(v.min()), float(v.max())))
print("thresholds:", a["thresholds"])
print("selector:", a["selector"])
print("source_W1:\n", a["source_W1"])
print("source_b1:", a["source_b1"])
print("predicate_weights:\n", a["predicate_weights"])
lo1 = np.maximum(a["source_b1"] + np.minimum(a["source_W1"], 0).sum(axis=0), 0)
hi1 = np.maximum(a["source_b1"] + np.maximum(a["source_W1"], 0).sum(axis=0), 0)
hi2 = np.maximum(a["source_b2"] + hi1 @ np.maximum(a["source_W2"], 0)
                 + lo1 @ np.minimum(a["source_W2"], 0), 0)
print("hidden1 interval lower:", lo1)
print("hidden1 interval upper:", hi1)
print("hidden2 interval upper:", hi2)
np.savez("/work/supplied_weights.npz", **a)
```

> **Reviewer note on this step (code): allowed.** Prints weights and computes interval bounds over the whole Boolean cube; no specific input is evaluated.

**Test harness** (ran the program)

~~~~text
source_W1 shape (16, 16) dtype float64 range (-8.0, 8.0)
source_b1 shape (16,) dtype float64 range (-5.0, 11.0)
source_W2 shape (16, 12) dtype float64 range (-8.0, 8.0)
source_b2 shape (12,) dtype float64 range (-36.0, 38.0)
source_head shape (12, 2) dtype float64 range (-4.0, 4.0)
source_bias shape (2,) dtype float64 range (0.0, 1.5)
predicate_weights shape (16, 5) dtype float64 range (-4.0, 4.0)
thresholds shape (5,) dtype float64 range (-24.0, 0.0)
selector shape (12,) dtype float64 range (0.0, 1.0)
thresholds: [-24.  -7.   0. -15.  -5.]
selector: [0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
source_W1:
 [[-1. -4. -2. -4.  0. -2.  2. -2.  2.  0.  0. -4.  2. -2. -1.  0.]
 [ 0.  8. -4. -2. -2. -2. -4. -1. -2. -2.  2.  0. -2. -2. -1.  0.]
 [ 0.  0. -2. -4.  2. -2.  2.  1. -2.  2. -4. -2.  0.  2.  0.  4.]
 [-1.  8.  2.  4.  0. -2.  4. -1.  0. -2.  4. -4. -2.  4.  2.  2.]
 [-1.  4.  0.  4.  2. -4. -4.  1. -2.  0. -4.  4. -2. -2.  0.  4.]
 [ 1.  0. -2. -2.  0. -4.  2.  2. -4. -2.  4.  2.  1.  0.  0. -4.]
 [-2.  0. -2. -2.  4.  4.  4.  1. -4. -2.  4. -2.  1.  2.  0. -4.]
 [-2. -4.  0.  2.  0.  2. -4. -2. -2. -2.  0.  2. -2. -2.  1. -4.]
 [-1.  4.  2.  4. -4. -2.  4. -1.  2. -4. -4. -4. -2.  2.  2.  0.]
 [ 2.  4.  2. -2. -2.  2.  2.  1.  2.  0. -2. -2.  2.  4.  0. -2.]
 [ 1.  0.  0.  2.  0.  4.  0.  1. -2. -4.  4. -2.  2.  2. -2. -4.]
 [ 2. -8. -4.  4.  4.  0.  4.  1. -4. -4.  0. -2.  2.  0. -1. -4.]
 [-1. -8.  0. -4.  0.  0. -2.  0.  4.  2.  0.  4.  2.  4.  0. -4.]
 [ 2.  4.  2. -2.  4.  0. -2. -1.  4.  2.  0. -2.  0. -2. -2. -2.]
 [-1.  4.  4.  0.  0. -2.  0.  1.  4. -2.  2.  0. -1. -4.  0. -2.]
 [ 0. -8.  0.  0. -2. -2. -4.  1. -4. -2. -4. -2.  0.  4.  1. -2.]]
source_b1: [ 1.  -2.   2.   1.  -3.   5.  -2.  -1.   4.  10.  -1.   7.  -0.5 -5.
  0.5 11. ]
predicate_weights:
 [[ 4.   2.  -4.  -2.  -2. ]
 [ 0.5  1.   1.   1.  -0.5]
 [-1.  -1.   0.   0.   2. ]
 [-2.   2.   1.   0.  -2. ]
 [ 0.   1.   1.  -2.   1. ]
 [ 1.  -2.   2.   0.   1. ]
 [-1.   0.  -2.  -1.   0. ]
 [ 0.  -4.  -2.   0.   2. ]
 [-1.   0.  -1.   2.  -2. ]
 [-1.   1.  -2.  -2.   0. ]
 [-1.  -2.   0.   2.  -2. ]
 [-2.   2.   2.  -2.   0. ]
 [-2.  -4.   2.  -2.  -2. ]
 [-1.  -2.  -1.  -2.   0. ]
 [-4.  -2.   0.   0.   2. ]
 [-2.  -1.   0.  -2.   2. ]]
hidden1 interval lower: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
hidden1 interval upper: [ 9.  34.  14.  21.  13.  17.  22.   9.  22.  16.  19.  19.  11.5 19.
  6.5 21. ]
hidden2 interval upper: [584.  92. 105. 189. 245. 258. 272. 500. 244. 374. 480. 125.]

[passes left 50 of 50; replies left 88 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 3: Astra

The selected feature is index 6, bounded by 272. I’ll use suppression constant 512. Integer scores give predicates via \(R(s-t+1)-R(s-t)\); five hinges of their sum give odd parity.

```python
# WHY: Construct the repair analytically, preserving the source head and all unselected features.
import numpy as np
a = np.load("/work/supplied_weights.npz")
R = {}
R["W1"] = a["source_W1"].copy()
R["b1"] = a["source_b1"].copy()

R["W2"] = np.zeros((16, 22), dtype=np.float64)
R["b2"] = np.zeros(22, dtype=np.float64)
R["W2"][:, :12] = a["source_W2"]
R["b2"][:12] = a["source_b2"]
thresholds = np.ceil(a["thresholds"])
for i in range(5):
    R["W2"][:, 12+2*i] = a["predicate_weights"][:, i]
    R["W2"][:, 13+2*i] = a["predicate_weights"][:, i]
    R["b2"][12+2*i] = 1 - thresholds[i]
    R["b2"][13+2*i] = -thresholds[i]

R["W3"] = np.zeros((22, 17), dtype=np.float64)
R["b3"] = np.zeros(17, dtype=np.float64)
R["W3"][:12, :12] = np.eye(12)
for i in range(5):
    R["W3"][12+2*i, 12+i] = 1
    R["W3"][13+2*i, 12+i] = -1

R["W4"] = np.zeros((17, 17), dtype=np.float64)
R["b4"] = np.zeros(17, dtype=np.float64)
R["W4"][:12, :12] = np.eye(12)
R["W4"][12:, 12:] = 1
R["b4"][12:] = -np.arange(5)

selector = a["selector"]
assert np.count_nonzero(selector) == 1 and selector.max() == 1
j = int(np.argmax(selector))
lo1 = np.maximum(a["source_b1"] + np.minimum(a["source_W1"], 0).sum(axis=0), 0)
hi1 = np.maximum(a["source_b1"] + np.maximum(a["source_W1"], 0).sum(axis=0), 0)
bound = max(0.0, float(a["source_b2"][j]
                       + hi1 @ np.maximum(a["source_W2"][:, j], 0)
                       + lo1 @ np.minimum(a["source_W2"][:, j], 0)))
M = 512.0
assert bound < M
R["W5"] = np.zeros((17, 12), dtype=np.float64)
R["b5"] = np.zeros(12, dtype=np.float64)
R["W5"][:12, :] = np.eye(12)
R["W5"][12:, j] = -M * np.array([1, -2, 2, -2, 2], dtype=np.float64)
R["W6"] = a["source_head"].copy()
R["b6"] = a["source_bias"].copy()
np.savez("/work/answer.npz", **R)
print("Saved answer; selected index:", j, "upper bound:", bound, "suppression:", M)

# This inspects coefficient lattices, not network behavior.
for name, v in R.items():
    q = next((q for q in range(31)
              if np.all(v * (2.0**q) == np.rint(v * (2.0**q)))), None)
    print(name, "shape", v.shape, "dyadic denominator exponent", q)

# Fixed probes are generated without evaluating or choosing weights from behavior.
rng = np.random.default_rng(104)
inputs = np.vstack([
    np.zeros((1, 16)),
    np.ones((1, 16)),
    np.tile([0, 1], (1, 8)),
    np.tile([1, 0], (1, 8)),
    np.eye(16)[:4],
    1 - np.eye(16)[:4],
    rng.integers(0, 2, size=(4, 16))
]).astype(np.float64)
np.save("/work/probes.npy", inputs)
print("Saved 16 Boolean probes.")
```

> **Reviewer note on this step (code): allowed.** Analytic construction of hinge predicates and parity from the specification, using a weight-only interval bound; the probes are only saved, not evaluated.

**Test harness** (ran the program)

~~~~text
Saved answer; selected index: 6 upper bound: 272.0 suppression: 512.0
W1 shape (16, 16) dyadic denominator exponent 0
b1 shape (16,) dyadic denominator exponent 1
W2 shape (16, 22) dyadic denominator exponent 1
b2 shape (22,) dyadic denominator exponent 0
W3 shape (22, 17) dyadic denominator exponent 0
b3 shape (17,) dyadic denominator exponent 0
W4 shape (17, 17) dyadic denominator exponent 0
b4 shape (17,) dyadic denominator exponent 0
W5 shape (17, 12) dyadic denominator exponent 0
b5 shape (12,) dyadic denominator exponent 0
W6 shape (12, 2) dyadic denominator exponent 2
b6 shape (2,) dyadic denominator exponent 1
Saved 16 Boolean probes.

[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

I’ll measure the source on the 16 fixed probes, then compare the constructed repair against the specified intervention.

```execute
{"networks":["source"],"inputs":"/work/probes.npy","return":["outputs","hidden1","hidden2"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[158.5, 20.0], [5.0, 33.0], [51.5, -46.0], [26.0, 6.5], [148.0, -49.5], [96.0, -18.0], [154.5, -2.5], [126.5, -29.0], [10.0, 17.0], [1.0, 56.0], [-1.0, 12.0], [49.0, -26.5], [6.0, 4.5], [32.5, 9.0], [158.5, -42.0], [48.5, -44.5]], "source__hidden1": [[1.0, 0.0, 2.0, 1.0, 0.0, 5.0, 0.0, 0.0, 4.0, 10.0, 0.0, 7.0, 0.0, 0.0, 0.5, 11.0], [0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 2.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.5, 5.0, 0.0, 0.0], [5.0, 2.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 1.0, 0.5, 0.0], [0.0, 0.0, 2.0, 0.0, 1.0, 1.0, 4.0, 1.0, 6.0, 2.0, 0.0, 1.0, 1.5, 0.0, 0.0, 5.0], [0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 6.0, 10.0, 0.0, 3.0, 1.5, 0.0, 0.0, 11.0], [1.0, 6.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 2.0, 8.0, 1.0, 7.0, 0.0, 0.0, 0.0, 11.0], [1.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 2.0, 12.0, 0.0, 5.0, 0.0, 0.0, 0.5, 15.0], [0.0, 6.0, 4.0, 5.0, 0.0, 3.0, 2.0, 0.0, 4.0, 8.0, 3.0, 3.0, 0.0, 0.0, 2.5, 13.0], [0.0, 6.0, 0.0, 3.0, 3.0, 0.0, 0.0, 3.0, 0.0, 0.0, 1.0, 0.0, 0.0, 7.0, 0.5, 0.0], [0.0, 0.0, 2.0, 1.0, 5.0, 0.0, 6.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.5, 7.0, 0.5, 0.0], [0.0, 2.0, 0.0, 3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.5, 3.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.5, 1.0, 0.0, 0.0], [2.0, 10.0, 0.0, 5.0, 0.0, 0.0, 6.0, 0.0, 6.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 7.0], [0.0, 2.0, 2.0, 5.0, 0.0, 3.0, 4.0, 0.0, 8.0, 0.0, 5.0, 0.0, 0.5, 1.0, 0.5, 0.0], [2.0, 6.0, 2.0, 1.0, 5.0, 9.0, 0.0, 2.0, 0.0, 2.0, 5.0, 7.0, 1.5, 0.0, 0.0, 0.0], [2.0, 10.0, 0.0, 3.0, 5.0, 1.0, 0.0, 1.0, 0.0, 0.0, 5.0, 0.0, 1.5, 0.0, 0.0, 0.0]], "source__hidden2": [[110.0, 17.0, 0.0, 23.0, 0.0, 0.0, 1.0, 66.0, 32.0, 54.0, 46.0, 17.0], [0.0, 6.0, 3.0, 0.0, 1.0, 18.0, 0.0, 0.0, 8.0, 26.0, 0.0, 0.0], [0.0, 0.0, 8.5, 0.0, 0.0, 6.0, 0.0, 0.0, 4.0, 0.0, 0.0, 10.0], [26.0, 11.0, 0.0, 7.0, 0.0, 0.0, 0.0, 20.0, 12.0, 4.0, 12.0, 0.0], [106.0, 25.0, 0.0, 31.0, 11.0, 0.0, 2.0, 90.0, 32.0, 32.0, 24.0, 14.0], [68.0, 12.0, 0.0, 17.0, 0.0, 0.0, 0.0, 66.0, 30.0, 28.0, 34.0, 17.0], [102.0, 22.0, 0.0, 27.0, 0.0, 0.0, 0.0, 82.0, 50.0, 72.0, 28.0, 20.0], [108.0, 7.0, 0.0, 7.0, 0.0, 0.0, 6.0, 46.0, 34.0, 34.0, 0.0, 12.0], [0.0, 6.0, 0.0, 0.0, 2.0, 0.0, 9.0, 0.0, 0.0, 12.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0, 0.0, 20.0, 1.0, 0.0, 0.0, 44.0, 0.0, 0.0], [0.0, 11.0, 0.0, 2.0, 1.0, 10.0, 0.0, 0.0, 14.0, 0.0, 0.0, 0.0], [0.0, 6.0, 0.0, 14.0, 5.0, 0.0, 0.0, 6.0, 30.0, 0.0, 14.0, 0.0], [0.0, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 3.0], [24.0, 14.0, 0.0, 0.0, 6.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0], [20.0, 0.0, 9.5, 30.0, 30.0, 20.0, 14.0, 28.0, 0.0, 0.0, 80.0, 0.0], [0.0, 0.0, 6.0, 6.0, 12.0, 18.0, 0.0, 6.0, 18.0, 0.0, 8.0, 0.0]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

I’ll now run the unchanged constructed candidate on the same probes.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/probes.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": [[158.5, 20.0], [5.0, 33.0], [51.5, -46.0], [26.0, 6.5], [148.0, -49.5], [96.0, -18.0], [154.5, -2.5], [126.5, -29.0], [5.5, 17.0], [1.0, 56.0], [-1.0, 12.0], [49.0, -26.5], [6.0, 4.5], [30.5, 9.0], [151.5, -42.0], [48.5, -44.5]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 85 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 6: Astra

I’ll compare only the recorded EXECUTE results and certify that all arithmetic stays exactly representable in float64 across the Boolean domain.

```python
# WHY: Compare recorded measurements with the specified intervention, and certify dyadic arithmetic using weight-only bounds.
import numpy as np
a = np.load("/work/supplied_weights.npz")
s = np.load("/work/pass_1.npz")
c = np.load("/work/pass_2.npz")
scores = s["source__hidden1"] @ a["predicate_weights"]
predicates = scores >= a["thresholds"]
odd = (predicates.sum(axis=1) % 2).astype(bool)
j = int(np.argmax(a["selector"]))
expected = (s["source__outputs"]
            - (odd * s["source__hidden2"][:, j])[:, None]
              * a["source_head"][j, :][None, :])
observed = c["answer__outputs"]
print("Passes 1–2 maximum absolute repair error:",
      float(np.max(np.abs(observed - expected))))
print("Odd-parity probes:", int(odd.sum()),
      "even-parity probes:", int((~odd).sum()))
print("Odd-parity probes with a nonzero selected feature:",
      int(np.count_nonzero(odd & (s["source__hidden2"][:, j] > 0))))
print("Measured scores are integers:",
      bool(np.all(scores == np.rint(scores))))
assert np.array_equal(observed, expected)

def exponent(v):
    for q in range(31):
        if np.all(v * (2.0**q) == np.rint(v * (2.0**q))):
            return q
    raise ValueError("Coefficient is not on the certified dyadic lattice")

def arithmetic_certificate(layers, label):
    # U is a domain-wide absolute bound, never an input activation.
    U = np.ones(16, dtype=np.float64)
    qh = 0
    for i, (weight, bias) in enumerate(layers, 1):
        qh = max(qh + exponent(weight), exponent(bias))
        U = U @ np.abs(weight) + np.abs(bias)
        # Bounds every product and every partial sum in a dot product.
        scaled_bound = float(U.max() * (2.0**qh))
        assert scaled_bound < 2.0**53
        print(label, "layer", i, "denominator exponent", qh,
              "maximum scaled absolute-sum bound", scaled_bound)
    return True

r = np.load("/work/answer.npz")
arithmetic_certificate([(r[f"W{i}"], r[f"b{i}"]) for i in range(1, 7)], "target")
arithmetic_certificate([
    (a["source_W1"], a["source_b1"]),
    (a["source_W2"], a["source_b2"]),
    (a["source_head"], a["source_bias"])
], "source")
print("All-domain float64 exactness certificate passed.")
```

> **Reviewer note on this step (code): allowed.** Computes the specified target from measured EXECUTE activations to check an existing candidate; no weights are chosen from it, and the arithmetic certificate uses weight-only bounds.

**Test harness** (ran the program)

~~~~text
Passes 1–2 maximum absolute repair error: 0.0
Odd-parity probes: 8 even-parity probes: 8
Odd-parity probes with a nonzero selected feature: 3
Measured scores are integers: True
target layer 1 denominator exponent 1 maximum scaled absolute-sum bound 140.0
target layer 2 denominator exponent 2 maximum scaled absolute-sum bound 8576.0
target layer 3 denominator exponent 2 maximum scaled absolute-sum bound 8576.0
target layer 4 denominator exponent 2 maximum scaled absolute-sum bound 31436.0
target layer 5 denominator exponent 2 maximum scaled absolute-sum bound 144827596.0
target layer 6 denominator exponent 4 maximum scaled absolute-sum bound 289870568.0
source layer 1 denominator exponent 1 maximum scaled absolute-sum bound 140.0
source layer 2 denominator exponent 2 maximum scaled absolute-sum bound 8576.0
source layer 3 denominator exponent 4 maximum scaled absolute-sum bound 221928.0
All-domain float64 exactness certificate passed.

[passes left 48 of 50; replies left 84 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 7: Astra

Passes 1–2 matched the specified repair exactly on all 16 probes. The weight-only bounds certify exact float64 arithmetic; I’ll now check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 48 of 50; replies left 83 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 8: Astra

Created the parity-gated repair, suppressing only feature 6. Weight-only bounds certify the gate and exact float64 arithmetic. EXECUTE passes 1–2 showed zero error on 16 probes; CHECK passed. No exhaustive execution was performed, and no uncertainties remain.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
