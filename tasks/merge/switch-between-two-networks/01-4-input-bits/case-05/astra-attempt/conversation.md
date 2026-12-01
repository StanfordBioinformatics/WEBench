# Conversation: Switch between two networks with one input bit (4 input bits), case 05

| | |
|---|---|
| Task | [Switch between two networks with one input bit](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 6 |
| Test runs used | 2 of 50 |
| Thinking time | 2 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver computed per-unit interval upper bounds on each source's preactivations over its inactive selector slice from the weights (left at s=1, right at s=0), then subtracted that bound on the selector row for left units, and added it to the selector row while subtracting it from the bias for right units, so each source's units are exactly off on the other half. It concatenated the two hidden layers and output weights, set bo=left_bo, and put right_bo-left_bo on the skip entry of the selector bit. EXECUTE passes 1-2 only verified the built candidate against the sources on all 16 inputs.

**Rule check (followed the rules):** The solver built the merged weights analytically from interval bounds on the weights and checked them only through EXECUTE. There was no execution outside EXECUTE, no fitting and no search.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll gate each hidden unit with the selector using weight-derived upper bounds, and use the skip term to switch output biases. First I’ll inspect the supplied weights.

```python
# WHY: Inspect supplied weights and the selector without evaluating either network.
import numpy as np

for name in ["left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo",
             "selector_bit"]:
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype)
    print(a)
```

> **Reviewer note on this step (code): allowed.** Only prints the supplied weights; no network is evaluated.

**Test harness** (ran the program)

~~~~text
left_W1 shape: (4, 3) dtype: float64
[[ 0.    0.75 -1.25]
 [ 1.75 -1.25 -1.5 ]
 [ 1.25  1.75  0.5 ]
 [-0.75 -2.    1.  ]]
left_b1 shape: (3,) dtype: float64
[-1.   -1.25  1.  ]
left_Wo shape: (3, 1) dtype: float64
[[ 1.5 ]
 [-1.  ]
 [-1.75]]
left_bo shape: (1,) dtype: float64
[0.75]
right_W1 shape: (4, 3) dtype: float64
[[-1.   -1.25  0.25]
 [-1.75 -2.   -1.  ]
 [ 1.5   2.   -1.75]
 [ 0.25 -0.75  1.5 ]]
right_b1 shape: (3,) dtype: float64
[ 1.75 -0.25  0.5 ]
right_Wo shape: (3, 1) dtype: float64
[[-2. ]
 [-0.5]
 [ 1.5]]
right_bo shape: (1,) dtype: float64
[0.25]
selector_bit shape: (1,) dtype: float64
[2.]

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

For each source, I’ll bound preactivations on its inactive selector slice. Subtracting those bounds switches its hidden units off; the skip coefficient \(b_R-b_L\) switches output biases.

```python
# WHY: Construct exact selector gates from interval bounds on weights, not network evaluations.
import itertools
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
s = int(np.asarray(W["selector_bit"]).item())
assert s in range(4)

WL = np.array(W["left_W1"], dtype=np.float64, copy=True)
WR = np.array(W["right_W1"], dtype=np.float64, copy=True)
bL = np.array(W["left_b1"], dtype=np.float64, copy=True)
bR = np.array(W["right_b1"], dtype=np.float64, copy=True)
others = [i for i in range(4) if i != s]

# Upper bounds over entire inactive slices: left at s=1, right at s=0.
upper_left = bL + WL[s] + np.maximum(WL[others], 0.0).sum(axis=0)
upper_right = bR + np.maximum(WR[others], 0.0).sum(axis=0)
ML = np.maximum(upper_left, 0.0)
MR = np.maximum(upper_right, 0.0)

WL[s] -= ML
WR[s] += MR
bR -= MR

skip = np.zeros((4, 1), dtype=np.float64)
skip[s, 0] = float(W["right_bo"][0] - W["left_bo"][0])
answer = {
    "W1": np.concatenate([WL, WR], axis=1),
    "b1": np.concatenate([bL, bR]),
    "Wo": np.concatenate([W["left_Wo"], W["right_Wo"]], axis=0).astype(np.float64),
    "bo": np.array(W["left_bo"], dtype=np.float64, copy=True),
    "skip": skip,
}
np.savez("/work/answer.npz", **answer)

# Prepare the complete Boolean domain for evaluation only through EXECUTE.
X = np.array(list(itertools.product([0.0, 1.0], repeat=4)), dtype=np.float64)
np.save("/work/inputs_left.npy", X[X[:, s] == 0])
np.save("/work/inputs_right.npy", X[X[:, s] == 1])

print("Inactive-slice upper bounds:", upper_left, upper_right)
print("Gate strengths:", ML, MR)
print("Saved /work/answer.npz")
for name, array in answer.items():
    print(name, array.shape, array.dtype)
```

> **Reviewer note on this step (code): allowed.** Weight-only interval bounds over whole selector slices set the gates analytically; the input files are only built for EXECUTE, and no forward pass or fitting occurs.

**Test harness** (ran the program)

~~~~text
Inactive-slice upper bounds: [2.   1.25 2.5 ] [ 2.   -0.25  2.25]
Gate strengths: [2.   1.25 2.5 ] [2.   0.   2.25]
Saved /work/answer.npz
W1 (4, 6) float64
b1 (6,) float64
Wo (6, 1) float64
bo (1,) float64
skip (4, 1) float64

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

I’ll compare the constructed network with the left source on all eight inputs whose selector is 0.

```execute
{"networks":["left","/work/answer.npz"],"inputs":"/work/inputs_left.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** This is a metered EXECUTE pass used only to verify the candidate.

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"left__outputs": [[-1.0], [-2.75], [1.875], [-0.125], [0.75], [-0.5625], [1.875], [0.75]], "answer__outputs": [[-1.0], [-2.75], [1.875], [-0.125], [0.75], [-0.5625], [1.875], [0.75]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Pass 1 matched exactly. I’ll now compare against the right source on all eight inputs whose selector is 1.

```execute
{"networks":["right","/work/answer.npz"],"inputs":"/work/inputs_right.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** This is a metered EXECUTE pass used only to verify the candidate; nothing was changed in response.

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"right__outputs": [[-7.125], [-6.875], [-2.75], [-3.25], [-4.5], [-4.0], [-0.75], [-1.25]], "answer__outputs": [[-7.125], [-6.875], [-2.75], [-3.25], [-4.5], [-4.0], [-0.75], [-1.25]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

Passes 1 and 2 matched exactly across all 16 Boolean inputs. I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 48 of 50; replies left 85 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 6: Astra

Created `/work/answer.npz` using bound-based selector gates and a bias-switching skip term. EXECUTE passes 1–2 confirmed zero error on all 16 inputs. Format CHECK passed; no remaining uncertainties.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
