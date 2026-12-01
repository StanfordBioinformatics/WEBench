# Conversation: Switch between two networks with one input bit (5 input bits), case 01

| | |
|---|---|
| Task | [Switch between two networks with one input bit](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 8 |
| Test runs used | 4 of 50 |
| Thinking time | 3 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Computed per-unit upper bounds on each source's pre-activations over the inactive selector half from the weights (positive parts of non-selector rows plus bias/selector row), set big-M shifts M=max(bound,0)+1, subtracted M_L on the selector row for left units and added M_R to the selector row with bias -M_R for right units. Wo was concatenated, bo=left_bo, and skip[selector]=right_bo-left_bo. It then verified all 32 inputs against left/right via 4 EXECUTE passes.

**Rule check (followed the rules):** The merge was built analytically from weight-derived interval bounds over selector slices, with skip-based routing of the output biases. All network evaluation went through EXECUTE, and no fitting was done.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll gate each source’s ReLUs using weight-derived upper bounds, then use the selector’s skip coefficient to switch output biases. First I’ll inspect the supplied weights and selector.

```python
# WHY: Inspect supplied parameters and their scale without evaluating either network.
import numpy as np

names = [
    "left_W1", "left_b1", "left_Wo", "left_bo",
    "right_W1", "right_b1", "right_Wo", "right_bo",
    "selector_bit",
]
for name in names:
    a = np.asarray(W[name])
    print(name, "shape=", a.shape, "dtype=", a.dtype)
    print(a)
```

> **Reviewer note on this step (code): allowed.** Only prints the supplied weight arrays and does not evaluate either network.

**Test harness** (ran the program)

~~~~text
left_W1 shape= (5, 4) dtype= float64
[[ 1.75 -0.5   1.    1.25]
 [-0.75  0.75  0.   -1.25]
 [ 2.    0.5   0.    1.25]
 [-1.75 -0.75 -1.    2.  ]
 [ 2.   -1.5   0.    0.25]]
left_b1 shape= (4,) dtype= float64
[ 0.75 -1.   -0.5  -0.25]
left_Wo shape= (4, 1) dtype= float64
[[-1.  ]
 [-1.5 ]
 [-0.5 ]
 [ 0.75]]
left_bo shape= (1,) dtype= float64
[0.]
right_W1 shape= (5, 4) dtype= float64
[[-2.    1.25 -2.   -1.  ]
 [ 1.25  1.    1.    0.75]
 [-2.    1.75 -2.   -1.75]
 [-1.25 -1.75 -1.75 -2.  ]
 [ 2.    1.25  0.    0.  ]]
right_b1 shape= (4,) dtype= float64
[-0.5  -0.25  1.25  2.  ]
right_Wo shape= (4, 1) dtype= float64
[[-1.  ]
 [-1.  ]
 [ 0.75]
 [ 1.5 ]]
right_bo shape= (1,) dtype= float64
[0.75]
selector_bit shape= (1,) dtype= float64
[0.]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

For selector \(s\), I’ll use preactivations \(z_L-M_Ls\) and \(z_R-M_R(1-s)\). Weight-derived bounds choose shifts that make inactive units strictly negative while preserving active units. The skip routes the output biases.

```python
# WHY: Construct the merge analytically from weight bounds, certify the gating
# identities, and prepare Boolean inputs for later EXECUTE-only verification.
import numpy as np
from itertools import product
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
L = np.array(W["left_W1"], dtype=np.float64, copy=True)
R = np.array(W["right_W1"], dtype=np.float64, copy=True)
lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
lbo = np.array(W["left_bo"], dtype=np.float64, copy=True)
rbo = np.array(W["right_bo"], dtype=np.float64, copy=True)
selector = float(np.asarray(W["selector_bit"]).item())
s = int(selector)
assert selector == s and 0 <= s < L.shape[0]
other = np.arange(L.shape[0]) != s

# Upper bounds over each source's entire inactive selector slice.
upper_left = lb + L[s] + np.maximum(L[other], 0).sum(axis=0)
upper_right = rb + np.maximum(R[other], 0).sum(axis=0)
M_left = np.maximum(upper_left, 0) + 1.0
M_right = np.maximum(upper_right, 0) + 1.0

Lg, Rg = L.copy(), R.copy()
Lg[s] -= M_left
Rg[s] += M_right
rbg = rb - M_right

# Coefficient identities on the active slices; no network evaluation.
assert np.array_equal(Lg[other], L[other])
assert np.array_equal(Rg[other], R[other])
assert np.array_equal(Rg[s] + rbg, R[s] + rb)
assert np.all(upper_left - M_left <= -1.0)
assert np.all(upper_right - M_right <= -1.0)

skip = np.zeros((L.shape[0], 1), dtype=np.float64)
skip[s, 0] = rbo[0] - lbo[0]
np.savez(
    "/work/answer.npz",
    W1=np.concatenate([Lg, Rg], axis=1),
    b1=np.concatenate([lb, rbg]),
    Wo=np.concatenate([
        np.asarray(W["left_Wo"], dtype=np.float64),
        np.asarray(W["right_Wo"], dtype=np.float64)
    ], axis=0),
    bo=lbo,
    skip=skip,
)

print("selector:", s)
print("left shifts:", M_left)
print("right shifts:", M_right)
print("inactive left upper bounds:", upper_left - M_left)
print("inactive right upper bounds:", upper_right - M_right)

# Generate inputs only; networks will be evaluated exclusively by EXECUTE.
X = np.array(list(product([0.0, 1.0], repeat=L.shape[0])), dtype=np.float64)
for value, name in [(0, "left"), (1, "right")]:
    rows = X[X[:, s] == value]
    for part in range(2):
        path = f"/work/{name}_inputs_{part}.npy"
        np.save(path, rows[part * 8:(part + 1) * 8])
        print("saved", path)
print("saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** The shifts come from interval upper bounds over whole selector slices of the Boolean domain, and the weights are built analytically; the code only generates input files and runs no forward pass.

**Test harness** (ran the program)

~~~~text
selector: 0
left shifts: [7.5 1.  1.5 5.5]
right shifts: [3.75 4.75 3.25 3.75]
inactive left upper bounds: [-1.   -1.25 -1.   -1.  ]
inactive right upper bounds: [-1. -1. -1. -1.]
saved /work/left_inputs_0.npy
saved /work/left_inputs_1.npy
saved /work/right_inputs_0.npy
saved /work/right_inputs_1.npy
saved /work/answer.npz

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

Verification pass 1 compares the candidate with the left network on the first eight selector-zero inputs.

```execute
{"networks":["left","/work/answer.npz"],"inputs":"/work/left_inputs_0.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** A metered EXECUTE verification pass.

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"left__outputs": [[-0.75], [-2.75], [1.3125], [0.5], [-2.0], [-3.8125], [1.25], [-0.5625]], "answer__outputs": [[-0.75], [-2.75], [1.3125], [0.5], [-2.0], [-3.8125], [1.25], [-0.5625]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Verification pass 2 covers the remaining eight selector-zero inputs.

```execute
{"networks":["left","/work/answer.npz"],"inputs":"/work/left_inputs_1.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** A metered EXECUTE pass; the weights were not changed afterwards.

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"left__outputs": [[0.0], [-2.0], [0.375], [0.3125], [-2.375], [-4.0], [1.0625], [-0.75]], "answer__outputs": [[0.0], [-2.0], [0.375], [0.3125], [-2.375], [-4.0], [1.0625], [-0.75]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

Verification pass 3 compares against the right network on the first eight selector-one inputs.

```execute
{"networks":["right","/work/answer.npz"],"inputs":"/work/right_inputs_0.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** A metered EXECUTE pass.

**Test harness** (test run)

~~~~text
Pass 3: 8 inputs x 2 networks = 16 samples.
{"right__outputs": [[1.25], [0.0], [0.75], [0.25], [-2.0], [-3.25], [-0.25], [-1.5]], "answer__outputs": [[1.25], [0.0], [0.75], [0.25], [-2.0], [-3.25], [-0.25], [-1.5]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 85 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 6: Astra

Verification pass 4 covers the remaining eight selector-one inputs, completing the Boolean domain.

```execute
{"networks":["right","/work/answer.npz"],"inputs":"/work/right_inputs_1.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** A metered EXECUTE pass; nothing was fitted to its results.

**Test harness** (test run)

~~~~text
Pass 4: 8 inputs x 2 networks = 16 samples.
{"right__outputs": [[1.5625], [-0.4375], [0.5], [-0.75], [-3.0], [-4.25], [-1.25], [-2.5]], "answer__outputs": [[1.5625], [-0.4375], [0.5], [-0.75], [-3.0], [-4.25], [-1.25], [-2.5]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 84 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 7: Astra

EXECUTE passes 1–4 matched the required source outputs exactly on all 32 binary inputs. I’ll now check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 46 of 50; replies left 83 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 8: Astra

The merge uses selector-gated ReLUs and skip-based bias routing. EXECUTE passes 1–4 matched exactly on all 32 inputs; CHECK passed. No unresolved uncertainties.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
