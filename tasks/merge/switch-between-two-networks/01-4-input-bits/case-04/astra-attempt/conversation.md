# Conversation: Switch between two networks with one input bit (4 input bits), case 04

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

**What Astra did:** Read selector index 3 from selector_bit, computed per-unit upper bounds on each source's pre-activations over the off branch from the weights (bias + positive weight sums), and set big-M penalties M = max(bound,0)+1. It subtracted ML on the selector row for left units and applied -MR*(1-s) for right units via the W1 row and bias, then concatenated the hidden layers and output weights. bo was set to left_bo and skip[s] = right_bo - left_bo.

**Rule check (followed the rules):** The solver built the merge from weight-derived interval bounds over the full binary domain and an analytic skip on the selector bit. It used EXECUTE only to verify, with no off-harness execution and no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights, then use pre-activation bounds to disable each source’s hidden units on the opposite selector branch. The input skip will switch the output bias.

```python
# WHY: Inspect supplied weights and selector metadata without running either network.
import numpy as np
for name in ("left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo",
             "selector_bit"):
    a = np.asarray(W[name])
    print(name, "shape=", a.shape, "dtype=", a.dtype)
    print(a)
```

> **Reviewer note on this step (code): allowed.** Only prints the supplied weights; no network is run.

**Test harness** (ran the program)

~~~~text
left_W1 shape= (4, 3) dtype= float64
[[-1.25 -0.5  -1.5 ]
 [ 1.75  0.25 -1.5 ]
 [ 1.75  1.5   0.25]
 [ 0.75  1.   -0.25]]
left_b1 shape= (3,) dtype= float64
[-1.   -1.75  2.  ]
left_Wo shape= (3, 1) dtype= float64
[[ 1.25]
 [-1.75]
 [ 0.5 ]]
left_bo shape= (1,) dtype= float64
[-0.25]
right_W1 shape= (4, 3) dtype= float64
[[ 1.75 -0.75 -0.75]
 [-1.25  1.25 -2.  ]
 [ 2.   -2.   -1.5 ]
 [-1.25 -1.5   1.5 ]]
right_b1 shape= (3,) dtype= float64
[-0.25  1.    0.5 ]
right_Wo shape= (3, 1) dtype= float64
[[-0.75]
 [-1.5 ]
 [-1.75]]
right_bo shape= (1,) dtype= float64
[-0.25]
selector_bit shape= (1,) dtype= float64
[3.]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The selector is input bit 3. I’ll subtract a safe bound from left pre-activations when it is 1, and from right pre-activations when it is 0. The active branch stays unchanged.

```python
# WHY: Construct the merge analytically from weight-derived bounds, and prepare
# Boolean inputs for EXECUTE verification. No network is evaluated here.
import numpy as np
from itertools import product

s = int(np.asarray(W["selector_bit"]).item())
L = np.array(W["left_W1"], dtype=np.float64, copy=True)
R = np.array(W["right_W1"], dtype=np.float64, copy=True)
lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
d = L.shape[0]
other = np.arange(d) != s

# Upper bounds on precisely the branches that must be disabled.
upper_left_off = lb + L[s, :] + np.maximum(L[other, :], 0.0).sum(axis=0)
upper_right_off = rb + np.maximum(R[other, :], 0.0).sum(axis=0)
ML = np.maximum(upper_left_off, 0.0) + 1.0
MR = np.maximum(upper_right_off, 0.0) + 1.0

# Left: z -> z - ML*s. Right: z -> z - MR*(1-s).
L[s, :] -= ML
R[s, :] += MR
rb -= MR

skip = np.zeros((d, 1), dtype=np.float64)
skip[s, 0] = (np.asarray(W["right_bo"]) - np.asarray(W["left_bo"])).item()

np.savez(
    "/work/answer.npz",
    W1=np.concatenate((L, R), axis=1),
    b1=np.concatenate((lb, rb)),
    Wo=np.concatenate((np.asarray(W["left_Wo"]), np.asarray(W["right_Wo"])), axis=0).astype(np.float64),
    bo=np.array(W["left_bo"], dtype=np.float64, copy=True),
    skip=skip,
)

inputs = np.array(list(product((0.0, 1.0), repeat=d)), dtype=np.float64)
np.save("/work/selector0.npy", inputs[inputs[:, s] == 0.0])
np.save("/work/selector1.npy", inputs[inputs[:, s] == 1.0])

print("Left off-branch upper bounds:", upper_left_off)
print("Right off-branch upper bounds:", upper_right_off)
print("Left penalties:", ML)
print("Right penalties:", MR)
print("Gated off-branch upper bounds:", upper_left_off - ML, upper_right_off - MR)
print("Wrote /work/answer.npz and both verification input files.")
```

> **Reviewer note on this step (code): allowed.** Interval bounds over the whole binary domain come from the weights alone, and the merge is built analytically; generating input files does not evaluate any network.

**Test harness** (ran the program)

~~~~text
Left off-branch upper bounds: [3.25 1.   2.  ]
Right off-branch upper bounds: [3.5  2.25 0.5 ]
Left penalties: [4.25 2.   3.  ]
Right penalties: [4.5  3.25 1.5 ]
Gated off-branch upper bounds: [-1. -1. -1.] [-1. -1. -1.]
Wrote /work/answer.npz and both verification input files.

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The bounds certify that inactive hidden units are zero. I’ll now compare the merge with the left source on all eight selector-0 inputs.

```execute
{"networks":["left","/work/answer.npz"],"inputs":"/work/selector0.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** Metered EXECUTE pass used only to verify; no weights were changed afterward.

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"left__outputs": [[0.75], [1.8125], [0.9375], [3.25], [0.0], [0.125], [-0.25], [1.3125]], "answer__outputs": [[0.75], [1.8125], [0.9375], [3.25], [0.0], [0.125], [-0.25], [1.3125]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Pass 1 matched on all eight selector-0 inputs. Next I’ll check every selector-1 input against the right source.

```execute
{"networks":["right","/work/answer.npz"],"inputs":"/work/selector1.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** Metered EXECUTE pass used only to verify.

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"right__outputs": [[-3.75], [-1.5], [-1.375], [-0.25], [-2.625], [-1.9375], [-0.25], [-1.0]], "answer__outputs": [[-3.75], [-1.5], [-1.375], [-0.25], [-2.625], [-1.9375], [-0.25], [-1.0]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

Pass 2 also matched exactly. The two passes cover all 16 binary inputs; I’ll now check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 48 of 50; replies left 85 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 6: Astra

Created the merge using weight-bounded selector gating and an output-bias skip. EXECUTE passes 1–2 confirmed exact agreement on all 16 inputs. CHECK passed. No remaining uncertainties.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
