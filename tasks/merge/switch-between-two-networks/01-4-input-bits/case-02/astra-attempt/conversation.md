# Conversation: Switch between two networks with one input bit (4 input bits), case 02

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

**What Astra did:** Solver computed per-unit upper bounds on each source's pre-activations from the weights (positive parts of non-selector rows plus bias and the selector row where relevant) and used them as big-M shifts on the selector row: left units get -M_L*s, and right units get +M_R*s with bias -M_R. It concatenated the hidden layers and output weights, set bo=left_bo, and set skip[selector]=right_bo-left_bo. It verified the result against left and right on all 16 inputs with 2 EXECUTE passes.

**Rule check (followed the rules):** The solver built the merged network analytically from weight-derived interval bounds and a skip term that routes the output bias. It used EXECUTE only to verify the candidate, with no outside execution or fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll gate each source’s hidden units using weight-derived upper bounds, and route the output biases through the selector’s skip term.

```python
# WHY: Inspect the supplied weights and selector to construct analytic gates; no network is evaluated.
import numpy as np

for name in ("selector_bit", "left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo"):
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype)
    print(a)
```

> **Reviewer note on this step (code): allowed.** It only prints the supplied weight arrays and runs no network.

**Test harness** (ran the program)

~~~~text
selector_bit shape: (1,) dtype: float64
[0.]
left_W1 shape: (4, 3) dtype: float64
[[ 1.75 -0.5  -1.  ]
 [-2.   -1.5   1.  ]
 [ 1.5   1.5  -1.  ]
 [-0.75  0.5  -1.75]]
left_b1 shape: (3,) dtype: float64
[0.  1.  0.5]
left_Wo shape: (3, 1) dtype: float64
[[0.5 ]
 [1.25]
 [0.5 ]]
left_bo shape: (1,) dtype: float64
[0.5]
right_W1 shape: (4, 3) dtype: float64
[[ 1.25 -1.25  1.5 ]
 [ 0.25  0.    0.5 ]
 [-2.    1.   -0.25]
 [ 0.5   0.5  -1.75]]
right_b1 shape: (3,) dtype: float64
[-1.75 -1.   -1.25]
right_Wo shape: (3, 1) dtype: float64
[[-1.5]
 [ 1. ]
 [ 1. ]]
right_bo shape: (1,) dtype: float64
[0.]

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

With selector \(s=x_0\), use preactivations \(z_L-M_Ls\) and \(z_R-M_R(1-s)\). Weight-derived bounds ensure the unselected units are off. The skip term supplies the selected output bias.

```python
# WHY: Construct selector gates analytically from preactivation bounds, and prepare exhaustive test inputs without evaluating any network.
import numpy as np
from itertools import product

k = int(np.asarray(W["selector_bit"]).item())
LW = np.array(W["left_W1"], dtype=np.float64, copy=True)
Lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
RW = np.array(W["right_W1"], dtype=np.float64, copy=True)
Rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
d = LW.shape[0]
other = np.arange(d) != k

# Upper bounds on the branches where each source must be disabled.
upper_left_off = Lb + LW[k] + np.maximum(LW[other], 0).sum(axis=0)
upper_right_off = Rb + np.maximum(RW[other], 0).sum(axis=0)
ML = np.maximum(upper_left_off, 0)
MR = np.maximum(upper_right_off, 0)

LW[k] -= ML
RW[k] += MR
Rb -= MR

skip = np.zeros((d, 1), dtype=np.float64)
skip[k, 0] = float(np.asarray(W["right_bo"]).item() -
                   np.asarray(W["left_bo"]).item())

np.savez(
    "/work/answer.npz",
    W1=np.concatenate((LW, RW), axis=1),
    b1=np.concatenate((Lb, Rb)),
    Wo=np.concatenate((W["left_Wo"], W["right_Wo"]), axis=0).astype(np.float64),
    bo=np.array(W["left_bo"], dtype=np.float64, copy=True),
    skip=skip,
)

inputs = np.array(list(product((0.0, 1.0), repeat=d)), dtype=np.float64)
np.save("/work/inputs0.npy", inputs[inputs[:, k] == 0])
np.save("/work/inputs1.npy", inputs[inputs[:, k] == 1])

print("Left off-branch upper bounds:", upper_left_off)
print("Right off-branch upper bounds:", upper_right_off)
print("Gate shifts ML:", ML, "MR:", MR)
print("Saved /work/answer.npz and both exhaustive branch input sets.")
```

> **Reviewer note on this step (code): allowed.** It takes weight-derived interval bounds over each selector half of the Boolean domain and builds gated weights analytically; no forward pass on a specific input and no fitting.

**Test harness** (ran the program)

~~~~text
Left off-branch upper bounds: [3.25 2.5  0.5 ]
Right off-branch upper bounds: [-1.    0.5  -0.75]
Gate shifts ML: [3.25 2.5  0.5 ] MR: [0.  0.5 0. ]
Saved /work/answer.npz and both exhaustive branch input sets.

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

I’ll compare the fixed merged network with the left source on all eight selector-zero inputs.

```execute
{"networks":["left","/work/answer.npz"],"inputs":"/work/inputs0.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** The candidate and the left source are run through metered EXECUTE only to verify the built candidate.

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"left__outputs": [[2.0], [2.375], [4.375], [4.625], [1.25], [0.5], [2.0], [2.375]], "answer__outputs": [[2.0], [2.375], [4.375], [4.625], [1.25], [0.5], [2.0], [2.375]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Pass 1 matched exactly. I’ll now check all eight selector-one inputs against the right source.

```execute
{"networks":["right","/work/answer.npz"],"inputs":"/work/inputs1.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** This is a metered EXECUTE verification pass; nothing is changed based on its results.

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"right__outputs": [[0.25], [0.0], [0.0], [0.0], [0.75], [-0.375], [0.5], [0.0]], "answer__outputs": [[0.25], [0.0], [0.0], [0.0], [0.75], [-0.375], [0.5], [0.0]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

Both EXECUTE passes matched exactly, covering all 16 binary inputs. I’ll check the submission format next.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 48 of 50; replies left 85 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 6: Astra

The design uses selector-gated hidden units and a bias-routing skip. EXECUTE passes 1–2 confirmed exact agreement on all 16 inputs; CHECK passed. No remaining uncertainties.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
