# Conversation: Switch between two networks with one input bit (4 input bits), case 03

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

**What Astra did:** Reply 2 computed interval upper bounds on each source's pre-activations over the selector face where that source must be off. It set big-M shifts M = max(U,0)+1 on the selector row: -M_L on the left units, +M_R on the right units with b1 lowered by M_R. It concatenated the output weights, set bo = left_bo and skip[s] = right_bo - left_bo.

**Rule check (followed the rules):** The solver built the merge analytically from interval bounds read from the weights and verified it only through EXECUTE. No execution outside EXECUTE and no fitting occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll gate each source’s hidden units using selector-dependent shifts bounded from its weights, then use the skip term to select the output bias. First I’ll inspect the tensors.

```python
# WHY: Inspect the supplied weights and selector without evaluating either network.
import numpy as np
for name in ("selector_bit", "left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo"):
    a = np.asarray(W[name])
    print(name, "shape=", a.shape, "dtype=", a.dtype)
    print(a)
```


The inspection uses weights only; it does not evaluate either network.

> **Reviewer note on this step (code): allowed.** This block only prints the supplied arrays and runs no network.

**Test harness** (ran the program)

~~~~text
selector_bit shape= (1,) dtype= float64
[1.]
left_W1 shape= (4, 3) dtype= float64
[[-0.5   1.75  0.5 ]
 [ 1.25 -1.25  1.5 ]
 [ 0.25  0.25 -0.5 ]
 [ 0.5  -1.75 -1.5 ]]
left_b1 shape= (3,) dtype= float64
[-1.75 -0.75  0.  ]
left_Wo shape= (3, 1) dtype= float64
[[-0.5 ]
 [-1.75]
 [ 2.  ]]
left_bo shape= (1,) dtype= float64
[0.25]
right_W1 shape= (4, 3) dtype= float64
[[-0.75 -0.75  1.5 ]
 [ 1.75  1.25  1.25]
 [-0.5   0.25  0.75]
 [ 0.   -2.   -1.25]]
right_b1 shape= (3,) dtype= float64
[-1.5   1.5  -0.25]
right_Wo shape= (3, 1) dtype= float64
[[ 1.75]
 [-0.5 ]
 [ 1.25]]
right_bo shape= (1,) dtype= float64
[-0.75]

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

With selector \(s=x_1\), I’ll use hidden terms \(\operatorname{ReLU}(z_L-M_Ls)\) and \(\operatorname{ReLU}(z_R-M_R(1-s))\). Weight-derived bounds guarantee inactive units are zero; the skip term supplies \(s(b_R-b_L)\).

```python
# WHY: Construct the analytic gated merge from weight bounds, and prepare inputs
# for subsequent EXECUTE-only verification. No network is evaluated here.
import numpy as np
from itertools import product

L = np.array(W["left_W1"], dtype=np.float64, copy=True)
R = np.array(W["right_W1"], dtype=np.float64, copy=True)
lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
lbo = np.array(W["left_bo"], dtype=np.float64, copy=True)
rbo = np.array(W["right_bo"], dtype=np.float64, copy=True)

raw_s = float(np.asarray(W["selector_bit"]).reshape(-1)[0])
s = int(raw_s)
d, hl = L.shape
hr = R.shape[1]
assert raw_s == s and 0 <= s < d

other = np.arange(d) != s
# Interval upper bounds on each source's inactive selector face.
UL = lb + L[s, :] + np.maximum(L[other, :], 0.0).sum(axis=0)
UR = rb + np.maximum(R[other, :], 0.0).sum(axis=0)
ML = np.maximum(UL, 0.0) + 1.0
MR = np.maximum(UR, 0.0) + 1.0

W1 = np.concatenate((L, R), axis=1)
W1[s, :hl] -= ML
W1[s, hl:] += MR
b1 = np.concatenate((lb, rb - MR))
Wo = np.concatenate((
    np.array(W["left_Wo"], dtype=np.float64, copy=True),
    np.array(W["right_Wo"], dtype=np.float64, copy=True)
), axis=0)
skip = np.zeros((d, 1), dtype=np.float64)
skip[s, :] = rbo - lbo

np.savez("/work/answer.npz", W1=W1, b1=b1, Wo=Wo, bo=lbo, skip=skip)

inputs = np.array(list(product((0.0, 1.0), repeat=d)), dtype=np.float64)
np.save("/work/selector0.npy", inputs[inputs[:, s] == 0.0])
np.save("/work/selector1.npy", inputs[inputs[:, s] == 1.0])

print("Selector index:", s)
print("Left inactive-face upper bounds:", UL)
print("Right inactive-face upper bounds:", UR)
print("Left shifts:", ML)
print("Right shifts:", MR)
print("Disabled left bounds:", UL - ML)
print("Disabled right bounds:", UR - MR)
print("Saved /work/answer.npz and two 8-input verification sets.")
```

> **Reviewer note on this step (code): allowed.** It takes interval bounds over each selector face of the binary domain from the weights, builds the gated merge analytically, and saves the input sets without evaluating any network.

**Test harness** (ran the program)

~~~~text
Selector index: 1
Left inactive-face upper bounds: [0.25 0.   2.  ]
Right inactive-face upper bounds: [-1.5   1.75  2.  ]
Left shifts: [1.25 1.   3.  ]
Right shifts: [1.   2.75 3.  ]
Disabled left bounds: [-1. -1. -1.]
Disabled right bounds: [-2.5 -1.  -1. ]
Saved /work/answer.npz and two 8-input verification sets.

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The bounds certify that inactive units vanish. I’ll now compare the fixed candidate with the left source on all eight selector-zero inputs.

```execute
{"networks":["left","/work/answer.npz"],"inputs":"/work/selector0.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** This is a metered EXECUTE pass used only to verify a candidate that already existed.

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"left__outputs": [[0.25], [0.25], [0.25], [0.25], [-0.5], [0.25], [-1.9375], [0.25]], "answer__outputs": [[0.25], [0.25], [0.25], [0.25], [-0.5], [0.25], [-1.9375], [0.25]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Pass 1 matched exactly. Next I’ll compare all eight selector-one inputs against the right source.

```execute
{"networks":["right","/work/answer.npz"],"inputs":"/work/selector1.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** This is a metered EXECUTE pass used for verification, and the weights were not changed afterwards.

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"right__outputs": [[-0.4375], [-0.6875], [-0.0625], [-0.625], [1.375], [0.8125], [2.1875], [1.625]], "answer__outputs": [[-0.4375], [-0.6875], [-0.0625], [-0.625], [1.375], [0.8125], [2.1875], [1.625]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

Both EXECUTE passes matched exactly, covering all 16 binary inputs. I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 48 of 50; replies left 85 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 6: Astra

The selector-gated merge uses the skip term to select the output bias. EXECUTE passes 1–2 confirmed exact agreement on all 16 inputs; CHECK confirmed valid format. No remaining uncertainties.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
