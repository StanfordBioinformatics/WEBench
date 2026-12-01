# Conversation: Switch between two networks with one input bit (5 input bits), case 05

| | |
|---|---|
| Task | [Switch between two networks with one input bit](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 7 |
| Test runs used | 4 of 50 |
| Thinking time | 2 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Read selector_bit k=2, then computed per-unit upper bounds of each source's pre-activations over the other inputs on its own branch (bias plus positive weights; for right, b1+W1[k]). It overwrote row k with -gL for left units and +gR for right units (right bias shifted by -gR), where g = max(bound,0)+1, so the units are exactly off on the other branch. It concatenated the hidden layers and output weights, set bo=left_bo, and set skip[k]=right_bo-left_bo.

**Rule check (followed the rules):** The merge was built analytically from weight-derived interval bounds, with no forward pass outside EXECUTE and no fitting. EXECUTE was used only to verify the candidate.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll gate each hidden unit using a weight-derived upper bound, so it is inactive on the other selector branch. The input skip term will switch between the two output biases.

```python
# WHY: Construct selector gates analytically from pre-activation bounds, without evaluating any network.
import numpy as np
from itertools import product

k = int(np.asarray(W["selector_bit"]).item())
assert 0 <= k < 5
other = np.arange(5) != k

LW = np.array(W["left_W1"], dtype=np.float64, copy=True)
Lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
RW = np.array(W["right_W1"], dtype=np.float64, copy=True)
Rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
Lout = np.array(W["left_Wo"], dtype=np.float64, copy=True)
Rout = np.array(W["right_Wo"], dtype=np.float64, copy=True)
Lbo = np.array(W["left_bo"], dtype=np.float64, copy=True)
Rbo = np.array(W["right_bo"], dtype=np.float64, copy=True)

# On the respective selected branches, these are the constant terms.
cL = Lb.copy()
cR = Rb + RW[k]
uL = cL + np.maximum(LW[other], 0.0).sum(axis=0)
uR = cR + np.maximum(RW[other], 0.0).sum(axis=0)
gL = np.maximum(uL, 0.0) + 1.0
gR = np.maximum(uR, 0.0) + 1.0

# Left: a_L - gL*s. Right: a_R - gR*(1-s).
LW[k] = -gL
RW[k] = gR
newRb = cR - gR

skip = np.zeros((5, 1), dtype=np.float64)
skip[k, 0] = (Rbo - Lbo).item()
answer = {
    "W1": np.concatenate([LW, RW], axis=1),
    "b1": np.concatenate([cL, newRb]),
    "Wo": np.concatenate([Lout, Rout], axis=0),
    "bo": Lbo,
    "skip": skip,
}
assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in answer.values())
np.savez("/work/answer.npz", **answer)

# Prepare the complete Boolean domain for EXECUTE only; no network is run here.
X = np.array(list(product([0.0, 1.0], repeat=5)), dtype=np.float64)
for s in (0, 1):
    branch = X[X[:, k] == s]
    for j in range(2):
        np.save(f"/work/branch{s}_part{j}.npy", branch[j*8:(j+1)*8])

print("selector_bit:", k)
print("Left branch upper bounds:", uL)
print("Right branch upper bounds:", uR)
print("Left off-branch upper bounds:", uL-gL)
print("Right off-branch upper bounds:", uR-gR)
print("Right selected-branch constant reconstruction error:",
      np.max(np.abs(newRb + RW[k] - cR)))
print("Maximum absolute target parameter:",
      max(float(np.max(np.abs(a))) for a in answer.values()))
print("Saved /work/answer.npz")
```


The construction block derives gates from weight bounds and writes `/work/answer.npz`; validation remains pending.

> **Reviewer note on this step (code): allowed.** Gates come from weight-only interval bounds over the whole Boolean domain, the merge is written analytically, and the input files are only saved for EXECUTE, so no network is run.

**Test harness** (ran the program)

~~~~text
selector_bit: 2
Left branch upper bounds: [3.5 2.5 4.5 3. ]
Right branch upper bounds: [ 0.25  1.25  2.75 -0.25]
Left off-branch upper bounds: [-1. -1. -1. -1.]
Right off-branch upper bounds: [-1.   -1.   -1.   -1.25]
Right selected-branch constant reconstruction error: 0.0
Maximum absolute target parameter: 5.5
Saved /work/answer.npz

[passes left 50 of 50; replies left 89 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 2: Astra

The bounds guarantee that inactive units stay off. I’ll now compare the candidate with each source across all 32 Boolean inputs, using four EXECUTE passes.

```execute
{"networks":["left","/work/answer.npz"],"inputs":"/work/branch0_part0.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** Metered EXECUTE pass used only to verify the candidate.

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"left__outputs": [[1.625], [-1.75], [-0.1875], [-1.625], [8.375], [2.6875], [7.0625], [1.375]], "answer__outputs": [[1.625], [-1.75], [-0.1875], [-1.625], [8.375], [2.6875], [7.0625], [1.375]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

Pass 1 matched exactly on the first eight selector-0 inputs.

```execute
{"networks":["left","/work/answer.npz"],"inputs":"/work/branch0_part1.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** Metered EXECUTE verification pass.

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"left__outputs": [[2.25], [-0.875], [1.375], [-0.625], [9.375], [3.6875], [7.5625], [3.25]], "answer__outputs": [[2.25], [-0.875], [1.375], [-0.625], [9.375], [3.6875], [7.5625], [3.25]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

Pass 2 matched exactly, completing the selector-0 branch.

```execute
{"networks":["right","/work/answer.npz"],"inputs":"/work/branch1_part0.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** Metered EXECUTE verification pass.

**Test harness** (test run)

~~~~text
Pass 3: 8 inputs x 2 networks = 16 samples.
{"right__outputs": [[1.875], [-0.875], [4.0625], [3.8125], [-0.3125], [-0.75], [1.875], [1.4375]], "answer__outputs": [[1.875], [-0.875], [4.0625], [3.8125], [-0.3125], [-0.75], [1.875], [1.4375]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra

Pass 3 matched exactly on the first eight selector-1 inputs.

```execute
{"networks":["right","/work/answer.npz"],"inputs":"/work/branch1_part1.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** Metered EXECUTE verification pass; the weights were not changed based on the results.

**Test harness** (test run)

~~~~text
Pass 4: 8 inputs x 2 networks = 16 samples.
{"right__outputs": [[1.0], [-1.25], [3.1875], [2.9375], [-0.75], [-0.75], [1.0], [0.5625]], "answer__outputs": [[1.0], [-1.25], [3.1875], [2.9375], [-0.75], [-0.75], [1.0], [0.5625]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 85 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 6: Astra

EXECUTE passes 1–4 matched the required source exactly on all 32 Boolean inputs. I’ll now check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 46 of 50; replies left 84 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 7: Astra

Submitted design: selector-gated hidden units with skip-based bias switching. EXECUTE passes 1–4 confirmed zero error on all 32 inputs; CHECK validated the format. No remaining uncertainties.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
