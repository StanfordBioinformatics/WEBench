# Conversation: Switch between two networks with one input bit (9 input bits), case 01

| | |
|---|---|
| Task | [Switch between two networks with one input bit](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 3 |
| Test runs used | 0 of 50 |
| Thinking time | 2 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Concatenated left and right first-layer weights into a 16-wide hidden layer. Used interval upper bounds over the Boolean domain, computed from the weights, to set big-M values: ML = max(bound,0)+1 subtracted on the selector row for left units, and MR added on the selector row and subtracted from the bias for right units. Set bo = left_bo and skip[s] = right_bo - left_bo, then re-certified that the off-branch bounds are below 0 (all equal -1).

**Rule check (followed the rules):** The solver gated each branch using weight-derived pre-activation bounds and switched the output bias through the skip term, with no execution or fitting. The only code block is weight computation plus a stated design.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll concatenate the hidden layers and use weight-derived upper bounds to suppress each branch on the wrong selector value. The skip term will select the appropriate output bias.

```python
# WHY: BUILD uses Boolean-domain preactivation bounds to gate the source
# hidden units analytically, without evaluating either network on any input.
import numpy as np
import os

L = np.asarray(W["left_W1"], dtype=np.float64)
R = np.asarray(W["right_W1"], dtype=np.float64)
lb = np.asarray(W["left_b1"], dtype=np.float64)
rb = np.asarray(W["right_b1"], dtype=np.float64)
lo = np.asarray(W["left_Wo"], dtype=np.float64)
ro = np.asarray(W["right_Wo"], dtype=np.float64)
lbo = np.asarray(W["left_bo"], dtype=np.float64)
rbo = np.asarray(W["right_bo"], dtype=np.float64)

selector = np.asarray(W["selector_bit"]).reshape(-1)
assert selector.size == 1
s = int(selector[0])
assert selector[0] == s and 0 <= s < 9
assert L.shape == R.shape == (9, 8)
assert lb.shape == rb.shape == (8,)
assert lo.shape == ro.shape == (8, 1)
assert lbo.shape == rbo.shape == (1,)
assert all(np.isfinite(a).all() for a in (L, R, lb, rb, lo, ro, lbo, rbo))

others = np.arange(9) != s

# Upper bounds on the slices where each branch must be inactive.
left_upper_s1 = lb + L[s] + np.maximum(L[others], 0.0).sum(axis=0)
right_upper_s0 = rb + np.maximum(R[others], 0.0).sum(axis=0)
ML = np.maximum(left_upper_s1, 0.0) + 1.0
MR = np.maximum(right_upper_s0, 0.0) + 1.0

# Left: z_L - ML*s. Right: z_R - MR*(1-s).
W1 = np.concatenate((L, R), axis=1)
W1[s, :8] -= ML
W1[s, 8:] += MR
b1 = np.concatenate((lb, rb - MR))
Wo = np.concatenate((lo, ro), axis=0)
bo = lbo.copy()
skip = np.zeros((9, 1), dtype=np.float64)
skip[s, 0] = rbo[0] - lbo[0]

# Recompute domain bounds from the actual stored target coefficients.
left_off_bound = b1[:8] + W1[s, :8] + np.maximum(W1[others, :8], 0.0).sum(axis=0)
right_off_bound = b1[8:] + np.maximum(W1[others, 8:], 0.0).sum(axis=0)
right_active_affine_residual = (b1[8:] + W1[s, 8:]) - (rb + R[s])
bias_affine_residual = bo[0] + skip[s, 0] - rbo[0]

assert np.all(left_off_bound < 0.0)
assert np.all(right_off_bound < 0.0)
tensors = dict(W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)
assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in tensors.values())

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **tensors)

print("BUILD selector_bit:", s)
print("BUILD left inactive upper bounds:", left_off_bound)
print("BUILD right inactive upper bounds:", right_off_bound)
print("BUILD right active affine coefficient residual:",
      np.max(np.abs(right_active_affine_residual)))
print("BUILD output-bias coefficient residual:", abs(bias_affine_residual))
print("BUILD largest absolute target coefficient:",
      max(float(np.max(np.abs(a))) for a in tensors.values()))
print("Saved /work/answer.npz; no network executions performed.")
```

Awaiting the BUILD result before checking the file.

> **Reviewer note on this step (code): allowed.** Weights are built analytically from weight-derived interval bounds over the Boolean domain; no forward pass on any input and no fitting.

**Test harness** (ran the program)

~~~~text
BUILD selector_bit: 2
BUILD left inactive upper bounds: [-1. -1. -1. -1. -1. -1. -1. -1.]
BUILD right inactive upper bounds: [-1. -1. -1. -1. -1. -1. -1. -1.]
BUILD right active affine coefficient residual: 0.0
BUILD output-bias coefficient residual: 0.0
BUILD largest absolute target coefficient: 10.75
Saved /work/answer.npz; no network executions performed.

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

BUILD found all inactive-unit upper bounds equal to −1, with zero active-affine and output-bias coefficient residuals. I’ll now check the file format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 88 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 3: Astra

The design concatenates selector-gated branches and uses the skip term to switch output biases. BUILD certified inactive bounds of −1 and zero coefficient residuals, supporting exact routing. CHECK passed. No network executions were run; no unresolved design uncertainties remain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
