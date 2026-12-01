# Conversation: Switch between two networks with one input bit (5 input bits), case 04

| | |
|---|---|
| Task | [Switch between two networks with one input bit](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 7 |
| Test runs used | 4 of 50 |
| Thinking time | 3 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Computed per-unit upper bounds on each source's pre-activations from the weights (positive parts of non-selector rows plus bias, conditioned on the selector value), then added big-M terms on the selector row: -M_left on left units, and +M_right on the selector row with -M_right on the bias for right units, so each branch is exactly off on the other half and unchanged on its own half. It concatenated the hidden layers and output weights, set bo=left_bo and skip[k]=right_bo-left_bo. Pass-through on the active half and inactivity on the other half were verified by weight-only bound checks.

**Rule check (followed the rules):** The merge was built analytically from weight-derived domain bounds, with no execution outside EXECUTE and no fitting. EXECUTE passes 1-4 were used only to verify the finished candidate.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll suppress each branch on its inactive selector value using weight-derived preactivation bounds. The skip term will switch between the two output biases.

```python
# WHY: Construct the merge analytically from weights and conditional bounds; prepare inputs without evaluating any network.
import numpy as np
from itertools import product

p = {name: np.array(W[name], dtype=np.float64, copy=True)
     for name in ("left_W1", "left_b1", "left_Wo", "left_bo",
                  "right_W1", "right_b1", "right_Wo", "right_bo")}
k = int(np.asarray(W["selector_bit"]).reshape(-1)[0])
d = p["left_W1"].shape[0]
assert 0 <= k < d
other = np.arange(d) != k

# Bounds on the original affine expressions where each branch must be off.
u_left = (p["left_b1"] + p["left_W1"][k, :]
          + np.maximum(p["left_W1"][other, :], 0.0).sum(axis=0))
u_right = (p["right_b1"]
           + np.maximum(p["right_W1"][other, :], 0.0).sum(axis=0))
m_left = np.maximum(u_left, 0.0) + 1.0
m_right = np.maximum(u_right, 0.0) + 1.0

wl = p["left_W1"].copy()
wr = p["right_W1"].copy()
wl[k, :] -= m_left
wr[k, :] += m_right
br = p["right_b1"] - m_right

target = {
    "W1": np.concatenate([wl, wr], axis=1),
    "b1": np.concatenate([p["left_b1"], br]),
    "Wo": np.concatenate([p["left_Wo"], p["right_Wo"]], axis=0),
    "bo": p["left_bo"].copy(),
    "skip": np.zeros((d, 1), dtype=np.float64),
}
target["skip"][k, 0] = p["right_bo"][0] - p["left_bo"][0]

# Check domain-wide inactive-branch bounds, not individual activations.
left_off_bound = (p["left_b1"] + wl[k, :]
                  + np.maximum(wl[other, :], 0.0).sum(axis=0))
right_off_bound = br + np.maximum(wr[other, :], 0.0).sum(axis=0)
assert np.all(left_off_bound <= 0.0)
assert np.all(right_off_bound <= 0.0)
assert all(a.dtype == np.float64 and np.isfinite(a).all()
           for a in target.values())

# Weight-only check of the active right branch's affine constant.
right_constant_error = (
    (br + wr[k, :]) - (p["right_b1"] + p["right_W1"][k, :])
)
constant_output_bound = (
    np.abs(right_constant_error) @ np.abs(p["right_Wo"][:, 0])
    + abs(target["bo"][0] + target["skip"][k, 0] - p["right_bo"][0])
)

np.savez("/work/answer.npz", **target)
domain = np.array(list(product((0.0, 1.0), repeat=d)), dtype=np.float64)
for selector, name in ((0.0, "left"), (1.0, "right")):
    rows = domain[domain[:, k] == selector]
    for part in range(2):
        np.save(f"/work/{name}_inputs_{part}.npy", rows[8*part:8*(part+1)])

print("selector_bit:", k)
print("source maximum absolute weight:", max(np.abs(a).max() for a in p.values()))
print("left inactive affine upper bounds:", left_off_bound)
print("right inactive affine upper bounds:", right_off_bound)
print("active-constant output error bound:", constant_output_bound)
print("saved /work/answer.npz and four eight-input test batches")
```

> **Reviewer note on this step (code): allowed.** The code computes interval bounds over the selector-split Boolean domain from the weights alone and writes the merged weights from a stated gating design; it runs no forward pass, and the saved input rows are not evaluated.

**Test harness** (ran the program)

~~~~text
selector_bit: 1
source maximum absolute weight: 2.0
left inactive affine upper bounds: [-1.25 -1.   -1.   -1.  ]
right inactive affine upper bounds: [-1. -1. -1. -1.]
active-constant output error bound: 0.0
saved /work/answer.npz and four eight-input test batches

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

The inactive-branch bounds are negative, and the active-constant error bound is zero. I’ll compare the first eight selector-0 inputs with the left network.

```execute
{"networks":["left","/work/answer.npz"],"inputs":"/work/left_inputs_0.npy","return":["outputs"]}
```

> **Reviewer note on this step (text): allowed.** A metered EXECUTE pass used to verify an existing candidate; replies 3-5 are passes of the same kind and nothing was refit from them.

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"left__outputs": [[-0.125], [-2.5625], [-2.375], [-5.5], [1.5], [-1.0], [0.625], [-1.8125]], "answer__outputs": [[-0.125], [-2.5625], [-2.375], [-5.5], [1.5], [-1.0], [0.625], [-1.8125]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 88 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 3: Astra

Pass 1 matches exactly. Next are the remaining eight selector-0 inputs.

```execute
{"networks":["left","/work/answer.npz"],"inputs":"/work/left_inputs_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"left__outputs": [[-3.625], [-6.9375], [-4.4375], [-8.125], [-1.5625], [-4.875], [-2.375], [-5.6875]], "answer__outputs": [[-3.625], [-6.9375], [-4.4375], [-8.125], [-1.5625], [-4.875], [-2.375], [-5.6875]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 87 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 4: Astra

All selector-0 inputs match exactly. Now I’ll test the first eight selector-1 inputs.

```execute
{"networks":["right","/work/answer.npz"],"inputs":"/work/right_inputs_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 8 inputs x 2 networks = 16 samples.
{"right__outputs": [[-0.25], [-2.4375], [-0.4375], [-4.125], [1.5], [-0.6875], [0.0625], [-2.125]], "answer__outputs": [[-0.25], [-2.4375], [-0.4375], [-4.125], [1.5], [-0.6875], [0.0625], [-2.125]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 86 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 5: Astra

Pass 3 matches exactly. This final batch covers the remaining selector-1 inputs.

```execute
{"networks":["right","/work/answer.npz"],"inputs":"/work/right_inputs_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 8 inputs x 2 networks = 16 samples.
{"right__outputs": [[-2.1875], [-4.375], [-3.375], [-5.5625], [0.0625], [-2.125], [-0.875], [-3.0625]], "answer__outputs": [[-2.1875], [-4.375], [-3.375], [-5.5625], [0.0625], [-2.125], [-0.875], [-3.0625]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 85 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 6: Astra

EXECUTE passes 1–4 match exactly on all 32 binary inputs. I’ll now check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 46 of 50; replies left 84 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 7: Astra

Created bound-gated branches with a selector-controlled bias skip. EXECUTE passes 1–4 confirmed exact agreement on all 32 inputs; CHECK passed. No remaining uncertainties.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
