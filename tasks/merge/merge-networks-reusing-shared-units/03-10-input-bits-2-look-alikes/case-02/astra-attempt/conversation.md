# Conversation: Merge two networks by reusing shared units (10 input bits, 2 look-alikes), case 02

| | |
|---|---|
| Task | [Merge two networks by reusing shared units](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 4 |
| Test runs used | 0 of 50 |
| Thinking time | 3 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** It matched each left unit's affine column (W1;b1) to a right column by projection scale c>0 with zero residual, and kept the pair as shared only if left_Wo[i] == c*right_Wo[j]. That gave 5 shared pairs; the 2 feature-matched decoys with different contributions were rejected. Shared units were kept once ungated with left weights; the other 10 units were big-M-gated on selector bit 2 using weight-derived upper bounds; skip[s] = right_bo - left_bo routed the bias, and exactness was certified by coefficient identities and inactive bounds of -1.

**Rule check (followed the rules):** The solver matched units and built the merge from weights alone, certifying it with bounds over the whole selector half-domains. It ran no forward pass on any input, did no fitting and used no EXECUTE passes.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll compare hidden units by their affine features and output contributions, then keep shared units once and gate the others using weight-derived bounds.

```python
# WHY: Inspect supplied weights and identify positively rescaled shared units without running either network.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in W.keys():
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
print("selector_bit:", np.asarray(W["selector_bit"]))
for side in ("left", "right"):
    A = np.vstack([W[f"{side}_W1"], W[f"{side}_b1"]])
    norms = np.linalg.norm(A, axis=0)
    print(side, "affine norms:", norms)
    print(side, "output weights:", W[f"{side}_Wo"].ravel())
    print(side, "output bias:", W[f"{side}_bo"])
AL = np.vstack([W["left_W1"], W["left_b1"]])
AR = np.vstack([W["right_W1"], W["right_b1"]])
for i in range(10):
    matches = []
    for j in range(10):
        scale = np.dot(AL[:, i], AR[:, j]) / np.dot(AL[:, i], AL[:, i])
        residual = np.max(np.abs(AR[:, j] - scale * AL[:, i]))
        out_residual = abs(W["left_Wo"][i, 0] - scale * W["right_Wo"][j, 0])
        if scale > 0 and residual < 1e-9:
            matches.append((j, float(scale), float(residual), float(out_residual)))
    print("left unit", i, "feature matches (right, scale, feature residual, contribution residual):", matches)
```

> **Reviewer note on this step (code): allowed.** Matches hidden units across the two networks using weights only; no network is run on any input.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
keys: ['left_W1', 'left_b1', 'left_Wo', 'left_bo', 'right_W1', 'right_b1', 'right_Wo', 'right_bo', 'selector_bit']
left_W1 (10, 10) float64
left_b1 (10,) float64
left_Wo (10, 1) float64
left_bo (1,) float64
right_W1 (10, 10) float64
right_b1 (10,) float64
right_Wo (10, 1) float64
right_bo (1,) float64
selector_bit (1,) float64
selector_bit: [2.]
left affine norms: [3.45506874 3.33541602 4.33012702 3.84870108 4.51386752 3.92905841
 4.61654633 4.00780489 5.09901951 4.72361091]
left output weights: [ 1.   -1.5  -2.   -1.75 -1.75  1.25  1.5  -1.25  0.5  -0.5 ]
left output bias: [-0.5]
right affine norms: [4.23526859 6.67083203 8.01560977 5.09901951 3.38193731 4.33012702
 9.02773504 2.36180545 4.50693909 6.91013748]
right output weights: [ 0.75  -0.75  -0.625  0.5   -1.5   -2.    -0.125 -1.     2.     1.25 ]
right output bias: [-1.]
left unit 0 feature matches (right, scale, feature residual, contribution residual): [(9, 2.0, 0.0, 1.5)]
left unit 1 feature matches (right, scale, feature residual, contribution residual): [(1, 2.0, 0.0, 0.0)]
left unit 2 feature matches (right, scale, feature residual, contribution residual): [(5, 1.0, 0.0, 0.0)]
left unit 3 feature matches (right, scale, feature residual, contribution residual): []
left unit 4 feature matches (right, scale, feature residual, contribution residual): [(6, 2.0, 0.0, 1.5)]
left unit 5 feature matches (right, scale, feature residual, contribution residual): []
left unit 6 feature matches (right, scale, feature residual, contribution residual): []
left unit 7 feature matches (right, scale, feature residual, contribution residual): [(2, 2.0, 0.0, 0.0)]
left unit 8 feature matches (right, scale, feature residual, contribution residual): [(3, 1.0, 0.0, 0.0)]
left unit 9 feature matches (right, scale, feature residual, contribution residual): [(7, 0.5, 0.0, 0.0)]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

Five pairs have identical contributions. Two other feature matches have different contributions and must remain separate. I’ll use five shared units, ten gated units, and the selector skip to route the output biases.

```python
# WHY: Construction/certificate block. Build the merge using affine bounds and verify coefficient identities on both selector half-domains; no network is run.
import numpy as np
from pathlib import Path

s = int(W["selector_bit"][0])
L = {k: np.asarray(W["left_" + k]) for k in ("W1", "b1", "Wo", "bo")}
R = {k: np.asarray(W["right_" + k]) for k in ("W1", "b1", "Wo", "bo")}
AL = np.vstack([L["W1"], L["b1"]])
AR = np.vstack([R["W1"], R["b1"]])

shared = []
for i in range(10):
    for j in range(10):
        c = float(np.dot(AL[:, i], AR[:, j]) / np.dot(AL[:, i], AL[:, i]))
        if (c > 0
            and np.array_equal(AR[:, j], c * AL[:, i])
            and L["Wo"][i, 0] == c * R["Wo"][j, 0]):
            shared.append((i, j, c))
assert len(shared) == 5
assert len({i for i, j, c in shared}) == 5
assert len({j for i, j, c in shared}) == 5

other = np.arange(10) != s
cols, biases, outputs, metadata = [], [], [], []
maps = {"left": {}, "right": {}}

for i, j, c in shared:
    k = len(cols)
    cols.append(L["W1"][:, i].copy())
    biases.append(float(L["b1"][i]))
    outputs.append(float(L["Wo"][i, 0]))
    metadata.append(("shared", i, j))
    maps["left"][i] = (k, 1.0)
    maps["right"][j] = (k, c)

for side, source, active in (("left", L, 0), ("right", R, 1)):
    for i in range(10):
        if i in maps[side]:
            continue
        w = source["W1"][:, i].copy()
        b = float(source["b1"][i])
        inactive = 1 - active
        upper = b + inactive * w[s] + np.maximum(w[other], 0).sum()
        M = max(0.0, float(upper)) + 1.0
        if active == 0:
            w[s] -= M
        else:
            w[s] += M
            b -= M
        k = len(cols)
        cols.append(w)
        biases.append(b)
        outputs.append(float(source["Wo"][i, 0]))
        metadata.append((side, i, M))
        maps[side][i] = (k, 1.0)

T = {
    "W1": np.column_stack(cols).astype(np.float64),
    "b1": np.asarray(biases, dtype=np.float64),
    "Wo": np.asarray(outputs, dtype=np.float64).reshape(-1, 1),
    "bo": L["bo"].astype(np.float64).copy(),
    "skip": np.zeros((10, 1), dtype=np.float64),
}
T["skip"][s, 0] = R["bo"][0] - L["bo"][0]
assert T["W1"].shape == (10, 15)

def affine_coefficients(w, b, branch):
    # Coefficients on the entire selector half-domain, not point evaluation.
    return np.r_[w[other], b + branch * w[s]]

for side, source, branch in (("left", L, 0), ("right", R, 1)):
    max_affine_residual = 0.0
    max_output_residual = 0.0
    for i, (k, scale) in maps[side].items():
        src = affine_coefficients(source["W1"][:, i], source["b1"][i], branch)
        dst = affine_coefficients(T["W1"][:, k], T["b1"][k], branch)
        residual = float(np.max(np.abs(src - scale * dst)))
        contribution_residual = abs(T["Wo"][k, 0] - scale * source["Wo"][i, 0])
        max_affine_residual = max(max_affine_residual, residual)
        max_output_residual = max(max_output_residual, contribution_residual)
        assert residual == 0.0
        assert contribution_residual == 0.0

    active_columns = {k for k, scale in maps[side].values()}
    inactive_bounds = []
    for k in range(15):
        if k not in active_columns:
            upper = (T["b1"][k] + branch * T["W1"][s, k]
                     + np.maximum(T["W1"][other, k], 0).sum())
            inactive_bounds.append(float(upper))
            assert upper <= 0.0
    assert np.all(T["skip"][other, 0] == 0.0)
    assert T["bo"][0] + branch * T["skip"][s, 0] == source["bo"][0]
    print(side, "affine residual:", max_affine_residual,
          "contribution residual:", max_output_residual,
          "inactive-unit upper bounds:", inactive_bounds)

# Conservative float64 roundoff estimate from absolute path magnitudes.
def path_magnitude(net):
    pre = np.abs(net["W1"]).sum(axis=0) + np.abs(net["b1"])
    return float(pre @ np.abs(net["Wo"][:, 0])
                 + np.abs(net["bo"]).sum()
                 + np.abs(net.get("skip", np.zeros((10, 1)))).sum())

u = np.finfo(np.float64).eps / 2
gamma = 128 * u / (1 - 128 * u)
roundoff_bound = gamma * (path_magnitude(T) + max(path_magnitude(L), path_magnitude(R)))
assert roundoff_bound < 1e-7
print("Shared pairs (left, right, scale):", shared)
print("Conservative float64 roundoff bound:", roundoff_bound)

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", **T)
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Builds gated and shared units from a stated design and certifies them with weight-derived bounds and coefficient identities over whole selector half-domains; no point evaluation and no fitting.

**Test harness** (ran the program)

~~~~text
left affine residual: 0.0 contribution residual: 0.0 inactive-unit upper bounds: [-1.0, -1.0, -1.0, -1.0, -1.0]
right affine residual: 0.0 contribution residual: 0.0 inactive-unit upper bounds: [-1.0, -1.0, -1.0, -1.0, -1.0]
Shared pairs (left, right, scale): [(1, 1, 2.0), (2, 5, 1.0), (7, 2, 2.0), (8, 3, 1.0), (9, 7, 0.5)]
Conservative float64 roundoff bound: 6.669331753528335e-12
Saved /work/answer.npz

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The weight-based certificate found zero coefficient residuals and an upper bound of −1 for every inactive unit. The roundoff bound is below \(6.7\times10^{-12}\). I’ll now check the file format.

```check
{"file": "/work/answer.npz"}
```

> **Reviewer note on this step (text): allowed.** Restates certificate results from the previous block; it contains no new calculation.

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Design: five shared units, ten gated units, and a bias-routing skip. The construction/certificate block verified exact coefficient identities and inactive bounds of −1, certifying the merge. CHECK passed. No networks were executed; no unresolved uncertainties.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
