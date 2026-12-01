# Conversation: Switch among several networks with a short code (8 networks, 9 input bits), case 02

| | |
|---|---|
| Task | [Switch among several networks with a short code](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 4 |
| Test runs used | 0 of 50 |
| Thinking time | 4 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Each source net's hidden units were gated with big-M weights on the selector coordinates (+M if the code bit is 1, -M if it is 0, bias minus M times popcount). M was the interval upper bound of the preactivation plus 1, so non-selected branches have preactivations of at most -1. The output biases were Moebius-transformed into subset coefficients: the empty set went to bo, singletons to skip on the selector coordinates, and the four multi-bit subsets to ReLU(sum x - |S| + 1) AND units with Wo equal to the coefficient.

**Rule check (followed the rules):** The solver built the merged network analytically from the weights, using global interval bounds for selector gating and a Möbius decomposition of the output biases. No execution outside EXECUTE, no fitting and no search occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll route each source’s hidden units with selector-mismatch penalties, then represent the output biases using a constant, a linear skip term, and four Boolean conjunction units. First I’ll inspect the weights.

```python
# WHY: Inspect supplied weight shapes, selector coordinates, and magnitudes without running any network.
import numpy as np
print("Keys:", sorted(W.keys()))
print("selector_bits:", np.asarray(W["selector_bits"]))
for i in range(8):
    print("net", i)
    for part in ("W1", "b1", "Wo", "bo"):
        a = np.asarray(W[f"net{i}_{part}"])
        print(part, "shape", a.shape, "dtype", a.dtype,
              "min", float(np.min(a)), "max", float(np.max(a)))
    print("output_bias", np.asarray(W[f"net{i}_bo"]).tolist())
```

> **Reviewer note on this step (code): allowed.** Only reads shapes, ranges and output biases of the supplied weights; no network is run.

**Test harness** (ran the program)

~~~~text
Keys: ['net0_W1', 'net0_Wo', 'net0_b1', 'net0_bo', 'net1_W1', 'net1_Wo', 'net1_b1', 'net1_bo', 'net2_W1', 'net2_Wo', 'net2_b1', 'net2_bo', 'net3_W1', 'net3_Wo', 'net3_b1', 'net3_bo', 'net4_W1', 'net4_Wo', 'net4_b1', 'net4_bo', 'net5_W1', 'net5_Wo', 'net5_b1', 'net5_bo', 'net6_W1', 'net6_Wo', 'net6_b1', 'net6_bo', 'net7_W1', 'net7_Wo', 'net7_b1', 'net7_bo', 'selector_bits']
selector_bits: [3. 6. 8.]
net 0
W1 shape (9, 4) dtype float64 min -2.0 max 2.0
b1 shape (4,) dtype float64 min -1.5 max 1.5
Wo shape (4, 1) dtype float64 min -1.75 max 2.0
bo shape (1,) dtype float64 min 0.0 max 0.0
output_bias [0.0]
net 1
W1 shape (9, 4) dtype float64 min -2.0 max 2.0
b1 shape (4,) dtype float64 min -1.25 max 0.25
Wo shape (4, 1) dtype float64 min -1.5 max 1.5
bo shape (1,) dtype float64 min 0.0 max 0.0
output_bias [0.0]
net 2
W1 shape (9, 4) dtype float64 min -1.75 max 2.0
b1 shape (4,) dtype float64 min -2.0 max 1.75
Wo shape (4, 1) dtype float64 min -1.0 max -0.5
bo shape (1,) dtype float64 min -1.0 max -1.0
output_bias [-1.0]
net 3
W1 shape (9, 4) dtype float64 min -2.0 max 2.0
b1 shape (4,) dtype float64 min -2.0 max 1.25
Wo shape (4, 1) dtype float64 min -2.0 max 2.0
bo shape (1,) dtype float64 min -1.0 max -1.0
output_bias [-1.0]
net 4
W1 shape (9, 4) dtype float64 min -2.0 max 2.0
b1 shape (4,) dtype float64 min 0.5 max 2.0
Wo shape (4, 1) dtype float64 min -1.75 max 1.75
bo shape (1,) dtype float64 min 0.5 max 0.5
output_bias [0.5]
net 5
W1 shape (9, 4) dtype float64 min -2.0 max 2.0
b1 shape (4,) dtype float64 min 0.0 max 1.5
Wo shape (4, 1) dtype float64 min -1.0 max 1.75
bo shape (1,) dtype float64 min 1.0 max 1.0
output_bias [1.0]
net 6
W1 shape (9, 4) dtype float64 min -2.0 max 2.0
b1 shape (4,) dtype float64 min -0.5 max 2.0
Wo shape (4, 1) dtype float64 min -2.0 max 1.25
bo shape (1,) dtype float64 min 0.75 max 0.75
output_bias [0.75]
net 7
W1 shape (9, 4) dtype float64 min -2.0 max 2.0
b1 shape (4,) dtype float64 min -1.0 max 1.5
Wo shape (4, 1) dtype float64 min -1.25 max 1.25
bo shape (1,) dtype float64 min -0.25 max -0.25
output_bias [-0.25]

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

For each hidden unit, I’ll subtract \(M\) times the selector’s Hamming mismatch, with \(M\) exceeding the unit’s global preactivation upper bound. This preserves the selected source and disables all others. A Möbius transform of the output biases supplies the skip coefficients and four conjunction coefficients.

```python
# WHY: Build the merge analytically from weights and certify its routing bounds,
# bias decomposition, and exact-arithmetic conditions without running networks.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
selectors_raw = np.asarray(W["selector_bits"])
selectors = selectors_raw.astype(np.int64)
assert np.array_equal(selectors_raw, selectors)
assert len(set(selectors.tolist())) == len(selectors)

d = 9
b = len(selectors)
N = 1 << b
widths = [W[f"net{c}_W1"].shape[1] for c in range(N)]
H = sum(widths)
width = H + N - b - 1
assert width == 36
free = np.array([j for j in range(d) if j not in selectors], dtype=int)

out = {
    "W1": np.zeros((d, width), dtype=np.float64),
    "b1": np.zeros(width, dtype=np.float64),
    "Wo": np.zeros((width, 1), dtype=np.float64),
    "bo": np.zeros(1, dtype=np.float64),
    "skip": np.zeros((d, 1), dtype=np.float64),
}

source_biases = np.array(
    [W[f"net{c}_bo"][0] for c in range(N)], dtype=np.float64
)
beta = source_biases.copy()
for t in range(b):
    for mask in range(N):
        if mask & (1 << t):
            beta[mask] -= beta[mask ^ (1 << t)]

# Verify the bias transformation using its inverse, entirely on weight arrays.
reconstructed_biases = beta.copy()
for t in range(b):
    for mask in range(N):
        if mask & (1 << t):
            reconstructed_biases[mask] += reconstructed_biases[mask ^ (1 << t)]
assert np.array_equal(reconstructed_biases, source_biases)

offset = 0
upper_bounds = []
off_branch_bounds = []
for c, h in enumerate(widths):
    A = np.asarray(W[f"net{c}_W1"], dtype=np.float64)
    a = np.asarray(W[f"net{c}_b1"], dtype=np.float64)
    v = np.asarray(W[f"net{c}_Wo"], dtype=np.float64)

    # Interval upper bounds over the whole Boolean domain.
    U = a + np.maximum(A, 0.0).sum(axis=0)
    M = np.maximum(U, 0.0) + 1.0
    q = np.array([(c >> t) & 1 for t in range(b)], dtype=np.float64)

    gated_A = A.copy()
    gated_A[selectors, :] += (2.0 * q[:, None] - 1.0) * M[None, :]
    gated_a = a - q.sum() * M

    # Weight-difference identities certify unchanged matching-branch affines.
    delta_A = gated_A - A
    delta_a = gated_a - a
    assert np.array_equal(delta_A[free, :], np.zeros((len(free), h)))
    assert np.array_equal(
        delta_a + q @ delta_A[selectors, :], np.zeros(h)
    )
    # At least one selector mismatch subtracts at least M.
    assert np.all(U - M <= -1.0)

    sl = slice(offset, offset + h)
    out["W1"][:, sl] = gated_A
    out["b1"][sl] = gated_a
    out["Wo"][sl, :] = v
    offset += h
    upper_bounds.extend(U.tolist())
    off_branch_bounds.extend((U - M).tolist())

out["bo"][0] = beta[0]
for t, coordinate in enumerate(selectors):
    out["skip"][coordinate, 0] = beta[1 << t]

# For Boolean inputs, ReLU(sum_{t in S} x[s_t] - |S| + 1)
# is exactly the conjunction for S.
for mask in range(N):
    members = [t for t in range(b) if mask & (1 << t)]
    if len(members) < 2:
        continue
    out["W1"][selectors[members], offset] = 1.0
    out["b1"][offset] = 1.0 - len(members)
    out["Wo"][offset, 0] = beta[mask]
    offset += 1
assert offset == width

# Check dyadic coefficient grids and absolute-sum bounds. Together these
# certify exact float64 arithmetic on binary inputs for these small weights.
all_arrays = list(out.values())
for c in range(N):
    all_arrays.extend(
        np.asarray(W[f"net{c}_{name}"])
        for name in ("W1", "b1", "Wo", "bo")
    )
assert all(np.all(np.isfinite(a)) for a in all_arrays)
assert all(np.array_equal(4.0 * a, np.rint(4.0 * a)) for a in all_arrays)

def arithmetic_magnitude_bound(A, a, v, bias, skip=None):
    affine_bound = np.abs(a) + np.abs(A).sum(axis=0)
    output_bound = float(np.abs(bias).sum() +
                         np.sum(affine_bound[:, None] * np.abs(v)))
    if skip is not None:
        output_bound += float(np.abs(skip).sum())
    return max(float(affine_bound.max()), output_bound)

bounds = [arithmetic_magnitude_bound(
    out["W1"], out["b1"], out["Wo"], out["bo"], out["skip"]
)]
for c in range(N):
    bounds.append(arithmetic_magnitude_bound(
        W[f"net{c}_W1"], W[f"net{c}_b1"],
        W[f"net{c}_Wo"], W[f"net{c}_bo"]
    ))
assert max(bounds) < 2.0**45

assert sum(a.size for a in out.values()) == 406
np.savez("/work/answer.npz", **out)

print("BuildGateAndBias certificate:")
print("selector coordinates:", selectors.tolist())
print("source preactivation upper-bound range:",
      min(upper_bounds), max(upper_bounds))
print("uniform off-branch upper bound:", max(off_branch_bounds))
print("bias coefficients by subset mask:", beta.tolist())
print("quarter-grid certificate: passed")
print("absolute arithmetic magnitude bound:", max(bounds))
print("matching-branch weight identities: passed")
print("bias transform inverse identity: passed")
print("saved /work/answer.npz with 36 hidden units and 406 parameters")
print("No network forward evaluations performed.")
```

> **Reviewer note on this step (code): allowed.** Builds the merged weights analytically from a stated gating design, using global interval bounds and a Möbius transform of the source output biases (weights), with no forward pass on any input and no fitting to behavior.

**Test harness** (ran the program)

~~~~text
BuildGateAndBias certificate:
selector coordinates: [3, 6, 8]
source preactivation upper-bound range: 1.25 9.0
uniform off-branch upper bound: -1.0
bias coefficients by subset mask: [0.0, 0.0, -1.0, 0.0, 0.5, 0.5, 1.25, -1.5]
quarter-grid certificate: passed
absolute arithmetic magnitude bound: 1257.9375
matching-branch weight identities: passed
bias transform inverse identity: passed
saved /work/answer.npz with 36 hidden units and 406 parameters
No network forward evaluations performed.

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The construction checks passed: inactive branches have preactivations at most −1, matching branches are unchanged, and the bias decomposition is exact. The coefficient-grid and magnitude checks also certify exact float64 arithmetic on Boolean inputs. I’ll check the submission format now.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Created 32 selector-gated source units plus four bias-conjunction units and skip terms. `BuildGateAndBias` certified routing, bias reconstruction, and arithmetic exactness, establishing equality on all 512 inputs. CHECK passed. No forward tests were run; no remaining uncertainty.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
