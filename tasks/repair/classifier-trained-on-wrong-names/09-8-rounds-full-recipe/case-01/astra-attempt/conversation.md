# Conversation: Repair a breed classifier trained on wrong names (8 rounds, full recipe), case 01

| | |
|---|---|
| Task | [Repair a breed classifier trained on wrong names](../../../README.md) |
| Result | **Passed** |
| How it counts | not scored, this version is not in the benchmark: version with a hint, used as a comparison |
| Rule check | followed the rules |
| Replies from Astra | 4 |
| Test runs used | 0 of 50 |
| Thinking time | 25 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver applied the example edit from the task statement with its fixed coefficients. For fc1 it subtracted 0.5 times each row mean as a rank-1 U1 V1^T term, leaving the biases unchanged. For fc2 it subtracted the mean of the 9 mislabelled rows from those rows, subtracted the all-row mean, shrank each row's deviation from its group mean by 0.5 inside the span of the 3 original target rows, and re-centred biases within the mislabelled and target sets, encoding this as U2=I and V2=delta^T.

**Rule check (followed the rules):** The solver applied the task's stated weight-only repair and used no EXECUTE passes. No forward pass and no fitting occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head weights and relabelling groups, then apply the supplied repair mechanism. I won’t use synthetic images to fit the edit.

```python
# WHY: Inspect weight-only statistics and the mislabel matrix to establish the repair groups.
import numpy as np
A = np.asarray(W["fc1_w"], dtype=np.float64)
b = np.asarray(W["fc1_b"], dtype=np.float64)
B = np.asarray(W["fc2_w"], dtype=np.float64)
c = np.asarray(W["fc2_b"], dtype=np.float64)
M = np.asarray(W["mislabel_matrix"], dtype=np.float64)
np.set_printoptions(precision=5, suppress=True, linewidth=180)
dest = np.argmax(M, axis=1)
targets = np.flatnonzero(M.sum(axis=0) > 1)
changed = np.flatnonzero(dest != np.arange(12))
print("Mapping:", dest)
print("Targets:", targets, "Mislabelled:", changed)
print("fc1 norms: weights, bias, constant-row component:",
      np.linalg.norm(A), np.linalg.norm(b),
      np.linalg.norm(A.mean(axis=1)[:, None] * np.ones_like(A)))
print("fc1 row-mean quantiles:", np.quantile(A.mean(axis=1), [0, .1, .25, .5, .75, .9, 1]))
print("fc1 bias quantiles:", np.quantile(b, [0, .1, .25, .5, .75, .9, 1]))
print("fc2 row means:", B.mean(axis=1))
print("fc2 row norms:", np.linalg.norm(B, axis=1))
print("fc2 biases:", c)
print("fc2 singular values:", np.linalg.svd(B, compute_uv=False))
print("Mislabelled mean-row norm:", np.linalg.norm(B[changed].mean(axis=0)))
print("Target mean-row norm:", np.linalg.norm(B[targets].mean(axis=0)))
```


The diagnostics above use only the supplied weights.

> **Reviewer note on this step (code): allowed.** Only weight statistics are computed; no network is run on any input.

**Test harness** (ran the program)

~~~~text
Mapping: [10  0  1  0  3 10  1 10  3  3  0  1]
Targets: [ 1  3 10] Mislabelled: [ 0  1  2  3  4  5  6  7  8  9 10 11]
fc1 norms: weights, bias, constant-row component: 9.309429914372583 0.6622600981052502 2.6947445908193353
fc1 row-mean quantiles: [-0.04595 -0.0268  -0.01683 -0.00181  0.01023  0.02633  0.06123]
fc1 bias quantiles: [-0.11241 -0.04768 -0.01528  0.01766  0.05921  0.09457  0.15803]
fc2 row means: [-0.0642  -0.00336 -0.04719  0.0041  -0.07641 -0.05457 -0.05571 -0.05232 -0.05977 -0.04539  0.00591 -0.03811]
fc2 row norms: [1.33742 0.97176 1.06509 0.95641 1.39639 1.27475 1.20972 1.22235 1.14047 1.12295 1.0342  1.05171]
fc2 biases: [-0.09136  0.11315  0.05014 -0.11098  0.01074  0.03714 -0.02103 -0.06673 -0.00634 -0.0862   0.02438 -0.16316]
fc2 singular values: [2.49373 1.66213 1.19672 1.1858  0.94774 0.86624 0.84558 0.72468 0.68771 0.56482 0.5509  0.49811]
Mislabelled mean-row norm: 0.5966516867999495
Target mean-row norm: 0.481849112038861

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The matrix appears to omit unchanged labels, so zero rows must map to themselves. I’ll apply the supplied fixed-coefficient repair using the nine off-diagonal source rows.

```python
# WHY: Construct the stated analytic repair from weights alone, then encode it as rank-12 edits.
import numpy as np

A = np.asarray(W["fc1_w"], dtype=np.float64)
b = np.asarray(W["fc1_b"], dtype=np.float64)
B = np.asarray(W["fc2_w"], dtype=np.float64)
c = np.asarray(W["fc2_b"], dtype=np.float64)
M = np.array(W["mislabel_matrix"], dtype=np.float64, copy=True)

np.fill_diagonal(M, 0.0)
changed = np.flatnonzero(np.any(M != 0, axis=1))
targets = np.flatnonzero(np.any(M != 0, axis=0))
assert np.array_equal(changed, [0, 2, 4, 5, 6, 7, 8, 9, 11])
assert np.array_equal(targets, [1, 3, 10])
assert np.all(np.count_nonzero(M[changed], axis=1) == 1)

mapping = np.arange(12)
mapping[changed] = np.argmax(M[changed], axis=1)
groups = [np.flatnonzero(mapping == t) for t in targets]
assert all(len(group) == 4 for group in groups)
assert np.array_equal(np.sort(np.concatenate(groups)), np.arange(12))

# fc1: halve the constant component in each weight row, leaving biases unchanged.
U1 = np.zeros((128, 12), dtype=np.float64)
V1 = np.zeros((129, 12), dtype=np.float64)
U1[:, 0] = -0.5 * A.mean(axis=1)
V1[:128, 0] = 1.0

# fc2: remove the shared mislabelled-row component and the softmax-common component.
R = B.copy()
R[changed] -= B[changed].mean(axis=0)
R -= R.mean(axis=0)

# Use the span of the original three target rows, as specified.
_, singular_values, vh = np.linalg.svd(B[targets], full_matrices=False)
assert singular_values[-1] > 1e-10 * singular_values[0]
P = vh.T @ vh

group_means = np.empty_like(R)
for group in groups:
    group_means[group] = R[group].mean(axis=0)
repaired_B = R - 0.5 * ((R - group_means) @ P)

repaired_c = c.copy()
repaired_c[changed] -= c[changed].mean()
repaired_c[targets] -= c[targets].mean()

# Any 12-row fc2 edit has rank at most 12.
delta2 = np.column_stack((repaired_B - B, repaired_c - c))
U2 = np.eye(12, dtype=np.float64)
V2 = delta2.T.copy()

arrays = dict(U1=U1, V1=V1, U2=U2, V2=V2)
expected_shapes = dict(U1=(128,12), V1=(129,12), U2=(12,12), V2=(129,12))
for key, value in arrays.items():
    assert value.shape == expected_shapes[key]
    assert value.dtype == np.float64
    assert np.isfinite(value).all()

np.savez("/work/answer.npz", **arrays)

# Verify the factorization against the intended weight transformation.
delta1 = U1 @ V1.T
expected_A = A - 0.5 * A.mean(axis=1, keepdims=True)
assert np.allclose(A + delta1[:, :128], expected_A, rtol=0, atol=1e-15)
assert np.array_equal(delta1[:, 128], np.zeros(128))
assert np.allclose(U2 @ V2.T, delta2, rtol=0, atol=1e-15)

print("Groups:", [group.tolist() for group in groups])
print("Mislabelled mean-row norm:", np.linalg.norm(B[changed].mean(axis=0)))
print("Target-span singular values:", singular_values)
print("Projection idempotence error:", np.linalg.norm(P @ P - P))
print("Edit ranks:", np.linalg.matrix_rank(delta1), np.linalg.matrix_rank(delta2))
print("Edit Frobenius norms:", np.linalg.norm(delta1), np.linalg.norm(delta2))
print("Submitted numbers:", sum(value.size for value in arrays.values()))
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Implements the stated analytic repair from weights alone, with no execution and no fitting to behavior.

**Test harness** (ran the program)

~~~~text
Groups: [[1, 2, 6, 11], [3, 4, 8, 9], [0, 5, 7, 10]]
Mislabelled mean-row norm: 0.8229930970168589
Target-span singular values: [1.15468305 0.97688243 0.80063188]
Projection idempotence error: 1.3381462929381136e-15
Edit ranks: 1 5
Edit Frobenius norms: 1.3473722954096676 2.5548934628889457
Submitted numbers: 4776
Saved /work/answer.npz

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

Weight-only checks confirm edit ranks of 1 and 5, within the rank-12 limits, and 4,776 finite float64 entries. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Applied the supplied fixed-coefficient repair. The construction block verified edit ranks 1 and 5 and exact factorization; CHECK confirmed valid format. No networks or photographs were tested, so restored accuracy remains unverified.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
