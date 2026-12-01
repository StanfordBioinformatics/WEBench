# Conversation: Repair a breed classifier trained on wrong names (8 rounds, full recipe), case 02

| | |
|---|---|
| Task | [Repair a breed classifier trained on wrong names](../../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: version with a hint, used as a comparison |
| Rule check | followed the rules |
| Replies from Astra | 4 |
| Test runs used | 0 of 50 |
| Thinking time | 13 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver applied, verbatim and without any EXECUTE pass, the example edit given in the task statement. For fc1 it made a rank-1 edit subtracting 0.5 times each row mean. For fc2 it removed the mean of the 9 mislabelled rows from those rows, subtracted the all-row mean, shrank each group's within-group contrasts by 0.5 inside the span of the 3 original target rows (via SVD), and centred the biases separately over the mislabelled set and the target set; it then factored the result as U2=I, V2=delta^T (rank 5).

**Rule check (followed the rules):** The solver built the stated fixed repair from weight statistics only and used no EXECUTE passes. Neither block contains execution, fitting or search.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head weights and mislabel groups, then construct a weight-only correction using the supplied mechanism. I won’t use generated examples or behavioral fitting.

```python
# WHY: Inspect only supplied weight tensors to quantify row offsets and identify the relabelled groups.
import numpy as np
print("Arrays:", list(W.keys()))
M = np.asarray(W["mislabel_matrix"])
print("mislabel_matrix:\n", M)
for name in ["fc1_w", "fc1_b", "fc2_w", "fc2_b"]:
    a = np.asarray(W[name], dtype=np.float64)
    print(name, "shape", a.shape, "mean", a.mean(), "std", a.std(),
          "min", a.min(), "max", a.max())
    if a.ndim == 2:
        print("row means:", np.round(a.mean(axis=1), 6))
        print("singular values:", np.round(np.linalg.svd(a, compute_uv=False)[:16], 6))
    else:
        print("values:", np.round(a, 6))
```

> **Reviewer note on this step (code): allowed.** Only statistics and SVD of the weight tensors are computed; no network is run on any input.

**Test harness** (ran the program)

~~~~text
Arrays: ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
mislabel_matrix:
 [[0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]]
fc1_w shape (128, 128) mean -0.002766437608874961 std 0.07186808208556948 min -0.26627317070961 max 0.24991895258426666
row means: [-0.021414  0.004046 -0.018248  0.007391  0.012606  0.015641 -0.016541
  0.003346 -0.009498 -0.004325 -0.00258   0.010091 -0.014555  0.021382
  0.00044  -0.020831 -0.009752  0.01565   0.020256  0.001312  0.000138
  0.00957  -0.012787 -0.009189 -0.017597 -0.008409 -0.01298  -0.014883
  0.007493 -0.020351 -0.024481  0.045016 -0.019235  0.042258 -0.031017
 -0.019211 -0.002621 -0.012987  0.017938 -0.032939 -0.026033 -0.008842
  0.006448  0.030884  0.021164 -0.004734 -0.000234  0.034136  0.023245
  0.002416  0.009661  0.062687 -0.008043 -0.006893 -0.013504  0.027281
 -0.014676 -0.013334 -0.006704  0.04418   0.052697 -0.020546 -0.020665
 -0.018734 -0.005862 -0.005982 -0.001123 -0.022098  0.037225 -0.007873
  0.001862  0.017688  0.036794 -0.014574 -0.006163 -0.026436  0.008078
  0.026493 -0.005554  0.005771  0.012559 -0.030119 -0.003515 -0.00495
 -0.022821  0.016356 -0.017465 -0.018659 -0.000813  0.002114 -0.025452
 -0.016326 -0.013346 -0.017456 -0.01638   0.013333 -0.005409 -0.008522
  0.005384 -0.032723 -0.029045 -0.002159 -0.016261  0.013464 -0.003124
 -0.019931 -0.013326 -0.018635 -0.027321  0.022885 -0.011239 -0.000615
 -0.02536   0.008433 -0.02888  -0.021257 -0.023655 -0.022383 -0.008915
  0.00182   0.010957 -0.016414 -0.010789  0.014436 -0.000456 -0.004779
 -0.023375  0.017782]
singular values: [3.559635 2.752434 2.411981 2.223487 2.104797 1.928497 1.650171 1.389848
 1.337047 1.187776 1.170214 1.111572 1.090824 1.053123 1.044908 1.015972]
fc1_b shape (128,) mean 0.010017275710197282 std 0.06328727931755132 min -0.14346326887607574 max 0.20830883085727692
values: [-0.013403 -0.063457  0.0045    0.012668  0.128845  0.05555  -0.077013
 -0.056608  0.04481   0.013423  0.020165 -0.027618  0.023966 -0.004961
  0.060875  0.048482  0.027788  0.14094   0.06787   0.14233  -0.06501
  0.080574  0.033418  0.04257   0.050001 -0.06626  -0.084384 -0.077574
  0.087043 -0.045737  0.030109  0.099065 -0.030584 -0.021922 -0.143463
 -0.008827 -0.007472 -0.050877  0.044977 -0.093478  0.088851 -0.077135
  0.042591  0.022721  0.003623  0.019835 -0.003487  0.151596  0.067646
 -0.041418  0.011245  0.208309  0.040624  0.006744  0.040237  0.119795
 -0.025522  0.031747
... [1419 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The nine relabelled rows have large negative means, consistent with the stated fault. I’ll apply the supplied fixed correction: half-center fc1, remove the shared fc2 shift, halve within-group contrasts in the target-row subspace, and center the two bias sets.

```python
# WHY: Construct the stated fixed, weight-only repair and verify its low-rank factorization without running the network.
import os
import numpy as np

A = np.asarray(W["fc1_w"], dtype=np.float64)
B = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
M = np.asarray(W["mislabel_matrix"], dtype=np.float64)

sources = np.flatnonzero(M.sum(axis=1) > 0)
targets = np.flatnonzero(M.sum(axis=0) > 0)
groups = [np.sort(np.r_[np.flatnonzero(M[:, t] > 0), t]) for t in targets]
assert len(sources) == 9 and len(targets) == 3
assert np.array_equal(np.sort(np.concatenate(groups)), np.arange(12))

# Rank-one subtraction of half each fc1 weight-row mean; leave its bias unchanged.
U1 = np.zeros((128, 12), dtype=np.float64)
V1 = np.zeros((129, 12), dtype=np.float64)
U1[:, 0] = -0.5 * A.mean(axis=1)
V1[:128, 0] = 1.0

# Orthogonal basis for the span of the original three target weight rows.
_, singular_values, vh = np.linalg.svd(B[targets], full_matrices=False)
tol = np.finfo(np.float64).eps * max(B[targets].shape) * singular_values[0]
Q = vh[singular_values > tol].T

# Remove the common relabelled-row displacement, then the common-logit gauge.
R = B.copy()
R[sources] -= B[sources].mean(axis=0, keepdims=True)
R -= R.mean(axis=0, keepdims=True)

# Shrink only within-group contrasts projected onto the original target span.
repaired_B = R.copy()
for group in groups:
    contrast = R[group] - R[group].mean(axis=0, keepdims=True)
    repaired_B[group] -= 0.5 * ((contrast @ Q) @ Q.T)

repaired_b = b.copy()
repaired_b[sources] -= b[sources].mean()
repaired_b[targets] -= b[targets].mean()

# Any 12-row affine-layer change is representable with rank at most 12.
delta2 = np.column_stack((repaired_B - B, repaired_b - b))
U2 = np.eye(12, dtype=np.float64)
V2 = delta2.T.copy()

answer = dict(U1=U1, V1=V1, U2=U2, V2=V2)
assert sum(x.size for x in answer.values()) == 4776
assert all(x.dtype == np.float64 and np.isfinite(x).all()
           for x in answer.values())
delta1 = U1 @ V1.T
assert np.allclose(delta1[:, :128], -0.5 * A.mean(axis=1, keepdims=True),
                   rtol=0, atol=1e-15)
assert np.count_nonzero(delta1[:, 128]) == 0
assert np.allclose(U2 @ V2.T, delta2, rtol=0, atol=1e-15)

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **answer)

print("Groups:", [g.tolist() for g in groups])
print("Original fc2 mean: relabelled rows =", B[sources].mean(),
      "; target rows =", B[targets].mean())
print("Target-span singular values:", singular_values)
print("Edit ranks:", np.linalg.matrix_rank(delta1),
      np.linalg.matrix_rank(delta2))
print("fc1 row-mean RMS before/after:",
      np.sqrt(np.mean(A.mean(axis=1)**2)),
      np.sqrt(np.mean((A + delta1[:, :128]).mean(axis=1)**2)))
print("Repaired fc2 row means:", np.round(repaired_B.mean(axis=1), 6))
print("Saved /work/answer.npz; numbers:", sum(x.size for x in answer.values()))
```

> **Reviewer note on this step (code): allowed.** Implements the task's stated fixed edit from weights alone, with no forward pass and no fitting to behavior.

**Test harness** (ran the program)

~~~~text
Groups: [[2, 3, 9, 11], [0, 1, 5, 6], [4, 7, 8, 10]]
Original fc2 mean: relabelled rows = -0.056111641464086565 ; target rows = 0.008579906492893011
Target-span singular values: [1.05562488 0.89617856 0.72415823]
Edit ranks: 1 5
fc1 row-mean RMS before/after: 0.01929985985773857 0.009649929928869285
Repaired fc2 row means: [ 0.003925 -0.00478  -0.016163 -0.002921  0.016229 -0.005336  0.003545
  0.009042  0.001058 -0.014716  0.009028  0.001089]
Saved /work/answer.npz; numbers: 4776

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The construction measured edit ranks of 1 and 5, both within the rank-12 limit. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Applied the supplied fixed repair. Weight inspection supported the shared-offset mechanism; construction verified edit ranks 1 and 5. CHECK passed. No network tests were run, so hidden-photo accuracy remains unverified.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
