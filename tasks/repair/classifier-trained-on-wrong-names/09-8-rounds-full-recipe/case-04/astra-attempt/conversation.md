# Conversation: Repair a breed classifier trained on wrong names (8 rounds, full recipe), case 04

| | |
|---|---|
| Task | [Repair a breed classifier trained on wrong names](../../../README.md) |
| Result | **Passed** |
| How it counts | not scored, this version is not in the benchmark: version with a hint, used as a comparison |
| Rule check | followed the rules |
| Replies from Astra | 4 |
| Test runs used | 0 of 50 |
| Thinking time | 7 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver copied the example edit given in the task statement, with its fixed coefficients and no tuning. For fc1 it subtracted 0.5 times each row's mean as a rank-1 edit and left fc1_b unchanged. For fc2_w it subtracted the mean of the 9 mislabelled rows from those rows, centred all 12 rows, then removed half of each row's within-group deviation projected onto the span of the 3 original target rows; it centred the fc2 biases separately within the source and target sets and wrote the fc2 change as U2=I, V2=delta^T (rank 5).

**Rule check (followed the rules):** The solver built the edit described in the task from weights alone and used no EXECUTE passes. It ran no network outside EXECUTE and did no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head weights and mislabel groups, then construct the stated low-rank repair without running the network or fitting to examples.
```python
# WHY: Inspect only supplied weights and the mislabel matrix to establish groups and fault-related row statistics.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=160)
print("arrays:", sorted(W.keys()))
M = np.asarray(W["mislabel_matrix"])
print("mislabel_matrix:\n", M)
targets = np.flatnonzero(M.sum(axis=0) > 1)
sources = np.array([i for i in range(12) if M[i, i] == 0])
print("targets:", targets, "mislabelled breeds:", sources)
for name in ("fc1_w", "fc1_b", "fc2_w", "fc2_b"):
    A = np.asarray(W[name], dtype=np.float64)
    print(name, "shape", A.shape, "norm", np.linalg.norm(A),
          "min/max", (A.min(), A.max()), "mean/std", (A.mean(), A.std()))
    if A.ndim == 2:
        means = A.mean(axis=1)
        print("  row means:", means)
        print("  row centred norms:", np.linalg.norm(A-means[:,None], axis=1))
    else:
        print("  values:", A)
print("fc1 singular values:", np.linalg.svd(W["fc1_w"], compute_uv=False))
print("fc2 singular values:", np.linalg.svd(W["fc2_w"], compute_uv=False))
```


The inspection above uses weights only; it does not evaluate the network.

> **Reviewer note on this step (code): allowed.** Only weight statistics and SVD are computed; no network is run on any input.

**Test harness** (ran the program)

~~~~text
arrays: ['attn_q', 'conv1_b', 'conv1_w', 'conv2_b', 'conv2_w', 'conv3_b', 'conv3_w', 'conv4_b', 'conv4_w', 'conv5_b', 'conv5_w', 'conv6_b', 'conv6_w', 'fc1_b', 'fc1_w', 'fc2_b', 'fc2_w', 'mislabel_matrix']
mislabel_matrix:
 [[0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]]
targets: [0 2 5] mislabelled breeds: [ 0  1  2  3  4  5  6  7  8  9 10 11]
fc1_w shape (128, 128) norm 9.224051302151134 min/max (np.float64(-0.2698289155960083), np.float64(0.28163817524909973)) mean/std (np.float64(-0.001609467130610942), np.float64(0.07204492547699602))
  row means: [-0.013572  0.039328 -0.029101 -0.020468 -0.007401 -0.021428  0.02652   0.004967  0.028971  0.007674 -0.004715 -0.004146  0.024657  0.011029 -0.004859
 -0.008108 -0.017616 -0.022431  0.044061  0.01671  -0.019906  0.047697  0.016831  0.010934 -0.026535 -0.02075  -0.008942 -0.024398  0.00607  -0.010682
 -0.000389  0.007637 -0.010408  0.002057  0.018747  0.004871 -0.001176  0.005338 -0.015752  0.000489 -0.010045 -0.022532  0.049129 -0.004009  0.000638
 -0.009126 -0.018158 -0.017431  0.010404 -0.018148 -0.018631 -0.026343 -0.01986   0.00074   0.00982  -0.01255  -0.007193 -0.000289 -0.004932 -0.026885
  0.039385 -0.011414 -0.028602  0.031033  0.01609  -0.021283  0.004741 -0.016403 -0.02057  -0.011815 -0.017319 -0.00218   0.006852  0.011965  0.009794
  0.017289  0.006401 -0.015322  0.035111 -0.020189 -0.008723 -0.01529   0.002464 -0.010164 -0.001568  0.00687   0.030084  0.0012    0.035732 -0.023663
  0.000155 -0.019212 -0.026801  0.00734  -0.000483 -0.01068  -0.029324  0.003756  0.001106 -0.013553 -0.004905  0.000777  0.00358  -0.004533 -0.009718
 -0.019842 -0.014491  0.034575 -0.008233 -0.002448 -0.030849 -0.001961  0.000397 -0.006552  0.012482 -0.018201 -0.014286  0.009414  0.007881 -0.017404
  0.049959  0.028399  0.001586 -0.01908   0.02075  -0.004682 -0.024453 -0.003394]
  row centred norms: [0.777212 0.69734  0.786273 0.713632 0.821115 0.86616  0.646264 0.694326 0.674341 0.85101  0.804947 0.798808 0.706052 0.829489 0.81029  0.754    0.768919
 0.802022 0.807589 0.877896 0.732554 0.659578 0.701479 0.764795 0.525004 0.725176 0.777709 0.877636 0.715812 0.888632 0.737112 0.79671  0.854799 0.721819
 0.726888 0.758484 0.807643 0.817057 0.870133 0.816323 0.794099 0.586487 0.725787 0.825759 0.742794 0.79949  0.70631  0.930122 0.847294 0.957794 0.678321
 0.751829 0.735208 0.70562  0.732297 0.806131 0.803047 0.892089 0.928674 0.852726 0.762233 0.807623 0.706816 0.643465 0.775232 0.6838   0.777751 0.7506
 0.781808 0.826282 0.832634 0.790698 0.929129 0.796422 0.75877  0.752639 0.804502 0.833625 0.70
... [4125 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The matrix records only changed labels, so its nine nonzero rows identify the mislabelled breeds. I’ll apply the supplied fixed-coefficient repair exactly.
```python
# WHY: Construct the stated weight-only repair, factor it into the required rank-12 edits, and verify reconstruction.
import numpy as np
import os

A1 = np.asarray(W["fc1_w"], dtype=np.float64)
b1 = np.asarray(W["fc1_b"], dtype=np.float64)
A2 = np.asarray(W["fc2_w"], dtype=np.float64)
b2 = np.asarray(W["fc2_b"], dtype=np.float64)
M = np.asarray(W["mislabel_matrix"], dtype=np.float64)

sources = np.flatnonzero(M.sum(axis=1) > 0)
targets = np.flatnonzero(M.sum(axis=0) > 0)
assert len(sources) == 9 and len(targets) == 3
assert not np.intersect1d(sources, targets).size
assert np.array_equal(np.sort(np.r_[sources, targets]), np.arange(12))
groups = [np.r_[t, np.flatnonzero(M[:, t] > 0)] for t in targets]
assert all(len(g) == 4 for g in groups)
assert np.array_equal(np.sort(np.concatenate(groups)), np.arange(12))

# Layer 1: remove half of each weight-row mean; leave biases unchanged.
U1 = np.zeros((128, 12), dtype=np.float64)
V1 = np.zeros((129, 12), dtype=np.float64)
U1[:, 0] = -0.5 * A1.mean(axis=1)
V1[:128, 0] = 1.0

# Layer 2: remove the shared mislabelled-row component and common row gauge.
shared = A2[sources].mean(axis=0)
R = A2.copy()
R[sources] -= shared
R -= R.mean(axis=0, keepdims=True)

# Project onto the span of the ORIGINAL target rows.
Q, _ = np.linalg.qr(A2[targets].T, mode="reduced")
assert np.linalg.matrix_rank(A2[targets]) == 3
group_means = np.empty_like(R)
for group in groups:
    group_means[group] = R[group].mean(axis=0)
A2_repaired = R - 0.5 * (((R - group_means) @ Q) @ Q.T)

# Centre biases separately for the nine sources and three targets.
b2_repaired = b2.copy()
b2_repaired[sources] -= b2[sources].mean()
b2_repaired[targets] -= b2[targets].mean()

delta2 = np.column_stack((A2_repaired - A2, b2_repaired - b2))
U2 = np.eye(12, dtype=np.float64)
V2 = delta2.T.copy()

arrays = dict(U1=U1, V1=V1, U2=U2, V2=V2)
expected_shapes = dict(U1=(128,12), V1=(129,12), U2=(12,12), V2=(129,12))
for name, array in arrays.items():
    assert array.shape == expected_shapes[name]
    assert array.dtype == np.float64
    assert np.isfinite(array).all()
assert sum(a.size for a in arrays.values()) == 4776

delta1 = U1 @ V1.T
assert np.all(delta1[:, -1] == 0)
assert np.allclose(A1 + delta1[:, :128],
                   A1 - 0.5 * A1.mean(axis=1, keepdims=True),
                   rtol=0, atol=1e-15)
assert np.array_equal(U2 @ V2.T, delta2)
for group in groups:
    assert np.allclose(A2_repaired[group].mean(axis=0),
                       R[group].mean(axis=0), rtol=0, atol=1e-15)

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **arrays)

print("Targets:", targets.tolist())
print("Mislabelled breeds:", sources.tolist())
print("Groups:", [g.tolist() for g in groups])
print("Original mean weight, sources:", A2[sources].mean())
print("Original mean weight, targets:", A2[targets].mean())
print("Shared source-row component norm:", np.linalg.norm(shared))
print("Edit ranks:", np.linalg.matrix_rank(delta1), np.linalg.matrix_rank(delta2))
print("Edit Frobenius norms:", np.linalg.norm(delta1), np.linalg.norm(delta2))
print("All factorisation and preservation checks passed.")
print("Saved /work/answer.npz; no network evaluations performed.")
```

> **Reviewer note on this step (code): allowed.** Implements the task's stated fixed-coefficient edit from weights and the mislabel matrix only, with no execution or fitting to behavior.

**Test harness** (ran the program)

~~~~text
Targets: [0, 2, 5]
Mislabelled breeds: [1, 3, 4, 6, 7, 8, 9, 10, 11]
Groups: [[0, 1, 3, 10], [2, 6, 7, 9], [5, 4, 8, 11]]
Original mean weight, sources: -0.06489512363863999
Original mean weight, targets: -0.0006986702422485299
Shared source-row component norm: 0.996238847888444
Edit ranks: 1 5
Edit Frobenius norms: 1.1843157197026781 3.0647557405126236
All factorisation and preservation checks passed.
Saved /work/answer.npz; no network evaluations performed.

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

The weight-only checks passed; the edits have ranks 1 and 5, within the rank-12 limits. I’ll check the submission format.
```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

Implemented the stated 0.5 row-mean and group-projection repair. The construction block verified ranks 1 and 5; CHECK confirmed valid format. No network tests were run, so photo accuracy remains unverified.
```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
