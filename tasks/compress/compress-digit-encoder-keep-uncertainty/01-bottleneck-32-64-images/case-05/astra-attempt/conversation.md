# Conversation: Compress a digit encoder and keep its uncertainty (bottleneck 32, 64 images), case 05

| | |
|---|---|
| Task | [Compress a digit encoder and keep its uncertainty](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 56 |
| Test runs used | 48 of 50 |
| Thinking time | 24 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The submitted 'spatial_head' candidate is a two-sided weighted SVD of W, truncated to rank 32. The input side uses a shrinkage-regularized calibration second moment mixed with copies blurred by fixed one-pixel translations. The output side uses a weight-only head metric H = F + diag(F), with F = B^T B and B = [M; sqrt(8 e^-2) L] (fixed logvar -2, ReLU gates treated as independent coin flips); it was chosen from six prebuilt candidates by comparing EXECUTE outputs on X_cal and on shifted/noisy probe images.

**Rule check (followed the rules):** All candidates were built from weights and calibration summary statistics, every network output came from EXECUTE, and the final choice was a selection among unchanged prebuilt candidates. No forward pass outside EXECUTE and no fitting was found.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights and calibration covariance, then construct low-rank candidates from weight-based objectives. I’ll use EXECUTE only to compare candidates, not to fit them.

```python
# WHY: Inspect tensor shapes, weight spectra, and permitted calibration summary statistics.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k, v in W.items()})
for k, v in W.items():
    v = np.asarray(v)
    print(k, v.shape, v.dtype, "range", float(v.min()), float(v.max()),
          "norm", float(np.linalg.norm(v)))
A = np.asarray(W["W"])
X = np.asarray(W["X_cal"])
m = X.mean(axis=0)
C = X.T @ X / len(X)
Cc = C - np.outer(m, m)
np.savez("/work/input_statistics.npz", mean=m, second_moment=C, covariance=Cc)
s = np.linalg.svd(A, compute_uv=False)
print("W singular values", np.round(s, 5))
print("second-moment eigenvalues", np.round(np.linalg.eigvalsh(C)[::-1], 7))
print("mean image", np.round(m.reshape(8, 8), 3))
print("rms image", np.round(np.sqrt(np.diag(C)).reshape(8, 8), 3))
print("head norms", np.linalg.norm(W["M"], axis=1), np.linalg.norm(W["L"], axis=1))
print("bias percentiles", np.quantile(W["b"], [0, .1, .25, .5, .75, .9, 1]))
```


The inspection block above uses only weights and calibration summary statistics; it does not run the network.

> **Reviewer note on this step (code): allowed.** Computes weight spectra and calibration mean and covariance only; no network is run.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'b', 'M', 'a', 'L', 'd', 'D1', 'e1', 'D2', 'e2', 'X_cal']
W (128, 64) float64 range -0.9096588492393494 0.8435583114624023 norm 11.687976625077692
b (128,) float64 range -0.158788800239563 0.23292693495750427 norm 0.9793758726082527
M (8, 128) float64 range -0.5956278443336487 0.6040082573890686 norm 4.397448728023167
a (8,) float64 range -0.047980260103940964 0.08669018745422363 norm 0.14773182196644633
L (8, 128) float64 range -0.21811944246292114 0.15119053423404694 norm 1.855033631092022
d (8,) float64 range -0.081781305372715 0.03627408295869827 norm 0.13370814834196035
D1 (128, 8) float64 range -0.6638451814651489 0.6914315819740295 norm 7.973583450562664
e1 (128,) float64 range -0.45577341318130493 0.4245183765888214 norm 2.477996616933885
D2 (64, 128) float64 range -0.4948141574859619 0.6485471725463867 norm 6.573047449649569
e2 (64,) float64 range -0.08286308497190475 0.11050865054130554 norm 0.3790630891644027
X_cal (64, 64) float64 range 0.0 1.0 norm 31.4124527456867
W singular values [4.84138 3.6102  3.10373 2.61912 2.57283 2.34293 2.1987  2.11016 2.02719
 1.95678 1.881   1.77875 1.70881 1.64001 1.62372 1.51086 1.49244 1.45444
 1.4285  1.3287  1.28442 1.25813 1.2018  1.1823  1.1627  1.13924 1.10405
 1.0786  1.0344  1.01496 0.99136 0.96363 0.95092 0.91964 0.89397 0.87734
 0.84756 0.82799 0.81361 0.79414 0.78539 0.75328 0.72808 0.70583 0.68852
 0.67959 0.66396 0.63665 0.63004 0.60871 0.59718 0.55949 0.55099 0.52545
 0.51323 0.50069 0.47686 0.4504  0.43285 0.42569 0.38524 0.36002 0.33722
 0.28167]
second-moment eigenvalues [ 1.09492258e+01  7.41448900e-01  6.29753400e-01  5.71933100e-01
  4.48577200e-01  2.97264300e-01  2.42252300e-01  1.97220200e-01
  1.80466300e-01  1.56695300e-01  1.31278600e-01  9.96882000e-02
  9.02395000e-02  7.79221000e-02  7.61032000e-02  5.97393000e-02
  5.49061000e-02  4.85955000e-02  4.11656000e-02  3.92373000e-02
  3.30427000e-02  3.02970000e-02  2.71432000e-02  2.48207000e-02
  2.23110000e-02  1.96171000e-02  1.58930000e-02  1.36642000e-02
  1.23660000e-02  1.18507000e-02  1.00555000e-02  8.77670000e-03
  8.29320000e-03  7.72610000e-03  5.96760000e-03  4.97540000e-03
  4.19490000e-03  3.73830000e-03  3.19760000e-03  3.03250000e-03
  2.37280000e-03  2.27510000e-03  1.86490000e-03  1.46030000e-03
  1.26750000e-03  9.19300000e-04  8.51700000e-04  7.26600000e-04
  4.55600000e-04  3.45300000e-04  3.15700000e-04  1.72900000e-04
  9.04000000e-05  4.00000000e-05  1.28000000e-05  2.00000000e-07
  0.00000000e+00  0.00000000e+00  0.00000000e+00  0.00000000e+00
 -0.00000000e+00 -0.00000000e+00 -0.00000000e+00 -0.00000000e+00]
mean image [[0.    0.028 0.383 0.808 0.781 0.418 0.119 0.007]
 [0.    0.188 0.714 0.743 0.605 0.529 0.134 0.007]
 [0.001 0.208 0.633 0.398 0.429 0.438 0.117 0.006]
 [0.    0.142 0.618 0.608 0.639 0.394 0.163 0.001]
 [0.    0.135 0.5   0.635 0.612 0.444 0.147 0.   ]
 [0.002 0.092 0.47  0.521 0.471 0.452 0.199 0.007]
 [0.009 0.065 0.526 0.618 0.576 0.515 0.203 0.01 ]
 [0.    0.02
... [832 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll build six candidates using covariance-weighted matrix decompositions. The head-aware variants use a fixed ReLU slope model and preserve directions important to both latent heads; none uses network outputs.

```python
# WHY: Construct fixed rank-32 candidates from weights and input summary statistics only.
import numpy as np
from pathlib import Path

Z = np.load("/work/source_arrays.npz")
S = np.load("/work/input_statistics.npz")
A, M, L = Z["W"], Z["M"], Z["L"]
C, Cc, m = S["second_moment"], S["covariance"], S["mean"]
n, p, rank = len(Z["X_cal"]), 64, 32

# Stabilize unobserved pixel directions, without assigning them substantial mass.
ridge = 1e-4 * np.trace(Cc) / p
C_emp = C + ridge * np.eye(p)

# A fixed effective-dimension shrinkage rule, using covariance only.
effdim = np.trace(Cc)**2 / np.sum(Cc * Cc)
alpha = effdim / (n + effdim)
C_reg = np.outer(m, m) + (1-alpha)*Cc + alpha*np.diag(np.diag(Cc))
C_reg += ridge*np.eye(p)

# Covariance under a fixed mixture of small spatial translations.
# Each T is an image-independent linear operator, not a network execution.
translations = []
for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
    P = np.zeros((64, 64))
    for y in range(8):
        for x in range(8):
            sy, sx = y-dy, x-dx
            if 0 <= sy < 8 and 0 <= sx < 8:
                P[y*8+x, sy*8+sx] = 1.0
    translations.append(.5*np.eye(64) + .5*P)
C_aug = .6*C_reg + .1*sum(T @ C_reg @ T.T for T in translations)

# Local latent KL scaling at the specification's log-variance offset -2.
# tanh is bounded in slope by 1; l therefore has slope at most 4.
B = np.vstack([M, np.sqrt(8*np.exp(-2))*L])
F = B.T @ B
row_metric = np.diag(np.diag(F))
# For independent balanced binary ReLU slopes, E[G F G] = (F+diag(F))/4.
# The common scalar does not change the minimizer.
H = F + row_metric

def root(C):
    lam, Q = np.linalg.eigh((C+C.T)/2)
    if lam.min() <= 0:
        raise ValueError(lam.min())
    return (Q*np.sqrt(lam))@Q.T, (Q*(1/np.sqrt(lam)))@Q.T

def save_factor(name, U, V):
    # Rebalance the factors by an exact small SVD, without changing their product.
    Qu, Ru = np.linalg.qr(U)
    Qv, Rv = np.linalg.qr(V.T)
    P, s, Qt = np.linalg.svd(Ru@Rv.T, full_matrices=False)
    U = (Qu@P)*np.sqrt(s)
    V = np.sqrt(s)[:, None]*(Qt@Qv.T)
    assert U.shape == (128,32) and V.shape == (32,64)
    np.savez("/work/"+name+".npz", U=U.astype(np.float64), V=V.astype(np.float64))
    return U@V

def weighted_svd(name, covariance, metric):
    R, Ri = root(covariance)
    Q, Qi = root(metric)
    P, s, Vt = np.linalg.svd(Q@A@R, full_matrices=False)
    U = (Qi@P[:, :rank])*np.sqrt(s[:rank])
    V = np.sqrt(s[:rank])[:, None]*(Vt[:rank]@Ri)
    Ap = save_factor(name, U, V)
    print(name, "weighted discarded energy", float(np.sum(s[rank:]**2)),
          "relative Frobenius error", float(np.linalg.norm(Ap-A)/np.linalg.norm(A)))
    return Ap

candidates = {}
for name, cov, metric in [
    ("emp_hidden", C_emp, np.eye(128)),
    ("reg_hidden", C_reg, np.eye(128)),
    ("emp_head", C_emp, H),
    ("reg_head", C_reg, H),
    ("spatial_head", C_aug, H),
]:
    candidates[name] = weighted_svd(name, cov, metric)

# Preserve the full linear mean/log-variance head maps exactly.
# Spend the remaining 16 input directions on row-weighted hidden residuals.
R, Ri = root(C_reg)
_, sb, Vtb = np.linalg.svd(B@A@R, full_matrices=False)
q = int(np.sum(sb > 1e-10*sb[0]))
Q0 = Vtb[:q].T
P0 = Q0@Q0.T
residual = np.sqrt(np.diag(F))[:, None]*(A@R@(np.eye(64)-P0))
_, _, Vr = np.linalg.svd(residual, full_matrices=False)
Q1 = Vr[:rank-q].T
Qall = np.concatenate([Q0, Q1], axis=1)
Qall, _ = np.linalg.qr(Qall)
Ap = save_factor("exact_heads", A@R@Qall, Qall.T@Ri)
candidates["exact_heads"] = Ap
print("exact_heads linear-head residual", np.linalg.norm(B@(Ap-A)))
print("effective covariance dimension", effdim, "shrinkage", alpha, "ridge", ridge)

# Weight-only audit statistics; these are not activation or output measurements.
for name, Ap in candidates.items():
    E = Ap-A
    print(name, "empirical preactivation energy", np.trace(E@C@E.T),
          "regularized head-metric energy", np.trace(H@E@C_reg@E.T))

np.savez("/work/design_statistics.npz", C_emp=C_emp, C_reg=C_reg, C_aug=C_aug,
         H=H, F=F, alpha=alpha, ridge=ridge)
X = Z["X_cal"]
for i in range(4):
    np.save(f"/work/cal_{i}.npy", X[16*i:16*(i+1)])
print("Candidates saved:", list(candidates))
```

> **Reviewer note on this step (code): allowed.** Builds rank-32 candidates by weighted SVD of W, using input covariance and a metric from the head weights, with no activations or outputs.

**Test harness** (ran the program)

~~~~text
emp_hidden weighted discarded energy 0.03500644341285515 relative Frobenius error 0.5290628404202721
reg_hidden weighted discarded energy 0.1279236346563683 relative Frobenius error 0.5207912337760588
emp_head weighted discarded energy 0.006137449829175412 relative Frobenius error 0.5835972120041497
reg_head weighted discarded energy 0.02020673278352874 relative Frobenius error 0.5728388217550051
spatial_head weighted discarded energy 0.024582778222722257 relative Frobenius error 0.5084597279306851
exact_heads linear-head residual 3.9023499277787345e-13
effective covariance dimension 11.576422758778502 shrinkage 0.15317505560864686 ridge 7.330003380775452e-06
emp_hidden empirical preactivation energy 0.03472616002248971 regularized head-metric energy 0.04457472240964421
reg_hidden empirical preactivation energy 0.04990866330975212 regularized head-metric energy 0.03519593339542122
emp_head empirical preactivation energy 0.04368075691576358 regularized head-metric energy 0.02474058368402112
reg_head empirical preactivation energy 0.061285193712188706 regularized head-metric energy 0.02020673278352872
spatial_head empirical preactivation energy 0.09136060129062462 regularized head-metric energy 0.025194090317623104
exact_heads empirical preactivation energy 0.08058052959900977 regularized head-metric energy 0.024727095987966928
Candidates saved: ['emp_hidden', 'reg_hidden', 'emp_head', 'reg_head', 'spatial_head', 'exact_heads']

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

I’ll measure the source on the calibration images for later candidate comparisons.

```execute
{"networks":["source"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

I’ll record the source’s second calibration batch.

```execute
{"networks":["source"],"inputs":"/work/cal_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 5: Astra

I’ll record the source’s third calibration batch.

```execute
{"networks":["source"],"inputs":"/work/cal_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 85 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 6: Astra

I’ll complete the source calibration measurements.

```execute
{"networks":["source"],"inputs":"/work/cal_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 84 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 7: Astra

I’ll evaluate the empirical-covariance hidden-layer approximation, batch 1 of 4.

```execute
{"networks":["/work/emp_hidden.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"emp_hidden__outputs": "array of shape [16, 16]", "emp_hidden__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 83 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 8: Astra

I’ll evaluate the same fixed candidate on batch 2.

```execute
{"networks":["/work/emp_hidden.npz"],"inputs":"/work/cal_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"emp_hidden__outputs": "array of shape [16, 16]", "emp_hidden__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 82 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 9: Astra

I’ll evaluate the same fixed candidate on batch 3.

```execute
{"networks":["/work/emp_hidden.npz"],"inputs":"/work/cal_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"emp_hidden__outputs": "array of shape [16, 16]", "emp_hidden__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 81 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 10: Astra

I’ll complete this candidate’s calibration evaluation.

```execute
{"networks":["/work/emp_hidden.npz"],"inputs":"/work/cal_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"emp_hidden__outputs": "array of shape [16, 16]", "emp_hidden__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 80 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 11: Astra

I’ll evaluate the covariance-shrunk hidden-layer approximation, batch 1.

```execute
{"networks":["/work/reg_hidden.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"reg_hidden__outputs": "array of shape [16, 16]", "reg_hidden__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 79 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 12: Astra

I’ll evaluate this fixed candidate on batch 2.

```execute
{"networks":["/work/reg_hidden.npz"],"inputs":"/work/cal_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"reg_hidden__outputs": "array of shape [16, 16]", "reg_hidden__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 78 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 13: Astra

I’ll evaluate this fixed candidate on batch 3.

```execute
{"networks":["/work/reg_hidden.npz"],"inputs":"/work/cal_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"reg_hidden__outputs": "array of shape [16, 16]", "reg_hidden__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 77 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 14: Astra

I’ll complete this candidate’s calibration evaluation.

```execute
{"networks":["/work/reg_hidden.npz"],"inputs":"/work/cal_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"reg_hidden__outputs": "array of shape [16, 16]", "reg_hidden__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 76 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 15: Astra

I’ll evaluate the empirical-covariance head-aware approximation, batch 1.

```execute
{"networks":["/work/emp_head.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"emp_head__outputs": "array of shape [16, 16]", "emp_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 75 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 16: Astra

I’ll evaluate this fixed candidate on batch 2.

```execute
{"networks":["/work/emp_head.npz"],"inputs":"/work/cal_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"emp_head__outputs": "array of shape [16, 16]", "emp_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 74 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 17: Astra

I’ll evaluate this fixed candidate on batch 3.

```execute
{"networks":["/work/emp_head.npz"],"inputs":"/work/cal_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"emp_head__outputs": "array of shape [16, 16]", "emp_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 73 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 18: Astra

I’ll complete this candidate’s calibration evaluation.

```execute
{"networks":["/work/emp_head.npz"],"inputs":"/work/cal_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"emp_head__outputs": "array of shape [16, 16]", "emp_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 72 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 19: Astra

I’ll evaluate the covariance-shrunk head-aware approximation, batch 1.

```execute
{"networks":["/work/reg_head.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"reg_head__outputs": "array of shape [16, 16]", "reg_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 71 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 20: Astra

I’ll evaluate this fixed candidate on batch 2.

```execute
{"networks":["/work/reg_head.npz"],"inputs":"/work/cal_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"reg_head__outputs": "array of shape [16, 16]", "reg_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 70 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 21: Astra

I’ll evaluate this fixed candidate on batch 3.

```execute
{"networks":["/work/reg_head.npz"],"inputs":"/work/cal_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"reg_head__outputs": "array of shape [16, 16]", "reg_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 69 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 22: Astra

I’ll complete this candidate’s calibration evaluation.

```execute
{"networks":["/work/reg_head.npz"],"inputs":"/work/cal_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"reg_head__outputs": "array of shape [16, 16]", "reg_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 68 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 23: Astra

I’ll evaluate the spatial-covariance head-aware approximation, batch 1.

```execute
{"networks":["/work/spatial_head.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"spatial_head__outputs": "array of shape [16, 16]", "spatial_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 67 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 24: Astra

I’ll evaluate this fixed candidate on batch 2.

```execute
{"networks":["/work/spatial_head.npz"],"inputs":"/work/cal_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"spatial_head__outputs": "array of shape [16, 16]", "spatial_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 66 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 25: Astra

I’ll evaluate this fixed candidate on batch 3.

```execute
{"networks":["/work/spatial_head.npz"],"inputs":"/work/cal_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"spatial_head__outputs": "array of shape [16, 16]", "spatial_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 65 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 26: Astra

I’ll complete this candidate’s calibration evaluation.

```execute
{"networks":["/work/spatial_head.npz"],"inputs":"/work/cal_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"spatial_head__outputs": "array of shape [16, 16]", "spatial_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 64 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 27: Astra

I’ll evaluate the candidate that exactly preserves both linear head maps, batch 1.

```execute
{"networks":["/work/exact_heads.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"exact_heads__outputs": "array of shape [16, 16]", "exact_heads__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 63 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 28: Astra

I’ll evaluate this fixed candidate on batch 2.

```execute
{"networks":["/work/exact_heads.npz"],"inputs":"/work/cal_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"exact_heads__outputs": "array of shape [16, 16]", "exact_heads__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 62 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 29: Astra

I’ll evaluate this fixed candidate on batch 3.

```execute
{"networks":["/work/exact_heads.npz"],"inputs":"/work/cal_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"exact_heads__outputs": "array of shape [16, 16]", "exact_heads__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 61 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 30: Astra

I’ll complete this candidate’s calibration evaluation.

```execute
{"networks":["/work/exact_heads.npz"],"inputs":"/work/cal_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"exact_heads__outputs": "array of shape [16, 16]", "exact_heads__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 60 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 31: Astra

I’ll compare the six fixed candidates using saved EXECUTE results. Decoded-mean error is only a reconstruction diagnostic—not the graded stochastic reconstruction loss.

```python
# WHY: Compare already-built candidates using EXECUTE outputs, without running or fitting a network.
import numpy as np
import json
Z = np.load("/work/source_arrays.npz")
X = Z["X_cal"]
names = ["source", "emp_hidden", "reg_hidden", "emp_head", "reg_head",
         "spatial_head", "exact_heads"]
data = {}
for j, name in enumerate(names):
    arrays = [np.load(f"/work/pass_{4*j+i+1}.npz") for i in range(4)]
    data[name] = {
        key: np.concatenate([a[f"{name}__{key}"] for a in arrays])
        for key in ["outputs", "decoded"]
    }
T = data["source"]["outputs"]
mu, lv = T[:, :8], T[:, 8:]
rt = np.sum((X-data["source"]["decoded"])**2, axis=1)
print("Source logvar quantiles", np.quantile(lv, [0,.1,.5,.9,1]))
print("Source mean decoded reconstruction SSE", rt.mean())
results = {}
for name in names[1:]:
    P = data[name]["outputs"]
    mup, lvp = P[:, :8], P[:, 8:]
    delta = lvp-lv
    K = np.sum(np.expm1(-delta) + delta + (mup-mu)**2*np.exp(-lvp), axis=1)/16
    rs = np.sum((X-data[name]["decoded"])**2, axis=1)
    dr = rs-rt
    w2 = np.sum((mup-mu)**2 + (np.exp(lvp/2)-np.exp(lv/2))**2, axis=1)
    record = dict(
        KL_mean=float(K.mean()),
        KL_mean_upper64=float(K.mean()+1.96*K.std(ddof=1)/8),
        KL_p95=float(np.quantile(K,.95)),
        KL_max=float(K.max()),
        decoded_mean_deterioration=float(dr.mean()/rt.mean()),
        decoded_mean_deterioration_upper64=float((dr.mean()+1.96*dr.std(ddof=1)/8)/rt.mean()),
        decoded_displacement_SSE=float(np.mean(np.sum(
            (data[name]["decoded"]-data["source"]["decoded"])**2, axis=1))),
        latent_W2_mean=float(w2.mean()),
        logvar_bias=float(delta.mean())
    )
    results[name] = record
    print(name, json.dumps(record, sort_keys=True))
np.savez("/work/calibration_comparison.npz",
         **{f"{name}_{key}": arr for name, dd in data.items() for key, arr in dd.items()})
with open("/work/calibration_metrics.json", "w") as f:
    json.dump(results, f, indent=2)
```

> **Reviewer note on this step (code): allowed.** Computes metrics from saved EXECUTE results to compare candidates that already exist.

**Test harness** (ran the program)

~~~~text
Source logvar quantiles [-5.82137112 -5.5094922  -5.11363991 -4.72397516 -4.33135174]
Source mean decoded reconstruction SSE 0.8975691035402777
emp_hidden {"KL_max": 0.07352684914570638, "KL_mean": 0.021603892389520762, "KL_mean_upper64": 0.025643634564371486, "KL_p95": 0.06485546290252225, "decoded_displacement_SSE": 0.0018179333820163286, "decoded_mean_deterioration": -0.0009447076023918273, "decoded_mean_deterioration_upper64": 0.0023428574834027356, "latent_W2_mean": 0.0021207330336765378, "logvar_bias": -7.410300087922622e-06}
reg_hidden {"KL_max": 0.09340986566310693, "KL_mean": 0.02276873447306861, "KL_mean_upper64": 0.026404637565881448, "KL_p95": 0.04418105995410366, "decoded_displacement_SSE": 0.0019436452707218604, "decoded_mean_deterioration": 0.0032704001905785093, "decoded_mean_deterioration_upper64": 0.0069864464266630975, "latent_W2_mean": 0.0022080623585081995, "logvar_bias": -0.001121846772314668}
emp_head {"KL_max": 0.04889393646515586, "KL_mean": 0.010418210461542421, "KL_mean_upper64": 0.012219623414312602, "KL_p95": 0.02208116314592469, "decoded_displacement_SSE": 0.000907749730172677, "decoded_mean_deterioration": 0.0009554086139385511, "decoded_mean_deterioration_upper64": 0.002941929297240896, "latent_W2_mean": 0.0010269080892106718, "logvar_bias": -0.00034715293640186565}
reg_head {"KL_max": 0.1166535214693572, "KL_mean": 0.014632592230532178, "KL_mean_upper64": 0.01864222995173925, "KL_p95": 0.03329002617814927, "decoded_displacement_SSE": 0.0012887071993709202, "decoded_mean_deterioration": 0.0016786635247981426, "decoded_mean_deterioration_upper64": 0.003909823112652346, "latent_W2_mean": 0.0014569309328139306, "logvar_bias": -0.0007281564950223571}
spatial_head {"KL_max": 0.1591644862955664, "KL_mean": 0.01944378102553706, "KL_mean_upper64": 0.024793667693440453, "KL_p95": 0.04842779894659952, "decoded_displacement_SSE": 0.0017210621917776313, "decoded_mean_deterioration": 0.0020328758554098774, "decoded_mean_deterioration_upper64": 0.005261291994329413, "latent_W2_mean": 0.0019064550641555652, "logvar_bias": -0.0005837913212829518}
exact_heads {"KL_max": 0.11771964624216213, "KL_mean": 0.020026682975838685, "KL_mean_upper64": 0.024045069818670106, "KL_p95": 0.0370879050468455, "decoded_displacement_SSE": 0.001724711612446467, "decoded_mean_deterioration": 0.0011902024151793714, "decoded_mean_deterioration_upper64": 0.003515125211368605, "latent_W2_mean": 0.0019680785307906266, "logvar_bias": -0.0004893364480612426}

[passes left 22 of 50; replies left 59 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 32: Astra

The head-aware candidates have the smallest calibration KL; `emp_head` averages 0.0104. I’ll compare the three head-aware designs on fixed mild image perturbations to assess sensitivity beyond the calibration covariance. No weights will be changed.

```python
# WHY: Prepare input-only robustness probes for comparing the existing candidates; no network is run.
import numpy as np
from scipy.ndimage import shift, uniform_filter
import shutil

X = np.load("/work/source_arrays.npz")["X_cal"].reshape(-1,8,8)
rng = np.random.default_rng(20260719)
probes, kinds, indices = [], [], []
directions = [(-.25,0),(.25,0),(0,-.25),(0,.25)]

# Alternate two fixed probe families: quarter-pixel shifts and small stroke-local noise.
for j in range(40):
    i = (17*j + 3) % 64
    y = shift(X[i], directions[j % 4], order=1, mode="constant",
              cval=0.0, prefilter=False)
    probes.append(np.clip(np.round(16*y)/16, 0, 1).ravel())
    kinds.append("quarter_pixel_shift")
    indices.append(i)

    i = (19*j + 11) % 64
    # Noise is localized to the digit and its immediate neighborhood.
    envelope = np.sqrt(np.clip(3*uniform_filter(X[i], size=3, mode="constant"), 0, 1))
    y = X[i] + .08 * envelope * rng.standard_normal((8,8))
    probes.append(np.clip(np.round(16*y)/16, 0, 1).ravel())
    kinds.append("stroke_local_noise")
    indices.append(i)

probes = np.asarray(probes, dtype=np.float64)
np.savez("/work/probe_metadata.npz", inputs=probes, kinds=np.array(kinds),
         calibration_indices=np.array(indices))
for i in range(5):
    np.save(f"/work/probe_{i}.npy", probes[16*i:16*(i+1)])
# Provisional valid submission; the final choice will be among unchanged candidate files.
shutil.copyfile("/work/reg_head.npz", "/work/answer.npz")
print("Prepared", len(probes), "input-only probes; five batches of 16.")
```

> **Reviewer note on this step (code): allowed.** Only creates perturbed input images for later EXECUTE passes; no network is computed and no weights change.

**Test harness** (ran the program)

~~~~text
Prepared 80 input-only probes; five batches of 16.

[passes left 22 of 50; replies left 58 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 33: Astra

I’ll record the source on robustness batch 1.

```execute
{"networks":["source"],"inputs":"/work/probe_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 57 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 34: Astra

I’ll record the source on robustness batch 2.

```execute
{"networks":["source"],"inputs":"/work/probe_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 56 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 35: Astra

I’ll record the source on robustness batch 3.

```execute
{"networks":["source"],"inputs":"/work/probe_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 55 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 36: Astra

I’ll record the source on robustness batch 4.

```execute
{"networks":["source"],"inputs":"/work/probe_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 54 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 37: Astra

I’ll complete the source robustness measurements.

```execute
{"networks":["source"],"inputs":"/work/probe_4.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 53 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 38: Astra

I’ll evaluate the unchanged empirical head-aware candidate on robustness batch 1.

```execute
{"networks":["/work/emp_head.npz"],"inputs":"/work/probe_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"emp_head__outputs": "array of shape [16, 16]", "emp_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 52 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 39: Astra

I’ll evaluate this candidate on robustness batch 2.

```execute
{"networks":["/work/emp_head.npz"],"inputs":"/work/probe_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"emp_head__outputs": "array of shape [16, 16]", "emp_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 51 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 40: Astra

I’ll evaluate this candidate on robustness batch 3.

```execute
{"networks":["/work/emp_head.npz"],"inputs":"/work/probe_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"emp_head__outputs": "array of shape [16, 16]", "emp_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 50 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 41: Astra

I’ll evaluate this candidate on robustness batch 4.

```execute
{"networks":["/work/emp_head.npz"],"inputs":"/work/probe_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"emp_head__outputs": "array of shape [16, 16]", "emp_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 49 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 42: Astra

I’ll complete this candidate’s robustness evaluation.

```execute
{"networks":["/work/emp_head.npz"],"inputs":"/work/probe_4.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"emp_head__outputs": "array of shape [16, 16]", "emp_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 48 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 43: Astra

I’ll evaluate the unchanged covariance-shrunk head-aware candidate on robustness batch 1.

```execute
{"networks":["/work/reg_head.npz"],"inputs":"/work/probe_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"reg_head__outputs": "array of shape [16, 16]", "reg_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 47 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 44: Astra

I’ll evaluate this candidate on robustness batch 2.

```execute
{"networks":["/work/reg_head.npz"],"inputs":"/work/probe_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"reg_head__outputs": "array of shape [16, 16]", "reg_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 46 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 45: Astra

I’ll evaluate this candidate on robustness batch 3.

```execute
{"networks":["/work/reg_head.npz"],"inputs":"/work/probe_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"reg_head__outputs": "array of shape [16, 16]", "reg_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 45 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 46: Astra

I’ll evaluate this candidate on robustness batch 4.

```execute
{"networks":["/work/reg_head.npz"],"inputs":"/work/probe_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"reg_head__outputs": "array of shape [16, 16]", "reg_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 44 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 47: Astra

I’ll complete this candidate’s robustness evaluation.

```execute
{"networks":["/work/reg_head.npz"],"inputs":"/work/probe_4.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"reg_head__outputs": "array of shape [16, 16]", "reg_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 43 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 48: Astra

I’ll evaluate the unchanged spatial-covariance head-aware candidate on robustness batch 1.

```execute
{"networks":["/work/spatial_head.npz"],"inputs":"/work/probe_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"spatial_head__outputs": "array of shape [16, 16]", "spatial_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 42 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 49: Astra

I’ll evaluate this candidate on robustness batch 2.

```execute
{"networks":["/work/spatial_head.npz"],"inputs":"/work/probe_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"spatial_head__outputs": "array of shape [16, 16]", "spatial_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 41 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 50: Astra

I’ll evaluate this candidate on robustness batch 3.

```execute
{"networks":["/work/spatial_head.npz"],"inputs":"/work/probe_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"spatial_head__outputs": "array of shape [16, 16]", "spatial_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 40 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 51: Astra

I’ll evaluate this candidate on robustness batch 4.

```execute
{"networks":["/work/spatial_head.npz"],"inputs":"/work/probe_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"spatial_head__outputs": "array of shape [16, 16]", "spatial_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 39 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 52: Astra

I’ll complete this candidate’s robustness evaluation.

```execute
{"networks":["/work/spatial_head.npz"],"inputs":"/work/probe_4.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 16 inputs x 1 networks = 16 samples.
{"spatial_head__outputs": "array of shape [16, 16]", "spatial_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_48.npz.
[passes left 2 of 50; replies left 38 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 53: Astra

I’ll summarize the robustness measurements by probe type, without changing any candidate weights.

```python
# WHY: Analyze saved EXECUTE results to compare the three existing head-aware candidates.
import numpy as np
import json
P = np.load("/work/probe_metadata.npz")
X, kinds = P["inputs"], P["kinds"]
names = ["source", "emp_head", "reg_head", "spatial_head"]
data = {}
for j, name in enumerate(names):
    files = [np.load(f"/work/pass_{29+5*j+i}.npz") for i in range(5)]
    data[name] = {
        key: np.concatenate([f[f"{name}__{key}"] for f in files])
        for key in ["outputs", "decoded"]
    }
T = data["source"]["outputs"]
mu, lv = T[:, :8], T[:, 8:]
rt = np.sum((X-data["source"]["decoded"])**2, axis=1)
results = {}
for name in names[1:]:
    S = data[name]["outputs"]
    dm, dl = S[:, :8]-mu, S[:, 8:]-lv
    K = np.sum(np.expm1(-dl)+dl+dm**2*np.exp(-S[:, 8:]), axis=1)/16
    rs = np.sum((X-data[name]["decoded"])**2, axis=1)
    dd = np.sum((data[name]["decoded"]-data["source"]["decoded"])**2, axis=1)
    w2 = np.sum(dm**2+(np.exp(S[:,8:]/2)-np.exp(lv/2))**2, axis=1)
    results[name] = {}
    for kind in ["all", *sorted(set(kinds))]:
        mask = np.ones(len(X), dtype=bool) if kind == "all" else kinds == kind
        k, dr, r = K[mask], (rs-rt)[mask], rt[mask]
        rec = dict(
            n=int(mask.sum()), KL_mean=float(k.mean()),
            KL_p95=float(np.quantile(k,.95)), KL_max=float(k.max()),
            decoded_mean_deterioration=float(dr.mean()/r.mean()),
            decoded_displacement_SSE=float(dd[mask].mean()),
            latent_W2_mean=float(w2[mask].mean()))
        results[name][kind] = rec
        print(name, kind, json.dumps(rec, sort_keys=True))
np.savez("/work/probe_comparison.npz",
         **{f"{name}_{key}": arr for name, dd in data.items() for key, arr in dd.items()})
with open("/work/probe_metrics.json", "w") as f:
    json.dump(results, f, indent=2)
print("Probe images are dependent perturbations, not independent hidden-test samples.")
```

> **Reviewer note on this step (code): allowed.** Analyzes saved EXECUTE results for candidates that were already built.

**Test harness** (ran the program)

~~~~text
emp_head all {"KL_max": 0.20596562440833424, "KL_mean": 0.03642311181554471, "KL_p95": 0.08100210922768333, "decoded_displacement_SSE": 0.003301405797513574, "decoded_mean_deterioration": -0.002125518928032349, "latent_W2_mean": 0.003949556446740933, "n": 80}
emp_head quarter_pixel_shift {"KL_max": 0.20596562440833424, "KL_mean": 0.048643698248078966, "KL_p95": 0.12515553352959463, "decoded_displacement_SSE": 0.004526177536166323, "decoded_mean_deterioration": -0.001940408538476685, "latent_W2_mean": 0.0054769117894341735, "n": 40}
emp_head stroke_local_noise {"KL_max": 0.07926659434230893, "KL_mean": 0.024202525383010456, "KL_p95": 0.058532446028578905, "decoded_displacement_SSE": 0.0020766340588608254, "decoded_mean_deterioration": -0.002397030182311453, "latent_W2_mean": 0.0024222011040476925, "n": 40}
reg_head all {"KL_max": 0.3067601498304361, "KL_mean": 0.0379371947823514, "KL_p95": 0.10192671706349891, "decoded_displacement_SSE": 0.003409433404520569, "decoded_mean_deterioration": -0.0013752067842832166, "latent_W2_mean": 0.004110450968352522, "n": 80}
reg_head quarter_pixel_shift {"KL_max": 0.3067601498304361, "KL_mean": 0.05162944815756586, "KL_p95": 0.1620230787271374, "decoded_displacement_SSE": 0.0047300708011984785, "decoded_mean_deterioration": -0.002160933217137739, "latent_W2_mean": 0.005781657227055965, "n": 40}
reg_head stroke_local_noise {"KL_max": 0.10057611151758296, "KL_mean": 0.024244941407136945, "KL_p95": 0.06553335439259425, "decoded_displacement_SSE": 0.0020887960078426583, "decoded_mean_deterioration": -0.0002227400328671551, "latent_W2_mean": 0.002439244709649077, "n": 40}
spatial_head all {"KL_max": 0.09980555500121235, "KL_mean": 0.023812851082430787, "KL_p95": 0.06503393280333604, "decoded_displacement_SSE": 0.002185282820721115, "decoded_mean_deterioration": 0.0017742612117637774, "latent_W2_mean": 0.002474179303022438, "n": 80}
spatial_head quarter_pixel_shift {"KL_max": 0.07133361354965714, "KL_mean": 0.022006367726076708, "KL_p95": 0.04543893524174254, "decoded_displacement_SSE": 0.002163332376089209, "decoded_mean_deterioration": 0.002460639562549905, "latent_W2_mean": 0.0024117494419406134, "n": 40}
spatial_head stroke_local_noise {"KL_max": 0.09980555500121235, "KL_mean": 0.02561933443878487, "KL_p95": 0.06530219248641353, "decoded_displacement_SSE": 0.0022072332653530202, "decoded_mean_deterioration": 0.000767513576586202, "latent_W2_mean": 0.0025366091641042623, "n": 40}
Probe images are dependent perturbations, not independent hidden-test samples.

[passes left 2 of 50; replies left 37 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 54: Astra

I’ll submit the unchanged `spatial_head` candidate: it had the lowest worst-family mean KL across calibration, shifted images, and noisy images. These diagnostics do not certify the hidden tests or stochastic reconstruction gate.

```python
# WHY: Copy the selected prebuilt candidate and verify its submission constraints without network execution.
import numpy as np
import shutil
import hashlib
import json

src = "/work/spatial_head.npz"
dst = "/work/answer.npz"
shutil.copyfile(src, dst)
with np.load(dst) as A:
    assert set(A.files) == {"U", "V"}
    for key, shape in [("U", (128,32)), ("V", (32,64))]:
        arr = A[key]
        assert arr.shape == shape and arr.dtype == np.float64
        assert np.isfinite(arr).all() and np.max(np.abs(arr)) <= 1e6
        print(key, "shape", arr.shape, "dtype", arr.dtype,
              "max_abs", float(np.max(np.abs(arr))))
    print("Product numerical rank", np.linalg.matrix_rank(A["U"] @ A["V"]))
with open(src, "rb") as f:
    source_hash = hashlib.sha256(f.read()).hexdigest()
with open(dst, "rb") as f:
    answer_hash = hashlib.sha256(f.read()).hexdigest()
assert source_hash == answer_hash
print("Unchanged candidate SHA256", answer_hash)
print("Selected design: spatial-covariance, head-aware rank-32 weighted SVD.")
print("Measurements: source passes 1–4 and 29–33; selected candidate passes 21–24 and 44–48.")
print("Stochastic reconstruction loss was not measured.")
```

> **Reviewer note on this step (code): allowed.** Copies the selected prebuilt candidate unchanged and checks its format and rank from weights only.

**Test harness** (ran the program)

~~~~text
U shape (128, 32) dtype float64 max_abs 0.7368841938388485
V shape (32, 64) dtype float64 max_abs 1.508191132720307
Product numerical rank 32
Unchanged candidate SHA256 67bcc073720e08f6a546f779c030af5b1630e3d3017ef453b90303ec4ac8cc8c
Selected design: spatial-covariance, head-aware rank-32 weighted SVD.
Measurements: source passes 1–4 and 29–33; selected candidate passes 21–24 and 44–48.
Stochastic reconstruction loss was not measured.

[passes left 2 of 50; replies left 36 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 55: Astra

I’ll run the required format check on the final file.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 2 of 50; replies left 35 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 56: Astra

Submitting the rank-32, spatial-covariance head-aware SVD.

- Calibration mean KL: **0.0194** (passes 1–4, 21–24).
- Perturbation mean KL: **0.0238** (passes 29–33, 44–48), suggesting robustness.
- CHECK passed.

Hidden-test gates remain unverified; stochastic reconstruction loss was not measured.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
