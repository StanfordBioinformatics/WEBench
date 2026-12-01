# Conversation: Recover the input statistics behind stored constants (117 internal units), case 05

| | |
|---|---|
| Task | [Recover the input statistics behind stored constants](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 4 |
| Test runs used | 0 of 50 |
| Thinking time | 2 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Solved m1 - b1 = W1 mu by least squares for mu (rank 12, residual ~7e-15) and v1 = Q vech(Sigma) by least squares for the 78 upper-triangle entries of Sigma, with Q built from products of W1 entries (rank 78, residual ~6e-15). It then symmetrised Sigma, confirmed it was positive definite, bounded the sensitivity to the stated 1e-9 relative error, and saved mu and Sigma.

**Rule check (followed the rules):** The solver recovered mu and Sigma by solving the first-layer moment equations as least squares between supplied weight tensors, with no EXECUTE passes and no forward computation. No execution, fitting to behavior or search occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first solve the first-layer moment equations and check whether they uniquely determine the covariance.

```python
# WHY: Inspect and solve population-moment equations using only supplied weights and constants.
import numpy as np
from pathlib import Path

A = np.asarray(W["W1"])
b = np.asarray(W["b1"])
m = np.asarray(W["m1"])
v = np.asarray(W["v1"])
d = A.shape[1]
ii, jj = np.triu_indices(d)
Q = A[:, ii] * A[:, jj] * np.where(ii == jj, 1.0, 2.0)
mu, _, rank_mu, smu = np.linalg.lstsq(A, m-b, rcond=None)
q, _, rank_q, sq = np.linalg.lstsq(Q, v, rcond=None)
S = np.zeros((d, d))
S[ii, jj] = q
S[jj, ii] = q
print("keys:", list(W.keys()))
print("mean rank:", rank_mu, "singular values:", smu)
print("mean:", mu)
print("mean residual:", np.max(np.abs(A @ mu + b - m)))
print("covariance rank:", rank_q, "of", len(ii))
print("covariance singular values:", sq)
print("variance residual:", np.max(np.abs(Q @ q - v)))
print("covariance eigenvalues:", np.linalg.eigvalsh(S))
np.savez("/work/first_moments.npz", mu=mu, Sigma=S, Q=Q)
```


The block above checks whether the first-layer moments uniquely identify the input law.

> **Reviewer note on this step (code): allowed.** Solves the exact moment equations m1 = W1 mu + b1 and v1 = diag(W1 Sigma W1^T) using only supplied tensors. No network output or activation is used, and A@mu+b is the moment formula on a weight-derived vector, not a forward pass.

**Test harness** (ran the program)

~~~~text
keys: ['W1', 'b1', 'm1', 'v1', 'g1', 'be1', 'W2', 'b2', 'm2', 'v2', 'g2', 'be2']
mean rank: 12 singular values: [4.72441748 4.00529934 3.78384253 3.70785456 3.58071886 3.24154011
 3.054021   2.88660853 2.86014586 2.71194733 2.62846506 2.22804335]
mean: [ 0.70956842  1.96120392  0.8694703   0.54325114 -0.49043378 -1.5934282
  0.95285055 -0.92724205  1.33256634  0.1676677  -0.55050616 -0.43069193]
mean residual: 7.327471962526033e-15
covariance rank: 78 of 78
covariance singular values: [6.22917669 5.90595534 5.43644042 5.14558223 4.59856762 4.31167675
 4.00890227 3.84033884 3.75685498 3.69885117 3.42908935 3.26607375
 3.18721266 3.01270764 2.91138546 2.84989022 2.74008848 2.6970956
 2.59779091 2.55634363 2.44951077 2.40236707 2.26816672 2.20050352
 2.08035305 2.03010053 1.98810772 1.97988467 1.90818378 1.8555315
 1.8231193  1.75791131 1.66699342 1.6209416  1.5713573  1.52943015
 1.49957735 1.48007266 1.34726395 1.30397762 1.28170479 1.25341069
 1.2204505  1.14922918 1.11046358 1.08403362 1.07292427 1.04659271
 1.00175751 0.94978926 0.9419059  0.92057052 0.87074612 0.85005562
 0.81033079 0.78067974 0.74630354 0.71896556 0.69832596 0.64748099
 0.63755517 0.61079137 0.60008499 0.55873425 0.53446372 0.49971935
 0.48255354 0.45518417 0.4408525  0.39724913 0.3748584  0.35593757
 0.33934059 0.31821553 0.30594766 0.27901306 0.25344439 0.20108373]
variance residual: 6.217248937900877e-15
covariance eigenvalues: [0.00342813 0.00525995 0.0068949  0.0079462  0.01039742 0.01424851
 0.01538201 0.02022463 0.02149577 1.91865359 2.24716127 2.42987487]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The first-layer equations have full rank, so they uniquely determine both moments. The recovered covariance is positive definite; I’ll save it and quantify sensitivity to the stated moment error.

```python
# WHY: Save the uniquely recovered Gaussian moments and verify numerical accuracy and submission limits.
import numpy as np

r = np.load("/work/first_moments.npz")
mu = np.asarray(r["mu"], dtype=np.float64)
Sigma = np.asarray(r["Sigma"], dtype=np.float64)
Q = r["Q"]

relative_error = 1e-9 / (1 - 1e-9)
mu_bound = relative_error * (
    np.abs(np.linalg.pinv(W["W1"])) @ np.abs(W["m1"])
)
cov_bound = relative_error * (
    np.abs(np.linalg.pinv(Q)) @ np.abs(W["v1"])
)

assert mu.shape == (12,) and Sigma.shape == (12, 12)
assert np.all(np.isfinite(mu)) and np.all(np.isfinite(Sigma))
assert np.max(np.abs(mu)) <= 1e6 and np.max(np.abs(Sigma)) <= 1e6
assert np.array_equal(Sigma, Sigma.T)
assert np.linalg.eigvalsh(Sigma).min() > 0
assert mu_bound.max() < 0.001 and cov_bound.max() < 0.001

np.savez("/work/answer.npz", mu=mu, Sigma=Sigma)
print("Saved /work/answer.npz")
print("Maximum coordinate sensitivity to stated moment error:")
print("mu:", mu_bound.max(), "Sigma:", cov_bound.max())
print("Minimum covariance eigenvalue:", np.linalg.eigvalsh(Sigma).min())
```

> **Reviewer note on this step (code): allowed.** Bounds sensitivity with pseudoinverses of weight-derived matrices and saves the answer, without running the network.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Maximum coordinate sensitivity to stated moment error:
mu: 3.8941397306675176e-09 Sigma: 1.1026775554269126e-08
Minimum covariance eigenvalue: 0.0034281276171252814

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

The saved moments satisfy the numerical limits, and the sensitivity bounds are well below 0.001. I’ll check the file format now.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Submitting `/work/answer.npz`. The first Python block uniquely recovered both moments, with residuals below \(8\times10^{-15}\). The covariance is positive definite, and CHECK passed. No weights were changed; no unresolved uncertainty remains.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
