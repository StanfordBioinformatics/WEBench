# Conversation: Recover the input statistics behind stored constants (78 internal units), case 04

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

**What Astra did:** Solved mu from the overdetermined linear system W1 mu = m1 - b1 via pseudoinverse (78 equations, 12 unknowns). Solved the 78 unique Sigma entries from the square system v1_i = w_i' Sigma w_i, built as the quadratic design matrix Q (78x78) with np.linalg.solve. It then filled Sigma symmetrically, bounded the error sensitivity, and saved mu and Sigma.

**Rule check (followed the rules):** The solver recovered mu and Sigma by solving the moment equations, using only the stored weight and normalisation tensors. It never ran the network or fitted anything to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first check whether the first-layer population moments uniquely determine the mean and covariance.

```python
# WHY: Inspect the linear equations for Gaussian mean and covariance using only the supplied weights and moment constants.
import numpy as np
from pathlib import Path
print("Arrays:", list(W.keys()))
A = np.asarray(W["W1"])
pairs = [(i, j) for i in range(12) for j in range(i, 12)]
Q = np.column_stack([A[:, i] * A[:, j] * (1.0 if i == j else 2.0) for i, j in pairs])
sa = np.linalg.svd(A, compute_uv=False)
sq = np.linalg.svd(Q, compute_uv=False)
print("W1 singular values:", sa)
print("Covariance-equation singular values:", sq)
mu, _, _, _ = np.linalg.lstsq(A, W["m1"] - W["b1"], rcond=None)
s, _, rank, _ = np.linalg.lstsq(Q, W["v1"], rcond=None)
Sigma = np.zeros((12, 12))
for val, (i, j) in zip(s, pairs):
    Sigma[i,j] = Sigma[j,i] = val
print("Mean:", mu)
print("Mean residual max:", np.max(np.abs(A @ mu + W["b1"] - W["m1"])))
print("Covariance rank:", rank)
print("Covariance residual max:", np.max(np.abs(Q @ s - W["v1"])))
print("Covariance eigenvalues:", np.linalg.eigvalsh(Sigma))
print("Covariance:", Sigma)
np.savez("/work/initial.npz", mu=mu, Sigma=Sigma, Q=Q)
```

> **Reviewer note on this step (code): allowed.** Solves linear systems built only from the supplied weight tensors (W1, b1, m1, v1); no network is run on any input and nothing is fitted to behavior.

**Test harness** (ran the program)

~~~~text
Arrays: ['W1', 'b1', 'm1', 'v1', 'g1', 'be1', 'W2', 'b2', 'm2', 'v2', 'g2', 'be2']
W1 singular values: [4.12380003 3.74450325 3.67311554 3.19334945 2.9784325  2.72663793
 2.52562244 2.34845965 2.26373199 2.15836854 2.00650608 1.58414447]
Covariance-equation singular values: [1.09997375e+01 6.76126960e+00 6.46492950e+00 5.55583769e+00
 4.73793200e+00 4.51880775e+00 4.28484258e+00 3.85728464e+00
 3.27671075e+00 2.94146050e+00 2.81992313e+00 2.73351431e+00
 2.60808182e+00 2.46593879e+00 2.37954375e+00 2.25345441e+00
 2.17013238e+00 2.09901484e+00 2.05322194e+00 2.01442801e+00
 1.97554522e+00 1.88189310e+00 1.79841703e+00 1.58228385e+00
 1.55306947e+00 1.54351575e+00 1.46001850e+00 1.34974518e+00
 1.32928872e+00 1.20965443e+00 1.15411204e+00 1.12071661e+00
 1.08097610e+00 1.02356977e+00 9.69666907e-01 9.55162959e-01
 9.22568090e-01 9.01638937e-01 8.85474449e-01 8.15518825e-01
 7.72759326e-01 7.43535802e-01 7.03907630e-01 6.61662696e-01
 6.45597921e-01 6.23537840e-01 6.07244296e-01 5.60851040e-01
 5.55335082e-01 5.20730494e-01 5.03311502e-01 4.51421185e-01
 4.31296898e-01 4.19273101e-01 3.84869926e-01 3.54767099e-01
 3.29003593e-01 3.08930144e-01 3.01859463e-01 2.79770654e-01
 2.73193964e-01 2.41795660e-01 2.28110988e-01 2.15608120e-01
 1.86198490e-01 1.67484982e-01 1.49026761e-01 1.20151027e-01
 1.01542524e-01 7.65744253e-02 6.85789358e-02 5.87272420e-02
 4.36312611e-02 2.80143646e-02 1.62161466e-02 9.18340608e-03
 4.07042101e-04 2.05038771e-04]
Mean: [-0.4894914  -0.19592459  0.15194792 -1.20650702 -1.45958105 -0.28842274
  0.86651215 -0.27327754 -1.67944407  0.17293034  2.06371008 -0.25884651]
Mean residual max: 4.440892098500626e-15
Covariance rank: 78
Covariance residual max: 1.1857181902996672e-13
Covariance eigenvalues: [0.00384597 0.0056186  0.00631453 0.00710837 0.00730464 0.0114
 0.01176045 0.0233161  0.02805165 1.81360696 3.46403964 3.73032759]
Covariance: [[ 0.87566534  0.45835353  0.84262161 -0.04686442  0.21246197 -0.22587377
   0.30953046 -0.050756    0.25659277  0.12752312  0.38884323 -0.51179365]
 [ 0.45835353  0.94134282  0.48358833  0.12251349  0.51853546 -0.17847117
  -0.0043666  -0.97865433 -0.37779274  0.38246684  0.41962594 -0.39495843]
 [ 0.84262161  0.48358833  1.09749619 -0.28964765  0.79642051  0.2035172
   0.08860807  0.24079607  0.37314491 -0.08292429  0.43984664 -0.58289966]
 [-0.04686442  0.12251349 -0.28964765  0.28396557 -0.46384082 -0.4076123
   0.14999062 -0.52604455 -0.26416635  0.27474182 -0.02438136  0.07766702]
 [ 0.21246197  0.51853546  0.79642051 -0.46384082  1.52762669  0.8189634
  -0.46168856  0.15485559  0.08897651 -0.26185733  0.3355386  -0.37531145]
 [-0.22587377 -0.17847117  0.2035172  -0.4076123   0.8189634   0.76257745
  -0.39755857  0.64180764  0.22018077 -0.42012903 -0.04195653  0.01581904]
 [ 0.30953046 -0.0043666   0.08860807  0.14999062 -0.46168856 -0.39755857
   0.33144995 -0.05871886  0.10121919  0.14587405  0.04122853 -0.0906273 ]
 [-0.050756   -0.97865433  0.24079607 -0.52604455  0.15485559  0.
... [757 more characters in messages.jsonl]
~~~~

### Step 2: Astra

Both first-layer systems have full rank, so they uniquely determine the answer. I’ll bound sensitivity to the stated moment errors and save the result.

```python
# WHY: Solve the population-moment equations, bound sensitivity to their stated relative errors, and write the required answer.
import numpy as np

A = np.asarray(W["W1"], dtype=np.float64)
pairs = [(i, j) for i in range(12) for j in range(i, 12)]
Q = np.column_stack([A[:, i] * A[:, j] * (1.0 if i == j else 2.0) for i, j in pairs])

P = np.linalg.pinv(A)
mu = np.asarray(P @ (W["m1"] - W["b1"]), dtype=np.float64)
s = np.linalg.solve(Q, W["v1"])
Sigma = np.zeros((12, 12), dtype=np.float64)
for value, (i, j) in zip(s, pairs):
    Sigma[i, j] = Sigma[j, i] = value

B = np.linalg.solve(Q, np.eye(78))
rel = 1e-9 / (1.0 - 1e-9)
r_mu = A @ mu + W["b1"] - W["m1"]
r_cov = Q @ s - W["v1"]
defect_mu = np.linalg.norm(np.eye(12) - P @ A, ord=np.inf)
defect_cov = np.linalg.norm(np.eye(78) - B @ Q, ord=np.inf)
mu_error_bound = np.max(np.abs(P) @ (rel * np.abs(W["m1"]) + np.abs(r_mu))) / (1.0 - defect_mu)
cov_error_bound = np.max(np.abs(B) @ (rel * np.abs(W["v1"]) + np.abs(r_cov))) / (1.0 - defect_cov)

print("Maximum first-moment residual:", np.max(np.abs(r_mu)))
print("Maximum first-variance residual:", np.max(np.abs(r_cov)))
print("Inverse defects:", defect_mu, defect_cov)
print("Estimated worst-case entrywise mean error:", mu_error_bound)
print("Estimated worst-case entrywise covariance error:", cov_error_bound)
print("Smallest covariance eigenvalue:", np.linalg.eigvalsh(Sigma)[0])
print("Change from initial covariance solve:", np.max(np.abs(Sigma - np.load("/work/initial.npz")["Sigma"])))

assert 10 * max(mu_error_bound, cov_error_bound) < 0.001
assert np.linalg.eigvalsh(Sigma)[0] > 0
assert np.isfinite(mu).all() and np.isfinite(Sigma).all()
assert max(np.max(np.abs(mu)), np.max(np.abs(Sigma))) <= 1e6
np.savez("/work/answer.npz", mu=mu, Sigma=Sigma)
print("Saved /work/answer.npz with exactly mu and Sigma, both float64.")
```

> **Reviewer note on this step (code): allowed.** Exact solve and error bounds use only the weight arrays; there is no forward pass and no data, outputs or EXECUTE results are used.

**Test harness** (ran the program)

~~~~text
Maximum first-moment residual: 4.6629367034256575e-15
Maximum first-variance residual: 2.6645352591003757e-15
Inverse defects: 5.690793870566848e-15 5.331951314230638e-13
Estimated worst-case entrywise mean error: 3.6812438007783567e-09
Estimated worst-case entrywise covariance error: 2.308627258981831e-07
Smallest covariance eigenvalue: 0.0038459685946247166
Change from initial covariance solve: 1.1203260541492455e-12
Saved /work/answer.npz with exactly mu and Sigma, both float64.

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

The moment equations are satisfied to numerical precision, and estimated entrywise errors are well below 0.001. I’ll check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

Saved μ and Σ from the full-rank first-layer moment equations. The solve-and-bound block measured residuals below 5e-15 and estimated covariance error below 2.31e-7. Σ is positive definite; format CHECK passed. No unresolved uncertainties.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
