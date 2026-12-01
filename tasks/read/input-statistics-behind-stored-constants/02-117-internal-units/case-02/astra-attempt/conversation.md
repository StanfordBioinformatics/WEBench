# Conversation: Recover the input statistics behind stored constants (117 internal units), case 02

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

**What Astra did:** Solved W1 mu = m1 - b1 by least squares for mu, and solved diag(W1 Sigma W1^T) = v1 as a linear least-squares system in the 78 upper-triangle entries of Sigma, using design matrix W1[:,i]*W1[:,j]*(2 if i!=j). The recovered mu and the symmetrised Sigma were saved directly as the answer, after a positive-definiteness check and an error-bound check.

**Rule check (followed the rules):** The solver recovered mu and Sigma by solving linear equations between the supplied weight and constant tensors, with no forward passes and no behavioral data. No method rule was broken.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the linear moment equations \(W_1\mu=m_1-b_1\) and \(\operatorname{diag}(W_1\Sigma W_1^\top)=v_1\). This uses only the supplied weights and constants.

```python
# WHY: Inspect identifiability of the Gaussian law from first-layer population moments.
import numpy as np
from pathlib import Path
print("keys:", list(W.keys()))
A = np.asarray(W["W1"])
n = A.shape[1]
ii, jj = np.triu_indices(n)
D = A[:, ii] * A[:, jj] * np.where(ii == jj, 1.0, 2.0)
mu, _, rmu, smu = np.linalg.lstsq(A, W["m1"] - W["b1"], rcond=None)
s, _, rcov, scov = np.linalg.lstsq(D, W["v1"], rcond=None)
S = np.zeros((n,n)); S[ii,jj] = s; S[jj,ii] = s
print("mean rank:", rmu, "singular values:", smu)
print("mean residual max:", np.max(np.abs(A @ mu + W["b1"] - W["m1"])))
print("covariance operator rank:", rcov, "of", len(ii))
print("covariance operator singular values:", scov)
print("variance residual max:", np.max(np.abs(D @ s - W["v1"])))
print("mu:", mu)
print("linear covariance eigenvalues:", np.linalg.eigvalsh(S))
print("g1 range:", np.min(W["g1"]), np.max(W["g1"]))
print("be1 range:", np.min(W["be1"]), np.max(W["be1"]))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/linear_analysis.npz", mu=mu, Sigma=S, D=D)
```

> **Reviewer note on this step (code): allowed.** Solves linear moment equations using only supplied tensors (W1, b1, m1, v1), with no network run and no fit to behavior; the residual A @ mu + b1 multiplies a weight matrix by a weight-derived vector, not a network input.

**Test harness** (ran the program)

~~~~text
keys: ['W1', 'b1', 'm1', 'v1', 'g1', 'be1', 'W2', 'b2', 'm2', 'v2', 'g2', 'be2']
mean rank: 12 singular values: [4.39752711 4.29132253 3.99152329 3.81741014 3.58610635 3.28084989
 3.21869355 3.05152714 2.82983856 2.66444292 2.46479595 2.35044593]
mean residual max: 3.774758283725532e-15
covariance operator rank: 78 of 78
covariance operator singular values: [6.67854711 6.30530539 5.42246428 4.80595066 4.55746346 4.51137826
 4.45314655 4.30774914 4.00360273 3.91481311 3.69116637 3.55122886
 3.44458548 3.28188674 3.16678201 2.99953991 2.98069824 2.76438921
 2.70125208 2.60376362 2.56392659 2.54899763 2.38312755 2.27867901
 2.22736884 2.17023323 2.12020627 1.98587186 1.9549832  1.93175724
 1.8357009  1.80486401 1.74662509 1.69961209 1.66230383 1.60290792
 1.48383551 1.45602498 1.43101996 1.40187748 1.30443739 1.27948192
 1.24286782 1.21189786 1.17619684 1.13972539 1.06467813 1.04704887
 0.99682546 0.97042416 0.9230358  0.89907589 0.86228417 0.82567252
 0.81701821 0.77725355 0.75568505 0.69897747 0.68467791 0.65202632
 0.60367649 0.5730953  0.5602187  0.50288324 0.49128541 0.48405518
 0.46486683 0.44637803 0.41123289 0.39446268 0.36524639 0.33039246
 0.29163508 0.25976628 0.25637221 0.22981219 0.19730577 0.17014837]
variance residual max: 6.217248937900877e-15
mu: [-0.00895531 -0.16878871  0.24373646  0.20192935  0.24857335  1.2260993
 -0.41592575  1.86284282 -0.07555298  0.15853651 -0.26374267 -2.05031921]
linear covariance eigenvalues: [0.00450099 0.00596981 0.00649121 0.00785855 0.00841155 0.00853181
 0.0088489  0.00920464 0.01752313 1.53421231 2.13840677 3.42429383]
g1 range: 0.611622460729459 1.3980742016209748
be1 range: -1.865172110605892 0.7541776062790462

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

Both moment systems have full rank, so the first layer uniquely determines the law. I’ll save the solution and check that the stated moment precision is sufficient.

```python
# WHY: Save the uniquely recovered Gaussian law and bound sensitivity to moment errors.
import numpy as np

data = np.load("/work/linear_analysis.npz")
mu = np.array(data["mu"], dtype=np.float64)
Sigma = np.array(data["Sigma"], dtype=np.float64)
D = data["D"]
A = W["W1"]
ii, jj = np.triu_indices(12)

tol = 1e-9 / (1 - 1e-9)
mean_residual = A @ mu - (W["m1"] - W["b1"])
variance_residual = D @ Sigma[ii, jj] - W["v1"]
mean_bound = np.abs(np.linalg.pinv(A)) @ (
    np.abs(mean_residual) + tol * np.abs(W["m1"])
)
cov_bound = np.abs(np.linalg.pinv(D)) @ (
    np.abs(variance_residual) + tol * np.abs(W["v1"])
)

assert mu.shape == (12,) and Sigma.shape == (12, 12)
assert np.all(np.isfinite(mu)) and np.all(np.isfinite(Sigma))
assert np.array_equal(Sigma, Sigma.T)
assert np.linalg.eigvalsh(Sigma)[0] > 0
assert max(np.max(np.abs(mu)), np.max(np.abs(Sigma))) < 1e6
np.savez("/work/answer.npz", mu=mu, Sigma=Sigma)
print("Saved /work/answer.npz")
print("Largest mean error bound from moment precision:", mean_bound.max())
print("Largest covariance-entry error bound from moment precision:", cov_bound.max())
print("Minimum covariance eigenvalue:", np.linalg.eigvalsh(Sigma)[0])
```

> **Reviewer note on this step (code): allowed.** Error-bound and positive-definiteness checks on weight-derived quantities; no execution or fitting to behavior.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Largest mean error bound from moment precision: 3.69069984753281e-09
Largest covariance-entry error bound from moment precision: 1.2274713165424373e-08
Minimum covariance eigenvalue: 0.0045009885762212366

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

The covariance is positive definite, and the calculated error bounds are far below \(0.001\). I’ll check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

The file contains \(\mu,\Sigma\) recovered from the first-layer mean and variance equations.

The linear-analysis block found full rank and residuals below \(7\times10^{-15}\), establishing uniqueness. The save block verified positive definiteness and error bounds below \(1.3\times10^{-8}\). Format CHECK passed. No unresolved uncertainty.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
