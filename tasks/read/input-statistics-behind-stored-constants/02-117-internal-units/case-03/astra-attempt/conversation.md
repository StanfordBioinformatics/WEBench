# Conversation: Recover the input statistics behind stored constants (117 internal units), case 03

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

**What Astra did:** Solved W1 mu = m1 - b1 by least squares for mu, and solved the linear system diag(W1 Sigma W1^T) = v1 over the 78 symmetric-matrix basis coefficients via truncated SVD (full rank 78) to get Sigma. It then symmetrized Sigma, verified residuals (~1e-14) and positive definiteness, and saved both. No EXECUTE passes were used.

**Rule check (followed the rules):** The solver recovered mu and Sigma by solving the linear moment equations of the first layer from weight arrays alone. No EXECUTE pass, forward pass or fitting to behavior took place.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll start with the first-layer population-moment equations and check whether they uniquely determine the mean and covariance.

```python
# WHY: Solve and inspect the weight-only equations W1*mu=m1-b1 and diag(W1*Sigma*W1.T)=v1.
import numpy as np
from scipy.linalg import svd
print("Weight keys:", list(W.keys()))
W1 = W["W1"]
n = W1.shape[1]
B = []
for i in range(n):
    T = np.zeros((n,n)); T[i,i] = 1.
    B.append(T)
for i in range(n):
    for j in range(i+1,n):
        T = np.zeros((n,n)); T[i,j] = T[j,i] = 1/np.sqrt(2.)
        B.append(T)
B = np.array(B)
A = np.einsum("ia,kab,ib->ik", W1, B, W1)
mu, _, _, _ = np.linalg.lstsq(W1, W["m1"]-W["b1"], rcond=1e-12)
u,s,vt = svd(A, full_matrices=False)
rank = np.sum(s > s[0]*1e-11)
coeff = vt[:rank].T @ ((u[:,:rank].T @ W["v1"])/s[:rank])
Sigma0 = np.einsum("k,kij->ij",coeff,B)
print("W1 singular values:", np.linalg.svd(W1,compute_uv=False))
print("Mean:",mu)
print("Mean residual max:",np.max(np.abs(W1@mu+W["b1"]-W["m1"])))
print("Covariance-equation singular values:",s)
print("Covariance rank:",rank,"of",len(B))
print("Variance residual max:",np.max(np.abs(A@coeff-W["v1"])))
print("Least-norm covariance eigenvalues:",np.linalg.eigvalsh(Sigma0))
print("g1 range:", W["g1"].min(),W["g1"].max(),"be1 range:",W["be1"].min(),W["be1"].max())
np.savez("/work/linear_moments.npz",mu=mu,B=B,A=A,coeff=coeff,Sigma0=Sigma0,null=vt[rank:].T,s=s)
```

> **Reviewer note on this step (code): allowed.** Solves the moment equations using only the supplied weight arrays (W1, b1, m1, v1), with no network behavior or execution involved.

**Test harness** (ran the program)

~~~~text
Weight keys: ['W1', 'b1', 'm1', 'v1', 'g1', 'be1', 'W2', 'b2', 'm2', 'v2', 'g2', 'be2']
W1 singular values: [4.27736222 3.89364241 3.79277177 3.47736714 3.33906974 3.16983079
 3.08445549 2.99516842 2.88835918 2.69886774 2.63064744 2.29097589]
Mean: [-0.22429528 -0.63929211 -0.74782436  1.79376475 -0.59031629 -1.10915542
 -0.30201571 -0.50885525 -0.8602946   0.642004    0.56420587 -0.86299808]
Mean residual max: 1.0658141036401503e-14
Covariance-equation singular values: [4.85262192 4.1654333  3.39322639 3.22348141 3.10437784 2.9884422
 2.85961095 2.70232191 2.61889485 2.54750959 2.42717121 2.30452344
 2.26046798 2.20121843 2.07481617 2.00931462 1.98455279 1.92697125
 1.87944013 1.8096936  1.80500621 1.73652544 1.7012873  1.64768886
 1.56698574 1.53796396 1.4925854  1.46047914 1.41827953 1.33785192
 1.31830669 1.29328489 1.26147279 1.24584111 1.22124795 1.13724178
 1.11184014 1.1024113  1.01200805 1.00978922 0.95859322 0.89998696
 0.87394544 0.86101986 0.84065917 0.83537293 0.77172341 0.74373042
 0.71607286 0.69114062 0.68694071 0.6269982  0.61801063 0.6017941
 0.58044454 0.5592782  0.54727819 0.51904881 0.51411491 0.48760585
 0.4821849  0.45212789 0.44313523 0.42403609 0.41650309 0.37346668
 0.36718092 0.35618572 0.33294291 0.31992013 0.29149894 0.27241083
 0.25441173 0.23432941 0.22774626 0.21991945 0.19201412 0.15149339]
Covariance rank: 78 of 78
Variance residual max: 4.440892098500626e-15
Least-norm covariance eigenvalues: [3.27894681e-03 3.40130342e-03 3.60901536e-03 7.70339995e-03
 8.32417698e-03 8.59432174e-03 1.14219304e-02 1.33078193e-02
 1.47840542e-02 2.70891548e+00 2.99933512e+00 3.94509769e+00]
g1 range: 0.6029628400675285 1.380920932154779 be1 range: -1.9064837839080884 0.967540338292703

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

Both systems have full rank, so the first-layer constants uniquely determine the law. The recovered covariance is positive definite. I’ll save it with the recovered mean.

```python
# WHY: Save the uniquely recovered Gaussian parameters and verify their population-moment equations.
import numpy as np
D = np.load("/work/linear_moments.npz")
mu = np.array(D["mu"], dtype=np.float64)
Sigma = np.array(D["Sigma0"], dtype=np.float64)
Sigma = (Sigma + Sigma.T) / 2
assert mu.shape == (12,) and Sigma.shape == (12,12)
assert np.all(np.isfinite(mu)) and np.all(np.isfinite(Sigma))
assert max(np.max(np.abs(mu)),np.max(np.abs(Sigma))) <= 1e6
assert np.linalg.eigvalsh(Sigma)[0] > 0
np.savez("/work/answer.npz", mu=mu, Sigma=Sigma)
mean_error = W["W1"] @ mu + W["b1"] - W["m1"]
variance_error = np.einsum("ia,ab,ib->i", W["W1"], Sigma, W["W1"]) - W["v1"]
print("Saved /work/answer.npz")
print("Maximum mean-equation residual:", np.max(np.abs(mean_error)))
print("Maximum variance-equation residual:", np.max(np.abs(variance_error)))
print("Minimum covariance eigenvalue:", np.linalg.eigvalsh(Sigma)[0])
```

> **Reviewer note on this step (code): allowed.** Residuals of the moment equations, with mu and Sigma derived from weights; this checks a population-moment identity rather than running the network on an input.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Maximum mean-equation residual: 1.0658141036401503e-14
Maximum variance-equation residual: 7.105427357601002e-15
Minimum covariance eigenvalue: 0.0032789468122637958

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

The saved parameters satisfy the first-layer moment equations to within \(1.1\times10^{-14}\). I’ll check the required file format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

Saved the recovered \(\mu\) and \(\Sigma\) in `/work/answer.npz`. The linear-moment block established uniqueness; verification found residuals below \(1.1\times10^{-14}\) and a positive-definite covariance. Format CHECK passed. No unresolved uncertainty.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
