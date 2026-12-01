# Conversation: Shrink a layer using its stored statistics (78 hidden units), case 04

| | |
|---|---|
| Task | [Shrink a layer using its stored statistics](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 4 |
| Test runs used | 0 of 50 |
| Thinking time | 3 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Recovered mu by least squares from W1 mu + b1 = m1 and Sigma by solving the linear system mapping the upper-triangular Sigma entries to v1 (reply 1). It then computed the exact rectified-Gaussian hidden mean and covariance using Plackett's identity via quadrature, formed the normalised output covariance B C B^T with B = diag(g2/sqrt(v2)) W2, and took its top-12 eigenvectors P. The submission was U = P/scale2, V = P^T B and a mean-preserving bias b = b2 + (W2 - UV) hidden_mean (reply 2).

**Rule check (followed the rules):** The solver derived the input law from the normalisation constants and built the rank-12 layer from analytic moments and an eigendecomposition. It made no forward passes on concrete inputs and fitted nothing to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll recover the Gaussian mean and covariance from the normalisation constants, then compute analytic hidden moments for a rank-12 compression. This uses weights only, with no input examples or network runs.

```python
# WHY: Recover Gaussian parameters from the supplied population moments by weight-only linear algebra.
import numpy as np
from pathlib import Path

print("Available arrays:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k, v in W.items()})

A = np.asarray(W["W1"])
mu, _, _, _ = np.linalg.lstsq(A, W["m1"] - W["b1"], rcond=None)
pairs = [(i,j) for i in range(12) for j in range(i,12)]
T = np.column_stack([A[:,i]*A[:,j]*(1.0 if i==j else 2.0) for i,j in pairs])
q = np.linalg.solve(T, W["v1"])
Sigma = np.zeros((12,12))
for val, (i,j) in zip(q, pairs):
    Sigma[i,j] = Sigma[j,i] = val
print("rank/gate:", W["rank"], W["gate"])
print("Moment-map condition numbers:", np.linalg.cond(A), np.linalg.cond(T))
print("Mean identity residual:", np.linalg.norm(A@mu+W["b1"]-W["m1"]))
print("Variance identity residual:", np.linalg.norm(np.einsum("ij,jk,ik->i", A,Sigma,A)-W["v1"]))
print("Recovered mu:", mu)
print("Recovered Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
np.savez("/work/gaussian_parameters.npz", mu=mu, Sigma=Sigma)
```

> **Reviewer note on this step (code): allowed.** This recovers mu and Sigma by solving linear equations among the supplied weight and constant tensors; no network runs on an input and nothing is fitted to behavior.

**Test harness** (ran the program)

~~~~text
Available arrays: ['W1', 'b1', 'm1', 'v1', 'g1', 'be1', 'W2', 'b2', 'm2', 'v2', 'g2', 'be2', 'rank', 'gate']
W1 (78, 12) float64 min/max -1.368725680076802 1.3942948866662943
b1 (78,) float64 min/max -2.606073050043182 2.061319477274438
m1 (78,) float64 min/max -4.0414192445741755 3.748673200849382
v1 (78,) float64 min/max 0.009431613255705962 2.8979095840734916
g1 (78,) float64 min/max 0.6241577694894566 1.3603746280240265
be1 (78,) float64 min/max -1.905321902822282 0.877381948414535
W2 (96, 78) float64 min/max -0.5603244343361901 0.6109874672568776
b2 (96,) float64 min/max -1.2775706850390498 1.1643613610575123
m2 (96,) float64 min/max -1.4990188640764588 1.5407155399981778
v2 (96,) float64 min/max 0.039178506256962516 1.074481415418139
g2 (96,) float64 min/max 0.609290468642109 1.387056402920007
be2 (96,) float64 min/max -1.064697756653347 1.584637440838528
rank (1,) float64 min/max 12.0 12.0
gate (1,) float64 min/max 0.1162 0.1162
rank/gate: [12.] [0.1162]
Moment-map condition numbers: 2.159332879102997 182033.49065065267
Mean identity residual: 7.186121678961736e-15
Variance identity residual: 4.631395911439023e-15
Recovered mu: [-0.92090109 -0.28681344  0.28031157 -0.7335387   0.20272771  2.19508502
 -0.9951792   1.21821529 -0.50503191 -0.33840736  1.16211534 -0.73375667]
Recovered Sigma eigenvalues: [0.00311238 0.00488096 0.00714995 0.0115761  0.01233747 0.0125924
 0.01445527 0.01805198 0.02386038 0.02852123 2.31845158 2.76040908]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The recovered covariance is positive definite. I’ll use closed-form Gaussian ReLU moments and retain the 12 leading covariance directions of the normalised outputs, with a bias correction to preserve their mean.

```python
# WHY: Compute analytic Gaussian ReLU moments and the population-optimal weighted rank-12 layer, using weights only.
import numpy as np
from scipy.special import ndtr
from scipy.integrate import quad

w = np.load("/work/source_weights.npz")
law = np.load("/work/gaussian_parameters.npz")
mu, Sigma = law["mu"], law["Sigma"]
W1, W2 = w["W1"], w["W2"]
s1 = w["g1"] / np.sqrt(w["v1"])
pre_mean = s1 * (W1 @ mu + w["b1"] - w["m1"]) + w["be1"]
pre_cov = (s1[:,None] * W1) @ Sigma @ (s1[:,None] * W1).T
pre_cov = (pre_cov + pre_cov.T) / 2
sd = np.sqrt(np.diag(pre_cov))
alpha = pre_mean / sd
phi = np.exp(-0.5 * alpha**2) / np.sqrt(2*np.pi)
Phi = ndtr(alpha)
hidden_mean = sd * phi + pre_mean * Phi
second = np.zeros((78,78))
np.fill_diagonal(second, (sd**2 + pre_mean**2)*Phi + pre_mean*sd*phi)

max_quad_error = 0.0
max_abs_corr = 0.0
for i in range(78):
    for j in range(i):
        a, b = alpha[i], alpha[j]
        rho = float(np.clip(pre_cov[i,j]/(sd[i]*sd[j]), -1, 1))
        max_abs_corr = max(max_abs_corr, abs(rho))
        one_minus_r2 = (1-rho)*(1+rho)
        if one_minus_r2 <= 0:
            raise RuntimeError("An exactly singular pair requires a limiting formula.")
        sr = np.sqrt(one_minus_r2)
        # Plackett's identity with rho = sin(theta), a deterministic moment integral.
        def integrand(theta):
            t = np.sin(theta)
            c2 = np.cos(theta)**2
            exponent = -(a*a - 2*a*b*t + b*b)/(2*c2)
            return np.exp(exponent)/(2*np.pi)
        delta, err = quad(integrand, 0.0, np.arcsin(rho),
                          epsabs=2e-14, epsrel=2e-13, limit=160)
        max_quad_error = max(max_quad_error, err)
        p2 = float(np.clip(Phi[i]*Phi[j] + delta,
                           max(0.0, Phi[i]+Phi[j]-1.0), min(Phi[i],Phi[j])))
        pdf2 = np.exp(-(a*a - 2*rho*a*b + b*b)/(2*one_minus_r2))/(2*np.pi*sr)
        moment = ((a*b + rho)*p2
                  + a*phi[j]*ndtr((a-rho*b)/sr)
                  + b*phi[i]*ndtr((b-rho*a)/sr)
                  + one_minus_r2*pdf2)
        second[i,j] = second[j,i] = sd[i]*sd[j]*moment

C = second - np.outer(hidden_mean, hidden_mean)
C = (C+C.T)/2
scale2 = w["g2"]/np.sqrt(w["v2"])
B = scale2[:,None]*W2
S = B @ C @ B.T
S = (S+S.T)/2
evals, evecs = np.linalg.eigh(S)
order = np.argsort(evals)[::-1]
evals, evecs = evals[order], evecs[:,order]
r = int(w["rank"][0])
P = evecs[:,:r]

# The effective output map is P P^T B; no covariance inversion is needed.
U = P / scale2[:,None]
V = P.T @ B
bias = w["b2"] + (W2-U@V) @ hidden_mean
np.savez("/work/answer.npz", U=np.asarray(U,dtype=np.float64),
         V=np.asarray(V,dtype=np.float64), b=np.asarray(bias,dtype=np.float64))
np.savez("/work/analytic_moments.npz", hidden_mean=hidden_mean,
         hidden_cov=C, output_cov=S, eigenvalues=evals)

expected_m2 = W2 @ hidden_mean + w["b2"]
expected_v2 = np.diag(W2 @ C @ W2.T)
print("Maximum pairwise |correlation|:", max_abs_corr)
print("Maximum quadrature error estimate:", max_quad_error)
print("Hidden covariance smallest eigenvalues:", np.linalg.eigvalsh(C)[:8])
print("Maximum m2 absolute discrepancy:", np.max(np.abs(expected_m2-w["m2"])))
print("Maximum v2 relative discrepancy:", np.max(np.abs(expected_v2/w["v2"]-1)))
print("Output covariance eigenvalues (first 20):", evals[:20])
print("Total centred output variance:", np.trace(S))
print("Rank-12 population relative squared error:", evals[r:].sum()/evals.sum())
print("Gate:", w["gate"][0])
print("Submitted shapes:", U.shape, V.shape, bias.shape)
print("Maximum absolute entries:", np.max(np.abs(U)), np.max(np.abs(V)), np.max(np.abs(bias)))
```

> **Reviewer note on this step (code): allowed.** Closed-form population ReLU moments over the whole Gaussian law, followed by an eigendecomposition and projection of weights; no specific input is evaluated and no target is fitted to outputs.

**Test harness** (ran the program)

~~~~text
Maximum pairwise |correlation|: 0.9965705957172738
Maximum quadrature error estimate: 2.645368699478557e-14
Hidden covariance smallest eigenvalues: [0.00016571 0.0003618  0.00040423 0.00057427 0.00063346 0.00069744
 0.00070162 0.00077147]
Maximum m2 absolute discrepancy: 1.2656542480726785e-14
Maximum v2 relative discrepancy: 3.115618874005577e-12
Output covariance eigenvalues (first 20): [37.89346365 27.65621583 10.10449691  8.59965205  6.74272519  4.60550349
  2.17800443  1.96338057  1.49606446  1.42318454  1.19060579  1.02509369
  0.75271327  0.65441342  0.6424414   0.58035233  0.42646431  0.3937885
  0.33194083  0.28474809]
Total centred output variance: 111.36899699331431
Rank-12 population relative squared error: 0.05828019073398984
Gate: 0.1162
Submitted shapes: (96, 12) (12, 78) (96,)
Maximum absolute entries: 0.16428850912204446 2.052030109509894 1.492091293310469

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

The analytic-moment block predicts population relative squared error **0.05828**, below the **0.1162** gate. Its moments match the supplied second-layer constants closely. I’ll check the file format next; hidden-set performance is unmeasured.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

Submitting the rank-12 covariance projection with mean-preserving bias. The analytic-moment block predicts error **0.05828**, below **0.1162**. Format CHECK passed. No network evaluations were run; the fixed hidden-set error remains unmeasured.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
