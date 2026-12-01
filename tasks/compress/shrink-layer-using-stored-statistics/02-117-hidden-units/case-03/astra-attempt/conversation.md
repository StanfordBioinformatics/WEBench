# Conversation: Shrink a layer using its stored statistics (117 hidden units), case 03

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

**What Astra did:** It solved the 78 linear equations v1 = diag(W1 Sigma W1^T) for Sigma by least squares, then built the correlations of the normalised pre-activations; mu was not needed because their means are be1 and their standard deviations are |g1|. From these it computed the exact hidden mean and covariance of the rectified-Gaussian h (Plackett / bivariate-normal formulas with Gauss-Legendre quadrature) and checked them against m2 and v2. It then took the top 12 eigenvectors P of the output covariance S = B C B^T, with B = diag(g2/sqrt(v2)) W2, and set U = P/D, V = P^T B, and b = b2 + W2 mean_h - U V mean_h.

**Rule check (followed the rules):** The solver recovered Sigma by least squares between supplied weight tensors, computed population ReLU moments analytically and built U, V, b by eigendecomposition. No EXECUTE passes, no forward passes on concrete inputs and no fitting to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll recover the Gaussian covariance from the first-layer normalization constants, then use analytic hidden moments to construct a rank-12 approximation. This uses weights and population formulas, not sampled network behavior.

```python
# WHY: Inspect the supplied weight tensors and the conditioning of the equations
# that determine the input Gaussian covariance; no network inputs are evaluated.
import numpy as np
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(a.min()), float(a.max()))
A = np.asarray(W["W1"])
d = A.shape[1]
pairs = [(i,j) for i in range(d) for j in range(i,d)]
Q = np.column_stack([A[:,i]*A[:,j]*(1 if i==j else 2) for i,j in pairs])
qs = np.linalg.svd(Q, compute_uv=False)
print("covariance equation rank:", np.linalg.matrix_rank(Q))
print("covariance equation singular range:", qs[0], qs[-1])
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Only inspects weight tensors and takes an SVD of a matrix built from W1; no input is run through the network.

**Test harness** (ran the program)

~~~~text
keys: ['W1', 'b1', 'm1', 'v1', 'g1', 'be1', 'W2', 'b2', 'm2', 'v2', 'g2', 'be2', 'rank', 'gate']
W1 (117, 12) float64 range -2.6089383218935533 1.3879884931037985
b1 (117,) float64 range -3.1929464855147827 2.4147183822761584
m1 (117,) float64 range -5.59377582307063 3.7079419907206903
v1 (117,) float64 range 0.008082766972307741 3.1437897792025646
g1 (117,) float64 range 0.6079886879291363 1.386779614649058
be1 (117,) float64 range -1.6936325073892449 0.8994537797880556
W2 (96, 117) float64 range -0.6772478005440153 0.7394046549764144
b2 (96,) float64 range -1.1253494312937662 1.1001493607692594
m2 (96,) float64 range -1.2517828205330663 1.8611713091648374
v2 (96,) float64 range 0.047506006145869854 1.9182819570178735
g2 (96,) float64 range 0.6023254794616033 1.3830238505544938
be2 (96,) float64 range -1.4034354834871865 1.1163068663295959
rank (1,) float64 range 12.0 12.0
gate (1,) float64 range 0.09504 0.09504
covariance equation rank: 78
covariance equation singular range: 9.43924458229 0.23129018593127107

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

The covariance equations have full rank and are well-conditioned. I’ll compute the ReLU population covariance analytically, then retain the 12 largest output-variance directions, accounting for the final normalization.

```python
# WHY: Recover Gaussian summary statistics from weight equations, evaluate
# analytic Gaussian ReLU moments, and construct the population-optimal
# rank-12 affine approximation under the output's squared-error metric.
# This does not evaluate the network on any individual input.
import numpy as np
from scipy.special import ndtr

w = np.load("/work/source_weights.npz")
A = w["W1"]
d = A.shape[1]
pairs = [(i,j) for i in range(d) for j in range(i,d)]
Q = np.column_stack([A[:,i]*A[:,j]*(1 if i==j else 2) for i,j in pairs])
sol = np.linalg.lstsq(Q, w["v1"], rcond=None)[0]
Sigma = np.zeros((d,d))
for value, (i,j) in zip(sol, pairs):
    Sigma[i,j] = Sigma[j,i] = value
print("Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
print("v1 equation relative residual:",
      np.linalg.norm(Q @ sol - w["v1"]) / np.linalg.norm(w["v1"]))

# The normalized Gaussian preactivations have mean be1 and standard
# deviation abs(g1). Their correlations follow from Sigma.
K = A @ Sigma @ A.T
R = K / np.sqrt(np.outer(w["v1"], w["v1"]))
R *= np.sign(np.outer(w["g1"], w["g1"]))
R = np.clip((R + R.T) / 2, -1, 1)
np.fill_diagonal(R, 1)
s = np.abs(w["g1"])
a = w["be1"] / s
phi = np.exp(-a*a/2) / np.sqrt(2*np.pi)
Phi = ndtr(a)
mean_h = s * (phi + a*Phi)
second_diag = s*s*((1+a*a)*Phi+a*phi)
ii,jj = np.triu_indices(len(s), 1)
aa,bb,rr = a[ii],a[jj],R[ii,jj]
print("off-diagonal correlation range:", rr.min(), rr.max())
print("m2 analytic relative discrepancy:",
      np.linalg.norm(w["W2"] @ mean_h + w["b2"] - w["m2"])
      / np.linalg.norm(w["m2"]))

def hidden_covariance(order):
    # Plackett's formula for the bivariate Gaussian CDF, integrated
    # deterministically after the substitution correlation = sin(theta).
    nodes, weights = np.polynomial.legendre.leggauss(order)
    regular = np.abs(rr) < 1 - 1e-13
    ar,br,r = aa[regular],bb[regular],rr[regular]
    angle = np.arcsin(r)
    theta = angle[:,None] * (nodes[None,:]+1)/2
    sn,cs = np.sin(theta),np.cos(theta)
    exponent = -(ar[:,None]**2 - 2*ar[:,None]*br[:,None]*sn
                 + br[:,None]**2) / (2*cs*cs)
    probability = ndtr(ar)*ndtr(br) + (
        angle/(4*np.pi) * (np.exp(exponent) @ weights))
    st = np.sqrt(1-r*r)
    pa = np.exp(-ar*ar/2)/np.sqrt(2*np.pi)
    pb = np.exp(-br*br/2)/np.sqrt(2*np.pi)
    cross = np.empty_like(rr)
    cross[regular] = (
        (ar*br+r)*probability
        + ar*pb*ndtr((ar-r*br)/st)
        + br*pa*ndtr((br-r*ar)/st)
        + st/(2*np.pi)*np.exp(-(ar*ar-2*r*ar*br+br*br)/(2*st*st))
    )
    positive = (~regular) & (rr > 0)
    lo = np.minimum(aa[positive],bb[positive])
    hi = np.maximum(aa[positive],bb[positive])
    cross[positive] = ((1+aa[positive]*bb[positive])*ndtr(lo)
                      + hi*np.exp(-lo*lo/2)/np.sqrt(2*np.pi))
    negative = (~regular) & (rr < 0)
    an,bn = aa[negative],bb[negative]
    cross[negative] = np.where(
        an+bn > 0,
        (an*bn-1)*(ndtr(an)+ndtr(bn)-1)
        + bn*np.exp(-an*an/2)/np.sqrt(2*np.pi)
        + an*np.exp(-bn*bn/2)/np.sqrt(2*np.pi),
        0.0)
    second = np.diag(second_diag)
    second[ii,jj] = s[ii]*s[jj]*cross
    second[jj,ii] = second[ii,jj]
    return second - np.outer(mean_h,mean_h)

C96 = hidden_covariance(96)
C = hidden_covariance(192)
print("quadrature refinement max covariance change:",
      np.max(np.abs(C-C96)))
print("hidden covariance minimum eigenvalue:", np.linalg.eigvalsh(C)[0])

W2 = w["W2"]
calculated_v2 = np.einsum("ij,jk,ik->i", W2,C,W2)
print("v2 analytic maximum relative discrepancy:",
      np.max(np.abs(calculated_v2/w["v2"]-1)))

D = w["g2"] / np.sqrt(w["v2"])
B = D[:,None]*W2
S = B @ C @ B.T
S = (S+S.T)/2
eigenvalues, eigenvectors = np.linalg.eigh(S)
order = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[order]
eigenvectors = eigenvectors[:,order]
r = int(w["rank"][0])
P = eigenvectors[:,:r]
U = P / D[:,None]
V = P.T @ B
b = w["b2"] + W2 @ mean_h - U @ (V @ mean_h)
np.savez("/work/answer.npz",
         U=np.asarray(U,dtype=np.float64),
         V=np.asarray(V,dtype=np.float64),
         b=np.asarray(b,dtype=np.float64))
np.savez("/work/analytic_moments.npz",
         Sigma=Sigma, mean_h=mean_h, C=C, D=D,
         eigenvalues=eigenvalues, eigenvectors=eigenvectors)
ratio = np.sum(eigenvalues[r:])/np.sum(eigenvalues)
print("output covariance leading 20 eigenvalues:", eigenvalues[:20])
print("analytic population relative squared error:", ratio)
print("gate:", float(w["gate"][0]))
print("output variance total / normalization prediction:",
      np.trace(S), np.sum(w["g2"]**2))
print("largest absolute submitted entries:",
      np.max(np.abs(U)), np.max(np.abs(V)), np.max(np.abs(b)))
```

> **Reviewer note on this step (code): allowed.** Sigma is solved from the supplied constant v1 and W1, the hidden moments come from closed-form Gaussian ReLU formulas, and the rank-12 factors come from an eigendecomposition; no forward pass on a specific input and no fitting to behavior.

**Test harness** (ran the program)

~~~~text
Sigma eigenvalues: [3.03826820e-03 3.35219943e-03 3.54685374e-03 4.18254993e-03
 4.73340099e-03 9.81083913e-03 1.03677448e-02 2.38551318e-02
 2.63537411e-02 2.77544860e-02 3.11742091e+00 3.76702908e+00]
v1 equation relative residual: 1.3265823984660185e-15
off-diagonal correlation range: -0.9997923265568132 0.9980077217346117
m2 analytic relative discrepancy: 0.0
quadrature refinement max covariance change: 1.609823385706477e-15
hidden covariance minimum eigenvalue: 0.00015031799064890787
v2 analytic maximum relative discrepancy: 5.828670879282072e-14
output covariance leading 20 eigenvalues: [31.13749511 28.74833701 12.19424363  7.65826493  4.88750301  3.12251213
  1.19348534  1.0750408   0.91626309  0.88790354  0.71140604  0.53045047
  0.4843088   0.40239195  0.36638982  0.33467731  0.29013483  0.23627445
  0.22945003  0.22256573]
analytic population relative squared error: 0.046594323888935814
gate: 0.09504
output variance total / normalization prediction: 97.61102482417562 97.6110248241756
largest absolute submitted entries: 0.20548720185405148 1.8990569899004477 1.3221550309054717

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

The analytic-moment calculation gives population relative error **0.04659**, below the **0.09504** gate, and reproduces the supplied output variances within \(6\times10^{-14}\) relative error. The hidden test set remains unmeasured.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

Submitting the rank-12, normalization-weighted projection. The second Python block computed population error **0.04659**, below **0.09504**. CHECK passed. No network tests were run; fixed hidden-set error remains unmeasured.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
