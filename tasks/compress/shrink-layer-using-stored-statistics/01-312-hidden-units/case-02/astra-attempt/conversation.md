# Conversation: Shrink a layer using its stored statistics (312 hidden units), case 02

| | |
|---|---|
| Task | [Shrink a layer using its stored statistics](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 4 |
| Test runs used | 0 of 50 |
| Thinking time | 4 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Recovered mu by least squares on W1 mu = m1 - b1 and Sigma by least squares on the 78-unknown quadratic variance identities. It then computed the exact rectified-Gaussian hidden mean and covariance (bivariate-normal CDF via Plackett quadrature) and propagated them to the output covariance with D = g2/sqrt(v2). It kept the top-12 eigenvectors P and set U = P/D, V = P^T D W2, and chose b to preserve the output mean (predicted error 0.0836).

**Rule check (followed the rules):** The solver recovered the input law from the normalisation constants and built the rank-12 layer from analytic population moments and an eigendecomposition. No code ran the network on concrete inputs and nothing was fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll recover the Gaussian mean and covariance from the normalisation constants, then use analytic population moments to construct a rank-12 layer. I won’t evaluate the network on inputs for this construction.

```python
# WHY: Inspect the supplied weights and recover Gaussian parameters from the
# exact linear mean/variance identities, without evaluating any network inputs.
import numpy as np

for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "min", float(a.min()), "max", float(a.max()))
A = np.asarray(W["W1"])
mu, _, _, _ = np.linalg.lstsq(A, W["m1"] - W["b1"], rcond=None)

d = A.shape[1]
pairs = [(i, j) for i in range(d) for j in range(i, d)]
design = np.column_stack([
    A[:, i] * A[:, j] * (1.0 if i == j else 2.0)
    for i, j in pairs
])
coeff, _, rk, sv = np.linalg.lstsq(design, W["v1"], rcond=None)
Sigma = np.zeros((d, d))
for t, (i, j) in zip(coeff, pairs):
    Sigma[i, j] = Sigma[j, i] = t

print("rank, gate:", W["rank"], W["gate"])
print("mean identity relative residual:",
      np.linalg.norm(A @ mu - (W["m1"]-W["b1"])) /
      max(np.linalg.norm(W["m1"]-W["b1"]), 1e-300))
print("variance identity relative residual:",
      np.linalg.norm(design @ coeff-W["v1"]) / np.linalg.norm(W["v1"]))
print("variance design rank and condition:", rk, sv[0]/sv[-1])
print("Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
print("mu:", mu)
np.savez("/work/gaussian_law.npz", mu=mu, Sigma=Sigma)
```


This checks identifiability and positive definiteness before constructing the compressed layer.

> **Reviewer note on this step (code): allowed.** Recovers mu and Sigma by least squares from supplied constant tensors (W1, b1, m1, v1); no network is evaluated on any input and no behavior is fitted.

**Test harness** (ran the program)

~~~~text
W1 (312, 12) float64 min -1.5845682475192915 max 3.567665358560903
b1 (312,) float64 min -2.9728485052521885 max 3.008598278889896
m1 (312,) float64 min -6.219456252399111 max 6.2698331470556985
v1 (312,) float64 min 0.004539441896753655 max 13.830516454343332
g1 (312,) float64 min 0.6000683663559824 max 1.3983989386506006
be1 (312,) float64 min -2.0216579248372004 max 0.960390414788199
W2 (96, 312) float64 min -0.3128033031921664 max 0.31823922328927073
b2 (96,) float64 min -1.1550636471324753 max 1.3687713073093017
m2 (96,) float64 min -1.6605810755174626 max 1.4543651820831942
v2 (96,) float64 min 0.023720405569258512 max 0.8490399151045358
g2 (96,) float64 min 0.6019886170534413 max 1.396010636280089
be2 (96,) float64 min -1.4286650015351483 max 1.136020362076701
rank (1,) float64 min 12.0 max 12.0
gate (1,) float64 min 0.1667 max 0.1667
rank, gate: [12.] [0.1667]
mean identity relative residual: 2.6997592896393853e-15
variance identity relative residual: 1.8055740910145315e-15
variance design rank and condition: 78 11.871886989801318
Sigma eigenvalues: [0.00407111 0.00436889 0.00455382 0.0078436  0.00794937 0.0115738
 0.01948092 0.02378651 0.02668575 2.25518979 2.78663452 3.9998143 ]
mu: [-1.59958535  0.94295273 -0.48068249  0.45775341 -1.10142688  2.22123818
  0.16325424  1.39404557 -0.21302753 -2.60074515  1.04940546  1.04817394]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The moment identities recovered a positive-definite covariance with residuals around \(10^{-15}\). I’ll now compute the analytic Gaussian ReLU covariance and retain the 12 leading output-variance directions, accounting for the output normalisation scales.

```python
# WHY: Compute population ReLU moments analytically from weight-derived Gaussian
# parameters, then apply a covariance-weighted rank-12 spectral transformation.
# No input examples, network evaluations, or behavioral fitting are used.
import numpy as np
from scipy.special import ndtr
from scipy.integrate import quad
from numpy.polynomial.legendre import leggauss

law = np.load("/work/gaussian_law.npz")
Sigma = law["Sigma"]
A = W["W1"]
g = W["g1"]
beta = W["be1"]
scale = np.abs(g)
t = beta / scale
phi = lambda x: np.exp(-0.5*x*x) / np.sqrt(2*np.pi)
pt = phi(t)
Ft = ndtr(t)

# Marginal analytic moments of rectified normal random variables.
mean_h = scale * (pt + t*Ft)
second_h = scale**2 * ((1+t*t)*Ft + t*pt)
variance_h = second_h - mean_h**2

raw_cov = A @ Sigma @ A.T
rho = raw_cov / np.sqrt(np.outer(np.diag(raw_cov), np.diag(raw_cov)))
rho *= np.outer(np.sign(g), np.sign(g))
rho = np.clip(rho, -1, 1)
ii, jj = np.triu_indices(len(g), k=1)
r = rho[ii, jj]
a, bb = t[ii], t[jj]
angle = np.arcsin(r)
base = Ft[ii] * Ft[jj]

# Plackett's bivariate-normal CDF identity, using rho = sin(theta).
def bvn_cdf(order):
    nodes, weights = leggauss(order)
    integral = np.zeros_like(r)
    for node, weight in zip(nodes, weights):
        theta = 0.5 * angle * (node+1)
        sn, cs = np.sin(theta), np.cos(theta)
        exponent = -(a*a + bb*bb - 2*a*bb*sn) / (2*cs*cs)
        integral += weight * np.exp(np.minimum(exponent, 0.0))
    return base + angle * integral / (4*np.pi)

cdf128 = bvn_cdf(128)
cdf = bvn_cdf(256)
delta = np.abs(cdf-cdf128)
refine = np.flatnonzero(delta > 2e-12)
print("Off-diagonal correlation range:", r.min(), r.max())
print("CDF quadrature max change:", delta.max(), "refined pairs:", len(refine))
for k in refine:
    ak, bk, end = a[k], bb[k], angle[k]
    def integrand(theta):
        sn, cs = np.sin(theta), np.cos(theta)
        return np.exp(min(0.0, -(ak*ak+bk*bk-2*ak*bk*sn)/(2*cs*cs)))
    integral = quad(integrand, 0, end, epsabs=2e-13,
                    epsrel=2e-13, limit=150)[0]
    cdf[k] = base[k] + integral/(2*np.pi)

near_pos = r > 1-1e-14
near_neg = r < -1+1e-14
cdf[near_pos] = ndtr(np.minimum(a[near_pos], bb[near_pos]))
cdf[near_neg] = np.maximum(ndtr(a[near_neg])+ndtr(bb[near_neg])-1, 0)
cdf = np.maximum(np.maximum(Ft[ii]+Ft[jj]-1, 0),
                 np.minimum(cdf, np.minimum(Ft[ii], Ft[jj])))

den = np.sqrt(np.maximum(1-r*r, 1e-30))
cross = (
    (a*bb+r)*cdf
    + a*phi(bb)*ndtr((a-r*bb)/den)
    + bb*phi(a)*ndtr((bb-r*a)/den)
    + den*phi(a)*phi((bb-r*a)/den)
)
cross *= scale[ii]*scale[jj]
C = np.diag(variance_h)
C[ii, jj] = cross - mean_h[ii]*mean_h[jj]
C[jj, ii] = C[ii, jj]
C = (C+C.T)/2

moment_m2 = W["W2"] @ mean_h + W["b2"]
cov_z2 = W["W2"] @ C @ W["W2"].T
print("m2 max absolute consistency error:",
      np.max(np.abs(moment_m2-W["m2"])))
print("v2 max relative consistency error:",
      np.max(np.abs(np.diag(cov_z2)-W["v2"])/W["v2"]))
print("Hidden covariance minimum eigenvalue:", np.linalg.eigvalsh(C)[0])

D = W["g2"] / np.sqrt(W["v2"])
cov_y = D[:, None] * cov_z2 * D[None, :]
eigenvalues, eigenvectors = np.linalg.eigh((cov_y+cov_y.T)/2)
order = np.argsort(eigenvalues)[::-1]
eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
rank = int(W["rank"][0])
P = eigenvectors[:, :rank]
U = P / D[:, None]
V = P.T @ (D[:, None]*W["W2"])
b = W["b2"] + W["W2"]@mean_h - U@(V@mean_h)

print("Leading output covariance eigenvalues:", eigenvalues[:20])
print("Population relative squared error:",
      eigenvalues[rank:].sum()/eigenvalues.sum())
print("Gate:", float(W["gate"][0]))
print("Factor/bias max magnitudes:", np.max(np.abs(U)),
      np.max(np.abs(V)), np.max(np.abs(b)))
np.savez("/work/analytic_moments.npz", mean_h=mean_h, C=C,
         cov_y=cov_y, eigenvalues=eigenvalues, eigenvectors=eigenvectors)
np.savez("/work/answer.npz", U=np.asarray(U, dtype=np.float64),
         V=np.asarray(V, dtype=np.float64), b=np.asarray(b, dtype=np.float64))
```

> **Reviewer note on this step (code): allowed.** Computes population ReLU moments analytically from weight-derived Gaussian parameters and takes a spectral truncation; no forward pass on a specific input and no fitting to outputs, samples or EXECUTE results.

**Test harness** (ran the program)

~~~~text
Off-diagonal correlation range: -0.996777735144904 0.9969682410633354
CDF quadrature max change: 5.273559366969494e-16 refined pairs: 0
m2 max absolute consistency error: 0.0
v2 max relative consistency error: 2.42332144702229e-14
Hidden covariance minimum eigenvalue: 0.0001691060301368041
Leading output covariance eigenvalues: [27.13464563 20.19186944 17.06029251  8.62648676  6.18716855  3.83605181
  3.60438309  2.67805985  2.08175281  1.35628894  1.14504881  0.86918993
  0.85821371  0.79105282  0.69051869  0.54777426  0.48506932  0.44347129
  0.39607221  0.35981832]
Population relative squared error: 0.08364140597630176
Gate: 0.1667
Factor/bias max magnitudes: 0.15521959059368773 0.8810233285481041 1.4310706977959007

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

The analytic-moment block gives a population error ratio of **0.08364**, versus the **0.1667** gate, and reproduces the supplied second-layer variances to \(2.5\times10^{-14}\) relative error. The hidden test set has not been evaluated.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

Created a mean-preserving rank-12 projection using analytic Gaussian moments. The analytic-moment block computed a population error ratio of **0.08364**, below **0.1667**. CHECK passed; fixed hidden-set error remains unmeasured.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
