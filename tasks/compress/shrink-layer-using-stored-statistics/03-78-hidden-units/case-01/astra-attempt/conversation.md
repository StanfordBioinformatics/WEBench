# Conversation: Shrink a layer using its stored statistics (78 hidden units), case 01

| | |
|---|---|
| Task | [Shrink a layer using its stored statistics](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 0 of 50 |
| Thinking time | 3 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Solved W1 mu = m1 - b1 by least squares and the 78 linear equations in the 78 unique Sigma entries (v1 = diag(W1 Sigma W1^T)) exactly. It then computed the exact rectified-Gaussian hidden mean and covariance (Price's theorem with Gauss-Legendre quadrature) and checked them against m2 and v2. It took the top 12 eigenvectors L of the output covariance A C A^T (A = diag(g2/sqrt(v2)) W2), set U = L/D, V = L^T A and a mean-preserving b.

**Rule check (followed the rules):** The solver derived the Gaussian law and the hidden-layer moments analytically from the normalisation constants, then truncated the layer by a weighted eigendecomposition. No inputs were executed and nothing was fitted to network behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll recover the Gaussian moments from the normalization constants, then use analytic hidden-layer moments to construct a rank-12 approximation. I won’t generate activation samples or fit to network outputs.

```python
# WHY: Inspect the supplied weight arrays and numerical scales before recovering
# the Gaussian law from its stated population-moment equations.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min", float(np.min(a)), "max", float(np.max(a)),
          "norm", float(np.linalg.norm(a)))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Only inspects weight arrays and saves them; no network is run.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
keys: ['W1', 'b1', 'm1', 'v1', 'g1', 'be1', 'W2', 'b2', 'm2', 'v2', 'g2', 'be2', 'rank', 'gate']
W1 (78, 12) float64 min -0.9866548809614317 max 1.67314743841027 norm 8.732444187698205
b1 (78,) float64 min -2.829887107157136 max 2.7259883442135306 norm 10.194769163086683
m1 (78,) float64 min -2.91349748200221 max 3.243063384147225 norm 11.5593817017919
v1 (78,) float64 min 0.013774681879709703 max 5.720697463936797 norm 8.975581600414447
g1 (78,) float64 min 0.6116211526724286 max 1.3896868622632699 norm 8.796517709626453
be1 (78,) float64 min -2.0170211339919746 max 0.8138343621138261 norm 7.243743897659837
W2 (96, 78) float64 min -0.8461113171382948 max 0.5966404106480762 norm 9.86121383244494
b2 (96,) float64 min -1.2082493295750099 max 1.0582890935050753 norm 5.110698162536339
m2 (96,) float64 min -1.678391800978486 max 1.137399885225073 norm 6.187878863563233
v2 (96,) float64 min 0.027441813690658373 max 1.1258449412377234 norm 2.9713300296052307
g2 (96,) float64 min 0.6137160012016588 max 1.3853877995199544 norm 10.028302108161203
be2 (96,) float64 min -1.354438345590136 max 1.090815678641523 norm 4.8516599833625635
rank (1,) float64 min 12.0 max 12.0 norm 12.0
gate (1,) float64 min 0.1371 max 0.1371 norm 0.1371

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The first-layer moments give linear equations for the Gaussian mean and covariance. I’ll solve those and check the resulting analytic hidden means against the second-layer normalization constants.

```python
# WHY: Recover Gaussian parameters using only weight/moment equations, and check
# analytic ReLU means against the supplied population means. No inputs are run.
import numpy as np
from scipy.special import ndtr
w = np.load("/work/source_weights.npz")
W1 = w["W1"]
d = W1.shape[1]
mu = np.linalg.lstsq(W1, w["m1"] - w["b1"], rcond=None)[0]
pairs = [(i,j) for i in range(d) for j in range(i,d)]
M = np.column_stack([(1.0 if i == j else 2.0)*W1[:,i]*W1[:,j]
                     for i,j in pairs])
s = np.linalg.solve(M, w["v1"])
Sigma = np.zeros((d,d), dtype=np.float64)
for val,(i,j) in zip(s,pairs):
    Sigma[i,j] = Sigma[j,i] = val
q = w["g1"]/np.sqrt(w["v1"])
S = (q[:,None]*W1) @ Sigma @ (q[:,None]*W1).T
# Include any numerical discrepancy in the stated first-layer centering.
hidden_pre_mean = q*(W1 @ mu + w["b1"] - w["m1"]) + w["be1"]
hidden_pre_sd = np.sqrt(np.diag(S))
alpha = hidden_pre_mean/hidden_pre_sd
phi = np.exp(-0.5*alpha**2)/np.sqrt(2*np.pi)
hmean = hidden_pre_sd*phi + hidden_pre_mean*ndtr(alpha)
hsecond = (hidden_pre_sd**2+hidden_pre_mean**2)*ndtr(alpha) + hidden_pre_mean*hidden_pre_sd*phi
hvar = hsecond-hmean**2
R = S / hidden_pre_sd[:,None] / hidden_pre_sd[None,:]
print("mean equation max residual:", np.max(np.abs(W1@mu+w["b1"]-w["m1"])))
print("covariance equation condition:", np.linalg.cond(M))
print("covariance equation max residual:", np.max(np.abs(M@s-w["v1"])))
print("Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
print("off-diagonal correlations:", R[np.triu_indices(78,1)].min(), R[np.triu_indices(78,1)].max())
print("second-layer population mean discrepancy:",
      np.max(np.abs(w["W2"]@hmean+w["b2"]-w["m2"])))
print("standardized thresholds range:", alpha.min(), alpha.max())
np.savez("/work/gaussian_moments.npz", mu=mu, Sigma=Sigma, S=S, R=R,
         pre_mean=hidden_pre_mean, pre_sd=hidden_pre_sd, alpha=alpha,
         hmean=hmean, hvar=hvar)
```

> **Reviewer note on this step (code): allowed.** Recovers mu and Sigma from the stated moment equations on supplied constants and computes population ReLU moments analytically; no specific input is evaluated and nothing is fitted to behavior.

**Test harness** (ran the program)

~~~~text
mean equation max residual: 1.7763568394002505e-15
covariance equation condition: 2849.2223160137783
covariance equation max residual: 1.5057399771478686e-15
Sigma eigenvalues: [3.13315986e-03 4.18095794e-03 4.95512839e-03 5.39075117e-03
 5.93161058e-03 1.04000299e-02 1.99150957e-02 2.51989465e-02
 2.94519044e-02 1.52755974e+00 2.98222943e+00 3.76402373e+00]
off-diagonal correlations: -0.9974851797078911 0.9993935483749185
second-layer population mean discrepancy: 4.274358644806853e-15
standardized thresholds range: -1.4916466012176297 0.7247392783901143

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

The recovered covariance is positive definite, and the mean equations agree to about \(4\times10^{-15}\). I’ll compute the analytic ReLU covariance and retain the top 12 directions in output-normalized coordinates, with a bias correction that preserves the mean.

```python
# WHY: Compute Gaussian ReLU covariance analytically using Price's theorem,
# then obtain the population-optimal rank-12 layer by a weighted eigendecomposition.
# This uses only supplied weights and their inferred population moments.
import numpy as np
from scipy.special import ndtr, roots_legendre
w = np.load("/work/source_weights.npz")
mom = np.load("/work/gaussian_moments.npz")
R, alpha, sd = mom["R"], mom["alpha"], mom["pre_sd"]
ii,jj = np.triu_indices(len(alpha),1)
rho = np.clip(R[ii,jj], -1.0, 1.0)
angle = np.arcsin(rho)
aa,bb = alpha[ii],alpha[jj]
def analytic_covariance(n):
    nodes,weights = roots_legendre(n)
    theta = 0.5*angle[:,None]*(nodes[None,:]+1.0)
    t = np.sin(theta)
    exponent = -(aa[:,None]+bb[:,None])**2/(4.0*(1.0+t)) \
               -(aa[:,None]-bb[:,None])**2/(4.0*(1.0-t))
    correction = angle/(4.0*np.pi) * (
        ((rho[:,None]-t)*np.exp(exponent)) @ weights
    )
    entries = sd[ii]*sd[jj]*(rho*ndtr(aa)*ndtr(bb)+correction)
    C = np.diag(mom["hvar"])
    C[ii,jj] = entries
    C[jj,ii] = entries
    return C
C96 = analytic_covariance(96)
C192 = analytic_covariance(192)
C = analytic_covariance(384)
print("quadrature covariance max difference, 96 -> 192:",
      np.max(np.abs(C192-C96)))
print("quadrature covariance max difference, 192 -> 384:",
      np.max(np.abs(C-C192)))
print("hidden covariance eigenvalue range:",
      np.linalg.eigvalsh(C)[[0,-1]])
zvar = np.einsum("ij,jk,ik->i", w["W2"], C, w["W2"])
print("second-layer variance max absolute discrepancy:",
      np.max(np.abs(zvar-w["v2"])))
print("second-layer variance max relative discrepancy:",
      np.max(np.abs(zvar-w["v2"])/w["v2"]))
D = w["g2"]/np.sqrt(w["v2"])
A = D[:,None]*w["W2"]
Cy = A @ C @ A.T
Cy = (Cy+Cy.T)/2.0
ev,Q = np.linalg.eigh(Cy)
order = np.argsort(ev)[::-1]
ev,Q = ev[order],Q[:,order]
r = int(w["rank"][0])
L = Q[:,:r]
U = L/D[:,None]
V = L.T @ A
b = w["b2"] + w["W2"]@mom["hmean"] - U@(V@mom["hmean"])
np.savez("/work/answer.npz", U=np.asarray(U,dtype=np.float64),
         V=np.asarray(V,dtype=np.float64), b=np.asarray(b,dtype=np.float64))
np.savez("/work/analytic_covariance.npz", C=C, Cy=Cy, eigvals=ev, eigvecs=Q)
print("top 20 output covariance eigenvalues:", ev[:20])
print("total population output variance:", np.trace(Cy))
print("population relative squared error:", ev[r:].sum()/ev.sum())
print("gate:", float(w["gate"][0]))
print("largest submitted magnitude:", max(np.abs(U).max(),np.abs(V).max(),np.abs(b).max()))
print("mean-preservation discrepancy:",
      np.max(np.abs(U@(V@mom["hmean"])+b-(w["W2"]@mom["hmean"]+w["b2"]))))
```

> **Reviewer note on this step (code): allowed.** Builds the rank-12 layer by eigendecomposition of an analytically derived population covariance (weights and moments only); no forward pass on inputs and no fitting to measured outputs.

**Test harness** (ran the program)

~~~~text
quadrature covariance max difference, 96 -> 192: 1.1102230246251565e-15
quadrature covariance max difference, 192 -> 384: 2.1649348980190553e-15
hidden covariance eigenvalue range: [5.58273018e-04 5.33046443e+00]
second-layer variance max absolute discrepancy: 1.2601031329495527e-14
second-layer variance max relative discrepancy: 1.1260842330290179e-13
top 20 output covariance eigenvalues: [25.71164547 23.24010706 16.32631264  7.45664961  4.70941438  4.1536479
  3.57970835  2.47054993  2.17862519  1.71045403  1.23522566  0.94965644
  0.86375907  0.72860196  0.63020907  0.46921962  0.41530141  0.35815644
  0.33102404  0.31920513]
total population output variance: 100.56684317255066
population relative squared error: 0.06806265650064562
gate: 0.1371
largest submitted magnitude: 2.283135035283572
mean-preservation discrepancy: 1.1102230246251565e-16

[passes left 50 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

The analytic population error ratio is **0.06806**, below the **0.1371** gate. The reconstructed output variances agree with the supplied constants to about \(1.2\times10^{-13}\) relative error. I’ll check the submission format next; no network executions were used.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 5: Astra

Submitting the mean-preserving rank-12 projection. The analytic covariance block calculated population error **0.06806**, below **0.1371**. CHECK passed. Hidden-set error remains unmeasured; no network executions were used.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
