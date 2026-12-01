# Conversation: Shrink a layer using its stored statistics (117 hidden units), case 04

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

**What Astra did:** The solver recovered mu and Sigma by linear least squares on the first-layer moment equations (m1 = W1 mu + b1, v1 = diag(W1 Sigma W1^T)). It computed exact rectified-Gaussian first and second moments of h (bivariate ReLU moments via quadrature) to get the hidden covariance, then the normalized output covariance S = D W2 C W2^T D. It kept the top-12 eigenvectors Q, set U = Q/d and V = Q^T D W2, and used a mean-preserving bias b = b2 + (W2 - UV) E[h].

**Rule check (followed the rules):** The solver recovered the input law from the supplied moment constants and built the rank-12 layer from analytic covariances and an eigendecomposition. It ran no network outside EXECUTE and fitted nothing to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll recover the Gaussian law from the first-layer normalization moments, then compute analytic activation covariances and a rank-12 approximation. No sampled activations or network evaluations are needed.

```python
# WHY: Inspect supplied weights and recover Gaussian parameters from population-moment equations.
import numpy as np
from pathlib import Path

print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})

A = np.asarray(W["W1"])
mu, _, _, sv_mu = np.linalg.lstsq(A, W["m1"] - W["b1"], rcond=None)
pairs = [(i,j) for i in range(12) for j in range(i,12)]
T = np.column_stack([A[:,i]*A[:,j]*(1 if i == j else 2) for i,j in pairs])
s, _, rk, sv = np.linalg.lstsq(T, W["v1"], rcond=None)
Sigma = np.zeros((12,12))
for val,(i,j) in zip(s,pairs):
    Sigma[i,j] = Sigma[j,i] = val
print("moment design rank/condition:", rk, sv[0]/sv[-1])
print("mean relative residual:", np.linalg.norm(A@mu + W["b1"]-W["m1"])/np.linalg.norm(W["m1"]))
print("variance relative residual:", np.linalg.norm(T@s-W["v1"])/np.linalg.norm(W["v1"]))
print("Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
print("g2 zeros:", np.sum(W["g2"] == 0))
np.savez("/work/law.npz", mu=mu, Sigma=Sigma)
```


The calculation uses only supplied weights and population-moment equations.

> **Reviewer note on this step (code): allowed.** It solves for mu and Sigma from the supplied constants m1 and v1, which are weight tensors and not network behavior, so no forward pass is run and nothing is fitted to outputs.

**Test harness** (ran the program)

~~~~text
keys: ['W1', 'b1', 'm1', 'v1', 'g1', 'be1', 'W2', 'b2', 'm2', 'v2', 'g2', 'be2', 'rank', 'gate']
W1 (117, 12) float64 min/max -1.5503669655723444 1.8187161429140777
b1 (117,) float64 min/max -2.2472912743012095 2.78808558937693
m1 (117,) float64 min/max -4.326576476897486 3.951447917141232
v1 (117,) float64 min/max 0.0011839723030811842 7.353884721890482
g1 (117,) float64 min/max 0.6044681889073923 1.3976343263832411
be1 (117,) float64 min/max -2.062825421429942 0.9495534925129935
W2 (96, 117) float64 min/max -0.5197776250943293 0.5004432604107636
b2 (96,) float64 min/max -1.2776785291240453 0.9237240707417662
m2 (96,) float64 min/max -2.3929232966289864 1.836299082652197
v2 (96,) float64 min/max 0.04078059720973353 1.254814359899177
g2 (96,) float64 min/max 0.6017489979631986 1.3984561367391275
be2 (96,) float64 min/max -0.9947021238440847 1.1766221716113354
rank (1,) float64 min/max 12.0 12.0
gate (1,) float64 min/max 0.09355 0.09355
moment design rank/condition: 78 29.985265426640403
mean relative residual: 6.760846775145463e-16
variance relative residual: 1.793727998735677e-15
Sigma eigenvalues: [3.02167061e-03 3.32937572e-03 3.40241992e-03 3.51081251e-03
 4.98249553e-03 5.85246652e-03 6.41410616e-03 1.22383383e-02
 2.00190434e-02 1.96784600e+00 2.53059421e+00 3.36118990e+00]
g2 zeros: 0

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The moment equations identify a positive-definite covariance, with residuals below \(2\times10^{-15}\). I’ll now compute exact Gaussian ReLU moments and retain the 12 leading directions of the normalized output covariance—the optimal rank-12 projection for population squared error.

```python
# WHY: Compute analytic Gaussian ReLU moments, then construct the population-optimal
# rank-12 output projection using only weights and recovered distribution moments.
import numpy as np
from scipy.special import ndtr
from scipy.integrate import quad

w = np.load("/work/source_weights.npz")
law = np.load("/work/law.npz")
mu, Sigma = law["mu"], law["Sigma"]
W1, W2 = w["W1"], w["W2"]
scale1 = w["g1"] / np.sqrt(w["v1"])
pre_mean = scale1 * (W1 @ mu + w["b1"] - w["m1"]) + w["be1"]
pre_cov = scale1[:,None] * (W1 @ Sigma @ W1.T) * scale1[None,:]
std = np.sqrt(np.diag(pre_cov))
t = pre_mean/std
rho = np.clip(pre_cov / std[:,None] / std[None,:], -1., 1.)
phi = np.exp(-t*t/2)/np.sqrt(2*np.pi)
Phi = ndtr(t)
hm = std * (phi + t*Phi)
H2 = np.empty((117,117))
np.fill_diagonal(H2, std**2 * ((1+t*t)*Phi + t*phi))
max_quad_error = 0.
for i in range(117):
    for j in range(i):
        r = float(rho[i,j])
        a, b = float(t[i]), float(t[j])
        upper = np.arcsin(r)
        def integrand(theta):
            c = np.cos(theta)
            return np.exp(-0.5*(b*b + ((a-b*np.sin(theta))/c)**2))/(2*np.pi)
        integral, err = quad(integrand, 0., upper, epsabs=2e-14, epsrel=2e-13, limit=200)
        max_quad_error = max(max_quad_error, err)
        P = np.clip(Phi[i]*Phi[j] + integral,
                    max(0., Phi[i]+Phi[j]-1.), min(Phi[i],Phi[j]))
        q = np.sqrt(max(0., 1-r*r))
        if q > 1e-12:
            pa = ndtr((a-r*b)/q)
            pb = ndtr((b-r*a)/q)
            edge = q/(2*np.pi)*np.exp(-0.5*(b*b+((a-r*b)/q)**2))
            moment = (r+a*b)*P + a*phi[j]*pa + b*phi[i]*pb + edge
        elif r > 0:
            lower = max(-a,-b)
            prob = ndtr(-lower)
            dens = np.exp(-lower*lower/2)/np.sqrt(2*np.pi)
            moment = (1+a*b)*prob + (lower+a+b)*dens
        else:
            lo, hi = -a, b
            if lo >= hi:
                moment = 0.
            else:
                plo, phi_hi = ndtr(lo), ndtr(hi)
                flo = np.exp(-lo*lo/2)/np.sqrt(2*np.pi)
                fhi = np.exp(-hi*hi/2)/np.sqrt(2*np.pi)
                moment = (a*b-1)*(phi_hi-plo) + (b-a)*(flo-fhi) - lo*flo + hi*fhi
        H2[i,j] = H2[j,i] = std[i]*std[j]*moment
C = H2 - np.outer(hm,hm)
C = (C+C.T)/2
m2_calc = W2@hm + w["b2"]
z2_cov = W2 @ C @ W2.T
d = w["g2"]/np.sqrt(w["v2"])
S = d[:,None]*z2_cov*d[None,:]
S = (S+S.T)/2
eig, Qall = np.linalg.eigh(S)
r = int(w["rank"][0])
Q = Qall[:,-r:]
U = Q/d[:,None]
V = Q.T@(d[:,None]*W2)
bias = w["b2"] + (W2-U@V)@hm
np.savez("/work/answer.npz", U=U, V=V, b=bias)
np.savez("/work/analytic_moments.npz", hm=hm, C=C, S=S, eig=eig,
         rho=rho, pre_mean=pre_mean, pre_std=std)
print("largest off-diagonal |correlation|:", np.max(np.abs(rho-np.eye(117))))
print("maximum quadrature error estimate:", max_quad_error)
print("hidden covariance smallest eigenvalues:", np.linalg.eigvalsh(C)[:8])
print("m2 consistency absolute/relative:", np.max(np.abs(m2_calc-w["m2"])),
      np.linalg.norm(m2_calc-w["m2"])/np.linalg.norm(w["m2"]))
print("v2 consistency absolute/relative:", np.max(np.abs(np.diag(z2_cov)-w["v2"])),
      np.linalg.norm(np.diag(z2_cov)-w["v2"])/np.linalg.norm(w["v2"]))
print("output total population variance:", np.trace(S))
print("sum g2^2:", np.sum(w["g2"]**2))
print("largest 20 covariance eigenvalues:", eig[::-1][:20])
print("optimal population relative squared error:", eig[:-r].sum()/eig.sum())
print("gate:", w["gate"][0])
print("candidate max absolute entries:", {k: float(np.max(np.abs(a))) for k,a in
      [("U",U),("V",V),("b",bias)]})
```

> **Reviewer note on this step (code): allowed.** It computes closed-form Gaussian ReLU moments from weights and weight-derived distribution statistics, then takes a rank-12 eigenprojection, with no network evaluated at any concrete input and no fit to behavior.

> **Reviewer note on this step (text): allowed.** This is a population-level analytic error estimate from the eigenvalues, not an output computed for any input.

**Test harness** (ran the program)

~~~~text
largest off-diagonal |correlation|: 0.9999764786143985
maximum quadrature error estimate: 3.122461864668989e-14
hidden covariance smallest eigenvalues: [0.00027346 0.00035882 0.000386   0.00040524 0.00044777 0.00047048
 0.00057177 0.00057649]
m2 consistency absolute/relative: 1.6653345369377348e-15 9.402008597558915e-16
v2 consistency absolute/relative: 5.329070518200751e-15 3.8775921538969385e-15
output total population variance: 102.53717637781205
sum g2^2: 102.53717637781199
largest 20 covariance eigenvalues: [33.24830781 23.22272206 14.6829599   8.50514297  4.66348227  4.10348826
  2.8601955   2.80615514  1.56953245  0.81247126  0.67592131  0.55444353
  0.5323604   0.46918255  0.39259948  0.35294878  0.32197958  0.2440718
  0.20419908  0.19280185]
optimal population relative squared error: 0.04712782316434614
gate: 0.09355
candidate max absolute entries: {'U': 0.16879466864393958, 'V': 1.764105784288383, 'b': 1.3224086184109594}

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

The analytic moment block gives population relative squared error **0.04713**, below the **0.09355** gate, and reproduces the supplied second-layer moments to numerical precision. The fixed hidden set remains untested.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

Design: rank-12 normalized-output covariance projection with mean-preserving bias. The analytic moment block calculated population error **0.04713 < 0.09355**. CHECK passed. No EXECUTE tests were run; the fixed hidden-set error remains unknown.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
