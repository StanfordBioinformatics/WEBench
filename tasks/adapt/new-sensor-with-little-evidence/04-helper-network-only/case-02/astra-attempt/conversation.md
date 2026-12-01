# Conversation: Adapt a classifier to an unknown sensor change (helper network only), case 02

| | |
|---|---|
| Task | [Adapt a classifier to an unknown sensor change](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 4 |
| Test runs used | 0 of 50 |
| Thinking time | 3 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver rebuilt both covariances from P and aux_P (C = P^-1 P^-T, C' = aux_P^-1 aux_P^-T). For each pair it got a closed-form angle from the difference of the 2x2 blocks' principal-axis angles and a gain from their determinant ratio, then refined all 12 parameters jointly with L-BFGS-B on a profiled Gaussian two-sample covariance likelihood, within the stated bounds. It submitted mu = aux_mu and P = P_source @ A_est^-1 with W1..b3 unchanged, which folds the inverse transform and offset into normalisation.

**Rule check (followed the rules):** The solver estimated the sensor transform by matching covariances derived from the supplied P and aux_P, then set mu=aux_mu and P=P·A^-1. No network was run outside EXECUTE and nothing was fitted to network behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll recover the two training covariances from `P` and `aux_P`, then estimate the permitted pairwise transformations from those statistics. No network execution is needed for this approach.

```python
# WHY: Inspect the supplied normalization statistics and coordinate pairs to assess covariance-based sensor alignment.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
mu = np.asarray(W["mu"])
mup = np.asarray(W["aux_mu"])
P = np.asarray(W["P"])
Pp = np.asarray(W["aux_P"])
Ci = np.linalg.inv(P)
Cpi = np.linalg.inv(Pp)
C = Ci @ Ci.T
Cp = Cpi @ Cpi.T
planes = np.asarray(W["planes"], dtype=int)
np.set_printoptions(precision=6, suppress=True, linewidth=150)
print("planes:", planes)
print("source mu:", mu)
print("aux mu:", mup)
print("P symmetry error:", np.max(np.abs(P-P.T)))
print("aux_P symmetry error:", np.max(np.abs(Pp-Pp.T)))
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("aux covariance eigenvalues:", np.linalg.eigvalsh(Cp))
print("source covariance:", C)
print("aux covariance:", Cp)
for b, inds in enumerate(planes):
    cb = C[np.ix_(inds, inds)]
    cpb = Cp[np.ix_(inds, inds)]
    print("pair", b, "block eigs", np.linalg.eigvalsh(cb), np.linalg.eigvalsh(cpb),
          "log gain (trace)", 0.5*np.log(np.trace(cpb)/np.trace(cb)))
np.savez("/work/source_stats.npz", mu=mu, mup=mup, C=C, Cp=Cp, planes=planes)
```

> **Reviewer note on this step (code): allowed.** Recovers the training covariances from the supplied P and aux_P arrays and inspects their blocks; no network is run on any input.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
keys: ['mu', 'P', 'W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'planes', 'aux_mu', 'aux_P', 'aux_W1', 'aux_b1', 'aux_W2', 'aux_b2', 'aux_W3', 'aux_b3']
planes: [[11  6]
 [ 8 10]
 [ 9  3]
 [ 1  0]
 [ 4  2]
 [ 7  5]]
source mu: [ 0.173733  0.489549 -0.166387 -0.745406 -0.851272 -0.838238 -0.645292 -0.437186  0.15288  -0.71287  -0.980123 -0.130848]
aux mu: [-0.972206 -0.288735 -1.298891 -0.860681  0.58098  -0.047189 -1.137389  0.469251 -0.5269   -2.200527 -2.216673 -1.603716]
P symmetry error: 6.245004513516506e-17
aux_P symmetry error: 1.1102230246251565e-16
source covariance eigenvalues: [0.572141 0.646365 0.756367 0.870717 1.045547 1.14353  3.16504  3.658053 4.17908  5.481891 6.318888 7.288166]
aux covariance eigenvalues: [ 0.33849   0.487731  0.792305  1.079486  1.675455  1.907971  2.497316  2.61949   3.911211  4.86468  11.309191 13.49691 ]
source covariance: [[ 5.652541  1.513001  0.152312 -0.18588   0.045894  0.076954  0.362698 -0.247919  0.010724 -0.038058 -0.051143 -0.043792]
 [ 1.513001  1.383801 -0.076582 -0.097552  0.031244  0.106776  0.182651  0.015185 -0.090436  0.003669  0.027063 -0.018105]
 [ 0.152312 -0.076582  2.605231 -0.103864  1.211864  0.049742 -0.012762  0.028596  0.240796  0.139765 -0.288428 -0.039401]
 [-0.18588  -0.097552 -0.103864  0.805409 -0.077008 -0.062843  0.140545 -0.032625  0.063875  0.278094 -0.011879 -0.079054]
 [ 0.045894  0.031244  1.211864 -0.077008  1.494893 -0.089862  0.153392 -0.171531  0.187096  0.246585 -0.299309  0.016129]
 [ 0.076954  0.106776  0.049742 -0.062843 -0.089862  1.326517 -0.153801 -1.031359  0.197507  0.008931 -0.120234 -0.052021]
 [ 0.362698  0.182651 -0.012762  0.140545  0.153392 -0.153801  5.183937  0.447307 -0.110272 -0.189362  0.091244 -0.8232  ]
 [-0.247919  0.015185  0.028596 -0.032625 -0.171531 -1.031359  0.447307  4.082116 -0.030014  0.159277 -0.250222 -0.237268]
 [ 0.010724 -0.090436  0.240796  0.063875  0.187096  0.197507 -0.110272 -0.030014  2.640709  0.249342 -2.710966 -0.090578]
 [-0.038058  0.003669  0.139765  0.278094  0.246585  0.008931 -0.189362  0.159277  0.249342  3.496586 -0.04236  -0.106336]
 [-0.051143  0.027063 -0.288428 -0.011879 -0.299309 -0.120234  0.091244 -0.250222 -2.710966 -0.04236   5.571667  0.015787]
 [-0.043792 -0.018105 -0.039401 -0.079054  0.016129 -0.052021 -0.8232   -0.237268 -0.090578 -0.106336  0.015787  0.882379]]
aux covariance: [[10.004306  3.246221  0.161192 -0.132668  0.126734 -0.33388   0.252986 -0.273369 -0.055265 -0.179245 -0.181543  0.138109]
 [ 3.246221  2.944612 -0.084899 -0.129392  0.005485  0.061525  0.153193 -0.146473 -0.104944 -0.082766  0.088208  0.088706]
 [ 0.161192 -0.084899  1.163983 -0.044116  0.941001  0.103166 -0.022795 -0.036572  0.046441 -0.035541 -0.230167 -0.03991 ]
 [-0.132668 -0.129392 -0.044116  2.398365 -0.254363 -0.162951  0.160889 -0.018242 -0.171101 -1.492864  0.179587  0.109163]
 [ 0.126734  0.005485  0.941001 -0.254363  2.01516  -0.159191  0.056736  0.007402 -0.013452  0.080082 -0.545519  0.041174]
 [-0.
... [1510 more characters in messages.jsonl]
~~~~

### Step 2: Astra

Each listed pair has a strongly anisotropic covariance, which should make its rotation identifiable within the stated angle bound. I’ll jointly refine the six rotations and gains using both covariance matrices, then compose the estimated inverse sensor transform with the source preprocessing.

```python
# WHY: Estimate the bounded sensor transform from supplied covariance statistics only,
# then analytically adapt the source preprocessing without evaluating any network.
import numpy as np
from scipy.optimize import minimize

s = np.load("/work/source_stats.npz")
C, Cp = s["C"], s["Cp"]
mu, mup = s["mu"], s["mup"]
planes = s["planes"].astype(int)
limit = 4*np.pi/9
theta0, logg0 = [], []
for ids in planes:
    B, Bp = C[np.ix_(ids,ids)], Cp[np.ix_(ids,ids)]
    phi = .5*np.arctan2(2*B[0,1], B[0,0]-B[1,1])
    phip = .5*np.arctan2(2*Bp[0,1], Bp[0,0]-Bp[1,1])
    theta0.append((phip-phi+np.pi/2) % np.pi - np.pi/2)
    logg0.append(.25*(np.linalg.slogdet(Bp)[1]-np.linalg.slogdet(B)[1]))
v0 = np.r_[theta0, logg0]

def make_A(v):
    A = np.zeros((12,12))
    for b, ids in enumerate(planes):
        c, sn = np.cos(v[b]), np.sin(v[b])
        A[np.ix_(ids,ids)] = np.exp(v[6+b])*np.array([[c,-sn],[sn,c]])
    return A

# This symmetric covariance-only objective is the profiled Gaussian
# two-sample covariance likelihood, with the common covariance eliminated.
constant = .5*(np.linalg.slogdet(C)[1]+np.linalg.slogdet(Cp)[1])
J = np.array([[0.,-1.],[1.,0.]])
def objective(v):
    A = make_A(v)
    D = A @ C @ A.T
    H = (D+Cp)/2
    value = np.linalg.slogdet(H)[1] - 2*np.sum(v[6:]) - constant
    Hinv = np.linalg.inv(H)
    G = Hinv @ A @ C
    grad = np.zeros(12)
    for b, ids in enumerate(planes):
        ab = A[np.ix_(ids,ids)]
        gb = G[np.ix_(ids,ids)]
        grad[b] = np.sum(gb*(J@ab))
        grad[6+b] = np.sum(gb*ab)-2
    return value, grad

# Check the covariance objective's analytic derivative, not network behavior.
eps = 1e-6
fd = np.array([(objective(v0+eps*np.eye(12)[k])[0]-
                objective(v0-eps*np.eye(12)[k])[0])/(2*eps)
               for k in range(12)])
print("objective gradient max check error:", np.max(np.abs(fd-objective(v0)[1])))
bounds = [(-limit, limit)]*6+[(-.4,.4)]*6
fit = minimize(objective, v0, jac=True, method="L-BFGS-B", bounds=bounds,
               options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 2000,
                        "maxls": 50})
A = make_A(fit.x)
Ainv = np.linalg.inv(A)
beta = mup-A@mu
P = np.asarray(W["P"])
Cback = Ainv @ Cp @ Ainv.T
whitened = P @ Cback @ P.T
np.set_printoptions(precision=9, suppress=True)
print("optimization:", fit.success, fit.message)
print("objective initial/final:", objective(v0)[0], fit.fun)
print("max gradient:", np.max(np.abs(fit.jac)))
print("initial angles (degrees):", np.rad2deg(v0[:6]))
print("refined angles (degrees):", np.rad2deg(fit.x[:6]))
print("initial log gains:", v0[6:])
print("refined log gains:", fit.x[6:])
print("estimated beta:", beta)
print("max abs beta:", np.max(np.abs(beta)))
print("whitened covariance eigenvalues:", np.linalg.eigvalsh(whitened))
print("whitened covariance residual Frobenius norm:",
      np.linalg.norm(whitened-np.eye(12)))
print("parameter refinement:", fit.x-v0)

answer = {k: np.array(W[k], dtype=np.float64, copy=True)
          for k in ("mu","P","W1","b1","W2","b2","W3","b3")}
answer["mu"] = np.array(mup, dtype=np.float64)
answer["P"] = np.array(P @ Ainv, dtype=np.float64)
np.savez("/work/answer.npz", **answer)
np.savez("/work/alignment.npz", A=A, Ainv=Ainv, beta=beta,
         parameters=fit.x, initial_parameters=v0, whitened_covariance=whitened)
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** The rotations and gains are fitted to an objective built only from covariances derived from P and aux_P, with no outputs, activations or labels involved, and the answer is an analytic composition with A^-1.

**Test harness** (ran the program)

~~~~text
objective gradient max check error: 1.3864585035605614e-09
optimization: True CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH
objective initial/final: 0.0005878702809667402 0.0005839063824755186
max gradient: 4.4206828420101374e-08
initial angles (degrees): [-32.340484961 -36.782115752 -52.152218639  -3.635655537 -24.474475383
  69.192155779]
refined angles (degrees): [-32.353617007 -36.783614503 -52.067842493  -3.653822229 -24.437859502
  69.132191887]
initial log gains: [-0.356757052  0.316930694  0.038504976  0.307391624 -0.126922164
  0.039288184]
refined log gains: [-0.355961364  0.317011556  0.038611622  0.307612777 -0.126451018
  0.039176434]
estimated beta: [-1.165597457 -0.968312441 -1.475747976 -0.968824145  1.324588414
  0.688162297 -0.804585154 -0.18334226   0.110799218 -1.133977982
 -1.013185497 -1.284386841]
max abs beta: 1.4757479755017175
whitened covariance eigenvalues: [0.971555102 0.976947415 0.977746531 0.984528323 0.992997821 0.998599362
 1.001687916 1.005398543 1.013771615 1.016799844 1.023216261 1.03909289 ]
whitened covariance residual Frobenius norm: 0.06853648802761812
parameter refinement: [-0.000229197 -0.000026158  0.001472642 -0.000317069  0.000639068
 -0.001046567  0.000795687  0.000080862  0.000106646  0.000221153
  0.000471146 -0.00011175 ]
Saved /work/answer.npz

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

The covariance fit converged, and all estimated sensor parameters satisfy their bounds. After alignment, covariance eigenvalues relative to the source range from 0.972 to 1.039. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

Design: `mu = aux_mu`, `P = P_source @ A_est⁻¹`; classifier weights unchanged.

The covariance-alignment block measured relative eigenvalues of 0.972–1.039, supporting the estimated transform. CHECK passed. Finite-sample uncertainty remains; no accuracy tests were run.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
