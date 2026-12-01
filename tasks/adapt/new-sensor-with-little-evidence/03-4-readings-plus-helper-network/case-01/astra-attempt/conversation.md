# Conversation: Adapt a classifier to an unknown sensor change (4 readings plus helper network), case 01

| | |
|---|---|
| Task | [Adapt a classifier to an unknown sensor change](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 0 of 50 |
| Thinking time | 5 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver rebuilt the source covariance C and the new-sensor covariance D from P and aux_P, then estimated per-plane rotation angles and gains. It seeded these from the principal-axis angle difference and log-det ratio of each 2x2 block, then refined all 12 parameters jointly with bounded L-BFGS-B on a covariance divergence (logdet of the average minus the mean logdets) between A C A^T and D. It submitted mu = aux_mu, P = P_src A^-1 and left all classifier weights unchanged.

**Rule check (followed the rules):** The solver estimated the sensor transform by aligning the covariance matrices implied by P and aux_P, then folded its inverse into the normalizer using aux_mu. It ran no network and fitted nothing to network behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use the two stored covariance normalizers to estimate the six rotation/gain blocks, then incorporate their inverse into the source network. This uses weight statistics only, without running either network.

```python
# WHY: Inspect the normalization-derived covariances and coordinate pairs to assess structured sensor alignment.
import numpy as np
from pathlib import Path
np.set_printoptions(precision=5, suppress=True, linewidth=160)
keys = ["mu","P","W1","b1","W2","b2","W3","b3","planes","deploy_x",
        "aux_mu","aux_P","aux_W1","aux_b1","aux_W2","aux_b2","aux_W3","aux_b3"]
np.savez("/work/evidence.npz", **{k: np.asarray(W[k]) for k in keys})
P = np.asarray(W["P"])
Q = np.asarray(W["aux_P"])
Pinv = np.linalg.inv(P)
Qinv = np.linalg.inv(Q)
C = Pinv @ Pinv.T
D = Qinv @ Qinv.T
planes = np.asarray(W["planes"]).astype(int)
print("Planes:\n", planes)
print("Source mean:", W["mu"])
print("Auxiliary mean:", W["aux_mu"])
print("Source covariance:\n", C)
print("Auxiliary covariance:\n", D)
print("Source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("Auxiliary covariance eigenvalues:", np.linalg.eigvalsh(D))
for b, ij in enumerate(planes):
    cb = C[np.ix_(ij,ij)]
    db = D[np.ix_(ij,ij)]
    print("Block",b, "source eigenvalues", np.linalg.eigvalsh(cb),
          "target eigenvalues",np.linalg.eigvalsh(db),
          "trace-ratio gain",np.sqrt(np.trace(db)/np.trace(cb)))
np.savez("/work/moments.npz", C=C, D=D, planes=planes)
```


I’ll estimate the sensor transformation from the two stored covariance normalizers, without running either network.

```python
# WHY: Inspect normalization-derived covariances to assess structured sensor alignment.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=160)
keys = ["mu","P","W1","b1","W2","b2","W3","b3","planes","deploy_x",
        "aux_mu","aux_P","aux_W1","aux_b1","aux_W2","aux_b2","aux_W3","aux_b3"]
np.savez("/work/evidence.npz", **{k: np.asarray(W[k]) for k in keys})
Pinv = np.linalg.inv(W["P"])
Qinv = np.linalg.inv(W["aux_P"])
C = Pinv @ Pinv.T
D = Qinv @ Qinv.T
planes = np.asarray(W["planes"]).astype(int)
print("Planes:\n", planes)
print("Source mean:", W["mu"])
print("Auxiliary mean:", W["aux_mu"])
print("Source covariance:\n", C)
print("Auxiliary covariance:\n", D)
print("Source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("Auxiliary covariance eigenvalues:", np.linalg.eigvalsh(D))
for b, ij in enumerate(planes):
    cb = C[np.ix_(ij,ij)]
    db = D[np.ix_(ij,ij)]
    print("Block", b, "source eigenvalues", np.linalg.eigvalsh(cb),
          "target eigenvalues", np.linalg.eigvalsh(db),
          "trace-ratio gain", np.sqrt(np.trace(db)/np.trace(cb)))
np.savez("/work/moments.npz", C=C, D=D, planes=planes)
```

> **Reviewer note on this step (code): allowed.** These two blocks were not run, and both only compute covariances from the normalizer weights.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the two normalization-derived covariances to estimate the sensor transformation, without running either network.

```python
# WHY: Inspect normalization-derived covariances to assess structured sensor alignment.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=160)
keys = ["mu","P","W1","b1","W2","b2","W3","b3","planes","deploy_x",
        "aux_mu","aux_P","aux_W1","aux_b1","aux_W2","aux_b2","aux_W3","aux_b3"]
np.savez("/work/evidence.npz", **{k: np.asarray(W[k]) for k in keys})
Pinv = np.linalg.inv(W["P"])
Qinv = np.linalg.inv(W["aux_P"])
C = Pinv @ Pinv.T
D = Qinv @ Qinv.T
planes = np.asarray(W["planes"]).astype(int)
print("Planes:\n", planes)
print("Source mean:", W["mu"])
print("Auxiliary mean:", W["aux_mu"])
print("Source covariance:\n", C)
print("Auxiliary covariance:\n", D)
print("Source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("Auxiliary covariance eigenvalues:", np.linalg.eigvalsh(D))
for b, ij in enumerate(planes):
    cb = C[np.ix_(ij,ij)]
    db = D[np.ix_(ij,ij)]
    print("Block", b, "source eigenvalues", np.linalg.eigvalsh(cb),
          "target eigenvalues", np.linalg.eigvalsh(db),
          "trace-ratio gain", np.sqrt(np.trace(db)/np.trace(cb)))
np.savez("/work/moments.npz", C=C, D=D, planes=planes)
```

> **Reviewer note on this step (code): allowed.** It derives covariances and eigenvalues from P and aux_P only, with no forward pass.

**Test harness** (ran the program)

~~~~text
Planes:
 [[ 2  1]
 [ 8  0]
 [ 3 11]
 [ 6  9]
 [ 7  5]
 [ 4 10]]
Source mean: [-0.53198 -0.65382 -0.66286 -0.38305 -0.49343 -0.78603  0.81042  0.44331  0.40932  0.57581  0.62931 -0.03191]
Auxiliary mean: [ 0.12367  0.71293 -2.07418 -1.73709 -0.13849  0.9716   0.15677  0.8125  -0.03786 -1.69395 -0.67363 -0.86926]
Source covariance:
 [[ 1.538    0.15488 -0.12648  0.0021  -0.19028 -0.11325  0.11673 -0.2262   1.42133  0.21369 -0.0163  -0.06226]
 [ 0.15488  1.16945 -0.21542  0.22277  0.12178 -0.01091 -0.22481  0.20646  0.07886 -0.20539  0.02748  0.14411]
 [-0.12648 -0.21542  6.35356  0.23196 -0.0126   0.03007 -0.03099 -0.16041  0.02588 -0.07608  0.07151 -0.01029]
 [ 0.0021   0.22277  0.23196  3.04553  0.19104 -0.08205  0.29411  0.03713  0.18838  0.09017  0.00719  2.1391 ]
 [-0.19028  0.12178 -0.0126   0.19104  4.10492 -0.14062 -0.16435 -0.2074  -0.28044  0.09478  2.29483 -0.0495 ]
 [-0.11325 -0.01091  0.03007 -0.08205 -0.14062  1.15111  0.07712  1.00356 -0.03448  0.05081 -0.04106 -0.00107]
 [ 0.11673 -0.22481 -0.03099  0.29411 -0.16435  0.07712  4.44397 -0.3812   0.29159  3.43169  0.18155  0.16416]
 [-0.2262   0.20646 -0.16041  0.03713 -0.2074   1.00356 -0.3812   3.31023 -0.02692 -0.14715 -0.05252  0.41355]
 [ 1.42133  0.07886  0.02588  0.18838 -0.28044 -0.03448  0.29159 -0.02692  4.13388  0.37754  0.13651  0.09843]
 [ 0.21369 -0.20539 -0.07608  0.09017  0.09478  0.05081  3.43169 -0.14715  0.37754  4.54684  0.36243 -0.02139]
 [-0.0163   0.02748  0.07151  0.00719  2.29483 -0.04106  0.18155 -0.05252  0.13651  0.36243  2.50702 -0.1598 ]
 [-0.06226  0.14411 -0.01029  2.1391  -0.0495  -0.00107  0.16416  0.41355  0.09843 -0.02139 -0.1598   3.48103]]
Auxiliary covariance:
 [[ 2.25065  0.10417  0.09669  0.03745 -0.19552 -0.18039  0.48649 -0.01396  1.11649  0.11991  0.10033 -0.07848]
 [ 0.10417  5.26975 -0.69984 -0.10042  0.07035  0.11648  0.14194  0.09963 -0.06479  0.08202 -0.06929  0.18059]
 [ 0.09669 -0.69984  1.07701  0.25167  0.10604  0.11134 -0.46324  0.06176  0.00187  0.03068  0.00842 -0.15003]
 [ 0.03745 -0.10042  0.25167  6.52817  0.00625  0.29542  0.27851  0.19245  0.1652  -0.32792 -0.17792 -0.96289]
 [-0.19552  0.07035  0.10604  0.00625  4.80068 -0.20271  0.04698  0.06028 -0.07232  0.30889  1.71249 -0.18425]
 [-0.18039  0.11648  0.11134  0.29542 -0.20271  2.58619 -0.32904  0.2529   0.04769  0.17098 -0.01549  0.19483]
 [ 0.48649  0.14194 -0.46324  0.27851  0.04698 -0.32904 16.58533 -0.30493  0.31402 -0.05183  0.57782 -0.27774]
 [-0.01396  0.09963  0.06176  0.19245  0.06028  0.2529  -0.30493  0.55389  0.00334  0.11725  0.00977  0.02212]
 [ 1.11649 -0.06479  0.00187  0.1652  -0.07232  0.04769  0.31402  0.00334  1.30134  0.0207   0.11074 -0.06853]
 [ 0.11991  0.08202  0.03068 -0.32792  0.30889  0.17098 -0.05183  0.11725  0.0207   2.20062  0.10956  0.08802]
 [ 0.10033 -0.06929  0.00842 -0.17792  1.71249 -0.01549  0.57782  0.00977  0.11074  0.10956  1.59001 -0.0291 ]
 [-0.07848  0.18059 -0.15003 -0.96289 -0.18425  0.19483 -0.27774  0.02212 -0.06853  0.0880
... [1081 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Each coordinate pair has a strongly anisotropic covariance, making its rotation identifiable within the stated angle range. I’ll refine all six blocks jointly using a covariance-only objective, then retain the classifier weights unchanged.

```python
# WHY: Estimate the allowed sensor transform using only stored covariance weights, then analytically invert it in the input normalization.
import numpy as np
from scipy.optimize import minimize

w = np.load("/work/evidence.npz")
m = np.load("/work/moments.npz")
C, D, planes = m["C"], m["D"], m["planes"]
angle_bound = 4*np.pi/9
bounds = [(-angle_bound, angle_bound)]*6 + [(-0.4, 0.4)]*6
logdet_D = np.linalg.slogdet(D)[1]

def transform(v):
    A = np.zeros((12,12))
    for b, ij in enumerate(planes):
        t, g = v[b], np.exp(v[6+b])
        c, s = np.cos(t), np.sin(t)
        A[np.ix_(ij,ij)] = g*np.array([[c,-s],[s,c]])
    return A

def objective(v):
    A = transform(v)
    E = A @ C @ A.T
    M = (E + D)/2
    f = (np.linalg.slogdet(M)[1]
         - 0.5*np.linalg.slogdet(E)[1] - 0.5*logdet_D)
    GA = (np.linalg.inv(M) - np.linalg.inv(E)) @ A @ C
    grad = np.empty(12)
    for b, ij in enumerate(planes):
        t, g = v[b], np.exp(v[6+b])
        c, s = np.cos(t), np.sin(t)
        dtheta = g*np.array([[-s,-c],[c,-s]])
        block_grad = GA[np.ix_(ij,ij)]
        grad[b] = np.sum(block_grad*dtheta)
        grad[6+b] = np.sum(block_grad*A[np.ix_(ij,ij)])
    return f, grad

v0 = np.zeros(12)
for b, ij in enumerate(planes):
    cb, db = C[np.ix_(ij,ij)], D[np.ix_(ij,ij)]
    phi_c = 0.5*np.arctan2(2*cb[0,1], cb[0,0]-cb[1,1])
    phi_d = 0.5*np.arctan2(2*db[0,1], db[0,0]-db[1,1])
    t = (phi_d-phi_c+np.pi/2) % np.pi - np.pi/2
    v0[b] = np.clip(t, -angle_bound, angle_bound)
    v0[6+b] = np.clip(0.25*(np.linalg.slogdet(db)[1]
                                -np.linalg.slogdet(cb)[1]), -0.4, 0.4)

result = minimize(objective, v0, jac=True, method="L-BFGS-B", bounds=bounds,
                  options={"ftol":1e-15, "gtol":1e-10, "maxiter":1000, "maxls":50})
v = result.x
A = transform(v)
Ainv = np.linalg.inv(A)
beta = w["aux_mu"] - A @ w["mu"]
P_new = w["P"] @ Ainv

answer = {k: np.array(w[k], dtype=np.float64)
          for k in ["mu","P","W1","b1","W2","b2","W3","b3"]}
answer["mu"] = np.array(w["aux_mu"], dtype=np.float64)
answer["P"] = np.array(P_new, dtype=np.float64)
for value in answer.values():
    assert np.isfinite(value).all() and np.max(np.abs(value)) <= 1e6
np.savez("/work/answer.npz", **answer)
np.savez("/work/alignment.npz", A=A, Ainv=Ainv, beta=beta,
         parameters=v, initial=v0, objective=np.array(result.fun))

normalized_cov = P_new @ D @ P_new.T
np.set_printoptions(precision=8, suppress=True)
print("Optimization:", result.success, result.message)
print("Initial covariance objective:", objective(v0)[0])
print("Final covariance objective:", result.fun)
print("Gradient norm:", np.linalg.norm(result.jac))
print("Estimated angles (degrees):", np.rad2deg(v[:6]))
print("Estimated gains:", np.exp(v[6:]))
print("Estimated offset:", beta)
print("Largest absolute estimated offset:", np.max(np.abs(beta)))
print("Aligned covariance eigenvalues:", np.linalg.eigvalsh(normalized_cov))
print("Covariance-only discrepancy statistic, 2*n*objective:", 80000*result.fun)
print("Classifier tensors unchanged:",
      all(np.array_equal(answer[k],w[k]) for k in ["W1","b1","W2","b2","W3","b3"]))
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** The transform is chosen by matching covariances computed from the weights (P, aux_P) and the supplied means, with no network outputs or activations involved.

**Test harness** (ran the program)

~~~~text
Optimization: True CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH
Initial covariance objective: 0.0008660536125812968
Final covariance objective: 0.0008627008623562915
Gradient norm: 3.2513278185717704e-10
Estimated angles (degrees): [-78.39772827  32.66208113 -58.47327534 -45.65919032  61.57493145
 -12.02795427]
Estimated gains: [0.9153064  0.78950257 1.10685603 1.44133587 0.83584489 0.98335445]
Estimated offset: [ 0.30285185  0.23896798 -1.36593658 -1.48528375  0.20711534  0.95846525
 -1.25320645  0.0583262  -0.53658925 -1.43860049 -1.37999333 -1.21219491]
Largest absolute estimated offset: 1.4852837530392247
Aligned covariance eigenvalues: [0.95938672 0.96885362 0.97432597 0.98603475 0.99220533 0.99739271
 1.006977   1.01175765 1.01717602 1.01972838 1.02998578 1.0396211 ]
Covariance-only discrepancy statistic, 2*n*objective: 69.01606898850332
Classifier tensors unchanged: True
Saved /work/answer.npz

[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

The covariance-alignment block found a transformation within all stated bounds. Its aligned covariance eigenvalues range from 0.9594 to 1.0396. The saved network uses the inverse transformation and leaves all classifier weights unchanged.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra

Saved `mu = aux_mu` and `P = P_source @ A_est⁻¹`, with classifier weights unchanged. The covariance-alignment block measured eigenvalues 0.9594–1.0396 after alignment, supporting the estimated transform. CHECK passed.

No accuracy tests were run; finite-sample estimation error remains.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
