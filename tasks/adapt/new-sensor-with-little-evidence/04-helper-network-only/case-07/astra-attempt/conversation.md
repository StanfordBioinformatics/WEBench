# Conversation: Adapt a classifier to an unknown sensor change (helper network only), case 07

| | |
|---|---|
| Task | [Adapt a classifier to an unknown sensor change](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 0 of 50 |
| Thinking time | 4 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver rebuilt the source covariance C and the new-sensor covariance C' from P and aux_P. It estimated each pair's angle (from the difference of principal-axis angles) and gain (from the trace ratio), then refined all 12 parameters jointly with L-BFGS-B, from 14 starts, on a symmetric log-det covariance-congruence objective between A C A^T and C'. It set beta = aux_mu - A mu and submitted mu = aux_mu and P = P_src A^-1, leaving every classifier layer unchanged.

**Rule check (followed the rules):** The solver estimated the sensor transform only from the normalization statistics of the two networks and composed its inverse into P and mu. No network was run outside EXECUTE and nothing was fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use the two normalization covariances to estimate the allowed pairwise rotations and gains, then compose the inverse sensor transform into the source network.

```python
# WHY: Inspect the supplied normalization statistics and coordinate pairs; no network is run.
import numpy as np
from pathlib import Path

print("Arrays:", list(W.keys()))
for name in ["mu", "aux_mu", "planes"]:
    print(name, np.asarray(W[name]))
P = np.asarray(W["P"])
Q = np.asarray(W["aux_P"])
C = np.linalg.inv(P) @ np.linalg.inv(P).T
D = np.linalg.inv(Q) @ np.linalg.inv(Q).T
print("Source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("New-sensor covariance eigenvalues:", np.linalg.eigvalsh(D))
print("Source covariance:\n", np.round(C, 4))
print("New-sensor covariance:\n", np.round(D, 4))
np.savez("/work/statistics.npz", C=C, D=D)
```

> **Reviewer note on this step (code): allowed.** Reconstructs covariances from the supplied normalization tensors; no network is run.

**Test harness** (ran the program)

~~~~text
Arrays: ['mu', 'P', 'W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'planes', 'aux_mu', 'aux_P', 'aux_W1', 'aux_b1', 'aux_W2', 'aux_b2', 'aux_W3', 'aux_b3']
mu [ 0.19531924 -0.96164917  0.91304625 -0.46056505 -0.20683138 -0.12315871
  0.32945323  0.762707   -0.77212085 -0.97618748 -0.99340142  0.55425098]
aux_mu [-1.28975188 -1.29537582  1.52730887  1.17082206  1.09598698  1.1638655
  0.5529522  -0.33660119 -1.38722157 -1.63537967 -1.8229294   0.90359228]
planes [[ 8.  5.]
 [10.  7.]
 [ 9.  1.]
 [11.  0.]
 [ 6.  4.]
 [ 3.  2.]]
Source covariance eigenvalues: [0.58644993 0.7232549  0.83974485 0.89569084 1.05965629 1.10699637
 3.63153365 4.88180649 5.46440539 5.78937895 6.8430143  8.72197363]
New-sensor covariance eigenvalues: [ 0.33528952  0.46181574  0.54612677  1.00223928  1.39062241  1.73398824
  2.3346476   2.74829097  3.69353391  7.79103897  9.73207693 10.90964453]
Source covariance:
 [[ 3.6404e+00  5.0200e-02  1.0500e-01  1.0770e-01  4.8600e-02 -1.4630e-01
  -1.0690e-01  9.3000e-03  4.3800e-02 -4.7800e-02  2.2340e-01 -8.0000e-02]
 [ 5.0200e-02  6.1041e+00  3.4280e-01  2.5890e-01  4.8050e-01 -3.5670e-01
   5.7200e-02  2.5880e-01 -3.2280e-01 -3.2550e-01 -6.8200e-02  3.0280e-01]
 [ 1.0500e-01  3.4280e-01  5.7032e+00  8.7320e-01  1.2280e-01 -1.4540e-01
   9.1400e-02  1.5280e-01 -9.9800e-02 -8.2500e-02 -6.2510e-01 -8.8700e-02]
 [ 1.0770e-01  2.5890e-01  8.7320e-01  1.1765e+00 -6.4300e-02 -9.3000e-03
  -4.6000e-03  1.1010e-01  2.0200e-02 -1.4140e-01 -6.8100e-02 -3.2100e-02]
 [ 4.8600e-02  4.8050e-01  1.2280e-01 -6.4300e-02  5.1342e+00 -3.7980e-01
   3.0000e-04 -1.5900e-02 -6.2300e-02  5.0800e-02  3.2970e-01 -1.4800e-02]
 [-1.4630e-01 -3.5670e-01 -1.4540e-01 -9.3000e-03 -3.7980e-01  4.3076e+00
   2.6000e-03  7.5100e-02  2.4532e+00 -1.5300e-02  2.9530e-01 -4.6000e-02]
 [-1.0690e-01  5.7200e-02  9.1400e-02 -4.6000e-03  3.0000e-04  2.6000e-03
   6.9540e-01  8.7000e-03 -9.1000e-03 -1.4310e-01  4.4100e-02  5.8300e-02]
 [ 9.3000e-03  2.5880e-01  1.5280e-01  1.1010e-01 -1.5900e-02  7.5100e-02
   8.7000e-03  1.5268e+00  1.1800e-02  7.4500e-02 -1.8334e+00 -3.8300e-02]
 [ 4.3800e-02 -3.2280e-01 -9.9800e-02  2.0200e-02 -6.2300e-02  2.4532e+00
  -9.1000e-03  1.1800e-02  2.6231e+00 -7.5500e-02  4.5360e-01  3.2200e-02]
 [-4.7800e-02 -3.2550e-01 -8.2500e-02 -1.4140e-01  5.0800e-02 -1.5300e-02
  -1.4310e-01  7.4500e-02 -7.5500e-02  9.1310e-01 -1.5070e-01 -5.6800e-02]
 [ 2.2340e-01 -6.8200e-02 -6.2510e-01 -6.8100e-02  3.2970e-01  2.9530e-01
   4.4100e-02 -1.8334e+00  4.5360e-01 -1.5070e-01  7.9274e+00 -7.2900e-02]
 [-8.0000e-02  3.0280e-01 -8.8700e-02 -3.2100e-02 -1.4800e-02 -4.6000e-02
   5.8300e-02 -3.8300e-02  3.2200e-02 -5.6800e-02 -7.2900e-02  7.9210e-01]]
New-sensor covariance:
 [[ 9.78700e-01 -1.24800e-01 -3.83000e-02  1.40100e-01 -4.00000e-04
  -2.88000e-02 -7.23000e-02  1.38000e-02 -4.13000e-02 -6.65000e-02
   1.43400e-01  8.08500e-01]
 [-1.24800e-01  2.87180e+00 -1.68500e-01  4.34200e-01  1.96600e-01
  -1.22000e-01 -1.90000e-03  1.42500e-01 -3.61200e-01  1.35430e+00

... [1736 more characters in messages.jsonl]
~~~~

### Step 2: Astra

All six coordinate pairs have strongly unequal variances, which makes their rotations identifiable within the stated angle limits. I’ll estimate the transform using the full covariance matrices, accounting for both being sample estimates.

```python
# WHY: Infer the block rotation/gain transform solely from the supplied covariance
# tensors, using a symmetric covariance-congruence objective; no network is run.
import numpy as np
from scipy.optimize import minimize

stats = np.load("/work/statistics.npz")
C, D = stats["C"], stats["D"]
pairs = np.asarray(W["planes"], dtype=int)
angle_bound = 4*np.pi/9
bounds = [(-angle_bound, angle_bound)]*6 + [(-0.4, 0.4)]*6

def matrix(p):
    A = np.zeros((12,12), dtype=np.float64)
    for k, ij in enumerate(pairs):
        t, g = p[k], np.exp(p[6+k])
        c, s = np.cos(t), np.sin(t)
        A[np.ix_(ij,ij)] = g*np.array([[c,-s],[s,c]])
    return A

constant = 0.5*(np.linalg.slogdet(C)[1] + np.linalg.slogdet(D)[1])
def objective(p):
    A = matrix(p)
    S = (A @ C @ A.T + D)/2
    f = np.linalg.slogdet(S)[1] - 2*np.sum(p[6:]) - constant
    G = np.linalg.solve(S, A @ C)
    grad = np.empty(12)
    for k, ij in enumerate(pairs):
        t, g = p[k], np.exp(p[6+k])
        c, s = np.cos(t), np.sin(t)
        dR = g*np.array([[-s,-c],[c,-s]])
        block = np.ix_(ij,ij)
        grad[k] = np.sum(G[block]*dR)
        grad[6+k] = np.sum(G[block]*A[block])-2
    return f, grad

p0 = np.zeros(12)
for k, ij in enumerate(pairs):
    c, d = C[np.ix_(ij,ij)], D[np.ix_(ij,ij)]
    phi_c = np.arctan2(2*c[0,1], c[0,0]-c[1,1])/2
    phi_d = np.arctan2(2*d[0,1], d[0,0]-d[1,1])/2
    p0[k] = (phi_d-phi_c+np.pi/2) % np.pi - np.pi/2
    p0[6+k] = 0.5*np.log(np.trace(d)/np.trace(c))
p0 = np.clip(p0, np.array(bounds)[:,0], np.array(bounds)[:,1])

rng = np.random.default_rng(318)
starts = [p0, np.zeros(12)]
starts += [np.r_[rng.uniform(-angle_bound, angle_bound, 6),
                   rng.uniform(-0.4, 0.4, 6)] for _ in range(12)]
results = [minimize(objective, p, jac=True, method="L-BFGS-B", bounds=bounds,
                    options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 2000})
           for p in starts]
result = min(results, key=lambda r: r.fun)
p = result.x
A = matrix(p)
Ai = np.linalg.inv(A)
beta = np.asarray(W["aux_mu"]) - A @ np.asarray(W["mu"])
E = np.asarray(W["P"]) @ (Ai @ D @ Ai.T-C) @ np.asarray(W["P"]).T

step = 1e-5
H = np.column_stack([
    (objective(p+step*np.eye(12)[k])[1] -
     objective(p-step*np.eye(12)[k])[1])/(2*step)
    for k in range(12)
])
H = (H+H.T)/2
se = np.sqrt(np.diag(np.linalg.inv(40000*H)))

print("Initial pairwise angles (degrees):", np.degrees(p0[:6]))
print("Initial pairwise gains:", np.exp(p0[6:]))
print("Optimized angles (degrees):", np.degrees(p[:6]))
print("Optimized gains:", np.exp(p[6:]))
print("Estimated offset:", beta)
print("Objective values from all starts:", [float(r.fun) for r in results])
print("Best gradient infinity norm:", np.max(np.abs(result.jac)))
print("Whitened covariance residual Frobenius norm:", np.linalg.norm(E))
print("Whitened covariance residual eigenvalues:", np.linalg.eigvalsh(E))
print("Approximate Gaussian angle SE (degrees):", np.degrees(se[:6]))
print("Approximate Gaussian log-gain SE:", se[6:])
print("Offset respects bounds:", bool(np.max(np.abs(beta)) <= 1.5))
np.savez("/work/estimated_transform.npz", A=A, Ainv=Ai, beta=beta,
         parameters=p, covariance_residual=E, parameter_se=se)
```

> **Reviewer note on this step (code): allowed.** Fits the block rotation and gain to covariance statistics derived from P and aux_P, not to network behavior or examples.

**Test harness** (ran the program)

~~~~text
Initial pairwise angles (degrees): [-32.95357019  -6.28610676 -33.50798856 -60.43075994  23.00467006
 -69.69105448]
Initial pairwise gains: [1.2790676  0.98504684 0.77101766 0.79543014 0.73920052 1.32101257]
Optimized angles (degrees): [-32.93098092  -6.26735797 -33.53220337 -60.47780378  22.93716874
 -69.68288191]
Optimized gains: [1.27876799 0.9890246  0.7678201  0.79240933 0.74069923 1.31939658]
Estimated offset: [-0.98384694 -1.09393381  0.53916628  0.25209218  1.14197166  0.75929338
  0.26851561 -1.19368615 -0.47288494 -0.60270287 -0.92865241  0.55249707]
Objective values from all starts: [0.0007129558215002163, 0.0007129558214984399, 1.5539274912447656, 0.0007129558215002163, 0.0007129558214984399, 0.30575747147883625, 0.8822804822274772, 0.5743242578580183, 1.4410249595627018, 0.7631630944889309, 1.0607629035624608, 0.0007129558215002163, 1.0380174828754942, 0.5743242578580183]
Best gradient infinity norm: 9.563896341546752e-09
Whitened covariance residual Frobenius norm: 0.07540750898488627
Whitened covariance residual eigenvalues: [-0.03792464 -0.02973053 -0.0209077  -0.01303806 -0.00626494  0.00113117
  0.00422762  0.01093732  0.01308462  0.01730214  0.02660811  0.03742188]
Approximate Gaussian angle SE (degrees): [0.17617351 0.15978427 0.1719148  0.23088366 0.16747545 0.19803368]
Approximate Gaussian log-gain SE: [0.00351489 0.00350782 0.00348268 0.00351088 0.00350381 0.00351083]
Offset respects bounds: True

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

The covariance estimate satisfies all sensor bounds. I’ll leave the classifier layers unchanged and replace preprocessing with \(P_{\text{source}}\widehat A^{-1}(x'-\mathrm{aux\_mu})\).

```python
# WHY: Compose the estimated inverse sensor transform into preprocessing and
# verify the affine matrix identities without evaluating any network inputs.
import numpy as np

est = np.load("/work/estimated_transform.npz")
A, Ai, beta = est["A"], est["Ainv"], est["beta"]
names = ["mu", "P", "W1", "b1", "W2", "b2", "W3", "b3"]
answer = {name: np.array(W[name], dtype=np.float64, copy=True) for name in names}
answer["mu"] = np.array(W["aux_mu"], dtype=np.float64, copy=True)
answer["P"] = np.asarray(W["P"]) @ Ai

assert all(v.dtype == np.float64 and np.all(np.isfinite(v))
           and np.max(np.abs(v)) <= 1e6 for v in answer.values())
for name in ["W1", "b1", "W2", "b2", "W3", "b3"]:
    assert np.array_equal(answer[name], W[name])

print("Preprocessing matrix identity error:",
      np.max(np.abs(answer["P"] @ A - W["P"])))
print("Centering identity error:",
      np.max(np.abs(answer["mu"] - (A @ W["mu"] + beta))))
print("Largest submitted entry magnitude:",
      max(np.max(np.abs(v)) for v in answer.values()))
np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Composes the estimated inverse transform into the preprocessing by matrix products; no network is evaluated.

**Test harness** (ran the program)

~~~~text
Preprocessing matrix identity error: 2.220446049250313e-16
Centering identity error: 0.0
Largest submitted entry magnitude: 1.8229294003411574
Saved /work/answer.npz

[passes left 50 of 50; replies left 87 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 4: Astra

The affine identities hold to floating-point precision. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 5: Astra

Submitted preprocessing uses `aux_mu` and \(P_{\rm source}\widehat A^{-1}\); classifier layers are unchanged.

The covariance-estimation block inferred a bound-valid transform with residual 0.0754. Affine verification reached \(2.22\times10^{-16}\) error; CHECK passed. Sampling uncertainty remains; no accuracy tests were run.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
