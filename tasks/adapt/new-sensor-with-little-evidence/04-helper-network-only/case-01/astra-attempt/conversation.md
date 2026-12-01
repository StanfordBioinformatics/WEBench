# Conversation: Adapt a classifier to an unknown sensor change (helper network only), case 01

| | |
|---|---|
| Task | [Adapt a classifier to an unknown sensor change](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 0 of 50 |
| Thinking time | 3 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Recovered C=P^-2 and C'=aux_P^-2, got per-pair angle and log-gain closed-form initial values from the 2x2 block eigen/complex-moment ratios, then refined all 12 parameters by L-BFGS-B on a two-sample Gaussian covariance likelihood over the full 12x12 covariances. It set beta = aux_mu - A mu. The submitted network uses mu_new=aux_mu and P_new=P A^-1, with all other layers unchanged.

**Rule check (followed the rules):** The solver estimated the sensor transform from weight-derived covariance statistics and absorbed it analytically into the normalization. No network was run and nothing was fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll recover the two empirical covariances from the normalization matrices, then estimate the permitted sensor transform from those statistics. I won’t run either network.

```python
# WHY: Inspect the supplied normalization statistics and coordinate pairs;
# this computes only weight-derived means and covariances.
import numpy as np
from pathlib import Path

def get_cov(P):
    Q = np.linalg.inv(np.asarray(P))
    return Q @ Q.T

C = get_cov(W["P"])
D = get_cov(W["aux_P"])
planes = np.asarray(W["planes"], dtype=int)
print("planes:\n", planes)
print("mu:", W["mu"])
print("aux_mu:", W["aux_mu"])
print("C eigenvalues:", np.linalg.eigvalsh(C))
print("D eigenvalues:", np.linalg.eigvalsh(D))
print("C:\n", np.round(C, 5))
print("D:\n", np.round(D, 5))
for b, ij in enumerate(planes):
    cb, db = C[np.ix_(ij,ij)], D[np.ix_(ij,ij)]
    print("pair", b, "Cblock eig", np.linalg.eigvalsh(cb),
          "Dblock eig", np.linalg.eigvalsh(db),
          "trace gain", np.sqrt(np.trace(db)/np.trace(cb)))
np.savez("/work/statistics.npz", C=C, D=D, planes=planes,
         mu=W["mu"], aux_mu=W["aux_mu"])
print("Available arrays:", list(W.keys()))
```

> **Reviewer note on this step (code): allowed.** This block recovers the covariances from the supplied normalization matrices and inspects them; it runs no network.

**Test harness** (ran the program)

~~~~text
planes:
 [[ 2  1]
 [ 8  0]
 [ 3 11]
 [ 6  9]
 [ 7  5]
 [ 4 10]]
mu: [-0.53198387 -0.65382037 -0.66285655 -0.38305158 -0.49343272 -0.78602912
  0.81041977  0.44331343  0.40931817  0.57581212  0.6293117  -0.0319109 ]
aux_mu: [ 0.12366785  0.71293043 -2.0741756  -1.73709013 -0.13849279  0.97159702
  0.15676673  0.81249814 -0.03786464 -1.69394588 -0.67362846 -0.86926248]
C eigenvalues: [0.70247765 0.8222506  0.8254457  1.00293333 1.09297345 1.22360766
 3.64188542 4.6643087  5.4750185  5.82019389 6.40122861 8.11321943]
D eigenvalues: [ 0.49934244  0.52949841  0.78700285  0.93395337  1.30977348  2.04341484
  2.70438747  3.02447586  5.3799618   5.59049828  6.79240746 16.67631671]
C:
 [[ 1.53800e+00  1.54880e-01 -1.26480e-01  2.10000e-03 -1.90280e-01
  -1.13250e-01  1.16730e-01 -2.26200e-01  1.42133e+00  2.13690e-01
  -1.63000e-02 -6.22600e-02]
 [ 1.54880e-01  1.16945e+00 -2.15420e-01  2.22770e-01  1.21780e-01
  -1.09100e-02 -2.24810e-01  2.06460e-01  7.88600e-02 -2.05390e-01
   2.74800e-02  1.44110e-01]
 [-1.26480e-01 -2.15420e-01  6.35356e+00  2.31960e-01 -1.26000e-02
   3.00700e-02 -3.09900e-02 -1.60410e-01  2.58800e-02 -7.60800e-02
   7.15100e-02 -1.02900e-02]
 [ 2.10000e-03  2.22770e-01  2.31960e-01  3.04553e+00  1.91040e-01
  -8.20500e-02  2.94110e-01  3.71300e-02  1.88380e-01  9.01700e-02
   7.19000e-03  2.13910e+00]
 [-1.90280e-01  1.21780e-01 -1.26000e-02  1.91040e-01  4.10492e+00
  -1.40620e-01 -1.64350e-01 -2.07400e-01 -2.80440e-01  9.47800e-02
   2.29483e+00 -4.95000e-02]
 [-1.13250e-01 -1.09100e-02  3.00700e-02 -8.20500e-02 -1.40620e-01
   1.15111e+00  7.71200e-02  1.00356e+00 -3.44800e-02  5.08100e-02
  -4.10600e-02 -1.07000e-03]
 [ 1.16730e-01 -2.24810e-01 -3.09900e-02  2.94110e-01 -1.64350e-01
   7.71200e-02  4.44397e+00 -3.81200e-01  2.91590e-01  3.43169e+00
   1.81550e-01  1.64160e-01]
 [-2.26200e-01  2.06460e-01 -1.60410e-01  3.71300e-02 -2.07400e-01
   1.00356e+00 -3.81200e-01  3.31023e+00 -2.69200e-02 -1.47150e-01
  -5.25200e-02  4.13550e-01]
 [ 1.42133e+00  7.88600e-02  2.58800e-02  1.88380e-01 -2.80440e-01
  -3.44800e-02  2.91590e-01 -2.69200e-02  4.13388e+00  3.77540e-01
   1.36510e-01  9.84300e-02]
 [ 2.13690e-01 -2.05390e-01 -7.60800e-02  9.01700e-02  9.47800e-02
   5.08100e-02  3.43169e+00 -1.47150e-01  3.77540e-01  4.54684e+00
   3.62430e-01 -2.13900e-02]
 [-1.63000e-02  2.74800e-02  7.15100e-02  7.19000e-03  2.29483e+00
  -4.10600e-02  1.81550e-01 -5.25200e-02  1.36510e-01  3.62430e-01
   2.50702e+00 -1.59800e-01]
 [-6.22600e-02  1.44110e-01 -1.02900e-02  2.13910e+00 -4.95000e-02
  -1.07000e-03  1.64160e-01  4.13550e-01  9.84300e-02 -2.13900e-02
  -1.59800e-01  3.48103e+00]]
D:
 [[ 2.250650e+00  1.041700e-01  9.669000e-02  3.745000e-02 -1.955200e-01
  -1.803900e-01  4.864900e-01 -1.396000e-02  1.116490e+00  1.199100e-01
   1.003300e-01 -7.848000e-02]
 [ 1.041700e-01  5.269750e+00 -6.998400e-01 -1.004200e-01  7.035000e-02
   1.164800e-01  1.419400e-01  9.963000e-02 -6.479000e-02  8.202000e-02
  -6.929000e-02  1.805900e-01]
 [ 
... [2623 more characters in messages.jsonl]
~~~~

### Step 2: Astra

Each coordinate pair has strongly unequal covariance eigenvalues, so its rotation is identifiable within the stated angle bounds. I’ll initialize from those eigendirections and refine using all covariance entries, accounting for both samples’ estimation error.

```python
# WHY: Estimate the permitted sensor transform from covariance summaries only,
# using a two-sample Gaussian covariance likelihood; no network is evaluated.
import numpy as np
from scipy.optimize import minimize

s = np.load("/work/statistics.npz")
C, D, planes = s["C"], s["D"], s["planes"]
limit = 4*np.pi/9

def matrix(t):
    A = np.zeros((12,12))
    for b, ij in enumerate(planes):
        a, g = t[b], np.exp(t[6+b])
        co, si = np.cos(a), np.sin(a)
        A[np.ix_(ij,ij)] = g*np.array([[co,-si],[si,co]])
    return A

def objective(t, gradient=True):
    A = matrix(t)
    M = D + A @ C @ A.T
    f = np.linalg.slogdet(M/2)[1] - 2*np.sum(t[6:])
    if not gradient:
        return f
    H = 2*np.linalg.solve(M, A @ C)
    grad = np.zeros(12)
    J = np.array([[0.,-1.],[1.,0.]])
    for b, ij in enumerate(planes):
        ab = A[np.ix_(ij,ij)]
        hb = H[np.ix_(ij,ij)]
        grad[b] = np.sum(hb * (ab @ J))
        grad[6+b] = np.sum(hb * ab)-2
    return f, grad

t0 = np.zeros(12)
for b, ij in enumerate(planes):
    c, d = C[np.ix_(ij,ij)], D[np.ix_(ij,ij)]
    ac = complex(c[0,0]-c[1,1], 2*c[0,1])
    ad = complex(d[0,0]-d[1,1], 2*d[0,1])
    t0[b] = 0.5*np.angle(ad/ac)
    t0[6+b] = 0.25*(np.linalg.slogdet(d)[1]-np.linalg.slogdet(c)[1])

bounds = [(-limit,limit)]*6 + [(-0.4,0.4)]*6
r = minimize(objective, t0, method="L-BFGS-B", jac=True, bounds=bounds,
             options={"ftol":1e-15, "gtol":1e-11, "maxiter":2000})
A = matrix(r.x)
beta = s["aux_mu"] - A @ s["mu"]
Dback = np.linalg.solve(A, D) @ np.linalg.inv(A).T
P = np.asarray(W["P"])
residual = P @ (Dback-C) @ P.T

eps = 1e-5
Hess = np.column_stack([
    (objective(r.x+eps*np.eye(12)[k])[1] -
     objective(r.x-eps*np.eye(12)[k])[1])/(2*eps)
    for k in range(12)])
Hess = (Hess+Hess.T)/2
se = np.sqrt(np.diag(np.linalg.inv(40000*Hess)))

print("Optimization:", r.success, r.message)
print("Gradient infinity norm:", np.max(np.abs(r.jac)))
print("Initial angles (degrees):", np.degrees(t0[:6]))
print("Refined angles (degrees):", np.degrees(r.x[:6]))
print("Gains:", np.exp(r.x[6:]))
print("Offsets:", beta)
print("Approximate Gaussian angle SE (degrees):", np.degrees(se[:6]))
print("Approximate Gaussian log-gain SE:", se[6:])
print("Whitened covariance residual Frobenius norm:", np.linalg.norm(residual))
print("Whitened covariance residual eigenvalues:", np.linalg.eigvalsh(residual))
print("All parameter bounds satisfied:",
      np.max(np.abs(r.x[:6])) <= limit,
      np.max(np.abs(r.x[6:])) <= .4,
      np.max(np.abs(beta)) <= 1.5)
np.savez("/work/transform.npz", A=A, beta=beta, parameters=r.x,
         initial=t0, covariance_residual=residual, hessian=Hess)
```

> **Reviewer note on this step (code): allowed.** The objective uses only covariances and means derived from the supplied P, aux_P, mu and aux_mu, so it involves no network outputs, activations or labels.

**Test harness** (ran the program)

~~~~text
Optimization: True CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH
Gradient infinity norm: 2.7620440379294564e-09
Initial angles (degrees): [-78.3941848   32.71688542 -58.4369865  -45.63579849  61.55668133
 -11.97724486]
Refined angles (degrees): [-78.39772826  32.66208108 -58.47327527 -45.6591903   61.57493154
 -12.0279543 ]
Gains: [0.9153064  0.78950257 1.10685603 1.44133587 0.83584489 0.98335445]
Offsets: [ 0.30285185  0.23896798 -1.36593658 -1.48528375  0.20711534  0.95846525
 -1.25320645  0.0583262  -0.53658925 -1.43860049 -1.37999333 -1.21219491]
Approximate Gaussian angle SE (degrees): [0.20083735 0.21151737 0.22262509 0.16644579 0.22173801 0.18063722]
Approximate Gaussian log-gain SE: [0.00350238 0.00350212 0.00350012 0.00349668 0.00349219 0.0035023 ]
Whitened covariance residual Frobenius norm: 0.08295419243795278
Whitened covariance residual eigenvalues: [-0.04061328 -0.03114638 -0.02567403 -0.01396525 -0.00779467 -0.00260729
  0.00697699  0.01175765  0.01717602  0.01972838  0.02998578  0.0396211 ]
All parameter bounds satisfied: True True True

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

The covariance fit gives admissible rotations, gains, and offsets. I’ll absorb its inverse into the input normalization: \(P_{\text{new}}=P\hat A^{-1}\), \(\mu_{\text{new}}=\text{aux\_mu}\), leaving all classifier layers unchanged.

```python
# WHY: Write the analytically adapted network and verify its normalization
# identities using weights and summary statistics only.
import numpy as np

t = np.load("/work/transform.npz")
A, beta = t["A"], t["beta"]
names = ("mu", "P", "W1", "b1", "W2", "b2", "W3", "b3")
answer = {k: np.array(W[k], dtype=np.float64, copy=True) for k in names}
answer["mu"] = np.array(W["aux_mu"], dtype=np.float64, copy=True)
answer["P"] = np.linalg.solve(A.T, np.asarray(W["P"]).T).T

linear_error = np.max(np.abs(answer["P"] @ A - W["P"]))
centering_error = np.max(np.abs(
    answer["P"] @ (beta-answer["mu"]) + W["P"] @ W["mu"]))
print("Normalization linear identity error:", linear_error)
print("Normalization centering identity error:", centering_error)
for k, v in answer.items():
    assert v.dtype == np.float64
    assert np.all(np.isfinite(v)) and np.max(np.abs(v)) <= 1e6
    print(k, v.shape, "maximum absolute entry:", np.max(np.abs(v)))
for k in names[2:]:
    assert np.array_equal(answer[k], W[k])
np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz. No network evaluations performed.")
```

> **Reviewer note on this step (code): allowed.** This is an analytic transformation absorbing the inverse of A into the normalization, and the identity checks use weights only.

**Test harness** (ran the program)

~~~~text
Normalization linear identity error: 1.3877787807814457e-16
Normalization centering identity error: 1.1102230246251565e-16
mu (12,) maximum absolute entry: 2.074175597726148
P (12, 12) maximum absolute entry: 1.2595842146749094
W1 (32, 12) maximum absolute entry: 1.0749282653872185
b1 (32,) maximum absolute entry: 0.8289869417966526
W2 (64, 32) maximum absolute entry: 0.9745646939045431
b2 (64,) maximum absolute entry: 0.5193079107977574
W3 (8, 64) maximum absolute entry: 1.0054798221876224
b3 (8,) maximum absolute entry: 0.2679331212337357
Saved /work/answer.npz. No network evaluations performed.

[passes left 50 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

The normalization identities hold to \(1.4\times10^{-16}\), and the classifier layers are unchanged. I’ll check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 5: Astra

Submitting the covariance-derived inverse sensor transform, with classifier layers unchanged. The second Python block found admissible parameters and covariance residual norm 0.083; the third verified normalization identities to \(1.4\times10^{-16}\). CHECK passed.

Finite-sample estimation uncertainty remains; no classification tests were run.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
