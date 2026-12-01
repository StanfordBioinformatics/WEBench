# Conversation: Adapt a classifier to an unknown sensor change (helper network only), case 04

| | |
|---|---|
| Task | [Adapt a classifier to an unknown sensor change](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 4 |
| Test runs used | 0 of 50 |
| Thinking time | 4 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver rebuilt the source covariance C = P^-1 P^-T and the new-sensor covariance D = aux_P^-1 aux_P^-T. It estimated each pair's angle and gain in closed form from the 2x2 blocks (half the phase difference of (c00-c11)+2i·c01, and the square root of the trace ratio), then refined all six angles and gains jointly with L-BFGS on a symmetric log-determinant mismatch between D and A C A^T over the full 12x12 covariance. The offset was set to beta = aux_mu - A mu, and the submission is the unchanged source network with mu = aux_mu and P = P_source·A^-1.

**Rule check (followed the rules):** The solver estimated the sensor transform only from the supplied means and whitening matrices and composed its inverse with the source network analytically. No network was run outside EXECUTE and nothing was fitted to network behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll recover the two training covariances from their whitening matrices and estimate the allowed sensor transform from those statistics. I won’t use the auxiliary classifier’s outputs.

```python
# WHY: Inspect supplied normalization statistics and coordinate pairs to assess covariance-based sensor alignment.
import numpy as np
from pathlib import Path
np.set_printoptions(precision=6, suppress=True, linewidth=140)
print("Available arrays:", sorted(W.keys()))
planes = np.asarray(W["planes"], dtype=int)
P = np.asarray(W["P"])
Q = np.asarray(W["aux_P"])
Pi = np.linalg.inv(P)
Qi = np.linalg.inv(Q)
C = Pi @ Pi.T
D = Qi @ Qi.T
print("planes:\n", planes)
print("source mean:", W["mu"])
print("aux mean:", W["aux_mu"])
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("aux covariance eigenvalues:", np.linalg.eigvalsh(D))
print("source covariance:\n", C)
print("aux covariance:\n", D)
for b, ij in enumerate(planes):
    cs = C[np.ix_(ij,ij)]
    ds = D[np.ix_(ij,ij)]
    print("pair", b, "source block", cs, "target block", ds,
          "trace-based gain", np.sqrt(np.trace(ds)/np.trace(cs)))
np.savez("/work/statistics.npz", C=C, D=D, planes=planes,
         mu=np.asarray(W["mu"]), aux_mu=np.asarray(W["aux_mu"]))
```

> **Reviewer note on this step (code): allowed.** It recovers covariances from the supplied whitening matrices and runs no network on any input.

**Test harness** (ran the program)

~~~~text
Available arrays: ['P', 'W1', 'W2', 'W3', 'aux_P', 'aux_W1', 'aux_W2', 'aux_W3', 'aux_b1', 'aux_b2', 'aux_b3', 'aux_mu', 'b1', 'b2', 'b3', 'mu', 'planes']
planes:
 [[ 0  9]
 [ 1  4]
 [10  3]
 [ 2  5]
 [ 8  6]
 [11  7]]
source mean: [-0.626444  0.481515 -0.690727  0.066138 -0.22024   0.793481 -0.572715 -0.032944  0.427938  0.37317   0.687842 -0.906441]
aux mean: [ 0.363935  0.26933  -1.80148  -0.067883  0.182011  2.186569 -1.924617 -2.174797  0.564554  0.555467  0.364002 -0.532022]
source covariance eigenvalues: [0.643179 0.690186 0.714828 1.016636 1.076915 1.182924 3.013649 3.650035 5.292333 6.205059 7.406334 8.274316]
aux covariance eigenvalues: [ 0.510524  0.560567  1.376554  1.4242    1.509747  1.806768  3.347885  3.946537  6.391738  7.799174  8.933112 13.884646]
source covariance:
 [[ 0.809655 -0.017343 -0.068915  0.236253  0.016088 -0.010272  0.060516  0.390143 -0.077397 -0.424094 -0.016386  0.070234]
 [-0.017343  5.059644 -0.421718  0.146274 -2.492801 -0.138529  0.17191   0.132331 -0.119533  0.246549 -0.102761  0.002909]
 [-0.068915 -0.421718  5.145691  0.508874  0.301075  2.627383 -0.261084  0.293119  0.051924 -0.451985 -0.035588 -0.045627]
 [ 0.236253  0.146274  0.508874  7.686     0.058959 -0.089673 -0.351694 -0.46187  -0.033323 -0.469779 -1.221109  0.051269]
 [ 0.016088 -2.492801  0.301075  0.058959  2.682255  0.111463  0.310164  0.032272 -0.145025 -0.413371  0.035263 -0.004873]
 [-0.010272 -0.138529  2.627383 -0.089673  0.111463  2.928923 -0.216849  0.04574   0.103251 -0.382623 -0.01514  -0.021077]
 [ 0.060516  0.17191  -0.261084 -0.351694  0.310164 -0.216849  2.281579  0.292552 -1.381822  0.026638  0.154093 -0.101905]
 [ 0.390143  0.132331  0.293119 -0.46187   0.032272  0.04574   0.292552  3.269684 -0.119021 -0.506541  0.102578  0.251057]
 [-0.077397 -0.119533  0.051924 -0.033323 -0.145025  0.103251 -1.381822 -0.119021  1.986606  0.13625  -0.089479  0.055944]
 [-0.424094  0.246549 -0.451985 -0.469779 -0.413371 -0.382623  0.026638 -0.506541  0.13625   5.3266   -0.042898 -0.269745]
 [-0.016386 -0.102761 -0.035588 -1.221109  0.035263 -0.01514   0.154093  0.102578 -0.089479 -0.042898  1.282172 -0.021559]
 [ 0.070234  0.002909 -0.045627  0.051269 -0.004873 -0.021077 -0.101905  0.251057  0.055944 -0.269745 -0.021559  0.707584]]
aux covariance:
 [[ 0.866843 -0.060851 -0.219638  0.013152 -0.108719 -0.164728  0.078153  0.04548  -0.027063  0.965175 -0.069464 -0.200253]
 [-0.060851  0.619109  0.067822  0.034018  0.254297  0.038818  0.349991  0.043854 -0.199043 -0.1587   -0.096008 -0.09511 ]
 [-0.219638  0.067822  6.019851  0.364995  0.453889  3.460848 -0.406276  0.172083  0.062504 -0.38204  -0.672389 -0.424049]
 [ 0.013152  0.034018  0.364995  3.409067  0.074191 -0.0606   -0.130966 -0.125361 -0.190113 -0.313796 -4.027674  0.296307]
 [-0.108719  0.254297  0.453889  0.074191  3.565725  0.18189   0.023625 -0.067208  0.055632 -0.297232  0.057997  0.103075]
 [-0.164728  0.038818  3.460848 -0.0606    0.18189   4.115075 -0.403832  0.020908  0.170376 -0
... [1802 more characters in messages.jsonl]
~~~~

### Step 2: Astra

Each coordinate pair has a clearly anisotropic covariance, which should identify its rotation within the stated bounds. I’ll fit all six rotations and gains jointly, align the training means, and prepend the estimated inverse transform to the source classifier.

```python
# WHY: Estimate the sensor transform using only supplied means/covariances,
# then analytically compose its inverse with the unchanged source classifier.
import numpy as np
from scipy.optimize import minimize, check_grad
np.set_printoptions(precision=9, suppress=True, linewidth=140)

stats = np.load("/work/statistics.npz")
C, D, planes = stats["C"], stats["D"], stats["planes"]
mu, aux_mu = stats["mu"], stats["aux_mu"]
P, Q = np.asarray(W["P"]), np.asarray(W["aux_P"])
Pi = np.linalg.inv(P)
n = 12
theta_limit = 4*np.pi/9
bounds = [(-theta_limit, theta_limit)]*6 + [(-0.4, 0.4)]*6

def transform(p):
    A = np.zeros((12,12))
    derivatives = []
    J = np.array([[0.,-1.],[1.,0.]])
    for b, ij in enumerate(planes):
        t, gamma = p[b], p[6+b]
        R = np.array([[np.cos(t),-np.sin(t)],
                      [np.sin(t), np.cos(t)]])
        block = np.exp(gamma)*R
        A[np.ix_(ij,ij)] = block
        derivatives.append((block @ J, block))
    return A, derivatives

# Equal-sample symmetric log-determinant covariance discrepancy:
# logdet((D + A C A.T)/2) - (logdet D + logdet(A C A.T))/2.
# Evaluate in target-whitened coordinates for numerical stability.
const_logdet = 2*np.linalg.slogdet(Q)[1] + np.linalg.slogdet(C)[1]
def objective(p):
    A, deriv = transform(p)
    K = Q @ A @ Pi
    H = np.eye(n) + K @ K.T
    f = np.linalg.slogdet(H)[1] - 0.5*const_logdet - 2*np.sum(p[6:]) - n*np.log(2.)
    G = 2*Q.T @ np.linalg.solve(H,K) @ Pi.T
    grad = np.empty(12)
    for b, ij in enumerate(planes):
        Gb = G[np.ix_(ij,ij)]
        grad[b] = np.sum(Gb*deriv[b][0])
        grad[6+b] = np.sum(Gb*deriv[b][1]) - 2.
    return float(f), grad

p0 = np.empty(12)
for b, ij in enumerate(planes):
    cb, db = C[np.ix_(ij,ij)], D[np.ix_(ij,ij)]
    cv = complex(cb[0,0]-cb[1,1], 2*cb[0,1])
    dv = complex(db[0,0]-db[1,1], 2*db[0,1])
    p0[b] = np.clip(0.5*np.angle(dv/cv), -theta_limit, theta_limit)
    p0[6+b] = np.clip(0.5*np.log(np.trace(db)/np.trace(cb)), -0.4, 0.4)
print("Initial angles (radians):", p0[:6])
print("Initial gains:", np.exp(p0[6:]))
print("Objective gradient finite-difference error:",
      check_grad(lambda p: objective(p)[0], lambda p: objective(p)[1], p0))

# Multiple starts compare statistics-only objectives, never network behavior.
rng = np.random.default_rng(6023)
starts = [p0, np.zeros(12)]
for k in range(6):
    starts.append(np.clip(p0 + rng.normal(size=12)*np.r_[np.full(6,.15),np.full(6,.04)],
                          [b[0] for b in bounds], [b[1] for b in bounds]))
results = []
for p in starts:
    r = minimize(objective, p, jac=True, method="L-BFGS-B", bounds=bounds,
                 options={"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-10, "maxls": 50})
    results.append(r)
print("Covariance-fit objectives:", [float(r.fun) for r in results])
best = min(results, key=lambda r: r.fun)
A, _ = transform(best.x)
Ainv = np.linalg.inv(A)
beta = aux_mu - A @ mu
K = Q @ A @ Pi
print("Optimizer:", best.message)
print("Fitted angles (radians):", best.x[:6])
print("Fitted gains:", np.exp(best.x[6:]))
print("Estimated offset:", beta)
print("Maximum absolute offset:", np.max(np.abs(beta)))
print("Target-whitened fitted covariance eigenvalues:", np.linalg.eigvalsh(K@K.T))
print("Target-whitened covariance residual Frobenius norm:", np.linalg.norm(K@K.T-np.eye(12)))

# P_new (x' - mu_new) = P_source A_est^{-1} (x' - aux_mu).
answer = {name: np.array(W[name], dtype=np.float64, copy=True)
          for name in ("mu","P","W1","b1","W2","b2","W3","b3")}
answer["mu"] = np.array(aux_mu, dtype=np.float64)
answer["P"] = np.array(P @ Ainv, dtype=np.float64)
for name, a in answer.items():
    assert a.dtype == np.float64 and np.all(np.isfinite(a))
    assert np.max(np.abs(a)) <= 1e6
np.savez("/work/answer.npz", **answer)
np.savez("/work/alignment.npz", A=A, beta=beta, params=best.x,
         objective=np.array(best.fun), init=p0)

# Verify the intended affine composition by matrix identities, not by running a network.
print("Inverse-transform matrix identity residual:",
      np.linalg.norm(answer["P"] @ A - P))
print("Affine-centering identity residual:",
      np.linalg.norm(answer["P"] @ (beta-answer["mu"]) + P @ mu))
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** The rotations and gains are chosen to match the supplied covariance statistics (aux_P, P), not network outputs, activations or examples, and no forward pass is computed.

**Test harness** (ran the program)

~~~~text
Initial angles (radians): [-0.401285468 -1.093336071  1.010179918  0.065332422  0.045052547  1.078786964]
Initial gains: [0.852073182 0.735216626 1.308129694 1.120338869 1.42485011  1.479419165]
Objective gradient finite-difference error: 2.9337808325579196e-07
Covariance-fit objectives: [0.0009015602304565107, 0.000901560230458287, 0.0009015602304565107, 0.000901560230458287, 0.000901560230458287, 0.0009015602304547343, 0.0009015602304565107, 0.0009015602304565107]
Optimizer: CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH
Fitted angles (radians): [-0.400290366 -1.090863388  1.01011708   0.065245031  0.044322736  1.076631883]
Fitted gains: [0.851580847 0.734500715 1.307140836 1.118418466 1.42565557  1.476936707]
Estimated offset: [ 0.731394993  0.249522937 -0.972742057 -0.875303001  0.570418824  1.351380619 -1.135957092 -0.973124934 -0.081116826  0.054919368
 -0.040892172  0.060109332]
Maximum absolute offset: 1.3513806188533652
Target-whitened fitted covariance eigenvalues: [0.959930775 0.969634352 0.976721643 0.9809611   0.992431925 0.998547909 1.00768468  1.010226472 1.013912728 1.019748725 1.025254661
 1.048555699]
Target-whitened covariance residual Frobenius norm: 0.08505307868722763
Inverse-transform matrix identity residual: 3.0973091085466925e-16
Affine-centering identity residual: 1.7333351416399796e-16
Saved /work/answer.npz

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

The covariance fit converged consistently across all eight starts, and the estimated transform satisfies the stated bounds. The inverse-transform identity holds to \(3.1\times10^{-16}\). I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

Saved the source classifier with mean `aux_mu` and preprocessing \(P_{\rm source}\hat A^{-1}\).

The covariance-fit block measured a whitened residual of 0.085, supporting the estimated alignment. CHECK passed. Finite-sample uncertainty remains; no accuracy tests were run.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
