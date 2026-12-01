# Conversation: Adapt a classifier to an unknown sensor change (4 readings plus helper network), case 06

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

**What Astra did:** Recovered the source covariance C and new-sensor covariance D by inverting P and aux_P, fit per-pair rotation angles and gains by minimising a symmetric log-det discrepancy between D and A C A^T (L-BFGS-B, initialised from pairwise eigen-orientation and trace ratios), and set beta = aux_mu - A mu. Submitted mu = aux_mu, P = P A^-1, with all classifier layers unchanged.

**Rule check (followed the rules):** The solver estimated the sensor transform only from the covariance and mean statistics encoded in P, aux_P, mu and aux_mu, then folded its inverse into the preprocessing weights. No network was executed and nothing was fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll estimate the sensor transformation from the two networks’ normalization statistics, then incorporate its inverse into the source network. This uses no network outputs or labels.

```python
# WHY: Recover the source and new-sensor covariance estimates from their
# normalization weights and inspect whether they identify the paired transforms.
import numpy as np
from scipy.linalg import solve

print("keys:", sorted(W.keys()))
P = np.asarray(W["P"])
Q = np.asarray(W["aux_P"])
Pinv = solve(P, np.eye(12), assume_a="pos")
Qinv = solve(Q, np.eye(12), assume_a="pos")
C = Pinv @ Pinv.T
D = Qinv @ Qinv.T
planes = np.asarray(W["planes"], dtype=int)
np.set_printoptions(precision=6, suppress=True, linewidth=160)
print("planes:\n", planes)
print("mu:", W["mu"])
print("aux_mu:", W["aux_mu"])
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("aux covariance eigenvalues:", np.linalg.eigvalsh(D))
print("source covariance:\n", C)
print("aux covariance:\n", D)
for b, ij in enumerate(planes):
    B = C[np.ix_(ij, ij)]
    E = D[np.ix_(ij, ij)]
    print("pair", b, "source eig", np.linalg.eigvalsh(B),
          "aux eig", np.linalg.eigvalsh(E),
          "trace gain estimate", np.sqrt(np.trace(E) / np.trace(B)))
np.savez("/work/moments.npz", C=C, D=D, planes=planes,
         mu=np.asarray(W["mu"]), aux_mu=np.asarray(W["aux_mu"]))
```

> **Reviewer note on this step (code): allowed.** It recovers covariances from the normalization weights P and aux_P and inspects their eigenvalues; no network is run.

**Test harness** (ran the program)

~~~~text
keys: ['P', 'W1', 'W2', 'W3', 'aux_P', 'aux_W1', 'aux_W2', 'aux_W3', 'aux_b1', 'aux_b2', 'aux_b3', 'aux_mu', 'b1', 'b2', 'b3', 'deploy_x', 'mu', 'planes']
planes:
 [[ 3  2]
 [ 0  9]
 [ 4 10]
 [ 6  7]
 [ 5 11]
 [ 8  1]]
mu: [-0.430549  0.545461 -0.416049  0.321667  0.432594 -0.550444 -0.598043 -0.563319 -0.655571  0.265409 -0.916863  0.910465]
aux_mu: [-1.867775 -0.553723  0.162187 -0.495274  0.845664 -0.223047 -1.106492  0.290951 -1.601718  0.339706 -0.330458  1.739109]
source covariance eigenvalues: [ 0.805724  0.817643  0.996621  1.119511  1.202901  1.299879  4.685917  5.474962  6.744857  7.459453  9.124444 10.512736]
aux covariance eigenvalues: [0.501802 0.805529 0.857431 0.982821 1.083932 1.399728 3.542536 5.137577 6.287643 7.12709  7.408546 9.216444]
source covariance:
 [[ 2.258275  0.179124  0.164272  0.381762  0.266054  0.054698 -0.173395  0.505081 -0.031201  1.921926  0.048537  0.079451]
 [ 0.179124  8.254452 -0.855055 -1.303158  0.928014  0.230276 -0.336198  0.828015 -1.948699  0.160305  0.229764  0.099085]
 [ 0.164272 -0.855055  4.133923  3.688163  0.020554  0.203761 -0.030305  0.331006  0.124009  0.123035  0.220574  0.168692]
 [ 0.381762 -1.303158  3.688163  5.467786  0.283782  0.297171  0.05531   0.385314  0.306395  0.23312   0.182351  0.299085]
 [ 0.266054  0.928014  0.020554  0.283782  7.649374  0.102747  0.051263  0.38764  -0.356644  0.489472 -0.574846 -0.25302 ]
 [ 0.054698  0.230276  0.203761  0.297171  0.102747  2.414018  0.041111 -0.203541  0.078589  0.018661 -0.024672  2.234766]
 [-0.173395 -0.336198 -0.030305  0.05531   0.051263  0.041111  1.477642 -1.32796   0.06702  -0.446526 -0.088457  0.241211]
 [ 0.505081  0.828015  0.331006  0.385314  0.38764  -0.203541 -1.32796   7.610783 -0.310025  0.528955  0.226399 -0.374952]
 [-0.031201 -1.948699  0.124009  0.306395 -0.356644  0.078589  0.06702  -0.310025  1.677838 -0.000682  0.00808  -0.047174]
 [ 1.921926  0.160305  0.123035  0.23312   0.489472  0.018661 -0.446526  0.528955 -0.000682  3.597264  0.115812  0.011354]
 [ 0.048537  0.229764  0.220574  0.182351 -0.574846 -0.024672 -0.088457  0.226399  0.00808   0.115812  1.10674   0.218053]
 [ 0.079451  0.099085  0.168692  0.299085 -0.25302   2.234766  0.241211 -0.374952 -0.047174  0.011354  0.218053  4.596556]]
aux covariance:
 [[ 1.417595  0.025133 -0.224129  0.149287  0.0472    0.023962  0.160599  0.251701 -0.083416  1.039475  0.023117  0.109425]
 [ 0.025133  0.915478  0.214191 -0.308436  0.110106  0.107291 -0.012818  0.187999 -1.0967    0.088801  0.136414  0.028598]
 [-0.224129  0.214191  2.888975 -2.863229 -0.167692 -0.10685  -0.166591 -0.221322 -0.600262 -0.246424 -0.173446 -0.253828]
 [ 0.149287 -0.308436 -2.863229  4.976673 -0.035083  0.153528  0.134697  0.344169  0.656359  0.173581  0.225482  0.282109]
 [ 0.0472    0.110106 -0.167692 -0.035083  6.776768  0.184404  0.173524  0.264753 -0.588118  0.52543   1.659919 -0.249685]
 [ 0.023962  0.107291 -0.10685   0.153528  0.184404  1.062232 -0.070428 -0.031511 -0.070866  0.034983 -0.
... [1463 more characters in messages.jsonl]
~~~~

### Step 2: Astra

Each coordinate pair has clearly unequal covariance eigenvalues, making its rotation identifiable within the stated angle bound. I’ll refine the rotations and gains using the full covariances, then estimate the offset from the means.

```python
# WHY: Estimate the permitted affine sensor transformation using only the
# normalization weights' covariance and mean statistics, not network behavior.
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import eigh

m = np.load("/work/moments.npz")
C, D, planes = m["C"], m["D"], m["planes"]
source_mu, target_mu = m["mu"], m["aux_mu"]
p = C.shape[0]
bound = 4*np.pi/9
initial_theta = []
initial_logg = []
for ij in planes:
    B = C[np.ix_(ij, ij)]
    E = D[np.ix_(ij, ij)]
    u = np.array([B[0,0]-B[1,1], 2*B[0,1]])
    v = np.array([E[0,0]-E[1,1], 2*E[0,1]])
    initial_theta.append(0.5*np.arctan2(u[0]*v[1]-u[1]*v[0], u @ v))
    initial_logg.append(0.5*np.log(np.trace(E)/np.trace(B)))
q0 = np.r_[initial_theta, initial_logg]
bounds = [(-bound, bound)]*6 + [(-0.4, 0.4)]*6

def matrix_and_derivatives(q):
    A = np.zeros((12,12))
    derivatives = [np.zeros((12,12)) for _ in range(12)]
    for b, ij in enumerate(planes):
        t, g = q[b], np.exp(q[6+b])
        c, s = np.cos(t), np.sin(t)
        block = g*np.array([[c,-s],[s,c]])
        A[np.ix_(ij,ij)] = block
        derivatives[b][np.ix_(ij,ij)] = g*np.array([[-s,-c],[c,-s]])
        derivatives[6+b][np.ix_(ij,ij)] = block
    return A, derivatives

ldC = np.linalg.slogdet(C)[1]
ldD = np.linalg.slogdet(D)[1]

def objective(q):
    A, derivatives = matrix_and_derivatives(q)
    M = A @ C @ A.T
    S = D + M
    invS = np.linalg.inv(S)
    # Symmetric log-determinant covariance discrepancy; it profiles out the
    # unknown shared population covariance for two equally sized samples.
    val = (np.linalg.slogdet(S)[1] - p*np.log(2)
           - 0.5*(ldC + ldD) - 2*np.sum(q[6:]))
    grad = np.empty(12)
    for k, dA in enumerate(derivatives):
        dM = dA @ C @ A.T + A @ C @ dA.T
        grad[k] = np.sum(invS.T * dM) - (2.0 if k >= 6 else 0.0)
    return val, grad

starts = [q0, np.r_[np.zeros(6), initial_logg]]
rng = np.random.default_rng(702)
for _ in range(6):
    q = q0 + np.r_[rng.normal(0,0.15,6), rng.normal(0,0.035,6)]
    starts.append(np.clip(q, [a for a,b in bounds], [b for a,b in bounds]))

results = []
for k, start in enumerate(starts):
    result = minimize(objective, start, method="L-BFGS-B", jac=True,
                      bounds=bounds,
                      options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 1500,
                               "maxls": 50})
    results.append(result)
    print("start", k, "objective", result.fun, "converged", result.success,
          "gradient max", np.max(np.abs(result.jac)))

best = min(results, key=lambda r: r.fun)
A, _ = matrix_and_derivatives(best.x)
beta = target_mu - A @ source_mu
M = A @ C @ A.T
evals = eigh(D, M, eigvals_only=True)
np.set_printoptions(precision=9, suppress=True)
print("initial angles (degrees):", np.degrees(q0[:6]))
print("estimated angles (degrees):", np.degrees(best.x[:6]))
print("estimated gains:", np.exp(best.x[6:]))
print("estimated beta:", beta)
print("max absolute beta:", np.max(np.abs(beta)))
print("covariance-relative eigenvalues:", evals)
print("relative Frobenius covariance residual:",
      np.linalg.norm(D-M, "fro")/np.linalg.norm(D, "fro"))
print("parameter spread between solutions:",
      np.max(np.abs(np.vstack([r.x for r in results]) - best.x), axis=0))
np.savez("/work/sensor_estimate.npz", A=A, beta=beta, parameters=best.x,
         initial_parameters=q0, objective=np.array(best.fun))
```

> **Reviewer note on this step (code): allowed.** It fits the rotation and gain to covariances derived from weights, and the offset to the supplied means, with no outputs, activations or labels.

**Test harness** (ran the program)

~~~~text
start 0 objective 0.0006676940814026588 converged True gradient max 1.380577874243727e-10
start 1 objective 0.0006676940814049903 converged True gradient max 3.605289330965711e-09
start 2 objective 0.0006676940814004384 converged True gradient max 4.800142505700933e-10
start 3 objective 0.0006676940814043242 converged True gradient max 4.407518239268882e-09
start 4 objective 0.0006676940814028809 converged True gradient max 1.4306055229340586e-08
start 5 objective 0.0006676940814022148 converged True gradient max 2.0525552438255268e-10
start 6 objective 0.0006676940814006604 converged True gradient max 1.4135866921449747e-09
start 7 objective 0.0006676940814073218 converged True gradient max 9.810267043164345e-10
initial angles (degrees): [-74.859796783  24.659049355  20.987480411 -24.092757708  20.374707064
  55.669377999]
estimated angles (degrees): [-74.888840324  24.646225036  20.993570784 -24.081728604  20.294526718
  55.679037058]
estimated gains: [0.910498566 1.174141051 0.969196578 1.013748278 0.932748529 0.684485481]
estimated beta: [-1.278349987 -0.393632072  0.543691042 -0.205911596  0.135865931
  0.553060468 -0.319976457  0.564932259 -1.040356227  0.267278591
  0.348967946  1.120672935]
max absolute beta: 1.2783499871191695
covariance-relative eigenvalues: [0.968679829 0.971767438 0.981801336 0.984706601 0.990554107 0.997179751
 1.005586211 1.006475428 1.008542724 1.019211848 1.027350123 1.040822   ]
relative Frobenius covariance residual: 0.01873781883776626
parameter spread between solutions: [0.000000001 0.000000004 0.000000004 0.000000001 0.000000001 0.000000005
 0.000000002 0.000000001 0.000000001 0.000000001 0.000000001 0.000000001]

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

All eight covariance-only searches found the same transformation, within the stated bounds. I’ll use \(\mu_{\text{new}}=\text{aux\_mu}\) and \(P_{\text{new}}=P\hat A^{-1}\), leaving the classifier layers unchanged.

```python
# WHY: Analytically undo the estimated affine sensor transformation in the
# preprocessing weights, preserving all trained classifier layers.
import numpy as np

fit = np.load("/work/sensor_estimate.npz")
A, beta = fit["A"], fit["beta"]
names = ("mu", "P", "W1", "b1", "W2", "b2", "W3", "b3")
answer = {name: np.array(W[name], dtype=np.float64, copy=True) for name in names}
answer["mu"] = np.array(W["aux_mu"], dtype=np.float64, copy=True)
answer["P"] = np.linalg.solve(A.T, np.asarray(W["P"]).T).T

expected = {
    "mu": (12,), "P": (12,12), "W1": (32,12), "b1": (32,),
    "W2": (64,32), "b2": (64,), "W3": (8,64), "b3": (8,)
}
for name, shape in expected.items():
    assert answer[name].shape == shape
    assert answer[name].dtype == np.float64
    assert np.isfinite(answer[name]).all()
    assert np.max(np.abs(answer[name])) <= 1e6

# These are algebraic checks on weights and means, not network executions.
print("inverse-transform matrix residual:",
      np.max(np.abs(answer["P"] @ A - np.asarray(W["P"]))))
print("mean-transform residual:",
      np.max(np.abs(answer["mu"] - A @ np.asarray(W["mu"]) - beta)))
print("classifier layers unchanged:",
      all(np.array_equal(answer[k], W[k]) for k in names[2:]))
print("largest submitted magnitude:",
      max(np.max(np.abs(v)) for v in answer.values()))
np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** It writes the preprocessing weights by algebra (P A^-1) and checks residuals on the weights only, with no forward pass.

**Test harness** (ran the program)

~~~~text
inverse-transform matrix residual: 1.1102230246251565e-16
mean-transform residual: 0.0
classifier layers unchanged: True
largest submitted magnitude: 1.8677752522079394
Saved /work/answer.npz

[passes left 50 of 50; replies left 87 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 4: Astra

The weight-algebra check confirms inversion of the estimated transform to numerical precision. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 5: Astra

Saved the unchanged classifier with corrected preprocessing. The covariance-fit block found a stable bounded transform (1.87% residual); the weight-algebra block verified its inversion to \(1.1\times10^{-16}\). CHECK passed.

Finite-sample estimation error remains; no accuracy tests were run.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
