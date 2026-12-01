# Conversation: Adapt a classifier to an unknown sensor change (4 readings plus helper network), case 07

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

**What Astra did:** Built source covariance C and new-sensor covariance D from P^-2 and aux_P^-2, initialised per-pair angle and gain from leading-eigenvector alignment and log-det ratio, then refined all six angles/gains with bounded L-BFGS on a symmetric log-det discrepancy between A C A^T and D. Submitted mu = aux_mu and P = P_src @ A_est^-1, with W1..b3 copied unchanged.

**Rule check (followed the rules):** The solver estimated the sensor map by matching covariances derived from P and aux_P and folded its inverse into mu and P. No network was run on any input, and nothing was fitted to network behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll estimate the sensor’s rotations and gains from the two stored covariance matrices, then absorb the inverse transformation into the source preprocessing. This uses normalization statistics, not network outputs.

```python
# WHY: Inspect the supplied normalization statistics and coordinate-pair structure without running either network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Arrays:", sorted(W.keys()))
planes = np.asarray(W["planes"], dtype=int)
P = np.asarray(W["P"])
Q = np.asarray(W["aux_P"])
Pi = np.linalg.inv(P)
Qi = np.linalg.inv(Q)
C = Pi @ Pi.T
D = Qi @ Qi.T
print("planes:\n", planes)
print("source mean:", W["mu"])
print("new-sensor mean:", W["aux_mu"])
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("new covariance eigenvalues:", np.linalg.eigvalsh(D))
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("source covariance:\n", C)
print("new covariance:\n", D)
for b, pair in enumerate(planes):
    cb = C[np.ix_(pair, pair)]
    db = D[np.ix_(pair, pair)]
    print("pair", b, "source eigs", np.linalg.eigvalsh(cb), "new eigs", np.linalg.eigvalsh(db),
          "trace gain estimate", np.sqrt(np.trace(db)/np.trace(cb)))
np.savez("/work/evidence.npz", **{k: np.asarray(v) for k,v in W.items()})
np.savez("/work/moments.npz", C=C, D=D, planes=planes)
```


I’ll estimate the sensor transformation from the stored covariance matrices, without running either network.

```python
# WHY: Inspect normalization statistics and coordinate pairs to recover the sensor transformation from moments.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Arrays:", sorted(W.keys()))
planes = np.asarray(W["planes"], dtype=int)
Pi = np.linalg.inv(W["P"])
Qi = np.linalg.inv(W["aux_P"])
C = Pi @ Pi.T
D = Qi @ Qi.T
print("planes:\n", planes)
print("source mean:", W["mu"])
print("new-sensor mean:", W["aux_mu"])
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("new covariance eigenvalues:", np.linalg.eigvalsh(D))
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("source covariance:\n", C)
print("new covariance:\n", D)
for b, pair in enumerate(planes):
    cb = C[np.ix_(pair, pair)]
    db = D[np.ix_(pair, pair)]
    print("pair", b, "source eigs", np.linalg.eigvalsh(cb), "new eigs", np.linalg.eigvalsh(db),
          "trace gain estimate", np.sqrt(np.trace(db)/np.trace(cb)))
np.savez("/work/evidence.npz", **{k: np.asarray(v) for k,v in W.items()})
np.savez("/work/moments.npz", C=C, D=D, planes=planes)
```

> **Reviewer note on this step (code): allowed.** The harness did not run these blocks, and they only compute covariances and eigenvalues from the supplied P and aux_P arrays.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the stored moments first; no network execution is needed.

```python
# WHY: Inspect normalization statistics and coordinate pairs to recover the sensor transformation from moments.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Arrays:", sorted(W.keys()))
planes = np.asarray(W["planes"], dtype=int)
Pi = np.linalg.inv(W["P"])
Qi = np.linalg.inv(W["aux_P"])
C = Pi @ Pi.T
D = Qi @ Qi.T
print("planes:\n", planes)
print("source mean:", W["mu"])
print("new-sensor mean:", W["aux_mu"])
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("new covariance eigenvalues:", np.linalg.eigvalsh(D))
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("source covariance:\n", C)
print("new covariance:\n", D)
for b, pair in enumerate(planes):
    cb = C[np.ix_(pair, pair)]
    db = D[np.ix_(pair, pair)]
    print("pair", b, "source eigs", np.linalg.eigvalsh(cb), "new eigs", np.linalg.eigvalsh(db),
          "trace gain estimate", np.sqrt(np.trace(db)/np.trace(cb)))
np.savez("/work/evidence.npz", **{k: np.asarray(v) for k,v in W.items()})
np.savez("/work/moments.npz", C=C, D=D, planes=planes)
```

> **Reviewer note on this step (code): allowed.** Recovers the covariance matrices from the normalization tensors without evaluating any network on any input.

**Test harness** (ran the program)

~~~~text
Arrays: ['P', 'W1', 'W2', 'W3', 'aux_P', 'aux_W1', 'aux_W2', 'aux_W3', 'aux_b1', 'aux_b2', 'aux_b3', 'aux_mu', 'b1', 'b2', 'b3', 'deploy_x', 'mu', 'planes']
planes:
 [[ 8  5]
 [10  7]
 [ 9  1]
 [11  0]
 [ 6  4]
 [ 3  2]]
source mean: [ 0.19531924 -0.96164917  0.91304625 -0.46056505 -0.20683138 -0.12315871
  0.32945323  0.762707   -0.77212085 -0.97618748 -0.99340142  0.55425098]
new-sensor mean: [-1.28975188 -1.29537582  1.52730887  1.17082206  1.09598698  1.1638655
  0.5529522  -0.33660119 -1.38722157 -1.63537967 -1.8229294   0.90359228]
source covariance eigenvalues: [0.58644993 0.7232549  0.83974485 0.89569084 1.05965629 1.10699637
 3.63153365 4.88180649 5.46440539 5.78937895 6.8430143  8.72197363]
new covariance eigenvalues: [ 0.33528952  0.46181574  0.54612677  1.00223928  1.39062241  1.73398824
  2.3346476   2.74829097  3.69353391  7.79103897  9.73207693 10.90964453]
source covariance:
 [[ 3.64041  0.05024  0.10496  0.10765  0.04856 -0.14629 -0.10688  0.00933  0.04385 -0.04778  0.22336 -0.08002]
 [ 0.05024  6.10409  0.34284  0.25885  0.48051 -0.35673  0.05723  0.2588  -0.32283 -0.32552 -0.06823  0.30282]
 [ 0.10496  0.34284  5.70323  0.87318  0.12278 -0.14537  0.09144  0.15285 -0.09979 -0.08249 -0.62505 -0.08869]
 [ 0.10765  0.25885  0.87318  1.17648 -0.0643  -0.00926 -0.00463  0.11005  0.02023 -0.14141 -0.06811 -0.03211]
 [ 0.04856  0.48051  0.12278 -0.0643   5.13417 -0.37981  0.00031 -0.0159  -0.06226  0.05076  0.32973 -0.01485]
 [-0.14629 -0.35673 -0.14537 -0.00926 -0.37981  4.30757  0.00259  0.07512  2.45316 -0.01535  0.29534 -0.04601]
 [-0.10688  0.05723  0.09144 -0.00463  0.00031  0.00259  0.69539  0.00868 -0.0091  -0.14306  0.04411  0.05833]
 [ 0.00933  0.2588   0.15285  0.11005 -0.0159   0.07512  0.00868  1.52684  0.01177  0.07452 -1.83342 -0.03829]
 [ 0.04385 -0.32283 -0.09979  0.02023 -0.06226  2.45316 -0.0091   0.01177  2.62314 -0.07547  0.45362  0.03218]
 [-0.04778 -0.32552 -0.08249 -0.14141  0.05076 -0.01535 -0.14306  0.07452 -0.07547  0.91309 -0.15067 -0.05679]
 [ 0.22336 -0.06823 -0.62505 -0.06811  0.32973  0.29534  0.04411 -1.83342  0.45362 -0.15067  7.92744 -0.07289]
 [-0.08002  0.30282 -0.08869 -0.03211 -0.01485 -0.04601  0.05833 -0.03829  0.03218 -0.05679 -0.07289  0.79207]]
new covariance:
 [[ 0.97874 -0.12477 -0.03832  0.14011 -0.00037 -0.02878 -0.07226  0.01385 -0.04131 -0.06654  0.14341  0.80849]
 [-0.12477  2.87182 -0.16847  0.43424  0.19661 -0.122   -0.00189  0.14245 -0.36124  1.35427 -0.00669  0.11059]
 [-0.03832 -0.16847  2.00377  1.41785  0.09582 -0.025   -0.00805 -0.06115 -0.1093   0.01449 -0.16776 -0.05244]
 [ 0.14011  0.43424  1.41785 10.00184  0.12452 -0.12027  0.04356  0.34738 -0.2911   0.12225 -0.78867  0.10074]
 [-0.00037  0.19661  0.09582  0.12452  2.43299 -0.21382 -0.8702  -0.04497 -0.17577  0.14066  0.27248  0.01476]
 [-0.02878 -0.122   -0.025   -0.12027 -0.21382  2.56276  0.08834  0.07348  2.90113 -0.03953  0.0184  -0.14007]
 [-0.07226 -0.00189 -0.00805  0.04356 -0.8702   0.08834  0.75238  0.01776  0.08
... [1283 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Each coordinate pair has strongly unequal variances, making its rotation identifiable from covariance. I’ll estimate the bounded rotations and gains jointly, then keep the classifier layers unchanged.

```python
# WHY: Estimate the physical sensor map using only stored covariance tensors, then analytically undo it in preprocessing.
import numpy as np
from scipy.optimize import minimize

e = np.load("/work/evidence.npz")
m = np.load("/work/moments.npz")
C, D, planes = m["C"], m["D"], m["planes"]
angle_limit = 4*np.pi/9

initial = np.zeros(12)
for b, pair in enumerate(planes):
    cb = C[np.ix_(pair, pair)]
    db = D[np.ix_(pair, pair)]
    vc = np.linalg.eigh(cb)[1][:, -1]
    vd = np.linalg.eigh(db)[1][:, -1]
    t = np.arctan2(vc[0]*vd[1] - vc[1]*vd[0], vc @ vd)
    initial[b] = (t + np.pi/2) % np.pi - np.pi/2
    initial[6+b] = 0.25*(np.linalg.slogdet(db)[1] - np.linalg.slogdet(cb)[1])

def matrix_and_derivatives(p):
    A = np.zeros((12,12))
    derivs = []
    J = np.array([[0.,-1.],[1.,0.]])
    for b, pair in enumerate(planes):
        t, g = p[b], np.exp(p[6+b])
        block = g*np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        ix = np.ix_(pair, pair)
        A[ix] = block
        dt = np.zeros_like(A)
        dl = np.zeros_like(A)
        dt[ix] = J @ block
        dl[ix] = block
        derivs.append((dt,dl))
    return A, derivs

# Symmetric log-determinant covariance discrepancy. It treats both
# 40,000-case empirical covariance matrices as noisy moment estimates.
ldC = np.linalg.slogdet(C)[1]
ldD = np.linalg.slogdet(D)[1]
def objective(p):
    A, derivs = matrix_and_derivatives(p)
    S = A @ C @ A.T
    T = S+D
    invT = np.linalg.inv(T)
    value = np.linalg.slogdet(T/2)[1] - .5*(ldC+4*np.sum(p[6:])) - .5*ldD
    grad = np.zeros(12)
    for b, (dt, dl) in enumerate(derivs):
        for j, da in ((b,dt),(6+b,dl)):
            ds = da @ C @ A.T + A @ C @ da.T
            grad[j] = np.sum(invT.T*ds)
        grad[6+b] -= 2
    return value, grad

bounds = [(-angle_limit,angle_limit)]*6 + [(-.4,.4)]*6
initial = np.array([np.clip(v,*bound) for v,bound in zip(initial,bounds)])
fit = minimize(objective, initial, jac=True, method="L-BFGS-B",
               bounds=bounds, options={"ftol":1e-15,"gtol":1e-11,"maxiter":1000,
                                       "maxls":50})
A, _ = matrix_and_derivatives(fit.x)
Ai = np.linalg.inv(A)
beta = e["aux_mu"] - A @ e["mu"]
relative = e["P"] @ Ai @ D @ Ai.T @ e["P"].T
print("Optimizer:", fit.success, fit.message)
print("Initial angles (degrees):", np.rad2deg(initial[:6]))
print("Estimated angles (degrees):", np.rad2deg(fit.x[:6]))
print("Estimated gains:", np.exp(fit.x[6:]))
print("Estimated offset:", beta)
print("Covariance discrepancy:", objective(initial)[0], "->", fit.fun)
print("Maximum gradient magnitude:", np.max(np.abs(fit.jac)))
print("Aligned covariance eigenvalues:", np.linalg.eigvalsh(relative))
print("Aligned covariance residual Frobenius norm:", np.linalg.norm(relative-np.eye(12)))
print("Offset within stated bounds:", np.all(np.abs(beta)<=1.5))

names = ["mu","P","W1","b1","W2","b2","W3","b3"]
answer = {k: np.array(e[k],dtype=np.float64,copy=True) for k in names}
answer["mu"] = np.array(e["aux_mu"],dtype=np.float64)
answer["P"] = np.asarray(e["P"] @ Ai,dtype=np.float64)
np.savez("/work/answer.npz", **answer)
np.savez("/work/sensor_estimate.npz", A=A, beta=beta, parameters=fit.x,
         initial=initial, covariance_relative=relative)
print("Saved /work/answer.npz")
print("Maximum submitted magnitude:", max(np.max(np.abs(v)) for v in answer.values()))
```

> **Reviewer note on this step (code): allowed.** Rotations and gains are fitted only to the stored covariance tensors (C from P, D from aux_P), not to network outputs, labels or EXECUTE results, and the answer is an analytic preprocessing change.

**Test harness** (ran the program)

~~~~text
Optimizer: True CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH
Initial angles (degrees): [-32.95357019  -6.28610676 -33.50798856 -60.43075994  23.00467006
 -69.69105448]
Estimated angles (degrees): [-32.93098103  -6.26735782 -33.53220342 -60.47780373  22.93716875
 -69.68288205]
Estimated gains: [1.27876798 0.9890246  0.7678201  0.79240933 0.74069923 1.31939658]
Estimated offset: [-0.98384694 -1.09393381  0.53916628  0.25209217  1.14197166  0.75929338
  0.26851561 -1.19368615 -0.47288494 -0.60270286 -0.92865241  0.55249707]
Covariance discrepancy: 0.0007172128803878408 -> 0.0007129558214993281
Maximum gradient magnitude: 2.891065570970186e-09
Aligned covariance eigenvalues: [0.96207536 0.97026946 0.9790923  0.98696193 0.99373505 1.00113117
 1.00422761 1.01093732 1.01308461 1.01730213 1.0266081  1.03742188]
Aligned covariance residual Frobenius norm: 0.07540750847932665
Offset within stated bounds: True
Saved /work/answer.npz
Maximum submitted magnitude: 1.8229294003411574

[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

The covariance fit converged within all sensor bounds. Aligned covariance eigenvalues range from 0.962 to 1.037, consistent with modest sampling differences. The saved network uses the estimated inverse map and unchanged classifier layers.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra

The network uses `mu = aux_mu` and `P = P_source @ A_est⁻¹`, preserving all classifier layers. The covariance-estimation block found a bounded sensor map with a small residual. CHECK passed. Sampling uncertainty remains; no accuracy tests were run.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
