# Conversation: Adapt a classifier to an unknown sensor change (helper network only), case 08

| | |
|---|---|
| Task | [Adapt a classifier to an unknown sensor change](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 0 of 50 |
| Thinking time | 7 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Reconstructed source covariance C and new covariance D from P and aux_P, got closed-form initial angles and gains per pair from the 2x2 blocks, then refined all 12 parameters with an L-BFGS-B Gaussian two-sample covariance-matching objective (Reply 2). It then re-solved jointly with offsets bounded to |beta|<=1.5, because the mean-derived beta_11 was 1.5213 (Reply 3). The answer sets mu' = A mu + beta and P' = P A^-1, leaving W1..b3 unchanged.

**Rule check (followed the rules):** The solver estimated the sensor transform only from the normalization statistics (mu, P, aux_mu, aux_P) and transported the source network analytically. No network was run outside EXECUTE and nothing was fitted to network behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll reconstruct both training covariances from the normalization matrices, then estimate the allowed sensor transform using those statistics only.

```python
# WHY: Inspect the supplied normalization statistics and coordinate pairs; no network is evaluated.
import numpy as np
from scipy.linalg import eigh
np.set_printoptions(precision=6, suppress=True, linewidth=150)
print("keys:", sorted(W.keys()))
pairs = np.asarray(W["planes"], dtype=int)
P = W["P"]
Q = W["aux_P"]
Pi = np.linalg.inv(P)
Qi = np.linalg.inv(Q)
C = Pi @ Pi.T
D = Qi @ Qi.T
print("planes:\n", pairs)
print("source mean:", W["mu"])
print("auxiliary mean:", W["aux_mu"])
print("symmetry errors:", np.linalg.norm(P-P.T), np.linalg.norm(Q-Q.T))
print("source covariance eigenvalues:", eigh(C, eigvals_only=True))
print("new covariance eigenvalues:", eigh(D, eigvals_only=True))
print("source covariance:\n", C)
print("new covariance:\n", D)
for k, pair in enumerate(pairs):
    cs = C[np.ix_(pair,pair)]
    ds = D[np.ix_(pair,pair)]
    print("pair", k, "source eigs", eigh(cs,eigvals_only=True),
          "new eigs", eigh(ds,eigvals_only=True),
          "trace-based gain", np.sqrt(np.trace(ds)/np.trace(cs)))
np.savez("/work/moments.npz", C=C, D=D, pairs=pairs)
```

> **Reviewer note on this step (code): allowed.** Rebuilds covariances from the supplied normalization weights and inspects them; no network output or activation is computed.

**Test harness** (ran the program)

~~~~text
keys: ['P', 'W1', 'W2', 'W3', 'aux_P', 'aux_W1', 'aux_W2', 'aux_W3', 'aux_b1', 'aux_b2', 'aux_b3', 'aux_mu', 'b1', 'b2', 'b3', 'mu', 'planes']
planes:
 [[ 4  5]
 [11  7]
 [ 0  2]
 [ 6  3]
 [ 9  1]
 [ 8 10]]
source mean: [ 0.487309 -0.422698 -0.677304  0.083336  0.019339  0.976265  0.524218  0.323798 -0.839468  0.700882 -0.877244 -0.466977]
auxiliary mean: [-1.372342 -0.660574 -1.532319 -0.046308  0.652477  1.106117 -0.639351  0.224895 -0.286866  1.009349  0.279336  1.389748]
symmetry errors: 1.5751618120657367e-16 3.8091014328302396e-16
source covariance eigenvalues: [0.593514 0.710661 0.751534 0.957542 1.12291  1.247056 3.418114 4.394186 4.881875 5.50867  6.14839  6.863119]
new covariance eigenvalues: [0.299965 0.436749 0.521958 0.599764 0.674103 0.929732 1.664    2.362328 2.960686 3.419978 4.835869 4.958799]
source covariance:
 [[ 4.222222 -0.19218   2.641192  0.07975   0.338455  0.209345  0.129607 -0.264486 -0.147462 -0.407014 -0.044256  0.013464]
 [-0.19218   1.414459 -0.113727 -0.016109  0.022434 -0.002629 -0.193071  0.099404 -0.034459  1.320417 -0.138557 -0.011162]
 [ 2.641192 -0.113727  3.460469  0.007311  0.239881  0.086075 -0.070991 -0.260244 -0.151902 -0.123173 -0.024658 -0.124043]
 [ 0.07975  -0.016109  0.007311  0.646689  0.006532  0.011374 -0.30636   0.055103 -0.094883 -0.111078 -0.094974 -0.063291]
 [ 0.338455  0.022434  0.239881  0.006532  4.691448  1.912754 -0.092927  0.252044  0.105882  0.114456 -0.023353  0.008884]
 [ 0.209345 -0.002629  0.086075  0.011374  1.912754  1.700253 -0.064422  0.142838  0.202411 -0.099048  0.070906  0.010869]
 [ 0.129607 -0.193071 -0.070991 -0.30636  -0.092927 -0.064422  3.585694 -0.566309 -0.127793 -0.087884 -0.245529  0.077637]
 [-0.264486  0.099404 -0.260244  0.055103  0.252044  0.142838 -0.566309  5.027074  0.238874  0.208216  0.350327 -0.302128]
 [-0.147462 -0.034459 -0.151902 -0.094883  0.105882  0.202411 -0.127793  0.238874  3.779625 -0.29795   2.346645  0.138924]
 [-0.407014  1.320417 -0.123173 -0.111078  0.114456 -0.099048 -0.087884  0.208216 -0.29795   4.090363  0.012982  0.041831]
 [-0.044256 -0.138557 -0.024658 -0.094974 -0.023353  0.070906 -0.245529  0.350327  2.346645  0.012982  2.825957  0.207984]
 [ 0.013464 -0.011162 -0.124043 -0.063291  0.008884  0.010869  0.077637 -0.302128  0.138924  0.041831  0.207984  1.153317]]
new covariance:
 [[ 3.275413 -0.28307   0.027229  0.022912  0.127195  0.273691 -0.029811 -0.136923 -0.111777 -0.021565  0.109772 -0.137384]
 [-0.28307   4.706586  0.114786 -0.131655  0.104379 -0.038468  0.004291  0.099001 -0.09585   0.437883  0.148653  0.112277]
 [ 0.027229  0.114786  0.589826 -0.068667  0.013332 -0.050904 -0.00985   0.018637 -0.000577  0.036875  0.012721 -0.046019]
 [ 0.022912 -0.131655 -0.068667  1.205746 -0.038998 -0.062008  0.714722 -0.192513 -0.117213  0.061836  0.018537 -0.120986]
 [ 0.127195  0.104379  0.013332 -0.038998  1.77832   1.851056 -0.018286  0.066938 -0.018316  0.040543 -0.019378  0.050872]
 [ 0.273691 -0.038468 -0.050904 -0.062008  1.8510
... [1513 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The covariances have strong directional structure in every pair. I’ll estimate the rotations and gains with a symmetric covariance-matching objective, then check whether the implied offsets respect their bounds.

```python
# WHY: Estimate the sensor transform from normalization covariances only, using the allowed block structure.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=9, suppress=True, linewidth=150)
M = np.load("/work/moments.npz")
C, D, pairs = M["C"], M["D"], M["pairs"]
m, mp = W["mu"], W["aux_mu"]
J2 = np.array([[0., -1.], [1., 0.]])
limit = 4*np.pi/9
bounds = [(-limit, limit)]*6 + [(-.4, .4)]*6

def matrix(p):
    A = np.zeros((12,12))
    for k, idx in enumerate(pairs):
        t, l = p[k], p[6+k]
        r = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        A[np.ix_(idx,idx)] = np.exp(l)*r
    return A

constant = .5*(np.linalg.slogdet(C)[1]+np.linalg.slogdet(D)[1])+12*np.log(2)
def objective(p):
    A = matrix(p)
    K = A @ C @ A.T + D
    val = np.linalg.slogdet(K)[1] - 2*np.sum(p[6:]) - constant
    GA = 2*np.linalg.solve(K, A@C)
    grad = np.empty(12)
    for k,idx in enumerate(pairs):
        block = A[np.ix_(idx,idx)]
        gb = GA[np.ix_(idx,idx)]
        grad[k] = np.sum(gb*(J2@block))
        grad[6+k] = np.sum(gb*block)-2
    return val, grad

p0 = np.zeros(12)
for k,idx in enumerate(pairs):
    cb, db = C[np.ix_(idx,idx)], D[np.ix_(idx,idx)]
    zc = cb[0,0]-cb[1,1]+2j*cb[0,1]
    zd = db[0,0]-db[1,1]+2j*db[0,1]
    p0[k] = np.clip(.5*np.angle(zd/zc), -limit, limit)
    p0[6+k] = np.clip(.25*(np.linalg.slogdet(db)[1]-np.linalg.slogdet(cb)[1]), -.4, .4)
result = minimize(objective, p0, jac=True, bounds=bounds, method="L-BFGS-B",
                  options={"ftol":1e-15, "gtol":1e-11, "maxiter":2000, "maxls":40})
A = matrix(result.x)
beta = mp-A@m
Ai = np.linalg.inv(A)
E = W["P"] @ (Ai@D@Ai.T-C) @ W["P"].T
print("initial angles (degrees):", np.rad2deg(p0[:6]))
print("initial gains:", np.exp(p0[6:]))
print("optimized angles (degrees):", np.rad2deg(result.x[:6]))
print("optimized gains:", np.exp(result.x[6:]))
print("optimizer:", result.success, result.message, "gradient max", np.max(np.abs(result.jac)))
print("covariance objective, initial/final:", objective(p0)[0], result.fun)
print("implied offsets:", beta)
print("offset bound violations:", np.maximum(np.abs(beta)-1.5,0))
print("whitened covariance residual Frobenius norm:", np.linalg.norm(E))
print("whitened covariance residual eigenvalues:", np.linalg.eigvalsh(E))
print("Gaussian two-sample covariance discrepancy (66 nominal df):", 2*40000*result.fun)
np.savez("/work/transform_cov.npz", p=result.x, p0=p0, A=A, beta=beta, E=E)
```

> **Reviewer note on this step (code): allowed.** Fits the transform parameters to covariances derived from P and aux_P, which are weights and summary statistics, not network behavior.

**Test harness** (ran the program)

~~~~text
initial angles (degrees): [ 33.141620626 -35.41081859  -40.316250573  57.232968893  61.129117497 -68.404647539]
initial gains: [0.933223667 0.683676863 0.709175867 0.706680771 1.014104726 0.743403363]
optimized angles (degrees): [ 33.102899564 -35.457041641 -40.306833352  57.324372013  61.050660623 -68.246034936]
optimized gains: [0.933184005 0.683183844 0.709124441 0.706765798 1.014962002 0.743849754]
optimizer: True CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH gradient max 1.3146642663386388e-08
covariance objective, initial/final: 0.0011857080635504502 0.0011693568315411795
implied offsets: [-1.325172999 -1.075393354 -0.942514165 -0.389970438  1.134915891  0.333095202 -0.789799368 -0.140362222  0.550630313  0.289606051 -0.058786975
  1.521290142]
offset bound violations: [0.          0.          0.          0.          0.          0.          0.          0.          0.          0.          0.          0.021290142]
whitened covariance residual Frobenius norm: 0.09671862181907918
whitened covariance residual eigenvalues: [-0.043652463 -0.037706303 -0.02717685  -0.016766747 -0.013079941 -0.005407067  0.006455269  0.009971289  0.020346225  0.030606286  0.036811816
  0.044274624]
Gaussian two-sample covariance discrepancy (66 nominal df): 93.54854652329436

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

The covariance estimate is well determined, but one mean-derived offset exceeds 1.5 by 0.0213. I’ll enforce the offset bounds in a joint mean/covariance estimate and absorb its inverse into the source normalization.

```python
# WHY: Enforce all stated sensor bounds using stored means/covariances, then analytically transport the source network.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=10, suppress=True, linewidth=150)
M = np.load("/work/moments.npz")
T = np.load("/work/transform_cov.npz")
C, D, pairs = M["C"], M["D"], M["pairs"]
m, mp = W["mu"], W["aux_mu"]
J2 = np.array([[0., -1.], [1., 0.]])
constant = .5*(np.linalg.slogdet(C)[1]+np.linalg.slogdet(D)[1])+12*np.log(2)
limit = 4*np.pi/9
bounds = [(-limit, limit)]*6 + [(-.4, .4)]*6 + [(-1.5,1.5)]*12

def matrix(p):
    A = np.zeros((12,12))
    for k, idx in enumerate(pairs):
        t, l = p[k], p[6+k]
        A[np.ix_(idx,idx)] = np.exp(l)*np.array([
            [np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return A

def objective(p):
    A = matrix(p)
    delta = mp - A@m - p[12:]
    # Profile the unknown common population mean and covariance.
    K = A@C@A.T + D + .5*np.outer(delta,delta)
    Ki_delta = np.linalg.solve(K,delta)
    GA = 2*np.linalg.solve(K,A@C) - np.outer(Ki_delta,m)
    grad = np.empty(24)
    for k,idx in enumerate(pairs):
        block = A[np.ix_(idx,idx)]
        gb = GA[np.ix_(idx,idx)]
        grad[k] = np.sum(gb*(J2@block))
        grad[6+k] = np.sum(gb*block)-2
    grad[12:] = -Ki_delta
    val = np.linalg.slogdet(K)[1] - 2*np.sum(p[6:12]) - constant
    return val, grad

p0 = np.r_[T["p"], np.clip(T["beta"],-1.5,1.5)]
result = minimize(objective, p0, jac=True, bounds=bounds, method="L-BFGS-B",
                  options={"ftol":1e-15, "gtol":1e-10, "maxiter":3000, "maxls":50})
p = result.x
A = matrix(p)
beta = p[12:].copy()
mu_new = A@m + beta
P_new = np.linalg.solve(A.T,W["P"].T).T
answer = {
    "mu": np.asarray(mu_new,dtype=np.float64),
    "P": np.asarray(P_new,dtype=np.float64),
}
for name in ["W1","b1","W2","b2","W3","b3"]:
    answer[name] = np.array(W[name],dtype=np.float64,copy=True)
for name,a in answer.items():
    assert np.all(np.isfinite(a)) and np.max(np.abs(a)) <= 1e6
np.savez("/work/answer.npz", **answer)
np.savez("/work/transform_final.npz", p=p, A=A, beta=beta,
         objective=np.array(result.fun), delta=mp-mu_new)

projected_grad = result.jac.copy()
for k,(lo,hi) in enumerate(bounds):
    if p[k] <= lo+1e-10 and projected_grad[k] > 0:
        projected_grad[k] = 0
    if p[k] >= hi-1e-10 and projected_grad[k] < 0:
        projected_grad[k] = 0
print("optimizer:", result.success, result.message)
print("max projected gradient:", np.max(np.abs(projected_grad)))
print("angles (degrees):", np.rad2deg(p[:6]))
print("gains:", np.exp(p[6:12]))
print("offsets:", beta)
print("mean adjustment from auxiliary mean:", mu_new-mp)
print("angle change from covariance-only (degrees):", np.rad2deg(p[:6]-T["p"][:6]))
print("relative gain change:", np.exp(p[6:12]-T["p"][6:])-1)
print("affine linear identity max error:", np.max(np.abs(P_new@A-W["P"])))
print("affine constant identity max error:",
      np.max(np.abs(P_new@(beta-mu_new)+W["P"]@m)))
print("downstream tensors unchanged:",
      all(np.array_equal(answer[k],W[k]) for k in ["W1","b1","W2","b2","W3","b3"]))
print("saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Joint estimation uses only means and covariances from the weights, then analytically absorbs the inverse transform into mu and P; no execution and no fitting to behavior.

**Test harness** (ran the program)

~~~~text
optimizer: True CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH
max projected gradient: 1.9983290577840762e-08
angles (degrees): [ 33.1029338619 -35.6104377849 -40.30564261    57.3261405769  61.0505396965 -68.2456270539]
gains: [0.9331846546 0.6827701299 0.7091249009 0.706761154  1.0149629706 0.7438566526]
offsets: [-1.322496965  -1.0776167152 -0.9415702687 -0.3876331218  1.1339078824  0.3309563936 -0.7885539186 -0.1564413537  0.5462355596  0.2890976486
 -0.0579642754  1.5         ]
mean adjustment from auxiliary mean: [ 0.0026882606 -0.0022244848  0.0009425336  0.0023397016 -0.0010088066 -0.0021385594  0.0012338525 -0.0159496672 -0.0044049278 -0.0005068399
  0.0008198737 -0.0202327147]
angle change from covariance-only (degrees): [ 0.0000342976 -0.1533961441  0.0011907422  0.001768564  -0.0001209268  0.000407882 ]
relative gain change: [ 0.000000696  -0.0006055682  0.0000006488 -0.0000065707  0.0000009543  0.0000092744]
affine linear identity max error: 2.220446049250313e-16
affine constant identity max error: 2.220446049250313e-16
downstream tensors unchanged: True
saved /work/answer.npz

[passes left 50 of 50; replies left 87 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 4: Astra

The inverse transform is absorbed into `mu` and `P`; all downstream weights remain unchanged. The transport block verified the affine identities to \(2.3\times10^{-16}\). I’ll check the file format now.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 5: Astra

Submitting the source network with inverse sensor preprocessing estimated from normalization statistics. The transport block verified affine identities within \(2.3\times10^{-16}\); CHECK passed.

Finite-sample estimation uncertainty remains. No accuracy tests were run.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
