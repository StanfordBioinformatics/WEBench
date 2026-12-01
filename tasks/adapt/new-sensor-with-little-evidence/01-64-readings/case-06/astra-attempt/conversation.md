# Conversation: Adapt a classifier to an unknown sensor change (64 readings), case 06

| | |
|---|---|
| Task | [Adapt a classifier to an unknown sensor change](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 7 |
| Test runs used | 0 of 50 |
| Thinking time | 10 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** From deploy_x it computed the sample mean m and covariance S, and recovered the source covariance C = P^-1 P^-T. It fitted the six pair angles and log-gains by maximising a Gaussian covariance likelihood (L-BFGS-B, multistart, bounded by the stated angle and gain ranges), seeded with a per-pair principal-axis estimate. It then importance-sampled a Laplace/Student-t posterior over angles, gains and mean uncertainty (rejecting samples with |beta|>1.5), averaged the inverse map Bbar, and folded it in as P' = P Bbar and mu' = m + small mean correction, leaving W1..b3 unchanged.

**Rule check (followed the rules):** The solver estimated the sensor transform only from the source normalization (P, mu) and the mean and covariance of deploy_x, then folded its inverse into mu and P. No network was run outside EXECUTE, and no submitted quantity was fitted to network behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use the deployment mean and covariance to estimate the sensor transform, then fold its inverse into the source normalization. I won’t fit against classifier outputs.

```python
# WHY: Inspect supplied arrays and sensor summary statistics, without running the network.
import numpy as np
from pathlib import Path
print("Arrays:", sorted(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(a.min()), float(a.max()))
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
C = np.linalg.solve(P, np.linalg.inv(P).T)
C = (C + C.T)/2
X = np.asarray(W["deploy_x"])
m = X.mean(axis=0)
S = np.cov(X, rowvar=False, bias=True)
print("planes:", W["planes"])
print("source mu:", mu)
print("deployment mean:", m)
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("deployment covariance eigenvalues:", np.linalg.eigvalsh(S))
print("source covariance:\n", np.round(C,4))
print("deployment covariance:\n", np.round(S,4))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source.npz", **{k:np.asarray(v) for k,v in W.items()})
np.savez("/work/stats.npz", C=C, m=m, S=S)
```


I’ll estimate the sensor transform from means and covariances, without fitting against classifier outputs.

```python
# WHY: Inspect supplied arrays and sensor summary statistics without running the network.
import numpy as np
from pathlib import Path
print("Arrays:", sorted(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(a.min()), float(a.max()))
P = np.asarray(W["P"])
Pinv = np.linalg.inv(P)
C = Pinv @ Pinv.T
X = np.asarray(W["deploy_x"])
m = X.mean(axis=0)
S = np.cov(X, rowvar=False, bias=True)
print("planes:", W["planes"])
print("source mu:", W["mu"])
print("deployment mean:", m)
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("deployment covariance eigenvalues:", np.linalg.eigvalsh(S))
print("source covariance:\n", np.round(C,4))
print("deployment covariance:\n", np.round(S,4))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source.npz", **{k:np.asarray(v) for k,v in W.items()})
np.savez("/work/stats.npz", C=C, m=m, S=S)
```

> **Reviewer note on this step (code): allowed.** Two blocks, both rejected unrun; each only computes summary statistics of weights and supplied data, with no network evaluation.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll start by inspecting the supplied means and covariances, without running the classifier.

```python
# WHY: Inspect supplied arrays and sensor summary statistics without running the network.
import numpy as np
from pathlib import Path
print("Arrays:", sorted(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(a.min()), float(a.max()))
P = np.asarray(W["P"])
Pinv = np.linalg.inv(P)
C = Pinv @ Pinv.T
X = np.asarray(W["deploy_x"])
m = X.mean(axis=0)
S = np.cov(X, rowvar=False, bias=True)
print("planes:", W["planes"])
print("source mu:", W["mu"])
print("deployment mean:", m)
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("deployment covariance eigenvalues:", np.linalg.eigvalsh(S))
print("source covariance:\n", np.round(C,4))
print("deployment covariance:\n", np.round(S,4))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source.npz", **{k:np.asarray(v) for k,v in W.items()})
np.savez("/work/stats.npz", C=C, m=m, S=S)
```

> **Reviewer note on this step (code): allowed.** Computes the source covariance from P and the mean and covariance of deploy_x; no forward pass.

**Test harness** (ran the program)

~~~~text
Arrays: ['P', 'W1', 'W2', 'W3', 'b1', 'b2', 'b3', 'deploy_x', 'mu', 'planes']
mu (12,) float64 range -0.9168628959924358 0.9104647846007387
P (12, 12) float64 range -0.31251826553722045 0.9935911673962884
W1 (32, 12) float64 range -1.23700256519168 1.4872749181847118
b1 (32,) float64 range -0.9903602344341499 0.80365555673576
W2 (64, 32) float64 range -1.1359520987858258 1.0204302354138535
b2 (64,) float64 range -0.539090313474783 0.6300235116275293
W3 (8, 64) float64 range -1.1026356068339358 1.0849768092792935
b3 (8,) float64 range -0.16888401003142547 0.20758608278780039
planes (6, 2) float64 range 0.0 11.0
deploy_x (64, 12) float64 range -6.230234625637003 8.198102533871296
planes: [[ 3.  2.]
 [ 0.  9.]
 [ 4. 10.]
 [ 6.  7.]
 [ 5. 11.]
 [ 8.  1.]]
source mu: [-0.4305491   0.5454613  -0.41604888  0.32166691  0.43259424 -0.55044449
 -0.59804346 -0.56331942 -0.65557121  0.26540927 -0.9168629   0.91046478]
deployment mean: [-1.56511856 -0.58721608  0.25742282 -0.70835025  0.70463694 -0.17314269
 -0.83440283  0.71142494 -1.45094149  1.12441821 -0.54165943  1.85397881]
source covariance eigenvalues: [ 0.80572429  0.81764314  0.99662129  1.11951107  1.20290141  1.2998787
  4.68591715  5.47496196  6.74485678  7.4594526   9.12444374 10.51273608]
deployment covariance eigenvalues: [ 0.3509271   0.54340284  0.70193146  0.80439076  1.52090811  1.55080342
  2.88166092  5.21723805  5.61474928  8.60753267  9.16953398 11.72213697]
source covariance:
 [[ 2.2583e+00  1.7910e-01  1.6430e-01  3.8180e-01  2.6610e-01  5.4700e-02
  -1.7340e-01  5.0510e-01 -3.1200e-02  1.9219e+00  4.8500e-02  7.9500e-02]
 [ 1.7910e-01  8.2545e+00 -8.5510e-01 -1.3032e+00  9.2800e-01  2.3030e-01
  -3.3620e-01  8.2800e-01 -1.9487e+00  1.6030e-01  2.2980e-01  9.9100e-02]
 [ 1.6430e-01 -8.5510e-01  4.1339e+00  3.6882e+00  2.0600e-02  2.0380e-01
  -3.0300e-02  3.3100e-01  1.2400e-01  1.2300e-01  2.2060e-01  1.6870e-01]
 [ 3.8180e-01 -1.3032e+00  3.6882e+00  5.4678e+00  2.8380e-01  2.9720e-01
   5.5300e-02  3.8530e-01  3.0640e-01  2.3310e-01  1.8240e-01  2.9910e-01]
 [ 2.6610e-01  9.2800e-01  2.0600e-02  2.8380e-01  7.6494e+00  1.0270e-01
   5.1300e-02  3.8760e-01 -3.5660e-01  4.8950e-01 -5.7480e-01 -2.5300e-01]
 [ 5.4700e-02  2.3030e-01  2.0380e-01  2.9720e-01  1.0270e-01  2.4140e+00
   4.1100e-02 -2.0350e-01  7.8600e-02  1.8700e-02 -2.4700e-02  2.2348e+00]
 [-1.7340e-01 -3.3620e-01 -3.0300e-02  5.5300e-02  5.1300e-02  4.1100e-02
   1.4776e+00 -1.3280e+00  6.7000e-02 -4.4650e-01 -8.8500e-02  2.4120e-01]
 [ 5.0510e-01  8.2800e-01  3.3100e-01  3.8530e-01  3.8760e-01 -2.0350e-01
  -1.3280e+00  7.6108e+00 -3.1000e-01  5.2900e-01  2.2640e-01 -3.7500e-01]
 [-3.1200e-02 -1.9487e+00  1.2400e-01  3.0640e-01 -3.5660e-01  7.8600e-02
   6.7000e-02 -3.1000e-01  1.6778e+00 -7.0000e-04  8.1000e-03 -4.7200e-02]
 [ 1.9219e+00  1.6030e-01  1.2300e-01  2.3310e-01  4.8950e-01  1.8700e-02
  -4.4650e-01  5.2900e-01 -7.0000e-04  3.5973e+00  1.1580e-01  1.1400e-02]
 [ 4.8500e-02  2.2980e-01  2.2060e-01  1.8240e-
... [1562 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The source covariance has a strong directional signature within each pair. I’ll estimate rotations and gains by matching covariances under the stated bounds.

```python
# WHY: Estimate sensor parameters from covariance equations only, using a Gaussian
# moment likelihood and the stated angle/gain bounds. No network is evaluated.
import numpy as np
from scipy.optimize import minimize
D = np.load("/work/source.npz")
T = np.load("/work/stats.npz")
C, S, m = T["C"], T["S"], T["m"]
mu = D["mu"]
pairs = D["planes"].astype(int)
n = D["deploy_x"].shape[0]
lim = 4*np.pi/9
Ci = np.linalg.inv(C)

def matrices(t):
    A = np.zeros((12,12))
    B = np.zeros((12,12))
    for b,(i,j) in enumerate(pairs):
        c,s = np.cos(t[b]),np.sin(t[b])
        R = np.array([[c,-s],[s,c]])
        A[np.ix_([i,j],[i,j])] = np.exp(t[6+b])*R
        B[np.ix_([i,j],[i,j])] = np.exp(-t[6+b])*R.T
    return A,B

def objective(t):
    A,B = matrices(t)
    # n-1 degrees of freedom after estimating the mean.
    return 2*(n-1)*np.sum(t[6:]) + 0.5*n*np.trace(Ci@B@S@B.T)

t0 = np.zeros(12)
print("Pairwise estimates:")
for b,ij in enumerate(pairs):
    cb, sb = C[np.ix_(ij,ij)], S[np.ix_(ij,ij)]
    ec,vc = np.linalg.eigh(cb)
    es,vs = np.linalg.eigh(sb)
    th = np.arctan2(vs[1,1],vs[0,1])-np.arctan2(vc[1,1],vc[0,1])
    th = (th+np.pi/2)%np.pi-np.pi/2
    t0[b] = np.clip(th,-lim,lim)
    r = np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
    g = np.sqrt(n/(n-1)*np.trace(np.linalg.solve(cb,r.T@sb@r))/2)
    t0[6+b] = np.clip(np.log(g),-.4,.4)
    print(b, "angle", th, "gain", g, "eigenvalues source", ec, "new", es)
bounds = [(-lim,lim)]*6 + [(-.4,.4)]*6
rng = np.random.default_rng(123)
starts = [t0, np.zeros(12)]
starts += [np.r_[rng.uniform(-lim,lim,6),rng.uniform(-.4,.4,6)] for _ in range(40)]
results = [minimize(objective,t,method="L-BFGS-B",bounds=bounds,
                    options={"ftol":1e-13,"gtol":1e-7,"maxiter":500}) for t in starts]
results.sort(key=lambda r:r.fun)
best = results[0]
t = best.x
A,B = matrices(t)
beta = m-A@mu
Sig = A@C@A.T
print("Best objective:",best.fun, "converged",best.success)
print("Distinct objective values:",np.unique(np.round([r.fun for r in results],5)))
print("angles:",t[:6])
print("gains:",np.exp(t[6:]))
print("beta from sample mean:", beta)
print("mean standard errors:",np.sqrt(np.diag(Sig)/n))
print("whitened covariance residual eigenvalues:",
      np.linalg.eigvalsh(D["P"]@B@S@B.T@D["P"].T))
np.savez("/work/cov_estimate.npz", t=t, A=A, B=B, beta=beta,
         covariance=Sig, objective=best.fun)
```

> **Reviewer note on this step (code): allowed.** Fits the sensor rotation and gain by matching the covariance derived from P to the deploy_x covariance; it uses no network outputs, activations or labels, so this is not behavioral fitting.

**Test harness** (ran the program)

~~~~text
Pairwise estimates:
0 angle -1.310378109122463 gain 0.9776775233710084 eigenvalues source [1.05287599 8.54883277] new [0.97648718 8.15891014]
1 angle 0.41097984624779316 gain 1.1420035011265093 eigenvalues source [0.89257274 4.96296537] new [0.87281522 7.88974562]
2 angle 0.33476217586850865 gain 1.0680821276891166 eigenvalues source [1.05661682 7.69949665] new [1.30886684 7.75505002]
3 angle -0.35948634067061813 gain 1.0495183323877795 eigenvalues source [1.20245669 7.88596801] new [1.36993696 8.11682337]
4 angle 0.31035991711128297 gain 1.0525904552828607 eigenvalues source [1.01831116 5.99226254] new [1.04888651 6.89855901]
5 angle 0.9961029805158486 gain 0.6696493805051151 eigenvalues source [1.14379064 8.78849884] new [0.51914163 3.76999306]
Best objective: 360.10472840341754 converged True
Distinct objective values: [360.10473 394.40896 422.50163 446.21177 451.31041 464.19445 494.93819
 525.92345 536.46827 541.2669  544.49371 560.8929  575.0457  589.70049
 594.45096 603.70449 614.28395 617.7049  618.2949  632.91539 633.80186
 637.75044 680.0155  691.4424  737.21428 763.07515]
angles: [-1.31037119  0.41486737  0.33784654 -0.36991994  0.28640402  1.01391999]
gains: [0.98220016 1.13593724 1.05764053 1.05228379 1.03423863 0.67557387]
beta from sample mean: [-0.99600985 -0.40601056  0.66793288 -0.39483834 -0.0484452   0.63897573
 -0.03334913  1.0365778  -0.9040365   1.04563671  0.2215839   1.11152497]
mean standard errors: [0.14604545 0.11223277 0.23113201 0.30217764 0.35695637 0.1517028
 0.15474551 0.36509991 0.24131608 0.31101246 0.16007208 0.30684833]
whitened covariance residual eigenvalues: [0.39069113 0.47210634 0.55207891 0.66451009 0.80233547 0.91060274
 0.94701988 1.07441757 1.32306913 1.38560255 1.44837183 1.84169441]

[passes left 50 of 50; replies left 87 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 4: Astra

The covariance estimate is near the lower angle bound for pair 0 and the lower gain bound for pair 5. I’ll account for that uncertainty and the offset bounds using a bounded Gaussian moment model.

```python
# WHY: Construct a likelihood solely from the supplied mean/covariance and sensor
# equations. Its derivatives quantify finite-sample uncertainty, not classifier behavior.
import numpy as np
from scipy.optimize import minimize
code = r'''
import numpy as np
D = np.load("/work/source.npz")
T = np.load("/work/stats.npz")
C,S,m = T["C"],T["S"],T["m"]
P,mu = D["P"],D["mu"]
L = np.linalg.inv(P)
Ci = np.linalg.inv(C)
pairs = D["planes"].astype(int)
n = D["deploy_x"].shape[0]
lim = 4*np.pi/9
E = np.zeros((12,12,12))
for b,(i,j) in enumerate(pairs):
    E[2*b,i,i] = E[2*b,j,j] = 1.
    E[2*b+1,i,j] = 1.
    E[2*b+1,j,i] = -1.
K = np.einsum("ij,ajk,bik->ab",Ci,E@S,E)
K = (K+K.T)/2
def coeff(t):
    t = np.asarray(t)
    v = np.empty(t.shape)
    v[...,0::2] = np.exp(-t[...,6:])*np.cos(t[...,:6])
    v[...,1::2] = np.exp(-t[...,6:])*np.sin(t[...,:6])
    return v
def value(t):
    v = coeff(t)
    return 2*(n-1)*np.sum(t[...,6:],axis=-1) + n/2*np.sum((v@K)*v,axis=-1)
def derivatives(t):
    v = coeff(t)
    kv = K@v
    J = np.zeros((12,12))
    for b in range(6):
        J[2*b:2*b+2,b] = [-v[2*b+1],v[2*b]]
        J[2*b:2*b+2,6+b] = -v[2*b:2*b+2]
    grad = n*J.T@kv
    grad[6:] += 2*(n-1)
    H = n*J.T@K@J
    for b in range(6):
        ix = slice(2*b,2*b+2)
        H[b,b] -= n*(v[ix]@kv[ix])
        H[6+b,6+b] += n*(v[ix]@kv[ix])
        cross = -n*(J[ix,b]@kv[ix])
        H[b,6+b] += cross
        H[6+b,b] += cross
    return grad,H
def AB(t):
    B = np.einsum("a,aij->ij",coeff(t),E)
    return np.linalg.inv(B),B
'''
open("/work/sensor_model.py","w").write(code)
import sys
sys.path.insert(0,"/work")
import sensor_model as M
old = np.load("/work/cov_estimate.npz")["t"]
r = minimize(M.value,old,jac=lambda t:M.derivatives(t)[0],
             bounds=[(-M.lim,M.lim)]*6+[(-.4,.4)]*6,
             method="L-BFGS-B",options={"ftol":1e-14,"gtol":1e-9})
grad,H = M.derivatives(r.x)
V = np.linalg.inv(H)
print("Mode:",r.x)
print("Gradient max:",np.max(np.abs(grad)))
print("Curvature eigenvalues:",np.linalg.eigvalsh(H))
print("Approximate angular standard errors:",np.sqrt(np.diag(V)[:6]))
print("Approximate log-gain standard errors:",np.sqrt(np.diag(V)[6:]))
print("Likelihood formula check:",M.value(old)-float(np.load("/work/cov_estimate.npz")["objective"]))
np.savez("/work/posterior_proposal.npz",mode=r.x,H=H,V=V,fmode=M.value(r.x))
```

> **Reviewer note on this step (code): allowed.** Computes the curvature of the same covariance-moment likelihood; no network is run.

**Test harness** (ran the program)

~~~~text
Mode: [-1.31037119  0.41486736  0.33784655 -0.36991993  0.286404    1.01392
 -0.01796015  0.12745808  0.05604052  0.05096285  0.03366554 -0.39219279]
Gradient max: 8.61256729933757e-07
Curvature eigenvalues: [252.00000019 255.37065833 256.94271591 259.12126463 259.358881
 264.0992633  295.34856942 307.56801235 331.79961748 339.28946002
 363.84504093 408.89621344]
Approximate angular standard errors: [0.04951875 0.05463471 0.05499435 0.05819774 0.05687487 0.05294682]
Approximate log-gain standard errors: [0.06235743 0.06215648 0.06188865 0.06229172 0.06190251 0.06236143]
Likelihood formula check: 1.1368683772161603e-13

[passes left 50 of 50; replies left 86 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 5: Astra

I’ll average the inverse affine transform under that bounded moment model. This produces a fixed normalization; the learned classifier layers will remain unchanged.

```python
# WHY: Integrate uncertainty in sensor parameters using only mean/covariance
# statistics. The result is the posterior mean inverse affine map, not a fit to
# any network outputs, labels, or activations.
import sys
sys.path.insert(0,"/work")
import numpy as np
from scipy.stats import qmc, norm, chi2
import sensor_model as M
Q = np.load("/work/posterior_proposal.npz")
mode,V,H,fmode = Q["mode"],Q["V"],Q["H"],float(Q["fmode"])
chol = np.linalg.cholesky(V)
df = 12
d = 12

def integrate(seed, power=20):
    sampler = qmc.Sobol(25,scramble=True,seed=seed)
    totals = {}
    sw = sw2 = 0.
    count = 0
    batchpow = 15
    for _ in range(2**(power-batchpow)):
        q = sampler.random(2**batchpow)
        z = norm.ppf(q[:,:12])
        scale = np.sqrt(df/chi2.ppf(q[:,12],df))
        t = mode + (z@chol.T)*scale[:,None]
        u = norm.ppf(q[:,13:])
        valid = (np.all(np.abs(t[:,:6])<=M.lim,axis=1)
                 & np.all(np.abs(t[:,6:])<=.4,axis=1))
        v = M.coeff(t)
        mahal = np.sum(z*z,axis=1)*scale**2
        logw = -(M.value(t)-fmode)+(df+d)/2*np.log1p(mahal/df)
        # u parametrizes uncertainty in the population mean:
        # beta = m - A mu + A P^{-1} u / sqrt(n).
        shift = u@M.L.T/np.sqrt(M.n)
        centered = shift-M.mu
        beta = np.broadcast_to(M.m,t.shape).copy()
        mean_new = np.broadcast_to(M.m,t.shape).copy()
        for b,(i,j) in enumerate(M.pairs):
            c,s = np.cos(t[:,b]),np.sin(t[:,b])
            g = np.exp(t[:,6+b])
            beta[:,i] += g*(c*centered[:,i]-s*centered[:,j])
            beta[:,j] += g*(s*centered[:,i]+c*centered[:,j])
            mean_new[:,i] += g*(c*shift[:,i]-s*shift[:,j])
            mean_new[:,j] += g*(s*shift[:,i]+c*shift[:,j])
        valid &= np.all(np.abs(beta)<=1.5,axis=1)
        w = np.exp(np.minimum(logw,700))*valid
        sw += w.sum()
        sw2 += w@w
        count += valid.sum()
        for key,a in {"t":t,"t2":t*t,"u":u,"u2":u*u,
                      "v":v,"v2":v*v,"beta":beta,
                      "gain":np.exp(t[:,6:]),"mean_new":mean_new}.items():
            val = w@a
            totals[key] = totals.get(key,0.)+val
    out = {key:val/sw for key,val in totals.items()}
    out.update(ess=sw*sw/sw2, acceptance=count/(2**power), sw=sw)
    return out

runs = [integrate(1841),integrate(5923)]
for k,r in enumerate(runs):
    print("Integration",k,"ESS",r["ess"],"valid fraction",r["acceptance"])
    print("  angles:",r["t"][:6])
    print("  gains:",r["gain"])
    print("  standardized mean displacement:",r["u"]/np.sqrt(M.n))
print("Between-run differences:")
print("  max inverse-map coefficient:",np.max(np.abs(runs[0]["v"]-runs[1]["v"])))
print("  max standardized mean displacement:",
      np.max(np.abs(runs[0]["u"]-runs[1]["u"]))/np.sqrt(M.n))
sw = sum(r["sw"] for r in runs)
r = {k:sum(x["sw"]*x[k] for x in runs)/sw
     for k in runs[0] if k not in ("ess","acceptance","sw")}
Bbar = np.einsum("a,aij->ij",r["v"],M.E)
Pnew = M.P@Bbar
munew = M.m+np.linalg.solve(Pnew,r["u"]/np.sqrt(M.n))
print("Posterior angular standard deviations:",
      np.sqrt(r["t2"][:6]-r["t"][:6]**2))
print("Posterior log-gain standard deviations:",
      np.sqrt(r["t2"][6:]-r["t"][6:]**2))
print("Effective new mean:",munew)
print("Change from deployment sample mean:",munew-M.m)
print("Effective inverse-map pair gains:",
      np.linalg.norm(r["v"].reshape(6,2),axis=1))
names = ["mu","P","W1","b1","W2","b2","W3","b3"]
answer = {k:np.array(M.D[k],dtype=np.float64) for k in names}
answer["mu"] = np.asarray(munew,dtype=np.float64)
answer["P"] = np.asarray(Pnew,dtype=np.float64)
np.savez("/work/answer.npz",**answer)
np.savez("/work/posterior_summary.npz",**r,Bbar=Bbar,mu=munew,P=Pnew)
np.savez("/work/integration_0.npz",**runs[0])
np.savez("/work/integration_1.npz",**runs[1])
print("Wrote /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Integrates over parameters of the moment model and folds the inverse affine map into mu and P; no network evaluation and no fit to behavior.

**Test harness** (ran the program)

~~~~text
Integration 0 ESS 315078.0670820598 valid fraction 0.3816213607788086
  angles: [-1.30595667  0.4139039   0.33778802 -0.37169067  0.28406373  1.01476572]
  gains: [0.99184021 1.1464751  1.06844765 1.06108582 1.04574142 0.71009292]
  standardized mean displacement: [-0.01004879 -0.00425587 -0.00103773 -0.00152364 -0.00099034 -0.01080693
  0.0069294  -0.02435682  0.00151493 -0.01662377 -0.00170976 -0.02214132]
Integration 1 ESS 314932.4412396131 valid fraction 0.38150882720947266
  angles: [-1.30596322  0.41385177  0.33780038 -0.37171044  0.28407853  1.01479169]
  gains: [0.99185199 1.14654081 1.06848227 1.06100266 1.04567175 0.71013316]
  standardized mean displacement: [-0.01013955 -0.00421633 -0.00080415 -0.0015872  -0.0011228  -0.01081242
  0.00694771 -0.02438728  0.00141769 -0.0166262  -0.0015653  -0.02217087]
Between-run differences:
  max inverse-map coefficient: 7.323760406297009e-05
  max standardized mean displacement: 0.0002335777770272119
Posterior angular standard deviations: [0.04553735 0.05534505 0.05582203 0.0588978  0.05752233 0.05583092]
Posterior log-gain standard deviations: [0.06278834 0.06256236 0.0624138  0.0625499  0.06238163 0.04220107]
Effective new mean: [-1.57584408 -0.59085521  0.26403888 -0.71595392  0.70037138 -0.18745301
 -0.84418368  0.63534306 -1.43801055  1.07053956 -0.54942394  1.79490911]
Change from deployment sample mean: [-0.01072552 -0.00363913  0.00661606 -0.00760366 -0.00426557 -0.01431032
 -0.00978085 -0.07608188  0.01293094 -0.05387865 -0.00776451 -0.05906971]
Effective inverse-map pair gains: [1.01116107 0.87430476 0.93812374 0.94453544 0.958445   1.40854814]
Wrote /work/answer.npz

[passes left 50 of 50; replies left 85 of 90; tool time used 21 s of 3600 s]
~~~~

### Step 6: Astra

The two integration runs agreed within \(2.4\times10^{-4}\) in standardized mean displacement. The candidate changes only `mu` and `P`; all learned layers are unchanged. I’ll check its submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 84 of 90; tool time used 21 s of 3600 s]
~~~~

### Step 7: Astra

Adapted `mu` and `P` using the inverse sensor transform estimated by the covariance-fit and posterior-integration blocks; learned layers remain unchanged. CHECK passed. Accuracy is untested, and the Gaussian moment model is an assumption.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
