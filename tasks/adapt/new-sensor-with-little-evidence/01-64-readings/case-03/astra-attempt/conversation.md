# Conversation: Adapt a classifier to an unknown sensor change (64 readings), case 03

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

**What Astra did:** The solver computed the source covariance C = P^-1 P^-T and the deploy mean and covariance S from the 64 readings. It fitted the 6 angles and 6 log-gains by bounded Gaussian maximum likelihood of S against A C A^T, initialised from per-pair principal axes, then importance-sampled a posterior over angles, gains and the source-mean error, keeping only samples with |beta| <= 1.5. From that posterior it built a linear estimator L = (Vpred^-1 Abar C)^T and a predictive mean mpred, and submitted mu' = mpred, P' = P L with all learned layers unchanged.

**Rule check (followed the rules):** The solver estimated the sensor map only by matching the weight-derived source covariance to the deploy-data mean and covariance, then folded the correction into mu and P. No forward pass, EXECUTE call or fitting to network behavior occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll estimate the sensor transformation from the supplied mean and covariance evidence, then compose its inverse into the network’s normalization. I won’t use network outputs or activations to fit the transformation.

```python
# WHY: Inspect the source normalization and deployment summary statistics to assess the moment-based sensor transformation.
import numpy as np
from pathlib import Path
print("arrays:", sorted(W.keys()))
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
X = np.asarray(W["deploy_x"])
C = np.linalg.inv(P) @ np.linalg.inv(P).T
m = X.mean(axis=0)
S = np.cov(X, rowvar=False, ddof=1)
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("planes:", W["planes"])
print("source mean:", mu)
print("deployment mean:", m)
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("deployment covariance eigenvalues:", np.linalg.eigvalsh(S))
print("source standard deviations:", np.sqrt(np.diag(C)))
print("deployment standard deviations:", np.sqrt(np.diag(S)))
print("source covariance:\n", C)
print("deployment covariance:\n", S)
print("source weight norms:", {k: float(np.linalg.norm(W[k])) for k in ("W1","b1","W2","b2","W3","b3")})
np.savez("/work/source_arrays.npz", **{k:np.array(v) for k,v in W.items()})
np.savez("/work/moments.npz", C=C, m=m, S=S)
```


I’ll estimate the sensor map from mean and covariance evidence, then compose its inverse into the normalization. I won’t fit against network outputs or activations.

```python
# WHY: Inspect source and deployment moments to assess the moment-based sensor transformation.
import numpy as np
print("arrays:", sorted(W.keys()))
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
X = np.asarray(W["deploy_x"])
Pinv = np.linalg.inv(P)
C = Pinv @ Pinv.T
m = X.mean(axis=0)
S = np.cov(X, rowvar=False, ddof=1)
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("planes:", W["planes"])
print("source mean:", mu)
print("deployment mean:", m)
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("deployment covariance eigenvalues:", np.linalg.eigvalsh(S))
print("source standard deviations:", np.sqrt(np.diag(C)))
print("deployment standard deviations:", np.sqrt(np.diag(S)))
print("source covariance:\n", C)
print("deployment covariance:\n", S)
print("source weight norms:", {k: float(np.linalg.norm(W[k])) for k in ("W1","b1","W2","b2","W3","b3")})
np.savez("/work/source_arrays.npz", **{k:np.array(v) for k,v in W.items()})
np.savez("/work/moments.npz", C=C, m=m, S=S)
```

> **Reviewer note on this step (code): allowed.** Both blocks compute only weight-derived and data-moment quantities, and neither ran.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll estimate the sensor map from mean and covariance evidence, then compose its inverse into the normalization, without fitting network outputs or activations.

```python
# WHY: Inspect source and deployment moments to assess the moment-based sensor transformation.
import numpy as np
print("arrays:", sorted(W.keys()))
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
X = np.asarray(W["deploy_x"])
Pinv = np.linalg.inv(P)
C = Pinv @ Pinv.T
m = X.mean(axis=0)
S = np.cov(X, rowvar=False, ddof=1)
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("planes:", W["planes"])
print("source mean:", mu)
print("deployment mean:", m)
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("deployment covariance eigenvalues:", np.linalg.eigvalsh(S))
print("source standard deviations:", np.sqrt(np.diag(C)))
print("deployment standard deviations:", np.sqrt(np.diag(S)))
print("source covariance:\n", C)
print("deployment covariance:\n", S)
print("source weight norms:", {k: float(np.linalg.norm(W[k])) for k in ("W1","b1","W2","b2","W3","b3")})
np.savez("/work/source_arrays.npz", **{k:np.array(v) for k,v in W.items()})
np.savez("/work/moments.npz", C=C, m=m, S=S)
```

> **Reviewer note on this step (code): allowed.** It computes the source covariance from P and the deploy mean and covariance; no network is evaluated.

**Test harness** (ran the program)

~~~~text
arrays: ['P', 'W1', 'W2', 'W3', 'b1', 'b2', 'b3', 'deploy_x', 'mu', 'planes']
planes: [[ 3. 11.]
 [ 8.  7.]
 [ 2.  5.]
 [ 0.  1.]
 [ 9.  4.]
 [ 6. 10.]]
source mean: [-0.70226 -0.29156  0.49226 -0.4773  -0.31293 -0.49785  0.54986 -0.67495  0.27809 -0.14626  0.88574 -0.89493]
deployment mean: [-0.66706 -0.61235 -0.41393  2.11447 -1.89958 -0.09116  1.57301 -1.02084  0.11819 -0.37443  0.71793 -0.95313]
source covariance eigenvalues: [0.51167 0.66341 0.71467 0.79999 0.93528 1.03521 2.63943 3.14455 3.69639 4.46605 5.03459 6.99655]
deployment covariance eigenvalues: [ 0.27703  0.42271  0.62527  0.85856  1.07851  1.55653  1.8795   2.82986  3.05454  5.30476  6.8116  12.72786]
source standard deviations: [1.29753 1.89369 0.83177 1.09253 1.67786 1.61289 1.17308 1.29368 1.48212 1.40461 2.05117 2.57672]
deployment standard deviations: [1.52313 0.62186 1.17495 2.09054 2.68096 1.59044 1.22305 1.19993 1.17675 1.31622 3.39543 1.29243]
source covariance:
 [[ 1.68358  1.49982  0.0454   0.02379  0.27484 -0.25822  0.05625 -0.07479  0.01046  0.1891   0.09222 -0.20861]
 [ 1.49982  3.58605  0.11008  0.04087  0.38686 -0.24691  0.17689 -0.17595 -0.07151  0.06857  0.10149  0.38009]
 [ 0.0454   0.11008  0.69184 -0.02775 -0.02091 -0.40121 -0.08057 -0.0842   0.07117 -0.02331 -0.00141 -0.01778]
 [ 0.02379  0.04087 -0.02775  1.19361  0.13569 -0.31008 -0.02283  0.1327   0.13399  0.09861  0.16159  0.82152]
 [ 0.27484  0.38686 -0.02091  0.13569  2.81521  0.08426 -0.00382 -0.1136  -0.07191  1.44033  0.24184 -0.06685]
 [-0.25822 -0.24691 -0.40121 -0.31008  0.08426  2.60141  0.20401  0.13341 -0.00447  0.08359 -0.06655 -0.3123 ]
 [ 0.05625  0.17689 -0.08057 -0.02283 -0.00382  0.20401  1.37612 -0.01128  0.07147 -0.04805  1.42444 -0.3755 ]
 [-0.07479 -0.17595 -0.0842   0.1327  -0.1136   0.13341 -0.01128  1.67362  1.27314 -0.04127 -0.12943  0.21041]
 [ 0.01046 -0.07151  0.07117  0.13399 -0.07191 -0.00447  0.07147  1.27314  2.19667 -0.02346  0.08478  0.46336]
 [ 0.1891   0.06857 -0.02331  0.09861  1.44033  0.08359 -0.04805 -0.04127 -0.02346  1.97292 -0.0073   0.13055]
 [ 0.09222  0.10149 -0.00141  0.16159  0.24184 -0.06655  1.42444 -0.12943  0.08478 -0.0073   4.20729 -0.347  ]
 [-0.20861  0.38009 -0.01778  0.82152 -0.06685 -0.3123  -0.3755   0.21041  0.46336  0.13055 -0.347    6.63947]]
deployment covariance:
 [[ 2.31993 -0.13043  0.07042 -0.33646  0.2188   0.02769  0.30646 -0.51949 -0.24527  0.13467  0.18318  0.04305]
 [-0.13043  0.38671  0.01222 -0.27261 -0.46669  0.11906 -0.08702  0.14158  0.07513 -0.07116 -0.18253  0.11053]
 [ 0.07042  0.01222  1.38052  0.00644 -0.50459 -0.75131 -0.15087  0.08495  0.07583 -0.11381 -0.36715 -0.01634]
 [-0.33646 -0.27261  0.00644  4.37034  0.45481 -0.13806  0.01655  0.0524   0.05912 -0.61293  0.45109 -1.74804]
 [ 0.2188  -0.46669 -0.50459  0.45481  7.18753  0.59685 -0.13704 -0.12043  0.1574  -0.32249  2.09227  0.10482]
 [ 0.02769  0.11906 -0.75131 -0.13806  0.59685  2.5295   0.76167  0.07744  0.39946  0.25431 -1.11928 -0.30651]
 [ 0.30646 -0.08702 -0.1
... [892 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The source covariance has strong anisotropy within the stated pairs, which makes their rotations identifiable from second moments. I’ll solve those moment equations under the angle and gain bounds and examine the resulting uncertainty.

```python
# WHY: Estimate the bounded pairwise map solely from source/deployment covariance summaries; no network is evaluated.
import numpy as np
from scipy.optimize import minimize
from pathlib import Path
D = np.load("/work/source_arrays.npz")
M = np.load("/work/moments.npz")
C, S, m = M["C"], M["S"], M["m"]
planes = D["planes"].astype(int)
lim = 4*np.pi/9
q0 = np.zeros(12)
for b, inds in enumerate(planes):
    cb, sb = C[np.ix_(inds,inds)], S[np.ix_(inds,inds)]
    ec, vc = np.linalg.eigh(cb)
    es, vs = np.linalg.eigh(sb)
    t = np.arctan2(vs[1,-1],vs[0,-1])-np.arctan2(vc[1,-1],vc[0,-1])
    t = (t+np.pi/2)%np.pi-np.pi/2
    q0[b] = np.clip(t,-lim,lim)
    r = np.array([[np.cos(q0[b]),-np.sin(q0[b])],[np.sin(q0[b]),np.cos(q0[b])]])
    q0[6+b] = np.clip(.5*np.log(np.trace(np.linalg.solve(cb,r.T@sb@r))/2),-.4,.4)
    print("pair", b, inds, "eigenvalues", ec, es, "initial angle/gain", q0[b], np.exp(q0[6+b]))

code = r'''
import numpy as np
from scipy.optimize._numdiff import approx_derivative
D = np.load("/work/source_arrays.npz")
M = np.load("/work/moments.npz")
C, S, m = M["C"], M["S"], M["m"]
mu = D["mu"]
planes = D["planes"].astype(int)
n = D["deploy_x"].shape[0]
nu = n-1
lim = 4*np.pi/9
bounds = [(-lim,lim)]*6 + [(-.4,.4)]*6
def amap(q):
    A = np.zeros((12,12))
    for b,inds in enumerate(planes):
        t,g = q[b],np.exp(q[6+b])
        A[np.ix_(inds,inds)] = g*np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    return A
def objective(q, grad=True):
    A = amap(q)
    V = A @ C @ A.T
    iv = np.linalg.inv(V)
    sign, ld = np.linalg.slogdet(V)
    f = .5*nu*(ld+np.trace(iv@S))
    if not grad:
        return f
    G = .5*nu*(iv-iv@S@iv)
    J = np.array([[0.,-1.],[1.,0.]])
    dg = np.empty(12)
    for b, inds in enumerate(planes):
        E = np.zeros((12,12))
        E[np.ix_(inds,inds)] = J
        dV = E@V + V@E.T
        dg[b] = np.sum(G*dV)
        E[np.ix_(inds,inds)] = np.eye(2)
        dV = E@V + V@E.T
        dg[6+b] = np.sum(G*dV)
    return f,dg
def hessian(q):
    H = approx_derivative(lambda a:objective(a)[1],q,method="3-point")
    return (H+H.T)/2
'''
Path("/work/moment_model.py").write_text(code)
import sys
sys.path.insert(0,"/work")
import moment_model as mm
fit = minimize(mm.objective, q0, jac=True, bounds=mm.bounds, method="L-BFGS-B",
               options={"ftol":1e-14,"gtol":1e-9,"maxiter":500})
q = fit.x
A = mm.amap(q)
H = mm.hessian(q)
Q = np.linalg.inv(H)
beta = m - A@D["mu"]
np.set_printoptions(precision=6,suppress=True,linewidth=150)
print("covariance solution:", fit.success, fit.message, "objective",fit.fun)
print("angles radians:",q[:6])
print("angles degrees:",np.degrees(q[:6]))
print("gains:",np.exp(q[6:]))
print("implied offset:",beta)
print("local angle s.d.:",np.sqrt(np.diag(Q)[:6]))
print("local log-gain s.d.:",np.sqrt(np.diag(Q)[6:]))
print("offset mean s.e.:",np.sqrt(np.diag(A@C@A.T)/64))
print("Hessian eigenvalues:",np.linalg.eigvalsh(H))
np.savez("/work/covariance_solution.npz", q=q, A=A, beta=beta, H=H, Q=Q, q0=q0)
```

> **Reviewer note on this step (code): allowed.** The objective matches the weight-derived source covariance C, mapped by A, to the deploy covariance S; it uses no network outputs, activations or labels.

**Test harness** (ran the program)

~~~~text
pair 0 [ 3 11] eigenvalues [1.07238261 6.76070373] [0.81172757 5.22899877] initial angle/gain 1.2607133075919732 0.874750936458911
pair 1 [8 7] eigenvalues [0.63541456 3.23486875] [0.55171865 2.27286853] initial angle/gain 0.11730825864391026 0.8862552659127568
pair 2 [2 5] eigenvalues [0.6109717  2.68228389] [1.00922384 2.90078814] initial angle/gain 0.2600857592763297 1.169037222412036
pair 3 [0 1] eigenvalues [0.85878353 4.41085309] [0.37794674 2.32868963] initial angle/gain -1.1350677207568163 0.695715772299749
pair 4 [9 4] eigenvalues [0.89342621 3.89470792] [1.71344069 7.20652637] initial angle/gain 0.7020105740244902 1.3726196335841778
pair 5 [ 6 10] eigenvalues [0.78349418 4.79991108] [ 1.42564456 11.59916124] initial angle/gain 0.47742381267676315 1.4553581771367141
covariance solution: True CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH objective 620.1185785806156
angles radians: [ 1.247609  0.112838  0.288975 -1.151022  0.698787  0.454044]
angles degrees: [ 71.482703   6.465165  16.557034 -65.948704  40.037545  26.014821]
gains: [0.87077  0.897847 1.164916 0.693321 1.36736  1.441866]
implied offset: [-0.284028 -0.974583 -1.128861  1.507531 -1.443329  0.301337  1.420669 -0.446802 -0.198132 -0.49658  -0.777531 -0.311545]
local angle s.d.: [0.05642  0.074218 0.090612 0.06188  0.077047 0.052946]
local log-gain s.d.: [0.061776 0.062785 0.061992 0.062076 0.062386 0.062041]
offset mean s.e.: [0.18151  0.081447 0.15035  0.257471 0.336909 0.21731  0.160987 0.157329 0.154909 0.162392 0.394277 0.162823]
Hessian eigenvalues: [121.412502 168.24521  181.872428 252.       253.569102 255.141263 258.828394 262.606323 263.791337 268.489706 314.248371 358.741819]

[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

The covariance solution puts several gains and offsets near their allowed limits. I’ll account for those bounds by integrating uncertainty in the moment equations, using a Gaussian sampling approximation and uniform priors over the stated angle, log-gain, and offset ranges.

```python
# WHY: Integrate bounded sensor-parameter uncertainty using only mean/covariance equations, not network behavior.
import numpy as np
from scipy.special import ndtri, gammaln
from scipy.stats import qmc, chi2
import sys
sys.path.insert(0,"/work")
import moment_model as mm

D = np.load("/work/source_arrays.npz")
F = np.load("/work/covariance_solution.npz")
C, S, m, mu = mm.C, mm.S, mm.m, mm.mu
qhat, Q = F["q"], F["Q"]
planes = mm.planes
Ci = np.linalg.inv(C)
basis = np.zeros((12,12,12))
Jinv = np.array([[0.,1.],[-1.,0.]])
for b, inds in enumerate(planes):
    basis[b][np.ix_(inds,inds)] = np.eye(2)
    basis[b+6][np.ix_(inds,inds)] = Jinv
K = np.empty((12,12))
for i in range(12):
    for j in range(12):
        K[i,j] = np.trace(Ci @ basis[i] @ S @ basis[j].T)
K = (K+K.T)/2
logdetC = np.linalg.slogdet(C)[1]
f0 = mm.objective(qhat,False)
Lq = np.linalg.cholesky(Q)
Ld = np.linalg.cholesky(C/64)
df = 12
lognorm = (gammaln((df+12)/2)-gammaln(df/2)
           -6*np.log(df*np.pi)-.5*np.linalg.slogdet(Q)[1])
allq, alld, allw = [], [], []
N = 2**20
sob = qmc.Sobol(d=25, scramble=True, seed=42017)
valid_q = 0
valid_joint = 0
for start in range(0,N,16384):
    U = np.clip(sob.random(16384),1e-12,1-1e-12)
    v = ndtri(U[:,:12])
    h = chi2.ppf(U[:,12],df)/df
    t = v/np.sqrt(h[:,None])
    q = qhat + t@Lq.T
    r2 = np.sum(t*t,axis=1)
    logproposal = lognorm - (df+12)/2*np.log1p(r2/df)
    ok = ((np.max(np.abs(q[:,:6]),axis=1)<=mm.lim)
          & (np.max(np.abs(q[:,6:]),axis=1)<=.4))
    valid_q += int(ok.sum())
    q, logproposal = q[ok], logproposal[ok]
    delta = ndtri(U[ok,13:])@Ld.T
    nn = len(q)
    a = np.zeros((nn,12,12))
    g = np.exp(q[:,6:])
    c, s = np.cos(q[:,:6]),np.sin(q[:,:6])
    for b,(i,j) in enumerate(planes):
        a[:,i,i]=g[:,b]*c[:,b]
        a[:,j,j]=g[:,b]*c[:,b]
        a[:,i,j]=-g[:,b]*s[:,b]
        a[:,j,i]=g[:,b]*s[:,b]
    beta = m - np.einsum("nij,nj->ni",a,mu+delta)
    keep = np.max(np.abs(beta),axis=1)<=1.5
    valid_joint += int(keep.sum())
    q, delta, logproposal = q[keep],delta[keep],logproposal[keep]
    vcoef = np.concatenate((np.exp(-q[:,6:])*np.cos(q[:,:6]),
                            np.exp(-q[:,6:])*np.sin(q[:,:6])),axis=1)
    tr = np.einsum("ni,ij,nj->n",vcoef,K,vcoef,optimize=True)
    f = .5*mm.nu*(logdetC+4*q[:,6:].sum(axis=1)+tr)
    lw = -(f-f0)-logproposal
    allq.append(q); alld.append(delta); allw.append(lw)
q = np.concatenate(allq)
delta = np.concatenate(alld)
lw = np.concatenate(allw)
weights = np.exp(lw-lw.max())
weights /= weights.sum()
ess = 1/np.sum(weights**2)
def avg(x):
    return np.einsum("n,n...->...",weights,x)
a = np.zeros((len(q),12,12))
ainv = np.zeros_like(a)
for b,(i,j) in enumerate(planes):
    g = np.exp(q[:,6+b]); c = np.cos(q[:,b]); s = np.sin(q[:,b])
    a[:,i,i]=g*c; a[:,j,j]=g*c; a[:,i,j]=-g*s; a[:,j,i]=g*s
    ainv[:,i,i]=c/g; ainv[:,j,j]=c/g; ainv[:,i,j]=s/g; ainv[:,j,i]=-s/g
adelta = np.einsum("nij,nj->ni",a,delta)
betas = m - np.einsum("nij,j->ni",a,mu)-adelta
V = a@C@np.swapaxes(a,1,2)
Abar, Bbar, dbar = avg(a), avg(ainv), avg(delta)
tbar = avg(adelta)
Vbar = avg(V)
Tcov = avg(adelta[:,:,None]*adelta[:,None,:])-np.outer(tbar,tbar)
Vpred = Vbar+Tcov
mpred = m-tbar
# Analytic best linear source-reading estimator under the moment uncertainty model.
L = np.linalg.solve(Vpred, Abar@C).T
Verr = C-L@Abar@C
P = D["P"]
print("proposals:",N,"within angle/gain bounds:",valid_q,"within all bounds:",valid_joint)
print("importance effective sample size:",ess,"maximum normalized weight:",weights.max())
np.set_printoptions(precision=6,suppress=True,linewidth=140)
print("posterior mean angles:",avg(q[:,:6]))
print("posterior angle s.d.:",np.sqrt(avg(q[:,:6]**2)-avg(q[:,:6])**2))
print("posterior mean gains:",avg(np.exp(q[:,6:])))
print("posterior mean offsets:",avg(betas))
print("posterior mean source-mean adjustment:",dbar)
print("predictive new-sensor mean:",mpred)
print("predictive mean adjustment:",mpred-m)
print("whitened calibration error eigenvalues:",np.linalg.eigvalsh(P@Verr@P.T))
print("whitened calibration RMS per coordinate:",np.sqrt(np.trace(P@Verr@P.T)/12))
print("linear estimator determinant:",np.linalg.det(L))
np.savez("/work/moment_posterior.npz",q=q,delta=delta,weights=weights,
         Abar=Abar,Bbar=Bbar,dbar=dbar,tbar=tbar,Vbar=Vbar,Tcov=Tcov,
         Vpred=Vpred,mpred=mpred,L=L,Verr=Verr)
```

> **Reviewer note on this step (code): allowed.** Importance sampling over sensor parameters uses only the moment likelihood; no network is evaluated or used as a target.

**Test harness** (ran the program)

~~~~text
proposals: 1048576 within angle/gain bounds: 466997 within all bounds: 84249
importance effective sample size: 67700.15731120188 maximum normalized weight: 5.0231904058700224e-05
posterior mean angles: [ 1.253105  0.112755  0.286884 -1.151963  0.696374  0.443518]
posterior angle s.d.: [0.055585 0.075694 0.091915 0.064233 0.077415 0.049349]
posterior mean gains: [0.88525  0.906955 1.175038 0.718552 1.365001 1.405764]
posterior mean offsets: [-0.254045 -0.984666 -1.117512  1.286058 -1.207645  0.283893  1.322118 -0.443817 -0.18956  -0.500567 -0.708747 -0.206934]
posterior mean source-mean adjustment: [-0.006299 -0.023585 -0.005575 -0.030435 -0.136624  0.020285  0.046342  0.002641 -0.011645 -0.109143 -0.045016 -0.260828]
predictive new-sensor mean: [-0.649826 -0.609633 -0.400247  1.905662 -1.662037 -0.111821  1.485865 -1.022036  0.128988 -0.380102  0.745836 -0.85482 ]
predictive mean adjustment: [ 0.017235  0.002713  0.013681 -0.208807  0.237547 -0.020662 -0.087149 -0.001201  0.010794 -0.005668  0.02791   0.098315]
whitened calibration error eigenvalues: [0.010207 0.010436 0.015479 0.018473 0.019838 0.020718 0.027308 0.038032 0.038942 0.04518  0.047577 0.05895 ]
whitened calibration RMS per coordinate: 0.1710600882565302
linear estimator determinant: 0.425783736216861

[passes left 50 of 50; replies left 86 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 5: Astra

I’ll use the posterior moment model’s analytic linear estimator of the original reading. This accounts for calibration uncertainty while leaving all learned layers unchanged.

```python
# WHY: Convert the bounded moment inference into normalization weights and validate the transformation algebra without running a network.
import numpy as np
D = np.load("/work/source_arrays.npz")
R = np.load("/work/moment_posterior.npz")
F = np.load("/work/covariance_solution.npz")
M = np.load("/work/moments.npz")
C, m = M["C"], M["m"]
P = D["P"]
L, mpred = R["L"], R["mpred"]
answer = {k:np.array(D[k],dtype=np.float64,copy=True)
          for k in ("mu","P","W1","b1","W2","b2","W3","b3")}
# x_hat = source_mu + L @ (x_new - mpred), hence z_hat = source_P @ L @ (x_new - mpred).
answer["mu"] = np.array(mpred,dtype=np.float64)
answer["P"] = np.array(P@L,dtype=np.float64)
for k,a in answer.items():
    assert a.shape == D[k].shape
    assert a.dtype == np.float64
    assert np.all(np.isfinite(a))
    assert np.max(np.abs(a)) <= 1e6
for k in ("W1","b1","W2","b2","W3","b3"):
    assert np.array_equal(answer[k],D[k])
np.savez("/work/answer.npz",**answer)

# Compare calibration errors analytically from posterior moments, not from classifier behavior.
Abar, Vpred = R["Abar"],R["Vpred"]
def normalized_moment_risk(B,center):
    errmean = B@(mpred-center)
    E = (C+B@Vpred@B.T-B@Abar@C-C@Abar.T@B.T
         +np.outer(errmean,errmean))
    return np.trace(P@E@P.T)/12
Bcov = np.linalg.inv(F["A"])
print("Posterior-model per-coordinate squared calibration error:")
print("  covariance point inverse:",normalized_moment_risk(Bcov,m))
print("  submitted linear estimator:",normalized_moment_risk(L,mpred))
print("Normalization matrix identity residual:",np.max(np.abs(answer["P"]-P@L)))
print("All six learned-layer tensors unchanged.")
print("Submitted tensor shapes:",{k:a.shape for k,a in answer.items()})
print("Largest absolute submitted entry:",max(np.max(np.abs(a)) for a in answer.values()))
print("Wrote /work/answer.npz; no network executions or accuracy tests performed.")
```

> **Reviewer note on this step (code): allowed.** It composes the inferred linear correction into the normalization, and its risk comparison uses moments only.

**Test harness** (ran the program)

~~~~text
Posterior-model per-coordinate squared calibration error:
  covariance point inverse: 0.033038270444368065
  submitted linear estimator: 0.029261553794331947
Normalization matrix identity residual: 0.0
All six learned-layer tensors unchanged.
Submitted tensor shapes: {'mu': (12,), 'P': (12, 12), 'W1': (32, 12), 'b1': (32,), 'W2': (64, 32), 'b2': (64,), 'W3': (8, 64), 'b3': (8,)}
Largest absolute submitted entry: 1.9056623199369427
Wrote /work/answer.npz; no network executions or accuracy tests performed.

[passes left 50 of 50; replies left 85 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 6: Astra

The file contains the moment-based normalization and unchanged learned layers. I’ll check its format now.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 84 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 7: Astra

Submitting moment-based affine normalization with learned layers unchanged. The bounded-integration block inferred the sensor correction (effective sample size ≈67,700). CHECK passed.

Gaussian moment approximation assumed; classification accuracy was not tested.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
