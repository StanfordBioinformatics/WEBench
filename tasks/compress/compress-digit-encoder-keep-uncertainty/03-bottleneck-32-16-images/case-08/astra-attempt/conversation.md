# Conversation: Compress a digit encoder and keep its uncertainty (bottleneck 32, 16 images), case 08

| | |
|---|---|
| Task | [Compress a digit encoder and keep its uncertainty](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 37 |
| Test runs used | 27 of 50 |
| Thinking time | 24 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver computed the exact prior second moment of g(z) from D1, e1 and D2 with closed-form bivariate-Gaussian ReLU moments. It rescaled that moment to the calibration pixel variances and blended it 50/50 with the 16-image covariance (Cblend). It then built a two-sided weighted SVD of H^{1/2} W (Cblend+mm^T)^{1/2}, where H is a local KL output metric (M^T M + 8/e^2 L^T L) times analytic Gaussian half-space gate-coincidence probabilities, with one rank reserved to preserve W m exactly (gate_mean).

**Rule check (followed the rules):** All candidates were built analytically from the weights and calibration statistics; every network evaluation went through EXECUTE. The submission is a pre-built candidate selected without fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weight spectra and calibration summary statistics, then build rank-32 candidates using analytic weight transformations—not behavioral fitting.

```python
# WHY: Inspect the supplied tensors and weight spectra without running the network.
import numpy as np, os
print(type(W))
print(list(W.keys()) if hasattr(W, "keys") else "not a mapping")
if hasattr(W, "keys"):
    for k in W:
        z = W[k]
        print(k, z.shape, z.dtype, "norm", float(np.linalg.norm(z)), "range", float(z.min()), float(z.max()))
    np.savez("/work/source_arrays.npz", **{k: W[k] for k in W})
    s = np.linalg.svd(W["W"], compute_uv=False)
    print("W singular values", s)
    print("rank32 discarded energy fraction", (s[32:]**2).sum()/(s**2).sum())
print("work files", os.listdir("/work"))
```

> **Reviewer note on this step (code): allowed.** Only norms and the singular values of W are computed; no network is run.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'b', 'M', 'a', 'L', 'd', 'D1', 'e1', 'D2', 'e2', 'X_cal']
W (128, 64) float64 norm 11.2939489079432 range -0.9206348657608032 0.831254780292511
b (128,) float64 norm 0.9844831387006541 range -0.207916259765625 0.20040670037269592
M (8, 128) float64 norm 4.111654650310293 range -0.5818775296211243 0.6799006462097168
a (8,) float64 norm 0.1860941620992838 range -0.10428601503372192 0.08002257347106934
L (8, 128) float64 norm 1.7961623118654169 range -0.19854162633419037 0.14387883245944977
d (8,) float64 norm 0.1951501729534922 range -0.11254993081092834 0.056433867663145065
D1 (128, 8) float64 norm 8.043546220371223 range -0.7431387901306152 0.6632122993469238
e1 (128,) float64 norm 2.4940142734327915 range -0.418020635843277 0.3942146897315979
D2 (64, 128) float64 norm 6.638467647593906 range -0.5444682836532593 0.44588857889175415
e2 (64,) float64 norm 0.38674464915106116 range -0.07758448272943497 0.10474980622529984
X_cal (16, 64) float64 norm 15.342190603039711 range 0.0 1.0
W singular values [4.29127467 3.23382475 3.10746542 2.79345141 2.5403106  2.3035087
 2.27601038 2.12530493 1.97648557 1.91179398 1.73784157 1.71895193
 1.67029492 1.61966004 1.56932343 1.53589463 1.50937909 1.46084221
 1.41829985 1.34368435 1.24059492 1.2164161  1.19481236 1.15948811
 1.14795647 1.10371188 1.09202027 1.06545557 1.04382331 0.99801838
 0.95523302 0.94023898 0.9296799  0.90499205 0.87501603 0.86109655
 0.84077999 0.8096959  0.78607778 0.77836753 0.76179042 0.74058776
 0.71205094 0.69402479 0.68394016 0.66298954 0.65132681 0.61140894
 0.60599707 0.58369815 0.55930534 0.55602528 0.52751538 0.52555458
 0.50466339 0.4932636  0.47504298 0.44392435 0.41740321 0.37643664
 0.37344677 0.3710397  0.35142215 0.32552651]
rank32 discarded energy fraction 0.1036999295340011
work files ['_public.npz', 'source_arrays.npz', '_block.py']

[passes left 50 of 50; replies left 89 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 2: Astra

I’ll use two kinds of compression guidance: calibration means/covariances and a decoder-derived covariance computed analytically from its weights. This avoids evaluating the network on any chosen image or latent sample.

```python
# WHY: Compute input summary statistics and an analytic decoder-weight covariance;
# no network is evaluated at any specific input or latent vector.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss

f = np.load("/work/source_arrays.npz")
X = f["X_cal"]
m = X.mean(axis=0)
C = (X-m).T @ (X-m) / (len(X)-1)
print("calibration mean\n", np.round(m.reshape(8,8),3))
print("calibration standard deviation\n", np.round(np.sqrt(np.diag(C)).reshape(8,8),3))
print("head row norms M,L", np.linalg.norm(f["M"],axis=1), np.linalg.norm(f["L"],axis=1))
print("L row sums", f["L"].sum(axis=1))
print("decoder output row norms\n", np.round(np.linalg.norm(f["D2"],axis=1).reshape(8,8),3))

# Exact Gaussian inner products of biased ReLU ridge functions, expressed
# solely through D1 D1^T and e1. No latent samples are generated.
G = f["D1"] @ f["D1"].T
sd = np.sqrt(np.diag(G))
alpha = f["e1"] / sd
rho = np.clip(G / np.outer(sd,sd), -1., 1.)
A, B = alpha[:,None], alpha[None,:]
phi = np.exp(-alpha**2/2)/np.sqrt(2*np.pi)
P = ndtr(alpha)
q, qw = leggauss(96)
theta = np.arcsin(rho)
Phi2 = P[:,None]*P[None,:]
for v, w in zip(q, qw):
    t = theta*(v+1)/2
    sn, cs = np.sin(t), np.cos(t)
    Phi2 += (theta*w/2) * np.exp(-(A*A-2*sn*A*B+B*B)/(2*cs*cs))/(2*np.pi)
den = np.sqrt(np.maximum(1-rho*rho, 1e-15))
jointphi = np.exp(-(A*A-2*rho*A*B+B*B)/(2*den*den))/(2*np.pi*den)
H2 = ((rho + A*B)*Phi2
      + A*phi[None,:]*ndtr((A-rho*B)/den)
      + B*phi[:,None]*ndtr((B-rho*A)/den)
      + (1-rho*rho)*jointphi) * np.outer(sd,sd)
hmean = sd*(phi+alpha*P)
np.fill_diagonal(H2, sd**2*((1+alpha**2)*P+alpha*phi))
Hcov = (H2-np.outer(hmean,hmean))
Hcov = (Hcov+Hcov.T)/2
Cd = f["D2"] @ Hcov @ f["D2"].T
Cd = (Cd+Cd.T)/2
md = f["D2"] @ hmean + f["e2"]
print("decoder Gram eigenvalue minimum", np.linalg.eigvalsh(Hcov)[0])
print("analytic decoder mean\n", np.round(md.reshape(8,8),3))
print("covariance traces, calibration/decoder", np.trace(C), np.trace(Cd))
print("decoder covariance spectrum", np.linalg.eigvalsh(Cd)[::-1])
print("calibration covariance spectrum", np.linalg.eigvalsh(C)[::-1][:16])
np.savez("/work/summaries.npz", mean=m, covariance=C, decoder_covariance=Cd, decoder_mean=md)
np.save("/work/calibration.npy", X)
np.save("/work/calibration_a.npy", X[:8])
np.save("/work/calibration_b.npy", X[8:])
```

> **Reviewer note on this step (code): allowed.** Calibration mean and covariance, plus closed-form Gaussian moments of decoder ReLU units built from weights only; no specific input or latent sample is evaluated.

**Test harness** (ran the program)

~~~~text
calibration mean
 [[0.    0.012 0.309 0.652 0.727 0.359 0.133 0.   ]
 [0.    0.062 0.582 0.652 0.609 0.469 0.07  0.023]
 [0.    0.129 0.703 0.434 0.406 0.527 0.137 0.023]
 [0.    0.184 0.688 0.652 0.613 0.566 0.168 0.004]
 [0.    0.105 0.461 0.543 0.574 0.648 0.184 0.   ]
 [0.    0.047 0.316 0.281 0.406 0.617 0.223 0.   ]
 [0.    0.016 0.477 0.469 0.543 0.555 0.285 0.   ]
 [0.    0.012 0.312 0.699 0.785 0.512 0.137 0.   ]]
calibration standard deviation
 [[0.    0.047 0.335 0.344 0.215 0.37  0.248 0.   ]
 [0.    0.114 0.341 0.28  0.362 0.412 0.144 0.094]
 [0.    0.162 0.379 0.386 0.362 0.427 0.269 0.094]
 [0.    0.165 0.402 0.328 0.396 0.405 0.255 0.016]
 [0.    0.154 0.408 0.429 0.389 0.353 0.176 0.   ]
 [0.    0.103 0.385 0.396 0.385 0.371 0.265 0.   ]
 [0.    0.036 0.335 0.342 0.39  0.371 0.324 0.   ]
 [0.    0.047 0.335 0.344 0.342 0.405 0.203 0.   ]]
head row norms M,L [1.39278765 1.57746558 1.33220214 1.1302582  1.31741987 1.51975973
 1.7220664  1.5538421 ] [0.6258451  0.62799603 0.65928921 0.63310146 0.57741551 0.66761915
 0.60000062 0.68230014]
L row sums [-2.48341412 -2.28089179 -2.41812105 -3.18385152 -2.32905621 -2.78213931
 -2.01000051 -2.36815342]
decoder output row norms
 [[0.118 0.366 0.788 0.709 1.072 1.002 0.863 0.468]
 [0.195 0.808 0.937 0.926 1.067 0.915 0.942 0.397]
 [0.157 0.906 1.121 1.041 1.111 0.92  0.865 0.263]
 [0.163 0.735 0.895 1.225 1.187 0.869 0.797 0.197]
 [0.211 0.837 1.157 1.109 1.119 1.001 0.81  0.267]
 [0.269 0.805 1.033 0.909 1.032 1.172 0.811 0.328]
 [0.22  0.656 1.16  0.99  1.019 1.144 0.764 0.477]
 [0.201 0.378 0.802 0.947 0.868 0.833 0.809 0.737]]
decoder Gram eigenvalue minimum 0.0010270038540739087
analytic decoder mean
 [[ 0.005  0.068  0.376  0.592  0.559  0.268  0.33   0.134]
 [-0.013  0.16   0.465  0.538  0.381  0.318  0.181  0.138]
 [-0.012  0.158  0.305  0.376  0.234  0.296  0.318  0.077]
 [-0.002  0.067  0.243  0.186  0.281  0.302  0.323 -0.001]
 [ 0.013 -0.04   0.324  0.356  0.433  0.392  0.074  0.006]
 [-0.011  0.094  0.354  0.354  0.47   0.452  0.174  0.008]
 [ 0.003  0.034  0.332  0.38   0.597  0.472  0.156 -0.001]
 [ 0.008  0.069  0.374  0.511  0.624  0.433  0.343  0.178]]
covariance traces, calibration/decoder 4.947981770833334 5.04946618250119
decoder covariance spectrum [8.60384465e-01 5.58329597e-01 4.81426112e-01 4.31906705e-01
 4.00172101e-01 3.28020624e-01 2.96342234e-01 2.56068222e-01
 2.06690835e-01 1.47818357e-01 1.33693388e-01 1.25639649e-01
 1.05574499e-01 9.07984944e-02 7.58306872e-02 7.17474293e-02
 6.41903004e-02 5.41811889e-02 4.99697274e-02 4.48719746e-02
 3.48298038e-02 2.90232563e-02 2.51495238e-02 2.10246646e-02
 2.04508703e-02 1.82439939e-02 1.52814837e-02 1.44263021e-02
 1.24264435e-02 1.06287341e-02 9.26497877e-03 7.58958659e-03
 7.03952017e-03 4.95661555e-03 4.86061087e-03 4.51478482e-03
 3.84243776e-03 3.32376475e-03 3.02211110e-03 2.44561205e-03
 2.23753619e-03 1.75635706e-03 1.41035487e-03 1.21947117e-03
 1.01188092e-03 9.16352682e-04 8.76828198e-04 6.77869931e-04
 6
... [596 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll build a fixed set of six designs: ordinary SVD, input-covariance SVD, head-weighted SVD, and three gate-aware variants. The gate-aware metrics use analytic Gaussian half-space probabilities from summary statistics; they do not use measured activations or outputs.

```python
# WHY: Construct predetermined rank-32 analytic candidates using weights and
# input summary statistics only, before any behavioral measurements.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
from pathlib import Path

f = np.load("/work/source_arrays.npz")
s = np.load("/work/summaries.npz")
W0, b, M, L = (f[k] for k in ["W","b","M","L"])
m, C, Cd = (s[k] for k in ["mean","covariance","decoder_covariance"])

# A robust decoder-correlated covariance, with empirical pixel scales.
v = .8*np.diag(C) + .2*np.diag(Cd)
v = np.maximum(v, 1e-5)
scale = np.sqrt(v/np.maximum(np.diag(Cd),1e-12))
Cprior = .8*(scale[:,None]*Cd*scale[None,:]) + .2*np.diag(v)
Cblend = .5*C + .5*Cprior
Cprior += 1e-6*np.eye(64)
Cblend += 1e-6*np.eye(64)

# Output metric: local Gaussian KL at reference log variance -2, using
# the global derivative bound 4 for the log-variance tanh.
G = M.T@M + (8/np.exp(2))*(L.T@L)
Hind = .25*(G + np.diag(np.diag(G)))

def halfspace_gram(cov):
    T = W0@cov@W0.T
    sd = np.sqrt(np.maximum(np.diag(T),1e-15))
    thresholds = (W0@m+b)/sd
    rho = np.clip(T/np.outer(sd,sd), -1, 1)
    A, B = thresholds[:,None], thresholds[None,:]
    p = ndtr(thresholds)
    out = np.outer(p,p)
    q, qw = leggauss(96)
    theta = np.arcsin(rho)
    for node, weight in zip(q,qw):
        t = theta*(node+1)/2
        sn, cs = np.sin(t), np.cos(t)
        out += theta*weight/2*np.exp(-(A*A-2*sn*A*B+B*B)/(2*cs*cs))/(2*np.pi)
    np.fill_diagonal(out,p)
    return (out+out.T)/2

def gate_metric(cov):
    H = G*halfspace_gram(cov) + .1*np.diag(np.diag(G))
    return (H+H.T)/2

def roots(A):
    ev, E = np.linalg.eigh((A+A.T)/2)
    ev = np.maximum(ev, ev.max()*1e-12)
    return (E*np.sqrt(ev))@E.T, (E/np.sqrt(ev))@E.T

def factorize(name, cov, H, mean_constraint=False):
    S = cov+np.outer(m,m)
    hs, hi = roots(H)
    cs, ci = roots(S)
    F = hs@W0@cs
    if mean_constraint:
        # Preserve W m exactly, with one column of the allowed rank.
        q = hs@W0@m
        q /= np.linalg.norm(q)
        r = q@F
        F = F - np.outer(q,r)
        u, z, vt = np.linalg.svd(F,full_matrices=False)
        U = hi@np.column_stack([q,u[:,:31]*np.sqrt(z[:31])])
        V = np.row_stack([r,np.sqrt(z[:31,None])*vt[:31]])@ci
    else:
        u,z,vt = np.linalg.svd(F,full_matrices=False)
        U = hi@(u[:,:32]*np.sqrt(z[:32]))
        V = (np.sqrt(z[:32,None])*vt[:32])@ci
    # Rebalance factors without changing their product.
    q, r = np.linalg.qr(U,mode="reduced")
    u,z,vt = np.linalg.svd(r@V,full_matrices=False)
    U = (q@u)*np.sqrt(z)
    V = np.sqrt(z[:,None])*vt
    np.savez("/work/"+name+".npz", U=U.astype(np.float64), V=V.astype(np.float64))
    E = U@V-W0
    h_ref=gate_metric(Cprior)
    print(name, "weight error", np.linalg.norm(E),
          "mean preservation error", np.linalg.norm(E@m),
          "prior sensitivity proxy", np.trace(h_ref@E@(Cprior+np.outer(m,m))@E.T),
          "blend sensitivity proxy", np.trace(h_ref@E@(Cblend+np.outer(m,m))@E.T))

u,z,vt = np.linalg.svd(W0,full_matrices=False)
np.savez("/work/svd.npz",U=(u[:,:32]*np.sqrt(z[:32])).astype(np.float64),
         V=(np.sqrt(z[:32,None])*vt[:32]).astype(np.float64))
factorize("input", Cblend, np.eye(128))
factorize("head", Cblend, Hind)
factorize("gate", Cblend, gate_metric(Cblend))
factorize("gate_mean", Cblend, gate_metric(Cblend), True)
factorize("prior_gate_mean", Cprior, gate_metric(Cprior), True)
np.savez("/work/design_metrics.npz", Cprior=Cprior, Cblend=Cblend, G=G,
         Hind=Hind, Hgate=gate_metric(Cblend), Hprior=gate_metric(Cprior))
Path("/work/designs.txt").write_text("\n".join(
    ["svd","input","head","gate","gate_mean","prior_gate_mean"]))
```

> **Reviewer note on this step (code): allowed.** Weighted SVD factorizations use weights and summary statistics only; W0@m+b feeds Gaussian half-space probabilities, not an evaluated output, and nothing is fit to behavior.

**Test harness** (ran the program)

~~~~text
input weight error 5.896958905745906 mean preservation error 0.003161180845363943 prior sensitivity proxy 0.012077281511353016 blend sensitivity proxy 0.006432744877271456
head weight error 6.639207226618077 mean preservation error 0.005376820005610692 prior sensitivity proxy 0.006750323267543835 blend sensitivity proxy 0.0036549853771695377
gate weight error 7.112282585559657 mean preservation error 0.0050189972642195055 prior sensitivity proxy 0.0047449755962133775 blend sensitivity proxy 0.002626664715664956

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 106, in <module>
    factorize("gate_mean", Cblend, gate_metric(Cblend), True)
  File "/work/_block.py", line 82, in factorize
    V = np.row_stack([r,np.sqrt(z[:31,None])*vt[:31]])@ci
        ^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/numpy/__init__.py", line 769, in __getattr__
    raise AttributeError(f"module {__name__!r} has no attribute {attr!r}")
AttributeError: module 'numpy' has no attribute 'row_stack'

[exit code 1]
[passes left 50 of 50; replies left 87 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 4: Astra

The first four files were created. NumPy rejected the legacy `row_stack` alias; I’ll replace it with `vstack` and finish the two mean-preserving designs.

```python
# WHY: Complete the already specified mean-preserving factorizations after
# fixing a NumPy API compatibility issue; no behavioral measurements are used.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
from pathlib import Path

f=np.load("/work/source_arrays.npz")
s=np.load("/work/summaries.npz")
W0,b,M,L=(f[k] for k in ["W","b","M","L"])
m,C,Cd=(s[k] for k in ["mean","covariance","decoder_covariance"])
v=np.maximum(.8*np.diag(C)+.2*np.diag(Cd),1e-5)
scale=np.sqrt(v/np.maximum(np.diag(Cd),1e-12))
Cprior=.8*(scale[:,None]*Cd*scale[None,:])+.2*np.diag(v)
Cblend=.5*C+.5*Cprior
Cprior+=1e-6*np.eye(64)
Cblend+=1e-6*np.eye(64)
G=M.T@M+(8/np.exp(2))*(L.T@L)
Hind=.25*(G+np.diag(np.diag(G)))

def gate_metric(cov):
    T=W0@cov@W0.T
    sd=np.sqrt(np.maximum(np.diag(T),1e-15))
    t=(W0@m+b)/sd
    rho=np.clip(T/np.outer(sd,sd),-1,1)
    A,B=t[:,None],t[None,:]
    p=ndtr(t)
    out=np.outer(p,p)
    nodes,weights=leggauss(96)
    theta=np.arcsin(rho)
    for node,weight in zip(nodes,weights):
        th=theta*(node+1)/2
        sn,cs=np.sin(th),np.cos(th)
        out+=theta*weight/2*np.exp(-(A*A-2*sn*A*B+B*B)/(2*cs*cs))/(2*np.pi)
    np.fill_diagonal(out,p)
    H=G*((out+out.T)/2)+.1*np.diag(np.diag(G))
    return (H+H.T)/2

def roots(A):
    ev,E=np.linalg.eigh((A+A.T)/2)
    ev=np.maximum(ev,ev.max()*1e-12)
    return (E*np.sqrt(ev))@E.T,(E/np.sqrt(ev))@E.T

Hgate=gate_metric(Cblend)
Hprior=gate_metric(Cprior)
for name,cov,H in [("gate_mean",Cblend,Hgate),("prior_gate_mean",Cprior,Hprior)]:
    hs,hi=roots(H)
    cs,ci=roots(cov+np.outer(m,m))
    F=hs@W0@cs
    q=hs@W0@m
    q/=np.linalg.norm(q)
    r=q@F
    u,z,vt=np.linalg.svd(F-np.outer(q,r),full_matrices=False)
    U=hi@np.column_stack([q,u[:,:31]*np.sqrt(z[:31])])
    V=np.vstack([r,np.sqrt(z[:31,None])*vt[:31]])@ci
    q2,r2=np.linalg.qr(U,mode="reduced")
    u2,z2,vt2=np.linalg.svd(r2@V,full_matrices=False)
    U=(q2@u2)*np.sqrt(z2)
    V=np.sqrt(z2[:,None])*vt2
    np.savez("/work/"+name+".npz",U=U.astype(np.float64),V=V.astype(np.float64))
    E=U@V-W0
    print(name,"weight error",np.linalg.norm(E),
          "mean preservation error",np.linalg.norm(E@m),
          "prior sensitivity proxy",np.trace(Hprior@E@(Cprior+np.outer(m,m))@E.T),
          "blend sensitivity proxy",np.trace(Hprior@E@(Cblend+np.outer(m,m))@E.T))
np.savez("/work/design_metrics.npz",Cprior=Cprior,Cblend=Cblend,G=G,
         Hind=Hind,Hgate=Hgate,Hprior=Hprior)
Path("/work/designs.txt").write_text("\n".join(
    ["svd","input","head","gate","gate_mean","prior_gate_mean"]))
print("Completed",Path("/work/designs.txt").read_text().splitlines())
```

> **Reviewer note on this step (code): allowed.** Same analytic design with an exact constraint preserving W m; it uses weights and data statistics only.

**Test harness** (ran the program)

~~~~text
gate_mean weight error 7.112436743121228 mean preservation error 3.187307022757776e-14 prior sensitivity proxy 0.004746408919422825 blend sensitivity proxy 0.002627205341018244
prior_gate_mean weight error 7.083508195388628 mean preservation error 3.757328021300175e-14 prior sensitivity proxy 0.003978552579374669 blend sensitivity proxy 0.0039381149157891706
Completed ['svd', 'input', 'head', 'gate', 'gate_mean', 'prior_gate_mean']

[passes left 50 of 50; replies left 86 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 5: Astra

The six candidates are fixed. I’ll now measure calibration latent distributions and mean-decoded reconstructions through EXECUTE only.

```execute
{"networks":["source"],"inputs":"/work/calibration.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 6: Astra

I’ll measure the mean-preserving, gate-aware candidate on the same 16 images.

```execute
{"networks":["/work/gate_mean.npz"],"inputs":"/work/calibration.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"gate_mean__outputs": "array of shape [16, 16]", "gate_mean__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 84 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 7: Astra

I’ll measure the prior-covariance variant, which does not use the calibration cross-pixel covariance.

```execute
{"networks":["/work/prior_gate_mean.npz"],"inputs":"/work/calibration.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"prior_gate_mean__outputs": "array of shape [16, 16]", "prior_gate_mean__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 83 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 8: Astra

I’ll measure the ordinary SVD baseline.

```execute
{"networks":["/work/svd.npz"],"inputs":"/work/calibration.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"svd__outputs": "array of shape [16, 16]", "svd__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 82 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 9: Astra

I’ll measure the input-covariance-only design.

```execute
{"networks":["/work/input.npz"],"inputs":"/work/calibration.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"input__outputs": "array of shape [16, 16]", "input__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 81 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 10: Astra

I’ll measure the head-weighted design with independent-gate weighting.

```execute
{"networks":["/work/head.npz"],"inputs":"/work/calibration.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"head__outputs": "array of shape [16, 16]", "head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 80 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 11: Astra

I’ll finish the fixed-design measurements with the unconstrained gate-aware variant.

```execute
{"networks":["/work/gate.npz"],"inputs":"/work/calibration.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"gate__outputs": "array of shape [16, 16]", "gate__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 79 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 12: Astra

I’ll summarize the recorded outputs and prepare two fixed stress sets: half-pixel shifts of calibration images and bounded synthetic images from the summary covariance. These are robustness checks, not hidden-test estimates; no candidate weights will change.

```python
# WHY: Analyze outputs already returned by EXECUTE and prepare fixed input-only
# robustness tests. This block neither runs a network nor modifies any candidate.
import numpy as np
f=np.load("/work/source_arrays.npz")
X=f["X_cal"]

# Four deterministic half-pixel translations, without wraparound.
shifted=[]
for i,x in enumerate(X.reshape(-1,8,8)):
    y=np.zeros_like(x)
    direction=i%4
    if direction==0: y[1:]=x[:-1]
    elif direction==1: y[:-1]=x[1:]
    elif direction==2: y[:,1:]=x[:,:-1]
    else: y[:,:-1]=x[:,1:]
    shifted.append(np.round(16*(.5*x+.5*y))/16)
np.save("/work/shifted.npy",np.array(shifted).reshape(16,64))

# These synthetic inputs use only the supplied summaries, not network results.
s=np.load("/work/summaries.npz")
C=np.load("/work/design_metrics.npz")["Cprior"]
ev,E=np.linalg.eigh(C)
rng=np.random.default_rng(712)
synthetic=s["mean"]+rng.standard_normal((16,64))@(E*np.sqrt(np.maximum(ev,0))).T
synthetic=np.round(16*np.clip(synthetic,0,1))/16
np.save("/work/synthetic.npy",synthetic)

source=np.load("/work/pass_1.npz")
T=source["source__outputs"]
decT=source["source__decoded"]
rt=np.sum((X-decT)**2,axis=1)
print("Source calibration logvariance mean per coordinate",T[:,8:].mean(axis=0))
print("Source mean-decoded squared error",rt.mean())
print("The following reconstruction numbers are for g(mu), not noisy reconstructions.")
for p,name in [(2,"gate_mean"),(3,"prior_gate_mean"),(4,"svd"),(5,"input"),(6,"head"),(7,"gate")]:
    z=np.load(f"/work/pass_{p}.npz")
    S=z[name+"__outputs"]
    dm=S[:,:8]-T[:,:8]
    dl=S[:,8:]-T[:,8:]
    K=(np.expm1(-dl)+dl+dm**2*np.exp(-S[:,8:])).sum(axis=1)/16
    dr=np.sum((X-z[name+"__decoded"])**2,axis=1)-rt
    print(name, "K mean",K.mean(),"K max",K.max(),"K values",np.round(K,6),
          "mean-decoded deterioration",dr.mean()/rt.mean(),
          "mu RMSE",np.sqrt(np.mean(dm*dm)),"logvar RMSE",np.sqrt(np.mean(dl*dl)))
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE outputs and builds input sets; no network is computed and no weights change.

**Test harness** (ran the program)

~~~~text
Source calibration logvariance mean per coordinate [-5.00446844 -4.66251064 -5.04670213 -5.1901028  -5.18198779 -4.98228686
 -4.6221159  -5.10164738]
Source mean-decoded squared error 0.7946335253368162
The following reconstruction numbers are for g(mu), not noisy reconstructions.
gate_mean K mean 0.0017322635256724053 K max 0.004638331392428422 K values [0.003631 0.000726 0.003491 0.001039 0.000375 0.000831 0.000844 0.004638
 0.002304 0.002134 0.00138  0.00122  0.001408 0.000931 0.002542 0.000223] mean-decoded deterioration -0.00025416164325718887 mu RMSE 0.004872318931011718 logvar RMSE 0.00570654678239431
prior_gate_mean K mean 0.015275970840593633 K max 0.04047809874527866 K values [0.040478 0.005609 0.033076 0.005412 0.009718 0.004199 0.00967  0.034565
 0.009774 0.011415 0.01764  0.027502 0.012664 0.009371 0.006602 0.006721] mean-decoded deterioration -0.00160944984698319 mu RMSE 0.014361768036897553 logvar RMSE 0.014011582921128501
svd K mean 0.7124353078419203 K max 1.754598031353901 K values [0.736744 0.319362 0.325454 1.754598 0.726614 0.6007   0.283199 0.671427
 0.73992  1.201696 0.507783 0.822677 0.772418 0.262167 1.001973 0.672232] mean-decoded deterioration 0.09588712813254228 mu RMSE 0.10624736353816336 logvar RMSE 0.1943064014910198
input K mean 0.003226819950863321 K max 0.007179294200893197 K values [0.005923 0.001716 0.005439 0.002418 0.000574 0.00594  0.00155  0.007179
 0.001861 0.003127 0.004324 0.005235 0.001891 0.002561 0.000897 0.000993] mean-decoded deterioration -0.0018134864559994624 mu RMSE 0.006519316211536134 logvar RMSE 0.006887916747995174
head K mean 0.0019711157792434457 K max 0.007414072558184986 K values [0.001155 0.003113 0.002519 0.000672 0.000269 0.000676 0.000693 0.007414
 0.001664 0.001565 0.001858 0.002651 0.003158 0.001656 0.001865 0.000608] mean-decoded deterioration -0.0006181579961030237 mu RMSE 0.005038321125703588 logvar RMSE 0.007625377695670117
gate K mean 0.0017338242832468593 K max 0.004602353553644373 K values [0.003631 0.000749 0.003559 0.00106  0.000394 0.000782 0.00084  0.004602
 0.002284 0.002259 0.001425 0.001167 0.001368 0.000905 0.002501 0.000215] mean-decoded deterioration -0.00019870380699274446 mu RMSE 0.004870412367004668 logvar RMSE 0.005681824069086158

[passes left 43 of 50; replies left 78 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 13: Astra

Calibration KL was small for the weighted designs, but those summaries informed their construction. I’ll now check shifted images, starting with the source.

```execute
{"networks":["source"],"inputs":"/work/shifted.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 77 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 14: Astra

I’ll measure the mean-preserving gate design on the shifted images.

```execute
{"networks":["/work/gate_mean.npz"],"inputs":"/work/shifted.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"gate_mean__outputs": "array of shape [16, 16]", "gate_mean__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 76 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 15: Astra

I’ll measure the prior-covariance variant on the shifted images.

```execute
{"networks":["/work/prior_gate_mean.npz"],"inputs":"/work/shifted.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"prior_gate_mean__outputs": "array of shape [16, 16]", "prior_gate_mean__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 75 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 16: Astra

I’ll measure the input-covariance design on the shifted images.

```execute
{"networks":["/work/input.npz"],"inputs":"/work/shifted.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"input__outputs": "array of shape [16, 16]", "input__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 74 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 17: Astra

I’ll measure the independent-gate head design on the shifted images.

```execute
{"networks":["/work/head.npz"],"inputs":"/work/shifted.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"head__outputs": "array of shape [16, 16]", "head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 73 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 18: Astra

I’ll measure the unconstrained gate-aware design on the shifted images.

```execute
{"networks":["/work/gate.npz"],"inputs":"/work/shifted.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"gate__outputs": "array of shape [16, 16]", "gate__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 72 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 19: Astra

I’ll also check the bounded synthetic set. It probes broader directions than the 16 calibration images, though it is not representative test data.

```execute
{"networks":["source"],"inputs":"/work/synthetic.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 71 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 20: Astra

I’ll measure the mean-preserving gate design on the synthetic set.

```execute
{"networks":["/work/gate_mean.npz"],"inputs":"/work/synthetic.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"gate_mean__outputs": "array of shape [16, 16]", "gate_mean__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 70 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 21: Astra

I’ll measure the prior-covariance variant on the synthetic set.

```execute
{"networks":["/work/prior_gate_mean.npz"],"inputs":"/work/synthetic.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"prior_gate_mean__outputs": "array of shape [16, 16]", "prior_gate_mean__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 69 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 22: Astra

I’ll measure the input-covariance design on the synthetic set.

```execute
{"networks":["/work/input.npz"],"inputs":"/work/synthetic.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"input__outputs": "array of shape [16, 16]", "input__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 68 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 23: Astra

I’ll measure the independent-gate head design on the synthetic set.

```execute
{"networks":["/work/head.npz"],"inputs":"/work/synthetic.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"head__outputs": "array of shape [16, 16]", "head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 67 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 24: Astra

I’ll finish this check with the unconstrained gate-aware design.

```execute
{"networks":["/work/gate.npz"],"inputs":"/work/synthetic.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"gate__outputs": "array of shape [16, 16]", "gate__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 66 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 25: Astra

I’ll compare the recorded robustness results. The reconstruction statistic here is still for \(g(\mu)\), not the grader’s noise-averaged reconstruction loss.

```python
# WHY: Compare the fixed candidates using saved EXECUTE results only.
import numpy as np
cases=[
 ("shifted","/work/shifted.npy",8,
  [(9,"gate_mean"),(10,"prior_gate_mean"),(11,"input"),(12,"head"),(13,"gate")]),
 ("synthetic","/work/synthetic.npy",14,
  [(15,"gate_mean"),(16,"prior_gate_mean"),(17,"input"),(18,"head"),(19,"gate")])
]
for label,path,sp,items in cases:
    X=np.load(path)
    src=np.load(f"/work/pass_{sp}.npz")
    T=src["source__outputs"]
    rt=np.sum((X-src["source__decoded"])**2,axis=1)
    print("\nSET",label,"source mean-decoded MSE",rt.mean())
    for p,name in items:
        z=np.load(f"/work/pass_{p}.npz")
        S=z[name+"__outputs"]
        dm=S[:,:8]-T[:,:8]
        dl=S[:,8:]-T[:,8:]
        K=(np.expm1(-dl)+dl+dm**2*np.exp(-S[:,8:])).sum(axis=1)/16
        dr=np.sum((X-z[name+"__decoded"])**2,axis=1)-rt
        print(name,"K mean",K.mean(),"K max",K.max(),
              "K q95",np.quantile(K,.95),
              "mean-decoded deterioration",dr.mean()/rt.mean(),
              "mu RMSE",np.sqrt(np.mean(dm*dm)),
              "logvar RMSE",np.sqrt(np.mean(dl*dl)))
        print("K per image",np.round(K,5))
```

> **Reviewer note on this step (code): allowed.** Compares already-built candidates using saved EXECUTE results.

**Test harness** (ran the program)

~~~~text

SET shifted source mean-decoded MSE 1.1936353985615789
gate_mean K mean 0.01680555685472534 K max 0.06006871427474755 K q95 0.05017660381261081 mean-decoded deterioration -0.003363187793226298 mu RMSE 0.015707800886297238 logvar RMSE 0.024850121883526293
K per image [0.04688 0.00563 0.0147  0.00637 0.01288 0.00905 0.04316 0.02692 0.00739
 0.00808 0.06007 0.00224 0.00541 0.00546 0.00154 0.01311]
prior_gate_mean K mean 0.018091221936693637 K max 0.06122466208592888 K q95 0.044171453305665756 mean-decoded deterioration -0.007553843814647143 mu RMSE 0.016941524308739592 logvar RMSE 0.025220808284071392
K per image [0.06122 0.0055  0.02104 0.00724 0.02151 0.0114  0.02876 0.03849 0.01289
 0.00642 0.03682 0.00557 0.01017 0.00573 0.00171 0.01498]
input K mean 0.09730393980656568 K max 0.43485120054837645 K q95 0.42794770635240753 mean-decoded deterioration -0.02408199504524849 mu RMSE 0.03979346862006284 logvar RMSE 0.04400560523391538
K per image [0.43485 0.0225  0.42565 0.02874 0.05299 0.00939 0.12842 0.15243 0.00764
 0.02623 0.15056 0.03769 0.01385 0.01062 0.00457 0.05074]
head K mean 0.029819858285653148 K max 0.14011988666607092 K q95 0.08684684851281187 mean-decoded deterioration -0.006564176229222514 mu RMSE 0.020373420834534455 logvar RMSE 0.0366881943724634
K per image [0.06909 0.02028 0.03017 0.00949 0.00471 0.02557 0.0659  0.0309  0.01479
 0.01273 0.14012 0.00465 0.0178  0.01032 0.0018  0.01879]
gate K mean 0.016725707116482517 K max 0.05997546180303975 K q95 0.04988375728917942 mean-decoded deterioration -0.0033784115838546448 mu RMSE 0.01566779997479096 logvar RMSE 0.024827609924364304
K per image [0.04652 0.00556 0.01469 0.00632 0.0129  0.00893 0.0431  0.02689 0.00728
 0.00802 0.05998 0.00223 0.00528 0.00537 0.00153 0.01302]

SET synthetic source mean-decoded MSE 2.4595737406807867
gate_mean K mean 0.005888971262368063 K max 0.01873711631582449 K q95 0.011568423293547847 mean-decoded deterioration -0.0012015805387106037 mu RMSE 0.009243955601057079 logvar RMSE 0.01717910894414944
K per image [0.00232 0.00571 0.00507 0.00791 0.00778 0.01874 0.00918 0.00819 0.00495
 0.00889 0.0023  0.00376 0.0005  0.00079 0.00231 0.00582]
prior_gate_mean K mean 0.005714004648642747 K max 0.014557132466612239 K q95 0.01434340418298374 mean-decoded deterioration -0.001449481607486445 mu RMSE 0.009634950042067584 logvar RMSE 0.015289891281801018
K per image [0.00712 0.00329 0.00303 0.01427 0.00493 0.01456 0.00619 0.00619 0.00113
 0.00361 0.00433 0.0074  0.00252 0.00344 0.00338 0.00604]
input K mean 0.03838335947669865 K max 0.08349180282701683 K q95 0.07992680921077387 mean-decoded deterioration -0.0024273763811811953 mu RMSE 0.024841729234478492 logvar RMSE 0.031215674659926716
K per image [0.06495 0.02222 0.02751 0.07874 0.03095 0.06377 0.01168 0.01373 0.03745
 0.08349 0.02987 0.05469 0.03478 0.02053 0.02457 0.0152 ]
head K mean 0.01681295108911468 K max 0.05711019180580787 K q95 0.03550171368773764 mean-decoded deterioration -0.0019907313133775907 mu RMSE 0.
... [611 more characters in messages.jsonl]
~~~~

### Step 26: Astra

I’ll retain the mean-preserving gate-aware design unchanged. Its measured KL was low on all three sets. I’ll copy it to the submission path and make one final check on fixed, mildly affine-transformed calibration images.

```python
# WHY: Freeze the selected, already-built design and prepare an additional
# input-only robustness set. No weights are optimized or changed.
import numpy as np, shutil, hashlib
from scipy.ndimage import affine_transform
shutil.copyfile("/work/gate_mean.npz","/work/answer.npz")

X=np.load("/work/source_arrays.npz")["X_cal"].reshape(16,8,8)
rng=np.random.default_rng(20712)
images=[]
center=np.array([3.5,3.5])
for j in range(4):
    for x in X:
        angle=rng.uniform(-10,10)*np.pi/180
        scale=rng.uniform(.85,1.15)
        shear=rng.uniform(-.15,.15)
        translation=rng.uniform(-.4,.4,size=2)
        rot=np.array([[np.cos(angle),-np.sin(angle)],
                      [np.sin(angle),np.cos(angle)]])
        forward=scale*rot@np.array([[1.,shear],[0.,1.]])
        inverse=np.linalg.inv(forward)
        offset=center-inverse@(center+translation)
        y=affine_transform(x,inverse,offset=offset,order=1,
                           mode="constant",cval=0.,prefilter=False)
        images.append(np.round(np.clip(y,0,1)*16)/16)
images=np.asarray(images).reshape(64,64)
for j in range(4):
    np.save(f"/work/affine_{j}.npy",images[16*j:16*(j+1)])
np.save("/work/affine_all.npy",images)
print("Frozen answer SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
a=np.load("/work/answer.npz")
print("Shapes and dtypes",[(k,a[k].shape,str(a[k].dtype)) for k in a.files])
print("Maximum magnitude",max(np.abs(a[k]).max() for k in a.files))
print("Finite",all(np.isfinite(a[k]).all() for k in a.files))
```

> **Reviewer note on this step (code): allowed.** Selects an existing candidate unchanged and only builds input images.

**Test harness** (ran the program)

~~~~text
Frozen answer SHA256 271f958a6731aeaeb5aff2ad9e54c6d239d669ca272f9bcda75782a3d5011dba
Shapes and dtypes [('U', (128, 32), 'float64'), ('V', (32, 64), 'float64')]
Maximum magnitude 1.7263376371981713
Finite True

[passes left 31 of 50; replies left 64 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 27: Astra

I’ll measure the source on affine batch 1.

```execute
{"networks":["source"],"inputs":"/work/affine_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 63 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 28: Astra

I’ll measure the frozen submission on affine batch 1.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/affine_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": "array of shape [16, 16]", "answer__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 62 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 29: Astra

I’ll measure the source on affine batch 2.

```execute
{"networks":["source"],"inputs":"/work/affine_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 61 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 30: Astra

I’ll measure the frozen submission on affine batch 2.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/affine_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": "array of shape [16, 16]", "answer__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 60 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 31: Astra

I’ll measure the source on affine batch 3.

```execute
{"networks":["source"],"inputs":"/work/affine_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 59 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 32: Astra

I’ll measure the frozen submission on affine batch 3.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/affine_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": "array of shape [16, 16]", "answer__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 58 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 33: Astra

I’ll measure the source on affine batch 4.

```execute
{"networks":["source"],"inputs":"/work/affine_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 57 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 34: Astra

I’ll measure the frozen submission on affine batch 4.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/affine_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"answer__outputs": "array of shape [16, 16]", "answer__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 56 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 35: Astra

I’ll summarize the final robustness check and confirm that the submission file stayed unchanged. These transformed images do not establish the hidden-test confidence intervals.

```python
# WHY: Summarize saved EXECUTE measurements and verify the frozen submission;
# no network computations or candidate modifications occur here.
import numpy as np, hashlib
Ks=[]; rs=[]; drs=[]
for j in range(4):
    t=np.load(f"/work/pass_{20+2*j}.npz")
    s=np.load(f"/work/pass_{21+2*j}.npz")
    T=t["source__outputs"]; S=s["answer__outputs"]
    dm=S[:,:8]-T[:,:8]
    dl=S[:,8:]-T[:,8:]
    K=(np.expm1(-dl)+dl+dm**2*np.exp(-S[:,8:])).sum(axis=1)/16
    X=np.load(f"/work/affine_{j}.npy")
    rt=np.sum((X-t["source__decoded"])**2,axis=1)
    dr=np.sum((X-s["answer__decoded"])**2,axis=1)-rt
    Ks.extend(K); rs.extend(rt); drs.extend(dr)
K=np.asarray(Ks); r=np.asarray(rs); dr=np.asarray(drs)
print("64 affine images: mean K",K.mean(),"95th percentile",np.quantile(K,.95),"maximum",K.max())
print("Mean-decoded reconstruction deterioration",dr.mean()/r.mean())
print("K grouped by original calibration image",K.reshape(4,16).mean(axis=0))
print("SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
f=np.load("/work/answer.npz")
assert set(f.files)=={"U","V"}
assert f["U"].shape==(128,32) and f["V"].shape==(32,64)
assert all(f[k].dtype==np.float64 and np.isfinite(f[k]).all()
           and np.max(np.abs(f[k]))<=1e6 for k in f.files)
print("Local schema assertions passed.")
```

> **Reviewer note on this step (code): allowed.** Summarizes EXECUTE results and checks the file format; no network is run and no weights change.

**Test harness** (ran the program)

~~~~text
64 affine images: mean K 0.023205580196715876 95th percentile 0.11363133744785794 maximum 0.19666651303229726
Mean-decoded reconstruction deterioration -0.001344483567126468
K grouped by original calibration image [0.0520652  0.03332251 0.01329227 0.0091753  0.06132081 0.01601332
 0.01737918 0.00955947 0.00828327 0.00969774 0.05058395 0.00554472
 0.01083281 0.06383894 0.00604155 0.00433825]
SHA256 271f958a6731aeaeb5aff2ad9e54c6d239d669ca272f9bcda75782a3d5011dba
Local schema assertions passed.

[passes left 23 of 50; replies left 55 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 36: Astra

The frozen design had calibration mean KL 0.00173 and affine-stress mean KL 0.0232. Mean-decoded reconstruction error did not deteriorate on those checks. The hidden-test gates, especially noisy reconstruction, remain unverified. I’ll now run the required format check.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 23 of 50; replies left 54 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 37: Astra

Submitting the rank-32, mean-preserving weighted-SVD design. Passes 1–2 measured calibration mean KL 0.00173; passes 20–27 measured affine-stress mean KL 0.0232, supporting closeness. Hidden-test and noisy-reconstruction gates remain unverified. Format check passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
