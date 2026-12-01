# Conversation: Adapt a classifier to an unknown sensor change (4 readings), case 13

| | |
|---|---|
| Task | [Adapt a classifier to an unknown sensor change](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 8 |
| Test runs used | 0 of 50 |
| Thinking time | 83 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**Rule check (followed the rules):** The solver estimated the sensor transform from input moments only and wrote a linear input correction; it never evaluated the network on any input or fitted to network behavior. Every block is weight or moment algebra.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the source mean and covariance and the four-reading summary statistics, without running the classifier.

```python
# WHY: Inspect supplied weights and sensor summary statistics to identify usable geometric structure.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
C = np.linalg.inv(P) @ np.linalg.inv(P).T
X = np.asarray(W["deploy_x"])
np.savez("/work/source.npz", **{k: np.asarray(W[k]) for k in ["mu","P","W1","b1","W2","b2","W3","b3"]})
np.savez("/work/evidence.npz", planes=W["planes"], deploy_x=X, C=C)
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("planes", W["planes"])
print("mu", mu)
print("C eigenvalues", np.linalg.eigvalsh(C))
print("C", C)
print("deployment mean", X.mean(0))
print("deployment centered singular values", np.linalg.svd(X-X.mean(0), compute_uv=False))
print("P symmetric error", np.linalg.norm(P-P.T))
for k in ["W1","W2","W3"]:
    print(k, "sv", np.linalg.svd(W[k],compute_uv=False))
```


I’ll inspect the source mean and covariance and the four-reading summary statistics, without running the classifier.

```python
# WHY: Inspect supplied weights and sensor summary statistics to identify usable geometric structure.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
C = np.linalg.inv(P) @ np.linalg.inv(P).T
X = np.asarray(W["deploy_x"])
np.savez("/work/source.npz", **{k: np.asarray(W[k]) for k in ["mu","P","W1","b1","W2","b2","W3","b3"]})
np.savez("/work/evidence.npz", planes=W["planes"], deploy_x=X, C=C)
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("planes", W["planes"])
print("mu", mu)
print("C eigenvalues", np.linalg.eigvalsh(C))
print("C", C)
print("deployment mean", X.mean(0))
print("deployment centered singular values", np.linalg.svd(X-X.mean(0), compute_uv=False))
print("P symmetric error", np.linalg.norm(P-P.T))
for k in ["W1","W2","W3"]:
    print(k, "sv", np.linalg.svd(W[k],compute_uv=False))
```

> **Reviewer note on this step (code): allowed.** The harness did not run this block, and its contents are only weight statistics and summary statistics of supplied data.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the source covariance and deployment summary statistics without running the classifier.

```python
# WHY: Inspect supplied weights and sensor summary statistics to identify usable geometric structure.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
C = np.linalg.inv(P) @ np.linalg.inv(P).T
X = np.asarray(W["deploy_x"])
np.savez("/work/source.npz", **{k: np.asarray(W[k]) for k in ["mu","P","W1","b1","W2","b2","W3","b3"]})
np.savez("/work/evidence.npz", planes=W["planes"], deploy_x=X, C=C)
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("planes", W["planes"])
print("mu", mu)
print("C eigenvalues", np.linalg.eigvalsh(C))
print("C", C)
print("deployment mean", X.mean(0))
print("deployment centered singular values", np.linalg.svd(X-X.mean(0), compute_uv=False))
print("P symmetric error", np.linalg.norm(P-P.T))
for k in ["W1","W2","W3"]:
    print(k, "sv", np.linalg.svd(W[k],compute_uv=False))
```

> **Reviewer note on this step (code): allowed.** Computes weight norms and SVDs plus the mean and SVD of the supplied readings; no network is evaluated.

**Test harness** (ran the program)

~~~~text
keys: ['mu', 'P', 'W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'planes', 'deploy_x']
mu (12,) range (np.float64(-0.8836655967599308), np.float64(0.5441769238525727)) norm 1.7185765815782414
P (12, 12) range (np.float64(-0.27544069071359417), np.float64(1.22275461481157)) norm 3.0100126494391106
W1 (32, 12) range (np.float64(-1.2235351977583548), np.float64(1.0615000839437556)) norm 8.096145487437429
b1 (32,) range (np.float64(-1.0148887685449512), np.float64(0.6888921895041229)) norm 2.401157470416342
W2 (64, 32) range (np.float64(-1.1526428434606077), np.float64(1.1282576827458521)) norm 16.59028833306482
b2 (64,) range (np.float64(-0.4342040575081228), np.float64(0.5588216463123382)) norm 1.9213505736774368
W3 (8, 64) range (np.float64(-1.0484547630314662), np.float64(1.028002121752791)) norm 11.8015122102383
b3 (8,) range (np.float64(-0.18495922237519666), np.float64(0.2294252518326256)) norm 0.3755351238284904
planes (6, 2) range (np.float64(0.0), np.float64(11.0)) norm 22.494443758403985
deploy_x (4, 12) range (np.float64(-5.837683698960335), np.float64(4.667429283336556)) norm 15.558698658077283
planes [[ 5.  7.]
 [11.  8.]
 [ 0.  1.]
 [ 6.  4.]
 [ 9.  2.]
 [10.  3.]]
mu [-0.88367 -0.05871 -0.46565  0.00136 -0.26647  0.25276  0.54418 -0.78761 -0.13521  0.38172  0.08716 -0.85406]
C eigenvalues [0.58589 0.63042 0.78028 0.84582 0.86956 1.07682 3.23608 4.32938 4.57853 5.28874 6.4033  8.27009]
C [[ 2.18869 -2.41232 -0.06218 -0.09732  0.00298 -0.2345  -0.03553 -0.38353 -0.19913 -0.09596 -0.15338  0.27659]
 [-2.41232  6.21237  0.20364  0.14826 -0.10557  0.29229  0.00572  0.23628  0.73454  0.14277  0.99558 -0.66841]
 [-0.06218  0.20364  3.92002  0.10636  0.06198  0.1606   0.25821  0.00287  0.48311  0.31592  0.62035 -0.30268]
 [-0.09732  0.14826  0.10636  0.87858 -0.05082 -0.03063  0.06842 -0.16303  0.10611 -0.01131 -0.14189 -0.12578]
 [ 0.00298 -0.10557  0.06198 -0.05082  3.16609 -0.05024 -2.60712  0.0651  -0.24742 -0.18285 -0.33061  0.3355 ]
 [-0.2345   0.29229  0.1606  -0.03063 -0.05024  1.54888  0.01775  1.69687 -0.06744  0.11218 -0.34547  0.00778]
 [-0.03553  0.00572  0.25821  0.06842 -2.60712  0.01775  3.69541  0.0162   0.32201  0.22562  0.64686 -0.60148]
 [-0.38353  0.23628  0.00287 -0.16303  0.0651   1.69687  0.0162   4.51644  0.08652  0.04611 -0.06882  0.07861]
 [-0.19913  0.73454  0.48311  0.10611 -0.24742 -0.06744  0.32201  0.08652  2.74835 -0.04158  0.06653 -2.10283]
 [-0.09596  0.14277  0.31592 -0.01131 -0.18285  0.11218  0.22562  0.04611 -0.04158  0.71911  0.16352 -0.01714]
 [-0.15338  0.99558  0.62035 -0.14189 -0.33061 -0.34547  0.64686 -0.06882  0.06653  0.16352  4.3032  -0.1755 ]
 [ 0.27659 -0.66841 -0.30268 -0.12578  0.3355   0.00778 -0.60148  0.07861 -2.10283 -0.01714 -0.1755   2.99773]]
deployment mean [ 0.52364 -1.99049 -0.47564  0.67373 -1.76991 -2.61709 -1.03298 -1.17422  2.44774 -1.06165 -0.38575 -0.8433 ]
deployment centered singular values [9.20983 5.88814 4.61431 0.     ]
P symmetric error 2.0414309087408097e-16
W1 sv [3.78709 3.17
... [498 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The covariance has strong anisotropy within each stated pair, but no nearly noiseless subspace. I’ll examine pairwise moment-based calibration estimates and their ambiguity.

```python
# WHY: Analyze the sensor's mean/covariance transformation equations using summary statistics only.
import numpy as np
S = np.load("/work/source.npz")
E = np.load("/work/evidence.npz")
mu, C = S["mu"], E["C"]
planes = E["planes"].astype(int)
X = E["deploy_x"]
m = X.mean(axis=0)
D = (X-m).T @ (X-m) / (len(X)-1)
np.savez("/work/moments.npz", mean=m, covariance=D, n=np.float64(len(X)))
np.set_printoptions(precision=5, suppress=True)
for b, ij in enumerate(planes):
    cb = C[np.ix_(ij,ij)]
    db = D[np.ix_(ij,ij)]
    lc, uc = np.linalg.eigh(cb)
    ld, ud = np.linalg.eigh(db)
    ac = np.arctan2(uc[1,-1],uc[0,-1])
    ad = np.arctan2(ud[1,-1],ud[0,-1])
    angle = (ad-ac+np.pi/2)%np.pi-np.pi/2
    gain = np.sqrt(np.trace(db)/np.trace(cb))
    print("pair",b,ij)
    print(" source mean",mu[ij],"target sample mean",m[ij])
    print(" source eigenvalues",lc,"target sample eigenvalues",ld)
    print(" covariance rotation degrees",np.rad2deg(angle),"trace gain",gain)
    print(" covariances",cb,db,sep="\n")
    # A weight-only first-layer sensitivity, not a network evaluation.
    V = S["W1"] @ S["P"]
    print("first-layer column norm",np.linalg.norm(V[:,ij],axis=0))
```

> **Reviewer note on this step (code): allowed.** Compares source and deployment covariance blocks and takes weight-product column norms, with no forward pass.

**Test harness** (ran the program)

~~~~text
pair 0 [5 7]
 source mean [ 0.25276 -0.78761] target sample mean [-2.61709 -1.17422]
 source eigenvalues [0.77856 5.28676] target sample eigenvalues [ 0.30029 13.1399 ]
 covariance rotation degrees -73.88652175903313 trace gain 1.4885929305958823
 covariances
[[1.54888 1.69687]
 [1.69687 4.51644]]
[[12.87215 -1.83471]
 [-1.83471  0.56805]]
first-layer column norm [1.59939 1.53303]
pair 1 [11  8]
 source mean [-0.85406 -0.13521] target sample mean [-0.8433   2.44774]
 source eigenvalues [0.76651 4.97957] target sample eigenvalues [0.18875 5.8165 ]
 covariance rotation degrees -70.09268131015267 trace gain 1.0223033192220725
 covariances
[[ 2.99773 -2.10283]
 [-2.10283  2.74835]]
[[1.07611 2.05096]
 [2.05096 4.92914]]
first-layer column norm [1.54707 1.51073]
pair 2 [0 1]
 source mean [-0.88367 -0.05871] target sample mean [ 0.52364 -1.99049]
 source eigenvalues [1.05939 7.34168] target sample eigenvalues [0.16221 6.32241]
 covariance rotation degrees 34.21807467456232 trace gain 0.8785671970232372
 covariances
[[ 2.18869 -2.41232]
 [-2.41232  6.21237]]
[[ 4.71713 -2.70406]
 [-2.70406  1.76749]]
first-layer column norm [1.59872 1.34801]
pair 3 [6 4]
 source mean [ 0.54418 -0.26647] target sample mean [-1.03298 -1.76991]
 source eigenvalues [0.81024 6.05127] target sample eigenvalues [0.58875 8.02543]
 covariance rotation degrees -40.00909453839143 trace gain 1.120462257791217
 covariances
[[ 3.69541 -2.60712]
 [-2.60712  3.16609]]
[[ 0.72885 -1.01108]
 [-1.01108  7.88533]]
first-layer column norm [1.38554 1.40585]
pair 4 [9 2]
 source mean [ 0.38172 -0.46565] target sample mean [-1.06165 -0.47564]
 source eigenvalues [0.68823 3.9509 ] target sample eigenvalues [0.41724 7.82475]
 covariance rotation degrees -2.9933642384802535 trace gain 1.3329008065648198
 covariances
[[0.71911 0.31592]
 [0.31592 3.92002]]
[[0.58198 1.09233]
 [1.09233 7.66001]]
first-layer column norm [1.43222 1.43435]
pair 5 [10  3]
 source mean [0.08716 0.00136] target sample mean [-0.38575  0.67373]
 source eigenvalues [0.87272 4.30907] target sample eigenvalues [0.28833 3.85315]
 covariance rotation degrees 53.13230905477152 trace gain 0.8940011233216704
 covariances
[[ 4.3032  -0.14189]
 [-0.14189  0.87858]]
[[1.71454 1.74646]
 [1.74646 2.42694]]
first-layer column norm [1.25185 1.60668]

[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Four readings leave substantial uncertainty in gains and offsets. I’ll also check whether the source weights emphasize particular covariance directions; this is weight algebra, not a classifier evaluation.

```python
# WHY: Measure weight sensitivity along covariance axes without evaluating any network on inputs.
import numpy as np
S = np.load("/work/source.npz")
E = np.load("/work/evidence.npz")
C, planes = E["C"], E["planes"].astype(int)
V = S["W1"] @ S["P"]
T = S["W3"] @ S["W2"] @ V
T -= T.mean(axis=0)
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for b, ij in enumerate(planes):
    ev, U = np.linalg.eigh(C[np.ix_(ij,ij)])
    print("pair", b, "eigenvalues",ev)
    print(" W1 raw-axis energies",np.sum((V[:,ij]@U)**2,axis=0))
    print(" path-product raw-axis energies",np.sum((T[:,ij]@U)**2,axis=0))
    print(" path-product variance energies",np.sum((T[:,ij]@U)**2,axis=0)*ev)
print("bias norms",*[np.linalg.norm(S[k]) for k in ["b1","b2","b3"]])
print("W1 biases",S["b1"])
print("path product singular values",np.linalg.svd(T,compute_uv=False))
```

> **Reviewer note on this step (code): allowed.** Projects weight products onto covariance eigenvectors; this is weight algebra only.

**Test harness** (ran the program)

~~~~text
pair 0 eigenvalues [0.7786 5.2868]
 W1 raw-axis energies [3.0498 1.8584]
 path-product raw-axis energies [ 44.0607 165.0668]
 path-product variance energies [ 34.304  872.6686]
pair 1 eigenvalues [0.7665 4.9796]
 W1 raw-axis energies [2.6573 2.0184]
 path-product raw-axis energies [ 67.7573 109.445 ]
 path-product variance energies [ 51.9367 544.9884]
pair 2 eigenvalues [1.0594 7.3417]
 W1 raw-axis energies [2.7869 1.5862]
 path-product raw-axis energies [94.177  55.5719]
 path-product variance energies [ 99.7698 407.9914]
pair 3 eigenvalues [0.8102 6.0513]
 W1 raw-axis energies [2.7389 1.1572]
 path-product raw-axis energies [62.5159 94.3403]
 path-product variance energies [ 50.6528 570.8785]
pair 4 eigenvalues [0.6882 3.9509]
 W1 raw-axis energies [2.0278 2.0808]
 path-product raw-axis energies [21.63   41.0944]
 path-product variance energies [ 14.8865 162.3598]
pair 5 eigenvalues [0.8727 4.3091]
 W1 raw-axis energies [2.5746 1.5739]
 path-product raw-axis energies [111.4381  37.0463]
 path-product variance energies [ 97.2538 159.6351]
bias norms 2.401157470416342 1.9213505736774368 0.3755351238284904
W1 biases [-0.5292  0.392  -0.6958 -0.5219 -0.3343 -0.6633  0.0473 -0.0087  0.6731  0.4095  0.1668 -0.0045 -0.6642 -0.3801  0.6306 -0.1982  0.2093  0.5594 -0.2918
  0.6889  0.2727 -0.1323 -0.1838  0.3871 -0.2032 -0.1423 -0.1173 -1.0149 -0.1551 -0.0514 -0.0692 -0.1465]
path product singular values [17.125  16.5509 12.4804  9.1554  6.9611  5.3936  4.4516  0.    ]

[passes left 50 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

I’ll use a Gaussian approximation consistent with the source moments and bounded, maximum-entropy calibration priors. This estimates sensor uncertainty from summary statistics only; it does not fit classifier behavior.

```python
# WHY: Integrate the sensor moment likelihood, using only source mean/covariance and deployment mean/scatter.
# No network outputs or activations are computed.
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import logsumexp

S = np.load("/work/source.npz")
E = np.load("/work/evidence.npz")
M = np.load("/work/moments.npz")
mu, C = S["mu"], E["C"]
planes = E["planes"].astype(int)
m, n = M["mean"], int(M["n"])
H = M["covariance"] * (n-1)
rng = np.random.default_rng(120608)
N = 262144

# Quadrature priors: uniform angle, uniform log gain, uniform bounded offsets.
xt, wt = leggauss(160)
xg, wg = leggauss(40)
xb, wb = leggauss(20)
angles = xt * (4*np.pi/9)
loggains = xg * 0.4
betas = xb * 1.5
tt, ll = np.meshgrid(angles, loggains, indexing="ij")
t, ell = tt.ravel(), ll.ravel()
g, cs, sn = np.exp(ell), np.cos(t), np.sin(t)
qweights = (wt[:,None] * wg[None,:]).ravel()
bb0, bb1 = np.meshgrid(betas, betas, indexing="ij")
b0, b1 = bb0.ravel(), bb1.ravel()
bweights = (wb[:,None] * wb[None,:]).ravel()

theta_draw = np.empty((N,6))
loggain_draw = np.empty((N,6))
beta_draw = np.empty((N,12))
Qblock = np.zeros((12,12))

for b, ij in enumerate(planes):
    cb = C[np.ix_(ij,ij)]
    qi = np.linalg.inv(cb)
    Qblock[np.ix_(ij,ij)] = qi
    hb = H[np.ix_(ij,ij)]
    # Precision of g R C_b R^T.
    p00 = (cs*cs*qi[0,0] - 2*cs*sn*qi[0,1] + sn*sn*qi[1,1]) / g**2
    p11 = (sn*sn*qi[0,0] + 2*cs*sn*qi[0,1] + cs*cs*qi[1,1]) / g**2
    p01 = (cs*sn*(qi[0,0]-qi[1,1]) + (cs*cs-sn*sn)*qi[0,1]) / g**2
    am0 = g*(cs*mu[ij[0]] - sn*mu[ij[1]])
    am1 = g*(sn*mu[ij[0]] + cs*mu[ij[1]])
    r0 = (m[ij[0]]-am0)[:,None]-b0[None,:]
    r1 = (m[ij[1]]-am1)[:,None]-b1[None,:]
    qmean = p00[:,None]*r0*r0 + 2*p01[:,None]*r0*r1 + p11[:,None]*r1*r1
    qscatter = p00*hb[0,0] + 2*p01*hb[0,1] + p11*hb[1,1]
    logmass = (-2*n*ell - 0.5*qscatter + np.log(qweights))[:,None]
    logmass = logmass - (n/2)*qmean + np.log(bweights)[None,:]
    logmass -= logsumexp(logmass)
    mass = np.exp(logmass)
    cdf = np.cumsum(mass.ravel())
    cdf[-1] = 1.0
    idx = np.searchsorted(cdf, rng.random(N))
    ia, ib = np.divmod(idx, len(b0))
    theta_draw[:,b] = t[ia]
    loggain_draw[:,b] = ell[ia]
    beta_draw[:,ij[0]] = b0[ib]
    beta_draw[:,ij[1]] = b1[ib]
    marg = mass.sum(axis=1)
    print("pair", b, "block-model angle mean (deg)", np.rad2deg(marg@t),
          "gain mean", marg@g)
    del r0, r1, qmean, logmass, mass, cdf

# Importance correction restores all cross-pair covariances from source C.
deltaQ = np.linalg.inv(C)-Qblock
logweight = np.empty(N)
for start in range(0,N,4096):
    stop = min(start+4096,N)
    sl = slice(start,stop)
    B = np.zeros((stop-start,12,12))
    for b,(i,j) in enumerate(planes):
        c = np.cos(theta_draw[sl,b])*np.exp(-loggain_draw[sl,b])
        s = np.sin(theta_draw[sl,b])*np.exp(-loggain_draw[sl,b])
        B[:,i,i] = c
        B[:,i,j] = s
        B[:,j,i] = -s
        B[:,j,j] = c
    r = np.einsum("nij,nj->ni",B,m-beta_draw[sl])-mu
    hs = (B@H)@B.transpose(0,2,1)
    logweight[sl] = -0.5*(np.einsum("ij,nij->n",deltaQ,hs)
                          + n*np.einsum("ni,ij,nj->n",r,deltaQ,r))
weight = np.exp(logweight-logsumexp(logweight))
print("importance effective sample size",1/(weight@weight),"of",N)
print("largest normalized weight",weight.max())

def quantiles(a, w, qs=(.05,.5,.95)):
    order = np.argsort(a)
    return np.interp(qs,np.cumsum(w[order]),a[order])

np.set_printoptions(precision=4,suppress=True)
for b,ij in enumerate(planes):
    print("pair",b, "angle 5/50/95% (deg)",
          np.rad2deg(quantiles(theta_draw[:,b],weight)))
    print(" gain 5/50/95%",quantiles(np.exp(loggain_draw[:,b]),weight))
    print(" offset means",weight@beta_draw[:,ij],
          "offset SD",np.sqrt(weight@(beta_draw[:,ij]**2)-(weight@beta_draw[:,ij])**2))
np.savez("/work/calibration_posterior.npz",
         theta=theta_draw, loggain=loggain_draw, beta=beta_draw,
         weight=weight, logweight=logweight)
```

> **Reviewer note on this step (code): allowed.** Builds a Bayesian posterior over the sensor's A and beta from source moments (mu, C) and the deployment mean and scatter; it uses no network outputs, activations or labels, so it is not fitting to behavior.

**Test harness** (ran the program)

~~~~text
pair 0 block-model angle mean (deg) -68.94573535291451 gain mean 1.1807750593642399
pair 1 block-model angle mean (deg) -64.49042288397702 gain mean 1.0183041598984328
pair 2 block-model angle mean (deg) 35.484561283081355 gain mean 0.9401778245337514
pair 3 block-model angle mean (deg) -43.99955132853309 gain mean 1.0618308032074597
pair 4 block-model angle mean (deg) -5.163562655521007 gain mean 1.0996815320763025
pair 5 block-model angle mean (deg) 46.83260200175323 gain mean 0.9496511494747808
importance effective sample size 132731.39317127585 of 262144
largest normalized weight 0.00014961805182553894
pair 0 angle 5/50/95% (deg) [-78.8291 -70.7941 -55.872 ]
 gain 5/50/95% [0.8721 1.2132 1.4669]
 offset means [-0.5719 -0.6016] offset SD [0.7    0.5225]
pair 1 angle 5/50/95% (deg) [-78.5472 -68.4855 -50.01  ]
 gain 5/50/95% [0.719  0.9846 1.3908]
 offset means [-0.5654  0.816 ] offset SD [0.5078 0.568 ]
pair 2 angle 5/50/95% (deg) [16.3264 39.6603 65.0417]
 gain 5/50/95% [0.6971 0.9258 1.3652]
 offset means [ 0.3494 -0.9153] offset SD [0.6975 0.4693]
pair 3 angle 5/50/95% (deg) [-61.1993 -42.3491 -23.9007]
 gain 5/50/95% [0.719  0.9846 1.3908]
 offset means [-1.048  -0.5504] offset SD [0.3462 0.6986]
pair 4 angle 5/50/95% (deg) [-23.9007  -3.9132  14.7904]
 gain 5/50/95% [0.7476 1.0475 1.4139]
 offset means [-1.0877  0.0784] offset SD [0.3207 0.7335]
pair 5 angle 5/50/95% (deg) [11.7021 46.2593 70.0513]
 gain 5/50/95% [0.6886 0.8721 1.3084]
 offset means [-0.2957  0.5726] offset SD [0.5935 0.541 ]

[passes left 50 of 50; replies left 85 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 6: Astra

The moment model still leaves wide calibration uncertainty. I’ll use its posterior-predictive linear reconstruction of the original readings, keeping all classifier layers unchanged. This reduces to exact inverse calibration when the sensor transform is known.

```python
# WHY: Derive an uncertainty-aware affine sensor correction from posterior moments, then copy the source classifier.
import numpy as np
S = np.load("/work/source.npz")
E = np.load("/work/evidence.npz")
D = np.load("/work/calibration_posterior.npz")
mu, C, P = S["mu"], E["C"], S["P"]
planes = E["planes"].astype(int)
theta, lg, beta, w = D["theta"], D["loggain"], D["beta"], D["weight"]
N = len(w)

EA = np.zeros((12,12))
EACAt = np.zeros((12,12))
Em = np.zeros(12)
Emmt = np.zeros((12,12))
EB = np.zeros((12,12))
EBbeta = np.zeros(12)

for start in range(0,N,4096):
    stop = min(start+4096,N)
    sl = slice(start,stop)
    A = np.zeros((stop-start,12,12))
    B = np.zeros_like(A)
    for b,(i,j) in enumerate(planes):
        co, si = np.cos(theta[sl,b]), np.sin(theta[sl,b])
        g = np.exp(lg[sl,b])
        A[:,i,i] = g*co
        A[:,i,j] = -g*si
        A[:,j,i] = g*si
        A[:,j,j] = g*co
        B[:,i,i] = co/g
        B[:,i,j] = si/g
        B[:,j,i] = -si/g
        B[:,j,j] = co/g
    mt = A@mu + beta[sl]
    EA += np.einsum("n,nij->ij",w[sl],A)
    EACAt += np.einsum("n,nij->ij",w[sl],(A@C)@A.transpose(0,2,1))
    Em += np.einsum("n,ni->i",w[sl],mt)
    Emmt += np.einsum("n,ni,nj->ij",w[sl],mt,mt)
    EB += np.einsum("n,nij->ij",w[sl],B)
    EBbeta += np.einsum("n,nij,nj->i",w[sl],B,beta[sl])

mean_uncertainty = Emmt - np.outer(Em,Em)
Ctarget = EACAt + mean_uncertainty
Ctarget = (Ctarget+Ctarget.T)/2
cross = C@EA.T
K = np.linalg.solve(Ctarget,cross.T).T
residual = C - K@cross.T
residual = (residual+residual.T)/2
Rz = P@residual@P.T

answer = {k: np.array(S[k],dtype=np.float64) for k in S.files}
answer["mu"] = np.asarray(Em,dtype=np.float64)
answer["P"] = np.asarray(P@K,dtype=np.float64)
np.savez("/work/answer.npz",**answer)
np.savez("/work/predictive_moments.npz",EA=EA,EACAt=EACAt,mean=Em,
         Ctarget=Ctarget,mean_uncertainty=mean_uncertainty,K=K,
         residual=residual,Rz=Rz,EB=EB,EBbeta=EBbeta)

np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("submitted target centering",Em)
print("calibration-mean uncertainty diagonal",np.diag(mean_uncertainty))
print("source-whitened reconstruction residual eigenvalues",np.linalg.eigvalsh(Rz))
print("source-whitened residual trace",np.trace(Rz))
V = S["W1"]
print("first-layer variance residual fraction",
      np.trace(V@Rz@V.T)/np.sum(V*V))
T = S["W3"]@S["W2"]@S["W1"]
T -= T.mean(axis=0)
print("linear-path variance residual fraction",
      np.trace(T@Rz@T.T)/np.sum(T*T))
print("new P singular values",np.linalg.svd(answer["P"],compute_uv=False))
print("all entries finite",all(np.isfinite(v).all() for v in answer.values()))
print("maximum entry magnitude",max(np.abs(v).max() for v in answer.values()))
```

> **Reviewer note on this step (code): allowed.** Derives an affine input correction from the sensor moment model and keeps all classifier layers; the diagnostics are weights times covariances, not forward passes.

**Test harness** (ran the program)

~~~~text
submitted target centering [-0.24112 -1.48568 -0.42895  0.62466 -1.1112  -1.34159 -0.82889 -1.21371  1.54446 -0.72647 -0.24229 -1.02705]
calibration-mean uncertainty diagonal [0.51826 0.24896 0.51653 0.29221 0.45319 0.47634 0.11587 0.22916 0.30438 0.10875 0.35521 0.20804]
source-whitened reconstruction residual eigenvalues [0.08108 0.08874 0.113   0.13214 0.14292 0.19905 0.27018 0.32107 0.3388  0.37481 0.46342 0.50018]
source-whitened residual trace 3.0253842096162384
first-layer variance residual fraction 0.1721456991426398
linear-path variance residual fraction 0.14820847157425454
new P singular values [0.80228 0.79644 0.72711 0.70406 0.63567 0.58167 0.48097 0.42778 0.40674 0.36245 0.34001 0.32548]
all entries finite True
maximum entry magnitude 1.5444569862607331

[passes left 50 of 50; replies left 84 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 7: Astra

The affine correction is saved. Its estimated first-layer variance loss is 17.2% under the moment model—not an accuracy measurement. I’ll check the file format next.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 83 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 8: Astra

Saved uncertainty-aware affine calibration, retaining all classifier layers. The sensor-moment integration found substantial uncertainty; CHECK passed. No accuracy tests were run. The Gaussian approximation and four-reading evidence leave the grading gate unverified.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
