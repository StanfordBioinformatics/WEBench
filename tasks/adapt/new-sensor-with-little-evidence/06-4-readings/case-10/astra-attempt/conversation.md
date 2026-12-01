# Conversation: Adapt a classifier to an unknown sensor change (4 readings), case 10

| | |
|---|---|
| Task | [Adapt a classifier to an unknown sensor change](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 8 |
| Test runs used | 0 of 50 |
| Thinking time | 36 min |

> **Note.** A service outage interrupted this attempt after step 6. It continued 12 hours later in the same conversation, with the same files and the same remaining budget. The last message before the outage was delivered again when it continued.

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver used a Gaussian moment model of the 4 deploy readings (their mean and scatter) against the source mean mu and covariance C = (P P)^-1. With uniform priors over the stated bounds on theta, gain and beta, it integrated a per-pair posterior by Sobol quadrature, then reweighted jointly using the cross-pair covariance. From the posterior it computed E[A], the new-sensor mean, and a Bayesian linear decoder K = C E[A]^T newcov^-1, and folded these into the normalisation as mu' = E[A mu + beta] and P' = P K, leaving W1..b3 unchanged.

**Rule check (followed the rules):** The solver estimated the sensor transform from moments of the supplied readings and folded an affine decoder into mu and P. It ran no network outside EXECUTE and fitted nothing to network behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the source covariance and deployment statistics first, without running the network.

```python
# WHY: Inspect supplied weights and sensor statistics to identify an algebraic calibration strategy.
import numpy as np
print("Arrays:", [(k, np.asarray(v).shape) for k,v in W.items()])
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
C = np.linalg.inv(P @ P)
np.set_printoptions(precision=6, suppress=True, linewidth=160)
print("mu:", mu)
print("planes:", W["planes"])
print("C eigenvalues:", np.linalg.eigvalsh(C))
print("C:", C)
print("deploy_x:", W["deploy_x"])
print("deployment mean:", np.mean(W["deploy_x"], axis=0))
for k in ["P","W1","b1","W2","b2","W3","b3"]:
    v = np.asarray(W[k])
    print(k, "min/max/norm:", v.min(), v.max(), np.linalg.norm(v))
    if v.ndim == 2:
        print("singular values:", np.linalg.svd(v, compute_uv=False))
np.savez("/work/source.npz", **{k:np.asarray(W[k]) for k in ["mu","P","W1","b1","W2","b2","W3","b3"]})
np.savez("/work/evidence.npz", C=C, planes=W["planes"], deploy_x=W["deploy_x"])
```


I’ll inspect the source covariance and deployment statistics without running the network.

```python
# WHY: Inspect supplied weights and sensor statistics to identify an algebraic calibration strategy.
import numpy as np
print("Arrays:", [(k, np.asarray(v).shape) for k,v in W.items()])
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
C = np.linalg.inv(P @ P)
np.set_printoptions(precision=6, suppress=True, linewidth=160)
print("mu:", mu)
print("planes:", W["planes"])
print("C eigenvalues:", np.linalg.eigvalsh(C))
print("C:", C)
print("deploy_x:", W["deploy_x"])
print("deployment mean:", np.mean(W["deploy_x"], axis=0))
for k in ["P","W1","b1","W2","b2","W3","b3"]:
    v = np.asarray(W[k])
    print(k, "min/max/norm:", v.min(), v.max(), np.linalg.norm(v))
    if v.ndim == 2:
        print("singular values:", np.linalg.svd(v, compute_uv=False))
np.savez("/work/source.npz", **{k:np.asarray(W[k]) for k in ["mu","P","W1","b1","W2","b2","W3","b3"]})
np.savez("/work/evidence.npz", C=C, planes=W["planes"], deploy_x=W["deploy_x"])
```

> **Reviewer note on this step (code): allowed.** The harness rejected the reply and did not run it; the code only inspects weights and data statistics.

> **Reviewer note on this step (code): allowed.** Duplicate block that was not run; it holds only weight and summary-statistic inspection.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the source covariance and deployment statistics without running the network.

```python
# WHY: Inspect supplied weights and sensor statistics to identify an algebraic calibration strategy.
import numpy as np
print("Arrays:", [(k, np.asarray(v).shape) for k,v in W.items()])
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
C = np.linalg.inv(P @ P)
np.set_printoptions(precision=6, suppress=True, linewidth=160)
print("mu:", mu)
print("planes:", W["planes"])
print("C eigenvalues:", np.linalg.eigvalsh(C))
print("C:", C)
print("deploy_x:", W["deploy_x"])
print("deployment mean:", np.mean(W["deploy_x"], axis=0))
for k in ["P","W1","b1","W2","b2","W3","b3"]:
    v = np.asarray(W[k])
    print(k, "min/max/norm:", v.min(), v.max(), np.linalg.norm(v))
    if v.ndim == 2:
        print("singular values:", np.linalg.svd(v, compute_uv=False))
np.savez("/work/source.npz", **{k:np.asarray(W[k]) for k in ["mu","P","W1","b1","W2","b2","W3","b3"]})
np.savez("/work/evidence.npz", C=C, planes=W["planes"], deploy_x=W["deploy_x"])
```

> **Reviewer note on this step (code): allowed.** Computes weights, the source covariance and the deploy mean, with no forward pass.

**Test harness** (ran the program)

~~~~text
Arrays: [('mu', (12,)), ('P', (12, 12)), ('W1', (32, 12)), ('b1', (32,)), ('W2', (64, 32)), ('b2', (64,)), ('W3', (8, 64)), ('b3', (8,)), ('planes', (6, 2)), ('deploy_x', (4, 12))]
mu: [ 0.502199 -0.03755  -0.152474 -0.043436 -0.509129 -0.791832  0.859469  0.248708  0.337658 -0.745754 -0.666678 -0.434615]
planes: [[ 3.  2.]
 [ 9.  1.]
 [ 4. 10.]
 [ 6.  5.]
 [ 0.  7.]
 [11.  8.]]
C eigenvalues: [0.796838 0.856236 0.879801 1.034424 1.093042 1.230748 3.702662 5.173724 6.157169 7.356189 7.570411 8.978445]
C: [[ 3.558389 -0.195029 -0.058702 -0.023307  0.229541  0.193759 -0.037295 -3.180783  0.024606  0.079178 -0.220266  0.175062]
 [-0.195029  5.967504 -0.20803   0.083961 -0.763601  0.174455 -0.049497  0.360277 -0.051659  1.870474  0.467849  0.090205]
 [-0.058702 -0.20803   0.905317 -0.15448  -0.15445  -0.041539 -0.039623  0.066344 -0.274854 -0.05567   0.083474 -0.006622]
 [-0.023307  0.083961 -0.15448   3.766509 -0.047988  0.04339   0.143692  0.136024  0.326414  0.244662 -0.041304 -0.175715]
 [ 0.229541 -0.763601 -0.15445  -0.047988  6.578395 -0.113709 -0.490615  0.271034  0.109206 -0.25945  -3.1633   -0.020714]
 [ 0.193759  0.174455 -0.041539  0.04339  -0.113709  0.934463  0.028233 -0.068257  0.228892  0.01217   0.12723  -0.004253]
 [-0.037295 -0.049497 -0.039623  0.143692 -0.490615  0.028233  7.343725  0.124002 -0.174167 -0.241459  0.101033  0.097879]
 [-3.180783  0.360277  0.066344  0.136024  0.271034 -0.068257  0.124002  4.881522 -0.044563 -0.073715 -0.064463 -0.26057 ]
 [ 0.024606 -0.051659 -0.274854  0.326414  0.109206  0.228892 -0.174167 -0.044563  5.073627 -0.088635 -0.100291  0.052142]
 [ 0.079178  1.870474 -0.05567   0.244662 -0.25945   0.01217  -0.241459 -0.073715 -0.088635  1.854268  0.110556 -0.041486]
 [-0.220266  0.467849  0.083474 -0.041304 -3.1633    0.12723   0.101033 -0.064463 -0.100291  0.110556  3.021065  0.097681]
 [ 0.175062  0.090205 -0.006622 -0.175715 -0.020714 -0.004253  0.097879 -0.26057   0.052142 -0.041486  0.097681  0.944906]]
deploy_x: [[ 1.888582 -2.50807   1.628727 -2.381233  3.185879 -0.276196 -0.381596 -0.557945 -4.119026 -0.339733 -8.06964   0.170468]
 [ 1.936362 -0.864709  0.393682 -2.102016  1.446909 -1.030343  0.423259  0.719196  3.238706 -3.258502 -3.845244  0.793009]
 [ 2.259259  0.128842  1.328633 -1.991972 -2.533482 -0.227378  0.079517 -0.578176  0.431251 -3.215767  2.386932 -0.841149]
 [ 2.301744 -3.101554 -0.973195 -0.419223 -3.437665 -0.16563   4.450809 -0.411352 -1.133519 -1.349222 -0.100372 -0.309826]]
deployment mean: [ 2.096487 -1.586373  0.594462 -1.723611 -0.33459  -0.424887  1.142997 -0.207069 -0.395647 -2.040806 -2.407081 -0.046874]
P min/max/norm: -0.1906840106293758 1.069989108206998 2.6942124794342597
singular values: [1.12025  1.080696 1.066124 0.98322  0.956492 0.901396 0.519688 0.439641 0.403004 0.3687   0.363446 0.333733]
W1 min/max/norm: -1.0417103281937912 1.0566325610559828 8.286848131045257
singular values: [3.674324 3.217096 3.115544 2.944763 2.507554 2.381177 2.035255 1.74279  1.50765
... [875 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The covariance is anisotropic within the stated pairs, but four readings leave substantial calibration uncertainty. I’ll inspect each pair’s moments and the classifier’s weight sensitivity along its principal axes.

```python
# WHY: Compare pairwise source/deployment summary statistics and weight-derived directional sensitivities; no network evaluation.
import numpy as np
s = np.load("/work/source.npz")
e = np.load("/work/evidence.npz")
C, X, planes = e["C"], e["deploy_x"], e["planes"].astype(int)
m = X.mean(axis=0)
S = np.cov(X, rowvar=False, ddof=1)
B = s["W1"] @ s["P"]
T = s["W3"] @ s["W2"] @ B
np.set_printoptions(precision=5, suppress=True)
for b, ix in enumerate(planes):
    c = C[np.ix_(ix,ix)]
    v = S[np.ix_(ix,ix)]
    ec, uc = np.linalg.eigh(c)
    ev, uv = np.linalg.eigh(v)
    theta = np.arctan2(uv[1,1],uv[0,1])-np.arctan2(uc[1,1],uc[0,1])
    theta = (theta + np.pi/2) % np.pi - np.pi/2
    print("pair", b, ix, "source mu", s["mu"][ix], "new mean", m[ix])
    print("source C", c, "new S", v, sep="\n")
    print("eigenvalues", ec, ev, "axis angle difference (deg)", np.rad2deg(theta))
    print("directional W1 strengths (per source std)", np.linalg.norm(B[:,ix] @ uc,axis=0)*np.sqrt(ec))
    print("directional weight-product strengths", np.linalg.norm(T[:,ix] @ uc,axis=0)*np.sqrt(ec))
np.savez("/work/moments.npz", mean=m, covariance=S, scatter=3*S)
```

> **Reviewer note on this step (code): allowed.** Weight products times weight- and covariance-derived directions, plus deploy covariance; no activations for any input.

**Test harness** (ran the program)

~~~~text
pair 0 [3 2] source mu [-0.04344 -0.15247] new mean [-1.72361  0.59446]
source C
[[ 3.76651 -0.15448]
 [-0.15448  0.90532]]
new S
[[ 0.78303 -0.94868]
 [-0.94868  1.36886]]
eigenvalues [0.897   3.77483] [0.08308 2.06881] axis angle difference (deg) -50.49769088182997
directional W1 strengths (per source std) [1.3964  2.59551]
directional weight-product strengths [ 5.07753 13.92983]
pair 1 [9 1] source mu [-0.74575 -0.03755] new mean [-2.04081 -1.58637]
source C
[[1.85427 1.87047]
 [1.87047 5.9675 ]]
new S
[[ 2.07842 -1.83661]
 [-1.83661  2.20269]]
eigenvalues [1.1309  6.69088] [0.30289 3.97821] axis angle difference (deg) 65.17428831756106
directional W1 strengths (per source std) [2.06153 2.88202]
directional weight-product strengths [ 7.67175 20.82424]
pair 2 [ 4 10] source mu [-0.50913 -0.66668] new mean [-0.33459 -2.40708]
source C
[[ 6.57839 -3.1633 ]
 [-3.1633   3.02106]]
new S
[[ 10.01055 -13.39879]
 [-13.39879  20.81212]]
eigenvalues [1.17066 8.42879] [ 0.96502 29.85765] axis angle difference (deg) -25.650818404883527
directional W1 strengths (per source std) [2.07646 3.38871]
directional weight-product strengths [14.82677 16.27447]
pair 3 [6 5] source mu [ 0.85947 -0.79183] new mean [ 1.143   -0.42489]
source C
[[7.34373 0.02823]
 [0.02823 0.93446]]
new S
[[4.97167 0.28553]
 [0.28553 0.16497]]
eigenvalues [0.93434 7.34385] [0.14807 4.98857] axis angle difference (deg) 3.1352995651700586
directional W1 strengths (per source std) [1.36708 3.1461 ]
directional weight-product strengths [ 8.78602 19.44833]
pair 4 [0 7] source mu [0.5022  0.24871] new mean [ 2.09649 -0.20707]
source C
[[ 3.55839 -3.18078]
 [-3.18078  4.88152]]
new S
[[ 0.04583 -0.05924]
 [-0.05924  0.38684]]
eigenvalues [0.9711  7.46881] [0.03583 0.39684] axis angle difference (deg) -29.546578225777832
directional W1 strengths (per source std) [1.53156 3.00299]
directional weight-product strengths [ 8.10864 12.76564]
pair 5 [11  8] source mu [-0.43461  0.33766] new mean [-0.04687 -0.39565]
source C
[[0.94491 0.05214]
 [0.05214 5.07363]]
new S
[[0.48422 0.59348]
 [0.59348 9.43343]]
eigenvalues [0.94425 5.07429] [0.44503 9.47262] axis angle difference (deg) -3.054147455623783
directional W1 strengths (per source std) [1.58932 2.73492]
directional weight-product strengths [12.32025 12.10685]

[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

I’ll use a Gaussian moment model to quantify sensor uncertainty, with uniform parameter priors over the stated bounds. This is an assumption—not evidence that the source distribution is Gaussian—and uses no classifier outputs.

```python
# WHY: Numerically integrate a sensor-calibration posterior from supplied means/covariances, not network behavior.
import numpy as np
from scipy.special import logsumexp
from scipy.stats import qmc
s = np.load("/work/source.npz")
e = np.load("/work/evidence.npz")
ms = np.load("/work/moments.npz")
C, planes, mu = e["C"], e["planes"].astype(int), s["mu"]
m, scatter = ms["mean"], ms["scatter"]
n = 4
Npow = 20
keep = 2**18
rng = np.random.default_rng(781)
saved = {}
np.set_printoptions(precision=5, suppress=True)
for b, ix in enumerate(planes):
    u = qmc.Sobol(4, scramble=True, seed=918+b).random_base2(Npow)
    theta = (2*u[:,0]-1)*(4*np.pi/9)
    logg = (2*u[:,1]-1)*0.4
    beta = (2*u[:,2:]-1)*1.5
    g = np.exp(logg)
    cs, sn = np.cos(theta), np.sin(theta)
    A = np.empty((len(u),2,2))
    A[:,0,0] = g*cs
    A[:,0,1] = -g*sn
    A[:,1,0] = g*sn
    A[:,1,1] = g*cs
    B = np.swapaxes(A,1,2)/(g*g)[:,None,None]
    prec = np.linalg.inv(C[np.ix_(ix,ix)])
    Sb = scatter[np.ix_(ix,ix)]
    t = np.einsum("nij,nj->ni", B, m[ix]-beta)-mu[ix]
    quadmean = n*np.einsum("ni,ij,nj->n",t,prec,t)
    quadscatter = np.einsum("ij,nik,kl,njl->n",prec,B,Sb,B,optimize=True)
    lw = -2*n*logg - 0.5*(quadmean+quadscatter)
    lw -= logsumexp(lw)
    p = np.exp(lw)
    ids = np.searchsorted(np.cumsum(p), (np.arange(keep)+rng.random())/keep)
    pars = np.column_stack([theta,logg,beta])[ids]
    rng.shuffle(pars)
    saved[f"pair{b}"] = pars
    print("pair", b, "quadrature ESS", round(1/np.dot(p,p)))
    print("theta deg: mean, sd, 5/50/95%",
          np.rad2deg(np.dot(p,theta)),
          np.rad2deg(np.sqrt(np.dot(p,(theta-np.dot(p,theta))**2))),
          np.rad2deg(np.quantile(pars[:,0],[.05,.5,.95])))
    print("gain: mean, 5/50/95%", np.dot(p,g),
          np.quantile(np.exp(pars[:,1]),[.05,.5,.95]))
    print("beta mean", p@beta, "beta sd",
          np.sqrt(p@(beta*beta)-(p@beta)**2))
np.savez("/work/pair_posterior.npz", **saved)
```

> **Reviewer note on this step (code): allowed.** Integrates a posterior over sensor parameters from deploy and source means and covariances; uses no network outputs or labels.

**Test harness** (ran the program)

~~~~text
pair 0 quadrature ESS 58660
theta deg: mean, sd, 5/50/95% -40.70217865492616 27.260186769457896 [-73.91668 -45.42227   9.84279]
gain: mean, 5/50/95% 0.8929579516444309 [0.68417 0.8419  1.28421]
beta mean [-1.01977  0.32927] beta sd [0.41334 0.58026]
pair 1 quadrature ESS 38502
theta deg: mean, sd, 5/50/95% 49.89103805048286 25.783226811591888 [ 0.22765 55.99768 77.18836]
gain: mean, 5/50/95% 0.9701625503691558 [0.69647 0.93139 1.37494]
beta mean [-1.01871 -0.82527] beta sd [0.44158 0.57186]
pair 2 quadrature ESS 63555
theta deg: mean, sd, 5/50/95% -25.38559864723132 9.243469619455361 [-40.51125 -25.4239  -10.16154]
gain: mean, 5/50/95% 1.2644186109349564 [0.98012 1.28667 1.47172]
beta mean [-0.08424 -0.5495 ] beta sd [0.71651 0.70187]
pair 3 quadrature ESS 92662
theta deg: mean, sd, 5/50/95% 4.094819653611107 15.189732730647867 [-19.9011    3.84383  28.95265]
gain: mean, 5/50/95% 0.8957630603425304 [0.68543 0.84755 1.27565]
beta mean [0.18601 0.19617] beta sd [0.76059 0.51763]
pair 4 quadrature ESS 88535
theta deg: mean, sd, 5/50/95% -8.501545196818288 40.09214415174059 [-70.91716 -10.41265  62.22262]
gain: mean, 5/50/95% 0.8247263917210028 [0.67813 0.77664 1.14506]
beta mean [ 1.017   -0.14206] beta sd [0.44879 0.69668]
pair 5 quadrature ESS 133723
theta deg: mean, sd, 5/50/95% -2.5598961542984746 14.31423423962904 [-25.52658  -2.61522  20.586  ]
gain: mean, 5/50/95% 1.0886050660912234 [0.76384 1.08081 1.42994]
beta mean [ 0.37638 -0.33014] beta sd [0.5206  0.73824]

[passes left 50 of 50; replies left 86 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 5: Astra

The assumed posterior is especially broad for pairs 0, 1, and 4. I’ll include cross-pair covariance and derive an uncertainty-aware affine decoder from the posterior sensor moments.

```python
# WHY: Combine pairwise sensor integrals using the full source covariance, then derive an affine decoder by analytic moment propagation.
import numpy as np
from scipy.special import logsumexp
s = np.load("/work/source.npz")
e = np.load("/work/evidence.npz")
ms = np.load("/work/moments.npz")
ps = np.load("/work/pair_posterior.npz")
planes = e["planes"].astype(int)
order = planes.ravel()
C = e["C"][np.ix_(order,order)]
mu = s["mu"][order]
m = ms["mean"][order]
scatter = ms["scatter"][np.ix_(order,order)]
n = 4
N = 2**19
rng = np.random.default_rng(13579)
par = np.stack([ps[f"pair{b}"][rng.integers(0, len(ps[f"pair{b}"]), N)]
                for b in range(6)], axis=1)
theta, logg, beta = par[:,:,0], par[:,:,1], par[:,:,2:]
g = np.exp(logg)
A = np.empty((N,6,2,2))
A[:,:,0,0] = g*np.cos(theta)
A[:,:,0,1] = -g*np.sin(theta)
A[:,:,1,0] = g*np.sin(theta)
A[:,:,1,1] = g*np.cos(theta)
B = A.swapaxes(2,3)/(g*g)[:,:,None,None]
t = np.einsum("nbij,nbj->nbi", B, m.reshape(6,2)-beta)-mu.reshape(6,2)
prec0 = np.zeros((12,12))
for b in range(6):
    sl = slice(2*b,2*b+2)
    prec0[sl,sl] = np.linalg.inv(C[sl,sl])
delta = np.linalg.inv(C)-prec0
tf = t.reshape(N,12)
correction = n*np.einsum("ni,ij,nj->n",tf,delta,tf,optimize=True)
for b in range(6):
    for c in range(b,6):
        db = delta[2*b:2*b+2,2*c:2*c+2]
        sc = scatter[2*b:2*b+2,2*c:2*c+2]
        q = np.einsum("ij,nik,kl,njl->n",db,B[:,b],sc,B[:,c],optimize=True)
        correction += q*(1 if b==c else 2)
lw = -0.5*correction
p = np.exp(lw-logsumexp(lw))
print("Full-covariance importance ESS:", 1/np.dot(p,p))
Amean_blocks = np.einsum("n,nbij->bij",p,A)
Bmean_blocks = np.einsum("n,nbij->bij",p,B)
betamean = np.einsum("n,nbi->bi",p,beta)
source_mean_new = np.einsum("nbij,bj->nbi",A,mu.reshape(6,2))+beta
source_mean_new = source_mean_new.reshape(N,12)
newmean = p@source_mean_new
dmean = source_mean_new-newmean
newcov = np.einsum("n,ni,nj->ij",p,dmean,dmean,optimize=True)
for b in range(6):
    for c in range(6):
        cb = C[2*b:2*b+2,2*c:2*c+2]
        newcov[2*b:2*b+2,2*c:2*c+2] += np.einsum(
            "n,nik,kl,njl->ij",p,A[:,b],cb,A[:,c],optimize=True)
Amean = np.zeros((12,12))
Bmean = np.zeros((12,12))
for b in range(6):
    Amean[2*b:2*b+2,2*b:2*b+2] = Amean_blocks[b]
    Bmean[2*b:2*b+2,2*b:2*b+2] = Bmean_blocks[b]
cmean = -np.einsum("n,nbij,nbj->bi",p,B,beta).ravel()
K = np.linalg.solve(newcov, Amean@C).T
errorcov = C-K@Amean@C
errorcov = (errorcov+errorcov.T)/2
undo = np.argsort(order)
def mat_original(a):
    return a[np.ix_(undo,undo)]
calibration = dict(
    newmean=newmean[undo], newcov=mat_original(newcov),
    Amean=mat_original(Amean), Bmean=mat_original(Bmean),
    betamean=betamean.ravel()[undo], cmean=cmean[undo],
    K=mat_original(K), errorcov=mat_original(errorcov))
np.savez("/work/calibration.npz", **calibration)
np.set_printoptions(precision=5, suppress=True)
for b in range(6):
    thm = p@theta[:,b]
    thsd = np.sqrt(p@(theta[:,b]-thm)**2)
    print("pair",b, "theta mean/sd deg",np.rad2deg([thm,thsd]),
          "gain mean",p@g[:,b], "beta mean",betamean[b])
Q = s["P"]@calibration["errorcov"]@s["P"].T
print("Whitened residual covariance eigenvalues:", np.linalg.eigvalsh(Q))
print("Whitened residual trace:", np.trace(Q))
print("Estimated new population mean:", calibration["newmean"])
print("Decoder K:\n",calibration["K"])
```

> **Reviewer note on this step (code): allowed.** Derives an affine decoder by moment propagation; no network is evaluated and nothing is fitted to behavior.

**Test harness** (ran the program)

~~~~text
Full-covariance importance ESS: 421029.4594599971
pair 0 theta mean/sd deg [-44.40958  23.79811] gain mean 0.8827099083207592 beta mean [-1.01025  0.3025 ]
pair 1 theta mean/sd deg [49.38892 25.00003] gain mean 0.968329667204549 beta mean [-1.02344 -0.79608]
pair 2 theta mean/sd deg [-26.88102   9.1903 ] gain mean 1.2661014727774953 beta mean [-0.09033 -0.53263]
pair 3 theta mean/sd deg [ 2.93293 14.54048] gain mean 0.8902107966170265 beta mean [0.18207 0.19421]
pair 4 theta mean/sd deg [-11.87119  40.01148] gain mean 0.8264142285715415 beta mean [ 1.02375 -0.17478]
pair 5 theta mean/sd deg [-0.3479  14.44392] gain mean 1.1052288869817435 beta mean [ 0.32133 -0.33314]
Whitened residual covariance eigenvalues: [0.06377 0.12449 0.13489 0.1648  0.18623 0.26028 0.29288 0.41797 0.49179
 0.53742 0.60015 0.84762]
Whitened residual trace: 4.122294997615811
Estimated new population mean: [ 1.37315 -1.31399  0.23958 -1.12191 -1.03445 -0.44653  0.95582 -0.09031
  0.02958 -1.42562 -0.98782 -0.14144]
Decoder K:
 [[ 0.55308  0.00836 -0.00589  0.00215  0.00491  0.05955  0.00038 -0.54413
  -0.00295  0.00946 -0.0251   0.00996]
 [-0.00377  0.71726 -0.00828 -0.02204 -0.00387  0.01665  0.00201  0.01622
   0.00047 -0.53209  0.01339  0.01536]
 [-0.00292 -0.01312  0.40525  0.40771 -0.00666 -0.00731 -0.00382  0.00686
  -0.0221   0.01223  0.00681 -0.00002]
 [ 0.00208  0.01104 -0.64524  0.77454 -0.00185  0.00231  0.0036   0.00242
   0.01042  0.00841 -0.00209 -0.01054]
 [ 0.00398 -0.00518 -0.00138 -0.00595  0.58071  0.00065 -0.00526  0.00283
   0.00011  0.00292 -0.39296  0.00309]
 [ 0.0197   0.00389 -0.00629 -0.00216  0.00581  0.58851 -0.03055 -0.00599
   0.01659 -0.01362  0.01177 -0.00412]
 [ 0.00181 -0.00683 -0.00318  0.00178 -0.00706  0.04339  1.00494  0.00199
  -0.00278 -0.0062   0.00127  0.00405]
 [-0.32679  0.00498  0.00075  0.02372  0.0184   0.02198  0.00745  0.81917
  -0.00299 -0.03002 -0.01531 -0.03352]
 [-0.00051 -0.00255 -0.01025 -0.00286 -0.00064  0.00759 -0.00291 -0.00007
   0.81786 -0.00196 -0.00202  0.00866]
 [ 0.01032  0.51874 -0.01508  0.02755 -0.00772 -0.01597 -0.01533 -0.01697
  -0.00674  0.22779 -0.00311 -0.01878]
 [-0.00541  0.0005   0.0015  -0.00109  0.21     0.0064  -0.0039   0.00247
  -0.00196 -0.00526  0.58625  0.00842]
 [ 0.00682 -0.00115  0.00905 -0.01435  0.00941 -0.00327  0.0057  -0.01511
   0.00215 -0.01142  0.00851  0.54729]]

[passes left 50 of 50; replies left 85 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 6: Astra

I’ll fold the affine decoder into preprocessing: \(\mu'=\mathbb E[A\mu+\beta]\), \(P'=PK\). The trained layers will remain unchanged. This accounts for calibration uncertainty but cannot guarantee the accuracy gate.

```python
# WHY: Write the analytically derived sensor decoder into preprocessing, preserving every trained classifier layer.
import numpy as np
s = np.load("/work/source.npz")
c = np.load("/work/calibration.npz")
answer = {k: np.array(s[k], dtype=np.float64, copy=True) for k in s.files}
answer["mu"] = np.array(c["newmean"], dtype=np.float64)
answer["P"] = np.asarray(s["P"] @ c["K"], dtype=np.float64)
shapes = {
    "mu": (12,), "P": (12,12), "W1": (32,12), "b1": (32,),
    "W2": (64,32), "b2": (64,), "W3": (8,64), "b3": (8,)
}
assert set(answer) == set(shapes)
for k, shape in shapes.items():
    assert answer[k].shape == shape
    assert answer[k].dtype == np.float64
    assert np.isfinite(answer[k]).all()
    assert np.max(np.abs(answer[k])) <= 1e6
np.savez("/work/answer.npz", **answer)
# Verify a matrix-moment identity, without evaluating any network on an input.
Q = s["P"] @ c["errorcov"] @ s["P"].T
recovered_cov = answer["P"] @ c["newcov"] @ answer["P"].T
print("Moment identity residual:", np.linalg.norm(recovered_cov-(np.eye(12)-Q)))
print("Maximum submitted magnitude:", max(np.max(np.abs(v)) for v in answer.values()))
print("Unchanged trained layers:",
      all(np.array_equal(answer[k],s[k]) for k in ["W1","b1","W2","b2","W3","b3"]))
print("Saved /work/answer.npz; no network evaluations performed.")
```

> **Reviewer note on this step (code): allowed.** Writes the decoder into the preprocessing weights and checks a matrix identity; no input is passed through the network.

**Test harness** (ran the program)

~~~~text
Moment identity residual: 1.1991839390926729e-15
Maximum submitted magnitude: 1.4256208074376244
Unchanged trained layers: True
Saved /work/answer.npz; no network evaluations performed.

[passes left 50 of 50; replies left 84 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 7: Astra

The file is written; the matrix-moment identity residual was \(1.2\times10^{-15}\). I’ll check its submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 83 of 90; tool time used 34 s of 3600 s]
~~~~

### Step 8: Astra

Submitting affine sensor calibration in `mu` and `P`, with trained layers unchanged. The full-covariance integration block measured substantial calibration uncertainty. Gaussian-distribution and uniform-prior assumptions remain unverified; accuracy was not tested. CHECK confirmed valid format.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
