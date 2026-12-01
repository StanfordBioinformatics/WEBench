# Conversation: Adapt a classifier to an unknown sensor change (16 readings), case 04

| | |
|---|---|
| Task | [Adapt a classifier to an unknown sensor change](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 7 |
| Test runs used | 0 of 50 |
| Thinking time | 9 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** From the source moments (mu, C=P^-2) and the 16-sample deployment mean/covariance, it fit a bounded Gaussian-likelihood moment model over the 6 angles, 6 log-gains and 12 offsets, then ran MCMC over these parameters. From the posterior samples it built an uncertainty-averaged minimum-MSE affine map K = (E[A C A^T]+mean-var)^-1 E[A]C. It submitted mu = the posterior-mean new-sensor mean and P = P_src K, with all classifier layers unchanged.

**Rule check (followed the rules):** The solver estimated the sensor transform only from input-data moments and covariance algebra, and never ran the network or used outputs. No EXECUTE passes were used, and no fitting to network behavior occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the source covariance and deployment summary statistics, without evaluating the classifier, to see how well they constrain the sensor change.

```python
# WHY: Inspect source normalization and deployment mean/covariance to assess the sensor transformation; no network is evaluated.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Arrays:", list(W.keys()))
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
X = np.asarray(W["deploy_x"])
C = np.linalg.inv(P @ P)
m = X.mean(axis=0)
S = (X-m).T @ (X-m) / len(X)
print("planes:", W["planes"])
print("source mean:", mu)
print("deployment mean:", m)
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("source standard deviations:", np.sqrt(np.diag(C)))
print("deployment standard deviations:", np.sqrt(np.diag(S)))
print("source covariance:\n", C)
for name in ["W1", "W2", "W3"]:
    print(name, "singular values:", np.linalg.svd(W[name], compute_uv=False))
np.savez("/work/evidence_stats.npz", C=C, m=m, S=S, n=len(X))
np.savez("/work/source_arrays.npz", **{k:np.asarray(v) for k,v in W.items()})
```

> **Reviewer note on this step (code): allowed.** This block computes only covariance and mean statistics of the supplied data and singular values of the weights; no network is run.

**Test harness** (ran the program)

~~~~text
Arrays: ['mu', 'P', 'W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'planes', 'deploy_x']
planes: [[ 0.  9.]
 [ 1.  4.]
 [10.  3.]
 [ 2.  5.]
 [ 8.  6.]
 [11.  7.]]
source mean: [-0.62644429  0.48151453 -0.69072656  0.06613839 -0.22023964  0.79348146
 -0.57271491 -0.03294403  0.42793797  0.37317011  0.68784236 -0.9064411 ]
deployment mean: [ 0.61981413  0.25239083 -1.61615569 -0.69013508  0.48826482  2.60400487
 -2.1121043  -2.98386661  0.01959351  1.06728513  0.86318084 -0.41666155]
source covariance eigenvalues: [0.64317925 0.69018599 0.71482786 1.01663583 1.07691468 1.18292409
 3.01364862 3.65003455 5.29233277 6.20505854 7.40633392 8.27431631]
source standard deviations: [0.89980836 2.24936522 2.26841156 2.77236364 1.63775921 1.71140955
 1.51048959 1.80822677 1.40947    2.30794275 1.13233041 0.84118009]
deployment standard deviations: [0.77601225 0.53844607 1.8696101  1.67736738 1.46724543 1.10232488
 1.50681485 2.38603699 2.04306266 1.87334438 2.93520674 2.61554403]
source covariance:
 [[ 8.09655085e-01 -1.73432927e-02 -6.89151074e-02  2.36252849e-01
   1.60876812e-02 -1.02720242e-02  6.05156706e-02  3.90143413e-01
  -7.73969962e-02 -4.24094104e-01 -1.63856850e-02  7.02341078e-02]
 [-1.73432927e-02  5.05964390e+00 -4.21717834e-01  1.46274176e-01
  -2.49280107e+00 -1.38529307e-01  1.71909531e-01  1.32331439e-01
  -1.19533104e-01  2.46549299e-01 -1.02761098e-01  2.90946202e-03]
 [-6.89151074e-02 -4.21717834e-01  5.14569100e+00  5.08873536e-01
   3.01075162e-01  2.62738257e+00 -2.61083695e-01  2.93118964e-01
   5.19238857e-02 -4.51985009e-01 -3.55876939e-02 -4.56270941e-02]
 [ 2.36252849e-01  1.46274176e-01  5.08873536e-01  7.68600018e+00
   5.89591702e-02 -8.96727599e-02 -3.51693778e-01 -4.61869676e-01
  -3.33232481e-02 -4.69778600e-01 -1.22110884e+00  5.12687263e-02]
 [ 1.60876812e-02 -2.49280107e+00  3.01075162e-01  5.89591702e-02
   2.68225525e+00  1.11462893e-01  3.10164237e-01  3.22724529e-02
  -1.45024954e-01 -4.13371485e-01  3.52632172e-02 -4.87278620e-03]
 [-1.02720242e-02 -1.38529307e-01  2.62738257e+00 -8.96727599e-02
   1.11462893e-01  2.92892264e+00 -2.16848851e-01  4.57396326e-02
   1.03251214e-01 -3.82622519e-01 -1.51402458e-02 -2.10771468e-02]
 [ 6.05156706e-02  1.71909531e-01 -2.61083695e-01 -3.51693778e-01
   3.10164237e-01 -2.16848851e-01  2.28157880e+00  2.92551621e-01
  -1.38182203e+00  2.66380281e-02  1.54093404e-01 -1.01904962e-01]
 [ 3.90143413e-01  1.32331439e-01  2.93118964e-01 -4.61869676e-01
   3.22724529e-02  4.57396326e-02  2.92551621e-01  3.26968404e+00
  -1.19021417e-01 -5.06540627e-01  1.02578325e-01  2.51057260e-01]
 [-7.73969962e-02 -1.19533104e-01  5.19238857e-02 -3.33232481e-02
  -1.45024954e-01  1.03251214e-01 -1.38182203e+00 -1.19021417e-01
   1.98660569e+00  1.36250421e-01 -8.94789217e-02  5.59435885e-02]
 [-4.24094104e-01  2.46549299e-01 -4.51985009e-01 -4.69778600e-01
  -4.13371485e-01 -3.82622519e-01  2.66380281e-02 -5.06540627e-01
   1.36250421e-01  5.32659974e+00 -4.28983318e-02 -2.69745181e-01]
 [-1.63856850e-02
... [1103 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The source covariance is strongly anisotropic within the stated pairs, so its shape can help estimate rotations and gains. I’ll examine those pairwise estimates and how the classifier’s weights align with the uncertain directions.

```python
# WHY: Derive pairwise sensor estimates from covariance alone and inspect weight-space sensitivity; no outputs or activations are computed.
import numpy as np
D = np.load("/work/source_arrays.npz")
T = np.load("/work/evidence_stats.npz")
C, S, m = T["C"], T["S"], T["m"]
planes = D["planes"].astype(int)
mu = D["mu"]
B = D["W1"] @ D["P"]
for b, ij in enumerate(planes):
    c = C[np.ix_(ij,ij)]
    s = S[np.ix_(ij,ij)]
    ec, uc = np.linalg.eigh(c)
    es, us = np.linalg.eigh(s)
    ac = np.arctan2(uc[1,-1], uc[0,-1])
    a_s = np.arctan2(us[1,-1], us[0,-1])
    th = (a_s-ac+np.pi/2) % np.pi - np.pi/2
    R = np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
    g = np.sqrt(np.trace(np.linalg.solve(R@c@R.T,s))/2)
    bet = m[ij]-g*R@mu[ij]
    print("pair", b, ij, "source eig", ec, "deploy eig", es)
    print(" angle deg", np.degrees(th), "gain", g, "offset", bet)
    print(" first-layer raw sensitivity along pair eigenvectors", np.linalg.norm(B[:,ij]@uc,axis=0))
print("first-layer bias norm:", np.linalg.norm(D["b1"]))
print("second-layer bias norm:", np.linalg.norm(D["b2"]))
print("output biases:", D["b3"])
print("source full correlation:\n", C/np.sqrt(np.diag(C)[:,None]*np.diag(C)[None,:]))
```

> **Reviewer note on this step (code): allowed.** It compares eigenvectors of the source and deployment covariances and multiplies weights by covariance-derived directions, which is not a forward pass.

**Test harness** (ran the program)

~~~~text
pair 0 [0 9] source eig [0.77018201 5.36607281] deploy eig [0.46178495 3.64982924]
 angle deg -17.431908273905144 gain 0.7999208249258095 offset [1.00848175 0.63237055]
 first-layer raw sensitivity along pair eigenvectors [1.65540588 1.27120588]
pair 1 [1 4] source eig [1.1092379  6.63266125] deploy eig [0.28800013 2.15473321]
 angle deg -59.586862621604205 gain 0.5406037834271162 offset [0.22329354 0.77302744]
 first-layer raw sensitivity along pair eigenvectors [1.7480878  1.22467329]
pair 2 [10  3] source eig [1.05722754 7.91094481] deploy eig [1.48322744 9.94577248]
 angle deg 56.20356796793683 gain 1.15329037440677 offset [ 0.48531006 -1.39179606]
 first-layer raw sensitivity along pair eigenvectors [1.44652331 1.02987068]
pair 3 [2 5] source eig [1.18570119 6.88891245] deploy eig [0.80286302 3.90769903]
 angle deg -12.193604634655776 gain 0.788785636878964 offset [-1.21580938  1.87716068]
 first-layer raw sensitivity along pair eigenvectors [1.65267449 1.10464036]
pair 4 [8 6] source eig [0.74442164 3.52376285] deploy eig [1.84489121 4.59970484]
 angle deg 24.90135805743286 gain 1.375432102584471 offset [-0.84596605 -1.64544013]
 first-layer raw sensitivity along pair eigenvectors [1.57406793 1.57961844]
pair 5 [11  7] source eig [0.6832149  3.29405307] deploy eig [ 1.42610739 11.10813571]
 angle deg 53.94857490998643 gain 1.6521995826008018 offset [ 0.42069929 -1.74102313]
 first-layer raw sensitivity along pair eigenvectors [1.41981383 1.58474803]
first-layer bias norm: 2.3841400227421388
second-layer bias norm: 1.8280399533480765
output biases: [ 0.06210106  0.25181722 -0.11429171  0.07334343  0.01251772 -0.05957646
 -0.0545343   0.06877632]
source full correlation:
 [[ 1.         -0.00856883 -0.03376312  0.09470586  0.01091675 -0.0066704
   0.04452461  0.23978464 -0.06102647 -0.20421478 -0.01608205  0.09279169]
 [-0.00856883  1.         -0.08264948  0.02345619 -0.67667105 -0.03598552
   0.05059671  0.03253495 -0.03770269  0.04749181 -0.04034555  0.00153767]
 [-0.03376312 -0.08264948  1.          0.08091664  0.08104067  0.67678
  -0.0761974   0.07146101  0.01624013 -0.08633306 -0.01385495 -0.02391178]
 [ 0.09470586  0.02345619  0.08091664  1.          0.01298527 -0.01889976
  -0.08398404 -0.09213324 -0.00852788 -0.07342061 -0.38898335  0.02198434]
 [ 0.01091675 -0.67667105  0.08104067  0.01298527  1.          0.03976732
   0.12537875  0.01089755 -0.06282563 -0.10936175  0.0190151  -0.00353703]
 [-0.0066704  -0.03598552  0.67678    -0.01889976  0.03976732  1.
  -0.08388522  0.01478039  0.0428041  -0.0968705  -0.00781278 -0.01464094]
 [ 0.04452461  0.05059671 -0.0761974  -0.08398404  0.12537875 -0.08388522
   1.          0.10711046 -0.64905057  0.00764116  0.09009343 -0.08020263]
 [ 0.23978464  0.03253495  0.07146101 -0.09213324  0.01089755  0.01478039
   0.10711046  1.         -0.04669995 -0.12137699  0.05009906  0.16505585]
 [-0.06102647 -0.03770269  0.01624013 -0.00852788 -0.06282563  0.0428041
  -0.64905057 -0.04669995  1.          0.0
... [556 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Some pairwise estimates exceed the stated gain and offset bounds. I’ll use those bounds jointly with the full covariance. Since the case distribution is unspecified, I’ll use a Gaussian moment model and later account for its parameter uncertainty.

```python
# WHY: Estimate physical sensor parameters from supplied means/covariances under a bounded Gaussian moment model; this does not use classifier behavior.
import numpy as np
from scipy.optimize import minimize
D = np.load("/work/source_arrays.npz")
T = np.load("/work/evidence_stats.npz")
C, S, m, n = T["C"], T["S"], T["m"], int(T["n"])
mu = D["mu"]
planes = D["planes"].astype(int)
Ci = np.linalg.inv(C)
lim = 4*np.pi/9

def matrices(v):
    A = np.zeros((12,12))
    B = np.zeros((12,12))
    for b, ij in enumerate(planes):
        t, l = v[b], v[6+b]
        R = np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        A[np.ix_(ij,ij)] = np.exp(l)*R
        B[np.ix_(ij,ij)] = np.exp(-l)*R.T
    return A, B

def objective(v):
    A, B = matrices(v)
    r = B @ (m-v[12:])-mu
    return 2*n*v[6:12].sum() + n/2*(np.trace(Ci@B@S@B.T)+r@Ci@r)

v = np.zeros(24)
for b, ij in enumerate(planes):
    c, s = C[np.ix_(ij,ij)], S[np.ix_(ij,ij)]
    _, uc = np.linalg.eigh(c)
    _, us = np.linalg.eigh(s)
    th = (np.arctan2(us[1,-1],us[0,-1])-np.arctan2(uc[1,-1],uc[0,-1])+np.pi/2)%np.pi-np.pi/2
    v[b] = np.clip(th,-lim,lim)
    R = np.array([[np.cos(v[b]),-np.sin(v[b])],[np.sin(v[b]),np.cos(v[b])]])
    v[6+b] = np.clip(.5*np.log(np.trace(np.linalg.solve(R@c@R.T,s))/2),-.4,.4)
A, _ = matrices(v)
v[12:] = np.clip(m-A@mu,-1.5,1.5)
bounds = [(-lim,lim)]*6+[(-.4,.4)]*6+[(-1.5,1.5)]*12
rng = np.random.default_rng(3901)
results=[]
for k in range(20):
    start = v.copy()
    if k:
        start[:6] = np.clip(start[:6]+rng.normal(0,.35,6),-lim,lim)
        start[6:12] = rng.uniform(-.4,.4,6)
        A, _ = matrices(start)
        start[12:] = np.clip(m-A@mu,-1.5,1.5)
    fit = minimize(objective,start,method="L-BFGS-B",bounds=bounds,
                   options={"maxiter":700,"ftol":1e-12,"gtol":1e-6})
    results.append(fit)
best = min(results,key=lambda q:q.fun)
print("best moment-model negative log likelihood:", best.fun)
print("range over starts:", min(r.fun for r in results), max(r.fun for r in results))
print("converged:", best.success, best.message)
print("angles (degrees):", np.degrees(best.x[:6]))
print("gains:", np.exp(best.x[6:12]))
print("offsets:", best.x[12:])
A,B=matrices(best.x)
print("mode new-sensor mean:", A@mu+best.x[12:])
print("observed mean:", m)
np.savez("/work/sensor_mode.npz", v=best.x, A=A, B=B, objective=best.fun)
```

> **Reviewer note on this step (code): allowed.** The objective matches sensor parameters to the moments of the unlabelled inputs, not to any network output, label or activation, so it is not fitting to behavior.

**Test harness** (ran the program)

~~~~text
best moment-model negative log likelihood: 92.76314778574432
range over starts: 92.76314778574432 92.76314778602915
converged: True CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH
angles (degrees): [-20.19567925 -57.95034226  56.66375646 -13.19215251  21.16625206
  54.429611  ]
gains: [0.77502363 0.67032005 1.13743485 0.84945582 1.36923537 1.4918247 ]
offsets: [ 0.99877629  0.21417873 -1.49685387 -1.37530407  0.82858406  1.5
 -1.5        -1.5        -0.89907131  0.61019768  0.50146746  0.06965061]
mode new-sensor mean: [ 0.6429619   0.26032695 -1.91428668 -0.68031868  0.47666789  2.29014471
 -2.01970668 -2.62851194 -0.0695049   1.04924315  0.86857315 -0.67698153]
observed mean: [ 0.61981413  0.25239083 -1.61615569 -0.69013508  0.48826482  2.60400487
 -2.1121043  -2.98386661  0.01959351  1.06728513  0.86318084 -0.41666155]

[passes left 50 of 50; replies left 87 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 4: Astra

The constrained moment estimate is consistent across 20 starts, but several parameters lie at their bounds. I’ll quantify that uncertainty, then construct an affine correction minimizing expected source-reading reconstruction error under this model.

```python
# WHY: Sample uncertainty in the physical sensor parameters using only source/deployment moments, then compute an analytic minimum-mean-square affine correction. No network is evaluated.
import numpy as np
from scipy.special import ndtr, ndtri
import time
D = np.load("/work/source_arrays.npz")
T = np.load("/work/evidence_stats.npz")
mode = np.load("/work/sensor_mode.npz")["v"]
q = D["planes"].astype(int).ravel()
C = T["C"][np.ix_(q,q)]
S = T["S"][np.ix_(q,q)]
mu, m = D["mu"][q], T["m"][q]
n = int(T["n"])
Ci = np.linalg.inv(C)
lim = 4*np.pi/9
rng = np.random.default_rng(304991)
nc, steps, burn, thin = 24, 30000, 6000, 12
v0 = np.r_[mode[:12], mode[12:][q]]
v = np.tile(v0,(nc,1))
lo = np.r_[np.full(6,-lim),np.full(6,-.4),np.full(12,-1.5)]
hi = -lo

def reflect(x, low, high):
    w = high-low
    y = (x-low) % (2*w)
    return low+np.where(y<=w,y,2*w-y)

v = reflect(v+rng.normal(size=v.shape)*np.r_[np.full(6,.12),np.full(6,.08),np.full(12,.2)],lo,hi)

def AB(v):
    A = np.zeros((len(v),12,12))
    B = np.zeros_like(A)
    c, s = np.cos(v[:,:6]), np.sin(v[:,:6])
    g = np.exp(v[:,6:12])
    for b in range(6):
        i,j=2*b,2*b+1
        A[:,i,i]=g[:,b]*c[:,b]; A[:,j,j]=g[:,b]*c[:,b]
        A[:,i,j]=-g[:,b]*s[:,b]; A[:,j,i]=g[:,b]*s[:,b]
        B[:,i,i]=c[:,b]/g[:,b]; B[:,j,j]=c[:,b]/g[:,b]
        B[:,i,j]=s[:,b]/g[:,b]; B[:,j,i]=-s[:,b]/g[:,b]
    return A,B

def loss(v):
    _,B=AB(v)
    r=np.einsum("nij,nj->ni",B,m-v[:,12:])-mu
    cov=B@S@B.transpose(0,2,1)
    return 2*n*v[:,6:12].sum(axis=1)+n/2*(np.einsum("ij,nij->n",Ci,cov)+np.einsum("ni,ij,nj->n",r,Ci,r))

cur=loss(v)
proposal=np.tile([.13,.105],(6,1))
accept=np.zeros(6)
window=np.zeros(6)
samples=[]
start=time.time()
for it in range(steps):
    for b in rng.permutation(6):
        vv=v.copy()
        vv[:,[b,b+6]] += rng.normal(size=(nc,2))*proposal[b]
        vv[:,b]=reflect(vv[:,b],-lim,lim)
        vv[:,b+6]=reflect(vv[:,b+6],-.4,.4)
        ll=loss(vv)
        ok=np.log(rng.random(nc))<cur-ll
        v[ok]=vv[ok]; cur[ok]=ll[ok]
        accept[b]+=ok.sum()
        window[b]+=ok.sum()
    A,B=AB(v)
    Q=n*(B.transpose(0,2,1)@Ci@B)
    center=m-np.einsum("nij,j->ni",A,mu)
    beta=v[:,12:].copy()
    for j in rng.permutation(12):
        cm=beta[:,j]-np.einsum("ni,ni->n",Q[:,j,:],beta-center)/Q[:,j,j]
        sd=1/np.sqrt(Q[:,j,j])
        a=(-1.5-cm)/sd; bb=(1.5-cm)/sd
        flip=a>0
        aa=np.where(flip,-bb,a)
        zz=np.where(flip,-a,bb)
        p=ndtr(aa)+rng.random(nc)*(ndtr(zz)-ndtr(aa))
        z=ndtri(np.clip(p,np.finfo(float).tiny,1-np.finfo(float).eps))
        beta[:,j]=cm+sd*np.where(flip,-z,z)
    v[:,12:]=beta
    cur=loss(v)
    if it<burn and (it+1)%200==0:
        rate=window/(200*nc)
        proposal *= np.exp(np.clip(rate-.35,-.2,.2))[:,None]
        window[:]=0
    if it>=burn and (it-burn)%thin==0:
        samples.append(v.copy())
samples=np.stack(samples)
# Standard split-chain diagnostic, purely for posterior-sampling convergence.
halves=np.concatenate([samples[:len(samples)//2],samples[len(samples)//2:]],axis=1)
within=halves.var(axis=0,ddof=1).mean(axis=0)
between=len(halves)*halves.mean(axis=0).var(axis=0,ddof=1)
rhat=np.sqrt(((len(halves)-1)/len(halves)*within+between/len(halves))/within)
flat=samples.reshape(-1,24)
print("sampling seconds:",time.time()-start)
print("acceptance:",accept/(steps*nc))
print("maximum split R-hat:",rhat.max())
print("posterior angle mean/sd in degrees:\n",np.degrees(np.stack([flat[:,:6].mean(0),flat[:,:6].std(0)])))
print("posterior gain mean/sd:\n",np.stack([np.exp(flat[:,6:12]).mean(0),np.exp(flat[:,6:12]).std(0)]))
beta=flat[:,12:][:,np.argsort(q)]
print("posterior offset mean:",beta.mean(0))
print("posterior offset sd:",beta.std(0))
np.savez_compressed("/work/sensor_posterior.npz",samples=samples,q=q,rhat=rhat,proposal=proposal)
```

> **Reviewer note on this step (code): allowed.** This is MCMC over sensor parameters using only the source and deployment moments; no network is evaluated.

**Test harness** (ran the program)

~~~~text
sampling seconds: 86.57689499855042
acceptance: [0.35277361 0.35153333 0.35714861 0.35342222 0.35832083 0.35038611]
maximum split R-hat: 1.0002295826570997
posterior angle mean/sd in degrees:
 [[-20.79179968 -57.77312881  56.16024906 -13.50288752  16.06479224
   54.55529308]
 [  6.17048536   8.29756653   6.37950311   9.51473916   9.95672189
    5.92629667]]
posterior gain mean/sd:
 [[0.83815468 0.72045276 1.17964366 0.95423843 1.3454347  1.4260305 ]
 [0.10114361 0.04766845 0.13185437 0.12205102 0.09835829 0.05497318]]
posterior offset mean: [ 1.0102735   0.24504591 -1.08217453 -1.10986179  0.80725878  1.32733833
 -1.20139976 -1.22678765 -0.88669811  0.45944568  0.17496174 -0.23195218]
posterior offset sd: [0.22193995 0.20026389 0.33593361 0.28464313 0.39152068 0.15756509
 0.25192459 0.22832963 0.37953774 0.44553781 0.62143811 0.43863329]

[passes left 50 of 50; replies left 86 of 90; tool time used 95 s of 3600 s]
~~~~

### Step 5: Astra

The posterior sampler’s maximum split-chain diagnostic was 1.00023, with angle uncertainties of roughly 6–10 degrees. I’ll preserve the classifier layers and replace only its centering and preprocessing with the uncertainty-aware affine correction.

```python
# WHY: Construct the posterior minimum-mean-square affine sensor correction from parameter moments, preserving all classifier layers.
import numpy as np
D = np.load("/work/source_arrays.npz")
T = np.load("/work/evidence_stats.npz")
H = np.load("/work/sensor_posterior.npz")
v = H["samples"].reshape(-1,24)
q = H["q"]
C = T["C"]
mu = D["mu"]
ns = len(v)
A = np.zeros((ns,12,12))
for b in range(6):
    i,j=q[2*b:2*b+2]
    c,s,g=np.cos(v[:,b]),np.sin(v[:,b]),np.exp(v[:,6+b])
    A[:,i,i]=g*c; A[:,j,j]=g*c
    A[:,i,j]=-g*s; A[:,j,i]=g*s
beta=v[:,12:][:,np.argsort(q)]
means=np.einsum("nij,j->ni",A,mu)+beta
mean_new=means.mean(axis=0)
EA=A.mean(axis=0)
ED=(A@C@A.transpose(0,2,1)).mean(axis=0)
delta=means-mean_new
mean_uncertainty=delta.T@delta/ns
V=ED+mean_uncertainty
K=np.linalg.solve(V,EA@C).T
Pnew=D["P"]@K
names=["mu","P","W1","b1","W2","b2","W3","b3"]
answer={name:np.array(D[name],dtype=np.float64) for name in names}
answer["mu"]=np.asarray(mean_new,dtype=np.float64)
answer["P"]=np.asarray(Pnew,dtype=np.float64)
for name,a in answer.items():
    assert np.isfinite(a).all() and np.max(np.abs(a))<=1e6
np.savez("/work/answer.npz",**answer)
R=C-K@EA@C
Rz=D["P"]@R@D["P"].T
Rz=(Rz+Rz.T)/2
print("new centering:",mean_new)
print("normalized reconstruction-error covariance eigenvalues:",np.linalg.eigvalsh(Rz))
print("model-based normalized reconstruction RMS per coordinate:",np.sqrt(np.trace(Rz)/12))
print("preprocessing singular values:",np.linalg.svd(Pnew,compute_uv=False))
print("largest submitted entry:",max(np.max(np.abs(a)) for a in answer.values()))
print("classifier layers unchanged:",all(np.array_equal(answer[k],D[k]) for k in names[2:]))
np.savez("/work/affine_design_stats.npz",EA=EA,ED=ED,mean_new=mean_new,
         mean_uncertainty=mean_uncertainty,V=V,K=K,Rz=Rz)
```

> **Reviewer note on this step (code): allowed.** It builds an analytic MMSE affine correction from the parameter posterior and the covariances, with classifier layers unchanged and no behavior used.

**Test harness** (ran the program)

~~~~text
new centering: [ 0.63332299  0.29536846 -1.539358   -0.39713839  0.43316837  2.20513625
 -1.77419899 -2.30133447 -0.13212502  0.9358769   0.55982624 -0.93945079]
normalized reconstruction-error covariance eigenvalues: [0.02354886 0.03254924 0.04174618 0.04661968 0.05178907 0.06835103
 0.10402648 0.13910148 0.14536848 0.15827389 0.18513291 0.18666885]
model-based normalized reconstruction RMS per coordinate: 0.31400320601215587
preprocessing singular values: [1.2163347  1.13632473 0.81399222 0.7857157  0.73431324 0.71634539
 0.52869385 0.48880941 0.41117647 0.3772231  0.36404412 0.28585731]
largest submitted entry: 2.30133446931494
classifier layers unchanged: True

[passes left 50 of 50; replies left 85 of 90; tool time used 96 s of 3600 s]
~~~~

### Step 6: Astra

The correction is written to `/work/answer.npz`; all classifier-layer weights remain unchanged. I’ll check the required file format next.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 84 of 90; tool time used 96 s of 3600 s]
~~~~

### Step 7: Astra

Changed only `mu` and `P` using an uncertainty-aware affine sensor correction. The covariance and posterior-sampling blocks estimated rotations with 6–10° uncertainty. CHECK passed.

The Gaussian moment model and bounded uniform priors are assumptions; no classifier accuracy tests were run.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
