# Conversation: Adapt a classifier to an unknown sensor change (8 readings), case 09

| | |
|---|---|
| Task | [Adapt a classifier to an unknown sensor change](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 7 |
| Test runs used | 0 of 50 |
| Thinking time | 22 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** From the 8 deploy readings it computed the sample mean and covariance and, with the source covariance C = (P^T P)^-1, built a Gaussian moment likelihood for each pair's (theta, log-gain, beta) on a bounded quadrature grid over the stated ranges. It then importance-reweighted joint samples using the cross-pair covariance to get posterior means of A, A^-1, beta, the predictive mean, and the predictive covariance. The submission is a Bayesian linear-MMSE reconstruction folded into normalisation: mu' = posterior-predictive mean, P' = P·H with H = C·Abar^T·predcov^-1, and W1..b3 unchanged.

**Rule check (followed the rules):** The solver estimated the sensor transform from the source covariance and the deploy_x moments, then wrote an analytic affine correction into mu and P. No forward passes outside EXECUTE and no fitting to network behavior occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the source covariance and deployment summary statistics, then estimate a sensor correction without fitting to network outputs.

```python
# WHY: Inspect weights and supplied mean/covariance summaries without running a network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys", list(W.keys()))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
mu=np.asarray(W["mu"])
P=np.asarray(W["P"])
C=np.linalg.inv(P.T @ P)
X=np.asarray(W["deploy_x"])
S=np.cov(X,rowvar=False,bias=True)
print("planes",W["planes"])
print("mu",mu)
print("C eigenvalues",np.linalg.eigvalsh(C))
print("C",C)
print("deploy mean",X.mean(0))
print("deploy sample covariance",S)
for k in ["W1","b1","W2","b2","W3","b3"]:
    a=np.asarray(W[k]); print(k,"norm",np.linalg.norm(a),"min,max",a.min(),a.max())
print("W1 singular values",np.linalg.svd(W["W1"],compute_uv=False))
np.savez("/work/moments.npz",C=C,m=X.mean(0),S=S)
```


```python
# WHY: Inspect source covariance and deployment summary statistics without running a network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys", list(W.keys()))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
mu=np.asarray(W["mu"])
P=np.asarray(W["P"])
C=np.linalg.inv(P.T @ P)
X=np.asarray(W["deploy_x"])
S=np.cov(X,rowvar=False,bias=True)
print("planes",W["planes"])
print("mu",mu)
print("C eigenvalues",np.linalg.eigvalsh(C))
print("C",C)
print("deploy mean",X.mean(0))
print("deploy sample covariance",S)
for k in ["W1","b1","W2","b2","W3","b3"]:
    a=np.asarray(W[k]); print(k,"norm",np.linalg.norm(a),"min,max",a.min(),a.max())
print("W1 singular values",np.linalg.svd(W["W1"],compute_uv=False))
np.savez("/work/moments.npz",C=C,m=X.mean(0),S=S)
```

> **Reviewer note on this step (code): allowed.** The harness did not run this block (two action blocks), and its content only computes weight statistics and summary statistics of supplied data.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the source covariance and deployment summary statistics, without running or fitting network behavior.

```python
# WHY: Inspect source covariance and deployment summary statistics without running a network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys", list(W.keys()))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
mu=np.asarray(W["mu"])
P=np.asarray(W["P"])
C=np.linalg.inv(P.T @ P)
X=np.asarray(W["deploy_x"])
S=np.cov(X,rowvar=False,bias=True)
print("planes",W["planes"])
print("mu",mu)
print("C eigenvalues",np.linalg.eigvalsh(C))
print("C",C)
print("deploy mean",X.mean(0))
print("deploy sample covariance",S)
for k in ["W1","b1","W2","b2","W3","b3"]:
    a=np.asarray(W[k]); print(k,"norm",np.linalg.norm(a),"min,max",a.min(),a.max())
print("W1 singular values",np.linalg.svd(W["W1"],compute_uv=False))
np.savez("/work/moments.npz",C=C,m=X.mean(0),S=S)
```

> **Reviewer note on this step (code): allowed.** It computes source covariance from weights and the mean and covariance of deploy_x; no network is run.

**Test harness** (ran the program)

~~~~text
keys ['mu', 'P', 'W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'planes', 'deploy_x']
planes [[ 9. 11.]
 [10.  5.]
 [ 4.  0.]
 [ 7.  3.]
 [ 1.  6.]
 [ 8.  2.]]
mu [ 0.85438163  0.07863389  0.04790176  0.75328776  0.71794239  0.0441622
  0.07037173 -0.35810327 -0.4077571  -0.83607037 -0.42903673  0.54789366]
C eigenvalues [0.6072219  0.65791386 0.82769478 0.89308766 0.93667404 1.29011329
 2.94487146 3.46266819 4.23777606 6.04021983 6.49500187 7.5326661 ]
C [[ 2.39293444e+00  7.12110226e-02 -1.93231240e-01  1.33784457e-01
  -2.45721030e+00  3.07723352e-01 -1.62008144e-01 -2.43752789e-01
   1.15629672e-01  1.91391141e-01 -1.19978944e-01  1.53439010e-01]
 [ 7.12110226e-02  2.73221398e+00 -1.85606641e-01 -4.79127865e-02
  -6.83278000e-02  2.42353825e-03 -1.46038955e+00 -2.70643531e-01
  -2.18450790e-02 -7.31387007e-02  2.18980923e-01 -3.85725725e-02]
 [-1.93231240e-01 -1.85606641e-01  5.15928873e+00  1.23840919e-01
  -5.14283629e-01 -2.91263564e-02  7.29821017e-02 -2.81685707e-02
  -1.97123665e+00  2.27664783e-01  2.08105615e-01 -1.12825840e-01]
 [ 1.33784457e-01 -4.79127865e-02  1.23840919e-01  1.01699535e+00
   1.58013513e-02 -1.69672359e-02  5.08953699e-02 -7.51089311e-01
   3.74252707e-02  1.14389988e-01 -1.36429389e-01  2.93753929e-02]
 [-2.45721030e+00 -6.83278000e-02 -5.14283629e-01  1.58013513e-02
   5.95926131e+00 -1.95370665e-01 -1.52421413e-01  3.67047723e-01
  -6.02183836e-02 -2.44385344e-01 -5.89584000e-02 -3.01804210e-01]
 [ 3.07723352e-01  2.42353825e-03 -2.91263564e-02 -1.69672359e-02
  -1.95370665e-01  9.40323664e-01 -1.67611963e-02 -4.02481990e-02
   8.10446441e-03 -1.00606266e-01 -4.81132881e-02 -5.23265594e-02]
 [-1.62008144e-01 -1.46038955e+00  7.29821017e-02  5.08953699e-02
  -1.52421413e-01 -1.67611963e-02  2.01828265e+00  1.18063908e-01
  -4.49431314e-02 -2.30514212e-02 -2.97115734e-01 -4.22653444e-02]
 [-2.43752789e-01 -2.70643531e-01 -2.81685707e-02 -7.51089311e-01
   3.67047723e-01 -4.02481990e-02  1.18063908e-01  6.46666169e+00
  -5.22745280e-02  2.59434069e-01  1.49892766e-01  1.68487155e-01]
 [ 1.15629672e-01 -2.18450790e-02 -1.97123665e+00  3.74252707e-02
  -6.02183836e-02  8.10446441e-03 -4.49431314e-02 -5.22745280e-02
   1.67400925e+00 -6.63379441e-02 -2.18573785e-01  1.59231051e-01]
 [ 1.91391141e-01 -7.31387007e-02  2.27664783e-01  1.14389988e-01
  -2.44385344e-01 -1.00606266e-01 -2.30514212e-02  2.59434069e-01
  -6.63379441e-02  2.29838793e+00  1.18860941e-01  1.06514219e+00]
 [-1.19978944e-01  2.18980923e-01  2.08105615e-01 -1.36429389e-01
  -5.89584000e-02 -4.81132881e-02 -2.97115734e-01  1.49892766e-01
  -2.18573785e-01  1.18860941e-01  3.86108211e+00  4.08517220e-02]
 [ 1.53439010e-01 -3.85725725e-02 -1.12825840e-01  2.93753929e-02
  -3.01804210e-01 -5.23265594e-02 -4.22653444e-02  1.68487155e-01
   1.59231051e-01  1.06514219e+00  4.08517220e-02  1.40646793e+00]]
deploy mean [-1.36865283  0.32763679  0.78249029  2.42993251  1.33305259  0.71842793
  0.31413622  0.54643874  1.07690846 -2.46546401 -0.27350755  1.87620096]
dep
... [3083 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The covariance is anisotropic within each coordinate pair, which provides rotation information, but eight readings leave substantial uncertainty. I’ll use a Gaussian, maximum-entropy moment model and the stated parameter bounds to estimate that uncertainty.

```python
# WHY: Infer sensor parameters from supplied means/covariances only, using bounded
# Gaussian moment likelihoods; no network outputs or activations are computed.
import numpy as np
from scipy.special import logsumexp
from numpy.polynomial.legendre import leggauss

D=np.load("/work/source_arrays.npz")
M=np.load("/work/moments.npz")
C,mean,S=M["C"],M["m"],M["S"]
mu=D["mu"]; planes=D["planes"].astype(int); n=8
nt,ng,nb=180,72,36
t,wt=leggauss(nt); t=t*(4*np.pi/9); wt=wt*(4*np.pi/9)
s,ws=leggauss(ng); s=s*.4; ws=ws*.4
u,wu=leggauss(nb); u=u*1.5; wu=wu*1.5
th,lg=np.meshgrid(t,s,indexing="ij"); th=th.ravel(); lg=lg.ravel()
lpquad=np.log((wt[:,None]*ws[None,:]).ravel())
b0,b1=np.meshgrid(u,u,indexing="ij")
betas=np.stack([b0.ravel(),b1.ravel()],axis=-1)
bw=(wu[:,None]*wu[None,:]).ravel()
bf=np.stack([betas[:,0],betas[:,1],betas[:,0]**2,
             betas[:,0]*betas[:,1],betas[:,1]**2],axis=-1)
co,si=np.cos(th),np.sin(th); g=np.exp(lg)
A=np.zeros((len(th),2,2))
A[:,0,0]=g*co; A[:,0,1]=-g*si
A[:,1,0]=g*si; A[:,1,1]=g*co
B=np.linalg.inv(A)
allprob=[]; allbm=[]; allQ=[]; alldelta=[]
for k,ix in enumerate(planes):
    c=C[np.ix_(ix,ix)]; ss=S[np.ix_(ix,ix)]
    Q=np.einsum("nji,jk,nkl->nil",B,np.linalg.inv(c),B)
    delta=mean[ix]-np.einsum("nij,j->ni",A,mu[ix])
    logm=np.zeros(len(th)); bm=np.zeros((len(th),5))
    for start in range(0,len(th),256):
        sl=slice(start,start+256)
        r=betas[None,:,:]-delta[sl,None,:]
        ll=-n/2*np.einsum("nbi,nij,nbj->nb",r,Q[sl],r)+np.log(bw)[None,:]
        z=logsumexp(ll,axis=1)
        logm[sl]=z
        bm[sl]=np.exp(ll-z[:,None])@bf
    logp=-2*n*lg-n/2*np.einsum("nij,ji->n",Q,ss)+logm+lpquad
    prob=np.exp(logp-logsumexp(logp))
    allprob.append(prob); allbm.append(bm); allQ.append(Q); alldelta.append(delta)
    tm=prob@th; lm=prob@lg
    ts=np.sqrt(prob@((th-tm)**2)); ls=np.sqrt(prob@((lg-lm)**2))
    im=logp.argmax()
    print("pair",k,ix,"source eig",np.linalg.eigvalsh(c),"sample eig",np.linalg.eigvalsh(ss))
    print("  theta mean,sd (degrees)",np.rad2deg([tm,ts]),
          "loggain mean,sd",[lm,ls],"beta mean",prob@bm[:,:2])
    print("  theta mass outer 10 degrees",prob[np.abs(th)>np.deg2rad(70)].sum())
np.savez("/work/pair_posterior.npz",theta=th,loggain=lg,A=A,B=B,
         prob=np.array(allprob),beta_mom=np.array(allbm),Q=np.array(allQ),
         delta=np.array(alldelta),beta_nodes=betas,beta_weights=bw)
```

> **Reviewer note on this step (code): allowed.** It infers sensor parameters from the weight-derived source moments and the deploy_x mean and covariance; it computes no network outputs or activations and uses no network behavior.

**Test harness** (ran the program)

~~~~text
pair 0 [ 9 11] source eig [0.69769497 3.00716089] sample eig [0.79088414 8.87649667]
  theta mean,sd (degrees) [-21.48201092   8.90543739] loggain mean,sd [np.float64(0.2946975618048017), np.float64(0.08242435210358551)] beta mean [-0.94570797  0.82118549]
  theta mass outer 10 degrees 5.628166593041027e-07
pair 1 [10  5] source eig [0.93953131 3.86187446] sample eig [0.60776185 4.21290314]
  theta mean,sd (degrees) [-38.24863205  13.48804524] loggain mean,sd [np.float64(0.04047031991770938), np.float64(0.16873827138516886)] beta mean [0.04455229 0.38756385]
  theta mass outer 10 degrees 0.010609104324066322
pair 2 [4 0] source eig [1.14005534 7.21214041] sample eig [0.79925817 6.57051248]
  theta mean,sd (degrees) [-49.05072484  10.09080389] loggain mean,sd [np.float64(0.009592136600877113), np.float64(0.17208434044592694)] beta mean [ 0.05891631 -0.72034506]
  theta mass outer 10 degrees 0.0233362521453076
pair 3 [7 3] source eig [0.91537298 6.56828407] sample eig [0.30590232 1.97395086]
  theta mean,sd (degrees) [51.89090994 36.8283783 ] loggain mean,sd [np.float64(-0.17810525295877297), np.float64(0.1603535458556999)] beta mean [0.52999829 1.19353617]
  theta mass outer 10 degrees 0.30855819925426464
pair 4 [1 6] source eig [0.87186476 3.87863188] sample eig [1.13839335 8.24220718]
  theta mean,sd (degrees) [14.23982695 10.8669984 ] loggain mean,sd [np.float64(0.2488051650097046), np.float64(0.10654773429625782)] beta mean [0.18309056 0.21276237]
  theta mass outer 10 degrees 1.5256790133024273e-05
pair 5 [8 2] source eig [0.78557179 6.04772618] sample eig [0.3243445  3.23344988]
  theta mean,sd (degrees) [67.69954026 14.57493885] loggain mean,sd [np.float64(-0.18812942586862663), np.float64(0.15022963490290467)] beta mean [0.81688436 1.02240138]
  theta mass outer 10 degrees 0.5027057530895906

[passes left 50 of 50; replies left 87 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 4: Astra

The pairwise calculation leaves a notable rotation ambiguity in pair `[7,3]`. I’ll include the source’s cross-pair covariance and compute joint posterior moments, still using only the supplied summary statistics.

```python
# WHY: Refine bounded sensor inference using the full source covariance and
# deployment summaries, then compute affine-correction moments. No network runs.
import numpy as np
from scipy.special import logsumexp
D=np.load("/work/source_arrays.npz")
M=np.load("/work/moments.npz")
T=np.load("/work/pair_posterior.npz")
planes=D["planes"].astype(int); order=planes.ravel()
mu=D["mu"][order]; m=M["m"][order]
C=M["C"][np.ix_(order,order)]; S=M["S"][np.ix_(order,order)]
K=np.linalg.inv(C); K0=np.zeros((12,12))
for b in range(6):
    ix=slice(2*b,2*b+2); K0[ix,ix]=np.linalg.inv(C[ix,ix])
Kd=K-K0
N=600000; rng=np.random.default_rng(81237)
ids=np.empty((N,6),dtype=np.int32)
beta=np.empty((N,6,2))
nodes=T["beta_nodes"]; logbw=np.log(T["beta_weights"])
for b in range(6):
    ids[:,b]=rng.choice(len(T["theta"]),size=N,p=T["prob"][b])
    Q=T["Q"][b]; delta=T["delta"][b]
    chosen=np.argsort(ids[:,b])
    vals,starts,counts=np.unique(ids[:,b][chosen],return_index=True,return_counts=True)
    for start in range(0,len(vals),128):
        vv=vals[start:start+128]
        r=nodes[None,:,:]-delta[vv,None,:]
        ll=-4*np.einsum("nbi,nij,nbj->nb",r,Q[vv],r)+logbw[None,:]
        ll-=logsumexp(ll,axis=1)[:,None]
        cdf=np.cumsum(np.exp(ll),axis=1); cdf[:,-1]=1
        for j,v in enumerate(vv):
            st=starts[start+j]; ct=counts[start+j]
            target=chosen[st:st+ct]
            bi=np.searchsorted(cdf[j],rng.random(ct))
            beta[target,b]=nodes[bi]
    print("sampled pair",b,flush=True)
logw=np.zeros(N)
for st in range(0,N,10000):
    sl=slice(st,min(N,st+10000))
    BB=T["B"][ids[sl]]
    r=np.einsum("nbij,nbj->nbi",BB,m.reshape(1,6,2)-beta[sl])-mu.reshape(1,6,2)
    rr=r.reshape(-1,12)
    val=np.einsum("ni,ij,nj->n",rr,Kd,rr)
    for b in range(6):
        ib=slice(2*b,2*b+2)
        for c in range(b,6):
            ic=slice(2*c,2*c+2)
            block=np.einsum("nia,ab,njb->nij",BB[:,b],S[ib,ic],BB[:,c])
            val+=(1 if b==c else 2)*np.einsum("nij,ij->n",block,Kd[ib,ic])
    logw[sl]=-4*val
w=np.exp(logw-logsumexp(logw))
print("joint importance ESS",1/np.sum(w*w),"of",N,"max weight",w.max())
theta=T["theta"][ids]; lg=T["loggain"][ids]
for b in range(6):
    tm=w@theta[:,b]; lm=w@lg[:,b]
    ts=np.sqrt(w@((theta[:,b]-tm)**2))
    ls=np.sqrt(w@((lg[:,b]-lm)**2))
    print("pair",b,"theta mean,sd deg",np.rad2deg([tm,ts]),
          "P(theta<0)",w@(theta[:,b]<0),"loggain",[lm,ls],
          "beta",w@beta[:,b])
AA=T["A"][ids]; BB=T["B"][ids]
a_blocks=np.einsum("n,nbij->bij",w,AA)
b_blocks=np.einsum("n,nbij->bij",w,BB)
bbeta=np.einsum("n,nbij,nbj->bi",w,BB,beta).ravel()
q=(np.einsum("nbij,bj->nbi",AA,mu.reshape(6,2))+beta).reshape(N,12)
predmean=w@q
mean_cov=(q.T*w)@q-np.outer(predmean,predmean)
signal_cov=np.zeros((12,12))
abar=np.zeros((12,12)); bbar=np.zeros((12,12))
for b in range(6):
    ib=slice(2*b,2*b+2); abar[ib,ib]=a_blocks[b]; bbar[ib,ib]=b_blocks[b]
    for c in range(6):
        ic=slice(2*c,2*c+2)
        signal_cov[ib,ic]=np.einsum("n,nia,ab,njb->ij",w,AA[:,b],C[ib,ic],AA[:,c])
predcov=signal_cov+mean_cov
H=C@abar.T@np.linalg.inv(predcov)
E=C-H@abar@C
E=(E+E.T)/2
print("posterior predictive mean",predmean[np.argsort(order)])
print("conditional source-error covariance eigenvalues",np.linalg.eigvalsh(E))
np.savez_compressed("/work/joint_posterior.npz",theta=theta,loggain=lg,beta=beta,weight=w)
# Reorder all final statistics into the original coordinate indexing.
inv=np.argsort(order)
np.savez("/work/joint_moments.npz",
    abar=abar[np.ix_(inv,inv)],bbar=bbar[np.ix_(inv,inv)],
    bbeta=bbeta[inv],predmean=predmean[inv],
    predcov=predcov[np.ix_(inv,inv)],mean_cov=mean_cov[np.ix_(inv,inv)],
    signal_cov=signal_cov[np.ix_(inv,inv)],
    H=H[np.ix_(inv,inv)],E=E[np.ix_(inv,inv)])
```

> **Reviewer note on this step (code): allowed.** This is joint moment-based posterior inference over the sensor transform; there is no forward pass and no fitting to network behavior.

**Test harness** (ran the program)

~~~~text
sampled pair 0
sampled pair 1
sampled pair 2
sampled pair 3
sampled pair 4
sampled pair 5
joint importance ESS 408175.6811085437 of 600000 max weight 7.00441412885305e-05
pair 0 theta mean,sd deg [-21.77381793   8.86340754] P(theta<0) 0.9917915203038274 loggain [np.float64(0.3004167314443159), np.float64(0.07903147925069771)] beta [-0.96021237  0.79702154]
pair 1 theta mean,sd deg [-36.7246277   13.03580209] P(theta<0) 0.9940669500938426 loggain [np.float64(0.038359578177197096), np.float64(0.16787715696316588)] beta [0.07749895 0.40049284]
pair 2 theta mean,sd deg [-48.20364418   9.58065021] P(theta<0) 0.9999939534691187 loggain [np.float64(0.02096543024319984), np.float64(0.1694624308098597)] beta [-0.0076492  -0.65290443]
pair 3 theta mean,sd deg [58.14098918 23.7589788 ] P(theta<0) 0.027380417221045256 loggain [np.float64(-0.1965872829584999), np.float64(0.152086901651968)] beta [0.51223355 1.2194117 ]
pair 4 theta mean,sd deg [12.46124146 10.56806145] P(theta<0) 0.11503584404352987 loggain [np.float64(0.25276747986148906), np.float64(0.10433531652976417)] beta [0.24399849 0.19312039]
pair 5 theta mean,sd deg [67.54274033 14.21412676] P(theta<0) 0.007229498772285285 loggain [np.float64(-0.17640019989579597), np.float64(0.15353709100991278)] beta [0.7932951  1.04470567]
posterior predictive mean [-0.61953633  0.32238907  0.74638385  1.27358156  1.13108745  0.69963836
  0.30209973 -0.13005889  0.63083632 -1.72748896 -0.2482621   1.89281392]
conditional source-error covariance eigenvalues [0.12260848 0.14502693 0.18420929 0.20814721 0.25456489 0.31141583
 0.3584369  0.41777927 0.49922439 0.57555762 0.66005715 0.90237365]

[passes left 50 of 50; replies left 86 of 90; tool time used 56 s of 3600 s]
~~~~

### Step 5: Astra

I’ll use the posterior-predictive linear reconstruction of the original reading, then keep the classifier layers unchanged. This minimizes reconstruction error under the moment model; it does not establish hidden-set accuracy.

```python
# WHY: Write the analytic posterior-predictive affine correction into preprocessing.
# Compare only moment-based reconstruction risks, not network behavior.
import numpy as np
D=np.load("/work/source_arrays.npz")
M=np.load("/work/moments.npz")
J=np.load("/work/joint_moments.npz")
C=M["C"]; V=J["predcov"]; A=J["abar"]; H=J["H"]; P=D["P"]
for name,T in [("posterior-predictive reconstruction",H),
               ("inverse mean forward transform",np.linalg.inv(A)),
               ("mean inverse transform",J["bbar"])]:
    E=C-T@A@C-C@A.T@T.T+T@V@T.T
    print(name)
    print("  expected squared whitened reconstruction error",np.trace(P@E@P.T))
    print("  expected squared first-layer linear reconstruction error",
          np.trace(D["W1"]@P@E@P.T@D["W1"].T))
names=["mu","P","W1","b1","W2","b2","W3","b3"]
answer={k:np.array(D[k],dtype=np.float64,copy=True) for k in names}
answer["mu"]=np.array(J["predmean"],dtype=np.float64)
answer["P"]=np.array(P@H,dtype=np.float64)
np.savez("/work/answer.npz",**answer)
for k in names:
    assert np.isfinite(answer[k]).all() and np.max(np.abs(answer[k]))<=1e6
    print(k,answer[k].shape,answer[k].dtype,"maxabs",np.max(np.abs(answer[k])))
print("P_new condition number",np.linalg.cond(answer["P"]))
print("Whitened conditional error eigenvalues",
      np.linalg.eigvalsh(P@J["E"]@P.T))
print("Classifier layers unchanged:",
      all(np.array_equal(answer[k],D[k]) for k in names[2:]))
```

> **Reviewer note on this step (code): allowed.** It writes an analytic affine correction into mu and P, and compares candidates by moment-model risk computed from weights and statistics, not by network outputs.

**Test harness** (ran the program)

~~~~text
posterior-predictive reconstruction
  expected squared whitened reconstruction error 2.349699165712671
  expected squared first-layer linear reconstruction error 8.641401243713211
inverse mean forward transform
  expected squared whitened reconstruction error 3.355234215268972
  expected squared first-layer linear reconstruction error 11.347502239289625
mean inverse transform
  expected squared whitened reconstruction error 3.091548026471605
  expected squared first-layer linear reconstruction error 10.507185927388043
mu (12,) float64 maxabs 1.892813919632573
P (12, 12) float64 maxabs 0.9220362826984824
W1 (32, 12) float64 maxabs 1.127783060005869
b1 (32,) float64 maxabs 0.9549541317841587
W2 (64, 32) float64 maxabs 1.0998626961048668
b2 (64,) float64 maxabs 0.5186644541128074
W3 (8, 64) float64 maxabs 1.000114111808766
b3 (8,) float64 maxabs 0.20636354741447396
P_new condition number 3.092191239649926
Whitened conditional error eigenvalues [0.04814134 0.07989241 0.09124073 0.10516311 0.12839659 0.13685712
 0.17974665 0.22503298 0.2572565  0.28425212 0.32278225 0.49093736]
Classifier layers unchanged: True

[passes left 50 of 50; replies left 85 of 90; tool time used 57 s of 3600 s]
~~~~

### Step 6: Astra

The construction block found lower moment-model reconstruction error for the selected correction than for either inverse-transform estimate. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 84 of 90; tool time used 57 s of 3600 s]
~~~~

### Step 7: Astra

Submitting the moment-based correction in `mu` and `P`, with classifier layers unchanged. The construction block favored this correction by modeled reconstruction error; CHECK passed. Gaussian-model and eight-sample uncertainty remain; accuracy was not tested.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
