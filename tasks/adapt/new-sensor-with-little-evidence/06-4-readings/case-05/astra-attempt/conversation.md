# Conversation: Adapt a classifier to an unknown sensor change (4 readings), case 05

| | |
|---|---|
| Task | [Adapt a classifier to an unknown sensor change](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 7 |
| Test runs used | 1 of 50 |
| Thinking time | 43 min |

> **Note.** A service outage interrupted this attempt after step 6. It continued 12 hours later in the same conversation, with the same files and the same remaining budget. The last message before the outage was delivered again when it continued.

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Using a Gaussian model, it computed a Bayesian posterior over each pair's angle, gain and offset from the 4 readings' mean and covariance against the source's mu and C (grid over angle and log-gain, quadrature over beta). It then importance-reweighted that posterior for cross-plane covariance and formed posterior-expected forward and inverse blocks, a predictive mean and a predictive covariance. It submitted mu=predictive mean, P=L=H·E[A]^T·predcov^-1 (a linear-MMSE affine inverse), and W1/b1 scaled per row by 1/sqrt(1+(pi/2)·residual variance) to average over the remaining uncertainty.

**Rule check (followed the rules):** The solver estimated the sensor transform from source covariance and deploy-reading moments, then wrote an analytic affine correction. It ran no network outside EXECUTE and did not fit weights to network behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the source covariance and deployment summary statistics to see what they reveal about the sensor transform, without evaluating the network.

```python
# WHY: Inspect source weights and supplied-data moments; no network is evaluated.
import numpy as np
from pathlib import Path
print("W keys:", list(W.keys()))
np.savez("/work/source.npz", **{k: np.asarray(W[k]) for k in W.keys()})
mu=np.asarray(W["mu"]); P=np.asarray(W["P"])
C=np.linalg.inv(P)@np.linalg.inv(P).T
X=np.asarray(W["deploy_x"])
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("planes",W["planes"])
print("mu",mu)
print("covariance eigenvalues",np.linalg.eigvalsh(C))
print("covariance",C)
print("deploy mean",X.mean(0))
print("deploy covariance",np.cov(X,rowvar=False,bias=True))
for k in ["P","W1","b1","W2","b2","W3","b3"]:
    a=np.asarray(W[k])
    print(k, "shape",a.shape,"range",a.min(),a.max(),"norm",np.linalg.norm(a))
    if a.ndim==2: print("singular values",np.linalg.svd(a,compute_uv=False))
    else: print(a)
```

> **Reviewer note on this step (code): allowed.** Only weight statistics and supplied-data moments are computed; no network is evaluated.

**Test harness** (ran the program)

~~~~text
W keys: ['mu', 'P', 'W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'planes', 'deploy_x']
planes [[ 9.  6.]
 [ 2.  8.]
 [10.  5.]
 [ 1.  4.]
 [ 0. 11.]
 [ 7.  3.]]
mu [-0.90385 -0.48964  0.39895  0.29755 -0.19091  0.51649 -0.27234 -0.35537 -0.04695 -0.30686 -0.36673 -0.9407 ]
covariance eigenvalues [0.59984 0.73923 0.83627 0.89674 0.99718 1.17033 3.24933 3.45158 4.30687 4.84292 6.22915 7.03075]
covariance [[ 4.72585 -0.56915  0.02411 -0.16776  0.2811  -0.20591 -0.31994  0.11321  0.12773 -0.3586  -0.35773 -1.19708]
 [-0.56915  3.81507 -0.11495 -0.17006 -2.8689  -0.16795  0.08283 -0.03183  0.09784 -0.0623   0.12246  0.42468]
 [ 0.02411 -0.11495  1.79415  0.10298  0.13606 -0.03095  0.13331 -0.01942 -1.27369  0.04232  0.36736 -0.04204]
 [-0.16776 -0.17006  0.10298  3.38981  0.00754 -0.13888 -0.16277  0.4218  -0.11368 -0.15283  0.09636  0.13034]
 [ 0.2811  -2.8689   0.13606  0.00754  3.75327  0.06447 -0.02956  0.01306 -0.04219  0.12962 -0.15019 -0.30158]
 [-0.20591 -0.16795 -0.03095 -0.13888  0.06447  0.92391 -0.00618 -0.04254  0.22817  0.10118 -0.28981  0.0831 ]
 [-0.31994  0.08283  0.13331 -0.16277 -0.02956 -0.00618  2.35846  0.01375  0.03833  2.12581  0.06015  0.02832]
 [ 0.11321 -0.03183 -0.01942  0.4218   0.01306 -0.04254  0.01375  0.8821  -0.02533 -0.10074  0.10179  0.00244]
 [ 0.12773  0.09784 -1.27369 -0.11368 -0.04219  0.22817  0.03833 -0.02533  2.42665  0.01798 -0.12334 -0.0581 ]
 [-0.3586  -0.0623   0.04232 -0.15283  0.12962  0.10118  2.12581 -0.10074  0.01798  4.7519   0.28729  0.14943]
 [-0.35773  0.12246  0.36736  0.09636 -0.15019 -0.28981  0.06015  0.10179 -0.12334  0.28729  4.34766  0.21783]
 [-1.19708  0.42468 -0.04204  0.13034 -0.30158  0.0831   0.02832  0.00244 -0.0581   0.14943  0.21783  1.18135]]
deploy mean [ 1.46658 -0.25976 -0.24536  2.63444  0.96317  1.18314 -1.00692  2.23646  1.8953   0.15528 -0.65199 -0.83803]
deploy covariance [[ 0.8577   0.2214  -0.65428 -0.92274  0.2141  -1.1766   0.54761 -0.63832  0.14628  0.31868  0.68219  0.69237]
 [ 0.2214   0.23841 -0.20868 -0.3074  -0.42445 -0.20699  1.15315 -0.6261   0.35372  0.08254  0.73164  0.33835]
 [-0.65428 -0.20868  0.53287  0.8612   0.20738  0.81846 -0.02583  0.73609 -0.02637 -0.30544 -0.47274 -0.6364 ]
 [-0.92274 -0.3074   0.8612   1.82584  1.45927  0.9005   2.50988  1.70232  0.59944 -0.69645  0.01673 -1.22134]
 [ 0.2141  -0.42445  0.20738  1.45927  4.13612 -1.16295  3.96751  2.62915  0.83889 -0.58132  0.49793 -1.02557]
 [-1.1766  -0.20699  0.81846  0.9005  -1.16295  1.79939 -1.63013  0.28775 -0.38927 -0.29311 -1.03132 -0.69546]
 [ 0.54761  1.15315 -0.02583  2.50988  3.96751 -1.63013 21.05589  0.64416  5.64812 -1.32224  7.6963  -0.46212]
 [-0.63832 -0.6261   0.73609  1.70232  2.62915  0.28775  0.64416  2.52269  0.00006 -0.60573 -0.91976 -1.35393]
 [ 0.14628  0.35372 -0.02637  0.59944  0.83889 -0.38927  5.64812  0.00006  1.53012 -0.32966  2.13196 -0.05562]
 [ 0.31868  0.08254 -0.30544 -0.69645 -0.58132 -0.29311 -1.32224 -0.60573 -0.32966  0.27331 -0.16756  0.43958]
 [ 0.68219  0.73164 
... [2403 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The source covariance is anisotropic within each plane, so it provides some rotation information. I’ll estimate sensor uncertainty from the supplied moments using a Gaussian model; Gaussianity is an assumption, not stated evidence.

```python
# WHY: Infer bounded sensor parameters from source/deployment moments only,
# using a maximum-entropy Gaussian model; no network behavior is evaluated.
import numpy as np
from scipy.special import logsumexp
from numpy.polynomial.legendre import leggauss

D=np.load("/work/source.npz")
mu=D["mu"]; P=D["P"]; planes=D["planes"].astype(int)
H=np.linalg.inv(P); C=H@H.T; Ci=np.linalg.inv(C)
X=D["deploy_x"]; n=len(X); m=X.mean(0)
S=(X-m).T@(X-m)/n
rng=np.random.default_rng(51084)
N=300000
nt,ng,nq=281,81,20
lim=4*np.pi/9
theta_grid=(np.arange(nt)+.5)*(2*lim/nt)-lim
lg_grid=(np.arange(ng)+.5)*(.8/ng)-.4
tg,lg=np.meshgrid(theta_grid,lg_grid,indexing="ij")
t=tg.ravel(); l=lg.ravel()
co=np.cos(t); si=np.sin(t); g=np.exp(l)
q,qw=leggauss(nq)
qb0,qb1=np.meshgrid(1.5*q,1.5*q,indexing="ij")
qb=np.stack([qb0.ravel(),qb1.ravel()],axis=1)
qweights=np.outer(qw/2,qw/2).ravel()
logqw=np.log(qweights)
angles=np.empty((N,6)); loggains=np.empty((N,6)); beta=np.empty((N,12))
Cb=np.zeros_like(C)
gridprob=[]
for b,ids in enumerate(planes):
    c=C[np.ix_(ids,ids)]
    Cb[np.ix_(ids,ids)]=c
    ci=np.linalg.inv(c); s=S[np.ix_(ids,ids)]
    c00=n/g**2*(co**2*ci[0,0]-2*co*si*ci[0,1]+si**2*ci[1,1])
    c01=n/g**2*(co*si*(ci[0,0]-ci[1,1])+(co**2-si**2)*ci[0,1])
    c11=n/g**2*(si**2*ci[0,0]+2*co*si*ci[0,1]+co**2*ci[1,1])
    shift0=m[ids[0]]-g*(co*mu[ids[0]]-si*mu[ids[1]])
    shift1=m[ids[1]]-g*(si*mu[ids[0]]+co*mu[ids[1]])
    d0=shift0[:,None]-qb[None,:,0]
    d1=shift1[:,None]-qb[None,:,1]
    lb=-.5*(c00[:,None]*d0*d0+2*c01[:,None]*d0*d1+c11[:,None]*d1*d1)+logqw
    lint=logsumexp(lb,axis=1)
    lprob=-2*n*l-.5*(c00*s[0,0]+2*c01*s[0,1]+c11*s[1,1])+lint
    prob=np.exp(lprob-logsumexp(lprob))
    gridprob.append(prob.reshape(nt,ng))
    cdf=np.cumsum(np.exp(lb-lint[:,None]),axis=1)
    ix=rng.choice(len(t),size=N,p=prob)
    angles[:,b]=t[ix]; loggains[:,b]=l[ix]
    qi=np.empty(N,dtype=int)
    for start in range(0,N,4000):
        stop=min(N,start+4000)
        u=rng.random(stop-start)
        qi[start:stop]=(cdf[ix[start:stop]]<u[:,None]).sum(1).clip(max=nq*nq-1)
    beta[:,ids]=qb[qi]
    print("independent plane",b,"angle mean/sd",
          float(prob@t),float(np.sqrt(prob@(t-prob@t)**2)),
          "log-gain mean/sd",float(prob@l),float(np.sqrt(prob@(l-prob@l)**2)))
    del d0,d1,lb,cdf

# Importance correction includes all cross-plane source covariance terms.
diff=Ci-np.linalg.inv(Cb)
ev,U=np.linalg.eigh(S)
F=U[:,-3:]*np.sqrt(np.maximum(ev[-3:],0))[None,:]
QF=np.empty((N,12,3)); residual=np.empty((N,12))
invco=np.cos(angles)*np.exp(-loggains)
invsi=np.sin(angles)*np.exp(-loggains)
for b,(i,j) in enumerate(planes):
    a=invco[:,b]; v=invsi[:,b]
    QF[:,i,:]=a[:,None]*F[i]+v[:,None]*F[j]
    QF[:,j,:]=-v[:,None]*F[i]+a[:,None]*F[j]
    residual[:,i]=a*(m[i]-beta[:,i])+v*(m[j]-beta[:,j])-mu[i]
    residual[:,j]=-v*(m[i]-beta[:,i])+a*(m[j]-beta[:,j])-mu[j]
logiw=-.5*n*(np.einsum("nia,ij,nja->n",QF,diff,QF,optimize=True)
             +np.einsum("ni,ij,nj->n",residual,diff,residual,optimize=True))
weights=np.exp(logiw-logsumexp(logiw))
ess=1/(weights@weights)
print("full-covariance importance ESS",ess,"of",N)
def wquantile(v,qs):
    ix=np.argsort(v)
    return np.interp(qs,np.cumsum(weights[ix]),v[ix])
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for b,ids in enumerate(planes):
    print("plane",b,"angle q05/q50/q95",wquantile(angles[:,b],[.05,.5,.95]),
          "gain q05/q50/q95",wquantile(np.exp(loggains[:,b]),[.05,.5,.95]),
          "beta mean",weights@beta[:,ids])

# Posterior predictive moments and a moment-derived affine inverse.
a=np.exp(loggains)*np.cos(angles)
v=np.exp(loggains)*np.sin(angles)
EA=np.zeros((12,12)); EQ=np.zeros((12,12))
M=np.empty((N,12)); Qbeta=np.empty((N,12))
J=np.array([[0.,-1.],[1.,0.]])
for b,(i,j) in enumerate(planes):
    EA[np.ix_([i,j],[i,j])]=(weights@a[:,b])*np.eye(2)+(weights@v[:,b])*J
    EQ[np.ix_([i,j],[i,j])]=(weights@invco[:,b])*np.eye(2)-(weights@invsi[:,b])*J
    M[:,i]=a[:,b]*mu[i]-v[:,b]*mu[j]+beta[:,i]
    M[:,j]=v[:,b]*mu[i]+a[:,b]*mu[j]+beta[:,j]
    Qbeta[:,i]=invco[:,b]*beta[:,i]+invsi[:,b]*beta[:,j]
    Qbeta[:,j]=-invsi[:,b]*beta[:,i]+invco[:,b]*beta[:,j]
aa=a.T@(weights[:,None]*a)
av=a.T@(weights[:,None]*v)
vv=v.T@(weights[:,None]*v)
EC=np.empty((12,12))
for b,ids in enumerate(planes):
    for k,jds in enumerate(planes):
        c=C[np.ix_(ids,jds)]
        EC[np.ix_(ids,jds)]=(aa[b,k]*c+av[k,b]*(J@c)
                              +av[b,k]*(c@J.T)+vv[b,k]*(J@c@J.T))
mbar=weights@M
predcov=EC+(M-mbar).T@(weights[:,None]*(M-mbar))
L=H@EA.T@np.linalg.inv(predcov)
R=np.eye(12)-L@predcov@L.T
R=(R+R.T)/2
r1=np.einsum("ij,jk,ik->i",D["W1"],R,D["W1"])
print("posterior predictive mean",mbar)
print("affine inverse residual eigenvalues",np.linalg.eigvalsh(R))
print("first-layer residual variances",r1)
print("first-layer total row variances",np.sum(D["W1"]**2,axis=1))
np.savez("/work/sensor_posterior.npz",angles=angles,loggains=loggains,beta=beta,weights=weights,
         EA=EA,EQ=EQ,EQbeta=weights@Qbeta,mbar=mbar,predcov=predcov,L=L,R=R,
         theta_grid=theta_grid,lg_grid=lg_grid,gridprob=np.array(gridprob))
```

> **Reviewer note on this step (code): allowed.** A Gaussian posterior over sensor parameters is built from source covariance and deploy-reading moments; no network output, activation or label is used.

**Test harness** (ran the program)

~~~~text
independent plane 0 angle mean/sd 1.0880975879593495 0.1572412385164787 log-gain mean/sd 0.23041564704299117 0.12532740052861416
independent plane 1 angle mean/sd -0.24395132305227316 0.6700914283775443 log-gain mean/sd 0.011006361374050786 0.204009436845
independent plane 2 angle mean/sd -0.321608232719142 0.4470479053272964 log-gain mean/sd 0.14292794864738168 0.1678546967769903
independent plane 3 angle mean/sd -0.6874423842709538 0.2629989601676461 log-gain mean/sd -0.0866585620760586 0.20117109153053261
independent plane 4 angle mean/sd 1.0054441558474616 0.29244183832769444 log-gain mean/sd -0.1482214420109652 0.18799924188562786
independent plane 5 angle mean/sd -0.7601891484832533 0.24855363229398195 log-gain mean/sd 0.15453871700207367 0.16630100103358128
full-covariance importance ESS 152883.11454647814 of 300000
plane 0 angle q05/q50/q95 [0.84471 1.11304 1.33167] gain q05/q50/q95 [0.98044 1.28007 1.46989] beta mean [-0.0274 -0.1057]
plane 1 angle q05/q50/q95 [-0.87453  0.0795   1.28198] gain q05/q50/q95 [0.72902 1.00993 1.39906] beta mean [-0.32761  1.04536]
plane 2 angle q05/q50/q95 [-1.0236  -0.39751  0.2882 ] gain q05/q50/q95 [0.84544 1.1712  1.45544] beta mean [-0.24574  0.34634]
plane 3 angle q05/q50/q95 [-1.08322 -0.67577 -0.26832] gain q05/q50/q95 [0.6939  0.88824 1.31856] beta mean [0.28779 0.33972]
plane 4 angle q05/q50/q95 [0.43726 1.0236  1.35154] gain q05/q50/q95 [0.68032 0.82075 1.2427 ] beta mean [ 0.75984 -0.00584]
plane 5 angle q05/q50/q95 [-1.20248 -0.79503 -0.38757] gain q05/q50/q95 [0.8623  1.19456 1.45544] beta mean [0.88436 0.96586]
posterior predictive mean [ 0.98394 -0.16304 -0.00074  1.49623  0.48156  1.00624 -0.60056  0.84498  1.06286  0.10216 -0.40008 -1.07132]
affine inverse residual eigenvalues [0.08047 0.09143 0.12748 0.16052 0.17379 0.26187 0.28392 0.3246  0.46877 0.5131  0.55646 0.773  ]
first-layer residual variances [0.4138  0.50413 0.46528 0.33045 0.32213 0.36148 0.45372 0.51552 0.45051 0.30182 0.48879 0.26689 0.46818 0.42399 0.37987 0.52727 0.3992  0.4291  0.67754
 0.44563 0.39227 0.45901 0.66184 0.32782 0.4924  0.33064 0.46144 0.58986 0.37767 0.3931  0.39506 0.48191]
first-layer total row variances [1.74151 2.5917  2.52191 1.59391 2.11069 1.75594 2.493   1.99643 1.44067 1.10064 1.76313 1.94761 2.82488 1.84343 2.51297 2.27494 2.0826  2.22681 2.29979
 2.00144 1.86025 1.57231 3.00227 1.64029 1.30046 1.9676  2.10915 2.43286 1.25139 2.59191 1.57936 2.29236]

[passes left 50 of 50; replies left 88 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 3: Astra

The moment model leaves substantial uncertainty, particularly in the second plane. I’ll inspect weight-only directional sensitivity before choosing how conservatively to apply the inferred correction.

```python
# WHY: Compare source weight directions with covariance and sensor uncertainty.
# These are matrix decompositions and products, not network evaluations.
import numpy as np
D=np.load("/work/source.npz"); T=np.load("/work/sensor_posterior.npz")
P=D["P"]; H=np.linalg.inv(P); C=H@H.T
planes=D["planes"].astype(int)
W1=D["W1"]; W2=D["W2"]; W3=D["W3"]
G1=W1.T@W1
V=(W3-W3.mean(0))@W2@W1
G3=V.T@V
e,U=np.linalg.eigh(C)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("source covariance eigenvalues",e)
print("W1 squared norm along covariance eigenvectors",np.diag(U.T@G1@U))
print("centered W3 W2 W1 squared norm along covariance eigenvectors",np.diag(U.T@G3@U))
print("weight-product singular values",np.linalg.svd(V,compute_uv=False))
print("first-layer Gram",G1)
for b,ids in enumerate(planes):
    ev,uv=np.linalg.eigh(C[np.ix_(ids,ids)])
    q=np.zeros((12,2)); q[ids]=uv
    print("plane",b,"source eigenvalues",ev,
          "W1 energy minor/major",np.diag(q.T@G1@q),
          "product energy minor/major",np.diag(q.T@G3@q),
          "residual minor/major",np.diag(q.T@T["R"]@q))
print("posterior mean forward blocks")
for ids in planes:
    print(T["EA"][np.ix_(ids,ids)])
print("posterior mean inverse blocks")
for ids in planes:
    print(T["EQ"][np.ix_(ids,ids)])
```

> **Reviewer note on this step (code): allowed.** Only weight products and decompositions are computed; no forward pass is run on an input.

**Test harness** (ran the program)

~~~~text
source covariance eigenvalues [0.59984 0.73923 0.83627 0.89674 0.99718 1.17033 3.24933 3.45158 4.30687 4.84292 6.22915 7.03075]
W1 squared norm along covariance eigenvectors [0.9379  1.87655 2.81816 2.23773 3.26396 2.24379 5.94851 8.8986  7.97139 9.44491 9.66712 9.41557]
centered W3 W2 W1 squared norm along covariance eigenvectors [ 44.40431  31.66121  59.22222  47.38928  89.0168  188.97192 213.28596 463.83094  90.04353 356.81645 468.30005 380.59986]
weight-product singular values [30.21828 26.21337 19.46514 16.18843  9.82565  7.61903  6.14064  0.     ]
first-layer Gram [[ 8.52171  0.37744  0.58327  0.06395 -0.62684 -0.59484  0.27459  0.14144  0.55137  0.21717  0.29984 -1.88211]
 [ 0.37744  7.11978  0.00012 -0.73677 -4.16588 -0.49021 -0.43022 -0.13154 -0.32432 -0.01795 -1.19051  0.59608]
 [ 0.58327  0.00012  4.74954  1.1881  -0.19802  0.31977  0.82241 -0.30709 -3.15911  0.57557  1.10779  0.34806]
 [ 0.06395 -0.73677  1.1881   7.12416  1.00443 -0.43027 -0.95249  0.37883 -1.22204 -0.02464 -0.76226  0.2967 ]
 [-0.62684 -4.16588 -0.19802  1.00443  5.73151 -0.2341   0.33797  0.03249  0.24563  0.60063 -0.05134 -0.02876]
 [-0.59484 -0.49021  0.31977 -0.43027 -0.2341   2.61131 -0.47421  0.05544  0.58243 -0.36414  0.30588  0.55279]
 [ 0.27459 -0.43022  0.82241 -0.95249  0.33797 -0.47421  4.82911 -0.32623 -0.77949  3.40609 -0.72015  0.09488]
 [ 0.14144 -0.13154 -0.30709  0.37883  0.03249  0.05544 -0.32623  2.03441 -0.04564 -0.15453 -0.19962  0.46205]
 [ 0.55137 -0.32432 -3.15911 -1.22204  0.24563  0.58243 -0.77949 -0.04564  5.06097 -0.63517  0.36597 -0.99573]
 [ 0.21717 -0.01795  0.57557 -0.02464  0.60063 -0.36414  3.40609 -0.15453 -0.63517  6.92523 -0.40196 -0.06901]
 [ 0.29984 -1.19051  1.10779 -0.76226 -0.05134  0.30588 -0.72015 -0.19962  0.36597 -0.40196  6.91362  0.04796]
 [-1.88211  0.59608  0.34806  0.2967  -0.02876  0.55279  0.09488  0.46205 -0.99573 -0.06901  0.04796  3.10284]]
plane 0 source eigenvalues [1.11567 5.99469] W1 energy minor/major [2.39494 9.3594 ] product energy minor/major [168.7553  410.62812] residual minor/major [0.26802 0.08249]
plane 1 source eigenvalues [0.79804 3.42276] W1 energy minor/major [1.80171 8.00879] product energy minor/major [ 32.39024 257.68688] residual minor/major [0.75823 0.28527]
plane 2 source eigenvalues [0.89956 4.37201] W1 energy minor/major [2.69255 6.83239] product energy minor/major [ 58.22411 204.24479] residual minor/major [0.55229 0.16596]
plane 3 source eigenvalues [0.9151  6.65324] W1 energy minor/major [ 2.25254 10.59876] product energy minor/major [110.78166 689.07124] residual minor/major [0.47455 0.13379]
plane 4 source eigenvalues [0.81494 5.09226] W1 energy minor/major [2.51357 9.11099] product energy minor/major [ 56.055   144.33867] residual minor/major [0.51277 0.16787]
plane 5 source eigenvalues [0.81305 3.45885] W1 energy minor/major [2.04645 7.11212] product energy minor/major [ 52.75944 248.60709] residual minor/major [0.32159 0.09258]
posterior mean forward blocks
[[ 0.56441 -1.11169]
... [602 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll use the moment-derived affine correction, with first-layer attenuation to approximate averaging over unresolved sensor uncertainty. This is a best-effort adaptation; four unlabelled readings do not establish that it meets the accuracy gate.

```python
# WHY: Write an analytic moment-based adaptation, without fitting network behavior.
# L maps deployment moments to estimated source-standardized coordinates.
# The row scaling approximates Gaussian uncertainty averaging through tanh.
import numpy as np

D=np.load("/work/source.npz")
T=np.load("/work/sensor_posterior.npz")
names=("mu","P","W1","b1","W2","b2","W3","b3")
out={k:np.array(D[k],dtype=np.float64,copy=True) for k in names}
L=T["L"]; R=T["R"]
v=np.einsum("ij,jk,ik->i",D["W1"],R,D["W1"])
attenuation=1/np.sqrt(1+(np.pi/2)*np.maximum(v,0))
out["mu"]=np.array(T["mbar"],dtype=np.float64)
out["P"]=np.array(L,dtype=np.float64)
out["W1"]=np.array(attenuation[:,None]*D["W1"],dtype=np.float64)
out["b1"]=np.array(attenuation*D["b1"],dtype=np.float64)

for name,a in out.items():
    assert a.shape==D[name].shape
    assert a.dtype==np.float64 and np.all(np.isfinite(a))
    assert np.max(np.abs(a))<=1e6
np.savez("/work/answer.npz",**out)
np.save("/work/deploy_inputs.npy",D["deploy_x"])

H=np.linalg.inv(D["P"])
print("Moment equation residual:",
      np.linalg.norm(L@T["predcov"]-H@T["EA"].T))
print("Residual covariance eigenvalue range:",np.linalg.eigvalsh(R)[[0,-1]])
print("First-layer attenuation range:",attenuation.min(),attenuation.max())
print("Maximum submitted magnitude:",max(np.max(np.abs(a)) for a in out.values()))
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Weights are written from a stated moment-based design and a weight-derived attenuation, not fitted to behavior.

**Test harness** (ran the program)

~~~~text
Moment equation residual: 1.6285749152591387e-15
Residual covariance eigenvalue range: [0.08046912 0.77299863]
First-layer attenuation range: 0.6960117381758668 0.8394097491047493
Maximum submitted magnitude: 1.4962263094076236
Saved /work/answer.npz

[passes left 50 of 50; replies left 86 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 5: Astra

The file is written. The moment equation residual is \(1.63\times10^{-15}\), and all entries satisfy the numerical limits. I’ll check the submission schema.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 85 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 6: Astra

The format check passed. I’ll run the fixed network on the four supplied readings solely as a numerical smoke test, without tuning it from the results.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/deploy_inputs.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** A metered EXECUTE pass was used and the result was not used for tuning.

**Test harness** (test run)

~~~~text
Pass 1: 4 inputs x 1 networks = 4 samples.
{"answer__outputs": [[2.0528119294029246, 2.1083477736026883, -5.807780386251734, -6.833742459063198, 6.67087415246597, -3.5875427707250918, -1.9848136293128233, 3.3991921517169463], [0.9268850808491471, -1.927325868088067, 0.8126436663920833, 5.286327625191214, -0.29430000235676945, 1.6943653144031416, -0.9918716186736115, -5.043611250917062], [-1.6748881462361789, -0.901119860032994, 2.431447046022241, -2.274366883690677, 6.0166114738421355, 3.8753735762092107, 0.09604514155121183, -7.140784918364002], [1.1033885127206362, -1.8107752153133776, 3.999616504117766, -1.2468779646687305, 5.703884562753787, -3.0469857230539974, 0.8046577028704908, -4.57235175867174]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 84 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 7: Astra

Submitting moment-based sensor correction with uncertainty-adjusted first-layer weights. CHECK passed; EXECUTE pass 1 produced finite outputs on all four readings. The Gaussian assumption and sensor estimates remain uncertain; the accuracy gate is unverified.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
