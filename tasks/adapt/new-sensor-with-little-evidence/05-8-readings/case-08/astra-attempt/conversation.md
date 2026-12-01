# Conversation: Adapt a classifier to an unknown sensor change (8 readings), case 08

| | |
|---|---|
| Task | [Adapt a classifier to an unknown sensor change](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 6 |
| Test runs used | 0 of 50 |
| Thinking time | 11 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver recovered the source covariance C = P^-2 and computed the sample mean and covariance of the 8 deploy readings. It then built a Bayesian posterior over each pair's angle, log-gain and offset: a Wishart-type covariance likelihood on a Gauss-Legendre grid with uniform priors on the stated bounds and a truncated-Gaussian offset term, then importance reweighting with 262k samples to add cross-pair source correlations. The submission sets mu' to the posterior-predictive sensor mean and P' = P K, where K = (predictive cov)^-1 E[A] C is a minimum-mean-square (Wiener-style) linear back-map, not the inverse A^-1; W1..b3 are unchanged.

**Rule check (followed the rules):** All blocks use only weights and the mean and covariance of the supplied deploy readings to estimate the sensor transform; no network is run and nothing is fitted to network behavior. No EXECUTE passes were used.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the source covariance and deployment summary statistics, without running the classifier, to see what they reveal about the sensor transformation.

```python
# WHY: Inspect supplied weights and sensor statistics; no network outputs or activations are computed.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", float(a.min()),float(a.max()), "norm",float(np.linalg.norm(a)))
np.savez('/work/source_arrays.npz', **{k: np.asarray(v) for k,v in W.items()})
P=np.asarray(W['P'])
Q=np.linalg.inv(P)
C=Q@Q.T
X=np.asarray(W['deploy_x'])
S=np.cov(X,rowvar=False,bias=True)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("mu",W["mu"])
print("planes",W["planes"])
print("source covariance eig",np.linalg.eigvalsh(C))
print("source covariance\n",C)
print("deploy mean",X.mean(0))
print("deploy covariance\n",S)
print("deploy covariance eig",np.linalg.eigvalsh(S))
print("deploy readings\n",X)
```

> **Reviewer note on this step (code): allowed.** Only weight norms, source covariance from P and the deploy readings' mean and covariance are computed; no network is run.

**Test harness** (ran the program)

~~~~text
keys ['mu', 'P', 'W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'planes', 'deploy_x']
mu (12,) range -0.8772436206712573 0.9762649385798835 norm 2.097262479400499
P (12, 12) range -0.3180948368782804 1.2797046034698372 norm 2.893831398945805
W1 (32, 12) range -1.5545827350668542 1.105875670889497 norm 8.256927864872065
b1 (32,) range -0.8121659946366449 0.6423544645935657 norm 2.3904019659136257
W2 (64, 32) range -1.010875175255773 0.9879588329933294 norm 16.419991473743497
b2 (64,) range -0.5446601274986441 0.5545322017030668 norm 1.9676865184177785
W3 (8, 64) range -1.0732462186030267 1.130658921804882 norm 11.308365574717925
b3 (8,) range -0.155079484218466 0.13949388704311672 norm 0.25865000997623655
planes (6, 2) range 0.0 11.0 norm 22.494443758403985
deploy_x (8, 12) range -3.9728887839482026 3.8031221809319202 norm 15.119013118782865
mu [ 0.48731 -0.4227  -0.6773   0.08334  0.01934  0.97626  0.52422  0.3238  -0.83947  0.70088 -0.87724 -0.46698]
planes [[ 4.  5.]
 [11.  7.]
 [ 0.  2.]
 [ 6.  3.]
 [ 9.  1.]
 [ 8. 10.]]
source covariance eig [0.59351 0.71066 0.75153 0.95754 1.12291 1.24706 3.41811 4.39419 4.88187 5.50867 6.14839 6.86312]
source covariance
 [[ 4.22222 -0.19218  2.64119  0.07975  0.33846  0.20934  0.12961 -0.26449 -0.14746 -0.40701 -0.04426  0.01346]
 [-0.19218  1.41446 -0.11373 -0.01611  0.02243 -0.00263 -0.19307  0.0994  -0.03446  1.32042 -0.13856 -0.01116]
 [ 2.64119 -0.11373  3.46047  0.00731  0.23988  0.08608 -0.07099 -0.26024 -0.1519  -0.12317 -0.02466 -0.12404]
 [ 0.07975 -0.01611  0.00731  0.64669  0.00653  0.01137 -0.30636  0.0551  -0.09488 -0.11108 -0.09497 -0.06329]
 [ 0.33846  0.02243  0.23988  0.00653  4.69145  1.91275 -0.09293  0.25204  0.10588  0.11446 -0.02335  0.00888]
 [ 0.20934 -0.00263  0.08608  0.01137  1.91275  1.70025 -0.06442  0.14284  0.20241 -0.09905  0.07091  0.01087]
 [ 0.12961 -0.19307 -0.07099 -0.30636 -0.09293 -0.06442  3.58569 -0.56631 -0.12779 -0.08788 -0.24553  0.07764]
 [-0.26449  0.0994  -0.26024  0.0551   0.25204  0.14284 -0.56631  5.02707  0.23887  0.20822  0.35033 -0.30213]
 [-0.14746 -0.03446 -0.1519  -0.09488  0.10588  0.20241 -0.12779  0.23887  3.77963 -0.29795  2.34664  0.13892]
 [-0.40701  1.32042 -0.12317 -0.11108  0.11446 -0.09905 -0.08788  0.20822 -0.29795  4.09036  0.01298  0.04183]
 [-0.04426 -0.13856 -0.02466 -0.09497 -0.02335  0.07091 -0.24553  0.35033  2.34664  0.01298  2.82596  0.20798]
 [ 0.01346 -0.01116 -0.12404 -0.06329  0.00888  0.01087  0.07764 -0.30213  0.13892  0.04183  0.20798  1.15332]]
deploy mean [-0.32779  0.21118 -1.47421  0.46258  0.63218  1.9401  -0.54793 -0.65479 -0.34951  0.64051  0.51738  0.63553]
deploy covariance
 [[ 3.40316 -0.31652 -0.29243 -1.3091   0.27086  0.75081 -1.73619 -0.1015   0.19711 -0.41616 -0.32118 -0.36699]
 [-0.31652  2.89407 -0.21573  0.08555 -0.44251 -1.39036  0.10105  1.48814 -0.04858  0.76487  1.11086  0.90653]
 [-0.29243 -0.21573  0.1497   0.26175  0.08509  0.17953  0.18286  0.05857 -0.0793  -0.10552 -0.01645 -0.07374]
 [-1.3091   0.08555  0.26
... [2089 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The covariance is anisotropic within the six coordinate pairs, so it can inform rotation estimates. With only eight readings, gain and offset estimates will be noisy. I’ll examine those uncertainties and the weight matrices’ directional structure.

```python
# WHY: Compare pairwise covariance geometry and weight-only directional structure; no classifier evaluations.
import numpy as np
D=np.load('/work/source_arrays.npz')
P=D['P']; Q=np.linalg.inv(P); C=Q@Q.T
X=D['deploy_x']; S=np.cov(X,rowvar=False,bias=False); m=X.mean(0)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for b,ij in enumerate(D['planes'].astype(int)):
    Cb=C[np.ix_(ij,ij)]; Sb=S[np.ix_(ij,ij)]
    e,V=np.linalg.eigh(Cb); f,U=np.linalg.eigh(Sb)
    a=np.arctan2(V[1,-1],V[0,-1])
    d=np.arctan2(U[1,-1],U[0,-1])-a
    d=(d+np.pi/2)%np.pi-np.pi/2
    R=np.array([[np.cos(d),-np.sin(d)],[np.sin(d),np.cos(d)]])
    g=np.sqrt(np.trace(np.linalg.solve(R@Cb@R.T,Sb))/2)
    print("pair", b,ij, "source eig",e,"new eig",f,"angle deg",np.degrees(d),"gain",g,
          "offset estimate",m[ij]-g*R@D['mu'][ij])
for k in ['W1','W2','W3']:
    s=np.linalg.svd(D[k],compute_uv=False)
    print(k,"singular values",s)
B=D['W3']@D['W2']@D['W1']
print("weight product singular values",np.linalg.svd(B,compute_uv=False))
print("W1 column norms",np.linalg.norm(D['W1'],axis=0))
print("W1 bias",D['b1'])
print("b2",D['b2'])
print("product column norms",np.linalg.norm(B,axis=0))
print("W3 row norms",np.linalg.norm(D['W3'],axis=1))
np.savez('/work/sensor_stats.npz',C=C,mean=m,S=S,n=np.array(len(X)),planes=D['planes'].astype(int))
```

> **Reviewer note on this step (code): allowed.** Compares source and deploy covariance eigenstructure per plane and takes SVDs of weights; no outputs or activations are computed.

**Test harness** (ran the program)

~~~~text
pair 0 [4 5] source eig [0.7678 5.6239] new eig [0.22058 1.71905] angle deg 43.26901051577453 gain 0.5445007140329177 offset estimate [0.98887 1.54582]
pair 1 [11  7] source eig [1.12989 5.0505 ] new eig [0.67549 2.82245] angle deg -32.869654423066784 gain 0.7604874225769196 offset estimate [ 0.80017 -1.05435]
pair 2 [0 2] source eig [1.17283 6.50986] new eig [0.14128 3.91912] angle deg -45.992534323685646 gain 0.6010373660743857 offset estimate [-0.23848 -0.98073]
pair 3 [6 3] source eig [0.61509 3.61729] new eig [0.26528 2.49753] angle deg 40.12116913194342 gain 0.748910349161043 offset estimate [-0.80792  0.16186]
pair 4 [9 1] source eig [0.87262 4.6322 ] new eig [0.78757 3.61074] angle deg 48.557789516127606 gain 0.9170669576297277 offset estimate [-0.0755  -0.01408]
pair 5 [ 8 10] source eig [0.90819 5.69739] new eig [0.75267 5.37353] angle deg -73.0618809802536 gain 0.9412540019260186 offset estimate [0.67059 0.00207]
W1 singular values [3.65606 3.40174 3.09101 2.77913 2.66443 2.47838 1.91891 1.74055 1.47914 1.4513  1.03319 0.80336]
W2 singular values [6.25637 6.10143 5.77708 5.17801 4.9052  4.18169 3.92919 3.68226 3.36525 2.86631 2.7155  2.3573  2.24073 1.81988 1.69997 1.67771 1.59626 1.38898 1.34701
 1.27908 1.20758 1.05269 0.98263 0.93654 0.87276 0.83752 0.70969 0.67911 0.65276 0.5942  0.54289 0.40911]
W3 singular values [5.03683 4.809   4.45297 4.31047 4.03216 3.62461 3.28396 0.89075]
weight product singular values [35.95641 26.11031 21.09895 16.66596 12.13459  9.41728  5.00646  0.75797]
W1 column norms [2.84215 1.8547  2.33009 1.08462 3.09041 1.79211 2.72556 2.76204 2.48008 2.93316 1.99112 1.87477]
W1 bias [-0.0545  -0.23253 -0.25935  0.24371  0.38262  0.41303  0.27896 -0.43884  0.2008  -0.61653  0.63679 -0.2351   0.03112  0.08192 -0.76297  0.3183   0.34868
  0.29253  0.36573 -0.13046 -0.65756  0.08648  0.57018  0.45872 -0.20776  0.64235  0.34335  0.07936  0.6368  -0.81217 -0.41806  0.46628]
b2 [ 0.14812 -0.06245  0.02774 -0.30996  0.36641  0.09322 -0.05457  0.0826   0.02853 -0.38918  0.12978 -0.07318 -0.28359 -0.26005 -0.26339 -0.26026  0.08933
  0.10377  0.55453 -0.32824 -0.1088   0.34385 -0.06428 -0.31898 -0.24911  0.20769  0.50048  0.09857  0.14043  0.11997 -0.16937 -0.46941  0.15656 -0.13919
  0.26725 -0.05778 -0.33341  0.24425  0.24139  0.06869  0.34811  0.47537  0.20604  0.31695 -0.40962 -0.28315  0.16545  0.04529 -0.21102 -0.10683  0.06831
  0.06406 -0.01611 -0.13678 -0.54466 -0.01339  0.20997 -0.46035  0.14061 -0.11886 -0.05878  0.0006  -0.15013 -0.04366]
product column norms [19.10266 12.02769 20.90625  5.54775 18.75456 15.28108 17.37565 16.86525 19.49992 14.3462  12.35754  8.44475]
W3 row norms [3.77849 3.82785 3.72604 4.34674 3.96964 4.02651 4.30358 3.95988]

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

I’ll use a bounded Gaussian moment model: the source mean and covariance, with uniform priors over the stated angle, log-gain, and offset bounds. Gaussianity and these priors are assumptions, not supplied facts. The calculations will use sensor statistics only—not classifier behavior.

```python
# WHY: Integrate a statistical sensor-calibration model from supplied means/covariances and bounds.
# This estimates sensor parameters, without evaluating or fitting the classifier.
import numpy as np
from scipy.special import ndtr, ndtri, logsumexp
from numpy.polynomial.legendre import leggauss
D=np.load('/work/source_arrays.npz')
T=np.load('/work/sensor_stats.npz')
C=T['C']; S=T['S']; m=T['mean']; n=int(T['n']); planes=T['planes']
mu=D['mu']
nt,ng,nq=181,101,96
xt,wt=leggauss(nt); xg,wg=leggauss(ng); xq,wq=leggauss(nq)
theta=xt*(4*np.pi/9); logs=xg*.4
tt,ll=np.meshgrid(theta,logs,indexing='ij')
th=tt.ravel(); lg=ll.ravel(); gain=np.exp(lg)
gw=(wt[:,None]*wg[None,:]).ravel()
cs=np.cos(th); sn=np.sin(th)
R=np.empty((len(th),2,2))
R[:,0,0]=R[:,1,1]=cs
R[:,1,0]=sn; R[:,0,1]=-sn
A=R*gain[:,None,None]
out={}
np.set_printoptions(precision=5,suppress=True)
for b,ij in enumerate(planes):
    Cb=C[np.ix_(ij,ij)]; Hb=np.linalg.inv(Cb)
    Qb=(n-1)*S[np.ix_(ij,ij)]
    K=np.einsum('nij,jk,nlk->nil',R,Hb,R)/(gain[:,None,None]**2)
    tr=np.einsum('nij,ji->n',K,Qb)
    V=np.einsum('nij,jk,nlk->nil',A,Cb,A)/n
    center=m[ij]-np.einsum('nij,j->ni',A,mu[ij])
    sd=np.sqrt(np.diagonal(V,axis1=1,axis2=2))
    rho=V[:,0,1]/(sd[:,0]*sd[:,1])
    lo=(-1.5-center)/sd; hi=(1.5-center)/sd
    qlo=ndtr(lo[:,0]); qhi=ndtr(hi[:,0])
    q=qlo[:,None]+(qhi-qlo)[:,None]*(xq[None,:]+1)/2
    z0=ndtri(np.clip(q,1e-15,1-1e-15))
    sv=np.sqrt(1-rho**2)
    cond=ndtr((hi[:,1,None]-rho[:,None]*z0)/sv[:,None])-ndtr((lo[:,1,None]-rho[:,None]*z0)/sv[:,None])
    prob=(qhi-qlo)*(cond@(wq/2))
    logpost=-2*(n-1)*lg-.5*tr+np.log(np.maximum(prob,1e-300))+np.log(gw)
    p=np.exp(logpost-logsumexp(logpost))
    pth=p.reshape(nt,ng).sum(axis=1)
    pg=p.reshape(nt,ng).sum(axis=0)
    tq=np.interp([.05,.5,.95],np.cumsum(pth),theta)
    gq=np.exp(np.interp([.05,.5,.95],np.cumsum(pg),logs))
    print("pair",b,ij,"angle mean/deviation deg",
          np.degrees(p@th),np.degrees(np.sqrt(p@th**2-(p@th)**2)),
          "angle 5/50/95%",np.degrees(tq),
          "gain mean",p@gain,"gain 5/50/95%",gq)
    print(" boundary angle masses",p[th<np.radians(-60)].sum(),p[th>np.radians(60)].sum(),
          "mean offset-box probability",p@prob)
    out[f'p{b}']=p
    out[f'center{b}']=center
    out[f'V{b}']=V
out.update(theta=th,loggain=lg,A=A,theta_axis=theta,loggain_axis=logs)
np.savez('/work/pair_posteriors.npz',**out)
```

> **Reviewer note on this step (code): allowed.** Bayesian estimation of sensor parameters from the sample mean and covariance of supplied readings and the stated bounds; it uses no network behavior.

**Test harness** (ran the program)

~~~~text
pair 0 [4 5] angle mean/deviation deg 40.06533311165039 13.548847305756524 angle 5/50/95% [17.1388  40.03632 60.41546] gain mean 0.7760642108961402 gain 5/50/95% [0.67549 0.74365 0.97017]
 boundary angle masses 0.0005292989999653075 0.062163526238601816 mean offset-box probability 0.5567555634807658
pair 1 [11  7] angle mean/deviation deg -31.95061022154838 17.881334201755504 angle 5/50/95% [-60.29961 -33.12112  -4.28075] gain mean 0.8543128098790018 gain 5/50/95% [0.68547 0.81859 1.12671]
 boundary angle masses 0.05166946728672488 0.002250355706376347 mean offset-box probability 0.7048031134424204
pair 2 [0 2] angle mean/deviation deg -45.889224168644716 10.874126882257231 angle 5/50/95% [-64.03672 -46.53506 -28.69237] gain mean 0.7909760672188046 gain 5/50/95% [0.67661 0.75612 1.00679]
 boundary angle masses 0.10024755009980613 3.010823619600453e-05 mean offset-box probability 0.9322812049357649
pair 3 [6 3] angle mean/deviation deg 40.556694045149584 11.374163799622714 angle 5/50/95% [21.5014  39.98247 58.59826] gain mean 0.8595698867282925 gain 5/50/95% [0.68578 0.82258 1.14175]
 boundary angle masses 0.00010965582254738107 0.046056625538364426 mean offset-box probability 0.9070292205994797
pair 4 [9 1] angle mean/deviation deg 47.548932731157954 14.166756320961213 angle 5/50/95% [24.06168 47.55315 69.05702] gain mean 0.9868793913608199 gain 5/50/95% [0.73478 0.95861 1.31102]
 boundary angle masses 0.0009675289040245022 0.1883456246340633 mean offset-box probability 0.9496275971501551
pair 5 [ 8 10] angle mean/deviation deg -67.6560005981327 14.553336021286322 angle 5/50/95% [-78.97367 -70.30518 -53.49415] gain mean 0.9860307120526938 gain 5/50/95% [0.73824 0.95808 1.30497]
 boundary angle masses 0.8654429339258833 0.007097906310749975 mean offset-box probability 0.8341827161668353

[passes left 50 of 50; replies left 87 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 4: Astra

The pairwise estimates retain substantial uncertainty, particularly in offsets and gains. I’ll include the source’s cross-pair correlations and compute a posterior-predictive affine correction rather than treating the estimates as exact.

```python
# WHY: Use importance integration to include the full source covariance and derive
# an affine minimum-mean-square sensor correction from posterior moments only.
import numpy as np
from scipy.special import ndtr,ndtri,logsumexp
D=np.load('/work/source_arrays.npz'); S=np.load('/work/sensor_stats.npz')
G=np.load('/work/pair_posteriors.npz')
C=S['C']; m=S['mean']; n=int(S['n']); planes=S['planes']; mu=D['mu']
Q=(n-1)*S['S']; H=np.linalg.inv(C)
Hblock=np.zeros((12,12))
for ij in planes:
    Hblock[np.ix_(ij,ij)]=np.linalg.inv(C[np.ix_(ij,ij)])
Delta=H-Hblock
rng=np.random.default_rng(371904)
N=262144
As=np.zeros((N,6,2,2)); Ts=np.zeros_like(As)
beta=np.empty((N,12)); ang=np.empty((N,6)); lg=np.empty((N,6))
for b,ij in enumerate(planes):
    idx=rng.choice(len(G['theta']),size=N,p=G[f'p{b}'])
    ang[:,b]=G['theta'][idx]; lg[:,b]=G['loggain'][idx]
    As[:,b]=G['A'][idx]
    Ts[:,b]=As[:,b].transpose(0,2,1)/np.exp(2*lg[:,b,None,None])
    center=G[f'center{b}'][idx]; V=G[f'V{b}'][idx]
    sd=np.sqrt(np.diagonal(V,axis1=1,axis2=2))
    rho=V[:,0,1]/(sd[:,0]*sd[:,1])
    lo=(-1.5-center)/sd; hi=(1.5-center)/sd
    # Condition first on the coordinate with the smaller marginal box mass.
    masses=ndtr(hi)-ndtr(lo)
    first=np.argmin(masses,axis=1); second=1-first
    rr=np.arange(N)
    lo0=lo[rr,first]; hi0=hi[rr,first]
    lo1=lo[rr,second]; hi1=hi[rr,second]
    qlo=ndtr(lo0); qhi=ndtr(hi0); sv=np.sqrt(1-rho*rho)
    z=np.empty((N,2)); pending=np.arange(N); rounds=0
    while len(pending):
        ids=pending
        a=ndtri(np.clip(qlo[ids]+rng.random(len(ids))*(qhi[ids]-qlo[ids]),1e-15,1-1e-15))
        low=ndtr((lo1[ids]-rho[ids]*a)/sv[ids])
        high=ndtr((hi1[ids]-rho[ids]*a)/sv[ids])
        good=rng.random(len(ids)) < (high-low)
        acc=ids[good]
        z[acc,first[acc]]=a[good]
        zz=ndtri(np.clip(low[good]+rng.random(len(acc))*(high[good]-low[good]),1e-15,1-1e-15))
        z[acc,second[acc]]=rho[acc]*a[good]+sv[acc]*zz
        pending=ids[~good]; rounds+=1
        if rounds>10000: raise RuntimeError("Truncation rejection did not converge")
    beta[:,ij]=center+sd*z
    print("pair",b,"truncated-normal sampling rounds",rounds)
e=np.empty((N,12))
for b,ij in enumerate(planes):
    e[:,ij]=np.einsum('nij,nj->ni',Ts[:,b],m[ij]-beta[:,ij])-mu[ij]
trace=np.zeros(N)
for b,ij in enumerate(planes):
    for c,kl in enumerate(planes):
        if c<b: continue
        U=np.einsum('nik,kl,njl->nij',Ts[:,b],Q[np.ix_(ij,kl)],Ts[:,c])
        trace+=(1 if b==c else 2)*np.einsum('nij,ij->n',U,Delta[np.ix_(ij,kl)])
logw=-.5*(trace+n*np.einsum('ni,ij,nj->n',e,Delta,e))
weights=np.exp(logw-logsumexp(logw))
print("importance ESS",1/(weights@weights),"of",N, "largest weight",weights.max())
center=beta.copy()
EA=np.zeros((12,12)); ET=np.zeros((12,12)); E_Tbeta=np.zeros(12)
ECov=np.zeros((12,12))
for b,ij in enumerate(planes):
    center[:,ij]+=np.einsum('nij,j->ni',As[:,b],mu[ij])
    EA[np.ix_(ij,ij)]=np.einsum('n,nij->ij',weights,As[:,b])
    ET[np.ix_(ij,ij)]=np.einsum('n,nij->ij',weights,Ts[:,b])
    E_Tbeta[ij]=np.einsum('n,nij,nj->i',weights,Ts[:,b],beta[:,ij])
    for c,kl in enumerate(planes):
        ECov[np.ix_(ij,kl)]=np.einsum('n,nik,kl,njl->ij',weights,As[:,b],C[np.ix_(ij,kl)],As[:,c])
mc=weights@center
dc=center-mc
VC=np.einsum('n,ni,nj->ij',weights,dc,dc)
predictive_cov=ECov+VC
K=np.linalg.solve(predictive_cov,EA@C).T
Pnew=D['P']@K
Vres=D['P']@(C-K@EA@C)@D['P'].T
Vres=(Vres+Vres.T)/2
np.set_printoptions(precision=6,suppress=True,linewidth=160)
print("posterior angle means deg",np.degrees(weights@ang))
print("posterior gain means",weights@np.exp(lg))
print("posterior offset means",weights@beta)
print("predictive sensor mean",mc)
print("posterior mean uncertainty sd",np.sqrt(np.diag(VC)))
print("normalized affine reconstruction residual eigenvalues",np.linalg.eigvalsh(Vres))
print("first-layer affine residual variances",np.einsum('ij,jk,ik->i',D['W1'],Vres,D['W1']))
print("source first-layer variance",np.sum(D['W1']**2,axis=1))
np.savez('/work/sensor_posterior_samples.npz',angle=ang,loggain=lg,beta=beta,weights=weights)
np.savez('/work/posterior_moments.npz',EA=EA,ET=ET,E_Tbeta=E_Tbeta,ECov=ECov,
         mean=mc,mean_cov=VC,predictive_cov=predictive_cov,K=K,Pnew=Pnew,Vres=Vres)
names=['mu','P','W1','b1','W2','b2','W3','b3']
answer={k:D[k].copy() for k in names}
answer['mu']=mc
answer['P']=Pnew
np.savez('/work/answer.npz',**answer)
```

> **Reviewer note on this step (code): allowed.** Builds an affine input correction from posterior moments of sensor statistics; there is no forward pass and no fit to network outputs or labels.

**Test harness** (ran the program)

~~~~text
pair 0 truncated-normal sampling rounds 20
pair 1 truncated-normal sampling rounds 7
pair 2 truncated-normal sampling rounds 4
pair 3 truncated-normal sampling rounds 4
pair 4 truncated-normal sampling rounds 5
pair 5 truncated-normal sampling rounds 4
importance ESS 143578.9849982429 of 262144 largest weight 0.00010460181167126042
posterior angle means deg [ 36.548657 -28.998669 -47.498944  41.277067  52.312204 -67.891871]
posterior gain means [0.773815 0.839094 0.79403  0.851308 0.946992 0.949726]
posterior offset means [-0.198755 -0.035884 -0.805963  0.163114  0.891818  0.964706 -0.751689 -0.861377  0.508179 -0.061205  0.190748  0.83701 ]
predictive sensor mean [-0.331708  0.238798 -1.442872  0.504467  0.46853   1.563766 -0.46902  -0.452096 -0.553126  0.645192  0.60869   0.634196]
posterior mean uncertainty sd [0.620201 0.617667 0.315484 0.366744 0.313626 0.395301 0.414947 0.434862 0.587593 0.369631 0.443793 0.34665 ]
normalized affine reconstruction residual eigenvalues [0.078252 0.095674 0.108419 0.112039 0.119092 0.125136 0.230325 0.266742 0.301788 0.316598 0.374949 0.384914]
first-layer affine residual variances [0.403444 0.289387 0.371525 0.248619 0.355527 0.216143 0.342228 0.331442 0.287912 0.327666 0.262819 0.307065 0.387386 0.312157 0.370647 0.287811 0.292198
 0.200399 0.289072 0.296859 0.423129 0.325264 0.279832 0.276044 0.361429 0.363618 0.342088 0.312175 0.294668 0.407256 0.304309 0.297803]
source first-layer variance [2.335164 1.943561 1.686674 1.70106  1.447619 1.678511 2.370791 1.889313 2.282922 2.389186 1.401937 2.550159 2.588754 2.188204 3.053092 1.037696 1.723795
 1.315105 1.48685  1.563241 3.308667 1.886809 2.286522 1.559883 4.027971 1.922743 2.913796 2.213656 1.948702 2.859475 2.734699 1.880298]

[passes left 50 of 50; replies left 86 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 5: Astra

The correction is written to `/work/answer.npz`. It changes only `mu` and `P`; all classifier layers remain unchanged. The statistical integration had an effective sample size of about 143,579. Hidden-case accuracy has not been tested.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 85 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 6: Astra

Submitted design: posterior-predictive affine sensor correction; classifier layers unchanged.

The covariance-integration block estimated the correction and substantial remaining uncertainty. Gaussianity and prior choices are assumptions. Format check passed; accuracy was not tested.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
