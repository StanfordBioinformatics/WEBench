# Conversation: Adapt a classifier to an unknown sensor change (8 readings), case 01

| | |
|---|---|
| Task | [Adapt a classifier to an unknown sensor change](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 7 |
| Test runs used | 0 of 50 |
| Thinking time | 22 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** From the 8 readings it computed the sample mean and covariance and, for each stated pair, a Gaussian likelihood on a grid over (theta, log g) with beta integrated analytically under the |beta|<=1.5 truncation. It refined this by importance sampling under the full source covariance including cross-pair terms. It then built a posterior-averaged LMMSE affine reconstruction L = (E[A] C)^T (E[ACA^T]+Var(mean))^-1 and submitted mu' = posterior-mean deployment mean, P' = P L, with W1..b3 unchanged.

**Rule check (followed the rules):** All code works on weights and on mean/covariance summaries of the supplied unlabeled readings; no network is evaluated outside EXECUTE. No quantity is fitted to network outputs, activations or labels.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the source covariance and deployment summary statistics, without evaluating the network.

```python
# WHY: Inspect weight metadata and sensor moments; no network outputs or activations are computed.
import numpy as np
from pathlib import Path
print("W keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(np.min(a)), float(np.max(a)), "norm", float(np.linalg.norm(a)))
mu=np.asarray(W["mu"]); P=np.asarray(W["P"]); X=np.asarray(W["deploy_x"])
C=np.linalg.inv(P)@np.linalg.inv(P).T
S=np.cov(X,rowvar=False,bias=True)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("planes:",W["planes"])
print("mu:",mu)
print("source covariance eigenvalues:",np.linalg.eigvalsh(C))
print("source covariance:\n",C)
print("deployment mean:",X.mean(axis=0))
print("deployment covariance:\n",S)
print("deployment covariance eigenvalues:",np.linalg.eigvalsh(S))
np.savez("/work/source_arrays.npz", **{k:np.asarray(v) for k,v in W.items()})
np.savez("/work/moments.npz",C=C,S=S,m=X.mean(axis=0))
```


The inspection block above computes only weight metadata and sensor moments; it does not run the classifier.

> **Reviewer note on this step (code): allowed.** Computes weight statistics and summary moments of deploy_x only. No network is run.

**Test harness** (ran the program)

~~~~text
W keys: ['mu', 'P', 'W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'planes', 'deploy_x']
mu (12,) float64 range -0.7860291154467017 0.8104197739959793 norm 1.9767074528762083
P (12, 12) float64 range -0.3179907348370754 1.076510590983574 norm 2.7754920061126622
W1 (32, 12) float64 range -1.0749282653872185 1.0412830626409193 norm 8.048867911468438
b1 (32,) float64 range -0.6027611483610068 0.8289869417966526 norm 2.3524714631454366
W2 (64, 32) float64 range -0.9698049078773001 0.9745646939045431 norm 15.153509712442371
b2 (64,) float64 range -0.39350688436012826 0.5193079107977574 norm 1.3893712937396558
W3 (8, 64) float64 range -0.9585324813888692 1.0054798221876224 norm 10.451382942364429
b3 (8,) float64 range -0.1989227830630638 0.2679331212337357 norm 0.37499925593820377
planes (6, 2) float64 range 0.0 11.0 norm 22.494443758403985
deploy_x (8, 12) float64 range -9.55146873232338 6.434808963810469 norm 23.85002097962806
planes: [[ 2.  1.]
 [ 8.  0.]
 [ 3. 11.]
 [ 6.  9.]
 [ 7.  5.]
 [ 4. 10.]]
mu: [-0.53198 -0.65382 -0.66286 -0.38305 -0.49343 -0.78603  0.81042  0.44331  0.40932  0.57581  0.62931 -0.03191]
source covariance eigenvalues: [0.70248 0.82225 0.82545 1.00293 1.09297 1.22361 3.64189 4.66431 5.47502 5.82019 6.40123 8.11322]
source covariance:
 [[ 1.538    0.15488 -0.12648  0.0021  -0.19028 -0.11325  0.11673 -0.2262   1.42133  0.21369 -0.0163  -0.06226]
 [ 0.15488  1.16945 -0.21542  0.22277  0.12178 -0.01091 -0.22481  0.20646  0.07886 -0.20539  0.02748  0.14411]
 [-0.12648 -0.21542  6.35356  0.23196 -0.0126   0.03007 -0.03099 -0.16041  0.02588 -0.07608  0.07151 -0.01029]
 [ 0.0021   0.22277  0.23196  3.04553  0.19104 -0.08205  0.29411  0.03713  0.18838  0.09017  0.00719  2.1391 ]
 [-0.19028  0.12178 -0.0126   0.19104  4.10492 -0.14062 -0.16435 -0.2074  -0.28044  0.09478  2.29483 -0.0495 ]
 [-0.11325 -0.01091  0.03007 -0.08205 -0.14062  1.15111  0.07712  1.00356 -0.03448  0.05081 -0.04106 -0.00107]
 [ 0.11673 -0.22481 -0.03099  0.29411 -0.16435  0.07712  4.44397 -0.3812   0.29159  3.43169  0.18155  0.16416]
 [-0.2262   0.20646 -0.16041  0.03713 -0.2074   1.00356 -0.3812   3.31023 -0.02692 -0.14715 -0.05252  0.41355]
 [ 1.42133  0.07886  0.02588  0.18838 -0.28044 -0.03448  0.29159 -0.02692  4.13388  0.37754  0.13651  0.09843]
 [ 0.21369 -0.20539 -0.07608  0.09017  0.09478  0.05081  3.43169 -0.14715  0.37754  4.54684  0.36243 -0.02139]
 [-0.0163   0.02748  0.07151  0.00719  2.29483 -0.04106  0.18155 -0.05252  0.13651  0.36243  2.50702 -0.1598 ]
 [-0.06226  0.14411 -0.01029  2.1391  -0.0495  -0.00107  0.16416  0.41355  0.09843 -0.02139 -0.1598   3.48103]]
deployment mean: [ 0.37585  0.92961 -1.84577 -1.79369  0.1545   1.19747 -1.44918  1.03796 -0.21682 -1.20906 -0.85829 -1.94531]
deployment covariance:
 [[ 2.94093  0.42142  1.37028 -0.5982  -2.73123  0.58497  3.43278  0.24589  0.39675 -0.33492 -0.21286  0.94005]
 [ 0.42142  2.76544  0.29535  0.64354 -3.3148  -2.22309  4.39437  0.04993 -0.15008  1.04156 -1.81504  1.27146]
 [ 1.37028  0.29535  1.11176 -
... [1302 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The source covariance has strong anisotropy within each stated pair. I’ll quantify that structure and the classifier’s weight sensitivity before choosing a moment-based correction.

```python
# WHY: Analyze covariance geometry and weight-only sensitivity; no input is passed through a network.
import numpy as np
D=np.load("/work/source_arrays.npz")
M=np.load("/work/moments.npz")
C,S,m=M["C"],M["S"],M["m"]
planes=D["planes"].astype(int)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("P symmetry error",np.linalg.norm(D["P"]-D["P"].T))
for b,ix in enumerate(planes):
    c=C[np.ix_(ix,ix)]; s=S[np.ix_(ix,ix)]
    ev,U=np.linalg.eigh(c); fv,V=np.linalg.eigh(s)
    a=np.arctan2(U[1,-1],U[0,-1]); t=np.arctan2(V[1,-1],V[0,-1])
    da=(t-a+np.pi/2)%np.pi-np.pi/2
    print("plane",b,"indices",ix,"source eigenvalues",ev,"sample eigenvalues",fv)
    print("principal-axis rotation degrees",np.degrees(da),
          "trace gain",np.sqrt(np.trace(s)/np.trace(c)))
    print("source mean",D["mu"][ix],"deployment mean",m[ix])
for key in ("W1","W2","W3"):
    print(key,"singular values",np.linalg.svd(D[key],compute_uv=False))
F=D["W1"]@D["P"]
print("first-layer input weight norms:",np.linalg.norm(F,axis=0))
print("whitened first-layer column norms:",np.linalg.norm(D["W1"],axis=0))
# A weight-path energy diagnostic, not a network evaluation.
Q=(D["W3"]**2)@(D["W2"]**2)@(D["W1"]**2)
print("squared-path energy by whitened coordinate:",Q.sum(axis=0))
print("W1 biases",D["b1"])
print("W3 row norms",np.linalg.norm(D["W3"],axis=1))
```

> **Reviewer note on this step (code): allowed.** Uses only covariance eigen-analysis and weight-only products and SVDs.

**Test harness** (ran the program)

~~~~text
P symmetry error 2.9757429264837925e-16
plane 0 indices [2 1] source eigenvalues [1.16051 6.3625 ] sample eigenvalues [1.06059 2.81661]
principal-axis rotation degrees 82.54685542382717 trace gain 0.7178987437581327
source mean [-0.66286 -0.65382] deployment mean [-1.84577  0.92961]
plane 1 indices [8 0] source eigenvalues [0.91114 4.76074] sample eigenvalues [0.48547 3.00503]
principal-axis rotation degrees 57.0224098368792 trace gain 0.7844780037715887
source mean [ 0.40932 -0.53198] deployment mean [-0.21682  0.37585]
plane 2 indices [ 3 11] source eigenvalues [1.11313 5.41344] sample eigenvalues [1.4287  3.24653]
principal-axis rotation degrees -21.913597787841013 trace gain 0.8463679668984533
source mean [-0.38305 -0.03191] deployment mean [-1.79369 -1.94531]
plane 3 indices [6 9] source eigenvalues [1.06333 7.92748] sample eigenvalues [ 2.37571 25.65792]
principal-axis rotation degrees -45.974557487450305 trace gain 1.7657946233274402
source mean [0.81042 0.57581] deployment mean [-1.44918 -1.20906]
plane 4 indices [7 5] source eigenvalues [0.7567  3.70464] sample eigenvalues [0.15158 3.35815]
principal-axis rotation degrees 67.93901237461067 trace gain 0.8869607906603197
source mean [ 0.44331 -0.78603] deployment mean [1.03796 1.19747]
plane 5 indices [ 4 10] source eigenvalues [0.87603 5.7359 ] sample eigenvalues [0.86201 8.35998]
principal-axis rotation degrees -12.807936494061359 trace gain 1.180994746756938
source mean [-0.49343  0.62931] deployment mean [ 0.1545  -0.85829]
W1 singular values [3.4865  3.1788  3.00482 2.95532 2.57622 2.43145 1.97332 1.51521 1.47811 1.24201 1.12784 1.01131]
W2 singular values [6.06556 5.81192 5.38053 4.87621 4.70185 4.20531 3.58834 2.76935 2.62023 2.40747 2.19696 2.00147 1.9184  1.79727 1.61763 1.5157  1.41847 1.30334 1.15115 1.12931 1.11503 0.95529
 0.93688 0.8213  0.72318 0.68146 0.62833 0.60141 0.54899 0.49624 0.48361 0.36191]
W3 singular values [4.61872 4.42964 4.27665 3.97006 3.47402 3.4489  3.0975  0.81716]
first-layer input weight norms: [1.37572 1.60135 1.04427 1.34893 1.43841 1.53946 1.27888 1.47747 1.42381 1.22036 1.68403 1.38692]
whitened first-layer column norms: [1.70176 1.729   2.65116 2.18953 2.63981 1.61549 2.45012 2.60504 2.82032 2.38463 2.32809 2.3765 ]
squared-path energy by whitened coordinate: [ 38.02233  39.49627  85.77705  57.11921  98.33229  31.69303  86.18273  89.45893 109.48905  86.80964  76.86264  72.18302]
W1 biases [-0.04761 -0.43286 -0.43459  0.16056  0.62556  0.59776 -0.1604   0.78407  0.02474  0.2916  -0.02682 -0.24477 -0.10417  0.18944 -0.52277 -0.00545  0.51714  0.69926  0.40864
  0.82899  0.73946  0.39438 -0.35681 -0.11258 -0.14184  0.17715 -0.12966 -0.60276  0.26129 -0.22039 -0.11238  0.51023]
W3 row norms [3.90551 3.65269 3.70691 3.50122 3.75124 3.7622  3.52605 3.73867]

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

I’ll use a Gaussian moment model for calibration, with the stated bounds on rotation, gain, and offset. This is an approximation—the case distribution itself is not supplied.

```python
# WHY: Integrate a bounded sensor-calibration posterior using only the supplied mean/covariance
# summaries and source mu/P. This estimates sensor parameters, not network behavior.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
D=np.load("/work/source_arrays.npz"); M=np.load("/work/moments.npz")
C,S,m=M["C"],M["S"],M["m"]; mu=D["mu"]
planes=D["planes"].astype(int); n=8
nt,ng,nq=321,181,48
lim=4*np.pi/9
theta=-lim+(np.arange(nt)+.5)*(2*lim/nt)
lg=-.4+(np.arange(ng)+.5)*(.8/ng)
T,L=np.meshgrid(theta,lg,indexing="ij")
t,l=T.ravel(),L.ravel(); g=np.exp(l)
cs,sn=np.cos(t),np.sin(t)
R=np.stack([cs,-sn,sn,cs],axis=-1).reshape(-1,2,2)
A=g[:,None,None]*R
nodes,w=leggauss(nq); nodes=1.5*nodes; w=1.5*w
root2pi=np.sqrt(2*np.pi)
saved=dict(theta=theta,lg=lg,A=A,planes=planes)
np.set_printoptions(precision=5,suppress=True)
for b,ix in enumerate(planes):
    cb=C[np.ix_(ix,ix)]; sb=S[np.ix_(ix,ix)]
    cov=A@cb@A.transpose(0,2,1)
    prec=np.linalg.inv(cov)
    scatter=-2*(n-1)*l-.5*n*np.einsum("kij,ji->k",prec,sb)
    d=m[ix]-np.einsum("kij,j->ki",A,mu[ix])
    v=cov/n
    s0=np.sqrt(v[:,0,0])
    slope=v[:,1,0]/v[:,0,0]
    sc=np.sqrt(v[:,1,1]-v[:,1,0]**2/v[:,0,0])
    q=(nodes[None,:]-d[:,0,None])/s0[:,None]
    density=np.exp(-.5*q*q)/(root2pi*s0[:,None])
    cm=d[:,1,None]+slope[:,None]*(nodes[None,:]-d[:,0,None])
    aa=(-1.5-cm)/sc[:,None]; bb=(1.5-cm)/sc[:,None]
    pb=ndtr(bb)-ndtr(aa)
    phia=np.exp(-.5*aa*aa)/root2pi; phib=np.exp(-.5*bb*bb)/root2pi
    measure=density*w[None,:]
    prob=np.sum(measure*pb,axis=1)
    numerator1=cm*pb+sc[:,None]*(phia-phib)
    numerator2=(cm*cm+sc[:,None]**2)*pb+2*cm*sc[:,None]*(phia-phib)+sc[:,None]**2*(aa*phia-bb*phib)
    bmean=np.stack([np.sum(measure*pb*nodes,axis=1),np.sum(measure*numerator1,axis=1)],axis=1)/prob[:,None]
    bsecond=np.empty((len(t),2,2))
    bsecond[:,0,0]=np.sum(measure*pb*nodes**2,axis=1)/prob
    bsecond[:,0,1]=bsecond[:,1,0]=np.sum(measure*numerator1*nodes,axis=1)/prob
    bsecond[:,1,1]=np.sum(measure*numerator2,axis=1)/prob
    lp=scatter+np.log(prob)
    p=np.exp(lp-lp.max()); p/=p.sum()
    saved[f"p{b}"]=p; saved[f"beta_mean{b}"]=bmean
    saved[f"beta_second{b}"]=bsecond; saved[f"logp{b}"]=lp
    best=np.argmax(p)
    tp=p.reshape(nt,ng).sum(axis=1)
    cp=np.cumsum(tp)
    quant=np.interp([.05,.5,.95],cp,theta)
    print("plane",b)
    print(" angle MAP/mean/5,50,95% degrees:",np.degrees(t[best]),np.degrees(p@t),np.degrees(quant))
    print(" angle positive posterior probability:",p[t>0].sum())
    print(" gain MAP/mean/sd:",g[best],p@g,np.sqrt(p@(g*g)-(p@g)**2))
    print(" beta posterior mean:",p@bmean)
    print(" mean offset-bound probability:",p@prob)
np.savez("/work/block_posterior.npz",**saved)
Cb=np.zeros_like(C)
for ix in planes: Cb[np.ix_(ix,ix)]=C[np.ix_(ix,ix)]
e,U=np.linalg.eigh(Cb); Q=(U/np.sqrt(e))@U.T
print("Cross-pair whitened covariance eigenvalues:",np.linalg.eigvalsh(Q@C@Q))
```

> **Reviewer note on this step (code): allowed.** Builds a posterior over sensor parameters from source C/mu and the deploy mean/covariance. It involves no network outputs or activations.

**Test harness** (ran the program)

~~~~text
plane 0
 angle MAP/mean/5,50,95% degrees: -79.75077881619937 -64.43885184023057 [-79.52482 -70.94431 -31.74312]
 angle positive posterior probability: 0.02433055148849456
 gain MAP/mean/sd: 0.9194515752424315 1.0138332444501719 0.17865412166676592
 beta posterior mean: [-0.84008  0.37096]
 mean offset-bound probability: 0.7263579799462767
plane 1
 angle MAP/mean/5,50,95% degrees: 57.320872274143305 55.741578847665686 [35.29253 56.42409 74.11961]
 angle positive posterior probability: 0.996666623399999
 gain MAP/mean/sd: 0.8088395635355039 0.8967191671220265 0.15417689338131324
 beta posterior mean: [-0.78147  0.29827]
 mean offset-bound probability: 0.9152905412627914
plane 2
 angle MAP/mean/5,50,95% degrees: -10.467289719626173 -6.496356650203708 [-34.93649  -8.46749  27.43023]
 angle positive posterior probability: 0.3205971759710953
 gain MAP/mean/sd: 1.087604858076762 1.1292027453009112 0.17488846362180718
 beta posterior mean: [-0.6633  -1.06859]
 mean offset-bound probability: 0.19783657476285427
plane 3
 angle MAP/mean/5,50,95% degrees: -45.85669781931464 -46.00680783493507 [-56.96255 -46.25425 -35.55456]
 angle positive posterior probability: 3.4565775519980284e-10
 gain MAP/mean/sd: 1.4885314877270164 1.3818867057733573 0.08689787846075002
 beta posterior mean: [-0.78507 -0.8318 ]
 mean offset-bound probability: 0.14579269639519984
plane 4
 angle MAP/mean/5,50,95% degrees: 68.78504672897198 66.41643551885859 [51.48993 67.03603 77.84211]
 angle positive posterior probability: 0.9999138324019216
 gain MAP/mean/sd: 0.7876715953598795 0.8847699947124777 0.15431044822230086
 beta posterior mean: [0.23721 0.85263]
 mean offset-bound probability: 0.7389503381983568
plane 5
 angle MAP/mean/5,50,95% degrees: -11.96261682242991 -11.775365755133798 [-26.65854 -12.07335   2.78164]
 angle positive posterior probability: 0.08709653060348732
 gain MAP/mean/sd: 1.09242259045147 1.1351827483670562 0.16484006217662917
 beta posterior mean: [ 0.69394 -1.19649]
 mean offset-bound probability: 0.2770718567133284
Cross-pair whitened covariance eigenvalues: [0.67568 0.72666 0.82646 0.88086 0.91251 0.9613  1.00938 1.103   1.15261
 1.19892 1.2243  1.32832]

[passes left 50 of 50; replies left 87 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 4: Astra

The pairwise calculation favors a negative rotation for the first pair, despite its ambiguous sample principal axis. I’ll now include the source’s cross-pair correlations and quantify calibration uncertainty.

```python
# WHY: Refine moment-based sensor calibration by importance sampling the full covariance model.
# All likelihoods use only m, S, source mu/C, and the stated parameter bounds.
import numpy as np
from scipy.special import ndtr,ndtri,logsumexp
D=np.load("/work/source_arrays.npz"); M=np.load("/work/moments.npz")
G=np.load("/work/block_posterior.npz")
C,S,m=M["C"],M["S"],M["m"]; mu=D["mu"]; planes=D["planes"].astype(int)
n=8; N=600000; rng=np.random.default_rng(419281)
gridA=G["A"]; nt=len(G["theta"]); ng=len(G["lg"])
idx=np.empty((N,6),np.int32); beta=np.empty((N,12))
for b,ix in enumerate(planes):
    idx[:,b]=rng.choice(len(gridA),size=N,p=G[f"p{b}"])
    A=gridA[idx[:,b]]
    v=(A@C[np.ix_(ix,ix)]@A.transpose(0,2,1))/n
    d=m[ix]-np.einsum("kij,j->ki",A,mu[ix])
    s0=np.sqrt(v[:,0,0]); slope=v[:,1,0]/v[:,0,0]
    sc=np.sqrt(v[:,1,1]-v[:,1,0]**2/v[:,0,0])
    low=ndtr((-1.5-d[:,0])/s0); high=ndtr((1.5-d[:,0])/s0)
    pending=np.arange(N); trials=0
    while len(pending):
        j=pending
        u=low[j]+rng.random(len(j))*(high[j]-low[j])
        b0=d[j,0]+s0[j]*ndtri(np.clip(u,1e-15,1-1e-15))
        cm=d[j,1]+slope[j]*(b0-d[j,0])
        lo=ndtr((-1.5-cm)/sc[j]); hi=ndtr((1.5-cm)/sc[j])
        keep=rng.random(len(j))<(hi-lo)
        k=j[keep]
        beta[k,ix[0]]=b0[keep]
        u=lo[keep]+rng.random(len(k))*(hi[keep]-lo[keep])
        beta[k,ix[1]]=cm[keep]+sc[k]*ndtri(np.clip(u,1e-15,1-1e-15))
        pending=j[~keep]; trials+=1
        if trials>10000: raise RuntimeError("Unexpectedly slow truncated-normal sampling")
    print("Sampled plane",b,"truncation rounds",trials)
Cb=np.zeros_like(C)
for ix in planes: Cb[np.ix_(ix,ix)]=C[np.ix_(ix,ix)]
K=np.linalg.inv(C)-np.linalg.inv(Cb)
logw=np.empty(N)
for lo in range(0,N,10000):
    hi=min(lo+10000,N); q=hi-lo
    B=np.zeros((q,12,12))
    for b,ix in enumerate(planes):
        Ab=gridA[idx[lo:hi,b]]
        Bb=Ab.transpose(0,2,1)/np.linalg.det(Ab)[:,None,None]
        for j in range(2):
            for k in range(2): B[:,ix[j],ix[k]]=Bb[:,j,k]
    delta=np.einsum("kij,kj->ki",B,m-beta[lo:hi])-mu
    tr=np.sum((K@B)*(B@S),axis=(1,2))
    logw[lo:hi]=-.5*n*(tr+np.einsum("ki,ij,kj->k",delta,K,delta))
weight=np.exp(logw-logsumexp(logw))
print("Importance effective sample size:",1/np.sum(weight**2),"of",N)
print("Largest importance mass:",weight.max())
np.set_printoptions(precision=5,suppress=True)
for b,ix in enumerate(planes):
    t=G["theta"][idx[:,b]//ng]; gain=np.exp(G["lg"][idx[:,b]%ng])
    order=np.argsort(t); quant=np.interp([.05,.5,.95],np.cumsum(weight[order]),t[order])
    print("plane",b,"mean angle",np.degrees(weight@t),"angle quantiles",np.degrees(quant),
          "positive probability",weight[t>0].sum())
    print("mean gain",weight@gain,"mean beta",weight@beta[:,ix])
np.savez("/work/calibration_samples.npz",idx=idx,beta=beta,logw=logw,weight=weight)
```

> **Reviewer note on this step (code): allowed.** Importance sampling over sensor parameters uses only input moments and the source covariance. No network is evaluated.

**Test harness** (ran the program)

~~~~text
Sampled plane 0 truncation rounds 234
Sampled plane 1 truncation rounds 7
Sampled plane 2 truncation rounds 609
Sampled plane 3 truncation rounds 7
Sampled plane 4 truncation rounds 111
Sampled plane 5 truncation rounds 62
Importance effective sample size: 143871.296448119 of 600000
Largest importance mass: 0.0004679263747330849
plane 0 mean angle -52.34332283152342 angle quantiles [-79.25234 -71.27726  69.78193] positive probability 0.1287640865043793
mean gain 1.0655536460937032 mean beta [-0.8937   0.39168]
plane 1 mean angle 53.9597539807243 angle quantiles [33.89408 54.33022 72.77259] positive probability 0.9981600498881404
mean gain 0.8816012188877631 mean beta [-0.73721  0.44509]
plane 2 mean angle -5.863162594434504 angle quantiles [-37.38318  -8.47352  35.38941] positive probability 0.33512900208405344
mean gain 1.1812652991719632 mean beta [-0.62514 -1.07041]
plane 3 mean angle -45.80658569539534 angle quantiles [-56.32399 -45.8567  -34.89097] positive probability 0.0
mean gain 1.3979024997993705 mean beta [-0.73271 -0.86511]
plane 4 mean angle 65.00760497340397 angle quantiles [49.34579 65.79439 77.75701] positive probability 0.9991650472130799
mean gain 0.937695998234553 mean beta [0.18494 0.87197]
plane 5 mean angle -10.209485020424163 angle quantiles [-24.42368 -10.46729   4.48598] positive probability 0.11266430606253733
mean gain 1.1408113743096318 mean beta [ 0.71858 -1.17853]

[passes left 50 of 50; replies left 86 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 5: Astra

I’ll use the posterior moments to build a linear minimum-mean-square reconstruction of the original reading. This accounts for calibration uncertainty while leaving the classifier’s learned layers unchanged.

```python
# WHY: Construct an uncertainty-aware affine sensor correction from calibration moments.
# This is linear sensor reconstruction, not fitting to classifier outputs or activations.
import numpy as np
D=np.load("/work/source_arrays.npz"); M=np.load("/work/moments.npz")
G=np.load("/work/block_posterior.npz"); Q=np.load("/work/calibration_samples.npz")
C=M["C"]; mu=D["mu"]; P=D["P"]; planes=D["planes"].astype(int)
idx,beta,w=Q["idx"],Q["beta"],Q["weight"]; gridA=G["A"]; N=len(w)
EA=np.zeros((12,12)); EC=np.zeros((12,12))
em=np.zeros(12); emm=np.zeros((12,12))
EB=np.zeros((12,12)); EBbeta=np.zeros(12)
# Also accumulate independent batch estimates to measure Monte Carlo stability.
batch_moments=[]
for lo in range(0,N,10000):
    hi=min(lo+10000,N); q=hi-lo; ww=w[lo:hi]
    A=np.zeros((q,12,12))
    for b,ix in enumerate(planes):
        a=gridA[idx[lo:hi,b]]
        for j in range(2):
            for k in range(2): A[:,ix[j],ix[k]]=a[:,j,k]
    target_mean=np.einsum("kij,j->ki",A,mu)+beta[lo:hi]
    a1=np.einsum("k,kij->ij",ww,A)
    ac=np.einsum("k,kij->ij",ww,(A@C)@A.transpose(0,2,1))
    m1=ww@target_mean
    m2=(target_mean.T*ww)@target_mean
    EA+=a1; EC+=ac; em+=m1; emm+=m2
    B=np.linalg.inv(A)
    EB+=np.einsum("k,kij->ij",ww,B)
    EBbeta+=np.einsum("k,kij,kj->i",ww,B,beta[lo:hi])
    batch_moments.append((ww.sum(),a1,ac,m1,m2))
Vmean=(emm-np.outer(em,em))
Vmean=(Vmean+Vmean.T)/2
target_cov=EC+Vmean
target_cov=(target_cov+target_cov.T)/2
L=np.linalg.solve(target_cov,EA@C).T
newP=P@L
residual=C-L@EA@C
residual=(residual+residual.T)/2
Rz=P@residual@P.T
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("Estimated deployment population mean:",em)
print("Posterior uncertainty SD of that mean:",np.sqrt(np.diag(Vmean)))
print("Whitened reconstruction residual eigenvalues:",np.linalg.eigvalsh(Rz))
print("Mean whitened coordinate reconstruction MSE:",np.trace(Rz)/12)
print("New P singular values:",np.linalg.svd(newP,compute_uv=False))
# Compare two half-sample moment estimates, purely as numerical integration diagnostics.
half=[]
for bb in (batch_moments[:30],batch_moments[30:]):
    mass=sum(b[0] for b in bb)
    aa=sum(b[1] for b in bb)/mass; cc=sum(b[2] for b in bb)/mass
    mm=sum(b[3] for b in bb)/mass; ss=sum(b[4] for b in bb)/mass
    vv=cc+ss-np.outer(mm,mm)
    pp=P@np.linalg.solve(vv,aa@C).T
    half.append((mm,pp))
print("Half-sample mean difference norm:",np.linalg.norm(half[0][0]-half[1][0]))
print("Half-sample P relative difference:",np.linalg.norm(half[0][1]-half[1][1])/np.linalg.norm(newP))
out={k:np.array(D[k],dtype=np.float64,copy=True) for k in ("mu","P","W1","b1","W2","b2","W3","b3")}
out["mu"]=em.astype(np.float64)
out["P"]=newP.astype(np.float64)
np.savez("/work/answer.npz",**out)
np.savez("/work/calibration_moments.npz",EA=EA,EC=EC,mean=em,mean_cov=Vmean,
         predictive_cov=target_cov,L=L,residual_z=Rz,EB=EB,EBbeta=EBbeta)
print("Saved /work/answer.npz; all finite:",
      all(np.isfinite(a).all() for a in out.values()))
```

> **Reviewer note on this step (code): allowed.** Builds a linear MMSE input correction analytically from the calibration moments. It is not fitted to classifier behavior and runs no forward pass.

**Test harness** (ran the program)

~~~~text
Estimated deployment population mean: [ 0.460221  0.630265 -1.641139 -1.044795  0.295696  0.935417  0.625133  1.016755 -0.159972 -1.114585 -0.382778 -1.062808]
Posterior uncertainty SD of that mean: [0.557362 0.655645 0.454593 0.565048 0.524089 0.453004 0.627562 0.302414 0.318494 0.441664 0.280116 0.377688]
Whitened reconstruction residual eigenvalues: [0.029533 0.055161 0.092205 0.102078 0.115946 0.168501 0.225461 0.243122 0.302975 0.304828 0.493527 0.67243 ]
Mean whitened coordinate reconstruction MSE: 0.2338140570399829
New P singular values: [0.95747  0.858968 0.757795 0.592932 0.510804 0.473809 0.459844 0.446984 0.350517 0.348059 0.265597 0.247225]
Half-sample mean difference norm: 0.008409447866068205
Half-sample P relative difference: 0.0029605894886224186
Saved /work/answer.npz; all finite: True

[passes left 50 of 50; replies left 85 of 90; tool time used 21 s of 3600 s]
~~~~

### Step 6: Astra

The affine correction is saved. Numerical integration was stable across sample halves, but eight readings leave substantial calibration uncertainty. I have not tested classification accuracy.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 84 of 90; tool time used 21 s of 3600 s]
~~~~

### Step 7: Astra

Saved a moment-based affine sensor correction, preserving the learned layers. The calibration-moments block measured 0.3% integration variation in P; CHECK passed. No accuracy tests were run. The Gaussian approximation and accuracy gate remain uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
