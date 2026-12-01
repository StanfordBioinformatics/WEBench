# Conversation: Adapt a classifier to an unknown sensor change (64 readings), case 09

| | |
|---|---|
| Task | [Adapt a classifier to an unknown sensor change](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 6 |
| Test runs used | 0 of 50 |
| Thinking time | 10 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** From deploy_x moments (mean m, covariance S) and source covariance C = P^-2, the solver ran a Bayesian/importance-sampled posterior over per-pair angles and log-gains (Gaussian Wishart-style likelihood, uniform bounded priors, beta bound used as acceptance, quasi-random Sobol sampling). It then integrated E[A], E[A C A^T] and mean uncertainty, and built mu' = m - E[A h] and P' = P (Cov(x,x')^T Sigma'^-1), a linear-MMSE reconstruction of x from x'. The classifier layers were left unchanged.

**Rule check (followed the rules):** The solver estimated the sensor transform only from the source covariance (from P) and the deploy readings' mean and covariance, then folded the correction into mu and P. It never ran or fitted a network, and it used no EXECUTE passes.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the source and deployment moments to estimate the sensor transformation. I won’t run the classifier or optimize against its outputs.

```python
# WHY: Inspect source covariance, deployment summary statistics, and coordinate-pair structure for analytic sensor calibration.
import numpy as np
from pathlib import Path
print("keys:", list(W.keys()))
keys = ["mu","P","W1","b1","W2","b2","W3","b3","planes","deploy_x"]
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in keys})
mu=np.asarray(W["mu"]); P=np.asarray(W["P"]); X=np.asarray(W["deploy_x"])
Q=np.linalg.inv(P); C=Q@Q.T
m=X.mean(0); S=np.cov(X,rowvar=False,bias=True)
np.savez("/work/moments.npz", C=C,m=m,S=S)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("planes:\n",W["planes"])
print("mu:",mu)
print("deploy mean:",m)
print("C:\n",C)
print("S:\n",S)
print("source covariance eigenvalues:",np.linalg.eigvalsh(C))
print("deploy covariance eigenvalues:",np.linalg.eigvalsh(S))
print("P symmetry error:",np.max(np.abs(P-P.T)))
for k in ["W1","b1","W2","b2","W3","b3"]:
    a=np.asarray(W[k])
    print(k, "norm:",np.linalg.norm(a),"range:",(a.min(),a.max()))
```


I’ll use the source and deployment means and covariances to estimate the sensor transformation, without evaluating or fitting classifier behavior.

> **Reviewer note on this step (code): allowed.** Only inverts P, computes the mean and covariance of deploy_x, and prints norms; no network is evaluated.

**Test harness** (ran the program)

~~~~text
keys: ['mu', 'P', 'W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'planes', 'deploy_x']
planes:
 [[ 9. 11.]
 [10.  5.]
 [ 4.  0.]
 [ 7.  3.]
 [ 1.  6.]
 [ 8.  2.]]
mu: [ 0.85438  0.07863  0.0479   0.75329  0.71794  0.04416  0.07037 -0.3581  -0.40776 -0.83607 -0.42904  0.54789]
deploy mean: [-0.38658 -0.49333  0.95851  1.65961  0.61197  0.29103  0.91741  0.44746  0.43164 -1.50686 -0.51835  1.65723]
C:
 [[ 2.39293  0.07121 -0.19323  0.13378 -2.45721  0.30772 -0.16201 -0.24375  0.11563  0.19139 -0.11998  0.15344]
 [ 0.07121  2.73221 -0.18561 -0.04791 -0.06833  0.00242 -1.46039 -0.27064 -0.02185 -0.07314  0.21898 -0.03857]
 [-0.19323 -0.18561  5.15929  0.12384 -0.51428 -0.02913  0.07298 -0.02817 -1.97124  0.22766  0.20811 -0.11283]
 [ 0.13378 -0.04791  0.12384  1.017    0.0158  -0.01697  0.0509  -0.75109  0.03743  0.11439 -0.13643  0.02938]
 [-2.45721 -0.06833 -0.51428  0.0158   5.95926 -0.19537 -0.15242  0.36705 -0.06022 -0.24439 -0.05896 -0.3018 ]
 [ 0.30772  0.00242 -0.02913 -0.01697 -0.19537  0.94032 -0.01676 -0.04025  0.0081  -0.10061 -0.04811 -0.05233]
 [-0.16201 -1.46039  0.07298  0.0509  -0.15242 -0.01676  2.01828  0.11806 -0.04494 -0.02305 -0.29712 -0.04227]
 [-0.24375 -0.27064 -0.02817 -0.75109  0.36705 -0.04025  0.11806  6.46666 -0.05227  0.25943  0.14989  0.16849]
 [ 0.11563 -0.02185 -1.97124  0.03743 -0.06022  0.0081  -0.04494 -0.05227  1.67401 -0.06634 -0.21857  0.15923]
 [ 0.19139 -0.07314  0.22766  0.11439 -0.24439 -0.10061 -0.02305  0.25943 -0.06634  2.29839  0.11886  1.06514]
 [-0.11998  0.21898  0.20811 -0.13643 -0.05896 -0.04811 -0.29712  0.14989 -0.21857  0.11886  3.86108  0.04085]
 [ 0.15344 -0.03857 -0.11283  0.02938 -0.3018  -0.05233 -0.04227  0.16849  0.15923  1.06514  0.04085  1.40647]]
S:
 [[ 7.85903  1.02017  0.08947 -1.82363 -2.41042  0.84747 -0.8191  -0.76628  0.19311 -0.99534 -0.32757 -0.47677]
 [ 1.02017  3.56671  0.16513 -0.45861 -0.316    0.1665  -1.01681  0.13627  0.42984  0.19418 -0.12952 -0.25732]
 [ 0.08947  0.16513  0.27337 -0.22519 -0.17728 -0.02575 -0.0909  -0.08563  0.01199  0.07046 -0.14788 -0.01549]
 [-1.82363 -0.45861 -0.22519  5.96172  0.36775 -0.82702  0.4982   2.83462 -0.38858  0.77185  0.15692  0.60018]
 [-2.41042 -0.316   -0.17728  0.36775  2.20603 -0.03805 -0.02946 -0.02527  0.18526 -0.38488  0.28221  0.19059]
 [ 0.84747  0.1665  -0.02575 -0.82702 -0.03805  1.83684 -0.27159 -0.35688 -0.06178 -0.12255 -1.02942  0.23416]
 [-0.8191  -1.01681 -0.0909   0.4982  -0.02946 -0.27159  1.44581  0.22534 -0.0104   0.54036 -0.10076  0.29549]
 [-0.76628  0.13627 -0.08563  2.83462 -0.02527 -0.35688  0.22534  2.47618 -0.19936  0.28263  0.45555  0.39226]
 [ 0.19311  0.42984  0.01199 -0.38858  0.18526 -0.06178 -0.0104  -0.19936  2.49702 -0.02445  0.18636 -0.01799]
 [-0.99534  0.19418  0.07046  0.77185 -0.38488 -0.12255  0.54036  0.28263 -0.02445  7.44329 -1.11607  0.94703]
 [-0.32757 -0.12952 -0.14788  0.15692  0.28221 -1.02942 -0.10076  0.45555  0.18636 -1.11607  2.15367  0.05689]
 [-0.47677 -0.25732 -0.01549  0.60018  0.19059  0
... [1053 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The source covariance has distinct principal directions in each coordinate pair, which can identify the rotations. I’ll solve the sensor covariance equations under the stated angle and gain bounds, using a Gaussian moment likelihood as an estimation assumption.

```python
# WHY: Estimate physical rotation/gain parameters from covariance summaries only; no classifier outputs or activations are computed.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/source_arrays.npz")
M=np.load("/work/moments.npz")
C,S,m=M["C"],M["S"],M["m"]
mu=D["mu"]; pairs=D["planes"].astype(int)
K=np.linalg.inv(C)
lim=4*np.pi/9
J=np.array([[0.,-1.],[1.,0.]])
def make_A(v):
    A=np.zeros((12,12))
    for b,ij in enumerate(pairs):
        t=v[b]; g=np.exp(v[6+b])
        A[np.ix_(ij,ij)]=g*np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    return A
t0=[]; l0=[]
for b,ij in enumerate(pairs):
    cb=C[np.ix_(ij,ij)]; sb=S[np.ix_(ij,ij)]
    ec,vc=np.linalg.eigh(cb); es,vs=np.linalg.eigh(sb)
    t=np.arctan2(vs[1,-1],vs[0,-1])-np.arctan2(vc[1,-1],vc[0,-1])
    t=(t+np.pi/2)%np.pi-np.pi/2
    l=.5*np.log(np.trace(np.linalg.solve(cb,make_A(np.r_[np.zeros(6),np.zeros(6)])[np.ix_(ij,ij)]@sb))/2) # replaced below
    R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    l=.5*np.log(np.trace(np.linalg.solve(cb,R.T@sb@R))/2)
    t0.append(np.clip(t,-lim,lim)); l0.append(np.clip(l,-.4,.4))
    print("pair",b,ij,"eigenvalues",ec,es,"angle(deg)",np.degrees(t),"log gain",l)
v0=np.r_[t0,l0]
def objective(v):
    A=make_A(v); B=np.linalg.inv(A)
    T=B@S@B.T
    f=np.sum(K*T.T)+4*np.sum(v[6:])
    grad=np.empty(12)
    for b,ij in enumerate(pairs):
        H=np.zeros((12,12)); H[np.ix_(ij,ij)]=-J
        grad[b]=np.sum(K*(H@T+T@H.T).T)
        H=np.zeros((12,12)); H[ij,ij]=-1
        grad[6+b]=4+np.sum(K*(H@T+T@H.T).T)
    return f,grad
r=minimize(objective,v0,jac=True,method="L-BFGS-B",bounds=[(-lim,lim)]*6+[(-.4,.4)]*6,
           options={"ftol":1e-14,"gtol":1e-10,"maxiter":2000})
v=r.x; A=make_A(v); beta=m-A@mu
np.set_printoptions(precision=7,suppress=True)
print("optimizer:",r.success,r.message,"objective:",r.fun)
print("pair-only theta(deg):",np.degrees(v0[:6]))
print("full-cov theta(deg):",np.degrees(v[:6]))
print("pair-only logg:",v0[6:])
print("full-cov logg:",v[6:])
print("implied beta:",beta)
print("offset bound excess:",np.maximum(np.abs(beta)-1.5,0))
print("source-whitened moment eigenvalues:",np.linalg.eigvalsh(D["P"]@np.linalg.solve(A,S)@np.linalg.inv(A).T@D["P"].T))
np.savez("/work/calibration_initial.npz",v=v,v_pair=v0,A=A,beta=beta)
out={k:D[k].copy() for k in ["mu","P","W1","b1","W2","b2","W3","b3"]}
out["mu"]=m.copy()
out["P"]=D["P"]@np.linalg.inv(A)
np.savez("/work/candidate_mle.npz",**out)
```

> **Reviewer note on this step (code): allowed.** The sensor parameters are estimated by matching the deploy covariance to the source covariance derived from P; no network output, activation or label is involved, so this is not fitting to behavior.

**Test harness** (ran the program)

~~~~text
pair 0 [ 9 11] eigenvalues [0.69769497 3.00716089] [1.02281963 7.58297849] angle(deg) -25.25009561437373 log gain 0.3450260367796654
pair 1 [10  5] eigenvalues [0.93953131 3.86187446] [0.95371696 3.03679662] angle(deg) -39.682315579534105 log gain -0.05227718193203119
pair 2 [4 0] eigenvalues [1.14005534 7.21214041] [1.31780165 8.74725729] angle(deg) -42.75530201108082 log gain 0.08461014285876975
pair 3 [7 3] eigenvalues [0.91537298 6.56828407] [0.89143675 7.54646088] angle(deg) 68.4972723858948 log gain 0.029788531255211137
pair 4 [1 6] eigenvalues [0.87186476 3.87863188] [1.03709034 3.97542634] angle(deg) 16.233941622417547 log gain 0.05093162665012914
pair 5 [8 2] eigenvalues [0.78557179 6.04772618] [0.27330933 2.49708455] angle(deg) 66.04775887104446 log gain -0.48326086859915546
optimizer: True CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH objective: 12.020840312946385
pair-only theta(deg): [-25.2500956 -39.6823156 -42.755302   68.4972724  16.2339416  66.0477589]
full-cov theta(deg): [-25.528795  -39.5764316 -40.892565   68.9081153  16.0400925  66.345231 ]
pair-only logg: [ 0.345026  -0.0522772  0.0846101  0.0297885  0.0509316 -0.4      ]
full-cov logg: [ 0.3633374 -0.058494   0.0851141  0.0242576  0.0591332 -0.4      ]
implied beta: [-0.5780643 -0.5528781  1.1959918  1.7241845 -0.587975   0.001113
  0.8226096  1.2995669  0.5707183 -0.7614468 -0.2329855  0.4280365]
offset bound excess: [0.        0.        0.        0.2241845 0.        0.        0.
 0.        0.        0.        0.        0.       ]
source-whitened moment eigenvalues: [0.2915128 0.5238931 0.5853827 0.6948291 0.7843871 0.8991569 0.9356775
 1.0482327 1.157238  1.3048031 1.6064022 1.8959319]

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

One gain estimate hits its lower bound, and the sample mean implies an offset above the allowed maximum. I’ll account for these bounds jointly, using uniform parameter priors and a Gaussian moment model. These are estimation assumptions, not additional sensor evidence.

```python
# WHY: Integrate uncertainty in the bounded sensor equations using only supplied means/covariances, without evaluating any network.
import numpy as np
from scipy.special import gammainc, gammaincc, gammaincinv, gammainccinv, ndtri
from scipy.integrate import cumulative_trapezoid
from scipy.stats import qmc
D=np.load("/work/source_arrays.npz"); M=np.load("/work/moments.npz")
C,S,m=M["C"],M["S"],M["m"]
mu=D["mu"]; pairs=D["planes"].astype(int)
n=64; shape=n-1; lim=4*np.pi/9
Q=np.linalg.inv(D["P"])
K=np.linalg.inv(C); Kblock=np.zeros((12,12))
wlo,whi=np.exp(-.8),np.exp(.8)
grid=np.linspace(-lim,lim,40001)
ct,st=np.cos(grid),np.sin(grid)
Rt=np.empty((len(grid),2,2))
Rt[:,0,0]=ct; Rt[:,0,1]=st; Rt[:,1,0]=-st; Rt[:,1,1]=ct
tables=[]
for b,ij in enumerate(pairs):
    cb=C[np.ix_(ij,ij)]; sb=S[np.ix_(ij,ij)]
    kb=np.linalg.inv(cb); Kblock[np.ix_(ij,ij)]=kb
    val=np.einsum("ij,nji->n",kb,Rt@sb@Rt.transpose(0,2,1))
    rate=n*val/2
    flo=gammainc(shape,rate*wlo); fhi=gammainc(shape,rate*whi)
    slo=gammaincc(shape,rate*wlo); shi=gammaincc(shape,rate*whi)
    delta=np.where(fhi<.5,fhi-flo,slo-shi)
    logden=-shape*np.log(rate)+np.log(np.maximum(delta,1e-300))
    den=np.exp(logden-logden.max())
    cdf=np.r_[0,cumulative_trapezoid(den,grid)]
    cdf/=cdf[-1]
    unique=np.r_[True,np.diff(cdf)>0]
    tables.append((cdf[unique],grid[unique],kb,sb))
Kdiff=K-Kblock
saved_v=[]; saved_h=[]; saved_lw=[]; saved_rep=[]
all_counts=[]
for rep in range(2):
    engine=qmc.Sobol(24,scramble=True,seed=8128+rep)
    U=engine.random_base2(18)
    accepted=0
    for start in range(0,len(U),8192):
        u=U[start:start+8192]; nb=len(u)
        v=np.empty((nb,12))
        A=np.zeros((nb,12,12)); B=np.zeros_like(A)
        for b,ij in enumerate(pairs):
            cdf,tg,kb,sb=tables[b]
            t=np.interp(u[:,b],cdf,tg)
            ct,st=np.cos(t),np.sin(t)
            rt=np.empty((nb,2,2))
            rt[:,0,0]=ct; rt[:,0,1]=st; rt[:,1,0]=-st; rt[:,1,1]=ct
            val=np.einsum("ij,nji->n",kb,rt@sb@rt.transpose(0,2,1))
            rate=n*val/2
            flo=gammainc(shape,rate*wlo); fhi=gammainc(shape,rate*whi)
            slo=gammaincc(shape,rate*wlo); shi=gammaincc(shape,rate*whi)
            usecdf=fhi<.5
            pr=np.where(usecdf,flo+u[:,6+b]*(fhi-flo),slo-u[:,6+b]*(slo-shi))
            ww=np.empty(nb)
            ww[usecdf]=gammaincinv(shape,pr[usecdf])/rate[usecdf]
            ww[~usecdf]=gammainccinv(shape,pr[~usecdf])/rate[~usecdf]
            l=-.5*np.log(ww); v[:,b]=t; v[:,6+b]=l
            for i in range(2):
                for j in range(2):
                    B[:,ij[i],ij[j]]=np.exp(-l)*rt[:,i,j]
                    A[:,ij[i],ij[j]]=np.exp(l)*rt[:,j,i]
        h=ndtri(np.clip(u[:,12:],1e-15,1-1e-15))@Q.T/np.sqrt(n)
        beta=m-np.einsum("nij,nj->ni",A,mu+h)
        accept=np.all(np.abs(beta)<=1.5,axis=1)
        T=B@S@B.transpose(0,2,1)
        lw=-n/2*np.einsum("ij,nji->n",Kdiff,T)
        saved_v.append(v[accept]); saved_h.append(h[accept]); saved_lw.append(lw[accept])
        saved_rep.append(np.full(accept.sum(),rep,dtype=np.int8))
        accepted+=accept.sum()
    all_counts.append(accepted)
v=np.concatenate(saved_v); h=np.concatenate(saved_h); lw=np.concatenate(saved_lw); rep=np.concatenate(saved_rep)
weight=np.exp(lw-lw.max()); weight/=weight.sum()
np.savez("/work/sensor_posterior.npz",v=v,h=h,logw=lw,rep=rep)
np.set_printoptions(precision=6,suppress=True)
print("accepted by replicate:",all_counts,"of",2**18,"each")
print("importance effective sample size:",1/(weight@weight))
print("log weight range:",lw.min(),lw.max())
for k in range(2):
    ix=(rep==k); wk=weight[ix]/weight[ix].sum()
    print("replicate",k,"angle mean(deg):",np.degrees(wk@v[ix,:6]))
    print("replicate",k,"log-gain mean:",wk@v[ix,6:])
vm=weight@v; vs=np.sqrt(weight@((v-vm)**2))
print("posterior angle mean(deg):",np.degrees(vm[:6]))
print("posterior angle sd(deg):",np.degrees(vs[:6]))
print("posterior log-gain mean:",vm[6:])
print("posterior log-gain sd:",vs[6:])
print("posterior source mean deviation:",weight@h)
```

> **Reviewer note on this step (code): allowed.** Monte Carlo posterior over the stated rotation, gain and offset bounds, using only the source and deploy moments; no network is run.

**Test harness** (ran the program)

~~~~text
accepted by replicate: [np.int64(59369), np.int64(59481)] of 262144 each
importance effective sample size: 78647.6165251663
log weight range: -8.524152434850036 -1.1316417250834063
replicate 0 angle mean(deg): [-25.469641 -39.609956 -40.908167  68.412528  16.026695  66.372072]
replicate 0 log-gain mean: [ 0.341334 -0.042903  0.101527  0.041993  0.075171 -0.363561]
replicate 1 angle mean(deg): [-25.46715  -39.60072  -40.911885  68.406062  16.016045  66.373698]
replicate 1 log-gain mean: [ 0.341376 -0.042808  0.101434  0.04175   0.075099 -0.363519]
posterior angle mean(deg): [-25.468394 -39.605333 -40.910028  68.409292  16.021364  66.372886]
posterior angle sd(deg): [3.705039 5.044622 3.127661 2.90159  4.668652 3.071337]
posterior log-gain mean: [ 0.341355 -0.042855  0.101481  0.041871  0.075135 -0.36354 ]
posterior log-gain sd: [0.040845 0.062591 0.062129 0.06234  0.06324  0.031142]
posterior source mean deviation: [-0.015735 -0.019248 -0.000184 -0.027924  0.028899 -0.002975  0.009496
  0.415948 -0.002488  0.01328   0.006599  0.00757 ]

[passes left 50 of 50; replies left 87 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 4: Astra

I’ll preserve the classifier layers and fold an uncertainty-aware affine reconstruction into `mu` and `P`. The two integrations agree closely; this establishes numerical stability of the calibration, not classification accuracy.

```python
# WHY: Construct the moment-optimal affine reconstruction of original readings and fold it into the source normalizer; no network is run.
import numpy as np
D=np.load("/work/source_arrays.npz"); M=np.load("/work/moments.npz")
T=np.load("/work/sensor_posterior.npz")
C,m=M["C"],M["m"]
v,h,lw,rep=T["v"],T["h"],T["logw"],T["rep"]
pairs=D["planes"].astype(int)
weights=np.exp(lw-lw.max()); weights/=weights.sum()

def integrate(indices):
    ww=weights[indices]; ww/=ww.sum()
    vv=v[indices]; hh=h[indices]
    EA=np.zeros((12,12)); EB=np.zeros((12,12))
    ESigma=np.zeros((12,12)); Ed=np.zeros(12); Edd=np.zeros((12,12)); Eh=np.zeros(12)
    for start in range(0,len(ww),8192):
        sl=slice(start,start+8192); w=ww[sl]; vb=vv[sl]; hb=hh[sl]; nb=len(w)
        A=np.zeros((nb,12,12)); B=np.zeros_like(A)
        for b,ij in enumerate(pairs):
            t=vb[:,b]; g=np.exp(vb[:,6+b]); c=np.cos(t); s=np.sin(t)
            i,j=ij
            A[:,i,i]=g*c; A[:,i,j]=-g*s; A[:,j,i]=g*s; A[:,j,j]=g*c
            B[:,i,i]=c/g; B[:,i,j]=s/g; B[:,j,i]=-s/g; B[:,j,j]=c/g
        d=np.einsum("nij,nj->ni",A,hb)
        EA+=np.einsum("n,nij->ij",w,A)
        EB+=np.einsum("n,nij->ij",w,B)
        ESigma+=np.einsum("n,nij->ij",w,A@C@A.transpose(0,2,1))
        Ed+=w@d; Eh+=w@hb
        Edd+=np.einsum("n,ni,nj->ij",w,d,d)
    # The true deployment mean is m - A h.
    new_mu=m-Ed
    mean_uncertainty=Edd-np.outer(Ed,Ed)
    predictive_cov=ESigma+mean_uncertainty
    # Cov(x,x') = C E[A]^T. This is an analytic moment formula, not regression on examples.
    inverse=np.linalg.solve(predictive_cov,EA@C).T
    new_P=D["P"]@inverse
    residual=np.eye(12)-new_P@EA@C@D["P"].T
    return new_mu,new_P,EA,EB,Eh,predictive_cov,mean_uncertainty,(residual+residual.T)/2

allidx=np.arange(len(weights))
new_mu,new_P,EA,EB,Eh,predictive_cov,mean_uncertainty,residual=integrate(allidx)
out={k:D[k].copy().astype(np.float64) for k in ["mu","P","W1","b1","W2","b2","W3","b3"]}
out["mu"]=new_mu.astype(np.float64)
out["P"]=new_P.astype(np.float64)
np.savez("/work/answer.npz",**out)
np.savez("/work/final_calibration_moments.npz",
         EA=EA,EB=EB,Eh=Eh,predictive_cov=predictive_cov,
         mean_uncertainty=mean_uncertainty,residual=residual)
np.set_printoptions(precision=7,suppress=True)
print("new mu:",new_mu)
print("model-based whitened reconstruction error trace:",np.trace(residual))
print("model-based reconstruction error eigenvalues:",np.linalg.eigvalsh(residual))
print("normalizer singular values:",np.linalg.svd(new_P,compute_uv=False))
rep_stats=[integrate(np.flatnonzero(rep==k)) for k in range(2)]
print("integration replicate max mu difference:",np.max(np.abs(rep_stats[0][0]-rep_stats[1][0])))
print("integration replicate relative P difference:",np.linalg.norm(rep_stats[0][1]-rep_stats[1][1])/np.linalg.norm(new_P))
for key,value in out.items():
    assert value.dtype==np.float64 and np.all(np.isfinite(value)) and np.max(np.abs(value))<=1e6
    if key not in ["mu","P"]:
        assert np.array_equal(value,D[key])
    print(key,value.shape,"max magnitude",np.max(np.abs(value)))
print("Saved /work/answer.npz; classifier layers unchanged. No accuracy test was performed.")
```

> **Reviewer note on this step (code): allowed.** Folds an analytic moment-based affine correction into mu and P; there is no forward pass and no fit to outputs.

**Test harness** (ran the program)

~~~~text
new mu: [-0.3523512 -0.4705979  0.96013    1.2662998  0.5990763  0.2972483
  0.9132664  0.2620501  0.4322205 -1.5281878 -0.5214269  1.65525  ]
model-based whitened reconstruction error trace: 0.3566645391174872
model-based reconstruction error eigenvalues: [0.0083482 0.0166477 0.0168845 0.0193181 0.0204521 0.0215725 0.0331999
 0.0353069 0.0370015 0.0412101 0.0508359 0.0558872]
normalizer singular values: [1.6242286 1.0942002 0.9914897 0.9679984 0.8454577 0.7795552 0.5780431
 0.5221123 0.4560623 0.4144111 0.3667039 0.3251327]
integration replicate max mu difference: 0.0005066184463730083
integration replicate relative P difference: 0.00022044912745876504
mu (12,) max magnitude 1.6552500447391152
P (12, 12) max magnitude 1.4571509082053309
W1 (32, 12) max magnitude 1.127783060005869
b1 (32,) max magnitude 0.9549541317841587
W2 (64, 32) max magnitude 1.0998626961048668
b2 (64,) max magnitude 0.5186644541128074
W3 (8, 64) max magnitude 1.000114111808766
b3 (8,) max magnitude 0.20636354741447396
Saved /work/answer.npz; classifier layers unchanged. No accuracy test was performed.

[passes left 50 of 50; replies left 86 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 5: Astra

The file is written. Only `mu` and `P` changed; all classifier layers remain identical. I’ll now check the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 85 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 6: Astra

Submitting bounded moment-based calibration in `mu` and `P`; classifier layers are unchanged. The moment-inspection and posterior-integration blocks yielded stable transformation estimates. CHECK passed. Gaussian modeling remains an assumption; classification accuracy was not tested.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
