# Conversation: Adapt a classifier to an unknown sensor change (4 readings), case 12

| | |
|---|---|
| Task | [Adapt a classifier to an unknown sensor change](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 8 |
| Test runs used | 0 of 50 |
| Thinking time | 74 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**Rule check (followed the rules):** The solver built mu and P analytically from a sensor-parameter posterior computed only from the source covariance and statistics of the deploy readings. It never ran a network or used network outputs.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the source covariance and deployment summary statistics first. I won’t evaluate the network or fit to its predictions.

```python
# WHY: Inspect supplied weights and sensor summary statistics without evaluating any network.
import numpy as np, os
print("W type", type(W))
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "norm", np.linalg.norm(a))
mu=np.asarray(W["mu"]); P=np.asarray(W["P"]); D=np.asarray(W["deploy_x"])
C=np.linalg.inv(P)@np.linalg.inv(P).T
np.set_printoptions(precision=5,suppress=True, linewidth=170)
print("mu",mu)
print("planes",W["planes"])
print("C eigenvalues",np.linalg.eigvalsh(C))
print("C",C)
print("deploy mean",D.mean(0))
print("deploy centered singular values",np.linalg.svd(D-D.mean(0),compute_uv=False))
print("deploy_x",D)
np.savez("/work/source.npz",**{k:np.asarray(W[k]) for k in ["mu","P","W1","b1","W2","b2","W3","b3"]})
np.savez("/work/evidence.npz",planes=W["planes"],deploy_x=D,C=C)
```


I’ll inspect the source covariance and deployment summaries without evaluating the network or fitting to predictions.

```python
# WHY: Inspect supplied weights and sensor summary statistics without evaluating a network.
import numpy as np
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "norm", np.linalg.norm(a))
mu=np.asarray(W["mu"]); P=np.asarray(W["P"]); D=np.asarray(W["deploy_x"])
Q=np.linalg.inv(P)
C=Q@Q.T
np.set_printoptions(precision=5,suppress=True, linewidth=170)
print("mu",mu)
print("planes",W["planes"])
print("C eigenvalues",np.linalg.eigvalsh(C))
print("C",C)
print("deploy mean",D.mean(0))
print("deploy centered singular values",np.linalg.svd(D-D.mean(0),compute_uv=False))
print("deploy_x",D)
np.savez("/work/source.npz",**{k:np.asarray(W[k]) for k in ["mu","P","W1","b1","W2","b2","W3","b3"]})
np.savez("/work/evidence.npz",planes=W["planes"],deploy_x=D,C=C)
```

> **Reviewer note on this step (code): allowed.** Not run (two blocks in one reply); it only inspects weights and data statistics, with no network evaluation.

> **Reviewer note on this step (code): allowed.** Not run; it only inspects weights and data summaries.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the source covariance and deployment summaries without evaluating the network.

```python
# WHY: Inspect supplied weights and sensor summary statistics without evaluating a network.
import numpy as np
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "norm", np.linalg.norm(a))
mu=np.asarray(W["mu"]); P=np.asarray(W["P"]); D=np.asarray(W["deploy_x"])
Q=np.linalg.inv(P)
C=Q@Q.T
np.set_printoptions(precision=5,suppress=True, linewidth=170)
print("mu",mu)
print("planes",W["planes"])
print("C eigenvalues",np.linalg.eigvalsh(C))
print("C",C)
print("deploy mean",D.mean(0))
print("deploy centered singular values",np.linalg.svd(D-D.mean(0),compute_uv=False))
print("deploy_x",D)
np.savez("/work/source.npz",**{k:np.asarray(W[k]) for k in ["mu","P","W1","b1","W2","b2","W3","b3"]})
np.savez("/work/evidence.npz",planes=W["planes"],deploy_x=D,C=C)
```

> **Reviewer note on this step (code): allowed.** Covariance is recovered from P, and only summary statistics of the supplied readings are computed; no forward pass.

**Test harness** (ran the program)

~~~~text
keys ['mu', 'P', 'W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'planes', 'deploy_x']
mu (12,) range (np.float64(-0.9998091735016493), np.float64(0.9668179070682917)) norm 2.2533655927279552
P (12, 12) range (np.float64(-0.3746162906069678), np.float64(1.2504548145604069)) norm 3.139504143448794
W1 (32, 12) range (np.float64(-1.3201463809383462), np.float64(1.5248474569849348)) norm 7.874968154241578
b1 (32,) range (np.float64(-0.8717040939708413), np.float64(1.0238446660058285)) norm 2.5882898584757186
W2 (64, 32) range (np.float64(-1.057051428322178), np.float64(1.0617988301683217)) norm 16.28721964176304
b2 (64,) range (np.float64(-0.5368662782487059), np.float64(0.6073969478927598)) norm 2.1613970517012535
W3 (8, 64) range (np.float64(-1.13696524890671), np.float64(0.992450362213331)) norm 11.26429292534781
b3 (8,) range (np.float64(-0.2869053653123938), np.float64(0.23858879682515663)) norm 0.495187810638256
planes (6, 2) range (np.float64(0.0), np.float64(11.0)) norm 22.494443758403985
deploy_x (4, 12) range (np.float64(-3.4553427219908004), np.float64(5.114840588694014)) norm 13.912729050961241
mu [ 0.13767 -0.76158  0.96682 -0.21721  0.66104 -0.84739  0.60111 -0.19304 -0.21519 -0.99981 -0.35134  0.87964]
planes [[ 1.  9.]
 [ 6.  0.]
 [ 5. 11.]
 [ 8.  3.]
 [ 4. 10.]
 [ 2.  7.]]
C eigenvalues [0.51663 0.57163 0.68781 0.74829 0.89564 1.23501 2.65956 3.45014 4.07013 5.11663 5.56674 5.93954]
C [[ 4.29927 -0.10434 -0.09643  0.14784  0.03318  0.25026  1.59638  0.16129  0.21317  0.03345 -0.18037 -0.08693]
 [-0.10434  3.76484 -0.21454  0.05996 -0.04905  0.10779 -0.06184 -0.28623  0.1829   2.4944  -0.06029 -0.00534]
 [-0.09643 -0.21454  0.86625  0.02946  0.01124  0.05464  0.11875  0.61201  0.16748 -0.20206 -0.12856 -0.01935]
 [ 0.14784  0.05996  0.02946  1.09026 -0.03762 -0.12382  0.06648  0.00393  1.05343 -0.09192  0.06897 -0.07639]
 [ 0.03318 -0.04905  0.01124 -0.03762  0.67347  0.15165 -0.07879 -0.13188 -0.19263  0.03644 -0.04368 -0.13152]
 [ 0.25026  0.10779  0.05464 -0.12382  0.15165  3.23886  0.1975   0.02849  0.1035  -0.01175 -0.36645 -1.43709]
 [ 1.59638 -0.06184  0.11875  0.06648 -0.07879  0.1975   1.97874  0.19127 -0.14196 -0.09235 -0.07841  0.05249]
 [ 0.16129 -0.28623  0.61201  0.00393 -0.13188  0.02849  0.19127  3.42654  0.21384 -0.21438 -0.0493  -0.13977]
 [ 0.21317  0.1829   0.16748  1.05343 -0.19263  0.1035  -0.14196  0.21384  5.11958  0.02671  0.15942 -0.13466]
 [ 0.03345  2.4944  -0.20206 -0.09192  0.03644 -0.01175 -0.09235 -0.21438  0.02671  2.79368 -0.03611  0.00919]
 [-0.18037 -0.06029 -0.12856  0.06897 -0.04368 -0.36645 -0.07841 -0.0493   0.15942 -0.03611  2.81228  0.21922]
 [-0.08693 -0.00534 -0.01935 -0.07639 -0.13152 -1.43709  0.05249 -0.13977 -0.13466  0.00919  0.21922  1.39397]]
deploy mean [ 1.09082 -1.58479 -0.62862 -0.7556   1.5464   0.3584  -0.86712 -2.29683 -0.63039 -0.43532 -0.64463  0.47801]
deploy centered singular values [8.23398 6.79632 4.66833 0.     ]
deploy_x [[ 3.70536 -2.08629 -1.87764 -3.02483  1.64256 -2.3188   0.31
... [460 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The covariance is strongly anisotropic within the six pairs. I’ll use that structure to estimate sensor transformations from means and covariances, with Gaussian and bounded-uniform assumptions because four readings are insufficient for exact identification.

```python
# WHY: Examine pairwise sensor geometry and weight-only sensitivity before specifying statistical calibration.
import numpy as np
s=np.load("/work/source.npz"); e=np.load("/work/evidence.npz")
C=e["C"]; pairs=e["planes"].astype(int); D=e["deploy_x"]
m=D.mean(0); S=(D-m).T@(D-m)
np.set_printoptions(precision=5,suppress=True)
for b,ij in enumerate(pairs):
    cp=C[np.ix_(ij,ij)]; sp=S[np.ix_(ij,ij)]/3
    ev,uv=np.linalg.eigh(cp); dv,dw=np.linalg.eigh(sp)
    a=np.arctan2(uv[1,-1],uv[0,-1])
    ap=np.arctan2(dw[1,-1],dw[0,-1])
    diff=(ap-a+np.pi/2)%np.pi-np.pi/2
    print("pair",b,ij,"source eig",ev,"sample eig",dv,
          "axis angle difference degrees",diff*180/np.pi,
          "trace gain",np.sqrt(np.trace(sp)/np.trace(cp)),
          "source mean",s["mu"][ij],"deploy mean",m[ij])
print("W1 singular values",np.linalg.svd(s["W1"],compute_uv=False))
H=s["W1"]@s["P"]
print("raw-input first-layer column norms",np.linalg.norm(H,axis=0))
print("whitened first-layer column norms",np.linalg.norm(s["W1"],axis=0))
np.savez("/work/summaries.npz",mean=m,scatter=S,n=np.array(4))
```

> **Reviewer note on this step (code): allowed.** Eigen-analysis of the source covariance and deploy scatter, plus weight products only.

**Test harness** (ran the program)

~~~~text
pair 0 [1 9] source eig [0.73804 5.82049] sample eig [0.66031 4.17199] axis angle difference degrees 19.04447044368682 trace gain 0.8583680583300293 source mean [-0.76158 -0.99981] deploy mean [-1.58479 -0.43532]
pair 1 [6 0] source eig [1.16552 5.11249] sample eig [ 0.34763 10.45379] axis angle difference degrees 13.661855336094717 trace gain 1.3116844374022396 source mean [0.60111 0.13767] deploy mean [-0.86712  1.09082]
pair 2 [ 5 11] source eig [0.60875 4.02408] sample eig [ 1.08114 10.65553] axis angle difference degrees 27.43620306746572 trace gain 1.5916556231789167 source mean [-0.84739  0.87964] deploy mean [0.3584  0.47801]
pair 3 [8 3] source eig [0.83147 5.37837] sample eig [2.71639 5.68143] axis angle difference degrees -37.92364416863336 trace gain 1.1629017280456515 source mean [-0.21519 -0.21721] deploy mean [-0.63039 -0.7556 ]
pair 4 [ 4 10] source eig [0.67258 2.81317] sample eig [0.30756 7.97604] axis angle difference degrees -16.62982443764599 trace gain 1.5415634336533464 source mean [ 0.66104 -0.35134] deploy mean [ 1.5464  -0.64463]
pair 5 [2 7] source eig [0.72748 3.56531] sample eig [0.01566 1.19306] axis angle difference degrees -76.94796161564862 trace gain 0.5306314498565524 source mean [ 0.96682 -0.19304] deploy mean [-0.62862 -2.29683]
W1 singular values [3.43815 3.2412  2.97074 2.71044 2.59091 2.35255 1.81183 1.7043  1.38122
 1.19304 1.05236 0.80236]
raw-input first-layer column norms [1.39381 1.39276 1.69109 1.77395 1.3222  1.52074 1.57542 1.37971 1.31228
 1.47429 1.59417 1.7168 ]
whitened first-layer column norms [2.80439 2.49824 1.56873 1.81072 1.11199 2.46528 2.09515 2.58714 2.97974
 2.23913 2.62819 1.72415]

[passes left 50 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

I’ll integrate over the allowed rotations, gains, and offsets. This calculation uses only the sensor model and summary statistics—not classifier outputs.

```python
# WHY: Integrate a bounded sensor-parameter posterior using source and deployment means/covariances only.
import numpy as np
from scipy.special import ndtr, logsumexp
from numpy.polynomial.legendre import leggauss
s=np.load("/work/source.npz"); e=np.load("/work/evidence.npz"); d=np.load("/work/summaries.npz")
C=e["C"]; pairs=e["planes"].astype(int); mu=s["mu"]; m=d["mean"]; S=d["scatter"]; n=4
t,tw=leggauss(201); u,uw=leggauss(81); v,vw=leggauss(64)
theta=(4*np.pi/9)*t
lg=.4*u
T,U=np.meshgrid(theta,lg,indexing="ij")
T=T.ravel(); U=U.ravel()
qw=(tw[:,None]*uw[None,:]).ravel()
bx=1.5*v; bw=1.5*vw
c=np.cos(T); sn=np.sin(T); g=np.exp(U)
A=np.empty((len(T),2,2))
A[:,0,0]=g*c; A[:,0,1]=-g*sn; A[:,1,0]=g*sn; A[:,1,1]=g*c
B=np.transpose(A,(0,2,1))/g[:,None,None]**2
np.set_printoptions(precision=5,suppress=True)
for j,ij in enumerate(pairs):
    cp=C[np.ix_(ij,ij)]
    sp=S[np.ix_(ij,ij)]
    V=A@cp@np.transpose(A,(0,2,1))
    Q=np.linalg.inv(V)
    base=-2*(n-1)*U-.5*np.einsum("kij,ji->k",Q,sp)
    bc=m[ij]-np.einsum("kij,j->ki",A,mu[ij])
    sd1=np.sqrt(V[:,0,0]/n)
    k21=V[:,1,0]/V[:,0,0]
    sd2=np.sqrt((V[:,1,1]-V[:,1,0]**2/V[:,0,0])/n)
    cm=bc[:,1,None]+k21[:,None]*(bx[None,:]-bc[:,0,None])
    lo=(-1.5-cm)/sd2[:,None]; hi=(1.5-cm)/sd2[:,None]
    prob=np.where(lo>0,ndtr(-lo)-ndtr(-hi),ndtr(hi)-ndtr(lo))
    phi_lo=np.exp(-lo**2/2)/np.sqrt(2*np.pi)
    phi_hi=np.exp(-hi**2/2)/np.sqrt(2*np.pi)
    q1=np.exp(-.5*((bx[None,:]-bc[:,0,None])/sd1[:,None])**2)/(np.sqrt(2*np.pi)*sd1[:,None])*bw[None,:]
    mass=q1*prob
    Z=mass.sum(1)
    post=np.exp(base+np.log(np.maximum(Z,1e-300))+np.log(qw)-logsumexp(base+np.log(np.maximum(Z,1e-300))+np.log(qw)))
    eb=np.empty((len(T),2))
    eb[:,0]=(mass*bx[None,:]).sum(1)/Z
    raw1=cm*prob+sd2[:,None]*(phi_lo-phi_hi)
    raw2=(cm**2+sd2[:,None]**2)*prob+2*cm*sd2[:,None]*(phi_lo-phi_hi)+sd2[:,None]**2*(lo*phi_lo-hi*phi_hi)
    eb[:,1]=(q1*raw1).sum(1)/Z
    ebb=np.empty((len(T),2,2))
    ebb[:,0,0]=(mass*bx[None,:]**2).sum(1)/Z
    ebb[:,1,1]=(q1*raw2).sum(1)/Z
    ebb[:,0,1]=ebb[:,1,0]=(q1*raw1*bx[None,:]).sum(1)/Z
    tm=(post*T).sum(); ts=np.sqrt((post*(T-tm)**2).sum())
    um=(post*U).sum(); us=np.sqrt((post*(U-um)**2).sum())
    bm=post@eb
    bs=np.sqrt(np.einsum("k,kii->i",post,ebb)-bm**2)
    print("pair",j,"theta deg mean/sd",tm*180/np.pi,ts*180/np.pi,
          "loggain mean/sd",um,us,"beta mean",bm,"beta sd",bs,
          "P(theta>0)",post[T>0].sum())
    np.savez(f"/work/pair{j}.npz",theta=T,loggain=U,A=A,B=B,prob=post,
             beta_center=bc,V=V,beta1_nodes=bx,beta1_mass=mass/Z[:,None],
             beta_mean=eb,beta_second=ebb)
```

> **Reviewer note on this step (code): allowed.** A posterior over sensor parameters from source covariance and deploy statistics; no network output or activation is involved.

**Test harness** (ran the program)

~~~~text
pair 0 theta deg mean/sd 11.49656743769022 18.215211180407163 loggain mean/sd -0.026930594164640935 0.20442121138041697 beta mean [-0.81923  0.5703 ] beta sd [0.57173 0.58398] P(theta>0) 0.7688976998245388
pair 1 theta deg mean/sd 17.206386356161474 15.597658299221699 loggain mean/sd 0.054490576213300314 0.19498499453492737 beta mean [-0.98786  0.44366] beta sd [0.39789 0.72437] P(theta>0) 0.8759490487845182
pair 2 theta deg mean/sd 26.518095209522038 12.153437071206088 loggain mean/sd 0.20928266636333345 0.13780072559178555 beta mean [0.63469 0.00485] beta sd [0.65075 0.51256] P(theta>0) 0.9807249776221725
pair 3 theta deg mean/sd -28.529277447308246 30.58499675200979 loggain mean/sd 0.20961644380048844 0.1374730119033479 beta mean [-0.22095 -0.48853] beta sd [0.75188 0.60745] P(theta>0) 0.138011605206529
pair 4 theta deg mean/sd -15.520220669910936 14.257328965390967 loggain mean/sd 0.16213842914453064 0.1612544815087614 beta mean [ 0.75874 -0.09543] beta sd [0.46677 0.71486] P(theta>0) 0.11763618220741054
pair 5 theta deg mean/sd -57.85949864344525 18.251761738051737 loggain mean/sd -0.15007952445881076 0.18612423981604667 beta mean [-0.51851 -1.11427] beta sd [0.59743 0.34363] P(theta>0) 0.011975421785672999

[passes left 50 of 50; replies left 86 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 5: Astra

The pairwise calculation shows substantial calibration uncertainty, especially for offsets. I’ll include the source’s cross-pair correlations using importance integration and check its numerical stability.

```python
# WHY: Incorporate full source covariance into sensor-parameter integration using summary-statistic likelihood ratios.
import numpy as np
from scipy.special import ndtr, ndtri, logsumexp
from pathlib import Path
script = r'''
import numpy as np
from scipy.special import ndtr, ndtri
def draw(N, seed):
    rng=np.random.default_rng(seed)
    e=np.load("/work/evidence.npz"); s=np.load("/work/source.npz"); d=np.load("/work/summaries.npz")
    pairs=e["planes"].astype(int); order=pairs.ravel()
    C=e["C"][np.ix_(order,order)]; S=d["scatter"][np.ix_(order,order)]
    m=d["mean"][order].reshape(6,2); mu=s["mu"][order].reshape(6,2)
    DQ=np.linalg.inv(C)
    for j in range(6):
        DQ[2*j:2*j+2,2*j:2*j+2]-=np.linalg.inv(C[2*j:2*j+2,2*j:2*j+2])
    T=np.empty((N,6)); U=T.copy(); beta=np.empty((N,6,2)); B=np.empty((N,6,2,2))
    for j in range(6):
        tab=np.load(f"/work/pair{j}.npz")
        ix=rng.choice(len(tab["prob"]),size=N,p=tab["prob"])
        T[:,j]=tab["theta"][ix]; U[:,j]=tab["loggain"][ix]; B[:,j]=tab["B"][ix]
        cdf=np.cumsum(tab["beta1_mass"][ix],axis=1)
        k=(rng.random(N)[:,None]>cdf).sum(1).clip(0,cdf.shape[1]-1)
        beta[:,j,0]=tab["beta1_nodes"][k]
        bc=tab["beta_center"][ix]; V=tab["V"][ix]
        cm=bc[:,1]+V[:,1,0]/V[:,0,0]*(beta[:,j,0]-bc[:,0])
        sd=np.sqrt((V[:,1,1]-V[:,1,0]**2/V[:,0,0])/4)
        lo=(-1.5-cm)/sd; hi=(1.5-cm)/sd; q=rng.random(N)
        pos=lo>0
        z=np.empty(N)
        p=ndtr(lo[~pos])+q[~pos]*(ndtr(hi[~pos])-ndtr(lo[~pos]))
        z[~pos]=ndtri(np.clip(p,1e-300,1-1e-16))
        p=ndtr(-lo[pos])-q[pos]*(ndtr(-lo[pos])-ndtr(-hi[pos]))
        z[pos]=-ndtri(np.clip(p,1e-300,1-1e-16))
        beta[:,j,1]=cm+sd*z
    corr=np.zeros(N)
    for j in range(6):
        for k in range(j,6):
            sg=S[2*j:2*j+2,2*k:2*k+2]
            dg=DQ[2*j:2*j+2,2*k:2*k+2]
            r=np.einsum("nij,jk,nlk->nil",B[:,j],sg,B[:,k],optimize=True)
            corr+=(1 if j==k else 2)*np.einsum("ij,nij->n",dg,r)
    r=(np.einsum("nbij,nbj->nbi",B,m[None,:,:]-beta)-mu[None,:,:]).reshape(N,12)
    corr+=4*np.einsum("ni,ij,nj->n",r,DQ,r,optimize=True)
    return T,U,beta,-.5*corr
if __name__=="__main__":
    T,U,beta,lw=draw(300000,117031)
    w=np.exp(lw-lw.max()); w/=w.sum()
    print("importance ESS",1/(w@w),"max normalized weight",w.max())
    for j in range(6):
        tm=w@T[:,j]; ts=np.sqrt(w@(T[:,j]-tm)**2)
        um=w@U[:,j]; us=np.sqrt(w@(U[:,j]-um)**2)
        bm=np.einsum("n,ni->i",w,beta[:,j]); bs=np.sqrt(np.einsum("n,ni->i",w,(beta[:,j]-bm)**2))
        print("pair",j,"theta deg mean/sd",tm*180/np.pi,ts*180/np.pi,
              "loggain mean/sd",um,us,"beta mean",bm,"beta sd",bs)
    np.savez("/work/posterior_samples.npz",theta=T,loggain=U,beta=beta,logweight=lw)
'''
Path("/work/posterior.py").write_text(script)
exec(compile(script,"/work/posterior.py","exec"))
```

> **Reviewer note on this step (code): allowed.** Importance weighting by a likelihood built from data summaries only; no classifier behavior is used.

**Test harness** (ran the program)

~~~~text
importance ESS 129661.07295450631 max normalized weight 0.00012375338445974132
pair 0 theta deg mean/sd 15.757229660747656 18.030692781011595 loggain mean/sd -0.017857798253099466 0.2036909790420448 beta mean [-0.87718776  0.56834531] beta sd [0.53856001 0.59466687]
pair 1 theta deg mean/sd 15.08584846043527 15.352564485406191 loggain mean/sd 0.06448209162113763 0.19277997904844163 beta mean [-0.99353028  0.46368085] beta sd [0.39652718 0.72029651]
pair 2 theta deg mean/sd 30.32393680991933 11.63836938730356 loggain mean/sd 0.19059745401420256 0.1456473588455093 beta mean [0.65640245 0.05766126] beta sd [0.6365277  0.49969432]
pair 3 theta deg mean/sd -10.288770865199211 35.97885616242553 loggain mean/sd 0.2232519985055618 0.13027404941451595 beta mean [-0.23558161 -0.3804877 ] beta sd [0.75612002 0.63343716]
pair 4 theta deg mean/sd -12.712486129660865 13.58005596906656 loggain mean/sd 0.15621949022906928 0.1631652105244925 beta mean [0.65809013 0.02241501] beta sd [0.49204232 0.71879864]
pair 5 theta deg mean/sd -59.41403275664496 17.459316861937072 loggain mean/sd -0.1446543430309945 0.18801606976502627 beta mean [-0.48242015 -1.12985711] beta sd [0.60570242 0.33440401]

[passes left 50 of 50; replies left 85 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 6: Astra

I’ll convert the posterior into a linear minimum-mean-square-error calibration, then check the estimate with an independent integration batch. The classifier layers will remain unchanged.

```python
# WHY: Compute posterior sensor moments and an analytic affine calibration; verify Monte Carlo stability without network execution.
import sys, numpy as np
sys.path.insert(0,"/work")
from posterior import draw
s=np.load("/work/source.npz"); e=np.load("/work/evidence.npz")
p=np.load("/work/posterior_samples.npz")
T2,U2,b2,lw2=draw(300000,117032)
T=np.concatenate([p["theta"],T2]); U=np.concatenate([p["loggain"],U2])
beta=np.concatenate([p["beta"],b2]); lw=np.concatenate([p["logweight"],lw2])
np.savez("/work/posterior_samples.npz",theta=T,loggain=U,beta=beta,logweight=lw)
pairs=e["planes"].astype(int); order=pairs.ravel(); back=np.argsort(order)
C=e["C"][np.ix_(order,order)]; mu=s["mu"][order].reshape(6,2)
A=np.empty((len(T),6,2,2))
g=np.exp(U); co=g*np.cos(T); si=g*np.sin(T)
A[:,:,0,0]=co; A[:,:,0,1]=-si; A[:,:,1,0]=si; A[:,:,1,1]=co
def moments(sl):
    a=A[sl]; be=beta[sl]; l=lw[sl]
    w=np.exp(l-l.max()); w/=w.sum()
    ea=np.zeros((12,12)); ev=np.zeros((12,12))
    for j in range(6):
        ea[2*j:2*j+2,2*j:2*j+2]=np.einsum("n,nij->ij",w,a[:,j])
        for k in range(j,6):
            v=np.einsum("nij,jk,nlk->nil",a[:,j],C[2*j:2*j+2,2*k:2*k+2],a[:,k],optimize=True)
            block=np.einsum("n,nij->ij",w,v)
            ev[2*j:2*j+2,2*k:2*k+2]=block
            ev[2*k:2*k+2,2*j:2*j+2]=block.T
    center=(np.einsum("nbij,bj->nbi",a,mu)+be).reshape(-1,12)
    em=w@center
    dc=center-em
    vc=dc.T@(w[:,None]*dc)
    return ea[np.ix_(back,back)],em[back],(ev+vc)[np.ix_(back,back)],vc[np.ix_(back,back)]
r1=moments(slice(0,300000)); r2=moments(slice(300000,None)); ea,em,cv,vc=moments(slice(None))
P=s["P"]; C0=e["C"]
cross=P@C0@ea.T
L=np.linalg.solve(cv,cross.T).T
Q=np.eye(12)-L@cross.T
Q=(Q+Q.T)/2
L1=np.linalg.solve(r1[2],(P@C0@r1[0].T).T).T
L2=np.linalg.solve(r2[2],(P@C0@r2[0].T).T).T
np.set_printoptions(precision=6,suppress=True)
print("independent-batch max mean difference",np.max(np.abs(r1[1]-r2[1])))
print("independent-batch max calibration difference",np.max(np.abs(L1-L2)))
print("sensor predictive mean",em)
print("sensor mean posterior SD",np.sqrt(np.diag(vc)))
print("latent residual covariance eigenvalues",np.linalg.eigvalsh(Q))
print("latent residual trace",np.trace(Q))
print("first-layer linear preactivation residual variances",np.diag(s["W1"]@Q@s["W1"].T))
print("posterior angle quantiles, degrees")
w=np.exp(lw-lw.max()); w/=w.sum()
for j in range(6):
    ix=np.argsort(T[:,j]); cw=np.cumsum(w[ix])
    print(j,np.interp([.025,.25,.5,.75,.975],cw,T[ix,j])*180/np.pi)
np.savez("/work/calibration_moments.npz",mean_A=ea,mean_new=em,cov_new=cv,
         covariance_sensor_mean=vc,calibration=L,residual_covariance=Q)
answer={k:s[k].copy() for k in s.files}
answer["mu"]=em.astype(np.float64)
answer["P"]=L.astype(np.float64)
np.savez("/work/answer.npz",**answer)
print("Wrote /work/answer.npz; classifier layers unchanged.")
```

> **Reviewer note on this step (code): allowed.** An analytic affine calibration from posterior moments and the source covariance; no forward pass and no fit to network behavior.

**Test harness** (ran the program)

~~~~text
independent-batch max mean difference 0.0026224134374910335
independent-batch max calibration difference 0.001661095065703888
sensor predictive mean [ 0.768353 -1.324061 -0.205324 -0.554984  1.310678 -0.751816 -0.425816
 -1.91065  -0.497551 -0.540157 -0.539119  0.451821]
sensor mean posterior SD [0.686092 0.473657 0.611512 0.62028  0.465887 0.684096 0.41944  0.35384
 0.746626 0.62632  0.717933 0.529664]
latent residual covariance eigenvalues [0.094854 0.116795 0.122049 0.155218 0.177249 0.200997 0.324435 0.361084
 0.405104 0.46098  0.568432 0.778365]
latent residual trace 3.765560299544738
first-layer linear preactivation residual variances [0.525044 0.33248  0.349823 0.426823 0.378651 0.281134 0.336515 0.599185
 0.352177 0.349428 0.552817 0.410835 0.375254 0.549132 0.411113 0.444018
 0.286268 0.249023 0.437041 0.362631 0.475623 0.469909 0.519913 0.628884
 0.267934 0.33795  0.345437 0.540744 0.438021 0.55721  0.343708 0.388167]
posterior angle quantiles, degrees
0 [-23.353216   6.230079  17.323572  26.905227  48.721377]
1 [-14.880178   6.230079  14.880178  24.543281  45.701317]
2 [ 7.472762 23.353216 30.398387 38.277586 53.514833]
3 [-67.223341 -36.068855 -17.323572   8.713628  73.142477]
4 [-39.368129 -20.956346 -12.422316  -3.740472  14.880178]
5 [-79.256477 -72.096604 -63.641671 -51.634868 -13.652906]
Wrote /work/answer.npz; classifier layers unchanged.

[passes left 50 of 50; replies left 84 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 7: Astra

The two integration batches agree closely: maximum differences were 0.00263 in the sensor mean and 0.00167 in the calibration matrix. The candidate changes only `mu` and `P`. Accuracy remains untested, and the Gaussian modeling assumption is uncertain.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 83 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 8: Astra

The network uses posterior-moment affine calibration; classifier layers are unchanged. The calibration block showed stable numerical estimates, and CHECK passed. Four readings leave substantial uncertainty; no accuracy tests were run.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
