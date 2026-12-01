# Conversation: Adapt a classifier to an unknown sensor change (64 readings), case 07

| | |
|---|---|
| Task | [Adapt a classifier to an unknown sensor change](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 6 |
| Test runs used | 0 of 50 |
| Thinking time | 8 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** From the deploy sample mean/covariance and the source C=P^-2, it fit per-pair angle, log-gain and beta with a Gaussian moment likelihood (eigenvector init, then L-BFGS-B under the stated bounds). It then sampled the posterior over all 24 parameters with bounded HMC. The answer was a posterior-averaged linear inverse: mu'=E[A mu+beta] and P'=P (V^-1 Abar C)^T, where V is the predictive covariance; W1..b3 were left unchanged.

**Rule check (followed the rules):** The solver estimated the sensor rotation, gain and offset from the source normalization constants and deploy-data moments, then folded the inverse into mu and P. It ran no network outside EXECUTE (it used no EXECUTE passes) and did no fitting to network behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll use the supplied means and covariances to estimate the sensor transform, then fold its inverse into the network’s normalization. I won’t fit to network outputs.
```python
# WHY: Inspect supplied arrays and source/deployment summary statistics without running the network.
import numpy as np
from pathlib import Path
print("keys:", list(W.keys()))
mu=np.asarray(W["mu"]); P=np.asarray(W["P"]); X=np.asarray(W["deploy_x"])
Q=np.linalg.inv(P); C=Q@Q.T
m=X.mean(axis=0); S=(X-m).T@(X-m)/len(X)
np.set_printoptions(precision=5,suppress=True,linewidth=150)
print("planes:", W["planes"])
print("mu:",mu)
print("deploy mean:",m)
print("source covariance:\n",C)
print("source covariance eigenvalues:",np.linalg.eigvalsh(C))
print("deploy covariance eigenvalues:",np.linalg.eigvalsh(S))
print("source standard deviations:",np.sqrt(np.diag(C)))
print("deploy standard deviations:",np.sqrt(np.diag(S)))
print("P symmetry error:",np.max(np.abs(P-P.T)))
for k in ["W1","b1","W2","b2","W3","b3"]:
    v=W[k]; print(k, v.shape, "norm",np.linalg.norm(v),"minmax",v.min(),v.max())
np.savez("/work/source.npz", **{k:np.asarray(W[k]) for k in ["mu","P","W1","b1","W2","b2","W3","b3"]})
np.savez("/work/evidence.npz", X=X,C=C,mean=m,cov=S,planes=W["planes"])
```


The first block inspects only weights and data summary statistics; it does not run the classifier.

> **Reviewer note on this step (code): allowed.** Computes only weight-derived covariance and summary statistics of deploy_x; no network is run.

**Test harness** (ran the program)

~~~~text
keys: ['mu', 'P', 'W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'planes', 'deploy_x']
planes: [[ 8.  5.]
 [10.  7.]
 [ 9.  1.]
 [11.  0.]
 [ 6.  4.]
 [ 3.  2.]]
mu: [ 0.19532 -0.96165  0.91305 -0.46057 -0.20683 -0.12316  0.32945  0.76271 -0.77212 -0.97619 -0.9934   0.55425]
deploy mean: [-1.09672 -1.5437   1.45178  1.39242  1.14606  0.89327  0.61786 -0.21643 -1.42435 -1.88454 -2.52778  1.05723]
source covariance:
 [[ 3.64041  0.05024  0.10496  0.10765  0.04856 -0.14629 -0.10688  0.00933  0.04385 -0.04778  0.22336 -0.08002]
 [ 0.05024  6.10409  0.34284  0.25885  0.48051 -0.35673  0.05723  0.2588  -0.32283 -0.32552 -0.06823  0.30282]
 [ 0.10496  0.34284  5.70323  0.87318  0.12278 -0.14537  0.09144  0.15285 -0.09979 -0.08249 -0.62505 -0.08869]
 [ 0.10765  0.25885  0.87318  1.17648 -0.0643  -0.00926 -0.00463  0.11005  0.02023 -0.14141 -0.06811 -0.03211]
 [ 0.04856  0.48051  0.12278 -0.0643   5.13417 -0.37981  0.00031 -0.0159  -0.06226  0.05076  0.32973 -0.01485]
 [-0.14629 -0.35673 -0.14537 -0.00926 -0.37981  4.30757  0.00259  0.07512  2.45316 -0.01535  0.29534 -0.04601]
 [-0.10688  0.05723  0.09144 -0.00463  0.00031  0.00259  0.69539  0.00868 -0.0091  -0.14306  0.04411  0.05833]
 [ 0.00933  0.2588   0.15285  0.11005 -0.0159   0.07512  0.00868  1.52684  0.01177  0.07452 -1.83342 -0.03829]
 [ 0.04385 -0.32283 -0.09979  0.02023 -0.06226  2.45316 -0.0091   0.01177  2.62314 -0.07547  0.45362  0.03218]
 [-0.04778 -0.32552 -0.08249 -0.14141  0.05076 -0.01535 -0.14306  0.07452 -0.07547  0.91309 -0.15067 -0.05679]
 [ 0.22336 -0.06823 -0.62505 -0.06811  0.32973  0.29534  0.04411 -1.83342  0.45362 -0.15067  7.92744 -0.07289]
 [-0.08002  0.30282 -0.08869 -0.03211 -0.01485 -0.04601  0.05833 -0.03829  0.03218 -0.05679 -0.07289  0.79207]]
source covariance eigenvalues: [0.58645 0.72325 0.83974 0.89569 1.05966 1.107   3.63153 4.88181 5.46441 5.78938 6.84301 8.72197]
deploy covariance eigenvalues: [ 0.19899  0.41935  0.49581  0.75842  1.03133  1.53168  2.04213  2.89769  3.68987  5.98282 10.07285 14.12661]
source standard deviations: [1.90799 2.47065 2.38814 1.08466 2.26587 2.07547 0.8339  1.23565 1.61961 0.95556 2.81557 0.88998]
deploy standard deviations: [0.85473 1.58654 1.55311 3.38447 1.56986 1.61605 0.83523 1.29478 2.92612 1.1311  2.69575 1.25471]
P symmetry error: 1.1102230246251565e-16
W1 (32, 12) norm 8.213176488931945 minmax -1.1150310477669478 1.1636610413277075
b1 (32,) norm 2.628996426955259 minmax -0.9678812117695155 0.6978169056671046
W2 (64, 32) norm 16.71030092358553 minmax -1.028133263780932 0.9565381625329602
b2 (64,) norm 1.9950692437996065 minmax -0.4255670307509978 0.5425157971492512
W3 (8, 64) norm 11.410770717752023 minmax -1.1120703493141748 1.0445106225966336
b3 (8,) norm 0.4295406697801393 minmax -0.20546038813377668 0.27986937376563675

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The six source coordinate pairs have strong covariance anisotropy, which should make their rotations identifiable. Next I’ll estimate the bounded rotations, gains, and offsets from the deployment summary statistics.
```python
# WHY: Estimate the stated sensor transformation by moment likelihood, not by classifier behavior.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/evidence.npz"); N=np.load("/work/source.npz")
C=D["C"]; S=D["cov"]; m=D["mean"]; mu=N["mu"]
pairs=D["planes"].astype(int); n=len(D["X"])
K=np.linalg.inv(C); lim=4*np.pi/9
J=np.array([[0.,-1.],[1.,0.]])
def mat(t):
    A=np.zeros((12,12))
    for b,ix in enumerate(pairs):
        c,s=np.cos(t[b]),np.sin(t[b])
        A[np.ix_(ix,ix)]=np.exp(t[b+6])*np.array([[c,-s],[s,c]])
    return A
init=np.zeros(12)
for b,ix in enumerate(pairs):
    cb=C[np.ix_(ix,ix)]; sb=S[np.ix_(ix,ix)]
    ev,U=np.linalg.eigh(cb); fv,V=np.linalg.eigh(sb)
    theta=np.arctan2(V[1,-1],V[0,-1])-np.arctan2(U[1,-1],U[0,-1])
    theta=(theta+np.pi/2)%np.pi-np.pi/2
    theta=np.clip(theta,-lim,lim)
    c,s=np.cos(theta),np.sin(theta); R=np.array([[c,-s],[s,c]])
    lg=.5*np.log(np.trace(np.linalg.solve(cb,R.T@sb@R))/2)
    init[b]=theta; init[b+6]=np.clip(lg,-.4,.4)
    print("pair",b,ix,"eigenvalues",ev,"deploy",fv,
          "angle deg",theta*180/np.pi,"log gain",lg,
          "angle SE deg",np.sqrt(ev[0]*ev[1]/n)/(ev[1]-ev[0])*180/np.pi)
def obj(t):
    B=np.linalg.inv(mat(t))
    return n/2*(4*t[6:].sum()+np.trace(K@B@S@B.T))
bounds=[(-lim,lim)]*6+[(-.4,.4)]*6
res=minimize(obj,init,method="L-BFGS-B",bounds=bounds,
             options={"ftol":1e-13,"gtol":1e-7,"maxiter":1000})
A=mat(res.x); beta=m-A@mu
def joint(t):
    A=mat(t[:12]); B=np.linalg.inv(A)
    d=m-A@mu-t[12:]
    return n/2*(4*t[6:12].sum()+np.trace(K@B@(S+np.outer(d,d))@B.T))
res2=minimize(joint,np.r_[res.x,np.clip(beta,-1.5,1.5)],
              method="L-BFGS-B",bounds=bounds+[(-1.5,1.5)]*12,
              options={"ftol":1e-13,"gtol":1e-7,"maxiter":2000})
np.set_printoptions(precision=6,suppress=True)
print("independent pair init:",init)
print("cov fit:",res.success,res.fun,res.message)
print("angles (degrees)",res.x[:6]*180/np.pi)
print("log gains",res.x[6:])
print("unbounded beta",beta)
print("joint fit:",res2.success,res2.fun,res2.message)
print("joint angles (degrees)",res2.x[:6]*180/np.pi)
print("joint log gains",res2.x[6:12])
print("joint beta",res2.x[12:])
print("mean bound adjustments",mat(res2.x[:12])@mu+res2.x[12:]-m)
np.savez("/work/moment_fits.npz",init=init,covfit=res.x,jointfit=res2.x)
```

> **Reviewer note on this step (code): allowed.** Estimates the sensor transform by matching the weight-derived source covariance C=P^-2 and mu to the deploy mean and covariance; no network outputs, activations or labels are involved.

**Test harness** (ran the program)

~~~~text
pair 0 [8 5] eigenvalues [0.87164191 6.05906571] deploy [1.70174623 9.47206198] angle deg -34.463456636064855 log gain 0.282036224797723 angle SE deg 3.1728737936985665
pair 1 [10  7] eigenvalues [1.03886553 8.41540927] deploy [0.75832658 8.18521637] angle deg -5.681196299034961 log gain -0.08049455117153019 angle SE deg 2.8707608279945314
pair 2 [9 1] eigenvalues [0.89275669 6.12442307] deploy [0.68098932 3.11549035] angle deg -33.29557159102258 log gain -0.22647758572297183 angle SE deg 3.2010447881342046
pair 3 [11  0] eigenvalues [0.78982379 3.64265302] deploy [0.46436    1.84050021] angle deg -65.51566014128215 log gain -0.3020225372195539 angle SE deg 4.258247288931936
pair 4 [6 4] eigenvalues [0.6953878  5.13416891] deploy [0.51827925 2.64378795] angle deg 16.890227857422467 log gain -0.23091873971209037 angle SE deg 3.048719895597186
pair 5 [3 2] eigenvalues [1.01389236 5.86581751] deploy [ 2.053081   11.81371515] angle deg -68.39395779206983 log gain 0.3514178767203482 angle SE deg 3.5998031349585937
independent pair init: [-0.601501 -0.099156 -0.581117 -1.143464  0.29479  -1.1937    0.282036
 -0.080495 -0.226478 -0.302023 -0.230919  0.351418]
cov fit: True 354.3552055076119 CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH
angles (degrees) [-36.083242  -4.447664 -33.454608 -63.757886  16.2972   -69.053211]
log gains [ 0.276586 -0.06693  -0.22417  -0.31876  -0.250556  0.35223 ]
unbounded beta [-0.798079 -1.332571  0.375797  0.413848  1.228621  0.42488   0.326546
 -0.999664 -0.505886 -0.809968 -1.656811  0.751681]
joint fit: True 354.467342790909 CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH
joint angles (degrees) [-36.081613  -4.297403 -33.454654 -63.767441  16.298983 -69.046381]
joint log gains [ 0.276554 -0.061101 -0.22418  -0.318826 -0.250569  0.352271]
joint beta [-0.795519 -1.331922  0.370793  0.396329  1.233925  0.424251  0.325749
 -1.046955 -0.490946 -0.812441 -1.5       0.754288]
mean bound adjustments [ 0.002529  0.000652 -0.004844 -0.017607  0.005314 -0.00067  -0.000798
 -0.045013  0.014956 -0.002463  0.149657  0.002536]

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

One unconstrained offset estimate lies outside its allowed range, and several gains are near their bounds. I’ll account for sampling uncertainty and those bounds using a Gaussian moment model with uniform priors over the allowed parameters.
```python
# WHY: Quantify sensor-transform uncertainty using only supplied means, covariances, and parameter bounds.
import numpy as np
from scipy.optimize._numdiff import approx_derivative
import time
start=time.time()
D=np.load("/work/evidence.npz"); N=np.load("/work/source.npz")
fits=np.load("/work/moment_fits.npz")
C=D["C"]; S=D["cov"]; m=D["mean"]; mu=N["mu"]
pairs=D["planes"].astype(int); n=len(D["X"]); K=np.linalg.inv(C)
i,j=pairs[:,0],pairs[:,1]
lim=4*np.pi/9
lower=np.r_[np.full(6,-lim),np.full(6,-.4),np.full(12,-1.5)]
upper=-lower
def value_grad(q):
    q=np.atleast_2d(q); k=len(q)
    ec=np.exp(-q[:,6:12])*np.cos(q[:,:6])
    es=np.exp(-q[:,6:12])*np.sin(q[:,:6])
    B=np.zeros((k,12,12))
    B[:,i,i]=ec; B[:,i,j]=es; B[:,j,i]=-es; B[:,j,j]=ec
    v=m-q[:,12:]
    d=np.einsum("bij,bj->bi",B,v)-mu
    kd=d@K.T
    KBS=K@B@S
    val=n/2*(4*q[:,6:12].sum(axis=1)+
             np.einsum("bij,bij->b",KBS,B)+np.einsum("bi,bi->b",d,kd))
    G=n*(KBS+kd[:,:,None]*v[:,None,:])
    grad=np.empty_like(q)
    grad[:,:6]=-es*(G[:,i,i]+G[:,j,j])+ec*(G[:,i,j]-G[:,j,i])
    grad[:,6:12]=2*n-ec*(G[:,i,i]+G[:,j,j])-es*(G[:,i,j]-G[:,j,i])
    grad[:,12:]=-n*np.einsum("bij,bi->bj",B,kd)
    return val,grad
mapq=fits["jointfit"]
num=approx_derivative(lambda q:value_grad(q)[0],mapq,method="3-point").ravel()
ana=value_grad(mapq)[1][0]
print("likelihood gradient max absolute discrepancy:",np.max(np.abs(num-ana)))
A=np.zeros((12,12))
for b,ix in enumerate(pairs):
    c,s=np.cos(mapq[b]),np.sin(mapq[b])
    A[np.ix_(ix,ix)]=np.exp(mapq[b+6])*np.array([[c,-s],[s,c]])
angs=[]
for ix in pairs:
    ev=np.linalg.eigvalsh(C[np.ix_(ix,ix)])
    angs.append(np.sqrt(ev.prod()/n)/(ev[1]-ev[0]))
scale=np.r_[angs,np.full(6,1/np.sqrt(4*n)),np.sqrt(np.diag(A@C@A.T)/n)]
lo=lower/scale; hi=upper/scale
rng=np.random.default_rng(607413)
chains=8; burn=2000; steps=6000; thin=3
q=np.clip(mapq+rng.normal(size=(chains,24))*scale*.4,
          lower+1e-5,upper-1e-5)/scale
def vg(z):
    v,g=value_grad(z*scale)
    return v,g*scale
v,g=vg(q)
eps=.20
kept=[]; accept_total=np.zeros(chains); win=[]
for iteration in range(burn+steps):
    p=rng.normal(size=q.shape)
    pn=p.copy(); qn=q.copy(); gn=g.copy(); vn=v.copy()
    pn-=.5*eps*gn
    L=int(rng.integers(12,24))
    for l in range(L):
        raw=qn+eps*pn
        # Specular reflection preserves Hamiltonian dynamics at the hard bounds.
        width=hi-lo
        rr=np.mod(raw-lo,2*width)
        reflected=rr>width
        qn=lo+np.where(reflected,2*width-rr,rr)
        pn=np.where(reflected,-pn,pn)
        vn,gn=vg(qn)
        pn-=(.5 if l==L-1 else 1.)*eps*gn
    delta=v-vn+.5*np.sum(p*p-pn*pn,axis=1)
    ap=np.exp(np.minimum(delta,0.))
    accepted=rng.random(chains)<ap
    q[accepted]=qn[accepted]; v[accepted]=vn[accepted]; g[accepted]=gn[accepted]
    if iteration<burn:
        win.extend(ap.tolist())
        if (iteration+1)%100==0:
            rate=np.mean(win); win=[]
            eps*=np.exp(.25*(rate-.87))
            eps=float(np.clip(eps,.05,.5))
    else:
        accept_total+=accepted
        if (iteration-burn)%thin==0:
            kept.append((q*scale).copy())
samples=np.asarray(kept)  # draws, chains, parameters
flat=samples.reshape(-1,24)
half=np.concatenate([samples[:len(samples)//2],samples[len(samples)//2:]],axis=1)
T=len(half)
within=half.var(axis=0,ddof=1).mean(axis=0)
between=T*half.mean(axis=0).var(axis=0,ddof=1)
rhat=np.sqrt(((T-1)/T*within+between/T)/within)
np.set_printoptions(precision=6,suppress=True)
print("elapsed seconds:",time.time()-start)
print("final HMC step:",eps,"acceptance:",accept_total/steps)
print("maximum split Rhat:",rhat.max())
print("posterior angles degrees:",flat[:,:6].mean(axis=0)*180/np.pi)
print("angle SD degrees:",flat[:,:6].std(axis=0)*180/np.pi)
print("posterior log gains:",flat[:,6:12].mean(axis=0))
print("log gain SD:",flat[:,6:12].std(axis=0))
print("posterior beta:",flat[:,12:].mean(axis=0))
print("beta SD:",flat[:,12:].std(axis=0))
print("parameter posterior 5th and 95th percentiles:\n",np.quantile(flat,[.05,.95],axis=0))
np.savez("/work/sensor_posterior.npz",samples=samples,scale=scale,rhat=rhat,
         acceptance=accept_total/steps,step=eps)
```

> **Reviewer note on this step (code): allowed.** HMC sampling of the same moment likelihood, which uses only C, mu and the deploy mean and covariance; it does not compute network behavior.

**Test harness** (ran the program)

~~~~text
likelihood gradient max absolute discrepancy: 9.730911970497414e-09
elapsed seconds: 37.01458716392517
final HMC step: 0.20122316585873792 acceptance: [0.864    0.864333 0.870167 0.87     0.877667 0.872667 0.8685   0.871833]
maximum split Rhat: 1.0003419220722645
posterior angles degrees: [-36.053876  -4.061231 -33.076614 -63.738749  16.33593  -69.038902]
angle SD degrees: [3.395696 2.66882  3.538227 4.374711 3.381567 3.476672]
posterior log gains: [ 0.284983 -0.038627 -0.208288 -0.295434 -0.235407  0.336811]
log gain SD: [0.056458 0.062597 0.062001 0.056661 0.061672 0.0426  ]
posterior beta: [-0.787919 -1.23725   0.375566  0.395267  1.197983  0.425113  0.332279
 -1.114073 -0.460826 -0.761407 -1.277564  0.754401]
beta SD: [0.113859 0.174202 0.204797 0.421514 0.178096 0.206416 0.09834  0.15196
 0.391297 0.152398 0.182906 0.163322]
parameter posterior 5th and 95th percentiles:
 [[-0.726474 -0.148031 -0.678315 -1.239981  0.188627 -1.303824  0.188773
  -0.139389 -0.308927 -0.381531 -0.334928  0.256992 -0.975884 -1.470826
   0.032213 -0.311383  0.879689  0.088454  0.170343 -1.368053 -1.105557
  -0.999914 -1.48502   0.485882]
 [-0.532492  0.006012 -0.476272 -0.986433  0.382926 -1.104622  0.375416
   0.065486 -0.104198 -0.194852 -0.131447  0.393486 -0.602198 -0.914623
   0.70857   1.085669  1.458767  0.766405  0.493802 -0.865975  0.193646
  -0.500892 -0.923365  1.02245 ]]

[passes left 50 of 50; replies left 87 of 90; tool time used 42 s of 3600 s]
~~~~

### Step 4: Astra

The moment-model sampler converged well (maximum split R-hat 1.00035). I’ll use its posterior moments to build a linear inverse sensor correction, including uncertainty regularization, and leave the classifier layers unchanged.
```python
# WHY: Compose an analytic inverse-sensor correction with the source normalization; no network is run.
import numpy as np
D=np.load("/work/evidence.npz")
N=np.load("/work/source.npz")
H=np.load("/work/sensor_posterior.npz")
samples=H["samples"]
q=samples.reshape(-1,24)
pairs=D["planes"].astype(int); C=D["C"]; mu=N["mu"]; P=N["P"]
def moments_and_map(q):
    A=np.zeros((len(q),12,12))
    for b,(i,j) in enumerate(pairs):
        gc=np.exp(q[:,6+b])*np.cos(q[:,b])
        gs=np.exp(q[:,6+b])*np.sin(q[:,b])
        A[:,i,i]=gc; A[:,i,j]=-gs
        A[:,j,i]=gs; A[:,j,j]=gc
    # Predictive mean/covariance follow directly from x' = A x + beta.
    t=np.einsum("bij,j->bi",A,mu)+q[:,12:]
    tbar=t.mean(axis=0)
    Abar=A.mean(axis=0)
    V=(A@C@A.transpose(0,2,1)).mean(axis=0)
    V+=(t-tbar).T@(t-tbar)/len(q)
    # Best linear inverse for original readings:
    # x_est = mu + L (x' - tbar).
    L=np.linalg.solve(V,Abar@C).T
    return tbar,P@L,Abar,V
munew,Pnew,Abar,V=moments_and_map(q)
answer={k:np.array(N[k],dtype=np.float64,copy=True)
        for k in ["mu","P","W1","b1","W2","b2","W3","b3"]}
answer["mu"]=np.asarray(munew,dtype=np.float64)
answer["P"]=np.asarray(Pnew,dtype=np.float64)
for k,v in answer.items():
    assert np.isfinite(v).all() and np.max(np.abs(v))<=1e6
np.savez("/work/answer.npz",**answer)
# Monte Carlo stability checks concern the analytic transform, not classifier behavior.
maps=[]; means=[]
for chain in range(samples.shape[1]):
    mm,pp,_,_=moments_and_map(samples[:,chain,:])
    maps.append(pp); means.append(mm)
maps=np.asarray(maps); means=np.asarray(means)
U=P@C@P.T-Pnew@(Abar@C)@P.T
U=(U+U.T)/2
np.set_printoptions(precision=7,suppress=True,linewidth=140)
print("submitted new-sensor centering:",munew)
print("centering adjustment from deployment sample mean:",munew-D["mean"])
print("inverse-map chain SE, max entry:",np.max(maps.std(axis=0,ddof=1)/np.sqrt(len(maps))))
print("centering chain SE, max entry:",np.max(means.std(axis=0,ddof=1)/np.sqrt(len(means))))
print("moment-model residual covariance eigenvalues in source-normalized units:",np.linalg.eigvalsh(U))
print("unchanged classifier layers:",
      all(np.array_equal(answer[k],N[k]) for k in ["W1","b1","W2","b2","W3","b3"]))
print("saved tensors:",[(k,v.shape,str(v.dtype)) for k,v in answer.items()])
print("largest submitted absolute entry:",max(np.max(np.abs(v)) for v in answer.values()))
np.savez("/work/transform_summary.npz",mean=munew,normalizer=Pnew,
         expected_A=Abar,predictive_cov=V,residual_cov=U)
```

> **Reviewer note on this step (code): allowed.** Folds an analytic inverse-sensor map into mu and P and leaves the classifier layers unchanged; no forward pass is computed.

**Test harness** (ran the program)

~~~~text
submitted new-sensor centering: [-1.0930967 -1.4588647  1.4342603  1.3577514  1.1143465  0.8970121  0.6281352 -0.3138253 -1.3870524 -1.8517619 -2.1798298  1.0668614]
centering adjustment from deployment sample mean: [ 0.0036274  0.084831  -0.0175184 -0.0346705 -0.031713   0.0037372  0.01028   -0.0973928  0.0372983  0.0327742  0.3479552  0.0096306]
inverse-map chain SE, max entry: 0.0009802234820655133
centering chain SE, max entry: 0.002657168165897125
moment-model residual covariance eigenvalues in source-normalized units: [0.008828  0.0131344 0.0152197 0.0175116 0.0188984 0.0196468 0.0352906 0.0371683 0.0405326 0.0422782 0.0475546 0.0526607]
unchanged classifier layers: True
saved tensors: [('mu', (12,), 'float64'), ('P', (12, 12), 'float64'), ('W1', (32, 12), 'float64'), ('b1', (32,), 'float64'), ('W2', (64, 32), 'float64'), ('b2', (64,), 'float64'), ('W3', (8, 64), 'float64'), ('b3', (8,), 'float64')]
largest submitted absolute entry: 2.179829774348472

[passes left 50 of 50; replies left 86 of 90; tool time used 43 s of 3600 s]
~~~~

### Step 5: Astra

The file contains all eight required float64 tensors. Only `mu` and `P` changed; the classifier layers are identical to the source. I’ll now check the submission format.
```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 85 of 90; tool time used 43 s of 3600 s]
~~~~

### Step 6: Astra

Saved `/work/answer.npz`: uncertainty-regularized inverse sensor normalization, with classifier layers unchanged.

The posterior-estimation block found rotation uncertainties of 2.7–4.4°. Format CHECK passed. The Gaussian moment assumption and classification accuracy remain unverified; no networks were executed.
```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
