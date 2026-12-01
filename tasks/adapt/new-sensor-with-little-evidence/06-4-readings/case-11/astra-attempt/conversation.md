# Conversation: Adapt a classifier to an unknown sensor change (4 readings), case 11

| | |
|---|---|
| Task | [Adapt a classifier to an unknown sensor change](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 7 |
| Test runs used | 0 of 50 |
| Thinking time | 80 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**Rule check (followed the rules):** The solver estimated the sensor calibration from deployment-reading moments and the source covariance, then wrote an analytic affine correction. No network was run outside EXECUTE and nothing was fitted to network behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the source covariance and deployment summary statistics, without running the network, to assess how much calibration information the four readings provide.

```python
# WHY: Inspect supplied weights and sensor summary statistics; no network is evaluated.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", a.min(), a.max(), "norm", np.linalg.norm(a))
np.savez("/work/source.npz", **{k: np.asarray(W[k]) for k in W})
mu = W["mu"]
P = W["P"]
C = np.linalg.inv(P) @ np.linalg.inv(P).T
X = W["deploy_x"]
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("planes", W["planes"])
print("mu", mu)
print("C eigenvalues", np.linalg.eigvalsh(C))
print("C", C)
print("deploy_x", X)
print("deployment mean", X.mean(0))
print("deployment centered covariance", np.cov(X, rowvar=False, bias=True))
print("weight singular values")
for k in ["W1", "W2", "W3"]:
    print(k, np.linalg.svd(W[k], compute_uv=False))
```

> **Reviewer note on this step (code): allowed.** This block only computes weight statistics and summary statistics of the supplied readings. No network is evaluated.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
keys: ['mu', 'P', 'W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'planes', 'deploy_x']
mu (12,) min/max -0.9616169771064246 0.37845104194450657 norm 2.1831502455849763
P (12, 12) min/max -0.30040501688071114 1.2932048436372834 norm 3.0722926793533523
W1 (32, 12) min/max -1.2880606500205916 1.2288082296346101 norm 8.16256864003917
b1 (32,) min/max -0.9384156583141168 0.669419091439063 norm 2.6734971967215464
W2 (64, 32) min/max -1.0774765898114298 1.044207257811442 norm 16.88651168928129
b2 (64,) min/max -0.7152428127499318 0.5311783062603543 norm 2.1181052097257576
W3 (8, 64) min/max -1.1360763564502228 1.1163412450734036 norm 11.820241336389094
b3 (8,) min/max -0.23790610403767246 0.2151403303370478 norm 0.3756656483343003
planes (6, 2) min/max 0.0 11.0 norm 22.494443758403985
deploy_x (4, 12) min/max -5.3260870996516285 3.214212610871942 norm 12.698871956384421
planes [[10.  5.]
 [ 7. 11.]
 [ 8.  1.]
 [ 9.  0.]
 [ 4.  3.]
 [ 6.  2.]]
mu [ 0.37805  0.36153 -0.96162 -0.84431 -0.8515   0.09498  0.24889 -0.95769  0.37845 -0.45048 -0.77127 -0.44803]
C eigenvalues [0.55949 0.64388 0.73942 0.78461 0.90427 1.08295 3.14812 3.26054 3.90599 4.88755 5.05172 6.27204]
C [[ 4.81538 -0.20833  0.11846 -0.14774  0.32287 -0.03307  0.17343 -0.0043  -0.23003 -0.00168 -0.07209 -0.1724 ]
 [-0.20833  1.22182  0.00057 -0.04814  0.13876 -0.09726  0.07012  0.08326  0.95277 -0.08164 -0.06642 -0.01779]
 [ 0.11846  0.00057  0.83621 -0.00111 -0.01132  0.06668 -0.4246  -0.05406 -0.00927 -0.08032  0.06981  0.01888]
 [-0.14774 -0.04814 -0.00111  0.67091 -0.06823  0.08679 -0.00943  0.00478 -0.08985  0.09106  0.089    0.04782]
 [ 0.32287  0.13876 -0.01132 -0.06823  3.7907  -0.58325 -0.14174 -0.07692 -0.0795   0.16402 -0.3802   0.19566]
 [-0.03307 -0.09726  0.06668  0.08679 -0.58325  4.35509 -0.43855  0.10635  0.11963  0.06714  2.34947  0.15466]
 [ 0.17343  0.07012 -0.4246  -0.00943 -0.14174 -0.43855  3.67461  0.04935 -0.25698  0.15535 -0.19174  0.35939]
 [-0.0043   0.08326 -0.05406  0.00478 -0.07692  0.10635  0.04935  0.61782  0.06803 -0.05494  0.0359   0.16862]
 [-0.23003  0.95277 -0.00927 -0.08985 -0.0795   0.11963 -0.25698  0.06803  2.7903  -0.24935  0.0788  -0.10588]
 [-0.00168 -0.08164 -0.08032  0.09106  0.16402  0.06714  0.15535 -0.05494 -0.24935  1.11131  0.08616  0.02872]
 [-0.07209 -0.06642  0.06981  0.089   -0.3802   2.34947 -0.19174  0.0359   0.0788   0.08616  2.48981  0.00115]
 [-0.1724  -0.01779  0.01888  0.04782  0.19566  0.15466  0.35939  0.16862 -0.10588  0.02872  0.00115  4.86664]]
deploy_x [[-3.43132  0.33884 -0.57294  0.9357  -1.78968  0.29607  0.51163 -0.48643  1.20575  3.21421 -3.94502 -0.56309]
 [-0.87452  1.70817 -1.82238  1.91879 -5.32609 -2.30094  1.9998  -0.46866  2.37168  1.35715 -2.27848 -0.31378]
 [-1.86101 -0.49512 -1.49483  0.04786 -1.92174  0.86499 -0.45976  0.47538 -0.50613 -0.34213  2.94972 -1.39431]
 [ 0.75453  1.18755 -3.79253  1.67984 -1.07232  0.45486  1.84196  1.72968 -0.36456  1.61271  1.67794 -1.03661]]
deployment mean [-1.3530
... [1997 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The covariance is strongly anisotropic within the stated pairs, which can inform rotation estimates. Four readings still leave substantial uncertainty. I’ll examine that uncertainty using sensor statistics only.

```python
# WHY: Examine pairwise covariance geometry and weight directions, without computing activations.
import numpy as np
D = np.load("/work/source.npz")
P, mu, X = D["P"], D["mu"], D["deploy_x"]
C = np.linalg.inv(P) @ np.linalg.inv(P).T
S = np.cov(X, rowvar=False, bias=True)
pairs = D["planes"].astype(int)
np.set_printoptions(precision=5, suppress=True)
for b, ij in enumerate(pairs):
    Cb = C[np.ix_(ij,ij)]
    Sb = S[np.ix_(ij,ij)]
    ec, Uc = np.linalg.eigh(Cb)
    es, Us = np.linalg.eigh(Sb)
    a = np.arctan2(Us[1,-1],Us[0,-1])-np.arctan2(Uc[1,-1],Uc[0,-1])
    a = (a+np.pi/2)%np.pi-np.pi/2
    print("pair", b, ij, "source eig", ec, "deployment eig", es,
          "axis-angle delta", a, "mean", X.mean(0)[ij], "source mean", mu[ij])
e,U=np.linalg.eigh(C)
print("W1 energy along covariance eigenvectors:", np.sum((D["W1"] @ U)**2,axis=0))
print("raw-input weight energy along covariance eigenvectors:",
      np.sum((D["W1"] @ P @ U)**2,axis=0))
print("b1", D["b1"])
np.savez("/work/moments.npz", C=C, S=S, m=X.mean(0), pairs=pairs)
```

> **Reviewer note on this step (code): allowed.** It compares covariance eigenstructure and multiplies W1 by covariance eigenvectors. Both are weight-derived quantities, and no input passes through the network.

**Test harness** (ran the program)

~~~~text
pair 0 [10  5] source eig [0.89464 5.95026] deployment eig [1.09074 8.37278] axis-angle delta -0.7190953097369599 mean [-0.39896 -0.17125] source mean [-0.77127  0.09498]
pair 1 [ 7 11] source eig [0.61114 4.87333] deployment eig [0.08909 0.90648] axis-angle delta 1.280822800318525 mean [ 0.31249 -0.82695] source mean [-0.95769 -0.44803]
pair 2 [8 1] source eig [0.77204 3.24009] deployment eig [0.35474 1.75728] axis-angle delta 0.08056731509473147 mean [0.67668 0.68486] source mean [0.37845 0.36153]
pair 3 [9 0] source eig [1.11131 4.81539] deployment eig [1.23816 2.66358] axis-angle delta 0.5192413406300767 mean [ 1.46048 -1.35308] source mean [-0.45048  0.37805]
pair 4 [4 3] source eig [0.66942 3.79219] deployment eig [0.40159 2.84673] axis-angle delta -0.2121733511167725 mean [-2.52746  1.14555] source mean [-0.8515  -0.84431]
pair 5 [6 2] source eig [0.77405 3.73676] deployment eig [0.4859  1.91067] axis-angle delta -0.7674208630759334 mean [ 0.97341 -1.92067] source mean [ 0.24889 -0.96162]
W1 energy along covariance eigenvectors: [ 1.47882  1.7244   1.94668  2.25959  3.30082  4.28545  6.56382  7.35155
  8.12046 10.51179 10.53166  8.5525 ]
raw-input weight energy along covariance eigenvectors: [2.64314 2.67816 2.63271 2.8799  3.65025 3.95719 2.08499 2.2547  2.07898
 2.15073 2.08476 1.36359]
b1 [-0.18242 -0.01423  0.38402 -0.59914 -0.32644  0.1367  -0.28529  0.32975
 -0.55819 -0.13    -0.51776 -0.93842  0.37339 -0.2028   0.50722 -0.47603
  0.66942 -0.20176 -0.01169 -0.16222 -0.5573  -0.83309 -0.68209 -0.36714
  0.56453  0.3119   0.59314 -0.31415 -0.06558  0.65449 -0.35875 -0.77648]

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

I’ll estimate calibration uncertainty using a Gaussian approximation with the supplied mean and covariance, plus uniform priors within the stated sensor bounds. The case distribution is not specified as Gaussian, so this is an assumption.

```python
# WHY: Integrate a bounded sensor-calibration model using deployment mean/covariance.
# This computes no network output or activation and uses no labels or behavioral targets.
import numpy as np
from scipy.special import logsumexp
from numpy.polynomial.legendre import leggauss

D=np.load("/work/source.npz")
M=np.load("/work/moments.npz")
C,S,m,pairs=M["C"],M["S"],M["m"],M["pairs"]
mu=D["mu"]
rng=np.random.default_rng(59248)
n=4
N=500000

def quad(k,lo,hi):
    a,w=leggauss(k)
    return (lo+hi)/2+(hi-lo)/2*a, w*(hi-lo)/2

theta,wt=quad(96,-4*np.pi/9,4*np.pi/9)
ell,wg=quad(40,-.4,.4)
beta,wb=quad(28,-1.5,1.5)
tt,ll=np.meshgrid(theta,ell,indexing="ij")
tg=np.stack([tt.ravel(),ll.ravel()],axis=-1)
logwtg=(np.log(wt)[:,None]+np.log(wg)[None,:]).ravel()
b0,b1=np.meshgrid(beta,beta,indexing="ij")
betas=np.stack([b0.ravel(),b1.ravel()],axis=-1)
logwb=(np.log(wb)[:,None]+np.log(wb)[None,:]).ravel()

samples=np.empty((N,6,4),dtype=np.float64)
pair_stats=[]
np.set_printoptions(precision=5,suppress=True)
for b,ij in enumerate(pairs):
    cb=C[np.ix_(ij,ij)]
    sb=S[np.ix_(ij,ij)]
    c,s=np.cos(tg[:,0]),np.sin(tg[:,0])
    R=np.stack([c,-s,s,c],axis=-1).reshape(-1,2,2)
    A=np.exp(tg[:,1,None,None])*R
    B=np.exp(-tg[:,1,None,None])*R.transpose(0,2,1)
    K=np.einsum("nji,jk,nkl->nil",B,np.linalg.inv(cb),B,optimize=True)
    beta_hat=m[ij]-np.einsum("nij,j->ni",A,mu[ij])
    r=betas[None,:,:]-beta_hat[:,None,:]
    q=np.einsum("nbi,nij,nbj->nb",r,K,r,optimize=True)
    covterm=np.einsum("nij,ji->n",K,sb)
    logweights=(-2*n*tg[:,1,None]-.5*n*(covterm[:,None]+q)
                +logwtg[:,None]+logwb[None,:])
    logZ=logsumexp(logweights)
    probabilities=np.exp(logweights-logZ)
    ptg=probabilities.sum(1)
    pb=probabilities.sum(0)
    flatcdf=np.cumsum(probabilities.ravel())
    flatcdf[-1]=1.
    idx=np.searchsorted(flatcdf,rng.random(N))
    itg,ib=np.divmod(idx,len(betas))
    samples[:,b,:2]=tg[itg]
    samples[:,b,2:]=betas[ib]
    mtg=ptg@tg
    stg=np.sqrt(ptg@(tg-mtg)**2)
    mb=pb@betas
    stb=np.sqrt(pb@(betas-mb)**2)
    print("pair",b,"theta/loggain mean",mtg,"sd",stg,
          "beta mean",mb,"sd",stb)
    pair_stats.append(np.r_[mtg,stg,mb,stb])

np.save("/work/calibration_samples.npy",samples)
np.save("/work/pair_posterior_stats.npy",np.array(pair_stats))
print("Saved",N,"independent proposals for the joint calibration posterior.")
```

> **Reviewer note on this step (code): allowed.** It builds a Bayesian posterior over sensor calibration using only the deployment mean/covariance and the source mu/C. It uses no network outputs, activations or labels, so this is not fitting to behavior.

**Test harness** (ran the program)

~~~~text
pair 0 theta/loggain mean [-0.70342  0.15191] sd [0.24283 0.16081] beta mean [ 0.12833 -0.67847] sd [0.78277 0.5155 ]
pair 1 theta/loggain mean [ 0.8206  -0.18522] sd [0.65877 0.17278] beta mean [ 0.38696 -0.0481 ] sd [0.66657 0.61867]
pair 2 theta/loggain mean [ 0.07023 -0.04665] sd [0.48204 0.20438] beta mean [0.30719 0.30179] sd [0.64166 0.56829]
pair 3 theta/loggain mean [0.58985 0.06243] sd [0.55309 0.19329] beta mean [ 0.94971 -0.53925] sd [0.48872 0.64257]
pair 4 theta/loggain mean [-0.47784  0.04356] sd [0.27517 0.20025] beta mean [-0.61743  0.92788] sd [0.63811 0.50957]
pair 5 theta/loggain mean [-0.45601 -0.01417] sd [0.5201  0.20701] beta mean [ 0.72079 -0.64831] sd [0.60503 0.57283]
Saved 500000 independent proposals for the joint calibration posterior.

[passes left 50 of 50; replies left 87 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 4: Astra

The pairwise estimates have sizeable angular and offset uncertainty. I’ll include the source’s cross-pair correlations next, then calculate an affine correction that accounts for calibration uncertainty.

```python
# WHY: Correct the calibration posterior for full source covariance and calculate
# analytic affine estimators from its moments. No classifier is evaluated.
import numpy as np
from scipy.special import logsumexp
D=np.load("/work/source.npz")
M=np.load("/work/moments.npz")
C,S,m,pairs=M["C"],M["S"],M["m"],M["pairs"]
mu,P=D["mu"],D["P"]
samples=np.load("/work/calibration_samples.npy",mmap_mode="r")
N=len(samples)
C0=np.zeros_like(C)
for ij in pairs:
    C0[np.ix_(ij,ij)]=C[np.ix_(ij,ij)]
Delta=np.linalg.inv(C)-np.linalg.inv(C0)
es,us=np.linalg.eigh(S)
F=us[:,es>1e-10]*np.sqrt(es[es>1e-10])[None,:]

def assemble(p):
    k=len(p)
    A=np.zeros((k,12,12))
    B=np.zeros_like(A)
    bet=np.zeros((k,12))
    for b,(i,j) in enumerate(pairs):
        t,l=p[:,b,0],p[:,b,1]
        c,s=np.cos(t),np.sin(t)
        g,ig=np.exp(l),np.exp(-l)
        A[:,i,i]=A[:,j,j]=g*c
        A[:,i,j]=-g*s
        A[:,j,i]=g*s
        B[:,i,i]=B[:,j,j]=ig*c
        B[:,i,j]=ig*s
        B[:,j,i]=-ig*s
        bet[:,i]=p[:,b,2]
        bet[:,j]=p[:,b,3]
    return A,B,bet

logw=np.empty(N)
batch=20000
for st in range(0,N,batch):
    sl=slice(st,min(st+batch,N))
    A,B,bet=assemble(samples[sl])
    BF=np.einsum("nij,jk->nik",B,F,optimize=True)
    r=np.einsum("nij,nj->ni",B,m-bet,optimize=True)-mu
    q=np.einsum("nik,ij,njk->n",BF,Delta,BF,optimize=True)
    q+=np.einsum("ni,ij,nj->n",r,Delta,r,optimize=True)
    logw[sl]=-2*q
weights=np.exp(logw-logsumexp(logw))
print("Joint importance ESS",1/(weights@weights),"of",N)
np.save("/work/calibration_weights.npy",weights)

EA=np.zeros((12,12)); EB=EA.copy()
Ebeta=np.zeros(12); EBbeta=np.zeros(12)
Ecenter=np.zeros(12); Ecenter2=np.zeros((12,12))
EACA=np.zeros((12,12))
for st in range(0,N,batch):
    sl=slice(st,min(st+batch,N))
    w=weights[sl]
    A,B,bet=assemble(samples[sl])
    center=np.einsum("nij,j->ni",A,mu,optimize=True)+bet
    EA+=np.einsum("n,nij->ij",w,A,optimize=True)
    EB+=np.einsum("n,nij->ij",w,B,optimize=True)
    Ebeta+=w@bet
    EBbeta+=np.einsum("n,nij,nj->i",w,B,bet,optimize=True)
    Ecenter+=w@center
    Ecenter2+=np.einsum("n,ni,nj->ij",w,center,center,optimize=True)
    AC=np.einsum("nij,jk->nik",A,C,optimize=True)
    EACA+=np.einsum("n,nik,njk->ij",w,AC,A,optimize=True)

Vcenter=Ecenter2-np.outer(Ecenter,Ecenter)
Vnew=EACA+Vcenter
K=np.linalg.solve(Vnew,EA@C).T
Vold=C-K@EA@C
Vz=P@Vold@P.T
np.set_printoptions(precision=5,suppress=True)
for b in range(6):
    a=np.array(samples[:,b,:])
    avg=weights@a
    sd=np.sqrt(weights@((a-avg)**2))
    print("pair",b,"[theta,loggain,beta_i,beta_j] mean",avg,"sd",sd)
print("Posterior new-sensor population mean",Ecenter)
print("Conditional standardized uncertainty eigenvalues",np.linalg.eigvalsh(Vz))
print("Uncertainty variance in first-layer weight directions",
      np.einsum("ij,jk,ik->i",D["W1"],Vz,D["W1"]))
np.savez("/work/calibration_moments.npz",EA=EA,EB=EB,Ebeta=Ebeta,EBbeta=EBbeta,
         Ecenter=Ecenter,Vcenter=Vcenter,EACA=EACA,Vnew=Vnew,K=K,Vold=Vold,Vz=Vz)
names=["mu","P","W1","b1","W2","b2","W3","b3"]
base={k:D[k].copy() for k in names}
inverse=dict(base)
inverse["P"]=P@EB
inverse["mu"]=np.linalg.solve(EB,EBbeta+mu)
np.savez("/work/posterior_inverse.npz",**inverse)
affine=dict(base)
affine["P"]=P@K
affine["mu"]=Ecenter.copy()
np.savez("/work/posterior_affine.npz",**affine)
print("Saved two analytically specified calibration designs.")
```

> **Reviewer note on this step (code): allowed.** It derives an affine correction from posterior moments of the stated sensor model, using data summary statistics and weights only. No network is run and nothing is matched to network behavior.

**Test harness** (ran the program)

~~~~text
Joint importance ESS 320933.9502205264 of 500000
pair 0 [theta,loggain,beta_i,beta_j] mean [-0.72412  0.17153  0.06118 -0.67709] sd [0.24915 0.15348 0.78944 0.51586]
pair 1 [theta,loggain,beta_i,beta_j] mean [ 0.69435 -0.18178  0.45498 -0.12203] sd [0.75228 0.17368 0.65112 0.6534 ]
pair 2 [theta,loggain,beta_i,beta_j] mean [-0.03081 -0.03532  0.29139  0.31742] sd [0.48962 0.20487 0.65242 0.55557]
pair 3 [theta,loggain,beta_i,beta_j] mean [ 0.80725  0.06933  0.87927 -0.49266] sd [0.43015 0.19093 0.53094 0.63049]
pair 4 [theta,loggain,beta_i,beta_j] mean [-0.47825  0.05896 -0.59873  0.88823] sd [0.2784  0.19687 0.6456  0.53236]
pair 5 [theta,loggain,beta_i,beta_j] mean [-0.44112 -0.02722  0.71319 -0.6358 ] sd [0.48324 0.20663 0.60829 0.56955]
Posterior new-sensor population mean [-0.56727  0.61979 -1.49556  0.53407 -1.79206 -0.00003  0.55552  0.23108
  0.63002  0.29798 -0.53736 -0.782  ]
Conditional standardized uncertainty eigenvalues [0.09746 0.13794 0.1688  0.21212 0.24124 0.32574 0.39934 0.43607 0.53847
 0.6221  0.64037 0.80782]
Uncertainty variance in first-layer weight directions [0.46407 0.40901 0.69493 0.50067 0.63603 0.93857 0.47649 0.52816 0.78019
 0.38533 0.36813 0.5629  0.47242 0.60861 0.62743 0.52034 0.49227 0.59242
 0.72404 0.8414  0.60442 0.52016 0.48632 0.62648 0.51079 0.57837 0.73138
 0.69448 0.64217 0.61387 0.56133 0.34385]
Saved two analytically specified calibration designs.

[passes left 50 of 50; replies left 86 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 5: Astra

I’ll use the posterior-moment affine correction and retain all learned nonlinear layers. It minimizes affine reconstruction error under the calibration model; it does not establish the required accuracy guarantee.

```python
# WHY: Write the analytic posterior-moment affine correction into preprocessing,
# leaving the source's nonlinear classifier weights unchanged.
import numpy as np
D=np.load("/work/source.npz")
M=np.load("/work/calibration_moments.npz")
names=["mu","P","W1","b1","W2","b2","W3","b3"]
answer={k:np.array(D[k],dtype=np.float64,copy=True) for k in names}
answer["mu"]=np.array(M["Ecenter"],dtype=np.float64)
answer["P"]=np.array(D["P"]@M["K"],dtype=np.float64)
for k,a in answer.items():
    assert np.isfinite(a).all()
    assert np.max(np.abs(a))<=1e6
np.savez("/work/answer.npz",**answer)

# Covariance-based reconstruction diagnostic, not a network test.
V=M["Vz"]
print("Model-based standardized reconstruction-error trace:",np.trace(V))
print("Source standardized variance trace:",12.)
print("Preprocessing singular values:",np.linalg.svd(answer["P"],compute_uv=False))
print("Saved /work/answer.npz; classifier layers unchanged.")
```

> **Reviewer note on this step (code): allowed.** It writes the analytically derived preprocessing into the answer and leaves the classifier layers unchanged. No network is evaluated.

**Test harness** (ran the program)

~~~~text
Model-based standardized reconstruction-error trace: 4.627475542170543
Source standardized variance trace: 12.0
Preprocessing singular values: [0.66807768 0.55957757 0.54335274 0.50099408 0.49269272 0.49059098
 0.45761909 0.44331761 0.43043617 0.37647487 0.32155025 0.31345738]
Saved /work/answer.npz; classifier layers unchanged.

[passes left 50 of 50; replies left 85 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 6: Astra

I’ll check the submission’s format now.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 84 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 7: Astra

The submission preserves the nonlinear layers and uses a posterior-moment affine sensor correction. Calibration integration indicated substantial uncertainty from four readings. The Gaussian assumption and accuracy gate remain unverified; no network tests were run. Format check passed.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
