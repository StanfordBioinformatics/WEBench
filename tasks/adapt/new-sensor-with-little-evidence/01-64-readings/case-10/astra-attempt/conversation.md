# Conversation: Adapt a classifier to an unknown sensor change (64 readings), case 10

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

**What Astra did:** Computed source C = (P^T P)^-1 and the deploy mean and covariance; got per-pair closed-form starting estimates of angle and gain from eigenvectors and eigenvalues, then refined all 12 parameters jointly with a Gaussian covariance-likelihood L-BFGS fit (reply 2). It then ran a Metropolis-within-Gibbs posterior over angles, log-gains and the offset under the stated bounds, including the |beta|<=1.5 bound that the naive beta violated (reply 3). The submitted P' = P B uses the minimum-variance linear estimator B = C Abar^T (Vbar+Vmean)^-1 and mu' = posterior-mean sensor center; W1..b3 are unchanged (reply 4).

**Rule check (followed the rules):** The solver estimated the sensor transform only from input moments and the stated bounds, then folded an analytic affine correction into mu and P. No network was run outside EXECUTE, and nothing was fitted to outputs or labels.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll estimate the sensor transformation from the supplied mean and covariance evidence, then fold its inverse into the network’s normalization. I won’t fit against network outputs.

```python
# WHY: Inspect source normalization and deployment summary statistics without running a network.
import numpy as np
from pathlib import Path
names = ["mu", "P", "W1", "b1", "W2", "b2", "W3", "b3", "planes", "deploy_x"]
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in names})
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
C = np.linalg.inv(P.T @ P)
X = np.asarray(W["deploy_x"])
m = X.mean(axis=0)
S = np.cov(X, rowvar=False, ddof=1)
np.savez("/work/moments.npz", C=C, m=m, S=S, n=np.int64(len(X)))
print("shapes", {k: np.shape(W[k]) for k in names})
print("planes", W["planes"])
print("source mu", mu)
print("deploy mean", m)
print("source covariance eigenvalues", np.linalg.eigvalsh(C))
print("deploy covariance eigenvalues", np.linalg.eigvalsh(S))
print("source covariance\n", np.round(C, 4))
print("deploy covariance\n", np.round(S, 4))
print("P symmetric residual", np.max(np.abs(P-P.T)))
print("weight norms", {k: float(np.linalg.norm(W[k])) for k in ["W1","b1","W2","b2","W3","b3"]})
```

> **Reviewer note on this step (code): allowed.** This block computes only weight-derived covariance and the mean and covariance of the supplied inputs; no network is run.

**Test harness** (ran the program)

~~~~text
shapes {'mu': (12,), 'P': (12, 12), 'W1': (32, 12), 'b1': (32,), 'W2': (64, 32), 'b2': (64,), 'W3': (8, 64), 'b3': (8,), 'planes': (6, 2), 'deploy_x': (64, 12)}
planes [[ 3.  2.]
 [ 9.  1.]
 [ 4. 10.]
 [ 6.  5.]
 [ 0.  7.]
 [11.  8.]]
source mu [ 0.50219923 -0.03754979 -0.15247377 -0.04343608 -0.5091293  -0.79183212
  0.85946892  0.24870797  0.33765782 -0.74575441 -0.66667777 -0.43461477]
deploy mean [ 1.89171957  0.86568811  0.30592349 -1.31411623 -1.11452993  0.23676358
  1.14767189 -0.53106328 -0.28190922 -1.40477995 -0.42580184 -0.24211698]
source covariance eigenvalues [0.79683825 0.85623559 0.87980078 1.03442356 1.09304235 1.23074817
 3.70266155 5.17372396 6.15716909 7.3561891  7.57041134 8.97844467]
deploy covariance eigenvalues [ 0.25741486  0.36090405  0.43074061  0.67903868  0.86217802  1.0270446
  1.34419102  2.7652042   3.62221785  5.14395344  6.11844473 12.14085129]
source covariance
 [[ 3.5584e+00 -1.9500e-01 -5.8700e-02 -2.3300e-02  2.2950e-01  1.9380e-01
  -3.7300e-02 -3.1808e+00  2.4600e-02  7.9200e-02 -2.2030e-01  1.7510e-01]
 [-1.9500e-01  5.9675e+00 -2.0800e-01  8.4000e-02 -7.6360e-01  1.7450e-01
  -4.9500e-02  3.6030e-01 -5.1700e-02  1.8705e+00  4.6780e-01  9.0200e-02]
 [-5.8700e-02 -2.0800e-01  9.0530e-01 -1.5450e-01 -1.5440e-01 -4.1500e-02
  -3.9600e-02  6.6300e-02 -2.7490e-01 -5.5700e-02  8.3500e-02 -6.6000e-03]
 [-2.3300e-02  8.4000e-02 -1.5450e-01  3.7665e+00 -4.8000e-02  4.3400e-02
   1.4370e-01  1.3600e-01  3.2640e-01  2.4470e-01 -4.1300e-02 -1.7570e-01]
 [ 2.2950e-01 -7.6360e-01 -1.5440e-01 -4.8000e-02  6.5784e+00 -1.1370e-01
  -4.9060e-01  2.7100e-01  1.0920e-01 -2.5950e-01 -3.1633e+00 -2.0700e-02]
 [ 1.9380e-01  1.7450e-01 -4.1500e-02  4.3400e-02 -1.1370e-01  9.3450e-01
   2.8200e-02 -6.8300e-02  2.2890e-01  1.2200e-02  1.2720e-01 -4.3000e-03]
 [-3.7300e-02 -4.9500e-02 -3.9600e-02  1.4370e-01 -4.9060e-01  2.8200e-02
   7.3437e+00  1.2400e-01 -1.7420e-01 -2.4150e-01  1.0100e-01  9.7900e-02]
 [-3.1808e+00  3.6030e-01  6.6300e-02  1.3600e-01  2.7100e-01 -6.8300e-02
   1.2400e-01  4.8815e+00 -4.4600e-02 -7.3700e-02 -6.4500e-02 -2.6060e-01]
 [ 2.4600e-02 -5.1700e-02 -2.7490e-01  3.2640e-01  1.0920e-01  2.2890e-01
  -1.7420e-01 -4.4600e-02  5.0736e+00 -8.8600e-02 -1.0030e-01  5.2100e-02]
 [ 7.9200e-02  1.8705e+00 -5.5700e-02  2.4470e-01 -2.5950e-01  1.2200e-02
  -2.4150e-01 -7.3700e-02 -8.8600e-02  1.8543e+00  1.1060e-01 -4.1500e-02]
 [-2.2030e-01  4.6780e-01  8.3500e-02 -4.1300e-02 -3.1633e+00  1.2720e-01
   1.0100e-01 -6.4500e-02 -1.0030e-01  1.1060e-01  3.0211e+00  9.7700e-02]
 [ 1.7510e-01  9.0200e-02 -6.6000e-03 -1.7570e-01 -2.0700e-02 -4.3000e-03
   9.7900e-02 -2.6060e-01  5.2100e-02 -4.1500e-02  9.7700e-02  9.4490e-01]]
deploy covariance
 [[ 3.8961 -0.2844  0.3245 -0.0902 -0.7326 -0.0522 -0.7537  0.2888 -0.3433
   0.4564  0.9545  0.0963]
 [-0.2844  6.1298 -0.6187  0.3974 -1.6745  0.3203 -0.7967 -0.3896  0.8156
   0.6908  3.0124  0.2435]
 [ 0.3245 -0.6187  0.9506 -0.6632  0.2038 -0.0163 -0.4479 -0.0203 -0.197
   0.0
... [1215 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The source covariance has a pronounced long and short axis in each stated pair, which provides useful rotation evidence. I’ll compare pairwise alignment with a joint covariance estimate, using only the supplied moments.

```python
# WHY: Estimate pair rotations and gains from covariance equations, not network behavior.
import numpy as np
from scipy.optimize import minimize
D = np.load("/work/source_arrays.npz")
M = np.load("/work/moments.npz")
C, S, m = M["C"], M["S"], M["m"]
mu = D["mu"]
planes = D["planes"].astype(int)
lim = 4*np.pi/9
Q = np.linalg.inv(C)
J = np.array([[0., -1.], [1., 0.]])
def transform(p):
    A = np.zeros((12,12))
    for b, ix in enumerate(planes):
        t, l = p[b], p[6+b]
        R = np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        A[np.ix_(ix,ix)] = np.exp(l)*R
    return A

p0 = np.zeros(12)
for b, ix in enumerate(planes):
    ec, uc = np.linalg.eigh(C[np.ix_(ix,ix)])
    es, us = np.linalg.eigh(S[np.ix_(ix,ix)])
    theta = np.arctan2(us[1,1],us[0,1])-np.arctan2(uc[1,1],uc[0,1])
    theta = (theta+np.pi/2)%np.pi-np.pi/2
    p0[b] = np.clip(theta,-lim,lim)
    p0[6+b] = np.clip(.5*np.log(.5*np.sum(es/ec)), -.4,.4)
    print("pair",b,"coords",ix,"source eig",ec,"deploy eig",es,
          "angle_deg",np.degrees(theta),"loggain",p0[6+b])

def obj_grad(p):
    A = transform(p)
    B = np.linalg.inv(A)
    T = B @ S @ B.T
    value = 4*np.sum(p[6:]) + np.trace(Q @ T)
    G = -2*B.T @ Q @ T
    grad = np.zeros(12)
    for b, ix in enumerate(planes):
        ab = A[np.ix_(ix,ix)]
        gb = G[np.ix_(ix,ix)]
        grad[b] = np.sum(gb * (J @ ab))
        grad[6+b] = 4 + np.sum(gb * ab)
    return value,grad

bounds = [(-lim,lim)]*6 + [(-.4,.4)]*6
rng = np.random.default_rng(7291)
fits=[]
for k in range(32):
    p = p0 if k==0 else np.r_[rng.uniform(-lim,lim,6),rng.uniform(-.4,.4,6)]
    r = minimize(obj_grad,p,jac=True,bounds=bounds,method="L-BFGS-B",
                 options={"ftol":1e-13,"gtol":1e-9,"maxiter":1000})
    fits.append(r)
r = min(fits,key=lambda x:x.fun)
A = transform(r.x)
beta = m-A@mu
V = A@C@A.T
print("joint covariance objective",r.fun,"converged",r.success)
print("joint angles deg",np.degrees(r.x[:6]))
print("joint loggains",r.x[6:])
print("estimated beta",beta)
print("beta outside bounds",np.maximum(np.abs(beta)-1.5,0))
print("pairwise objective",obj_grad(p0)[0])
print("best objectives",np.sort([x.fun for x in fits])[:12])
print("mean standard errors",np.sqrt(np.diag(V)/64))
print("covariance relative residual",np.linalg.norm(S-V)/np.linalg.norm(V))
np.savez("/work/covariance_estimate.npz", p=r.x, A=A, beta=beta, V=V, pairwise_p=p0)
```

> **Reviewer note on this step (code): allowed.** The sensor parameters are estimated by matching input moments (source covariance from P against deploy covariance); no network output, activation or label enters the objective.

**Test harness** (ran the program)

~~~~text
pair 0 coords [3 2] source eig [0.89700043 3.77482509] deploy eig [0.43931056 1.81078841] angle_deg -34.54757502339277 loggain -0.3620834807404949
pair 1 coords [9 1] source eig [1.13089504 6.69087692] deploy eig [1.25315983 6.22764623] angle_deg 13.080839093156346 loggain 0.009626755608923714
pair 2 coords [ 4 10] source eig [1.17066459 8.42879494] deploy eig [0.75092707 9.76319025] angle_deg -27.56165749008796 loggain -0.052744834635474594
pair 3 coords [6 5] source eig [0.93433854 7.3438495 ] deploy eig [0.74272539 5.31109092] angle_deg 3.4079681491300233 loggain -0.13783602387669502
pair 4 coords [0 7] source eig [0.97110151 7.46880886] deploy eig [0.56497412 3.92111571] angle_deg 55.83014024975479 loggain -0.2958435725711148
pair 5 coords [11  8] source eig [0.94424782 5.07428518] deploy eig [0.49423194 3.47302291] angle_deg -12.573769977092631 loggain -0.252152934008807
joint covariance objective 7.60829379703384 converged True
joint angles deg [-33.84776835  13.2806194  -28.19541937   3.58153831  57.06401545
 -11.77386868]
joint loggains [-0.35688649 -0.00181068 -0.05954671 -0.13919698 -0.29296112 -0.24752457]
estimated beta [ 1.84374006  1.07317277  0.37761576 -1.22943369 -0.39497001  0.87764336
  0.35830849 -0.94639591 -0.60922029 -0.6888929  -0.09884533  0.03626967]
beta outside bounds [0.34374006 0.         0.         0.         0.         0.
 0.         0.         0.         0.         0.         0.        ]
pairwise objective 7.614132765849139
best objectives [7.6082938 7.6082938 7.6082938 7.6082938 7.6082938 7.6082938 7.6082938
 7.6082938 7.6082938 7.6082938 7.6082938 7.6082938]
mean standard errors [0.2535696  0.32022995 0.12171825 0.14470038 0.20902022 0.10672581
 0.29415107 0.09540591 0.21560609 0.13865852 0.29910162 0.10409125]
covariance relative residual 0.44305633936472644

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

The unconstrained offset estimate exceeds the known bound on coordinate 0. I’ll account for that bound and calibration uncertainty with a bounded Gaussian moment model. Gaussianity is a working assumption; the task supplies only the mean and covariance.

```python
# WHY: Integrate sensor-parameter uncertainty using only source/deployment moments
# and the stated bounds. This samples calibration parameters, not network inputs.
import numpy as np
from scipy.special import ndtr, ndtri
D = np.load("/work/source_arrays.npz")
M = np.load("/work/moments.npz")
E = np.load("/work/covariance_estimate.npz")
C, S, m, n = M["C"], M["S"], M["m"], int(M["n"])
mu, P = D["mu"], D["P"]
L = np.linalg.inv(P)
Q = P.T @ P
planes = D["planes"].astype(int)
lim = 4*np.pi/9
lo = np.r_[np.full(6,-lim),np.full(6,-.4)]
hi = -lo
J = np.array([[0.,-1.],[1.,0.]])

def matrices(p):
    p = np.atleast_2d(p)
    A = np.zeros((len(p),12,12))
    B = np.zeros_like(A)
    for b,(i,j) in enumerate(planes):
        c,s = np.cos(p[:,b]),np.sin(p[:,b])
        g = np.exp(p[:,6+b])
        A[:,i,i]=g*c; A[:,i,j]=-g*s
        A[:,j,i]=g*s; A[:,j,j]=g*c
        B[:,i,i]=c/g; B[:,i,j]=s/g
        B[:,j,i]=-s/g; B[:,j,j]=c/g
    return A,B

def cov_logp(p,B):
    return -2*(n-1)*np.sum(p[:,6:],axis=1) \
           -.5*(n-1)*np.sum((Q@B)*(B@S),axis=(1,2))

def cov_grad(p):
    A,B = matrices(p)
    A,B=A[0],B[0]
    T=B@S@B.T
    G=-2*B.T@Q@T
    grad=np.empty(12)
    for b,ix in enumerate(planes):
        ab=A[np.ix_(ix,ix)]
        gb=G[np.ix_(ix,ix)]
        grad[b]=np.sum(gb*(J@ab))
        grad[6+b]=4+np.sum(gb*ab)
    return .5*(n-1)*grad

p0 = E["p"]
eps=1e-5
H=np.column_stack([(cov_grad(p0+eps*np.eye(12)[j])-cov_grad(p0-eps*np.eye(12)[j]))/(2*eps)
                   for j in range(12)])
H=(H+H.T)/2
print("moment curvature eigenvalues",np.linalg.eigvalsh(H))
proposal=np.linalg.cholesky(np.linalg.inv(H))
rng=np.random.default_rng(148937)
K=4
p=np.clip(p0+rng.normal(size=(K,12))@proposal.T*.25,lo+1e-6,hi-1e-6)
A,B=matrices(p)
F=A@L/np.sqrt(n)
c=m-np.einsum("kij,j->ki",A,mu)
beta=np.clip(c,-1.49,1.49)
w=np.linalg.solve(F,(beta-c)[...,None])[...,0]
lp=cov_logp(p,B)
scale=2.38/np.sqrt(12)
steps,burn,thin=85000,15000,10
saved=[]
acc=np.zeros(K)
window_acc=0.
# In these coordinates beta=m-A*mu+A*L*w/sqrt(n). The Jacobian removes
# one sample from the covariance likelihood; w has a standard normal density.
for it in range(steps):
    pp=p+scale*(rng.normal(size=(K,12))@proposal.T)
    Ap,Bp=matrices(pp)
    Fp=Ap@L/np.sqrt(n)
    cp=m-np.einsum("kij,j->ki",Ap,mu)
    betap=cp+np.einsum("kij,kj->ki",Fp,w)
    lpp=cov_logp(pp,Bp)
    valid=np.all((pp>=lo)&(pp<=hi),axis=1)&np.all(np.abs(betap)<=1.5,axis=1)
    take=valid&(np.log(rng.random(K)) < lpp-lp)
    p[take]=pp[take]; A[take]=Ap[take]; B[take]=Bp[take]
    F[take]=Fp[take]; c[take]=cp[take]; beta[take]=betap[take]; lp[take]=lpp[take]
    acc+=take
    window_acc+=np.sum(take)
    # Exact coordinate Gibbs steps for the truncated normal shift distribution.
    for j in rng.permutation(12):
        a=F[:,:,j]
        rest=beta-a*w[:,j,None]
        low=(-1.5-rest)/a
        high=(1.5-rest)/a
        lower=np.max(np.minimum(low,high),axis=1)
        upper=np.min(np.maximum(low,high),axis=1)
        u=ndtr(lower)+rng.random(K)*(ndtr(upper)-ndtr(lower))
        new=ndtri(np.clip(u,1e-15,1-1e-15))
        beta+=a*(new-w[:,j])[:,None]
        w[:,j]=new
    if it<burn and (it+1)%1000==0:
        rate=window_acc/(1000*K)
        scale*=np.exp(np.clip(rate-.25,-.1,.1))
        window_acc=0.
    if it>=burn and (it-burn)%thin==0:
        saved.append(np.concatenate([p,w],axis=1).copy())

samples=np.stack(saved)
flat=samples.reshape(-1,24)
ps,ws=flat[:,:12],flat[:,12:]
As,Bs=matrices(ps)
Fs=As@L/np.sqrt(n)
centers=m+np.einsum("kij,kj->ki",Fs,ws)
betas=centers-np.einsum("kij,j->ki",As,mu)
Bbar=Bs.mean(axis=0)
Bbeta=np.einsum("kij,kj->ki",Bs,betas).mean(axis=0)
inverse_center=np.linalg.solve(Bbar,mu+Bbeta)
Abar=As.mean(axis=0)
centerbar=centers.mean(axis=0)
Vbar=(As@C@As.transpose(0,2,1)).mean(axis=0)
Vmean=np.cov(centers,rowvar=False,ddof=0)
Blinear=C@Abar.T@np.linalg.inv(Vbar+Vmean)
def rhat(a):
    length,chains,dim=a.shape
    between=length*np.var(a.mean(axis=0),axis=0,ddof=1)
    within=np.var(a,axis=0,ddof=1).mean(axis=0)
    return np.sqrt(((length-1)/length*within+between/length)/within)
print("acceptance rates",acc/steps,"final proposal scale",scale)
print("parameter Rhat",rhat(samples[:,:,:12]))
print("angle mean deg",np.degrees(ps[:,:6].mean(axis=0)))
print("angle sd deg",np.degrees(ps[:,:6].std(axis=0)))
print("loggain mean",ps[:,6:].mean(axis=0))
print("loggain sd",ps[:,6:].std(axis=0))
print("beta posterior mean",betas.mean(axis=0))
print("beta posterior sd",betas.std(axis=0))
print("posterior mean sensor center",centerbar)
print("posterior-mean inverse center",inverse_center)
print("deployment sample mean",m)
print("inverse mean vs linear-estimator relative difference",
      np.linalg.norm(Blinear-Bbar)/np.linalg.norm(Bbar))
np.savez("/work/calibration_posterior.npz",
         samples=samples, Bbar=Bbar, Bbeta=Bbeta, inverse_center=inverse_center,
         Abar=Abar, centerbar=centerbar, Vbar=Vbar, Vmean=Vmean, Blinear=Blinear)
```

> **Reviewer note on this step (code): allowed.** MCMC samples calibration parameters from a likelihood built only from moments and the stated bounds; no network is evaluated.

**Test harness** (ran the program)

~~~~text
moment curvature eigenvalues [157.08395343 244.78899084 251.9999999  253.17052027 254.77154035
 257.32656777 258.69843136 263.63466681 281.09538163 354.93143975
 382.54332349 481.98769048]
acceptance rates [0.25395294 0.25570588 0.25517647 0.25310588] final proposal scale 0.624157313629364
parameter Rhat [1.00025437 1.00022524 1.00010566 0.99993191 1.00021422 0.99994071
 1.0001077  1.00033904 1.00014543 1.00055526 1.00020785 1.00015236]
angle mean deg [-33.85877885  13.06525662 -28.18174604   3.58153888  56.49838733
 -11.75901759]
angle sd deg [4.73876733 3.66394238 2.6605224  3.00723539 3.10356577 3.48732922]
loggain mean [-0.32601536  0.00443889 -0.05134415 -0.1313796  -0.27123492 -0.23896973]
loggain sd [0.04956103 0.06237638 0.06280032 0.06287897 0.060199   0.06247087]
beta posterior mean [ 1.37853915  1.03248497  0.37460789 -1.20559475 -0.37405413  0.87186617
  0.36225756 -0.99624295 -0.60977067 -0.70653214 -0.10377614  0.01681317]
beta posterior sd [0.10618335 0.27329076 0.12378062 0.13964754 0.21595847 0.12330738
 0.30295105 0.1020111  0.22079447 0.14683382 0.3015993  0.10825645]
posterior mean sensor center [ 1.43177658  0.82645228  0.30084536 -1.29275416 -1.10011036  0.22558622
  1.15829917 -0.5721454  -0.2796824  -1.42761319 -0.43388897 -0.26406809]
posterior-mean inverse center [ 1.43107248  0.82724707  0.30068411 -1.2928692  -1.10008733  0.22547011
  1.15841733 -0.57108421 -0.27964293 -1.42832809 -0.43381788 -0.26390827]
deployment sample mean [ 1.89171957  0.86568811  0.30592349 -1.31411623 -1.11452993  0.23676358
  1.14767189 -0.53106328 -0.28190922 -1.40477995 -0.42580184 -0.24211698]
inverse mean vs linear-estimator relative difference 0.03172186305089721

[passes left 50 of 50; replies left 87 of 90; tool time used 69 s of 3600 s]
~~~~

### Step 4: Astra

I’ll retain all classifier layers and change only the normalization. The new affine normalizer uses posterior calibration moments to account for uncertainty in the rotations, gains, and offsets.

```python
# WHY: Construct the analytic posterior-moment affine normalizer; preserve all
# classifier layers. No network outputs or activations are computed.
import numpy as np
D = np.load("/work/source_arrays.npz")
M = np.load("/work/moments.npz")
T = np.load("/work/calibration_posterior.npz")
C, P = M["C"], D["P"]
Abar, Vbar, Vmean = T["Abar"], T["Vbar"], T["Vmean"]
# For a fresh case, Cov(x,x')=C E[A]^T and
# Cov(x')=E[A C A^T]+Cov(A mu+beta).
# This gives the minimum-variance affine estimate of the original centered reading.
B = np.linalg.solve(Vbar+Vmean, Abar@C).T
answer = {
    "mu": np.asarray(T["centerbar"], dtype=np.float64),
    "P": np.asarray(P@B, dtype=np.float64),
}
for name in ["W1","b1","W2","b2","W3","b3"]:
    answer[name] = np.array(D[name], dtype=np.float64, copy=True)
expected = {"mu":(12,), "P":(12,12), "W1":(32,12), "b1":(32,),
            "W2":(64,32), "b2":(64,), "W3":(8,64), "b3":(8,)}
for name, shape in expected.items():
    assert answer[name].shape == shape
    assert answer[name].dtype == np.float64
    assert np.isfinite(answer[name]).all()
    assert np.max(np.abs(answer[name])) <= 1e6
for name in ["W1","b1","W2","b2","W3","b3"]:
    assert np.array_equal(answer[name],D[name])
np.savez("/work/answer.npz", **answer)

# Calibration uncertainty diagnostics, computed entirely from moments.
cross=P@C@Abar.T
residual=np.eye(12)-cross@np.linalg.solve(Vbar+Vmean,cross.T)
residual=(residual+residual.T)/2
print("Saved /work/answer.npz")
print("Normalizer singular values",np.linalg.svd(answer["P"],compute_uv=False))
print("Posterior normalized-reading residual covariance eigenvalues",
      np.linalg.eigvalsh(residual))
print("Posterior normalized-reading total residual variance",np.trace(residual))
print("Classifier layers unchanged:",True)
print("Maximum absolute submitted entry",
      max(float(np.max(np.abs(v))) for v in answer.values()))
```

> **Reviewer note on this step (code): allowed.** The normalizer is built in closed form from calibration moments with the classifier layers copied unchanged, and nothing is fitted to network behavior.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Normalizer singular values [1.42578546 1.32714854 1.29018944 1.1289646  0.9459595  0.90401946
 0.70075111 0.54872626 0.47692438 0.41698858 0.38987256 0.34245104]
Posterior normalized-reading residual covariance eigenvalues [0.00670491 0.0154864  0.01782218 0.01920691 0.01990252 0.02011695
 0.03414865 0.03828323 0.03972496 0.04401697 0.04562749 0.04701656]
Posterior normalized-reading total residual variance 0.348057744542945
Classifier layers unchanged: True
Maximum absolute submitted entry 1.4317765842501848

[passes left 50 of 50; replies left 86 of 90; tool time used 70 s of 3600 s]
~~~~

### Step 5: Astra

The file is written, with all classifier-layer arrays unchanged. I’ll check its submission format now.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 85 of 90; tool time used 70 s of 3600 s]
~~~~

### Step 6: Astra

Adapted normalization using bounded calibration moments; classifier layers remain unchanged. The posterior block showed convergence (R̂ < 1.001) and corrected the offset estimate using its bound. CHECK passed.

Gaussian moment modeling is an assumption; classification accuracy was not tested.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
