# Conversation: Adapt a classifier to an unknown sensor change (16 readings), case 02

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

**What Astra did:** From the 16 deploy readings the solver computed the sample mean and covariance and compared them with the source covariance C = P^-2, one stated pair at a time. It built a grid posterior over each pair's angle and gain, with a Gaussian moment likelihood and uniform priors including the |beta| ≤ 1.5 box, sampled beta by rejection, and importance-reweighted the samples with the full 12×12 covariance. It submitted mu' = E[A mu + beta] and P' = P·C·E[A]^T·Cov(x')^-1, a posterior-averaged linear MMSE (Wiener-type) inverse of the sensor map, and left W1..b3 unchanged.

**Rule check (followed the rules):** The solver estimated the sensor transform only from the source normalization and moments of the unlabeled deploy readings, then applied an analytic affine correction. No network was run outside EXECUTE and nothing was fitted to network behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the source covariance and deployment summary statistics, without evaluating the classifier, to see how well they constrain the sensor transform.

```python
# WHY: Inspect supplied weights and sensor summary statistics; no network is run.
import numpy as np
from pathlib import Path
print("Keys:", list(W.keys()))
for k in W:
    a = W[k]
    print(k, a.shape, a.dtype, "range", (float(np.min(a)), float(np.max(a))))
mu = np.asarray(W["mu"])
P = np.asarray(W["P"])
X = np.asarray(W["deploy_x"])
C = np.linalg.inv(P) @ np.linalg.inv(P).T
m = X.mean(0)
S = np.cov(X, rowvar=False, bias=True)
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("planes:", W["planes"])
print("source mean:", mu)
print("deployment mean:", m)
print("source covariance:\n", C)
print("source covariance eigenvalues:", np.linalg.eigvalsh(C))
print("deployment covariance:\n", S)
print("deployment covariance eigenvalues:", np.linalg.eigvalsh(S))
print("P symmetry residual:", np.linalg.norm(P-P.T))
np.savez("/work/evidence.npz", **{k: np.array(W[k]) for k in W},
         source_cov=C, deploy_mean=m, deploy_cov=S)
```

> **Reviewer note on this step (code): allowed.** Computes the source covariance from P and the mean and covariance of deploy_x; no network is run.

**Test harness** (ran the program)

~~~~text
Keys: ['mu', 'P', 'W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'planes', 'deploy_x']
mu (12,) float64 range (-0.9801229740599392, 0.4895486896733204)
P (12, 12) float64 range (-0.30188761436670286, 1.1686770548246381)
W1 (32, 12) float64 range (-1.046458697729889, 1.2381066576642723)
b1 (32,) float64 range (-0.8704389828961008, 0.948033000148647)
W2 (64, 32) float64 range (-0.9424666976691481, 0.9920547510426291)
b2 (64,) float64 range (-0.5470384609544551, 0.4333044237137903)
W3 (8, 64) float64 range (-1.1185402700582951, 1.1332559213385152)
b3 (8,) float64 range (-0.25858493758314055, 0.14489260594474804)
planes (6, 2) float64 range (0.0, 11.0)
deploy_x (16, 12) float64 range (-7.3300970258766425, 6.59665184213063)
planes: [[11.  6.]
 [ 8. 10.]
 [ 9.  3.]
 [ 1.  0.]
 [ 4.  2.]
 [ 7.  5.]]
source mean: [ 0.17373  0.48955 -0.16639 -0.74541 -0.85127 -0.83824 -0.64529 -0.43719  0.15288 -0.71287 -0.98012 -0.13085]
deployment mean: [-0.54381 -0.09684 -1.0238  -0.84138  0.85062  0.46096 -0.92629  0.53008 -0.73057 -2.7643  -1.81467 -1.84505]
source covariance:
 [[ 5.65254  1.513    0.15231 -0.18588  0.04589  0.07695  0.3627  -0.24792  0.01072 -0.03806 -0.05114 -0.04379]
 [ 1.513    1.3838  -0.07658 -0.09755  0.03124  0.10678  0.18265  0.01519 -0.09044  0.00367  0.02706 -0.0181 ]
 [ 0.15231 -0.07658  2.60523 -0.10386  1.21186  0.04974 -0.01276  0.0286   0.2408   0.13976 -0.28843 -0.0394 ]
 [-0.18588 -0.09755 -0.10386  0.80541 -0.07701 -0.06284  0.14055 -0.03262  0.06387  0.27809 -0.01188 -0.07905]
 [ 0.04589  0.03124  1.21186 -0.07701  1.49489 -0.08986  0.15339 -0.17153  0.1871   0.24659 -0.29931  0.01613]
 [ 0.07695  0.10678  0.04974 -0.06284 -0.08986  1.32652 -0.1538  -1.03136  0.19751  0.00893 -0.12023 -0.05202]
 [ 0.3627   0.18265 -0.01276  0.14055  0.15339 -0.1538   5.18394  0.44731 -0.11027 -0.18936  0.09124 -0.8232 ]
 [-0.24792  0.01519  0.0286  -0.03262 -0.17153 -1.03136  0.44731  4.08212 -0.03001  0.15928 -0.25022 -0.23727]
 [ 0.01072 -0.09044  0.2408   0.06387  0.1871   0.19751 -0.11027 -0.03001  2.64071  0.24934 -2.71097 -0.09058]
 [-0.03806  0.00367  0.13976  0.27809  0.24659  0.00893 -0.18936  0.15928  0.24934  3.49659 -0.04236 -0.10634]
 [-0.05114  0.02706 -0.28843 -0.01188 -0.29931 -0.12023  0.09124 -0.25022 -2.71097 -0.04236  5.57167  0.01579]
 [-0.04379 -0.0181  -0.0394  -0.07905  0.01613 -0.05202 -0.8232  -0.23727 -0.09058 -0.10634  0.01579  0.88238]]
source covariance eigenvalues: [0.57214 0.64637 0.75637 0.87072 1.04555 1.14353 3.16504 3.65805 4.17908 5.48189 6.31889 7.28817]
deployment covariance:
 [[ 9.69633  4.50851 -0.01545  0.42303 -0.1575   0.96207  1.04624  1.3541   1.5132  -0.70244  0.5717   0.58985]
 [ 4.50851  3.29844 -0.26583  0.71482  0.10548  0.85628  0.33168  0.62421  0.13409 -0.91643 -1.1562   0.17616]
 [-0.01545 -0.26583  0.62692  0.15942  0.48776 -0.0418   0.12319 -0.14736 -0.16312  0.04371  0.2772   0.04534]
 [ 0.42303  0.71482  0.15942  3.0093  -0.25084 -0.38322 -0.37659  0.13549  0.12592 -2.10847 -0.93274  0.38874]
 [-0.15
... [1147 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The source covariance has strong anisotropy within the stated pairs, which can help identify rotations and gains. With only 16 readings, uncertainty will be substantial. I’ll estimate the transform from sensor moments alone and inspect the weights algebraically.

```python
# WHY: Estimate pairwise sensor transforms from covariance eigenvectors and
# inspect weight algebra. This neither evaluates nor fits network behavior.
import numpy as np
from scipy.optimize import minimize
D = np.load("/work/evidence.npz")
C, S, mu, m = [D[k] for k in ["source_cov", "deploy_cov", "mu", "deploy_mean"]]
planes = D["planes"].astype(int)
a = 4*np.pi/9
np.set_printoptions(precision=5, suppress=True, linewidth=160)
theta0, logg0 = [], []
def rot(t):
    return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
for b, ix in enumerate(planes):
    c = C[np.ix_(ix,ix)]
    s = S[np.ix_(ix,ix)]
    ec, uc = np.linalg.eigh(c); es, us = np.linalg.eigh(s)
    t = (np.arctan2(us[1,-1],us[0,-1])-np.arctan2(uc[1,-1],uc[0,-1])+np.pi/2)%np.pi-np.pi/2
    t = np.clip(t,-a,a)
    lg = np.clip(0.5*np.log(np.trace(np.linalg.solve(rot(t)@c@rot(t).T,s))/2),-.4,.4)
    theta0.append(t); logg0.append(lg)
    print("pair",b,ix,"source eigenvalues",ec,"deploy eigenvalues",es)
    print(" angle deg",t*180/np.pi,"log gain",lg,"implied offset",m[ix]-np.exp(lg)*rot(t)@mu[ix])
def transform(p):
    A = np.zeros((12,12))
    for b,ix in enumerate(planes):
        A[np.ix_(ix,ix)] = np.exp(p[6+b])*rot(p[b])
    return A
def nll(p):
    A = transform(p)
    V = A@C@A.T
    return 8*(np.linalg.slogdet(V)[1]+np.trace(np.linalg.solve(V,S)))
p0 = np.r_[theta0,logg0]
res = minimize(nll,p0,method="L-BFGS-B",bounds=[(-a,a)]*6+[(-.4,.4)]*6,
               options={"ftol":1e-13,"gtol":1e-8, "maxiter":1000})
A = transform(res.x)
print("full covariance MLE success:",res.success, "objective:",res.fun)
print("angles deg:",res.x[:6]*180/np.pi)
print("log gains:",res.x[6:])
print("offsets from sample means:",m-A@mu)
for key in ["W1","W2","W3"]:
    print(key,"singular values:",np.linalg.svd(D[key],compute_uv=False))
print("W1 column norms:",np.linalg.norm(D["W1"],axis=0))
print("b1:",D["b1"])
print("b2:",D["b2"])
print("b3:",D["b3"])
print("W1 row norms:",np.linalg.norm(D["W1"],axis=1))
print("W3 row norms:",np.linalg.norm(D["W3"],axis=1))
np.savez("/work/moment_mle.npz",params=res.x,A=A)
```

> **Reviewer note on this step (code): allowed.** Estimates the transform by matching the source covariance (derived from P) to the deploy covariance; this is no network output, activation or label, so it is not fitting to behavior.

**Test harness** (ran the program)

~~~~text
pair 0 [11  6] source eigenvalues [0.73022 5.33609] deploy eigenvalues [0.5006  2.13896]
 angle deg -24.464444512711008 log gain -0.3051445600987684 implied offset [-1.56031 -0.53334]
pair 1 [ 8 10] source eigenvalues [1.02447 7.1879 ] deploy eigenvalues [ 2.49542 15.25631]
 angle deg -44.015695113516124 log gain 0.4 implied offset [ 0.12141 -0.60467]
pair 2 [9 3] source eigenvalues [0.77697 3.52502] deploy eigenvalues [0.43066 4.73333]
 angle deg -56.56672183920286 log gain -0.026419401176612674 implied offset [-1.77593 -1.0208 ]
pair 3 [1 0] source eigenvalues [0.90193 6.13441] deploy eigenvalues [ 0.96929 12.02549]
 angle deg -9.655565936803571 log gain 0.2085337482796464 implied offset [-0.72725 -0.65364]
pair 4 [4 2] source eigenvalues [0.71708 3.38304] deploy eigenvalues [0.36157 1.52351]
 angle deg -28.75964844233218 log gain -0.36982867823005894 implied offset [ 1.42149 -1.20599]
pair 5 [7 5] source eigenvalues [0.98326 4.42537] deploy eigenvalues [0.98074 3.05279]
 angle deg 68.18594108343339 log gain -0.08501711517377407 implied offset [-0.03549  1.11986]
full covariance MLE success: True objective: 155.72937886613747
angles deg: [-25.25997 -42.74023 -57.30972  -9.67933 -27.18786  65.08181]
log gains: [-0.30668  0.4     -0.02579  0.19835 -0.38118 -0.09193]
offsets from sample means: [-0.65227 -0.72091 -1.18838 -1.03372  1.41977  1.14478 -0.53792  0.00467  0.09427 -1.77772 -0.58601 -1.55533]
W1 singular values: [3.75911 3.22652 3.06051 2.95261 2.78755 2.48188 1.78739 1.55604 1.33759 1.19623 0.90335 0.70963]
W2 singular values: [6.89586 5.90311 5.35166 4.93099 4.79187 4.28357 3.52227 3.44599 3.17648 3.08631 2.72931 2.38879 2.25422 1.95582 1.83205 1.63036 1.32137 1.26079 1.17819
 1.06973 1.02449 0.92555 0.88645 0.84821 0.80166 0.78013 0.6824  0.58147 0.57555 0.49846 0.46307 0.40502]
W3 singular values: [5.41899 4.84467 4.40911 4.3469  3.93402 3.41074 3.24355 0.73383]
W1 column norms: [2.95717 1.70035 2.49128 1.13114 1.62156 1.85229 3.33576 2.86024 2.08451 2.98627 2.60479 1.47417]
b1: [-0.0823  -0.67797 -0.25002 -0.53019 -0.86774  0.94803  0.38426  0.41007 -0.47322  0.38116 -0.87044 -0.21601  0.00126 -0.54403  0.81833  0.1984   0.39368
 -0.71644 -0.34174  0.58189  0.10488 -0.51289  0.3916  -0.10316  0.32373 -0.04513  0.38265  0.12519 -0.32991  0.21639  0.05229  0.02972]
b2: [ 0.04373  0.10552  0.26918  0.16754  0.07931 -0.00412  0.024    0.2402  -0.22488 -0.21308 -0.08408  0.12008 -0.03304 -0.00284 -0.27052 -0.04008  0.12291
 -0.25469  0.11754  0.28985 -0.12827 -0.06688 -0.23773 -0.11828 -0.54704 -0.19914 -0.15556  0.24502 -0.08251 -0.47754 -0.00001 -0.36386  0.16037 -0.46936
 -0.25217 -0.07649  0.14802  0.01015 -0.52227  0.31761 -0.12181 -0.16075 -0.0655   0.01483 -0.53158  0.32204  0.3064  -0.27654  0.4333  -0.21326 -0.43952
  0.00153 -0.347    0.06788  0.15941 -0.31678 -0.07936 -0.0649   0.20723  0.43235  0.24853  0.12293  0.09867  0.09291]
b3: [-0.06278  0.14489  0.07177 -0.25858  0.0958  -0.08841 -0.02596  0.05341]
W1 row norms: [1.477
... [409 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Some sample-mean offset estimates fall outside the allowed bounds. I’ll account for sampling uncertainty using a Gaussian moment model and uniform priors over the stated bounds, then derive an affine correction from the resulting transform distribution. This uses no classifier outputs or labels.

```python
# WHY: Infer sensor-transform uncertainty from mean/covariance evidence only.
# The likelihood is a maximum-entropy Gaussian model, not network behavior.
import numpy as np
from scipy.special import ndtr, logsumexp
from numpy.polynomial.legendre import leggauss
from pathlib import Path

code = r'''
import numpy as np
from scipy.special import ndtr, logsumexp
from numpy.polynomial.legendre import leggauss

D = np.load("/work/evidence.npz")
C, S, mu, m = [D[k] for k in ["source_cov","deploy_cov","mu","deploy_mean"]]
planes = D["planes"].astype(int)
n = 16
limit = 4*np.pi/9
rng = np.random.default_rng(487231)
N = 300000
nt, nl = 480, 320
theta_grid = -limit+(np.arange(nt)+.5)*(2*limit/nt)
lg_grid = -.4+(np.arange(nl)+.5)*(.8/nl)
tt,ll = np.meshgrid(theta_grid,lg_grid,indexing="ij")
t,l = tt.ravel(),ll.ravel()
co,si,g = np.cos(t),np.sin(t),np.exp(l)
q,wq = leggauss(48)
q,wq = 1.5*q,1.5*wq
params = np.zeros((N,24))
Cblock = np.zeros_like(C)
allgrids = {}
for b,ix in enumerate(planes):
    c = C[np.ix_(ix,ix)]
    s = S[np.ix_(ix,ix)]
    Cblock[np.ix_(ix,ix)] = c
    v00 = g*g*(co*co*c[0,0]-2*co*si*c[0,1]+si*si*c[1,1])
    v11 = g*g*(si*si*c[0,0]+2*co*si*c[0,1]+co*co*c[1,1])
    v01 = g*g*(co*si*(c[0,0]-c[1,1])+(co*co-si*si)*c[0,1])
    det = v00*v11-v01*v01
    trace = (v11*s[0,0]+v00*s[1,1]-2*v01*s[0,1])/det
    d0 = m[ix[0]]-g*(co*mu[ix[0]]-si*mu[ix[1]])
    d1 = m[ix[1]]-g*(si*mu[ix[0]]+co*mu[ix[1]])
    sd0 = np.sqrt(v00/n)
    slope = v01/v00
    sd1c = np.sqrt(det/v00/n)
    rectprob = np.empty_like(t)
    for start in range(0,len(t),4000):
        sl = slice(start,start+4000)
        xx = (q[None,:]-d0[sl,None])/sd0[sl,None]
        cm = d1[sl,None]+slope[sl,None]*(q[None,:]-d0[sl,None])
        pc = ndtr((1.5-cm)/sd1c[sl,None])-ndtr((-1.5-cm)/sd1c[sl,None])
        dens = np.exp(-.5*xx*xx)/(np.sqrt(2*np.pi)*sd0[sl,None])
        rectprob[sl] = (dens*pc)@wq
    logp = -.5*(n-1)*np.log(det)-.5*n*trace+np.log(np.maximum(rectprob,1e-300))
    prob = np.exp(logp-logsumexp(logp))
    choices = rng.choice(len(t),size=N,p=prob)
    params[:,b] = t[choices]
    params[:,6+b] = l[choices]
    # Exact rejection sampling of each conditional bivariate offset.
    unresolved = np.arange(N)
    attempts = 0
    while len(unresolved):
        k = choices[unresolved]
        e0,e1 = rng.normal(size=(2,len(unresolved)))
        z0 = d0[k]+sd0[k]*e0
        z1 = d1[k]+slope[k]*sd0[k]*e0+sd1c[k]*e1
        ok = (np.abs(z0)<=1.5)&(np.abs(z1)<=1.5)
        ids = unresolved[ok]
        params[ids,12+ix[0]] = z0[ok]
        params[ids,12+ix[1]] = z1[ok]
        unresolved = unresolved[~ok]
        attempts += 1
        if attempts>100000:
            raise RuntimeError("Unexpected rejection sampling difficulty")
    print("pair",b,"posterior angle(deg):",np.sum(prob*t)*180/np.pi,
          "sd:",np.sqrt(np.sum(prob*(t-np.sum(prob*t))**2))*180/np.pi,
          "mean log gain:",np.sum(prob*l),"beta sampling rounds:",attempts,flush=True)
    allgrids[f"prob{b}"] = prob.reshape(nt,nl)
    allgrids[f"rectangle{b}"] = rectprob.reshape(nt,nl)
np.savez("/work/pair_grids.npz",theta=theta_grid,loggain=lg_grid,**allgrids)
# Correct the independent-pair proposal using the full supplied covariance.
Delta = np.linalg.inv(C)-np.linalg.inv(Cblock)
logweight = np.empty(N)
for start in range(0,N,5000):
    p = params[start:start+5000]
    B = np.zeros((len(p),12,12))
    for b,(i,j) in enumerate(planes):
        c = np.cos(p[:,b])*np.exp(-p[:,6+b])
        s = np.sin(p[:,b])*np.exp(-p[:,6+b])
        B[:,i,i]=B[:,j,j]=c
        B[:,i,j]=s
        B[:,j,i]=-s
    transformed_S = B @ S @ B.transpose(0,2,1)
    residual = np.einsum("nij,nj->ni",B,m-p[:,12:])-mu
    logweight[start:start+len(p)] = -.5*n*(
        np.einsum("ij,nji->n",Delta,transformed_S)+
        np.einsum("ni,ij,nj->n",residual,Delta,residual))
weights = np.exp(logweight-logsumexp(logweight))
print("Importance ESS:",1/np.sum(weights**2),"of",N,flush=True)
np.savez("/work/transform_posterior.npz",params=params,logweight=logweight,weights=weights)
'''
Path("/work/infer_transform.py").write_text(code)
exec(compile(code,"/work/infer_transform.py","exec"))
```

> **Reviewer note on this step (code): allowed.** Builds a Gaussian-moment posterior over A and beta from C, mu and deploy-sample moments only; no network is run and no behavior is targeted.

**Test harness** (ran the program)

~~~~text
pair 0 posterior angle(deg): -26.923608545014726 sd: 8.213634759003693 mean log gain: -0.193982841370996 beta sampling rounds: 67
pair 1 posterior angle(deg): -43.86844032781745 sd: 6.128492288659538 mean log gain: 0.324557181516331 beta sampling rounds: 9
pair 2 posterior angle(deg): -53.868319719605324 sd: 7.230103166526321 mean log gain: 0.09913106515698214 beta sampling rounds: 540
pair 3 posterior angle(deg): -9.757406893891538 sd: 5.658085050151515 mean log gain: 0.2279193389326386 beta sampling rounds: 8
pair 4 posterior angle(deg): -28.472284743787508 sd: 9.978696307864741 mean log gain: -0.27667230014431105 beta sampling rounds: 54
pair 5 posterior angle(deg): 65.18855662297699 sd: 12.266092880974345 mean log gain: -0.04068325430869675 beta sampling rounds: 24
Importance ESS: 212171.46733448884 of 300000

[passes left 50 of 50; replies left 87 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 4: Astra

The covariance correction retained an effective sample size of about 212,000 out of 300,000 transform samples. I’ll now derive the minimum-mean-square affine correction from their moments, leaving the classifier layers unchanged.

```python
# WHY: Derive an affine sensor correction from posterior moments of A and beta.
# Only matrix algebra on weights and sensor-distribution moments is used.
import numpy as np
D = np.load("/work/evidence.npz")
post = np.load("/work/transform_posterior.npz")
p, w = post["params"], post["weights"]
C, mu, P = D["source_cov"], D["mu"], D["P"]
planes = D["planes"].astype(int)
EA = np.zeros((12,12))
EB = np.zeros((12,12))
Et = np.zeros(12)
EBbeta = np.zeros(12)
Ett = np.zeros((12,12))
EACA = np.zeros((12,12))
def make_AB(q):
    A = np.zeros((len(q),12,12))
    B = np.zeros_like(A)
    for b,(i,j) in enumerate(planes):
        co,si = np.cos(q[:,b]),np.sin(q[:,b])
        g = np.exp(q[:,6+b])
        A[:,i,i]=A[:,j,j]=g*co
        A[:,i,j]=-g*si
        A[:,j,i]=g*si
        B[:,i,i]=B[:,j,j]=co/g
        B[:,i,j]=si/g
        B[:,j,i]=-si/g
    return A,B
for start in range(0,len(p),5000):
    q = p[start:start+5000]
    wt = w[start:start+5000]
    A,B = make_AB(q)
    t = A@mu+q[:,12:]
    EA += np.einsum("n,nij->ij",wt,A)
    EB += np.einsum("n,nij->ij",wt,B)
    Et += wt@t
    EBbeta += np.einsum("n,nij,nj->i",wt,B,q[:,12:])
    Ett += np.einsum("n,ni,nj->ij",wt,t,t)
    EACA += np.einsum("n,nij->ij",wt,A@C@A.transpose(0,2,1))
Vt = Ett-np.outer(Et,Et)
Vnew = EACA+Vt
K = np.linalg.solve(Vnew,EA@C).T
R = P@(C-K@EA@C)@P.T
R = (R+R.T)/2
out = {k: np.array(D[k],dtype=np.float64) for k in
       ["mu","P","W1","b1","W2","b2","W3","b3"]}
out["mu"] = Et
out["P"] = P@K
np.savez("/work/answer.npz",**out)
np.savez("/work/posterior_affine_moments.npz",EA=EA,EB=EB,Et=Et,
         EBbeta=EBbeta,Vt=Vt,EACA=EACA,Vnew=Vnew,K=K,R=R)
np.set_printoptions(precision=5,suppress=True,linewidth=170)
def quantiles(vals,prob=[.025,.5,.975]):
    ix = np.argsort(vals)
    return np.interp(prob,np.cumsum(w[ix]),vals[ix])
print("Full-covariance posterior:")
for b in range(6):
    print("pair",b,"angle mean/95% interval (degrees):",w@p[:,b]*180/np.pi,
          quantiles(p[:,b])*180/np.pi,
          "loggain mean/95% interval:",w@p[:,6+b],quantiles(p[:,6+b]))
print("Posterior offset means:",w@p[:,12:])
print("Posterior new-sensor population mean:",Et)
print("Evidence sample mean:",D["deploy_mean"])
print("Residual standardized uncertainty diagonal:",np.diag(R))
print("Residual standardized uncertainty eigenvalues:",np.linalg.eigvalsh(R))
print("First-layer weight-weighted residual variances:",
      np.diag(D["W1"]@R@D["W1"].T))
print("Submitted P:\n",out["P"])
print("Finite:",all(np.all(np.isfinite(v)) for v in out.values()))
print("Maximum absolute submitted entry:",max(np.max(np.abs(v)) for v in out.values()))
```

> **Reviewer note on this step (code): allowed.** Sets the new mu and P by matrix algebra on posterior moments and the source weights; the classifier layers are unchanged and no forward pass is computed.

**Test harness** (ran the program)

~~~~text
Full-covariance posterior:
pair 0 angle mean/95% interval (degrees): -27.719558027141204 [-43.83333 -27.5     -12.5    ] loggain mean/95% interval: -0.19388807954116946 [-0.38125 -0.20625  0.06875]
pair 1 angle mean/95% interval (degrees): -42.80336915288395 [-54.5     -42.83333 -30.83333] loggain mean/95% interval: 0.32875527481618155 [0.18875 0.34125 0.39875]
pair 2 angle mean/95% interval (degrees): -55.029337016889166 [-68.83333 -55.16667 -40.83333] loggain mean/95% interval: 0.10343745020454503 [-0.12375  0.10125  0.34125]
pair 3 angle mean/95% interval (degrees): -9.845438834855008 [-20.5      -9.83333   0.83333] loggain mean/95% interval: 0.22307756310057053 [0.01375 0.22875 0.38625]
pair 4 angle mean/95% interval (degrees): -26.738340669629515 [-44.5     -26.83333  -8.16667] loggain mean/95% interval: -0.28468899807053427 [-0.39625 -0.30125 -0.07875]
pair 5 angle mean/95% interval (degrees): 64.37133022500346 [45.16667 65.16667 78.5    ] loggain mean/95% interval: -0.044085050719650944 [-0.27375 -0.04875  0.21375]
Posterior offset means: [-0.4977  -0.67236 -1.25642 -1.07859  1.27419  1.03168 -0.31128 -0.07385  0.11456 -1.27684 -0.35982 -1.32411]
Posterior new-sensor population mean: [-0.38836 -0.03215 -1.08208 -0.90455  0.65159  0.31068 -0.73044  0.46526 -0.65169 -2.40656 -1.49858 -1.66608]
Evidence sample mean: [-0.54381 -0.09684 -1.0238  -0.84138  0.85062  0.46096 -0.92629  0.53008 -0.73057 -2.7643  -1.81467 -1.84505]
Residual standardized uncertainty diagonal: [0.0563  0.11521 0.07141 0.11509 0.12483 0.16395 0.05937 0.06843 0.10546 0.03888 0.06411 0.18022]
Residual standardized uncertainty eigenvalues: [0.03048 0.03521 0.03933 0.04963 0.05686 0.06199 0.11169 0.12265 0.12821 0.145   0.18258 0.19962]
First-layer weight-weighted residual variances: [0.10073 0.11011 0.15036 0.12683 0.1029  0.0882  0.07843 0.10536 0.10389 0.15605 0.08524 0.18612 0.17036 0.16882 0.12612 0.12766 0.15356 0.1475  0.13578 0.1262  0.14452
 0.11319 0.13937 0.077   0.19227 0.24606 0.12631 0.13014 0.11533 0.14102 0.12589 0.11541]
Submitted P:
 [[ 0.36558 -0.06604 -0.02628  0.00883  0.00151  0.01893 -0.01416 -0.00032 -0.00162  0.01304  0.00291 -0.00428]
 [-0.24654  0.67617  0.05399  0.01438 -0.01237 -0.03517 -0.01045  0.03031  0.01424  0.01435 -0.00887 -0.00887]
 [-0.01764  0.02246  0.93127  0.00969  0.14242 -0.02698  0.00134  0.01689 -0.00675  0.01162  0.00945  0.01809]
 [ 0.01129  0.02047  0.00192  0.56072  0.04364  0.03203 -0.03706 -0.0225  -0.00961  0.72519  0.00692  0.01969]
 [ 0.01067 -0.01857 -0.79118  0.04012  0.921    0.06075 -0.01548 -0.03199  0.00726  0.00292  0.0151  -0.03011]
 [ 0.01061 -0.02832 -0.0583   0.01984  0.04388  0.49145 -0.01064 -0.71194 -0.01354  0.01778  0.01748  0.04278]
 [-0.00794 -0.01023  0.02332 -0.02058 -0.02207 -0.01148  0.40019 -0.01643  0.00343 -0.00572 -0.00487  0.37242]
 [ 0.01464 -0.01094 -0.04162  0.01876  0.03547  0.53121 -0.03762  0.1009   0.01398  0.00542  0.00582  0.02644]
 [-0.00643  0.01709 -0.01416  0.011   -0.01714 -0.00
... [536 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The candidate uses \(\mu'=E[A\mu+\beta]\) and \(P'=P\,C\,E[A]^T\operatorname{Cov}(x')^{-1}\), with all classifier layers unchanged. It reduces to the exact inverse correction when the transform is known. The model’s Gaussian and uniform-prior assumptions remain uncertain; no accuracy test has been run.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 85 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 6: Astra

Created a moment-based affine correction, preserving all classifier layers. `infer_transform.py` estimated sensor uncertainty from the supplied means and covariances. Gaussian and uniform-prior assumptions remain uncertain; accuracy was not tested. Format CHECK passed.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
