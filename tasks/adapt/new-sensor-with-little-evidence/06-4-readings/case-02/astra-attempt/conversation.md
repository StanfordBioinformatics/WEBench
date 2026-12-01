# Conversation: Adapt a classifier to an unknown sensor change (4 readings), case 02

| | |
|---|---|
| Task | [Adapt a classifier to an unknown sensor change](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 7 |
| Test runs used | 0 of 50 |
| Thinking time | 39 min |

> **Note.** A service outage interrupted this attempt after step 5. It continued 12 hours later in the same conversation, with the same files and the same remaining budget. The last message before the outage was delivered again when it continued.

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver placed uniform priors on each pair's angle, log-gain and offset and used a Gaussian likelihood of the 4 readings' mean and scatter under the source mu and C. It integrated this per pair with Sobol quadrature, then importance-reweighted the joint samples using the full cross-pair source covariance. From the posterior moments it formed a linear minimum-mean-square estimator K = (V^-1 A_mean C)^T of the original reading from x', and submitted mu = posterior predictive mean, P = P_src K, with all classifier layers unchanged.

**Rule check (followed the rules):** The solver inferred the sensor transform from supplied mean, covariance and deployment-reading moments, then folded an affine LMMSE calibration into mu and P. No network was executed outside EXECUTE and nothing was fitted to network behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the source covariance and deployment summary statistics, without evaluating the network, to see how much of the sensor change they identify.

```python
# WHY: Inspect supplied weights and sensor summary statistics; no network is run.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max",np.min(a),np.max(a),
          "norm",np.linalg.norm(a))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
P=np.asarray(W["P"])
C=np.linalg.inv(P)@np.linalg.inv(P)
e,U=np.linalg.eigh(C)
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("planes",W["planes"])
print("mu",W["mu"])
print("covariance eigenvalues",e)
print("covariance diagonal",np.diag(C))
print("covariance",C)
X=np.asarray(W["deploy_x"])
print("deploy_x",X)
print("deploy mean",X.mean(0))
print("deploy centered singular values",np.linalg.svd(X-X.mean(0),compute_uv=False))
print("source weight singular values")
for k in ["W1","W2","W3"]:
    print(k,np.linalg.svd(W[k],compute_uv=False))
```

> **Reviewer note on this step (code): allowed.** It only computes weight statistics and summary statistics of the supplied readings; no network is run.

**Test harness** (ran the program)

~~~~text
keys ['mu', 'P', 'W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'planes', 'deploy_x']
mu (12,) float64 min/max -0.9801229740599392 0.4895486896733204 norm 2.096977664592178
P (12, 12) float64 min/max -0.30188761436670286 1.1686770548246381 norm 2.9837788830907646
W1 (32, 12) float64 min/max -1.046458697729889 1.2381066576642723 norm 8.16773318681498
b1 (32,) float64 min/max -0.8704389828961008 0.948033000148647 norm 2.635532059359542
W2 (64, 32) float64 min/max -0.9424666976691481 0.9920547510426291 norm 16.15337024108328
b2 (64,) float64 min/max -0.5470384609544551 0.4333044237137903 norm 1.9382741055991017
W3 (8, 64) float64 min/max -1.1185402700582951 1.1332559213385152 norm 11.37280962822426
b3 (8,) float64 min/max -0.25858493758314055 0.14489260594474804 norm 0.342742516343653
planes (6, 2) float64 min/max 0.0 11.0 norm 22.494443758403985
deploy_x (4, 12) float64 min/max -6.275694508422884 3.0004147904131875 norm 15.692233834100918
planes [[11.  6.]
 [ 8. 10.]
 [ 9.  3.]
 [ 1.  0.]
 [ 4.  2.]
 [ 7.  5.]]
mu [ 0.173733  0.489549 -0.166387 -0.745406 -0.851272 -0.838238 -0.645292 -0.437186  0.15288  -0.71287  -0.980123 -0.130848]
covariance eigenvalues [0.572141 0.646365 0.756367 0.870717 1.045547 1.14353  3.16504  3.658053 4.17908  5.481891 6.318888 7.288166]
covariance diagonal [5.652541 1.383801 2.605231 0.805409 1.494893 1.326517 5.183937 4.082116 2.640709 3.496586 5.571667 0.882379]
covariance [[ 5.652541  1.513001  0.152312 -0.18588   0.045894  0.076954  0.362698 -0.247919  0.010724 -0.038058 -0.051143 -0.043792]
 [ 1.513001  1.383801 -0.076582 -0.097552  0.031244  0.106776  0.182651  0.015185 -0.090436  0.003669  0.027063 -0.018105]
 [ 0.152312 -0.076582  2.605231 -0.103864  1.211864  0.049742 -0.012762  0.028596  0.240796  0.139765 -0.288428 -0.039401]
 [-0.18588  -0.097552 -0.103864  0.805409 -0.077008 -0.062843  0.140545 -0.032625  0.063875  0.278094 -0.011879 -0.079054]
 [ 0.045894  0.031244  1.211864 -0.077008  1.494893 -0.089862  0.153392 -0.171531  0.187096  0.246585 -0.299309  0.016129]
 [ 0.076954  0.106776  0.049742 -0.062843 -0.089862  1.326517 -0.153801 -1.031359  0.197507  0.008931 -0.120234 -0.052021]
 [ 0.362698  0.182651 -0.012762  0.140545  0.153392 -0.153801  5.183937  0.447307 -0.110272 -0.189362  0.091244 -0.8232  ]
 [-0.247919  0.015185  0.028596 -0.032625 -0.171531 -1.031359  0.447307  4.082116 -0.030014  0.159277 -0.250222 -0.237268]
 [ 0.010724 -0.090436  0.240796  0.063875  0.187096  0.197507 -0.110272 -0.030014  2.640709  0.249342 -2.710966 -0.090578]
 [-0.038058  0.003669  0.139765  0.278094  0.246585  0.008931 -0.189362  0.159277  0.249342  3.496586 -0.04236  -0.106336]
 [-0.051143  0.027063 -0.288428 -0.011879 -0.299309 -0.120234  0.091244 -0.250222 -2.710966 -0.04236   5.571667  0.015787]
 [-0.043792 -0.018105 -0.039401 -0.079054  0.016129 -0.052021 -0.8232   -0.237268 -0.090578 -0.106336  0.015787  0.882379]]
deploy_x [[-3.036962 -3.018158  0.204335 -0.85021   2.758464  0.603116 -1.426175  0.993171 -3.071301 -2.145076
... [1186 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The covariance is full-rank and has different variances within each coordinate pair. That gives some rotation evidence, but four readings cannot determine the transformation exactly. I’ll inspect the pairwise moments and weight directions before choosing a calibration.

```python
# WHY: Analyze pairwise covariance evidence and weight sensitivity using matrix algebra only.
import numpy as np
D=np.load("/work/source_arrays.npz")
P=D["P"]; C=np.linalg.inv(P)@np.linalg.inv(P)
X=D["deploy_x"]; mean=X.mean(0); S=np.cov(X,rowvar=False,bias=False)
planes=D["planes"].astype(int)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("pair summaries: source eigenvalues, centered deployment covariance, angles (degrees)")
for b,ij in enumerate(planes):
    cb=C[np.ix_(ij,ij)]
    sb=S[np.ix_(ij,ij)]
    ev,U=np.linalg.eigh(cb); evs,V=np.linalg.eigh(sb)
    ca=np.arctan2(U[1,1],U[0,1]); sa=np.arctan2(V[1,1],V[0,1])
    angle=(sa-ca+np.pi/2)%np.pi-np.pi/2
    print(b,ij,"mu",D["mu"][ij],"new mean",mean[ij])
    print(" source",cb,"deploy",sb,sep="\n")
    print(" eigenvalues",ev,evs,"axis rotation",angle*180/np.pi,
          "trace gain",np.sqrt(np.trace(sb)/np.trace(cb)))
    directions=np.zeros((12,2)); directions[ij,:]=U*np.sqrt(ev)[None,:]
    print(" W1 norms on original pair principal directions",
          np.linalg.norm(D["W1"]@P@directions,axis=0))
L=(D["W3"]-D["W3"].mean(0))@D["W2"]@D["W1"]
print("W1 column norms",np.linalg.norm(D["W1"],axis=0))
print("linear weight-product column norms",np.linalg.norm(L,axis=0))
print("centered output weight singular values",np.linalg.svd(D["W3"]-D["W3"].mean(0),compute_uv=False))
```

> **Reviewer note on this step (code): allowed.** The directions come from the covariance implied by P, and the products are weights-only; no input is passed through tanh layers.

**Test harness** (ran the program)

~~~~text
pair summaries: source eigenvalues, centered deployment covariance, angles (degrees)
0 [11  6] mu [-0.13085 -0.64529] new mean [-1.48343 -0.58252]
 source
[[ 0.88238 -0.8232 ]
 [-0.8232   5.18394]]
deploy
[[1.58596 0.62858]
 [0.62858 0.74406]]
 eigenvalues [0.73022 5.33609] [0.4085  1.92152] axis rotation -72.37678095921113 trace gain 0.6197514624276367
 W1 norms on original pair principal directions [1.43264 3.34037]
1 [ 8 10] mu [ 0.15288 -0.98012] new mean [-1.01694 -3.35832]
 source
[[ 2.64071 -2.71097]
 [-2.71097  5.57167]]
deploy
[[6.41753 0.93406]
 [0.93406 6.15008]]
 eigenvalues [1.02447 7.1879 ] [5.34022 7.22738] axis rotation -79.87643904821385 trace gain 1.237063179537121
 W1 norms on original pair principal directions [1.40871 3.03462]
2 [9 3] mu [-0.71287 -0.74541] new mean [-3.3326   0.59067]
 source
[[3.49659 0.27809]
 [0.27809 0.80541]]
deploy
[[ 1.22474 -1.39182]
 [-1.39182  2.03755]]
 eigenvalues [0.77697 3.52502] [0.18121 3.08109] axis rotation -58.97718989979037 trace gain 0.8708160394269361
 W1 norms on original pair principal directions [1.02448 3.03793]
3 [1 0] mu [0.48955 0.17373] new mean [-0.93026 -2.5216 ]
 source
[[1.3838  1.513  ]
 [1.513   5.65254]]
deploy
[[2.7915  0.48207]
 [0.48207 4.58526]]
 eigenvalues [0.90193 6.13441] [2.67015 4.70661] axis rotation 3.536947423674257 trace gain 1.0239042197753105
 W1 norms on original pair principal directions [1.36931 3.11646]
4 [4 2] mu [-0.85127 -0.16639] new mean [ 1.62976 -0.26743]
 source
[[1.49489 1.21186]
 [1.21186 2.60523]]
deploy
[[1.94206 0.16055]
 [0.16055 0.23538]]
 eigenvalues [0.71708 3.38304] [0.22041 1.95703] axis rotation -51.978914418251044 trace gain 0.7287439778962903
 W1 norms on original pair principal directions [1.12146 2.78393]
5 [7 5] mu [-0.43719 -0.83824] new mean [0.24239 0.456  ]
 source
[[ 4.08212 -1.03136]
 [-1.03136  1.32652]]
deploy
[[1.90931 0.41495]
 [0.41495 3.75771]]
 eigenvalues [0.98326 4.42537] [1.82043 3.84659] axis rotation -83.68115588005513 trace gain 1.0236075587043338
 W1 norms on original pair principal directions [1.72149 2.96271]
W1 column norms [2.95717 1.70035 2.49128 1.13114 1.62156 1.85229 3.33576 2.86024 2.08451 2.98627 2.60479 1.47417]
linear weight-product column norms [16.82503 12.30442 21.42447  5.2885  14.39151 13.57882 29.69564 31.14053 18.58246 16.41388 20.70873  8.78321]
centered output weight singular values [5.41865 4.84333 4.40911 4.34404 3.934   3.41056 3.24353 0.     ]

[passes left 50 of 50; replies left 88 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 3: Astra

I’ll use a Gaussian source approximation based on the supplied mean and covariance, with uniform priors over the stated angle, log-gain, and offset bounds. This is sensor-moment inference, not fitting to classifier outputs; the Gaussian assumption is not guaranteed by the context.

```python
# WHY: Integrate bounded sensor parameters using only the supplied mean and
# covariance and deployment mean/covariance. No classifier is evaluated.
import numpy as np
from scipy.special import logsumexp
from scipy.stats import qmc
D=np.load("/work/source_arrays.npz")
mu=D["mu"]; P=D["P"]; C=np.linalg.inv(P)@np.linalg.inv(P)
X=D["deploy_x"]; n=len(X); m=X.mean(0); scatter=(X-m).T@(X-m)
planes=D["planes"].astype(int)
lo=-4*np.pi/9; hi=-lo
np.set_printoptions(precision=5,suppress=True,linewidth=160)
saved={}
for b,ij in enumerate(planes):
    u=qmc.Sobol(4,scramble=True,seed=73921+b).random_base2(19)
    theta=lo+(hi-lo)*u[:,0]
    ell=-.4+.8*u[:,1]
    beta=-1.5+3*u[:,2:]
    co=np.cos(theta); si=np.sin(theta); invg=np.exp(-ell)
    cb=C[np.ix_(ij,ij)]; Q=np.linalg.inv(cb)
    sb=scatter[np.ix_(ij,ij)]
    # Inverse transformed deployment mean minus the source mean.
    d=m[ij][None,:]-beta
    r0=invg*(co*d[:,0]+si*d[:,1])-mu[ij[0]]
    r1=invg*(-si*d[:,0]+co*d[:,1])-mu[ij[1]]
    meanquad=n*(Q[0,0]*r0*r0+2*Q[0,1]*r0*r1+Q[1,1]*r1*r1)
    # A^{-T} Q A^{-1}, for the centered deployment scatter term.
    q00=invg**2*(co*co*Q[0,0]-2*co*si*Q[0,1]+si*si*Q[1,1])
    q11=invg**2*(si*si*Q[0,0]+2*co*si*Q[0,1]+co*co*Q[1,1])
    q01=invg**2*(co*si*(Q[0,0]-Q[1,1])+(co*co-si*si)*Q[0,1])
    scatterquad=q00*sb[0,0]+2*q01*sb[0,1]+q11*sb[1,1]
    logw=-2*n*ell-.5*(meanquad+scatterquad)
    w=np.exp(logw-logsumexp(logw))
    param=np.column_stack([theta,ell,beta])
    saved[f"param{b}"]=param
    saved[f"weight{b}"]=w
    avg=w@param
    sd=np.sqrt(w@((param-avg)**2))
    def quant(v,p):
        ix=np.argsort(v)
        return np.interp(p,np.cumsum(w[ix]),v[ix])
    print("pair",b,ij,"quadrature ESS",1/np.sum(w*w))
    print("  theta mean/sd (deg)",avg[0]*180/np.pi,sd[0]*180/np.pi,
          "q05,q50,q95",quant(theta,[.05,.5,.95])*180/np.pi)
    print("  mean loggain/beta",avg[1:],"sd",sd[1:])
    print("  P(theta<0)",w[theta<0].sum(),
          "rotation coherence",np.hypot(w@co,w@si))
np.savez("/work/pair_quadrature.npz",**saved)
np.savez("/work/sensor_stats.npz",C=C,mean=m,scatter=scatter,n=np.array(n))
```

> **Reviewer note on this step (code): allowed.** It weights sensor parameters using the source mean and covariance and the deployment mean and scatter, not classifier outputs, labels or activations, so it is not fitting to network behavior.

**Test harness** (ran the program)

~~~~text
pair 0 [11  6] quadrature ESS 45306.59264145538
  theta mean/sd (deg) -44.942970375071866 39.27133154005015 q05,q50,q95 [-77.79079 -58.13485  64.92573]
  mean loggain/beta [-0.1005  -0.66537 -0.2092 ] sd [0.20117 0.59342 0.60566]
  P(theta<0) 0.8881556702225559 rotation coherence 0.8177068866204484
pair 1 [ 8 10] quadrature ESS 37087.751101542344
  theta mean/sd (deg) -39.356981140875064 26.009767379320184 q05,q50,q95 [-72.0316  -43.37646   4.33455]
  mean loggain/beta [ 0.28587 -0.00684 -0.63023] sd [0.09245 0.80939 0.70247]
  P(theta<0) 0.9399487268038194 rotation coherence 0.9086749832742109
pair 2 [9 3] quadrature ESS 30137.68409234397
  theta mean/sd (deg) -46.50997143476085 16.048144793560564 q05,q50,q95 [-71.3479  -47.6028  -18.13416]
  mean loggain/beta [ 0.09191 -1.0401  -0.0197 ] sd [0.18324 0.4358  0.69744]
  P(theta<0) 0.9951340657911751 rotation coherence 0.9615465539980956
pair 3 [1 0] quadrature ESS 50679.88009850347
  theta mean/sd (deg) -11.158881422844024 25.16047004546269 q05,q50,q95 [-56.75583  -9.46873  27.30095]
  mean loggain/beta [ 0.20568 -0.58343 -0.7893 ] sd [0.14045 0.66088 0.59953]
  P(theta<0) 0.6565963498539943 rotation coherence 0.908131909770695
pair 4 [4 2] quadrature ESS 17691.098576716136
  theta mean/sd (deg) -45.824190236048146 34.16576757223848 q05,q50,q95 [-76.63473 -54.19261  62.15992]
  mean loggain/beta [-0.1168   1.06437 -0.68379] sd [0.19509 0.38856 0.53179]
  P(theta<0) 0.9294984805089835 rotation coherence 0.8644960303285553
pair 5 [7 5] quadrature ESS 92478.5756274937
  theta mean/sd (deg) -9.479688608271042 59.111050652922465 q05,q50,q95 [-77.33901 -33.87716  76.66924]
  mean loggain/beta [0.0828  0.379   0.55855] sd [0.18025 0.83843 0.69231]
  P(theta<0) 0.5818152832673239 rotation coherence 0.5315417674656608

[passes left 50 of 50; replies left 87 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 4: Astra

The pairwise calculation shows substantial uncertainty, especially in the last pair’s rotation sign. I’ll include the source’s cross-pair correlations, then derive a posterior linear calibration that accounts for this uncertainty.

```python
# WHY: Combine pairwise sensor-moment calculations using the full source
# covariance, then derive posterior affine moments. No network behavior is used.
import numpy as np
from scipy.special import logsumexp
from scipy.stats import qmc
D=np.load("/work/source_arrays.npz")
S=np.load("/work/sensor_stats.npz")
F=np.load("/work/pair_quadrature.npz")
mu=D["mu"]; P=D["P"]; C=S["C"]; m=S["mean"]; H=S["scatter"]; n=int(S["n"])
planes=D["planes"].astype(int)
N=2**19
u=qmc.Sobol(6,scramble=True,seed=312409).random_base2(19)
pars=np.empty((N,6,4))
Q0=np.zeros((12,12))
for b,ij in enumerate(planes):
    par=F[f"param{b}"]; w=F[f"weight{b}"]
    ix=np.searchsorted(np.cumsum(w),u[:,b]).clip(max=len(w)-1)
    pars[:,b,:]=par[ix]
    Q0[np.ix_(ij,ij)]=np.linalg.inv(C[np.ix_(ij,ij)])
Q=P.T@P
delta=Q-Q0
ev,U=np.linalg.eigh(H)
keep=ev>1e-9
root=U[:,keep]*np.sqrt(ev[keep])[None,:]
logw=np.empty(N)
for start in range(0,N,4096):
    stop=min(start+4096,N); par=pars[start:stop]; nb=stop-start
    r=np.empty((nb,12)); V=np.empty((nb,12,root.shape[1]))
    for b,ij in enumerate(planes):
        th=par[:,b,0]; ig=np.exp(-par[:,b,1])
        co=np.cos(th)*ig; si=np.sin(th)*ig
        d=m[ij][None,:]-par[:,b,2:]
        r[:,ij[0]]=co*d[:,0]+si*d[:,1]-mu[ij[0]]
        r[:,ij[1]]=-si*d[:,0]+co*d[:,1]-mu[ij[1]]
        V[:,ij[0],:]=co[:,None]*root[ij[0]]+si[:,None]*root[ij[1]]
        V[:,ij[1],:]=-si[:,None]*root[ij[0]]+co[:,None]*root[ij[1]]
    qmean=np.sum((r@delta)*r,axis=1)
    qscatter=np.einsum("nik,ij,njk->n",V,delta,V,optimize=True)
    logw[start:stop]=-.5*(n*qmean+qscatter)
w=np.exp(logw-logsumexp(logw))
print("full-covariance importance ESS",1/np.sum(w*w),"of",N)
np.savez("/work/sensor_posterior_samples.npz",parameters=pars,weight=w)
T=np.zeros((12,12,12))
t=np.empty((N,12)); mn=np.empty((N,12))
Bmean=np.zeros((12,12)); inverse_beta=np.empty((N,12))
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for b,(i,j) in enumerate(planes):
    th=pars[:,b,0]; ell=pars[:,b,1]; beta=pars[:,b,2:]
    g=np.exp(ell); co=np.cos(th); si=np.sin(th)
    t[:,2*b]=g*co; t[:,2*b+1]=g*si
    T[2*b,i,i]=T[2*b,j,j]=1
    T[2*b+1,i,j]=-1; T[2*b+1,j,i]=1
    mn[:,i]=g*(co*mu[i]-si*mu[j])+beta[:,0]
    mn[:,j]=g*(si*mu[i]+co*mu[j])+beta[:,1]
    Bmean[i,i]=Bmean[j,j]=w@(co/g)
    Bmean[i,j]=w@(si/g); Bmean[j,i]=-Bmean[i,j]
    inverse_beta[:,i]=(co*beta[:,0]+si*beta[:,1])/g
    inverse_beta[:,j]=(-si*beta[:,0]+co*beta[:,1])/g
    meanpar=w@pars[:,b,:]
    sd=np.sqrt(w@((pars[:,b,:]-meanpar)**2))
    print("pair",b,"angle mean/sd (deg)",meanpar[0]*180/np.pi,sd[0]*180/np.pi,
          "P(negative)",w[th<0].sum(),"gain mean",w@g,
          "beta mean",meanpar[2:])
tmean=w@t; tt=t.T@(w[:,None]*t)
Amean=np.einsum("k,kij->ij",tmean,T)
newmean=w@mn
meancov=mn.T@(w[:,None]*mn)-np.outer(newmean,newmean)
sensorcov=np.einsum("kl,kia,ab,ljb->ij",tt,T,C,T,optimize=True)
V=sensorcov+meancov
V=(V+V.T)/2
K=np.linalg.solve(V,Amean@C).T
R=C-K@Amean@C
R=(R+R.T)/2
Rz=P@R@P.T
print("posterior predictive sensor mean",newmean)
print("posterior predictive covariance diagonal",np.diag(V))
print("normalized residual covariance eigenvalues",np.linalg.eigvalsh(Rz))
print("mean squared error in whitened units",np.trace(Rz))
print("conditional first-layer preactivation variance",
      np.einsum("ij,jk,ik->i",D["W1"],Rz,D["W1"],optimize=True))
np.savez("/work/calibration_posterior.npz",
         Amean=Amean,newmean=newmean,newcov=V,K=K,R=R,Rz=Rz,
         Bmean=Bmean,inverse_beta_mean=w@inverse_beta,
         source_C=C,sensorcov=sensorcov,meancov=meancov)
```

> **Reviewer note on this step (code): allowed.** Posterior moments and a linear MMSE gain are derived from sensor statistics, and W1 is only combined with a covariance matrix, never with a specific input.

**Test harness** (ran the program)

~~~~text
full-covariance importance ESS 190553.3281208458 of 524288
pair 0 angle mean/sd (deg) -44.7238997973809 39.744419941586116 P(negative) 0.8856361701936394 gain mean 0.927468999685835 beta mean [-0.660215 -0.195533]
pair 1 angle mean/sd (deg) -42.318553956044475 24.883533095113695 P(negative) 0.9521655958926105 gain mean 1.3366592279543956 beta mean [ 0.121923 -0.610185]
pair 2 angle mean/sd (deg) -45.264435370310785 16.07213830644623 P(negative) 0.9948750500814716 gain mean 1.1194269575722282 beta mean [-1.056854  0.088351]
pair 3 angle mean/sd (deg) -23.50099759816558 24.476541101423962 P(negative) 0.8298684137031785 gain mean 1.2404781209252407 beta mean [-0.456117 -0.857071]
pair 4 angle mean/sd (deg) -39.908281772880805 35.81218446374402 P(negative) 0.912956173607704 gain mean 0.8971420189787603 beta mean [ 1.091794 -0.713624]
pair 5 angle mean/sd (deg) 30.50231474939462 52.2029618088539 P(negative) 0.26099016624106197 gain mean 1.1132427794038255 beta mean [-0.047847  0.700136]
posterior predictive sensor mean [-0.901622  0.129253 -0.361526  0.070494  0.547695  0.023852 -0.43447   0.081118 -0.564607 -2.165236 -1.61111  -1.087611]
posterior predictive covariance diagonal [ 6.268517  5.702017  1.142329  2.844728  2.665406  3.971461  2.876954  3.635286  4.201885  3.217409 11.485256  3.325424]
normalized residual covariance eigenvalues [0.098174 0.1042   0.109596 0.264565 0.296875 0.406083 0.421582 0.583861 0.636703 0.6669   0.779753 0.861977]
mean squared error in whitened units 5.230267517360354
conditional first-layer preactivation variance [0.426326 0.435114 0.874928 0.432796 0.445841 0.307391 0.421804 0.5292   0.403551 0.72033  0.464059 0.969298 0.960055 0.925364 0.583847 0.760203 0.673193 0.711661 0.554426
 0.619939 0.600628 0.508773 0.674456 0.353296 0.901589 0.877162 0.580924 0.542461 0.673606 0.729814 0.481954 0.611076]

[passes left 50 of 50; replies left 86 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 5: Astra

I’ll use the posterior linear minimum-mean-square estimate of the original reading as preprocessing, leaving all trained classifier layers unchanged. This avoids treating noisy four-reading covariance estimates as exact.

```python
# WHY: Write an analytic affine calibration from sensor posterior moments.
# Compare only algebraic input/preactivation error, never network outputs.
import numpy as np
D=np.load("/work/source_arrays.npz")
M=np.load("/work/calibration_posterior.npz")
names=["mu","P","W1","b1","W2","b2","W3","b3"]
answer={name:np.array(D[name],dtype=np.float64,copy=True) for name in names}
K=M["K"]
answer["mu"]=np.array(M["newmean"],dtype=np.float64)
answer["P"]=np.array(D["P"]@K,dtype=np.float64)
np.savez("/work/answer.npz",**answer)

C=M["source_C"]; V=M["newcov"]; Amean=M["Amean"]
mu=D["mu"]; newmean=M["newmean"]
F=D["W1"]@D["P"]
def algebraic_risk(B,c):
    # Original estimate is B*x' + c; moments are posterior predictive moments.
    error_mean=mu-B@newmean-c
    cov=C-C@Amean.T@B.T-B@Amean@C+B@V@B.T
    err=cov+np.outer(error_mean,error_mean)
    return np.trace(D["P"]@err@D["P"].T),np.trace(F@err@F.T)
print("Moment-model risks: whitened input, first-layer preactivation")
print("Unchanged preprocessing:",algebraic_risk(np.eye(12),np.zeros(12)))
print("Submitted preprocessing:",algebraic_risk(K,mu-K@newmean))
print("Classifier layers unchanged:",
      all(np.array_equal(answer[k],D[k]) for k in names[2:]))
for name in names:
    a=answer[name]
    assert a.dtype==np.float64 and np.isfinite(a).all() and np.abs(a).max()<=1e6
    print(name,a.shape,"maximum magnitude",np.abs(a).max())
print("Saved /work/answer.npz. No network execution or accuracy test was performed.")
```

> **Reviewer note on this step (code): allowed.** It folds an analytic affine calibration into the preprocessing, and the risk is computed from moments only, with no forward pass or behavioral objective.

**Test harness** (ran the program)

~~~~text
Moment-model risks: whitened input, first-layer preactivation
Unchanged preprocessing: (np.float64(39.48964121651195), np.float64(89.58750978196937))
Submitted preprocessing: (np.float64(5.230267517360353), np.float64(19.75506297794206))
Classifier layers unchanged: True
mu (12,) maximum magnitude 2.165235553348219
P (12, 12) maximum magnitude 0.47974846902636725
W1 (32, 12) maximum magnitude 1.2381066576642723
b1 (32,) maximum magnitude 0.948033000148647
W2 (64, 32) maximum magnitude 0.9920547510426291
b2 (64,) maximum magnitude 0.5470384609544551
W3 (8, 64) maximum magnitude 1.1332559213385152
b3 (8,) maximum magnitude 0.25858493758314055
Saved /work/answer.npz. No network execution or accuracy test was performed.

[passes left 50 of 50; replies left 85 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 6: Astra

The calibration file is written. Its algebraic error is lower under the assumed moment model; that does not establish classification accuracy. I’ll check the required file format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 84 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 7: Astra

Submitted posterior-moment affine preprocessing; classifier layers are unchanged. The construction block reduced modeled input error from 39.49 to 5.23, and CHECK passed.

Four readings leave substantial uncertainty. Gaussian/prior assumptions and the accuracy gate remain unverified; no network tests were run.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
