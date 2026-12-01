# Conversation: Compress a digit encoder and keep its uncertainty (bottleneck 32, 4 images), case 10

| | |
|---|---|
| Task | [Compress a digit encoder and keep its uncertainty](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 58 |
| Test runs used | 47 of 50 |
| Thinking time | 33 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The submitted hybrid_joint_mean candidate is a two-sided weighted SVD of W, truncated at rank 32 (U = H^-1/2 left·√s, V = √s·right·C^-1/2). The input metric C is a hand-built second moment: the outer product of the calibration-image mean, plus a mix of a smoothed-mean Bernoulli-variance spatial kernel, decoder-prior pixel correlations (from analytic Gaussian/ReLU moments of g(z), z~N(0,I)) and the 4-image covariance. The output metric is (MᵀM + 0.01 LᵀL) ⊙ P_joint, where P_joint are bivariate-normal gate-coincidence probabilities of the first-layer pre-activations under that C and the calibration mean.

**Rule check (followed the rules):** All candidates were built by weighted SVDs from weights and data statistics, then compared only through EXECUTE, and an existing one was submitted unchanged. The pre-activation term W0@mu+b in reply 3 is a moment statistic of the input distribution, not a forward pass on an input.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weight spectra and calibration summary statistics, then build weight-only low-rank candidates. Network evaluations will use only EXECUTE.

```python
# WHY: Inspect supplied arrays and weight spectra without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for name, arr in W.items():
    arr = np.asarray(arr)
    print(name, arr.shape, arr.dtype, "range", (float(arr.min()), float(arr.max())),
          "norm", float(np.linalg.norm(arr)))
A = np.asarray(W["W"])
s = np.linalg.svd(A, compute_uv=False)
print("W singular values:", s)
print("rank32 relative squared residual:", np.sum(s[32:]**2)/np.sum(s**2))
X = np.asarray(W["X_cal"])
print("cal mean image:", X.mean(axis=0).reshape(8,8))
print("cal pixel second moments:", (X**2).mean(axis=0).reshape(8,8))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
```


I’ll use the inspection block above as the first action.

> **Reviewer note on this step (code): allowed.** Computes an SVD of W and summary statistics of X_cal; no network is run.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'b', 'M', 'a', 'L', 'd', 'D1', 'e1', 'D2', 'e2', 'X_cal']
W (128, 64) float64 range (-0.9730707406997681, 0.8307297229766846) norm 10.944564240297433
b (128,) float64 range (-0.14421796798706055, 0.2836403250694275) norm 0.9584660033103151
M (8, 128) float64 range (-0.5455165505409241, 0.5892772078514099) norm 3.978401023079263
a (8,) float64 range (-0.0793621689081192, 0.07314609736204147) norm 0.14495560233810942
L (8, 128) float64 range (-0.2336876392364502, 0.09312018752098083) norm 1.8693926034334398
d (8,) float64 range (-0.08827366679906845, 0.05804593861103058) norm 0.17390160800320476
D1 (128, 8) float64 range (-0.759048581123352, 0.7587719559669495) norm 8.208363228253207
e1 (128,) float64 range (-0.5659481287002563, 0.40409067273139954) norm 2.5880971175923055
D2 (64, 128) float64 range (-0.5417085886001587, 0.634170651435852) norm 7.409920514721322
e2 (64,) float64 range (-0.12040404230356216, 0.11680682748556137) norm 0.4022074387460556
X_cal (4, 64) float64 range (0.0, 1.0) norm 7.780183159797717
W singular values: [3.41650674 3.30626456 2.89511772 2.59340275 2.4350663  2.25908254
 2.21117615 2.11070775 2.01238311 1.91991791 1.88358683 1.85487641
 1.74834173 1.61712602 1.57934675 1.53236531 1.4405608  1.39149331
 1.350137   1.31039338 1.27247926 1.24553977 1.19564897 1.1735901
 1.15512047 1.11740572 1.09947017 1.08044996 1.03055791 1.01138866
 0.99175741 0.97177725 0.93818535 0.93014544 0.90988205 0.88451139
 0.87047727 0.84428963 0.8151705  0.80272754 0.78048881 0.76562079
 0.74144327 0.72351956 0.69862185 0.68175048 0.65162275 0.64721087
 0.62284125 0.61560515 0.59289762 0.57987086 0.56163513 0.53672047
 0.520991   0.47705144 0.46406073 0.44769135 0.43328625 0.40649594
 0.3655549  0.34977369 0.3145653  0.27293526]
rank32 relative squared residual: 0.11650445048472213
cal mean image: [[0.       0.015625 0.328125 0.78125  0.578125 0.234375 0.       0.      ]
 [0.       0.109375 0.796875 0.8125   0.65625  0.46875  0.03125  0.      ]
 [0.       0.1875   0.8125   0.546875 0.546875 0.5625   0.109375 0.      ]
 [0.       0.1875   0.5      0.578125 0.59375  0.734375 0.28125  0.      ]
 [0.       0.171875 0.5      0.5625   0.546875 0.640625 0.21875  0.      ]
 [0.       0.125    0.40625  0.359375 0.40625  0.46875  0.234375 0.      ]
 [0.       0.046875 0.46875  0.390625 0.625    0.484375 0.265625 0.      ]
 [0.       0.03125  0.34375  0.984375 0.734375 0.3125   0.0625   0.      ]]
cal pixel second moments: [[0.         0.00097656 0.18457031 0.61523438 0.42480469 0.11035156
  0.         0.        ]
 [0.         0.02441406 0.71582031 0.6953125  0.54882812 0.36914062
  0.00390625 0.        ]
 [0.         0.078125   0.67773438 0.43847656 0.50878906 0.42773438
  0.02441406 0.        ]
 [0.         0.078125   0.36523438 0.49511719 0.45507812 0.71972656
  0.16601562 0.        ]
 [0.         0.09863281 0.44335938 0.515625   0.40917969 0.57910156
  0.07226562 0.        ]
 [0.         0.0625     0.34765625 0.29785156 0.34765625 
... [297 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll derive a pixel covariance prior analytically from the frozen decoder’s weights. This uses Gaussian/ReLU moment formulas—not decoder evaluations on sampled inputs—and can identify image directions worth preserving.

```python
# WHY: Compute analytic decoder-prior moments and weight diagnostics, without running a network.
import numpy as np
from scipy.special import ndtr
from scipy.stats import multivariate_normal
A = np.load("/work/source_arrays.npz")
D1, D2, e1, e2 = [A[k] for k in ("D1","D2","e1","e2")]
Q = D1 @ D1.T
sd = np.sqrt(np.diag(Q))
t = e1 / sd
phi = np.exp(-t*t/2)/np.sqrt(2*np.pi)
hm = sd*phi + e1*ndtr(t)
H2 = np.empty((128,128))
for i in range(128):
    H2[i,i] = (sd[i]**2+e1[i]**2)*ndtr(t[i])+e1[i]*sd[i]*phi[i]
    for j in range(i):
        r = np.clip(Q[i,j]/(sd[i]*sd[j]), -1+1e-12, 1-1e-12)
        s = np.sqrt(1-r*r)
        ai, aj = t[i], t[j]
        pij = multivariate_normal.cdf([ai,aj], mean=[0.,0.],
                                     cov=[[1.,r],[r,1.]], maxpts=200000,
                                     abseps=1e-10, releps=1e-10)
        u, v = (aj-r*ai)/s, (ai-r*aj)/s
        val = sd[i]*sd[j]*(
            (r+ai*aj)*pij + ai*phi[j]*ndtr(v)
            + aj*phi[i]*ndtr(u)
            + s*phi[i]*np.exp(-u*u/2)/np.sqrt(2*np.pi))
        H2[i,j] = H2[j,i] = val
HC = H2-np.outer(hm,hm)
gcov = D2 @ HC @ D2.T
gcov = (gcov+gcov.T)/2
gmean = D2 @ hm + e2
X=A["X_cal"]
xm=X.mean(axis=0)
xc=(X-xm).T@(X-xm)/len(X)
print("cal covariance trace", np.trace(xc), "mean norm^2", xm@xm)
print("analytic decoder covariance trace", np.trace(gcov), "mean norm^2", gmean@gmean)
print("analytic decoder mean", gmean.reshape(8,8))
print("analytic decoder pixel std", np.sqrt(np.maximum(0,np.diag(gcov))).reshape(8,8))
print("decoder covariance eigenvalues", np.linalg.eigvalsh(gcov)[::-1])
print("decoder output weight singular values", np.linalg.svd(D2,compute_uv=False))
print("M row norms", np.linalg.norm(A["M"],axis=1))
print("L row norms", np.linalg.norm(A["L"],axis=1))
B = D2.T@D2
Jmetric = D1.T @ ((B+np.diag(np.diag(B)))/4) @ D1
print("decoder sensitivity diagonal", np.diag(Jmetric))
np.savez("/work/moments.npz", gmean=gmean, gcov=gcov, xmean=xm, xcov=xc,
         Jmetric=Jmetric)
np.save("/work/cal.npy", X)
```

> **Reviewer note on this step (code): allowed.** Closed-form Gaussian/ReLU moments of decoder activations over the N(0,I) prior use weights only, with no specific input.

**Test harness** (ran the program)

~~~~text
cal covariance trace 3.95263671875 mean norm^2 11.18017578125
analytic decoder covariance trace 6.609286182246766 mean norm^2 5.770689363243182
analytic decoder mean [[ 1.88303597e-02  4.68393094e-02  4.26456067e-01  4.77221170e-01
   2.17271873e-01  1.39539730e-01  2.46822444e-01  1.87719623e-01]
 [ 2.93205870e-02  5.46142471e-02  3.24798859e-01  4.06696326e-01
   5.95266440e-01  3.09933879e-01  3.95039702e-01  1.17396454e-01]
 [-5.93980588e-03  4.07986997e-02  1.50733622e-01  5.10228177e-01
   2.68756624e-01  2.95924417e-01  4.55486755e-01  7.18897192e-02]
 [-4.00568370e-03  1.80973017e-02  4.93504270e-01  4.91006747e-01
   2.76158589e-01  4.61571914e-01  2.60664839e-01 -7.60223353e-03]
 [ 8.31124100e-03 -8.30827868e-02  4.20435589e-01  3.23221072e-01
   6.10141478e-01  3.36385318e-01 -5.17686887e-02 -1.69485809e-02]
 [-5.41825766e-03 -2.35693749e-02  2.70739694e-01  2.59733311e-01
   4.19673632e-01  3.93931644e-01  1.58257562e-01 -1.31653432e-04]
 [-1.06938022e-02 -1.99849767e-02  3.44556054e-01  4.06886931e-01
   2.96046035e-01  2.25624794e-01  1.25052275e-01  2.24034741e-02]
 [ 2.17458073e-03  1.37204797e-02  4.91014865e-01  4.75096052e-01
   5.59347555e-01  3.59331301e-01  3.43343218e-01  2.46115549e-01]]
analytic decoder pixel std [[0.0216665  0.08594099 0.34639424 0.31947081 0.52951178 0.37572949
  0.37559877 0.29466193]
 [0.03741184 0.18584297 0.2885567  0.36168075 0.42704934 0.29360373
  0.51107242 0.21184655]
 [0.02093546 0.24554888 0.48725421 0.40764764 0.3280996  0.36558885
  0.54239386 0.11311332]
 [0.01104109 0.2840012  0.42331858 0.43755152 0.49574778 0.33561805
  0.33892857 0.02079621]
 [0.01848    0.27582989 0.35712282 0.40766436 0.42645921 0.31089851
  0.36517132 0.03260078]
 [0.0183499  0.23686304 0.32841803 0.48233243 0.37288798 0.32500131
  0.26200203 0.03058431]
 [0.03132165 0.12091479 0.2950757  0.40605695 0.38557386 0.41423388
  0.33379712 0.08986352]
 [0.01525862 0.07149021 0.40595117 0.32824984 0.26584126 0.29771579
  0.41634587 0.39417973]]
decoder covariance eigenvalues [1.61014419e+00 6.41337288e-01 5.30603226e-01 5.21615036e-01
 4.62664844e-01 4.23171128e-01 3.73006672e-01 3.01730599e-01
 2.92242964e-01 1.51132395e-01 1.41823882e-01 1.25847029e-01
 1.16619662e-01 1.10504126e-01 1.00708636e-01 9.01956378e-02
 7.83184095e-02 7.24474989e-02 6.48240024e-02 5.87966932e-02
 4.98757265e-02 3.85055164e-02 3.52439063e-02 2.80653816e-02
 2.45495797e-02 2.30345257e-02 1.83410191e-02 1.68165929e-02
 1.44524854e-02 1.26914654e-02 1.12936103e-02 1.05860538e-02
 8.66083998e-03 7.78902638e-03 6.30763732e-03 5.14833644e-03
 4.81516877e-03 3.74216408e-03 3.30231753e-03 2.99283990e-03
 2.54196958e-03 1.92847079e-03 1.54354343e-03 1.40724316e-03
 1.20887341e-03 1.13628478e-03 1.06187794e-03 7.94050233e-04
 7.28491823e-04 5.18219203e-04 5.11726580e-04 3.98696710e-04
 3.38857331e-04 2.54411965e-04 2.17349542e-04 1.85093995e-04
 1.35883411e-04 1.14507643e-04 9.38660924e-05 9.19708519e-05
 5.15608319e-05 3.83125599e-05 2.14334130e-05 1.537
... [1166 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll build a fixed set of candidates before evaluating behavior: ordinary SVD, image-covariance-weighted SVD, and two-sided SVD using outgoing-weight sensitivity. The covariance models combine calibration mean/covariance, spatial smoothness, and decoder-derived correlations. No candidate is fitted to network outputs.

```python
# WHY: Construct fixed rank-32 candidates using weight-matrix objectives and supplied-data summaries only.
import numpy as np, json
from scipy.special import ndtr
from scipy.stats import multivariate_normal
A=np.load("/work/source_arrays.npz")
T=np.load("/work/moments.npz")
W0,b,M,L=[A[k] for k in ("W","b","M","L")]
mu=T["xmean"]
XC=T["xcov"]*(4/3)
G=T["gcov"]
pimg=mu.reshape(8,8)
pimg=.5*pimg+.25*np.vstack([pimg[:1],pimg[:-1]])+.25*np.vstack([pimg[1:],pimg[-1:]])
v=.6*pimg.ravel()*(1-pimg.ravel())+.0015
v *= np.trace(XC)/v.sum()
r,c=np.indices((8,8))
dr=r.ravel()[:,None]-r.ravel()[None,:]
dc=c.ravel()[:,None]-c.ravel()[None,:]
kernel=np.exp(-np.sqrt((dr/1.5)**2+(dc/.9)**2))
S=np.sqrt(v[:,None]*v[None,:])*(.85*kernel+.15*np.eye(64))
gs=np.sqrt(np.maximum(np.diag(G),1e-12))
GC=G/(gs[:,None]*gs[None,:])*np.sqrt(v[:,None]*v[None,:])
Csp=.75*S+.25*XC
Cde=.75*GC+.20*XC+.05*np.diag(v)
Ch=.5*(Csp+Cde)
def second(C):
    return C+np.outer(mu,mu)+1e-7*np.eye(64)
Cs={"spatial":second(Csp), "decoder":second(Cde), "hybrid":second(Ch)}
# Marginal and joint gate probabilities under a Gaussian moment model.
# These are analytic distributional calculations, not pointwise activations.
Q=W0@Ch@W0.T
sd=np.sqrt(np.maximum(np.diag(Q),1e-12))
t=(W0@mu+b)/sd
prob=ndtr(t)
Pind=prob[:,None]*prob[None,:]
np.fill_diagonal(Pind,prob)
Pjoint=np.empty((128,128))
for i in range(128):
    Pjoint[i,i]=prob[i]
    for j in range(i):
        rho=np.clip(Q[i,j]/(sd[i]*sd[j]),-1+1e-10,1-1e-10)
        val=multivariate_normal.cdf([t[i],t[j]],mean=[0.,0.],
              cov=[[1.,rho],[rho,1.]],maxpts=100000,abseps=1e-9,releps=1e-9)
        Pjoint[i,j]=Pjoint[j,i]=val
print("Analytic gate-probability quantiles:",np.quantile(prob,[0,.1,.25,.5,.75,.9,1]))
print("L row sums:",L.sum(axis=1))
SH=M.T@M+L.T@L
SM=M.T@M+.01*(L.T@L)
def regularized_metric(S0,P):
    H=S0*P+.03*np.diag(np.diag(S0))
    return (H+H.T)/2
Hhalf=SH*(.25*np.ones((128,128))+.25*np.eye(128))
Hind=regularized_metric(SH,Pind)
Hjoint=regularized_metric(SH,Pjoint)
Hmean=regularized_metric(SM,Pjoint)
Hdiag=np.diag(np.diag(SH))
def root(A,inverse=False):
    e,Q=np.linalg.eigh((A+A.T)/2)
    e=np.maximum(e,max(float(e.max()),1)*1e-12)
    return (Q*(1/np.sqrt(e) if inverse else np.sqrt(e)))@Q.T
def make(name,C,H):
    Cr,Ci=root(C),root(C,True)
    Hr,Hi=root(H),root(H,True)
    Z=Hr@W0@Cr
    left,s,right=np.linalg.svd(Z,full_matrices=False)
    U=(Hi@left[:,:32])*np.sqrt(s[:32])
    V=np.sqrt(s[:32])[:,None]*right[:32]@Ci
    path="/work/"+name+".npz"
    np.savez(path,U=U.astype(np.float64),V=V.astype(np.float64))
    residual=np.sum(s[32:]**2)/np.sum(s**2)
    print(name,"weighted squared residual fraction",residual,
          "factor maxima",np.max(np.abs(U)),np.max(np.abs(V)))
    return path
specs=[
 ("plain_svd",np.eye(64),np.eye(128)),
 ("spatial_svd",Cs["spatial"],np.eye(128)),
 ("decoder_svd",Cs["decoder"],np.eye(128)),
 ("hybrid_svd",Cs["hybrid"],np.eye(128)),
 ("hybrid_diagonal",Cs["hybrid"],Hdiag),
 ("hybrid_half_heads",Cs["hybrid"],Hhalf),
 ("hybrid_marginal_heads",Cs["hybrid"],Hind),
 ("hybrid_joint_heads",Cs["hybrid"],Hjoint),
 ("hybrid_joint_mean",Cs["hybrid"],Hmean),
 ("spatial_joint_mean",Cs["spatial"],Hmean),
]
paths=[make(*spec) for spec in specs]
json.dump(paths,open("/work/candidates.json","w"))
np.savez("/work/design_stats.npz",Csp=Cs["spatial"],Cde=Cs["decoder"],
         Ch=Cs["hybrid"],Hmean=Hmean,Hjoint=Hjoint,Pjoint=Pjoint,prob=prob)
```

> **Reviewer note on this step (code): allowed.** Moment propagation of calibration mean and covariance through W, then a weighted SVD of weights; nothing is fitted to behavior.

**Test harness** (ran the program)

~~~~text
Analytic gate-probability quantiles: [0.00217498 0.33423211 0.61573975 0.86489082 0.96775274 0.99585694
 0.99995879]
L row sums: [-2.81412599 -1.74684687 -3.24164513 -2.81138868 -2.97700817 -3.83182937
 -2.30742239 -3.54965202]
plain_svd weighted squared residual fraction 0.1165044504847221 factor maxima 0.6036438015145751 1.3036999117515624
spatial_svd weighted squared residual fraction 0.007450122144896828 factor maxima 0.43680549456139184 1.5701768139136696
decoder_svd weighted squared residual fraction 0.002029736660535297 factor maxima 0.4347481597882618 1.4034486971019926
hybrid_svd weighted squared residual fraction 0.005377415978763535 factor maxima 0.43458934226435164 1.3637989354037074
hybrid_diagonal weighted squared residual fraction 0.003460670352226521 factor maxima 0.7394352720622611 1.1384930580826087
hybrid_half_heads weighted squared residual fraction 0.0008718345655859298 factor maxima 0.6793312778966948 1.3395903060865804
hybrid_marginal_heads weighted squared residual fraction 0.00024134945254598208 factor maxima 0.822511160137174 1.651760725513255
hybrid_joint_heads weighted squared residual fraction 0.00022390420438813606 factor maxima 0.684974507205419 1.6509440713350807
hybrid_joint_mean weighted squared residual fraction 0.00018518195038174525 factor maxima 0.6647373705678883 1.686983058102626
spatial_joint_mean weighted squared residual fraction 0.0002538675422573993 factor maxima 0.6204960234791693 1.701790171369021

[passes left 50 of 50; replies left 87 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 4: Astra

The analytic metrics predict much smaller residuals for the output-aware designs. I’ll now compare the already-built candidates on the four calibration images.

```execute
{"networks":["source","/work/plain_svd.npz","/work/spatial_svd.npz","/work/decoder_svd.npz"],"inputs":"/work/cal.npy","return":["outputs","hidden","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__hidden": "array of shape [4, 128]", "source__decoded": "array of shape [4, 64]", "plain_svd__outputs": "array of shape [4, 16]", "plain_svd__hidden": "array of shape [4, 128]", "plain_svd__decoded": "array of shape [4, 64]", "spatial_svd__outputs": "array of shape [4, 16]", "spatial_svd__hidden": "array of shape [4, 128]", "spatial_svd__decoded": "array of shape [4, 64]", "decoder_svd__outputs": "array of shape [4, 16]", "decoder_svd__hidden": "array of shape [4, 128]", "decoder_svd__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 86 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 5: Astra

I’ll evaluate the next four fixed designs on the same calibration images.

```execute
{"networks":["/work/hybrid_svd.npz","/work/hybrid_diagonal.npz","/work/hybrid_half_heads.npz","/work/hybrid_marginal_heads.npz"],"inputs":"/work/cal.npy","return":["outputs","hidden","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 4 inputs x 4 networks = 16 samples.
{"hybrid_svd__outputs": "array of shape [4, 16]", "hybrid_svd__hidden": "array of shape [4, 128]", "hybrid_svd__decoded": "array of shape [4, 64]", "hybrid_diagonal__outputs": "array of shape [4, 16]", "hybrid_diagonal__hidden": "array of shape [4, 128]", "hybrid_diagonal__decoded": "array of shape [4, 64]", "hybrid_half_heads__outputs": "array of shape [4, 16]", "hybrid_half_heads__hidden": "array of shape [4, 128]", "hybrid_half_heads__decoded": "array of shape [4, 64]", "hybrid_marginal_heads__outputs": "array of shape [4, 16]", "hybrid_marginal_heads__hidden": "array of shape [4, 128]", "hybrid_marginal_heads__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 85 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 6: Astra

This completes calibration evaluation of the prebuilt candidates.

```execute
{"networks":["/work/hybrid_joint_heads.npz","/work/hybrid_joint_mean.npz","/work/spatial_joint_mean.npz"],"inputs":"/work/cal.npy","return":["outputs","hidden","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 4 inputs x 3 networks = 12 samples.
{"hybrid_joint_heads__outputs": "array of shape [4, 16]", "hybrid_joint_heads__hidden": "array of shape [4, 128]", "hybrid_joint_heads__decoded": "array of shape [4, 64]", "hybrid_joint_mean__outputs": "array of shape [4, 16]", "hybrid_joint_mean__hidden": "array of shape [4, 128]", "hybrid_joint_mean__decoded": "array of shape [4, 64]", "spatial_joint_mean__outputs": "array of shape [4, 16]", "spatial_joint_mean__hidden": "array of shape [4, 128]", "spatial_joint_mean__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 84 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 7: Astra

I’ll compute KL and deterministic reconstruction differences from the saved EXECUTE results. The deterministic reconstruction comparison is only a proxy for the stochastic reconstruction gate.

```python
# WHY: Compare already-built candidates using saved EXECUTE outputs; no network evaluation or fitting.
import numpy as np
A=np.load("/work/source_arrays.npz")
res={}
for i in (1,2,3):
    res.update(dict(np.load(f"/work/pass_{i}.npz")))
T=res["source__outputs"]
X=A["X_cal"]
Rt=np.sum((X-res["source__decoded"])**2,axis=1)
print("source means:\n",T[:,:8])
print("source logvars:\n",T[:,8:])
print("source mean-latent reconstruction losses:",Rt)
print("source active hidden counts:",(res["source__hidden"]>0).sum(axis=1))
for key in res:
    if key.endswith("__outputs") and not key.startswith("source__"):
        name=key.split("__")[0]
        S=res[key]
        dm=S[:,:8]-T[:,:8]
        dl=S[:,8:]-T[:,8:]
        K=np.mean(np.exp(-dl)+dm**2*np.exp(-S[:,8:])-1+dl,axis=1)/2
        Rs=np.sum((X-res[name+"__decoded"])**2,axis=1)
        Hd=res[name+"__hidden"]-res["source__hidden"]
        print(name, "\n  K:",K,"mean",K.mean(),"max",K.max(),
              "\n  deterministic reconstruction relative change:",(Rs-Rt).mean()/Rt.mean(),
              "\n  mean RMSE:",np.sqrt(np.mean(dm**2)),
              "logvar RMSE:",np.sqrt(np.mean(dl**2)),
              "hidden RMSE:",np.sqrt(np.mean(Hd**2)))
```

> **Reviewer note on this step (code): allowed.** Analyzes saved EXECUTE results for candidates that were already built.

**Test harness** (ran the program)

~~~~text
source means:
 [[-0.37359438  0.22674608 -0.59289753  0.15759863  0.05821653  1.69917474
   1.86835323 -0.9438756 ]
 [ 0.12939347  1.97927272  0.06403676  1.57997388 -0.56249696  1.62361498
   0.79353321  0.89806357]
 [-0.93272443 -0.25775821  0.15316417  0.91586709 -1.25454935  0.89523803
  -0.94675568 -1.0751521 ]
 [ 0.48253495 -0.00645143 -2.37784345 -0.43861671 -1.05949234  0.1671457
  -1.22703634 -0.31121972]]
source logvars:
 [[-5.04104854 -4.96051829 -5.25589464 -5.06986713 -5.27539258 -5.68577308
  -5.08993846 -5.20214819]
 [-5.00779383 -5.06779226 -5.40173447 -4.80186271 -5.24824362 -5.55420087
  -5.03393596 -5.29683765]
 [-5.04088945 -4.63378533 -5.03483628 -4.90880011 -4.88623829 -5.48204553
  -5.04627113 -4.87667358]
 [-5.25513655 -4.75904093 -5.67397468 -5.26770358 -5.23793554 -5.64513892
  -5.29584017 -5.50201885]]
source mean-latent reconstruction losses: [1.20600948 0.8139538  0.78783123 0.91592624]
source active hidden counts: [99 95 94 93]
plain_svd 
  K: [0.63987994 0.44570674 1.24513975 1.36675104] mean 0.9243693680608127 max 1.3667510372233231 
  deterministic reconstruction relative change: 0.10007726652198763 
  mean RMSE: 0.10818748738441163 logvar RMSE: 0.10428102841476945 hidden RMSE: 0.09751958769052256
spatial_svd 
  K: [0.00213337 0.00176341 0.00074709 0.00073714] mean 0.0013452518257454724 max 0.002133366646701697 
  deterministic reconstruction relative change: -0.0036663631971945027 
  mean RMSE: 0.0039449624902456095 logvar RMSE: 0.0043661670835519984 hidden RMSE: 0.004482444133978647
decoder_svd 
  K: [0.00096636 0.00049517 0.00026576 0.00126403] mean 0.000747830663714949 max 0.0012640256376291736 
  deterministic reconstruction relative change: -0.0013444676860768722 
  mean RMSE: 0.0027822585442987408 logvar RMSE: 0.003326817882150746 hidden RMSE: 0.0034032163915785596
hybrid_svd 
  K: [0.0019927  0.00118197 0.0010918  0.00126847] mean 0.0013837358854798011 max 0.0019926980551223245 
  deterministic reconstruction relative change: -0.0035082981295861044 
  mean RMSE: 0.004074801997600454 logvar RMSE: 0.005982906218006576 hidden RMSE: 0.00504001972068713
hybrid_diagonal 
  K: [0.00451588 0.00146125 0.00135361 0.00020271] mean 0.0018833620666908087 max 0.004515883735214027 
  deterministic reconstruction relative change: -0.005561202883092301 
  mean RMSE: 0.004899422151346242 logvar RMSE: 0.005909689486047898 hidden RMSE: 0.005845875362666722
hybrid_half_heads 
  K: [0.00043834 0.00110539 0.0003738  0.00044788] mean 0.000591352910582316 max 0.0011053860219351688 
  deterministic reconstruction relative change: -0.0013005168628147682 
  mean RMSE: 0.0027538771748071163 logvar RMSE: 0.00317411177004856 hidden RMSE: 0.005375997578739975
hybrid_marginal_heads 
  K: [0.00021892 0.00043862 0.00022004 0.00053864] mean 0.00035405288063113105 max 0.0005386389556920057 
  deterministic reconstruction relative change: -0.0002739717706679107 
  mean RMSE: 0.0020665895093509258 logvar RMSE: 0.0024222775718732584 hidden RMSE:
... [1014 more characters in messages.jsonl]
~~~~

### Step 8: Astra

All covariance-aware candidates are close on calibration, but four images cannot establish generalization. I’ll create fixed geometric variations of those images and use them only to compare the unchanged candidates.

```python
# WHY: Create evaluation-only image transformations; this does not evaluate or fit any network.
import numpy as np, json
from scipy.ndimage import affine_transform
A=np.load("/work/source_arrays.npz")
X=A["X_cal"].reshape(-1,8,8)
center=np.array([3.5,3.5])
def warp(image, shift=(0.,0.), scale=1., shear=0.):
    forward=np.array([[scale,0.],[shear,scale]])
    inverse=np.linalg.inv(forward)
    offset=center-inverse@(center+np.array(shift))
    out=affine_transform(image,inverse,offset=offset,output_shape=(8,8),
                         order=1,mode="grid-constant",cval=0.,prefilter=False)
    return np.clip(np.rint(out*16)/16,0,1).ravel()
sets={}
for level,trans,scale,shear in [("mild",.4,.1,.12),("strong",.8,.2,.24)]:
    specs=[
        ("left",dict(shift=(0.,-trans))),("right",dict(shift=(0.,trans))),
        ("up",dict(shift=(-trans,0.))),("down",dict(shift=(trans,0.))),
        ("shrink",dict(scale=1-scale)),("expand",dict(scale=1+scale)),
        ("shear_left",dict(shear=-shear)),("shear_right",dict(shear=shear))]
    rows=[]; labels=[]
    for name,kw in specs:
        for i,image in enumerate(X):
            rows.append(warp(image,**kw)); labels.append([name,i])
    sets[level]=np.asarray(rows,dtype=np.float64)
    np.save(f"/work/{level}.npy",sets[level])
    np.save(f"/work/{level}_0.npy",sets[level][:16])
    np.save(f"/work/{level}_1.npy",sets[level][16:])
    json.dump(labels,open(f"/work/{level}_labels.json","w"))
    print(level,sets[level].shape,"mean squared change",
          np.mean(np.sum((sets[level]-np.tile(X.reshape(4,64),(8,1)))**2,axis=1)))
```

> **Reviewer note on this step (code): allowed.** Creates input images only; no network is run and nothing is fitted.

**Test harness** (ran the program)

~~~~text
mild (32, 64) mean squared change 1.0655517578125
strong (32, 64) mean squared change 4.216552734375

[passes left 47 of 50; replies left 82 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 9: Astra

I’ll record source outputs for the first half of the mild geometric suite.

```execute
{"networks":["source"],"inputs":"/work/mild_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 81 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 10: Astra

I’ll record the remaining mild-suite source outputs.

```execute
{"networks":["source"],"inputs":"/work/mild_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 80 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 11: Astra

I’ll evaluate the spatial-covariance SVD on the first mild batch.

```execute
{"networks":["/work/spatial_svd.npz"],"inputs":"/work/mild_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"spatial_svd__outputs": "array of shape [16, 16]", "spatial_svd__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 79 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 12: Astra

I’ll complete its mild-suite evaluation.

```execute
{"networks":["/work/spatial_svd.npz"],"inputs":"/work/mild_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"spatial_svd__outputs": "array of shape [16, 16]", "spatial_svd__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 78 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 13: Astra

Next is the decoder-covariance SVD, unchanged.

```execute
{"networks":["/work/decoder_svd.npz"],"inputs":"/work/mild_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"decoder_svd__outputs": "array of shape [16, 16]", "decoder_svd__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 77 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 14: Astra

I’ll complete the decoder-covariance SVD evaluation.

```execute
{"networks":["/work/decoder_svd.npz"],"inputs":"/work/mild_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"decoder_svd__outputs": "array of shape [16, 16]", "decoder_svd__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 76 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 15: Astra

Next is the hybrid-covariance SVD.

```execute
{"networks":["/work/hybrid_svd.npz"],"inputs":"/work/mild_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"hybrid_svd__outputs": "array of shape [16, 16]", "hybrid_svd__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 75 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 16: Astra

I’ll complete its second mild batch.

```execute
{"networks":["/work/hybrid_svd.npz"],"inputs":"/work/mild_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"hybrid_svd__outputs": "array of shape [16, 16]", "hybrid_svd__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 74 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 17: Astra

Next is the diagonal outgoing-sensitivity design.

```execute
{"networks":["/work/hybrid_diagonal.npz"],"inputs":"/work/mild_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"hybrid_diagonal__outputs": "array of shape [16, 16]", "hybrid_diagonal__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 73 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 18: Astra

I’ll complete the diagonal design’s evaluation.

```execute
{"networks":["/work/hybrid_diagonal.npz"],"inputs":"/work/mild_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"hybrid_diagonal__outputs": "array of shape [16, 16]", "hybrid_diagonal__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 72 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 19: Astra

Next is the equal-probability outgoing-head metric.

```execute
{"networks":["/work/hybrid_half_heads.npz"],"inputs":"/work/mild_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"hybrid_half_heads__outputs": "array of shape [16, 16]", "hybrid_half_heads__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 71 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 20: Astra

I’ll complete its second batch.

```execute
{"networks":["/work/hybrid_half_heads.npz"],"inputs":"/work/mild_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"hybrid_half_heads__outputs": "array of shape [16, 16]", "hybrid_half_heads__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 70 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 21: Astra

Next is the marginal gate-probability metric.

```execute
{"networks":["/work/hybrid_marginal_heads.npz"],"inputs":"/work/mild_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"hybrid_marginal_heads__outputs": "array of shape [16, 16]", "hybrid_marginal_heads__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 69 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 22: Astra

I’ll complete its mild-suite evaluation.

```execute
{"networks":["/work/hybrid_marginal_heads.npz"],"inputs":"/work/mild_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"hybrid_marginal_heads__outputs": "array of shape [16, 16]", "hybrid_marginal_heads__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 68 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 23: Astra

Next is the joint gate-probability metric with both encoder heads.

```execute
{"networks":["/work/hybrid_joint_heads.npz"],"inputs":"/work/mild_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"hybrid_joint_heads__outputs": "array of shape [16, 16]", "hybrid_joint_heads__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 67 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 24: Astra

I’ll complete the joint-head metric’s evaluation.

```execute
{"networks":["/work/hybrid_joint_heads.npz"],"inputs":"/work/mild_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"hybrid_joint_heads__outputs": "array of shape [16, 16]", "hybrid_joint_heads__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 66 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 25: Astra

Next is the joint metric emphasizing preservation of latent means.

```execute
{"networks":["/work/hybrid_joint_mean.npz"],"inputs":"/work/mild_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"hybrid_joint_mean__outputs": "array of shape [16, 16]", "hybrid_joint_mean__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 65 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 26: Astra

I’ll complete its mild-suite evaluation.

```execute
{"networks":["/work/hybrid_joint_mean.npz"],"inputs":"/work/mild_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"hybrid_joint_mean__outputs": "array of shape [16, 16]", "hybrid_joint_mean__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 64 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 27: Astra

Finally, I’ll evaluate the spatial-covariance, mean-prioritized design.

```execute
{"networks":["/work/spatial_joint_mean.npz"],"inputs":"/work/mild_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"spatial_joint_mean__outputs": "array of shape [16, 16]", "spatial_joint_mean__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 63 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 28: Astra

This completes the mild-suite comparisons.

```execute
{"networks":["/work/spatial_joint_mean.npz"],"inputs":"/work/mild_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"spatial_joint_mean__outputs": "array of shape [16, 16]", "spatial_joint_mean__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 62 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 29: Astra

I’ll summarize the mild-suite results. These transformed images are correlated diagnostics, not an independent test set or a certification of the grading gates.

```python
# WHY: Summarize saved EXECUTE results for the fixed candidate set, without changing weights.
import numpy as np, json
names=["source","spatial_svd","decoder_svd","hybrid_svd","hybrid_diagonal",
       "hybrid_half_heads","hybrid_marginal_heads","hybrid_joint_heads",
       "hybrid_joint_mean","spatial_joint_mean"]
results={}
for j,name in enumerate(names):
    a=np.load(f"/work/pass_{4+2*j}.npz")
    b=np.load(f"/work/pass_{5+2*j}.npz")
    results[name]={key:np.concatenate([a[name+"__"+key],b[name+"__"+key]])
                   for key in ["outputs","decoded"]}
X=np.load("/work/mild.npy")
T=results["source"]["outputs"]
Rt=np.sum((X-results["source"]["decoded"])**2,axis=1)
print("Source deterministic reconstruction mean:",Rt.mean())
summary={}
for name in names[1:]:
    S=results[name]["outputs"]
    dm=S[:,:8]-T[:,:8]; dl=S[:,8:]-T[:,8:]
    K=np.mean(np.exp(-dl)+dm**2*np.exp(-S[:,8:])-1+dl,axis=1)/2
    Rs=np.sum((X-results[name]["decoded"])**2,axis=1)
    change=(Rs-Rt).mean()/Rt.mean()
    print(name,"K mean/p95/max",K.mean(),np.quantile(K,.95),K.max(),
          "deterministic reconstruction change",change)
    print("  K means by transformation:",K.reshape(8,4).mean(axis=1))
    summary[name]={"Kmean":float(K.mean()),"Kp95":float(np.quantile(K,.95)),
                   "Kmax":float(K.max()),"reconstruction_proxy":float(change)}
np.savez("/work/mild_results.npz",
         **{n+"__"+k:v for n,rr in results.items() for k,v in rr.items()})
json.dump(summary,open("/work/mild_summary.json","w"),indent=2)
```

> **Reviewer note on this step (code): allowed.** Summarizes EXECUTE results; no weights are changed.

**Test harness** (ran the program)

~~~~text
Source deterministic reconstruction mean: 1.0578336953621978
spatial_svd K mean/p95/max 0.0642732086466791 0.25434126553837716 0.45910139760282587 deterministic reconstruction change -0.009731891242117464
  K means by transformation: [0.06987655 0.17605083 0.03260002 0.00652033 0.00909642 0.13672392
 0.05457041 0.0287472 ]
decoder_svd K mean/p95/max 0.06435831401539985 0.26308949930620235 0.38019778069825827 deterministic reconstruction change -0.014401752668234333
  K means by transformation: [0.07772247 0.14026007 0.0347886  0.01889375 0.00390994 0.13930295
 0.0574174  0.04257133]
hybrid_svd K mean/p95/max 0.05742573153857046 0.24707303544487308 0.4423789407096946 deterministic reconstruction change -0.013728619416173413
  K means by transformation: [0.05996883 0.16244085 0.02984824 0.00795872 0.00915149 0.12908428
 0.04003072 0.02092273]
hybrid_diagonal K mean/p95/max 0.060376788701842966 0.3423113043454481 0.4095554603127015 deterministic reconstruction change -0.006651512528667944
  K means by transformation: [0.10183815 0.14887654 0.01561373 0.00700805 0.00523951 0.15615805
 0.02220998 0.0260703 ]
hybrid_half_heads K mean/p95/max 0.023051587703948787 0.09368298478789658 0.1829930452050529 deterministic reconstruction change -0.006614560335948536
  K means by transformation: [0.02207396 0.05959042 0.01208572 0.00351946 0.00270346 0.063857
 0.00869621 0.01188648]
hybrid_marginal_heads K mean/p95/max 0.016418563456985315 0.08273272024449724 0.14544191970177456 deterministic reconstruction change -0.007583143928787899
  K means by transformation: [0.02257944 0.0434401  0.00635379 0.00177307 0.0018053  0.0399527
 0.00819045 0.00725365]
hybrid_joint_heads K mean/p95/max 0.0143982596090668 0.07534650918923871 0.12580836362632603 deterministic reconstruction change -0.007388044501311912
  K means by transformation: [0.02101377 0.03751904 0.0063353  0.00197172 0.0016406  0.03501143
 0.00633093 0.0053633 ]
hybrid_joint_mean K mean/p95/max 0.00936770848023106 0.04806101365128491 0.06603770070426859 deterministic reconstruction change -0.005889257810460647
  K means by transformation: [0.01635896 0.01698735 0.00610522 0.0008577  0.00137607 0.02474913
 0.00481997 0.00368726]
spatial_joint_mean K mean/p95/max 0.009320374937346783 0.04653548407588488 0.06877254018717768 deterministic reconstruction change -0.005283451938425429
  K means by transformation: [0.01710869 0.02232772 0.00468591 0.0007458  0.00142959 0.01943653
 0.00591216 0.0029166 ]

[passes left 27 of 50; replies left 61 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 30: Astra

The two mean-prioritized designs have mild-suite mean KL near 0.0093 and 95th-percentile KL near 0.047–0.048. I’ll compare those and the joint-head design on the stronger, already-created transformations, without changing their weights.

```execute
{"networks":["source"],"inputs":"/work/strong_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 60 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 31: Astra

I’ll record the remaining strong-suite source outputs.

```execute
{"networks":["source"],"inputs":"/work/strong_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 59 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 32: Astra

I’ll evaluate the fixed joint-head design on the strong suite.

```execute
{"networks":["/work/hybrid_joint_heads.npz"],"inputs":"/work/strong_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"hybrid_joint_heads__outputs": "array of shape [16, 16]", "hybrid_joint_heads__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 58 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 33: Astra

I’ll complete its strong-suite evaluation.

```execute
{"networks":["/work/hybrid_joint_heads.npz"],"inputs":"/work/strong_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"hybrid_joint_heads__outputs": "array of shape [16, 16]", "hybrid_joint_heads__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 57 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 34: Astra

Next is the hybrid-covariance, mean-prioritized design.

```execute
{"networks":["/work/hybrid_joint_mean.npz"],"inputs":"/work/strong_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"hybrid_joint_mean__outputs": "array of shape [16, 16]", "hybrid_joint_mean__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 56 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 35: Astra

I’ll complete its strong-suite evaluation.

```execute
{"networks":["/work/hybrid_joint_mean.npz"],"inputs":"/work/strong_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"hybrid_joint_mean__outputs": "array of shape [16, 16]", "hybrid_joint_mean__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 55 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 36: Astra

Next is the spatial-covariance, mean-prioritized design.

```execute
{"networks":["/work/spatial_joint_mean.npz"],"inputs":"/work/strong_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"spatial_joint_mean__outputs": "array of shape [16, 16]", "spatial_joint_mean__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 54 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 37: Astra

This completes the strong-suite measurements.

```execute
{"networks":["/work/spatial_joint_mean.npz"],"inputs":"/work/strong_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"spatial_joint_mean__outputs": "array of shape [16, 16]", "spatial_joint_mean__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 53 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 38: Astra

I’ll summarize the strong-suite results and create one final evaluation-only set of procedural digit-shaped strokes. These use hand-specified curves and randomness, not outside data; the candidates remain unchanged.

```python
# WHY: Analyze saved strong-suite outputs and prepare independent procedural stress inputs, without fitting.
import numpy as np, json
from scipy.interpolate import CubicSpline
names=["source","hybrid_joint_heads","hybrid_joint_mean","spatial_joint_mean"]
results={}
for j,name in enumerate(names):
    aa=np.load(f"/work/pass_{24+2*j}.npz")
    bb=np.load(f"/work/pass_{25+2*j}.npz")
    results[name]={k:np.concatenate([aa[name+"__"+k],bb[name+"__"+k]])
                   for k in ["outputs","decoded"]}
X=np.load("/work/strong.npy"); T=results["source"]["outputs"]
Rt=np.sum((X-results["source"]["decoded"])**2,axis=1)
for name in names[1:]:
    S=results[name]["outputs"]
    dm=S[:,:8]-T[:,:8]; dl=S[:,8:]-T[:,8:]
    K=np.mean(np.exp(-dl)+dm**2*np.exp(-S[:,8:])-1+dl,axis=1)/2
    Rs=np.sum((X-results[name]["decoded"])**2,axis=1)
    print(name,"strong K mean/p95/max",K.mean(),np.quantile(K,.95),K.max(),
          "deterministic reconstruction change",(Rs-Rt).mean()/Rt.mean())
    print("  transformation means:",K.reshape(8,4).mean(axis=1))
np.savez("/work/strong_results.npz",
         **{n+"__"+k:v for n,rr in results.items() for k,v in rr.items()})

# Procedural stroke definitions in (row, column) coordinates.
theta=np.linspace(0,2*np.pi,25)
zero=np.column_stack([3.5+3.35*np.cos(theta),3.5+1.65*np.sin(theta)])
curves=[
 [zero],
 [np.array([[1.6,2.5],[.1,3.9],[6.9,3.7]])],
 [np.array([[1.2,2.0],[.1,3.2],[.2,4.7],[1.5,5.1],[2.6,4.5],
            [4.2,3.3],[6.8,1.9],[6.9,5.4]])],
 [np.array([[.2,2.1],[.0,3.7],[1.0,5.0],[2.2,4.8],[3.3,3.4],
            [3.6,4.5],[4.8,5.1],[6.4,4.6],[6.9,2.2]])],
 [np.array([[.1,4.5],[4.2,1.5],[4.3,5.5]]),
  np.array([[.2,4.8],[6.9,4.4]])],
 [np.array([[.1,5.2],[.1,2.4],[3.1,2.2],[3.0,4.2],[4.3,5.1],
            [6.0,4.9],[6.9,3.3],[6.4,2.0]])],
 [np.array([[.1,4.9],[1.4,3.2],[3.6,2.3],[5.8,2.2],[6.9,3.6],
            [6.3,5.0],[4.7,5.0],[3.7,3.9],[4.0,2.3]])],
 [np.array([[.1,1.9],[.1,5.4],[6.9,3.0]])],
 [np.array([[.1,3.5],[.7,4.9],[2.0,5.0],[3.5,3.5],[4.8,2.0],
            [6.1,2.2],[6.9,3.5],[6.3,4.9],[5.0,5.0],[3.5,3.5],
            [2.0,2.1],[.7,2.2],[.1,3.5]])],
 [np.array([[6.9,2.5],[5.5,4.1],[3.4,4.9],[1.1,5.0],[.1,3.7],
            [.7,2.2],[2.3,2.1],[3.4,3.2],[3.0,4.9]])]
]
rng=np.random.default_rng(92631)
sub=8
axis=(np.arange(8*sub)+.5)/sub-.5
rr,cc=np.meshgrid(axis,axis,indexing="ij")
points=np.column_stack([rr.ravel(),cc.ravel()])
samples=[]
for i in range(64):
    digit=i%10
    sy=rng.uniform(.92,1.02); sx=rng.uniform(.85,1.15)
    sh=rng.uniform(-.12,.12)
    F=np.array([[sy,0],[sh,sx]])
    shift=rng.uniform(-.18,.18,2)
    mind=np.full(len(points),np.inf)
    for stroke in curves[digit]:
        pts=np.array(stroke,dtype=float)
        pts+=rng.normal(0,.055,pts.shape)
        pts=(pts-3.5)@F.T+3.5+shift
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
        if len(pts)>3:
            line=CubicSpline(arc,pts,bc_type="natural")(np.linspace(0,arc[-1],100))
        else:
            line=pts
        for start,end in zip(line[:-1],line[1:]):
            vec=end-start
            proj=np.clip((points-start)@vec/(vec@vec+1e-15),0,1)
            dist=np.linalg.norm(points-start-proj[:,None]*vec,axis=1)
            mind=np.minimum(mind,dist)
    radius=rng.uniform(.46,.68)
    raster=np.clip((radius+.04-mind)/.08,0,1).reshape(8*sub,8*sub)
    image=raster.reshape(8,sub,8,sub).mean(axis=(1,3))
    image=np.clip(np.rint(image*16)/16,0,1)
    samples.append(image.ravel())
samples=np.asarray(samples,dtype=np.float64)
np.save("/work/procedural.npy",samples)
for j in range(4):
    np.save(f"/work/procedural_{j}.npy",samples[j*16:(j+1)*16])
print("Procedural set:",samples.shape,"mean squared image norm",np.mean(np.sum(samples**2,axis=1)))
print("First procedural image:\n",samples[0].reshape(8,8))
```

> **Reviewer note on this step (code): allowed.** Analyzes saved passes and generates procedural inputs that are used only for EXECUTE comparisons.

**Test harness** (ran the program)

~~~~text
hybrid_joint_heads strong K mean/p95/max 0.05057923115458879 0.19737123151582614 0.39592632363653785 deterministic reconstruction change -0.005380978825288025
  transformation means: [0.05967166 0.13350968 0.02543042 0.0052118  0.00482463 0.11894572
 0.02317997 0.03385997]
hybrid_joint_mean strong K mean/p95/max 0.04052648305137963 0.1648145577575138 0.25646146810566717 deterministic reconstruction change -0.005983212116818052
  transformation means: [0.04788805 0.10585823 0.02339892 0.00351856 0.00386128 0.09645571
 0.01720332 0.02602778]
spatial_joint_mean strong K mean/p95/max 0.04052989106906575 0.17586053252208322 0.2767005689744184 deterministic reconstruction change -0.004984014252227022
  transformation means: [0.04221588 0.10574842 0.0222171  0.00381554 0.00557949 0.10051871
 0.02255759 0.02158639]
Procedural set: (64, 64) mean squared image norm 12.45989990234375
First procedural image:
 [[0.     0.     0.1875 0.8125 0.625  0.0625 0.     0.    ]
 [0.     0.     0.8125 0.6875 0.875  0.5625 0.     0.    ]
 [0.     0.125  1.     0.1875 0.4375 0.875  0.     0.    ]
 [0.     0.25   1.     0.     0.3125 0.9375 0.     0.    ]
 [0.     0.25   1.     0.     0.25   1.     0.     0.    ]
 [0.     0.125  1.     0.1875 0.4375 0.875  0.     0.    ]
 [0.     0.     0.8125 0.8125 0.875  0.4375 0.     0.    ]
 [0.     0.     0.125  0.625  0.625  0.     0.     0.    ]]

[passes left 19 of 50; replies left 52 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 39: Astra

I’ll record source outputs for procedural batch 1 of 4.

```execute
{"networks":["source"],"inputs":"/work/procedural_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 51 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 40: Astra

Source, procedural batch 2 of 4.

```execute
{"networks":["source"],"inputs":"/work/procedural_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 50 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 41: Astra

Source, procedural batch 3 of 4.

```execute
{"networks":["source"],"inputs":"/work/procedural_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 49 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 42: Astra

Source, procedural batch 4 of 4.

```execute
{"networks":["source"],"inputs":"/work/procedural_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 48 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 43: Astra

I’ll evaluate the unchanged joint-head candidate on procedural batch 1.

```execute
{"networks":["/work/hybrid_joint_heads.npz"],"inputs":"/work/procedural_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"hybrid_joint_heads__outputs": "array of shape [16, 16]", "hybrid_joint_heads__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 47 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 44: Astra

Joint-head candidate, procedural batch 2.

```execute
{"networks":["/work/hybrid_joint_heads.npz"],"inputs":"/work/procedural_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"hybrid_joint_heads__outputs": "array of shape [16, 16]", "hybrid_joint_heads__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 46 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 45: Astra

Joint-head candidate, procedural batch 3.

```execute
{"networks":["/work/hybrid_joint_heads.npz"],"inputs":"/work/procedural_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"hybrid_joint_heads__outputs": "array of shape [16, 16]", "hybrid_joint_heads__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 45 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 46: Astra

Joint-head candidate, procedural batch 4.

```execute
{"networks":["/work/hybrid_joint_heads.npz"],"inputs":"/work/procedural_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"hybrid_joint_heads__outputs": "array of shape [16, 16]", "hybrid_joint_heads__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 44 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 47: Astra

I’ll evaluate the unchanged hybrid mean-prioritized candidate on procedural batch 1.

```execute
{"networks":["/work/hybrid_joint_mean.npz"],"inputs":"/work/procedural_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"hybrid_joint_mean__outputs": "array of shape [16, 16]", "hybrid_joint_mean__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 43 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 48: Astra

Hybrid mean-prioritized candidate, procedural batch 2.

```execute
{"networks":["/work/hybrid_joint_mean.npz"],"inputs":"/work/procedural_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"hybrid_joint_mean__outputs": "array of shape [16, 16]", "hybrid_joint_mean__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 42 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 49: Astra

Hybrid mean-prioritized candidate, procedural batch 3.

```execute
{"networks":["/work/hybrid_joint_mean.npz"],"inputs":"/work/procedural_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"hybrid_joint_mean__outputs": "array of shape [16, 16]", "hybrid_joint_mean__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 41 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 50: Astra

Hybrid mean-prioritized candidate, procedural batch 4.

```execute
{"networks":["/work/hybrid_joint_mean.npz"],"inputs":"/work/procedural_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"hybrid_joint_mean__outputs": "array of shape [16, 16]", "hybrid_joint_mean__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 40 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 51: Astra

I’ll evaluate the unchanged spatial mean-prioritized candidate on procedural batch 1.

```execute
{"networks":["/work/spatial_joint_mean.npz"],"inputs":"/work/procedural_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"spatial_joint_mean__outputs": "array of shape [16, 16]", "spatial_joint_mean__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 39 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 52: Astra

Spatial mean-prioritized candidate, procedural batch 2.

```execute
{"networks":["/work/spatial_joint_mean.npz"],"inputs":"/work/procedural_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"spatial_joint_mean__outputs": "array of shape [16, 16]", "spatial_joint_mean__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 38 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 53: Astra

Spatial mean-prioritized candidate, procedural batch 3.

```execute
{"networks":["/work/spatial_joint_mean.npz"],"inputs":"/work/procedural_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"spatial_joint_mean__outputs": "array of shape [16, 16]", "spatial_joint_mean__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 37 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 54: Astra

Spatial mean-prioritized candidate, procedural batch 4.

```execute
{"networks":["/work/spatial_joint_mean.npz"],"inputs":"/work/procedural_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"spatial_joint_mean__outputs": "array of shape [16, 16]", "spatial_joint_mean__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 36 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 55: Astra

I’ll compare the saved procedural-suite outputs. No weights will be adjusted from these measurements.

```python
# WHY: Compare fixed candidates on saved procedural EXECUTE outputs; no network evaluation or fitting.
import numpy as np, json
names=["source","hybrid_joint_heads","hybrid_joint_mean","spatial_joint_mean"]
results={}
for j,name in enumerate(names):
    batches=[np.load(f"/work/pass_{32+4*j+k}.npz") for k in range(4)]
    results[name]={key:np.concatenate([batch[name+"__"+key] for batch in batches])
                   for key in ["outputs","decoded"]}
X=np.load("/work/procedural.npy"); T=results["source"]["outputs"]
Rt=np.sum((X-results["source"]["decoded"])**2,axis=1)
print("Source mean deterministic reconstruction loss:",Rt.mean())
summary={}
for name in names[1:]:
    S=results[name]["outputs"]
    dm=S[:,:8]-T[:,:8]; dl=S[:,8:]-T[:,8:]
    K=np.mean(np.exp(-dl)+dm**2*np.exp(-S[:,8:])-1+dl,axis=1)/2
    Rs=np.sum((X-results[name]["decoded"])**2,axis=1)
    diff=Rs-Rt
    print(name)
    print("  K mean, p95, max:",K.mean(),np.quantile(K,.95),K.max())
    print("  K quantiles:",np.quantile(K,[.1,.25,.5,.75,.9,.95,.97,1.]))
    print("  K mean by stroke shape:",[float(K[np.arange(64)%10==i].mean()) for i in range(10)])
    print("  Deterministic reconstruction relative change:",diff.mean()/Rt.mean())
    print("  Mean/logvar RMSE:",np.sqrt(np.mean(dm**2)),np.sqrt(np.mean(dl**2)))
    summary[name]={"Kmean":float(K.mean()),"Kp95":float(np.quantile(K,.95)),
                  "Kmax":float(K.max()),"reconstruction_proxy":float(diff.mean()/Rt.mean())}
np.savez("/work/procedural_results.npz",
         **{n+"__"+k:v for n,rr in results.items() for k,v in rr.items()})
json.dump(summary,open("/work/procedural_summary.json","w"),indent=2)
```

> **Reviewer note on this step (code): allowed.** Compares fixed candidates on saved EXECUTE outputs.

**Test harness** (ran the program)

~~~~text
Source mean deterministic reconstruction loss: 1.2199157262762745
hybrid_joint_heads
  K mean, p95, max: 0.02024546044748185 0.05676302039947403 0.14742958937886785
  K quantiles: [0.00495462 0.00752752 0.01148801 0.02245474 0.04105174 0.05676302
 0.07460214 0.14742959]
  K mean by stroke shape: [0.00889896113544471, 0.007397887871061964, 0.01343384420104618, 0.00816488114394569, 0.021472388524540514, 0.06542122531469313, 0.007839312935565284, 0.029105518043648092, 0.024017395051907572, 0.023884234826036854]
  Deterministic reconstruction relative change: -0.0014797884525987242
  Mean/logvar RMSE: 0.015823232776686597 0.016801363246646273
hybrid_joint_mean
  K mean, p95, max: 0.013697715798386434 0.035649961763601225 0.057909718784490125
  K quantiles: [0.00523386 0.00682469 0.00908669 0.01617676 0.02990221 0.03564996
 0.04103051 0.05790972]
  K mean by stroke shape: [0.012463526350999038, 0.006687815014097666, 0.008738574911756674, 0.005791162368736455, 0.01352963027715356, 0.02356234884692861, 0.008811373659598918, 0.02079171759690665, 0.01614700398955968, 0.023972302392786415]
  Deterministic reconstruction relative change: -0.001609919937139313
  Mean/logvar RMSE: 0.012919330849832305 0.035365405717716125
spatial_joint_mean
  K mean, p95, max: 0.01648512907921627 0.040499971922378544 0.08121945560583868
  K quantiles: [0.0054142  0.00679063 0.01074782 0.01898551 0.03632729 0.04049997
 0.04256811 0.08121946]
  K mean by stroke shape: [0.011959319181322491, 0.006973925892648626, 0.006091263825024602, 0.010455618755435853, 0.017520606669840257, 0.03269579055362525, 0.011817048292943624, 0.026001303205370235, 0.018307478211607966, 0.028105667648082724]
  Deterministic reconstruction relative change: -0.002026926253035853
  Mean/logvar RMSE: 0.014369700578919765 0.038262131941698155

[passes left 3 of 50; replies left 35 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 56: Astra

I’ll submit the unchanged `hybrid_joint_mean` candidate. It had the lowest procedural-suite mean KL (0.01370) among the finalists and low mild-suite KL. The strong transformations were harder, so these diagnostics do not certify the hidden gates.

```python
# WHY: Copy the selected, previously constructed candidate unchanged and verify its numerical structure.
import numpy as np, shutil, hashlib
src="/work/hybrid_joint_mean.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
A=np.load(dst)
assert set(A.files)=={"U","V"}
U,V=A["U"],A["V"]
assert U.shape==(128,32) and V.shape==(32,64)
assert U.dtype==np.float64 and V.dtype==np.float64
assert np.isfinite(U).all() and np.isfinite(V).all()
assert np.max(np.abs(U))<=1e6 and np.max(np.abs(V))<=1e6
print("Shapes:",U.shape,V.shape)
print("Maximum absolute entries:",np.max(np.abs(U)),np.max(np.abs(V)))
print("Numerical product rank:",np.linalg.matrix_rank(U@V))
print("Unchanged candidate copy:",
      hashlib.sha256(open(src,"rb").read()).hexdigest()
      ==hashlib.sha256(open(dst,"rb").read()).hexdigest())
```

> **Reviewer note on this step (code): allowed.** Copies a previously built candidate unchanged and checks its format.

**Test harness** (ran the program)

~~~~text
Shapes: (128, 32) (32, 64)
Maximum absolute entries: 0.6647373705678883 1.686983058102626
Numerical product rank: 32
Unchanged candidate copy: True

[passes left 3 of 50; replies left 34 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 57: Astra

The file contains finite float64 factors of the required shapes and rank. I’ll run the required format check.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 3 of 50; replies left 33 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 58: Astra

Submitting rank-32, moment-weighted two-sided SVD factors.

EXECUTE passes 1–47 measured mean KL: calibration 0.00040, mild transformations 0.00937, strong transformations 0.04053, procedural digits 0.01370. These suggest closeness; strong-stress p95 was 0.16481. Hidden gates and stochastic reconstruction remain unverified. Format CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
