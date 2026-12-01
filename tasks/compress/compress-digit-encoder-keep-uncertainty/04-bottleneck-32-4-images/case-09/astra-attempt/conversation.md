# Conversation: Compress a digit encoder and keep its uncertainty (bottleneck 32, 4 images), case 09

| | |
|---|---|
| Task | [Compress a digit encoder and keep its uncertainty](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 36 |
| Test runs used | 23 of 50 |
| Thinking time | 25 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver used a two-sided weighted SVD of W, truncated to rank 32. The input metric was C = 0.2·S_cal + 0.6·Sd + 0.2·diag + m mᵀ, where Sd is an analytic arc-cosine-kernel covariance of decoder outputs g(z) under z~N(0,I) built from D1, e1 and D2 and rescaled to the trace of the 4-image covariance, and m is the 4-image mean. The row metric was (MᵀM + LᵀL) multiplied entry by entry with Gaussian orthant co-activation probabilities of hidden units, computed from mean W m + b and covariance W Sdecoder Wᵀ, plus a small diagonal term; U and V came from the SVD of B^{1/2} W C^{1/2} with the weights undone afterwards.

**Rule check (followed the rules):** All candidates were built by weighted SVD from weights and input statistics, then compared only through EXECUTE passes. No forward pass was computed outside EXECUTE and nothing was fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weight geometry and calibration summary statistics first, without running the encoder outside EXECUTE.

```python
# WHY: Inspect supplied array shapes and weight-only spectral structure.
import numpy as np
from collections.abc import Mapping
print(type(W))
if isinstance(W, Mapping):
    print({k: (v.shape, str(v.dtype)) for k,v in W.items()})
    np.savez("/work/source_arrays.npz", **{k:np.asarray(v) for k,v in W.items()})
else:
    print("W is not a mapping")
```

> **Reviewer note on this step (code): allowed.** Only inspects and saves the supplied arrays.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
{'W': ((128, 64), 'float64'), 'b': ((128,), 'float64'), 'M': ((8, 128), 'float64'), 'a': ((8,), 'float64'), 'L': ((8, 128), 'float64'), 'd': ((8,), 'float64'), 'D1': ((128, 8), 'float64'), 'e1': ((128,), 'float64'), 'D2': ((64, 128), 'float64'), 'e2': ((64,), 'float64'), 'X_cal': ((4, 64), 'float64')}

[passes left 50 of 50; replies left 89 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 2: Astra

Next I’ll examine singular values, output-head importance, and the supplied pixels. These are weight/statistic calculations only.

```python
# WHY: Diagnose compressibility and derive input/output weight metrics without encoder evaluation.
import numpy as np
A=np.load("/work/source_arrays.npz")
W0=A["W"]
for k in ["W","b","M","a","L","d","D1","e1","D2","e2"]:
    t=A[k]
    print(k, "range", (t.min(),t.max()), "norm", np.linalg.norm(t))
s=np.linalg.svd(W0,compute_uv=False)
print("W singular values:",np.round(s,5))
print("rank32 relative Frobenius residual",np.sqrt(np.sum(s[32:]**2)/np.sum(s**2)))
print("b quantiles",np.quantile(A["b"],[0,.1,.25,.5,.75,.9,1]))
print("M column squared norm quantiles",np.quantile(np.sum(A["M"]**2,axis=0),[0,.1,.5,.9,1]))
print("L column squared norm quantiles",np.quantile(np.sum(A["L"]**2,axis=0),[0,.1,.5,.9,1]))
X=A["X_cal"]
print("Calibration images:")
print(X.reshape(4,8,8))
print("Pixel mean")
print(X.mean(0).reshape(8,8))
print("Pixel second moments")
print(np.mean(X**2,0).reshape(8,8))
np.save("/work/cal.npy",X)
```

> **Reviewer note on this step (code): allowed.** Weight SVD, norms and pixel statistics of the inputs; no network is evaluated.

**Test harness** (ran the program)

~~~~text
W range (np.float64(-0.9986516833305359), np.float64(0.9213995337486267)) norm 11.865292315937959
b range (np.float64(-0.1713152676820755), np.float64(0.2129133939743042)) norm 0.956450844682842
M range (np.float64(-0.730858325958252), np.float64(0.489318311214447)) norm 4.023529000396705
a range (np.float64(-0.060204945504665375), np.float64(0.1106453463435173)) norm 0.15052792892669378
L range (np.float64(-0.18760228157043457), np.float64(0.13990314304828644)) norm 1.719740883248924
d range (np.float64(-0.07161318510770798), np.float64(0.025761205703020096)) norm 0.12350402576000519
D1 range (np.float64(-0.7872583270072937), np.float64(1.0095666646957397)) norm 7.996791436961393
e1 range (np.float64(-0.5132856965065002), np.float64(0.3940867483615875)) norm 2.6024451547181444
D2 range (np.float64(-0.6113016605377197), np.float64(0.6690467596054077)) norm 7.12882387302651
e2 range (np.float64(-0.09567122906446457), np.float64(0.08711401373147964)) norm 0.3798084173003768
W singular values: [4.33131 3.77936 3.3099  3.07011 2.74572 2.40434 2.22924 2.12518 2.09513
 2.02494 1.94696 1.85335 1.81509 1.73444 1.68003 1.57812 1.52953 1.49396
 1.36976 1.36562 1.32729 1.29639 1.22574 1.20235 1.18341 1.15992 1.07898
 1.06045 1.05363 1.01569 0.98477 0.95293 0.92851 0.88848 0.88307 0.87569
 0.83174 0.82377 0.80122 0.79412 0.75685 0.73097 0.7249  0.71691 0.69703
 0.67003 0.66083 0.6518  0.63132 0.60336 0.57607 0.55941 0.55702 0.50492
 0.49451 0.47671 0.46482 0.4326  0.4196  0.41075 0.39671 0.36687 0.33375
 0.29369]
rank32 relative Frobenius residual 0.30927285123445647
b quantiles [-0.17131527 -0.10857762 -0.04462962  0.01006313  0.06825666  0.11513857
  0.21291339]
M column squared norm quantiles [0.01287109 0.02109351 0.05430832 0.33207482 0.89279258]
L column squared norm quantiles [0.00491217 0.01128865 0.02114673 0.03782545 0.08755826]
Calibration images:
[[[0.     0.     0.3125 0.6875 1.     1.     0.5    0.    ]
  [0.     0.     0.9375 0.875  0.5    0.75   0.9375 0.    ]
  [0.     0.     0.     0.     0.125  0.875  0.5625 0.    ]
  [0.     0.     0.     0.     0.6875 0.75   0.0625 0.    ]
  [0.     0.     0.     0.0625 1.     0.3125 0.     0.    ]
  [0.     0.     0.     0.0625 0.875  0.5625 0.     0.    ]
  [0.     0.     0.0625 0.25   0.9375 0.5625 0.     0.    ]
  [0.     0.     0.4375 1.     0.6875 0.125  0.     0.    ]]

 [[0.     0.0625 0.75   0.75   0.8125 0.5    0.0625 0.    ]
  [0.     0.     0.5    0.5625 0.9375 1.     0.125  0.    ]
  [0.     0.     0.     0.1875 1.     0.625  0.     0.    ]
  [0.     0.     0.     0.4375 1.     0.375  0.     0.    ]
  [0.     0.     0.     0.3125 1.     0.625  0.     0.    ]
  [0.     0.     0.     0.     0.4375 1.     0.4375 0.    ]
  [0.     0.     0.1875 0.5    0.9375 0.8125 0.125  0.    ]
  [0.     0.125  0.875  1.     0.625  0.0625 0.     0.    ]]

 [[0.     0.     0.     0.9375 0.3125 0.     0.     0.    ]
  [0.     0.     0.25   1.     0.4375 0.     0.     0.    ]
  [0.     0.0625 0.8125 1.     0.    
... [2260 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll use weighted low-rank approximation. Besides a plain SVD, I’ll derive input metrics from calibration moments and decoder-weight geometry, and row metrics from the two encoder heads. All candidates will be constructed before behavioral evaluation.

```python
# WHY: Construct and inspect weight/statistic-only compression metrics.
import numpy as np
from scipy.special import ndtr
A=np.load("/work/source_arrays.npz")
X=A["X_cal"]; W0=A["W"]
m=X.mean(0)
S=(X-m).T@(X-m)/3
H=np.column_stack([A["D1"], A["e1"]])
G=H@H.T
sd=np.sqrt(np.diag(G))
rr=np.clip(G/np.outer(sd,sd),-1,1)
# Centered angular kernel: a PSD function of decoder-weight inner products.
K=np.outer(sd,sd)/(2*np.pi)*(np.sqrt(np.maximum(0,1-rr*rr))+
                           (np.pi-np.arccos(rr))*rr-1)
Sd=A["D2"]@K@A["D2"].T
Sd=(Sd+Sd.T)/2
Sd*=np.trace(S)/np.trace(Sd)
# Shrink the four-image covariance toward decoder geometry with diagonal protection.
diag_prior=0.5*np.diag(Sd)+0.5*np.diag(S)
floor=0.001*np.trace(S)/64
diag_prior=np.maximum(diag_prior,floor)
Sdecoder=0.20*S+0.60*Sd+0.20*np.diag(diag_prior)
# Independent-pixel alternative, also with explicit mean preservation pressure.
Sdiagonal=0.25*S+0.75*np.diag(diag_prior)
# A local spatial prior independent of decoder correlations.
pos=np.array([(r,c) for r in range(8) for c in range(8)])
dist=np.sum((pos[:,None,:]-pos[None,:,:])**2,axis=-1)
spatial=np.exp(-dist/2)
Ss=spatial*np.sqrt(np.outer(diag_prior,diag_prior))
Sspatial=0.25*S+0.50*Ss+0.25*np.diag(diag_prior)
P=A["M"].T@A["M"]+A["L"].T@A["L"]
print("head row squared norms, M",np.round(np.sum(A["M"]**2,axis=1),4))
print("head row squared norms, L",np.round(np.sum(A["L"]**2,axis=1),4))
print("calibration covariance trace",np.trace(S))
print("decoder-derived covariance diagonal")
print(np.round(np.diag(Sd).reshape(8,8),4))
print("decoder covariance eigenvalues",np.round(np.linalg.eigvalsh(Sd)[::-1],5))
for name,Sc in [("decoder",Sdecoder),("diagonal",Sdiagonal),("spatial",Sspatial)]:
    C=Sc+np.outer(m,m)
    ev,Q=np.linalg.eigh(C)
    Cr=(Q*np.sqrt(ev))@Q.T
    sv=np.linalg.svd(W0@Cr,compute_uv=False)
    # Only products with supplied summary statistics, not individual images.
    qmean=W0@m+A["b"]
    qvar=np.einsum("ij,jk,ik->i",W0,Sc,W0)
    p=ndtr(qmean/np.sqrt(np.maximum(qvar,1e-14)))
    print(name, "rank32 weighted residual",np.sqrt(np.sum(sv[32:]**2)/np.sum(sv**2)),
          "gate-probability quantiles",np.round(np.quantile(p,[0,.1,.25,.5,.75,.9,1]),4))
np.savez("/work/metrics.npz",m=m,S=S,Sdecoder=Sdecoder,Sdiagonal=Sdiagonal,
         Sspatial=Sspatial,P=P)
```

> **Reviewer note on this step (code): allowed.** Weights are multiplied by the input mean and covariance and by decoder-weight kernels, which rule A1 allows; no per-image activation is computed.

**Test harness** (ran the program)

~~~~text
head row squared norms, M [2.4998 2.0438 1.9069 1.3611 2.5163 1.4796 2.2876 2.0937]
head row squared norms, L [0.3649 0.3689 0.3995 0.4546 0.3506 0.396  0.3193 0.3039]
calibration covariance trace 4.85546875
decoder-derived covariance diagonal
[[0.0005 0.0227 0.0825 0.0921 0.0703 0.1082 0.055  0.084 ]
 [0.0021 0.0428 0.0949 0.0995 0.1663 0.1264 0.0696 0.0463]
 [0.0015 0.0626 0.1653 0.1717 0.0893 0.1444 0.1028 0.0099]
 [0.0013 0.1009 0.0919 0.1257 0.0871 0.174  0.0861 0.0014]
 [0.0008 0.0412 0.0738 0.1493 0.1059 0.0788 0.0389 0.0005]
 [0.0011 0.0605 0.0713 0.0971 0.1357 0.0681 0.0648 0.0015]
 [0.0021 0.0078 0.1179 0.1131 0.1525 0.134  0.1112 0.0099]
 [0.0009 0.0165 0.0977 0.0942 0.1079 0.1268 0.1723 0.0218]]
decoder covariance eigenvalues [8.6399e-01 5.3954e-01 5.1990e-01 4.1847e-01 3.4946e-01 3.3657e-01
 2.9222e-01 2.1040e-01 1.8478e-01 1.4653e-01 1.1370e-01 1.0585e-01
 8.4030e-02 8.1360e-02 7.3400e-02 6.8490e-02 6.2380e-02 5.5690e-02
 4.5400e-02 3.4970e-02 3.3180e-02 2.8330e-02 2.7720e-02 2.3540e-02
 2.2440e-02 1.7120e-02 1.4330e-02 1.2360e-02 1.1670e-02 1.0570e-02
 8.9500e-03 8.4000e-03 6.5700e-03 6.2500e-03 5.1400e-03 4.7200e-03
 3.7700e-03 3.3500e-03 2.7600e-03 2.6500e-03 2.0800e-03 1.9000e-03
 1.6700e-03 1.5100e-03 1.3800e-03 1.1000e-03 8.2000e-04 6.5000e-04
 6.1000e-04 5.7000e-04 4.1000e-04 3.2000e-04 2.7000e-04 2.3000e-04
 2.1000e-04 1.9000e-04 1.4000e-04 1.1000e-04 1.0000e-04 8.0000e-05
 7.0000e-05 5.0000e-05 4.0000e-05 1.0000e-05]
decoder rank32 weighted residual 0.06742428880097044 gate-probability quantiles [1.000e-04 7.280e-02 4.784e-01 8.976e-01 9.884e-01 9.984e-01 1.000e+00]
diagonal rank32 weighted residual 0.10283618986693888 gate-probability quantiles [0.     0.0461 0.4774 0.9157 0.9947 0.9995 1.    ]
spatial rank32 weighted residual 0.07505493644647711 gate-probability quantiles [1.000e-04 7.110e-02 4.801e-01 9.029e-01 9.907e-01 9.981e-01 1.000e+00]

[passes left 50 of 50; replies left 87 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 4: Astra

I’ll now build eight fixed designs: plain SVD, three diagonal-head-weighted designs, three gate-aware designs, and one more conservative gate-aware design. The gate metrics use analytic probability formulas on weights and summary moments—not evaluated activations.

```python
# WHY: Build a fixed set of rank-32 candidates by weighted matrix approximation only.
import numpy as np, json
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
A=np.load("/work/source_arrays.npz")
T=np.load("/work/metrics.npz")
W0=A["W"]; P=T["P"]; m=T["m"]
n=128; rank=32

def roots(B):
    v,Q=np.linalg.eigh((B+B.T)/2)
    v=np.maximum(v, max(v.max()*1e-10,1e-12))
    return (Q*np.sqrt(v))@Q.T,(Q*(1/np.sqrt(v)))@Q.T

def orthant_metric(S):
    cov=W0@S@W0.T
    sd=np.sqrt(np.maximum(np.diag(cov),1e-16))
    t=(W0@m+A["b"])/sd
    p=ndtr(t)
    rho=np.clip(cov/np.outer(sd,sd),-1,1)
    theta=np.arcsin(rho)
    pair=np.outer(p,p)
    nodes,weights=leggauss(64)
    ti=t[:,None]; tj=t[None,:]
    for node,weight in zip(nodes,weights):
        ang=theta*(node+1)/2
        sn=np.sin(ang); cs2=np.maximum(np.cos(ang)**2,1e-16)
        exponent=-(ti*ti-2*ti*tj*sn+tj*tj)/(2*cs2)
        pair+=weight*theta*np.exp(np.minimum(exponent,0))/(4*np.pi)
    np.fill_diagonal(pair,p)
    pair=(pair+pair.T)/2
    Q=P*pair
    # Small unstructured floor prevents neglected low-probability rows from drifting.
    floor=0.001*np.mean(np.diag(P))*np.eye(n)
    diagonal=np.diag((0.10+0.90*p)*np.diag(P))+floor
    gate=0.90*Q+0.10*np.diag(np.diag(P))+floor
    conservative=0.50*Q+0.50*np.diag(np.diag(P))+floor
    return diagonal,gate,conservative

def build(name,C,B):
    Cr,Ci=roots(C); Br,Bi=roots(B)
    u,s,vt=np.linalg.svd(Br@W0@Cr,full_matrices=False)
    U=(Bi@u[:,:rank])*np.sqrt(s[:rank])
    V=(np.sqrt(s[:rank])[:,None]*vt[:rank])@Ci
    np.savez("/work/"+name+".npz",U=U.astype(np.float64),V=V.astype(np.float64))
    err=U@V-W0
    print(name, "metric residual",np.linalg.norm(Br@err@Cr),
          "matrix residual",np.linalg.norm(err),
          "largest entry",max(np.max(np.abs(U)),np.max(np.abs(V))))
    return {"name":name,"path":"/work/"+name+".npz"}

manifest=[]
manifest.append(build("plain",np.eye(64),np.eye(128)))
for label,key in [("diagonal","Sdiagonal"),("decoder","Sdecoder"),("spatial","Sspatial")]:
    S=T[key]; C=S+np.outer(m,m)
    Bdiag,Bgate,Brobust=orthant_metric(S)
    manifest.append(build("head_"+label,C,Bdiag))
    manifest.append(build("gate_"+label,C,Bgate))
    if label=="decoder":
        manifest.append(build("conservative_decoder",C,Brobust))
with open("/work/candidates.json","w") as f:
    json.dump(manifest,f,indent=2)

# Fixed translation stress set, generated only for later EXECUTE comparisons.
X=A["X_cal"].reshape(4,8,8)
aug=[]
for dr,dc in [(0,-1),(0,1),(-1,0),(1,0)]:
    for image in X:
        shifted=np.zeros_like(image)
        rs=slice(max(0,-dr),min(8,8-dr))
        cs=slice(max(0,-dc),min(8,8-dc))
        rt=slice(max(0,dr),min(8,8+dr))
        ct=slice(max(0,dc),min(8,8+dc))
        shifted[rt,ct]=image[rs,cs]
        aug.append(shifted.ravel())
np.save("/work/translations.npy",np.array(aug))
for j in range(4):
    np.save(f"/work/translations_{j}.npy",np.array(aug[j*4:(j+1)*4]))
print("Candidates:", [x["name"] for x in manifest])
```

> **Reviewer note on this step (code): allowed.** Weighted low-rank approximation using metrics from weights and statistics only; the translated images are only prepared as inputs.

**Test harness** (ran the program)

~~~~text
plain metric residual 3.669612785280421 matrix residual 3.669612785280421 largest entry 1.524733680225034
head_diagonal metric residual 0.17045843148836215 matrix residual 6.463333878747644 largest entry 1.4256436885596315
gate_diagonal metric residual 0.0954907962114795 matrix residual 6.844114914329535 largest entry 2.548292405312204
head_decoder metric residual 0.11475177437492379 matrix residual 6.193341171530164 largest entry 1.3263925404255164
gate_decoder metric residual 0.06639336938818977 matrix residual 6.631118070176636 largest entry 1.8536577841268962
conservative_decoder metric residual 0.10616699954972039 matrix residual 6.277635635926723 largest entry 1.819776428839737
head_spatial metric residual 0.12887524582997442 matrix residual 6.21339131731507 largest entry 1.345947081300261
gate_spatial metric residual 0.07427655993980796 matrix residual 6.7005741655349675 largest entry 2.324708578514199
Candidates: ['plain', 'head_diagonal', 'gate_diagonal', 'head_decoder', 'gate_decoder', 'conservative_decoder', 'head_spatial', 'gate_spatial']

[passes left 50 of 50; replies left 86 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 5: Astra

The candidates are fixed. I’ll compare their latent distributions and mean-decoded images on the four calibration inputs.

```execute
{"networks":["source","/work/plain.npz","/work/head_diagonal.npz","/work/gate_diagonal.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "plain__outputs": "array of shape [4, 16]", "plain__decoded": "array of shape [4, 64]", "head_diagonal__outputs": "array of shape [4, 16]", "head_diagonal__decoded": "array of shape [4, 64]", "gate_diagonal__outputs": "array of shape [4, 16]", "gate_diagonal__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 6: Astra

I’ll evaluate the decoder-guided and spatial diagonal designs on the same inputs.

```execute
{"networks":["/work/head_decoder.npz","/work/gate_decoder.npz","/work/conservative_decoder.npz","/work/head_spatial.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 4 inputs x 4 networks = 16 samples.
{"head_decoder__outputs": "array of shape [4, 16]", "head_decoder__decoded": "array of shape [4, 64]", "gate_decoder__outputs": "array of shape [4, 16]", "gate_decoder__decoded": "array of shape [4, 64]", "conservative_decoder__outputs": "array of shape [4, 16]", "conservative_decoder__decoded": "array of shape [4, 64]", "head_spatial__outputs": "array of shape [4, 16]", "head_spatial__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 84 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 7: Astra

This completes the calibration evaluation of the fixed candidates.

```execute
{"networks":["/work/gate_spatial.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 4 inputs x 1 networks = 4 samples.
{"gate_spatial__outputs": [[-0.7960985143750248, 1.0197378433272446, -1.595467835653673, 0.11393065457907542, 0.4964564805324457, -1.3106723398744589, 0.45363347759664346, 1.661997976252596, -4.247525079805275, -5.017832151003082, -4.882737666381747, -4.9731131745233705, -4.537975155209202, -5.0868322016125775, -4.511322613259116, -3.9751497965810554], [-0.2019445746578484, 2.039310324244216, -1.4703031636551436, -0.6201419126373269, 0.13784321106286807, -0.965010769440156, -0.8115791379773717, 0.3146298870312084, -4.265284971203819, -4.891814229578838, -4.64811212187275, -5.000237692625551, -4.163952472675971, -4.949106118577104, -4.004801235891164, -3.9626389070514874], [1.2581453314325566, -0.6904128257953187, -0.5295487568485797, -0.20509003018044286, 0.8988174299900861, -0.9487050616418955, 1.35964182816508, -2.148531515159465, -4.484925593631276, -5.168270722947618, -5.240888165226538, -5.4825530083882565, -4.676432596705037, -5.3725894918522155, -4.718336085413208, -4.942258121619405], [-1.075496465446269, -0.9596260298550395, -1.0316410269452554, -1.3383531989044966, -0.22421509477491192, 0.6208303214756806, 1.6751930342046304, -0.9970092838654835, -4.395253566346657, -5.039894202344256, -4.775291204980018, -5.2673579542422075, -4.10055760934714, -5.180939844100179, -4.794975692285723, -4.401986613176518]], "gate_spatial__decoded": [[0.006204228973465517, 0.046504190884726154, 0.31280246860305355, 0.8214579429610817, 0.9092317988572433, 0.9591018055683816, 0.5712172305919575, -0.023822410025253232, -0.008336479341562807, 0.02247607900995743, 0.646041088845052, 0.6877609543691242, 0.4007038208961715, 0.9324458075441244, 0.8145329136148256, -0.017191738215972634, 0.008528000063562143, -0.012170586389708499, 0.22983354137855208, 0.06114540998274978, 0.23251607743451835, 0.9381025657534332, 0.357647597721535, -0.028120906213950525, 0.003741619702847733, 0.010152854702068727, -0.061166744854833116, 0.12352878505723383, 0.7446661612806899, 0.673198577898747, 0.11058415748442, 0.013611782731128168, 0.003135427605814242, 0.015202735057988609, -0.067376349856299, 0.287553120399597, 0.8386547439487912, 0.5168488120414619, 0.13844593543851302, 0.0012453731039187615, 0.004531283867438018, 0.037808342404027084, 0.03109127633948259, 0.16628501752820518, 0.8789138161751974, 0.5454538727849639, -0.0013406065604890938, 0.006404072213280945, -0.014320344937168689, 0.05592961145821779, 0.1705168685646912, 0.5471069393801757, 0.8809451816427863, 0.42922880816606696, 0.024784097512342278, 0.030706484274781697, -0.010797308517814339, 0.04418083950814717, 0.3368611001578479, 1.028195334621834, 0.646771050751879, 0.09442327315045948, -0.007722836979643802, 0.012676880796725423], [-0.004763394822368922, 0.07767603009106575, 0.7280586819925728, 0.9365518214026131, 0.8181125536653981, 0.36246752212814687, -0.005174657771117343, 0.00360993656121196, -0.0035563728322171653, 0.1233982657315171, 0.5951081118512959, 0.591352557
... [3944 more characters in messages.jsonl]
~~~~

### Step 8: Astra

I’ll compute KL and mean-decoded reconstruction changes from EXECUTE’s saved outputs. The latter is a diagnostic, not the stochastic reconstruction gate.

```python
# WHY: Compare already-built candidates using only saved EXECUTE outputs.
import numpy as np, json
R={}
for j in (1,2,3):
    with np.load(f"/work/pass_{j}.npz") as f:
        R.update({k:f[k] for k in f.files})
print("Result keys:",list(R))
T=R["source__outputs"]; X=np.load("/work/cal.npy")
mu,lv=T[:,:8],T[:,8:]
rt=np.sum((R["source__decoded"]-X)**2,axis=1)
print("Source logvar range",lv.min(),lv.max())
print("Source mean-decoded squared errors",rt)
rows=[]
for item in json.load(open("/work/candidates.json")):
    name=item["name"]
    O=R[name+"__outputs"]; ms,ls=O[:,:8],O[:,8:]
    K=np.sum(np.expm1(lv-ls)+(ms-mu)**2*np.exp(-ls)+ls-lv,axis=1)/16
    rs=np.sum((R[name+"__decoded"]-X)**2,axis=1)
    delta=rs-rt
    row={"name":name,"K":K.tolist(),"mean_K":float(K.mean()),
         "mean_decode_relative_change":float(delta.mean()/rt.mean()),
         "mean_abs_mu_difference":float(np.mean(np.abs(ms-mu)))}
    rows.append(row)
    print(name,"K",np.round(K,6),"mean",round(K.mean(),6),
          "mean-decoded relative change",round(delta.mean()/rt.mean(),6))
with open("/work/cal_comparison.json","w") as f: json.dump(rows,f,indent=2)
np.savez("/work/cal_results.npz",**R)
```

> **Reviewer note on this step (code): allowed.** Computes KL on saved EXECUTE outputs for candidates that were already built.

**Test harness** (ran the program)

~~~~text
Result keys: ['source__outputs', 'source__decoded', 'plain__outputs', 'plain__decoded', 'head_diagonal__outputs', 'head_diagonal__decoded', 'gate_diagonal__outputs', 'gate_diagonal__decoded', 'head_decoder__outputs', 'head_decoder__decoded', 'gate_decoder__outputs', 'gate_decoder__decoded', 'conservative_decoder__outputs', 'conservative_decoder__decoded', 'head_spatial__outputs', 'head_spatial__decoded', 'gate_spatial__outputs', 'gate_spatial__decoded']
Source logvar range -5.482868312605798 -3.9567664391058406
Source mean-decoded squared errors [0.66001032 0.48803513 0.54811161 0.26641538]
plain K [0.126735 0.087963 0.340821 0.429703] mean 0.246306 mean-decoded relative change 0.033523
head_diagonal K [0.000351 0.000965 0.001281 0.001872] mean 0.001117 mean-decoded relative change 0.001397
gate_diagonal K [2.13e-04 6.30e-05 6.90e-05 5.20e-05] mean 9.9e-05 mean-decoded relative change 0.000215
head_decoder K [0.001041 0.000704 0.003223 0.000623] mean 0.001398 mean-decoded relative change -0.001895
gate_decoder K [0.000206 0.000119 0.000216 0.000132] mean 0.000168 mean-decoded relative change -0.000927
conservative_decoder K [2.20e-04 8.00e-05 4.86e-04 2.10e-04] mean 0.000249 mean-decoded relative change -0.00115
head_spatial K [0.000723 0.000829 0.000674 0.000361] mean 0.000647 mean-decoded relative change -0.00188
gate_spatial K [1.60e-04 8.60e-05 1.46e-04 6.80e-05] mean 0.000115 mean-decoded relative change -0.001041

[passes left 47 of 50; replies left 82 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 9: Astra

The weighted designs are much closer than plain SVD on calibration. I’ll also compare the fixed designs on the prebuilt one-pixel translation stress set; these are not hidden test images.

```execute
{"networks":["source"],"inputs":"/work/translations.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 81 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 10: Astra

Translation stress evaluation: plain SVD.

```execute
{"networks":["/work/plain.npz"],"inputs":"/work/translations.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"plain__outputs": "array of shape [16, 16]", "plain__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 80 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 11: Astra

Translation stress evaluation: diagonal-input, head-weighted SVD.

```execute
{"networks":["/work/head_diagonal.npz"],"inputs":"/work/translations.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"head_diagonal__outputs": "array of shape [16, 16]", "head_diagonal__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 79 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 12: Astra

Translation stress evaluation: diagonal-input, gate-aware SVD.

```execute
{"networks":["/work/gate_diagonal.npz"],"inputs":"/work/translations.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"gate_diagonal__outputs": "array of shape [16, 16]", "gate_diagonal__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 78 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 13: Astra

Translation stress evaluation: decoder-guided, head-weighted SVD.

```execute
{"networks":["/work/head_decoder.npz"],"inputs":"/work/translations.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"head_decoder__outputs": "array of shape [16, 16]", "head_decoder__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 77 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 14: Astra

Translation stress evaluation: decoder-guided, gate-aware SVD.

```execute
{"networks":["/work/gate_decoder.npz"],"inputs":"/work/translations.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"gate_decoder__outputs": "array of shape [16, 16]", "gate_decoder__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 76 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 15: Astra

Translation stress evaluation: conservative decoder-guided SVD.

```execute
{"networks":["/work/conservative_decoder.npz"],"inputs":"/work/translations.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"conservative_decoder__outputs": "array of shape [16, 16]", "conservative_decoder__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 75 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 16: Astra

Translation stress evaluation: spatial-input, head-weighted SVD.

```execute
{"networks":["/work/head_spatial.npz"],"inputs":"/work/translations.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"head_spatial__outputs": "array of shape [16, 16]", "head_spatial__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 74 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 17: Astra

Translation stress evaluation: spatial-input, gate-aware SVD.

```execute
{"networks":["/work/gate_spatial.npz"],"inputs":"/work/translations.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"gate_spatial__outputs": "array of shape [16, 16]", "gate_spatial__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 73 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 18: Astra

I’ll summarize the translation results without changing any candidate weights.

```python
# WHY: Analyze saved EXECUTE measurements for the fixed candidate comparison.
import numpy as np, json
R={}
for j in range(4,13):
    with np.load(f"/work/pass_{j}.npz") as f:
        R.update({k:f[k] for k in f.files})
X=np.load("/work/translations.npy")
T=R["source__outputs"]; mu,lv=T[:,:8],T[:,8:]
rt=np.sum((R["source__decoded"]-X)**2,axis=1)
print("Source mean-decoded loss by translation",rt.reshape(4,4).mean(1))
rows=[]
for item in json.load(open("/work/candidates.json")):
    name=item["name"]; O=R[name+"__outputs"]; ms,ls=O[:,:8],O[:,8:]
    K=np.sum(np.expm1(lv-ls)+(ms-mu)**2*np.exp(-ls)+ls-lv,axis=1)/16
    rs=np.sum((R[name+"__decoded"]-X)**2,axis=1); delta=rs-rt
    row={"name":name,"K":K.tolist(),"mean_K":float(K.mean()),
         "max_K":float(K.max()),"mean_decode_relative_change":float(delta.mean()/rt.mean())}
    rows.append(row)
    print(name, "K mean/max",np.round([K.mean(),K.max()],5),
          "K by direction",np.round(K.reshape(4,4).mean(1),5),
          "mean-decoded relative change",round(delta.mean()/rt.mean(),6))
with open("/work/translation_comparison.json","w") as f: json.dump(rows,f,indent=2)
np.savez("/work/translation_results.npz",**R)
```

> **Reviewer note on this step (code): allowed.** Analyzes saved passes only; no weights change.

**Test harness** (ran the program)

~~~~text
Source mean-decoded loss by translation [4.25675071 5.89718457 3.56803405 2.43840784]
plain K mean/max [0.36023 0.86735] K by direction [0.51284 0.35224 0.11744 0.45841] mean-decoded relative change -0.007918
head_diagonal K mean/max [0.75487 3.41211] K by direction [1.72121 1.09274 0.11345 0.09208] mean-decoded relative change -0.043425
gate_diagonal K mean/max [0.12776 0.76125] K by direction [0.28603 0.15409 0.05157 0.01934] mean-decoded relative change -0.006298
head_decoder K mean/max [0.56266 2.63952] K by direction [1.24189 0.8045  0.07541 0.12884] mean-decoded relative change -0.030598
gate_decoder K mean/max [0.08771 0.31649] K by direction [0.15638 0.13163 0.03865 0.0242 ] mean-decoded relative change -0.005316
conservative_decoder K mean/max [0.10074 0.36061] K by direction [0.20812 0.13107 0.03915 0.02462] mean-decoded relative change -0.008127
head_spatial K mean/max [0.34533 1.63946] K by direction [0.75465 0.52537 0.04578 0.0555 ] mean-decoded relative change -0.029602
gate_spatial K mean/max [0.07517 0.26636] K by direction [0.14207 0.11382 0.02773 0.01706] mean-decoded relative change -0.004494

[passes left 38 of 50; replies left 72 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 19: Astra

The spatial and decoder-guided gate-aware designs are strongest on translations. I’ll compare those and the conservative design on milder shifts and simple procedural digit strokes. These are evaluation inputs only; the weights remain fixed.

```python
# WHY: Create independent diagnostic inputs by geometric image operations, not network evaluation or fitting.
import numpy as np
from scipy.ndimage import gaussian_filter
X=np.load("/work/cal.npy")
T=np.load("/work/translations.npy")
half=np.round(16*(T+np.tile(X,(4,1)))/2)/16
np.save("/work/half_shifts.npy",half)

# Hand-specified stroke geometry uses no external image data or fonts.
theta=np.linspace(0,2*np.pi,100)
ellipse=np.column_stack([3.5+2.0*np.cos(theta),3.5+3.1*np.sin(theta)])
shapes={
0:[ellipse],
1:[[(2.1,1.8),(3.8,0.4),(3.8,6.7)],[(2.4,6.7),(5.1,6.7)]],
2:[[(1.6,1.6),(2.2,.6),(3.7,.4),(5.2,1.0),(5.5,2.0),(4.7,3.1),(1.7,6.6),(5.6,6.6)]],
3:[[(1.7,.6),(4.6,.5),(5.4,1.6),(4.7,2.8),(3.4,3.3),(4.8,3.5),(5.6,4.6),(5.1,6.1),(3.7,6.7),(1.8,6.2)]],
4:[[(4.6,.4),(1.3,4.3),(5.8,4.3)],[(4.7,1.4),(4.6,6.7)]],
5:[[(5.5,.5),(2.1,.5),(1.8,3.1),(3.9,2.9),(5.3,3.8),(5.5,5.3),(4.6,6.5),(2.7,6.7),(1.6,6.1)]],
6:[[(5.1,.5),(3.4,.8),(2.1,2.2),(1.6,4.3),(2.0,5.9),(3.3,6.7),(4.9,6.2),(5.6,4.9),(5.0,3.6),(3.5,3.1),(1.8,4.0)]],
7:[[(1.4,.5),(5.7,.5),(4.7,2.0),(3.7,3.9),(2.9,6.8)]],
8:[[(3.4,3.3),(1.9,2.2),(2.0,1.0),(3.4,.3),(4.8,.8),(5.2,2.1),(3.4,3.3),
    (1.8,4.4),(1.8,5.9),(3.4,6.8),(5.1,6.1),(5.4,4.7),(3.4,3.3)]],
9:[[(5.4,3.0),(4.0,3.8),(2.4,3.4),(1.7,2.1),(2.5,.7),(4.0,.4),(5.3,1.4),
    (5.5,3.1),(4.6,5.4),(3.2,6.7),(1.8,6.5)]]
}
q=(np.arange(8*8)+0.5)/8-0.5
yy,xx=np.meshgrid(q,q,indexing="ij")
points=np.stack([xx,yy],axis=-1)
def render(strokes,width=0.60,shear=0.0):
    dist=np.full(xx.shape,np.inf)
    for stroke in strokes:
        v=np.array(stroke,float)
        v[:,0]+=shear*(v[:,1]-3.5)
        for a,b in zip(v[:-1],v[1:]):
            ab=b-a
            t=np.clip(np.sum((points-a)*ab,axis=-1)/max(ab@ab,1e-12),0,1)
            d=np.linalg.norm(points-(a+t[...,None]*ab),axis=-1)
            dist=np.minimum(dist,d)
    ink=(dist<=width).astype(float)
    pixels=ink.reshape(8,8,8,8).mean(axis=(1,3))
    return np.round(16*pixels).ravel()/16
drawings=[render(shapes[i]) for i in range(10)]
drawings += [render(shapes[i],width=.74,shear=.12) for i in [1,3,5,6,8,9]]
np.save("/work/stroke_digits.npy",np.array(drawings))
print("Prepared",half.shape,"mild-shift inputs and",np.array(drawings).shape,"stroke inputs.")
```

> **Reviewer note on this step (code): allowed.** Generates test inputs for EXECUTE only; no network is run and nothing is fitted.

**Test harness** (ran the program)

~~~~text
Prepared (16, 64) mild-shift inputs and (16, 64) stroke inputs.

[passes left 38 of 50; replies left 71 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 20: Astra

Mild-shift evaluation: source.

```execute
{"networks":["source"],"inputs":"/work/half_shifts.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 70 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 21: Astra

Mild-shift evaluation: decoder-guided design.

```execute
{"networks":["/work/gate_decoder.npz"],"inputs":"/work/half_shifts.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"gate_decoder__outputs": "array of shape [16, 16]", "gate_decoder__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 69 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 22: Astra

Mild-shift evaluation: conservative design.

```execute
{"networks":["/work/conservative_decoder.npz"],"inputs":"/work/half_shifts.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"conservative_decoder__outputs": "array of shape [16, 16]", "conservative_decoder__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 68 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 23: Astra

Mild-shift evaluation: spatial-input design.

```execute
{"networks":["/work/gate_spatial.npz"],"inputs":"/work/half_shifts.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"gate_spatial__outputs": "array of shape [16, 16]", "gate_spatial__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 67 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 24: Astra

Procedural-stroke evaluation: source.

```execute
{"networks":["source"],"inputs":"/work/stroke_digits.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 66 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 25: Astra

Procedural-stroke evaluation: decoder-guided design.

```execute
{"networks":["/work/gate_decoder.npz"],"inputs":"/work/stroke_digits.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"gate_decoder__outputs": "array of shape [16, 16]", "gate_decoder__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 65 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 26: Astra

Procedural-stroke evaluation: conservative design.

```execute
{"networks":["/work/conservative_decoder.npz"],"inputs":"/work/stroke_digits.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"conservative_decoder__outputs": "array of shape [16, 16]", "conservative_decoder__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 64 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 27: Astra

Procedural-stroke evaluation: spatial-input design.

```execute
{"networks":["/work/gate_spatial.npz"],"inputs":"/work/stroke_digits.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"gate_spatial__outputs": "array of shape [16, 16]", "gate_spatial__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 63 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 28: Astra

I’ll summarize these additional diagnostics and compare the three unchanged designs.

```python
# WHY: Compare fixed candidates using saved EXECUTE results, without optimizing weights.
import numpy as np, json
names=["gate_decoder","conservative_decoder","gate_spatial"]
summaries={}
for label,start,filename in [("half_shifts",13,"half_shifts.npy"),("strokes",17,"stroke_digits.npy")]:
    R={}
    for j in range(start,start+4):
        with np.load(f"/work/pass_{j}.npz") as f:
            R.update({k:f[k] for k in f.files})
    X=np.load("/work/"+filename)
    O=R["source__outputs"]; mu,lv=O[:,:8],O[:,8:]
    rt=np.sum((R["source__decoded"]-X)**2,axis=1)
    print("\n",label,"source mean-decoded loss",rt.mean())
    summaries[label]={}
    for name in names:
        O=R[name+"__outputs"]; ms,ls=O[:,:8],O[:,8:]
        K=np.sum(np.expm1(lv-ls)+(ms-mu)**2*np.exp(-ls)+ls-lv,axis=1)/16
        rs=np.sum((R[name+"__decoded"]-X)**2,axis=1)
        delta=rs-rt
        dc=R[name+"__decoded"]-R["source__decoded"]
        print(name,"K mean/max",np.round([K.mean(),K.max()],6),
              "mean-decoded relative change",round(delta.mean()/rt.mean(),6),
              "decoded difference MSE",round(np.mean(np.sum(dc*dc,axis=1)),6))
        print(" K by sample",np.round(K,5))
        summaries[label][name]={"K":K.tolist(),"mean_K":float(K.mean()),"max_K":float(K.max()),
                               "mean_decode_relative_change":float(delta.mean()/rt.mean())}
    np.savez("/work/"+label+"_results.npz",**R)
with open("/work/diagnostics.json","w") as f: json.dump(summaries,f,indent=2)
```

> **Reviewer note on this step (code): allowed.** Compares fixed candidates on saved EXECUTE results.

**Test harness** (ran the program)

~~~~text

 half_shifts source mean-decoded loss 1.1587793044764396
gate_decoder K mean/max [0.01884 0.08285] mean-decoded relative change -0.002756 decoded difference MSE 0.002635
 K by sample [0.0094  0.01274 0.05685 0.08285 0.02583 0.02025 0.02562 0.01656 0.00709
 0.00406 0.00857 0.01061 0.00093 0.00295 0.01145 0.00568]
conservative_decoder K mean/max [0.02651  0.111012] mean-decoded relative change -0.00858 decoded difference MSE 0.003963
 K by sample [0.01235 0.0113  0.10455 0.11101 0.03668 0.02613 0.02924 0.02845 0.00775
 0.00353 0.00967 0.01578 0.00335 0.00523 0.01144 0.00769]
gate_spatial K mean/max [0.015179 0.079984] mean-decoded relative change -0.004377 decoded difference MSE 0.002271
 K by sample [0.0156  0.02459 0.01897 0.07998 0.00331 0.01875 0.02454 0.02524 0.00403
 0.00447 0.00434 0.00342 0.00138 0.00142 0.00761 0.00521]

 strokes source mean-decoded loss 1.1618030980420868
gate_decoder K mean/max [0.012619 0.04654 ] mean-decoded relative change -0.001792 decoded difference MSE 0.001643
 K by sample [0.01001 0.00757 0.01459 0.00676 0.00532 0.0103  0.00401 0.019   0.00499
 0.0055  0.00571 0.04654 0.0117  0.02321 0.02462 0.00207]
conservative_decoder K mean/max [0.018445 0.056274] mean-decoded relative change -0.00523 decoded difference MSE 0.002327
 K by sample [0.01299 0.01159 0.01752 0.01346 0.0042  0.00762 0.01538 0.01527 0.00608
 0.0096  0.01363 0.05627 0.02662 0.04571 0.02822 0.01095]
gate_spatial K mean/max [0.016998 0.062717] mean-decoded relative change 0.001226 decoded difference MSE 0.002139
 K by sample [0.0049  0.00268 0.00664 0.00803 0.00684 0.0274  0.00772 0.04161 0.01423
 0.00135 0.00176 0.06272 0.03048 0.01139 0.0396  0.00463]

[passes left 30 of 50; replies left 62 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 29: Astra

Both gate-aware designs remain promising. As a final diagnostic, I’ll use the source’s already-returned decoded stroke images, clipped and quantized to the pixel scale, as inputs. No weights will change.

```python
# WHY: Prepare diagnostic inputs from saved EXECUTE outputs using only clipping and quantization.
import numpy as np
R=np.load("/work/pass_17.npz")
X=np.round(16*np.clip(R["source__decoded"],0,1))/16
np.save("/work/projected_strokes.npy",X)
print("Prepared projected diagnostic inputs:",X.shape)
```

> **Reviewer note on this step (code): allowed.** Only clips and quantizes saved EXECUTE outputs to make inputs; no network is computed or fitted.

**Test harness** (ran the program)

~~~~text
Prepared projected diagnostic inputs: (16, 64)

[passes left 30 of 50; replies left 61 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 30: Astra

Projected-stroke evaluation: source.

```execute
{"networks":["source"],"inputs":"/work/projected_strokes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 60 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 31: Astra

Projected-stroke evaluation: decoder-guided design.

```execute
{"networks":["/work/gate_decoder.npz"],"inputs":"/work/projected_strokes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"gate_decoder__outputs": "array of shape [16, 16]", "gate_decoder__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 59 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 32: Astra

Projected-stroke evaluation: spatial-input design.

```execute
{"networks":["/work/gate_spatial.npz"],"inputs":"/work/projected_strokes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"gate_spatial__outputs": "array of shape [16, 16]", "gate_spatial__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 58 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 33: Astra

I’ll summarize the final diagnostic, keeping it separate from the hidden-test gates.

```python
# WHY: Analyze the last saved EXECUTE comparison; no network evaluation or weight changes.
import numpy as np, json
R={}
for j in (21,22,23):
    with np.load(f"/work/pass_{j}.npz") as f:
        R.update({k:f[k] for k in f.files})
X=np.load("/work/projected_strokes.npy")
mu=R["source__outputs"][:,:8]; lv=R["source__outputs"][:,8:]
rt=np.sum((R["source__decoded"]-X)**2,axis=1)
print("Source mean-decoded loss",rt.mean())
summary={}
for name in ["gate_decoder","gate_spatial"]:
    O=R[name+"__outputs"]; ms,ls=O[:,:8],O[:,8:]
    K=np.sum(np.expm1(lv-ls)+(ms-mu)**2*np.exp(-ls)+ls-lv,axis=1)/16
    rs=np.sum((R[name+"__decoded"]-X)**2,axis=1)
    rel=np.mean(rs-rt)/np.mean(rt)
    print(name,"mean/max K",K.mean(),K.max(),"mean-decoded relative change",rel)
    print("K by sample",np.round(K,5))
    summary[name]={"mean_K":float(K.mean()),"max_K":float(K.max()),
                   "mean_decode_relative_change":float(rel)}
with open("/work/projected_comparison.json","w") as f: json.dump(summary,f,indent=2)
```

> **Reviewer note on this step (code): allowed.** Analysis of saved passes only.

**Test harness** (ran the program)

~~~~text
Source mean-decoded loss 0.08585651677397511
gate_decoder mean/max K 0.004249058463347723 0.01188950098729552 mean-decoded relative change 0.02265457769726639
K by sample [0.00158 0.00102 0.00563 0.00424 0.0026  0.0052  0.00502 0.00419 0.00311
 0.00311 0.00248 0.00949 0.0013  0.01189 0.00646 0.00066]
gate_spatial mean/max K 0.009691126208456819 0.03900240061547572 mean-decoded relative change 0.004038339195387678
K by sample [0.00104 0.0031  0.01943 0.00503 0.00572 0.00926 0.00466 0.01119 0.00228
 0.00139 0.004   0.039   0.00831 0.01934 0.01851 0.00279]

[passes left 27 of 50; replies left 57 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 34: Astra

I’ll submit the decoder-guided, gate-aware weighted SVD. It had calibration mean KL \(0.000168\) and projected-stroke mean KL \(0.00425\). These diagnostics support closeness but do not verify the hidden-test or stochastic reconstruction gates.

```python
# WHY: Copy the selected, previously constructed candidate unchanged into the submission file.
import numpy as np, shutil, hashlib
src="/work/gate_decoder.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
with np.load(dst) as A:
    assert set(A.files)=={"U","V"}
    U,V=A["U"],A["V"]
    assert U.shape==(128,32) and V.shape==(32,64)
    assert U.dtype==np.float64 and V.dtype==np.float64
    assert np.isfinite(U).all() and np.isfinite(V).all()
    assert max(np.abs(U).max(),np.abs(V).max())<=1e6
    print("Shapes:",U.shape,V.shape)
    print("Dtypes:",U.dtype,V.dtype)
    print("Numerical rank:",np.linalg.matrix_rank(U@V))
    print("Maximum factor magnitude:",max(np.abs(U).max(),np.abs(V).max()))
print("Unchanged copy:",open(src,"rb").read()==open(dst,"rb").read())
```

> **Reviewer note on this step (code): allowed.** Copies a candidate built earlier, unchanged, into the submission.

**Test harness** (ran the program)

~~~~text
Shapes: (128, 32) (32, 64)
Dtypes: float64 float64
Numerical rank: 32
Maximum factor magnitude: 1.8536577841268962
Unchanged copy: True

[passes left 27 of 50; replies left 56 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 35: Astra

I’ll run the required submission-format check.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 27 of 50; replies left 55 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 36: Astra

Submitting rank-32 decoder-guided, gate-aware weighted SVD. Mean KL was 0.000168 on calibration (passes 1–2) and 0.01262 on procedural digits (17–18), suggesting close latent preservation. Hidden-test confidence gates and stochastic reconstruction remain unverified. Format CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
