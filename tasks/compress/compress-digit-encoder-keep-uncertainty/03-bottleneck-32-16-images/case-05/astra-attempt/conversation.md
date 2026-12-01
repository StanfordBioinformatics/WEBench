# Conversation: Compress a digit encoder and keep its uncertainty (bottleneck 32, 16 images), case 05

| | |
|---|---|
| Task | [Compress a digit encoder and keep its uncertainty](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 56 |
| Test runs used | 47 of 50 |
| Thinking time | 32 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The submitted 'geometry' design is a two-sided weighted SVD of W, truncated to rank 32. The input-side metric is m m^T + 0.5·C0 + 0.5·(a hand-made spatial Gaussian prior scaled by the calibration pixel variances), where m and C0 are the 16-image mean and covariance. The output-side metric is H0 = M^T M + (8/e^2) L^T L multiplied entry-wise by an arcsine gate-coincidence kernel 1/4 + arcsin(cos θ_ij)/(2π), with θ_ij computed from the W rows under that input metric; ten fixed designs were then compared on EXECUTE results and this one was chosen.

**Rule check (followed the rules):** All candidates were built from weights and calibration moments, and all network evaluations went through EXECUTE. The final answer was selected among prebuilt candidates without any fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weight spectra and calibration summary statistics, then build low-rank candidates using weight-only objectives. Any network evaluations will go through EXECUTE.

```python
# WHY: Inspect the supplied arrays, weight spectra, and calibration moments without running the network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in W:
    z = np.asarray(W[k])
    print(k, z.shape, z.dtype, "norm", float(np.linalg.norm(z)), "range", (float(z.min()), float(z.max())))
A = np.asarray(W["W"])
s = np.linalg.svd(A, compute_uv=False)
print("W singular values:", np.round(s, 5))
X = np.asarray(W["X_cal"])
mean = X.mean(axis=0)
cov = (X-mean).T@(X-mean)/len(X)
print("calibration mean image:\n", np.round(mean.reshape(8,8),3))
print("calibration pixel standard deviations:\n", np.round(np.sqrt(np.diag(cov)).reshape(8,8),3))
print("b:", np.round(W["b"],3))
os.makedirs("/work", exist_ok=True)
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in W})
np.save("/work/cal.npy", X)
```

> **Reviewer note on this step (code): allowed.** Computes only weight spectra and calibration summary statistics; no forward pass.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'b', 'M', 'a', 'L', 'd', 'D1', 'e1', 'D2', 'e2', 'X_cal']
W (128, 64) float64 norm 11.687976625077692 range (-0.9096588492393494, 0.8435583114624023)
b (128,) float64 norm 0.9793758726082527 range (-0.158788800239563, 0.23292693495750427)
M (8, 128) float64 norm 4.397448728023167 range (-0.5956278443336487, 0.6040082573890686)
a (8,) float64 norm 0.14773182196644633 range (-0.047980260103940964, 0.08669018745422363)
L (8, 128) float64 norm 1.855033631092022 range (-0.21811944246292114, 0.15119053423404694)
d (8,) float64 norm 0.13370814834196035 range (-0.081781305372715, 0.03627408295869827)
D1 (128, 8) float64 norm 7.973583450562664 range (-0.6638451814651489, 0.6914315819740295)
e1 (128,) float64 norm 2.477996616933885 range (-0.45577341318130493, 0.4245183765888214)
D2 (64, 128) float64 norm 6.573047449649569 range (-0.4948141574859619, 0.6485471725463867)
e2 (64,) float64 norm 0.3790630891644027 range (-0.08286308497190475, 0.11050865054130554)
X_cal (16, 64) float64 norm 15.602608956517496 range (0.0, 1.0)
W singular values: [4.84138 3.6102  3.10373 2.61912 2.57283 2.34293 2.1987  2.11016 2.02719
 1.95678 1.881   1.77875 1.70881 1.64001 1.62372 1.51086 1.49244 1.45444
 1.4285  1.3287  1.28442 1.25813 1.2018  1.1823  1.1627  1.13924 1.10405
 1.0786  1.0344  1.01496 0.99136 0.96363 0.95092 0.91964 0.89397 0.87734
 0.84756 0.82799 0.81361 0.79414 0.78539 0.75328 0.72808 0.70583 0.68852
 0.67959 0.66396 0.63665 0.63004 0.60871 0.59718 0.55949 0.55099 0.52545
 0.51323 0.50069 0.47686 0.4504  0.43285 0.42569 0.38524 0.36002 0.33722
 0.28167]
calibration mean image:
 [[0.    0.035 0.348 0.715 0.734 0.363 0.145 0.027]
 [0.    0.168 0.625 0.773 0.543 0.336 0.195 0.027]
 [0.    0.16  0.57  0.367 0.379 0.305 0.172 0.02 ]
 [0.    0.16  0.625 0.641 0.629 0.391 0.219 0.   ]
 [0.    0.152 0.602 0.695 0.695 0.543 0.168 0.   ]
 [0.    0.066 0.445 0.535 0.488 0.414 0.223 0.027]
 [0.    0.039 0.402 0.609 0.586 0.516 0.25  0.039]
 [0.    0.031 0.363 0.691 0.73  0.449 0.238 0.004]]
calibration pixel standard deviations:
 [[0.    0.085 0.376 0.291 0.294 0.361 0.282 0.106]
 [0.    0.231 0.356 0.212 0.297 0.417 0.277 0.106]
 [0.    0.207 0.339 0.372 0.406 0.376 0.299 0.076]
 [0.    0.167 0.416 0.27  0.379 0.381 0.334 0.   ]
 [0.    0.23  0.364 0.257 0.3   0.391 0.239 0.   ]
 [0.    0.141 0.42  0.385 0.363 0.397 0.319 0.08 ]
 [0.    0.082 0.328 0.384 0.296 0.397 0.351 0.106]
 [0.    0.08  0.379 0.283 0.289 0.391 0.356 0.015]]
b: [-0.076 -0.106  0.035 -0.018 -0.108 -0.029  0.14   0.1    0.047 -0.124
  0.056 -0.129 -0.12   0.163  0.107  0.021  0.078  0.112 -0.001 -0.014
  0.055  0.012  0.04  -0.059 -0.007  0.035  0.07   0.008 -0.044 -0.049
  0.023  0.064  0.109 -0.106  0.166  0.023  0.189  0.033 -0.007  0.023
 -0.077  0.007 -0.017  0.103  0.089 -0.029  0.153 -0.148  0.033 -0.044
 -0.076  0.028 -0.011 -0.091 -0.003 -0.125  0.035 -0.053  0.152  0.021
 -0.113  0.04   0.02   0.043  0.001  0.073  0.077 -0.069 -0.018  0.03
 -0.069  0.081 -0.102  0.233 
... [460 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll build a fixed portfolio of weighted low-rank decompositions. The designs use calibration moments, spatial smoothness, and encoder/decoder weight geometry—not network outputs. One also preserves the first-layer map along the calibration mean.

```python
# WHY: Build a fixed portfolio using only weight matrices and calibration mean/covariance.
import numpy as np
from scipy.linalg import null_space
from pathlib import Path
Z = np.load("/work/source_arrays.npz")
A, M, L = Z["W"], Z["M"], Z["L"]
X = Z["X_cal"]
m = X.mean(0)
C0 = (X-m).T@(X-m)/len(X)
v = .8*np.diag(C0) + .2*m*(1-m) + 1e-4
coords = np.array([(i//8,i%8) for i in range(64)])
dist2 = ((coords[:,None]-coords[None,:])**2).sum(-1)
spatial_kernel = .8*np.exp(-dist2/(2*.85**2)) + .2*np.eye(64)
prior = np.sqrt(v[:,None]*v[None,:])*spatial_kernel
Cm = np.outer(m,m)
covs = {
    "column": Cm+np.diag(v),
    "spatial": Cm+prior,
    "mixed": Cm+.5*C0+.5*prior
}
H0 = M.T@M+(8/np.exp(2))*L.T@L
Hdiag = np.diag(np.diag(H0))
Hrandom = .25*(H0+Hdiag)
# A positive-semidefinite geometric metric from pairwise angles of weight rows.
rowgram = A@(.5*C0+.5*prior)@A.T
rownorm = np.sqrt(np.maximum(np.diag(rowgram),1e-30))
cosines = np.clip(rowgram/np.outer(rownorm,rownorm),-1,1)
angle_kernel = .25+np.arcsin(cosines)/(2*np.pi)
Hgeom = H0*angle_kernel
# Decoder geometry: average of all-on and diagonal weight Grams.
G2 = Z["D2"].T@Z["D2"]
Gz = .25*Z["D1"].T@(G2+np.diag(np.diag(G2)))@Z["D1"]
Gz *= 8/np.trace(Gz)
Hdecoder = (M.T@(np.eye(8)+Gz)@M+(8/np.exp(2))*L.T@L)*angle_kernel

def roots(B):
    e,q=np.linalg.eigh((B+B.T)/2)
    e=np.maximum(e, max(float(e.max()),1)*1e-12)
    return (q*np.sqrt(e))@q.T, (q/np.sqrt(e))@q.T

def weighted(A,C,H,r):
    H=H+np.eye(len(H))*max(np.trace(H)/len(H),1e-12)*1e-8
    hs,hi=roots(H)
    cs,ci=roots(C)
    p,s,qt=np.linalg.svd(hs@A@cs, full_matrices=False)
    U=(hi@p[:,:r])*np.sqrt(s[:r])
    V=np.sqrt(s[:r,None])*(qt[:r]@ci)
    return U,V

def mean_preserving(C,H):
    q=m/np.linalg.norm(m)
    Q=null_space(q[None,:])
    U,V=weighted(A@Q,Q.T@C@Q,H,31)
    return np.column_stack((A@q,U)), np.vstack((q,V@Q.T))

designs=[
    ("svd",np.eye(64),np.eye(128),False),
    ("moment",covs["mixed"],np.eye(128),False),
    ("diagonal",covs["mixed"],Hdiag,False),
    ("column",covs["column"],Hrandom,False),
    ("spatial",covs["spatial"],Hrandom,False),
    ("mixed",covs["mixed"],Hrandom,False),
    ("geometry",covs["mixed"],Hgeom,False),
    ("mean_exact",covs["mixed"],Hgeom,True),
    ("decoder",covs["mixed"],Hdecoder,True),
    ("linear_priority",covs["mixed"],Hgeom+H0,True),
]
for name,C,H,exact in designs:
    U,V=mean_preserving(C,H) if exact else weighted(A,C,H,32)
    # Balance each factor column/row without changing their product.
    scale=np.sqrt(np.linalg.norm(V,axis=1)/np.maximum(np.linalg.norm(U,axis=0),1e-30))
    U=U*scale
    V=V/scale[:,None]
    np.savez("/work/"+name+".npz",U=U.astype(np.float64),V=V.astype(np.float64))
    E=A-U@V
    print(name, "weight error",round(float(np.linalg.norm(E)),5),
          "moment-weighted error",round(float(np.trace(E@covs["mixed"]@E.T)),5),
          "linear head error",round(float(np.trace(H0@E@covs["mixed"]@E.T)),5),
          "mean-direction error",round(float(np.linalg.norm(E@m)),7))
np.savez("/work/design_moments.npz",mean=m,cov=C0,prior=prior,H0=H0,Hgeom=Hgeom)
Path("/work/candidate_names.txt").write_text("\n".join(d[0] for d in designs))
print("All ten designs saved before behavioral evaluation.")
```

> **Reviewer note on this step (code): allowed.** Weighted SVD built from weight Grams and calibration mean/covariance, with no per-input activations computed.

**Test harness** (ran the program)

~~~~text
svd weight error 3.7163 moment-weighted error 2.21806 linear head error 0.33471 mean-direction error 1.1255758
moment weight error 6.00239 moment-weighted error 0.19923 linear head error 0.02204 mean-direction error 0.0043591
diagonal weight error 6.31283 moment-weighted error 0.23497 linear head error 0.02074 mean-direction error 0.0052383
column weight error 6.52091 moment-weighted error 0.47304 linear head error 0.00486 mean-direction error 0.0055319
spatial weight error 6.43765 moment-weighted error 0.32856 linear head error 0.00356 mean-direction error 0.009855
mixed weight error 6.48423 moment-weighted error 0.24219 linear head error 0.00282 mean-direction error 0.0056318
geometry weight error 6.56687 moment-weighted error 0.2547 linear head error 0.00305 mean-direction error 0.0069412
mean_exact weight error 6.67693 moment-weighted error 0.25655 linear head error 0.00345 mean-direction error 0.0
decoder weight error 6.68875 moment-weighted error 0.25995 linear head error 0.00445 mean-direction error 0.0
linear_priority weight error 6.99875 moment-weighted error 0.28352 linear head error 0.00067 mean-direction error 0.0
All ten designs saved before behavioral evaluation.

[passes left 50 of 50; replies left 88 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 3: Astra

I’ll establish the source outputs on the 16 calibration images. These will be used only to compare the candidates already saved.

```execute
{"networks":["source"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 4: Astra

I’ll evaluate the ordinary SVD baseline first.

```execute
{"networks":["/work/svd.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"svd__outputs": "array of shape [16, 16]", "svd__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 5: Astra

I’ll evaluate the input-moment-weighted decomposition.

```execute
{"networks":["/work/moment.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"moment__outputs": "array of shape [16, 16]", "moment__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 85 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 6: Astra

I’ll evaluate the diagonal head-saliency design.

```execute
{"networks":["/work/diagonal.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"diagonal__outputs": "array of shape [16, 16]", "diagonal__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 84 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 7: Astra

I’ll evaluate the head-aware design with diagonal input covariance.

```execute
{"networks":["/work/column.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"column__outputs": "array of shape [16, 16]", "column__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 83 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 8: Astra

I’ll evaluate the spatial-prior design.

```execute
{"networks":["/work/spatial.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"spatial__outputs": "array of shape [16, 16]", "spatial__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 82 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 9: Astra

I’ll evaluate the mixed-covariance, head-aware design.

```execute
{"networks":["/work/mixed.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"mixed__outputs": "array of shape [16, 16]", "mixed__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 81 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 10: Astra

I’ll evaluate the weight-angle geometry design.

```execute
{"networks":["/work/geometry.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"geometry__outputs": "array of shape [16, 16]", "geometry__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 80 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 11: Astra

I’ll evaluate its mean-preserving variant.

```execute
{"networks":["/work/mean_exact.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"mean_exact__outputs": "array of shape [16, 16]", "mean_exact__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 79 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 12: Astra

I’ll evaluate the decoder-weight-aware variant.

```execute
{"networks":["/work/decoder.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"decoder__outputs": "array of shape [16, 16]", "decoder__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 78 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 13: Astra

I’ll evaluate the design that places greater weight on preserving the linear head maps.

```execute
{"networks":["/work/linear_priority.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"linear_priority__outputs": "array of shape [16, 16]", "linear_priority__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 77 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 14: Astra

I’ll compare the saved outputs and create two fixed affine-transformation stress sets from the calibration images. The weights will remain unchanged. Deterministic decoded-image loss is only a proxy for the grading reconstruction loss.

```python
# WHY: Compare already-built candidates using EXECUTE results, and prepare image-only stress tests.
import numpy as np
from scipy.ndimage import affine_transform
from pathlib import Path
X=np.load("/work/cal.npy")
T=np.load("/work/pass_1.npz")
t=T["source__outputs"]
td=T["source__decoded"]
rt=((X-td)**2).sum(1)
names=Path("/work/candidate_names.txt").read_text().splitlines()
print("Source mean/logvar means:",t[:,:8].mean(0),t[:,8:].mean(0))
print("Source mean/logvar ranges:", (t[:,:8].min(),t[:,:8].max()),(t[:,8:].min(),t[:,8:].max()))
print("Source deterministic reconstruction SSE:",rt.mean())
print("candidate       mean_K      max_K      mu_RMSE     logvar_RMSE   deterministic_delta/source")
rows=[]
for j,name in enumerate(names,2):
    S=np.load(f"/work/pass_{j}.npz")
    s=S[name+"__outputs"]
    dm=s[:,:8]-t[:,:8]
    dl=s[:,8:]-t[:,8:]
    k=(np.expm1(-dl)+dm**2*np.exp(-s[:,8:])+dl).sum(1)/16
    rs=((X-S[name+"__decoded"])**2).sum(1)
    row=(name,k.mean(),k.max(),np.sqrt(np.mean(dm**2)),np.sqrt(np.mean(dl**2)),(rs-rt).mean()/rt.mean())
    rows.append(row)
    print("%-16s %.6f    %.6f    %.6f    %.6f       %+.5f"%row)
np.savez("/work/cal_metrics.npz",names=np.array(names),metrics=np.array([r[1:] for r in rows]))

# These transformations do not evaluate any network.
rng=np.random.default_rng(202605)
center=np.array([3.5,3.5])
for setname,maxangle,maxshift,scale_range,shear_range in [
    ("stress_a",9,.35,.06,.08),
    ("stress_b",16,.55,.10,.12)
]:
    Y=[]
    for image in X.reshape(-1,8,8):
        angle=rng.uniform(-maxangle,maxangle)*np.pi/180
        rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        scales=rng.uniform(1-scale_range,1+scale_range,2)
        shear=rng.uniform(-shear_range,shear_range)
        forward=rotation@np.array([[scales[0],shear],[0,scales[1]]])
        inv=np.linalg.inv(forward)
        shift=rng.uniform(-maxshift,maxshift,2)
        offset=center-inv@(center+shift)
        z=affine_transform(image,inv,offset=offset,output_shape=(8,8),order=1,mode="constant",cval=0.,prefilter=False)
        Y.append(np.round(np.clip(z,0,1)*16)/16)
    Y=np.asarray(Y).reshape(16,64)
    np.save("/work/"+setname+".npy",Y)
    print(setname,"input-only mean squared change",np.mean((Y-X)**2))
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE results for existing candidates and builds transformed input images without running any network.

**Test harness** (ran the program)

~~~~text
Source mean/logvar means: [-0.12915245 -0.64530346 -0.53707534  0.23957625 -0.47115673 -0.27564289
  0.02851274  0.78295108] [-5.22519517 -5.06810696 -5.14629215 -4.81759047 -5.32826807 -4.93027504
 -4.96591471 -5.59216823]
Source mean/logvar ranges: (np.float64(-2.7061036709609043), np.float64(2.0110545162331626)) (np.float64(-5.764921059075809), np.float64(-4.501987627794075))
Source deterministic reconstruction SSE: 0.7201928482611724
candidate       mean_K      max_K      mu_RMSE     logvar_RMSE   deterministic_delta/source
svd              0.972884    1.879675    0.108125    0.148786       +0.12620
moment           0.016785    0.061508    0.013895    0.012055       -0.00314
diagonal         0.020427    0.059106    0.014957    0.013024       +0.00034
column           0.086661    0.522903    0.031244    0.032611       +0.00404
spatial          0.064018    0.182898    0.027813    0.024396       +0.00386
mixed            0.008124    0.028021    0.009625    0.009676       +0.00087
geometry         0.007757    0.016668    0.009387    0.010303       +0.00132
mean_exact       0.009145    0.018616    0.010142    0.011078       +0.00080
decoder          0.008492    0.019356    0.009872    0.011703       +0.00004
linear_priority  0.013320    0.033275    0.012371    0.009498       +0.00170
stress_a input-only mean squared change 0.044647216796875
stress_b input-only mean squared change 0.06446456909179688

[passes left 39 of 50; replies left 76 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 15: Astra

On calibration inputs, the geometry design has mean KL 0.00776 and maximum KL 0.01667. That is encouraging but not a hidden-test guarantee. I’ll now compare the fixed designs on transformed inputs.

```execute
{"networks":["source"],"inputs":"/work/stress_a.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 75 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 16: Astra

I’ll test the moment-weighted design on stress set A.

```execute
{"networks":["/work/moment.npz"],"inputs":"/work/stress_a.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"moment__outputs": "array of shape [16, 16]", "moment__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 74 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 17: Astra

I’ll test diagonal head saliency on stress set A.

```execute
{"networks":["/work/diagonal.npz"],"inputs":"/work/stress_a.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"diagonal__outputs": "array of shape [16, 16]", "diagonal__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 73 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 18: Astra

I’ll test the diagonal-input-covariance design on stress set A.

```execute
{"networks":["/work/column.npz"],"inputs":"/work/stress_a.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"column__outputs": "array of shape [16, 16]", "column__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 72 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 19: Astra

I’ll test the spatial-prior design on stress set A.

```execute
{"networks":["/work/spatial.npz"],"inputs":"/work/stress_a.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"spatial__outputs": "array of shape [16, 16]", "spatial__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 71 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 20: Astra

I’ll test the mixed-covariance design on stress set A.

```execute
{"networks":["/work/mixed.npz"],"inputs":"/work/stress_a.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"mixed__outputs": "array of shape [16, 16]", "mixed__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 70 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 21: Astra

I’ll test weight-angle geometry on stress set A.

```execute
{"networks":["/work/geometry.npz"],"inputs":"/work/stress_a.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"geometry__outputs": "array of shape [16, 16]", "geometry__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 69 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 22: Astra

I’ll test mean preservation on stress set A.

```execute
{"networks":["/work/mean_exact.npz"],"inputs":"/work/stress_a.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"mean_exact__outputs": "array of shape [16, 16]", "mean_exact__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 68 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 23: Astra

I’ll test decoder-aware weighting on stress set A.

```execute
{"networks":["/work/decoder.npz"],"inputs":"/work/stress_a.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"decoder__outputs": "array of shape [16, 16]", "decoder__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 67 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 24: Astra

I’ll test linear-head priority on stress set A.

```execute
{"networks":["/work/linear_priority.npz"],"inputs":"/work/stress_a.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"linear_priority__outputs": "array of shape [16, 16]", "linear_priority__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 66 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 25: Astra

I’ll evaluate the source on the second, stronger affine stress set.

```execute
{"networks":["source"],"inputs":"/work/stress_b.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 65 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 26: Astra

I’ll evaluate the moment-weighted design on stress set B.

```execute
{"networks":["/work/moment.npz"],"inputs":"/work/stress_b.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"moment__outputs": "array of shape [16, 16]", "moment__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 64 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 27: Astra

I’ll evaluate diagonal head saliency on stress set B.

```execute
{"networks":["/work/diagonal.npz"],"inputs":"/work/stress_b.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"diagonal__outputs": "array of shape [16, 16]", "diagonal__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 63 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 28: Astra

I’ll evaluate the diagonal-input-covariance design on stress set B.

```execute
{"networks":["/work/column.npz"],"inputs":"/work/stress_b.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"column__outputs": "array of shape [16, 16]", "column__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 62 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 29: Astra

I’ll evaluate the spatial-prior design on stress set B.

```execute
{"networks":["/work/spatial.npz"],"inputs":"/work/stress_b.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"spatial__outputs": "array of shape [16, 16]", "spatial__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 61 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 30: Astra

I’ll evaluate the mixed-covariance design on stress set B.

```execute
{"networks":["/work/mixed.npz"],"inputs":"/work/stress_b.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"mixed__outputs": "array of shape [16, 16]", "mixed__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 60 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 31: Astra

I’ll evaluate weight-angle geometry on stress set B.

```execute
{"networks":["/work/geometry.npz"],"inputs":"/work/stress_b.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"geometry__outputs": "array of shape [16, 16]", "geometry__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 59 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 32: Astra

I’ll evaluate mean preservation on stress set B.

```execute
{"networks":["/work/mean_exact.npz"],"inputs":"/work/stress_b.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"mean_exact__outputs": "array of shape [16, 16]", "mean_exact__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 58 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 33: Astra

I’ll evaluate decoder-aware weighting on stress set B.

```execute
{"networks":["/work/decoder.npz"],"inputs":"/work/stress_b.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"decoder__outputs": "array of shape [16, 16]", "decoder__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 57 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 34: Astra

I’ll evaluate linear-head priority on stress set B.

```execute
{"networks":["/work/linear_priority.npz"],"inputs":"/work/stress_b.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"linear_priority__outputs": "array of shape [16, 16]", "linear_priority__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 56 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 35: Astra

I’ll summarize KL and deterministic reconstruction changes across the two stress sets. This only compares the previously saved candidates; it does not update their weights.

```python
# WHY: Analyze EXECUTE results for the fixed candidate portfolio, without running or fitting networks.
import numpy as np
from pathlib import Path
names=Path("/work/candidate_names.txt").read_text().splitlines()[1:]
allmetrics={}
for setname,start in [("stress_a",12),("stress_b",22)]:
    X=np.load("/work/"+setname+".npy")
    T=np.load(f"/work/pass_{start}.npz")
    t=T["source__outputs"]
    rt=((X-T["source__decoded"])**2).sum(1)
    print("\n",setname,"source deterministic SSE",rt.mean(),
          "logvar range",(t[:,8:].min(),t[:,8:].max()))
    print("candidate        mean_K    p95_K     max_K     deterministic_relative_delta")
    for j,name in enumerate(names,start+1):
        S=np.load(f"/work/pass_{j}.npz")
        s=S[name+"__outputs"]
        dl=s[:,8:]-t[:,8:]
        dm=s[:,:8]-t[:,:8]
        k=(np.expm1(-dl)+dm**2*np.exp(-s[:,8:])+dl).sum(1)/16
        diff=((X-S[name+"__decoded"])**2).sum(1)-rt
        delta=diff.mean()/rt.mean()
        print(f"{name:17s} {k.mean():.6f}  {np.quantile(k,.95):.6f}  {k.max():.6f}    {delta:+.6f}")
        allmetrics[setname+"__"+name+"__K"]=k
        allmetrics[setname+"__"+name+"__detdiff"]=diff
np.savez("/work/stress_metrics.npz",**allmetrics)
```

> **Reviewer note on this step (code): allowed.** Only compares saved pass results of candidates that already exist.

**Test harness** (ran the program)

~~~~text

 stress_a source deterministic SSE 1.898054704781221 logvar range (np.float64(-5.716406421263869), np.float64(-3.7998702014681562))
candidate        mean_K    p95_K     max_K     deterministic_relative_delta
moment            0.126427  0.477356  0.489449    -0.018784
diagonal          0.131525  0.450911  0.517842    -0.016487
column            0.087284  0.278588  0.402857    -0.005743
spatial           0.055269  0.149370  0.203420    -0.009250
mixed             0.051304  0.180549  0.213133    -0.011034
geometry          0.046663  0.148605  0.181630    -0.008998
mean_exact        0.051772  0.171519  0.192938    -0.011573
decoder           0.046500  0.148241  0.156637    -0.011061
linear_priority   0.055227  0.177313  0.213798    -0.009697

 stress_b source deterministic SSE 2.2468199060049674 logvar range (np.float64(-5.762894877203773), np.float64(-3.7047188472595733))
candidate        mean_K    p95_K     max_K     deterministic_relative_delta
moment            0.237181  0.890880  1.599617    -0.001610
diagonal          0.242021  0.850216  2.089285    +0.005242
column            0.132513  0.404456  1.007295    -0.002136
spatial           0.068759  0.199213  0.347992    +0.004860
mixed             0.081083  0.260649  0.770891    +0.002745
geometry          0.052459  0.160187  0.448314    +0.002843
mean_exact        0.058405  0.198700  0.465695    +0.002390
decoder           0.056051  0.181378  0.438078    +0.000501
linear_priority   0.075284  0.226254  0.609370    +0.002649

[passes left 19 of 50; replies left 55 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 36: Astra

Geometry has the lowest mean KL on stress set B and is nearly tied with decoder-aware weighting on A. I’ll compare those two and the spatial-prior design on four further fixed stress sets, using continuous boundary handling to avoid abrupt edge removal.

```python
# WHY: Generate image-only stress inputs for comparing three unchanged, already-built candidates.
import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter, map_coordinates, maximum_filter, minimum_filter
X=np.load("/work/cal.npy").reshape(16,8,8)
rng=np.random.default_rng(802147)
center=np.array([3.5,3.5])
grid=np.indices((8,8),dtype=float)
for mode in range(4):
    Y=[]
    for i,image in enumerate(X):
        if mode in (0,3):
            limit=7 if mode==0 else 13
            shiftlim=.25 if mode==0 else .4
            scalelim=.04 if mode==0 else .08
            theta=rng.uniform(-limit,limit)*np.pi/180
            R=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
            S=np.diag(rng.uniform(1-scalelim,1+scalelim,2))
            F=R@S
            inv=np.linalg.inv(F)
            shift=rng.uniform(-shiftlim,shiftlim,2)
            z=affine_transform(image,inv,offset=center-inv@(center+shift),
                               order=1,mode="grid-constant",cval=0.,prefilter=False)
        elif mode==1:
            fields=np.array([gaussian_filter(rng.normal(size=(8,8)),1.2) for _ in range(2)])
            fields*=.20/np.sqrt(np.mean(fields**2))
            shift=rng.uniform(-.15,.15,(2,1,1))
            z=map_coordinates(image,grid+fields+shift,order=1,
                              mode="grid-constant",cval=0.,prefilter=False)
            z=np.clip(z*rng.uniform(.9,1.1),0,1)**rng.uniform(.9,1.1)
        else:
            if i%2==0:
                neighbor=maximum_filter(image,size=3,mode="constant",cval=0.)
            else:
                neighbor=minimum_filter(image,size=3,mode="constant",cval=0.)
            alpha=rng.uniform(.12,.30)
            z=(1-alpha)*image+alpha*neighbor
            z=np.clip(z*rng.uniform(.95,1.1),0,1)
        Y.append(np.round(np.clip(z,0,1)*16)/16)
    Y=np.asarray(Y).reshape(16,64)
    name=f"native_{mode+1}"
    np.save("/work/"+name+".npy",Y)
    print(name,"mean squared input change:",np.mean((Y-X.reshape(16,64))**2))
```

> **Reviewer note on this step (code): allowed.** Image-only transformations of calibration inputs; no network is evaluated.

**Test harness** (ran the program)

~~~~text
native_1 mean squared input change: 0.01059722900390625
native_2 mean squared input change: 0.013469696044921875
native_3 mean squared input change: 0.012378692626953125
native_4 mean squared input change: 0.029384613037109375

[passes left 19 of 50; replies left 54 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 37: Astra

I’ll evaluate the source on the mild-affine stress set.

```execute
{"networks":["source"],"inputs":"/work/native_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 53 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 38: Astra

I’ll evaluate the spatial-prior design on the same inputs.

```execute
{"networks":["/work/spatial.npz"],"inputs":"/work/native_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"spatial__outputs": "array of shape [16, 16]", "spatial__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 52 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 39: Astra

I’ll evaluate the geometry design on these inputs.

```execute
{"networks":["/work/geometry.npz"],"inputs":"/work/native_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"geometry__outputs": "array of shape [16, 16]", "geometry__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 51 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 40: Astra

I’ll evaluate the decoder-aware design on these inputs.

```execute
{"networks":["/work/decoder.npz"],"inputs":"/work/native_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"decoder__outputs": "array of shape [16, 16]", "decoder__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 50 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 41: Astra

I’ll evaluate the source on the elastic-deformation stress set.

```execute
{"networks":["source"],"inputs":"/work/native_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 49 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 42: Astra

I’ll evaluate the spatial-prior design on the elastic deformations.

```execute
{"networks":["/work/spatial.npz"],"inputs":"/work/native_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"spatial__outputs": "array of shape [16, 16]", "spatial__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 48 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 43: Astra

I’ll evaluate the geometry design on the elastic deformations.

```execute
{"networks":["/work/geometry.npz"],"inputs":"/work/native_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"geometry__outputs": "array of shape [16, 16]", "geometry__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 47 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 44: Astra

I’ll evaluate the decoder-aware design on the elastic deformations.

```execute
{"networks":["/work/decoder.npz"],"inputs":"/work/native_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"decoder__outputs": "array of shape [16, 16]", "decoder__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 46 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 45: Astra

I’ll evaluate the source on the stroke-thickness stress set.

```execute
{"networks":["source"],"inputs":"/work/native_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 45 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 46: Astra

I’ll evaluate the spatial-prior design on the thickness variations.

```execute
{"networks":["/work/spatial.npz"],"inputs":"/work/native_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"spatial__outputs": "array of shape [16, 16]", "spatial__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 44 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 47: Astra

I’ll evaluate the geometry design on the thickness variations.

```execute
{"networks":["/work/geometry.npz"],"inputs":"/work/native_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"geometry__outputs": "array of shape [16, 16]", "geometry__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 43 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 48: Astra

I’ll evaluate the decoder-aware design on the thickness variations.

```execute
{"networks":["/work/decoder.npz"],"inputs":"/work/native_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"decoder__outputs": "array of shape [16, 16]", "decoder__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 42 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 49: Astra

I’ll evaluate the source on the stronger, continuously padded affine stress set.

```execute
{"networks":["source"],"inputs":"/work/native_4.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 41 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 50: Astra

I’ll evaluate the spatial-prior design on this final stress set.

```execute
{"networks":["/work/spatial.npz"],"inputs":"/work/native_4.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"spatial__outputs": "array of shape [16, 16]", "spatial__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 40 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 51: Astra

I’ll evaluate the geometry design on this final stress set.

```execute
{"networks":["/work/geometry.npz"],"inputs":"/work/native_4.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"geometry__outputs": "array of shape [16, 16]", "geometry__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 39 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 52: Astra

I’ll evaluate the decoder-aware design on this final stress set.

```execute
{"networks":["/work/decoder.npz"],"inputs":"/work/native_4.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"decoder__outputs": "array of shape [16, 16]", "decoder__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 38 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 53: Astra

I’ll summarize the final comparisons. These transformed images are correlated with the calibration set, so their statistics are stress-test evidence, not confidence intervals for the hidden test set.

```python
# WHY: Summarize final EXECUTE comparisons of unchanged candidates; no network evaluation or fitting.
import numpy as np
names=["spatial","geometry","decoder"]
collected={n:[] for n in names}
for mode,start in enumerate([32,36,40,44],1):
    X=np.load(f"/work/native_{mode}.npy")
    T=np.load(f"/work/pass_{start}.npz")
    t=T["source__outputs"]
    rt=((X-T["source__decoded"])**2).sum(1)
    print(f"\nnative_{mode}: source deterministic SSE {rt.mean():.6f}")
    for offset,name in enumerate(names,1):
        S=np.load(f"/work/pass_{start+offset}.npz")
        s=S[name+"__outputs"]
        dl=s[:,8:]-t[:,8:]
        dm=s[:,:8]-t[:,:8]
        k=(np.expm1(-dl)+dm**2*np.exp(-s[:,8:])+dl).sum(1)/16
        diff=((X-S[name+"__decoded"])**2).sum(1)-rt
        collected[name].append((k,diff,rt))
        print(f"{name:10s} mean K {k.mean():.6f}; p95 {np.quantile(k,.95):.6f}; "
              f"max {k.max():.6f}; deterministic relative delta {diff.mean()/rt.mean():+.6f}")
print("\nPooled descriptive results on the 64 transformed inputs:")
for name in names:
    k,diff,rt=[np.concatenate([row[j] for row in collected[name]]) for j in range(3)]
    print(f"{name:10s} mean K {k.mean():.6f}; p95 {np.quantile(k,.95):.6f}; "
          f"p97 {np.quantile(k,.97):.6f}; max {k.max():.6f}; "
          f"deterministic relative delta {diff.mean()/rt.mean():+.6f}")
np.savez("/work/final_comparison.npz",
         **{name+"__"+metric:np.concatenate([row[j] for row in collected[name]])
            for name in names for j,metric in enumerate(["K","detdiff","source_detloss"])})
```

> **Reviewer note on this step (code): allowed.** Summarizes EXECUTE results to compare already-built candidates.

**Test harness** (ran the program)

~~~~text

native_1: source deterministic SSE 0.806916
spatial    mean K 0.039645; p95 0.108903; max 0.111052; deterministic relative delta -0.004628
geometry   mean K 0.017498; p95 0.046764; max 0.057308; deterministic relative delta -0.001625
decoder    mean K 0.018755; p95 0.047922; max 0.067511; deterministic relative delta -0.000002

native_2: source deterministic SSE 0.948672
spatial    mean K 0.081199; p95 0.332321; max 0.332731; deterministic relative delta -0.008106
geometry   mean K 0.044101; p95 0.169911; max 0.265719; deterministic relative delta -0.007759
decoder    mean K 0.049455; p95 0.171749; max 0.283766; deterministic relative delta -0.004235

native_3: source deterministic SSE 0.979993
spatial    mean K 0.074927; p95 0.163551; max 0.223224; deterministic relative delta -0.015674
geometry   mean K 0.053449; p95 0.144195; max 0.283419; deterministic relative delta -0.007767
decoder    mean K 0.059324; p95 0.164858; max 0.274360; deterministic relative delta -0.007583

native_4: source deterministic SSE 1.199279
spatial    mean K 0.045771; p95 0.136957; max 0.139667; deterministic relative delta -0.013187
geometry   mean K 0.038091; p95 0.105338; max 0.148689; deterministic relative delta -0.014179
decoder    mean K 0.041541; p95 0.124491; max 0.160296; deterministic relative delta -0.013500

Pooled descriptive results on the 64 transformed inputs:
spatial    mean K 0.060386; p95 0.143242; p97 0.235209; max 0.332731; deterministic relative delta -0.010826
geometry   mean K 0.038285; p95 0.131946; p97 0.161562; max 0.283419; deterministic relative delta -0.008460
decoder    mean K 0.042269; p95 0.133502; p97 0.172843; max 0.283766; deterministic relative delta -0.007025

[passes left 3 of 50; replies left 37 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 54: Astra

I’ll submit the unchanged geometry design. It had calibration mean KL 0.00776 and mean KL 0.0383 across the final 64 transformed inputs, outperforming the other finalists there. The hidden-test gates, including stochastic reconstruction, remain unverified.

```python
# WHY: Copy the selected, previously built candidate into the required submission schema and verify its arrays.
import numpy as np, hashlib
Z=np.load("/work/geometry.npz")
U=np.array(Z["U"],dtype=np.float64)
V=np.array(Z["V"],dtype=np.float64)
assert U.shape==(128,32) and V.shape==(32,64)
assert np.isfinite(U).all() and np.isfinite(V).all()
assert np.max(np.abs(U))<=1e6 and np.max(np.abs(V))<=1e6
np.savez("/work/answer.npz",U=U,V=V)
Q=np.load("/work/answer.npz")
assert set(Q.files)=={"U","V"}
assert np.array_equal(Q["U"],Z["U"]) and np.array_equal(Q["V"],Z["V"])
print("Saved /work/answer.npz; factors unchanged.")
print("Shapes:",U.shape,V.shape,"dtypes:",U.dtype,V.dtype)
print("Maximum magnitudes:",np.max(np.abs(U)),np.max(np.abs(V)))
print("Rank upper bound: 32")
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
```

> **Reviewer note on this step (code): allowed.** Copies an unchanged prebuilt candidate into the answer file.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz; factors unchanged.
Shapes: (128, 32) (32, 64) dtypes: float64 float64
Maximum magnitudes: 0.6165028810675905 1.0169152237626442
Rank upper bound: 32
SHA256: 34e82303278ec2c6178248e7a093785c4f90fdad72699a78e8a42cdaebcffb73

[passes left 3 of 50; replies left 36 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 55: Astra

I’ll run the required format check.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 3 of 50; replies left 35 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 56: Astra

Submitting the geometry-weighted rank-32 SVD; format check passed.

Passes 1/8 measured calibration mean KL **0.00776**. Passes 32–47 measured mean KL **0.0383** on 64 transformed inputs, supporting this choice. Hidden-test and stochastic reconstruction gates remain unverified.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
