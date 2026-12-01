# Conversation: Compress a digit encoder and keep its uncertainty (bottleneck 24, 64 images), case 10

| | |
|---|---|
| Task | [Compress a digit encoder and keep its uncertainty](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 67 |
| Test runs used | 50 of 50 |
| Thinking time | 37 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Final answer (geometry_kl, reply 62) minimizes by L-BFGS a weight-only quadratic matrix-error objective E=UV-W, weighted on rows by head metric M^T M + 8e^{-6} L^T L times an analytic Gaussian-orthant ReLU co-activation matrix (from W, b, calibration mean and regularized covariance), plus first/second-order ReLU-gate correction terms. On inputs it is weighted by a shrunk calibration covariance augmented with a quarter-pixel translation prior plus mean outer product. It starts from the two-sided weighted SVD and was picked over other candidates using EXECUTE KL comparisons on calibration images.

**Rule check (followed the rules):** All candidates came from weighted SVD or quadratic objectives built from weights and data summary statistics, and all network evaluation went through EXECUTE. The final choice was a selection among prebuilt candidates.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights and calibration mean/covariance, then build weight-based low-rank candidates. Any network evaluation will use EXECUTE.
```python
# WHY: Inspect supplied arrays and their weight/data-summary statistics without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    v = np.asarray(W[k])
    print(k, v.shape, v.dtype, "min/max", float(v.min()), float(v.max()),
          "norm", float(np.linalg.norm(v)))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
```


I’ll inspect the weights and calibration mean/covariance, without running the network.
```python
# WHY: Inspect supplied arrays and weight/data-summary statistics without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    v = np.asarray(W[k])
    print(k, v.shape, v.dtype, "min/max", float(v.min()), float(v.max()),
          "norm", float(np.linalg.norm(v)))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
```

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the arrays and weight statistics without running the network.
```python
# WHY: Inspect supplied arrays and weight/data-summary statistics without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    v = np.asarray(W[k])
    print(k, v.shape, v.dtype, "min/max", float(v.min()), float(v.max()),
          "norm", float(np.linalg.norm(v)))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Only prints array shapes and norms; no network is run.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'b', 'M', 'a', 'L', 'd', 'D1', 'e1', 'D2', 'e2', 'X_cal']
W (128, 64) float64 min/max -0.9730707406997681 0.8307297229766846 norm 10.944564240297433
b (128,) float64 min/max -0.14421796798706055 0.2836403250694275 norm 0.9584660033103151
M (8, 128) float64 min/max -0.5455165505409241 0.5892772078514099 norm 3.978401023079263
a (8,) float64 min/max -0.0793621689081192 0.07314609736204147 norm 0.14495560233810942
L (8, 128) float64 min/max -0.2336876392364502 0.09312018752098083 norm 1.8693926034334398
d (8,) float64 min/max -0.08827366679906845 0.05804593861103058 norm 0.17390160800320476
D1 (128, 8) float64 min/max -0.759048581123352 0.7587719559669495 norm 8.208363228253207
e1 (128,) float64 min/max -0.5659481287002563 0.40409067273139954 norm 2.5880971175923055
D2 (64, 128) float64 min/max -0.5417085886001587 0.634170651435852 norm 7.409920514721322
e2 (64,) float64 min/max -0.12040404230356216 0.11680682748556137 norm 0.4022074387460556
X_cal (64, 64) float64 min/max 0.0 1.0 norm 31.02915715500503

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

I’ll examine how much weight and input energy a rank-24 approximation can retain, and save calibration batches for EXECUTE.
```python
# WHY: Compute only weight decompositions and calibration summary statistics; prepare inputs without evaluating them.
import numpy as np
s = np.load("/work/source_arrays.npz")
W0, X = s["W"], s["X_cal"]
m = X.mean(axis=0)
C = (X-m).T @ (X-m) / len(X)
S = X.T @ X / len(X)
np.savez("/work/summaries.npz", mean=m, cov=C, second=S)
for name, A in [("W",W0), ("input second moment", S), ("input covariance", C),
                ("M",s["M"]), ("L",s["L"])]:
    sv = np.linalg.svd(A,compute_uv=False)
    print(name, np.round(sv,5))
    if name=="W":
        print("rank24 discarded squared-norm fraction", np.sum(sv[24:]**2)/np.sum(sv**2))
print("pixel means:\n", np.round(m.reshape(8,8),3))
print("pixel variances:\n", np.round(np.diag(C).reshape(8,8),3))
for i in range(8):
    np.save(f"/work/cal8_{i}.npy", X[8*i:8*(i+1)])
for i in range(16):
    np.save(f"/work/cal4_{i}.npy", X[4*i:4*(i+1)])
```

> **Reviewer note on this step (code): allowed.** SVD of weights plus calibration mean and covariance; inputs are saved but not evaluated.

**Test harness** (ran the program)

~~~~text
W [3.41651 3.30626 2.89512 2.5934  2.43507 2.25908 2.21118 2.11071 2.01238
 1.91992 1.88359 1.85488 1.74834 1.61713 1.57935 1.53237 1.44056 1.39149
 1.35014 1.31039 1.27248 1.24554 1.19565 1.17359 1.15512 1.11741 1.09947
 1.08045 1.03056 1.01139 0.99176 0.97178 0.93819 0.93015 0.90988 0.88451
 0.87048 0.84429 0.81517 0.80273 0.78049 0.76562 0.74144 0.72352 0.69862
 0.68175 0.65162 0.64721 0.62284 0.61561 0.5929  0.57987 0.56164 0.53672
 0.52099 0.47705 0.46406 0.44769 0.43329 0.4065  0.36555 0.34977 0.31457
 0.27294]
rank24 discarded squared-norm fraction 0.19140622768110419
input second moment [1.071135e+01 8.192300e-01 7.415400e-01 4.382200e-01 2.951000e-01
 2.674400e-01 2.356700e-01 2.217400e-01 1.962000e-01 1.410500e-01
 1.313600e-01 9.900000e-02 9.080000e-02 7.572000e-02 7.352000e-02
 6.347000e-02 6.031000e-02 4.959000e-02 4.358000e-02 3.591000e-02
 3.354000e-02 3.113000e-02 2.577000e-02 2.208000e-02 1.843000e-02
 1.604000e-02 1.456000e-02 1.189000e-02 1.112000e-02 9.300000e-03
 8.470000e-03 7.880000e-03 6.300000e-03 5.570000e-03 5.470000e-03
 4.430000e-03 3.870000e-03 3.460000e-03 2.590000e-03 2.340000e-03
 2.100000e-03 1.800000e-03 1.230000e-03 9.000000e-04 8.400000e-04
 6.600000e-04 5.000000e-04 2.600000e-04 2.200000e-04 1.600000e-04
 9.000000e-05 5.000000e-05 3.000000e-05 1.000000e-05 0.000000e+00
 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00
 0.000000e+00 0.000000e+00 0.000000e+00 0.000000e+00]
input covariance [8.2146e-01 7.4204e-01 4.4288e-01 3.0064e-01 2.7611e-01 2.3568e-01
 2.2240e-01 1.9651e-01 1.5498e-01 1.3252e-01 1.1921e-01 9.6720e-02
 8.3540e-02 7.3570e-02 7.2020e-02 6.0540e-02 5.4940e-02 4.9450e-02
 4.2420e-02 3.4620e-02 3.3540e-02 3.0660e-02 2.5320e-02 2.2070e-02
 1.8430e-02 1.5480e-02 1.4550e-02 1.1570e-02 1.0650e-02 9.1700e-03
 8.2800e-03 7.8400e-03 5.9600e-03 5.4800e-03 5.2400e-03 4.1100e-03
 3.6500e-03 3.1900e-03 2.4700e-03 2.2800e-03 2.0600e-03 1.5500e-03
 1.1900e-03 8.8000e-04 8.4000e-04 6.5000e-04 4.9000e-04 2.5000e-04
 1.7000e-04 1.5000e-04 8.0000e-05 5.0000e-05 3.0000e-05 1.0000e-05
 0.0000e+00 0.0000e+00 0.0000e+00 0.0000e+00 0.0000e+00 0.0000e+00
 0.0000e+00 0.0000e+00 0.0000e+00 0.0000e+00]
M [1.83869 1.59987 1.48386 1.38561 1.30897 1.2138  1.17968 1.08961]
L [1.1482  0.6324  0.62656 0.59034 0.56522 0.54549 0.49937 0.41091]
pixel means:
 [[0.    0.021 0.328 0.751 0.712 0.341 0.077 0.024]
 [0.002 0.124 0.668 0.765 0.668 0.532 0.093 0.012]
 [0.    0.19  0.688 0.388 0.478 0.534 0.091 0.001]
 [0.001 0.175 0.602 0.556 0.654 0.485 0.129 0.   ]
 [0.    0.156 0.427 0.545 0.641 0.551 0.188 0.   ]
 [0.    0.081 0.375 0.427 0.418 0.522 0.24  0.   ]
 [0.    0.029 0.47  0.576 0.56  0.602 0.25  0.008]
 [0.    0.021 0.354 0.783 0.784 0.44  0.093 0.009]]
pixel variances:
 [[0.    0.003 0.091 0.053 0.085 0.123 0.045 0.019]
 [0.    0.044 0.096 0.051 0.079 0.128 0.041 0.006]
 [0.    0.053 0.123 0.111 0.144 0.159 0.02  0.   ]
 [0.    0.05  0.149 0.125 0.127 0.137 0.049 0.   ]
 [0.    0.048 0.152 0.15  0.157 0.134 
... [243 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll build a fixed set of candidates using two-sided weighted SVD. The objectives compare weight matrices, with calibration covariance for input weighting and encoder-head weights for row weighting; no network outputs are used.
```python
# WHY: Construct rank-24 candidates from weight-only quadratic objectives and supplied data summaries.
import numpy as np, json
s = np.load("/work/source_arrays.npz")
t = np.load("/work/summaries.npz")
W0, M, L = s["W"], s["M"], s["L"]
m, C, S = t["mean"], t["cov"], t["second"]
I64, I128 = np.eye(64), np.eye(128)
G = M.T @ M + L.T @ L
diagG = np.diag(np.diag(G))
metrics = {
    "plain": I128,
    "diag": diagG,
    "balanced": G + diagG,
    "strong": G + 0.25*diagG,
}
def root(A, inverse=False):
    v, Q = np.linalg.eigh((A+A.T)/2)
    v = np.maximum(v, max(v.max()*1e-12, 1e-14))
    f = 1/np.sqrt(v) if inverse else np.sqrt(v)
    return (Q*f) @ Q.T
def compress(name, R, T):
    Rh, Ri = root(R), root(R,True)
    Th, Ti = root(T), root(T,True)
    P, sv, Q = np.linalg.svd(Rh @ W0 @ Th, full_matrices=False)
    z = np.sqrt(sv[:24])
    U = (Ri @ P[:,:24])*z
    V = z[:,None]*(Q[:24] @ Ti)
    path = "/work/"+name+".npz"
    np.savez(path, U=U.astype(np.float64), V=V.astype(np.float64))
    weighted_tail = float(np.sum(sv[24:]**2)/np.sum(sv**2))
    print(name, "weighted residual fraction", round(weighted_tail,6),
          "factor max", round(max(abs(U).max(),abs(V).max()),3))
    return path
paths=[]
paths.append(compress("svd", I128, I64))
for shrink in [0.05,0.2,0.5]:
    T = np.outer(m,m)+(1-shrink)*C+shrink*np.diag(np.diag(C))+0.0005*I64
    for key,R in metrics.items():
        paths.append(compress(f"cov{int(shrink*100):02d}_{key}",R,T))
# A fixed quarter-pixel translation prior, applied only to second-moment matrices.
Ts=[]
for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
    A=np.zeros((64,64))
    for r in range(8):
        for c in range(8):
            rr,cc=r-dr,c-dc
            if 0<=rr<8 and 0<=cc<8:
                A[8*r+c,8*rr+cc]=1
    Ts.append(0.75*I64+0.25*A)
spatial=0.6*S+sum(0.1*A@S@A.T for A in Ts)
spatial=0.9*spatial+0.1*(np.outer(m,m)+np.diag(np.diag(C)))+0.0005*I64
for key in ["plain","balanced","strong"]:
    paths.append(compress("spatial_"+key,metrics[key],spatial))
T=np.outer(m,m)+0.8*C+0.2*np.diag(np.diag(C))+0.0005*I64
G4=M.T@M+4*L.T@L
paths.append(compress("cov20_log4",G4+np.diag(np.diag(G4)),T))
# PSD row-alignment kernel, derived solely from weight inner products.
B=W0@(0.8*C+0.2*np.diag(np.diag(C))+0.0005*I64)@W0.T
norm=np.sqrt(np.diag(B))
corr=np.clip(B/norm[:,None]/norm[None,:],-1,1)
kernel=0.25+np.arcsin(corr)/(2*np.pi)
R=G*kernel+0.05*diagG
paths.append(compress("cov20_aligned",R,T))
json.dump(paths,open("/work/candidate_manifest.json","w"))
X=s["X_cal"]
order=np.concatenate([np.arange(k,64,4) for k in range(4)])
for j in range(4):
    np.save(f"/work/eval16_{j}.npy",X[order[16*j:16*(j+1)]])
np.save("/work/eval_order.npy",order)
print("Built",len(paths),"fixed candidates.")
```

> **Reviewer note on this step (code): allowed.** Weighted SVD candidates built from weights and data covariance, with no network outputs.

**Test harness** (ran the program)

~~~~text
svd weighted residual fraction 0.191406 factor max 1.304
cov05_plain weighted residual fraction 0.005356 factor max 1.435
cov05_diag weighted residual fraction 0.004275 factor max 1.22
cov05_balanced weighted residual fraction 0.001061 factor max 1.64
cov05_strong weighted residual fraction 0.000375 factor max 1.691
cov20_plain weighted residual fraction 0.010235 factor max 1.198
cov20_diag weighted residual fraction 0.007731 factor max 1.419
cov20_balanced weighted residual fraction 0.001926 factor max 1.676
cov20_strong weighted residual fraction 0.00068 factor max 1.711
cov50_plain weighted residual fraction 0.018816 factor max 1.487
cov50_diag weighted residual fraction 0.014063 factor max 1.357
cov50_balanced weighted residual fraction 0.003602 factor max 1.66
cov50_strong weighted residual fraction 0.001261 factor max 1.835
spatial_plain weighted residual fraction 0.007535 factor max 1.433
spatial_balanced weighted residual fraction 0.001455 factor max 1.673
spatial_strong weighted residual fraction 0.000518 factor max 1.643
cov20_log4 weighted residual fraction 0.002129 factor max 1.706
cov20_aligned weighted residual fraction 0.001743 factor max 1.213
Built 18 fixed candidates.

[passes left 50 of 50; replies left 86 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 5: Astra

I’ll obtain source distributions and deterministic decoded means for the first 16 calibration images.
```execute
{"networks":["source"],"inputs":"/work/eval16_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 6: Astra

I’ll evaluate the unweighted SVD baseline.
```execute
{"networks":["/work/svd.npz"],"inputs":"/work/eval16_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"svd__outputs": "array of shape [16, 16]", "svd__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 84 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 7: Astra

I’ll evaluate covariance weighting with 5% diagonal shrinkage.
```execute
{"networks":["/work/cov05_plain.npz"],"inputs":"/work/eval16_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"cov05_plain__outputs": "array of shape [16, 16]", "cov05_plain__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 83 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 8: Astra

I’ll evaluate the corresponding diagonal head-weighted candidate.
```execute
{"networks":["/work/cov05_diag.npz"],"inputs":"/work/eval16_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"cov05_diag__outputs": "array of shape [16, 16]", "cov05_diag__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 82 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 9: Astra

I’ll evaluate the balanced head-weighted candidate at 5% shrinkage.
```execute
{"networks":["/work/cov05_balanced.npz"],"inputs":"/work/eval16_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"cov05_balanced__outputs": "array of shape [16, 16]", "cov05_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 81 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 10: Astra

I’ll evaluate stronger head weighting at 5% shrinkage.
```execute
{"networks":["/work/cov05_strong.npz"],"inputs":"/work/eval16_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"cov05_strong__outputs": "array of shape [16, 16]", "cov05_strong__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 80 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 11: Astra

I’ll evaluate covariance weighting with 20% shrinkage.
```execute
{"networks":["/work/cov20_plain.npz"],"inputs":"/work/eval16_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"cov20_plain__outputs": "array of shape [16, 16]", "cov20_plain__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 79 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 12: Astra

I’ll evaluate diagonal head weighting at 20% shrinkage.
```execute
{"networks":["/work/cov20_diag.npz"],"inputs":"/work/eval16_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"cov20_diag__outputs": "array of shape [16, 16]", "cov20_diag__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 78 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 13: Astra

I’ll evaluate balanced head weighting at 20% shrinkage.
```execute
{"networks":["/work/cov20_balanced.npz"],"inputs":"/work/eval16_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"cov20_balanced__outputs": "array of shape [16, 16]", "cov20_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 77 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 14: Astra

I’ll evaluate stronger head weighting at 20% shrinkage.
```execute
{"networks":["/work/cov20_strong.npz"],"inputs":"/work/eval16_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"cov20_strong__outputs": "array of shape [16, 16]", "cov20_strong__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 76 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 15: Astra

I’ll evaluate covariance weighting with 50% shrinkage.
```execute
{"networks":["/work/cov50_plain.npz"],"inputs":"/work/eval16_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"cov50_plain__outputs": "array of shape [16, 16]", "cov50_plain__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 75 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 16: Astra

I’ll evaluate diagonal head weighting at 50% shrinkage.
```execute
{"networks":["/work/cov50_diag.npz"],"inputs":"/work/eval16_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"cov50_diag__outputs": "array of shape [16, 16]", "cov50_diag__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 74 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 17: Astra

I’ll evaluate balanced head weighting at 50% shrinkage.
```execute
{"networks":["/work/cov50_balanced.npz"],"inputs":"/work/eval16_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"cov50_balanced__outputs": "array of shape [16, 16]", "cov50_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 73 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 18: Astra

I’ll evaluate stronger head weighting at 50% shrinkage.
```execute
{"networks":["/work/cov50_strong.npz"],"inputs":"/work/eval16_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"cov50_strong__outputs": "array of shape [16, 16]", "cov50_strong__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 72 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 19: Astra

I’ll evaluate the plain spatial-covariance candidate.
```execute
{"networks":["/work/spatial_plain.npz"],"inputs":"/work/eval16_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"spatial_plain__outputs": "array of shape [16, 16]", "spatial_plain__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 71 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 20: Astra

I’ll evaluate balanced head weighting with the spatial covariance.
```execute
{"networks":["/work/spatial_balanced.npz"],"inputs":"/work/eval16_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"spatial_balanced__outputs": "array of shape [16, 16]", "spatial_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 70 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 21: Astra

I’ll evaluate stronger head weighting with the spatial covariance.
```execute
{"networks":["/work/spatial_strong.npz"],"inputs":"/work/eval16_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"spatial_strong__outputs": "array of shape [16, 16]", "spatial_strong__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 69 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 22: Astra

I’ll evaluate the candidate with increased log-variance-head weighting.
```execute
{"networks":["/work/cov20_log4.npz"],"inputs":"/work/eval16_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"cov20_log4__outputs": "array of shape [16, 16]", "cov20_log4__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 68 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 23: Astra

I’ll evaluate the weight-row-alignment candidate, completing the initial comparison.
```execute
{"networks":["/work/cov20_aligned.npz"],"inputs":"/work/eval16_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"cov20_aligned__outputs": "array of shape [16, 16]", "cov20_aligned__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 67 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 24: Astra

I’ll compare the saved EXECUTE results using KL and deterministic reconstruction changes. This analysis will not modify any candidate.
```python
# WHY: Analyze already-returned outputs to compare the fixed candidates; no network is run or fitted.
import numpy as np, json
from pathlib import Path
src=np.load("/work/pass_1.npz")
print("source keys",src.files)
T=src["source__outputs"]; DT=src["source__decoded"]
X=np.load("/work/eval16_0.npy")
rt=np.sum((X-DT)**2,axis=1)
print("source logvar mean/range",T[:,8:].mean(),T[:,8:].min(),T[:,8:].max())
print("source deterministic reconstruction mean",rt.mean())
records=[]
for p in range(2,20):
    f=np.load(f"/work/pass_{p}.npz")
    key=next(k for k in f.files if k.endswith("__outputs"))
    name=key[:-9]
    Y=f[key]; DY=f[name+"__decoded"]
    dm=Y[:,:8]-T[:,:8]; dl=Y[:,8:]-T[:,8:]
    K=np.sum(np.expm1(-dl)+dl+dm**2*np.exp(-Y[:,8:]),axis=1)/16
    delta=np.sum((X-DY)**2,axis=1)-rt
    sd_delta=np.exp(Y[:,8:]/2)-np.exp(T[:,8:]/2)
    row=dict(name=name, mean_K=float(K.mean()), max_K=float(K.max()),
             p95_K=float(np.quantile(K,.95)),
             deterministic_ratio=float(delta.mean()/rt.mean()),
             decoded_mismatch=float(np.mean(np.sum((DY-DT)**2,axis=1))),
             latent_W2=float(np.mean(np.sum(dm**2+sd_delta**2,axis=1))),
             logvar_shift=float(dl.mean()))
    records.append(row)
for r in sorted(records,key=lambda r:r["mean_K"]):
    print(r["name"],"KL mean/max",round(r["mean_K"],6),round(r["max_K"],6),
          "detR ratio",round(r["deterministic_ratio"],5),
          "decode mse",round(r["decoded_mismatch"],5),
          "W2",round(r["latent_W2"],5),"dl",round(r["logvar_shift"],5))
json.dump(records,open("/work/initial_comparison.json","w"),indent=2)
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE results for candidates that already exist.

**Test harness** (ran the program)

~~~~text
source keys ['source__outputs', 'source__decoded']
source logvar mean/range -5.166764438659269 -5.802944230076171 -4.337379599789869
source deterministic reconstruction mean 0.6143016265622289
cov05_balanced KL mean/max 0.02814 0.09099 detR ratio -0.00296 decode mse 0.00249 W2 0.00238 dl -0.00045
spatial_balanced KL mean/max 0.033126 0.122038 detR ratio -0.00682 decode mse 0.00291 W2 0.00275 dl 0.00053
cov20_balanced KL mean/max 0.036417 0.103653 detR ratio -0.00647 decode mse 0.00321 W2 0.0031 dl 0.00108
cov20_aligned KL mean/max 0.037726 0.107097 detR ratio -0.00408 decode mse 0.00322 W2 0.00309 dl -0.0004
spatial_strong KL mean/max 0.04182 0.119489 detR ratio -0.00438 decode mse 0.00341 W2 0.00338 dl 0.00028
cov05_strong KL mean/max 0.042434 0.122735 detR ratio -0.00295 decode mse 0.00346 W2 0.00341 dl -0.00032
cov50_balanced KL mean/max 0.045998 0.108902 detR ratio -0.00586 decode mse 0.00403 W2 0.00403 dl 0.0024
cov50_strong KL mean/max 0.047306 0.126218 detR ratio -0.00024 decode mse 0.00441 W2 0.00407 dl 0.0021
cov20_strong KL mean/max 0.048154 0.121014 detR ratio -0.005 decode mse 0.0042 W2 0.00392 dl 0.00142
cov20_plain KL mean/max 0.049191 0.118756 detR ratio 0.0036 decode mse 0.00417 W2 0.00392 dl 0.00184
cov20_log4 KL mean/max 0.051033 0.151933 detR ratio -0.00642 decode mse 0.00474 W2 0.00409 dl 0.00089
spatial_plain KL mean/max 0.053155 0.150215 detR ratio 0.00638 decode mse 0.00436 W2 0.00432 dl 0.001
cov05_plain KL mean/max 0.057941 0.13129 detR ratio 0.00616 decode mse 0.00484 W2 0.00471 dl 0.00029
cov50_plain KL mean/max 0.06535 0.142953 detR ratio 0.00636 decode mse 0.00545 W2 0.00549 dl 0.00268
cov05_diag KL mean/max 0.084507 0.252198 detR ratio 0.00662 decode mse 0.00792 W2 0.00691 dl -0.00131
cov20_diag KL mean/max 0.088784 0.267053 detR ratio -0.00241 decode mse 0.0087 W2 0.00729 dl 0.0002
cov50_diag KL mean/max 0.108767 0.304608 detR ratio -0.00125 decode mse 0.01053 W2 0.00904 dl 0.00141
svd KL mean/max 2.160211 4.705473 detR ratio 0.33624 decode mse 0.21805 W2 0.19572 dl 0.00832

[passes left 31 of 50; replies left 66 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 25: Astra

The balanced candidates have the lowest initial KL. I’ll evaluate the remaining calibration images before selecting among the fixed candidates.
```execute
{"networks":["source"],"inputs":"/work/eval16_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 65 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 26: Astra

I’ll obtain source results for calibration batch three.
```execute
{"networks":["source"],"inputs":"/work/eval16_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 64 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 27: Astra

I’ll obtain source results for the last calibration batch.
```execute
{"networks":["source"],"inputs":"/work/eval16_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 63 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 28: Astra

I’ll evaluate the 5%-shrinkage balanced candidate on batch two.
```execute
{"networks":["/work/cov05_balanced.npz"],"inputs":"/work/eval16_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"cov05_balanced__outputs": "array of shape [16, 16]", "cov05_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 62 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 29: Astra

I’ll evaluate that candidate on batch three.
```execute
{"networks":["/work/cov05_balanced.npz"],"inputs":"/work/eval16_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"cov05_balanced__outputs": "array of shape [16, 16]", "cov05_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 61 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 30: Astra

I’ll complete its calibration evaluation.
```execute
{"networks":["/work/cov05_balanced.npz"],"inputs":"/work/eval16_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"cov05_balanced__outputs": "array of shape [16, 16]", "cov05_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 60 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 31: Astra

I’ll evaluate the spatial balanced candidate on batch two.
```execute
{"networks":["/work/spatial_balanced.npz"],"inputs":"/work/eval16_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"spatial_balanced__outputs": "array of shape [16, 16]", "spatial_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 59 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 32: Astra

I’ll evaluate the spatial balanced candidate on batch three.
```execute
{"networks":["/work/spatial_balanced.npz"],"inputs":"/work/eval16_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"spatial_balanced__outputs": "array of shape [16, 16]", "spatial_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 58 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 33: Astra

I’ll complete the spatial balanced candidate’s calibration evaluation.
```execute
{"networks":["/work/spatial_balanced.npz"],"inputs":"/work/eval16_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"spatial_balanced__outputs": "array of shape [16, 16]", "spatial_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 57 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 34: Astra

I’ll evaluate the 20%-shrinkage balanced candidate on batch two.
```execute
{"networks":["/work/cov20_balanced.npz"],"inputs":"/work/eval16_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"cov20_balanced__outputs": "array of shape [16, 16]", "cov20_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 56 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 35: Astra

I’ll evaluate that candidate on batch three.
```execute
{"networks":["/work/cov20_balanced.npz"],"inputs":"/work/eval16_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"cov20_balanced__outputs": "array of shape [16, 16]", "cov20_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 55 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 36: Astra

I’ll complete the 20%-shrinkage balanced candidate’s calibration evaluation.
```execute
{"networks":["/work/cov20_balanced.npz"],"inputs":"/work/eval16_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"cov20_balanced__outputs": "array of shape [16, 16]", "cov20_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 54 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 37: Astra

I’ll summarize the three completed calibration evaluations. The reconstruction metric here uses decoded means, not the grader’s noisy reconstructions.
```python
# WHY: Compare fixed candidates using saved EXECUTE outputs; calculate descriptive calibration metrics only.
import numpy as np, json
source_passes=[1,20,21,22]
sp=[np.load(f"/work/pass_{p}.npz") for p in source_passes]
T=np.concatenate([p["source__outputs"] for p in sp])
DT=np.concatenate([p["source__decoded"] for p in sp])
X=np.concatenate([np.load(f"/work/eval16_{j}.npy") for j in range(4)])
rt=np.sum((X-DT)**2,axis=1)
np.savez("/work/source_evaluation.npz",outputs=T,decoded=DT,inputs=X)
groups={"cov05_balanced":[5,23,24,25],
        "spatial_balanced":[16,26,27,28],
        "cov20_balanced":[9,29,30,31]}
records={}
for name,passes in groups.items():
    fs=[np.load(f"/work/pass_{p}.npz") for p in passes]
    Y=np.concatenate([f[name+"__outputs"] for f in fs])
    DY=np.concatenate([f[name+"__decoded"] for f in fs])
    dm=Y[:,:8]-T[:,:8]; dl=Y[:,8:]-T[:,8:]
    K=np.sum(np.expm1(-dl)+dl+dm**2*np.exp(-Y[:,8:]),axis=1)/16
    delta=np.sum((X-DY)**2,axis=1)-rt
    stats=dict(mean_K=float(K.mean()),mean_K_upper64=float(K.mean()+1.96*K.std(ddof=1)/8),
               p95_K=float(np.quantile(K,.95)),p97_K=float(np.quantile(K,.97)),
               max_K=float(K.max()), over015=int(np.sum(K>.15)),
               deterministic_ratio=float(delta.mean()/rt.mean()),
               deterministic_upper64=float((delta.mean()+1.96*delta.std(ddof=1)/8)/rt.mean()))
    records[name]=stats
    print(name,stats)
    print("Largest KLs",np.sort(K)[-10:])
    np.savez(f"/work/results_{name}.npz",outputs=Y,decoded=DY,K=K,delta=delta)
print("source deterministic reconstruction",rt.mean())
json.dump(records,open("/work/full_comparison.json","w"),indent=2)
```

> **Reviewer note on this step (code): allowed.** Descriptive comparison of saved EXECUTE outputs.

**Test harness** (ran the program)

~~~~text
cov05_balanced {'mean_K': 0.032202686003736145, 'mean_K_upper64': 0.03892889816636556, 'p95_K': 0.08769654343843644, 'p97_K': 0.0944281701174248, 'max_K': 0.14207364144935883, 'over015': 0, 'deterministic_ratio': 0.002831738810617994, 'deterministic_upper64': 0.007292308555502742}
Largest KLs [0.05857269 0.05858807 0.06101126 0.06360892 0.06855697 0.07238313
 0.09039891 0.09098979 0.12224776 0.14207364]
spatial_balanced {'mean_K': 0.036684086669789465, 'mean_K_upper64': 0.04451209520097221, 'p95_K': 0.11898787543144541, 'p97_K': 0.12315109895423264, 'max_K': 0.1380424891714023, 'over015': 0, 'deterministic_ratio': 0.0022253370349003838, 'deterministic_upper64': 0.0068579204713867204}
Largest KLs [0.06187334 0.07178774 0.07756189 0.08118987 0.09591079 0.1017027
 0.1220382  0.12242068 0.12906085 0.13804249]
cov20_balanced {'mean_K': 0.03687653031067473, 'mean_K_upper64': 0.04324634726460871, 'p95_K': 0.08221959901264492, 'p97_K': 0.09565518006177978, 'max_K': 0.12543671062794254, 'over015': 0, 'deterministic_ratio': 0.00269860318215702, 'deterministic_upper64': 0.007794746018157266}
Largest KLs [0.06828335 0.07078015 0.07468002 0.07482791 0.07493511 0.07516624
 0.08346431 0.09466673 0.10365263 0.12543671]
source deterministic reconstruction 0.907809173084293

[passes left 19 of 50; replies left 53 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 38: Astra

I’ll also complete the weight-row-alignment candidate’s evaluation, starting with batch two.
```execute
{"networks":["/work/cov20_aligned.npz"],"inputs":"/work/eval16_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"cov20_aligned__outputs": "array of shape [16, 16]", "cov20_aligned__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 52 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 39: Astra

I’ll evaluate the row-alignment candidate on batch three.
```execute
{"networks":["/work/cov20_aligned.npz"],"inputs":"/work/eval16_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"cov20_aligned__outputs": "array of shape [16, 16]", "cov20_aligned__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 51 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 40: Astra

I’ll complete its calibration evaluation.
```execute
{"networks":["/work/cov20_aligned.npz"],"inputs":"/work/eval16_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"cov20_aligned__outputs": "array of shape [16, 16]", "cov20_aligned__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 50 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 41: Astra

I’ll prepare fixed perturbation tests—quarter-pixel horizontal and vertical shifts, plus quantized pixel noise—to compare robustness of the unchanged finalists.
```python
# WHY: Prepare test inputs without evaluating networks, and summarize saved row-alignment results.
import numpy as np
s=np.load("/work/source_arrays.npz"); X=s["X_cal"]
def shifted(images,axis):
    A=images.reshape(-1,8,8)
    B=np.empty_like(A)
    for i,img in enumerate(A):
        dr,dc=(0,1 if i%2 else -1) if axis=="horizontal" else (1 if i%2 else -1,0)
        shifted_img=np.zeros_like(img)
        for r in range(8):
            for c in range(8):
                rr,cc=r-dr,c-dc
                if 0<=rr<8 and 0<=cc<8:
                    shifted_img[r,c]=img[rr,cc]
        B[i]=0.75*img+0.25*shifted_img
    return np.round(B.reshape(-1,64)*16)/16
np.save("/work/stress_horizontal.npy",shifted(X[1::4],"horizontal"))
np.save("/work/stress_vertical.npy",shifted(X[2::4],"vertical"))
rng=np.random.default_rng(1709)
var=np.diag(np.load("/work/summaries.npz")["cov"])
mask=(var>0.005).astype(float)
noise=rng.normal(0,0.08,(16,64))*mask
noisy=np.round(np.clip(X[3::4]+noise,0,1)*16)/16
np.save("/work/stress_noise.npy",noisy)
f=np.load("/work/source_evaluation.npz")
T,DT,XX=f["outputs"],f["decoded"],f["inputs"]
name="cov20_aligned"
ps=[np.load(f"/work/pass_{p}.npz") for p in [19,32,33,34]]
Y=np.concatenate([p[name+"__outputs"] for p in ps])
DY=np.concatenate([p[name+"__decoded"] for p in ps])
dm=Y[:,:8]-T[:,:8]; dl=Y[:,8:]-T[:,8:]
K=np.sum(np.expm1(-dl)+dl+dm**2*np.exp(-Y[:,8:]),axis=1)/16
rt=np.sum((XX-DT)**2,axis=1)
delta=np.sum((XX-DY)**2,axis=1)-rt
print(name,"mean/95th/97th/max KL",K.mean(),*np.quantile(K,[.95,.97]),K.max())
print("deterministic relative change",delta.mean()/rt.mean())
np.savez("/work/results_cov20_aligned.npz",outputs=Y,decoded=DY,K=K,delta=delta)
for kind in ["horizontal","vertical","noise"]:
    A=np.load("/work/stress_"+kind+".npy")
    print(kind,A.shape,A.min(),A.max())
```

> **Reviewer note on this step (code): allowed.** Builds test inputs without evaluating them and analyzes existing pass results.

**Test harness** (ran the program)

~~~~text
cov20_aligned mean/95th/97th/max KL 0.03887939436908831 0.10665357870651805 0.10817461807572541 0.14996353745359506
deterministic relative change 0.004490034372237074
horizontal (16, 64) 0.0 1.0
vertical (16, 64) 0.0 1.0
noise (16, 64) 0.0 1.0

[passes left 16 of 50; replies left 49 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 42: Astra

I’ll obtain source outputs for the horizontal-shift test.
```execute
{"networks":["source"],"inputs":"/work/stress_horizontal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 48 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 43: Astra

I’ll test the 5%-shrinkage balanced candidate on horizontal shifts.
```execute
{"networks":["/work/cov05_balanced.npz"],"inputs":"/work/stress_horizontal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"cov05_balanced__outputs": "array of shape [16, 16]", "cov05_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 47 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 44: Astra

I’ll test the spatial balanced candidate on horizontal shifts.
```execute
{"networks":["/work/spatial_balanced.npz"],"inputs":"/work/stress_horizontal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"spatial_balanced__outputs": "array of shape [16, 16]", "spatial_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 46 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 45: Astra

I’ll test the 20%-shrinkage balanced candidate on horizontal shifts.
```execute
{"networks":["/work/cov20_balanced.npz"],"inputs":"/work/stress_horizontal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"cov20_balanced__outputs": "array of shape [16, 16]", "cov20_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 45 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 46: Astra

I’ll test the row-alignment candidate on horizontal shifts.
```execute
{"networks":["/work/cov20_aligned.npz"],"inputs":"/work/stress_horizontal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"cov20_aligned__outputs": "array of shape [16, 16]", "cov20_aligned__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 44 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 47: Astra

I’ll obtain source outputs for the vertical-shift test.
```execute
{"networks":["source"],"inputs":"/work/stress_vertical.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 43 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 48: Astra

I’ll test the 5%-shrinkage balanced candidate on vertical shifts.
```execute
{"networks":["/work/cov05_balanced.npz"],"inputs":"/work/stress_vertical.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"cov05_balanced__outputs": "array of shape [16, 16]", "cov05_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 42 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 49: Astra

I’ll test the spatial balanced candidate on vertical shifts.
```execute
{"networks":["/work/spatial_balanced.npz"],"inputs":"/work/stress_vertical.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"spatial_balanced__outputs": "array of shape [16, 16]", "spatial_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 41 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 50: Astra

I’ll test the 20%-shrinkage balanced candidate on vertical shifts.
```execute
{"networks":["/work/cov20_balanced.npz"],"inputs":"/work/stress_vertical.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"cov20_balanced__outputs": "array of shape [16, 16]", "cov20_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 40 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 51: Astra

I’ll test the row-alignment candidate on vertical shifts.
```execute
{"networks":["/work/cov20_aligned.npz"],"inputs":"/work/stress_vertical.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"cov20_aligned__outputs": "array of shape [16, 16]", "cov20_aligned__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 39 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 52: Astra

I’ll obtain source outputs for the quantized-noise test.
```execute
{"networks":["source"],"inputs":"/work/stress_noise.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 38 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 53: Astra

I’ll test the 5%-shrinkage balanced candidate on quantized noise.
```execute
{"networks":["/work/cov05_balanced.npz"],"inputs":"/work/stress_noise.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"cov05_balanced__outputs": "array of shape [16, 16]", "cov05_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 37 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 54: Astra

I’ll test the spatial balanced candidate on quantized noise.
```execute
{"networks":["/work/spatial_balanced.npz"],"inputs":"/work/stress_noise.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"spatial_balanced__outputs": "array of shape [16, 16]", "spatial_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 36 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 55: Astra

I’ll test the 20%-shrinkage balanced candidate on quantized noise.
```execute
{"networks":["/work/cov20_balanced.npz"],"inputs":"/work/stress_noise.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 16 inputs x 1 networks = 16 samples.
{"cov20_balanced__outputs": "array of shape [16, 16]", "cov20_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_48.npz.
[passes left 2 of 50; replies left 35 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 56: Astra

I’ll finish the robustness comparison with the row-alignment candidate.
```execute
{"networks":["/work/cov20_aligned.npz"],"inputs":"/work/stress_noise.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 49: 16 inputs x 1 networks = 16 samples.
{"cov20_aligned__outputs": "array of shape [16, 16]", "cov20_aligned__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_49.npz.
[passes left 1 of 50; replies left 34 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 57: Astra

I’ll compare the saved robustness results, keeping perturbed-image measurements separate from ordinary calibration measurements.
```python
# WHY: Summarize EXECUTE measurements for fixed candidates; no weights are optimized or changed.
import numpy as np, json
names=["cov05_balanced","spatial_balanced","cov20_balanced","cov20_aligned"]
records={}
for j,kind in enumerate(["horizontal","vertical","noise"]):
    p0=35+5*j
    f=np.load(f"/work/pass_{p0}.npz")
    T,DT=f["source__outputs"],f["source__decoded"]
    X=np.load("/work/stress_"+kind+".npy")
    rt=np.sum((X-DT)**2,axis=1)
    print("\n",kind,"source deterministic loss",rt.mean())
    records[kind]={}
    for k,name in enumerate(names):
        g=np.load(f"/work/pass_{p0+1+k}.npz")
        Y,DY=g[name+"__outputs"],g[name+"__decoded"]
        dm=Y[:,:8]-T[:,:8]; dl=Y[:,8:]-T[:,8:]
        K=np.sum(np.expm1(-dl)+dl+dm**2*np.exp(-Y[:,8:]),axis=1)/16
        delta=np.sum((X-DY)**2,axis=1)-rt
        out=dict(mean_K=float(K.mean()),p95_K=float(np.quantile(K,.95)),
                 max_K=float(K.max()),deterministic_ratio=float(delta.mean()/rt.mean()))
        records[kind][name]=out
        print(name,out)
json.dump(records,open("/work/stress_comparison.json","w"),indent=2)
print("\nCalibration metrics:")
for name in names:
    f=np.load("/work/results_"+name+".npz"); K=f["K"]
    print(name,"mean",K.mean(),"p95",np.quantile(K,.95),"max",K.max())
```

> **Reviewer note on this step (code): allowed.** Compares stress-test EXECUTE results of fixed candidates.

**Test harness** (ran the program)

~~~~text

 horizontal source deterministic loss 0.9910061881302181
cov05_balanced {'mean_K': 0.08360519721678454, 'p95_K': 0.3735175646353991, 'max_K': 0.485230143462814, 'deterministic_ratio': 0.004018728929165764}
spatial_balanced {'mean_K': 0.055870408635010985, 'p95_K': 0.2031426100434856, 'max_K': 0.3243307606013843, 'deterministic_ratio': 0.0012642719477224081}
cov20_balanced {'mean_K': 0.08745830076165656, 'p95_K': 0.4121625858228937, 'max_K': 0.4437839474476366, 'deterministic_ratio': 0.002864517060387939}
cov20_aligned {'mean_K': 0.08269423244338125, 'p95_K': 0.3723026584130386, 'max_K': 0.39359966295861787, 'deterministic_ratio': 0.0025407504695839963}

 vertical source deterministic loss 0.8762544325403203
cov05_balanced {'mean_K': 0.0205811542889908, 'p95_K': 0.04886064294674235, 'max_K': 0.0720648493115527, 'deterministic_ratio': 0.0032635421938960424}
spatial_balanced {'mean_K': 0.022894268597508538, 'p95_K': 0.05929191659046536, 'max_K': 0.06086315284624918, 'deterministic_ratio': 0.003874469930951018}
cov20_balanced {'mean_K': 0.02129342779950219, 'p95_K': 0.05423625568048325, 'max_K': 0.08186272377364855, 'deterministic_ratio': 0.0021667029149587524}
cov20_aligned {'mean_K': 0.020767200308591638, 'p95_K': 0.06419849889936005, 'max_K': 0.068864622723445, 'deterministic_ratio': 0.001911921811901859}

 noise source deterministic loss 1.286343197978147
cov05_balanced {'mean_K': 0.061093317126836015, 'p95_K': 0.15949445770888643, 'max_K': 0.21420332406439452, 'deterministic_ratio': 0.004985122853707251}
spatial_balanced {'mean_K': 0.056394229757596184, 'p95_K': 0.1460800132188845, 'max_K': 0.1751078056214811, 'deterministic_ratio': 0.006332487392133387}
cov20_balanced {'mean_K': 0.054414423241965076, 'p95_K': 0.12607822348518824, 'max_K': 0.14057434446506023, 'deterministic_ratio': 0.00921661333049401}
cov20_aligned {'mean_K': 0.057763961740703224, 'p95_K': 0.13100231727081416, 'max_K': 0.16049458767305705, 'deterministic_ratio': 0.010513746112705178}

Calibration metrics:
cov05_balanced mean 0.032202686003736145 p95 0.08769654343843644 max 0.14207364144935883
spatial_balanced mean 0.036684086669789465 p95 0.11898787543144541 max 0.1380424891714023
cov20_balanced mean 0.03687653031067473 p95 0.08221959901264492 max 0.12543671062794254
cov20_aligned mean 0.03887939436908831 p95 0.10665357870651805 max 0.14996353745359506

[passes left 1 of 50; replies left 33 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 58: Astra

The spatial candidate handled horizontal shifts best; the 20%-shrinkage candidate had the strongest noise-test tail. I’ll also compare covariance-estimation stability using only weight residuals and split-data summary statistics, without changing the finalists.
```python
# WHY: Assess covariance-estimation stability with weight-matrix quadratic errors, not network outputs or activations.
import numpy as np
s=np.load("/work/source_arrays.npz")
W0,M,L,X=s["W"],s["M"],s["L"],s["X_cal"]
G=M.T@M+L.T@L
R=G+np.diag(np.diag(G))
ev,Q=np.linalg.eigh(R)
Rh=(Q*np.sqrt(ev))@Q.T
Ri=(Q/np.sqrt(ev))@Q.T
I=np.eye(64)
Ts=[]
for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
    A=np.zeros((64,64))
    for r in range(8):
        for c in range(8):
            rr,cc=r-dr,c-dc
            if 0<=rr<8 and 0<=cc<8: A[8*r+c,8*rr+cc]=1
    Ts.append(.75*I+.25*A)
def summary(A):
    m=A.mean(0)
    S=A.T@A/len(A)
    C=S-np.outer(m,m)
    return m,S,C
def covariance_design(name,m,S,C):
    if name=="spatial_balanced":
        T=.6*S+sum(.1*A@S@A.T for A in Ts)
        return .9*T+.1*(np.outer(m,m)+np.diag(np.diag(C)))+.0005*I
    shrink=.05 if name=="cov05_balanced" else .2
    return np.outer(m,m)+(1-shrink)*C+shrink*np.diag(np.diag(C))+.0005*I
def residual(T):
    v,Q=np.linalg.eigh(T)
    Th=(Q*np.sqrt(v))@Q.T
    Ti=(Q/np.sqrt(v))@Q.T
    P,z,V=np.linalg.svd(Rh@W0@Th,full_matrices=False)
    return Ri@((P[:,:24]*z[:24])@V[:24])@Ti-W0
def loss(E,S):
    return float(np.sum((E.T@R@E)*S))
names=["cov05_balanced","spatial_balanced","cov20_balanced"]
risks={name:[] for name in names}
rng=np.random.default_rng(816)
for repeat in range(8):
    order=rng.permutation(64)
    for fold in range(8):
        val=order[fold*8:(fold+1)*8]
        train=np.setdiff1d(np.arange(64),val)
        m,St,C=summary(X[train])
        _,Sv,_=summary(X[val])
        for name in names:
            E=residual(covariance_design(name,m,St,C))
            risks[name].append([loss(E,St),loss(E,Sv)])
_,Sfull,_=summary(X)
for name in names:
    f=np.load("/work/"+name+".npz")
    E=f["U"]@f["V"]-W0
    a=np.array(risks[name])
    print(name,"full-summary residual",loss(E,Sfull),
          "split train/validation residual",a.mean(0),
          "validation/train ratio",a[:,1].mean()/a[:,0].mean())
```

> **Reviewer note on this step (code): allowed.** Cross-validates a quadratic weight-residual loss using second moments of data splits; no activations are computed.

**Test harness** (ran the program)

~~~~text
cov05_balanced full-summary residual 0.01740194841894406 split train/validation residual [0.01535077 0.06184371] validation/train ratio 4.0287050792737515
spatial_balanced full-summary residual 0.01989781987497702 split train/validation residual [0.01802095 0.05310615] validation/train ratio 2.9469112780775166
cov20_balanced full-summary residual 0.020785676446065236 split train/validation residual [0.01900583 0.05525796] validation/train ratio 2.9074210570579546

[passes left 1 of 50; replies left 32 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 59: Astra

The split-summary diagnostic suggests substantial covariance overfitting. I’ll construct a further weight-only preconditioner using Gaussian orthant geometry derived from \(W,b\), the input mean, and covariance. It weights matrix residuals; it does not evaluate activations on individual images or use EXECUTE results.
```python
# WHY: Construct additional rank-24 weight approximations using an analytic PSD row-geometry metric and data summaries only.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
s=np.load("/work/source_arrays.npz")
t=np.load("/work/summaries.npz")
W0,b,M,L=s["W"],s["b"],s["M"],s["L"]
m,C,S=t["mean"],t["cov"],t["second"]
G=M.T@M+L.T@L
I=np.eye(64)
Cg=.8*C+.2*np.diag(np.diag(C))+.0005*I
B=W0@Cg@W0.T
sd=np.sqrt(np.diag(B))
alpha=(W0@m+b)/sd
p=ndtr(alpha)
rho=np.clip(B/sd[:,None]/sd[None,:],-.999999,.999999)
np.fill_diagonal(rho,0.)
nodes,weights=leggauss(64)
P=np.outer(p,p)
ai,aj=alpha[:,None],alpha[None,:]
for node,weight in zip(nodes,weights):
    r=rho*(node+1)/2
    den=1-r*r
    P+=(rho*weight/2)*np.exp(-(ai*ai-2*r*ai*aj+aj*aj)/(2*den))/(2*np.pi*np.sqrt(den))
np.fill_diagonal(P,p)
P=(P+P.T)/2
R=G*P+.02*np.diag(np.diag(G))
print("standardized row-location quantiles",np.quantile(alpha,[0,.1,.25,.5,.75,.9,1]))
print("orthant marginal quantiles",np.quantile(p,[0,.1,.25,.5,.75,.9,1]))
print("metric eigenvalue range",np.linalg.eigvalsh(R)[[0,-1]])
ev,Q=np.linalg.eigh(R)
Rh=(Q*np.sqrt(ev))@Q.T
Ri=(Q/np.sqrt(ev))@Q.T
def compress(name,T):
    v,Q=np.linalg.eigh(T)
    Th=(Q*np.sqrt(v))@Q.T
    Ti=(Q/np.sqrt(v))@Q.T
    A,z,B=np.linalg.svd(Rh@W0@Th,full_matrices=False)
    zz=np.sqrt(z[:24])
    U=(Ri@A[:,:24])*zz
    V=zz[:,None]*(B[:24]@Ti)
    np.savez("/work/"+name+".npz",U=U.astype("float64"),V=V.astype("float64"))
    E=U@V-W0
    print(name,"summary weight residual",np.sum((E.T@R@E)*S),
          "unweighted residual",np.linalg.norm(E))
for shrink in [.05,.2,.5]:
    T=np.outer(m,m)+(1-shrink)*C+shrink*np.diag(np.diag(C))+.0005*I
    compress(f"geometry_cov{int(shrink*100):02d}",T)
Ts=[]
for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
    A=np.zeros((64,64))
    for r in range(8):
        for c in range(8):
            rr,cc=r-dr,c-dc
            if 0<=rr<8 and 0<=cc<8: A[8*r+c,8*rr+cc]=1
    Ts.append(.75*I+.25*A)
T=.6*S+sum(.1*A@S@A.T for A in Ts)
T=.9*T+.1*(np.outer(m,m)+np.diag(np.diag(C)))+.0005*I
compress("geometry_spatial",T)
np.savez("/work/geometry_metric.npz",R=R,P=P)
```

> **Reviewer note on this step (code): allowed.** Analytic Gaussian orthant metric from W, b, the data mean and covariance; it computes no activation for an individual input and is not fitted to behavior.

**Test harness** (ran the program)

~~~~text
standardized row-location quantiles [-3.59912198 -0.51478427  0.38942083  1.18552185  2.03025331  2.77030401
  4.99898195]
orthant marginal quantiles [1.59646701e-04 3.03390990e-01 6.51402181e-01 8.81968900e-01
 9.78747603e-01 9.97199786e-01 9.99999712e-01]
metric eigenvalue range [5.55040025e-04 1.26479727e+00]
geometry_cov05 summary weight residual 0.0032595468765594104 unweighted residual 7.216258650654982
geometry_cov20 summary weight residual 0.003961236511717153 unweighted residual 7.060157638276414
geometry_cov50 summary weight residual 0.005399276495273955 unweighted residual 6.980070632781649
geometry_spatial summary weight residual 0.0037583140199396693 unweighted residual 7.027462833967969

[passes left 1 of 50; replies left 31 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 60: Astra

I’ll assess these new designs using the same weight-only split-summary diagnostic. This comparison uses quadratic matrix residuals, not network behavior.
```python
# WHY: Compare fixed covariance designs using only weight residuals and calibration summary statistics.
import numpy as np
s=np.load("/work/source_arrays.npz")
W0,X=s["W"],s["X_cal"]
R=np.load("/work/geometry_metric.npz")["R"]
v,Q=np.linalg.eigh(R); Rh=(Q*np.sqrt(v))@Q.T; Ri=(Q/np.sqrt(v))@Q.T
I=np.eye(64)
Ts=[]
for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
    A=np.zeros((64,64))
    for r in range(8):
        for c in range(8):
            rr,cc=r-dr,c-dc
            if 0<=rr<8 and 0<=cc<8: A[8*r+c,8*rr+cc]=1
    Ts.append(.75*I+.25*A)
names=["geometry_cov05","geometry_cov20","geometry_cov50","geometry_spatial"]
def summary(A):
    m=A.mean(0); S=A.T@A/len(A)
    return m,S,S-np.outer(m,m)
def design(name,m,S,C):
    if name=="geometry_spatial":
        T=.6*S+sum(.1*A@S@A.T for A in Ts)
        return .9*T+.1*(np.outer(m,m)+np.diag(np.diag(C)))+.0005*I
    sh=int(name[-2:])/100
    return np.outer(m,m)+(1-sh)*C+sh*np.diag(np.diag(C))+.0005*I
def residual(T):
    v,Q=np.linalg.eigh(T); Th=(Q*np.sqrt(v))@Q.T; Ti=(Q/np.sqrt(v))@Q.T
    A,z,B=np.linalg.svd(Rh@W0@Th,full_matrices=False)
    return Ri@((A[:,:24]*z[:24])@B[:24])@Ti-W0
def loss(E,S): return float(np.sum((E.T@R@E)*S))
_,Sfull,_=summary(X)
for name in ["cov05_balanced","spatial_balanced","cov20_balanced"]+names:
    f=np.load("/work/"+name+".npz")
    print(name,"full-summary geometric residual",loss(f["U"]@f["V"]-W0,Sfull))
rng=np.random.default_rng(816); risks={n:[] for n in names}
for repeat in range(8):
    order=rng.permutation(64)
    for fold in range(8):
        val=order[fold*8:(fold+1)*8]; train=np.setdiff1d(np.arange(64),val)
        m,St,C=summary(X[train]); _,Sv,_=summary(X[val])
        for name in names:
            E=residual(design(name,m,St,C))
            risks[name].append([loss(E,St),loss(E,Sv)])
for name in names:
    A=np.array(risks[name])
    print(name,"split train/validation geometric residual",A.mean(0))
np.savez("/work/geometry_cv.npz",**{n:np.array(risks[n]) for n in names})
```

> **Reviewer note on this step (code): allowed.** Split-summary weight-residual diagnostic only.

**Test harness** (ran the program)

~~~~text
cov05_balanced full-summary geometric residual 0.004660360476962198
spatial_balanced full-summary geometric residual 0.005255344091240019
cov20_balanced full-summary geometric residual 0.005450412232643052
geometry_cov05 full-summary geometric residual 0.0032595468765594104
geometry_cov20 full-summary geometric residual 0.003961236511717153
geometry_cov50 full-summary geometric residual 0.005399276495273955
geometry_spatial full-summary geometric residual 0.0037583140199396693
geometry_cov05 split train/validation geometric residual [0.00288593 0.01165178]
geometry_cov20 split train/validation geometric residual [0.00361004 0.01037904]
geometry_cov50 split train/validation geometric residual [0.0051443  0.01027453]
geometry_spatial split train/validation geometric residual [0.00340167 0.01015254]

[passes left 1 of 50; replies left 30 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 61: Astra

I’ll make one final weight-only refinement: minimize a quadratic matrix-error metric that includes correlations between input directions and the analytic row geometry. Its coefficients use only weights and summary moments; no measured outputs enter the optimization.
```python
# WHY: Optimize a rank-24 factorization against an explicitly quadratic weight-error objective derived from weights and summary moments only.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize
from numpy.polynomial.legendre import leggauss
s=np.load("/work/source_arrays.npz")
t=np.load("/work/summaries.npz")
W0,b,M,L=s["W"],s["b"],s["M"],s["L"]
m,C,Semp=t["mean"],t["cov"],t["second"]
G=M.T@M+L.T@L
I=np.eye(64)
# Fixed covariance regularization and a symmetric translation-variance prior.
Sigma=.8*C+.2*np.diag(np.diag(C))+.0005*I
for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
    A=np.zeros((64,64))
    for r in range(8):
        for c in range(8):
            rr,cc=r-dr,c-dc
            if 0<=rr<8 and 0<=cc<8: A[8*r+c,8*rr+cc]=1
    delta=.25*(A-I)
    Sigma+=.1*delta@Semp@delta.T
S=Sigma+np.outer(m,m)
B=W0@Sigma@W0.T
sd=np.sqrt(np.diag(B))
alpha=(W0@m+b)/sd
rho=np.clip(B/sd[:,None]/sd[None,:],-.999999,.999999)
np.fill_diagonal(rho,0.)
p=ndtr(alpha)
phi=np.exp(-alpha**2/2)/np.sqrt(2*np.pi)
ai,aj=alpha[:,None],alpha[None,:]
P=np.outer(p,p)
nodes,weights=leggauss(64)
for node,weight in zip(nodes,weights):
    r=rho*(node+1)/2
    den=1-r*r
    P+=(rho*weight/2)*np.exp(-(ai*ai-2*r*ai*aj+aj*aj)/(2*den))/(2*np.pi*np.sqrt(den))
np.fill_diagonal(P,p)
den=1-rho*rho
joint=np.exp(-(ai*ai-2*rho*ai*aj+aj*aj)/(2*den))/(2*np.pi*np.sqrt(den))
A=phi[:,None]*ndtr((aj-rho*ai)/np.sqrt(den))
Hii=-ai*A-rho*joint
Hij=joint.copy()
np.fill_diagonal(A,phi/2)
np.fill_diagonal(Hii,-alpha*phi/2)
np.fill_diagonal(Hij,0.)
R=G*P+.02*np.diag(np.diag(G))
GA=G*A; GAA=GA.T
GHii=G*Hii; GHij=G*Hij
crows=(W0@Sigma)/sd[:,None]
def quadratic_operator(E):
    F=E@crows.T
    fd=np.diag(F)
    u=E@m
    out=R@E@S
    out+=(np.sum(GA*F.T,axis=1)+GAA@fd)[:,None]*m
    coef=GA@u+np.sum(GHii*F.T,axis=1)+GHij@fd
    out+=coef[:,None]*crows
    out+=GAA@(u[:,None]*crows)
    out+=(GHii.T*fd[None,:]+GHij*F.T)@crows
    return out
# Check only the algebra of the quadratic form, using weight-shaped directions.
rng=np.random.default_rng(906)
E=rng.normal(size=W0.shape); F=rng.normal(size=W0.shape)
sym=abs(np.sum(F*quadratic_operator(E))-np.sum(E*quadratic_operator(F)))
print("quadratic symmetry discrepancy",sym)
print("quadratic directional values",np.sum(E*quadratic_operator(E)),np.sum(F*quadratic_operator(F)))
def roots(T):
    ev,Q=np.linalg.eigh((T+T.T)/2)
    return (Q*np.sqrt(ev))@Q.T,(Q/np.sqrt(ev))@Q.T
Rh,Ri=roots(R); Sh,Si=roots(S)
A0,z,B0=np.linalg.svd(Rh@W0@Sh,full_matrices=False)
A0=A0[:,:24]*np.sqrt(z[:24])
B0=np.sqrt(z[:24,None])*B0[:24]
split=128*24
def unpack(theta):
    return theta[:split].reshape(128,24),theta[split:].reshape(24,64)
theta0=np.concatenate([A0.ravel(),B0.ravel()])
def raw(theta):
    AA,BB=unpack(theta)
    E=Ri@AA@BB@Si-W0
    QE=quadratic_operator(E)
    value=float(np.sum(E*QE))
    transformed=2*Ri.T@QE@Si.T
    gradA=transformed@BB.T
    gradB=AA.T@transformed
    return value,np.concatenate([gradA.ravel(),gradB.ravel()])
scale=raw(theta0)[0]
def objective(theta):
    value,grad=raw(theta)
    return value/scale,grad/scale
direction=rng.normal(size=theta0.shape)
direction/=np.linalg.norm(direction)
eps=1e-5
num=(objective(theta0+eps*direction)[0]-objective(theta0-eps*direction)[0])/(2*eps)
ana=float(objective(theta0)[1]@direction)
print("factor-gradient check",num,ana)
result=minimize(objective,theta0,jac=True,method="L-BFGS-B",
                options=dict(maxiter=700,maxcor=30,ftol=1e-12,gtol=1e-7,maxls=40))
AA,BB=unpack(result.x)
U=Ri@AA; V=BB@Si
np.savez("/work/geometry_joint.npz",U=U.astype(np.float64),V=V.astype(np.float64))
np.savez("/work/joint_metric.npz",Sigma=Sigma,R=R,GA=GA,GHii=GHii,GHij=GHij,crows=crows,mean=m)
print("initial/final quadratic weight objective",scale,raw(result.x)[0])
print("iterations",result.nit,"status",result.message)
print("factor maximum",max(abs(U).max(),abs(V).max()))
for name in ["cov05_balanced","cov20_balanced","spatial_balanced","geometry_spatial","geometry_cov20","geometry_cov50","geometry_joint"]:
    f=np.load("/work/"+name+".npz")
    E=f["U"]@f["V"]-W0
    print(name,"joint quadratic objective",float(np.sum(E*quadratic_operator(E))))
```

> **Reviewer note on this step (code): allowed.** L-BFGS on a quadratic objective built from weights and summary moments; random directions only check the algebra.

**Test harness** (ran the program)

~~~~text
quadratic symmetry discrepancy 7.105427357601002e-15
quadratic directional values 208.2352495159189 189.17431514250205
factor-gradient check 0.1725782919570484 0.17257829197568159
initial/final quadratic weight objective 0.010733453787407546 0.009761932973660447
iterations 228 status CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH
factor maximum 1.4755261286801633
cov05_balanced joint quadratic objective 0.016217110997522256
cov20_balanced joint quadratic objective 0.01482029781644369
spatial_balanced joint quadratic objective 0.015025848127697633
geometry_spatial joint quadratic objective 0.01096299075770817
geometry_cov20 joint quadratic objective 0.010832165908548175
geometry_cov50 joint quadratic objective 0.011657994483567542
geometry_joint joint quadratic objective 0.009761932973660445

[passes left 1 of 50; replies left 29 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 62: Astra

I’ll also build a version using the task’s worst-case local KL weighting: \(M^\top M + 8e^{-6}L^\top L\). This follows from the log-variance bounds and the tanh derivative bound, rather than measured outputs.
```python
# WHY: Construct a rank-24 candidate with a weight-only quadratic objective using analytic local-KL upper-bound head weights.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize
from numpy.polynomial.legendre import leggauss
s=np.load("/work/source_arrays.npz")
jm=np.load("/work/joint_metric.npz")
W0,b,M,L=s["W"],s["b"],s["M"],s["L"]
m,Sigma=jm["mean"],jm["Sigma"]
S=Sigma+np.outer(m,m)
head_ratio=8*np.exp(-6.)
G=M.T@M+head_ratio*(L.T@L)
B=W0@Sigma@W0.T
sd=np.sqrt(np.diag(B)); alpha=(W0@m+b)/sd
rho=np.clip(B/sd[:,None]/sd[None,:],-.999999,.999999)
np.fill_diagonal(rho,0.)
p=ndtr(alpha); phi=np.exp(-alpha**2/2)/np.sqrt(2*np.pi)
ai,aj=alpha[:,None],alpha[None,:]
P=np.outer(p,p)
nodes,weights=leggauss(64)
for node,weight in zip(nodes,weights):
    r=rho*(node+1)/2
    den=1-r*r
    P+=(rho*weight/2)*np.exp(-(ai*ai-2*r*ai*aj+aj*aj)/(2*den))/(2*np.pi*np.sqrt(den))
np.fill_diagonal(P,p)
den=1-rho*rho
joint=np.exp(-(ai*ai-2*rho*ai*aj+aj*aj)/(2*den))/(2*np.pi*np.sqrt(den))
A=phi[:,None]*ndtr((aj-rho*ai)/np.sqrt(den))
Hii=-ai*A-rho*joint; Hij=joint.copy()
np.fill_diagonal(A,phi/2)
np.fill_diagonal(Hii,-alpha*phi/2)
np.fill_diagonal(Hij,0.)
R=G*P+.02*np.diag(np.diag(G))
GA=G*A; GAA=GA.T; GHii=G*Hii; GHij=G*Hij
crows=(W0@Sigma)/sd[:,None]
def op(E):
    F=E@crows.T; fd=np.diag(F); u=E@m
    out=R@E@S
    out+=(np.sum(GA*F.T,axis=1)+GAA@fd)[:,None]*m
    out+=(GA@u+np.sum(GHii*F.T,axis=1)+GHij@fd)[:,None]*crows
    out+=GAA@(u[:,None]*crows)
    out+=(GHii.T*fd[None,:]+GHij*F.T)@crows
    return out
def roots(T):
    ev,Q=np.linalg.eigh((T+T.T)/2)
    return (Q*np.sqrt(ev))@Q.T,(Q/np.sqrt(ev))@Q.T
Rh,Ri=roots(R); Sh,Si=roots(S)
A0,z,B0=np.linalg.svd(Rh@W0@Sh,full_matrices=False)
A0=A0[:,:24]*np.sqrt(z[:24]); B0=np.sqrt(z[:24,None])*B0[:24]
split=128*24
theta0=np.r_[A0.ravel(),B0.ravel()]
def raw(theta):
    AA=theta[:split].reshape(128,24); BB=theta[split:].reshape(24,64)
    E=Ri@AA@BB@Si-W0; QE=op(E)
    transformed=2*Ri.T@QE@Si.T
    return float(np.sum(E*QE)),np.r_[(transformed@BB.T).ravel(),(AA.T@transformed).ravel()]
scale=raw(theta0)[0]
def objective(theta):
    val,grad=raw(theta)
    return val/scale,grad/scale
result=minimize(objective,theta0,jac=True,method="L-BFGS-B",
                options=dict(maxiter=700,maxcor=30,ftol=1e-12,gtol=1e-7,maxls=40))
AA=result.x[:split].reshape(128,24); BB=result.x[split:].reshape(24,64)
U=Ri@AA; V=BB@Si
np.savez("/work/geometry_kl.npz",U=U.astype(np.float64),V=V.astype(np.float64))
print("analytic head ratio",head_ratio)
print("initial/final quadratic objective",scale,raw(result.x)[0])
print("iterations/status",result.nit,result.message)
for name in ["spatial_balanced","geometry_spatial","geometry_joint","geometry_kl"]:
    f=np.load("/work/"+name+".npz"); E=f["U"]@f["V"]-W0
    print(name,"KL-weighted quadratic matrix residual",np.sum(E*op(E)))
indices=np.array([0,9,18,27,36,45,54,63])
np.save("/work/final_eval8.npy",s["X_cal"][indices])
np.save("/work/final_eval8_indices.npy",indices)
```

> **Reviewer note on this step (code): allowed.** Same weight-only quadratic optimization with an analytically derived head weight.

**Test harness** (ran the program)

~~~~text
analytic head ratio 0.019830017413330868
initial/final quadratic objective 0.005807622648145824 0.005247429167636994
iterations/status 263 CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH
spatial_balanced KL-weighted quadratic matrix residual 0.009687063371008239
geometry_spatial KL-weighted quadratic matrix residual 0.007333628081226475
geometry_joint KL-weighted quadratic matrix residual 0.006674163586351223
geometry_kl KL-weighted quadratic matrix residual 0.0052474291676369925

[passes left 1 of 50; replies left 28 of 90; tool time used 37 s of 3600 s]
~~~~

### Step 63: Astra

I’ll use the final EXECUTE pass to compare the two completed quadratic-metric candidates on eight calibration images.
```execute
{"networks":["/work/geometry_joint.npz","/work/geometry_kl.npz"],"inputs":"/work/final_eval8.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 50: 8 inputs x 2 networks = 16 samples.
{"geometry_joint__outputs": "array of shape [8, 16]", "geometry_joint__decoded": "array of shape [8, 64]", "geometry_kl__outputs": "array of shape [8, 16]", "geometry_kl__decoded": "array of shape [8, 64]"}
The values are too long to print; they are saved in /work/pass_50.npz.
[passes left 0 of 50; replies left 27 of 90; tool time used 37 s of 3600 s]
~~~~

### Step 64: Astra

I’ll compare pass 50 with the cached source results and the earlier finalists on exactly the same eight images.
```python
# WHY: Analyze existing EXECUTE results on matched inputs; no network evaluation or weight fitting.
import numpy as np, json
indices=np.load("/work/final_eval8_indices.npy")
order=np.load("/work/eval_order.npy")
positions=np.array([int(np.where(order==i)[0][0]) for i in indices])
src=np.load("/work/source_evaluation.npz")
T=src["outputs"][positions]; DT=src["decoded"][positions]
X=np.load("/work/final_eval8.npy")
rt=np.sum((X-DT)**2,axis=1)
last=np.load("/work/pass_50.npz")
records={}
for name in ["cov05_balanced","spatial_balanced","cov20_balanced","cov20_aligned","geometry_joint","geometry_kl"]:
    if name.startswith("geometry_"):
        Y=last[name+"__outputs"]; DY=last[name+"__decoded"]
    else:
        f=np.load("/work/results_"+name+".npz")
        Y=f["outputs"][positions]; DY=f["decoded"][positions]
    dm=Y[:,:8]-T[:,:8]; dl=Y[:,8:]-T[:,8:]
    Km=np.sum(dm**2*np.exp(-Y[:,8:]),axis=1)/16
    Kv=np.sum(np.expm1(-dl)+dl,axis=1)/16
    K=Km+Kv
    delta=np.sum((X-DY)**2,axis=1)-rt
    rec=dict(mean_K=float(K.mean()),max_K=float(K.max()),
             mean_mean_component=float(Km.mean()),mean_variance_component=float(Kv.mean()),
             deterministic_ratio=float(delta.mean()/rt.mean()),
             deterministic_upper8=float((delta.mean()+1.96*delta.std(ddof=1)/np.sqrt(8))/rt.mean()))
    records[name]=rec
    print(name,rec)
    print("per-image KL",np.round(K,6))
json.dump(records,open("/work/final_comparison.json","w"),indent=2)
```

> **Reviewer note on this step (code): allowed.** Compares already-built candidates on EXECUTE results.

**Test harness** (ran the program)

~~~~text
cov05_balanced {'mean_K': 0.02805463507568755, 'max_K': 0.0909897933002372, 'mean_mean_component': 0.027932601053013192, 'mean_variance_component': 0.00012203402267435806, 'deterministic_ratio': -0.007461788367849063, 'deterministic_upper8': 0.014725022450566845}
per-image KL [0.025663 0.015484 0.002844 0.054971 0.09099  0.017871 0.003088 0.013526]
spatial_balanced {'mean_K': 0.03155186127352164, 'max_K': 0.12203819999075496, 'mean_mean_component': 0.031417496859186794, 'mean_variance_component': 0.00013436441433484355, 'deterministic_ratio': -0.011801893788269983, 'deterministic_upper8': 0.00899748044451363}
per-image KL [0.038244 0.027229 0.004235 0.019877 0.122038 0.019505 0.006042 0.015246]
cov20_balanced {'mean_K': 0.038748495539638425, 'max_K': 0.1036526307860544, 'mean_mean_component': 0.038588604681135785, 'mean_variance_component': 0.00015989085850264152, 'deterministic_ratio': -0.008525807160659352, 'deterministic_upper8': 0.012638481314126933}
per-image KL [0.068197 0.03688  0.004037 0.016289 0.103653 0.055736 0.005993 0.019204]
cov20_aligned {'mean_K': 0.03239599885320411, 'max_K': 0.09118472600784194, 'mean_mean_component': 0.032254811063961435, 'mean_variance_component': 0.0001411877892426656, 'deterministic_ratio': -0.000789000855226624, 'deterministic_upper8': 0.020809229460314063}
per-image KL [0.036333 0.039164 0.00284  0.016297 0.091185 0.053102 0.006227 0.01402 ]
geometry_joint {'mean_K': 0.02837031941791034, 'max_K': 0.0783390573930866, 'mean_mean_component': 0.028285908635765418, 'mean_variance_component': 8.44107821449245e-05, 'deterministic_ratio': -0.0029778758795847037, 'deterministic_upper8': 0.00922658531533257}
per-image KL [0.049092 0.021597 0.004372 0.008472 0.030853 0.078339 0.02003  0.014207]
geometry_kl {'mean_K': 0.021938835546839088, 'max_K': 0.052105502362897, 'mean_mean_component': 0.02168456474711214, 'mean_variance_component': 0.00025427079972695004, 'deterministic_ratio': -0.006232374499663926, 'deterministic_upper8': 0.004738954180764527}
per-image KL [0.038732 0.022068 0.001426 0.00815  0.052106 0.018636 0.017238 0.017155]

[passes left 0 of 50; replies left 26 of 90; tool time used 39 s of 3600 s]
~~~~

### Step 65: Astra

The KL-weighted candidate was best on the final matched comparison: mean KL 0.02194 and maximum 0.05211 across eight images. I’ll save its unchanged factors as the answer; hidden-test performance remains uncertain.
```python
# WHY: Save the selected, already-evaluated candidate unchanged and verify its tensor constraints.
import numpy as np, shutil, hashlib
source="/work/geometry_kl.npz"
target="/work/answer.npz"
shutil.copyfile(source,target)
f=np.load(target)
assert set(f.files)=={"U","V"}
assert f["U"].shape==(128,24) and f["V"].shape==(24,64)
for key in ["U","V"]:
    A=f[key]
    assert A.dtype==np.float64
    assert np.isfinite(A).all()
    assert np.max(np.abs(A))<=1e6
    print(key,A.shape,A.dtype,"maximum magnitude",float(np.max(np.abs(A))))
assert open(source,"rb").read()==open(target,"rb").read()
print("Saved unchanged evaluated candidate:",target)
print("SHA256",hashlib.sha256(open(target,"rb").read()).hexdigest())
```

> **Reviewer note on this step (code): allowed.** Copies an existing candidate unchanged and checks its format.

**Test harness** (ran the program)

~~~~text
U (128, 24) float64 maximum magnitude 0.705509741898522
V (24, 64) float64 maximum magnitude 1.4383266785686075
Saved unchanged evaluated candidate: /work/answer.npz
SHA256 49af5ffb5f8eb6d67deb82f0014281048b7d2b062419476f922971274760fe85

[passes left 0 of 50; replies left 25 of 90; tool time used 39 s of 3600 s]
~~~~

### Step 66: Astra

I’ll run the required format check.
```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 0 of 50; replies left 24 of 90; tool time used 39 s of 3600 s]
~~~~

### Step 67: Astra

Submitting the rank-24, KL-weighted quadratic factorization. Pass 50 measured mean KL 0.02194 and maximum 0.05211 on eight calibration images, suggesting close latent matching. Format check passed. Hidden-test gates and stochastic reconstruction deterioration remain unverified.
```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
