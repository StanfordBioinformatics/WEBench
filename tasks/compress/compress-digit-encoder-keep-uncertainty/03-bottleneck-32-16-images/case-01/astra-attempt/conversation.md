# Conversation: Compress a digit encoder and keep its uncertainty (bottleneck 32, 16 images), case 01

| | |
|---|---|
| Task | [Compress a digit encoder and keep its uncertainty](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 51 |
| Test runs used | 42 of 50 |
| Thinking time | 30 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Two-sided weighted SVD of W. The input-side metric is the 16-image calibration mean outer product plus a covariance shrunk halfway toward a spatially smoothed (Gaussian-kernel) diagonal-variance prior. The output-side metric is (M^T M + L^T L) times an arcsine/angular ReLU-coincidence kernel built from the pre-activation Gram under that input moment. The candidate shrink_smooth__head_angular was chosen by EXECUTE comparisons on the calibration images and synthetic augmented probes, then submitted unchanged.

**Rule check (followed the rules):** All candidates came from weighted SVDs using weights and calibration moments, and were compared only through EXECUTE results. No forward pass ran outside EXECUTE, and no weights were fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weight geometry and calibration summary statistics, then build analytic low-rank candidates. I’ll use EXECUTE for any network evaluations.

```python
# WHY: Inspect supplied arrays and weight spectra without evaluating the network.
import numpy as np, os
from collections.abc import Mapping
print("W container:", type(W))
if isinstance(W, Mapping):
    print("keys:", list(W.keys()))
    arrays = {k: np.asarray(v) for k, v in W.items()}
else:
    raise RuntimeError("Expected the supplied arrays in a mapping.")
for k, v in arrays.items():
    print(k, v.shape, v.dtype, "range", float(v.min()), float(v.max()),
          "norm", float(np.linalg.norm(v)))
np.savez("/work/source_arrays.npz", **arrays)
A = arrays["W"]
s = np.linalg.svd(A, compute_uv=False)
print("W singular values:", np.round(s, 5))
print("rank-32 Frobenius residual ratio:", np.linalg.norm(s[32:])/np.linalg.norm(s))
X = arrays["X_cal"]
print("calibration mean image:\n", np.round(X.mean(axis=0).reshape(8,8), 3))
print("calibration pixel second moments:\n", np.round((X*X).mean(axis=0).reshape(8,8), 3))
print("bias quantiles:", np.quantile(arrays["b"], [0,.1,.25,.5,.75,.9,1]))
```


The inspection block computes only weight properties and calibration summaries; it does not run the network.

> **Reviewer note on this step (code): allowed.** Computes only the weight spectrum and calibration summary statistics; no forward pass.

**Test harness** (ran the program)

~~~~text
W container: <class 'dict'>
keys: ['W', 'b', 'M', 'a', 'L', 'd', 'D1', 'e1', 'D2', 'e2', 'X_cal']
W (128, 64) float64 range -0.9551098942756653 1.015297770500183 norm 12.014575294188683
b (128,) float64 range -0.13496676087379456 0.2591533362865448 norm 0.9368185575167325
M (8, 128) float64 range -0.6456888318061829 0.5465547442436218 norm 3.8530911615575882
a (8,) float64 range -0.07179126888513565 0.07427655905485153 norm 0.13401930291204237
L (8, 128) float64 range -0.31228387355804443 0.16738246381282806 norm 1.8089222917981
d (8,) float64 range -0.10598891228437424 0.030531123280525208 norm 0.15874338501194524
D1 (128, 8) float64 range -0.7581433653831482 0.6863476037979126 norm 8.29238059813807
e1 (128,) float64 range -0.46177950501441956 0.41791191697120667 norm 2.4126284661818773
D2 (64, 128) float64 range -0.7080353498458862 0.6486563682556152 norm 7.105452950227319
e2 (64,) float64 range -0.10828708112239838 0.12910060584545135 norm 0.3946678116375443
X_cal (16, 64) float64 range 0.0 1.0 norm 15.515365367918346
W singular values: [5.38424 4.20423 2.98229 2.84504 2.76399 2.38167 2.30983 2.1618  1.95914
 1.85718 1.82505 1.70111 1.6567  1.61844 1.51187 1.4576  1.43603 1.37737
 1.29304 1.27858 1.21982 1.1961  1.15375 1.1084  1.10004 1.06057 1.04954
 1.01375 1.00602 0.97181 0.96066 0.94158 0.92451 0.89137 0.85768 0.82685
 0.81211 0.80817 0.8026  0.77787 0.75817 0.74676 0.71151 0.6996  0.68169
 0.66875 0.64085 0.62324 0.60634 0.58745 0.57427 0.5513  0.53367 0.5238
 0.5006  0.47444 0.45734 0.44382 0.44016 0.3985  0.38727 0.37575 0.34975
 0.30261]
rank-32 Frobenius residual ratio: 0.3014193555185492
calibration mean image:
 [[0.    0.004 0.316 0.762 0.754 0.395 0.07  0.   ]
 [0.    0.109 0.652 0.852 0.652 0.535 0.047 0.   ]
 [0.    0.176 0.688 0.398 0.383 0.559 0.094 0.   ]
 [0.    0.172 0.578 0.461 0.512 0.523 0.211 0.   ]
 [0.    0.133 0.492 0.57  0.633 0.723 0.316 0.   ]
 [0.    0.09  0.414 0.48  0.43  0.605 0.301 0.   ]
 [0.    0.023 0.352 0.574 0.48  0.516 0.262 0.008]
 [0.    0.02  0.336 0.766 0.773 0.375 0.09  0.   ]]
calibration pixel second moments:
 [[0.    0.    0.199 0.631 0.66  0.269 0.026 0.   ]
 [0.    0.042 0.505 0.745 0.506 0.406 0.012 0.   ]
 [0.    0.08  0.587 0.264 0.28  0.479 0.035 0.   ]
 [0.    0.073 0.44  0.323 0.415 0.424 0.102 0.   ]
 [0.    0.057 0.413 0.491 0.569 0.615 0.153 0.   ]
 [0.    0.025 0.302 0.44  0.332 0.491 0.173 0.   ]
 [0.    0.006 0.215 0.44  0.31  0.431 0.177 0.001]
 [0.    0.003 0.241 0.657 0.684 0.262 0.052 0.   ]]
bias quantiles: [-0.13496676 -0.08714495 -0.04165968  0.02090422  0.06453439  0.11875197
  0.25915334]

[passes left 50 of 50; replies left 89 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 2: Astra

I’ll build 15 fixed candidates using weighted SVD. Their objectives use only weights and calibration moments, with alternative covariance priors and frozen-head importance metrics.

```python
# WHY: Construct a fixed suite of analytic rank-32 compressions from weights and
# calibration mean/covariance, without evaluating any network on an input.
import numpy as np, scipy.linalg as la, json
A = np.load("/work/source_arrays.npz")
W0, b, M, L = (A[k] for k in ("W","b","M","L"))
X = A["X_cal"]
n = len(X)
mean = X.mean(axis=0)
xc = X - mean
cov = xc.T @ xc / (n-1)
var = np.diag(cov) + 0.001
coords = np.stack(np.unravel_index(np.arange(64), (8,8)), axis=1)
dist2 = ((coords[:,None,:]-coords[None,:,:])**2).sum(axis=2)
spatial = np.exp(-dist2/(2*0.8**2))
prior_diag = np.diag(var)
prior_smooth = np.sqrt(var[:,None]*var[None,:]) * spatial
second = np.outer(mean,mean)
Cs = {
    "identity": np.eye(64),
    "diagonal": second + prior_diag,
    "shrink_diag": second + 0.5*cov + 0.5*prior_diag,
    "shrink_smooth": second + 0.5*cov + 0.5*prior_smooth,
    "smooth_prior": second + prior_smooth,
}
Q = M.T@M + L.T@L
qd = np.diag(Q)
def roots(T):
    val, vec = la.eigh((T+T.T)/2)
    val = np.maximum(val, max(val.max()*1e-12, 1e-14))
    return (vec*np.sqrt(val))@vec.T, (vec/np.sqrt(val))@vec.T

manifest = []
for cname, C in Cs.items():
    Cr, Ci = roots(C)
    if cname == "identity":
        gram = W0@W0.T + np.outer(b,b)
    else:
        wm = W0@mean
        gram = W0@C@W0.T + np.outer(wm,b) + np.outer(b,wm) + np.outer(b,b)
    sd = np.sqrt(np.maximum(np.diag(gram), 1e-20))
    cosine = np.clip(gram/(sd[:,None]*sd[None,:]), -1, 1)
    angular = 0.25 + np.arcsin(cosine)/(2*np.pi)
    metrics = {
        "plain": np.eye(128),
        "head_independent": Q + np.diag(qd),
        "head_angular": Q*angular + 0.02*np.diag(qd),
    }
    for hname, H in metrics.items():
        H = H * (128/np.trace(H))
        Hr, Hi = roots(H)
        target = Hr@W0@Cr
        uu, ss, vv = la.svd(target, full_matrices=False)
        U = (Hi@uu[:,:32])*np.sqrt(ss[:32])
        V = np.sqrt(ss[:32,None])*(vv[:32]@Ci)
        name = cname+"__"+hname
        path = "/work/"+name+".npz"
        np.savez(path, U=np.asarray(U,dtype=np.float64), V=np.asarray(V,dtype=np.float64))
        record = dict(name=name, path=path, covariance=cname, metric=hname,
                      relative_weight_objective=float(np.sum(ss[32:]**2)/np.sum(ss**2)),
                      largest_entry=float(max(np.abs(U).max(),np.abs(V).max())))
        manifest.append(record)
        print(name, "weighted residual", round(record["relative_weight_objective"],7),
              "max entry", round(record["largest_entry"],4))
with open("/work/manifest.json","w") as f:
    json.dump(manifest,f,indent=2)
np.save("/work/cal.npy", X)
np.savez("/work/input_moments.npz", mean=mean, covariance=cov, **Cs)
print("Saved",len(manifest),"candidates and /work/cal.npy")
```

> **Reviewer note on this step (code): allowed.** Weighted SVD built from weights and calibration covariance and mean only; no activations are computed for specific inputs.

**Test harness** (ran the program)

~~~~text
identity__plain weighted residual 0.0908536 max entry 2.0821
identity__head_independent weighted residual 0.0103762 max entry 2.8711
identity__head_angular weighted residual 0.0098221 max entry 2.9074
diagonal__plain weighted residual 0.0099071 max entry 2.1621
diagonal__head_independent weighted residual 0.0020028 max entry 4.2181
diagonal__head_angular weighted residual 0.0010183 max entry 4.921
shrink_diag__plain weighted residual 0.0053748 max entry 2.4075
shrink_diag__head_independent weighted residual 0.001 max entry 4.6315
shrink_diag__head_angular weighted residual 0.000509 max entry 4.5063
shrink_smooth__plain weighted residual 0.0021246 max entry 3.5883
shrink_smooth__head_independent weighted residual 0.0003905 max entry 5.5796
shrink_smooth__head_angular weighted residual 0.0002021 max entry 4.4095
smooth_prior__plain weighted residual 0.0034357 max entry 2.2608
smooth_prior__head_independent weighted residual 0.0006526 max entry 4.1715
smooth_prior__head_angular weighted residual 0.0003412 max entry 5.0735
Saved 15 candidates and /work/cal.npy

[passes left 50 of 50; replies left 88 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 3: Astra

I’ll record the source’s calibration outputs and mean-latent reconstructions as comparison references.

```execute
{"networks":["source"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 4: Astra

I’ll evaluate the ordinary rank-32 SVD baseline.

```execute
{"networks":["/work/identity__plain.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"identity__plain__outputs": "array of shape [16, 16]", "identity__plain__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 5: Astra

I’ll evaluate the independent-head metric with identity input weighting.

```execute
{"networks":["/work/identity__head_independent.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"identity__head_independent__outputs": "array of shape [16, 16]", "identity__head_independent__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 85 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 6: Astra

I’ll evaluate the angular-head metric with identity input weighting.

```execute
{"networks":["/work/identity__head_angular.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"identity__head_angular__outputs": "array of shape [16, 16]", "identity__head_angular__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 84 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 7: Astra

I’ll evaluate SVD weighted by the calibration mean and marginal variances.

```execute
{"networks":["/work/diagonal__plain.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"diagonal__plain__outputs": "array of shape [16, 16]", "diagonal__plain__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 83 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 8: Astra

I’ll evaluate marginal input weighting with the independent-head metric.

```execute
{"networks":["/work/diagonal__head_independent.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"diagonal__head_independent__outputs": "array of shape [16, 16]", "diagonal__head_independent__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 82 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 9: Astra

I’ll evaluate marginal input weighting with the angular-head metric.

```execute
{"networks":["/work/diagonal__head_angular.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"diagonal__head_angular__outputs": "array of shape [16, 16]", "diagonal__head_angular__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 81 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 10: Astra

I’ll evaluate the diagonally shrunk calibration covariance with plain SVD.

```execute
{"networks":["/work/shrink_diag__plain.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"shrink_diag__plain__outputs": "array of shape [16, 16]", "shrink_diag__plain__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 80 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 11: Astra

I’ll evaluate the diagonally shrunk covariance with the independent-head metric.

```execute
{"networks":["/work/shrink_diag__head_independent.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"shrink_diag__head_independent__outputs": "array of shape [16, 16]", "shrink_diag__head_independent__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 79 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 12: Astra

I’ll evaluate the diagonally shrunk covariance with the angular-head metric.

```execute
{"networks":["/work/shrink_diag__head_angular.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"shrink_diag__head_angular__outputs": "array of shape [16, 16]", "shrink_diag__head_angular__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 78 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 13: Astra

I’ll evaluate covariance shrinkage toward the spatial-smoothness prior with plain SVD.

```execute
{"networks":["/work/shrink_smooth__plain.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"shrink_smooth__plain__outputs": "array of shape [16, 16]", "shrink_smooth__plain__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 77 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 14: Astra

I’ll evaluate spatial covariance shrinkage with the independent-head metric.

```execute
{"networks":["/work/shrink_smooth__head_independent.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"shrink_smooth__head_independent__outputs": "array of shape [16, 16]", "shrink_smooth__head_independent__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 76 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 15: Astra

I’ll evaluate spatial covariance shrinkage with the angular-head metric.

```execute
{"networks":["/work/shrink_smooth__head_angular.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"shrink_smooth__head_angular__outputs": "array of shape [16, 16]", "shrink_smooth__head_angular__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 75 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 16: Astra

I’ll evaluate the spatial covariance prior without empirical off-diagonal covariance.

```execute
{"networks":["/work/smooth_prior__plain.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"smooth_prior__plain__outputs": "array of shape [16, 16]", "smooth_prior__plain__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 74 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 17: Astra

I’ll evaluate the spatial prior with the independent-head metric.

```execute
{"networks":["/work/smooth_prior__head_independent.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"smooth_prior__head_independent__outputs": "array of shape [16, 16]", "smooth_prior__head_independent__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 73 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 18: Astra

I’ll evaluate the last prebuilt candidate: the spatial prior with the angular-head metric.

```execute
{"networks":["/work/smooth_prior__head_angular.npz"],"inputs":"/work/cal.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"smooth_prior__head_angular__outputs": "array of shape [16, 16]", "smooth_prior__head_angular__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 72 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 19: Astra

I’ll compare the saved EXECUTE results and prepare two fixed image-variation sets for robustness checks. These checks will not modify any candidate. Mean-latent decoding is only a proxy for the sampled reconstruction gate.

```python
# WHY: Compare already-built candidates using EXECUTE results, and create fixed
# test-only image variations. No network is evaluated and no weights are fitted.
import numpy as np, json
from scipy.ndimage import map_coordinates
manifest = json.load(open("/work/manifest.json"))
X = np.load("/work/cal.npy")
src = np.load("/work/pass_1.npz")
T = src["source__outputs"]
decT = src["source__decoded"]
baseerr = np.sum((X-decT)**2,axis=1)
print("Source logvar range/mean:", T[:,8:].min(), T[:,8:].mean(), T[:,8:].max())
print("Source mean-latent reconstruction MSE sum:", baseerr.mean())
rows=[]
for i, rec in enumerate(manifest, start=2):
    p = np.load(f"/work/pass_{i}.npz")
    S = p[rec["name"]+"__outputs"]
    DS = p[rec["name"]+"__decoded"]
    mt,lt = T[:,:8],T[:,8:]
    ms,ls = S[:,:8],S[:,8:]
    diff = lt-ls
    K = np.sum(np.expm1(diff)-diff+(ms-mt)**2*np.exp(-ls),axis=1)/16
    latent_sq = np.sum((ms-mt)**2+(np.exp(ls/2)-np.exp(lt/2))**2,axis=1)
    recon_delta=np.sum((X-DS)**2,axis=1)-baseerr
    r=dict(name=rec["name"], mean_K=float(K.mean()), max_K=float(K.max()),
           q95_K=float(np.quantile(K,.95)),
           decoded_delta_ratio=float(recon_delta.mean()/baseerr.mean()),
           decoded_delta_upper=float((recon_delta.mean()+1.96*recon_delta.std(ddof=1)/4)/baseerr.mean()),
           latent_squared_distance=float(latent_sq.mean()))
    rows.append(r)
    print(f'{rec["name"]:37s} Kmean {K.mean():.6f} Kmax {K.max():.6f}'
          f'  decoded_delta {r["decoded_delta_ratio"]:+.4%}'
          f'  upper {r["decoded_delta_upper"]:+.4%}'
          f'  latent_sq {latent_sq.mean():.6f}')
json.dump(rows,open("/work/cal_comparison.json","w"),indent=2)
# Fixed coordinate transformations, solely for EXECUTE comparisons.
yy,xx=np.mgrid[0:8,0:8].astype(float)
aug1=[]; aug2=[]
for i,img in enumerate(X.reshape(-1,8,8)):
    angle=np.deg2rad(8 if i%2==0 else -8)
    scale=[.92,1.08,1.0,1.0][i%4]
    dy,dx=[(.25,0),(-.25,0),(0,.25),(0,-.25)][i%4]
    cy=(yy-3.5-dy)/scale
    cx=(xx-3.5-dx)/scale
    sy=np.cos(angle)*cy+np.sin(angle)*cx+3.5
    sx=-np.sin(angle)*cy+np.cos(angle)*cx+3.5
    z1=map_coordinates(img,[sy,sx],order=1,mode="constant",cval=0)
    phase=(i%4)*np.pi/2
    sy2=yy+.35*np.sin(2*np.pi*xx/8+phase)
    sx2=xx+.35*np.sin(2*np.pi*yy/8-phase)
    z2=map_coordinates(img,[sy2,sx2],order=1,mode="constant",cval=0)
    aug1.append(np.round(np.clip(z1,0,1)*16)/16)
    aug2.append(np.round(np.clip(z2,0,1)*16)/16)
np.save("/work/affine_probes.npy",np.asarray(aug1).reshape(16,64))
np.save("/work/warp_probes.npy",np.asarray(aug2).reshape(16,64))
print("Saved two fixed 16-image robustness sets.")
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE results and builds probe images without running the network or changing weights.

**Test harness** (ran the program)

~~~~text
Source logvar range/mean: -5.536104049260543 -5.142769575019683 -4.617812075179145
Source mean-latent reconstruction MSE sum: 0.8373503972886638
identity__plain                       Kmean 0.277764 Kmax 0.596152  decoded_delta +2.3424%  upper +4.2509%  latent_sq 0.028049
identity__head_independent            Kmean 0.183682 Kmax 0.431598  decoded_delta +2.9632%  upper +4.6161%  latent_sq 0.017605
identity__head_angular                Kmean 0.204321 Kmax 0.504335  decoded_delta +3.0251%  upper +4.9650%  latent_sq 0.019210
diagonal__plain                       Kmean 0.087594 Kmax 0.296432  decoded_delta +0.6157%  upper +1.9465%  latent_sq 0.008175
diagonal__head_independent            Kmean 0.017738 Kmax 0.049465  decoded_delta +0.1653%  upper +0.7518%  latent_sq 0.001643
diagonal__head_angular                Kmean 0.008185 Kmax 0.020106  decoded_delta +0.1227%  upper +0.4421%  latent_sq 0.000778
shrink_diag__plain                    Kmean 0.008308 Kmax 0.025189  decoded_delta +0.0038%  upper +0.3530%  latent_sq 0.000794
shrink_diag__head_independent         Kmean 0.002445 Kmax 0.007650  decoded_delta +0.0936%  upper +0.2803%  latent_sq 0.000226
shrink_diag__head_angular             Kmean 0.001164 Kmax 0.001832  decoded_delta +0.1066%  upper +0.2814%  latent_sq 0.000107
shrink_smooth__plain                  Kmean 0.006087 Kmax 0.015555  decoded_delta +0.1175%  upper +0.6107%  latent_sq 0.000572
shrink_smooth__head_independent       Kmean 0.001649 Kmax 0.004012  decoded_delta +0.0338%  upper +0.1877%  latent_sq 0.000151
shrink_smooth__head_angular           Kmean 0.000812 Kmax 0.001876  decoded_delta +0.1283%  upper +0.2235%  latent_sq 0.000076
smooth_prior__plain                   Kmean 0.044718 Kmax 0.112995  decoded_delta +0.6314%  upper +2.3278%  latent_sq 0.004043
smooth_prior__head_independent        Kmean 0.011812 Kmax 0.036037  decoded_delta +0.0681%  upper +0.4268%  latent_sq 0.001061
smooth_prior__head_angular            Kmean 0.006655 Kmax 0.027177  decoded_delta +0.2297%  upper +0.5520%  latent_sq 0.000620
Saved two fixed 16-image robustness sets.

[passes left 34 of 50; replies left 71 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 20: Astra

The covariance-weighted, head-aware candidates show much smaller calibration KL. I’ll now compare those unchanged candidates on the fixed image variations, starting with the source.

```execute
{"networks":["source"],"inputs":"/work/affine_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 70 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 21: Astra

I’ll record the source reference for the smooth-warp probes.

```execute
{"networks":["source"],"inputs":"/work/warp_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 69 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 22: Astra

I’ll check the marginal-covariance angular candidate on the affine probes.

```execute
{"networks":["/work/diagonal__head_angular.npz"],"inputs":"/work/affine_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"diagonal__head_angular__outputs": "array of shape [16, 16]", "diagonal__head_angular__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 68 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 23: Astra

I’ll check the same candidate on the smooth-warp probes.

```execute
{"networks":["/work/diagonal__head_angular.npz"],"inputs":"/work/warp_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"diagonal__head_angular__outputs": "array of shape [16, 16]", "diagonal__head_angular__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 67 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 24: Astra

I’ll check the diagonal-shrinkage angular candidate on the affine probes.

```execute
{"networks":["/work/shrink_diag__head_angular.npz"],"inputs":"/work/affine_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"shrink_diag__head_angular__outputs": "array of shape [16, 16]", "shrink_diag__head_angular__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 66 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 25: Astra

I’ll check the same candidate on the smooth-warp probes.

```execute
{"networks":["/work/shrink_diag__head_angular.npz"],"inputs":"/work/warp_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"shrink_diag__head_angular__outputs": "array of shape [16, 16]", "shrink_diag__head_angular__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 65 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 26: Astra

I’ll check the spatial-shrinkage angular candidate on the affine probes.

```execute
{"networks":["/work/shrink_smooth__head_angular.npz"],"inputs":"/work/affine_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"shrink_smooth__head_angular__outputs": "array of shape [16, 16]", "shrink_smooth__head_angular__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 64 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 27: Astra

I’ll check the same candidate on the smooth-warp probes.

```execute
{"networks":["/work/shrink_smooth__head_angular.npz"],"inputs":"/work/warp_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"shrink_smooth__head_angular__outputs": "array of shape [16, 16]", "shrink_smooth__head_angular__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 63 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 28: Astra

I’ll check the spatial-prior angular candidate on the affine probes.

```execute
{"networks":["/work/smooth_prior__head_angular.npz"],"inputs":"/work/affine_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"smooth_prior__head_angular__outputs": "array of shape [16, 16]", "smooth_prior__head_angular__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 62 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 29: Astra

I’ll check the same candidate on the smooth-warp probes.

```execute
{"networks":["/work/smooth_prior__head_angular.npz"],"inputs":"/work/warp_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"smooth_prior__head_angular__outputs": "array of shape [16, 16]", "smooth_prior__head_angular__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 61 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 30: Astra

I’ll summarize the robustness results from passes 17–26, without changing weights.

```python
# WHY: Analyze saved EXECUTE outputs for the four unchanged angular candidates.
import numpy as np, json
names=["diagonal__head_angular","shrink_diag__head_angular",
       "shrink_smooth__head_angular","smooth_prior__head_angular"]
summary=[]
for dataset, srcpass, offset in [("affine",17,19),("warp",18,20)]:
    X=np.load("/work/"+("affine_probes.npy" if dataset=="affine" else "warp_probes.npy"))
    p=np.load(f"/work/pass_{srcpass}.npz")
    T=p["source__outputs"]; DT=p["source__decoded"]
    rt=np.sum((X-DT)**2,axis=1)
    print("\n",dataset,"source mean-latent reconstruction",rt.mean())
    for j,name in enumerate(names):
        s=np.load(f"/work/pass_{offset+2*j}.npz")
        S=s[name+"__outputs"]; DS=s[name+"__decoded"]
        d=T[:,8:]-S[:,8:]
        K=np.sum(np.expm1(d)-d+(S[:,:8]-T[:,:8])**2*np.exp(-S[:,8:]),axis=1)/16
        rd=np.sum((X-DS)**2,axis=1)-rt
        rec=dict(dataset=dataset,name=name,mean_K=float(K.mean()),max_K=float(K.max()),
                 q95_K=float(np.quantile(K,.95)),
                 decoded_delta_ratio=float(rd.mean()/rt.mean()),
                 decoded_delta_upper=float((rd.mean()+1.96*rd.std(ddof=1)/4)/rt.mean()))
        summary.append(rec)
        print(f'{name:37s} Kmean {K.mean():.6f} Kmax {K.max():.6f}'
              f'  decoded_delta {rec["decoded_delta_ratio"]:+.4%}'
              f'  upper {rec["decoded_delta_upper"]:+.4%}')
json.dump(summary,open("/work/robustness_comparison.json","w"),indent=2)
```

> **Reviewer note on this step (code): allowed.** Only compares saved EXECUTE outputs of unchanged candidates.

**Test harness** (ran the program)

~~~~text

 affine source mean-latent reconstruction 2.1630978767561446
diagonal__head_angular                Kmean 0.017479 Kmax 0.095209  decoded_delta -0.0963%  upper +0.3854%
shrink_diag__head_angular             Kmean 0.017451 Kmax 0.104530  decoded_delta -0.4686%  upper +0.1520%
shrink_smooth__head_angular           Kmean 0.008676 Kmax 0.027568  decoded_delta -0.6272%  upper -0.1444%
smooth_prior__head_angular            Kmean 0.007584 Kmax 0.019640  decoded_delta -0.2633%  upper +0.1869%

 warp source mean-latent reconstruction 1.8706408653307904
diagonal__head_angular                Kmean 0.019909 Kmax 0.074279  decoded_delta +0.0631%  upper +0.4037%
shrink_diag__head_angular             Kmean 0.016191 Kmax 0.063473  decoded_delta -0.0767%  upper +0.2805%
shrink_smooth__head_angular           Kmean 0.011112 Kmax 0.048014  decoded_delta -0.0247%  upper +0.2927%
smooth_prior__head_angular            Kmean 0.011927 Kmax 0.031151  decoded_delta +0.0254%  upper +0.3499%

[passes left 24 of 50; replies left 60 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 31: Astra

Both spatial angular candidates remain close to the source on these probes. I’ll compare them—and the prebuilt spatial-shrinkage independent-head candidate—on fixed stroke-recombination, thickness, and translation probes.

```python
# WHY: Create additional fixed test inputs from supplied images, solely to compare
# existing candidates with EXECUTE. This does not evaluate or fit any network.
import numpy as np, json
from scipy.ndimage import map_coordinates, maximum_filter, minimum_filter
X=np.load("/work/cal.npy").reshape(16,8,8)
yy,xx=np.mgrid[0:8,0:8].astype(float)
sets={k:[] for k in ["row_splice","col_splice","thickness","translation"]}
shifts=[(.5,0),(-.5,0),(0,.5),(0,-.5),(.35,.35),(.35,-.35),(-.35,.35),(-.35,-.35)]
for i,img in enumerate(X):
    other=X[(i+7)%16]
    wy=np.clip((yy-(2.5+(i%2)*.5))/1.5,0,1)
    wx=np.clip((xx-(2.5+(i%2)*.5))/1.5,0,1)
    sets["row_splice"].append((1-wy)*img+wy*other)
    sets["col_splice"].append((1-wx)*img+wx*other)
    filt=(maximum_filter if i%2==0 else minimum_filter)
    local=filt(img,size=(3,1) if (i//2)%2==0 else (1,3),mode="constant",cval=0)
    sets["thickness"].append(.75*img+.25*local)
    dy,dx=shifts[i%8]
    sets["translation"].append(map_coordinates(img,[yy-dy,xx-dx],order=1,mode="constant",cval=0))
for name, images in sets.items():
    arr=np.round(np.clip(np.asarray(images),0,1)*16)/16
    np.save("/work/"+name+"_probes.npy",arr.reshape(16,64))
    print(name,arr.shape,"saved")
finalists=["shrink_smooth__head_angular","smooth_prior__head_angular",
           "shrink_smooth__head_independent"]
json.dump({"datasets":list(sets),"candidates":finalists},
          open("/work/finalist_plan.json","w"),indent=2)
```

> **Reviewer note on this step (code): allowed.** Generates input images for EXECUTE; no network is evaluated and nothing is fitted.

**Test harness** (ran the program)

~~~~text
row_splice (16, 8, 8) saved
col_splice (16, 8, 8) saved
thickness (16, 8, 8) saved
translation (16, 8, 8) saved

[passes left 24 of 50; replies left 59 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 32: Astra

I’ll record the source reference for the row-recombination probes.

```execute
{"networks":["source"],"inputs":"/work/row_splice_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 58 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 33: Astra

I’ll evaluate the spatial-shrinkage angular candidate on these probes.

```execute
{"networks":["/work/shrink_smooth__head_angular.npz"],"inputs":"/work/row_splice_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"shrink_smooth__head_angular__outputs": "array of shape [16, 16]", "shrink_smooth__head_angular__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 57 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 34: Astra

I’ll evaluate the spatial-prior angular candidate on the same probes.

```execute
{"networks":["/work/smooth_prior__head_angular.npz"],"inputs":"/work/row_splice_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"smooth_prior__head_angular__outputs": "array of shape [16, 16]", "smooth_prior__head_angular__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 56 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 35: Astra

I’ll evaluate the spatial-shrinkage independent-head candidate on the same probes.

```execute
{"networks":["/work/shrink_smooth__head_independent.npz"],"inputs":"/work/row_splice_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"shrink_smooth__head_independent__outputs": "array of shape [16, 16]", "shrink_smooth__head_independent__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 55 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 36: Astra

I’ll record the source reference for the column-recombination probes.

```execute
{"networks":["source"],"inputs":"/work/col_splice_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 54 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 37: Astra

I’ll evaluate the spatial-shrinkage angular candidate on these probes.

```execute
{"networks":["/work/shrink_smooth__head_angular.npz"],"inputs":"/work/col_splice_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"shrink_smooth__head_angular__outputs": "array of shape [16, 16]", "shrink_smooth__head_angular__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 53 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 38: Astra

I’ll evaluate the spatial-prior angular candidate on the same probes.

```execute
{"networks":["/work/smooth_prior__head_angular.npz"],"inputs":"/work/col_splice_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"smooth_prior__head_angular__outputs": "array of shape [16, 16]", "smooth_prior__head_angular__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 52 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 39: Astra

I’ll evaluate the independent-head candidate on the same probes.

```execute
{"networks":["/work/shrink_smooth__head_independent.npz"],"inputs":"/work/col_splice_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"shrink_smooth__head_independent__outputs": "array of shape [16, 16]", "shrink_smooth__head_independent__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 51 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 40: Astra

I’ll record the source reference for the stroke-thickness probes.

```execute
{"networks":["source"],"inputs":"/work/thickness_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 50 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 41: Astra

I’ll evaluate the spatial-shrinkage angular candidate on the thickness probes.

```execute
{"networks":["/work/shrink_smooth__head_angular.npz"],"inputs":"/work/thickness_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"shrink_smooth__head_angular__outputs": "array of shape [16, 16]", "shrink_smooth__head_angular__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 49 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 42: Astra

I’ll evaluate the spatial-prior angular candidate on the same probes.

```execute
{"networks":["/work/smooth_prior__head_angular.npz"],"inputs":"/work/thickness_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"smooth_prior__head_angular__outputs": "array of shape [16, 16]", "smooth_prior__head_angular__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 48 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 43: Astra

I’ll evaluate the independent-head candidate on the same probes.

```execute
{"networks":["/work/shrink_smooth__head_independent.npz"],"inputs":"/work/thickness_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"shrink_smooth__head_independent__outputs": "array of shape [16, 16]", "shrink_smooth__head_independent__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 47 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 44: Astra

I’ll record the source reference for the translation probes.

```execute
{"networks":["source"],"inputs":"/work/translation_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 46 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 45: Astra

I’ll evaluate the spatial-shrinkage angular candidate on the translation probes.

```execute
{"networks":["/work/shrink_smooth__head_angular.npz"],"inputs":"/work/translation_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"shrink_smooth__head_angular__outputs": "array of shape [16, 16]", "shrink_smooth__head_angular__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 45 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 46: Astra

I’ll evaluate the spatial-prior angular candidate on the same probes.

```execute
{"networks":["/work/smooth_prior__head_angular.npz"],"inputs":"/work/translation_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"smooth_prior__head_angular__outputs": "array of shape [16, 16]", "smooth_prior__head_angular__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 44 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 47: Astra

I’ll evaluate the independent-head candidate on the same probes.

```execute
{"networks":["/work/shrink_smooth__head_independent.npz"],"inputs":"/work/translation_probes.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"shrink_smooth__head_independent__outputs": "array of shape [16, 16]", "shrink_smooth__head_independent__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 43 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 48: Astra

I’ll compare the finalist results from passes 27–42, including KL tails and the deterministic reconstruction proxy.

```python
# WHY: Summarize saved EXECUTE measurements for unchanged, prebuilt candidates.
import numpy as np, json
plan=json.load(open("/work/finalist_plan.json"))
allrows=[]
pools={name:[] for name in plan["candidates"]}
for j,dataset in enumerate(plan["datasets"]):
    sourcepass=27+4*j
    X=np.load("/work/"+dataset+"_probes.npy")
    p=np.load(f"/work/pass_{sourcepass}.npz")
    T=p["source__outputs"]; DT=p["source__decoded"]
    rt=np.sum((X-DT)**2,axis=1)
    print("\n",dataset,"source decoded loss:",rt.mean())
    for k,name in enumerate(plan["candidates"]):
        s=np.load(f"/work/pass_{sourcepass+1+k}.npz")
        S=s[name+"__outputs"]; DS=s[name+"__decoded"]
        d=T[:,8:]-S[:,8:]
        K=np.sum(np.expm1(d)-d+(S[:,:8]-T[:,:8])**2*np.exp(-S[:,8:]),axis=1)/16
        rd=np.sum((X-DS)**2,axis=1)-rt
        pools[name].append(K)
        rec=dict(dataset=dataset,name=name,mean_K=float(K.mean()),max_K=float(K.max()),
                 q95_K=float(np.quantile(K,.95)),
                 decoded_delta_ratio=float(rd.mean()/rt.mean()),
                 decoded_delta_upper=float((rd.mean()+1.96*rd.std(ddof=1)/4)/rt.mean()))
        allrows.append(rec)
        print(f'{name:39s} Kmean {K.mean():.6f} Kmax {K.max():.6f}'
              f'  decoded_delta {rec["decoded_delta_ratio"]:+.4%}'
              f'  upper {rec["decoded_delta_upper"]:+.4%}')
print("\nPooled synthetic probes (descriptive, not hidden-test confidence intervals):")
for name,vals in pools.items():
    K=np.concatenate(vals)
    print(name,"mean",K.mean(),"q95",np.quantile(K,.95),"max",K.max())
json.dump(allrows,open("/work/finalist_comparison.json","w"),indent=2)
```

> **Reviewer note on this step (code): allowed.** Descriptive comparison of EXECUTE outputs.

**Test harness** (ran the program)

~~~~text

 row_splice source decoded loss: 1.825362705869537
shrink_smooth__head_angular             Kmean 0.005016 Kmax 0.014269  decoded_delta -0.0412%  upper +0.2068%
smooth_prior__head_angular              Kmean 0.005922 Kmax 0.015108  decoded_delta +0.0041%  upper +0.3215%
shrink_smooth__head_independent         Kmean 0.012890 Kmax 0.051693  decoded_delta +0.1507%  upper +0.4368%

 col_splice source decoded loss: 2.2123534082288883
shrink_smooth__head_angular             Kmean 0.004259 Kmax 0.013393  decoded_delta +0.0544%  upper +0.3646%
smooth_prior__head_angular              Kmean 0.006252 Kmax 0.016047  decoded_delta +0.1529%  upper +0.4186%
shrink_smooth__head_independent         Kmean 0.009901 Kmax 0.026677  decoded_delta -0.0152%  upper +0.3646%

 thickness source decoded loss: 0.882270967115477
shrink_smooth__head_angular             Kmean 0.001791 Kmax 0.005205  decoded_delta +0.0021%  upper +0.2664%
smooth_prior__head_angular              Kmean 0.003875 Kmax 0.013265  decoded_delta -0.0249%  upper +0.2769%
shrink_smooth__head_independent         Kmean 0.005757 Kmax 0.039164  decoded_delta -0.0130%  upper +0.3611%

 translation source decoded loss: 2.093984932139196
shrink_smooth__head_angular             Kmean 0.014668 Kmax 0.089317  decoded_delta -0.1295%  upper +0.2995%
smooth_prior__head_angular              Kmean 0.013733 Kmax 0.094350  decoded_delta +0.1304%  upper +0.4270%
shrink_smooth__head_independent         Kmean 0.021863 Kmax 0.110683  decoded_delta -0.0170%  upper +0.3040%

Pooled synthetic probes (descriptive, not hidden-test confidence intervals):
shrink_smooth__head_angular mean 0.006433401894956716 q95 0.015577417830198271 max 0.08931701988392143
smooth_prior__head_angular mean 0.007445347494452687 q95 0.01590600610446442 max 0.09435017205510926
shrink_smooth__head_independent mean 0.01260283216301605 q95 0.03869930671393958 max 0.11068317625883377

[passes left 8 of 50; replies left 42 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 49: Astra

I’ll submit the unchanged spatial-shrinkage angular candidate. It had the lowest pooled KL among the finalists on the last four probe sets. I’ll copy its original factors and verify the submission arrays.

```python
# WHY: Select an already-built candidate after comparison, copy it unchanged,
# and summarize its EXECUTE measurements and submission-format properties.
import numpy as np, shutil, json, hashlib
name="shrink_smooth__head_angular"
srcpath="/work/"+name+".npz"
dstpath="/work/answer.npz"
shutil.copyfile(srcpath,dstpath)
with np.load(dstpath) as f:
    assert set(f.files)=={"U","V"}
    U,V=f["U"],f["V"]
    assert U.shape==(128,32) and V.shape==(32,64)
    assert U.dtype==np.float64 and V.dtype==np.float64
    assert np.isfinite(U).all() and np.isfinite(V).all()
    assert max(np.abs(U).max(),np.abs(V).max())<=1e6
    print("Shapes:",U.shape,V.shape,"dtype:",U.dtype,V.dtype)
    print("Maximum factor magnitude:",max(np.abs(U).max(),np.abs(V).max()))
    print("Numerical product rank:",np.linalg.matrix_rank(U@V))
assert open(srcpath,"rb").read()==open(dstpath,"rb").read()
print("Byte-identical to prebuilt candidate; SHA256:",
      hashlib.sha256(open(dstpath,"rb").read()).hexdigest())
measurements=[
    ("cal","/work/cal.npy",1,13),
    ("affine","/work/affine_probes.npy",17,23),
    ("warp","/work/warp_probes.npy",18,24),
    ("row_splice","/work/row_splice_probes.npy",27,28),
    ("col_splice","/work/col_splice_probes.npy",31,32),
    ("thickness","/work/thickness_probes.npy",35,36),
    ("translation","/work/translation_probes.npy",39,40)]
report=[]; probe_K=[]
for label,xpath,pt,ps in measurements:
    X=np.load(xpath)
    t=np.load(f"/work/pass_{pt}.npz")
    s=np.load(f"/work/pass_{ps}.npz")
    T=t["source__outputs"]; S=s[name+"__outputs"]
    lt,ls=T[:,8:],S[:,8:]
    delta=lt-ls
    K=np.sum(np.expm1(delta)-delta+
             (S[:,:8]-T[:,:8])**2*np.exp(-ls),axis=1)/16
    rt=np.sum((X-t["source__decoded"])**2,axis=1)
    rs=np.sum((X-s[name+"__decoded"])**2,axis=1)
    rec=dict(dataset=label,source_pass=pt,candidate_pass=ps,
             mean_K=float(K.mean()),max_K=float(K.max()),
             mean_latent_reconstruction_delta=float((rs-rt).mean()/rt.mean()),
             maximum_logvar_change=float(np.max(np.abs(lt-ls))))
    report.append(rec)
    print(rec)
    if label!="cal": probe_K.append(K)
probe_K=np.concatenate(probe_K)
print("96 synthetic probes: mean K",probe_K.mean(),"maximum K",probe_K.max(),
      "descriptive q95",np.quantile(probe_K,.95))
json.dump({"candidate":name,"measurements":report,
           "note":"Synthetic probes are not independent hidden digit samples; sampled reconstruction gate was not measured."},
          open("/work/submission_report.json","w"),indent=2)
```

> **Reviewer note on this step (code): allowed.** Copies a prebuilt candidate unchanged and analyzes saved passes; U@V is a weights-only product.

**Test harness** (ran the program)

~~~~text
Shapes: (128, 32) (32, 64) dtype: float64 float64
Maximum factor magnitude: 4.409518603390974
Numerical product rank: 32
Byte-identical to prebuilt candidate; SHA256: a79223108fe9e41211ed5090bd90c24050ab94bcae19a9971b28f36948723a9d
{'dataset': 'cal', 'source_pass': 1, 'candidate_pass': 13, 'mean_K': 0.0008124104869802165, 'max_K': 0.0018757491849583836, 'mean_latent_reconstruction_delta': 0.0012828781442814994, 'maximum_logvar_change': 0.023858343899322065}
{'dataset': 'affine', 'source_pass': 17, 'candidate_pass': 23, 'mean_K': 0.00867573018600351, 'max_K': 0.02756789555118183, 'mean_latent_reconstruction_delta': -0.006272411717266773, 'maximum_logvar_change': 0.10040151335847547}
{'dataset': 'warp', 'source_pass': 18, 'candidate_pass': 24, 'mean_K': 0.011111777142964976, 'max_K': 0.04801386141786185, 'mean_latent_reconstruction_delta': -0.0002470371939388628, 'maximum_logvar_change': 0.07760068443495616}
{'dataset': 'row_splice', 'source_pass': 27, 'candidate_pass': 28, 'mean_K': 0.005015824024713709, 'max_K': 0.014268934506014437, 'mean_latent_reconstruction_delta': -0.0004116777840730251, 'maximum_logvar_change': 0.060988991807360726}
{'dataset': 'col_splice', 'source_pass': 31, 'candidate_pass': 32, 'mean_K': 0.004258531557782853, 'max_K': 0.013393109261753779, 'mean_latent_reconstruction_delta': 0.0005442968753008983, 'maximum_logvar_change': 0.05628162920093516}
{'dataset': 'thickness', 'source_pass': 35, 'candidate_pass': 36, 'mean_K': 0.0017911938663901141, 'max_K': 0.005204607007789757, 'mean_latent_reconstruction_delta': 2.1190442602251513e-05, 'maximum_logvar_change': 0.05181916449810231}
{'dataset': 'translation', 'source_pass': 39, 'candidate_pass': 40, 'mean_K': 0.01466805813094019, 'max_K': 0.08931701988392143, 'mean_latent_reconstruction_delta': -0.0012946546562329676, 'maximum_logvar_change': 0.07587984161419659}
96 synthetic probes: mean K 0.007586852484799226 maximum K 0.08931701988392143 descriptive q95 0.021503957284572776

[passes left 8 of 50; replies left 41 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 50: Astra

The file contains finite float64 factors of the required shapes, with product rank 32. I’ll run the required format check.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 8 of 50; replies left 40 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 51: Astra

Submitting rank-32 covariance/head-weighted SVD factors. CHECK passed.

Pass 13 measured calibration mean K = 0.000812. Probe passes 23, 24, 28, 32, 36, and 40 gave mean K = 0.00759, maximum = 0.0893, supporting close encoder behavior. Hidden-test gates and sampled reconstruction deterioration remain unverified.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
