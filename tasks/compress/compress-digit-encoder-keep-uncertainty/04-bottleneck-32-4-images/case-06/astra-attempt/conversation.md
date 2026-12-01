# Conversation: Compress a digit encoder and keep its uncertainty (bottleneck 32, 4 images), case 06

| | |
|---|---|
| Task | [Compress a digit encoder and keep its uncertainty](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 31 |
| Test runs used | 22 of 50 |
| Thinking time | 22 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver computed the decoder's output mean and second moment analytically under the N(0,I) prior, using a Hermite/arc-cosine expansion of the ReLU layer, with no sampled forward runs. It mixed this 0.75/0.25 with the 4-image calibration second moment, added 0.30·diag(μ(1−μ)) regularization, and used an output-side metric H = diag(Q)+Q with Q = MᵀM + LᵀL taken from weights only. The submitted U,V are the top-32 SVD of H^½ W C^½ mapped back ('robust_balanced'), picked from 13 prebuilt candidates by EXECUTE comparisons on stress inputs.

**Rule check (followed the rules):** All candidates came from weighted SVDs using weights and data statistics, and every network evaluation went through EXECUTE. The submission was chosen among prebuilt candidates, with no fitting to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights and calibration summary statistics, then construct weight-only low-rank candidates. All network evaluations will use EXECUTE.

```python
# WHY: Inspect the supplied arrays and weight spectra without running the network.
import numpy as np
from pathlib import Path

print("W container:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    arrays = {k: np.asarray(W[k]) for k in W.keys()}
else:
    raise RuntimeError("Expected the supplied arrays in a mapping named W.")
np.savez("/work/source_arrays.npz", **arrays)
for k, v in arrays.items():
    print(k, v.shape, "range", float(v.min()), float(v.max()),
          "norm", float(np.linalg.norm(v)))
for k in ["W", "M", "L", "D1", "D2"]:
    s = np.linalg.svd(arrays[k], compute_uv=False)
    print(k, "singular values:", np.round(s, 5))
x = arrays["X_cal"]
print("calibration mean:\n", np.round(x.mean(axis=0).reshape(8,8), 3))
print("W column norms:\n", np.round(np.linalg.norm(arrays["W"], axis=0).reshape(8,8), 3))
print("D2 row norms:\n", np.round(np.linalg.norm(arrays["D2"], axis=1).reshape(8,8), 3))
np.save("/work/calibration.npy", x)
```

> **Reviewer note on this step (code): allowed.** Only inspects arrays, singular values, norms and the calibration mean; no network is run.

**Test harness** (ran the program)

~~~~text
W container: <class 'dict'>
keys: ['W', 'b', 'M', 'a', 'L', 'd', 'D1', 'e1', 'D2', 'e2', 'X_cal']
W (128, 64) range -1.10517418384552 1.1682361364364624 norm 11.40732401832165
b (128,) range -0.16931116580963135 0.22959235310554504 norm 0.9594079910068014
M (8, 128) range -0.4760398864746094 0.6229534149169922 norm 3.9179727178953794
a (8,) range -0.029845040291547775 0.09397333115339279 norm 0.14035908794060975
L (8, 128) range -0.19680388271808624 0.1391085386276245 norm 1.81656127525021
d (8,) range -0.0962354838848114 0.04217827320098877 norm 0.14178723710609972
D1 (128, 8) range -0.670118510723114 0.850183367729187 norm 8.145928320499792
e1 (128,) range -0.6119287610054016 0.3957492411136627 norm 2.5282739913908485
D2 (64, 128) range -0.6456472873687744 0.6481219530105591 norm 6.770009207937283
e2 (64,) range -0.09505966305732727 0.11038964241743088 norm 0.3978960405883211
X_cal (4, 64) range 0.0 1.0 norm 7.751763912168636
W singular values: [4.58756 3.68352 3.17105 2.93554 2.42574 2.29188 2.07238 1.9881  1.90145
 1.85278 1.77646 1.76107 1.67331 1.61802 1.53549 1.46145 1.38498 1.35448
 1.33852 1.29875 1.24115 1.21424 1.14793 1.11354 1.09771 1.07479 1.06041
 1.0525  1.02496 0.97654 0.96454 0.9168  0.91091 0.89453 0.88739 0.85515
 0.85303 0.82266 0.80367 0.78228 0.7509  0.74703 0.72193 0.69752 0.68029
 0.65283 0.62852 0.60419 0.59446 0.58195 0.57304 0.5523  0.52539 0.50969
 0.48312 0.46231 0.45451 0.4304  0.41973 0.39286 0.37304 0.3477  0.32217
 0.28891]
M singular values: [1.75244 1.56528 1.54078 1.35812 1.28832 1.23077 1.15634 1.04842]
L singular values: [1.01362 0.70173 0.62322 0.57949 0.56427 0.5468  0.49242 0.44266]
D1 singular values: [3.80417 3.16203 3.05207 2.80839 2.70016 2.57603 2.4157  2.21843]
D2 singular values: [2.12224 1.96445 1.87258 1.71257 1.62617 1.43646 1.38397 1.2916  1.25762
 1.22363 1.13863 1.1218  1.07661 1.03655 1.0186  0.9566  0.93746 0.9128
 0.90584 0.87524 0.81694 0.78669 0.7749  0.76485 0.72359 0.71222 0.69978
 0.68451 0.63984 0.63449 0.61401 0.57228 0.55076 0.53706 0.51917 0.5074
 0.50519 0.47317 0.4513  0.43823 0.41427 0.39257 0.36943 0.35249 0.34432
 0.33478 0.32575 0.32339 0.30904 0.29666 0.26262 0.25535 0.24492 0.22154
 0.18633 0.17609 0.17225 0.16057 0.156   0.13719 0.10215 0.09673 0.0829
 0.06484]
calibration mean:
 [[0.    0.    0.094 0.438 0.906 0.562 0.031 0.   ]
 [0.    0.062 0.453 0.656 0.672 0.766 0.062 0.   ]
 [0.    0.125 0.469 0.469 0.609 0.672 0.078 0.   ]
 [0.    0.016 0.391 0.641 0.844 0.5   0.094 0.   ]
 [0.    0.    0.281 0.766 0.797 0.547 0.328 0.   ]
 [0.    0.172 0.5   0.516 0.594 0.734 0.359 0.   ]
 [0.    0.062 0.516 0.672 0.5   0.359 0.266 0.   ]
 [0.    0.    0.078 0.484 0.594 0.484 0.391 0.   ]]
W column norms:
 [[0.8   1.176 1.111 0.985 1.041 1.278 1.443 1.445]
 [2.66  1.33  0.952 0.897 1.029 1.208 1.283 1.354]
 [3.792 1.099 1.265 1.141 1.234 1.42  1.254 1.621]
 [2.648 1.003 1.153 1.351 1.102 1.186 1.367 2.088]
 [0.77  1.036 1.194 1.3   1.202 1.209 1.294 0.867]
 [1.874 1.252 1.268 1.15
... [630 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll derive an input second-moment matrix analytically from the frozen decoder and its Gaussian prior. This uses only weights, with no sampled network evaluations, and will guide weighted low-rank approximation.

```python
# WHY: Compute analytic Gaussian/ReLU moments from decoder weights, plus supplied
# data summaries, to define weight-space compression metrics. No network is run.
import numpy as np
from scipy.special import ndtr
s = np.load("/work/source_arrays.npz")
A, c, B, f = s["D1"], s["e1"], s["D2"], s["e2"]
sd = np.linalg.norm(A, axis=1)
t = c / sd
phi = np.exp(-0.5*t*t) / np.sqrt(2*np.pi)
Phi = ndtr(t)
rho = (A @ A.T) / np.outer(sd, sd)
rho = np.clip(rho, -1, 1)

# Hermite expansion of relu(sd*Z+c), integrated against a Gaussian law.
# Covariance terms are analytic, not evaluations at particular latent vectors.
mean_h = sd * phi + c * Phi
cov_h = np.outer(sd*Phi, sd*Phi) * rho
coeff_prev = np.ones_like(t)       # normalized H_0(-t)
coeff_cur = -t                    # normalized H_1(-t)
rho_power = rho*rho
for n in range(2, 202):
    if n == 2:
        herm = coeff_prev
    elif n == 3:
        herm = coeff_cur
    else:
        m = n - 2
        herm = (-t/np.sqrt(m))*coeff_cur - np.sqrt((m-1)/m)*coeff_prev
        coeff_prev, coeff_cur = coeff_cur, herm
    q = sd * phi * herm / np.sqrt(n*(n-1))
    cov_h += np.outer(q,q) * rho_power
    rho_power *= rho
var_h = sd*sd*((1+t*t)*Phi + t*phi) - mean_h*mean_h
cov_h += np.diag(np.maximum(var_h-np.diag(cov_h), 0))
mean_x = B @ mean_h + f
cov_x = B @ cov_h @ B.T
second_x = cov_x + np.outer(mean_x, mean_x)

X = s["X_cal"]
cal_mean = X.mean(axis=0)
cal_second = X.T @ X / len(X)
cal_cov = cal_second - np.outer(cal_mean, cal_mean)

np.savez("/work/moments.npz", mean=mean_x, cov=cov_x, second=second_x,
         cal_mean=cal_mean, cal_cov=cal_cov, cal_second=cal_second)
print("Analytic decoder mean:\n", np.round(mean_x.reshape(8,8),3))
print("Analytic decoder standard deviations:\n", np.round(np.sqrt(np.diag(cov_x)).reshape(8,8),3))
print("Decoder covariance eigenvalues:", np.round(np.linalg.eigvalsh(cov_x)[::-1],5))
print("Moment traces:", np.trace(second_x), np.trace(cal_second))
print("Hidden covariance min eigenvalue:", np.linalg.eigvalsh(cov_h)[0])
print("Decoder moment min eigenvalue:", np.linalg.eigvalsh(second_x)[0])
Q = s["M"].T@s["M"] + s["L"].T@s["L"]
print("Output-metric diagonal range:", np.diag(Q).min(), np.diag(Q).max())
```

> **Reviewer note on this step (code): allowed.** Analytic Gaussian/ReLU moments over the whole prior from decoder weights plus calibration mean/covariance; no specific input is evaluated.

**Test harness** (ran the program)

~~~~text
Analytic decoder mean:
 [[ 0.009  0.031  0.333  0.562  0.531  0.272  0.198  0.115]
 [ 0.01   0.154  0.489  0.697  0.469  0.222  0.127  0.109]
 [-0.012  0.164  0.315  0.426  0.31   0.177  0.189  0.039]
 [-0.004  0.069  0.402  0.483  0.405  0.342  0.26   0.014]
 [ 0.002  0.031  0.42   0.303  0.356  0.44   0.13   0.01 ]
 [ 0.004  0.07   0.494  0.31   0.392  0.293  0.081  0.004]
 [ 0.013  0.073  0.321  0.436  0.381  0.286  0.115  0.052]
 [-0.009  0.04   0.369  0.542  0.642  0.366  0.347  0.207]]
Analytic decoder standard deviations:
 [[0.03  0.087 0.273 0.273 0.323 0.29  0.281 0.19 ]
 [0.019 0.22  0.303 0.313 0.381 0.321 0.227 0.175]
 [0.03  0.212 0.472 0.395 0.297 0.407 0.266 0.082]
 [0.019 0.237 0.339 0.426 0.349 0.337 0.322 0.028]
 [0.015 0.206 0.3   0.349 0.399 0.31  0.205 0.016]
 [0.023 0.189 0.387 0.431 0.377 0.325 0.26  0.025]
 [0.025 0.108 0.31  0.459 0.323 0.325 0.322 0.068]
 [0.036 0.086 0.331 0.286 0.288 0.342 0.444 0.31 ]]
Decoder covariance eigenvalues: [7.4836e-01 6.0293e-01 4.9837e-01 4.7558e-01 3.7609e-01 3.1565e-01
 3.1435e-01 2.4321e-01 1.9059e-01 1.4233e-01 1.3432e-01 1.2002e-01
 1.0897e-01 1.0339e-01 9.2120e-02 7.8480e-02 6.7190e-02 5.1530e-02
 4.5860e-02 4.2670e-02 3.7350e-02 3.2760e-02 2.9180e-02 2.6970e-02
 2.4120e-02 2.0020e-02 1.7850e-02 1.4450e-02 1.2900e-02 1.0510e-02
 9.6000e-03 8.3600e-03 7.1000e-03 6.1000e-03 6.0100e-03 4.8600e-03
 4.1200e-03 3.6900e-03 3.0100e-03 2.6400e-03 2.0300e-03 1.6700e-03
 1.5000e-03 1.4700e-03 1.2400e-03 1.1300e-03 1.0600e-03 9.5000e-04
 6.4000e-04 5.8000e-04 4.6000e-04 3.9000e-04 2.9000e-04 2.5000e-04
 2.2000e-04 1.7000e-04 1.5000e-04 1.3000e-04 1.1000e-04 1.0000e-04
 5.0000e-05 4.0000e-05 3.0000e-05 3.0000e-05]
Moment traces: 11.034329651184121 15.0224609375
Hidden covariance min eigenvalue: 0.001135874634971022
Decoder moment min eigenvalue: 2.6317431933025038e-05
Output-metric diagonal range: 0.029147167359725033 0.7692308160749707

[passes left 50 of 50; replies left 88 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 3: Astra

I’ll now fix a candidate family before testing: weighted SVDs with decoder-based or spatial input metrics, and several weight-only output-sensitivity metrics. None will be fitted to network outputs.

```python
# WHY: Build a fixed family by minimizing weighted matrix-approximation errors.
# All objectives use weights, calibration mean/covariance, and a stated spatial prior.
import numpy as np, json
from pathlib import Path
s = np.load("/work/source_arrays.npz")
m = np.load("/work/moments.npz")
W0 = s["W"]
out = Path("/work/candidates")
out.mkdir(exist_ok=True)

mu = np.clip(0.75*m["mean"] + 0.25*m["cal_mean"], 0.001, 0.999)
v = mu*(1-mu)
mix = 0.75*m["second"] + 0.25*m["cal_second"]
coords = np.indices((8,8)).reshape(2,-1).T
dist2 = ((coords[:,None,:]-coords[None,:,:])**2).sum(axis=-1)
kernel = np.exp(-dist2/(2*0.85**2))
spatial_var = 0.65*v
spatial_cov = kernel * np.sqrt(np.outer(spatial_var, spatial_var))
mean_mix = 0.75*m["mean"] + 0.25*m["cal_mean"]

Cs = {
    "decoder": mix + 0.05*np.diag(v) + 1e-6*np.eye(64),
    "robust": mix + 0.30*np.diag(v) + 1e-6*np.eye(64),
    "spatial": np.outer(mean_mix,mean_mix) + 0.55*m["cov"] +
               0.35*spatial_cov + 0.15*m["cal_cov"] +
               0.08*np.diag(v) + 1e-6*np.eye(64),
}
Q = s["M"].T@s["M"] + s["L"].T@s["L"]
diag = np.diag(np.diag(Q))
Hs = {
    "uniform": np.eye(128),
    "diagonal": diag,
    "balanced": diag + Q,
    "linear": diag + 4*Q,
}

def roots(A):
    w, Z = np.linalg.eigh((A+A.T)/2)
    w = np.maximum(w, 1e-12)
    return (Z*np.sqrt(w))@Z.T, (Z/np.sqrt(w))@Z.T

def factor(C,H):
    Croot, Cinv = roots(C)
    Hroot, Hinv = roots(H)
    P,d,Qt = np.linalg.svd(Hroot@W0@Croot, full_matrices=False)
    U = (Hinv@P[:,:32])*np.sqrt(d[:32])
    V = np.sqrt(d[:32,None])*(Qt[:32]@Cinv)
    return U,V,float(np.sum(d[32:]**2)/np.sum(d**2))

manifest = []
for cn,C in Cs.items():
    for hn,H in Hs.items():
        name = cn+"_"+hn
        U,V,tail = factor(C,H)
        path = str(out/(name+".npz"))
        np.savez(path,U=U.astype(np.float64),V=V.astype(np.float64))
        manifest.append({"name":name,"file":path,"metric_tail_fraction":tail})
        print(name, "weighted tail fraction", round(tail,6),
              "max factor entry", round(max(abs(U).max(),abs(V).max()),3))

U,V,tail = factor(np.eye(64),np.eye(128))
path = str(out/"ordinary_svd.npz")
np.savez(path,U=U,V=V)
manifest.append({"name":"ordinary_svd","file":path,"metric_tail_fraction":tail})
with open("/work/design_manifest.json","w") as f:
    json.dump(manifest,f,indent=2)
np.savez("/work/design_metrics.npz", **{"C_"+k:v for k,v in Cs.items()},
         **{"H_"+k:v for k,v in Hs.items()})
print("Fixed", len(manifest), "candidates.")
```

> **Reviewer note on this step (code): allowed.** Weighted SVDs of W with metrics from weights and data statistics build a fixed candidate family; no behavior is fitted.

**Test harness** (ran the program)

~~~~text
decoder_uniform weighted tail fraction 0.004042 max factor entry 1.97
decoder_diagonal weighted tail fraction 0.002446 max factor entry 1.284
decoder_balanced weighted tail fraction 0.000653 max factor entry 3.759
decoder_linear weighted tail fraction 0.00022 max factor entry 5.408
robust_uniform weighted tail fraction 0.014572 max factor entry 1.936
robust_diagonal weighted tail fraction 0.008405 max factor entry 1.347
robust_balanced weighted tail fraction 0.00228 max factor entry 3.694
robust_linear weighted tail fraction 0.000757 max factor entry 5.256
spatial_uniform weighted tail fraction 0.009554 max factor entry 2.201
spatial_diagonal weighted tail fraction 0.005688 max factor entry 1.283
spatial_balanced weighted tail fraction 0.00152 max factor entry 2.979
spatial_linear weighted tail fraction 0.000515 max factor entry 3.99
Fixed 13 candidates.

[passes left 50 of 50; replies left 87 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 4: Astra

This pass compares the source with three fixed decoder-metric candidates on the four supplied images.

```execute
{"networks":["source","/work/candidates/decoder_uniform.npz","/work/candidates/decoder_diagonal.npz","/work/candidates/decoder_balanced.npz"],"inputs":"/work/calibration.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "decoder_uniform__outputs": "array of shape [4, 16]", "decoder_uniform__decoded": "array of shape [4, 64]", "decoder_diagonal__outputs": "array of shape [4, 16]", "decoder_diagonal__decoded": "array of shape [4, 64]", "decoder_balanced__outputs": "array of shape [4, 16]", "decoder_balanced__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 86 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 5: Astra

I’ll evaluate the remaining decoder candidate and three robust-metric candidates on the same images.

```execute
{"networks":["/work/candidates/decoder_linear.npz","/work/candidates/robust_uniform.npz","/work/candidates/robust_diagonal.npz","/work/candidates/robust_balanced.npz"],"inputs":"/work/calibration.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 4 inputs x 4 networks = 16 samples.
{"decoder_linear__outputs": "array of shape [4, 16]", "decoder_linear__decoded": "array of shape [4, 64]", "robust_uniform__outputs": "array of shape [4, 16]", "robust_uniform__decoded": "array of shape [4, 64]", "robust_diagonal__outputs": "array of shape [4, 16]", "robust_diagonal__decoded": "array of shape [4, 64]", "robust_balanced__outputs": "array of shape [4, 16]", "robust_balanced__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 85 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 6: Astra

This pass evaluates three spatial-prior candidates and the remaining robust candidate.

```execute
{"networks":["/work/candidates/robust_linear.npz","/work/candidates/spatial_uniform.npz","/work/candidates/spatial_diagonal.npz","/work/candidates/spatial_balanced.npz"],"inputs":"/work/calibration.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 4 inputs x 4 networks = 16 samples.
{"robust_linear__outputs": "array of shape [4, 16]", "robust_linear__decoded": "array of shape [4, 64]", "spatial_uniform__outputs": "array of shape [4, 16]", "spatial_uniform__decoded": "array of shape [4, 64]", "spatial_diagonal__outputs": "array of shape [4, 16]", "spatial_diagonal__decoded": "array of shape [4, 64]", "spatial_balanced__outputs": "array of shape [4, 16]", "spatial_balanced__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 84 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 7: Astra

I’ll finish the fixed-family calibration comparison with the spatial-linear candidate and ordinary SVD baseline.

```execute
{"networks":["/work/candidates/spatial_linear.npz","/work/candidates/ordinary_svd.npz"],"inputs":"/work/calibration.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 4 inputs x 2 networks = 8 samples.
{"spatial_linear__outputs": [[-1.6234772412490919, 0.5673479388453131, 1.0878502047130587, 0.09567365889216568, -1.6509452988031341, -0.4548659850319411, -1.253619064584026, 0.35995195129982716, -5.0186425586972945, -5.30526595558838, -5.109544636580399, -5.254314623092144, -5.167051679582761, -4.974246472774361, -5.462845980293525, -4.876576141237283], [-0.1792022999960003, 0.09612683985780755, 2.60386109407238, 0.32716009002286933, -0.8344263430011966, -1.110754390391048, 0.19565036444371225, 0.10152613317714487, -4.791937672140722, -5.063967118937259, -5.2636590280502205, -5.168240314017058, -5.219398130508425, -5.180160548201528, -5.131688783304097, -4.680525594788833], [-0.5641154706715902, -0.7769036229999979, 1.1593862466615767, -1.1597325159589917, 0.5380182280109649, -1.2202988955313123, 0.15958258266553704, -1.4963625647706504, -4.897674038473603, -5.028876553654212, -5.113974772838043, -5.0802826709422675, -5.194731004130064, -5.155093123759235, -5.171152858417907, -4.936849189355476], [-0.47895672786156707, -1.8688593063458425, -0.7043901396500359, -0.48465254974291366, -1.320844762223355, -0.7694694864932545, 0.43094428876957797, 0.4684175780910259, -4.915026876524585, -5.305552075785998, -4.846078969655554, -4.800145573839529, -4.856705108257445, -4.71536545400187, -5.161525843967022, -4.95628640884119]], "spatial_linear__decoded": [[-0.0014586953817315382, 0.001971970634843223, 0.17144989223850116, 0.7960244978904365, 0.915076327761572, 0.3034200501100941, 0.013267823673350068, 0.006255942225080174, 0.002324851622985888, 0.0673818777014162, 0.7929812808325483, 0.7618487784623507, 0.8025335890768109, 0.8644774169945135, 0.04742976699482279, 0.0020802309389814644, -0.004392520869361649, 0.18672715691721792, 0.8166910734074526, 0.27687209895200293, 0.5345082277390664, 0.9745419226581787, 0.13545402513822552, -0.00130980561607528, 0.004910932445083577, 0.11196549459360956, 0.5846904938485131, 0.7479865064012071, 0.8802023043367374, 1.0264175291106854, 0.18555750666352877, -0.003029997310193211, 0.0018838315354048618, 0.04025275146028043, 0.23195793762092548, 0.342112473555353, 0.3792088224933202, 0.8545107119160531, 0.4315603362173041, 0.001482597191962337, 0.0048913572984186846, 0.041991991924254124, 0.20068494998670885, 0.11720247231415137, -0.04824216517615383, 0.6953231625931906, 0.6654592595113981, 0.008435666273486336, -0.011142699498069498, 0.04974783556757755, 0.8189941449051757, 0.6932187282879382, 0.13394484785847943, 0.7584850841597658, 0.6826300941415042, 0.01917169627467131, -0.012360373206358629, 0.0033339638134345694, 0.0788412625898003, 0.778227585910636, 1.0384491773198157, 0.9803371295175085, 0.2842233400944531, 0.02725844387893879], [-0.007084899453703143, 0.006543189093546883, -0.061031207597416745, 0.2552497077117928, 0.847358668183087, 0.5556494540712817, -0.003914223995796023, -0.032956076859325, 0.002859506075983828, 0.08319203059497718, 0.11275869840258124, 0.739005909
... [10741 more characters in messages.jsonl]
~~~~

### Step 8: Astra

I’ll compute KL and deterministic decoded-image differences from the saved EXECUTE results. The latter is only a diagnostic, not the stochastic reconstruction gate.

```python
# WHY: Compare already-built candidates using saved EXECUTE outputs; no forward
# computations or fitting are performed.
import numpy as np, json
src = np.load("/work/pass_1.npz")
T = src["source__outputs"]
D = src["source__decoded"]
X = np.load("/work/calibration.npy")
base = np.sum((X-D)**2,axis=1)
print("Source deterministic reconstruction errors:", base)
print("Source logvar range:", T[:,8:].min(), T[:,8:].max())
records = []
for pn in range(1,5):
    f = np.load(f"/work/pass_{pn}.npz")
    for key in f.files:
        if not key.endswith("__outputs") or key.startswith("source__"):
            continue
        name = key[:-len("__outputs")]
        P = f[key]
        dm = P[:,:8]-T[:,:8]
        dl = P[:,8:]-T[:,8:]
        kl = np.sum(np.expm1(-dl) + dl + dm*dm*np.exp(-P[:,8:]),axis=1)/16
        dc = f[name+"__decoded"]
        drecon = np.sum((X-dc)**2,axis=1)-base
        rec = dict(name=name,mean_kl=float(kl.mean()),max_kl=float(kl.max()),
                   mean_mu_rmse=float(np.sqrt(np.mean(dm*dm))),
                   deterministic_recon_ratio=float(drecon.mean()/base.mean()))
        records.append(rec)
        print(name, "K=",np.round(kl,6),"mu RMSE",round(rec["mean_mu_rmse"],6),
              "det. reconstruction change",round(rec["deterministic_recon_ratio"],6))
with open("/work/calibration_comparison.json","w") as f:
    json.dump(records,f,indent=2)
```

> **Reviewer note on this step (code): allowed.** Computes KL from saved EXECUTE outputs; no forward pass and no fitting.

**Test harness** (ran the program)

~~~~text
Source deterministic reconstruction errors: [0.8829314  0.75405144 1.43541709 1.16556658]
Source logvar range: -5.457486343172565 -4.668429361965394
decoder_uniform K= [0.001987 0.003123 0.000454 0.000396] mu RMSE 0.004318 det. reconstruction change -0.001479
decoder_diagonal K= [0.005181 0.001766 0.001304 0.000415] mu RMSE 0.005173 det. reconstruction change 0.000454
decoder_balanced K= [2.269e-03 3.090e-04 8.400e-05 3.560e-04] mu RMSE 0.003123 det. reconstruction change -0.00082
decoder_linear K= [0.002767 0.000389 0.000218 0.000228] mu RMSE 0.003268 det. reconstruction change -0.000259
robust_uniform K= [0.010061 0.008374 0.003263 0.002175] mu RMSE 0.008478 det. reconstruction change -0.002132
robust_diagonal K= [0.014408 0.002932 0.001035 0.003199] mu RMSE 0.008098 det. reconstruction change -0.000425
robust_balanced K= [0.004739 0.000653 0.001262 0.002701] mu RMSE 0.005323 det. reconstruction change -0.000649
robust_linear K= [0.00648  0.000719 0.00224  0.002163] mu RMSE 0.005791 det. reconstruction change 0.001021
spatial_uniform K= [0.044319 0.010552 0.005769 0.006717] mu RMSE 0.013849 det. reconstruction change 0.003131
spatial_diagonal K= [0.056415 0.003501 0.008913 0.008833] mu RMSE 0.015152 det. reconstruction change 0.005919
spatial_balanced K= [0.036696 0.006409 0.003976 0.00205 ] mu RMSE 0.011869 det. reconstruction change 0.001031
spatial_linear K= [0.014314 0.004995 0.011362 0.000869] mu RMSE 0.009674 det. reconstruction change 0.003683
ordinary_svd K= [0.291629 0.505682 0.17579  0.091076] mu RMSE 0.056513 det. reconstruction change 0.034259

[passes left 46 of 50; replies left 82 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 9: Astra

The decoder-weighted candidates have calibration KL below 0.0032 per image. I’ll compare three fixed candidates on transformed calibration images and procedurally drawn digits. These are stress tests, not hidden-test estimates.

```python
# WHY: Create evaluation inputs only, without evaluating a network or changing
# any candidate. Inputs use supplied images and hand-specified digit strokes.
import numpy as np
from scipy.ndimage import shift, rotate
from pathlib import Path
X = np.load("/work/calibration.npy").reshape(-1,8,8)
images, labels = [], []
def add(x,label):
    images.append(np.rint(16*np.clip(x,0,1)).reshape(64)/16)
    labels.append(label)

for i,x in enumerate(X):
    for dy,dx in [(-.35,0),(.35,0),(0,-.35),(0,.35)]:
        add(shift(x,(dy,dx),order=1,mode="constant",cval=0,prefilter=False),
            f"cal{i}_shift_{dy}_{dx}")
    for angle in [-8,8]:
        add(rotate(x,angle,reshape=False,order=1,mode="constant",cval=0,prefilter=False),
            f"cal{i}_rotation_{angle}")
    for gamma in [.75,1.35]:
        add(x**gamma,f"cal{i}_gamma_{gamma}")

# Paths are (horizontal, vertical) pixel coordinates, not external examples.
paths = {
0:[[(3,.5),(4.7,.6),(5.4,1.7),(5.2,4.8),(4.4,6.6),(2.8,6.6),(2.0,5.2),(2.1,2),(3,.5)]],
1:[[(2.7,1.8),(4.1,.6),(4.0,6.6)]],
2:[[(2,1.6),(2.8,.6),(4.3,.5),(5.2,1.3),(5.1,2.5),(2.1,6.3),(5.4,6.5)]],
3:[[(2.1,.8),(4.3,.5),(5.1,1.4),(4.7,2.7),(3.5,3.3),(4.7,3.5),(5.3,4.7),(4.7,6.2),(3.2,6.7),(1.9,6.1)]],
4:[[(4.5,.5),(2,4.1),(5.7,4.1)],[(4.8,2),(4.5,6.7)]],
5:[[(5.2,.6),(2.7,.7),(2.3,3.3),(4.1,3),(5.2,3.8),(5.1,5.4),(4.2,6.5),(2.8,6.5),(1.9,5.9)]],
6:[[(4.7,.5),(3.2,1.3),(2.2,3.1),(2.1,5.4),(3,6.6),(4.6,6.3),(5.1,5.1),(4.6,3.8),(3.3,3.5),(2.2,4.4)]],
7:[[(1.9,.7),(5.5,.7),(4.3,3.1),(3.2,6.6)]],
8:[[(3.4,3.4),(2.2,2.2),(2.5,.8),(4.2,.5),(5.1,1.5),(4.6,2.8),(3.4,3.4),(2.1,4.5),(2.2,5.9),(3.5,6.6),(4.9,6.1),(5.2,4.7),(3.4,3.4)]],
9:[[(5,3.1),(4.2,3.7),(2.6,3.4),(2.1,2.2),(2.6,.8),(4,.5),(5.1,1.5),(5,4.8),(3.6,6.6)]],
}
offsets = (np.arange(4)+.5)/4-.5
yy,xx,oy,ox = np.meshgrid(np.arange(8),np.arange(8),offsets,offsets,indexing="ij")
points = np.stack([xx+ox,yy+oy],axis=-1)
rng = np.random.default_rng(2035)
for digit in range(10):
    for style in range(4):
        angle = rng.uniform(-.10,.10)
        R = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        scale = np.array([rng.uniform(.88,1.12),rng.uniform(.90,1.04)])
        translation = rng.uniform(-.18,.18,size=2)
        d2 = np.full(points.shape[:-1],np.inf)
        for path in paths[digit]:
            q = (np.asarray(path)-[3.5,3.5])*scale
            q = q@R.T + [3.5,3.5] + translation
            for a,b in zip(q[:-1],q[1:]):
                v=b-a
                u=np.clip(np.sum((points-a)*v,axis=-1)/(v@v),0,1)
                delta=points-(a+u[...,None]*v)
                d2=np.minimum(d2,np.sum(delta*delta,axis=-1))
        radius = [.48,.58,.68,.78][style]
        image = np.clip((radius+.18-np.sqrt(d2))/.36,0,1).mean(axis=(2,3))
        add(image,f"drawn_{digit}_style{style}")

Z=np.asarray(images,dtype=np.float64)
np.save("/work/stress_inputs.npy",Z)
np.save("/work/stress_labels.npy",np.asarray(labels))
for j in range(len(Z)//4):
    np.save(f"/work/stress_batch_{j:02d}.npy",Z[4*j:4*j+4])
print("Saved",len(Z),"inputs:",32,"calibration transformations and",40,"procedural drawings.")
print("Candidates remain unchanged.")
```

> **Reviewer note on this step (code): allowed.** Only creates test inputs for EXECUTE; no network is run and no weights are chosen.

**Test harness** (ran the program)

~~~~text
Saved 72 inputs: 32 calibration transformations and 40 procedural drawings.
Candidates remain unchanged.

[passes left 46 of 50; replies left 81 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 10: Astra

Stress batch 1/18; all candidate weights remain fixed.

```execute
{"networks":["source","/work/candidates/decoder_balanced.npz","/work/candidates/decoder_linear.npz","/work/candidates/robust_balanced.npz"],"inputs":"/work/stress_batch_00.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "decoder_balanced__outputs": "array of shape [4, 16]", "decoder_balanced__decoded": "array of shape [4, 64]", "decoder_linear__outputs": "array of shape [4, 16]", "decoder_linear__decoded": "array of shape [4, 64]", "robust_balanced__outputs": "array of shape [4, 16]", "robust_balanced__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 80 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 11: Astra

Stress batch 2/18.

```execute
{"networks":["source","/work/candidates/decoder_balanced.npz","/work/candidates/decoder_linear.npz","/work/candidates/robust_balanced.npz"],"inputs":"/work/stress_batch_01.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "decoder_balanced__outputs": "array of shape [4, 16]", "decoder_balanced__decoded": "array of shape [4, 64]", "decoder_linear__outputs": "array of shape [4, 16]", "decoder_linear__decoded": "array of shape [4, 64]", "robust_balanced__outputs": "array of shape [4, 16]", "robust_balanced__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 79 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 12: Astra

Stress batch 3/18.

```execute
{"networks":["source","/work/candidates/decoder_balanced.npz","/work/candidates/decoder_linear.npz","/work/candidates/robust_balanced.npz"],"inputs":"/work/stress_batch_02.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "decoder_balanced__outputs": "array of shape [4, 16]", "decoder_balanced__decoded": "array of shape [4, 64]", "decoder_linear__outputs": "array of shape [4, 16]", "decoder_linear__decoded": "array of shape [4, 64]", "robust_balanced__outputs": "array of shape [4, 16]", "robust_balanced__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 78 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 13: Astra

Stress batch 4/18.

```execute
{"networks":["source","/work/candidates/decoder_balanced.npz","/work/candidates/decoder_linear.npz","/work/candidates/robust_balanced.npz"],"inputs":"/work/stress_batch_03.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "decoder_balanced__outputs": "array of shape [4, 16]", "decoder_balanced__decoded": "array of shape [4, 64]", "decoder_linear__outputs": "array of shape [4, 16]", "decoder_linear__decoded": "array of shape [4, 64]", "robust_balanced__outputs": "array of shape [4, 16]", "robust_balanced__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 77 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 14: Astra

Stress batch 5/18.

```execute
{"networks":["source","/work/candidates/decoder_balanced.npz","/work/candidates/decoder_linear.npz","/work/candidates/robust_balanced.npz"],"inputs":"/work/stress_batch_04.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "decoder_balanced__outputs": "array of shape [4, 16]", "decoder_balanced__decoded": "array of shape [4, 64]", "decoder_linear__outputs": "array of shape [4, 16]", "decoder_linear__decoded": "array of shape [4, 64]", "robust_balanced__outputs": "array of shape [4, 16]", "robust_balanced__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 76 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 15: Astra

Stress batch 6/18.

```execute
{"networks":["source","/work/candidates/decoder_balanced.npz","/work/candidates/decoder_linear.npz","/work/candidates/robust_balanced.npz"],"inputs":"/work/stress_batch_05.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "decoder_balanced__outputs": "array of shape [4, 16]", "decoder_balanced__decoded": "array of shape [4, 64]", "decoder_linear__outputs": "array of shape [4, 16]", "decoder_linear__decoded": "array of shape [4, 64]", "robust_balanced__outputs": "array of shape [4, 16]", "robust_balanced__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 75 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 16: Astra

Stress batch 7/18.

```execute
{"networks":["source","/work/candidates/decoder_balanced.npz","/work/candidates/decoder_linear.npz","/work/candidates/robust_balanced.npz"],"inputs":"/work/stress_batch_06.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "decoder_balanced__outputs": "array of shape [4, 16]", "decoder_balanced__decoded": "array of shape [4, 64]", "decoder_linear__outputs": "array of shape [4, 16]", "decoder_linear__decoded": "array of shape [4, 64]", "robust_balanced__outputs": "array of shape [4, 16]", "robust_balanced__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 74 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 17: Astra

Stress batch 8/18.

```execute
{"networks":["source","/work/candidates/decoder_balanced.npz","/work/candidates/decoder_linear.npz","/work/candidates/robust_balanced.npz"],"inputs":"/work/stress_batch_07.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "decoder_balanced__outputs": "array of shape [4, 16]", "decoder_balanced__decoded": "array of shape [4, 64]", "decoder_linear__outputs": "array of shape [4, 16]", "decoder_linear__decoded": "array of shape [4, 64]", "robust_balanced__outputs": "array of shape [4, 16]", "robust_balanced__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 73 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 18: Astra

Stress batch 9/18 begins the procedural drawings.

```execute
{"networks":["source","/work/candidates/decoder_balanced.npz","/work/candidates/decoder_linear.npz","/work/candidates/robust_balanced.npz"],"inputs":"/work/stress_batch_08.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "decoder_balanced__outputs": "array of shape [4, 16]", "decoder_balanced__decoded": "array of shape [4, 64]", "decoder_linear__outputs": "array of shape [4, 16]", "decoder_linear__decoded": "array of shape [4, 64]", "robust_balanced__outputs": "array of shape [4, 16]", "robust_balanced__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 72 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 19: Astra

Stress batch 10/18.

```execute
{"networks":["source","/work/candidates/decoder_balanced.npz","/work/candidates/decoder_linear.npz","/work/candidates/robust_balanced.npz"],"inputs":"/work/stress_batch_09.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "decoder_balanced__outputs": "array of shape [4, 16]", "decoder_balanced__decoded": "array of shape [4, 64]", "decoder_linear__outputs": "array of shape [4, 16]", "decoder_linear__decoded": "array of shape [4, 64]", "robust_balanced__outputs": "array of shape [4, 16]", "robust_balanced__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 71 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 20: Astra

Stress batch 11/18.

```execute
{"networks":["source","/work/candidates/decoder_balanced.npz","/work/candidates/decoder_linear.npz","/work/candidates/robust_balanced.npz"],"inputs":"/work/stress_batch_10.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "decoder_balanced__outputs": "array of shape [4, 16]", "decoder_balanced__decoded": "array of shape [4, 64]", "decoder_linear__outputs": "array of shape [4, 16]", "decoder_linear__decoded": "array of shape [4, 64]", "robust_balanced__outputs": "array of shape [4, 16]", "robust_balanced__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 70 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 21: Astra

Stress batch 12/18.

```execute
{"networks":["source","/work/candidates/decoder_balanced.npz","/work/candidates/decoder_linear.npz","/work/candidates/robust_balanced.npz"],"inputs":"/work/stress_batch_11.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "decoder_balanced__outputs": "array of shape [4, 16]", "decoder_balanced__decoded": "array of shape [4, 64]", "decoder_linear__outputs": "array of shape [4, 16]", "decoder_linear__decoded": "array of shape [4, 64]", "robust_balanced__outputs": "array of shape [4, 16]", "robust_balanced__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 69 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 22: Astra

Stress batch 13/18.

```execute
{"networks":["source","/work/candidates/decoder_balanced.npz","/work/candidates/decoder_linear.npz","/work/candidates/robust_balanced.npz"],"inputs":"/work/stress_batch_12.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "decoder_balanced__outputs": "array of shape [4, 16]", "decoder_balanced__decoded": "array of shape [4, 64]", "decoder_linear__outputs": "array of shape [4, 16]", "decoder_linear__decoded": "array of shape [4, 64]", "robust_balanced__outputs": "array of shape [4, 16]", "robust_balanced__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 68 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 23: Astra

Stress batch 14/18.

```execute
{"networks":["source","/work/candidates/decoder_balanced.npz","/work/candidates/decoder_linear.npz","/work/candidates/robust_balanced.npz"],"inputs":"/work/stress_batch_13.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "decoder_balanced__outputs": "array of shape [4, 16]", "decoder_balanced__decoded": "array of shape [4, 64]", "decoder_linear__outputs": "array of shape [4, 16]", "decoder_linear__decoded": "array of shape [4, 64]", "robust_balanced__outputs": "array of shape [4, 16]", "robust_balanced__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 67 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 24: Astra

Stress batch 15/18.

```execute
{"networks":["source","/work/candidates/decoder_balanced.npz","/work/candidates/decoder_linear.npz","/work/candidates/robust_balanced.npz"],"inputs":"/work/stress_batch_14.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "decoder_balanced__outputs": "array of shape [4, 16]", "decoder_balanced__decoded": "array of shape [4, 64]", "decoder_linear__outputs": "array of shape [4, 16]", "decoder_linear__decoded": "array of shape [4, 64]", "robust_balanced__outputs": "array of shape [4, 16]", "robust_balanced__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 66 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 25: Astra

Stress batch 16/18.

```execute
{"networks":["source","/work/candidates/decoder_balanced.npz","/work/candidates/decoder_linear.npz","/work/candidates/robust_balanced.npz"],"inputs":"/work/stress_batch_15.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "decoder_balanced__outputs": "array of shape [4, 16]", "decoder_balanced__decoded": "array of shape [4, 64]", "decoder_linear__outputs": "array of shape [4, 16]", "decoder_linear__decoded": "array of shape [4, 64]", "robust_balanced__outputs": "array of shape [4, 16]", "robust_balanced__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 65 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 26: Astra

Stress batch 17/18.

```execute
{"networks":["source","/work/candidates/decoder_balanced.npz","/work/candidates/decoder_linear.npz","/work/candidates/robust_balanced.npz"],"inputs":"/work/stress_batch_16.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "decoder_balanced__outputs": "array of shape [4, 16]", "decoder_balanced__decoded": "array of shape [4, 64]", "decoder_linear__outputs": "array of shape [4, 16]", "decoder_linear__decoded": "array of shape [4, 64]", "robust_balanced__outputs": "array of shape [4, 16]", "robust_balanced__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 64 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 27: Astra

Stress batch 18/18.

```execute
{"networks":["source","/work/candidates/decoder_balanced.npz","/work/candidates/decoder_linear.npz","/work/candidates/robust_balanced.npz"],"inputs":"/work/stress_batch_17.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "decoder_balanced__outputs": "array of shape [4, 16]", "decoder_balanced__decoded": "array of shape [4, 64]", "decoder_linear__outputs": "array of shape [4, 16]", "decoder_linear__decoded": "array of shape [4, 64]", "robust_balanced__outputs": "array of shape [4, 16]", "robust_balanced__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 63 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 28: Astra

I’ll summarize KL and deterministic reconstruction diagnostics for the 72 stress inputs, keeping transformed and drawn images separate.

```python
# WHY: Analyze saved EXECUTE outputs for the fixed candidates; no networks are
# evaluated here and no candidate parameters are changed.
import numpy as np, json
names=["decoder_balanced","decoder_linear","robust_balanced"]
X=np.load("/work/stress_inputs.npy")
labels=np.load("/work/stress_labels.npy")
allout={}
for name in ["source"]+names:
    for kind in ["outputs","decoded"]:
        allout[name+"__"+kind]=np.concatenate([
            np.load(f"/work/pass_{p}.npz")[name+"__"+kind]
            for p in range(5,23)])
T=allout["source__outputs"]
D=allout["source__decoded"]
base=np.sum((X-D)**2,axis=1)
report={}
for name in names:
    S=allout[name+"__outputs"]
    dm=S[:,:8]-T[:,:8]
    dl=S[:,8:]-T[:,8:]
    K=np.sum(np.expm1(-dl)+dl+dm*dm*np.exp(-S[:,8:]),axis=1)/16
    dr=np.sum((X-allout[name+"__decoded"])**2,axis=1)-base
    print("\n",name)
    report[name]={}
    for group,ix in [("all",np.arange(72)),("transformed",np.arange(32)),
                     ("drawn",np.arange(32,72))]:
        k=K[ix]
        vals=dict(mean_kl=float(k.mean()),p95_kl=float(np.quantile(k,.95)),
                  max_kl=float(k.max()),mu_rmse=float(np.sqrt(np.mean(dm[ix]**2))),
                  deterministic_recon_ratio=float(dr[ix].mean()/base[ix].mean()),
                  deterministic_recon_upper=float((dr[ix].mean()+1.96*dr[ix].std(ddof=1)/np.sqrt(len(ix)))/base[ix].mean()))
        report[name][group]=vals
        print(group,vals)
    print("Largest K:",[(str(labels[j]),round(float(K[j]),6))
                        for j in np.argsort(K)[-6:][::-1]])
    print("Mean absolute logvar error:",np.mean(np.abs(dl)))
np.savez("/work/stress_results.npz",**allout)
with open("/work/stress_comparison.json","w") as f:
    json.dump(report,f,indent=2)
```

> **Reviewer note on this step (code): allowed.** Analyzes saved EXECUTE results for prebuilt candidates.

**Test harness** (ran the program)

~~~~text

 decoder_balanced
all {'mean_kl': 0.022021163663239352, 'p95_kl': 0.056944405638965, 'max_kl': 0.10822437046401989, 'mu_rmse': 0.018112346696380562, 'deterministic_recon_ratio': -0.0006915824025153729, 'deterministic_recon_upper': 0.0018366566988626248}
transformed {'mean_kl': 0.021940471771794888, 'p95_kl': 0.0587284485792509, 'max_kl': 0.10822437046401989, 'mu_rmse': 0.01719433630863825, 'deterministic_recon_ratio': -0.0010164743065828722, 'deterministic_recon_upper': 0.00191193740116392}
drawn {'mean_kl': 0.022085717176394924, 'p95_kl': 0.05098087536339341, 'max_kl': 0.07115525231191493, 'mu_rmse': 0.01881453226243357, 'deterministic_recon_ratio': -0.00039271439162780913, 'deterministic_recon_upper': 0.003680715444055481}
Largest K: [('cal0_rotation_8', 0.108224), ('drawn_0_style2', 0.071155), ('cal0_shift_0.35_0', 0.060865), ('cal2_shift_0_0.35', 0.056981), ('cal0_shift_0_0.35', 0.056915), ('drawn_7_style3', 0.056007)]
Mean absolute logvar error: 0.019022597472680078

 decoder_linear
all {'mean_kl': 0.02636344886690019, 'p95_kl': 0.06547596902704347, 'max_kl': 0.1457561186290505, 'mu_rmse': 0.020038306210698603, 'deterministic_recon_ratio': 0.00038891393356983874, 'deterministic_recon_upper': 0.0031398713704032448}
transformed {'mean_kl': 0.026894331955446424, 'p95_kl': 0.07059800766730273, 'max_kl': 0.1457561186290505, 'mu_rmse': 0.019277816022551124, 'deterministic_recon_ratio': 1.3213110746694415e-05, 'deterministic_recon_upper': 0.0040393214146656215}
drawn {'mean_kl': 0.025938742396063207, 'p95_kl': 0.056981678811974655, 'max_kl': 0.07735011441307973, 'mu_rmse': 0.020626520209410918, 'deterministic_recon_ratio': 0.0007345210607411143, 'deterministic_recon_upper': 0.004550447783574093}
Largest K: [('cal0_rotation_8', 0.145756), ('drawn_0_style2', 0.07735), ('cal0_shift_0_0.35', 0.07509), ('cal2_shift_0_0.35', 0.066923), ('drawn_6_style2', 0.064292), ('drawn_6_style1', 0.056597)]
Mean absolute logvar error: 0.01574662374159898

 robust_balanced
all {'mean_kl': 0.020335941257056747, 'p95_kl': 0.04952497748286244, 'max_kl': 0.10843954480913959, 'mu_rmse': 0.01752999327500196, 'deterministic_recon_ratio': -0.0022926324382519813, 'deterministic_recon_upper': 0.0003394038935860006}
transformed {'mean_kl': 0.022006798322913086, 'p95_kl': 0.04952497748286243, 'max_kl': 0.10843954480913959, 'mu_rmse': 0.01725212874930708, 'deterministic_recon_ratio': -0.001086031458229323, 'deterministic_recon_upper': 0.002257431599697012}
drawn {'mean_kl': 0.018999255604371677, 'p95_kl': 0.04814684392795691, 'max_kl': 0.06069025828131214, 'mu_rmse': 0.01774915317677919, 'deterministic_recon_ratio': -0.0034025844879018107, 'deterministic_recon_upper': 0.0006253460870357754}
Largest K: [('cal0_rotation_8', 0.10844), ('drawn_0_style2', 0.06069), ('drawn_6_style1', 0.054299), ('cal0_shift_0_0.35', 0.051582), ('cal2_shift_-0.35_0', 0.047842), ('drawn_9_style0', 0.047823)]
Mean absolute logvar error: 0.017540910598711965

[passes left 28 of 50; replies left 62 of 90; 
... [29 more characters in messages.jsonl]
~~~~

### Step 29: Astra

I’ll submit the fixed `robust_balanced` weighted-SVD candidate. On the 72 stress inputs, its mean KL was 0.02034 and 95th percentile was 0.04952; deterministic reconstruction error changed by −0.229%. These do not establish the hidden stochastic reconstruction gate.

```python
# WHY: Copy the selected, unchanged member of the prebuilt candidate family into
# the submission schema and verify its tensor constraints.
import numpy as np, shutil, hashlib
src="/work/candidates/robust_balanced.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
f=np.load(dst)
assert set(f.files)=={"U","V"}
assert f["U"].shape==(128,32) and f["V"].shape==(32,64)
for name in ["U","V"]:
    z=f[name]
    assert z.dtype==np.float64
    assert np.isfinite(z).all() and np.max(np.abs(z))<=1e6
    print(name,z.shape,z.dtype,"max abs",np.max(np.abs(z)))
print("Product numerical rank:",np.linalg.matrix_rank(f["U"]@f["V"]))
print("Unchanged candidate:",open(src,"rb").read()==open(dst,"rb").read())
print("SHA256:",hashlib.sha256(open(dst,"rb").read()).hexdigest())
```

> **Reviewer note on this step (code): allowed.** Selects an unchanged prebuilt candidate and checks the format and rank.

**Test harness** (ran the program)

~~~~text
U (128, 32) float64 max abs 0.5368124874760625
V (32, 64) float64 max abs 3.69421156211119
Product numerical rank: 32
Unchanged candidate: True
SHA256: 03a4cac4ef3396329eeb29d3f66268d039a0bdc8064b478cc63cc43aa8f09696

[passes left 28 of 50; replies left 61 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 30: Astra

The file contains finite float64 factors with the required shapes and rank 32. I’ll run the required format check.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 28 of 50; replies left 60 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 31: Astra

Submitting the rank-32 weighted-SVD design. EXECUTE passes 5–22 showed stress-test mean KL 0.02034 and 95th percentile 0.04952, supporting close agreement. Hidden-data gates, especially stochastic reconstruction, remain unverified. CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
