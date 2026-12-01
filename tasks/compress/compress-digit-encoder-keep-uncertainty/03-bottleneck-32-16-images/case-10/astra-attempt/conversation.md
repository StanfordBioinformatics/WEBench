# Conversation: Compress a digit encoder and keep its uncertainty (bottleneck 32, 16 images), case 10

| | |
|---|---|
| Task | [Compress a digit encoder and keep its uncertainty](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 30 |
| Test runs used | 20 of 50 |
| Thinking time | 21 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** It built a regularized input moment from the 16 calibration images, shrunk toward a spatial Gaussian kernel ('spatial'). On the output side it used a Hadamard metric: G = M^T M + 8e^-2 L^T L multiplied entrywise by an analytic gate-coincidence kernel (arcsine/probit formula computed from W·T·W^T and W·mean + b). It then took the two-sided Cholesky-weighted SVD truncated to rank 32 and submitted this candidate after it showed the lowest measured KL on calibration and perturbed probe images.

**Rule check (followed the rules):** Candidates came from weighted SVDs using weight-derived metrics and input moments; all network outputs came from EXECUTE. The solver chose among existing candidates without fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weight spectra and calibration covariance, then construct low-rank candidates without fitting to network outputs.
```python
# WHY: Inspect supplied arrays, weight spectra, and input summary statistics without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    v = np.asarray(W[k])
    print(k, v.shape, v.dtype, "min", float(v.min()), "max", float(v.max()), "norm", float(np.linalg.norm(v)))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
w = np.asarray(W["W"])
s = np.linalg.svd(w, compute_uv=False)
print("W singular values:", s)
x = np.asarray(W["X_cal"])
mean = x.mean(axis=0)
second = x.T @ x / len(x)
print("Input mean image:\n", mean.reshape(8,8))
print("Second-moment eigenvalues:", np.linalg.eigvalsh(second)[::-1])
print("Bias:", np.asarray(W["b"]))
print("M singular values:", np.linalg.svd(W["M"], compute_uv=False))
print("L singular values:", np.linalg.svd(W["L"], compute_uv=False))
```


I’ll inspect the weight spectra and calibration covariance without running the network.

```python
# WHY: Inspect weights and input summary statistics to guide an analytic low-rank construction.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    v = np.asarray(W[k])
    print(k, v.shape, v.dtype, "min", float(v.min()), "max", float(v.max()), "norm", float(np.linalg.norm(v)))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
s = np.linalg.svd(W["W"], compute_uv=False)
print("W singular values:", s)
x = np.asarray(W["X_cal"])
print("Input mean image:\n", x.mean(axis=0).reshape(8,8))
print("Second-moment eigenvalues:", np.linalg.eigvalsh(x.T @ x / len(x))[::-1])
print("Bias:", np.asarray(W["b"]))
print("M singular values:", np.linalg.svd(W["M"], compute_uv=False))
print("L singular values:", np.linalg.svd(W["L"], compute_uv=False))
```

> **Reviewer note on this step (code): allowed.** Weight spectra and input moment statistics only; the harness did not run these two blocks.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weights and calibration summary statistics first.

```python
# WHY: Inspect weight spectra and input summary statistics without running the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    v = np.asarray(W[k])
    print(k, v.shape, v.dtype, "min", float(v.min()), "max", float(v.max()), "norm", float(np.linalg.norm(v)))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
s = np.linalg.svd(W["W"], compute_uv=False)
print("W singular values:", s)
x = np.asarray(W["X_cal"])
print("Input mean image:\n", x.mean(axis=0).reshape(8,8))
print("Second-moment eigenvalues:", np.linalg.eigvalsh(x.T @ x / len(x))[::-1])
print("Bias:", np.asarray(W["b"]))
print("M singular values:", np.linalg.svd(W["M"], compute_uv=False))
print("L singular values:", np.linalg.svd(W["L"], compute_uv=False))
```

> **Reviewer note on this step (code): allowed.** Weight decompositions and summary statistics of supplied data, with no forward pass.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'b', 'M', 'a', 'L', 'd', 'D1', 'e1', 'D2', 'e2', 'X_cal']
W (128, 64) float64 min -0.9730707406997681 max 0.8307297229766846 norm 10.944564240297433
b (128,) float64 min -0.14421796798706055 max 0.2836403250694275 norm 0.9584660033103151
M (8, 128) float64 min -0.5455165505409241 max 0.5892772078514099 norm 3.978401023079263
a (8,) float64 min -0.0793621689081192 max 0.07314609736204147 norm 0.14495560233810942
L (8, 128) float64 min -0.2336876392364502 max 0.09312018752098083 norm 1.8693926034334398
d (8,) float64 min -0.08827366679906845 max 0.05804593861103058 norm 0.17390160800320476
D1 (128, 8) float64 min -0.759048581123352 max 0.7587719559669495 norm 8.208363228253207
e1 (128,) float64 min -0.5659481287002563 max 0.40409067273139954 norm 2.5880971175923055
D2 (64, 128) float64 min -0.5417085886001587 max 0.634170651435852 norm 7.409920514721322
e2 (64,) float64 min -0.12040404230356216 max 0.11680682748556137 norm 0.4022074387460556
X_cal (16, 64) float64 min 0.0 max 1.0 norm 15.515868892846447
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
Input mean image:
 [[0.         0.0390625  0.41796875 0.83203125 0.6953125  0.32421875
  0.04296875 0.        ]
 [0.         0.12890625 0.76171875 0.70703125 0.65234375 0.55859375
  0.05078125 0.        ]
 [0.         0.20703125 0.69921875 0.3125     0.5703125  0.5546875
  0.09375    0.        ]
 [0.00390625 0.16796875 0.5234375  0.53515625 0.7109375  0.57421875
  0.14453125 0.        ]
 [0.         0.09765625 0.37109375 0.59765625 0.6484375  0.578125
  0.17578125 0.        ]
 [0.         0.05859375 0.2734375  0.36328125 0.41015625 0.56640625
  0.2265625  0.        ]
 [0.         0.046875   0.4296875  0.3984375  0.59765625 0.6875
  0.2421875  0.        ]
 [0.         0.0390625  0.47265625 0.89453125 0.77734375 0.34765625
  0.0546875  0.        ]]
Second-moment eigenvalues: [ 1.11172134e+01  1.06738481e+00  6.60454090e-01  4.66393269e-01
  3.62499615e-01  2.85662268e-01  2.37605409e-01  2.00439596e-01
  1.83833054e-01  1.13307343e-01  1.07470322e-01  7.82125494e-02
  5.87052976e-02  4.37602859e-02  3.62233927e-02  2.72220409e-02
  1.93723081e-15  1.53370992e-15  9.47725733e-16  8.92297929e-16
  8.73130505e-16  6.89445984e-16  6.50229390e-16  4.93609659e-16
  4.62193242e-16  3.52369424e-16  3.06854933e-16  2.14
... [2456 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll construct fixed analytic candidates using regularized input covariance and downstream weight geometry. The metrics use only weights and summary statistics—not per-image activations or output targets.

```python
# WHY: Construct rank-32 candidates by two-sided weighted SVD, using fixed weight/moment-based metrics.
import numpy as np
from scipy.special import ndtr
from pathlib import Path

s = np.load("/work/source_arrays.npz")
w, b, M, L = (s[k] for k in ("W", "b", "M", "L"))
x = s["X_cal"]
n = len(x)
m = x.mean(axis=0)
xc = x - m
cov = xc.T @ xc / (n - 1)
v = np.diag(cov).copy()
# Small spatial variance smoothing avoids assuming unseen border pixels are identically zero.
grid = np.arange(64).reshape(8, 8)
smooth = np.zeros(64)
for i in range(64):
    r, c = divmod(i, 8)
    nb = [grid[rr, cc] for rr, cc in ((r-1,c),(r+1,c),(r,c-1),(r,c+1))
          if 0 <= rr < 8 and 0 <= cc < 8]
    smooth[i] = np.mean(v[nb])
vreg = 0.95*v + 0.05*smooth + 1e-5
T = 0.5*cov + 0.5*np.diag(vreg)
C = T + np.outer(m, m)

coords = np.array([divmod(i, 8) for i in range(64)])
dist2 = ((coords[:, None] - coords[None, :])**2).sum(axis=2)
spatial = np.exp(-dist2 / (2*0.7**2))
Tsp = 0.5*cov + 0.5*np.sqrt(vreg[:,None]*vreg[None,:])*spatial
Csp = Tsp + np.outer(m, m)

G = M.T @ M + (8*np.exp(-2))*L.T @ L
dg = np.diag(G)

def geometry(var):
    S = w @ var @ w.T
    sd = np.sqrt(np.maximum(np.diag(S), 1e-12))
    corr = np.clip(S / np.outer(sd, sd), -1, 1)
    signcorr = (2/np.pi)*np.arcsin(corr)
    # This is a parameter-derived weighting, not an evaluation of ReLU at an input.
    p = ndtr((w @ m + b) / sd)
    amp = np.sqrt(p*(1-p))
    Kbiased = np.outer(p,p) + np.outer(amp,amp)*signcorr
    Kindep = np.outer(p,p) + np.diag(p*(1-p))
    Kzero = 0.25*(np.ones((128,128)) + signcorr)
    return p, Kzero, Kindep, Kbiased

p, Kzero, Kindep, Kbiased = geometry(T)
psp, _, _, Ksp = geometry(Tsp)

# A decoder-weight metric, derived from the standard-normal latent prior and frozen weights.
D1, D2, e1 = s["D1"], s["D2"], s["e1"]
dcov = D1 @ D1.T
ds = np.sqrt(np.diag(dcov))
dr = np.clip(dcov / np.outer(ds,ds), -1, 1)
dp = ndtr(e1/ds)
da = np.sqrt(dp*(1-dp))
dk = np.outer(dp,dp) + np.outer(da,da)*(2/np.pi)*np.arcsin(dr)
J = D1.T @ ((D2.T@D2)*dk) @ D1
J /= np.trace(J)/8
Gdec = M.T @ (0.5*np.eye(8)+0.5*J) @ M + (8*np.exp(-2))*L.T @ L

designs = [
    ("plain", np.eye(128), np.eye(64)),
    ("input", np.eye(128), C),
    ("salience", np.diag(dg), C),
    ("coherent", 0.25*(G+np.diag(dg)), C),
    ("angle", G*Kzero, C),
    ("biased_independent", G*Kindep, C),
    ("biased_angle", G*Kbiased, C),
    ("spatial", G*Ksp, Csp),
    ("decoder", Gdec*Kbiased, C),
]
paths = []
metrics = {}
for name, A, right in designs:
    # A small fixed ridge stabilizes the coordinate transform.
    A = (A+A.T)/2
    A += np.eye(128)*max(np.trace(A)/128, 1e-12)*1e-3
    ca = np.linalg.cholesky(A)
    cc = np.linalg.cholesky(right)
    P, sv, Qh = np.linalg.svd(ca.T @ w @ cc, full_matrices=False)
    U = np.linalg.solve(ca.T, P[:,:32]*np.sqrt(sv[:32]))
    V = np.linalg.solve(cc.T, (np.sqrt(sv[:32])[:,None]*Qh[:32]).T).T
    U, V = np.asarray(U, dtype=np.float64), np.asarray(V, dtype=np.float64)
    path = f"/work/candidate_{name}.npz"
    np.savez(path, U=U, V=V)
    paths.append(path)
    E = U@V-w
    err = float(np.trace(A @ E @ right @ E.T))
    momenterr = float(np.trace(E @ C @ E.T))
    metrics[name] = (err, momenterr)
    print(name, "metric residual", err, "input-moment residual", momenterr,
          "max factor", max(abs(U).max(),abs(V).max()))
np.save("/work/cal_inputs.npy", x)
np.savez("/work/design_moments.npz", mean=m, cov=cov, C=C, Csp=Csp, p=p, J=J)
Path("/work/candidate_paths.txt").write_text("\n".join(paths))
print("Parameter-derived row-weight quantiles:", np.quantile(p,[0,.1,.25,.5,.75,.9,1]))
print("Decoder metric eigenvalues:", np.linalg.eigvalsh(J))
```

> **Reviewer note on this step (code): allowed.** Weighted SVD candidates built from weight-derived metrics and input mean/covariance; no per-input activations and no fitting to behavior.

**Test harness** (ran the program)

~~~~text
plain metric residual 13.969264570602268 input-moment residual 1.9372051528802614 max factor 1.3040257145788763
input metric residual 0.17307388615543504 input-moment residual 0.1729009851702648 max factor 1.5370946638879348
salience metric residual 0.019857356424992336 input-moment residual 0.20509345235145807 max factor 1.038239329396381
coherent metric residual 0.005857351661310467 input-moment residual 0.214916133755975 max factor 1.0802469479800951
angle metric residual 0.00522927669267613 input-moment residual 0.2202039980088637 max factor 1.2007778244262004
biased_independent metric residual 0.002644055030743213 input-moment residual 0.27118909893558196 max factor 1.9243129663295548
biased_angle metric residual 0.00231042003606476 input-moment residual 0.2744893425213028 max factor 1.928640450636451
spatial metric residual 0.0014688265167137463 input-moment residual 0.3314818915061666 max factor 1.7652908698831609
decoder metric residual 0.0022109225497225363 input-moment residual 0.2752896232269423 max factor 1.5600143542221003
Parameter-derived row-weight quantiles: [4.29858144e-04 2.43688574e-01 6.17449554e-01 8.97654817e-01
 9.92785785e-01 9.99274096e-01 9.99999986e-01]
Decoder metric eigenvalues: [0.50568515 0.63770128 0.66905683 0.7240852  0.86193158 1.04187234
 1.08962282 2.47004481]

[passes left 50 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

The factors are built. I’ll now measure the source on the 16 calibration images.

```execute
{"networks":["source"],"inputs":"/work/cal_inputs.npy","return":["outputs","hidden","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__hidden": "array of shape [16, 128]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 86 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 5: Astra

I’ll measure the biased-angle candidate, whose compression metric accounts for row correlations and input moments.

```execute
{"networks":["/work/candidate_biased_angle.npz"],"inputs":"/work/cal_inputs.npy","return":["outputs","hidden","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"candidate_biased_angle__outputs": "array of shape [16, 16]", "candidate_biased_angle__hidden": "array of shape [16, 128]", "candidate_biased_angle__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 85 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 6: Astra

I’ll measure the spatial-covariance candidate next.

```execute
{"networks":["/work/candidate_spatial.npz"],"inputs":"/work/cal_inputs.npy","return":["outputs","hidden","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"candidate_spatial__outputs": "array of shape [16, 16]", "candidate_spatial__hidden": "array of shape [16, 128]", "candidate_spatial__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 84 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 7: Astra

I’ll measure the candidate that also incorporates frozen-decoder weight geometry.

```execute
{"networks":["/work/candidate_decoder.npz"],"inputs":"/work/cal_inputs.npy","return":["outputs","hidden","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"candidate_decoder__outputs": "array of shape [16, 16]", "candidate_decoder__hidden": "array of shape [16, 128]", "candidate_decoder__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 83 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 8: Astra

I’ll compare the recorded outputs. The decoded-image calculation measures only \(g(\mu)\), not the grading rule’s stochastic reconstruction loss.

```python
# WHY: Analyze EXECUTE results for existing candidates; do not evaluate any network in Python.
import numpy as np
s = np.load("/work/source_arrays.npz")
x = s["X_cal"]
def recorded(path):
    f = np.load(path)
    print(path, f.files)
    return {k.split("__")[-1]: f[k] for k in f.files}
t = recorded("/work/pass_1.npz")
mu, ell = t["outputs"][:,:8], t["outputs"][:,8:]
print("Source logvar quantiles:", np.quantile(ell,[0,.1,.5,.9,1]))
print("Source mean-decoded MSE sum:", np.mean(np.sum((t["decoded"]-x)**2,axis=1)))
for no,name in [(2,"biased_angle"),(3,"spatial"),(4,"decoder")]:
    a = recorded(f"/work/pass_{no}.npz")
    mup, lp = a["outputs"][:,:8], a["outputs"][:,8:]
    K = np.sum(np.exp(ell-lp)+(mup-mu)**2*np.exp(-lp)-1+lp-ell,axis=1)/16
    rt = np.sum((t["decoded"]-x)**2,axis=1)
    rs = np.sum((a["decoded"]-x)**2,axis=1)
    print(name, "K mean/max", K.mean(), K.max(), "K values", K)
    print("mean/logvar RMS errors", np.sqrt(np.mean((mup-mu)**2)), np.sqrt(np.mean((lp-ell)**2)))
    print("mean-decoded loss relative change", (rs-rt).mean()/rt.mean(),
          "decoded discrepancy", np.mean(np.sum((a["decoded"]-t["decoded"])**2,axis=1)))
```

> **Reviewer note on this step (code): allowed.** Computes metrics only from saved EXECUTE outputs.

**Test harness** (ran the program)

~~~~text
/work/pass_1.npz ['source__outputs', 'source__hidden', 'source__decoded']
Source logvar quantiles: [-5.75164257 -5.52830702 -5.11998027 -4.79983977 -4.59855253]
Source mean-decoded MSE sum: 1.0847971098500855
/work/pass_2.npz ['candidate_biased_angle__outputs', 'candidate_biased_angle__hidden', 'candidate_biased_angle__decoded']
biased_angle K mean/max 0.002814304842096188 0.007669981683865068 K values [0.00766998 0.00349479 0.00028058 0.00156382 0.00308635 0.00114172
 0.00222212 0.00112604 0.00344979 0.00074606 0.00433645 0.00246479
 0.00412703 0.00229845 0.00556446 0.00145645]
mean/logvar RMS errors 0.005624633719462122 0.004822639455078709
mean-decoded loss relative change -0.00031394117359211685 decoded discrepancy 0.00022898996444061193
/work/pass_3.npz ['candidate_spatial__outputs', 'candidate_spatial__hidden', 'candidate_spatial__decoded']
spatial K mean/max 0.002020916609518947 0.00539469911905599 K values [0.00305873 0.00085403 0.00044205 0.00208739 0.0053947  0.00102883
 0.00142046 0.00015979 0.00257932 0.00060646 0.00474567 0.00274817
 0.00194415 0.0008244  0.00295485 0.00148566]
mean/logvar RMS errors 0.004744356610725537 0.003801327925661091
mean-decoded loss relative change 5.2248795005355044e-05 decoded discrepancy 0.0001808226996448077
/work/pass_4.npz ['candidate_decoder__outputs', 'candidate_decoder__hidden', 'candidate_decoder__decoded']
decoder K mean/max 0.0029360411310257253 0.008569427111875472 K values [0.00856943 0.00350122 0.00026365 0.0016271  0.00295947 0.00117721
 0.00217366 0.00119349 0.00343048 0.00073124 0.00455386 0.00237811
 0.00417861 0.0023737  0.00631512 0.00155029]
mean/logvar RMS errors 0.005762856537702966 0.004729719534941415
mean-decoded loss relative change -0.00039730717489298064 decoded discrepancy 0.00023554923416096893

[passes left 46 of 50; replies left 82 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 9: Astra

I’ll measure the independent-row weighting candidate for comparison with the correlation-aware versions.

```execute
{"networks":["/work/candidate_biased_independent.npz"],"inputs":"/work/cal_inputs.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"candidate_biased_independent__outputs": "array of shape [16, 16]", "candidate_biased_independent__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 81 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 10: Astra

I’ll measure the zero-offset angle-metric candidate.

```execute
{"networks":["/work/candidate_angle.npz"],"inputs":"/work/cal_inputs.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"candidate_angle__outputs": "array of shape [16, 16]", "candidate_angle__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 80 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 11: Astra

I’ll also measure the simpler coherent-head metric.

```execute
{"networks":["/work/candidate_coherent.npz"],"inputs":"/work/cal_inputs.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"candidate_coherent__outputs": "array of shape [16, 16]", "candidate_coherent__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 79 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 12: Astra

I’ll create fixed image-space perturbations to test robustness beyond the calibration span. No candidate weights will be changed using these results.

```python
# WHY: Generate diagnostic inputs (not network activations), and compare already-recorded candidate outputs.
import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter, maximum_filter, minimum_filter
s = np.load("/work/source_arrays.npz")
x = s["X_cal"]
rng = np.random.default_rng(90210)
center = np.array([3.5, 3.5])
for name, deg, shift, scale in [("gentle", 8, .25, .08), ("affine", 15, .45, .15)]:
    rows = []
    for image in x.reshape(-1,8,8):
        theta = np.deg2rad(rng.uniform(-deg,deg))
        z = rng.uniform(1-scale,1+scale)
        F = z*np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        inv = np.linalg.inv(F)
        translation = rng.uniform(-shift, shift, 2)
        offset = center - inv@(center+translation)
        out = affine_transform(image, inv, offset=offset, output_shape=(8,8),
                               order=1, mode="constant", cval=0, prefilter=False)
        rows.append(np.clip(out,0,1).reshape(-1))
    np.save(f"/work/probe_{name}.npy", np.array(rows))
rows=[]
for i,image in enumerate(x.reshape(-1,8,8)):
    if i%2:
        other=maximum_filter(image,size=2,mode="constant",cval=0)
    else:
        other=minimum_filter(image,size=2,mode="constant",cval=0)
    out=.8*image+.2*other
    noise=gaussian_filter(rng.normal(0,.06,(8,8)),sigma=.55)
    out=np.clip(out+noise*np.sqrt(np.maximum(out,0)),0,1)
    rows.append(out.reshape(-1))
np.save("/work/probe_stroke.npy",np.array(rows))

def rec(no):
    f=np.load(f"/work/pass_{no}.npz")
    return {k.split("__")[-1]:f[k] for k in f.files}
t=rec(1)
mu,l=t["outputs"][:,:8],t["outputs"][:,8:]
rt=np.sum((t["decoded"]-x)**2,axis=1)
for no,name in [(2,"biased_angle"),(3,"spatial"),(4,"decoder"),
                (5,"biased_independent"),(6,"angle"),(7,"coherent")]:
    c=rec(no); mp,lp=c["outputs"][:,:8],c["outputs"][:,8:]
    K=np.sum(np.exp(l-lp)+(mp-mu)**2*np.exp(-lp)-1+lp-l,axis=1)/16
    rp=np.sum((c["decoded"]-x)**2,axis=1)
    print(name, "K mean/max:",K.mean(),K.max(),
          "relative mean-decoded loss:",(rp-rt).mean()/rt.mean())
print("Saved three fixed sets of 16 diagnostic inputs.")
```

> **Reviewer note on this step (code): allowed.** Generates input images for EXECUTE and analyzes recorded passes; no network evaluation in code.

**Test harness** (ran the program)

~~~~text
biased_angle K mean/max: 0.002814304842096188 0.007669981683865068 relative mean-decoded loss: -0.00031394117359211685
spatial K mean/max: 0.002020916609518947 0.00539469911905599 relative mean-decoded loss: 5.2248795005355044e-05
decoder K mean/max: 0.0029360411310257253 0.008569427111875472 relative mean-decoded loss: -0.00039730717489298064
biased_independent K mean/max: 0.003243306154251193 0.006085536579932438 relative mean-decoded loss: -0.0009088227446439791
angle K mean/max: 0.00517123810930023 0.022488041068197462 relative mean-decoded loss: -0.0007560605834649203
coherent K mean/max: 0.006361581030350998 0.026133008846652983 relative mean-decoded loss: -0.0004606954917248051
Saved three fixed sets of 16 diagnostic inputs.

[passes left 43 of 50; replies left 78 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 13: Astra

I’ll record the source on the gentle geometric perturbations.

```execute
{"networks":["source"],"inputs":"/work/probe_gentle.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 77 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 14: Astra

I’ll test the biased-angle candidate on the same perturbations.

```execute
{"networks":["/work/candidate_biased_angle.npz"],"inputs":"/work/probe_gentle.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"candidate_biased_angle__outputs": "array of shape [16, 16]", "candidate_biased_angle__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 76 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 15: Astra

I’ll test the spatial candidate on the gentle perturbations.

```execute
{"networks":["/work/candidate_spatial.npz"],"inputs":"/work/probe_gentle.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"candidate_spatial__outputs": "array of shape [16, 16]", "candidate_spatial__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 75 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 16: Astra

I’ll test the decoder-aware candidate on the gentle perturbations.

```execute
{"networks":["/work/candidate_decoder.npz"],"inputs":"/work/probe_gentle.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"candidate_decoder__outputs": "array of shape [16, 16]", "candidate_decoder__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 74 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 17: Astra

I’ll test the independent-row candidate on the gentle perturbations.

```execute
{"networks":["/work/candidate_biased_independent.npz"],"inputs":"/work/probe_gentle.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"candidate_biased_independent__outputs": "array of shape [16, 16]", "candidate_biased_independent__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 73 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 18: Astra

I’ll test the zero-offset angle candidate on the gentle perturbations.

```execute
{"networks":["/work/candidate_angle.npz"],"inputs":"/work/probe_gentle.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"candidate_angle__outputs": "array of shape [16, 16]", "candidate_angle__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 72 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 19: Astra

I’ll complete this comparison with the coherent-head candidate.

```execute
{"networks":["/work/candidate_coherent.npz"],"inputs":"/work/probe_gentle.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"candidate_coherent__outputs": "array of shape [16, 16]", "candidate_coherent__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 71 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 20: Astra

I’ll summarize the gentle-perturbation measurements.

```python
# WHY: Compare existing candidates using saved EXECUTE outputs, without evaluating or modifying a network.
import numpy as np
def rec(no):
    f=np.load(f"/work/pass_{no}.npz")
    return {k.split("__")[-1]:f[k] for k in f.files}
x=np.load("/work/probe_gentle.npy")
t=rec(8); mu,l=t["outputs"][:,:8],t["outputs"][:,8:]
rt=np.sum((t["decoded"]-x)**2,axis=1)
for no,name in [(9,"biased_angle"),(10,"spatial"),(11,"decoder"),
                (12,"biased_independent"),(13,"angle"),(14,"coherent")]:
    c=rec(no); mp,lp=c["outputs"][:,:8],c["outputs"][:,8:]
    K=np.sum(np.exp(l-lp)+(mp-mu)**2*np.exp(-lp)-1+lp-l,axis=1)/16
    rp=np.sum((c["decoded"]-x)**2,axis=1)
    print(name,"K mean/max",K.mean(),K.max(),
          "relative mean-decoded loss",(rp-rt).mean()/rt.mean(),
          "mu RMS",np.sqrt(np.mean((mp-mu)**2)))
    print("K:",K)
```

> **Reviewer note on this step (code): allowed.** Compares existing candidates using saved EXECUTE outputs.

**Test harness** (ran the program)

~~~~text
biased_angle K mean/max 0.02448617689191554 0.07558707681029109 relative mean-decoded loss -0.003950447602397801 mu RMS 0.01860068578770351
K: [0.03019884 0.02859939 0.00898466 0.02756426 0.02378723 0.02023033
 0.05505431 0.00382515 0.00926645 0.02875732 0.07558708 0.02215234
 0.03383195 0.00447297 0.00696032 0.01250624]
spatial K mean/max 0.01475271744509302 0.027412625215268105 relative mean-decoded loss -0.0023555887426198823 mu RMS 0.015128125413645282
K: [0.0268327  0.01311065 0.0052715  0.02741263 0.02276554 0.01974957
 0.02112687 0.00437727 0.00520188 0.02056497 0.02217589 0.00868933
 0.02032278 0.00167845 0.00782841 0.00893505]
decoder K mean/max 0.024538808758599748 0.07753979266712308 relative mean-decoded loss -0.004245504002307079 mu RMS 0.018723132679963395
K: [0.03026074 0.02630621 0.00873244 0.02763268 0.02355858 0.02144668
 0.05559095 0.00406496 0.01009842 0.02905925 0.07753979 0.02314163
 0.0323521  0.00475424 0.00596979 0.01211247]
biased_independent K mean/max 0.025516183905277868 0.0706977480441896 relative mean-decoded loss -0.0036447723034849383 mu RMS 0.0190665285324913
K: [0.02809759 0.0245096  0.01384983 0.0329465  0.02895565 0.01881045
 0.05098227 0.00287491 0.00692281 0.03678438 0.07069775 0.02194413
 0.02759912 0.00411173 0.02531931 0.01385292]
angle K mean/max 0.04125979057489625 0.1306348880831109 relative mean-decoded loss -0.0010166857786578455 mu RMS 0.026193998028035195
K: [0.09297506 0.13063489 0.00408503 0.01870685 0.03239057 0.02914664
 0.03513342 0.01029014 0.01325457 0.08677603 0.08952189 0.0341196
 0.03083618 0.01420619 0.01418752 0.02389206]
coherent K mean/max 0.041261636829911505 0.11200696684855183 relative mean-decoded loss -0.00027273848500530097 mu RMS 0.02496090984078611
K: [0.09017952 0.11200697 0.00904127 0.02076697 0.03044988 0.046458
 0.03137811 0.01226624 0.01572161 0.08228562 0.09332927 0.02821714
 0.03100694 0.00614186 0.02376915 0.02716764]

[passes left 36 of 50; replies left 70 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 21: Astra

I’ll record the source on the stronger affine perturbations.

```execute
{"networks":["source"],"inputs":"/work/probe_affine.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 69 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 22: Astra

I’ll test the spatial candidate on the stronger affine perturbations.

```execute
{"networks":["/work/candidate_spatial.npz"],"inputs":"/work/probe_affine.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"candidate_spatial__outputs": "array of shape [16, 16]", "candidate_spatial__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 68 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 23: Astra

I’ll compare the biased-angle candidate on the same inputs.

```execute
{"networks":["/work/candidate_biased_angle.npz"],"inputs":"/work/probe_affine.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"candidate_biased_angle__outputs": "array of shape [16, 16]", "candidate_biased_angle__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 67 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 24: Astra

I’ll record the source on the stroke-width perturbations.

```execute
{"networks":["source"],"inputs":"/work/probe_stroke.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 66 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 25: Astra

I’ll test the spatial candidate on the stroke-width perturbations.

```execute
{"networks":["/work/candidate_spatial.npz"],"inputs":"/work/probe_stroke.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"candidate_spatial__outputs": "array of shape [16, 16]", "candidate_spatial__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 65 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 26: Astra

I’ll compare the biased-angle candidate on the stroke-width perturbations.

```execute
{"networks":["/work/candidate_biased_angle.npz"],"inputs":"/work/probe_stroke.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"candidate_biased_angle__outputs": "array of shape [16, 16]", "candidate_biased_angle__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 64 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 27: Astra

I’ll summarize these measurements and retain the per-input diagnostics.

```python
# WHY: Summarize saved source/candidate measurements; this does not run or fit a network.
import numpy as np
def rec(no):
    f=np.load(f"/work/pass_{no}.npz")
    return {k.split("__")[-1]:f[k] for k in f.files}
out={}
sets=[
    ("cal", "/work/cal_inputs.npy",1,[(3,"spatial"),(2,"biased_angle")]),
    ("gentle","/work/probe_gentle.npy",8,[(10,"spatial"),(9,"biased_angle")]),
    ("affine","/work/probe_affine.npy",15,[(16,"spatial"),(17,"biased_angle")]),
    ("stroke","/work/probe_stroke.npy",18,[(19,"spatial"),(20,"biased_angle")]),
]
for label,path,tn,cands in sets:
    x=np.load(path); t=rec(tn)
    mu,l=t["outputs"][:,:8],t["outputs"][:,8:]
    rt=np.sum((t["decoded"]-x)**2,axis=1)
    for cn,name in cands:
        c=rec(cn); mp,lp=c["outputs"][:,:8],c["outputs"][:,8:]
        K=np.sum(np.exp(l-lp)+(mp-mu)**2*np.exp(-lp)-1+lp-l,axis=1)/16
        rp=np.sum((c["decoded"]-x)**2,axis=1)
        out[f"{label}_{name}_K"]=K
        out[f"{label}_{name}_delta"]=rp-rt
        out[f"{label}_Rmean"]=rt
        print(label,name,"K mean / p95 / max:",K.mean(),np.quantile(K,.95),K.max(),
              "relative deterministic recon change:",(rp-rt).mean()/rt.mean())
        if label in ("affine","stroke"):
            print("K:",K)
np.savez("/work/comparison_diagnostics.npz",**out)
```

> **Reviewer note on this step (code): allowed.** Summarizes saved pass results only.

**Test harness** (ran the program)

~~~~text
cal spatial K mean / p95 / max: 0.002020916609518947 0.004907928471565889 0.00539469911905599 relative deterministic recon change: 5.2248795005355044e-05
cal biased_angle K mean / p95 / max: 0.002814304842096188 0.006090837396746887 0.007669981683865068 relative deterministic recon change: -0.00031394117359211685
gentle spatial K mean / p95 / max: 0.01475271744509302 0.026977679175387043 0.027412625215268105 relative deterministic recon change: -0.0023555887426198823
gentle biased_angle K mean / p95 / max: 0.02448617689191554 0.06018750253453202 0.07558707681029109 relative deterministic recon change: -0.003950447602397801
affine spatial K mean / p95 / max: 0.0349095735700542 0.08144184983559047 0.1119504624895542 relative deterministic recon change: -0.0016941673649735697
K: [0.04336052 0.06667694 0.01705645 0.03684374 0.00259818 0.07127231
 0.01319163 0.02350947 0.03033819 0.11195046 0.0594171  0.03929167
 0.00443198 0.02017547 0.014659   0.00378007]
affine biased_angle K mean / p95 / max: 0.05768949379311152 0.16364981866937692 0.17565494282543162 relative deterministic recon change: -3.579959016386015e-05
K: [0.10190062 0.17565494 0.0259791  0.07856867 0.00418503 0.09150518
 0.00747733 0.02654345 0.0417226  0.15964811 0.07547372 0.0631184
 0.01446519 0.0235094  0.03047865 0.00280152]
stroke spatial K mean / p95 / max: 0.004953975737381249 0.015510752309666823 0.017859089584622956 relative deterministic recon change: -0.0027831285774310233
K: [0.0016066  0.00248287 0.00025187 0.01785909 0.0016992  0.00776969
 0.00097659 0.00085337 0.00060839 0.00826    0.00290836 0.01053923
 0.00141925 0.01472797 0.00115293 0.00614822]
stroke biased_angle K mean / p95 / max: 0.008109954671661014 0.025160423716317257 0.026387834744940164 relative deterministic recon change: -0.0027222804258099976
K: [5.15960171e-03 1.28902895e-02 3.61136344e-05 2.47512867e-02
 1.20338313e-03 1.89752985e-02 1.22235313e-03 2.83408621e-03
 6.46299700e-04 1.32948672e-02 2.42060312e-03 9.41633858e-03
 4.13538651e-03 2.63878347e-02 2.01463285e-03 4.37089945e-03]

[passes left 30 of 50; replies left 63 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 28: Astra

The spatial-covariance candidate was the strongest of the measured designs. I’ll submit it unchanged; its observed KL errors were small, but the hidden stochastic reconstruction gate remains unverified.

```python
# WHY: Finalize the already-built spatial candidate without fitting or changing its weights.
import numpy as np
import shutil
shutil.copyfile("/work/candidate_spatial.npz", "/work/answer.npz")
f = np.load("/work/answer.npz")
assert set(f.files) == {"U","V"}
assert f["U"].shape == (128,32) and f["V"].shape == (32,64)
for k in ("U","V"):
    assert f[k].dtype == np.float64
    assert np.isfinite(f[k]).all()
    assert np.abs(f[k]).max() <= 1e6
    print(k, f[k].shape, f[k].dtype, "max magnitude", np.abs(f[k]).max())
print("Numerical product rank:", np.linalg.matrix_rank(f["U"] @ f["V"]))
print("Final file: /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Selects an already-built candidate unchanged and checks its format.

**Test harness** (ran the program)

~~~~text
U (128, 32) float64 max magnitude 0.6196999013089797
V (32, 64) float64 max magnitude 1.7652908698831609
Numerical product rank: 32
Final file: /work/answer.npz

[passes left 30 of 50; replies left 62 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 29: Astra

I’ll check the final submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 30 of 50; replies left 61 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 30: Astra

Submitting rank-32 factors from spatial-covariance/head-weighted SVD. CHECK passed.

Passes 1/3 measured calibration mean KL \(0.00202\). Perturbation comparisons (8/10, 15/16, 18/19) had maximum KL \(0.112\), supporting preservation. Hidden-test confidence intervals and stochastic reconstruction deterioration remain unverified.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
