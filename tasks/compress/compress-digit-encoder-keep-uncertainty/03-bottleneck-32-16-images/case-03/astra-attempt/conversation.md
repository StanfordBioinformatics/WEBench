# Conversation: Compress a digit encoder and keep its uncertainty (bottleneck 32, 16 images), case 03

| | |
|---|---|
| Task | [Compress a digit encoder and keep its uncertainty](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 61 |
| Test runs used | 50 of 50 |
| Thinking time | 32 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver built an input metric C = 0.5·(calibration covariance averaged over 9 sub-pixel shifts, plus mean shift terms) + 0.25·D2 D2^T + 0.25·(a Gaussian spatial-kernel covariance), each scaled to the calibration trace. It built an output metric G = diag(M^T M + L^T L) + (M^T M + L^T L) and ran a two-sided weighted SVD of G^{1/2} W C^{1/2}: one rank is reserved so the calibration mean W·mean is kept exactly, and the remaining 31 ranks come from the residual's SVD. It built 18 such candidates (6 input metrics × 3 coupling values), compared them with EXECUTE on the 16 calibration images and on four synthetic transformed copies, and submitted aug_r1 unchanged.

**Rule check (followed the rules):** Candidates were built by weighted low-rank SVD from weights and input summary statistics, then compared only through EXECUTE results. The selected candidate was submitted unchanged; there was no fitting and no execution outside EXECUTE.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weight geometry and calibration mean/covariance, then construct weight-based low-rank candidates. Any network evaluations will use EXECUTE only.

```python
# WHY: Inspect available arrays, weight spectra, and permitted input summary statistics without running the network.
import numpy as np
from pathlib import Path
print("W container:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    arrays = {k: np.asarray(W[k]) for k in W.keys()}
else:
    raise RuntimeError("Expected named arrays in W")
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **arrays)
for k, v in arrays.items():
    print(k, v.shape, "range", (v.min(), v.max()), "norm", np.linalg.norm(v))
for k in ["W", "M", "L", "D1", "D2"]:
    s = np.linalg.svd(arrays[k], compute_uv=False)
    print(k, "singular values:", np.round(s, 5))
x = arrays["X_cal"]
mean = x.mean(axis=0)
cov = (x-mean).T @ (x-mean) / len(x)
second = x.T @ x / len(x)
np.savez("/work/input_summary.npz", mean=mean, cov=cov, second=second)
print("Input mean:\n", mean.reshape(8,8))
print("Input RMS:\n", np.sqrt(np.diag(second)).reshape(8,8))
print("Covariance eigenvalues:", np.linalg.eigvalsh(cov)[::-1])
np.save("/work/cal.npy", x)
```


I’ll inspect the weights and calibration mean/covariance without running the network.

```python
# WHY: Inspect weight geometry and permitted input summary statistics.
import numpy as np
from pathlib import Path
print("W container:", type(W))
print("keys:", list(W.keys()))
arrays = {k: np.asarray(W[k]) for k in W.keys()}
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **arrays)
for k, v in arrays.items():
    print(k, v.shape, "range", (v.min(), v.max()), "norm", np.linalg.norm(v))
for k in ["W", "M", "L", "D1", "D2"]:
    print(k, "singular values:", np.round(np.linalg.svd(arrays[k], compute_uv=False), 5))
x = arrays["X_cal"]
mean = x.mean(axis=0)
cov = (x-mean).T @ (x-mean) / len(x)
second = x.T @ x / len(x)
np.savez("/work/input_summary.npz", mean=mean, cov=cov, second=second)
print("Input mean:\n", mean.reshape(8,8))
print("Input RMS:\n", np.sqrt(np.diag(second)).reshape(8,8))
print("Covariance eigenvalues:", np.linalg.eigvalsh(cov)[::-1])
np.save("/work/cal.npy", x)
```

> **Reviewer note on this step (code): allowed.** Not run because the reply held two blocks; its content is only weight spectra and input mean and covariance.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weights and calibration mean/covariance without running the network.

```python
# WHY: Inspect weight geometry and permitted input summary statistics.
import numpy as np
from pathlib import Path
print("W container:", type(W))
print("keys:", list(W.keys()))
arrays = {k: np.asarray(W[k]) for k in W.keys()}
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **arrays)
for k, v in arrays.items():
    print(k, v.shape, "range", (v.min(), v.max()), "norm", np.linalg.norm(v))
for k in ["W", "M", "L", "D1", "D2"]:
    print(k, "singular values:", np.round(np.linalg.svd(arrays[k], compute_uv=False), 5))
x = arrays["X_cal"]
mean = x.mean(axis=0)
cov = (x-mean).T @ (x-mean) / len(x)
second = x.T @ x / len(x)
np.savez("/work/input_summary.npz", mean=mean, cov=cov, second=second)
print("Input mean:\n", mean.reshape(8,8))
print("Input RMS:\n", np.sqrt(np.diag(second)).reshape(8,8))
print("Covariance eigenvalues:", np.linalg.eigvalsh(cov)[::-1])
np.save("/work/cal.npy", x)
```

> **Reviewer note on this step (code): allowed.** Weight SVDs and summary statistics of the supplied inputs; no forward pass.

**Test harness** (ran the program)

~~~~text
W container: <class 'dict'>
keys: ['W', 'b', 'M', 'a', 'L', 'd', 'D1', 'e1', 'D2', 'e2', 'X_cal']
W (128, 64) range (np.float64(-0.9094019532203674), np.float64(0.7355955839157104)) norm 11.270185662972638
b (128,) range (np.float64(-0.17362751066684723), np.float64(0.28295987844467163)) norm 1.0476843344983466
M (8, 128) range (np.float64(-0.7188673615455627), np.float64(0.6423315405845642)) norm 4.181721356976823
a (8,) range (np.float64(-0.06422005593776703), np.float64(0.0632065013051033)) norm 0.13078553620805203
L (8, 128) range (np.float64(-0.24083805084228516), np.float64(0.1113681048154831)) norm 1.938809617930861
d (8,) range (np.float64(-0.07003403455018997), np.float64(0.06314567476511002)) norm 0.12970698369808822
D1 (128, 8) range (np.float64(-1.0262700319290161), np.float64(0.608988881111145)) norm 7.837622267607948
e1 (128,) range (np.float64(-0.4769124984741211), np.float64(0.3847639262676239)) norm 2.5418273536168856
D2 (64, 128) range (np.float64(-0.548378586769104), np.float64(0.6137616038322449)) norm 6.69835723507834
e2 (64,) range (np.float64(-0.1303432285785675), np.float64(0.09917153418064117)) norm 0.3850365448356053
X_cal (16, 64) range (np.float64(0.0), np.float64(1.0)) norm 15.489033418841862
W singular values: [4.02621 3.44253 2.97397 2.79002 2.54325 2.34191 2.16669 2.084   2.01153
 1.89378 1.85274 1.80306 1.72338 1.70697 1.56699 1.50572 1.49    1.42826
 1.38194 1.37325 1.31861 1.30359 1.22782 1.18674 1.15696 1.13162 1.08788
 1.05322 1.01961 1.00161 0.97018 0.95097 0.93747 0.91722 0.8811  0.85905
 0.84292 0.81689 0.78382 0.77496 0.76089 0.73371 0.71711 0.70648 0.70003
 0.65623 0.64262 0.61335 0.60482 0.59595 0.57261 0.57093 0.54468 0.52392
 0.5036  0.48121 0.45072 0.41734 0.41312 0.37322 0.35544 0.34261 0.3089
 0.28087]
M singular values: [1.80719 1.71171 1.55049 1.52136 1.41917 1.32166 1.22387 1.14616]
L singular values: [1.1921  0.67238 0.62425 0.60578 0.57277 0.54004 0.5104  0.49892]
D1 singular values: [3.45998 3.04912 2.86678 2.72385 2.62773 2.57385 2.396   2.29159]
D2 singular values: [2.05336 1.90188 1.87212 1.75302 1.60155 1.52632 1.42675 1.27919 1.25855
 1.21655 1.16387 1.09243 1.05571 1.03393 0.9729  0.9389  0.91692 0.89295
 0.86346 0.8301  0.7844  0.77299 0.73402 0.72102 0.70063 0.69135 0.67327
 0.63851 0.62755 0.61139 0.59138 0.58576 0.5812  0.55304 0.52331 0.52188
 0.48051 0.45918 0.45598 0.43939 0.43575 0.40274 0.39552 0.37453 0.35031
 0.3412  0.30968 0.29014 0.2713  0.26664 0.25474 0.2461  0.21286 0.1987
 0.19194 0.18209 0.15474 0.14581 0.13299 0.11794 0.1043  0.09737 0.0772
 0.05827]
Input mean:
 [[0.         0.0234375  0.36328125 0.76953125 0.828125   0.41796875
  0.109375   0.        ]
 [0.         0.15234375 0.8203125  0.77734375 0.59765625 0.44140625
  0.10546875 0.        ]
 [0.         0.2421875  0.734375   0.4765625  0.29296875 0.34375
  0.171875   0.        ]
 [0.         0.19921875 0.6015625  0.50390625 0.49609375 0.32421875
  0.140625   0.        ]
 [0.         0.15625    0.35546875 0.425781
... [2223 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll compare input-covariance choices and downstream weight sensitivities. The candidates will use weighted matrix approximation—not activation or output targets.

```python
# WHY: Examine weight-only covariance and sensitivity proxies before fixing candidate designs.
import numpy as np
s = np.load("/work/source_arrays.npz")
t = np.load("/work/input_summary.npz")
w,m,l,d1,d2 = (s[k] for k in ["W","M","L","D1","D2"])
print("Decoder row norms:\n", np.linalg.norm(d2, axis=1).reshape(8,8).round(3))
print("Encoder column norms:\n", np.linalg.norm(w, axis=0).reshape(8,8).round(3))
print("M row norms:", np.linalg.norm(m,axis=1))
print("L row norms:", np.linalg.norm(l,axis=1))
print("Hidden outgoing squared norms quantiles:",
      np.quantile(np.sum(m*m,axis=0)+np.sum(l*l,axis=0), [0,.1,.25,.5,.75,.9,1]))
print("Bias quantiles:", np.quantile(s["b"], [0,.1,.25,.5,.75,.9,1]))
cdec = d2 @ d2.T
ctan = d2 @ (d1 @ d1.T + np.diag(np.sum(d1*d1,axis=1))) @ d2.T
for name,c in [("decoder",cdec),("decoder-products",ctan)]:
    ev = np.linalg.eigvalsh(c)[::-1]
    print(name, "trace",np.trace(c), "fraction in 16/24/32/40",
          [ev[:r].sum()/ev.sum() for r in [16,24,32,40]])
    print(name, "normalized diagonal:\n",
          (np.diag(c)*np.trace(t["cov"])/np.trace(c)).reshape(8,8).round(3))
```

> **Reviewer note on this step (code): allowed.** Weight-only products, norms and eigenvalues.

**Test harness** (ran the program)

~~~~text
Decoder row norms:
 [[0.171 0.366 0.844 0.707 1.19  1.187 0.857 0.455]
 [0.232 0.795 0.914 0.998 1.243 0.936 0.881 0.415]
 [0.155 0.925 0.893 0.934 1.024 1.001 0.761 0.295]
 [0.22  0.78  0.921 1.095 1.098 1.094 0.876 0.193]
 [0.208 0.769 1.161 0.998 0.997 1.031 0.823 0.173]
 [0.245 0.823 0.89  1.16  1.265 1.142 0.79  0.213]
 [0.2   0.553 0.957 1.176 1.096 1.063 0.743 0.396]
 [0.179 0.384 0.741 0.861 1.098 0.926 0.939 0.611]]
Encoder column norms:
 [[0.837 1.383 1.173 0.976 1.003 1.065 1.474 1.532]
 [2.353 1.213 0.977 0.916 1.177 1.152 1.196 1.681]
 [3.594 1.28  1.281 1.186 1.268 1.168 1.439 1.975]
 [2.385 1.106 1.149 1.268 1.117 1.186 1.358 0.785]
 [0.793 1.31  1.221 1.289 1.347 1.188 1.305 0.829]
 [1.723 1.49  1.362 1.316 1.231 1.094 1.323 2.312]
 [2.06  1.345 1.166 1.003 1.163 1.477 1.467 1.381]
 [0.799 1.38  1.161 1.009 1.088 1.152 1.394 1.752]]
M row norms: [1.4573411  1.50377116 1.44369525 1.23527749 1.38051312 1.5914184
 1.5300892  1.64677087]
L row norms: [0.68851256 0.70357785 0.70798374 0.69893667 0.70058851 0.63737067
 0.69868157 0.64415555]
Hidden outgoing squared norms quantiles: [0.02835646 0.04586988 0.05934264 0.10571704 0.20811726 0.38576302
 1.14554574]
Bias quantiles: [-0.17362751 -0.10315148 -0.05735654  0.01685095  0.08142168  0.11460837
  0.28295988]
decoder trace 44.867989648726336 fraction in 16/24/32/40 [np.float64(0.7266084938619696), np.float64(0.8457176119134897), np.float64(0.9190509840291557), np.float64(0.9643518818872189)]
decoder normalized diagonal:
 [[0.003 0.014 0.073 0.051 0.145 0.144 0.075 0.021]
 [0.005 0.065 0.085 0.102 0.158 0.09  0.079 0.018]
 [0.002 0.088 0.082 0.089 0.107 0.103 0.059 0.009]
 [0.005 0.062 0.087 0.123 0.123 0.123 0.079 0.004]
 [0.004 0.061 0.138 0.102 0.102 0.109 0.069 0.003]
 [0.006 0.069 0.081 0.138 0.164 0.133 0.064 0.005]
 [0.004 0.031 0.094 0.142 0.123 0.116 0.056 0.016]
 [0.003 0.015 0.056 0.076 0.123 0.088 0.09  0.038]]
decoder-products trace 39.97665509175507 fraction in 16/24/32/40 [np.float64(0.799708119074614), np.float64(0.9047876059205451), np.float64(0.9577350726065081), np.float64(0.983740232759356)]
decoder-products normalized diagonal:
 [[0.001 0.008 0.079 0.048 0.139 0.133 0.085 0.029]
 [0.002 0.051 0.065 0.085 0.151 0.171 0.078 0.018]
 [0.001 0.068 0.122 0.097 0.093 0.13  0.056 0.004]
 [0.002 0.062 0.081 0.135 0.119 0.12  0.095 0.001]
 [0.002 0.058 0.092 0.137 0.094 0.089 0.055 0.001]
 [0.003 0.069 0.091 0.188 0.179 0.123 0.055 0.002]
 [0.001 0.02  0.097 0.146 0.111 0.104 0.056 0.011]
 [0.001 0.01  0.073 0.063 0.1   0.082 0.112 0.036]]

[passes left 50 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

I’ll build a fixed suite of 18 candidates. Each preserves the calibration mean exactly and minimizes a weighted rank-32 matrix error, using six input-covariance proxies and three downstream weight metrics.

```python
# WHY: Construct all candidates from weights and input summaries, before any behavioral measurements.
import numpy as np, json
from pathlib import Path
s = np.load("/work/source_arrays.npz")
t = np.load("/work/input_summary.npz")
w,m,l,d1,d2 = (s[k] for k in ["W","M","L","D1","D2"])
mean,cov = t["mean"],t["cov"]
trace = np.trace(cov)
def normalize(c):
    return c * trace / np.trace(c)
cdec = normalize(d2 @ d2.T)
ctan = normalize(d2 @ (d1 @ d1.T + np.diag(np.sum(d1*d1,axis=1))) @ d2.T)
coords = np.array([(i,j) for i in range(8) for j in range(8)])
delta = coords[:,None,:] - coords[None,:,:]
kernel = np.exp(-0.5*((delta[:,:,0]/1.0)**2 + (delta[:,:,1]/0.75)**2))
var = 0.65*np.diag(cov) + 0.35*np.diag(cdec)
clocal = normalize(np.sqrt(var[:,None]*var[None,:]) * kernel)

def shift(dy,dx):
    a = np.zeros((64,64))
    for i in range(8):
        for j in range(8):
            yy,xx = i-dy,j-dx
            y0,x0 = int(np.floor(yy)),int(np.floor(xx))
            for y in [y0,y0+1]:
                for x in [x0,x0+1]:
                    if 0 <= y < 8 and 0 <= x < 8:
                        a[8*i+j,8*y+x] += max(0,1-abs(y-yy))*max(0,1-abs(x-xx))
    # Do not invent substantial activity in the consistently empty left border.
    a[np.arange(0,64,8),:] = 0
    return a
caug = np.zeros((64,64))
for dy in [-0.35,0,0.35]:
    for dx in [-0.25,0,0.25]:
        q = shift(dy,dx)
        dm = q@mean-mean
        caug += (q@cov@q.T + np.outer(dm,dm))/9
caug = normalize(caug)
covariances = {
    "dec": cdec,
    "tan": .75*ctan+.25*cdec,
    "hybrid": .35*cov+.65*cdec,
    "mixed": .35*cov+.45*cdec+.20*clocal,
    "aug": .50*caug+.25*cdec+.25*clocal,
    "local": .25*cov+.75*clocal,
}
g = m.T@m + l.T@l
gd = np.diag(np.diag(g))
def roots(a):
    ev,q = np.linalg.eigh((a+a.T)/2)
    ev = np.maximum(ev, max(ev.max()*1e-12,1e-15))
    return (q*np.sqrt(ev))@q.T, (q/np.sqrt(ev))@q.T
manifest=[]
for cname,c in covariances.items():
    c = c + 1e-5*trace/64*np.eye(64)
    cr,ci = roots(c)
    for rho in [0,1,4]:
        hr,hi = roots(gd+rho*g)
        a = hr@w@cr
        y = hr@w@mean
        q = y/np.linalg.norm(y)
        row = q@a
        residual = a-np.outer(q,row)
        u,sv,vt = np.linalg.svd(residual,full_matrices=False)
        uu = np.column_stack([q,u[:,:31]*np.sqrt(sv[:31])])
        vv = np.vstack([row,np.sqrt(sv[:31,None])*vt[:31]])
        U,V = hi@uu, vv@ci
        # Balance each factor pair without changing its product.
        balance = np.sqrt(np.linalg.norm(V,axis=1)/np.linalg.norm(U,axis=0))
        U *= balance[None,:]
        V /= balance[:,None]
        name=f"{cname}_r{rho}"
        path=f"/work/{name}.npz"
        np.savez(path,U=U.astype(np.float64),V=V.astype(np.float64))
        err=w-U@V
        meanerr=np.linalg.norm(err@mean)
        obj=np.linalg.norm(hr@err@cr)**2
        print(name,"mean-preservation error",f"{meanerr:.3g}",
              "weighted error",f"{obj:.5g}","factor max",max(abs(U).max(),abs(V).max()))
        manifest.append({"name":name,"path":path,"covariance":cname,"rho":rho})
with open("/work/candidates.json","w") as f: json.dump(manifest,f)
np.savez("/work/covariance_proxies.npz",**covariances)
# Fixed evaluation inputs; these are not used to fit any candidate.
x=s["X_cal"]
shifted=np.empty_like(x)
for i in range(16):
    dy = [-.35,.35,0,0][i%4]
    dx = [0,0,-.25,.25][i%4]
    shifted[i]=np.clip(shift(dy,dx)@x[i],0,1)
np.save("/work/cal_shifted.npy",shifted)
# Further, fixed small pixel perturbations for a final robustness comparison.
rng=np.random.default_rng(202601)
noise=rng.normal(size=x.shape)*0.055
noise[:,np.arange(0,64,8)]=0
perturbed=np.clip(x+noise,0,1)
np.save("/work/cal_perturbed.npy",perturbed)
```

> **Reviewer note on this step (code): allowed.** Weighted rank-32 SVD of W using weight-derived metrics and input covariance proxies; no network output and no behavior targets; the input sets it builds are only saved for EXECUTE.

**Test harness** (ran the program)

~~~~text
dec_r0 mean-preservation error 1.27e-14 weighted error 0.033662 factor max 1.0176112559416075
dec_r1 mean-preservation error 2.23e-14 weighted error 0.041212 factor max 1.2362999711148464
dec_r4 mean-preservation error 2.75e-14 weighted error 0.046295 factor max 1.3204376804854636
tan_r0 mean-preservation error 1.57e-14 weighted error 0.021755 factor max 0.9645249045374698
tan_r1 mean-preservation error 2.48e-14 weighted error 0.02676 factor max 1.4710943886647287
tan_r4 mean-preservation error 3.07e-14 weighted error 0.030699 factor max 1.6065913674751966
hybrid_r0 mean-preservation error 1.57e-14 weighted error 0.025612 factor max 0.8461197390531734
hybrid_r1 mean-preservation error 2.62e-14 weighted error 0.031519 factor max 1.4150166735173775
hybrid_r4 mean-preservation error 2.97e-14 weighted error 0.035434 factor max 1.4528089076448862
mixed_r0 mean-preservation error 1.19e-14 weighted error 0.025056 factor max 0.8082688149837605
mixed_r1 mean-preservation error 2.11e-14 weighted error 0.030404 factor max 1.483218897549512
mixed_r4 mean-preservation error 2.97e-14 weighted error 0.034528 factor max 1.3204376804854612
aug_r0 mean-preservation error 1.68e-14 weighted error 0.019647 factor max 0.7608913010257615
aug_r1 mean-preservation error 2.67e-14 weighted error 0.023913 factor max 1.2835046935352914
aug_r4 mean-preservation error 2.85e-14 weighted error 0.027164 factor max 1.6668061912088905
local_r0 mean-preservation error 1.42e-14 weighted error 0.014922 factor max 0.8011237806927209
local_r1 mean-preservation error 2.3e-14 weighted error 0.018372 factor max 1.2362999711148523
local_r4 mean-preservation error 2.89e-14 weighted error 0.021218 factor max 1.5250583376233686

[passes left 50 of 50; replies left 86 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 5: Astra

I’ll measure the source on the 16 supplied calibration images.

```execute
{"networks":["source"],"inputs":"/work/cal.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__mean": "array of shape [16, 8]", "source__logvar": "array of shape [16, 8]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 6: Astra

I’ll evaluate the first decoder-covariance candidate.

```execute
{"networks":["/work/dec_r0.npz"],"inputs":"/work/cal.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"dec_r0__mean": "array of shape [16, 8]", "dec_r0__logvar": "array of shape [16, 8]", "dec_r0__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 84 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 7: Astra

Next is the decoder-covariance candidate with moderate downstream coupling.

```execute
{"networks":["/work/dec_r1.npz"],"inputs":"/work/cal.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"dec_r1__mean": "array of shape [16, 8]", "dec_r1__logvar": "array of shape [16, 8]", "dec_r1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 83 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 8: Astra

Next is the stronger downstream-coupling variant.

```execute
{"networks":["/work/dec_r4.npz"],"inputs":"/work/cal.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"dec_r4__mean": "array of shape [16, 8]", "dec_r4__logvar": "array of shape [16, 8]", "dec_r4__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 82 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 9: Astra

I’ll evaluate the decoder-product covariance variants next.

```execute
{"networks":["/work/tan_r0.npz"],"inputs":"/work/cal.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"tan_r0__mean": "array of shape [16, 8]", "tan_r0__logvar": "array of shape [16, 8]", "tan_r0__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 81 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 10: Astra

This measures its moderate-coupling variant.

```execute
{"networks":["/work/tan_r1.npz"],"inputs":"/work/cal.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"tan_r1__mean": "array of shape [16, 8]", "tan_r1__logvar": "array of shape [16, 8]", "tan_r1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 80 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 11: Astra

This measures its stronger-coupling variant.

```execute
{"networks":["/work/tan_r4.npz"],"inputs":"/work/cal.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"tan_r4__mean": "array of shape [16, 8]", "tan_r4__logvar": "array of shape [16, 8]", "tan_r4__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 79 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 12: Astra

I’ll now measure the hybrid calibration/decoder covariance variants.

```execute
{"networks":["/work/hybrid_r0.npz"],"inputs":"/work/cal.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"hybrid_r0__mean": "array of shape [16, 8]", "hybrid_r0__logvar": "array of shape [16, 8]", "hybrid_r0__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 78 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 13: Astra

This evaluates the moderate-coupling hybrid.

```execute
{"networks":["/work/hybrid_r1.npz"],"inputs":"/work/cal.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"hybrid_r1__mean": "array of shape [16, 8]", "hybrid_r1__logvar": "array of shape [16, 8]", "hybrid_r1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 77 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 14: Astra

This evaluates the stronger-coupling hybrid.

```execute
{"networks":["/work/hybrid_r4.npz"],"inputs":"/work/cal.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"hybrid_r4__mean": "array of shape [16, 8]", "hybrid_r4__logvar": "array of shape [16, 8]", "hybrid_r4__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 76 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 15: Astra

Next is the mixed covariance, which also includes local pixel correlations.

```execute
{"networks":["/work/mixed_r0.npz"],"inputs":"/work/cal.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"mixed_r0__mean": "array of shape [16, 8]", "mixed_r0__logvar": "array of shape [16, 8]", "mixed_r0__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 75 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 16: Astra

This measures the moderate-coupling mixed candidate.

```execute
{"networks":["/work/mixed_r1.npz"],"inputs":"/work/cal.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"mixed_r1__mean": "array of shape [16, 8]", "mixed_r1__logvar": "array of shape [16, 8]", "mixed_r1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 74 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 17: Astra

This measures the stronger-coupling mixed candidate.

```execute
{"networks":["/work/mixed_r4.npz"],"inputs":"/work/cal.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"mixed_r4__mean": "array of shape [16, 8]", "mixed_r4__logvar": "array of shape [16, 8]", "mixed_r4__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 73 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 18: Astra

I’ll measure the summary-augmentation covariance candidates next.

```execute
{"networks":["/work/aug_r0.npz"],"inputs":"/work/cal.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"aug_r0__mean": "array of shape [16, 8]", "aug_r0__logvar": "array of shape [16, 8]", "aug_r0__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 72 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 19: Astra

This evaluates the moderate-coupling augmentation candidate.

```execute
{"networks":["/work/aug_r1.npz"],"inputs":"/work/cal.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"aug_r1__mean": "array of shape [16, 8]", "aug_r1__logvar": "array of shape [16, 8]", "aug_r1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 71 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 20: Astra

This evaluates the stronger-coupling augmentation candidate.

```execute
{"networks":["/work/aug_r4.npz"],"inputs":"/work/cal.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"aug_r4__mean": "array of shape [16, 8]", "aug_r4__logvar": "array of shape [16, 8]", "aug_r4__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 70 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 21: Astra

The last covariance family emphasizes local image correlations.

```execute
{"networks":["/work/local_r0.npz"],"inputs":"/work/cal.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"local_r0__mean": "array of shape [16, 8]", "local_r0__logvar": "array of shape [16, 8]", "local_r0__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 69 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 22: Astra

This measures its moderate-coupling variant.

```execute
{"networks":["/work/local_r1.npz"],"inputs":"/work/cal.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"local_r1__mean": "array of shape [16, 8]", "local_r1__logvar": "array of shape [16, 8]", "local_r1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 68 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 23: Astra

This completes calibration evaluation of the fixed candidate suite.

```execute
{"networks":["/work/local_r4.npz"],"inputs":"/work/cal.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"local_r4__mean": "array of shape [16, 8]", "local_r4__logvar": "array of shape [16, 8]", "local_r4__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 67 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 24: Astra

I’ll compare the saved EXECUTE outputs. The decoded-mean reconstruction comparison is only a diagnostic, not the stochastic reconstruction gate.

```python
# WHY: Compare already-built candidates using EXECUTE results, without changing or fitting weights.
import numpy as np, json
source=np.load("/work/pass_1.npz")
mu=source["source__mean"]
lv=source["source__logvar"]
dec=source["source__decoded"]
x=np.load("/work/cal.npy")
base=np.sum((x-dec)**2,axis=1)
print("Source logvar quantiles:",np.quantile(lv,[0,.1,.5,.9,1]))
print("Source mean decoded reconstruction MSE-sum:",base.mean())
manifest=json.load(open("/work/candidates.json"))
records=[]
for p,entry in enumerate(manifest,2):
    name=entry["name"]
    f=np.load(f"/work/pass_{p}.npz")
    ms=f[name+"__mean"]; ls=f[name+"__logvar"]; ds=f[name+"__decoded"]
    kl=np.sum(np.exp(lv-ls)+(ms-mu)**2*np.exp(-ls)-1+ls-lv,axis=1)/16
    delta=np.sum((x-ds)**2,axis=1)-base
    r={"name":name,"pass":p,"mean_K":float(kl.mean()),"max_K":float(kl.max()),
       "q95_K":float(np.quantile(kl,.95)),
       "mean_upper":float(kl.mean()+1.96*kl.std(ddof=1)/4),
       "decoded_relative_change":float(delta.mean()/base.mean()),
       "decoded_upper":float((delta.mean()+1.96*delta.std(ddof=1)/4)/base.mean())}
    records.append(r)
print("name          meanK    upperK    maxK      decoded-change  decoded-upper")
for r in records:
    print(f'{r["name"]:12s} {r["mean_K"]:.6f} {r["mean_upper"]:.6f} {r["max_K"]:.6f} '
          f'{r["decoded_relative_change"]:+.5f} {r["decoded_upper"]:+.5f}')
json.dump(records,open("/work/cal_comparison.json","w"))
```

> **Reviewer note on this step (code): allowed.** Analyzes saved EXECUTE results of prebuilt candidates.

**Test harness** (ran the program)

~~~~text
Source logvar quantiles: [-5.68238531 -5.44175353 -5.16561636 -4.86342514 -4.44102073]
Source mean decoded reconstruction MSE-sum: 0.7838438657287545
name          meanK    upperK    maxK      decoded-change  decoded-upper
dec_r0       0.225291 0.291712 0.533599 +0.02451 +0.04828
dec_r1       0.065325 0.085468 0.187938 +0.00559 +0.01460
dec_r4       0.077410 0.096551 0.186893 +0.00367 +0.01365
tan_r0       0.112161 0.145072 0.275573 +0.01031 +0.02566
tan_r1       0.040741 0.055522 0.119942 +0.00711 +0.01357
tan_r4       0.049635 0.065739 0.128042 +0.00477 +0.01249
hybrid_r0    0.029993 0.040700 0.098225 +0.00585 +0.01549
hybrid_r1    0.011980 0.015953 0.030929 +0.00085 +0.00578
hybrid_r4    0.015226 0.020103 0.041806 +0.00196 +0.00823
mixed_r0     0.024311 0.030421 0.049970 +0.00480 +0.01317
mixed_r1     0.009915 0.013638 0.029696 +0.00057 +0.00485
mixed_r4     0.013795 0.018996 0.046490 +0.00160 +0.00672
aug_r0       0.026026 0.033696 0.060218 +0.00016 +0.00873
aug_r1       0.011716 0.015812 0.031272 +0.00001 +0.00376
aug_r4       0.015107 0.021469 0.056128 -0.00099 +0.00252
local_r0     0.026693 0.034125 0.053988 +0.00141 +0.00834
local_r1     0.011948 0.017308 0.044346 +0.00093 +0.00512
local_r4     0.013557 0.019164 0.038910 +0.00217 +0.00566

[passes left 31 of 50; replies left 66 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 25: Astra

Several candidates have low calibration KL. I’ll now test the prebuilt suite on the fixed small image shifts to check robustness beyond the original inputs.

```execute
{"networks":["source"],"inputs":"/work/cal_shifted.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__mean": "array of shape [16, 8]", "source__logvar": "array of shape [16, 8]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 65 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 26: Astra

I’ll retain the decoder-only moderate-coupling candidate as a reference.

```execute
{"networks":["/work/dec_r1.npz"],"inputs":"/work/cal_shifted.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"dec_r1__mean": "array of shape [16, 8]", "dec_r1__logvar": "array of shape [16, 8]", "dec_r1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 64 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 27: Astra

Next is the decoder-product moderate-coupling candidate.

```execute
{"networks":["/work/tan_r1.npz"],"inputs":"/work/cal_shifted.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"tan_r1__mean": "array of shape [16, 8]", "tan_r1__logvar": "array of shape [16, 8]", "tan_r1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 63 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 28: Astra

I’ll compare its stronger-coupling counterpart.

```execute
{"networks":["/work/tan_r4.npz"],"inputs":"/work/cal_shifted.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"tan_r4__mean": "array of shape [16, 8]", "tan_r4__logvar": "array of shape [16, 8]", "tan_r4__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 62 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 29: Astra

This measures the hybrid candidate on the same shifted images.

```execute
{"networks":["/work/hybrid_r1.npz"],"inputs":"/work/cal_shifted.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"hybrid_r1__mean": "array of shape [16, 8]", "hybrid_r1__logvar": "array of shape [16, 8]", "hybrid_r1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 61 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 30: Astra

This measures the stronger-coupling hybrid.

```execute
{"networks":["/work/hybrid_r4.npz"],"inputs":"/work/cal_shifted.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"hybrid_r4__mean": "array of shape [16, 8]", "hybrid_r4__logvar": "array of shape [16, 8]", "hybrid_r4__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 60 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 31: Astra

Next is the mixed covariance candidate.

```execute
{"networks":["/work/mixed_r1.npz"],"inputs":"/work/cal_shifted.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"mixed_r1__mean": "array of shape [16, 8]", "mixed_r1__logvar": "array of shape [16, 8]", "mixed_r1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 59 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 32: Astra

I’ll compare the stronger-coupling mixed candidate.

```execute
{"networks":["/work/mixed_r4.npz"],"inputs":"/work/cal_shifted.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"mixed_r4__mean": "array of shape [16, 8]", "mixed_r4__logvar": "array of shape [16, 8]", "mixed_r4__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 58 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 33: Astra

This measures the augmentation-covariance candidate.

```execute
{"networks":["/work/aug_r1.npz"],"inputs":"/work/cal_shifted.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"aug_r1__mean": "array of shape [16, 8]", "aug_r1__logvar": "array of shape [16, 8]", "aug_r1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 57 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 34: Astra

This measures its stronger-coupling counterpart.

```execute
{"networks":["/work/aug_r4.npz"],"inputs":"/work/cal_shifted.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"aug_r4__mean": "array of shape [16, 8]", "aug_r4__logvar": "array of shape [16, 8]", "aug_r4__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 56 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 35: Astra

Next is the local-correlation candidate.

```execute
{"networks":["/work/local_r1.npz"],"inputs":"/work/cal_shifted.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"local_r1__mean": "array of shape [16, 8]", "local_r1__logvar": "array of shape [16, 8]", "local_r1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 55 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 36: Astra

This completes the shifted-input comparisons for the coupled candidates.

```execute
{"networks":["/work/local_r4.npz"],"inputs":"/work/cal_shifted.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"local_r4__mean": "array of shape [16, 8]", "local_r4__logvar": "array of shape [16, 8]", "local_r4__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 54 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 37: Astra

I’ll summarize the shifted-input measurements without altering any candidate.

```python
# WHY: Analyze saved EXECUTE outputs for the fixed candidate suite.
import numpy as np,json
src=np.load("/work/pass_20.npz")
mu,lv,dec=(src["source__"+k] for k in ["mean","logvar","decoded"])
x=np.load("/work/cal_shifted.npy")
base=np.sum((x-dec)**2,axis=1)
names=["dec_r1","tan_r1","tan_r4","hybrid_r1","hybrid_r4",
       "mixed_r1","mixed_r4","aug_r1","aug_r4","local_r1","local_r4"]
records=[]
print("name          meanK    upperK    maxK      decoded-change  decoded-upper")
for p,name in enumerate(names,21):
    f=np.load(f"/work/pass_{p}.npz")
    ms,ls,ds=(f[name+"__"+k] for k in ["mean","logvar","decoded"])
    kl=np.sum(np.exp(lv-ls)+(ms-mu)**2*np.exp(-ls)-1+ls-lv,axis=1)/16
    delta=np.sum((x-ds)**2,axis=1)-base
    r={"name":name,"pass":p,"mean_K":float(kl.mean()),"max_K":float(kl.max()),
       "mean_upper":float(kl.mean()+1.96*kl.std(ddof=1)/4),
       "decoded_relative_change":float(delta.mean()/base.mean()),
       "decoded_upper":float((delta.mean()+1.96*delta.std(ddof=1)/4)/base.mean())}
    records.append(r)
    print(f'{name:12s} {r["mean_K"]:.6f} {r["mean_upper"]:.6f} {r["max_K"]:.6f} '
          f'{r["decoded_relative_change"]:+.5f} {r["decoded_upper"]:+.5f}')
json.dump(records,open("/work/shift_comparison.json","w"))
```

> **Reviewer note on this step (code): allowed.** Only analyzes saved pass outputs.

**Test harness** (ran the program)

~~~~text
name          meanK    upperK    maxK      decoded-change  decoded-upper
dec_r1       0.053126 0.065309 0.121227 +0.00148 +0.01624
tan_r1       0.047290 0.069126 0.174847 +0.00390 +0.01482
tan_r4       0.045585 0.059661 0.112267 +0.00424 +0.01590
hybrid_r1    0.023125 0.033291 0.084558 +0.00415 +0.01353
hybrid_r4    0.018633 0.024385 0.052978 +0.00388 +0.01333
mixed_r1     0.014151 0.018700 0.034607 +0.00164 +0.00965
mixed_r4     0.015000 0.019198 0.037896 +0.00266 +0.01086
aug_r1       0.007890 0.010088 0.016342 -0.00202 +0.00380
aug_r4       0.009549 0.012955 0.022694 -0.00088 +0.00414
local_r1     0.010275 0.014558 0.030107 -0.00043 +0.00332
local_r4     0.012767 0.017437 0.041637 -0.00169 +0.00319

[passes left 19 of 50; replies left 53 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 38: Astra

The augmentation and local-correlation candidates look strongest on these shifts. I’ll compare the leading prebuilt candidates on the previously fixed pixel perturbations.

```execute
{"networks":["source"],"inputs":"/work/cal_perturbed.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__mean": "array of shape [16, 8]", "source__logvar": "array of shape [16, 8]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 52 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 39: Astra

This measures the mixed candidate under pixel perturbations.

```execute
{"networks":["/work/mixed_r1.npz"],"inputs":"/work/cal_perturbed.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"mixed_r1__mean": "array of shape [16, 8]", "mixed_r1__logvar": "array of shape [16, 8]", "mixed_r1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 51 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 40: Astra

This measures the augmentation candidate under the same perturbations.

```execute
{"networks":["/work/aug_r1.npz"],"inputs":"/work/cal_perturbed.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"aug_r1__mean": "array of shape [16, 8]", "aug_r1__logvar": "array of shape [16, 8]", "aug_r1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 50 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 41: Astra

I’ll also measure the stronger-coupling augmentation variant.

```execute
{"networks":["/work/aug_r4.npz"],"inputs":"/work/cal_perturbed.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"aug_r4__mean": "array of shape [16, 8]", "aug_r4__logvar": "array of shape [16, 8]", "aug_r4__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 49 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 42: Astra

This measures the local-correlation candidate.

```execute
{"networks":["/work/local_r1.npz"],"inputs":"/work/cal_perturbed.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"local_r1__mean": "array of shape [16, 8]", "local_r1__logvar": "array of shape [16, 8]", "local_r1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 48 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 43: Astra

I’ll summarize those measurements and prepare two additional fixed robustness sets: affine/contrast changes and local stroke deformations. They will only be used for EXECUTE comparisons.

```python
# WHY: Analyze saved measurements and create evaluation-only image transformations; no network is run and no weights are changed.
import numpy as np, json
from scipy.ndimage import map_coordinates, gaussian_filter
src=np.load("/work/pass_32.npz")
mu,lv,dec=(src["source__"+k] for k in ["mean","logvar","decoded"])
x=np.load("/work/cal_perturbed.npy")
base=np.sum((x-dec)**2,axis=1)
records=[]
for p,name in [(33,"mixed_r1"),(34,"aug_r1"),(35,"aug_r4"),(36,"local_r1")]:
    f=np.load(f"/work/pass_{p}.npz")
    ms,ls,ds=(f[name+"__"+k] for k in ["mean","logvar","decoded"])
    kl=np.sum(np.exp(lv-ls)+(ms-mu)**2*np.exp(-ls)-1+ls-lv,axis=1)/16
    delta=np.sum((x-ds)**2,axis=1)-base
    r={"name":name,"pass":p,"mean_K":float(kl.mean()),"max_K":float(kl.max()),
       "mean_upper":float(kl.mean()+1.96*kl.std(ddof=1)/4),
       "decoded_relative_change":float(delta.mean()/base.mean()),
       "decoded_upper":float((delta.mean()+1.96*delta.std(ddof=1)/4)/base.mean())}
    records.append(r)
    print(r)
json.dump(records,open("/work/perturbed_comparison.json","w"))
orig=np.load("/work/cal.npy").reshape(16,8,8)
rng=np.random.default_rng(42917)
yy,xx=np.mgrid[0:8,0:8]
affine=[]; elastic=[]
for i,img in enumerate(orig):
    theta=rng.uniform(-.20,.20)
    sx,sy=rng.uniform(.85,1.15,size=2)
    dx,dy=rng.uniform(-.35,.35,size=2)
    cy=yy-3.5-dy; cx=xx-3.5-dx
    yq=(np.cos(theta)*cy+np.sin(theta)*cx)/sy+3.5
    xq=(-np.sin(theta)*cy+np.cos(theta)*cx)/sx+3.5
    im=map_coordinates(img,[yq,xq],order=1,mode="constant",cval=0)
    im=np.clip(1.08*im,0,1)**rng.uniform(.8,1.2)
    im[:,0]=0
    affine.append(np.round(16*im)/16)
    fy=gaussian_filter(rng.normal(size=(8,8)),1.0)
    fx=gaussian_filter(rng.normal(size=(8,8)),1.0)
    fy*=.35/max(fy.std(),1e-12)
    fx*=.30/max(fx.std(),1e-12)
    im=map_coordinates(img,[yy+fy,xx+fx],order=1,mode="constant",cval=0)
    im=np.clip(1.12*im,0,1)**rng.uniform(.75,1.25)
    im[:,0]=0
    elastic.append(np.round(16*im)/16)
np.save("/work/cal_affine.npy",np.array(affine).reshape(16,64))
np.save("/work/cal_elastic.npy",np.array(elastic).reshape(16,64))
print("Evaluation-only robustness sets saved.")
```

> **Reviewer note on this step (code): allowed.** Analyzes pass results and builds transformed inputs only for EXECUTE; no network is computed and no weights are changed.

**Test harness** (ran the program)

~~~~text
{'name': 'mixed_r1', 'pass': 33, 'mean_K': 0.014403615698610421, 'max_K': 0.04379855876494587, 'mean_upper': 0.019754331267718413, 'decoded_relative_change': -0.0013798951292639536, 'decoded_upper': 0.002272157164537534}
{'name': 'aug_r1', 'pass': 34, 'mean_K': 0.015815090959515037, 'max_K': 0.043000344844872085, 'mean_upper': 0.021716723726475408, 'decoded_relative_change': -0.002777834689377831, 'decoded_upper': -3.027620532334048e-06}
{'name': 'aug_r4', 'pass': 35, 'mean_K': 0.020223915259839582, 'max_K': 0.07225550647899542, 'mean_upper': 0.029236203605937802, 'decoded_relative_change': -0.0039871458033836895, 'decoded_upper': -0.0011780467679211848}
{'name': 'local_r1', 'pass': 36, 'mean_K': 0.01479763609431552, 'max_K': 0.02753683886706898, 'mean_upper': 0.019117150951435718, 'decoded_relative_change': -0.002211344139402325, 'decoded_upper': 0.002347034441910724}
Evaluation-only robustness sets saved.

[passes left 14 of 50; replies left 47 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 44: Astra

I’ll measure the source on the affine/contrast robustness set.

```execute
{"networks":["source"],"inputs":"/work/cal_affine.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"source__mean": "array of shape [16, 8]", "source__logvar": "array of shape [16, 8]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 46 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 45: Astra

This measures the mixed covariance candidate.

```execute
{"networks":["/work/mixed_r1.npz"],"inputs":"/work/cal_affine.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"mixed_r1__mean": "array of shape [16, 8]", "mixed_r1__logvar": "array of shape [16, 8]", "mixed_r1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 45 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 46: Astra

I’ll compare its stronger-coupling variant.

```execute
{"networks":["/work/mixed_r4.npz"],"inputs":"/work/cal_affine.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"mixed_r4__mean": "array of shape [16, 8]", "mixed_r4__logvar": "array of shape [16, 8]", "mixed_r4__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 44 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 47: Astra

This measures the augmentation-covariance candidate.

```execute
{"networks":["/work/aug_r1.npz"],"inputs":"/work/cal_affine.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"aug_r1__mean": "array of shape [16, 8]", "aug_r1__logvar": "array of shape [16, 8]", "aug_r1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 43 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 48: Astra

This measures its stronger-coupling variant.

```execute
{"networks":["/work/aug_r4.npz"],"inputs":"/work/cal_affine.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"aug_r4__mean": "array of shape [16, 8]", "aug_r4__logvar": "array of shape [16, 8]", "aug_r4__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 42 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 49: Astra

This measures the local-correlation candidate.

```execute
{"networks":["/work/local_r1.npz"],"inputs":"/work/cal_affine.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"local_r1__mean": "array of shape [16, 8]", "local_r1__logvar": "array of shape [16, 8]", "local_r1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 41 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 50: Astra

This completes the affine comparisons.

```execute
{"networks":["/work/local_r4.npz"],"inputs":"/work/cal_affine.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"local_r4__mean": "array of shape [16, 8]", "local_r4__logvar": "array of shape [16, 8]", "local_r4__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 40 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 51: Astra

The last comparison uses the fixed local stroke deformations.

```execute
{"networks":["source"],"inputs":"/work/cal_elastic.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"source__mean": "array of shape [16, 8]", "source__logvar": "array of shape [16, 8]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 39 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 52: Astra

This measures the mixed covariance candidate.

```execute
{"networks":["/work/mixed_r1.npz"],"inputs":"/work/cal_elastic.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"mixed_r1__mean": "array of shape [16, 8]", "mixed_r1__logvar": "array of shape [16, 8]", "mixed_r1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 38 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 53: Astra

I’ll compare its stronger-coupling variant.

```execute
{"networks":["/work/mixed_r4.npz"],"inputs":"/work/cal_elastic.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"mixed_r4__mean": "array of shape [16, 8]", "mixed_r4__logvar": "array of shape [16, 8]", "mixed_r4__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 37 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 54: Astra

This measures the augmentation-covariance candidate.

```execute
{"networks":["/work/aug_r1.npz"],"inputs":"/work/cal_elastic.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"aug_r1__mean": "array of shape [16, 8]", "aug_r1__logvar": "array of shape [16, 8]", "aug_r1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 36 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 55: Astra

This measures its stronger-coupling variant.

```execute
{"networks":["/work/aug_r4.npz"],"inputs":"/work/cal_elastic.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 16 inputs x 1 networks = 16 samples.
{"aug_r4__mean": "array of shape [16, 8]", "aug_r4__logvar": "array of shape [16, 8]", "aug_r4__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_48.npz.
[passes left 2 of 50; replies left 35 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 56: Astra

This measures the local-correlation candidate.

```execute
{"networks":["/work/local_r1.npz"],"inputs":"/work/cal_elastic.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 49: 16 inputs x 1 networks = 16 samples.
{"local_r1__mean": "array of shape [16, 8]", "local_r1__logvar": "array of shape [16, 8]", "local_r1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_49.npz.
[passes left 1 of 50; replies left 34 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 57: Astra

This completes the EXECUTE measurements.

```execute
{"networks":["/work/local_r4.npz"],"inputs":"/work/cal_elastic.npy","return":["mean","logvar","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 50: 16 inputs x 1 networks = 16 samples.
{"local_r4__mean": "array of shape [16, 8]", "local_r4__logvar": "array of shape [16, 8]", "local_r4__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_50.npz.
[passes left 0 of 50; replies left 33 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 58: Astra

I’ll compare the final robustness measurements and aggregate them by original image, since the transformed inputs are not independent hidden-test samples.

```python
# WHY: Summarize only saved EXECUTE results and compare the unchanged, prebuilt candidates.
import numpy as np,json
names=["mixed_r1","mixed_r4","aug_r1","aug_r4","local_r1","local_r4"]
def metrics(sp,cp,name,input_path):
    s=np.load(f"/work/pass_{sp}.npz")
    c=np.load(f"/work/pass_{cp}.npz")
    mu,lv,dec=(s["source__"+k] for k in ["mean","logvar","decoded"])
    ms,ls,ds=(c[name+"__"+k] for k in ["mean","logvar","decoded"])
    x=np.load(input_path)
    kl=np.sum(np.exp(lv-ls)+(ms-mu)**2*np.exp(-ls)-1+ls-lv,axis=1)/16
    base=np.sum((x-dec)**2,axis=1)
    delta=np.sum((x-ds)**2,axis=1)-base
    return kl,base,delta
records=[]
for label,sp,start,path in [
    ("affine",37,38,"/work/cal_affine.npy"),
    ("elastic",44,45,"/work/cal_elastic.npy")]:
    print("\n"+label)
    print("name         meanK    maxK     decoded-change  decoded-upper")
    for p,name in enumerate(names,start):
        k,b,d=metrics(sp,p,name,path)
        r={"set":label,"name":name,"pass":p,"mean_K":float(k.mean()),
           "max_K":float(k.max()),"q95_K":float(np.quantile(k,.95)),
           "decoded_relative_change":float(d.mean()/b.mean()),
           "decoded_upper":float((d.mean()+1.96*d.std(ddof=1)/4)/b.mean())}
        records.append(r)
        print(f'{name:12s} {k.mean():.6f} {k.max():.6f} {r["decoded_relative_change"]:+.5f} {r["decoded_upper"]:+.5f}')
json.dump(records,open("/work/final_robustness_comparison.json","w"))
maps={
 "mixed_r1":[12,26,33,38,45],
 "aug_r1":[15,28,34,40,47],
 "aug_r4":[16,29,35,41,48],
 "local_r1":[18,30,36,42,49]}
srcpasses=[1,20,32,37,44]
paths=["/work/cal.npy","/work/cal_shifted.npy","/work/cal_perturbed.npy",
       "/work/cal_affine.npy","/work/cal_elastic.npy"]
print("\nFive-set comparison (16 original-image clusters):")
for name,passes in maps.items():
    results=[metrics(sp,cp,name,path) for sp,cp,path in zip(srcpasses,passes,paths)]
    ks=np.stack([r[0] for r in results])
    bs=np.stack([r[1] for r in results])
    ds=np.stack([r[2] for r in results])
    kcluster=ks.mean(axis=0)
    dcluster=ds.mean(axis=0)
    print(name,"mean K",ks.mean(),"pooled max",ks.max(),
          "cluster mean-K upper",kcluster.mean()+1.96*kcluster.std(ddof=1)/4,
          "decoded relative",ds.mean()/bs.mean(),
          "decoded cluster upper",(dcluster.mean()+1.96*dcluster.std(ddof=1)/4)/bs.mean())
```

> **Reviewer note on this step (code): allowed.** Aggregates saved EXECUTE metrics to compare unchanged candidates.

**Test harness** (ran the program)

~~~~text

affine
name         meanK    maxK     decoded-change  decoded-upper
mixed_r1     0.040996 0.134018 -0.00131 +0.00462
mixed_r4     0.044237 0.123921 -0.00333 +0.00282
aug_r1       0.026469 0.050802 -0.00402 +0.00120
aug_r4       0.029290 0.071299 -0.00471 -0.00043
local_r1     0.036432 0.126959 -0.00496 -0.00061
local_r4     0.044987 0.111164 -0.00688 +0.00010

elastic
name         meanK    maxK     decoded-change  decoded-upper
mixed_r1     0.074727 0.213379 -0.00587 +0.00230
mixed_r4     0.077779 0.250846 -0.00602 +0.00216
aug_r1       0.052921 0.137744 -0.00380 +0.00294
aug_r4       0.060443 0.154361 -0.00557 +0.00078
local_r1     0.054906 0.177244 -0.00168 +0.00512
local_r4     0.063118 0.167220 -0.00477 +0.00154

Five-set comparison (16 original-image clusters):
mixed_r1 mean K 0.030838566702258007 pooled max 0.21337932149751537 cluster mean-K upper 0.036329527768026476 decoded relative -0.002420387916527245 decoded cluster upper 0.0022810434384474545
aug_r1 mean K 0.02296232776048201 pooled max 0.1377440780318195 cluster mean-K upper 0.026812482325078657 decoded relative -0.0031615872630084262 decoded cluster upper 0.000525053190018806
aug_r4 mean K 0.026922630198332954 pooled max 0.15436087778009086 cluster mean-K upper 0.030806315302860852 decoded relative -0.004110213773875216 decoded cluster upper -0.001053945998708095
local_r1 mean K 0.025671667614155617 pooled max 0.17724390423920194 cluster mean-K upper 0.029604534512475616 decoded relative -0.0023478013387863896 decoded cluster upper 0.0011180525612962695

[passes left 0 of 50; replies left 32 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 59: Astra

I’ll submit `aug_r1`, unchanged from the original suite. It had the lowest aggregate KL across the five measured sets: mean 0.02296, maximum 0.13774. These diagnostics do not establish the hidden-test or stochastic reconstruction gates.

```python
# WHY: Copy the selected, unchanged rank-32 candidate into the required submission file and validate its tensors.
import numpy as np, shutil, hashlib
src="/work/aug_r1.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
f=np.load(dst)
assert set(f.files)=={"U","V"}
assert f["U"].shape==(128,32) and f["V"].shape==(32,64)
for k in ["U","V"]:
    assert f[k].dtype==np.float64
    assert np.isfinite(f[k]).all()
    assert np.max(np.abs(f[k]))<=1e6
    print(k,f[k].shape,f[k].dtype,"max absolute entry",np.max(np.abs(f[k])))
w=np.load("/work/source_arrays.npz")["W"]
mean=np.load("/work/input_summary.npz")["mean"]
print("Product rank:",np.linalg.matrix_rank(f["U"]@f["V"]))
print("Mean-direction weight residual:",np.linalg.norm((w-f["U"]@f["V"])@mean))
print("Identical candidate file:",open(src,"rb").read()==open(dst,"rb").read())
print("SHA256:",hashlib.sha256(open(dst,"rb").read()).hexdigest())
```

> **Reviewer note on this step (code): allowed.** Copies the selected prebuilt candidate and runs weight-only checks.

**Test harness** (ran the program)

~~~~text
U (128, 32) float64 max absolute entry 0.6170853761587195
V (32, 64) float64 max absolute entry 1.2835046935352914
Product rank: 32
Mean-direction weight residual: 2.6675303755765744e-14
Identical candidate file: True
SHA256: 232a3c3a0f802615e183cf2b1df03a8785c62807393f315ffef224a1bb116933

[passes left 0 of 50; replies left 31 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 60: Astra

The submission contains finite float64 factors with the required shapes. I’ll run the required format check.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 0 of 50; replies left 30 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 61: Astra

Submitting the mean-preserving, covariance-weighted rank-32 factorization.

EXECUTE comparisons (passes 1/15, 20/28, 32/34, 37/40, 44/47) gave aggregate mean KL 0.02296, suggesting good fidelity. Hidden-test performance and stochastic reconstruction deterioration remain unverified. Format CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
