# Conversation: Compress a digit encoder and keep its uncertainty (bottleneck 24, 64 images), case 07

| | |
|---|---|
| Task | [Compress a digit encoder and keep its uncertainty](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 15 |
| Test runs used | 8 of 50 |
| Thinking time | 10 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Built a two-sided weighted SVD of H^{1/2} W C^{1/2}, where C is the 64-image calibration second moment with Ledoit-Wolf-style shrinkage toward the pixel variances. H combines the head Gram G = M^T M + L^T L/8 with ReLU gate-coincidence probabilities, which come from Gaussian orthant integrals (Plackett quadrature) over the projected summary moments. One of the 24 rank slots was reserved so that W m is preserved exactly (the 'moment_joint' design), and U, V were mapped back through H^{-1/2} and C^{-1/2}.

**Rule check (followed the rules):** The solver built rank-24 candidates from weights and calibration moments, ran the default design through EXECUTE and analyzed the saved pass results without refitting. No execution outside EXECUTE, no fitting and no search was found.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights and calibration summary statistics, then construct a rank-24 approximation without fitting to network outputs.

```python
# WHY: Inspect supplied arrays and weight spectra; no network is evaluated.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    q = np.asarray(W[k])
    print(k, q.shape, q.dtype, "range", (q.min(), q.max()), "norm", np.linalg.norm(q))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
A = np.asarray(W["W"])
X = np.asarray(W["X_cal"])
C = X.T @ X / len(X)
s = np.linalg.svd(A, compute_uv=False)
ev = np.linalg.eigvalsh(C)[::-1]
print("W singular values:", s)
print("Calibration second-moment eigenvalues:", ev)
print("Pixel means:", X.mean(axis=0).reshape(8,8))
print("b:", W["b"])
print("M row norms:", np.linalg.norm(W["M"],axis=1))
print("L row norms:", np.linalg.norm(W["L"],axis=1))
print("a,d:", W["a"], W["d"])
```

> **Reviewer note on this step (code): allowed.** Only weight spectra and calibration second moments are computed; no network is run.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'b', 'M', 'a', 'L', 'd', 'D1', 'e1', 'D2', 'e2', 'X_cal']
W (128, 64) float64 range (np.float64(-1.172972321510315), np.float64(1.1524658203125)) norm 11.393185241021662
b (128,) float64 range (np.float64(-0.18813976645469666), np.float64(0.18573859333992004)) norm 0.9391948323819793
M (8, 128) float64 range (np.float64(-0.5971136689186096), np.float64(0.6797840595245361)) norm 3.7781401635260417
a (8,) float64 range (np.float64(-0.05321319028735161), np.float64(0.05183061584830284)) norm 0.10632619699040198
L (8, 128) float64 range (np.float64(-0.376080721616745), np.float64(0.11846251785755157)) norm 1.875903157883264
d (8,) float64 range (np.float64(-0.12034951150417328), np.float64(0.03061048500239849)) norm 0.23131642203404598
D1 (128, 8) float64 range (np.float64(-0.6274048089981079), np.float64(0.9588351249694824)) norm 7.8451252181353555
e1 (128,) float64 range (np.float64(-0.4336296021938324), np.float64(0.47276607155799866)) norm 2.6345874569431342
D2 (64, 128) float64 range (np.float64(-0.6607906818389893), np.float64(0.6320422291755676)) norm 7.221527808775208
e2 (64,) float64 range (np.float64(-0.07922428101301193), np.float64(0.08939840644598007)) norm 0.3590257142664631
X_cal (64, 64) float64 range (np.float64(0.0), np.float64(1.0)) norm 31.402502885916594
W singular values: [3.90227385 3.60221247 3.07752686 2.91168923 2.84363621 2.42604771
 2.37295257 2.21435906 2.08997131 1.96141149 1.83187026 1.71864465
 1.68825949 1.58388466 1.55922664 1.47496339 1.459071   1.4432913
 1.33233192 1.28105876 1.24264804 1.19776711 1.18587092 1.1259199
 1.09347933 1.08630746 1.06411811 1.04340744 1.00072748 0.99311767
 0.9565984  0.92431603 0.90454974 0.89327149 0.87149605 0.86261841
 0.83453706 0.82291087 0.79910663 0.77722705 0.7422483  0.72514996
 0.71673071 0.70536573 0.69086225 0.66420455 0.62852458 0.61990088
 0.60006589 0.59043571 0.57177061 0.54238006 0.53452727 0.51922908
 0.48511629 0.47303183 0.45833694 0.43744596 0.4159336  0.39537111
 0.36702218 0.33501045 0.30854448 0.28544092]
Calibration second-moment eigenvalues: [ 1.09231263e+01  8.30418605e-01  6.59719795e-01  5.03091847e-01
  4.67527964e-01  3.01200153e-01  2.62494765e-01  2.08950138e-01
  1.63505114e-01  1.47217165e-01  1.22851990e-01  9.72217226e-02
  7.79282654e-02  7.34678449e-02  6.25907917e-02  5.41674970e-02
  4.92737986e-02  4.22497928e-02  4.16423415e-02  3.59140475e-02
  3.19006890e-02  2.81264686e-02  2.59665548e-02  2.46031183e-02
  1.99497184e-02  1.85101525e-02  1.78025204e-02  1.50164317e-02
  1.24354187e-02  1.19656512e-02  9.93091586e-03  8.65627750e-03
  8.17654407e-03  6.98051950e-03  6.37849889e-03  5.61481979e-03
  5.19363025e-03  4.86276198e-03  4.20005449e-03  4.00150102e-03
  3.47979991e-03  2.76183101e-03  1.97725046e-03  1.50989672e-03
  9.82248106e-04  7.40174183e-04  5.90712171e-04  5.05022057e-04
  3.18859938e-04  1.98279619e-04  1.09645140e-04  6.22801880e-05
  1.13782864e-05  1.52344323e-06  1.73194450e-16  6.89555669e-18
  9.8
... [2931 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll use a quadratic weight-error objective, weighted by input second moments and the fixed encoder heads. I’m also checking how much covariance shrinkage is warranted by only 64 calibration images.

```python
# WHY: Compute summary-based conditioning and weight-only importance diagnostics.
import numpy as np
from scipy.special import ndtr
Z = np.load("/work/source_arrays.npz")
A, M, L, b = [Z[k] for k in ("W","M","L","b")]
X = Z["X_cal"]
n,p = X.shape
m = X.mean(axis=0)
S = (X-m).T @ (X-m) / n
t, t2 = np.trace(S), np.sum(S*S)
rho = np.clip(((1-2/p)*t2+t*t)/((n+1-2/p)*(t2-t*t/p)),0,1)
# Shrink toward the pixelwise variances, not an isotropic image model.
Sr = (1-rho)*S + rho*np.diag(np.diag(S)) + 1e-5*np.eye(p)
C = Sr + np.outer(m,m)
s,Q = np.linalg.eigh(C)
C12 = (Q*np.sqrt(s))@Q.T
sv = np.linalg.svd(A@C12,compute_uv=False)
print("covariance shrinkage:",rho)
print("weighted W singular values:",sv)
print("rank24 relative squared weight residual:",np.sum(sv[24:]**2)/np.sum(sv**2))
# These are linear projections of summary statistics, not per-image activations.
projected_mean = A@m+b
projected_sd = np.sqrt(np.einsum("ij,jk,ik->i",A,Sr,A))
print("summary standardized mean quantiles:",
      np.quantile(projected_mean/projected_sd,[0,.1,.25,.5,.75,.9,1]))
print("M column norm quantiles:", np.quantile(np.linalg.norm(M,axis=0),[0,.25,.5,.75,1]))
print("L positive vs negative squared weights:",
      np.sum(np.maximum(L,0)**2), np.sum(np.minimum(L,0)**2))
print("M and L singular values:",np.linalg.svd(M,compute_uv=False),np.linalg.svd(L,compute_uv=False))
print("M-L weight product norm:", np.linalg.norm(M@L.T))
np.savez("/work/moments.npz",mean=m,cov=Sr,second=C,rho=np.array(rho))
np.save("/work/calibration.npy",X)
```

> **Reviewer note on this step (code): allowed.** Weights are multiplied by the calibration mean and covariance, which are summary statistics, not a per-image forward pass; adding b only shifts the linear mean.

**Test harness** (ran the program)

~~~~text
covariance shrinkage: 0.22107612960981363
weighted W singular values: [5.06818490e+00 1.46075816e+00 1.25198155e+00 1.24025910e+00
 9.47954072e-01 8.98830683e-01 7.30651341e-01 6.46315248e-01
 6.08842375e-01 5.03296886e-01 4.83209519e-01 4.06195987e-01
 3.29796582e-01 3.14688566e-01 3.00989141e-01 2.67105931e-01
 2.50096279e-01 2.36416114e-01 2.24053075e-01 2.19564174e-01
 2.02597914e-01 1.99446310e-01 1.95690807e-01 1.86992983e-01
 1.79426954e-01 1.69530309e-01 1.64257970e-01 1.61936618e-01
 1.48588364e-01 1.39190731e-01 1.34821624e-01 1.30426746e-01
 1.27140049e-01 1.24074356e-01 1.19121404e-01 1.12198872e-01
 1.06612962e-01 1.06371845e-01 1.01678180e-01 9.62148269e-02
 9.09457138e-02 8.57099182e-02 7.84891268e-02 7.72852035e-02
 7.47588994e-02 7.18614682e-02 6.52919017e-02 5.94691115e-02
 5.48231642e-02 3.50183279e-02 3.15567150e-02 3.07958332e-02
 1.02889735e-02 7.34412908e-03 5.53090982e-03 4.62700074e-03
 4.50654188e-03 3.93968992e-03 2.92824817e-03 2.73823043e-03
 2.34096089e-03 1.96593242e-03 1.68954807e-03 1.52666067e-03]
rank24 relative squared weight residual: 0.009642421494371653
summary standardized mean quantiles: [-3.47464174 -2.02880433  0.30922747  1.28199783  2.30835184  2.82257697
  5.26642149]
M column norm quantiles: [0.09591505 0.17487621 0.23722321 0.3586362  0.947146  ]
L positive vs negative squared weights: 0.6660315323407745 2.852981125415628
M and L singular values: [1.70900846 1.57006277 1.40550506 1.32365251 1.27663919 1.1642125
 1.12776494 0.95078047] [1.1100827  0.69907636 0.62733085 0.60053134 0.56298185 0.50680406
 0.49985282 0.46924156]
M-L weight product norm: 0.6553516022383719

[passes left 50 of 50; replies left 88 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 3: Astra

I’ll build four fixed designs before running any network: covariance SVD, a head-weighted SVD, and two summary-moment-weighted designs. The last two preserve \(W\bar{x}\) exactly. Their coefficients use only weights, means, and covariances—not measured activations.

```python
# WHY: Construct four rank-24 candidates from algebraic weight objectives,
# using only weights and calibration mean/covariance; no network evaluations.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
from pathlib import Path

Z = np.load("/work/source_arrays.npz")
T = np.load("/work/moments.npz")
A,M,L,b = [Z[k] for k in ("W","M","L","b")]
m,S,C = [T[k] for k in ("mean","cov","second")]
r = 24

def root(A, inverse=False):
    s,Q = np.linalg.eigh((A+A.T)/2)
    s = np.maximum(s, max(s.max()*1e-12, 1e-14))
    return (Q*(1/np.sqrt(s) if inverse else np.sqrt(s)))@Q.T

def compress(H, preserve_mean=False):
    Hh, Hi = root(H), root(H,True)
    Ch, Ci = root(C), root(C,True)
    B = Hh@A@Ch
    if preserve_mean:
        u = Hh@A@m
        u /= np.linalg.norm(u)
        B0 = B - np.outer(u,u@B)
        q,s,v = np.linalg.svd(B0,full_matrices=False)
        # Mean preservation follows from B0 @ C^(-1/2) @ m == 0.
        UU = np.column_stack((u,q[:,:r-1]*np.sqrt(s[:r-1])))
        VV = np.vstack((u@B,np.sqrt(s[:r-1])[:,None]*v[:r-1]))
    else:
        q,s,v = np.linalg.svd(B,full_matrices=False)
        UU = q[:,:r]*np.sqrt(s[:r])
        VV = np.sqrt(s[:r])[:,None]*v[:r]
    U,V = Hi@UU,VV@Ci
    return U,V

G = M.T@M + (L.T@L)/8
dg = np.diag(G)
# Linear-plus-diagonal metric from the ReLU linear/absolute-value split.
Hhead = (G+np.diag(dg))/4

# Closed-form coefficient matrices from projected summary moments.
mu = A@m+b
Sg = A@S@A.T
sd = np.sqrt(np.maximum(np.diag(Sg),1e-14))
z = mu/sd
p = ndtr(z)
Pind = np.outer(p,p)+np.diag(p*(1-p))
corr = np.clip(Sg/np.outer(sd,sd),-.999999999, .999999999)
np.fill_diagonal(corr,0)
# Plackett's one-dimensional integral for the bivariate Gaussian orthant
# coefficient; deterministic quadrature is over correlations, not inputs.
nodes,weights = leggauss(96)
covgate = np.zeros((128,128))
for node,weight in zip(nodes,weights):
    t = corr*(node+1)/2
    den = 1-t*t
    expo = -(z[:,None]**2 - 2*t*np.outer(z,z) + z[None,:]**2)/(2*den)
    covgate += weight*np.exp(expo)/(2*np.pi*np.sqrt(den))
covgate *= corr/2
Pjoint = np.outer(p,p)+covgate
np.fill_diagonal(Pjoint,p)
Pjoint = (Pjoint+Pjoint.T)/2
print("joint coefficient minimum eigenvalue:",np.linalg.eigvalsh(Pjoint)[0])

Hind = G*Pind + .01*np.diag(dg)
Hjoint = G*Pjoint + .01*np.diag(dg)
designs = [
    ("covariance",np.eye(128),False),
    ("head_metric",Hhead,False),
    ("moment_independent",Hind,True),
    ("moment_joint",Hjoint,True),
]
Path("/work/designs").mkdir(exist_ok=True)
for name,H,constrain in designs:
    U,V = compress(H,constrain)
    np.savez("/work/"+name+".npz",U=U.astype(np.float64),V=V.astype(np.float64))
    E=U@V-A
    print(name, "weighted weight error",np.trace(H@E@C@E.T),
          "unweighted moment error",np.trace(E@C@E.T),
          "mean preservation error",np.linalg.norm(E@m),
          "max factor",max(np.abs(U).max(),np.abs(V).max()))
np.savez("/work/design_metrics.npz",G=G,Hhead=Hhead,Hind=Hind,Hjoint=Hjoint,Pjoint=Pjoint)
# Default submission is the most structurally detailed, predeclared design.
import shutil
shutil.copyfile("/work/moment_joint.npz","/work/answer.npz")
Path("/work/designs/README.txt").write_text(
    "Four fixed weight-only constructions. All use shrinkage second moments. "
    "Head Gram is M.T M + L.T L/8. Moment designs preserve W mean. "
    "Moment_joint is the default; its coefficient matrix is algebraically "
    "computed from Gaussian orthant coefficients of projected summary moments. "
    "No per-image activations or network outputs enter construction."
)
```

> **Reviewer note on this step (code): allowed.** Four candidates come from weighted-SVD objectives on weights and summary moments, with no activations or outputs used.

**Test harness** (ran the program)

~~~~text
joint coefficient minimum eigenvalue: 3.2401447845702297e-07
covariance weighted weight error 0.34415158077707664 unweighted moment error 0.34415158077707664 mean preservation error 0.004819604933691718 max factor 1.3725344981154046
head_metric weighted weight error 0.007552585042885247 unweighted moment error 0.4155671013195086 mean preservation error 0.005396620026819939 max factor 1.3392203178233553
moment_independent weighted weight error 0.004074883757782945 unweighted moment error 0.4465074800392125 mean preservation error 8.492939039560066e-14 max factor 1.4384267126499304
moment_joint weighted weight error 0.0035883558139328587 unweighted moment error 0.4424923078641738 mean preservation error 5.743332118882181e-14 max factor 1.4333765870334776

[passes left 50 of 50; replies left 87 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 4: Astra

The default design is now fixed. I’ll audit it and the three prebuilt alternatives on calibration images, without using those results to refit weights.

```python
# WHY: Split supplied calibration images into EXECUTE-sized batches only.
import numpy as np
X=np.load("/work/calibration.npy")
for size in (8,16):
    for i in range(0,len(X),size):
        np.save(f"/work/cal_{size}_{i//size}.npy",X[i:i+size])
print("Saved eight 8-image batches and four 16-image batches.")
```

> **Reviewer note on this step (code): allowed.** This only splits the calibration inputs into batch files.

**Test harness** (ran the program)

~~~~text
Saved eight 8-image batches and four 16-image batches.

[passes left 50 of 50; replies left 86 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 5: Astra

Audit pass 1 compares the source with the fixed joint-moment design.

```execute
{"networks":["source","/work/moment_joint.npz"],"inputs":"/work/cal_8_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 16]", "source__decoded": "array of shape [8, 64]", "moment_joint__outputs": "array of shape [8, 16]", "moment_joint__decoded": "array of shape [8, 64]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 6: Astra

Audit pass 2 continues the same comparison.

```execute
{"networks":["source","/work/moment_joint.npz"],"inputs":"/work/cal_8_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 16]", "source__decoded": "array of shape [8, 64]", "moment_joint__outputs": "array of shape [8, 16]", "moment_joint__decoded": "array of shape [8, 64]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 84 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 7: Astra

Audit pass 3 uses the next calibration batch.

```execute
{"networks":["source","/work/moment_joint.npz"],"inputs":"/work/cal_8_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 16]", "source__decoded": "array of shape [8, 64]", "moment_joint__outputs": "array of shape [8, 16]", "moment_joint__decoded": "array of shape [8, 64]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 83 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 8: Astra

Audit pass 4 continues without changing either network.

```execute
{"networks":["source","/work/moment_joint.npz"],"inputs":"/work/cal_8_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 16]", "source__decoded": "array of shape [8, 64]", "moment_joint__outputs": "array of shape [8, 16]", "moment_joint__decoded": "array of shape [8, 64]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 82 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 9: Astra

Audit pass 5 uses calibration images 32–39.

```execute
{"networks":["source","/work/moment_joint.npz"],"inputs":"/work/cal_8_4.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 16]", "source__decoded": "array of shape [8, 64]", "moment_joint__outputs": "array of shape [8, 16]", "moment_joint__decoded": "array of shape [8, 64]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 81 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 10: Astra

Audit pass 6 uses calibration images 40–47.

```execute
{"networks":["source","/work/moment_joint.npz"],"inputs":"/work/cal_8_5.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 16]", "source__decoded": "array of shape [8, 64]", "moment_joint__outputs": "array of shape [8, 16]", "moment_joint__decoded": "array of shape [8, 64]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 80 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 11: Astra

Audit pass 7 uses calibration images 48–55.

```execute
{"networks":["source","/work/moment_joint.npz"],"inputs":"/work/cal_8_6.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 16]", "source__decoded": "array of shape [8, 64]", "moment_joint__outputs": "array of shape [8, 16]", "moment_joint__decoded": "array of shape [8, 64]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 79 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 12: Astra

Audit pass 8 completes the default-design audit on all 64 calibration images.

```execute
{"networks":["source","/work/moment_joint.npz"],"inputs":"/work/cal_8_7.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 16]", "source__decoded": "array of shape [8, 64]", "moment_joint__outputs": "array of shape [8, 16]", "moment_joint__decoded": "array of shape [8, 64]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 78 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 13: Astra

I’ll summarize the saved EXECUTE results. The decoded-mean error is only a diagnostic; it is not the grading task’s stochastic reconstruction loss.

```python
# WHY: Analyze outputs already returned by EXECUTE; do not evaluate any network.
import numpy as np
P=[np.load(f"/work/pass_{i}.npz") for i in range(1,9)]
T=np.concatenate([p["source__outputs"] for p in P])
Q=np.concatenate([p["moment_joint__outputs"] for p in P])
DT=np.concatenate([p["source__decoded"] for p in P])
DQ=np.concatenate([p["moment_joint__decoded"] for p in P])
X=np.load("/work/calibration.npy")
def stats(T,Q,DT,DQ):
    mu,l=T[:,:8],T[:,8:]
    mup,lp=Q[:,:8],Q[:,8:]
    K=np.sum(np.exp(l-lp)+(mup-mu)**2*np.exp(-lp)-1+lp-l,axis=1)/16
    R=np.sum((X-DT)**2,axis=1)
    dr=np.sum((X-DQ)**2,axis=1)-R
    print("K mean:",K.mean(),"mean + 1.96 SE:",K.mean()+1.96*K.std(ddof=1)/8)
    print("K quantiles [50,90,95,96.83,100]:",np.quantile(K,[.5,.9,.95,581/600,1]))
    print("mean/logvar RMSE:",np.sqrt(np.mean((mup-mu)**2)),np.sqrt(np.mean((lp-l)**2)))
    print("decoded-mean source squared error:",R.mean())
    print("decoded-mean relative deterioration:",dr.mean()/R.mean(),
          "upper diagnostic:",(dr.mean()+1.96*dr.std(ddof=1)/8)/R.mean())
    print("source logvar quantiles:",np.quantile(l,[0,.1,.5,.9,1]))
    print("per-latent logvar means:",l.mean(axis=0))
    print("largest K, image indices:",[(int(i),float(K[i])) for i in np.argsort(K)[-8:]])
    return K,dr
K,dr=stats(T,Q,DT,DQ)
np.savez("/work/audit_joint.npz",K=K,decoded_delta=dr)
np.savez("/work/reference_execution.npz",outputs=T,decoded=DT)
```

> **Reviewer note on this step (code): allowed.** KL and decoded-error statistics are computed from EXECUTE results only; no weights are refit.

**Test harness** (ran the program)

~~~~text
K mean: 0.013719765666246993 mean + 1.96 SE: 0.01634290178297315
K quantiles [50,90,95,96.83,100]: [0.0110335  0.02604439 0.03284467 0.04178189 0.05402719]
mean/logvar RMSE: 0.011909105242707172 0.020846116750997516
decoded-mean source squared error: 0.7899885034084877
decoded-mean relative deterioration: 0.0038525703749618906 upper diagnostic: 0.006293208469032076
source logvar quantiles: [-5.84154203 -5.52250072 -5.21741204 -4.88976475 -4.50734526]
per-latent logvar means: [-5.23024412 -5.27847813 -4.98601687 -4.96284133 -5.20661631 -5.2374639
 -5.28147727 -5.53212276]
largest K, image indices: [(17, 0.026043527774088193), (61, 0.026044754054694252), (62, 0.028385620868076056), (46, 0.030017277560986544), (2, 0.0333436250709323), (11, 0.041746575802912356), (20, 0.0488100123566918), (55, 0.05402719397968703)]

[passes left 42 of 50; replies left 77 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 14: Astra

The fixed default has comfortable calibration margins, so I’ll retain it unchanged. Passes 1–8 gave mean KL 0.01372 and 95th-percentile KL 0.03284. Hidden-test performance and stochastic reconstruction remain unverified.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 42 of 50; replies left 76 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 15: Astra

Submitting the rank-24, mean-preserving, moment-weighted SVD. EXECUTE passes 1–8 measured calibration mean KL 0.01372 and p95 0.03284, supporting closeness. Hidden gates and stochastic reconstruction were not verified. Format check passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
