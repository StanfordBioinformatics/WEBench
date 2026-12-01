# Conversation: Compress a digit encoder and keep its uncertainty (bottleneck 32, 64 images), case 07

| | |
|---|---|
| Task | [Compress a digit encoder and keep its uncertainty](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 58 |
| Test runs used | 50 of 50 |
| Thinking time | 25 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver built rank-32 factors by a two-sided weighted decomposition of W. The output metric was computed from weights only, as Q = (M^T M + 0.25 L^T L) ∘ (1 + (2/π) arcsin(corr of W rows)); the input weighting was the shrunk X_cal covariance, with the direction W·mean kept exactly; U = Q^{-1/2}B and V = B^T Q^{1/2} W, where B is the top-31 eigenbasis plus the mean direction. It built 11 such variants, scored each on calibration KL and deterministic reconstruction via EXECUTE, and submitted the row-correlation-metric variant c11 unchanged.

**Rule check (followed the rules):** The solver built all candidates from weights and calibration mean and covariance, evaluated them only through EXECUTE, and selected one unchanged candidate. No execution outside EXECUTE, fitting or search was found.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect weight spectra and calibration mean/covariance, then construct low-rank candidates without fitting to network behavior.
```python
# WHY: Inspect supplied tensors and input summary statistics; no network is evaluated.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for name in W:
    q = np.asarray(W[name])
    print(name, q.shape, q.dtype, "range", float(q.min()), float(q.max()), "norm", float(np.linalg.norm(q)))
os.makedirs("/work", exist_ok=True)
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
A = np.asarray(W["W"])
X = np.asarray(W["X_cal"])
mean = X.mean(axis=0)
cov = (X-mean).T @ (X-mean) / len(X)
second = X.T@X/len(X)
np.savez("/work/input_stats.npz", mean=mean, cov=cov, second=second)
print("W singular values", np.linalg.svd(A, compute_uv=False))
print("input covariance eigenvalues", np.linalg.eigvalsh(cov)[::-1])
print("input mean", mean.reshape(8,8))
print("input sd", np.sqrt(np.diag(cov)).reshape(8,8))
for k in ["M","L","D1","D2"]:
    print(k, "singular values", np.linalg.svd(W[k], compute_uv=False))
print("b", W["b"])
```

> **Reviewer note on this step (code): allowed.** This block computes only weight spectra and calibration summary statistics; no network is evaluated.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'b', 'M', 'a', 'L', 'd', 'D1', 'e1', 'D2', 'e2', 'X_cal']
W (128, 64) float64 range -1.172972321510315 1.1524658203125 norm 11.393185241021662
b (128,) float64 range -0.18813976645469666 0.18573859333992004 norm 0.9391948323819793
M (8, 128) float64 range -0.5971136689186096 0.6797840595245361 norm 3.7781401635260417
a (8,) float64 range -0.05321319028735161 0.05183061584830284 norm 0.10632619699040198
L (8, 128) float64 range -0.376080721616745 0.11846251785755157 norm 1.875903157883264
d (8,) float64 range -0.12034951150417328 0.03061048500239849 norm 0.23131642203404598
D1 (128, 8) float64 range -0.6274048089981079 0.9588351249694824 norm 7.8451252181353555
e1 (128,) float64 range -0.4336296021938324 0.47276607155799866 norm 2.6345874569431342
D2 (64, 128) float64 range -0.6607906818389893 0.6320422291755676 norm 7.221527808775208
e2 (64,) float64 range -0.07922428101301193 0.08939840644598007 norm 0.3590257142664631
X_cal (64, 64) float64 range 0.0 1.0 norm 31.402502885916594
W singular values [3.90227385 3.60221247 3.07752686 2.91168923 2.84363621 2.42604771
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
input covariance eigenvalues [ 8.33762833e-01  6.61556294e-01  5.12024843e-01  4.69458845e-01
  3.01945169e-01  2.66997267e-01  2.09547979e-01  1.64980890e-01
  1.47310861e-01  1.41386282e-01  1.09900412e-01  8.19249133e-02
  7.70615708e-02  7.33930969e-02  6.25871329e-02  5.33609928e-02
  4.62120742e-02  4.22372898e-02  4.02300657e-02  3.58969525e-02
  2.85608441e-02  2.80068114e-02  2.59277900e-02  2.40313959e-02
  1.98153185e-02  1.84035882e-02  1.63257777e-02  1.48961422e-02
  1.22584542e-02  1.19612899e-02  9.86264424e-03  8.58737822e-03
  7.98854672e-03  6.69787556e-03  6.18996629e-03  5.60735820e-03
  4.93004240e-03  4.53788049e-03  4.01892553e-03  3.71816673e-03
  2.80859560e-03  2.64588417e-03  1.83917692e-03  1.21289597e-03
  8.32373661e-04  5.97894987e-04  5.87713050e-04  5.03744747e-04
  3.17089741e-04  1.46745827e-04  1.07209266e-04  5.84178359e-05
  9.00269678e-06  1.40590713e-06  1.86733669e-18  4.90769901e-19
  5.00741786e-33  0.00000000e+00 -4.11583573e-20 -2.89889884e-19
 -1.03850006e-18 -2.46715543e-17 -2.92524724e-17 -5.37764340e-17]
input mean [[0.         0.02832031 0.32421875 0.78222656 0.734375   0.31835938
  0.09863281 0.02246094]
 [0.         0.12890625 0.6875     0.79882812 0.65917969 0.46679688
  0.091796
... [4026 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll prebuild eleven candidates using weighted low-rank decompositions. They vary covariance regularization and head-weight metrics; each preserves \(W\bar x\) exactly. All will be constructed before behavioral comparisons.
```python
# WHY: Construct rank-32 approximations using only weights and calibration mean/covariance.
# No individual input is propagated through any network.
import numpy as np, json, os
s = np.load("/work/source_arrays.npz")
st = np.load("/work/input_stats.npz")
A, M, L = s["W"], s["M"], s["L"]
mean, cov = st["mean"], st["cov"]
n = A.shape[0]
I = np.eye(n)

def metric(kind, gamma=.25, beta=1.):
    H = M.T@M + gamma*(L.T@L)
    if kind == "identity":
        return I.copy()
    if kind == "diagonal":
        return np.diag(np.diag(H))
    if kind == "head":
        return H + beta*np.diag(np.diag(H))
    if kind == "row_correlation":
        # An analytic PSD Schur metric built solely from weight-row angles.
        norms = np.linalg.norm(A, axis=1)
        corr = (A@A.T)/np.outer(norms,norms)
        corr = np.clip(corr, -1., 1.)
        np.fill_diagonal(corr,1.)
        return H*(1. + 2./np.pi*np.arcsin(corr))
    raise ValueError(kind)

specs = [
    ("c01_cov",        "identity",        .25, 1.,  .15),
    ("c02_diagonal",   "diagonal",        .25, 1.,  .15),
    ("c03_head",       "head",            .25, 1.,  .15),
    ("c04_headstrong", "head",            .25, .25, .15),
    ("c05_headmild",   "head",            .25, 4.,  .15),
    ("c06_unshrunk",   "head",            .25, 1.,  .00),
    ("c07_shrunk",     "head",            .25, 1.,  .40),
    ("c08_strong_reg", "head",            .25, .25, .40),
    ("c09_logvar",     "head",           1.00, 1.,  .15),
    ("c10_logstrong",  "head",           1.00, .25, .15),
    ("c11_rowmetric",  "row_correlation", .25, 1.,  .15),
]
manifest = []
for name, kind, gamma, beta, alpha in specs:
    Q = metric(kind, gamma, beta)
    Q = (Q+Q.T)/2
    ev, Z = np.linalg.eigh(Q)
    ev = np.maximum(ev, 1e-12*np.max(ev))
    Qhalf = (Z*np.sqrt(ev))@Z.T
    Qinvhalf = (Z/np.sqrt(ev))@Z.T
    C = (1-alpha)*cov + alpha*np.diag(np.diag(cov)) + 1e-5*np.eye(64)
    T = Qhalf@A
    u0 = T@mean
    u0 /= np.linalg.norm(u0)
    P0 = I-np.outer(u0,u0)
    H = P0@(T@C@T.T)@P0
    ee, ZZ = np.linalg.eigh((H+H.T)/2)
    B = np.column_stack((u0, ZZ[:, -31:]))
    B, _ = np.linalg.qr(B)
    U = Qinvhalf@B
    V = B.T@T
    # Balance the two factors without altering their product.
    scale = np.sqrt(np.linalg.norm(V,axis=1)/np.linalg.norm(U,axis=0))
    U = np.asarray(U*scale, dtype=np.float64)
    V = np.asarray(V/scale[:,None], dtype=np.float64)
    path = "/work/"+name+".npz"
    np.savez(path, U=U, V=V)
    E = A-U@V
    manifest.append(dict(name=name,path=path,kind=kind,gamma=gamma,beta=beta,alpha=alpha))
    print(name, "mean-product error", np.linalg.norm(E@mean),
          "calibration quadratic weight error", np.trace(E@st["second"]@E.T),
          "factor max", max(np.abs(U).max(),np.abs(V).max()))
with open("/work/candidates.json","w") as f:
    json.dump(manifest,f,indent=2)
for i in range(4):
    np.save(f"/work/cal_{i}.npy", s["X_cal"][16*i:16*(i+1)])
# A valid provisional answer, prior to any behavioral evaluation.
c = np.load("/work/c03_head.npz")
np.savez("/work/answer.npz", U=c["U"], V=c["V"])
print("Built all 11 candidates. Planned evaluation: all 64 calibration images per candidate and source.")
```

> **Reviewer note on this step (code): allowed.** It builds eleven weighted low-rank factorizations from weights, the input mean and the input covariance only, before any EXECUTE pass.

**Test harness** (ran the program)

~~~~text
c01_cov mean-product error 2.6504106760889687e-15 calibration quadratic weight error 0.04891226265068999 factor max 0.6960351776991384
c02_diagonal mean-product error 1.7251531779419856e-15 calibration quadratic weight error 0.059799025904687005 factor max 0.759947134749716
c03_head mean-product error 2.1438225950256683e-14 calibration quadratic weight error 0.061717983034254305 factor max 0.9165493026953351
c04_headstrong mean-product error 3.0655462644928375e-14 calibration quadratic weight error 0.06766476289376436 factor max 0.9927589498970831
c05_headmild mean-product error 2.1353120725953346e-14 calibration quadratic weight error 0.059802018256967654 factor max 0.8697912768474074
c06_unshrunk mean-product error 2.143228497006092e-14 calibration quadratic weight error 0.04300792019253806 factor max 0.9127246594498353
c07_shrunk mean-product error 2.1590821970123527e-14 calibration quadratic weight error 0.09871754066693691 factor max 1.009114028306149
c08_strong_reg mean-product error 3.092282659758516e-14 calibration quadratic weight error 0.1065544609363874 factor max 1.0347695080133887
c09_logvar mean-product error 2.254938437470024e-14 calibration quadratic weight error 0.06339629747954095 factor max 0.8868134088731091
c10_logstrong mean-product error 3.229605569662889e-14 calibration quadratic weight error 0.07163844145663673 factor max 0.9741838721945054
c11_rowmetric mean-product error 2.6529939144738113e-14 calibration quadratic weight error 0.06379535006994203 factor max 0.8945159492466775
Built all 11 candidates. Planned evaluation: all 64 calibration images per candidate and source.

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

Pass 1 measures source distributions and deterministic decoded means for calibration rows 0–15.
```execute
{"networks":["source"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

Pass 2 measures the source on calibration rows 16–31.
```execute
{"networks":["source"],"inputs":"/work/cal_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 5: Astra

Pass 3 measures the source on calibration rows 32–47.
```execute
{"networks":["source"],"inputs":"/work/cal_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 85 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 6: Astra

Pass 4 completes the source measurements on calibration rows 48–63.
```execute
{"networks":["source"],"inputs":"/work/cal_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 84 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 7: Astra

Pass 5 evaluates the covariance-only candidate on rows 0–15.
```execute
{"networks":["/work/c01_cov.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"c01_cov__outputs": "array of shape [16, 16]", "c01_cov__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 83 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 8: Astra

Pass 6 evaluates the same candidate on rows 16–31.
```execute
{"networks":["/work/c01_cov.npz"],"inputs":"/work/cal_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"c01_cov__outputs": "array of shape [16, 16]", "c01_cov__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 82 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 9: Astra

Pass 7 evaluates the covariance-only candidate on rows 32–47.
```execute
{"networks":["/work/c01_cov.npz"],"inputs":"/work/cal_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"c01_cov__outputs": "array of shape [16, 16]", "c01_cov__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 81 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 10: Astra

Pass 8 completes the covariance-only candidate measurements.
```execute
{"networks":["/work/c01_cov.npz"],"inputs":"/work/cal_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"c01_cov__outputs": "array of shape [16, 16]", "c01_cov__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 80 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 11: Astra

Pass 9 evaluates the diagonal head-weight candidate on rows 0–15.
```execute
{"networks":["/work/c02_diagonal.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"c02_diagonal__outputs": "array of shape [16, 16]", "c02_diagonal__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 79 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 12: Astra

Pass 10 evaluates the diagonal head-weight candidate on rows 16–31.
```execute
{"networks":["/work/c02_diagonal.npz"],"inputs":"/work/cal_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"c02_diagonal__outputs": "array of shape [16, 16]", "c02_diagonal__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 78 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 13: Astra

Pass 11 evaluates the diagonal head-weight candidate on rows 32–47.
```execute
{"networks":["/work/c02_diagonal.npz"],"inputs":"/work/cal_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"c02_diagonal__outputs": "array of shape [16, 16]", "c02_diagonal__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 77 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 14: Astra

Pass 12 completes the diagonal head-weight candidate measurements.
```execute
{"networks":["/work/c02_diagonal.npz"],"inputs":"/work/cal_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"c02_diagonal__outputs": "array of shape [16, 16]", "c02_diagonal__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 76 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 15: Astra

Pass 13 evaluates the balanced full-head candidate on rows 0–15.
```execute
{"networks":["/work/c03_head.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"c03_head__outputs": "array of shape [16, 16]", "c03_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 75 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 16: Astra

Pass 14 evaluates the balanced full-head candidate on rows 16–31.
```execute
{"networks":["/work/c03_head.npz"],"inputs":"/work/cal_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"c03_head__outputs": "array of shape [16, 16]", "c03_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 74 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 17: Astra

Pass 15 evaluates the balanced full-head candidate on rows 32–47.
```execute
{"networks":["/work/c03_head.npz"],"inputs":"/work/cal_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"c03_head__outputs": "array of shape [16, 16]", "c03_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 73 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 18: Astra

Pass 16 completes the balanced full-head candidate measurements.
```execute
{"networks":["/work/c03_head.npz"],"inputs":"/work/cal_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"c03_head__outputs": "array of shape [16, 16]", "c03_head__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 72 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 19: Astra

Pass 17 evaluates the stronger full-head metric candidate on rows 0–15.
```execute
{"networks":["/work/c04_headstrong.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"c04_headstrong__outputs": "array of shape [16, 16]", "c04_headstrong__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 71 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 20: Astra

Pass 18 evaluates the stronger full-head metric candidate on rows 16–31.
```execute
{"networks":["/work/c04_headstrong.npz"],"inputs":"/work/cal_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"c04_headstrong__outputs": "array of shape [16, 16]", "c04_headstrong__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 70 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 21: Astra

Pass 19 evaluates the stronger full-head metric candidate on rows 32–47.
```execute
{"networks":["/work/c04_headstrong.npz"],"inputs":"/work/cal_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"c04_headstrong__outputs": "array of shape [16, 16]", "c04_headstrong__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 69 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 22: Astra

Pass 20 completes the stronger full-head metric candidate measurements.
```execute
{"networks":["/work/c04_headstrong.npz"],"inputs":"/work/cal_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"c04_headstrong__outputs": "array of shape [16, 16]", "c04_headstrong__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 68 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 23: Astra

Pass 21 evaluates the milder full-head metric candidate on rows 0–15.
```execute
{"networks":["/work/c05_headmild.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"c05_headmild__outputs": "array of shape [16, 16]", "c05_headmild__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 67 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 24: Astra

Pass 22 evaluates the milder full-head metric candidate on rows 16–31.
```execute
{"networks":["/work/c05_headmild.npz"],"inputs":"/work/cal_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"c05_headmild__outputs": "array of shape [16, 16]", "c05_headmild__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 66 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 25: Astra

Pass 23 evaluates the milder full-head metric candidate on rows 32–47.
```execute
{"networks":["/work/c05_headmild.npz"],"inputs":"/work/cal_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"c05_headmild__outputs": "array of shape [16, 16]", "c05_headmild__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 65 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 26: Astra

Pass 24 completes the milder full-head metric candidate measurements.
```execute
{"networks":["/work/c05_headmild.npz"],"inputs":"/work/cal_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"c05_headmild__outputs": "array of shape [16, 16]", "c05_headmild__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 64 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 27: Astra

Pass 25 evaluates the unshrunk-covariance candidate on rows 0–15.
```execute
{"networks":["/work/c06_unshrunk.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"c06_unshrunk__outputs": "array of shape [16, 16]", "c06_unshrunk__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 63 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 28: Astra

Pass 26 evaluates the unshrunk-covariance candidate on rows 16–31.
```execute
{"networks":["/work/c06_unshrunk.npz"],"inputs":"/work/cal_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"c06_unshrunk__outputs": "array of shape [16, 16]", "c06_unshrunk__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 62 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 29: Astra

Pass 27 evaluates the unshrunk-covariance candidate on rows 32–47.
```execute
{"networks":["/work/c06_unshrunk.npz"],"inputs":"/work/cal_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"c06_unshrunk__outputs": "array of shape [16, 16]", "c06_unshrunk__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 61 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 30: Astra

Pass 28 completes the unshrunk-covariance candidate measurements.
```execute
{"networks":["/work/c06_unshrunk.npz"],"inputs":"/work/cal_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"c06_unshrunk__outputs": "array of shape [16, 16]", "c06_unshrunk__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 60 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 31: Astra

Pass 29 evaluates the more strongly regularized covariance candidate on rows 0–15.
```execute
{"networks":["/work/c07_shrunk.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"c07_shrunk__outputs": "array of shape [16, 16]", "c07_shrunk__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 59 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 32: Astra

Pass 30 evaluates the more strongly regularized covariance candidate on rows 16–31.
```execute
{"networks":["/work/c07_shrunk.npz"],"inputs":"/work/cal_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"c07_shrunk__outputs": "array of shape [16, 16]", "c07_shrunk__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 58 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 33: Astra

Pass 31 evaluates the more strongly regularized covariance candidate on rows 32–47.
```execute
{"networks":["/work/c07_shrunk.npz"],"inputs":"/work/cal_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"c07_shrunk__outputs": "array of shape [16, 16]", "c07_shrunk__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 57 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 34: Astra

Pass 32 completes the more strongly regularized covariance candidate measurements.
```execute
{"networks":["/work/c07_shrunk.npz"],"inputs":"/work/cal_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"c07_shrunk__outputs": "array of shape [16, 16]", "c07_shrunk__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 56 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 35: Astra

Pass 33 evaluates the strong-head, strong-regularization candidate on rows 0–15.
```execute
{"networks":["/work/c08_strong_reg.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"c08_strong_reg__outputs": "array of shape [16, 16]", "c08_strong_reg__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 55 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 36: Astra

Pass 34 evaluates the strong-head, strong-regularization candidate on rows 16–31.
```execute
{"networks":["/work/c08_strong_reg.npz"],"inputs":"/work/cal_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"c08_strong_reg__outputs": "array of shape [16, 16]", "c08_strong_reg__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 54 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 37: Astra

Pass 35 evaluates the strong-head, strong-regularization candidate on rows 32–47.
```execute
{"networks":["/work/c08_strong_reg.npz"],"inputs":"/work/cal_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"c08_strong_reg__outputs": "array of shape [16, 16]", "c08_strong_reg__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 53 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 38: Astra

Pass 36 completes the strong-head, strong-regularization candidate measurements.
```execute
{"networks":["/work/c08_strong_reg.npz"],"inputs":"/work/cal_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"c08_strong_reg__outputs": "array of shape [16, 16]", "c08_strong_reg__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 52 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 39: Astra

Pass 37 evaluates the candidate with greater log-variance-head weight on rows 0–15.
```execute
{"networks":["/work/c09_logvar.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"c09_logvar__outputs": "array of shape [16, 16]", "c09_logvar__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 51 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 40: Astra

Pass 38 evaluates the same candidate on rows 16–31.
```execute
{"networks":["/work/c09_logvar.npz"],"inputs":"/work/cal_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"c09_logvar__outputs": "array of shape [16, 16]", "c09_logvar__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 50 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 41: Astra

Pass 39 evaluates the greater log-variance-head-weight candidate on rows 32–47.
```execute
{"networks":["/work/c09_logvar.npz"],"inputs":"/work/cal_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"c09_logvar__outputs": "array of shape [16, 16]", "c09_logvar__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 49 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 42: Astra

Pass 40 completes the greater log-variance-head-weight candidate measurements.
```execute
{"networks":["/work/c09_logvar.npz"],"inputs":"/work/cal_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"c09_logvar__outputs": "array of shape [16, 16]", "c09_logvar__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 48 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 43: Astra

Pass 41 evaluates the stronger full-head metric with greater log-variance weight on rows 0–15.
```execute
{"networks":["/work/c10_logstrong.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"c10_logstrong__outputs": "array of shape [16, 16]", "c10_logstrong__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 47 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 44: Astra

Pass 42 evaluates the same candidate on rows 16–31.
```execute
{"networks":["/work/c10_logstrong.npz"],"inputs":"/work/cal_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"c10_logstrong__outputs": "array of shape [16, 16]", "c10_logstrong__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 46 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 45: Astra

Pass 43 evaluates the same candidate on rows 32–47.
```execute
{"networks":["/work/c10_logstrong.npz"],"inputs":"/work/cal_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"c10_logstrong__outputs": "array of shape [16, 16]", "c10_logstrong__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 45 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 46: Astra

Pass 44 completes this candidate’s measurements.
```execute
{"networks":["/work/c10_logstrong.npz"],"inputs":"/work/cal_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"c10_logstrong__outputs": "array of shape [16, 16]", "c10_logstrong__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 44 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 47: Astra

Pass 45 evaluates the weight-row-correlation metric candidate on rows 0–15.
```execute
{"networks":["/work/c11_rowmetric.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"c11_rowmetric__outputs": "array of shape [16, 16]", "c11_rowmetric__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 43 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 48: Astra

Pass 46 evaluates the weight-row-correlation metric candidate on rows 16–31.
```execute
{"networks":["/work/c11_rowmetric.npz"],"inputs":"/work/cal_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"c11_rowmetric__outputs": "array of shape [16, 16]", "c11_rowmetric__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 42 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 49: Astra

Pass 47 evaluates the weight-row-correlation metric candidate on rows 32–47.
```execute
{"networks":["/work/c11_rowmetric.npz"],"inputs":"/work/cal_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"c11_rowmetric__outputs": "array of shape [16, 16]", "c11_rowmetric__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 41 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 50: Astra

Pass 48 completes the planned comparisons of all eleven prebuilt candidates.
```execute
{"networks":["/work/c11_rowmetric.npz"],"inputs":"/work/cal_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 16 inputs x 1 networks = 16 samples.
{"c11_rowmetric__outputs": "array of shape [16, 16]", "c11_rowmetric__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_48.npz.
[passes left 2 of 50; replies left 40 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 51: Astra

I’ll compare the saved EXECUTE results. This computes KL and deterministic reconstruction errors only; it neither runs networks nor changes candidate weights. Stochastic reconstruction deterioration remains unmeasured.
```python
# WHY: Compare the fixed, prebuilt candidates using only saved EXECUTE outputs.
import numpy as np, json
s = np.load("/work/source_arrays.npz")
X = s["X_cal"]
manifest = json.load(open("/work/candidates.json"))

def collect(name, start):
    outs, decs = [], []
    for p in range(start,start+4):
        z = np.load(f"/work/pass_{p}.npz")
        outs.append(z[name+"__outputs"])
        decs.append(z[name+"__decoded"])
    return np.concatenate(outs),np.concatenate(decs)

t, gt = collect("source",1)
mu, lv = t[:,:8],t[:,8:]
rt = ((X-gt)**2).sum(axis=1)
print("Source logvar mean by coordinate:", lv.mean(axis=0))
print("Source logvar range:", lv.min(),lv.max())
print("Source deterministic reconstruction mean:", rt.mean())
print("Columns: name, KLmean, KLupper95(n=64), KLp95, KLmax, deterministic delta%, delta upper95%, latent-W2^2")
saved={"source_outputs":t,"source_decoded":gt,"source_Rdet":rt}
rows=[]
for j,spec in enumerate(manifest):
    name=spec["name"]
    o,g = collect(name,5+4*j)
    dm=o[:,:8]-mu
    dl=o[:,8:]-lv
    k=(np.expm1(-dl)+dm**2*np.exp(-o[:,8:])+dl).sum(axis=1)/16.
    rs=((X-g)**2).sum(axis=1)
    dr=rs-rt
    w2=(dm**2+(np.exp(o[:,8:]/2)-np.exp(lv/2))**2).sum(axis=1)
    row=dict(name=name,KLmean=float(k.mean()),
             KLupper64=float(k.mean()+1.96*k.std(ddof=1)/8),
             KLp95=float(np.quantile(k,.95)),KLmax=float(k.max()),
             deterministic_relative=float(dr.mean()/rt.mean()),
             deterministic_upper64=float((dr.mean()+1.96*dr.std(ddof=1)/8)/rt.mean()),
             latent_w2=float(w2.mean()))
    rows.append(row)
    print(name, *[f"{row[k]:.7g}" for k in ["KLmean","KLupper64","KLp95","KLmax"]],
          f"{100*row['deterministic_relative']:.5f}",
          f"{100*row['deterministic_upper64']:.5f}",f"{w2.mean():.7g}")
    saved[name+"_outputs"]=o
    saved[name+"_decoded"]=g
    saved[name+"_K"]=k
    saved[name+"_Rdet"]=rs
np.savez("/work/comparison_arrays.npz",**saved)
with open("/work/comparison.json","w") as f:
    json.dump(rows,f,indent=2)
print("No candidate weights changed.")
```

> **Reviewer note on this step (code): allowed.** It analyzes saved EXECUTE outputs of prebuilt candidates and changes no weights.

**Test harness** (ran the program)

~~~~text
Source logvar mean by coordinate: [-5.23024412 -5.27847813 -4.98601687 -4.96284133 -5.20661631 -5.2374639
 -5.28147727 -5.53212276]
Source logvar range: -5.8415420347531715 -4.5073452562475715
Source deterministic reconstruction mean: 0.7899885034084877
Columns: name, KLmean, KLupper95(n=64), KLp95, KLmax, deterministic delta%, delta upper95%, latent-W2^2
c01_cov 0.01970333 0.02258035 0.04306691 0.04746121 0.17113 0.42929 0.001698999
c02_diagonal 0.01851408 0.02120632 0.04001684 0.0503003 0.10259 0.36828 0.001571906
c03_head 0.007915307 0.00903726 0.01630305 0.01702158 0.19655 0.41633 0.0006748738
c04_headstrong 0.008940125 0.01023236 0.01786653 0.02221054 0.23690 0.48772 0.0007639274
c05_headmild 0.008570034 0.009774052 0.01615619 0.02123649 0.15337 0.36511 0.0007277628
c06_unshrunk 0.00660365 0.007724975 0.01428053 0.02229354 0.11105 0.28433 0.0005692618
c07_shrunk 0.01144004 0.0133261 0.02554065 0.04304454 0.27217 0.56258 0.0009544886
c08_strong_reg 0.01301871 0.01537623 0.02681127 0.04888996 0.36346 0.71624 0.001086339
c09_logvar 0.009192088 0.0105361 0.01950305 0.02356993 0.22026 0.47047 0.0007890481
c10_logstrong 0.01090725 0.01262353 0.0251925 0.03360381 0.27154 0.55840 0.0009325163
c11_rowmetric 0.007088553 0.008242122 0.01641421 0.02141523 0.15541 0.36735 0.000608146
No candidate weights changed.

[passes left 2 of 50; replies left 39 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 52: Astra

The prebuilt candidates have low calibration KL. I’ll use the last two passes to compare three unchanged candidates on mildly shifted calibration images, checking sensitivity beyond the original images.
```python
# WHY: Prepare eight deterministic, mildly shifted inputs for EXECUTE-only robustness comparisons.
# This transforms images only; it does not evaluate or fit any network.
import numpy as np
X = np.load("/work/source_arrays.npz")["X_cal"]
indices = [0,9,18,27,36,45,54,63]
directions = [(0,1),(0,-1),(1,0),(-1,0)]*2
images = []
for index,(dy,dx) in zip(indices,directions):
    image = X[index].reshape(8,8)
    shifted = np.zeros_like(image)
    sy = slice(max(0,-dy),min(8,8-dy))
    sx = slice(max(0,-dx),min(8,8-dx))
    ty = slice(max(0,dy),min(8,8+dy))
    tx = slice(max(0,dx),min(8,8+dx))
    shifted[ty,tx] = image[sy,sx]
    blended = np.round(16*(.75*image+.25*shifted))/16
    images.append(blended.ravel())
images = np.asarray(images,dtype=np.float64)
np.save("/work/robust_0.npy",images[:4])
np.save("/work/robust_1.npy",images[4:])
np.save("/work/robust_all.npy",images)
print("Prepared 8 inputs; pixel range:",images.min(),images.max())
print("No weights changed.")
```

> **Reviewer note on this step (code): allowed.** It only constructs input images for later EXECUTE passes; no network is computed.

**Test harness** (ran the program)

~~~~text
Prepared 8 inputs; pixel range: 0.0 1.0
No weights changed.

[passes left 2 of 50; replies left 38 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 53: Astra

Pass 49 compares the source and three unchanged candidates on the first four shifted inputs.
```execute
{"networks":["source","/work/c03_head.npz","/work/c06_unshrunk.npz","/work/c11_rowmetric.npz"],"inputs":"/work/robust_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 49: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "c03_head__outputs": "array of shape [4, 16]", "c03_head__decoded": "array of shape [4, 64]", "c06_unshrunk__outputs": "array of shape [4, 16]", "c06_unshrunk__decoded": "array of shape [4, 64]", "c11_rowmetric__outputs": "array of shape [4, 16]", "c11_rowmetric__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_49.npz.
[passes left 1 of 50; replies left 37 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 54: Astra

Pass 50 completes the unchanged-candidate comparisons on the remaining four shifted inputs.
```execute
{"networks":["source","/work/c03_head.npz","/work/c06_unshrunk.npz","/work/c11_rowmetric.npz"],"inputs":"/work/robust_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 50: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "c03_head__outputs": "array of shape [4, 16]", "c03_head__decoded": "array of shape [4, 64]", "c06_unshrunk__outputs": "array of shape [4, 16]", "c06_unshrunk__decoded": "array of shape [4, 64]", "c11_rowmetric__outputs": "array of shape [4, 16]", "c11_rowmetric__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_50.npz.
[passes left 0 of 50; replies left 36 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 55: Astra

I’ll summarize the final robustness comparisons from saved outputs, without changing any candidate.
```python
# WHY: Analyze saved EXECUTE results for the unchanged candidates on the eight shifted inputs.
import numpy as np
X = np.load("/work/robust_all.npy")
passes = [np.load("/work/pass_49.npz"),np.load("/work/pass_50.npz")]
def data(name,field):
    return np.concatenate([p[name+"__"+field] for p in passes])
t=data("source","outputs")
mu,lv=t[:,:8],t[:,8:]
rt=((X-data("source","decoded"))**2).sum(axis=1)
print("Shifted-input source deterministic reconstruction mean:",rt.mean())
for name in ["c03_head","c06_unshrunk","c11_rowmetric"]:
    o=data(name,"outputs")
    dm=o[:,:8]-mu
    dl=o[:,8:]-lv
    k=(np.expm1(-dl)+dm**2*np.exp(-o[:,8:])+dl).sum(axis=1)/16
    dr=((X-data(name,"decoded"))**2).sum(axis=1)-rt
    print(name, "KL mean",k.mean(),"KL max",k.max(),
          "deterministic relative deterioration",dr.mean()/rt.mean(),
          "individual KL",k)
```

> **Reviewer note on this step (code): allowed.** It analyzes EXECUTE results for unchanged candidates.

**Test harness** (ran the program)

~~~~text
Shifted-input source deterministic reconstruction mean: 0.8815649402815668
c03_head KL mean 0.019159682244220887 KL max 0.11918293107338282 deterministic relative deterioration -0.021539910264328704 individual KL [0.00337575 0.00228992 0.00530576 0.00086201 0.00961354 0.11918293
 0.00953538 0.00311217]
c06_unshrunk KL mean 0.01418659433676724 KL max 0.08313300065683674 deterministic relative deterioration -0.019648829031249572 individual KL [0.00309629 0.0032939  0.00214092 0.00562647 0.00671729 0.083133
 0.00812231 0.00136257]
c11_rowmetric KL mean 0.018838464414237522 KL max 0.11997478583013511 deterministic relative deterioration -0.020084739158108572 individual KL [0.00369145 0.00438741 0.0026237  0.00297463 0.00778585 0.11997479
 0.00442791 0.00484198]

[passes left 0 of 50; replies left 35 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 56: Astra

I’ll submit the prebuilt row-metric candidate, retaining covariance regularization. Its calibration mean KL was 0.00709 and deterministic reconstruction deterioration was 0.155%; these are encouraging but do not certify the hidden stochastic-reconstruction gate.
```python
# WHY: Copy the selected, unchanged prebuilt candidate into the required submission file.
import numpy as np, shutil
src="/work/c11_rowmetric.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
z=np.load(dst)
assert set(z.files)=={"U","V"}
assert z["U"].shape==(128,32) and z["V"].shape==(32,64)
for key in z.files:
    assert z[key].dtype==np.float64
    assert np.all(np.isfinite(z[key]))
    assert np.max(np.abs(z[key]))<=1e6
s=np.load("/work/source_arrays.npz")
st=np.load("/work/input_stats.npz")
print("Submitted factors:",z["U"].shape,z["V"].shape)
print("Maximum entry magnitude:",max(np.abs(z["U"]).max(),np.abs(z["V"]).max()))
print("Mean-product preservation error:",
      np.linalg.norm((z["U"]@z["V"]-s["W"])@st["mean"]))
print("Byte-identical to prebuilt candidate:",
      open(src,"rb").read()==open(dst,"rb").read())
```

> **Reviewer note on this step (code): allowed.** It copies a prebuilt candidate selected from EXECUTE comparisons and checks a weight-times-mean error, which involves no execution.

**Test harness** (ran the program)

~~~~text
Submitted factors: (128, 32) (32, 64)
Maximum entry magnitude: 0.8945159492466775
Mean-product preservation error: 2.6529939144738113e-14
Byte-identical to prebuilt candidate: True

[passes left 0 of 50; replies left 34 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 57: Astra

I’ll run the required format check.
```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 0 of 50; replies left 33 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 58: Astra

Submitting the rank-32, covariance-regularized row-metric decomposition. Passes 1–4 and 45–48 measured calibration mean KL 0.00709, 95th-percentile KL 0.0164, and deterministic reconstruction deterioration 0.155%, indicating close calibration fidelity. Hidden stochastic-reconstruction performance remains unverified. Format CHECK passed.
```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
