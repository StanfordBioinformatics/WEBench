# Conversation: Compress a digit encoder and keep its uncertainty (bottleneck 24, 64 images), case 09

| | |
|---|---|
| Task | [Compress a digit encoder and keep its uncertainty](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 59 |
| Test runs used | 50 of 50 |
| Thinking time | 24 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Built 12 two-sided weighted SVDs of W: input side uses the 64-image calibration second moment (covariance shrunk toward its diagonal, plus mean outer product), output side uses row metrics from encoder/decoder weights (M^T M + L^T L variants; the submitted c11 uses M^T((I+Q)/2)M + L^T L with Q = D1^T(D2^T D2 + diag)D1). Factors are U = T^{-1}P sqrt(sig), V = sqrt(sig) Z^T R^{-1}. Candidates were compared on EXECUTE outputs over calibration and perturbed calibration images, and the c11 decoder-metric candidate was submitted unchanged.

**Rule check (followed the rules):** All candidates came from weight- and covariance-weighted SVD designs, and every network evaluation went through EXECUTE. The final choice was a selection among prebuilt candidates, with no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights and calibration mean/covariance, then build rank-24 candidates using weight-space approximations. I’ll use EXECUTE for any network evaluations.
```python
# WHY: Inspect supplied weights and allowed calibration summary statistics without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    arr = np.asarray(W[k])
    print(k, arr.shape, arr.dtype, "norm", np.linalg.norm(arr), "range", (arr.min(), arr.max()))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
A = np.asarray(W["W"])
X = np.asarray(W["X_cal"])
mean = X.mean(axis=0)
C = (X-mean).T @ (X-mean)/len(X)
S = C + np.outer(mean,mean)
np.savez("/work/input_summaries.npz", mean=mean, covariance=C, second_moment=S)
print("W singular values:", np.linalg.svd(A,compute_uv=False))
print("covariance eigenvalues:", np.linalg.eigvalsh(C)[::-1])
print("mean image:\n",mean.reshape(8,8))
print("input std:\n",np.sqrt(np.diag(C)).reshape(8,8))
print("b percentiles",np.percentile(W["b"],[0,10,25,50,75,90,100]))
print("M row norms",np.linalg.norm(W["M"],axis=1))
print("L row norms",np.linalg.norm(W["L"],axis=1))
print("D1/D2 spectral norms",np.linalg.norm(W["D1"],2),np.linalg.norm(W["D2"],2))
```

> **Reviewer note on this step (code): allowed.** Computes only weight statistics, SVD and calibration mean and covariance; no forward pass.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'b', 'M', 'a', 'L', 'd', 'D1', 'e1', 'D2', 'e2', 'X_cal']
W (128, 64) float64 norm 11.865292315937959 range (np.float64(-0.9986516833305359), np.float64(0.9213995337486267))
b (128,) float64 norm 0.956450844682842 range (np.float64(-0.1713152676820755), np.float64(0.2129133939743042))
M (8, 128) float64 norm 4.023529000396705 range (np.float64(-0.730858325958252), np.float64(0.489318311214447))
a (8,) float64 norm 0.15052792892669378 range (np.float64(-0.060204945504665375), np.float64(0.1106453463435173))
L (8, 128) float64 norm 1.719740883248924 range (np.float64(-0.18760228157043457), np.float64(0.13990314304828644))
d (8,) float64 norm 0.12350402576000519 range (np.float64(-0.07161318510770798), np.float64(0.025761205703020096))
D1 (128, 8) float64 norm 7.996791436961393 range (np.float64(-0.7872583270072937), np.float64(1.0095666646957397))
e1 (128,) float64 norm 2.6024451547181444 range (np.float64(-0.5132856965065002), np.float64(0.3940867483615875))
D2 (64, 128) float64 norm 7.12882387302651 range (np.float64(-0.6113016605377197), np.float64(0.6690467596054077))
e2 (64,) float64 norm 0.3798084173003768 range (np.float64(-0.09567122906446457), np.float64(0.08711401373147964))
X_cal (64, 64) float64 norm 30.681962331311208 range (np.float64(0.0), np.float64(1.0))
W singular values: [4.33130758 3.77936499 3.30990462 3.07011008 2.74571519 2.40433756
 2.22923504 2.12518177 2.0951345  2.02494048 1.94695841 1.85334812
 1.81509272 1.73443912 1.68002748 1.57811636 1.52953215 1.49396191
 1.36976043 1.36562079 1.32729438 1.29639252 1.2257408  1.20235101
 1.18341057 1.15992135 1.07898457 1.06045425 1.05363482 1.01569145
 0.98477131 0.95292586 0.92851005 0.88847889 0.88306786 0.87569161
 0.83173962 0.82377486 0.8012192  0.79412369 0.75684693 0.73096621
 0.72490391 0.7169109  0.69703473 0.67002701 0.66083235 0.65180004
 0.63131867 0.60335559 0.57607327 0.55941011 0.55701921 0.50491677
 0.49450626 0.47670639 0.46481607 0.43260128 0.4196002  0.41075156
 0.39670993 0.36686928 0.33375467 0.29369042]
covariance eigenvalues: [ 8.11211574e-01  7.12557781e-01  4.87927490e-01  3.82125191e-01
  3.52615117e-01  2.57979111e-01  2.04942331e-01  1.93419958e-01
  1.77563084e-01  1.50912697e-01  1.17593645e-01  9.98940171e-02
  8.13177774e-02  7.10111641e-02  6.85808040e-02  5.77714981e-02
  5.28006820e-02  4.91654411e-02  4.55003145e-02  3.53133458e-02
  2.98681707e-02  2.73680931e-02  2.50187257e-02  2.29407415e-02
  1.95307828e-02  1.76558245e-02  1.71942931e-02  1.49717053e-02
  1.21992435e-02  1.19739222e-02  1.03809953e-02  9.27805025e-03
  6.87225126e-03  6.42264638e-03  5.93724318e-03  4.78638822e-03
  4.19574640e-03  3.57541775e-03  3.08957467e-03  2.62144301e-03
  2.31122860e-03  1.72072007e-03  1.49872665e-03  1.20872375e-03
  7.17152298e-04  5.88831425e-04  3.38995603e-04  2.95653843e-04
  2.05590779e-04  1.24298841e-04  3.90028773e-05  2.66773009e-05
  2.38651558e-05  2.27634486e-06  1.33608524e-07  2.24093268e-17
  1.65607356e-18  4.
... [2065 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll build a fixed set of covariance-weighted SVD candidates. Their row metrics use only encoder/decoder weight products; none will be adjusted from network outputs.
```python
# WHY: Construct rank-24 approximations using only weights and calibration mean/covariance.
import numpy as np, json
from pathlib import Path
s = np.load("/work/source_arrays.npz")
t = np.load("/work/input_summaries.npz")
A, M, L = s["W"], s["M"], s["L"]
C, mean = t["covariance"], t["mean"]
n = len(s["X_cal"])
var = np.diag(C)
# Diagonal shrinkage guards against covariance estimation error from 64 images.
target = np.diag(np.maximum(var, 1e-4))
G = M.T @ M + L.T @ L
GM = M.T @ M
GL = M.T @ M + 4*(L.T @ L)
# A decoder weight-space metric, with diagonal protection for its ReLU.
H = s["D2"].T @ s["D2"]
Q = s["D1"].T @ (H + np.diag(np.diag(H))) @ s["D1"]
Q *= 8/np.trace(Q)
GD = M.T @ ((np.eye(8)+Q)/2) @ M + L.T @ L
designs = [
    ("c01_cov", .15, np.eye(128)),
    ("c02_diagonal", .15, np.diag(np.diag(G))),
    ("c03_balanced_lowshrink", .05, G + np.diag(np.diag(G))),
    ("c04_balanced", .15, G + np.diag(np.diag(G))),
    ("c05_balanced_highshrink", .35, G + np.diag(np.diag(G))),
    ("c06_coupled", .15, G + .25*np.diag(np.diag(G))),
    ("c07_protected", .15, G + 3*np.diag(np.diag(G))),
    ("c08_protected_highshrink", .35, G + 3*np.diag(np.diag(G))),
    ("c09_coupled_highshrink", .35, G + .25*np.diag(np.diag(G))),
    ("c10_meanmetric", .15, GM + np.diag(np.diag(GM))),
    ("c11_decodermetric", .15, GD + np.diag(np.diag(GD))),
    ("c12_logvarmetric", .15, GL + np.diag(np.diag(GL))),
]
def root_pair(B):
    val, vec = np.linalg.eigh((B+B.T)/2)
    val = np.maximum(val, max(val.max()*1e-12, 1e-12))
    return (vec*np.sqrt(val)) @ vec.T, (vec/np.sqrt(val)) @ vec.T
manifest = []
for name, shrink, metric in designs:
    S = (1-shrink)*C + shrink*target + np.outer(mean,mean)
    R, Ri = root_pair(S)
    T, Ti = root_pair(metric)
    P, sig, Z = np.linalg.svd(T @ A @ R, full_matrices=False)
    U = (Ti @ P[:,:24])*np.sqrt(sig[:24])
    V = np.sqrt(sig[:24,None])*(Z[:24] @ Ri)
    path = f"/work/{name}.npz"
    np.savez(path, U=U.astype(np.float64), V=V.astype(np.float64))
    residual = (A-U@V) @ R
    print(name, "weighted discarded fraction", np.sum(sig[24:]**2)/np.sum(sig**2),
          "input-weighted residual", np.linalg.norm(residual)**2,
          "max entry",max(abs(U).max(),abs(V).max()))
    manifest.append(dict(name=name,path=path,shrink=shrink))
Path("/work/candidates.json").write_text(json.dumps(manifest,indent=2))
# Files for EXECUTE; no network arithmetic on these rows.
for j in range(4):
    np.save(f"/work/cal{j}.npy", s["X_cal"][16*j:16*(j+1)])
print("Built",len(manifest),"fixed candidates and four calibration batches.")
```

> **Reviewer note on this step (code): allowed.** Builds 12 candidates by SVD weighted with weight-derived metrics and input second moments; nothing is fitted to behavior.

**Test harness** (ran the program)

~~~~text
c01_cov weighted discarded fraction 0.007960273754934381 input-weighted residual 0.2760708953013431 max entry 1.7768998387710582
c02_diagonal weighted discarded fraction 0.005868788158666236 input-weighted residual 0.32764886578629826 max entry 1.4043126949632492
c03_balanced_lowshrink weighted discarded fraction 0.0009109364571783778 input-weighted residual 0.20465582052041423 max entry 1.9660237266914642
c04_balanced weighted discarded fraction 0.001479750175636145 input-weighted residual 0.3279092137574725 max entry 1.9377313051414091
c05_balanced_highshrink weighted discarded fraction 0.0025504868582092114 input-weighted residual 0.5465540542698745 max entry 2.055324830844047
c06_coupled weighted discarded fraction 0.0005071593775830958 input-weighted residual 0.34647937576761323 max entry 2.061352383570844
c07_protected weighted discarded fraction 0.0028853959194566118 input-weighted residual 0.3237926376354205 max entry 2.2295672438134937
c08_protected_highshrink weighted discarded fraction 0.004944526795161484 input-weighted residual 0.5386723766442966 max entry 1.8858996231528797
c09_coupled_highshrink weighted discarded fraction 0.0008710804089570827 input-weighted residual 0.5675944030063231 max entry 2.247034062813614
c10_meanmetric weighted discarded fraction 0.0011940325873383189 input-weighted residual 0.34208822043464854 max entry 2.081029995491279
c11_decodermetric weighted discarded fraction 0.001342395727571529 input-weighted residual 0.32754326584529686 max entry 2.0184006030135886
c12_logvarmetric weighted discarded fraction 0.0018092055647105925 input-weighted residual 0.32752498722756984 max entry 1.8326886734761287
Built 12 fixed candidates and four calibration batches.

[passes left 50 of 50; replies left 88 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 3: Astra

I’ll record the source outputs and mean-decoded reconstructions for the first calibration batch.
```execute
{"networks":["source"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 4: Astra

I’ll record the source on the second calibration batch.
```execute
{"networks":["source"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 5: Astra

I’ll evaluate the plain covariance-weighted candidate on batch 1.
```execute
{"networks":["/work/c01_cov.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"c01_cov__outputs": "array of shape [16, 16]", "c01_cov__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 85 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 6: Astra

I’ll evaluate the same candidate on batch 2.
```execute
{"networks":["/work/c01_cov.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"c01_cov__outputs": "array of shape [16, 16]", "c01_cov__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 84 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 7: Astra

I’ll evaluate the diagonal downstream-weighted candidate on batch 1.
```execute
{"networks":["/work/c02_diagonal.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"c02_diagonal__outputs": "array of shape [16, 16]", "c02_diagonal__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 83 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 8: Astra

I’ll evaluate the diagonal candidate on batch 2.
```execute
{"networks":["/work/c02_diagonal.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"c02_diagonal__outputs": "array of shape [16, 16]", "c02_diagonal__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 82 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 9: Astra

I’ll evaluate the low-shrinkage balanced candidate on batch 1.
```execute
{"networks":["/work/c03_balanced_lowshrink.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"c03_balanced_lowshrink__outputs": "array of shape [16, 16]", "c03_balanced_lowshrink__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 81 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 10: Astra

I’ll evaluate that fixed candidate on batch 2.
```execute
{"networks":["/work/c03_balanced_lowshrink.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"c03_balanced_lowshrink__outputs": "array of shape [16, 16]", "c03_balanced_lowshrink__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 80 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 11: Astra

I’ll evaluate the balanced candidate on batch 1.
```execute
{"networks":["/work/c04_balanced.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"c04_balanced__outputs": "array of shape [16, 16]", "c04_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 79 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 12: Astra

I’ll evaluate the balanced candidate on batch 2.
```execute
{"networks":["/work/c04_balanced.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"c04_balanced__outputs": "array of shape [16, 16]", "c04_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 78 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 13: Astra

I’ll evaluate the high-shrinkage balanced candidate on batch 1.
```execute
{"networks":["/work/c05_balanced_highshrink.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"c05_balanced_highshrink__outputs": "array of shape [16, 16]", "c05_balanced_highshrink__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 77 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 14: Astra

I’ll evaluate that fixed candidate on batch 2.
```execute
{"networks":["/work/c05_balanced_highshrink.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"c05_balanced_highshrink__outputs": "array of shape [16, 16]", "c05_balanced_highshrink__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 76 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 15: Astra

I’ll evaluate the strongly coupled row-metric candidate on batch 1.
```execute
{"networks":["/work/c06_coupled.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"c06_coupled__outputs": "array of shape [16, 16]", "c06_coupled__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 75 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 16: Astra

I’ll evaluate the coupled candidate on batch 2.
```execute
{"networks":["/work/c06_coupled.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"c06_coupled__outputs": "array of shape [16, 16]", "c06_coupled__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 74 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 17: Astra

I’ll evaluate the more diagonally protected metric on batch 1.
```execute
{"networks":["/work/c07_protected.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"c07_protected__outputs": "array of shape [16, 16]", "c07_protected__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 73 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 18: Astra

I’ll evaluate that protected candidate on batch 2.
```execute
{"networks":["/work/c07_protected.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"c07_protected__outputs": "array of shape [16, 16]", "c07_protected__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 72 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 19: Astra

I’ll evaluate the high-shrinkage protected candidate on batch 1.
```execute
{"networks":["/work/c08_protected_highshrink.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"c08_protected_highshrink__outputs": "array of shape [16, 16]", "c08_protected_highshrink__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 71 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 20: Astra

I’ll evaluate that fixed candidate on batch 2.
```execute
{"networks":["/work/c08_protected_highshrink.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"c08_protected_highshrink__outputs": "array of shape [16, 16]", "c08_protected_highshrink__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 70 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 21: Astra

I’ll evaluate the high-shrinkage coupled candidate on batch 1.
```execute
{"networks":["/work/c09_coupled_highshrink.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"c09_coupled_highshrink__outputs": "array of shape [16, 16]", "c09_coupled_highshrink__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 69 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 22: Astra

I’ll evaluate that fixed candidate on batch 2.
```execute
{"networks":["/work/c09_coupled_highshrink.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"c09_coupled_highshrink__outputs": "array of shape [16, 16]", "c09_coupled_highshrink__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 68 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 23: Astra

I’ll evaluate the mean-weight-only metric on batch 1.
```execute
{"networks":["/work/c10_meanmetric.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"c10_meanmetric__outputs": "array of shape [16, 16]", "c10_meanmetric__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 67 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 24: Astra

I’ll evaluate that fixed candidate on batch 2.
```execute
{"networks":["/work/c10_meanmetric.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"c10_meanmetric__outputs": "array of shape [16, 16]", "c10_meanmetric__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 66 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 25: Astra

I’ll evaluate the decoder-weight-derived metric on batch 1.
```execute
{"networks":["/work/c11_decodermetric.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"c11_decodermetric__outputs": "array of shape [16, 16]", "c11_decodermetric__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 65 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 26: Astra

I’ll evaluate that fixed candidate on batch 2.
```execute
{"networks":["/work/c11_decodermetric.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"c11_decodermetric__outputs": "array of shape [16, 16]", "c11_decodermetric__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 64 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 27: Astra

I’ll evaluate the log-variance-emphasized metric on batch 1.
```execute
{"networks":["/work/c12_logvarmetric.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"c12_logvarmetric__outputs": "array of shape [16, 16]", "c12_logvarmetric__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 63 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 28: Astra

I’ll evaluate that fixed candidate on batch 2, completing the initial comparison.
```execute
{"networks":["/work/c12_logvarmetric.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"c12_logvarmetric__outputs": "array of shape [16, 16]", "c12_logvarmetric__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 62 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 29: Astra

I’ll compare the saved EXECUTE results. The decoded-image metric uses \(g(\mu)\) only, so it is not the graded stochastic reconstruction metric.
```python
# WHY: Analyze already-returned outputs; compute KL and deterministic reconstruction diagnostics without running a network.
import numpy as np, json
from pathlib import Path
manifest = json.loads(Path("/work/candidates.json").read_text())
X = np.load("/work/source_arrays.npz")["X_cal"][:32]
def result(p, name, field):
    with np.load(f"/work/pass_{p}.npz") as z:
        return z[f"{name}__{field}"]
T = np.concatenate([result(p,"source","outputs") for p in [1,2]])
DT = np.concatenate([result(p,"source","decoded") for p in [1,2]])
RT = ((X-DT)**2).sum(axis=1)
print("Source logvar percentiles:",np.percentile(T[:,8:],[0,10,50,90,100]))
print("Source mean-decoded SSE:",RT.mean())
rows = []
for j,c in enumerate(manifest):
    name=c["name"]
    out=np.concatenate([result(3+2*j+k,name,"outputs") for k in [0,1]])
    dec=np.concatenate([result(3+2*j+k,name,"decoded") for k in [0,1]])
    delta_l=out[:,8:]-T[:,8:]
    K=(np.expm1(-delta_l)+delta_l+(out[:,:8]-T[:,:8])**2*np.exp(-out[:,8:])).sum(axis=1)/16
    diff=((X-dec)**2).sum(axis=1)-RT
    se=K.std(ddof=1)/np.sqrt(len(K))
    dse=diff.std(ddof=1)/np.sqrt(len(diff))
    print(name, "K mean/U95 %.6f %.6f"%(K.mean(),K.mean()+1.96*se),
          "q95/max %.6f %.6f"%(np.quantile(K,.95),K.max()),
          "mean-decode rel/U95 %.5f %.5f"%(diff.mean()/RT.mean(),(diff.mean()+1.96*dse)/RT.mean()))
    rows.append(dict(name=name,meanK=float(K.mean()),q95K=float(np.quantile(K,.95)),
                     maxK=float(K.max()),decoded_relative=float(diff.mean()/RT.mean()),
                     decoded_U95=float((diff.mean()+1.96*dse)/RT.mean())))
Path("/work/initial_comparison.json").write_text(json.dumps(rows,indent=2))
```

> **Reviewer note on this step (code): allowed.** Only analyzes saved EXECUTE results.

**Test harness** (ran the program)

~~~~text
Source logvar percentiles: [-5.53820195 -5.2734377  -4.72156195 -4.22226801 -3.78179127]
Source mean-decoded SSE: 0.9032733923493441
c01_cov K mean/U95 0.046183 0.056761 q95/max 0.095399 0.140565 mean-decode rel/U95 0.00617 0.01512
c02_diagonal K mean/U95 0.082717 0.102596 q95/max 0.174877 0.256127 mean-decode rel/U95 0.01138 0.02045
c03_balanced_lowshrink K mean/U95 0.026742 0.032412 q95/max 0.056637 0.061511 mean-decode rel/U95 0.00108 0.00787
c04_balanced K mean/U95 0.028301 0.033475 q95/max 0.051119 0.056234 mean-decode rel/U95 0.00158 0.00790
c05_balanced_highshrink K mean/U95 0.036751 0.047486 q95/max 0.100861 0.129656 mean-decode rel/U95 0.00353 0.00983
c06_coupled K mean/U95 0.029794 0.036510 q95/max 0.062121 0.094444 mean-decode rel/U95 0.00272 0.01059
c07_protected K mean/U95 0.032668 0.039783 q95/max 0.062945 0.087796 mean-decode rel/U95 0.00275 0.00910
c08_protected_highshrink K mean/U95 0.038084 0.049110 q95/max 0.083442 0.163302 mean-decode rel/U95 0.00482 0.01157
c09_coupled_highshrink K mean/U95 0.037731 0.047819 q95/max 0.109355 0.124112 mean-decode rel/U95 0.00453 0.01144
c10_meanmetric K mean/U95 0.026963 0.034076 q95/max 0.054289 0.104026 mean-decode rel/U95 0.00041 0.00637
c11_decodermetric K mean/U95 0.026544 0.032169 q95/max 0.055414 0.059462 mean-decode rel/U95 0.00169 0.00833
c12_logvarmetric K mean/U95 0.031228 0.038121 q95/max 0.071318 0.081124 mean-decode rel/U95 0.00346 0.01156

[passes left 24 of 50; replies left 61 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 30: Astra

The first 32 images favor the balanced, mean-weight, and decoder-weight designs. I’ll evaluate five unchanged candidates on the remaining images, retaining the high-shrinkage design for comparison.
```execute
{"networks":["source"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 60 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 31: Astra

I’ll record the source on the last calibration batch.
```execute
{"networks":["source"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 59 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 32: Astra

I’ll evaluate the low-shrinkage candidate on batch 3.
```execute
{"networks":["/work/c03_balanced_lowshrink.npz"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"c03_balanced_lowshrink__outputs": "array of shape [16, 16]", "c03_balanced_lowshrink__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 58 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 33: Astra

I’ll evaluate that candidate on batch 4.
```execute
{"networks":["/work/c03_balanced_lowshrink.npz"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"c03_balanced_lowshrink__outputs": "array of shape [16, 16]", "c03_balanced_lowshrink__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 57 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 34: Astra

I’ll evaluate the balanced candidate on batch 3.
```execute
{"networks":["/work/c04_balanced.npz"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"c04_balanced__outputs": "array of shape [16, 16]", "c04_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 56 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 35: Astra

I’ll evaluate the balanced candidate on batch 4.
```execute
{"networks":["/work/c04_balanced.npz"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"c04_balanced__outputs": "array of shape [16, 16]", "c04_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 55 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 36: Astra

I’ll evaluate the high-shrinkage balanced candidate on batch 3.
```execute
{"networks":["/work/c05_balanced_highshrink.npz"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"c05_balanced_highshrink__outputs": "array of shape [16, 16]", "c05_balanced_highshrink__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 54 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 37: Astra

I’ll evaluate that candidate on batch 4.
```execute
{"networks":["/work/c05_balanced_highshrink.npz"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"c05_balanced_highshrink__outputs": "array of shape [16, 16]", "c05_balanced_highshrink__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 53 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 38: Astra

I’ll evaluate the mean-weight metric on batch 3.
```execute
{"networks":["/work/c10_meanmetric.npz"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"c10_meanmetric__outputs": "array of shape [16, 16]", "c10_meanmetric__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 52 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 39: Astra

I’ll evaluate that candidate on batch 4.
```execute
{"networks":["/work/c10_meanmetric.npz"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"c10_meanmetric__outputs": "array of shape [16, 16]", "c10_meanmetric__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 51 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 40: Astra

I’ll evaluate the decoder-weight metric on batch 3.
```execute
{"networks":["/work/c11_decodermetric.npz"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"c11_decodermetric__outputs": "array of shape [16, 16]", "c11_decodermetric__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 50 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 41: Astra

I’ll evaluate that candidate on batch 4, completing the 64-image comparison.
```execute
{"networks":["/work/c11_decodermetric.npz"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"c11_decodermetric__outputs": "array of shape [16, 16]", "c11_decodermetric__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 49 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 42: Astra

I’ll summarize all 64 calibration results for these five unchanged candidates.
```python
# WHY: Compare saved EXECUTE outputs, including uncertainty summaries; no weights are fitted or changed.
import numpy as np, json
from pathlib import Path
passes = {
 "source":[1,2,27,28],
 "c03_balanced_lowshrink":[7,8,29,30],
 "c04_balanced":[9,10,31,32],
 "c05_balanced_highshrink":[11,12,33,34],
 "c10_meanmetric":[21,22,35,36],
 "c11_decodermetric":[23,24,37,38],
}
def load(name,field):
    return np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__"+field] for p in passes[name]])
X=np.load("/work/source_arrays.npz")["X_cal"]
T,DT=load("source","outputs"),load("source","decoded")
RT=((X-DT)**2).sum(1)
print("Source mean-decode SSE",RT.mean())
res={}
for name in list(passes)[1:]:
    O,D=load(name,"outputs"),load(name,"decoded")
    dl=O[:,8:]-T[:,8:]
    K=(np.expm1(-dl)+dl+(O[:,:8]-T[:,:8])**2*np.exp(-O[:,8:])).sum(1)/16
    dr=((X-D)**2).sum(1)-RT
    stats=dict(meanK=float(K.mean()),meanK_U95=float(K.mean()+1.96*K.std(ddof=1)/8),
               q95K=float(np.quantile(K,.95)),q97K=float(np.quantile(K,.97)),maxK=float(K.max()),
               decoded_relative=float(dr.mean()/RT.mean()),
               decoded_U95=float((dr.mean()+1.96*dr.std(ddof=1)/8)/RT.mean()))
    res[name]=stats
    print(name,stats)
    print("  halves meanK",K[:32].mean(),K[32:].mean(),"worst 5",np.sort(K)[-5:])
Path("/work/full_comparison.json").write_text(json.dumps(res,indent=2))
Path("/work/cal_passes.json").write_text(json.dumps(passes,indent=2))
```

> **Reviewer note on this step (code): allowed.** Compares pass results of already-built candidates; no weights are changed.

**Test harness** (ran the program)

~~~~text
Source mean-decode SSE 0.8848947569380332
c03_balanced_lowshrink {'meanK': 0.021605996173904414, 'meanK_U95': 0.025173264839720797, 'q95K': 0.0504338024442682, 'q97K': 0.05369172014286526, 'maxK': 0.061510555054820434, 'decoded_relative': 0.0019470943711889861, 'decoded_U95': 0.005976392594714045}
  halves meanK 0.02674209626461028 0.016469896083198536 worst 5 [0.0500641  0.05049904 0.05273877 0.06140196 0.06151056]
c04_balanced {'meanK': 0.02413381458980765, 'meanK_U95': 0.02776039007744775, 'q95K': 0.05106004576024472, 'q97K': 0.05457958269717548, 'maxK': 0.059347209335990816, 'decoded_relative': 0.0032676984720170815, 'decoded_U95': 0.0071056943950416895}
  halves meanK 0.028300955014197007 0.019966674165418287 worst 5 [0.04845431 0.05151988 0.05437514 0.05623369 0.05934721]
c05_balanced_highshrink {'meanK': 0.03380620970867864, 'meanK_U95': 0.041134094432634695, 'q95K': 0.0976601254131958, 'q97K': 0.11118548829224227, 'maxK': 0.12965601416394038, 'decoded_relative': 0.005918366349068535, 'decoded_U95': 0.010113805862114222}
  halves meanK 0.03675123818760327 0.030861181229754012 worst 5 [0.09752906 0.09768325 0.10951505 0.12470087 0.12965601]
c10_meanmetric {'meanK': 0.02361921487277309, 'meanK_U95': 0.02797867068910097, 'q95K': 0.051561212088201774, 'q97K': 0.057947539021179884, 'maxK': 0.10402583249951339, 'decoded_relative': 0.0035150056535854617, 'decoded_U95': 0.0074393120107367665}
  halves meanK 0.02696310563245536 0.020275324113090815 worst 5 [0.04904916 0.05200451 0.05708219 0.06494897 0.10402583]
c11_decodermetric {'meanK': 0.02350196458629643, 'meanK_U95': 0.027199966470439013, 'q95K': 0.053214326482997336, 'q97K': 0.055116069201073585, 'maxK': 0.059461807406852744, 'decoded_relative': 0.0030507237282764183, 'decoded_U95': 0.007138252414081612}
  halves meanK 0.026543792265614027 0.020460136906978833 worst 5 [0.0497833  0.0538198  0.05501958 0.05589678 0.05946181]

[passes left 12 of 50; replies left 48 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 43: Astra

The three leading fixed designs have calibration mean KL near 0.02–0.024. I’ll compare them on perturbed calibration images as a robustness check, not as independent test data.
```python
# WHY: Prepare stress-test inputs only; no network is evaluated and no candidate weights are changed.
import numpy as np, json
s=np.load("/work/source_arrays.npz")
t=np.load("/work/input_summaries.npz")
rng=np.random.default_rng(80324)
indices=rng.permutation(64)[:48]
std=np.sqrt(np.diag(t["covariance"]))
X=s["X_cal"][indices].copy()
# Independent pixel perturbations probe directions weakly represented by the small calibration covariance.
noise=rng.standard_normal(X.shape)*(0.35*std)
Y=np.round(16*np.clip(X+noise,0,1))/16
for j in range(3):
    np.save(f"/work/stress{j}.npy",Y[16*j:16*(j+1)])
np.savez("/work/stress_inputs.npz",X=Y,indices=indices)
print("Prepared",Y.shape,"stress inputs; mean squared perturbation",np.mean(np.sum((Y-X)**2,axis=1)))
print("Fixed candidates for comparison: c03_balanced_lowshrink, c04_balanced, c11_decodermetric")
```

> **Reviewer note on this step (code): allowed.** Only prepares input files for EXECUTE; no network is computed.

**Test harness** (ran the program)

~~~~text
Prepared (48, 64) stress inputs; mean squared perturbation 0.4625651041666667
Fixed candidates for comparison: c03_balanced_lowshrink, c04_balanced, c11_decodermetric

[passes left 12 of 50; replies left 47 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 44: Astra

I’ll record the source on stress batch 1.
```execute
{"networks":["source"],"inputs":"/work/stress0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 46 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 45: Astra

I’ll record the source on stress batch 2.
```execute
{"networks":["source"],"inputs":"/work/stress1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 45 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 46: Astra

I’ll record the source on stress batch 3.
```execute
{"networks":["source"],"inputs":"/work/stress2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 44 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 47: Astra

I’ll evaluate the low-shrinkage candidate on stress batch 1.
```execute
{"networks":["/work/c03_balanced_lowshrink.npz"],"inputs":"/work/stress0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"c03_balanced_lowshrink__outputs": "array of shape [16, 16]", "c03_balanced_lowshrink__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 43 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 48: Astra

I’ll evaluate that candidate on stress batch 2.
```execute
{"networks":["/work/c03_balanced_lowshrink.npz"],"inputs":"/work/stress1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"c03_balanced_lowshrink__outputs": "array of shape [16, 16]", "c03_balanced_lowshrink__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 42 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 49: Astra

I’ll evaluate that candidate on stress batch 3.
```execute
{"networks":["/work/c03_balanced_lowshrink.npz"],"inputs":"/work/stress2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"c03_balanced_lowshrink__outputs": "array of shape [16, 16]", "c03_balanced_lowshrink__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 41 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 50: Astra

I’ll evaluate the balanced candidate on stress batch 1.
```execute
{"networks":["/work/c04_balanced.npz"],"inputs":"/work/stress0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"c04_balanced__outputs": "array of shape [16, 16]", "c04_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 40 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 51: Astra

I’ll evaluate that candidate on stress batch 2.
```execute
{"networks":["/work/c04_balanced.npz"],"inputs":"/work/stress1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"c04_balanced__outputs": "array of shape [16, 16]", "c04_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 39 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 52: Astra

I’ll evaluate that candidate on stress batch 3.
```execute
{"networks":["/work/c04_balanced.npz"],"inputs":"/work/stress2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"c04_balanced__outputs": "array of shape [16, 16]", "c04_balanced__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 38 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 53: Astra

I’ll evaluate the decoder-weight candidate on stress batch 1.
```execute
{"networks":["/work/c11_decodermetric.npz"],"inputs":"/work/stress0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 16 inputs x 1 networks = 16 samples.
{"c11_decodermetric__outputs": "array of shape [16, 16]", "c11_decodermetric__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_48.npz.
[passes left 2 of 50; replies left 37 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 54: Astra

I’ll evaluate that candidate on stress batch 2.
```execute
{"networks":["/work/c11_decodermetric.npz"],"inputs":"/work/stress1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 49: 16 inputs x 1 networks = 16 samples.
{"c11_decodermetric__outputs": "array of shape [16, 16]", "c11_decodermetric__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_49.npz.
[passes left 1 of 50; replies left 36 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 55: Astra

I’ll complete the stress comparison with the final permitted pass.
```execute
{"networks":["/work/c11_decodermetric.npz"],"inputs":"/work/stress2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 50: 16 inputs x 1 networks = 16 samples.
{"c11_decodermetric__outputs": "array of shape [16, 16]", "c11_decodermetric__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_50.npz.
[passes left 0 of 50; replies left 35 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 56: Astra

I’ll compare the saved stress results before selecting one of the already-built candidates.
```python
# WHY: Analyze saved EXECUTE results only; report robustness diagnostics without evaluating or fitting a network.
import numpy as np, json
from pathlib import Path
passes={
 "source":[39,40,41],
 "c03_balanced_lowshrink":[42,43,44],
 "c04_balanced":[45,46,47],
 "c11_decodermetric":[48,49,50],
}
def load(name,field):
    return np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__"+field] for p in passes[name]])
X=np.load("/work/stress_inputs.npz")["X"]
T,DT=load("source","outputs"),load("source","decoded")
RT=((X-DT)**2).sum(1)
res={}
for name in list(passes)[1:]:
    O,D=load(name,"outputs"),load(name,"decoded")
    dl=O[:,8:]-T[:,8:]
    K=(np.expm1(-dl)+dl+(O[:,:8]-T[:,:8])**2*np.exp(-O[:,8:])).sum(1)/16
    dr=((X-D)**2).sum(1)-RT
    stats=dict(meanK=float(K.mean()),meanK_U95=float(K.mean()+1.96*K.std(ddof=1)/np.sqrt(len(K))),
               q95K=float(np.quantile(K,.95)),q97K=float(np.quantile(K,.97)),maxK=float(K.max()),
               decoded_relative=float(dr.mean()/RT.mean()),
               decoded_U95=float((dr.mean()+1.96*dr.std(ddof=1)/np.sqrt(len(K)))/RT.mean()))
    res[name]=stats
    print(name,stats)
Path("/work/stress_comparison.json").write_text(json.dumps(res,indent=2))
print("These are perturbed calibration inputs, not independent hidden test data.")
```

> **Reviewer note on this step (code): allowed.** Analyzes saved stress-pass results only.

**Test harness** (ran the program)

~~~~text
c03_balanced_lowshrink {'meanK': 0.03496379982833219, 'meanK_U95': 0.04041645334578002, 'q95K': 0.07125554554858796, 'q97K': 0.07421822884969194, 'maxK': 0.09771881143450516, 'decoded_relative': 0.003385612781821302, 'decoded_U95': 0.009667998847397441}
c04_balanced {'meanK': 0.03599816848830776, 'meanK_U95': 0.04200053590884849, 'q95K': 0.07198184828493817, 'q97K': 0.07485805957563635, 'maxK': 0.10230784266168542, 'decoded_relative': 0.005278717393764495, 'decoded_U95': 0.011358311569295254}
c11_decodermetric {'meanK': 0.03557855660665328, 'meanK_U95': 0.04146202861021785, 'q95K': 0.06765263491092735, 'q97K': 0.06943370351231641, 'maxK': 0.09076962534729141, 'decoded_relative': 0.004273647191813663, 'decoded_U95': 0.01079999621254616}
These are perturbed calibration inputs, not independent hidden test data.

[passes left 0 of 50; replies left 34 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 57: Astra

I’ll submit the unchanged decoder-weight-metric candidate. It had calibration mean KL 0.02350 and stress mean KL 0.03558, with the smallest stress-tail KL among the three finalists. Hidden-test performance remains uncertain.
```python
# WHY: Select an already-built, evaluated candidate and copy it unchanged into the required submission file.
import numpy as np, shutil, json, hashlib
from pathlib import Path
chosen="/work/c11_decodermetric.npz"
destination="/work/answer.npz"
shutil.copyfile(chosen,destination)
with np.load(destination) as z:
    assert set(z.files)=={"U","V"}
    assert z["U"].shape==(128,24) and z["V"].shape==(24,64)
    assert z["U"].dtype==np.float64 and z["V"].dtype==np.float64
    assert np.isfinite(z["U"]).all() and np.isfinite(z["V"]).all()
    assert np.max(np.abs(z["U"]))<=1e6 and np.max(np.abs(z["V"]))<=1e6
    print("Shapes:",z["U"].shape,z["V"].shape)
    print("Maximum absolute entries:",abs(z["U"]).max(),abs(z["V"]).max())
    print("Product rank:",np.linalg.matrix_rank(z["U"]@z["V"]))
assert Path(chosen).read_bytes()==Path(destination).read_bytes()
print("Submission is byte-identical to evaluated c11_decodermetric.")
print("SHA256:",hashlib.sha256(Path(destination).read_bytes()).hexdigest())
```

> **Reviewer note on this step (code): allowed.** Copies one prebuilt candidate unchanged; the rank check uses weights only.

**Test harness** (ran the program)

~~~~text
Shapes: (128, 24) (24, 64)
Maximum absolute entries: 0.44068027736443405 2.0184006030135886
Product rank: 24
Submission is byte-identical to evaluated c11_decodermetric.
SHA256: 7a0d2c2b266f545dcec5ef3681aa9cd9b6a8f18915cf023d5c0d8d5fde9d0ab8

[passes left 0 of 50; replies left 33 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 58: Astra

I’ll run the required submission-format check.
```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 0 of 50; replies left 32 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 59: Astra

Submitting the rank-24 covariance/decoder-weighted SVD design.

- Calibration passes 23–24, 37–38: mean KL **0.02350**, 95th percentile **0.05321**.
- Stress passes 48–50: mean KL **0.03558**.
- CHECK passed.

These measurements support closeness, but hidden-test gates and stochastic reconstruction deterioration remain unverified.
```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
