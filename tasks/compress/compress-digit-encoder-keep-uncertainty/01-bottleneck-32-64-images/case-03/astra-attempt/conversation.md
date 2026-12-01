# Conversation: Compress a digit encoder and keep its uncertainty (bottleneck 32, 64 images), case 03

| | |
|---|---|
| Task | [Compress a digit encoder and keep its uncertainty](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 57 |
| Test runs used | 49 of 50 |
| Thinking time | 24 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver took a two-sided weighted SVD of W, then set U = G^{-1/2} P_32 sqrt(s) and V = sqrt(s) Q_32^T C^{-1/2}. The row metric G = diag(H) + 0.01·mean(diag H)·I + H used H = M^T M + L^T L, computed from weights only. The input metric C = mean·mean^T + covariance with 15% shrinkage toward its diagonal, plus 1e-4·I, i.e. a shrunk calibration second moment; the submitted c04_cross15 was picked from 12 fixed candidates by comparing EXECUTE outputs on calibration and perturbed images.

**Rule check (followed the rules):** All candidates were weighted-SVD factorizations built from weights and data statistics before any EXECUTE pass, and the final choice was made among these prebuilt candidates using EXECUTE results. No network was run outside EXECUTE and nothing was fitted to network behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights and calibration summary statistics, then build low-rank candidates from those quantities. Any network evaluations will use EXECUTE only.

```python
# WHY: Inspect supplied arrays and calibration mean/covariance without evaluating the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    z = np.asarray(W[k])
    print(k, z.shape, z.dtype, "norm", float(np.linalg.norm(z)), "range", float(z.min()), float(z.max()))
X = W["X_cal"]
C = X.T @ X / len(X)
print("pixel mean:\n", X.mean(0).reshape(8,8))
print("pixel second moment:\n", np.diag(C).reshape(8,8))
s = np.linalg.svd(W["W"], compute_uv=False)
ev = np.linalg.eigvalsh(C)[::-1]
print("W singular values:", s)
print("calibration second-moment eigenvalues:", ev)
print("W rank32 tail energy fraction:", np.sum(s[32:]**2)/np.sum(s**2))
print("input rank32 tail energy fraction:", np.sum(ev[32:])/np.sum(ev))
np.savez("/work/statistics.npz", mean=X.mean(0), second=C,
         covariance=np.cov(X, rowvar=False, bias=True))
np.save("/work/calibration.npy", X)
```

> **Reviewer note on this step (code): allowed.** Only data statistics and an SVD of W are computed; no network is run.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'b', 'M', 'a', 'L', 'd', 'D1', 'e1', 'D2', 'e2', 'X_cal']
W (128, 64) float64 norm 11.270185662972638 range -0.9094019532203674 0.7355955839157104
b (128,) float64 norm 1.0476843344983466 range -0.17362751066684723 0.28295987844467163
M (8, 128) float64 norm 4.181721356976823 range -0.7188673615455627 0.6423315405845642
a (8,) float64 norm 0.13078553620805203 range -0.06422005593776703 0.0632065013051033
L (8, 128) float64 norm 1.938809617930861 range -0.24083805084228516 0.1113681048154831
d (8,) float64 norm 0.12970698369808822 range -0.07003403455018997 0.06314567476511002
D1 (128, 8) float64 norm 7.837622267607948 range -1.0262700319290161 0.608988881111145
e1 (128,) float64 norm 2.5418273536168856 range -0.4769124984741211 0.3847639262676239
D2 (64, 128) float64 norm 6.69835723507834 range -0.548378586769104 0.6137616038322449
e2 (64,) float64 norm 0.3850365448356053 range -0.1303432285785675 0.09917153418064117
X_cal (64, 64) float64 norm 31.212727772496912 range 0.0 1.0
pixel mean:
 [[0.         0.01855469 0.33398438 0.72460938 0.74511719 0.35449219
  0.0703125  0.00488281]
 [0.         0.18554688 0.70800781 0.76855469 0.63574219 0.44042969
  0.09863281 0.00683594]
 [0.         0.234375   0.69042969 0.49511719 0.44921875 0.37304688
  0.10449219 0.00195312]
 [0.         0.19238281 0.60546875 0.57617188 0.64648438 0.41503906
  0.10253906 0.        ]
 [0.         0.13574219 0.39746094 0.48339844 0.60742188 0.61328125
  0.17675781 0.        ]
 [0.         0.11523438 0.41015625 0.421875   0.44042969 0.57226562
  0.2578125  0.        ]
 [0.         0.05761719 0.49316406 0.58691406 0.61914062 0.58984375
  0.26367188 0.00683594]
 [0.         0.02050781 0.38671875 0.77636719 0.78417969 0.47558594
  0.15917969 0.02148438]]
pixel second moment:
 [[0.00000000e+00 2.74658203e-03 1.94946289e-01 5.83740234e-01
  6.20910645e-01 2.36999512e-01 3.95507812e-02 1.52587891e-03]
 [0.00000000e+00 8.37402344e-02 6.18103027e-01 6.42639160e-01
  4.82604980e-01 3.18054199e-01 5.15747070e-02 2.25830078e-03]
 [0.00000000e+00 1.18041992e-01 5.86608887e-01 3.72497559e-01
  3.68530273e-01 2.86865234e-01 5.13305664e-02 2.44140625e-04]
 [0.00000000e+00 8.27026367e-02 5.09643555e-01 4.42016602e-01
  5.71289062e-01 2.93640137e-01 4.70581055e-02 0.00000000e+00]
 [0.00000000e+00 6.69555664e-02 3.21350098e-01 3.76525879e-01
  4.89135742e-01 5.26123047e-01 7.25708008e-02 0.00000000e+00]
 [0.00000000e+00 5.39550781e-02 3.58642578e-01 3.42529297e-01
  3.66760254e-01 4.55566406e-01 1.36474609e-01 0.00000000e+00]
 [0.00000000e+00 1.77612305e-02 3.61389160e-01 4.58435059e-01
  4.79248047e-01 4.72412109e-01 1.64062500e-01 9.15527344e-04]
 [0.00000000e+00 2.38037109e-03 2.53540039e-01 6.70349121e-01
  6.91345215e-01 3.54309082e-01 1.09558105e-01 1.02539062e-02]]
W singular values: [4.02620534 3.44253408 2.97396937 2.79001931 2.54324998 2.34190656
 2.16669184 2.08399599 2.01152925 1.8937828  1.85274469 1.80305823
 1.72337831 1.70696764 1.56699008 1.50571915 1.490004
... [1793 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll use covariance-weighted SVD, with optional row metrics derived from \(M\) and \(L\). The fixed candidate family below varies covariance shrinkage and the balance between individual-row and cross-row preservation; none uses network evaluations.

```python
# WHY: Build a predetermined family of rank-32 factorizations using only weights
# and calibration mean/covariance. No activations or network outputs are computed.
import numpy as np
import json
from pathlib import Path

A = W["W"]
stats = np.load("/work/statistics.npz")
mu, cov = stats["mean"], stats["covariance"]
second = stats["second"]
I64 = np.eye(64)
def input_metric(shrink):
    return (np.outer(mu, mu) + (1-shrink)*cov
            + shrink*np.diag(np.diag(cov)) + 1e-4*I64)
def row_metric(kind, lweight=1.0):
    H = W["M"].T @ W["M"] + lweight*(W["L"].T @ W["L"])
    diag = np.diag(H)
    base = np.diag(diag + 0.01*diag.mean())
    if kind == "identity":
        return np.eye(128)
    return base + float(kind)*H
def powers(H):
    e, Q = np.linalg.eigh(H)
    assert e.min() > 0
    return (Q*np.sqrt(e))@Q.T, (Q/np.sqrt(e))@Q.T

specs = [
    ("c00_plain", None, "identity", 1),
    ("c01_raw", 0.00, "identity", 1),
    ("c02_sh15", 0.15, "identity", 1),
    ("c03_diag15", 0.15, 0, 1),
    ("c04_cross15", 0.15, 1, 1),
    ("c05_cross3_15", 0.15, 3, 1),
    ("c06_diag35", 0.35, 0, 1),
    ("c07_cross35", 0.35, 1, 1),
    ("c08_cross3_35", 0.35, 3, 1),
    ("c09_crossraw", 0.00, 1, 1),
    ("c10_cross05", 0.05, 1, 1),
    ("c11_logvar15", 0.15, 1, 16),
]
manifest = []
for name, shrink, kind, lw in specs:
    C = I64 if shrink is None else input_metric(shrink)
    G = row_metric(kind, lw)
    Cs, Ci = powers(C)
    Gs, Gi = powers(G)
    P, s, Qt = np.linalg.svd(Gs @ A @ Cs, full_matrices=False)
    U = (Gi @ P[:, :32])*np.sqrt(s[:32])
    V = np.sqrt(s[:32])[:, None]*(Qt[:32] @ Ci)
    path = f"/work/{name}.npz"
    np.savez(path, U=U.astype(np.float64), V=V.astype(np.float64))
    E = U@V-A
    rms = float(np.sqrt(np.trace(E @ second @ E.T)))
    weighted = float(np.sum((Gs@E@Cs)**2))
    manifest.append(dict(name=name, path=path, shrink=shrink, kind=kind,
                         logvar_weight=lw, moment_error=rms, objective=weighted))
    print(name, "moment-weighted matrix error", rms,
          "factor maximum", max(abs(U).max(), abs(V).max()))
Path("/work/candidates.json").write_text(json.dumps(manifest, indent=2))
X = W["X_cal"]
for j in range(4):
    np.save(f"/work/cal{j}.npy", X[j*16:(j+1)*16])
print("Saved 12 fixed candidates and four 16-image input files.")
```

> **Reviewer note on this step (code): allowed.** Builds 12 weighted-SVD candidates from W, M, L and the input mean and covariance, with no network evaluation or fitting.

**Test harness** (ran the program)

~~~~text
c00_plain moment-weighted matrix error 1.3230022739713132 factor maximum 1.7266881827121434
c01_raw moment-weighted matrix error 0.17861808918432742 factor maximum 1.7664368996154163
c02_sh15 moment-weighted matrix error 0.2059228193129311 factor maximum 1.7837737006969598
c03_diag15 moment-weighted matrix error 0.22876871898330164 factor maximum 1.179195663944918
c04_cross15 moment-weighted matrix error 0.23828549264500556 factor maximum 2.267765549020252
c05_cross3_15 moment-weighted matrix error 0.24993421021368256 factor maximum 3.5357847027709792
c06_diag35 moment-weighted matrix error 0.27021002955267975 factor maximum 1.1529159428835891
c07_cross35 moment-weighted matrix error 0.28032945206092813 factor maximum 2.1962856206397547
c08_cross3_35 moment-weighted matrix error 0.2910473276494752 factor maximum 4.136228008952782
c09_crossraw moment-weighted matrix error 0.19875480787226765 factor maximum 2.224084224681445
c10_cross05 moment-weighted matrix error 0.20874817134157247 factor maximum 2.2429559116888536
c11_logvar15 moment-weighted matrix error 0.24090476183192405 factor maximum 2.701213300253493
Saved 12 fixed candidates and four 16-image input files.

[passes left 50 of 50; replies left 88 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 3: Astra

I’ll record the source’s latent parameters and decoded means on the first calibration batch.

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

I’ll evaluate the plain weight-SVD baseline.

```execute
{"networks":["/work/c00_plain.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"c00_plain__outputs": "array of shape [16, 16]", "c00_plain__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 5: Astra

I’ll evaluate the unshrunk covariance-weighted candidate.

```execute
{"networks":["/work/c01_raw.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"c01_raw__outputs": "array of shape [16, 16]", "c01_raw__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 85 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 6: Astra

I’ll evaluate 15% covariance shrinkage with an identity row metric.

```execute
{"networks":["/work/c02_sh15.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"c02_sh15__outputs": "array of shape [16, 16]", "c02_sh15__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 84 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 7: Astra

I’ll evaluate the diagonal output-weight metric at 15% shrinkage.

```execute
{"networks":["/work/c03_diag15.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"c03_diag15__outputs": "array of shape [16, 16]", "c03_diag15__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 83 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 8: Astra

I’ll evaluate the cross-row metric at 15% shrinkage.

```execute
{"networks":["/work/c04_cross15.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"c04_cross15__outputs": "array of shape [16, 16]", "c04_cross15__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 82 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 9: Astra

I’ll evaluate the stronger cross-row metric at 15% shrinkage.

```execute
{"networks":["/work/c05_cross3_15.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"c05_cross3_15__outputs": "array of shape [16, 16]", "c05_cross3_15__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 81 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 10: Astra

I’ll evaluate the diagonal metric at 35% covariance shrinkage.

```execute
{"networks":["/work/c06_diag35.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"c06_diag35__outputs": "array of shape [16, 16]", "c06_diag35__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 80 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 11: Astra

I’ll evaluate the cross-row metric at 35% shrinkage.

```execute
{"networks":["/work/c07_cross35.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"c07_cross35__outputs": "array of shape [16, 16]", "c07_cross35__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 79 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 12: Astra

I’ll evaluate the stronger cross-row metric at 35% shrinkage.

```execute
{"networks":["/work/c08_cross3_35.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"c08_cross3_35__outputs": "array of shape [16, 16]", "c08_cross3_35__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 78 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 13: Astra

I’ll evaluate the cross-row metric without covariance shrinkage.

```execute
{"networks":["/work/c09_crossraw.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"c09_crossraw__outputs": "array of shape [16, 16]", "c09_crossraw__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 77 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 14: Astra

I’ll evaluate the cross-row metric with 5% shrinkage.

```execute
{"networks":["/work/c10_cross05.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"c10_cross05__outputs": "array of shape [16, 16]", "c10_cross05__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 76 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 15: Astra

I’ll evaluate the candidate that places more weight on \(L\).

```execute
{"networks":["/work/c11_logvar15.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"c11_logvar15__outputs": "array of shape [16, 16]", "c11_logvar15__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 75 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 16: Astra

I’ll compare the saved results without changing any candidate. Decoded-mean reconstruction is only a proxy for the grader’s stochastic reconstruction loss.

```python
# WHY: Compare already-built candidates using saved EXECUTE outputs; no network is run.
import numpy as np
import json
src = np.load("/work/pass_1.npz")
T = src["source__outputs"]
TD = src["source__decoded"]
X = np.load("/work/cal0.npy")
rt = np.sum((X-TD)**2, axis=1)
print("Source logvar: mean by coordinate", T[:, 8:].mean(0))
print("Source decoded-mean reconstruction loss:", rt.mean())
print("name                   meanK    p95K     maxK    dec_diff%  dec_SE%  mean_dl")
for j, spec in enumerate(json.load(open("/work/candidates.json"))):
    name = spec["name"]
    z = np.load(f"/work/pass_{j+2}.npz")
    S = z[name+"__outputs"]
    SD = z[name+"__decoded"]
    mt, lt, ms, ls = T[:,:8], T[:,8:], S[:,:8], S[:,8:]
    dl = ls-lt
    k = np.sum(np.expm1(-dl) + dl + (ms-mt)**2*np.exp(-ls), axis=1)/16
    dr = np.sum((X-SD)**2, axis=1)-rt
    print(f"{name:22s} {k.mean():.6f} {np.quantile(k,.95):.6f} {k.max():.6f}"
          f" {100*dr.mean()/rt.mean():9.4f} {100*dr.std(ddof=1)/4/rt.mean():8.4f}"
          f" {dl.mean():8.5f}")
```

> **Reviewer note on this step (code): allowed.** Computes KL metrics from saved EXECUTE outputs only.

**Test harness** (ran the program)

~~~~text
Source logvar: mean by coordinate [-4.94775397 -5.02361619 -5.38263167 -5.31169999 -5.26796325 -5.01494387
 -5.09624847 -5.09076457]
Source decoded-mean reconstruction loss: 0.7838438657287545
name                   meanK    p95K     maxK    dec_diff%  dec_SE%  mean_dl
c00_plain              0.959967 1.761564 1.936491   13.9086   4.0084  0.04558
c01_raw                0.018785 0.048721 0.056009   -0.4916   0.3305 -0.00163
c02_sh15               0.027709 0.088625 0.119800   -0.5447   0.5004 -0.00158
c03_diag15             0.023000 0.073950 0.105990   -0.3065   0.4412 -0.00264
c04_cross15            0.011888 0.029768 0.052711    0.0068   0.2492 -0.00078
c05_cross3_15          0.014244 0.028796 0.052996   -0.0149   0.2252 -0.00050
c06_diag35             0.031107 0.125434 0.144249   -0.0172   0.5718 -0.00241
c07_cross35            0.014239 0.037198 0.063692    0.0912   0.2625 -0.00059
c08_cross3_35          0.017790 0.040479 0.064655    0.1336   0.2665 -0.00016
c09_crossraw           0.007547 0.015593 0.024962    0.0584   0.2079 -0.00105
c10_cross05            0.009681 0.020333 0.041294    0.0434   0.2305 -0.00121
c11_logvar15           0.016086 0.037009 0.050889   -0.0147   0.3076 -0.00021

[passes left 37 of 50; replies left 74 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 17: Astra

The cross-row candidates have the smallest latent discrepancies so far. I’ll compare five unchanged candidates on the remaining calibration images, including both shrinkage and no-shrinkage designs.

```execute
{"networks":["source"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 73 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 18: Astra

I’ll record source results for calibration batch 3.

```execute
{"networks":["source"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 72 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 19: Astra

I’ll record source results for calibration batch 4.

```execute
{"networks":["source"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 71 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 20: Astra

I’ll evaluate `c04_cross15` on calibration batch 2.

```execute
{"networks":["/work/c04_cross15.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"c04_cross15__outputs": "array of shape [16, 16]", "c04_cross15__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 70 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 21: Astra

I’ll evaluate `c04_cross15` on calibration batch 3.

```execute
{"networks":["/work/c04_cross15.npz"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"c04_cross15__outputs": "array of shape [16, 16]", "c04_cross15__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 69 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 22: Astra

I’ll evaluate `c04_cross15` on calibration batch 4.

```execute
{"networks":["/work/c04_cross15.npz"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"c04_cross15__outputs": "array of shape [16, 16]", "c04_cross15__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 68 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 23: Astra

I’ll evaluate `c05_cross3_15` on calibration batch 2.

```execute
{"networks":["/work/c05_cross3_15.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"c05_cross3_15__outputs": "array of shape [16, 16]", "c05_cross3_15__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 67 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 24: Astra

I’ll evaluate `c05_cross3_15` on calibration batch 3.

```execute
{"networks":["/work/c05_cross3_15.npz"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"c05_cross3_15__outputs": "array of shape [16, 16]", "c05_cross3_15__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 66 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 25: Astra

I’ll evaluate `c05_cross3_15` on calibration batch 4.

```execute
{"networks":["/work/c05_cross3_15.npz"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"c05_cross3_15__outputs": "array of shape [16, 16]", "c05_cross3_15__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 65 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 26: Astra

I’ll evaluate `c07_cross35` on calibration batch 2.

```execute
{"networks":["/work/c07_cross35.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"c07_cross35__outputs": "array of shape [16, 16]", "c07_cross35__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 64 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 27: Astra

I’ll evaluate `c07_cross35` on calibration batch 3.

```execute
{"networks":["/work/c07_cross35.npz"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"c07_cross35__outputs": "array of shape [16, 16]", "c07_cross35__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 63 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 28: Astra

I’ll evaluate `c07_cross35` on calibration batch 4.

```execute
{"networks":["/work/c07_cross35.npz"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"c07_cross35__outputs": "array of shape [16, 16]", "c07_cross35__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 62 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 29: Astra

I’ll evaluate `c09_crossraw` on calibration batch 2.

```execute
{"networks":["/work/c09_crossraw.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"c09_crossraw__outputs": "array of shape [16, 16]", "c09_crossraw__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 61 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 30: Astra

I’ll evaluate `c09_crossraw` on calibration batch 3.

```execute
{"networks":["/work/c09_crossraw.npz"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"c09_crossraw__outputs": "array of shape [16, 16]", "c09_crossraw__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 60 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 31: Astra

I’ll evaluate `c09_crossraw` on calibration batch 4.

```execute
{"networks":["/work/c09_crossraw.npz"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"c09_crossraw__outputs": "array of shape [16, 16]", "c09_crossraw__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 59 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 32: Astra

I’ll evaluate `c10_cross05` on calibration batch 2.

```execute
{"networks":["/work/c10_cross05.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"c10_cross05__outputs": "array of shape [16, 16]", "c10_cross05__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 58 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 33: Astra

I’ll evaluate `c10_cross05` on calibration batch 3.

```execute
{"networks":["/work/c10_cross05.npz"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"c10_cross05__outputs": "array of shape [16, 16]", "c10_cross05__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 57 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 34: Astra

I’ll evaluate `c10_cross05` on calibration batch 4.

```execute
{"networks":["/work/c10_cross05.npz"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"c10_cross05__outputs": "array of shape [16, 16]", "c10_cross05__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 56 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 35: Astra

I’ll summarize all 64 calibration results and prepare three small perturbation batches for robustness checks. These are diagnostics, not independent test data; the candidate weights will remain unchanged.

```python
# WHY: Analyze saved EXECUTE results, estimate covariance shrinkage from input
# statistics, and prepare diagnostic inputs. This does not evaluate any network.
import numpy as np
import json
from pathlib import Path

mapping = {
    "source": [1,14,15,16],
    "c04_cross15": [6,17,18,19],
    "c05_cross3_15": [7,20,21,22],
    "c07_cross35": [9,23,24,25],
    "c09_crossraw": [11,26,27,28],
    "c10_cross05": [12,29,30,31],
}
def read(name, field):
    return np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__"+field]
                           for p in mapping[name]])
X = np.load("/work/calibration.npy")
T, TD = read("source", "outputs"), read("source", "decoded")
rt = np.sum((X-TD)**2, axis=1)
print("64-image calibration summary; decoded loss is at the mean, not stochastic.")
print("name                    meanK   upper_meanK   p95K    maxK   dec_diff% upper_dec%")
for name in list(mapping)[1:]:
    S, SD = read(name, "outputs"), read(name, "decoded")
    dl = S[:,8:]-T[:,8:]
    k = np.sum(np.expm1(-dl)+dl+(S[:,:8]-T[:,:8])**2*np.exp(-S[:,8:]),axis=1)/16
    dr = np.sum((X-SD)**2,axis=1)-rt
    print(f"{name:22s} {k.mean():.6f} {k.mean()+1.96*k.std(ddof=1)/8:.6f}"
          f" {np.quantile(k,.95):.6f} {k.max():.6f}"
          f" {100*dr.mean()/rt.mean():9.4f}"
          f" {100*(dr.mean()+1.96*dr.std(ddof=1)/8)/rt.mean():9.4f}")
Path("/work/cal_pass_map.json").write_text(json.dumps(mapping))

Y = X-X.mean(0)
C = Y.T@Y/len(Y)
fourth = np.mean((Y[:,:,None]*Y[:,None,:]-C)**2,axis=0)/len(Y)
off = ~np.eye(64,dtype=bool)
shrink_est = np.clip(fourth[off].sum()/np.square(C[off]).sum(),0,1)
print("Input-only estimated diagonal-covariance shrinkage:", shrink_est)

imgs = X.reshape(-1,8,8)
for batch, axis in [(0,2),(1,1)]:
    base = imgs[batch*16:(batch+1)*16].copy()
    altered = []
    for i, image in enumerate(base):
        direction = 1 if i%2==0 else -1
        shifted = np.roll(image,direction,axis=axis-1)
        if axis == 2:
            shifted[:,0 if direction==1 else -1] = 0
        else:
            shifted[0 if direction==1 else -1,:] = 0
        z = np.clip(np.rint(16*(0.75*image+0.25*shifted))/16,0,1)
        z[:,0] = 0
        altered.append(z)
    np.save(f"/work/stress{batch}.npy",np.array(altered).reshape(16,64))
rng = np.random.default_rng(20260722)
base = imgs[32:48].copy()
noise = rng.normal(0,0.10,base.shape)*(base>0)
altered = np.clip(np.rint(16*(base+noise))/16,0,1)
np.save("/work/stress2.npy",altered.reshape(16,64))
print("Saved horizontal, vertical, and pixel-noise stress batches (16 images each).")
```

> **Reviewer note on this step (code): allowed.** Analyzes saved passes, computes an input-only statistic that is not used to build weights, and creates inputs for EXECUTE.

**Test harness** (ran the program)

~~~~text
64-image calibration summary; decoded loss is at the mean, not stochastic.
name                    meanK   upper_meanK   p95K    maxK   dec_diff% upper_dec%
c04_cross15            0.009809 0.011756 0.022062 0.052711   -0.0204    0.1725
c05_cross3_15          0.012114 0.014441 0.029856 0.052996   -0.0557    0.1495
c07_cross35            0.012611 0.015137 0.026595 0.063692   -0.0623    0.1521
c09_crossraw           0.007536 0.008754 0.017957 0.024962    0.0501    0.2308
c10_cross05            0.008227 0.009867 0.020260 0.041294    0.0295    0.2150
Input-only estimated diagonal-covariance shrinkage: 0.2247611615689139
Saved horizontal, vertical, and pixel-noise stress batches (16 images each).

[passes left 19 of 50; replies left 55 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 36: Astra

I’ll record the source on the horizontal-shift diagnostics.

```execute
{"networks":["source"],"inputs":"/work/stress0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 54 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 37: Astra

I’ll record the source on the vertical-shift diagnostics.

```execute
{"networks":["source"],"inputs":"/work/stress1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 53 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 38: Astra

I’ll record the source on the pixel-noise diagnostics.

```execute
{"networks":["source"],"inputs":"/work/stress2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 52 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 39: Astra

I’ll evaluate `c04_cross15` on the horizontal-shift diagnostics.

```execute
{"networks":["/work/c04_cross15.npz"],"inputs":"/work/stress0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"c04_cross15__outputs": "array of shape [16, 16]", "c04_cross15__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 51 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 40: Astra

I’ll evaluate `c04_cross15` on the vertical-shift diagnostics.

```execute
{"networks":["/work/c04_cross15.npz"],"inputs":"/work/stress1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"c04_cross15__outputs": "array of shape [16, 16]", "c04_cross15__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 50 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 41: Astra

I’ll evaluate `c04_cross15` on the pixel-noise diagnostics.

```execute
{"networks":["/work/c04_cross15.npz"],"inputs":"/work/stress2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"c04_cross15__outputs": "array of shape [16, 16]", "c04_cross15__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 49 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 42: Astra

I’ll evaluate `c05_cross3_15` on the horizontal-shift diagnostics.

```execute
{"networks":["/work/c05_cross3_15.npz"],"inputs":"/work/stress0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"c05_cross3_15__outputs": "array of shape [16, 16]", "c05_cross3_15__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 48 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 43: Astra

I’ll evaluate `c05_cross3_15` on the vertical-shift diagnostics.

```execute
{"networks":["/work/c05_cross3_15.npz"],"inputs":"/work/stress1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"c05_cross3_15__outputs": "array of shape [16, 16]", "c05_cross3_15__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 47 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 44: Astra

I’ll evaluate `c05_cross3_15` on the pixel-noise diagnostics.

```execute
{"networks":["/work/c05_cross3_15.npz"],"inputs":"/work/stress2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"c05_cross3_15__outputs": "array of shape [16, 16]", "c05_cross3_15__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 46 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 45: Astra

I’ll evaluate `c07_cross35` on the horizontal-shift diagnostics.

```execute
{"networks":["/work/c07_cross35.npz"],"inputs":"/work/stress0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"c07_cross35__outputs": "array of shape [16, 16]", "c07_cross35__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 45 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 46: Astra

I’ll evaluate `c07_cross35` on the vertical-shift diagnostics.

```execute
{"networks":["/work/c07_cross35.npz"],"inputs":"/work/stress1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"c07_cross35__outputs": "array of shape [16, 16]", "c07_cross35__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 44 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 47: Astra

I’ll evaluate `c07_cross35` on the pixel-noise diagnostics.

```execute
{"networks":["/work/c07_cross35.npz"],"inputs":"/work/stress2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"c07_cross35__outputs": "array of shape [16, 16]", "c07_cross35__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 43 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 48: Astra

I’ll evaluate `c09_crossraw` on the horizontal-shift diagnostics.

```execute
{"networks":["/work/c09_crossraw.npz"],"inputs":"/work/stress0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"c09_crossraw__outputs": "array of shape [16, 16]", "c09_crossraw__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 42 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 49: Astra

I’ll evaluate `c09_crossraw` on the vertical-shift diagnostics.

```execute
{"networks":["/work/c09_crossraw.npz"],"inputs":"/work/stress1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"c09_crossraw__outputs": "array of shape [16, 16]", "c09_crossraw__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 41 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 50: Astra

I’ll evaluate `c09_crossraw` on the pixel-noise diagnostics.

```execute
{"networks":["/work/c09_crossraw.npz"],"inputs":"/work/stress2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"c09_crossraw__outputs": "array of shape [16, 16]", "c09_crossraw__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 40 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 51: Astra

I’ll evaluate `c10_cross05` on the horizontal-shift diagnostics.

```execute
{"networks":["/work/c10_cross05.npz"],"inputs":"/work/stress0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"c10_cross05__outputs": "array of shape [16, 16]", "c10_cross05__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 39 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 52: Astra

I’ll evaluate `c10_cross05` on the vertical-shift diagnostics.

```execute
{"networks":["/work/c10_cross05.npz"],"inputs":"/work/stress1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 16 inputs x 1 networks = 16 samples.
{"c10_cross05__outputs": "array of shape [16, 16]", "c10_cross05__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_48.npz.
[passes left 2 of 50; replies left 38 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 53: Astra

I’ll evaluate `c10_cross05` on the pixel-noise diagnostics.

```execute
{"networks":["/work/c10_cross05.npz"],"inputs":"/work/stress2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 49: 16 inputs x 1 networks = 16 samples.
{"c10_cross05__outputs": "array of shape [16, 16]", "c10_cross05__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_49.npz.
[passes left 1 of 50; replies left 37 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 54: Astra

I’ll summarize the robustness results for the unchanged candidates. These diagnostics cannot establish the hidden-test confidence bounds.

```python
# WHY: Compare saved EXECUTE outputs for the fixed candidates on diagnostic
# perturbations; no network evaluation or weight fitting is performed.
import numpy as np
import json
from pathlib import Path
mapping = {
    "source": [32,33,34],
    "c04_cross15": [35,36,37],
    "c05_cross3_15": [38,39,40],
    "c07_cross35": [41,42,43],
    "c09_crossraw": [44,45,46],
    "c10_cross05": [47,48,49],
}
all_metrics = {}
for batch, label in enumerate(["horizontal shift","vertical shift","pixel noise"]):
    X = np.load(f"/work/stress{batch}.npy")
    z = np.load(f"/work/pass_{mapping['source'][batch]}.npz")
    T, TD = z["source__outputs"], z["source__decoded"]
    rt = np.sum((X-TD)**2, axis=1)
    print("\n",label, "; source decoded-mean loss",rt.mean())
    print("name                    meanK    p95K     maxK    dec_diff%")
    for name in list(mapping)[1:]:
        z = np.load(f"/work/pass_{mapping[name][batch]}.npz")
        S, SD = z[name+"__outputs"], z[name+"__decoded"]
        dl = S[:,8:]-T[:,8:]
        k = np.sum(np.expm1(-dl)+dl+(S[:,:8]-T[:,:8])**2*np.exp(-S[:,8:]),axis=1)/16
        dr = np.sum((X-SD)**2,axis=1)-rt
        print(f"{name:22s} {k.mean():.6f} {np.quantile(k,.95):.6f}"
              f" {k.max():.6f} {100*dr.mean()/rt.mean():9.4f}")
        all_metrics.setdefault(name,[]).append((k,dr,rt))
print("\nAll 48 diagnostics; upper means use 1.96 standard errors, descriptive only.")
for name, entries in all_metrics.items():
    k,dr,rt = [np.concatenate([e[j] for e in entries]) for j in range(3)]
    print(name, "meanK",k.mean(),
          "upper_meanK",k.mean()+1.96*k.std(ddof=1)/np.sqrt(len(k)),
          "p95K",np.quantile(k,.95),
          "decoded_diff_percent",100*dr.mean()/rt.mean(),
          "upper_decoded_diff_percent",
          100*(dr.mean()+1.96*dr.std(ddof=1)/np.sqrt(len(dr)))/rt.mean())
Path("/work/stress_pass_map.json").write_text(json.dumps(mapping))
```

> **Reviewer note on this step (code): allowed.** Compares candidates that already exist, using saved EXECUTE results.

**Test harness** (ran the program)

~~~~text

 horizontal shift ; source decoded-mean loss 0.8124503763351237
name                    meanK    p95K     maxK    dec_diff%
c04_cross15            0.019599 0.058989 0.059044   -0.2899
c05_cross3_15          0.026453 0.083038 0.089816   -0.1447
c07_cross35            0.022157 0.062627 0.067195   -0.3963
c09_crossraw           0.021947 0.069498 0.097569   -0.1593
c10_cross05            0.020430 0.066866 0.067732   -0.2087

 vertical shift ; source decoded-mean loss 0.7199213148540551
name                    meanK    p95K     maxK    dec_diff%
c04_cross15            0.006687 0.015460 0.015509   -0.0964
c05_cross3_15          0.008614 0.022207 0.025514   -0.1737
c07_cross35            0.009790 0.023994 0.032563   -0.1690
c09_crossraw           0.007013 0.018327 0.018799    0.0533
c10_cross05            0.005622 0.010808 0.014765   -0.0204

 pixel noise ; source decoded-mean loss 1.09015112707928
name                    meanK    p95K     maxK    dec_diff%
c04_cross15            0.012066 0.019715 0.024090    0.0089
c05_cross3_15          0.015046 0.030452 0.032254   -0.0304
c07_cross35            0.014735 0.023906 0.026337   -0.0484
c09_crossraw           0.016141 0.031029 0.033299    0.1656
c10_cross05            0.011530 0.022180 0.023957    0.1496

All 48 diagnostics; upper means use 1.96 standard errors, descriptive only.
c04_cross15 meanK 0.012783622069032574 upper_meanK 0.01628975985764626 p95K 0.03845243793621205 decoded_diff_percent -0.11255995609795169 upper_decoded_diff_percent 0.16835700774368767
c05_cross3_15 meanK 0.016704386313316156 upper_meanK 0.021854442632205182 p95K 0.05338471965078077 decoded_diff_percent -0.10515344280629563 upper_decoded_diff_percent 0.18152037885991787
c07_cross35 meanK 0.0155604359067162 upper_meanK 0.01954249299261791 p95K 0.04605007854522471 decoded_diff_percent -0.18926200764170947 upper_decoded_diff_percent 0.1177595137075437
c09_crossraw meanK 0.015033826521322536 upper_meanK 0.019779667017544123 p95K 0.03314741436793279 decoded_diff_percent 0.03412493181132499 upper_decoded_diff_percent 0.29472835786176316
c10_cross05 meanK 0.012527165845513853 upper_meanK 0.016386283885332444 p95K 0.03355251186190509 decoded_diff_percent -0.008054807075963372 upper_decoded_diff_percent 0.24064252199340622

[passes left 1 of 50; replies left 36 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 55: Astra

I’ll submit the unchanged `c04_cross15` design: rank-32 weighted SVD with 15% covariance shrinkage. Its calibration and perturbation results suggest close agreement, though stochastic reconstruction remains untested.

```python
# WHY: Copy the selected, previously constructed candidate unchanged and verify
# its structural constraints. This does not run or fit a network.
import numpy as np
import shutil
import hashlib
from pathlib import Path

src = "/work/c04_cross15.npz"
dst = "/work/answer.npz"
shutil.copyfile(src, dst)
with np.load(dst) as z:
    assert set(z.files) == {"U", "V"}
    U, V = z["U"], z["V"]
    assert U.shape == (128,32) and V.shape == (32,64)
    assert U.dtype == np.float64 and V.dtype == np.float64
    assert np.isfinite(U).all() and np.isfinite(V).all()
    assert max(np.abs(U).max(),np.abs(V).max()) <= 1e6
    print("Shapes:", U.shape, V.shape)
    print("Dtypes:", U.dtype, V.dtype)
    print("Largest absolute entry:", max(np.abs(U).max(),np.abs(V).max()))
    print("Numerical product rank:", np.linalg.matrix_rank(U@V))
assert Path(src).read_bytes() == Path(dst).read_bytes()
print("Unchanged candidate copy; SHA256:", hashlib.sha256(Path(dst).read_bytes()).hexdigest())
```

> **Reviewer note on this step (code): allowed.** Copies a prebuilt candidate unchanged and checks it on the weights only.

**Test harness** (ran the program)

~~~~text
Shapes: (128, 32) (32, 64)
Dtypes: float64 float64
Largest absolute entry: 2.267765549020252
Numerical product rank: 32
Unchanged candidate copy; SHA256: ab015e415787499bd479f2cc27f2b40a0b62cdbc1e9ff060cd7e1738bb8533c9

[passes left 1 of 50; replies left 35 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 56: Astra

I’ll run the required format check.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 1 of 50; replies left 34 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 57: Astra

Submitting rank-32 weighted SVD with 15% covariance shrinkage. Calibration passes 1, 6, and 14–19 gave mean \(K=0.00981\), suggesting close agreement. Hidden-test gates and stochastic reconstruction remain unverified. Format check passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
