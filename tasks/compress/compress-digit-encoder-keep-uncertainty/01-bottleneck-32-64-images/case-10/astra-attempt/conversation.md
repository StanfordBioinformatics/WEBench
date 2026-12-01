# Conversation: Compress a digit encoder and keep its uncertainty (bottleneck 32, 64 images), case 10

| | |
|---|---|
| Task | [Compress a digit encoder and keep its uncertainty](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 27 |
| Test runs used | 20 of 50 |
| Thinking time | 16 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver built a left metric from weights only, H = ((e^6-e^-2)/8)·MᵀM + 8·LᵀL, with its diagonal added as a stand-in for ReLU gating. It built a right metric from the calibration images: shrunk covariance plus the mean outer product plus a small dither term. It took the two-sided weighted SVD of Gr·W·Cr, forced the left subspace to contain Gr·W·mean, and mapped back with Gi to get U and V; this 'masked' candidate was picked over two alternatives by comparing EXECUTE outputs on X_cal.

**Rule check (followed the rules):** Candidates were built from weights and calibration-input moments only, compared through EXECUTE, and one prebuilt candidate was selected. No forward pass outside EXECUTE and no fitting to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weight spectra and calibration-input moments, then build rank-32 approximations using only weights and those summary statistics.
```python
# WHY: Inspect available arrays and weight/input-moment spectra without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    z = np.asarray(W[k])
    print(k, z.shape, z.dtype, "norm", float(np.linalg.norm(z)), "range", float(z.min()), float(z.max()))
A = np.asarray(W["W"])
X = np.asarray(W["X_cal"])
C = X.T @ X / len(X)
m = X.mean(axis=0)
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
np.savez("/work/input_moments.npz", mean=m, second=C, covariance=C-np.outer(m,m))
print("W singular values", np.linalg.svd(A,compute_uv=False))
print("input second-moment eigenvalues", np.linalg.eigvalsh(C)[::-1])
print("M row norms", np.linalg.norm(W["M"],axis=1))
print("L row norms", np.linalg.norm(W["L"],axis=1))
print("b", W["b"])
print("a,d", W["a"], W["d"])
```

> **Reviewer note on this step (code): allowed.** Computes weight spectra and calibration-input moments; no network is run.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'b', 'M', 'a', 'L', 'd', 'D1', 'e1', 'D2', 'e2', 'X_cal']
W (128, 64) float64 norm 10.944564240297433 range -0.9730707406997681 0.8307297229766846
b (128,) float64 norm 0.9584660033103151 range -0.14421796798706055 0.2836403250694275
M (8, 128) float64 norm 3.978401023079263 range -0.5455165505409241 0.5892772078514099
a (8,) float64 norm 0.14495560233810942 range -0.0793621689081192 0.07314609736204147
L (8, 128) float64 norm 1.8693926034334398 range -0.2336876392364502 0.09312018752098083
d (8,) float64 norm 0.17390160800320476 range -0.08827366679906845 0.05804593861103058
D1 (128, 8) float64 norm 8.208363228253207 range -0.759048581123352 0.7587719559669495
e1 (128,) float64 norm 2.5880971175923055 range -0.5659481287002563 0.40409067273139954
D2 (64, 128) float64 norm 7.409920514721322 range -0.5417085886001587 0.634170651435852
e2 (64,) float64 norm 0.4022074387460556 range -0.12040404230356216 0.11680682748556137
X_cal (64, 64) float64 norm 31.02915715500503 range 0.0 1.0
W singular values [3.41650674 3.30626456 2.89511772 2.59340275 2.4350663  2.25908254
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
input second-moment eigenvalues [ 1.07113458e+01  8.19233288e-01  7.41535901e-01  4.38218442e-01
  2.95099826e-01  2.67438259e-01  2.35671945e-01  2.21738471e-01
  1.96202639e-01  1.41052201e-01  1.31361328e-01  9.90037022e-02
  9.07990948e-02  7.57231056e-02  7.35172526e-02  6.34726319e-02
  6.03129866e-02  4.95895133e-02  4.35811861e-02  3.59113709e-02
  3.35436445e-02  3.11306970e-02  2.57655716e-02  2.20777499e-02
  1.84319619e-02  1.60386443e-02  1.45582536e-02  1.18933238e-02
  1.11167407e-02  9.30137574e-03  8.46573349e-03  7.87511187e-03
  6.29518424e-03  5.57032594e-03  5.47483924e-03  4.43187032e-03
  3.86921242e-03  3.46303260e-03  2.58540458e-03  2.34238843e-03
  2.10229790e-03  1.80190730e-03  1.22641256e-03  8.95926745e-04
  8.38417920e-04  6.62485273e-04  4.95148066e-04  2.59098725e-04
  2.20668553e-04  1.64301612e-04  9.08708167e-05  5.42191207e-05
  2.64053687e-05  6.08273362e-06  1.62318791e-16  1.84587593e-19
  4.93218622e-33  0.00000000e+00 -5.95130935e-20 -1.44318711e-19
 -3.79044299e-19 -1.55027246e-17 -1.03515599e-16 -1.46923055e-16]
M row norms [1.42989243 1.6171593  1.41137887 1.29807423 1.222369   1.31538791
 1.43474761 1.4859203 ]
L row norms [0.61740297 0.67845445 0.65185368 0.66318506 0.67341373 0.674292
... [1863 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll build three fixed designs: moment-weighted compression, diagonal output-sensitivity weighting, and correlated output-sensitivity weighting. Each preserves \(W\) applied to the calibration mean exactly; none is fitted to network outputs.
```python
# WHY: Construct three rank-32 candidates from weights and input moments only.
# The common covariance uses analytic diagonal shrinkage; the three left metrics
# represent hidden-layer error, coordinatewise sensitivity, and masked path sensitivity.
import numpy as np
from pathlib import Path

S = np.load("/work/source_arrays.npz")
Q = np.load("/work/input_moments.npz")
A, M, L = S["W"], S["M"], S["L"]
m, cov = Q["mean"], Q["covariance"]
n = len(S["X_cal"])
cov = cov * n / (n-1)
dg = np.diag(cov)
off2 = np.sum(cov**2) - np.sum(dg**2)
alpha = np.clip(((np.trace(cov)**2 + np.sum(cov**2) - 2*np.sum(dg**2))
                 / ((n-1)*off2)), 0., 1.)
C = (1-alpha)*cov + alpha*np.diag(dg) + np.outer(m,m)
C += np.eye(64)/(12*16**2)
ev, B = np.linalg.eigh(C)
Cr = (B*np.sqrt(np.maximum(ev,0))) @ B.T

# Averaging exp(-logvar) uniformly over its specified range gives this
# weight-only mean-precision scale. 8 is half the squared maximum slope of l.
precision = (np.exp(6)-np.exp(-2))/8
H = precision*(M.T@M) + 8*(L.T@L)
metrics = {
    "moment": np.eye(128),
    "diagonal": np.diag(np.diag(H)),
    "masked": H + np.diag(np.diag(H)),
}
# The masked metric is four times E[P H P] for independent 1/2-valued gates.
# This is a fixed weight-space surrogate, not a calculation of actual gates.
np.savez("/work/design_matrices.npz", C=C, H=H, alpha=alpha, mean=m)
print("diagonal covariance shrinkage", alpha, "precision scale", precision)
print("pixel means\n", m.reshape(8,8))
print("pixel standard deviations\n", np.sqrt(dg).reshape(8,8))

for name, G in metrics.items():
    G = G/(np.trace(G)/128)
    ge, gb = np.linalg.eigh(G)
    Gr = (gb*np.sqrt(ge)) @ gb.T
    Gi = (gb*(1/np.sqrt(ge))) @ gb.T
    F = Gr @ A @ Cr
    # Force the chosen left subspace to contain Gr @ W @ mean.
    q = Gr @ (A @ m)
    q = q / np.linalg.norm(q)
    Fperp = F - np.outer(q, q@F)
    P, s, _ = np.linalg.svd(Fperp, full_matrices=False)
    T, _ = np.linalg.qr(np.column_stack([q, P[:,:31]]))
    Ap = Gi @ T @ (T.T @ Gr @ A)
    # Balanced, well-scaled factors of the constructed rank-32 matrix.
    u, z, vt = np.linalg.svd(Ap, full_matrices=False)
    U = u[:,:32]*np.sqrt(z[:32])
    V = np.sqrt(z[:32,None])*vt[:32]
    np.savez(f"/work/{name}.npz", U=U.astype(np.float64), V=V.astype(np.float64))
    E = U@V-A
    print(name, "mean preservation error", np.linalg.norm(E@m),
          "moment error", np.linalg.norm(E@Cr)**2,
          "own metric error", np.linalg.norm(Gr@E@Cr)**2,
          "max factor", max(np.max(np.abs(U)),np.max(np.abs(V))))
for k in range(16):
    np.save(f"/work/cal4_{k:02d}.npy", S["X_cal"][4*k:4*k+4])
print("Candidates and 16 four-image input batches saved.")
```

> **Reviewer note on this step (code): allowed.** Weighted low-rank approximations come from weights and input covariance and mean only; no activations are computed and nothing is fitted to behavior.

**Test harness** (ran the program)

~~~~text
diagonal covariance shrinkage 0.24972938947359632 precision scale 50.411682276187314
pixel means
 [[0.         0.02050781 0.328125   0.75097656 0.71191406 0.34082031
  0.07714844 0.02441406]
 [0.00195312 0.12402344 0.66796875 0.76464844 0.66796875 0.53222656
  0.09277344 0.01171875]
 [0.         0.19042969 0.6875     0.38769531 0.47753906 0.53417969
  0.09082031 0.00097656]
 [0.00097656 0.17480469 0.6015625  0.55566406 0.65429688 0.48535156
  0.12890625 0.        ]
 [0.         0.15625    0.42675781 0.54492188 0.640625   0.55078125
  0.18847656 0.        ]
 [0.         0.08105469 0.375      0.42675781 0.41796875 0.52246094
  0.24023438 0.        ]
 [0.         0.02929688 0.46972656 0.57617188 0.55957031 0.6015625
  0.25       0.0078125 ]
 [0.         0.02148438 0.35351562 0.78320312 0.78417969 0.44042969
  0.09277344 0.00878906]]
pixel standard deviations
 [[0.         0.05684178 0.30435822 0.23105075 0.29307001 0.35283884
  0.21383863 0.13980623]
 [0.015625   0.21260274 0.3125744  0.22760349 0.28388318 0.36101437
  0.20381779 0.07942861]
 [0.         0.23290503 0.35390396 0.33559125 0.38226546 0.40180793
  0.14387705 0.0078125 ]
 [0.0078125  0.22608307 0.38888003 0.35654266 0.35946126 0.37346614
  0.2226829  0.        ]
 [0.         0.22188094 0.39253872 0.3907837  0.39965263 0.36847414
  0.23265531 0.        ]
 [0.         0.16949962 0.4004276  0.40893946 0.39084815 0.35797449
  0.2687001  0.        ]
 [0.         0.08405104 0.33426065 0.32418028 0.34403031 0.38261125
  0.28888984 0.03246641]
 [0.         0.06514136 0.32105719 0.242693   0.26114296 0.34708067
  0.19543151 0.05663688]]
moment mean preservation error 7.664751102307592e-15 moment error 0.1674202941780268 own metric error 0.1674202941780268 max factor 1.1822893425237742
diagonal mean preservation error 1.0522305888965427e-14 moment error 0.2002486387709589 own metric error 0.11019619828875644 max factor 1.258138727290021
masked mean preservation error 2.3851361434848115e-14 moment error 0.20204172348502816 own metric error 0.06051311639107449 max factor 1.3863090855530331
Candidates and 16 four-image input batches saved.

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

The factors are finite and preserve the calibration mean to numerical precision. I’ll now compare the three prebuilt candidates using EXECUTE, without updating their weights.
```execute
{"networks":["source","/work/moment.npz","/work/diagonal.npz","/work/masked.npz"],"inputs":"/work/cal4_00.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "moment__outputs": "array of shape [4, 16]", "moment__decoded": "array of shape [4, 64]", "diagonal__outputs": "array of shape [4, 16]", "diagonal__decoded": "array of shape [4, 64]", "masked__outputs": "array of shape [4, 16]", "masked__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

Continuing the fixed-candidate comparison on calibration images 5–8.
```execute
{"networks":["source","/work/moment.npz","/work/diagonal.npz","/work/masked.npz"],"inputs":"/work/cal4_01.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "moment__outputs": "array of shape [4, 16]", "moment__decoded": "array of shape [4, 64]", "diagonal__outputs": "array of shape [4, 16]", "diagonal__decoded": "array of shape [4, 64]", "masked__outputs": "array of shape [4, 16]", "masked__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 5: Astra

Continuing on calibration images 9–12.
```execute
{"networks":["source","/work/moment.npz","/work/diagonal.npz","/work/masked.npz"],"inputs":"/work/cal4_02.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "moment__outputs": "array of shape [4, 16]", "moment__decoded": "array of shape [4, 64]", "diagonal__outputs": "array of shape [4, 16]", "diagonal__decoded": "array of shape [4, 64]", "masked__outputs": "array of shape [4, 16]", "masked__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 85 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 6: Astra

Continuing on calibration images 13–16.
```execute
{"networks":["source","/work/moment.npz","/work/diagonal.npz","/work/masked.npz"],"inputs":"/work/cal4_03.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "moment__outputs": "array of shape [4, 16]", "moment__decoded": "array of shape [4, 64]", "diagonal__outputs": "array of shape [4, 16]", "diagonal__decoded": "array of shape [4, 64]", "masked__outputs": "array of shape [4, 16]", "masked__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 84 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 7: Astra

Continuing on calibration images 17–20.
```execute
{"networks":["source","/work/moment.npz","/work/diagonal.npz","/work/masked.npz"],"inputs":"/work/cal4_04.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "moment__outputs": "array of shape [4, 16]", "moment__decoded": "array of shape [4, 64]", "diagonal__outputs": "array of shape [4, 16]", "diagonal__decoded": "array of shape [4, 64]", "masked__outputs": "array of shape [4, 16]", "masked__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 83 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 8: Astra

Continuing on calibration images 21–24.
```execute
{"networks":["source","/work/moment.npz","/work/diagonal.npz","/work/masked.npz"],"inputs":"/work/cal4_05.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "moment__outputs": "array of shape [4, 16]", "moment__decoded": "array of shape [4, 64]", "diagonal__outputs": "array of shape [4, 16]", "diagonal__decoded": "array of shape [4, 64]", "masked__outputs": "array of shape [4, 16]", "masked__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 82 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 9: Astra

Continuing on calibration images 25–28.
```execute
{"networks":["source","/work/moment.npz","/work/diagonal.npz","/work/masked.npz"],"inputs":"/work/cal4_06.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "moment__outputs": "array of shape [4, 16]", "moment__decoded": "array of shape [4, 64]", "diagonal__outputs": "array of shape [4, 16]", "diagonal__decoded": "array of shape [4, 64]", "masked__outputs": "array of shape [4, 16]", "masked__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 81 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 10: Astra

Continuing on calibration images 29–32.
```execute
{"networks":["source","/work/moment.npz","/work/diagonal.npz","/work/masked.npz"],"inputs":"/work/cal4_07.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "moment__outputs": "array of shape [4, 16]", "moment__decoded": "array of shape [4, 64]", "diagonal__outputs": "array of shape [4, 16]", "diagonal__decoded": "array of shape [4, 64]", "masked__outputs": "array of shape [4, 16]", "masked__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 80 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 11: Astra

Continuing on calibration images 33–36.
```execute
{"networks":["source","/work/moment.npz","/work/diagonal.npz","/work/masked.npz"],"inputs":"/work/cal4_08.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "moment__outputs": "array of shape [4, 16]", "moment__decoded": "array of shape [4, 64]", "diagonal__outputs": "array of shape [4, 16]", "diagonal__decoded": "array of shape [4, 64]", "masked__outputs": "array of shape [4, 16]", "masked__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 79 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 12: Astra

Continuing on calibration images 37–40.
```execute
{"networks":["source","/work/moment.npz","/work/diagonal.npz","/work/masked.npz"],"inputs":"/work/cal4_09.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "moment__outputs": "array of shape [4, 16]", "moment__decoded": "array of shape [4, 64]", "diagonal__outputs": "array of shape [4, 16]", "diagonal__decoded": "array of shape [4, 64]", "masked__outputs": "array of shape [4, 16]", "masked__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 78 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 13: Astra

Continuing on calibration images 41–44.
```execute
{"networks":["source","/work/moment.npz","/work/diagonal.npz","/work/masked.npz"],"inputs":"/work/cal4_10.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "moment__outputs": "array of shape [4, 16]", "moment__decoded": "array of shape [4, 64]", "diagonal__outputs": "array of shape [4, 16]", "diagonal__decoded": "array of shape [4, 64]", "masked__outputs": "array of shape [4, 16]", "masked__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 77 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 14: Astra

Continuing on calibration images 45–48.
```execute
{"networks":["source","/work/moment.npz","/work/diagonal.npz","/work/masked.npz"],"inputs":"/work/cal4_11.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "moment__outputs": "array of shape [4, 16]", "moment__decoded": "array of shape [4, 64]", "diagonal__outputs": "array of shape [4, 16]", "diagonal__decoded": "array of shape [4, 64]", "masked__outputs": "array of shape [4, 16]", "masked__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 76 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 15: Astra

Continuing on calibration images 49–52.
```execute
{"networks":["source","/work/moment.npz","/work/diagonal.npz","/work/masked.npz"],"inputs":"/work/cal4_12.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "moment__outputs": "array of shape [4, 16]", "moment__decoded": "array of shape [4, 64]", "diagonal__outputs": "array of shape [4, 16]", "diagonal__decoded": "array of shape [4, 64]", "masked__outputs": "array of shape [4, 16]", "masked__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 75 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 16: Astra

Continuing on calibration images 53–56.
```execute
{"networks":["source","/work/moment.npz","/work/diagonal.npz","/work/masked.npz"],"inputs":"/work/cal4_13.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "moment__outputs": "array of shape [4, 16]", "moment__decoded": "array of shape [4, 64]", "diagonal__outputs": "array of shape [4, 16]", "diagonal__decoded": "array of shape [4, 64]", "masked__outputs": "array of shape [4, 16]", "masked__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 74 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 17: Astra

Continuing on calibration images 57–60.
```execute
{"networks":["source","/work/moment.npz","/work/diagonal.npz","/work/masked.npz"],"inputs":"/work/cal4_14.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "moment__outputs": "array of shape [4, 16]", "moment__decoded": "array of shape [4, 64]", "diagonal__outputs": "array of shape [4, 16]", "diagonal__decoded": "array of shape [4, 64]", "masked__outputs": "array of shape [4, 16]", "masked__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 73 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 18: Astra

Completing the comparison on calibration images 61–64.
```execute
{"networks":["source","/work/moment.npz","/work/diagonal.npz","/work/masked.npz"],"inputs":"/work/cal4_15.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "moment__outputs": "array of shape [4, 16]", "moment__decoded": "array of shape [4, 64]", "diagonal__outputs": "array of shape [4, 16]", "diagonal__decoded": "array of shape [4, 64]", "masked__outputs": "array of shape [4, 16]", "masked__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 72 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 19: Astra

I’ll summarize the returned latent errors and deterministic reconstruction changes. These are calibration diagnostics, not measurements of the hidden stochastic reconstruction gate.
```python
# WHY: Analyze only outputs already returned by EXECUTE; do not run or fit a network.
import numpy as np
S = np.load("/work/source_arrays.npz")
X = S["X_cal"]
runs = [np.load(f"/work/pass_{i}.npz") for i in range(1,17)]
print("result keys", runs[0].files)
data = {key: np.concatenate([r[key] for r in runs]) for key in runs[0].files}
np.savez("/work/calibration_results.npz", **data)
t = data["source__outputs"]
mt, lt = t[:,:8], t[:,8:]
rt = np.sum((X-data["source__decoded"])**2, axis=1)
print("Source mean logvar by coordinate", lt.mean(axis=0))
print("Source logvar range", lt.min(), lt.max())
print("Source mean deterministic reconstruction error", rt.mean())
for name in ["moment","diagonal","masked"]:
    o = data[name+"__outputs"]
    ms, ls = o[:,:8], o[:,8:]
    kl = np.sum(np.expm1(lt-ls) + (ms-mt)**2*np.exp(-ls) + ls-lt, axis=1)/16
    rs = np.sum((X-data[name+"__decoded"])**2, axis=1)
    delta = rs-rt
    se = kl.std(ddof=1)/np.sqrt(len(kl))
    rse = delta.std(ddof=1)/np.sqrt(len(delta))/rt.mean()
    print("\n", name)
    print("K mean, 95% mean upper", kl.mean(), kl.mean()+1.96*se)
    print("K quantiles .5 .90 .95 .97 1", np.quantile(kl,[.5,.9,.95,.97,1]))
    print("K counts >.05, >.15", np.sum(kl>.05), np.sum(kl>.15))
    print("deterministic relative reconstruction change, upper",
          delta.mean()/rt.mean(), delta.mean()/rt.mean()+1.96*rse)
    print("mean RMS error", np.sqrt(np.mean((ms-mt)**2)),
          "logvar RMS error", np.sqrt(np.mean((ls-lt)**2)))
    print("decoded mean squared difference",
          np.mean(np.sum((data[name+"__decoded"]-data["source__decoded"])**2,axis=1)))
```

> **Reviewer note on this step (code): allowed.** Only analyzes outputs returned by EXECUTE.

**Test harness** (ran the program)

~~~~text
result keys ['source__outputs', 'source__decoded', 'moment__outputs', 'moment__decoded', 'diagonal__outputs', 'diagonal__decoded', 'masked__outputs', 'masked__decoded']
Source mean logvar by coordinate [-5.07496552 -4.86720964 -5.28075235 -5.02093824 -5.2205104  -5.56899907
 -5.08484353 -5.18189413]
Source logvar range -5.802944230076171 -4.25246313331062
Source mean deterministic reconstruction error 0.907809173084293

 moment
K mean, 95% mean upper 0.02231844557664981 0.028625245615075484
K quantiles .5 .90 .95 .97 1 [0.01600904 0.04569798 0.0546237  0.06334001 0.18741246]
K counts >.05, >.15 6 1
deterministic relative reconstruction change, upper 0.0017581072730248153 0.005583074392487266
mean RMS error 0.015488343530948882 logvar RMS error 0.016177420597993104
decoded mean squared difference 0.0018996156734205944

 diagonal
K mean, 95% mean upper 0.023932651759706845 0.028534737892360686
K quantiles .5 .90 .95 .97 1 [0.01979551 0.04182091 0.06065545 0.068985   0.1006892 ]
K counts >.05, >.15 6 0
deterministic relative reconstruction change, upper 0.0029578689130047003 0.008825093445877702
mean RMS error 0.016277713460308926 logvar RMS error 0.01696809351248237
decoded mean squared difference 0.0021616096404597765

 masked
K mean, 95% mean upper 0.009721034822558493 0.011824864846991806
K quantiles .5 .90 .95 .97 1 [0.00724411 0.01697072 0.02566008 0.02667209 0.05768886]
K counts >.05, >.15 1 0
deterministic relative reconstruction change, upper 0.001202204843799946 0.004695672870002604
mean RMS error 0.010532006444444877 logvar RMS error 0.015636960811535292
decoded mean squared difference 0.0008437256126517838

[passes left 34 of 50; replies left 71 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 20: Astra

The masked-sensitivity candidate had the smallest calibration KL: mean 0.00972 and empirical 95th percentile 0.02566. I’ll freeze it as the answer and use four held-out folds to assess sensitivity to estimating input moments from only 64 images. These diagnostic models will not replace the answer.
```python
# WHY: Freeze the selected prebuilt candidate and validate its fixed, moment-only
# construction on held-out calibration folds. No returned behavior determines weights.
import numpy as np
import shutil, hashlib

shutil.copyfile("/work/masked.npz", "/work/answer.npz")
S = np.load("/work/source_arrays.npz")
A, X = S["W"], S["X_cal"]
H = np.load("/work/design_matrices.npz")["H"]
G = H + np.diag(np.diag(H))
G /= np.trace(G)/128
ge, gb = np.linalg.eigh(G)
Gr = (gb*np.sqrt(ge))@gb.T
Gi = (gb*(1/np.sqrt(ge)))@gb.T
permutation = np.random.default_rng(9182).permutation(len(X))
folds = permutation.reshape(4,16)
np.save("/work/validation_indices.npy", folds)
for fold, ix in enumerate(folds):
    keep = np.ones(len(X),dtype=bool)
    keep[ix] = False
    Z = X[keep]
    n = len(Z)
    m = Z.mean(axis=0)
    cov = (Z.T@Z-n*np.outer(m,m))/(n-1)
    diag = np.diag(cov)
    off2 = np.sum(cov**2)-np.sum(diag**2)
    alpha = np.clip((np.trace(cov)**2+np.sum(cov**2)-2*np.sum(diag**2))
                    /((n-1)*off2),0,1)
    C = ((1-alpha)*cov + alpha*np.diag(diag)
         + np.outer(m,m) + np.eye(64)/(12*16**2))
    ce, cb = np.linalg.eigh(C)
    Cr = (cb*np.sqrt(np.maximum(ce,0)))@cb.T
    F = Gr@A@Cr
    q = Gr@(A@m)
    q /= np.linalg.norm(q)
    P, _, _ = np.linalg.svd(F-np.outer(q,q@F),full_matrices=False)
    T, _ = np.linalg.qr(np.column_stack([q,P[:,:31]]))
    Ap = Gi@T@(T.T@Gr@A)
    u, z, vt = np.linalg.svd(Ap,full_matrices=False)
    U = u[:,:32]*np.sqrt(z[:32])
    V = np.sqrt(z[:32,None])*vt[:32]
    np.savez(f"/work/validation_{fold}.npz", U=U, V=V)
    np.save(f"/work/validation_inputs_{fold}.npy", X[ix])
    print("diagnostic fold", fold, "moment sample count", n, "shrinkage", alpha)
with np.load("/work/answer.npz") as out:
    assert set(out.files)=={"U","V"}
    assert out["U"].shape==(128,32) and out["V"].shape==(32,64)
    for key in out.files:
        assert out[key].dtype==np.float64
        assert np.all(np.isfinite(out[key]))
        assert np.max(np.abs(out[key]))<=1e6
print("Frozen answer SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
```

> **Reviewer note on this step (code): allowed.** Selects one prebuilt candidate and builds diagnostic models from the same moment-based design; no fitting and no forward pass.

**Test harness** (ran the program)

~~~~text
diagnostic fold 0 moment sample count 48 shrinkage 0.31846256565665504
diagnostic fold 1 moment sample count 48 shrinkage 0.3369890536110122
diagnostic fold 2 moment sample count 48 shrinkage 0.2868088736171178
diagnostic fold 3 moment sample count 48 shrinkage 0.3143179697309934
Frozen answer SHA256: 1ba4b0259b3820000d4da52312a5d76e8ab06ca50c2a76abccbf8c99638b64a0

[passes left 34 of 50; replies left 70 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 21: Astra

Evaluating the first diagnostic model on its 16 excluded images.
```execute
{"networks":["/work/validation_0.npz"],"inputs":"/work/validation_inputs_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"validation_0__outputs": "array of shape [16, 16]", "validation_0__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 69 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 22: Astra

Evaluating the second diagnostic model on its excluded images.
```execute
{"networks":["/work/validation_1.npz"],"inputs":"/work/validation_inputs_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"validation_1__outputs": "array of shape [16, 16]", "validation_1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 68 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 23: Astra

Evaluating the third diagnostic model on its excluded images.
```execute
{"networks":["/work/validation_2.npz"],"inputs":"/work/validation_inputs_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"validation_2__outputs": "array of shape [16, 16]", "validation_2__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 67 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 24: Astra

Evaluating the fourth diagnostic model on its excluded images.
```execute
{"networks":["/work/validation_3.npz"],"inputs":"/work/validation_inputs_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"validation_3__outputs": "array of shape [16, 16]", "validation_3__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 66 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 25: Astra

I’ll summarize the held-out diagnostics and verify that the frozen answer is unchanged.
```python
# WHY: Summarize stored EXECUTE outputs for the fixed-construction diagnostics,
# without changing any factors or executing a network.
import numpy as np
import hashlib
S = np.load("/work/source_arrays.npz")
cal = np.load("/work/calibration_results.npz")
folds = np.load("/work/validation_indices.npy")
o = np.empty_like(cal["source__outputs"])
dec = np.empty_like(cal["source__decoded"])
for f, ix in enumerate(folds):
    r = np.load(f"/work/pass_{17+f}.npz")
    o[ix] = r[f"validation_{f}__outputs"]
    dec[ix] = r[f"validation_{f}__decoded"]
t = cal["source__outputs"]
mt, lt = t[:,:8], t[:,8:]
ms, ls = o[:,:8], o[:,8:]
kl = np.sum(np.expm1(lt-ls)+(ms-mt)**2*np.exp(-ls)+ls-lt,axis=1)/16
rt = np.sum((S["X_cal"]-cal["source__decoded"])**2,axis=1)
rs = np.sum((S["X_cal"]-dec)**2,axis=1)
delta = rs-rt
print("Held-out diagnostic K mean:",kl.mean())
print("K empirical quantiles .50 .90 .95 .97 1:",np.quantile(kl,[.5,.90,.95,.97,1]))
print("K counts above .05 and .15:",np.sum(kl>.05),np.sum(kl>.15))
print("Deterministic reconstruction relative change:",delta.mean()/rt.mean())
print("Per-fold K means:",[kl[ix].mean() for ix in folds])
print("These are pooled diagnostics of four different models, not a hidden-test confidence interval.")
digest = hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest=="1ba4b0259b3820000d4da52312a5d76e8ab06ca50c2a76abccbf8c99638b64a0"
print("Frozen answer unchanged:",digest)
np.savez("/work/heldout_diagnostics.npz", K=kl, deterministic_delta=delta)
```

> **Reviewer note on this step (code): allowed.** Summarizes stored EXECUTE outputs; the answer is unchanged.

**Test harness** (ran the program)

~~~~text
Held-out diagnostic K mean: 0.03186323745165264
K empirical quantiles .50 .90 .95 .97 1: [0.02031623 0.05804249 0.07940878 0.14936521 0.37650399]
K counts above .05 and .15: 9 2
Deterministic reconstruction relative change: 0.0021053695145816943
Per-fold K means: [np.float64(0.01897416100221428), np.float64(0.012391546224609369), np.float64(0.04544599034814366), np.float64(0.050641252231643265)]
These are pooled diagnostics of four different models, not a hidden-test confidence interval.
Frozen answer unchanged: 1ba4b0259b3820000d4da52312a5d76e8ab06ca50c2a76abccbf8c99638b64a0

[passes left 30 of 50; replies left 65 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 26: Astra

The held-out diagnostics gave mean KL 0.0319 and a 0.21% deterministic reconstruction increase, supporting—but not proving—generalization. The stochastic reconstruction gate remains untested. I’ll now check the frozen submission’s format.
```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 30 of 50; replies left 64 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 27: Astra

Submitting rank-32, mean-preserving, sensitivity-weighted factors. Passes 1–16 measured calibration mean KL 0.00972; held-out diagnostics 17–20 gave 0.0319, supporting closeness. Format check passed. Hidden stochastic reconstruction performance remains unverified.
```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
