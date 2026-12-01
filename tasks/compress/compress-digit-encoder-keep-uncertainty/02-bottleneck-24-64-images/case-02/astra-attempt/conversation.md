# Conversation: Compress a digit encoder and keep its uncertainty (bottleneck 24, 64 images), case 02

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

**What Astra did:** Built rank-24 factors by a weighted truncated SVD of W: input-side metric = shrunk covariance of X_cal plus mean outer product plus 1e-4 I, output-side metric = blend of M^T M + (8/e^2)·lscale^2·L^T L with its diagonal. Ten such candidates (shrinkage, head weighting, mean preservation) were fixed before any EXECUTE pass. c9 (shrink 0.2, t 0.8, lscale 0.25) was picked by calibration KL tails and shifted-image diagnostics and submitted unchanged.

**Rule check (followed the rules):** All candidates were built from weights and calibration covariance before any execution; EXECUTE results were used only to compare and select among them. No forward pass outside EXECUTE, no fitting and no search.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weight spectra and calibration covariance, then build rank-24 factors analytically. I won’t fit to network outputs or activations.

```python
# WHY: Inspect supplied weight arrays and input summary statistics without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    z=np.asarray(W[k])
    print(k,z.shape,z.dtype, "norm",float(np.linalg.norm(z)), "range",float(z.min()),float(z.max()))
A=np.asarray(W["W"])
s=np.linalg.svd(A,compute_uv=False)
print("W singular values:",s)
X=np.asarray(W["X_cal"])
mean=X.mean(axis=0)
C=X.T@X/len(X)
ev=np.linalg.eigvalsh(C)[::-1]
print("input mean:",mean)
print("input second moment eigenvalues:",ev)
print("W rank24 relative squared residual:",np.sum(s[24:]**2)/np.sum(s**2))
np.savez("/work/source_arrays.npz",**{k:np.asarray(W[k]) for k in W})
```

> **Reviewer note on this step (code): allowed.** Computes only weight statistics, an SVD and the calibration second moment; no forward pass.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'b', 'M', 'a', 'L', 'd', 'D1', 'e1', 'D2', 'e2', 'X_cal']
W (128, 64) float64 norm 12.001376215671922 range -1.0280160903930664 0.8043345212936401
b (128,) float64 norm 1.0306763083150505 range -0.1665487438440323 0.27867141366004944
M (8, 128) float64 norm 3.900643207897389 range -0.5512694716453552 0.544810950756073
a (8,) float64 norm 0.13596864852996057 range -0.0896235853433609 0.04635152965784073
L (8, 128) float64 norm 1.7440088579785247 range -0.18273404240608215 0.14151085913181305
d (8,) float64 norm 0.14450076222820446 range -0.1017812043428421 0.03599024936556816
D1 (128, 8) float64 norm 7.956751483251887 range -0.8660494089126587 0.5772837400436401
e1 (128,) float64 norm 2.746369560538949 range -0.5784226059913635 0.42934104800224304
D2 (64, 128) float64 norm 6.9610492771760075 range -0.6363407969474792 0.5728702545166016
e2 (64,) float64 norm 0.409886817833244 range -0.08581382036209106 0.12025053799152374
X_cal (64, 64) float64 norm 31.40188091500253 range 0.0 1.0
W singular values: [4.98617881 4.27193596 3.09891771 2.93236195 2.64451682 2.48339131
 2.31371007 2.14717416 1.98904446 1.89576275 1.75384359 1.72976007
 1.68742181 1.58842336 1.50511961 1.43402717 1.41653762 1.4039262
 1.37715604 1.32000318 1.26192551 1.23842454 1.21947033 1.1645957
 1.15478202 1.14911965 1.11399914 1.09156836 1.05546084 1.02951959
 0.99687393 0.96340585 0.92866048 0.91858867 0.90159805 0.87210642
 0.86459498 0.83848823 0.79258772 0.77698593 0.76357655 0.75465382
 0.72780135 0.7100317  0.69352459 0.66994776 0.65406352 0.64202532
 0.61745879 0.59699715 0.58654955 0.57557655 0.55365698 0.51054915
 0.4986353  0.46728648 0.44653738 0.42647212 0.41736914 0.39323237
 0.36555966 0.34186399 0.3215765  0.29451724]
input mean: [0.         0.01074219 0.32714844 0.73925781 0.75488281 0.34667969
 0.11132812 0.00878906 0.         0.09179688 0.60449219 0.77832031
 0.68164062 0.53710938 0.12207031 0.00390625 0.         0.12011719
 0.62402344 0.48339844 0.49511719 0.56445312 0.10644531 0.00097656
 0.         0.15332031 0.58691406 0.57421875 0.66308594 0.54101562
 0.13964844 0.         0.         0.12402344 0.50195312 0.59375
 0.63378906 0.54882812 0.17675781 0.         0.         0.11328125
 0.49804688 0.50195312 0.52148438 0.54785156 0.20117188 0.00292969
 0.         0.06640625 0.49707031 0.61914062 0.64550781 0.546875
 0.15234375 0.01757812 0.         0.01171875 0.34765625 0.73730469
 0.71191406 0.34570312 0.07714844 0.00878906]
input second moment eigenvalues: [ 1.10870817e+01  8.22895376e-01  5.68615903e-01  4.68316999e-01
  4.17348362e-01  2.92936913e-01  2.26987833e-01  1.95703589e-01
  1.71979228e-01  1.44275661e-01  1.17086798e-01  1.00029615e-01
  9.53103757e-02  8.96480921e-02  8.07231059e-02  5.85764447e-02
  5.47752863e-02  4.87270372e-02  4.17662100e-02  3.70664503e-02
  3.53923100e-02  2.98091137e-02  2.79616511e-02  2.48837202e-02
  2.18200531e-02  1.92832959e-02  1.73637226e-02  1.43839598e-02
  1.32059479e-02  1.22256523e-02  1.04254
... [677 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll build a fixed candidate bank using covariance-weighted SVD. The variants differ in covariance shrinkage, downstream-weight emphasis, and whether they preserve \(W\) times the calibration mean exactly.

```python
# WHY: Construct rank-24 candidates by minimizing stated quadratic weight-matrix errors.
# Only weights and the calibration mean/covariance enter these decompositions.
import numpy as np, json
from pathlib import Path
z=np.load("/work/source_arrays.npz")
A=z["W"]; X=z["X_cal"]; M=z["M"]; L=z["L"]
m=X.mean(axis=0)
cov=(X-m).T@(X-m)/len(X)
print("M row norms",np.linalg.norm(M,axis=1))
print("L row norms",np.linalg.norm(L,axis=1))
specs=[
 ("c0",.20,"identity",0.,1.,False),
 ("c1",.20,"heads",0.,1.,False),
 ("c2",.20,"heads",.50,1.,False),
 ("c3",.20,"heads",.80,1.,False),
 ("c4",.20,"heads",.95,1.,False),
 ("c5",.05,"heads",.80,1.,False),
 ("c6",.50,"heads",.80,1.,False),
 ("c7",.20,"heads",.80,1.,True),
 ("c8",.20,"heads",.50,.25,False),
 ("c9",.20,"heads",.80,.25,False),
]
manifest=[]
for name,shrink,kind,t,lscale,keepmean in specs:
    C=(1-shrink)*cov+shrink*np.diag(np.diag(cov))+np.outer(m,m)
    # Small weight-norm regularizer also covers pixels constant in calibration.
    C+=1e-4*np.eye(64)
    ce,cq=np.linalg.eigh(C)
    root=(cq*np.sqrt(ce))@cq.T
    invroot=(cq/np.sqrt(ce))@cq.T
    S=M.T@M+(8/np.exp(2))*lscale**2*(L.T@L)
    H=np.eye(128) if kind=="identity" else (t*S+(1-t)*np.diag(np.diag(S))+1e-8*np.eye(128))
    B=root@A.T@H@A@root
    if keepmean:
        q=invroot@m; q=q/np.linalg.norm(q)
        P=np.eye(64)-np.outer(q,q)
        ev,E=np.linalg.eigh(P@B@P)
        Q=np.column_stack((q,E[:,-23:]))
        Q=np.linalg.qr(Q)[0]
    else:
        ev,E=np.linalg.eigh(B)
        Q=E[:,-24:]
    U=A@root@Q
    V=Q.T@invroot
    # Rebalance the factors without changing their product.
    uu,ss,vv=np.linalg.svd(U,full_matrices=False)
    U=uu*np.sqrt(ss)
    V=(np.sqrt(ss)[:,None]*vv)@V
    path=f"/work/{name}.npz"
    np.savez(path,U=U.astype(np.float64),V=V.astype(np.float64))
    E=A-U@V
    weighted=float(np.trace(H@E@C@E.T)/np.trace(H@A@C@A.T))
    calmetric=float(np.trace(E@(cov+np.outer(m,m))@E.T))
    meanerr=float(np.linalg.norm(E@m))
    print(name,"weight-objective residual fraction",weighted,
          "unweighted moment error",calmetric,"mean-direction error",meanerr)
    manifest.append(dict(name=name,path=path,shrink=shrink,metric=kind,t=t,lscale=lscale,keepmean=keepmean))
Path("/work/candidates.json").write_text(json.dumps(manifest,indent=2))
np.save("/work/cal.npy",X)
for i in range(0,64,16):
    np.save(f"/work/cal_{i:02d}.npy",X[i:i+16])
# A valid provisional answer exists before any execution measurements.
u=np.load("/work/c3.npz")
np.savez("/work/answer.npz",U=u["U"],V=u["V"])
```

> **Reviewer note on this step (code): allowed.** Ten candidates come from weighted SVDs of weights and calibration covariance only, built before any EXECUTE pass.

**Test harness** (ran the program)

~~~~text
M row norms [1.37233959 1.29102172 1.28753636 1.58890992 1.22852985 1.37662159
 1.48494189 1.36863245]
L row norms [0.63665961 0.59978584 0.57216714 0.6411999  0.63606599 0.63347271
 0.60277219 0.60726756]
c0 weight-objective residual fraction 0.008812244689329441 unweighted moment error 0.12960880113354117 mean-direction error 0.004708370294678257
c1 weight-objective residual fraction 0.006851167342685297 unweighted moment error 0.15634225354951947 mean-direction error 0.00500334172712106
c2 weight-objective residual fraction 0.0017238405468907156 unweighted moment error 0.16113094664497757 mean-direction error 0.0042475770114220966
c3 weight-objective residual fraction 0.0006082702751532352 unweighted moment error 0.17383884210018252 mean-direction error 0.004149457647452854
c4 weight-objective residual fraction 0.0001590094785756521 unweighted moment error 0.2163388621581616 mean-direction error 0.005058251370568257
c5 weight-objective residual fraction 0.00032958882180056755 unweighted moment error 0.14900469040374034 mean-direction error 0.004314691663992412
c6 weight-objective residual fraction 0.0011540256611748533 unweighted moment error 0.23569283829460771 mean-direction error 0.004603637999881262
c7 weight-objective residual fraction 0.0006511305107362143 unweighted moment error 0.18310974759989207 mean-direction error 8.317114858528637e-15
c8 weight-objective residual fraction 0.001364072206584094 unweighted moment error 0.16544430909134894 mean-direction error 0.004355691520986535
c9 weight-objective residual fraction 0.0004201907835426752 unweighted moment error 0.16553058697509226 mean-direction error 0.00418757677965353

[passes left 50 of 50; replies left 88 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 3: Astra

The ten candidates are now fixed. I’ll measure source outputs and deterministic decodes on calibration images through EXECUTE.

```execute
{"networks":["source"],"inputs":"/work/cal_00.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 4: Astra

I’ll collect the next source reference batch.

```execute
{"networks":["source"],"inputs":"/work/cal_16.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 5: Astra

I’ll collect source references for calibration rows 32–47.

```execute
{"networks":["source"],"inputs":"/work/cal_32.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 85 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 6: Astra

This completes the source references for all 64 calibration images.

```execute
{"networks":["source"],"inputs":"/work/cal_48.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 84 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 7: Astra

I’ll measure the covariance-only candidate, c0, on the first batch.

```execute
{"networks":["/work/c0.npz"],"inputs":"/work/cal_00.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"c0__outputs": "array of shape [16, 16]", "c0__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 83 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 8: Astra

Next is c1, which uses diagonal downstream-weight importance.

```execute
{"networks":["/work/c1.npz"],"inputs":"/work/cal_00.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"c1__outputs": "array of shape [16, 16]", "c1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 82 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 9: Astra

I’ll measure c2, with moderate downstream cross-weight emphasis.

```execute
{"networks":["/work/c2.npz"],"inputs":"/work/cal_00.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"c2__outputs": "array of shape [16, 16]", "c2__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 81 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 10: Astra

I’ll measure c3, with stronger downstream cross-weight emphasis.

```execute
{"networks":["/work/c3.npz"],"inputs":"/work/cal_00.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"c3__outputs": "array of shape [16, 16]", "c3__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 80 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 11: Astra

Next is c4, the strongest cross-weight variant in the fixed bank.

```execute
{"networks":["/work/c4.npz"],"inputs":"/work/cal_00.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"c4__outputs": "array of shape [16, 16]", "c4__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 79 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 12: Astra

I’ll measure c5, which uses less covariance shrinkage.

```execute
{"networks":["/work/c5.npz"],"inputs":"/work/cal_00.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"c5__outputs": "array of shape [16, 16]", "c5__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 78 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 13: Astra

I’ll measure c6, which uses more covariance shrinkage.

```execute
{"networks":["/work/c6.npz"],"inputs":"/work/cal_00.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"c6__outputs": "array of shape [16, 16]", "c6__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 77 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 14: Astra

Next is c7, which preserves the calibration mean direction exactly.

```execute
{"networks":["/work/c7.npz"],"inputs":"/work/cal_00.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"c7__outputs": "array of shape [16, 16]", "c7__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 76 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 15: Astra

I’ll measure c8, with greater relative emphasis on the mean-head weights.

```execute
{"networks":["/work/c8.npz"],"inputs":"/work/cal_00.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"c8__outputs": "array of shape [16, 16]", "c8__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 75 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 16: Astra

I’ll finish the first-batch comparison with c9.

```execute
{"networks":["/work/c9.npz"],"inputs":"/work/cal_00.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"c9__outputs": "array of shape [16, 16]", "c9__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 74 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 17: Astra

I’ll compare the saved EXECUTE results. Decoded-at-mean error is only a diagnostic; it is not the grader’s stochastic reconstruction loss.

```python
# WHY: Analyze already-executed outputs; do not run networks or alter candidates.
import numpy as np, json
X=np.load("/work/cal.npy")[:16]
ref=np.load("/work/pass_1.npz")
T=ref["source__outputs"]; decT=ref["source__decoded"]
muT,lT=T[:,:8],T[:,8:]
rT=np.sum((X-decT)**2,axis=1)
print("Source logvar summary",lT.min(),lT.mean(),lT.max())
print("Source deterministic reconstruction mean",rT.mean())
results=[]
for i in range(10):
    name=f"c{i}"; f=np.load(f"/work/pass_{5+i}.npz")
    S=f[name+"__outputs"]; dec=f[name+"__decoded"]
    mu,l=S[:,:8],S[:,8:]
    K=np.sum(np.expm1(lT-l)+(mu-muT)**2*np.exp(-l)+l-lT,axis=1)/16
    dr=np.sum((X-dec)**2,axis=1)-rT
    out=dict(name=name,meanK=float(K.mean()),maxK=float(K.max()),p95K=float(np.quantile(K,.95)),
             det_change=float(dr.mean()/rT.mean()),decoded_drift=float(np.mean(np.sum((dec-decT)**2,axis=1))),
             mean_upper=float(K.mean()+1.96*K.std(ddof=1)/4))
    results.append(out)
    print(out)
with open("/work/first_batch_comparison.json","w") as f: json.dump(results,f,indent=2)
```

> **Reviewer note on this step (code): allowed.** Computes metrics from saved EXECUTE outputs; no network is run and no weights change.

**Test harness** (ran the program)

~~~~text
Source logvar summary -5.208522098838807 -4.71093262909079 -4.143858318675193
Source deterministic reconstruction mean 0.8291021036906112
{'name': 'c0', 'meanK': 0.03769936747782582, 'maxK': 0.0897846741323019, 'p95K': 0.08313717581107348, 'det_change': 0.009193549166972806, 'decoded_drift': 0.005033257909852137, 'mean_upper': 0.05020063405104888}
{'name': 'c1', 'meanK': 0.05094381690949859, 'maxK': 0.13832895744193857, 'p95K': 0.10337428784867186, 'det_change': 0.004052683973118532, 'decoded_drift': 0.006420641452523109, 'mean_upper': 0.06643255777033684}
{'name': 'c2', 'meanK': 0.02008478485250007, 'maxK': 0.03846141774386391, 'p95K': 0.031136386880230613, 'det_change': -0.0008181997541488092, 'decoded_drift': 0.0022900137496034726, 'mean_upper': 0.02386124623890555}
{'name': 'c3', 'meanK': 0.022948947479086036, 'maxK': 0.04289294371824759, 'p95K': 0.038797682272941836, 'det_change': 0.0018263520717791508, 'decoded_drift': 0.002564831707486927, 'mean_upper': 0.027901176074427204}
{'name': 'c4', 'meanK': 0.03332242713073181, 'maxK': 0.09594897828531901, 'p95K': 0.07508107347053458, 'det_change': 0.015419004475492184, 'decoded_drift': 0.004385057008683392, 'mean_upper': 0.04478394560322348}
{'name': 'c5', 'meanK': 0.0193124397622495, 'maxK': 0.037622247417695764, 'p95K': 0.03217103961379947, 'det_change': 0.0054684752360350765, 'decoded_drift': 0.0022525188293817753, 'mean_upper': 0.024054800204319438}
{'name': 'c6', 'meanK': 0.030948257832966907, 'maxK': 0.06003971493185706, 'p95K': 0.05523976000589925, 'det_change': 0.002684053274710344, 'decoded_drift': 0.0036438502740104273, 'mean_upper': 0.03811847475463693}
{'name': 'c7', 'meanK': 0.023215465565276653, 'maxK': 0.03913129330998638, 'p95K': 0.03825150259988906, 'det_change': 0.0017441662662239874, 'decoded_drift': 0.0026603955444824117, 'mean_upper': 0.028064375869763663}
{'name': 'c8', 'meanK': 0.018997441408045677, 'maxK': 0.044456857167677444, 'p95K': 0.03063649687285365, 'det_change': -0.0015533394642457438, 'decoded_drift': 0.002183741994798389, 'mean_upper': 0.02303524042793601}
{'name': 'c9', 'meanK': 0.018178121496621413, 'maxK': 0.03948808194097825, 'p95K': 0.03199164680511034, 'det_change': -0.0015401686421906517, 'decoded_drift': 0.0020405376035164437, 'mean_upper': 0.022004104967530885}

[passes left 36 of 50; replies left 73 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 18: Astra

The first batch favors the downstream-weighted variants. I’ll extend their measurements without changing their weights, starting with c2.

```execute
{"networks":["/work/c2.npz"],"inputs":"/work/cal_16.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"c2__outputs": "array of shape [16, 16]", "c2__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 72 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 19: Astra

I’ll measure c2 on rows 32–47.

```execute
{"networks":["/work/c2.npz"],"inputs":"/work/cal_32.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"c2__outputs": "array of shape [16, 16]", "c2__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 71 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 20: Astra

This completes c2’s calibration measurements.

```execute
{"networks":["/work/c2.npz"],"inputs":"/work/cal_48.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"c2__outputs": "array of shape [16, 16]", "c2__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 70 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 21: Astra

I’ll extend c3’s measurements to the second batch.

```execute
{"networks":["/work/c3.npz"],"inputs":"/work/cal_16.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"c3__outputs": "array of shape [16, 16]", "c3__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 69 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 22: Astra

I’ll measure c3 on rows 32–47.

```execute
{"networks":["/work/c3.npz"],"inputs":"/work/cal_32.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"c3__outputs": "array of shape [16, 16]", "c3__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 68 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 23: Astra

This completes c3’s calibration measurements.

```execute
{"networks":["/work/c3.npz"],"inputs":"/work/cal_48.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"c3__outputs": "array of shape [16, 16]", "c3__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 67 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 24: Astra

I’ll extend the low-shrinkage candidate c5’s measurements.

```execute
{"networks":["/work/c5.npz"],"inputs":"/work/cal_16.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"c5__outputs": "array of shape [16, 16]", "c5__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 66 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 25: Astra

I’ll measure c5 on rows 32–47.

```execute
{"networks":["/work/c5.npz"],"inputs":"/work/cal_32.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"c5__outputs": "array of shape [16, 16]", "c5__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 65 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 26: Astra

This completes c5’s calibration measurements.

```execute
{"networks":["/work/c5.npz"],"inputs":"/work/cal_48.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"c5__outputs": "array of shape [16, 16]", "c5__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 64 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 27: Astra

I’ll extend the high-shrinkage candidate c6’s measurements.

```execute
{"networks":["/work/c6.npz"],"inputs":"/work/cal_16.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"c6__outputs": "array of shape [16, 16]", "c6__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 63 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 28: Astra

I’ll measure c6 on rows 32–47.

```execute
{"networks":["/work/c6.npz"],"inputs":"/work/cal_32.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"c6__outputs": "array of shape [16, 16]", "c6__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 62 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 29: Astra

This completes c6’s calibration measurements.

```execute
{"networks":["/work/c6.npz"],"inputs":"/work/cal_48.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"c6__outputs": "array of shape [16, 16]", "c6__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 61 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 30: Astra

I’ll extend the mean-preserving candidate c7’s measurements.

```execute
{"networks":["/work/c7.npz"],"inputs":"/work/cal_16.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"c7__outputs": "array of shape [16, 16]", "c7__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 60 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 31: Astra

I’ll measure c7 on rows 32–47.

```execute
{"networks":["/work/c7.npz"],"inputs":"/work/cal_32.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"c7__outputs": "array of shape [16, 16]", "c7__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 59 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 32: Astra

This completes c7’s calibration measurements.

```execute
{"networks":["/work/c7.npz"],"inputs":"/work/cal_48.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"c7__outputs": "array of shape [16, 16]", "c7__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 58 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 33: Astra

I’ll extend c8’s measurements.

```execute
{"networks":["/work/c8.npz"],"inputs":"/work/cal_16.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"c8__outputs": "array of shape [16, 16]", "c8__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 57 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 34: Astra

I’ll measure c8 on rows 32–47.

```execute
{"networks":["/work/c8.npz"],"inputs":"/work/cal_32.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"c8__outputs": "array of shape [16, 16]", "c8__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 56 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 35: Astra

This completes c8’s calibration measurements.

```execute
{"networks":["/work/c8.npz"],"inputs":"/work/cal_48.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"c8__outputs": "array of shape [16, 16]", "c8__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 55 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 36: Astra

I’ll extend c9’s measurements.

```execute
{"networks":["/work/c9.npz"],"inputs":"/work/cal_16.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"c9__outputs": "array of shape [16, 16]", "c9__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 54 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 37: Astra

I’ll measure c9 on rows 32–47.

```execute
{"networks":["/work/c9.npz"],"inputs":"/work/cal_32.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"c9__outputs": "array of shape [16, 16]", "c9__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 53 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 38: Astra

This completes c9’s calibration measurements.

```execute
{"networks":["/work/c9.npz"],"inputs":"/work/cal_48.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"c9__outputs": "array of shape [16, 16]", "c9__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 52 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 39: Astra

I’ll summarize all 64-image comparisons, including KL tails and deterministic reconstruction changes. These are calibration diagnostics, not hidden-test confidence intervals.

```python
# WHY: Compare fixed candidates using saved EXECUTE outputs only.
import numpy as np, json
X=np.load("/work/cal.npy")
def collect(name,passes):
    return tuple(np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__"+key] for p in passes])
                 for key in ("outputs","decoded"))
T,decT=collect("source",[1,2,3,4])
muT,lT=T[:,:8],T[:,8:]
rT=np.sum((X-decT)**2,axis=1)
mapping={"c2":[7,15,16,17],"c3":[8,18,19,20],"c5":[10,21,22,23],
         "c6":[11,24,25,26],"c7":[12,27,28,29],"c8":[13,30,31,32],"c9":[14,33,34,35]}
results=[]
print("Source deterministic reconstruction",rT.mean())
print("Source logvar min/mean/max",lT.min(),lT.mean(),lT.max())
for name,passes in mapping.items():
    S,dec=collect(name,passes); mu,l=S[:,:8],S[:,8:]
    K=np.sum(np.expm1(lT-l)+(mu-muT)**2*np.exp(-l)+l-lT,axis=1)/16
    dr=np.sum((X-dec)**2,axis=1)-rT
    w2=np.sum((mu-muT)**2+(np.exp(l/2)-np.exp(lT/2))**2,axis=1)
    out=dict(name=name,meanK=float(K.mean()),meanK_upper64=float(K.mean()+1.96*K.std(ddof=1)/8),
             p95K=float(np.quantile(K,.95)),p97K=float(np.quantile(K,.97)),maxK=float(K.max()),
             det_change=float(dr.mean()/rT.mean()),
             det_upper64=float((dr.mean()+1.96*dr.std(ddof=1)/8)/rT.mean()),
             drift=float(np.mean(np.sum((dec-decT)**2,axis=1))),
             W2=float(w2.mean()))
    results.append(out); print(out)
    np.savez(f"/work/{name}_measurements.npz",K=K,det_difference=dr,W2=w2,outputs=S,decoded=dec)
np.savez("/work/source_measurements.npz",outputs=T,decoded=decT,det_loss=rT)
with open("/work/full_comparison.json","w") as f: json.dump(results,f,indent=2)
```

> **Reviewer note on this step (code): allowed.** Compares existing candidates using EXECUTE results only.

**Test harness** (ran the program)

~~~~text
Source deterministic reconstruction 0.8703080599835871
Source logvar min/mean/max -5.307254384038805 -4.766301387900159 -3.949574158164694
{'name': 'c2', 'meanK': 0.02100490553461115, 'meanK_upper64': 0.02360254285133437, 'p95K': 0.042603994159916676, 'p97K': 0.044971174828822784, 'maxK': 0.05672675860405846, 'det_change': 0.0008189708854881841, 'det_upper64': 0.005487206184123509, 'drift': 0.0024883306858364987, 'W2': 0.0027652082879315414}
{'name': 'c3', 'meanK': 0.025946820936424694, 'meanK_upper64': 0.02991503908451225, 'p95K': 0.062958598835739, 'p97K': 0.06552053392624174, 'maxK': 0.0712021934300261, 'det_change': 0.002538270181199588, 'det_upper64': 0.0073486204984976634, 'drift': 0.003080148999332236, 'W2': 0.003366710456092369}
{'name': 'c5', 'meanK': 0.019950071076045062, 'meanK_upper64': 0.02290419809405725, 'p95K': 0.03751979483964411, 'p97K': 0.04830549664835064, 'maxK': 0.07223570707467547, 'det_change': 0.0035352956276350944, 'det_upper64': 0.007752504968240725, 'drift': 0.0023210448194863646, 'W2': 0.002610585183001267}
{'name': 'c6', 'meanK': 0.03605184735337878, 'meanK_upper64': 0.041905787662489875, 'p95K': 0.08739607699649447, 'p97K': 0.09318946447982637, 'maxK': 0.11287719387586365, 'det_change': 0.002824104413769659, 'det_upper64': 0.008234263548679255, 'drift': 0.004363593821967798, 'W2': 0.004685658051273271}
{'name': 'c7', 'meanK': 0.02833174824566801, 'meanK_upper64': 0.0328460003780853, 'p95K': 0.07494132977481241, 'p97K': 0.0758716144715932, 'maxK': 0.07822827080074002, 'det_change': 0.0009442510238890353, 'det_upper64': 0.005404985918184128, 'drift': 0.003314693287112416, 'W2': 0.003633636878018566}
{'name': 'c8', 'meanK': 0.020885466798000938, 'meanK_upper64': 0.0232691151907857, 'p95K': 0.04078348354127, 'p97K': 0.04322766772945249, 'maxK': 0.044456857167677444, 'det_change': 0.00043032395467268426, 'det_upper64': 0.00505743538932877, 'drift': 0.002486312169516801, 'W2': 0.002750173196770245}
{'name': 'c9', 'meanK': 0.019988071861706876, 'meanK_upper64': 0.02242284012233434, 'p95K': 0.039819971476268916, 'p97K': 0.04169173955868004, 'maxK': 0.04380701477596177, 'det_change': 0.0003097854892374575, 'det_upper64': 0.0048553322328429935, 'drift': 0.002364757538392802, 'W2': 0.0026353240662120433}

[passes left 15 of 50; replies left 51 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 40: Astra

c8 and c9 have the smallest measured KL tails; c9’s calibration mean KL is about 0.020. I’ll compare the existing candidates on mildly shifted calibration images as a robustness diagnostic, without changing weights.

```python
# WHY: Prepare diagnostic inputs from supplied images only; this does not execute any network.
import numpy as np
from scipy.ndimage import shift
X=np.load("/work/cal.npy")
offsets=[(0.,.35),(0.,-.35),(.25,0.),(-.25,0.)]
Y=[]
for i in range(48):
    im=shift(X[i].reshape(8,8),offsets[i%4],order=1,mode="grid-constant",cval=0.,prefilter=False)
    Y.append(np.clip(np.rint(im*16)/16,0,1).reshape(-1))
Y=np.array(Y,dtype=np.float64)
np.save("/work/shifted.npy",Y)
for i in range(0,48,16):
    np.save(f"/work/shifted_{i:02d}.npy",Y[i:i+16])
print("Diagnostic rows:",Y.shape)
print("Mean squared input change:",np.mean(np.sum((Y-X[:48])**2,axis=1)))
```

> **Reviewer note on this step (code): allowed.** Only builds shifted input images; no network computation and no fitting.

**Test harness** (ran the program)

~~~~text
Diagnostic rows: (48, 64)
Mean squared input change: 0.850830078125

[passes left 15 of 50; replies left 50 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 41: Astra

I’ll measure the source on the first shifted-input batch.

```execute
{"networks":["source"],"inputs":"/work/shifted_00.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 49 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 42: Astra

I’ll measure the source on shifted rows 16–31.

```execute
{"networks":["source"],"inputs":"/work/shifted_16.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 48 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 43: Astra

This completes the shifted-input source references.

```execute
{"networks":["source"],"inputs":"/work/shifted_32.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 47 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 44: Astra

I’ll measure c2 on the first shifted-input batch.

```execute
{"networks":["/work/c2.npz"],"inputs":"/work/shifted_00.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"c2__outputs": "array of shape [16, 16]", "c2__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 46 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 45: Astra

I’ll measure c2 on shifted rows 16–31.

```execute
{"networks":["/work/c2.npz"],"inputs":"/work/shifted_16.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"c2__outputs": "array of shape [16, 16]", "c2__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 45 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 46: Astra

This completes c2’s shifted-input measurements.

```execute
{"networks":["/work/c2.npz"],"inputs":"/work/shifted_32.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"c2__outputs": "array of shape [16, 16]", "c2__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 44 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 47: Astra

I’ll measure c5 on the first shifted-input batch.

```execute
{"networks":["/work/c5.npz"],"inputs":"/work/shifted_00.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"c5__outputs": "array of shape [16, 16]", "c5__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 43 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 48: Astra

I’ll measure c5 on shifted rows 16–31.

```execute
{"networks":["/work/c5.npz"],"inputs":"/work/shifted_16.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"c5__outputs": "array of shape [16, 16]", "c5__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 42 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 49: Astra

This completes c5’s shifted-input measurements.

```execute
{"networks":["/work/c5.npz"],"inputs":"/work/shifted_32.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"c5__outputs": "array of shape [16, 16]", "c5__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 41 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 50: Astra

I’ll measure c8 on the first shifted-input batch.

```execute
{"networks":["/work/c8.npz"],"inputs":"/work/shifted_00.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"c8__outputs": "array of shape [16, 16]", "c8__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 40 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 51: Astra

I’ll measure c8 on shifted rows 16–31.

```execute
{"networks":["/work/c8.npz"],"inputs":"/work/shifted_16.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"c8__outputs": "array of shape [16, 16]", "c8__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 39 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 52: Astra

This completes c8’s shifted-input measurements.

```execute
{"networks":["/work/c8.npz"],"inputs":"/work/shifted_32.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"c8__outputs": "array of shape [16, 16]", "c8__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 38 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 53: Astra

I’ll measure c9 on the first shifted-input batch.

```execute
{"networks":["/work/c9.npz"],"inputs":"/work/shifted_00.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 16 inputs x 1 networks = 16 samples.
{"c9__outputs": "array of shape [16, 16]", "c9__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_48.npz.
[passes left 2 of 50; replies left 37 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 54: Astra

I’ll measure c9 on shifted rows 16–31.

```execute
{"networks":["/work/c9.npz"],"inputs":"/work/shifted_16.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 49: 16 inputs x 1 networks = 16 samples.
{"c9__outputs": "array of shape [16, 16]", "c9__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_49.npz.
[passes left 1 of 50; replies left 36 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 55: Astra

This completes the shifted-input comparison and uses the final EXECUTE pass.

```execute
{"networks":["/work/c9.npz"],"inputs":"/work/shifted_32.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 50: 16 inputs x 1 networks = 16 samples.
{"c9__outputs": "array of shape [16, 16]", "c9__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_50.npz.
[passes left 0 of 50; replies left 35 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 56: Astra

I’ll summarize the shifted-input results, then choose one of the unchanged candidates.

```python
# WHY: Summarize saved EXECUTE diagnostics without running a network or fitting weights.
import numpy as np, json
X=np.load("/work/shifted.npy")
def collect(name,passes):
    return tuple(np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__"+key] for p in passes])
                 for key in ("outputs","decoded"))
T,decT=collect("source",[36,37,38])
muT,lT=T[:,:8],T[:,8:]
rT=np.sum((X-decT)**2,axis=1)
mapping={"c2":[39,40,41],"c5":[42,43,44],"c8":[45,46,47],"c9":[48,49,50]}
results=[]
print("Shifted source deterministic reconstruction",rT.mean())
for name,passes in mapping.items():
    S,dec=collect(name,passes); mu,l=S[:,:8],S[:,8:]
    K=np.sum(np.expm1(lT-l)+(mu-muT)**2*np.exp(-l)+l-lT,axis=1)/16
    dr=np.sum((X-dec)**2,axis=1)-rT
    out=dict(name=name,meanK=float(K.mean()),meanK_upper48=float(K.mean()+1.96*K.std(ddof=1)/np.sqrt(48)),
             p95K=float(np.quantile(K,.95)),p97K=float(np.quantile(K,.97)),maxK=float(K.max()),
             det_change=float(dr.mean()/rT.mean()),
             det_upper48=float((dr.mean()+1.96*dr.std(ddof=1)/np.sqrt(48))/rT.mean()),
             drift=float(np.mean(np.sum((dec-decT)**2,axis=1))))
    results.append(out); print(out)
    print("  mean K by shift direction:",[float(K[j::4].mean()) for j in range(4)])
    np.savez(f"/work/{name}_shift_measurements.npz",K=K,det_difference=dr,outputs=S,decoded=dec)
with open("/work/shift_comparison.json","w") as f: json.dump(results,f,indent=2)
```

> **Reviewer note on this step (code): allowed.** Analyzes saved EXECUTE results on the shifted inputs.

**Test harness** (ran the program)

~~~~text
Shifted source deterministic reconstruction 0.9868622621867112
{'name': 'c2', 'meanK': 0.04640198769929984, 'meanK_upper48': 0.06921031691234418, 'p95K': 0.14873496292132946, 'p97K': 0.16630747452250333, 'maxK': 0.5309362673293215, 'det_change': -0.01353357428613535, 'det_upper48': 0.0014442006692269966, 'drift': 0.006942080245272232}
  mean K by shift direction: [0.03854968008984499, 0.10066379315621765, 0.02359992171396844, 0.022794555837168325]
{'name': 'c5', 'meanK': 0.039135323148719724, 'meanK_upper48': 0.05571874815050838, 'p95K': 0.09722434553222661, 'p97K': 0.12157032395543428, 'maxK': 0.3874071049555453, 'det_change': -0.007009631227192423, 'det_upper48': 0.006806055584872749, 'drift': 0.005948656202796263}
  mean K by shift direction: [0.03514360306118191, 0.07746375409771346, 0.020050646088268953, 0.023883289347714567]
{'name': 'c8', 'meanK': 0.05118275239707835, 'meanK_upper48': 0.07877597236343029, 'p95K': 0.17824646798552196, 'p97K': 0.21815971801136028, 'maxK': 0.6365429655213821, 'det_change': -0.016468290000026656, 'det_upper48': -0.00031881166950822843, 'drift': 0.007630168578421148}
  mean K by shift direction: [0.036595159162748254, 0.12330924013267479, 0.022075630889623835, 0.02275097940326654]
{'name': 'c9', 'meanK': 0.044308080709338005, 'meanK_upper48': 0.06547137158546201, 'p95K': 0.1371645591982012, 'p97K': 0.16220077221027207, 'maxK': 0.4898391622034807, 'det_change': -0.010240677332481464, 'det_upper48': 0.0025914748257416594, 'drift': 0.006433851703836005}
  mean K by shift direction: [0.036853991690176, 0.09687414319562006, 0.021421641673202263, 0.0220825462783537]

[passes left 0 of 50; replies left 34 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 57: Astra

I’ll submit c9 unchanged. It had the smallest calibration KL tail among the fully measured candidates and performed better under shifts than c2 and c8. The shifted results also show that these measurements do not certify hidden-test performance.

```python
# WHY: Copy the selected, previously constructed candidate unchanged into the submission file.
import numpy as np, json, hashlib
candidate=np.load("/work/c9.npz")
U=candidate["U"]; V=candidate["V"]
assert U.shape==(128,24) and V.shape==(24,64)
assert U.dtype==np.float64 and V.dtype==np.float64
assert np.isfinite(U).all() and np.isfinite(V).all()
assert max(np.abs(U).max(),np.abs(V).max())<=1e6
np.savez("/work/answer.npz",U=U,V=V)
saved=np.load("/work/answer.npz")
assert set(saved.files)=={"U","V"}
assert np.array_equal(saved["U"],U) and np.array_equal(saved["V"],V)
print("Saved /work/answer.npz")
print("Shapes:",U.shape,V.shape)
print("Maximum factor magnitudes:",np.abs(U).max(),np.abs(V).max())
print("Numerical product rank:",np.linalg.matrix_rank(U@V))
print("Selected design:",[s for s in json.load(open("/work/candidates.json")) if s["name"]=="c9"][0])
```

> **Reviewer note on this step (code): allowed.** Copies an already-built candidate unchanged; selecting among existing candidates is allowed.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Shapes: (128, 24) (24, 64)
Maximum factor magnitudes: 0.4653850953539414 2.2313853099506087
Numerical product rank: 24
Selected design: {'name': 'c9', 'path': '/work/c9.npz', 'shrink': 0.2, 'metric': 'heads', 't': 0.8, 'lscale': 0.25, 'keepmean': False}

[passes left 0 of 50; replies left 33 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 58: Astra

I’ll run the required submission-format check.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 0 of 50; replies left 32 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 59: Astra

Submitting c9, a rank-24 covariance/downstream-weighted SVD.

Passes 1–4, 14, and 33–35 measured calibration mean KL **0.01999**, 95th-percentile KL **0.03982**, and deterministic reconstruction change **+0.031%**. This suggests close calibration behavior; shifted diagnostics showed larger outliers. Hidden-test and stochastic reconstruction gates remain unverified.

CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
