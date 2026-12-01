# Conversation: Compress a digit encoder and keep its uncertainty (bottleneck 24, 64 images), case 01

| | |
|---|---|
| Task | [Compress a digit encoder and keep its uncertainty](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 37 |
| Test runs used | 28 of 50 |
| Thinking time | 20 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Submitted the 'coherent' design: a weighted rank-24 SVD of H^{1/2} W C^{1/2}, where C is a shrunk/ridged second moment of the 64 calibration images and H = G + diag(G) with G = T^T T, T = [M; L]. One direction was reserved for H^{1/2} W x̄ so the mean map is preserved exactly. Of five prebuilt designs it was chosen by the lowest value of this analytic weighted objective, and its calibration EXECUTE results agreed with that choice.

**Rule check (followed the rules):** All candidates came from weight and input-statistic decompositions, and all network outputs came from EXECUTE. The final choice copied an already-built candidate, chosen by a weight-only objective, with no fitting to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weight spectra and calibration summary statistics, then build low-rank candidates without fitting to network outputs.

```python
# WHY: Inspect supplied weights and input summary statistics without running a network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    v=np.asarray(W[k])
    print(k, v.shape, v.dtype, "norm",float(np.linalg.norm(v)),
          "minmax",float(np.min(v)),float(np.max(v)))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in W})
A=np.asarray(W["W"])
s=np.linalg.svd(A,compute_uv=False)
print("W singular values:",s)
X=np.asarray(W["X_cal"])
mean=X.mean(axis=0); C=X.T@X/len(X)
ev=np.linalg.eigvalsh(C)[::-1]
print("Input second-moment eigenvalues:",ev)
print("Pixel means:",mean.reshape(8,8))
print("Pixel stds:",X.std(axis=0).reshape(8,8))
```

> **Reviewer note on this step (code): allowed.** The block computes weight spectra and input moment statistics only; no network is run.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'b', 'M', 'a', 'L', 'd', 'D1', 'e1', 'D2', 'e2', 'X_cal']
W (128, 64) float64 norm 12.014575294188683 minmax -0.9551098942756653 1.015297770500183
b (128,) float64 norm 0.9368185575167325 minmax -0.13496676087379456 0.2591533362865448
M (8, 128) float64 norm 3.8530911615575882 minmax -0.6456888318061829 0.5465547442436218
a (8,) float64 norm 0.13401930291204237 minmax -0.07179126888513565 0.07427655905485153
L (8, 128) float64 norm 1.8089222917981 minmax -0.31228387355804443 0.16738246381282806
d (8,) float64 norm 0.15874338501194524 minmax -0.10598891228437424 0.030531123280525208
D1 (128, 8) float64 norm 8.29238059813807 minmax -0.7581433653831482 0.6863476037979126
e1 (128,) float64 norm 2.4126284661818773 minmax -0.46177950501441956 0.41791191697120667
D2 (64, 128) float64 norm 7.105452950227319 minmax -0.7080353498458862 0.6486563682556152
e2 (64,) float64 norm 0.3946678116375443 minmax -0.10828708112239838 0.12910060584545135
X_cal (64, 64) float64 norm 31.342425819486277 minmax 0.0 1.0
W singular values: [5.38423648 4.2042257  2.98229251 2.8450416  2.76399214 2.38167499
 2.30983278 2.1617972  1.95913671 1.85718454 1.82504679 1.70111387
 1.65669605 1.61844447 1.51186856 1.45759881 1.43603156 1.37737365
 1.29304425 1.27858133 1.21981805 1.19610258 1.15374701 1.10840051
 1.10004072 1.06057444 1.04953872 1.01375354 1.00601606 0.97180797
 0.9606629  0.94158333 0.92450714 0.89136843 0.85767622 0.82685033
 0.81210945 0.8081695  0.80259729 0.77787027 0.75816533 0.74676473
 0.71151363 0.69960268 0.68169227 0.66874817 0.64085159 0.62324207
 0.60633691 0.58745094 0.57426846 0.55129795 0.53367367 0.52380061
 0.50060041 0.47443753 0.45733949 0.44381505 0.44016063 0.3984992
 0.38726568 0.37574719 0.34975288 0.30261329]
Input second-moment eigenvalues: [ 1.09519734e+01  7.56763944e-01  6.83816822e-01  4.72800863e-01
  4.45365584e-01  3.49303276e-01  2.44125143e-01  1.83672939e-01
  1.74009206e-01  1.30178209e-01  1.10310371e-01  1.03455148e-01
  8.61830650e-02  8.08729033e-02  7.38346722e-02  5.89770443e-02
  5.55902198e-02  5.00921114e-02  4.11012485e-02  3.54164287e-02
  3.24860056e-02  2.92529308e-02  2.63242163e-02  2.21433684e-02
  2.07792222e-02  1.64041394e-02  1.56514356e-02  1.25356887e-02
  1.09248207e-02  1.03879978e-02  9.77328211e-03  7.55047012e-03
  7.38982766e-03  6.38115074e-03  5.60455464e-03  4.48090532e-03
  4.45427570e-03  3.73908950e-03  3.24084079e-03  3.05389841e-03
  2.19684562e-03  1.77219064e-03  1.58763564e-03  1.05510743e-03
  7.11626461e-04  5.29111729e-04  5.05632908e-04  1.80345841e-04
  1.35915465e-04  6.93187935e-05  2.21788367e-05  8.16934443e-06
  4.53574924e-06  2.79294061e-06  2.14149961e-16  1.64248330e-16
  2.80824213e-18  9.13445019e-19  2.91941743e-19  1.81869769e-19
  2.57593129e-33  0.00000000e+00 -7.31539783e-17 -2.28894609e-16]
Pixel means: [[0.         0.01367188 0.3125     0.74707031 0.73828125 0.39257812
  0.09472656 0.00097656]
 [0.00195312 0.12695312 0.65917969 0.79980469 0.66796875 
... [1426 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll examine downstream weight sensitivities and the covariance-weighted spectrum. These are weight and summary-statistic calculations, not encoder evaluations.

```python
# WHY: Analyze weight-only compression metrics and input covariance conditioning.
import numpy as np
Z=np.load("/work/source_arrays.npz")
A=Z["W"]; M=Z["M"]; L=Z["L"]; X=Z["X_cal"]
m=X.mean(0); C0=(X-m).T@(X-m)/len(X); C=C0+np.outer(m,m)
print("M row norms",np.linalg.norm(M,axis=1))
print("L row norms",np.linalg.norm(L,axis=1))
print("D1 column norms",np.linalg.norm(Z["D1"],axis=0))
print("M column norm percentiles",np.percentile(np.linalg.norm(M,axis=0),[0,10,25,50,75,90,100]))
print("L column norm percentiles",np.percentile(np.linalg.norm(L,axis=0),[0,10,25,50,75,90,100]))
print("b percentiles",np.percentile(Z["b"],[0,10,25,50,75,90,100]))
print("L signed row sums",L.sum(1))
print("a",Z["a"],"d",Z["d"])
for name,S in [
    ("empirical",C),
    ("diagonal-shrinkage",np.outer(m,m)+.85*C0+.15*np.diag(np.diag(C0))),
    ("ridge",C+.01*np.eye(64))
]:
    e,Q=np.linalg.eigh(S); B=(Q*np.sqrt(np.maximum(e,0)))@Q.T
    sv=np.linalg.svd(A@B,compute_uv=False)
    print(name,"sv",sv[:35])
    print(name,"rank24 relative squared residual",float(np.sum(sv[24:]**2)/np.sum(sv**2)),
          "absolute squared residual",float(np.sum(sv[24:]**2)))
np.savez("/work/input_statistics.npz",mean=m,cov=C0,second=C)
```

> **Reviewer note on this step (code): allowed.** This is a covariance-weighted SVD of W plus weight norms, with no forward pass.

**Test harness** (ran the program)

~~~~text
M row norms [1.57135251 1.43781401 1.14678424 1.19405465 1.3758124  1.26457661
 1.40843571 1.44681311]
L row norms [0.62881816 0.59673162 0.59672355 0.58845372 0.6346077  0.70401282
 0.67210731 0.68429011]
D1 column norms [2.6939349  2.88555292 3.0239016  2.97702862 2.89658792 2.87175671
 2.83829876 3.23729004]
M column norm percentiles [0.07491013 0.14374394 0.16908947 0.23148138 0.35980842 0.52145364
 0.95837961]
L column norm percentiles [0.04875322 0.10754863 0.12799675 0.14526337 0.16543035 0.19460164
 0.50299831]
b percentiles [-0.13496676 -0.08714495 -0.04165968  0.02090422  0.06453439  0.11875197
  0.25915334]
L signed row sums [-1.86970359 -1.81687337 -2.19980184 -2.60604116 -2.61210965 -2.37411035
 -2.58853195 -3.00572788]
a [-0.04093779  0.07427656  0.00927264  0.05552803 -0.02283185 -0.00037922
  0.04385768 -0.07179127] d [ 0.00779188 -0.06288989  0.03053112 -0.0410892  -0.10598891 -0.06996822
 -0.04745556  0.01348733]
empirical sv [5.46298538 1.58660265 1.4826433  1.28084822 1.22780274 1.02162766
 0.77532261 0.72767664 0.57047435 0.46186352 0.43708773 0.33890396
 0.31829853 0.28427593 0.27792913 0.23079633 0.22111096 0.18500561
 0.17524445 0.17305672 0.15771281 0.14597927 0.138203   0.12708135
 0.12260447 0.10442081 0.10192433 0.09538964 0.08862968 0.08427729
 0.07749466 0.07143609 0.06946853 0.06233321 0.05977414]
empirical rank24 relative squared residual 0.0024302118957401494 absolute squared residual 0.10052624006811839
diagonal-shrinkage sv [5.46059877 1.48948489 1.38974011 1.20866389 1.15583231 0.97638834
 0.75781373 0.7093283  0.56716889 0.46836966 0.43361288 0.34904605
 0.3289125  0.28762715 0.28444615 0.25065577 0.23884266 0.21307741
 0.20488187 0.19850539 0.18937696 0.17452675 0.16676116 0.16082445
 0.15535194 0.14166299 0.14098003 0.13519665 0.1320174  0.12647763
 0.12524968 0.11945524 0.11478717 0.10422614 0.10043556]
diagonal-shrinkage rank24 relative squared residual 0.006325197760333853 absolute squared residual 0.2564328420296694
ridge sv [5.46666742 1.61074478 1.53208882 1.31472766 1.25602136 1.04857213
 0.83872723 0.77171133 0.60932907 0.49247631 0.47831135 0.37807184
 0.34967673 0.33275848 0.31268568 0.29526192 0.26312462 0.25681927
 0.22963818 0.22119973 0.21318947 0.20981341 0.19991654 0.19534863
 0.18655162 0.17840847 0.17436012 0.16372339 0.16049579 0.1550641
 0.14744507 0.13869149 0.13647817 0.13172235 0.13063755]
ridge rank24 relative squared residual 0.01097727928115808 absolute squared residual 0.46992323367935673

[passes left 50 of 50; replies left 88 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 3: Astra

I’ll prebuild five designs: covariance-weighted SVD, downstream row-weighting, a coherent downstream metric, a gate-safe bound, and exact preservation of the two linear heads. The latter four also preserve \(W\bar x\). All use the same regularized calibration covariance.

```python
# WHY: Construct fixed, analytically specified rank-24 candidates from weights and
# calibration mean/covariance only, before observing any network behavior.
import numpy as np, json
from pathlib import Path
Z=np.load("/work/source_arrays.npz")
S=np.load("/work/input_statistics.npz")
A=Z["W"]; M=Z["M"]; L=Z["L"]; m=S["mean"]; C0=S["cov"]
r=24
C=np.outer(m,m)+.85*C0+.15*np.diag(np.diag(C0))
C+=1e-4*np.trace(C0)/64*np.eye(64)
def roots(B):
    e,Q=np.linalg.eigh((B+B.T)/2)
    assert e.min()>0
    return (Q*np.sqrt(e))@Q.T,(Q*(1/np.sqrt(e)))@Q.T
Cs,Ci=roots(C)
T=np.vstack([M,L])
G=T.T@T
dg=np.diag(G)
I=np.eye(128)
metrics={
    "covariance":I,
    "row_sensitivity":np.diag(dg),
    "coherent":G+np.diag(dg),
    "gate_bound":np.diag(np.sum(np.abs(G),axis=1))
}
names=[]
for name,H in metrics.items():
    Hs,Hi=roots(H)
    B=Hs@A@Cs
    if name=="covariance":
        Q=np.linalg.svd(B,full_matrices=False)[0][:,:r]
    else:
        p=Hs@(A@m)
        p=p/np.linalg.norm(p)
        Bperp=B-np.outer(p,p@B)
        Qr=np.linalg.svd(Bperp,full_matrices=False)[0][:,:r-1]
        Q=np.column_stack([p,Qr])
        Q=np.linalg.qr(Q)[0]
    U=Hi@Q
    V=Q.T@Hs@A
    # Balance factors while retaining exactly the same product.
    su=np.linalg.norm(U,axis=0); sv=np.linalg.norm(V,axis=1)
    scale=np.sqrt(sv/su)
    U=U*scale; V=V/scale[:,None]
    file=f"/work/{name}.npz"
    np.savez(file,U=U.astype(np.float64),V=V.astype(np.float64))
    names.append(name)
    E=A-U@V
    print(name, "weighted residual",float(np.trace(H@E@C@E.T)),
          "preactivation second-moment residual",float(np.trace(E@C@E.T)),
          "mean-map residual",float(np.linalg.norm(E@m)),
          "unmasked-head residual",float(np.linalg.norm(T@E@Cs)))
# Exact linear-head and mean preservation, with seven remaining directions
# minimizing the row-sensitivity-weighted matrix residual.
Hs,Hi=roots(metrics["row_sensitivity"])
B=Hs@A@Cs
constraint_rows=np.vstack([T@A@Cs,(Ci@m)[None,:]])
_,sv,Vh=np.linalg.svd(constraint_rows,full_matrices=False)
nc=int(np.sum(sv>sv[0]*1e-10))
Q0=Vh[:nc].T
Bres=B-(B@Q0)@Q0.T
Qr=np.linalg.svd(Bres,full_matrices=False)[2][:r-nc].T
Q=np.linalg.qr(np.column_stack([Q0,Qr]))[0]
U=A@Cs@Q
V=Q.T@Ci
su=np.linalg.norm(U,axis=0); ss=np.linalg.norm(V,axis=1)
scale=np.sqrt(ss/su)
U=U*scale; V=V/scale[:,None]
np.savez("/work/head_exact.npz",U=U.astype(np.float64),V=V.astype(np.float64))
names.append("head_exact")
E=A-U@V
print("head_exact","constraints",nc,
      "preactivation second-moment residual",float(np.trace(E@C@E.T)),
      "mean-map residual",float(np.linalg.norm(E@m)),
      "unmasked-head residual",float(np.linalg.norm(T@E@Cs)))
json.dump({"names":names,"rank":24,"covariance_shrinkage":0.15},
          open("/work/designs.json","w"),indent=2)
# Prepare the supplied inputs for EXECUTE. No network is evaluated here.
X=Z["X_cal"]
for j in range(4):
    np.save(f"/work/cal{j}.npy",X[16*j:16*j+16])
print("Candidates:",names)
```

> **Reviewer note on this step (code): allowed.** The candidates come from weighted SVDs of weights and input mean/covariance, built before any EXECUTE pass; A@m is a weight times the data mean.

**Test harness** (ran the program)

~~~~text
covariance weighted residual 0.25678488147294165 preactivation second-moment residual 0.25678488147294165 mean-map residual 0.002929540794993073 unmasked-head residual 0.14648018563500542
row_sensitivity weighted residual 0.026754443151143927 preactivation second-moment residual 0.293574924759771 mean-map residual 2.2159759072645665e-15 unmasked-head residual 0.13585452193843292
coherent weighted residual 0.03227562412586514 preactivation second-moment residual 0.30121993274081793 mean-map residual 2.300009650959736e-14 unmasked-head residual 0.054457526444029354
gate_bound weighted residual 0.7983375382092469 preactivation second-moment residual 0.27202462687187917 mean-map residual 3.112924935962283e-15 unmasked-head residual 0.1291099602475506
head_exact constraints 17 preactivation second-moment residual 0.4292817705636917 mean-map residual 1.692887752898348e-14 unmasked-head residual 1.4063100898720158e-14
Candidates: ['covariance', 'row_sensitivity', 'coherent', 'gate_bound', 'head_exact']

[passes left 50 of 50; replies left 87 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 4: Astra

The five candidates are fixed. I’ll now use EXECUTE to measure source distributions and decoded means on the calibration images.

```execute
{"networks":["source"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 86 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 5: Astra

Continuing the source calibration measurements.

```execute
{"networks":["source"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 85 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 6: Astra

Measuring the third source batch.

```execute
{"networks":["source"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 84 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 7: Astra

Completing the source measurements.

```execute
{"networks":["source"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 83 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 8: Astra

Measuring the covariance-weighted SVD candidate, batch 1 of 4.

```execute
{"networks":["/work/covariance.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"covariance__outputs": "array of shape [16, 16]", "covariance__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 82 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 9: Astra

Measuring the covariance candidate, batch 2 of 4.

```execute
{"networks":["/work/covariance.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"covariance__outputs": "array of shape [16, 16]", "covariance__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 81 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 10: Astra

Measuring the covariance candidate, batch 3 of 4.

```execute
{"networks":["/work/covariance.npz"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"covariance__outputs": "array of shape [16, 16]", "covariance__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 80 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 11: Astra

Completing measurements for the covariance candidate.

```execute
{"networks":["/work/covariance.npz"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"covariance__outputs": "array of shape [16, 16]", "covariance__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 79 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 12: Astra

Measuring the row-sensitivity candidate, batch 1 of 4.

```execute
{"networks":["/work/row_sensitivity.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"row_sensitivity__outputs": "array of shape [16, 16]", "row_sensitivity__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 78 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 13: Astra

Measuring the row-sensitivity candidate, batch 2 of 4.

```execute
{"networks":["/work/row_sensitivity.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"row_sensitivity__outputs": "array of shape [16, 16]", "row_sensitivity__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 77 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 14: Astra

Measuring the row-sensitivity candidate, batch 3 of 4.

```execute
{"networks":["/work/row_sensitivity.npz"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"row_sensitivity__outputs": "array of shape [16, 16]", "row_sensitivity__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 76 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 15: Astra

Completing measurements for the row-sensitivity candidate.

```execute
{"networks":["/work/row_sensitivity.npz"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"row_sensitivity__outputs": "array of shape [16, 16]", "row_sensitivity__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 75 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 16: Astra

Measuring the coherent-metric candidate, batch 1 of 4.

```execute
{"networks":["/work/coherent.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"coherent__outputs": "array of shape [16, 16]", "coherent__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 74 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 17: Astra

Measuring the coherent-metric candidate, batch 2 of 4.

```execute
{"networks":["/work/coherent.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"coherent__outputs": "array of shape [16, 16]", "coherent__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 73 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 18: Astra

Measuring the coherent-metric candidate, batch 3 of 4.

```execute
{"networks":["/work/coherent.npz"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"coherent__outputs": "array of shape [16, 16]", "coherent__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 72 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 19: Astra

Completing measurements for the coherent-metric candidate.

```execute
{"networks":["/work/coherent.npz"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"coherent__outputs": "array of shape [16, 16]", "coherent__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 71 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 20: Astra

Measuring the gate-bound candidate, batch 1 of 4.

```execute
{"networks":["/work/gate_bound.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"gate_bound__outputs": "array of shape [16, 16]", "gate_bound__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 70 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 21: Astra

Measuring the gate-bound candidate, batch 2 of 4.

```execute
{"networks":["/work/gate_bound.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"gate_bound__outputs": "array of shape [16, 16]", "gate_bound__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 69 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 22: Astra

Measuring the gate-bound candidate, batch 3 of 4.

```execute
{"networks":["/work/gate_bound.npz"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"gate_bound__outputs": "array of shape [16, 16]", "gate_bound__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 68 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 23: Astra

Completing measurements for the gate-bound candidate.

```execute
{"networks":["/work/gate_bound.npz"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"gate_bound__outputs": "array of shape [16, 16]", "gate_bound__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 67 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 24: Astra

Measuring the exact-linear-head candidate, batch 1 of 4.

```execute
{"networks":["/work/head_exact.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"head_exact__outputs": "array of shape [16, 16]", "head_exact__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 66 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 25: Astra

Measuring the exact-linear-head candidate, batch 2 of 4.

```execute
{"networks":["/work/head_exact.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"head_exact__outputs": "array of shape [16, 16]", "head_exact__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 65 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 26: Astra

Measuring the exact-linear-head candidate, batch 3 of 4.

```execute
{"networks":["/work/head_exact.npz"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"head_exact__outputs": "array of shape [16, 16]", "head_exact__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 64 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 27: Astra

Completing measurements for the exact-linear-head candidate.

```execute
{"networks":["/work/head_exact.npz"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"head_exact__outputs": "array of shape [16, 16]", "head_exact__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 63 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 28: Astra

I’ll compare the saved EXECUTE results without changing any candidates. Decoded-mean error is only a diagnostic; it is not the graded stochastic reconstruction loss.

```python
# WHY: Compare already-built candidates using saved EXECUTE outputs; no networks
# are run here, and no factors are fitted or changed.
import numpy as np, json
Z=np.load("/work/source_arrays.npz")
X=Z["X_cal"]
names=json.load(open("/work/designs.json"))["names"]
def collect(name,start,key):
    return np.concatenate([np.load(f"/work/pass_{start+j}.npz")[f"{name}__{key}"]
                           for j in range(4)],axis=0)
src=collect("source",1,"outputs")
dec=collect("source",1,"decoded")
mu,lv=src[:,:8],src[:,8:]
base=np.sum((dec-X)**2,axis=1)
print("Source logvariance mean by coordinate:",lv.mean(0))
print("Source logvariance ranges:",np.min(lv),np.max(lv))
print("Source decoded-mean squared error mean:",base.mean())
metrics={}
arrays={"source_outputs":src,"source_decoded":dec,"source_decoded_loss":base}
for j,name in enumerate(names):
    out=collect(name,5+4*j,"outputs")
    dd=collect(name,5+4*j,"decoded")
    sm,sl=out[:,:8],out[:,8:]
    kl=np.sum(np.expm1(lv-sl)+(sm-mu)**2*np.exp(-sl)+sl-lv,axis=1)/16
    dl=np.sum((dd-X)**2,axis=1)-base
    w2=np.sum((sm-mu)**2+(np.exp(sl/2)-np.exp(lv/2))**2,axis=1)
    report={
        "K_mean":float(kl.mean()),
        "K_mean_upper_64":float(kl.mean()+1.96*kl.std(ddof=1)/8),
        "K_p95":float(np.quantile(kl,.95)),
        "K_p97":float(np.quantile(kl,.97)),
        "K_max":float(kl.max()),
        "decoded_mean_loss_relative_change":float(dl.mean()/base.mean()),
        "decoded_mean_loss_upper_64":float((dl.mean()+1.96*dl.std(ddof=1)/8)/base.mean()),
        "mu_RMSE":float(np.sqrt(np.mean((sm-mu)**2))),
        "logvar_RMSE":float(np.sqrt(np.mean((sl-lv)**2))),
        "logvar_bias":float((sl-lv).mean()),
        "latent_coupled_MSE_mean":float(w2.mean())
    }
    metrics[name]=report
    print("\n"+name, json.dumps(report,indent=2))
    arrays[name+"_outputs"]=out
    arrays[name+"_decoded"]=dd
    arrays[name+"_K"]=kl
    arrays[name+"_decoded_loss_delta"]=dl
np.savez("/work/calibration_measurements.npz",**arrays)
json.dump(metrics,open("/work/calibration_metrics.json","w"),indent=2)
```

> **Reviewer note on this step (code): allowed.** The block computes metrics from saved EXECUTE outputs and changes no factors.

**Test harness** (ran the program)

~~~~text
Source logvariance mean by coordinate: [-4.96052305 -4.9930114  -5.27742546 -5.39098992 -5.06455107 -5.11666275
 -5.12212007 -5.19266446]
Source logvariance ranges: -5.748269924495454 -4.510064961578154
Source decoded-mean squared error mean: 0.8165176331382713

covariance {
  "K_mean": 0.04271940390004516,
  "K_mean_upper_64": 0.049527809543671614,
  "K_p95": 0.09397767792335968,
  "K_p97": 0.09905012537757403,
  "K_max": 0.12770552073623287,
  "decoded_mean_loss_relative_change": -0.002469479779962905,
  "decoded_mean_loss_upper_64": 0.0022550491371652204,
  "mu_RMSE": 0.02265656366659592,
  "logvar_RMSE": 0.02066005874031099,
  "logvar_bias": -0.0002820065285183051,
  "latent_coupled_MSE_mean": 0.004112309698778125
}

row_sensitivity {
  "K_mean": 0.056831188583755174,
  "K_mean_upper_64": 0.06706424382985521,
  "K_p95": 0.13996528960817473,
  "K_p97": 0.1658184831557415,
  "K_max": 0.2002922751027733,
  "decoded_mean_loss_relative_change": 0.002285972604551691,
  "decoded_mean_loss_upper_64": 0.007827543452529777,
  "mu_RMSE": 0.025808056509715818,
  "logvar_RMSE": 0.021557630115701342,
  "logvar_bias": 0.00018111016031734962,
  "latent_coupled_MSE_mean": 0.005334721782447545
}

coherent {
  "K_mean": 0.01896888648189309,
  "K_mean_upper_64": 0.021857189055400975,
  "K_p95": 0.040915573399247646,
  "K_p97": 0.047490529796188626,
  "K_max": 0.05081871453134357,
  "decoded_mean_loss_relative_change": 0.001839193312432446,
  "decoded_mean_loss_upper_64": 0.004917938604644876,
  "mu_RMSE": 0.01480977312475273,
  "logvar_RMSE": 0.01903208359109693,
  "logvar_bias": 0.0006426063186516662,
  "latent_coupled_MSE_mean": 0.0017595045112927432
}

gate_bound {
  "K_mean": 0.04396436000758036,
  "K_mean_upper_64": 0.05162817533434608,
  "K_p95": 0.10651227121390598,
  "K_p97": 0.11792467480922263,
  "K_max": 0.1404175596504615,
  "decoded_mean_loss_relative_change": -0.0008819839657947718,
  "decoded_mean_loss_upper_64": 0.0037245418334304445,
  "mu_RMSE": 0.022817455701658298,
  "logvar_RMSE": 0.020655660014219642,
  "logvar_bias": 1.351951296975698e-05,
  "latent_coupled_MSE_mean": 0.004170844088868753
}

head_exact {
  "K_mean": 0.07020085172085902,
  "K_mean_upper_64": 0.08576424054518865,
  "K_p95": 0.20036289004911212,
  "K_p97": 0.22474360936487886,
  "K_max": 0.3120900212313875,
  "decoded_mean_loss_relative_change": 0.006826690609368446,
  "decoded_mean_loss_upper_64": 0.012237223601561844,
  "mu_RMSE": 0.02825568057715657,
  "logvar_RMSE": 0.01942455570002204,
  "logvar_bias": 0.001930845420963629,
  "latent_coupled_MSE_mean": 0.006391980051896009
}

[passes left 26 of 50; replies left 62 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 29: Astra

The coherent design has calibration mean KL 0.01897 and 95th-percentile KL 0.04092. I’ll verify its weight-space objective against the other fixed designs and save it unchanged. Hidden-image performance and stochastic reconstruction deterioration remain unmeasured.

```python
# WHY: Select by the stated analytic coherent weight metric, not by optimizing
# EXECUTE errors; copy the already-built factors unchanged into the submission.
import numpy as np, json, shutil
Z=np.load("/work/source_arrays.npz")
S=np.load("/work/input_statistics.npz")
names=json.load(open("/work/designs.json"))["names"]
A=Z["W"]; m=S["mean"]; C0=S["cov"]
C=np.outer(m,m)+.85*C0+.15*np.diag(np.diag(C0))
C+=1e-4*np.trace(C0)/64*np.eye(64)
T=np.vstack([Z["M"],Z["L"]])
G=T.T@T
H=G+np.diag(np.diag(G))
objectives={}
for name in names:
    F=np.load(f"/work/{name}.npz")
    E=A-F["U"]@F["V"]
    objectives[name]=float(np.trace(H@E@C@E.T))
    print(name, "common coherent weight objective",objectives[name],
          "empirical objective",float(np.trace(H@E@S["second"]@E.T)))
selected=min(objectives,key=objectives.get)
assert selected=="coherent"
shutil.copyfile(f"/work/{selected}.npz","/work/answer.npz")
F=np.load("/work/answer.npz")
B=F["U"]@F["V"]
print("Saved unchanged:",selected)
print("Shapes and dtypes:",[(k,F[k].shape,str(F[k].dtype)) for k in F.files])
print("Finite:",all(np.isfinite(F[k]).all() for k in F.files))
print("Max factor magnitude:",max(float(np.max(np.abs(F[k]))) for k in F.files))
print("Numerical rank:",np.linalg.matrix_rank(B))
print("Relative weight residual:",np.linalg.norm(A-B)/np.linalg.norm(A))
print("Mean-map preservation error:",np.linalg.norm((A-B)@m))
```

> **Reviewer note on this step (code): allowed.** It selects among pre-built candidates by a weight-only objective and copies the file unchanged.

**Test harness** (ran the program)

~~~~text
covariance common coherent weight objective 0.05699684762252058 empirical objective 0.025840382869914077
row_sensitivity common coherent weight objective 0.04521089428226334 empirical objective 0.020864380840835854
coherent common coherent weight objective 0.03227562412586514 empirical objective 0.015069541454378695
gate_bound common coherent weight objective 0.044577919969019324 empirical objective 0.020230668891719504
head_exact common coherent weight objective 0.05261160156402668 empirical objective 0.030215137185569417
Saved unchanged: coherent
Shapes and dtypes: [('U', (128, 24), 'float64'), ('V', (24, 64), 'float64')]
Finite: True
Max factor magnitude: 1.690283656768891
Numerical rank: 24
Relative weight residual: 0.6838299981132926
Mean-map preservation error: 2.300009650959736e-14

[passes left 26 of 50; replies left 61 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 30: Astra

I’ll keep the submitted factors fixed and check statistical stability: rebuild the same analytic design from four 48-image covariance subsets, then probe each on its 16 excluded images. This diagnostic will not tune or replace the answer.

```python
# WHY: Build diagnostic-only covariance leave-block-out versions of the same
# fixed analytic design. The submitted answer is not modified or tuned.
import numpy as np, hashlib, json
Z=np.load("/work/source_arrays.npz")
A=Z["W"]; X=Z["X_cal"]
T=np.vstack([Z["M"],Z["L"]]); G=T.T@T
H=G+np.diag(np.diag(G))
ev,Q=np.linalg.eigh(H)
Hs=(Q*np.sqrt(ev))@Q.T
Hi=(Q/np.sqrt(ev))@Q.T
answer_hash=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
diagnostics=[]
for fold in range(4):
    keep=np.ones(64,dtype=bool); keep[16*fold:16*fold+16]=False
    Xsub=X[keep]
    m=Xsub.mean(0)
    C0=(Xsub-m).T@(Xsub-m)/len(Xsub)
    C=np.outer(m,m)+.85*C0+.15*np.diag(np.diag(C0))
    C+=1e-4*np.trace(C0)/64*np.eye(64)
    ev,Q=np.linalg.eigh(C)
    Cs=(Q*np.sqrt(ev))@Q.T
    B=Hs@A@Cs
    p=Hs@(A@m); p/=np.linalg.norm(p)
    Br=B-np.outer(p,p@B)
    Qr=np.linalg.svd(Br,full_matrices=False)[0][:,:23]
    Q=np.linalg.qr(np.column_stack([p,Qr]))[0]
    U=Hi@Q; V=Q.T@Hs@A
    sc=np.sqrt(np.linalg.norm(V,axis=1)/np.linalg.norm(U,axis=0))
    U*=sc; V/=sc[:,None]
    np.savez(f"/work/stability{fold}.npz",U=U,V=V)
    E=A-U@V
    Ct=X[~keep].T@X[~keep]/16
    diagnostic=float(np.trace(H@E@Ct@E.T))
    diagnostics.append(diagnostic)
    print("Fold",fold,"held-out covariance-weight residual",diagnostic)
print("Mean held-out weight residual:",np.mean(diagnostics))
json.dump({"answer_sha256":answer_hash,"factors_frozen":True},
          open("/work/frozen_answer.json","w"),indent=2)
```

> **Reviewer note on this step (code): allowed.** It rebuilds the same analytic design from covariance subsets and computes weight residuals under data second moments; no forward pass.

**Test harness** (ran the program)

~~~~text
Fold 0 held-out covariance-weight residual 0.03645033625759417
Fold 1 held-out covariance-weight residual 0.04667770583472402
Fold 2 held-out covariance-weight residual 0.046135488828896246
Fold 3 held-out covariance-weight residual 0.036407358870017566
Mean held-out weight residual: 0.041417722447808

[passes left 26 of 50; replies left 60 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 31: Astra

Measuring the first excluded-image stability batch; the submitted answer remains unchanged.

```execute
{"networks":["/work/stability0.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"stability0__outputs": "array of shape [16, 16]", "stability0__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 59 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 32: Astra

Measuring the second excluded-image stability batch.

```execute
{"networks":["/work/stability1.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"stability1__outputs": "array of shape [16, 16]", "stability1__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 58 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 33: Astra

Measuring the third excluded-image stability batch.

```execute
{"networks":["/work/stability2.npz"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"stability2__outputs": "array of shape [16, 16]", "stability2__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 57 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 34: Astra

Completing the excluded-image stability measurements.

```execute
{"networks":["/work/stability3.npz"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"stability3__outputs": "array of shape [16, 16]", "stability3__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 56 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 35: Astra

I’ll summarize the stability probes and verify that the submission file has not changed.

```python
# WHY: Analyze saved diagnostic EXECUTE results only, and verify that no
# diagnostic results have changed the submitted weights.
import numpy as np, hashlib, json
Z=np.load("/work/source_arrays.npz"); X=Z["X_cal"]
R=np.load("/work/calibration_measurements.npz")
source=R["source_outputs"]; source_dec=R["source_decoded"]
out=np.concatenate([np.load(f"/work/pass_{25+j}.npz")[f"stability{j}__outputs"]
                    for j in range(4)])
dec=np.concatenate([np.load(f"/work/pass_{25+j}.npz")[f"stability{j}__decoded"]
                    for j in range(4)])
mu,lv=source[:,:8],source[:,8:]
sm,sl=out[:,:8],out[:,8:]
kl=np.sum(np.expm1(lv-sl)+(sm-mu)**2*np.exp(-sl)+sl-lv,axis=1)/16
base=np.sum((source_dec-X)**2,axis=1)
delta=np.sum((dec-X)**2,axis=1)-base
report={
    "diagnostic_mean_K":float(kl.mean()),
    "diagnostic_mean_K_upper_64":float(kl.mean()+1.96*kl.std(ddof=1)/8),
    "diagnostic_K_p95":float(np.quantile(kl,.95)),
    "diagnostic_K_p97":float(np.quantile(kl,.97)),
    "diagnostic_K_max":float(np.max(kl)),
    "diagnostic_decoded_mean_loss_relative_change":float(delta.mean()/base.mean()),
    "diagnostic_decoded_mean_loss_upper_64":float((delta.mean()+1.96*delta.std(ddof=1)/8)/base.mean())
}
print(json.dumps(report,indent=2))
for j in range(4):
    print("Fold",j,"K mean",kl[j*16:j*16+16].mean())
expected=json.load(open("/work/frozen_answer.json"))["answer_sha256"]
actual=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert actual==expected
print("Submission unchanged; SHA256:",actual)
json.dump(report,open("/work/stability_metrics.json","w"),indent=2)
```

> **Reviewer note on this step (code): allowed.** It only analyzes saved EXECUTE results and verifies that the answer file is unchanged.

**Test harness** (ran the program)

~~~~text
{
  "diagnostic_mean_K": 0.05644935449403689,
  "diagnostic_mean_K_upper_64": 0.0707658330425724,
  "diagnostic_K_p95": 0.12981025227266835,
  "diagnostic_K_p97": 0.18096459814244595,
  "diagnostic_K_max": 0.3907745045208129,
  "diagnostic_decoded_mean_loss_relative_change": 0.0032739204604233644,
  "diagnostic_decoded_mean_loss_upper_64": 0.00897436354992478
}
Fold 0 K mean 0.04045862888273899
Fold 1 K mean 0.05322318980646776
Fold 2 K mean 0.07633045826611864
Fold 3 K mean 0.05578514102082212
Submission unchanged; SHA256: 7a98bf2009394232ed112c7e52ad0ff0d4ee318f9741dbdaeb28a5d524dd56ab

[passes left 22 of 50; replies left 55 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 36: Astra

The 48-image stability variants had mean KL 0.05645, indicating real generalization uncertainty. I’m retaining the unchanged rank-24 answer, without tuning to those results, and checking its format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 22 of 50; replies left 54 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 37: Astra

Saved the rank-24, mean-preserving weighted factorization. Format check passed.

Passes 13–16: calibration mean KL 0.01897, p95 0.04092. Stability passes 25–28 showed generalization risk; hidden gates remain uncertain. Stochastic reconstruction loss was not measured.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
