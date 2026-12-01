# Conversation: Compress a digit encoder and keep its uncertainty (bottleneck 32, 64 images), case 04

| | |
|---|---|
| Task | [Compress a digit encoder and keep its uncertainty](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 46 |
| Test runs used | 37 of 50 |
| Thinking time | 21 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver took a two-sided weighted SVD of W, with sqrt(H) on the output side and sqrt(S) on the input side, truncated it to rank 32 and mapped the factors back: U = H^{-1/2} P sqrt(t), V = sqrt(t) Q^T S^{-1/2}. On the input side, S = m m^T + 0.85 C + 0.15 diag(C) + 1e-4 I is a shrunk calibration second moment; on the output side, H = G + diag(G) with G = M^T M + 2 L^T L, built from the encoder head weights only. It built 8 such variants and compared them by EXECUTE on calibration and noisy stress images, then submitted the 15%-shrinkage joint variant (cov15_joint).

**Rule check (followed the rules):** Candidates were built by weighted SVD from weights and calibration mean/covariance, then evaluated only via EXECUTE and selected among. No execution outside EXECUTE and no fitting occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights and calibration mean/covariance, then construct low-rank factors using weight-only criteria. Network evaluations will use EXECUTE only.

```python
# WHY: Inspect supplied arrays, weight spectra, and permitted calibration summary statistics.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    z=np.asarray(W[k])
    print(k, z.shape, z.dtype, "norm", float(np.linalg.norm(z)),
          "range", float(np.min(z)),float(np.max(z)))
A=np.asarray(W["W"])
X=np.asarray(W["X_cal"])
m=X.mean(axis=0)
C=(X-m).T@(X-m)/len(X)
S=X.T@X/len(X)
print("W singular values:", np.linalg.svd(A,compute_uv=False))
print("input covariance eigenvalues:",np.linalg.eigvalsh(C)[::-1])
print("input means:", m.reshape(8,8))
print("input std:",np.sqrt(np.diag(C)).reshape(8,8))
print("W column norms:",np.linalg.norm(A,axis=0).reshape(8,8))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/input_statistics.npz",mean=m,cov=C,second=S)
np.save("/work/calibration.npy",X)
```

> **Reviewer note on this step (code): allowed.** Only weight spectra and summary statistics of the supplied inputs are computed; no network is run.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'b', 'M', 'a', 'L', 'd', 'D1', 'e1', 'D2', 'e2', 'X_cal']
W (128, 64) float64 norm 12.290171974187352 range -0.9755080342292786 1.0356857776641846
b (128,) float64 norm 1.0508161591649956 range -0.1497969925403595 0.28377318382263184
M (8, 128) float64 norm 4.080393716842405 range -0.5370859503746033 0.728218674659729
a (8,) float64 norm 0.12610306596021442 range -0.06680803745985031 0.06705094873905182
L (8, 128) float64 norm 1.7949590654147656 range -0.18148961663246155 0.11755376309156418
d (8,) float64 norm 0.17480312260995795 range -0.0963563472032547 0.056130532175302505
D1 (128, 8) float64 norm 8.09069861059306 range -0.6729797124862671 1.0452420711517334
e1 (128,) float64 norm 2.5547992409155884 range -0.46425771713256836 0.39245420694351196
D2 (64, 128) float64 norm 7.201800559291289 range -0.6751068234443665 0.6085218787193298
e2 (64,) float64 norm 0.3932524835358516 range -0.1120322123169899 0.10251977294683456
X_cal (64, 64) float64 norm 30.95138577269199 range 0.0 1.0
W singular values: [5.07448661 4.0111178  3.49290441 3.09862593 2.65621453 2.59580189
 2.38736199 2.15757879 2.09040262 1.99878889 1.90054693 1.71503153
 1.70471522 1.60358395 1.57534167 1.55205445 1.50685307 1.47272023
 1.41025388 1.38760349 1.34757841 1.28731726 1.25593457 1.22469119
 1.16289908 1.15527905 1.08610972 1.07247292 1.06423702 1.01309895
 1.00449708 0.96743607 0.95392333 0.93786607 0.9108418  0.89201031
 0.86141116 0.84100048 0.8266158  0.79837464 0.78004442 0.76102478
 0.74875268 0.72251656 0.71425986 0.69446548 0.65781242 0.6499251
 0.60764982 0.58819283 0.57187531 0.55731527 0.54859104 0.51566141
 0.51481986 0.48176037 0.45593764 0.44905717 0.43055276 0.40246466
 0.3737013  0.35343887 0.3250699  0.31715246]
input covariance eigenvalues: [ 8.13885925e-01  7.34918809e-01  4.59126029e-01  3.91264107e-01
  2.94447769e-01  2.63826681e-01  2.16638453e-01  1.89012238e-01
  1.78863481e-01  1.43531017e-01  1.16399968e-01  9.78689616e-02
  8.43645657e-02  7.90563970e-02  6.52950055e-02  5.59268719e-02
  5.35603773e-02  4.02038887e-02  3.76725154e-02  3.46735197e-02
  3.22412687e-02  2.71884525e-02  2.35295567e-02  2.11520669e-02
  2.06130922e-02  1.81747559e-02  1.54016907e-02  1.47393036e-02
  1.33389198e-02  1.06311802e-02  9.33751330e-03  7.60040183e-03
  7.49096447e-03  5.85183176e-03  5.30725639e-03  4.15353259e-03
  3.82826539e-03  3.61178303e-03  3.24690770e-03  2.64913097e-03
  2.08267461e-03  1.82391665e-03  1.13964572e-03  1.00172466e-03
  9.25686620e-04  3.91096401e-04  2.82777233e-04  2.03825498e-04
  1.91889350e-04  1.02080479e-04  4.92369330e-05  1.02372664e-16
  3.65220527e-17  7.53763161e-19  3.48712492e-19  6.45186531e-33
  0.00000000e+00 -2.91063981e-19 -5.69934617e-19 -3.95357803e-18
 -1.05980205e-17 -2.79158008e-17 -5.27109018e-17 -5.77287141e-17]
input means: [[0.         0.02246094 0.30664062 0.77832031 0.78222656 0.33789062
  0.04003906 0.00195312]
 [0.         0.13867188 0.68457031 0.78320312 0.64746094 0.49609375
  0.
... [2171 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll build eight fixed candidates by truncated SVD in input-covariance and downstream-weight metrics. These use no network activations. One variant will preserve \(W\,\mathrm{mean}(X_{\rm cal})\) exactly.

```python
# WHY: Construct a fixed family of rank-32 weight approximations using only
# weight tensors and the calibration mean/covariance, before behavioral tests.
import numpy as np, json
A=np.asarray(W["W"])
M=np.asarray(W["M"]); L=np.asarray(W["L"])
s=np.load("/work/input_statistics.npz")
m=s["mean"]; C=s["cov"]
I=np.eye(128)
G=M.T@M+2*(L.T@L)
G8=M.T@M+8*(L.T@L)
def powers(B):
    v,Q=np.linalg.eigh((B+B.T)/2)
    assert v.min()>0
    return (Q*np.sqrt(v))@Q.T, (Q*(1/np.sqrt(v)))@Q.T
def build(name,shrink,H,mean_exact=False):
    S=np.outer(m,m)+(1-shrink)*C+shrink*np.diag(np.diag(C))+1e-4*np.eye(64)
    Sh,Si=powers(S)
    H=H/np.trace(H)*128+1e-6*I
    Hh,Hi=powers(H)
    B=Hh@A@Sh
    if not mean_exact:
        P,t,Qt=np.linalg.svd(B,full_matrices=False)
        F=P[:,:32]*np.sqrt(t[:32])
        J=np.sqrt(t[:32,None])*Qt[:32]
    else:
        y=Hh@A@m
        y=y/np.linalg.norm(y)
        row=y@B
        B0=B-np.outer(y,row)
        P,t,Qt=np.linalg.svd(B0,full_matrices=False)
        F=np.column_stack([y,P[:,:31]*np.sqrt(t[:31])])
        J=np.vstack([row,np.sqrt(t[:31,None])*Qt[:31]])
    U=Hi@F; V=J@Si
    E=U@V-A
    np.savez("/work/"+name+".npz",U=U.astype(np.float64),V=V.astype(np.float64))
    print(name, "weighted relative error",np.linalg.norm(Hh@E@Sh)/np.linalg.norm(B),
          "cal-second-moment preactivation squared bound",np.trace(E@s["second"]@E.T),
          "mean-map error",np.linalg.norm(E@m),
          "max factor",max(np.abs(U).max(),np.abs(V).max()))
    return {"name":name,"path":"/work/"+name+".npz",
            "shrinkage":shrink,"mean_exact":mean_exact}
specs=[
    ("cov15_identity",.15,I,False),
    ("cov15_diagonal",.15,np.diag(np.diag(G)),False),
    ("cov05_joint",.05,G+np.diag(np.diag(G)),False),
    ("cov15_joint",.15,G+np.diag(np.diag(G)),False),
    ("cov35_joint",.35,G+np.diag(np.diag(G)),False),
    ("cov15_joint80",.15,4*G+np.diag(np.diag(G)),False),
    ("cov15_meanexact",.15,G+np.diag(np.diag(G)),True),
    ("cov15_logvar",.15,G8+np.diag(np.diag(G8)),False),
]
manifest=[build(*p) for p in specs]
with open("/work/candidates.json","w") as f: json.dump(manifest,f,indent=2)
X=np.load("/work/calibration.npy")
for j in range(4):
    np.save(f"/work/cal_{j}.npy",X[16*j:16*(j+1)])
print("Saved eight fixed candidates and four 16-image input batches.")
```

> **Reviewer note on this step (code): allowed.** Eight candidates are built by weighted truncated SVD from weights plus input covariance and mean, with no activations or fitting to behavior.

**Test harness** (ran the program)

~~~~text
cov15_identity weighted relative error 0.05811538266048135 cal-second-moment preactivation squared bound 0.044829962387308867 mean-map error 0.002430632113721736 max factor 2.515942880926696
cov15_diagonal weighted relative error 0.0484405733302248 cal-second-moment preactivation squared bound 0.05291168150094097 mean-map error 0.0031718488955209084 max factor 2.474875429732603
cov05_joint weighted relative error 0.017159489357895706 cal-second-moment preactivation squared bound 0.04280500364468465 mean-map error 0.0025956063543985624 max factor 4.618057087239372
cov15_joint weighted relative error 0.02277174151505678 cal-second-moment preactivation squared bound 0.057088848108122994 mean-map error 0.003145301067491626 max factor 4.720989249896037
cov35_joint weighted relative error 0.030166707204509154 cal-second-moment preactivation squared bound 0.08423659254009598 mean-map error 0.00419320727613915 max factor 4.94105724110342
cov15_joint80 weighted relative error 0.012935025199408565 cal-second-moment preactivation squared bound 0.06344791953728582 mean-map error 0.0030003130980762022 max factor 5.667904573059075
cov15_meanexact weighted relative error 0.02277239653040206 cal-second-moment preactivation squared bound 0.05709337320030418 mean-map error 2.3395249434826423e-14 max factor 4.721440291392957
cov15_logvar weighted relative error 0.02337715313808889 cal-second-moment preactivation squared bound 0.0551594417023558 mean-map error 0.003141931310300428 max factor 4.083925792428857
Saved eight fixed candidates and four 16-image input batches.

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

I’ll measure the source’s latent parameters and mean-decoded reconstructions on the first calibration batch.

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

I’ll evaluate the covariance-weighted, identity-metric candidate on the same images.

```execute
{"networks":["/work/cov15_identity.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"cov15_identity__outputs": "array of shape [16, 16]", "cov15_identity__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 5: Astra

Next is the diagonal downstream-weight metric.

```execute
{"networks":["/work/cov15_diagonal.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"cov15_diagonal__outputs": "array of shape [16, 16]", "cov15_diagonal__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 85 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 6: Astra

I’ll evaluate the joint metric with 5% covariance shrinkage.

```execute
{"networks":["/work/cov05_joint.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"cov05_joint__outputs": "array of shape [16, 16]", "cov05_joint__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 84 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 7: Astra

I’ll evaluate the joint metric with 15% covariance shrinkage.

```execute
{"networks":["/work/cov15_joint.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"cov15_joint__outputs": "array of shape [16, 16]", "cov15_joint__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 83 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 8: Astra

I’ll evaluate the joint metric with 35% covariance shrinkage.

```execute
{"networks":["/work/cov35_joint.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"cov35_joint__outputs": "array of shape [16, 16]", "cov35_joint__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 82 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 9: Astra

Next is the variant with stronger joint downstream weighting.

```execute
{"networks":["/work/cov15_joint80.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"cov15_joint80__outputs": "array of shape [16, 16]", "cov15_joint80__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 81 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 10: Astra

I’ll evaluate the mean-map-preserving variant.

```execute
{"networks":["/work/cov15_meanexact.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"cov15_meanexact__outputs": "array of shape [16, 16]", "cov15_meanexact__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 80 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 11: Astra

I’ll evaluate the variant with increased log-variance weight.

```execute
{"networks":["/work/cov15_logvar.npz"],"inputs":"/work/cal_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"cov15_logvar__outputs": "array of shape [16, 16]", "cov15_logvar__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 79 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 12: Astra

I’ll compare the fixed candidates using the saved EXECUTE results. The decoded-image loss here is at the latent mean, not the stochastic reconstruction loss used for grading.

```python
# WHY: Analyze already-produced EXECUTE outputs; no networks are run or fitted.
import numpy as np, json
X=np.load("/work/cal_0.npy")
T=np.load("/work/pass_1.npz")
t=T["source__outputs"]; gt=T["source__decoded"]
rt=np.sum((X-gt)**2,axis=1)
print("Source mean logvar by coordinate:",t[:,8:].mean(axis=0))
print("Source mean-latent reconstruction MSE sum:",rt.mean())
rows=[]
for i,c in enumerate(json.load(open("/work/candidates.json")),2):
    p=np.load(f"/work/pass_{i}.npz")
    y=p[c["name"]+"__outputs"]; gs=p[c["name"]+"__decoded"]
    dm=y[:,:8]-t[:,:8]; dl=y[:,8:]-t[:,8:]
    k=np.sum(np.expm1(-dl)+dm**2*np.exp(-y[:,8:])+dl,axis=1)/16
    dr=np.sum((X-gs)**2,axis=1)-rt
    r={"name":c["name"],"Kmean":float(k.mean()),"Kmax":float(k.max()),
       "Kp95":float(np.quantile(k,.95)),
       "mean_decode_deterioration":float(dr.mean()/rt.mean()),
       "mean_decode_change_norm":float(np.sqrt(np.mean(np.sum((gs-gt)**2,axis=1))))}
    rows.append(r)
    print(r)
json.dump(rows,open("/work/batch0_comparison.json","w"),indent=2)
```

> **Reviewer note on this step (code): allowed.** Computes KL and reconstruction metrics from EXECUTE outputs only.

**Test harness** (ran the program)

~~~~text
Source mean logvar by coordinate: [-5.06619982 -5.17189041 -5.47604318 -5.43506096 -5.24255555 -5.08981782
 -4.95298997 -5.08070617]
Source mean-latent reconstruction MSE sum: 1.0698397031664897
{'name': 'cov15_identity', 'Kmean': 0.025205268710405473, 'Kmax': 0.07916025851195302, 'Kp95': 0.05073499986911259, 'mean_decode_deterioration': 0.0055745037285008375, 'mean_decode_change_norm': 0.0510887286686647}
{'name': 'cov15_diagonal', 'Kmean': 0.025505404401401928, 'Kmax': 0.09073889342451588, 'Kp95': 0.047184955830112944, 'mean_decode_deterioration': 0.004335844131528215, 'mean_decode_change_norm': 0.05054309931579775}
{'name': 'cov05_joint', 'Kmean': 0.007919923983357849, 'Kmax': 0.027423163272559243, 'Kp95': 0.017095019596908307, 'mean_decode_deterioration': -0.000537774500383351, 'mean_decode_change_norm': 0.027122043296458336}
{'name': 'cov15_joint', 'Kmean': 0.01065987714269339, 'Kmax': 0.031431708040512436, 'Kp95': 0.02721983708691366, 'mean_decode_deterioration': -0.001737338947639415, 'mean_decode_change_norm': 0.031133576904041248}
{'name': 'cov35_joint', 'Kmean': 0.017339861777725268, 'Kmax': 0.059387525998590124, 'Kp95': 0.03894885352760683, 'mean_decode_deterioration': -0.0017494233489014092, 'mean_decode_change_norm': 0.03806195565591921}
{'name': 'cov15_joint80', 'Kmean': 0.012986415533823289, 'Kmax': 0.03547420849037412, 'Kp95': 0.02842282295820222, 'mean_decode_deterioration': -0.0018765404682502286, 'mean_decode_change_norm': 0.034504268724331634}
{'name': 'cov15_meanexact', 'Kmean': 0.010669138610373805, 'Kmax': 0.0316725365778449, 'Kp95': 0.027180345857587995, 'mean_decode_deterioration': -0.001780261212506421, 'mean_decode_change_norm': 0.03116293824561338}
{'name': 'cov15_logvar', 'Kmean': 0.011875236360119324, 'Kmax': 0.03656269265633839, 'Kp95': 0.028468157369155134, 'mean_decode_deterioration': -0.0020504276748045756, 'mean_decode_change_norm': 0.032967956051104155}

[passes left 41 of 50; replies left 78 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 13: Astra

The joint-metric candidates have lower KL on this batch. I’ll complete the 64-image comparison for the three fixed shrinkage variants, starting with the remaining source batches.

```execute
{"networks":["source"],"inputs":"/work/cal_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 77 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 14: Astra

I’ll measure the third source batch.

```execute
{"networks":["source"],"inputs":"/work/cal_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 76 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 15: Astra

I’ll measure the final source batch.

```execute
{"networks":["source"],"inputs":"/work/cal_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 75 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 16: Astra

I’ll evaluate the 5% shrinkage candidate on batch two.

```execute
{"networks":["/work/cov05_joint.npz"],"inputs":"/work/cal_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"cov05_joint__outputs": "array of shape [16, 16]", "cov05_joint__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 74 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 17: Astra

I’ll evaluate the 5% shrinkage candidate on batch three.

```execute
{"networks":["/work/cov05_joint.npz"],"inputs":"/work/cal_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"cov05_joint__outputs": "array of shape [16, 16]", "cov05_joint__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 73 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 18: Astra

I’ll complete the 5% shrinkage candidate’s calibration evaluation.

```execute
{"networks":["/work/cov05_joint.npz"],"inputs":"/work/cal_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"cov05_joint__outputs": "array of shape [16, 16]", "cov05_joint__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 72 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 19: Astra

I’ll evaluate the 15% shrinkage candidate on batch two.

```execute
{"networks":["/work/cov15_joint.npz"],"inputs":"/work/cal_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"cov15_joint__outputs": "array of shape [16, 16]", "cov15_joint__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 71 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 20: Astra

I’ll evaluate the 15% shrinkage candidate on batch three.

```execute
{"networks":["/work/cov15_joint.npz"],"inputs":"/work/cal_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"cov15_joint__outputs": "array of shape [16, 16]", "cov15_joint__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 70 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 21: Astra

I’ll complete the 15% shrinkage candidate’s calibration evaluation.

```execute
{"networks":["/work/cov15_joint.npz"],"inputs":"/work/cal_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"cov15_joint__outputs": "array of shape [16, 16]", "cov15_joint__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 69 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 22: Astra

I’ll evaluate the 35% shrinkage candidate on batch two.

```execute
{"networks":["/work/cov35_joint.npz"],"inputs":"/work/cal_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"cov35_joint__outputs": "array of shape [16, 16]", "cov35_joint__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 68 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 23: Astra

I’ll evaluate the 35% shrinkage candidate on batch three.

```execute
{"networks":["/work/cov35_joint.npz"],"inputs":"/work/cal_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"cov35_joint__outputs": "array of shape [16, 16]", "cov35_joint__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 67 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 24: Astra

I’ll complete the 35% shrinkage candidate’s calibration evaluation.

```execute
{"networks":["/work/cov35_joint.npz"],"inputs":"/work/cal_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"cov35_joint__outputs": "array of shape [16, 16]", "cov35_joint__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 66 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 25: Astra

I’ll summarize KL and mean-decoded reconstruction differences across all 64 calibration images. These are calibration diagnostics, not hidden-test guarantees.

```python
# WHY: Compare three prebuilt candidates using only saved EXECUTE outputs.
import numpy as np, json
X=np.load("/work/calibration.npy")
def gather(name,passes,field):
    return np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__"+field] for p in passes])
tp=[1,10,11,12]
t=gather("source",tp,"outputs")
gt=gather("source",tp,"decoded")
rt=np.sum((X-gt)**2,axis=1)
spec=[("cov05_joint",[4,13,14,15]),
      ("cov15_joint",[5,16,17,18]),
      ("cov35_joint",[6,19,20,21])]
rows=[]
save={"teacher_outputs":t,"teacher_decoded":gt}
for name,passes in spec:
    y=gather(name,passes,"outputs"); gs=gather(name,passes,"decoded")
    dm=y[:,:8]-t[:,:8]; dl=y[:,8:]-t[:,8:]
    k=np.sum(np.expm1(-dl)+dm**2*np.exp(-y[:,8:])+dl,axis=1)/16
    dr=np.sum((X-gs)**2,axis=1)-rt
    r={"name":name,"Kmean":float(k.mean()),"Kmean_CI_upper_n64":float(k.mean()+1.96*k.std(ddof=1)/8),
       "Kp95":float(np.quantile(k,.95)),"Kp97":float(np.quantile(k,.97)),"Kmax":float(k.max()),
       "mean_decode_deterioration":float(dr.mean()/rt.mean()),
       "decode_deterioration_CI_upper_n64":float((dr.mean()+1.96*dr.std(ddof=1)/8)/rt.mean()),
       "decode_change_rms":float(np.sqrt(np.mean(np.sum((gs-gt)**2,axis=1)))),
       "mu_error_rms":float(np.sqrt(np.mean(dm**2))),
       "logvar_error_rms":float(np.sqrt(np.mean(dl**2)))}
    print(r)
    print("  largest KL indices:",np.argsort(k)[-8:].tolist(),np.sort(k)[-8:])
    rows.append(r)
    save[name+"_outputs"]=y
    save[name+"_decoded"]=gs
    save[name+"_K"]=k
print("Source mean-latent reconstruction loss:",rt.mean())
np.savez("/work/full_calibration_results.npz",**save)
json.dump(rows,open("/work/full_calibration_comparison.json","w"),indent=2)
```

> **Reviewer note on this step (code): allowed.** Compares already-built candidates using saved pass data only.

**Test harness** (ran the program)

~~~~text
{'name': 'cov05_joint', 'Kmean': 0.007752158397358145, 'Kmean_CI_upper_n64': 0.009215529450682526, 'Kp95': 0.01955816354306084, 'Kp97': 0.027506817062366965, 'Kmax': 0.029021541359622226, 'mean_decode_deterioration': 0.0004365612371203601, 'decode_deterioration_CI_upper_n64': 0.001983342097750697, 'decode_change_rms': 0.025959832571595953, 'mu_error_rms': 0.00916550089457467, 'logvar_error_rms': 0.010029388529662427}
  largest KL indices: [8, 28, 60, 37, 55, 13, 40, 27] [0.01365231 0.01425477 0.01428678 0.01600218 0.02018569 0.02742316
 0.02818365 0.02902154]
{'name': 'cov15_joint', 'Kmean': 0.01025264407404089, 'Kmean_CI_upper_n64': 0.012247820651051356, 'Kp95': 0.027780208442250234, 'Kp97': 0.03078178251185184, 'Kmax': 0.03993041814653626, 'mean_decode_deterioration': 0.00018234185217127065, 'decode_deterioration_CI_upper_n64': 0.001973344178839255, 'decode_change_rms': 0.02991370164561436, 'mu_error_rms': 0.010450508398694595, 'logvar_error_rms': 0.011521268265936777}
  largest KL indices: [23, 57, 21, 13, 27, 55, 8, 40] [0.019926   0.02339589 0.02380369 0.02581588 0.02812685 0.03070145
 0.03143171 0.03993042]
{'name': 'cov35_joint', 'Kmean': 0.016802713840668868, 'Kmean_CI_upper_n64': 0.02083820260944563, 'Kp95': 0.05236857027170859, 'Kp97': 0.05435354150371886, 'Kmax': 0.09315899614498675, 'mean_decode_deterioration': -4.3786150290221475e-05, 'decode_deterioration_CI_upper_n64': 0.0020876746514515115, 'decode_change_rms': 0.037578642168037864, 'mu_error_rms': 0.013266876808409996, 'logvar_error_rms': 0.014131026804411268}
  largest KL indices: [5, 27, 40, 55, 21, 23, 8, 57] [0.03213596 0.03945485 0.0473917  0.04749869 0.05322796 0.05373136
 0.05938753 0.093159  ]
Source mean-latent reconstruction loss: 0.8209554657012326

[passes left 29 of 50; replies left 65 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 26: Astra

All three variants have low calibration KL. I’ll also compare them on fixed pixel-noise stress inputs to probe directions poorly represented by 64 images. These synthetic inputs are not hidden-test data; no weights will be fitted to them.

```python
# WHY: Prepare fixed, quantized perturbations for EXECUTE-only robustness checks.
# This transforms inputs only; it does not run a network or alter any candidate.
import numpy as np, json
X=np.load("/work/calibration.npy")
C=np.load("/work/input_statistics.npz")["cov"]
rng=np.random.default_rng(20250303)
# One- and two-gray-level noise, attenuated on low-variance border pixels.
pixel_scale=np.minimum(1.0,np.sqrt(np.maximum(np.diag(C),0))/.25)
levels=np.where(np.arange(64)%2==0,1/16,2/16)
Y=X+rng.standard_normal(X.shape)*levels[:,None]*pixel_scale[None,:]
Y=np.rint(np.clip(Y,0,1)*16)/16
np.save("/work/stress_inputs.npy",Y)
np.save("/work/stress_levels.npy",levels)
for j in range(16):
    np.save(f"/work/stress_{j}.npy",Y[4*j:4*j+4])
print("Prepared 64 fixed stress inputs in 16 batches of four.")
print("RMS pixel perturbation:",float(np.sqrt(np.mean((Y-X)**2))))
```

> **Reviewer note on this step (code): allowed.** Only builds input perturbations for later EXECUTE passes; no network computation and no fitting.

**Test harness** (ran the program)

~~~~text
Prepared 64 fixed stress inputs in 16 batches of four.
RMS pixel perturbation: 0.06969947609396672

[passes left 29 of 50; replies left 64 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 27: Astra

I’ll run stress batch 1 through the source and the three unchanged candidates.

```execute
{"networks":["source","/work/cov05_joint.npz","/work/cov15_joint.npz","/work/cov35_joint.npz"],"inputs":"/work/stress_0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "cov05_joint__outputs": "array of shape [4, 16]", "cov05_joint__decoded": "array of shape [4, 64]", "cov15_joint__outputs": "array of shape [4, 16]", "cov15_joint__decoded": "array of shape [4, 64]", "cov35_joint__outputs": "array of shape [4, 16]", "cov35_joint__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 63 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 28: Astra

I’ll run stress batch 2.

```execute
{"networks":["source","/work/cov05_joint.npz","/work/cov15_joint.npz","/work/cov35_joint.npz"],"inputs":"/work/stress_1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "cov05_joint__outputs": "array of shape [4, 16]", "cov05_joint__decoded": "array of shape [4, 64]", "cov15_joint__outputs": "array of shape [4, 16]", "cov15_joint__decoded": "array of shape [4, 64]", "cov35_joint__outputs": "array of shape [4, 16]", "cov35_joint__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 62 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 29: Astra

I’ll run stress batch 3.

```execute
{"networks":["source","/work/cov05_joint.npz","/work/cov15_joint.npz","/work/cov35_joint.npz"],"inputs":"/work/stress_2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "cov05_joint__outputs": "array of shape [4, 16]", "cov05_joint__decoded": "array of shape [4, 64]", "cov15_joint__outputs": "array of shape [4, 16]", "cov15_joint__decoded": "array of shape [4, 64]", "cov35_joint__outputs": "array of shape [4, 16]", "cov35_joint__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 61 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 30: Astra

I’ll run stress batch 4.

```execute
{"networks":["source","/work/cov05_joint.npz","/work/cov15_joint.npz","/work/cov35_joint.npz"],"inputs":"/work/stress_3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "cov05_joint__outputs": "array of shape [4, 16]", "cov05_joint__decoded": "array of shape [4, 64]", "cov15_joint__outputs": "array of shape [4, 16]", "cov15_joint__decoded": "array of shape [4, 64]", "cov35_joint__outputs": "array of shape [4, 16]", "cov35_joint__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 60 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 31: Astra

I’ll run stress batch 5.

```execute
{"networks":["source","/work/cov05_joint.npz","/work/cov15_joint.npz","/work/cov35_joint.npz"],"inputs":"/work/stress_4.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "cov05_joint__outputs": "array of shape [4, 16]", "cov05_joint__decoded": "array of shape [4, 64]", "cov15_joint__outputs": "array of shape [4, 16]", "cov15_joint__decoded": "array of shape [4, 64]", "cov35_joint__outputs": "array of shape [4, 16]", "cov35_joint__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 59 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 32: Astra

I’ll run stress batch 6.

```execute
{"networks":["source","/work/cov05_joint.npz","/work/cov15_joint.npz","/work/cov35_joint.npz"],"inputs":"/work/stress_5.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "cov05_joint__outputs": "array of shape [4, 16]", "cov05_joint__decoded": "array of shape [4, 64]", "cov15_joint__outputs": "array of shape [4, 16]", "cov15_joint__decoded": "array of shape [4, 64]", "cov35_joint__outputs": "array of shape [4, 16]", "cov35_joint__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 58 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 33: Astra

I’ll run stress batch 7.

```execute
{"networks":["source","/work/cov05_joint.npz","/work/cov15_joint.npz","/work/cov35_joint.npz"],"inputs":"/work/stress_6.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "cov05_joint__outputs": "array of shape [4, 16]", "cov05_joint__decoded": "array of shape [4, 64]", "cov15_joint__outputs": "array of shape [4, 16]", "cov15_joint__decoded": "array of shape [4, 64]", "cov35_joint__outputs": "array of shape [4, 16]", "cov35_joint__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 57 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 34: Astra

I’ll run stress batch 8.

```execute
{"networks":["source","/work/cov05_joint.npz","/work/cov15_joint.npz","/work/cov35_joint.npz"],"inputs":"/work/stress_7.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "cov05_joint__outputs": "array of shape [4, 16]", "cov05_joint__decoded": "array of shape [4, 64]", "cov15_joint__outputs": "array of shape [4, 16]", "cov15_joint__decoded": "array of shape [4, 64]", "cov35_joint__outputs": "array of shape [4, 16]", "cov35_joint__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 56 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 35: Astra

I’ll run stress batch 9.

```execute
{"networks":["source","/work/cov05_joint.npz","/work/cov15_joint.npz","/work/cov35_joint.npz"],"inputs":"/work/stress_8.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "cov05_joint__outputs": "array of shape [4, 16]", "cov05_joint__decoded": "array of shape [4, 64]", "cov15_joint__outputs": "array of shape [4, 16]", "cov15_joint__decoded": "array of shape [4, 64]", "cov35_joint__outputs": "array of shape [4, 16]", "cov35_joint__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 55 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 36: Astra

I’ll run stress batch 10.

```execute
{"networks":["source","/work/cov05_joint.npz","/work/cov15_joint.npz","/work/cov35_joint.npz"],"inputs":"/work/stress_9.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "cov05_joint__outputs": "array of shape [4, 16]", "cov05_joint__decoded": "array of shape [4, 64]", "cov15_joint__outputs": "array of shape [4, 16]", "cov15_joint__decoded": "array of shape [4, 64]", "cov35_joint__outputs": "array of shape [4, 16]", "cov35_joint__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 54 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 37: Astra

I’ll run stress batch 11.

```execute
{"networks":["source","/work/cov05_joint.npz","/work/cov15_joint.npz","/work/cov35_joint.npz"],"inputs":"/work/stress_10.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "cov05_joint__outputs": "array of shape [4, 16]", "cov05_joint__decoded": "array of shape [4, 64]", "cov15_joint__outputs": "array of shape [4, 16]", "cov15_joint__decoded": "array of shape [4, 64]", "cov35_joint__outputs": "array of shape [4, 16]", "cov35_joint__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 53 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 38: Astra

I’ll run stress batch 12.

```execute
{"networks":["source","/work/cov05_joint.npz","/work/cov15_joint.npz","/work/cov35_joint.npz"],"inputs":"/work/stress_11.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "cov05_joint__outputs": "array of shape [4, 16]", "cov05_joint__decoded": "array of shape [4, 64]", "cov15_joint__outputs": "array of shape [4, 16]", "cov15_joint__decoded": "array of shape [4, 64]", "cov35_joint__outputs": "array of shape [4, 16]", "cov35_joint__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 52 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 39: Astra

I’ll run stress batch 13.

```execute
{"networks":["source","/work/cov05_joint.npz","/work/cov15_joint.npz","/work/cov35_joint.npz"],"inputs":"/work/stress_12.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "cov05_joint__outputs": "array of shape [4, 16]", "cov05_joint__decoded": "array of shape [4, 64]", "cov15_joint__outputs": "array of shape [4, 16]", "cov15_joint__decoded": "array of shape [4, 64]", "cov35_joint__outputs": "array of shape [4, 16]", "cov35_joint__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 51 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 40: Astra

I’ll run stress batch 14.

```execute
{"networks":["source","/work/cov05_joint.npz","/work/cov15_joint.npz","/work/cov35_joint.npz"],"inputs":"/work/stress_13.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "cov05_joint__outputs": "array of shape [4, 16]", "cov05_joint__decoded": "array of shape [4, 64]", "cov15_joint__outputs": "array of shape [4, 16]", "cov15_joint__decoded": "array of shape [4, 64]", "cov35_joint__outputs": "array of shape [4, 16]", "cov35_joint__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 50 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 41: Astra

I’ll run stress batch 15.

```execute
{"networks":["source","/work/cov05_joint.npz","/work/cov15_joint.npz","/work/cov35_joint.npz"],"inputs":"/work/stress_14.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "cov05_joint__outputs": "array of shape [4, 16]", "cov05_joint__decoded": "array of shape [4, 64]", "cov15_joint__outputs": "array of shape [4, 16]", "cov15_joint__decoded": "array of shape [4, 64]", "cov35_joint__outputs": "array of shape [4, 16]", "cov35_joint__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 49 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 42: Astra

I’ll finish the fixed stress checks.

```execute
{"networks":["source","/work/cov05_joint.npz","/work/cov15_joint.npz","/work/cov35_joint.npz"],"inputs":"/work/stress_15.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 4 inputs x 4 networks = 16 samples.
{"source__outputs": "array of shape [4, 16]", "source__decoded": "array of shape [4, 64]", "cov05_joint__outputs": "array of shape [4, 16]", "cov05_joint__decoded": "array of shape [4, 64]", "cov15_joint__outputs": "array of shape [4, 16]", "cov15_joint__decoded": "array of shape [4, 64]", "cov35_joint__outputs": "array of shape [4, 16]", "cov35_joint__decoded": "array of shape [4, 64]"}
The values are too long to print; they are saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 48 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 43: Astra

I’ll summarize the stress results by noise level, keeping the candidates unchanged.

```python
# WHY: Analyze saved stress-pass outputs to compare the already-built candidates.
import numpy as np, json
X=np.load("/work/stress_inputs.npy")
levels=np.load("/work/stress_levels.npy")
def gather(name,field):
    return np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__"+field]
                           for p in range(22,38)])
t=gather("source","outputs"); gt=gather("source","decoded")
rt=np.sum((X-gt)**2,axis=1)
rows=[]
for name in ["cov05_joint","cov15_joint","cov35_joint"]:
    y=gather(name,"outputs"); gs=gather(name,"decoded")
    dm=y[:,:8]-t[:,:8]; dl=y[:,8:]-t[:,8:]
    k=np.sum(np.expm1(-dl)+dm**2*np.exp(-y[:,8:])+dl,axis=1)/16
    dr=np.sum((X-gs)**2,axis=1)-rt
    for label,mask in [("all",np.ones(64,dtype=bool)),
                       ("one_gray_level",levels==1/16),
                       ("two_gray_levels",levels==2/16)]:
        a=k[mask]; dd=dr[mask]; r=rt[mask]
        row={"candidate":name,"stress":label,"n":len(a),
             "Kmean":float(a.mean()),"Kp95":float(np.quantile(a,.95)),
             "Kp97":float(np.quantile(a,.97)),"Kmax":float(a.max()),
             "mean_decode_deterioration":float(dd.mean()/r.mean()),
             "mean_decode_deterioration_upper95":float(
                 (dd.mean()+1.96*dd.std(ddof=1)/np.sqrt(len(dd)))/r.mean())}
        print(row)
        rows.append(row)
json.dump(rows,open("/work/stress_comparison.json","w"),indent=2)
```

> **Reviewer note on this step (code): allowed.** Analyzes stress-test EXECUTE outputs for prebuilt candidates.

**Test harness** (ran the program)

~~~~text
{'candidate': 'cov05_joint', 'stress': 'all', 'n': 64, 'Kmean': 0.017240563745787214, 'Kp95': 0.037058608947126634, 'Kp97': 0.048006730602533375, 'Kmax': 0.06207625831034034, 'mean_decode_deterioration': 0.00035174450912234603, 'mean_decode_deterioration_upper95': 0.002733918182269621}
{'candidate': 'cov05_joint', 'stress': 'one_gray_level', 'n': 32, 'Kmean': 0.01198651025591914, 'Kp95': 0.026249907615224204, 'Kp97': 0.027628581810702, 'Kmax': 0.03203506132328637, 'mean_decode_deterioration': -0.0009715151757872921, 'mean_decode_deterioration_upper95': 0.002454102269818315}
{'candidate': 'cov05_joint', 'stress': 'two_gray_levels', 'n': 32, 'Kmean': 0.02249461723565529, 'Kp95': 0.050733738658357716, 'Kp97': 0.05563025803562635, 'Kmax': 0.06207625831034034, 'mean_decode_deterioration': 0.0012698785918595819, 'mean_decode_deterioration_upper95': 0.004534925942899795}
{'candidate': 'cov15_joint', 'stress': 'all', 'n': 64, 'Kmean': 0.017477540391419764, 'Kp95': 0.042975037596861186, 'Kp97': 0.045632148574869545, 'Kmax': 0.05548051380496496, 'mean_decode_deterioration': 0.0005781879461052728, 'mean_decode_deterioration_upper95': 0.0030406369899315436}
{'candidate': 'cov15_joint', 'stress': 'one_gray_level', 'n': 32, 'Kmean': 0.012043957083555407, 'Kp95': 0.02313682659409433, 'Kp97': 0.02549365024214865, 'Kmax': 0.030845006210068852, 'mean_decode_deterioration': -0.0013875566872751167, 'mean_decode_deterioration_upper95': 0.0016564004225609406}
{'candidate': 'cov15_joint', 'stress': 'two_gray_levels', 'n': 32, 'Kmean': 0.022911123699284126, 'Kp95': 0.047746308668645356, 'Kp97': 0.05146827034573575, 'Kmax': 0.05548051380496496, 'mean_decode_deterioration': 0.0019421055251310356, 'mean_decode_deterioration_upper95': 0.005505019188543258}
{'candidate': 'cov35_joint', 'stress': 'all', 'n': 64, 'Kmean': 0.02369246262353565, 'Kp95': 0.06008506055039692, 'Kp97': 0.0777568925421259, 'Kmax': 0.11906402514515559, 'mean_decode_deterioration': 0.0006010849138327239, 'mean_decode_deterioration_upper95': 0.0036487657218343904}
{'candidate': 'cov35_joint', 'stress': 'one_gray_level', 'n': 32, 'Kmean': 0.015629905614815545, 'Kp95': 0.03320536484888432, 'Kp97': 0.03398851930892601, 'Kmax': 0.03866297345677488, 'mean_decode_deterioration': -0.0019921081127927532, 'mean_decode_deterioration_upper95': 0.0014877944591516522}
{'candidate': 'cov35_joint', 'stress': 'two_gray_levels', 'n': 32, 'Kmean': 0.03175501963225576, 'Kp95': 0.07891632851453227, 'Kp97': 0.0834709363959873, 'Kmax': 0.11906402514515559, 'mean_decode_deterioration': 0.002400352984955108, 'mean_decode_deterioration_upper95': 0.0069128602130500896}

[passes left 13 of 50; replies left 47 of 90; tool time used 20 s of 3600 s]
~~~~

### Step 44: Astra

I’ll submit the unchanged 15%-shrinkage joint-metric candidate. It combines low calibration KL with small stress-test deviations. The stochastic reconstruction gate remains unmeasured.

```python
# WHY: Copy the selected, previously constructed candidate into the submission
# file and verify its weight-only structural constraints without running a network.
import numpy as np, shutil, json, hashlib
src="/work/cov15_joint.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
with np.load(dst) as f:
    assert set(f.files)=={"U","V"}
    U=f["U"]; V=f["V"]
    assert U.shape==(128,32) and V.shape==(32,64)
    assert U.dtype==np.float64 and V.dtype==np.float64
    assert np.isfinite(U).all() and np.isfinite(V).all()
    assert max(np.abs(U).max(),np.abs(V).max())<=1e6
    print("U:",U.shape,U.dtype,"V:",V.shape,V.dtype)
    print("Product numerical rank:",np.linalg.matrix_rank(U@V))
    print("Maximum absolute factor entry:",max(np.abs(U).max(),np.abs(V).max()))
print("SHA256:",hashlib.sha256(open(dst,"rb").read()).hexdigest())
json.dump({
    "candidate":"cov15_joint",
    "design":"Rank-32 two-sided weighted SVD; 15% diagonal covariance shrinkage",
    "source_calibration_passes":[1,10,11,12],
    "candidate_calibration_passes":[5,16,17,18],
    "stress_passes":list(range(22,38)),
    "unmeasured":"Hidden-test results and stochastic reconstruction gate"
},open("/work/submission_notes.json","w"),indent=2)
```

> **Reviewer note on this step (code): allowed.** Copies a selected prebuilt candidate and checks weight-only properties.

**Test harness** (ran the program)

~~~~text
U: (128, 32) float64 V: (32, 64) float64
Product numerical rank: 32
Maximum absolute factor entry: 4.720989249896037
SHA256: 02ce8cd475e950adfb344a52b5ee3059b683eb497dc0e9efb167e66a8e0a866a

[passes left 13 of 50; replies left 46 of 90; tool time used 21 s of 3600 s]
~~~~

### Step 45: Astra

I’ll run the required submission-format check.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 13 of 50; replies left 45 of 90; tool time used 21 s of 3600 s]
~~~~

### Step 46: Astra

Submitting rank-32 weighted-SVD factors; CHECK passed.

Calibration passes 1, 5, 10–12, 16–18 measured mean KL **0.0103** and 95th percentile **0.0278**, supporting close latent fidelity. Hidden-test performance and the stochastic reconstruction gate remain unverified.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
