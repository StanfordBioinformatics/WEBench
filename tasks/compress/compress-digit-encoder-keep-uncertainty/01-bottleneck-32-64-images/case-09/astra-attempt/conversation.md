# Conversation: Compress a digit encoder and keep its uncertainty (bottleneck 32, 64 images), case 09

| | |
|---|---|
| Task | [Compress a digit encoder and keep its uncertainty](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 45 |
| Test runs used | 37 of 50 |
| Thinking time | 21 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver built a two-sided weighted SVD of W. The input side used the calibration second moment, shrunk as 0.85·cov + 0.15·diag(cov) + mean·meanᵀ + 1e-5·I. The output side used a weight-only head metric H = 0.5·diag(G) + 0.5·G with G = MᵀM + LᵀL; it took the SVD of H^{1/2} W C^{1/2}, set U = H^{-1/2} P_32 √S and V = √S Q_32ᵀ C^{-1/2}, and submitted this 'shr_joint' candidate after comparing it with 7 others via EXECUTE on calibration and perturbed images.

**Rule check (followed the rules):** All candidates came from covariance- and head-weighted SVDs of the weights, and every network evaluation went through EXECUTE. The final choice was a selection among pre-built candidates, with no forward passes in code and no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weight spectra and calibration summary statistics, then build rank-32 candidates using weight-only decompositions. Any behavioral comparisons will use EXECUTE.

```python
# WHY: Inspect available arrays, weight spectra, and permitted input summary statistics without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k,v in W.items():
    q=np.asarray(v)
    print(k, q.shape, q.dtype, "range", (q.min(),q.max()), "norm", np.linalg.norm(q))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **{k:np.asarray(v) for k,v in W.items()})
w=np.asarray(W["W"])
x=np.asarray(W["X_cal"])
c=x.T@x/len(x)
mean=x.mean(axis=0)
ev=np.linalg.eigvalsh(c)[::-1]
s=np.linalg.svd(w,compute_uv=False)
cs=np.linalg.eigvalsh(c)
ce,cv=np.linalg.eigh(c)
cr=(cv*np.sqrt(np.maximum(ce,0)))@cv.T
sw=np.linalg.svd(w@cr,compute_uv=False)
print("W singular values:", s)
print("X second moment eigenvalues:", ev)
print("W input-weighted singular values:",sw)
print("relative rank32 squared tails:",np.sum(s[32:]**2)/np.sum(s**2),np.sum(sw[32:]**2)/np.sum(sw**2))
print("Input mean (8x8):",mean.reshape(8,8))
print("Input standard deviations:",x.std(axis=0).reshape(8,8))
```

> **Reviewer note on this step (code): allowed.** Only weight spectra and the calibration second moment are computed; no forward pass is run.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'b', 'M', 'a', 'L', 'd', 'D1', 'e1', 'D2', 'e2', 'X_cal']
W (128, 64) float64 range (np.float64(-0.9986516833305359), np.float64(0.9213995337486267)) norm 11.865292315937959
b (128,) float64 range (np.float64(-0.1713152676820755), np.float64(0.2129133939743042)) norm 0.956450844682842
M (8, 128) float64 range (np.float64(-0.730858325958252), np.float64(0.489318311214447)) norm 4.023529000396705
a (8,) float64 range (np.float64(-0.060204945504665375), np.float64(0.1106453463435173)) norm 0.15052792892669378
L (8, 128) float64 range (np.float64(-0.18760228157043457), np.float64(0.13990314304828644)) norm 1.719740883248924
d (8,) float64 range (np.float64(-0.07161318510770798), np.float64(0.025761205703020096)) norm 0.12350402576000519
D1 (128, 8) float64 range (np.float64(-0.7872583270072937), np.float64(1.0095666646957397)) norm 7.996791436961393
e1 (128,) float64 range (np.float64(-0.5132856965065002), np.float64(0.3940867483615875)) norm 2.6024451547181444
D2 (64, 128) float64 range (np.float64(-0.6113016605377197), np.float64(0.6690467596054077)) norm 7.12882387302651
e2 (64,) float64 range (np.float64(-0.09567122906446457), np.float64(0.08711401373147964)) norm 0.3798084173003768
X_cal (64, 64) float64 range (np.float64(0.0), np.float64(1.0)) norm 30.681962331311208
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
X second moment eigenvalues: [ 1.01373903e+01  8.11196588e-01  7.04176231e-01  4.85378159e-01
  3.80995087e-01  3.47414092e-01  2.57909998e-01  2.03152169e-01
  1.90748514e-01  1.77557980e-01  1.33389700e-01  1.14742347e-01
  8.99658914e-02  7.11585266e-02  6.94473391e-02  6.29907352e-02
  5.35273678e-02  4.92978431e-02  4.73912443e-02  3.65206415e-02
  3.49432977e-02  2.84058077e-02  2.73151568e-02  2.48797053e-02
  2.21577489e-02  1.81343158e-02  1.72139800e-02  1.49739478e-02
  1.29485625e-02  1.21081176e-02  1.04087697e-02  1.02526962e-02
  8.45834885e-03  6.65618055e-03  6.26997298e-03  5.17290114e-03
  4.72090707e-03  4.00821732e-03  3.27351344e-03  2.81173842e-03
  2.42643002e-03  2.00770946e-03  1.52126023e-03  1.29076342e-03
  7.19610097e-04  5.89304523e-04  3.39425240e-04  2.95693498e-04
  2.05699643e-04  1.43987054e-04  4.30950621e-05  3.13349358e-05
  2.50817138e-05  2.29502714e-06  1.43161495e-07  2.35080945e-16
  6.29600744e-1
... [2809 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The calibration-weighted spectrum has a much smaller rank-32 tail than the raw weight spectrum. I’ll build a fixed set of covariance-weighted SVD candidates, varying covariance regularization and downstream weight sensitivity, before comparing their behavior.

```python
# WHY: Construct a fixed candidate bank using only weights and calibration mean/covariance; no network outputs or activations are computed.
import numpy as np, json
from pathlib import Path
z=np.load("/work/source_arrays.npz")
w,m,l=z["W"],z["M"],z["L"]
x=z["X_cal"]
mean=x.mean(axis=0)
cov=(x-mean).T@(x-mean)/len(x)
moment=cov+np.outer(mean,mean)
# Small ridge handles unobserved/constant pixel directions.
ridge=1e-5
C0=moment+ridge*np.eye(64)
# Marginal-covariance shrinkage reduces uncertainty from only 64 observations.
Cs=.85*cov+.15*np.diag(np.diag(cov))+np.outer(mean,mean)+ridge*np.eye(64)
G=m.T@m+l.T@l
diagG=np.diag(np.diag(G))
metrics={
    "plain": np.eye(128),
    "diag": diagG,
    # Balance rowwise errors with preservation of head-projected weight products.
    "joint": .5*diagG+.5*G,
}
# An additional weight-alignment metric, PSD by the Schur product theorem.
wn=w/np.linalg.norm(w,axis=1,keepdims=True)
align=wn@wn.T
metrics["aligned"]=.25*diagG+.5*G+.25*(G*align)
def roots(A):
    v,Q=np.linalg.eigh((A+A.T)/2)
    v=np.maximum(v,1e-12)
    return (Q*np.sqrt(v))@Q.T,(Q*(1/np.sqrt(v)))@Q.T
bank=[]
for cname,C in [("emp",C0),("shr",Cs)]:
    cr,ci=roots(C)
    for hname,H in metrics.items():
        hr,hi=roots(H)
        p,s,qt=np.linalg.svd(hr@w@cr,full_matrices=False)
        U=hi@p[:,:32]*np.sqrt(s[:32])
        V=(np.sqrt(s[:32])[:,None]*qt[:32])@ci
        name=f"{cname}_{hname}"
        path=f"/work/{name}.npz"
        np.savez(path,U=U.astype(np.float64),V=V.astype(np.float64))
        E=w-U@V
        bank.append({"name":name,"path":path,"covariance":cname,"metric":hname})
        print(name,"weighted tail",float(np.sum(s[32:]**2)),
              "empirical preactivation weight error",float(np.trace(E@moment@E.T)),
              "unweighted residual norm",float(np.linalg.norm(E)),
              "max factor",float(max(np.max(abs(U)),np.max(abs(V)))))
Path("/work/candidate_bank.json").write_text(json.dumps(bank,indent=2))
for j in range(4):
    np.save(f"/work/cal{j}.npy",x[j*16:(j+1)*16])
# Separate 8-row files permit a paired source/candidate call if useful.
for j in range(8):
    np.save(f"/work/cal8_{j}.npy",x[j*8:(j+1)*8])
print("Candidate bank fixed:",[b["name"] for b in bank])
```

> **Reviewer note on this step (code): allowed.** The candidates are built from weights and data covariance by a stated design, with no activations or fitting to behavior.

**Test harness** (ran the program)

~~~~text
emp_plain weighted tail 0.031162046782403897 empirical preactivation weight error 0.03075121706525303 unweighted residual norm 6.409599965223798 max factor 1.3897263056796203
emp_diag weighted tail 0.0033873013205364174 empirical preactivation weight error 0.03700880705490677 unweighted residual norm 7.035980113754994 max factor 1.550843716649294
emp_joint weighted tail 0.0020846439501588264 empirical preactivation weight error 0.038153730676969054 unweighted residual norm 7.145995166901515 max factor 1.6486453808081403
emp_aligned weighted tail 0.002024653778046999 empirical preactivation weight error 0.0383096578654962 unweighted residual norm 7.216943380822004 max factor 1.9116905228174534
shr_plain weighted tail 0.11410573048145259 empirical preactivation weight error 0.041590173410001874 unweighted residual norm 6.328451644383444 max factor 1.7753715473452605
shr_diag weighted tail 0.011855701408620446 empirical preactivation weight error 0.052559228877495985 unweighted residual norm 6.886385161456084 max factor 1.5066353568966293
shr_joint weighted tail 0.007166465307928715 empirical preactivation weight error 0.054931471426575854 unweighted residual norm 6.974643987789454 max factor 1.8154413956770334
shr_aligned weighted tail 0.0069930612909697935 empirical preactivation weight error 0.05461366537630162 unweighted residual norm 7.017444776461305 max factor 1.7333121295860527
Candidate bank fixed: ['emp_plain', 'emp_diag', 'emp_joint', 'emp_aligned', 'shr_plain', 'shr_diag', 'shr_joint', 'shr_aligned']

[passes left 50 of 50; replies left 88 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 3: Astra

The eight candidates are fixed. I’ll record source outputs for the calibration images, then compare the candidates using KL and deterministic reconstruction measurements.

```execute
{"networks":["source"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 4: Astra

I’ll record the next source batch.

```execute
{"networks":["source"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 5: Astra

I’ll record the third source batch.

```execute
{"networks":["source"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 85 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 6: Astra

I’ll finish the source calibration measurements.

```execute
{"networks":["source"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 84 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 7: Astra

I’ll first compare all eight fixed candidates on the same 16-image batch, starting with the unweighted empirical-covariance SVD.

```execute
{"networks":["/work/emp_plain.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"emp_plain__outputs": "array of shape [16, 16]", "emp_plain__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 83 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 8: Astra

Next is the empirical-covariance candidate with diagonal head-sensitivity weighting.

```execute
{"networks":["/work/emp_diag.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"emp_diag__outputs": "array of shape [16, 16]", "emp_diag__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 82 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 9: Astra

Next is the empirical-covariance candidate balancing rowwise and head-projected weight errors.

```execute
{"networks":["/work/emp_joint.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"emp_joint__outputs": "array of shape [16, 16]", "emp_joint__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 81 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 10: Astra

Next is the empirical-covariance candidate with the weight-alignment metric.

```execute
{"networks":["/work/emp_aligned.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"emp_aligned__outputs": "array of shape [16, 16]", "emp_aligned__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 80 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 11: Astra

I’ll now measure the covariance-shrunk candidates, starting with plain weighting.

```execute
{"networks":["/work/shr_plain.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"shr_plain__outputs": "array of shape [16, 16]", "shr_plain__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 79 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 12: Astra

Next is the covariance-shrunk candidate with diagonal head-sensitivity weighting.

```execute
{"networks":["/work/shr_diag.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"shr_diag__outputs": "array of shape [16, 16]", "shr_diag__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 78 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 13: Astra

Next is the covariance-shrunk joint-metric candidate.

```execute
{"networks":["/work/shr_joint.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"shr_joint__outputs": "array of shape [16, 16]", "shr_joint__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 77 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 14: Astra

Finally, I’ll measure the covariance-shrunk weight-alignment candidate on this batch.

```execute
{"networks":["/work/shr_aligned.npz"],"inputs":"/work/cal0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"shr_aligned__outputs": "array of shape [16, 16]", "shr_aligned__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 76 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 15: Astra

I’ll compare the saved EXECUTE results without changing any candidate. Reconstruction at the latent mean is only a proxy; it is not the grader’s stochastic reconstruction test.

```python
# WHY: Compare already-built candidates using saved EXECUTE outputs; do not run networks or fit weights.
import numpy as np, json
z=np.load("/work/source_arrays.npz")
X=z["X_cal"]
source=[]
decoded=[]
for p in range(1,5):
    q=np.load(f"/work/pass_{p}.npz")
    source.append(q["source__outputs"])
    decoded.append(q["source__decoded"])
T=np.concatenate(source)
Y=np.concatenate(decoded)
np.savez("/work/source_measurements.npz",outputs=T,decoded=Y)
print("Source logvar means:",T[:,8:].mean(axis=0))
print("Source logvar min/max:",T[:,8:].min(),T[:,8:].max())
print("Source mean-decoded SSE:",np.sum((X-Y)**2,axis=1).mean())
bank=json.load(open("/work/candidate_bank.json"))
report=[]
for p,item in enumerate(bank,start=5):
    name=item["name"]
    q=np.load(f"/work/pass_{p}.npz")
    S=q[f"{name}__outputs"]
    y=q[f"{name}__decoded"]
    t=T[:16]
    v=t[:,8:]-S[:,8:]
    K=np.sum(np.expm1(v)-v+(S[:,:8]-t[:,:8])**2*np.exp(-S[:,8:]),axis=1)/16
    R0=np.sum((X[:16]-Y[:16])**2,axis=1)
    dr=np.sum((X[:16]-y)**2,axis=1)-R0
    stats={"name":name,"meanK":float(K.mean()),"maxK":float(K.max()),
           "q95K":float(np.quantile(K,.95)),"det_recon_rel":float(dr.mean()/R0.mean()),
           "det_upper_rel":float((dr.mean()+1.96*dr.std(ddof=1)/4)/R0.mean()),
           "decoded_delta_mse":float(np.mean(np.sum((y-Y[:16])**2,axis=1)))}
    report.append(stats)
    print(stats)
np.savez("/work/first_comparison.npz",**{r["name"]:np.array([r["meanK"],r["maxK"],r["det_recon_rel"]]) for r in report})
```

> **Reviewer note on this step (code): allowed.** Computes metrics from pass results only, without modifying the candidates.

**Test harness** (ran the program)

~~~~text
Source logvar means: [-4.36736723 -4.92310555 -4.85562537 -5.25867726 -4.40907259 -5.17622317
 -4.42474176 -4.3492376 ]
Source logvar min/max: -5.559690732308132 -3.7817912694495304
Source mean-decoded SSE: 0.8848947569380332
{'name': 'emp_plain', 'meanK': 0.008260890430571651, 'maxK': 0.019974486299938206, 'q95K': 0.018805762269264698, 'det_recon_rel': -0.000698432350076107, 'det_upper_rel': 0.004399186956423029, 'decoded_delta_mse': 0.0009522724858166919}
{'name': 'emp_diag', 'meanK': 0.011065299034030513, 'maxK': 0.03434674946560202, 'q95K': 0.026571831953991838, 'det_recon_rel': -0.0009869460923965362, 'det_upper_rel': 0.0032969538815252053, 'decoded_delta_mse': 0.0012608356942942257}
{'name': 'emp_joint', 'meanK': 0.004640884413716499, 'maxK': 0.009154964435413044, 'q95K': 0.008005517919562416, 'det_recon_rel': -0.0020961254441973737, 'det_upper_rel': 0.0010907988306849362, 'decoded_delta_mse': 0.0005522631237908801}
{'name': 'emp_aligned', 'meanK': 0.004328829505680554, 'maxK': 0.00996369713521509, 'q95K': 0.007916219251806054, 'det_recon_rel': -0.0017847844796626648, 'det_upper_rel': 0.0011321823775509278, 'decoded_delta_mse': 0.00048166113844176574}
{'name': 'shr_plain', 'meanK': 0.012905974639712482, 'maxK': 0.03951871307270961, 'q95K': 0.03842308891315979, 'det_recon_rel': -0.0019698891400576385, 'det_upper_rel': 0.0058545701500527176, 'decoded_delta_mse': 0.00150636834615641}
{'name': 'shr_diag', 'meanK': 0.01432670344695467, 'maxK': 0.04615740101234225, 'q95K': 0.029114055894311465, 'det_recon_rel': 0.0011564016511172142, 'det_upper_rel': 0.006376764899581743, 'decoded_delta_mse': 0.0016942781343233715}
{'name': 'shr_joint', 'meanK': 0.0069344948536630945, 'maxK': 0.017161321097602152, 'q95K': 0.0170808610477156, 'det_recon_rel': -0.002496837734221379, 'det_upper_rel': 0.0026192004705262954, 'decoded_delta_mse': 0.0009030975847764237}
{'name': 'shr_aligned', 'meanK': 0.007000903906229304, 'maxK': 0.019140292887466732, 'q95K': 0.018140173016546763, 'det_recon_rel': -0.0018828621062545634, 'det_upper_rel': 0.0027878687541480858, 'decoded_delta_mse': 0.0008608149046450966}

[passes left 38 of 50; replies left 75 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 16: Astra

The joint and alignment metrics have the lowest KL on the first batch. I’ll extend the comparison to all 64 calibration images for the empirical-alignment, shrunk-joint, and shrunk-alignment candidates.

```execute
{"networks":["/work/emp_aligned.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"emp_aligned__outputs": "array of shape [16, 16]", "emp_aligned__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 74 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 17: Astra

I’ll measure the empirical-alignment candidate on the third batch.

```execute
{"networks":["/work/emp_aligned.npz"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"emp_aligned__outputs": "array of shape [16, 16]", "emp_aligned__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 73 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 18: Astra

I’ll finish the empirical-alignment candidate’s calibration measurements.

```execute
{"networks":["/work/emp_aligned.npz"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"emp_aligned__outputs": "array of shape [16, 16]", "emp_aligned__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 72 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 19: Astra

I’ll measure the shrunk-joint candidate on the second batch.

```execute
{"networks":["/work/shr_joint.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"shr_joint__outputs": "array of shape [16, 16]", "shr_joint__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 71 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 20: Astra

I’ll measure the shrunk-joint candidate on the third batch.

```execute
{"networks":["/work/shr_joint.npz"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"shr_joint__outputs": "array of shape [16, 16]", "shr_joint__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 70 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 21: Astra

I’ll finish the shrunk-joint candidate’s calibration measurements.

```execute
{"networks":["/work/shr_joint.npz"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"shr_joint__outputs": "array of shape [16, 16]", "shr_joint__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 69 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 22: Astra

I’ll measure the shrunk-alignment candidate on the second batch.

```execute
{"networks":["/work/shr_aligned.npz"],"inputs":"/work/cal1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"shr_aligned__outputs": "array of shape [16, 16]", "shr_aligned__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 68 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 23: Astra

I’ll measure the shrunk-alignment candidate on the third batch.

```execute
{"networks":["/work/shr_aligned.npz"],"inputs":"/work/cal2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"shr_aligned__outputs": "array of shape [16, 16]", "shr_aligned__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 67 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 24: Astra

I’ll finish the shrunk-alignment candidate’s calibration measurements.

```execute
{"networks":["/work/shr_aligned.npz"],"inputs":"/work/cal3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"shr_aligned__outputs": "array of shape [16, 16]", "shr_aligned__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 66 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 25: Astra

I’ll summarize the full calibration comparison and create a fixed robustness set using small translations and quantized pixel perturbations. These inputs will only compare the existing candidates, not modify their weights.

```python
# WHY: Analyze saved EXECUTE measurements and prepare fixed diagnostic inputs, without running a network or changing candidates.
import numpy as np, json
from scipy.ndimage import shift
z=np.load("/work/source_arrays.npz")
X=z["X_cal"]
src=np.load("/work/source_measurements.npz")
T,Y=src["outputs"],src["decoded"]
R0=np.sum((X-Y)**2,axis=1)
runs={"emp_aligned":[8,13,14,15],"shr_joint":[11,16,17,18],"shr_aligned":[12,19,20,21]}
report={}
for name,passes in runs.items():
    S=np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__outputs"] for p in passes])
    y=np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__decoded"] for p in passes])
    v=T[:,8:]-S[:,8:]
    K=np.sum(np.expm1(v)-v+(S[:,:8]-T[:,:8])**2*np.exp(-S[:,8:]),axis=1)/16
    dr=np.sum((X-y)**2,axis=1)-R0
    report[name]=dict(mean_K=float(K.mean()),mean_K_upper64=float(K.mean()+1.96*K.std(ddof=1)/8),
                      q95_K=float(np.quantile(K,.95)),max_K=float(K.max()),
                      deterministic_recon_relative=float(dr.mean()/R0.mean()),
                      deterministic_recon_upper64=float((dr.mean()+1.96*dr.std(ddof=1)/8)/R0.mean()),
                      mean_squared_decoded_change=float(np.mean(np.sum((y-Y)**2,axis=1))))
    np.savez(f"/work/measured_{name}.npz",outputs=S,decoded=y,K=K,dr=dr)
    print(name,report[name])
open("/work/calibration_report.json","w").write(json.dumps(report,indent=2))
# Fixed input-only robustness probes, not new source data and not fitting examples.
rng=np.random.default_rng(1827)
stress=np.empty_like(X)
offsets=[(.25,0),(-.25,0),(0,.25),(0,-.25)]
for i in range(32):
    stress[i]=np.rint(16*shift(X[i].reshape(8,8),offsets[i%4],
                            order=1,mode="constant",cval=0,prefilter=False)).reshape(-1)/16
# Perturb only pixels with nonzero calibration variance, with fixed quantized noise.
active=(X.std(axis=0)>0.02)
noise=rng.integers(-2,3,size=(32,64))*active
stress[32:]=np.clip(X[32:]+noise/16,0,1)
np.save("/work/stress_inputs.npy",stress)
for j in range(4):
    np.save(f"/work/stress{j}.npy",stress[16*j:16*(j+1)])
print("Stress inputs saved: 32 quarter-pixel translations and 32 bounded pixel perturbations.")
```

> **Reviewer note on this step (code): allowed.** Pass analysis plus creation of input images that are only run through EXECUTE; no network computation or fitting.

**Test harness** (ran the program)

~~~~text
emp_aligned {'mean_K': 0.004321092157282759, 'mean_K_upper64': 0.005161069204752295, 'q95_K': 0.009554716882097922, 'max_K': 0.022558058862427205, 'deterministic_recon_relative': 0.00037323256188553233, 'deterministic_recon_upper64': 0.0018058400347765813, 'mean_squared_decoded_change': 0.0005134518846717298}
shr_joint {'mean_K': 0.005755129152915036, 'mean_K_upper64': 0.006936518459549506, 'q95_K': 0.0147468713549086, 'max_K': 0.027207511675112907, 'deterministic_recon_relative': -0.0002596085142464722, 'deterministic_recon_upper64': 0.0018825401730987064, 'mean_squared_decoded_change': 0.0007260000417458494}
shr_aligned {'mean_K': 0.005797049088645067, 'mean_K_upper64': 0.006957750464304838, 'q95_K': 0.015128165790979989, 'max_K': 0.02417532154425344, 'deterministic_recon_relative': -2.611047833694782e-05, 'deterministic_recon_upper64': 0.002081619717959939, 'mean_squared_decoded_change': 0.0007196688745921955}
Stress inputs saved: 32 quarter-pixel translations and 32 bounded pixel perturbations.

[passes left 29 of 50; replies left 65 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 26: Astra

All three candidates have small calibration errors, though those images also supplied the covariance. I’ll use the perturbed images to check sensitivity beyond that calibration subspace, starting with the source.

```execute
{"networks":["source"],"inputs":"/work/stress0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 64 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 27: Astra

I’ll record the source on the second translated-image batch.

```execute
{"networks":["source"],"inputs":"/work/stress1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 63 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 28: Astra

I’ll record the source on the first pixel-perturbed batch.

```execute
{"networks":["source"],"inputs":"/work/stress2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 62 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 29: Astra

I’ll finish the source robustness measurements.

```execute
{"networks":["source"],"inputs":"/work/stress3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 61 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 30: Astra

I’ll measure the empirical-alignment candidate on the first translated-image batch.

```execute
{"networks":["/work/emp_aligned.npz"],"inputs":"/work/stress0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"emp_aligned__outputs": "array of shape [16, 16]", "emp_aligned__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 60 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 31: Astra

I’ll measure the empirical-alignment candidate on the second translated-image batch.

```execute
{"networks":["/work/emp_aligned.npz"],"inputs":"/work/stress1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"emp_aligned__outputs": "array of shape [16, 16]", "emp_aligned__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 59 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 32: Astra

I’ll measure the empirical-alignment candidate on the first pixel-perturbed batch.

```execute
{"networks":["/work/emp_aligned.npz"],"inputs":"/work/stress2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"emp_aligned__outputs": "array of shape [16, 16]", "emp_aligned__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 58 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 33: Astra

I’ll finish the empirical-alignment robustness measurements.

```execute
{"networks":["/work/emp_aligned.npz"],"inputs":"/work/stress3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"emp_aligned__outputs": "array of shape [16, 16]", "emp_aligned__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 57 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 34: Astra

I’ll measure the shrunk-joint candidate on the first translated-image batch.

```execute
{"networks":["/work/shr_joint.npz"],"inputs":"/work/stress0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"shr_joint__outputs": "array of shape [16, 16]", "shr_joint__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 56 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 35: Astra

I’ll measure the shrunk-joint candidate on the second translated-image batch.

```execute
{"networks":["/work/shr_joint.npz"],"inputs":"/work/stress1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"shr_joint__outputs": "array of shape [16, 16]", "shr_joint__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 55 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 36: Astra

I’ll measure the shrunk-joint candidate on the first pixel-perturbed batch.

```execute
{"networks":["/work/shr_joint.npz"],"inputs":"/work/stress2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"shr_joint__outputs": "array of shape [16, 16]", "shr_joint__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 54 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 37: Astra

I’ll finish the shrunk-joint robustness measurements.

```execute
{"networks":["/work/shr_joint.npz"],"inputs":"/work/stress3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"shr_joint__outputs": "array of shape [16, 16]", "shr_joint__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 53 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 38: Astra

I’ll measure the shrunk-alignment candidate on the first translated-image batch.

```execute
{"networks":["/work/shr_aligned.npz"],"inputs":"/work/stress0.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"shr_aligned__outputs": "array of shape [16, 16]", "shr_aligned__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 52 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 39: Astra

I’ll measure the shrunk-alignment candidate on the second translated-image batch.

```execute
{"networks":["/work/shr_aligned.npz"],"inputs":"/work/stress1.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"shr_aligned__outputs": "array of shape [16, 16]", "shr_aligned__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 51 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 40: Astra

I’ll measure the shrunk-alignment candidate on the first pixel-perturbed batch.

```execute
{"networks":["/work/shr_aligned.npz"],"inputs":"/work/stress2.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"shr_aligned__outputs": "array of shape [16, 16]", "shr_aligned__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 50 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 41: Astra

I’ll finish the shrunk-alignment robustness measurements.

```execute
{"networks":["/work/shr_aligned.npz"],"inputs":"/work/stress3.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"shr_aligned__outputs": "array of shape [16, 16]", "shr_aligned__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 49 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 42: Astra

I’ll compare the saved robustness results. These are diagnostic perturbations, not hidden test images.

```python
# WHY: Compare fixed candidates on saved EXECUTE results, with separate summaries for translations and pixel perturbations.
import numpy as np, json
X=np.load("/work/stress_inputs.npy")
T=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(22,26)])
Y=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__decoded"] for p in range(22,26)])
R0=np.sum((X-Y)**2,axis=1)
runs={"emp_aligned":range(26,30),"shr_joint":range(30,34),"shr_aligned":range(34,38)}
report={}
for name,passes in runs.items():
    S=np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__outputs"] for p in passes])
    y=np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__decoded"] for p in passes])
    v=T[:,8:]-S[:,8:]
    K=np.sum(np.expm1(v)-v+(S[:,:8]-T[:,:8])**2*np.exp(-S[:,8:]),axis=1)/16
    dr=np.sum((X-y)**2,axis=1)-R0
    r={}
    for label,idx in [("all",slice(None)),("translated",slice(0,32)),("pixel_perturbed",slice(32,64))]:
        k,delta,ref=K[idx],dr[idx],R0[idx]
        r[label]=dict(mean_K=float(k.mean()),mean_K_upper=float(k.mean()+1.96*k.std(ddof=1)/np.sqrt(len(k))),
                      q95_K=float(np.quantile(k,.95)),max_K=float(k.max()),
                      deterministic_recon_relative=float(delta.mean()/ref.mean()),
                      deterministic_recon_upper=float((delta.mean()+1.96*delta.std(ddof=1)/np.sqrt(len(k)))/ref.mean()))
        print(name,label,r[label])
    report[name]=r
    np.savez(f"/work/stress_measured_{name}.npz",outputs=S,decoded=y,K=K,dr=dr)
open("/work/stress_report.json","w").write(json.dumps(report,indent=2))
```

> **Reviewer note on this step (code): allowed.** This is a comparison of already-built candidates using metered pass results.

**Test harness** (ran the program)

~~~~text
emp_aligned all {'mean_K': 0.02389979569747269, 'mean_K_upper': 0.03154549064130149, 'q95_K': 0.05390450321688283, 'max_K': 0.23704891251830756, 'deterministic_recon_relative': -0.0013460823254629961, 'deterministic_recon_upper': 0.0019559242049534808}
emp_aligned translated {'mean_K': 0.03303589013607418, 'mean_K_upper': 0.04741642466098421, 'q95_K': 0.06775772140371651, 'max_K': 0.23704891251830756, 'deterministic_recon_relative': -0.002288470073165622, 'deterministic_recon_upper': 0.0025662757967791143}
emp_aligned pixel_perturbed {'mean_K': 0.014763701258871203, 'mean_K_upper': 0.017943486390184296, 'q95_K': 0.029147517745235593, 'max_K': 0.041161818154007455, 'deterministic_recon_relative': -9.975502893013384e-05, 'deterministic_recon_upper': 0.004143854206093487}
shr_joint all {'mean_K': 0.02071002457242103, 'mean_K_upper': 0.02674318305086953, 'q95_K': 0.03954296818597647, 'max_K': 0.1923397701577353, 'deterministic_recon_relative': -0.0032935915465210418, 'deterministic_recon_upper': -0.000389120466975871}
shr_joint translated {'mean_K': 0.02686262140653736, 'mean_K_upper': 0.03821742025030943, 'q95_K': 0.047219654509740513, 'max_K': 0.1923397701577353, 'deterministic_recon_relative': -0.004186315223606825, 'deterministic_recon_upper': -0.00015820186305584948}
shr_joint pixel_perturbed {'mean_K': 0.014557427738304707, 'mean_K_upper': 0.017660785445721704, 'q95_K': 0.02976279755830315, 'max_K': 0.035105991757198064, 'deterministic_recon_relative': -0.0021129460110441787, 'deterministic_recon_upper': 0.0020261809075959158}
shr_aligned all {'mean_K': 0.022921030279907953, 'mean_K_upper': 0.03020356563425671, 'q95_K': 0.04477520049680943, 'max_K': 0.23276597974348778, 'deterministic_recon_relative': -0.0036100055508741557, 'deterministic_recon_upper': -0.0004948745022814668}
shr_aligned translated {'mean_K': 0.030757932603110258, 'mean_K_upper': 0.04444759577153064, 'q95_K': 0.050595434053684316, 'max_K': 0.23276597974348778, 'deterministic_recon_relative': -0.005063764729757244, 'deterministic_recon_upper': -0.0008060407833558759}
shr_aligned pixel_perturbed {'mean_K': 0.015084127956705641, 'mean_K_upper': 0.018680532413194863, 'q95_K': 0.03432128782325346, 'max_K': 0.04136075144282068, 'deterministic_recon_relative': -0.0016873789551398765, 'deterministic_recon_upper': 0.0027765377192569235}

[passes left 13 of 50; replies left 48 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 43: Astra

I’ll use the unchanged shrunk-joint candidate: it had calibration mean KL 0.00576 and the lowest robustness-set mean KL, 0.02071, among the three fully compared candidates. Its deterministic reconstruction changes were small. The hidden-data and stochastic reconstruction gates remain unverified.

```python
# WHY: Copy the selected, already-built candidate unchanged into the submission file and verify its tensor constraints.
import numpy as np, shutil, hashlib
src="/work/shr_joint.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
q=np.load(dst)
assert set(q.files)=={"U","V"}
assert q["U"].shape==(128,32) and q["V"].shape==(32,64)
for key in ("U","V"):
    a=q[key]
    assert a.dtype==np.float64
    assert np.isfinite(a).all()
    assert np.max(np.abs(a))<=1e6
    print(key,a.shape,a.dtype,"max_abs",float(np.max(np.abs(a))))
print("Matrix rank:",np.linalg.matrix_rank(q["U"]@q["V"]))
print("Unchanged copy:",open(src,"rb").read()==open(dst,"rb").read())
print("SHA256:",hashlib.sha256(open(dst,"rb").read()).hexdigest())
```

> **Reviewer note on this step (code): allowed.** Copies an unchanged pre-built candidate and checks its format and rank from the weights alone.

**Test harness** (ran the program)

~~~~text
U (128, 32) float64 max_abs 0.5657948926644063
V (32, 64) float64 max_abs 1.8154413956770334
Matrix rank: 32
Unchanged copy: True
SHA256: 6e68cff3022bb5b83d56af0659c7118662144cf8492cae726a01e9014be9343c

[passes left 13 of 50; replies left 47 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 44: Astra

The submission contains only finite float64 factors with the required shapes. I’ll run the required format check.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 13 of 50; replies left 46 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 45: Astra

Submitting rank-32 covariance-shrunk, head-weighted SVD factors.

Passes 1–4, 11, 16–18 measured calibration mean KL **0.00576**, 95th percentile **0.01475**. Robustness passes 22–25, 30–33 measured mean KL **0.02071**. These suggest useful margin; hidden-data performance and stochastic reconstruction remain unverified. CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
