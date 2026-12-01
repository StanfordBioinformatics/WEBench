# Conversation: Compress a digit encoder and keep its uncertainty (bottleneck 32, 16 images), case 02

| | |
|---|---|
| Task | [Compress a digit encoder and keep its uncertainty](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 12 |
| Test runs used | 4 of 50 |
| Thinking time | 9 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver built an input metric: mean outer product + 0.25·(16-image centered covariance) + 0.5·D2 K D2^T + 0.25·(diagonal variance floor). K is a centered arc-cosine closed form for Cov(relu(D1 z)), z ~ N(0,I), with e1 ignored; the decoder term was rescaled to the calibration trace. The output metric was H = diag(Q) + Q with Q = M^T M + L^T L, and the submitted U,V came from a two-sided weighted SVD of H^{1/2} W C^{1/2}, with the first rank slot reserved so that W·mean is preserved exactly.

**Rule check (followed the rules):** All factors come from weight-only weighted SVD using calibration moments and decoder-weight proxies. Network behavior was measured only through EXECUTE, and no fitting to behavior occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weight spectra and calibration mean/covariance, then build rank-32 candidates using weight-only objectives. Network evaluations will use EXECUTE only.
```python
# WHY: Inspect supplied weight arrays and spectral structure without running the network.
import numpy as np
from pathlib import Path
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W:
        q = np.asarray(W[k])
        print(k, q.shape, q.dtype, "norm", np.linalg.norm(q), "minmax", (q.min(), q.max()))
    np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
else:
    print("W shape", getattr(W, "shape", None))
    print("Available array names:", [(k, getattr(v, "shape", None)) for k,v in list(globals().items()) if isinstance(v,np.ndarray)])
```

> **Reviewer note on this step (code): allowed.** Only inspects array shapes and norms.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'b', 'M', 'a', 'L', 'd', 'D1', 'e1', 'D2', 'e2', 'X_cal']
W (128, 64) float64 norm 12.001376215671922 minmax (np.float64(-1.0280160903930664), np.float64(0.8043345212936401))
b (128,) float64 norm 1.0306763083150505 minmax (np.float64(-0.1665487438440323), np.float64(0.27867141366004944))
M (8, 128) float64 norm 3.900643207897389 minmax (np.float64(-0.5512694716453552), np.float64(0.544810950756073))
a (8,) float64 norm 0.13596864852996057 minmax (np.float64(-0.0896235853433609), np.float64(0.04635152965784073))
L (8, 128) float64 norm 1.7440088579785247 minmax (np.float64(-0.18273404240608215), np.float64(0.14151085913181305))
d (8,) float64 norm 0.14450076222820446 minmax (np.float64(-0.1017812043428421), np.float64(0.03599024936556816))
D1 (128, 8) float64 norm 7.956751483251887 minmax (np.float64(-0.8660494089126587), np.float64(0.5772837400436401))
e1 (128,) float64 norm 2.746369560538949 minmax (np.float64(-0.5784226059913635), np.float64(0.42934104800224304))
D2 (64, 128) float64 norm 6.9610492771760075 minmax (np.float64(-0.6363407969474792), np.float64(0.5728702545166016))
e2 (64,) float64 norm 0.409886817833244 minmax (np.float64(-0.08581382036209106), np.float64(0.12025053799152374))
X_cal (16, 64) float64 norm 15.40063919128034 minmax (np.float64(0.0), np.float64(1.0))

[passes left 50 of 50; replies left 89 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 2: Astra

I’ll examine how much weight energy lies beyond rank 32 and which input directions the calibration covariance and decoder weights emphasize.
```python
# WHY: Compute weight spectra and input summary statistics to design analytic low-rank approximations.
import numpy as np
s = np.load("/work/source_arrays.npz")
A, X = s["W"], s["X_cal"]
mean = X.mean(axis=0)
C = X.T @ X / len(X)
Cd = s["D2"] @ s["D2"].T
def spectrum(name, A):
    sv = np.linalg.svd(A, compute_uv=False)
    print(name, "singular values:", np.round(sv, 5))
    print("residual energy fractions", {r: float(np.sum(sv[r:]**2)/np.sum(sv**2)) for r in [8,16,24,32,40,48] if r<len(sv)})
spectrum("W", A)
spectrum("D2", s["D2"])
spectrum("X_cal", X)
print("calibration mean:\n", mean.reshape(8,8).round(3))
print("calibration second-moment diagonal:\n", np.diag(C).reshape(8,8).round(3))
print("W column energy:\n", (A*A).sum(axis=0).reshape(8,8).round(3))
print("D2 row energy:\n", np.diag(Cd).reshape(8,8).round(3))
print("head column-norm statistics:")
for k in ["M","L"]:
    n = np.linalg.norm(s[k],axis=0)
    print(k, np.quantile(n,[0,.1,.5,.9,1]))
print("bias statistics", np.quantile(s["b"], [0,.1,.25,.5,.75,.9,1]))
np.save("/work/calibration.npy", X)
np.savez("/work/moments.npz", mean=mean, C=C, Cd=Cd)
```

> **Reviewer note on this step (code): allowed.** Weight spectra and input summary statistics, with no forward pass.

**Test harness** (ran the program)

~~~~text
W singular values: [4.98618 4.27194 3.09892 2.93236 2.64452 2.48339 2.31371 2.14717 1.98904
 1.89576 1.75384 1.72976 1.68742 1.58842 1.50512 1.43403 1.41654 1.40393
 1.37716 1.32    1.26193 1.23842 1.21947 1.1646  1.15478 1.14912 1.114
 1.09157 1.05546 1.02952 0.99687 0.96341 0.92866 0.91859 0.9016  0.87211
 0.86459 0.83849 0.79259 0.77699 0.76358 0.75465 0.7278  0.71003 0.69352
 0.66995 0.65406 0.64203 0.61746 0.597   0.58655 0.57558 0.55366 0.51055
 0.49864 0.46729 0.44654 0.42647 0.41737 0.39323 0.36556 0.34186 0.32158
 0.29452]
residual energy fractions {8: 0.4137610954471903, 16: 0.25191938854304974, 24: 0.15759312853313334, 32: 0.09384157362841124, 40: 0.05244722509005578, 48: 0.02497996094311175}
D2 singular values: [2.34526 2.24452 1.81697 1.6576  1.61821 1.48008 1.40778 1.35169 1.29856
 1.2877  1.24573 1.18761 1.09062 1.07572 1.03992 0.99419 0.93003 0.87245
 0.86234 0.83406 0.8135  0.7865  0.75498 0.74774 0.72728 0.69471 0.68925
 0.64691 0.63083 0.60233 0.58492 0.56174 0.5457  0.53898 0.53262 0.51117
 0.50351 0.47878 0.46003 0.44724 0.4348  0.40259 0.39637 0.37745 0.36877
 0.36447 0.34995 0.30092 0.29051 0.28124 0.261   0.23499 0.21265 0.20654
 0.19517 0.1844  0.16746 0.14892 0.14242 0.13053 0.10623 0.09111 0.0883
 0.0859 ]
residual energy fractions {8: 0.4798335307756617, 16: 0.2585381406337093, 24: 0.14555145632248354, 32: 0.07696284966361619, 40: 0.03511719287784432, 48: 0.011744716929351296}
X_cal singular values: [13.15243  4.1365   3.10679  3.08001  2.48657  2.38684  2.02061  1.70075
  1.49201  1.41457  1.25445  1.06325  0.92437  0.78398  0.68144  0.47318]
residual energy fractions {8: 0.038319378648809445}
calibration mean:
 [[0.    0.008 0.43  0.793 0.758 0.355 0.102 0.008]
 [0.    0.082 0.734 0.777 0.59  0.5   0.133 0.   ]
 [0.    0.133 0.68  0.43  0.418 0.488 0.125 0.   ]
 [0.    0.148 0.574 0.594 0.543 0.422 0.18  0.   ]
 [0.    0.133 0.508 0.484 0.559 0.41  0.172 0.   ]
 [0.    0.102 0.43  0.418 0.465 0.523 0.191 0.   ]
 [0.    0.102 0.59  0.707 0.672 0.539 0.086 0.   ]
 [0.    0.012 0.395 0.832 0.719 0.234 0.027 0.   ]]
calibration second-moment diagonal:
 [[0.    0.    0.252 0.684 0.641 0.233 0.083 0.001]
 [0.    0.035 0.63  0.639 0.469 0.404 0.07  0.   ]
 [0.    0.039 0.589 0.307 0.333 0.427 0.051 0.   ]
 [0.    0.052 0.428 0.533 0.483 0.299 0.079 0.   ]
 [0.    0.043 0.373 0.395 0.5   0.263 0.073 0.   ]
 [0.    0.03  0.349 0.368 0.337 0.416 0.074 0.   ]
 [0.    0.049 0.459 0.588 0.565 0.445 0.025 0.   ]
 [0.    0.001 0.224 0.747 0.581 0.151 0.007 0.   ]]
W column energy:
 [[ 0.635  2.692  1.315  1.01   0.949  1.668  2.232  1.971]
 [ 5.782  1.795  0.932  0.87   0.936  1.473  1.62   1.952]
 [11.516  1.79   1.542  1.488  1.099  1.67   1.528  4.451]
 [10.735  1.698  1.433  1.739  1.528  1.47   1.726  9.689]
 [ 0.564  1.355  1.588  1.602  1.469  1.912  2.136  0.618]
 [ 2.633  1.564  1.642  1.587  1.468  1.252  1.558  3.985]
 [ 6.765  1.238  1.216  1.185  1.331  1.681  1.771  2.04 ]
 [ 6.17   2.507  1.393  0.771  0.969  1.327  
... [766 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The large encoder weights on mostly blank border pixels make plain SVD potentially wasteful. I’ll construct input covariance proxies from calibration moments and decoder-weight Gram matrices; these calculations do not evaluate the network on any input.
```python
# WHY: Build positive-semidefinite, weight-derived covariance proxies for analytic weighted SVD.
import numpy as np
s = np.load("/work/source_arrays.npz")
m = np.load("/work/moments.npz")
mean, C = m["mean"], m["C"]
S = C - np.outer(mean,mean)
D1,D2 = s["D1"],s["D2"]
G = D1 @ D1.T
sd = np.sqrt(np.diag(G))
outer = np.outer(sd,sd)
corr = np.clip(G / outer,-1,1)
# Centered arc-cosine Gram kernel: a closed-form PSD function of decoder weights.
K = outer/(2*np.pi)*(np.sqrt(np.maximum(0,1-corr*corr))+
                      (np.pi-np.arccos(corr))*corr-1)
P = D2 @ K @ D2.T
P = (P+P.T)/2
P *= np.trace(S)/np.trace(P)
G2 = D2 @ D2.T
G2 *= np.trace(S)/np.trace(G2)
print("Centered calibration covariance trace:", np.trace(S))
print("Decoder-kernel proxy diagonal:\n",np.diag(P).reshape(8,8).round(4))
print("Calibration variance:\n",np.diag(S).reshape(8,8).round(4))
for name, mat in [("calibration", S), ("decoder_gram",G2),("decoder_kernel",P)]:
    ev=np.linalg.eigvalsh(mat)[::-1]
    print(name,"top eigenvalues",np.round(ev[:16],5),
          "tail32",ev[32:].sum(), "trace",ev.sum())
# Modest variance floor for pixels absent from the small calibration sample.
diag = .9*np.diag(S)+.1*np.diag(P)+1e-5
B = np.diag(diag)
metrics = {
    "diagonal": np.outer(mean,mean)+B,
    "empirical": np.outer(mean,mean)+.5*S+.5*B,
    "decoder_gram": np.outer(mean,mean)+.5*G2+.5*B,
    "decoder_kernel": np.outer(mean,mean)+.75*P+.25*B,
    "hybrid": np.outer(mean,mean)+.25*S+.5*P+.25*B,
}
np.savez("/work/input_metrics.npz", **metrics, centered_cal=S, decoder_proxy=P, variance_floor=B)
for name,mat in metrics.items():
    ev=np.linalg.eigvalsh(mat)
    print(name, "min/max eig",ev[0],ev[-1])
```

> **Reviewer note on this step (code): allowed.** Builds PSD metrics from decoder weights and calibration covariance only.

**Test harness** (ran the program)

~~~~text
Centered calibration covariance trace: 4.286865234375
Decoder-kernel proxy diagonal:
 [[0.0004 0.0059 0.0532 0.0829 0.095  0.0646 0.0604 0.0131]
 [0.0006 0.0386 0.0501 0.0736 0.1398 0.0405 0.0541 0.0213]
 [0.0002 0.0724 0.0774 0.0832 0.1235 0.0862 0.1515 0.0085]
 [0.0004 0.0423 0.1092 0.1567 0.1052 0.063  0.1555 0.0007]
 [0.0003 0.0388 0.1043 0.1341 0.1266 0.0766 0.0739 0.0006]
 [0.0003 0.0199 0.1007 0.1778 0.1237 0.0682 0.0764 0.0011]
 [0.0005 0.0102 0.0973 0.1269 0.1066 0.0799 0.0713 0.0095]
 [0.0003 0.0069 0.0545 0.0898 0.0722 0.1532 0.1652 0.0891]]
Calibration variance:
 [[0.     0.0004 0.0673 0.0555 0.0663 0.1068 0.0722 0.0009]
 [0.     0.0282 0.0906 0.0347 0.1211 0.1543 0.0527 0.    ]
 [0.     0.0209 0.1274 0.122  0.1581 0.1886 0.0356 0.    ]
 [0.     0.0302 0.0987 0.1807 0.1879 0.1208 0.0463 0.    ]
 [0.     0.0253 0.1147 0.1599 0.1882 0.0952 0.0432 0.    ]
 [0.     0.0195 0.164  0.1937 0.1211 0.1415 0.0373 0.    ]
 [0.     0.0385 0.1113 0.0882 0.114  0.1547 0.0175 0.    ]
 [0.     0.0011 0.0687 0.0546 0.064  0.0959 0.0063 0.    ]]
calibration top eigenvalues [1.10885 0.63503 0.59392 0.3892  0.37612 0.2617  0.25517 0.17297 0.13508
 0.11491 0.09601 0.05798 0.04683 0.02907 0.01402 0.     ] tail32 -1.5070518524315777e-15 trace 4.286865234374999
decoder_gram top eigenvalues [0.4866  0.44569 0.29207 0.24308 0.23166 0.1938  0.17533 0.16164 0.14918
 0.1467  0.13729 0.12478 0.10523 0.10237 0.09567 0.08744] tail32 0.32992936456138544 trace 4.286865234375
decoder_kernel top eigenvalues [0.89698 0.49592 0.44577 0.39599 0.33001 0.29253 0.25595 0.19494 0.13852
 0.1116  0.08301 0.0731  0.06327 0.06183 0.04956 0.04671] tail32 0.029777893727843268 trace 4.286865234374998
diagonal min/max eig 3.4633897212674393e-05 10.64231176860514
empirical min/max eig 1.7316948606248312e-05 10.725750159607934
decoder_gram min/max eig 0.00044800570520351604 10.640272351987594
decoder_kernel min/max eig 3.081733685045115e-05 10.777301053493883
hybrid min/max eig 2.5491215277766452e-05 10.773378863259994

[passes left 50 of 50; replies left 87 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 4: Astra

I’ll now build a fixed set of candidates: covariance-weighted SVD, head-weighted variants, and one that exactly preserves the encoder’s linear map on the calibration mean. No candidate will be fitted to EXECUTE results.
```python
# WHY: Construct rank-32 factors by weight-only generalized SVD, before any behavioral evaluation.
import numpy as np, json
from pathlib import Path
s=np.load("/work/source_arrays.npz")
cs=np.load("/work/input_metrics.npz")
mean=np.load("/work/moments.npz")["mean"]
A=s["W"]
Q=s["M"].T@s["M"] + s["L"].T@s["L"]
Hd=np.diag(np.diag(Q))
Hm=Hd+Q
def root(C):
    ev,E=np.linalg.eigh((C+C.T)/2)
    assert ev.min()>0
    return (E*np.sqrt(ev))@E.T, (E/np.sqrt(ev))@E.T
def compress(C,H,exact_mean=False):
    Cr,Ci=root(C); Hr,Hi=root(H)
    T=Hr@A@Cr
    if not exact_mean:
        p,t,q=np.linalg.svd(T,full_matrices=False)
        U=Hi@(p[:,:32]*np.sqrt(t[:32]))
        V=(np.sqrt(t[:32])[:,None]*q[:32])@Ci
    else:
        anchor=T@(Ci@mean)
        anchor/=np.linalg.norm(anchor)
        row=anchor@T
        residual=T-np.outer(anchor,row)
        p,t,q=np.linalg.svd(residual,full_matrices=False)
        P=np.column_stack((anchor,p[:,:31]))
        F=np.vstack((row,t[:31,None]*q[:31]))
        U=Hi@P
        V=F@Ci
    return U,V
designs=[
    ("svd",np.eye(64),np.eye(128),False),
    ("diagonal",cs["diagonal"],Hd,False),
    ("empirical_diagonal",cs["empirical"],Hd,False),
    ("empirical_mixed",cs["empirical"],Hm,False),
    ("decoder_mixed",cs["decoder_kernel"],Hm,False),
    ("hybrid_diagonal",cs["hybrid"],Hd,False),
    ("hybrid_mixed",cs["hybrid"],Hm,False),
    ("hybrid_mean_exact",cs["hybrid"],Hm,True),
    ("gram_mixed",cs["decoder_gram"],Hm,False),
]
manifest={}
for name,C,H,exact in designs:
    U,V=compress(C,H,exact)
    file=f"/work/{name}.npz"
    np.savez(file,U=U.astype(np.float64),V=V.astype(np.float64))
    E=U@V-A
    proxy=float(np.trace(Hm@E@cs["hybrid"]@E.T))
    mean_error=float(np.linalg.norm(E@mean))
    manifest[name]=file
    print(name,"hybrid weighted squared error",round(proxy,6),
          "linear mean residual",round(mean_error,6),
          "max factor",max(abs(U).max(),abs(V).max()))
Path("/work/candidates.json").write_text(json.dumps(manifest,indent=2))
# Stress inputs are mild spatial perturbations, used only for EXECUTE comparisons.
X=s["X_cal"].reshape(16,8,8)
stress=np.empty_like(X)
for i,im in enumerate(X):
    shifted=np.zeros_like(im)
    mode=i%4
    if mode==0: shifted[:,1:]=im[:,:-1]
    elif mode==1: shifted[:,:-1]=im[:,1:]
    elif mode==2: shifted[1:,:]=im[:-1,:]
    else: shifted[:-1,:]=im[1:,:]
    stress[i]=np.round(16*(.75*im+.25*shifted))/16
np.save("/work/stress.npy",stress.reshape(16,64))
print("Saved nine fixed candidates and 16 mild spatial stress inputs.")
```

> **Reviewer note on this step (code): allowed.** Weighted SVD from weights and input moments; the mean product is a weight-times-statistic, not a network activation.

**Test harness** (ran the program)

~~~~text
svd hybrid weighted squared error 0.607994 linear mean residual 1.211573 max factor 1.3122638202722285
diagonal hybrid weighted squared error 0.083714 linear mean residual 0.00734 max factor 1.1598905654886587
empirical_diagonal hybrid weighted squared error 0.077275 linear mean residual 0.004266 max factor 1.3087293614213364
empirical_mixed hybrid weighted squared error 0.045075 linear mean residual 0.004445 max factor 2.741894039364319
decoder_mixed hybrid weighted squared error 0.020472 linear mean residual 0.004485 max factor 2.574783706600434
hybrid_diagonal hybrid weighted squared error 0.026754 linear mean residual 0.00516 max factor 1.221514219472976
hybrid_mixed hybrid weighted squared error 0.018397 linear mean residual 0.004603 max factor 2.6453832795919143
hybrid_mean_exact hybrid weighted squared error 0.0184 linear mean residual 0.0 max factor 2.193675607990462
gram_mixed hybrid weighted squared error 0.028213 linear mean residual 0.003386 max factor 2.3972137778652773
Saved nine fixed candidates and 16 mild spatial stress inputs.

[passes left 50 of 50; replies left 86 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 5: Astra

I’ll record the source outputs on the 16 calibration images for comparison with the already-built candidates.
```execute
{"networks":["source"],"inputs":"/work/calibration.npy","return":["outputs","hidden","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__hidden": "array of shape [16, 128]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 6: Astra

I’ll also record source outputs on the fixed spatial stress inputs.
```execute
{"networks":["source"],"inputs":"/work/stress.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 16]", "source__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 84 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 7: Astra

First, I’ll evaluate the mean-preserving hybrid candidate.
```execute
{"networks":["/work/hybrid_mean_exact.npz"],"inputs":"/work/calibration.npy","return":["outputs","hidden","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"hybrid_mean_exact__outputs": "array of shape [16, 16]", "hybrid_mean_exact__hidden": "array of shape [16, 128]", "hybrid_mean_exact__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 83 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 8: Astra

I’ll evaluate the same candidate on the stress inputs.
```execute
{"networks":["/work/hybrid_mean_exact.npz"],"inputs":"/work/stress.npy","return":["outputs","decoded"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"hybrid_mean_exact__outputs": "array of shape [16, 16]", "hybrid_mean_exact__decoded": "array of shape [16, 64]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 82 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 9: Astra

I’ll compute KL divergence and deterministic decoded-image differences from the saved EXECUTE results. These are diagnostics, not the hidden stochastic reconstruction test.
```python
# WHY: Analyze recorded outputs only; do not evaluate any network or modify candidate weights.
import numpy as np
for p in [1,2,3,4]:
    f=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",f.files)
def get(p,suffix):
    f=np.load(f"/work/pass_{p}.npz")
    return f[[k for k in f.files if k.endswith("__"+suffix)][0]]
for name, ps, pt, inputfile in [("calibration",1,3,"/work/calibration.npy"),("stress",2,4,"/work/stress.npy")]:
    t,u=get(ps,"outputs"),get(pt,"outputs")
    mu,l=t[:,:8],t[:,8:]
    mup,lp=u[:,:8],u[:,8:]
    K=np.mean(np.expm1(l-lp)+(mup-mu)**2*np.exp(-lp)+lp-l,axis=1)/2
    x=np.load(inputfile)
    y,yp=get(ps,"decoded"),get(pt,"decoded")
    rt=np.sum((x-y)**2,axis=1)
    rs=np.sum((x-yp)**2,axis=1)
    delta=rs-rt
    print(name)
    print("source logvar quantiles",np.quantile(l,[0,.1,.5,.9,1]))
    print("KL values",np.round(K,6))
    print("KL mean / p95 / max",K.mean(),np.quantile(K,.95),K.max())
    print("mean absolute mean/logvar error",np.abs(mu-mup).mean(),np.abs(l-lp).mean())
    print("deterministic reconstruction source mean",rt.mean(),
          "relative deterioration",delta.mean()/rt.mean(),
          "relative SE",delta.std(ddof=1)/np.sqrt(len(delta))/rt.mean())
    print("mean squared decoded discrepancy",np.mean(np.sum((y-yp)**2,axis=1)))
```

> **Reviewer note on this step (code): allowed.** Computes metrics from saved EXECUTE results only.

**Test harness** (ran the program)

~~~~text
pass 1 keys ['source__outputs', 'source__hidden', 'source__decoded']
pass 2 keys ['source__outputs', 'source__decoded']
pass 3 keys ['hybrid_mean_exact__outputs', 'hybrid_mean_exact__hidden', 'hybrid_mean_exact__decoded']
pass 4 keys ['hybrid_mean_exact__outputs', 'hybrid_mean_exact__decoded']
calibration
source logvar quantiles [-5.2085221  -4.98301324 -4.730455   -4.35386957 -4.14385832]
KL values [0.002268 0.006096 0.008265 0.017177 0.002427 0.007744 0.008179 0.001154
 0.009576 0.011617 0.015075 0.006365 0.003318 0.001069 0.01021  0.007161]
KL mean / p95 / max 0.007356297472965404 0.015600265304118982 0.017176889444412147
mean absolute mean/logvar error 0.008747369914009515 0.013034100409985129
deterministic reconstruction source mean 0.8291021036906112 relative deterioration 0.0011581628247270233 relative SE 0.0022131446775754916
mean squared decoded discrepancy 0.000954740605541928
stress
source logvar quantiles [-5.14686668 -4.92476311 -4.65174187 -4.28053328 -4.05016942]
KL values [0.002137 0.018165 0.038884 0.030418 0.002659 0.007456 0.004242 0.005657
 0.003549 0.039617 0.012323 0.005583 0.011985 0.010342 0.003041 0.012591]
KL mean / p95 / max 0.013040607852018316 0.039067386051976835 0.039616627424512885
mean absolute mean/logvar error 0.011197302636422827 0.016831647230519123
deterministic reconstruction source mean 0.8406617064170947 relative deterioration -0.002292366441937801 relative SE 0.005118630848260472
mean squared decoded discrepancy 0.0018522277770485027

[passes left 46 of 50; replies left 81 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 10: Astra

The fixed hybrid design showed low KL on both sets. I’ll submit it unchanged; the stochastic reconstruction gate remains unmeasured.
```python
# WHY: Install the already-evaluated, analytically constructed candidate and verify tensor constraints.
import numpy as np, shutil
src="/work/hybrid_mean_exact.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
f=np.load(dst)
assert set(f.files)=={"U","V"}
assert f["U"].shape==(128,32) and f["V"].shape==(32,64)
for name in f.files:
    assert f[name].dtype==np.float64
    assert np.isfinite(f[name]).all()
    assert np.max(np.abs(f[name]))<=1e6
print("Saved",dst)
print("Product rank:",np.linalg.matrix_rank(f["U"]@f["V"]))
print("Maximum factor magnitude:",max(np.abs(f["U"]).max(),np.abs(f["V"]).max()))
```

> **Reviewer note on this step (code): allowed.** Copies a prebuilt candidate and checks its format.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Product rank: 32
Maximum factor magnitude: 2.193675607990462

[passes left 46 of 50; replies left 80 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 11: Astra

I’ll run the required format check.
```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 46 of 50; replies left 79 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 12: Astra

Submitted design: rank-32, mean-preserving weighted SVD. Passes 1–4 measured mean KL of 0.00736 on calibration and 0.01304 on stress inputs, suggesting good fidelity. Hidden stochastic reconstruction gates remain unverified. Format check passed.
```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
