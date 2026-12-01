# Conversation: Identify three breeds a classifier forgot (fourth layer retrained), case 05

| | |
|---|---|
| Task | [Identify three breeds a classifier forgot](../../../README.md) |
| Result | **Passed** |
| How it counts | not counted: a simple generic method solves this case |
| Rule check | followed the rules |
| Replies from Astra | 34 |
| Test runs used | 17 of 50 |
| Thinking time | 43 min |

> **Note.** A service outage interrupted this attempt after step 11. It continued 13 hours later in the same conversation, with the same files and the same remaining budget. The last message before the outage was delivered again when it continued.

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver regressed conv4_b on its coverage-free kernel sums and norms, then projected the residual onto class directions D = centred fc2 · fc1 · ΣconvKernel6 · ΣconvKernel5 (also NNLS triple ranking and ridge duals); units 12 and 13 came out most negative in almost every variant. The third class was not taken from that analysis, whose top triples were (10,12,14), (10,12,13) and (3,12,13). Instead it chose unit 7 because it had 0 top-1 hits and very low mean probability on 256 synthetic face and shaded-animal probes run through EXECUTE, and 7 was also negative in the raw bias projections.

**Rule check (followed the rules):** All Python blocks are either weight-only computations, construction of probe inputs, or analysis of saved EXECUTE results. No forward pass outside EXECUTE and no fitting to behavior was found.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll start with weight-only statistics and look for conv4 changes aligned with particular output classes. I won’t compute network activations outside EXECUTE.

```python
# WHY: Inspect tensor statistics and save a local copy for weight-only analysis.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
np.savez("/work/weights.npz", **{k: np.asarray(v) for k,v in W.items()})
for k,v in W.items():
    v=np.asarray(v)
    print(k, v.shape, "mean", round(float(v.mean()),5), "std", round(float(v.std()),5),
          "minmax", np.round([v.min(),v.max()],4))
```

> **Reviewer note on this step (code): allowed.** Summary statistics of weight tensors only.

**Test harness** (ran the program)

~~~~text
conv1_w (32, 3, 3, 5) mean -0.0014 std 0.26519 minmax [-1.1512  1.074 ]
conv1_b (32,) mean -0.06184 std 0.20917 minmax [-0.505   0.5266]
conv2_w (64, 32, 5, 3) mean -0.00299 std 0.03242 minmax [-0.1552  0.1794]
conv2_b (64,) mean 0.36668 std 0.62691 minmax [-1.8573  1.6168]
conv3_w (96, 64, 3, 3) mean -0.00386 std 0.04364 minmax [-0.2102  0.2705]
conv3_b (96,) mean 0.44445 std 0.61676 minmax [-1.314   1.7688]
conv4_w (96, 24, 3, 3) mean -0.00588 std 0.10696 minmax [-0.5456  0.4189]
conv4_b (96,) mean 0.18044 std 1.10694 minmax [-2.2879  2.0842]
conv5_w (128, 96, 1, 7) mean -0.00106 std 0.01846 minmax [-0.0881  0.0959]
conv5_b (128,) mean 0.33995 std 0.71134 minmax [-1.8414  1.6706]
conv6_w (128, 128, 7, 1) mean -0.00079 std 0.02875 minmax [-0.1323  0.1536]
conv6_b (128,) mean 0.21184 std 0.67389 minmax [-1.1911  1.7623]
attn_q (128,) mean 0.07542 std 0.06555 minmax [-0.2815  0.1861]
fc1_w (128, 128) mean 0.00103 std 0.06949 minmax [-0.2369  0.2299]
fc1_b (128,) mean 0.01457 std 0.05772 minmax [-0.0989  0.1427]
fc2_w (16, 128) mean -0.01466 std 0.07816 minmax [-0.2568  0.1634]
fc2_b (16,) mean -0.01347 std 0.08108 minmax [-0.1464  0.1386]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

I’ll compare class directions from the unchanged downstream weights with conv4’s bias, channel sums, and singular directions.

```python
# WHY: Compute weight-only class-direction alignments and conv4 spectral statistics.
import numpy as np
from scipy.stats import rankdata
w=np.load("/work/weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
C4=w["conv4_w"]; b4=w["conv4_b"]
B=np.zeros((96,96))
for g in range(4): B[g*24:(g+1)*24,g*24:(g+1)*24]=C4[g*24:(g+1)*24].sum((2,3))
P5=w["conv5_w"].sum((2,3)); P6=w["conv6_w"].sum((2,3))
H=w["fc2_w"]-w["fc2_w"].mean(axis=0)
F=w["fc1_w"]
D=H@F@P6@P5
Dn=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-20)
print("class | Dnorm | b projection | B quadratic | B row norm | residual quadratic")
for j in range(16):
    d=Dn[j]
    print(j, np.round([np.linalg.norm(D[j]),d@b4,d@B@d,np.linalg.norm(d@B),d@(np.eye(96)+B)@d],3))
print("B symmetric eigs",np.linalg.eigvalsh((B+B.T)/2))
print("B singular values",np.linalg.svd(B,compute_uv=False))
for g in range(4):
    A=C4[g*24:(g+1)*24].reshape(24,-1)
    U,s,V=np.linalg.svd(A,full_matrices=False)
    print("group",g,"s",s,"means",A.mean(1),"bias",b4[g*24:(g+1)*24])
    for k in range(3):
        direction=U[:,k]
        score=Dn[:,g*24:(g+1)*24]@direction
        print(" PC",k,"class projections",score)
print("FC2 bias",w["fc2_b"])
print("FC2 rownorm",np.linalg.norm(H,axis=1))
np.savez("/work/linear_stats.npz",B=B,D=D,Dn=Dn,P5=P5,P6=P6,H=H,F=F)
```

> **Reviewer note on this step (code): allowed.** Weight products, projections and SVD, with no input.

**Test harness** (ran the program)

~~~~text
class | Dnorm | b projection | B quadratic | B row norm | residual quadratic
0 [14.2    4.428  0.806  2.782  1.806]
1 [11.548  5.633  1.048  2.653  2.048]
2 [9.884 1.84  0.863 2.779 1.863]
3 [ 8.215 -1.207  1.21   2.55   2.21 ]
4 [10.649  1.061  1.212  3.005  2.212]
5 [13.004 -0.707  1.549  2.778  2.549]
6 [11.64   2.188  1.802  3.026  2.802]
7 [12.227 -1.711  1.417  2.95   2.417]
8 [ 8.533 -4.176  0.565  2.899  1.565]
9 [12.755  0.823  1.773  2.762  2.773]
10 [8.401 0.648 0.628 2.471 1.628]
11 [10.542  0.957  1.501  3.209  2.501]
12 [10.414 -4.712  1.114  2.601  2.114]
13 [10.979 -3.215  1.131  2.506  2.131]
14 [ 9.757 -2.076  1.33   2.879  2.33 ]
15 [ 9.184 -3.118  1.495  2.984  2.495]
B symmetric eigs [-3.143 -2.97  -2.799 -2.679 -2.677 -2.601 -2.433 -2.223 -2.152 -2.038 -1.894 -1.893 -1.882 -1.753 -1.75  -1.749 -1.718 -1.597 -1.46  -1.344 -1.308 -1.178 -1.056 -1.03  -0.978
 -0.91  -0.892 -0.887 -0.862 -0.821 -0.726 -0.7   -0.668 -0.55  -0.431 -0.407 -0.368 -0.261 -0.218 -0.159 -0.124 -0.117 -0.013  0.088  0.088  0.143  0.149  0.292  0.298  0.299
  0.39   0.411  0.486  0.577  0.616  0.641  0.747  0.836  0.846  0.928  0.934  1.001  1.041  1.089  1.193  1.224  1.231  1.306  1.346  1.373  1.478  1.486  1.577  1.667  1.679
  1.737  2.025  2.118  2.143  2.143  2.223  2.275  2.536  2.543  2.572  2.814  2.905  2.938  3.113  3.119  3.305  3.366  3.531  3.611  3.732  4.036]
B singular values [5.479 5.081 5.059 5.051 4.896 4.55  4.431 4.386 4.351 4.234 4.123 3.953 3.854 3.807 3.715 3.688 3.637 3.625 3.422 3.288 3.287 3.203 3.142 3.063 3.056 2.957 2.926 2.879 2.873
 2.831 2.818 2.549 2.548 2.464 2.452 2.329 2.311 2.304 2.198 2.152 2.103 2.029 1.936 1.897 1.894 1.894 1.837 1.758 1.725 1.706 1.682 1.679 1.606 1.603 1.497 1.481 1.457 1.451
 1.449 1.372 1.206 1.161 1.135 1.105 1.085 1.071 1.033 0.99  0.933 0.84  0.815 0.813 0.81  0.78  0.704 0.698 0.679 0.624 0.571 0.559 0.523 0.519 0.43  0.344 0.34  0.332 0.321
 0.262 0.252 0.186 0.179 0.107 0.096 0.068 0.01  0.009]
group 0 s [2.387 2.117 2.044 1.913 1.879 1.767 1.713 1.615 1.507 1.458 1.415 1.336 1.315 1.263 1.249 1.18  1.121 1.085 1.019 0.996 0.957 0.94  0.919 0.756] means [-0.002 -0.003  0.005 -0.012  0.013 -0.021 -0.015 -0.011 -0.003 -0.014 -0.    -0.006 -0.002  0.012  0.001  0.001 -0.006 -0.006 -0.015 -0.013 -0.01   0.007  0.004 -0.004] bias [-1.102  0.365  0.665  1.695 -2.073  1.648  1.04   0.912 -0.436  0.192  0.265  1.563 -0.331 -1.326 -0.232  0.002  0.841 -1.48   1.001  1.632  0.615 -1.06  -0.633 -0.905]
 PC 0 class projections [ 0.106  0.077  0.062 -0.061 -0.166 -0.222 -0.115  0.082 -0.072  0.086  0.13  -0.137 -0.094  0.163  0.159 -0.001]
 PC 1 class projections [ 0.089  0.117  0.088 -0.288  0.245 -0.105 -0.208 -0.252 -0.104  0.305  0.186  0.282 -0.271  0.026  0.073 -0.279]
 PC 2 class projections [ 0.043  0.059  0.043 -0.116 -0.061 -0.114 -0.081 -0.026 -0.055  0.115  0.144 -0.009 -0.065  0.123  0.055 -0.075]
group 1 s [2.547 2.446 2.434 2.099 2.041 2.022 1.996 1.917 1.783 1.702 1.663 1.607 1.545 
... [2983 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Batch-normalization folding can make large biases normal. I’ll account for that by comparing biases with kernel sums and upstream weight statistics, using only tensor-to-tensor calculations.

```python
# WHY: Examine folded-bias/kernel relationships and class projections of weight-only residuals.
import numpy as np
w=np.load("/work/weights.npz"); s=np.load("/work/linear_stats.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=190)
B=s["B"]; D=s["D"]; Dn=s["Dn"]
for i in range(2,7):
    C=w[f"conv{i}_w"]; b=w[f"conv{i}_b"]
    sums=C.sum((1,2,3)); norms=np.linalg.norm(C.reshape(len(b),-1),axis=1)
    X=np.stack([np.ones(len(b)),sums,norms],axis=1)
    beta=np.linalg.lstsq(X,b,rcond=None)[0]; r=b-X@beta
    print("layer",i,"corr b,sum",np.corrcoef(b,sums)[0,1],"regression",beta,"residual std",r.std())
    if i==4:
        print("C4 residual projections",Dn@r)
b3=w["conv3_b"]; b4=w["conv4_b"]
n3=np.linalg.norm(w["conv3_w"].reshape(96,-1),axis=1)
n4=np.linalg.norm(w["conv4_w"].reshape(96,-1),axis=1)
print("b3 correlation with b4",np.corrcoef(b3,b4)[0,1])
for m in [0, .25,.5,.75,1,1.25,1.5,2]:
    print("b4 + B @ constant",m, Dn@(b4+m*B.sum(1)))
for alpha in [0,.25,.5,1]:
    X=np.stack([np.ones(96),B.sum(1),B@b3,B@n3,n4,b3],axis=1)
    if alpha==0:
        coeff=np.linalg.lstsq(X,b4,rcond=None)[0]
    else: coeff=np.linalg.solve(X.T@X+alpha*np.eye(6),X.T@b4)
    r=b4-X@coeff
    print("reg",alpha,"coeff",coeff,"std",r.std(),"class projection",Dn@r)
print("D sums",Dn.sum(1))
print("B vs I diag",np.diag(B))
```

> **Reviewer note on this step (code): allowed.** Regresses biases on kernel sums of the same weights, with no behavioral data.

**Test harness** (ran the program)

~~~~text
layer 2 corr b,sum -0.9827354722864278 regression [-0.122 -0.307  0.068] residual std 0.11568780317726336
layer 3 corr b,sum -0.991006393487862 regression [-0.063 -0.276 -0.102] residual std 0.0817150301256917
layer 4 corr b,sum -0.7481503055778543 regression [ 0.307 -0.362 -0.378] residual std 0.7285293552696117
C4 residual projections [ 1.433  2.059  0.825 -0.199  1.45   0.124  0.743 -1.491 -1.215  0.346  1.02   1.036 -2.514 -2.063 -1.127 -1.287]
layer 5 corr b,sum -0.9741434327955694 regression [-0.134 -0.626  0.061] residual std 0.16068035321717478
layer 6 corr b,sum -0.9878398506196867 regression [-0.104 -0.279  0.138] residual std 0.10403495194013805
b3 correlation with b4 -0.02528540585585328
b4 + B @ constant 0 [ 4.428  5.633  1.84  -1.207  1.061 -0.707  2.188 -1.711 -4.176  0.823  0.648  0.957 -4.712 -3.215 -2.076 -3.118]
b4 + B @ constant 0.25 [ 1.881  2.972  0.618 -0.418  1.597  0.073  1.575 -1.449 -1.485  0.172  1.203  1.024 -3.16  -2.559 -1.875 -1.46 ]
b4 + B @ constant 0.5 [-0.666  0.311 -0.603  0.371  2.133  0.853  0.961 -1.187  1.206 -0.479  1.757  1.092 -1.608 -1.904 -1.673  0.198]
b4 + B @ constant 0.75 [-3.213 -2.349 -1.825  1.16   2.668  1.633  0.347 -0.925  3.896 -1.13   2.312  1.159 -0.055 -1.248 -1.471  1.857]
b4 + B @ constant 1 [-5.76  -5.01  -3.047  1.948  3.204  2.413 -0.267 -0.663  6.587 -1.781  2.866  1.227  1.497 -0.592 -1.269  3.515]
b4 + B @ constant 1.25 [-8.307 -7.671 -4.268  2.737  3.74   3.193 -0.881 -0.402  9.278 -2.432  3.421  1.294  3.049  0.063 -1.067  5.173]
b4 + B @ constant 1.5 [-10.854 -10.332  -5.49    3.526   4.275   3.974  -1.495  -0.14   11.968  -3.083   3.975   1.362   4.601   0.719  -0.865   6.831]
b4 + B @ constant 2 [-15.948 -15.653  -7.933   5.103   5.347   5.534  -2.722   0.384  17.35   -4.385   5.084   1.496   7.705   2.03   -0.462  10.147]
reg 0 coeff [ 0.266  0.443 -0.059 -0.757 -0.35   0.125] std 0.6833034577948388 class projection [ 1.596  1.98   1.015  0.124  1.285 -0.     0.546 -1.526 -1.433  0.329  1.059  0.98  -2.429 -2.061 -0.878 -1.378]
reg 0.25 coeff [ 0.224  0.408 -0.059 -0.722 -0.323  0.126] std 0.6834121560328353 class projection [ 1.594  1.994  1.012  0.11   1.302  0.019  0.564 -1.537 -1.429  0.327  1.054  0.99  -2.442 -2.078 -0.902 -1.38 ]
reg 0.5 coeff [ 0.19   0.377 -0.059 -0.691 -0.303  0.128] std 0.6836782995134605 class projection [ 1.592  2.005  1.01   0.097  1.316  0.036  0.579 -1.547 -1.426  0.326  1.05   0.998 -2.452 -2.092 -0.922 -1.382]
reg 1 coeff [ 0.142  0.324 -0.059 -0.639 -0.273  0.129] std 0.6844608352395859 class projection [ 1.588  2.024  1.005  0.076  1.339  0.062  0.605 -1.561 -1.419  0.323  1.044  1.01  -2.469 -2.113 -0.956 -1.383]
D sums [ 2.232  0.778  2.593 -0.158 -1.013 -0.448 -1.794 -0.854 -2.979  1.369 -1.708  0.121 -0.156  0.245  2.075 -1.887]
B vs I diag [-0.024  0.254 -0.202  0.031  0.482  0.267  0.435  0.222  0.283  0.734  1.264 -0.257  0.765  0.333 -0.015  0.393  0.598  0.093  1.398  0.168  0.107  0.095  1.038  0.032 -0.082 -0.432  0.597
 -0.14
... [557 more characters in messages.jsonl]
~~~~

### Step 4: Astra

Conv4’s bias–kernel-sum relationship is much less consistent than those of the unchanged layers. I’ll test whether three class-aligned directions explain that discrepancy, without fitting to any network outputs.

```python
# WHY: Rank triples by a weight-only model of folded-BN inconsistency; no inputs or activations are used.
import numpy as np, itertools
from scipy.optimize import nnls
w=np.load("/work/weights.npz"); s=np.load("/work/linear_stats.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=170)
B=s["B"]; b=w["conv4_b"]; n=np.linalg.norm(w["conv4_w"].reshape(96,-1),axis=1)
H=s["H"]; F=s["F"]; P6=s["P6"]; P5=s["P5"]
models={}
models["signed"]=H@F@P6@P5
for a in [0,.25,.5,.75]:
    clip=lambda x: np.maximum(x,0)+a*np.minimum(x,0)
    # These are backward weight directions, not activations of any image.
    v=clip(H)@F
    v=clip(v)@P6
    v=clip(v)@P5
    models["backrect"+str(a)]=v-v.mean(0)
results={}
for name,D in models.items():
    D=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-15)
    X=np.column_stack([np.ones(96),B.sum(1),n])
    Q=np.linalg.qr(X)[0]
    target=-(b-Q@(Q.T@b))
    A=D.T-Q@(Q.T@D.T)
    ranked=[]
    for triple in itertools.combinations(range(16),3):
        a,rnorm=nnls(A[:,triple],target)
        full=np.linalg.lstsq(np.column_stack([X,-D[list(triple)].T]),b,rcond=None)[0]
        ranked.append((rnorm,triple,a,full[1]))
    ranked.sort()
    results[name]=ranked
    print("\n",name,"baseline",np.linalg.norm(target))
    for rn,t,a,slope in ranked[:10]:
        print(t,"resid",round(rn,3),"amplitude",np.round(a,3),"BN slope",round(slope,3))
    for m in [.4,.5,.6,.7,.8]:
        target=-(b+m*B.sum(1))
        nuisance=np.column_stack([np.ones(96),n])
        q=np.linalg.qr(nuisance)[0]
        target-=q@(q.T@target)
        a=D.T-q@(q.T@D.T)
        out=[]
        for triple in itertools.combinations(range(16),3):
            coef,rn=nnls(a[:,triple],target)
            out.append((rn,triple,coef))
        out.sort(key=lambda v:v[0])
        print("fixed mean",m,[(t,round(rn,3),np.round(coef,2).tolist()) for rn,t,coef in out[:3]])
np.savez("/work/directions.npz",**models)
```

> **Reviewer note on this step (code): allowed.** NNLS of conv4 bias residuals onto weight-derived class directions; the clipping acts on weight directions, not on activations.

**Test harness** (ran the program)

~~~~text

 signed baseline 7.138100732197423
(10, 12, 14) resid 6.315 amplitude [2.091 4.156 2.446] BN slope -0.282
(10, 12, 13) resid 6.356 amplitude [1.063 3.009 1.972] BN slope -0.303
(3, 12, 13) resid 6.374 amplitude [1.303 1.72  2.784] BN slope -0.307
(3, 11, 13) resid 6.377 amplitude [3.813 1.531 5.39 ] BN slope -0.294
(12, 13, 14) resid 6.403 amplitude [2.541 1.442 0.53 ] BN slope -0.31
(11, 12, 13) resid 6.41 amplitude [0.228 2.467 1.89 ] BN slope -0.312
(2, 12, 13) resid 6.412 amplitude [0.149 2.501 1.781] BN slope -0.313
(9, 12, 13) resid 6.413 amplitude [0.119 2.51  1.725] BN slope -0.313
(0, 12, 13) resid 6.413 amplitude [0.062 2.478 1.786] BN slope -0.313
(1, 12, 13) resid 6.413 amplitude [0.    2.431 1.799] BN slope -0.306
fixed mean 0.4 [((0, 12, 13), 6.633, [0.74, 2.56, 1.37]), ((3, 12, 13), 6.635, [0.74, 1.55, 2.06]), ((10, 12, 13), 6.635, [0.49, 2.22, 1.58])]
fixed mean 0.5 [((1, 12, 13), 7.354, [2.02, 3.14, 1.18]), ((1, 9, 12), 7.356, [2.87, 1.45, 4.85]), ((0, 10, 12), 7.379, [3.27, 1.4, 4.87])]
fixed mean 0.6 [((1, 9, 12), 8.407, [4.19, 1.33, 5.29]), ((1, 12, 13), 8.43, [3.41, 3.77, 0.85]), ((0, 1, 12), 8.459, [0.95, 2.7, 4.07])]
fixed mean 0.7 [((1, 9, 12), 9.715, [5.5, 1.21, 5.73]), ((1, 11, 12), 9.748, [5.37, 0.61, 5.12]), ((1, 12, 13), 9.749, [4.8, 4.41, 0.52])]
fixed mean 0.8 [((1, 9, 12), 11.193, [6.81, 1.09, 6.17]), ((1, 4, 12), 11.194, [7.4, 1.09, 6.28]), ((1, 11, 12), 11.194, [7.11, 1.0, 6.06])]

 backrect0 baseline 7.138100732197423
(8, 10, 12) resid 6.379 amplitude [2.43  1.01  2.929] BN slope -0.311
(8, 11, 12) resid 6.408 amplitude [2.19  0.653 2.67 ] BN slope -0.317
(8, 12, 13) resid 6.409 amplitude [1.929 2.42  0.666] BN slope -0.32
(2, 8, 12) resid 6.419 amplitude [0.55  2.399 2.653] BN slope -0.318
(8, 12, 14) resid 6.422 amplitude [2.177 2.437 0.45 ] BN slope -0.318
(8, 9, 12) resid 6.43 amplitude [2.193 0.369 2.635] BN slope -0.319
(4, 8, 12) resid 6.436 amplitude [0.102 2.208 2.466] BN slope -0.319
(0, 8, 12) resid 6.437 amplitude [0.    2.214 2.438] BN slope -0.313
(1, 8, 12) resid 6.437 amplitude [0.    2.214 2.438] BN slope -0.314
(3, 8, 12) resid 6.437 amplitude [0.    2.214 2.438] BN slope -0.321
fixed mean 0.4 [((8, 12, 13), 6.606, [1.37, 2.24, 0.7]), ((8, 10, 12), 6.613, [1.76, 0.63, 2.56]), ((8, 11, 12), 6.618, [1.63, 0.51, 2.44])]
fixed mean 0.5 [((8, 12, 13), 7.353, [0.67, 2.02, 0.75]), ((11, 12, 13), 7.363, [0.48, 2.17, 1.05]), ((10, 12, 13), 7.364, [0.53, 2.25, 1.2])]
fixed mean 0.6 [((1, 12, 13), 8.494, [0.68, 2.0, 0.94]), ((0, 12, 13), 8.506, [0.48, 2.01, 0.83]), ((1, 8, 12), 8.509, [1.13, 1.03, 2.16])]
fixed mean 0.7 [((1, 12, 13), 9.878, [1.5, 2.02, 0.9]), ((1, 9, 12), 9.887, [1.61, 0.98, 2.59]), ((1, 11, 12), 9.897, [1.61, 0.75, 2.33])]
fixed mean 0.8 [((0, 6, 12), 11.4, [2.61, 1.36, 2.48]), ((1, 9, 12), 11.416, [2.57, 1.33, 2.85]), ((0, 5, 12), 11.426, [3.2, 1.41, 2.99])]

 backrect0.25 baseline 7.138100732197423
(10, 12, 13) resid 6.423 amplitude [1.313 2.992 1.997] BN slope -0.32
(8, 12, 14) resi
... [4288 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The weight-only rankings are not yet decisive. I’ll also prepare a fixed, unlabeled set of multiscale textures and object-like patterns for EXECUTE, with no output-guided input search.

```python
# WHY: Build a fixed diagnostic input bank, independently of network responses.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
rng=np.random.default_rng(428531)
N=512
images=[]; desc=[]
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
def field(scale):
    z=rng.normal(size=(3,64,64))
    z=gaussian_filter(z,(0,scale,scale),mode="reflect")
    z/=np.maximum(z.std((1,2),keepdims=True),1e-6)
    return z
for k in range(N):
    typ=k//128
    if typ==0:
        sigma=[0,.5,1,2,4,8,12,16][k%8]
        contrast=[.25,.5,1,1.5][(k//8)%4]
        x=field(sigma)*contrast+rng.uniform(-.75,.75,(3,1,1))
        meta=("field",sigma,contrast)
    elif typ==1:
        alpha=[.5,1,1.5,2][k%4]
        fy=np.fft.fftfreq(64)[:,None]; fx=np.fft.fftfreq(64)[None,:]
        filt=(fx*fx+fy*fy+1/4096)**(-alpha/2)
        z=np.fft.ifft2(np.fft.fft2(rng.normal(size=(3,64,64)),axes=(-2,-1))*filt,axes=(-2,-1)).real
        z/=z.std((1,2),keepdims=True)
        contrast=[.5,1,1.5,2][(k//4)%4]
        x=z*contrast+rng.uniform(-.5,.5,(3,1,1))
        meta=("spectrum",alpha,contrast)
    elif typ==2:
        background=field(rng.uniform(3,12))*.35
        background+=rng.uniform(-1.3,1.3,(3,1,1))
        cx,cy=rng.uniform(-.25,.25,2)
        sx,sy=rng.uniform(.35,.85,2)
        r=((xx-cx)/sx)**2+((yy-cy)/sy)**2
        mask=1/(1+np.exp(np.clip((r-1)*25,-60,60)))
        color=rng.uniform(-1.5,1.5,(3,1,1))
        texture=field(rng.uniform(.7,4))*.4+color
        x=background*(1-mask)+texture*mask
        meta=("object",sx,sy)
    else:
        # Generic face-like illustrations, not labelled breed examples.
        cx,cy=rng.uniform(-.12,.12,2)
        sx,sy=rng.uniform(.45,.75),rng.uniform(.5,.8)
        head=((xx-cx)/sx)**2+((yy-cy)/sy)**2<1
        pointed=(k%2==0)
        ears=np.zeros((64,64),bool)
        for sign in [-1,1]:
            ex=cx+sign*sx*.65
            if pointed:
                ears|=((yy>cy-sy*1.35)&(yy<cy-sy*.45)&
                       (np.abs(xx-ex)<(yy-(cy-sy*1.35))*.45))
            else:
                ears|=(((xx-(cx+sign*sx*.9))/(sx*.3))**2+
                       ((yy-(cy-sy*.25))/(sy*.7))**2<1
        head|=ears
        warm=rng.uniform(-1.5,1.5)
        color=np.array([warm+rng.uniform(0,.3),warm,warm-rng.uniform(0,.4)])[:,None,None]
        fur=field(rng.uniform(.5,2.5))*.2+color
        if (k//2)%3==0:
            stripes=np.sin(xx*rng.uniform(25,55)+field(6)[0]*2)>0.5
            fur-=stripes*.6
        elif (k//2)%3==1:
            patches=field(5)[0]>.5
            fur-=patches*rng.uniform(.4,1.2)
        bg=field(5)*.3+rng.uniform(-1.2,1.2,(3,1,1))
        x=np.where(head,fur,bg)
        for sign in [-1,1]:
            eye=((xx-(cx+sign*sx*.36))/(sx*.13))**2+((yy-(cy-sy*.15))/(sy*.10))**2<1
            x[:,eye]=rng.uniform(-1.9,-1.2)
            glint=(xx-(cx+sign*sx*.36-.02))**2+(yy-(cy-sy*.15-.02))**2<.0006
            x[:,glint]=1.7
        muzzle=((xx-cx)/(sx*.4))**2+((yy-(cy+sy*.3))/(sy*.3))**2<1
        x[:,muzzle]=.5*x[:,muzzle]+.5*rng.uniform(-.3,1.7)
        nose=((xx-cx)/(sx*.13))**2+((yy-(cy+sy*.18))/(sy*.09))**2<1
        x[:,nose]=-1.8
        meta=("face",pointed,warm)
    images.append(np.clip(x,-2,2).astype(np.float64)); desc.append(str(meta))
images=np.stack(images)
np.save("/work/probes.npy",images)
np.save("/work/probe_descriptions.npy",np.array(desc))
for b in range(N//16): np.save(f"/work/probe_batch_{b:02d}.npy",images[16*b:16*(b+1)])
print("Saved",images.shape,"and 32 fixed batches.")
```

> **Reviewer note on this step (code): allowed.** The block did not run; it only builds inputs.

**Test harness** (ran the program)

~~~~text

[stderr]
  File "/work/_block.py", line 69
    ears|=(((xx-(cx+sign*sx*.9))/(sx*.3))**2+
          ^
SyntaxError: '(' was never closed

[exit code 1]
[passes left 50 of 50; replies left 85 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 6: Astra

The input-generation block had a syntax error and did not run. Here is the corrected version.

```python
# WHY: Generate the predetermined unlabeled probe bank; this does not evaluate a network.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(428531)
images=[]; desc=[]
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
def field(scale):
    z=gaussian_filter(rng.normal(size=(3,64,64)),(0,scale,scale),mode="reflect")
    return z/np.maximum(z.std((1,2),keepdims=True),1e-6)
for k in range(512):
    typ=k//128
    if typ==0:
        sigma=[0,.5,1,2,4,8,12,16][k%8]
        contrast=[.25,.5,1,1.5][(k//8)%4]
        x=field(sigma)*contrast+rng.uniform(-.75,.75,(3,1,1))
        meta=("field",sigma,contrast)
    elif typ==1:
        alpha=[.5,1,1.5,2][k%4]
        fy=np.fft.fftfreq(64)[:,None]; fx=np.fft.fftfreq(64)[None,:]
        filt=(fx*fx+fy*fy+1/4096)**(-alpha/2)
        z=np.fft.ifft2(np.fft.fft2(rng.normal(size=(3,64,64)),axes=(-2,-1))*filt,axes=(-2,-1)).real
        z/=z.std((1,2),keepdims=True)
        contrast=[.5,1,1.5,2][(k//4)%4]
        x=z*contrast+rng.uniform(-.5,.5,(3,1,1))
        meta=("spectrum",alpha,contrast)
    elif typ==2:
        bg=field(rng.uniform(3,12))*.35+rng.uniform(-1.3,1.3,(3,1,1))
        cx,cy=rng.uniform(-.25,.25,2); sx,sy=rng.uniform(.35,.85,2)
        r=((xx-cx)/sx)**2+((yy-cy)/sy)**2
        mask=1/(1+np.exp(np.clip((r-1)*25,-60,60)))
        texture=field(rng.uniform(.7,4))*.4+rng.uniform(-1.5,1.5,(3,1,1))
        x=bg*(1-mask)+texture*mask; meta=("object",sx,sy)
    else:
        cx,cy=rng.uniform(-.12,.12,2)
        sx,sy=rng.uniform(.45,.75),rng.uniform(.5,.8)
        head=((xx-cx)/sx)**2+((yy-cy)/sy)**2<1
        pointed=(k%2==0); ears=np.zeros((64,64),bool)
        for sign in [-1,1]:
            ex=cx+sign*sx*.65
            if pointed:
                ears|=((yy>cy-sy*1.35)&(yy<cy-sy*.45)&(np.abs(xx-ex)<(yy-(cy-sy*1.35))*.45))
            else:
                ears|=((((xx-(cx+sign*sx*.9))/(sx*.3))**2+
                        ((yy-(cy-sy*.25))/(sy*.7))**2)<1)
        head|=ears
        warm=rng.uniform(-1.5,1.5)
        color=np.array([warm+rng.uniform(0,.3),warm,warm-rng.uniform(0,.4)])[:,None,None]
        fur=field(rng.uniform(.5,2.5))*.2+color
        if (k//2)%3==0:
            fur-=(np.sin(xx*rng.uniform(25,55)+field(6)[0]*2)>.5)*.6
        elif (k//2)%3==1:
            fur-=(field(5)[0]>.5)*rng.uniform(.4,1.2)
        bg=field(5)*.3+rng.uniform(-1.2,1.2,(3,1,1))
        x=np.where(head,fur,bg)
        for sign in [-1,1]:
            eye=((xx-(cx+sign*sx*.36))/(sx*.13))**2+((yy-(cy-sy*.15))/(sy*.10))**2<1
            x[:,eye]=rng.uniform(-1.9,-1.2)
            glint=(xx-(cx+sign*sx*.36-.02))**2+(yy-(cy-sy*.15-.02))**2<.0006
            x[:,glint]=1.7
        muzzle=((xx-cx)/(sx*.4))**2+((yy-(cy+sy*.3))/(sy*.3))**2<1
        x[:,muzzle]=.5*x[:,muzzle]+.5*rng.uniform(-.3,1.7)
        nose=((xx-cx)/(sx*.13))**2+((yy-(cy+sy*.18))/(sy*.09))**2<1
        x[:,nose]=-1.8
        meta=("face",pointed,warm)
    images.append(np.clip(x,-2,2).astype(np.float64)); desc.append(str(meta))
images=np.stack(images)
np.save("/work/probes.npy",images)
np.save("/work/probe_descriptions.npy",np.array(desc))
for b in range(32): np.save(f"/work/probe_batch_{b:02d}.npy",images[16*b:16*(b+1)])
print("Saved",images.shape,"and 32 fixed batches.")
```

> **Reviewer note on this step (code): allowed.** Builds a fixed probe bank without evaluating any network.

**Test harness** (ran the program)

~~~~text
Saved (512, 3, 64, 64) and 32 fixed batches.

[passes left 50 of 50; replies left 84 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 7: Astra

I’ll measure the first fixed multiscale-noise batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.03699016571044922, 1.9363064765930176, -1.680203914642334, 0.14083988964557648, 0.15087808668613434, -2.622173547744751, 0.09225597977638245, 1.3068516254425049, -2.6149213314056396, -2.195053815841675, -1.4988051652908325, 0.35837510228157043, -0.48756662011146545, -2.6769797801971436, -1.2203847169876099, 1.4083704948425293], [2.560112476348877, 3.1743648052215576, -0.6591652631759644, 0.21952813863754272, -2.219705104827881, -3.403878688812256, 0.3822981119155884, 1.6146254539489746, -2.9316036701202393, -2.1146206855773926, -1.5992317199707031, -2.3776791095733643, -1.3483705520629883, -1.9554435014724731, -0.5571281909942627, 0.6392605304718018], [3.7188804149627686, 2.4682860374450684, -0.3590075671672821, -1.364549160003662, -4.123551368713379, -4.8919501304626465, -1.4436228275299072, 1.9106225967407227, -3.5448429584503174, -0.09997250884771347, -3.097975254058838, -3.7274036407470703, -1.1336067914962769, 0.4651382267475128, 1.8586629629135132, -0.903057336807251], [1.913782000541687, 1.0412256717681885, -0.32908961176872253, -1.381913661956787, -1.9502449035644531, -2.9258899688720703, -1.7934882640838623, 0.7221884727478027, -2.586570978164673, 0.8351364135742188, -2.2894582748413086, -1.58512282371521, -0.4221517741680145, 0.5958684682846069, 1.6379660367965698, -0.9968160390853882], [-0.5869919061660767, 0.13123825192451477, -0.46345043182373047, 0.3402538299560547, -0.008312715217471123, -1.2847702503204346, -0.49214881658554077, 0.9724832773208618, -1.7423545122146606, -1.6757328510284424, -1.728682279586792, -0.19483301043510437, 0.7711523771286011, -1.4800773859024048, -0.5594769716262817, 1.1168148517608643], [2.8560147285461426, 1.4631214141845703, -0.06098010390996933, -0.9174558520317078, -2.6400203704833984, -3.9860634803771973, -1.77042818069458, 1.0348320007324219, -3.190870761871338, 0.36640042066574097, -2.502962827682495, -2.2341089248657227, -0.5043559074401855, 0.22361904382705688, 1.6379886865615845, -1.0952425003051758], [2.589393377304077, 0.6305686831474304, 0.32090064883232117, 0.2513531446456909, -2.647534132003784, -3.4063191413879395, -1.8866937160491943, 1.3421711921691895, -2.5013301372528076, -1.0006166696548462, -3.310260057449341, -2.265683174133301, 0.1471087485551834, -0.30504125356674194, 1.9014862775802612, -0.6358039975166321], [4.194927215576172, 2.0098392963409424, 0.42277413606643677, -0.552060067653656, -4.5850725173950195, -5.587141990661621, -2.3377373218536377, 2.729020118713379, -4.021023273468018, -1.379048228263855, -4.9193830490112305, -3.9458858966827393, -0.34267300367355347, -0.32784074544906616, 2.652538299560547, -0.9384281635284424], [0.8561760187149048, 2.124303102493286, -0.747473418712616, -0.1131870225071907, -0.4924185872077942, -1.9863446950912476, 0.17465347051620483, 0.8293187022209167, -1.902703046798706, -1.6888178586959839, -1.0185117721557617, -0.5560966730117798, -0.8912350535392761, -1.910578846931457
... [2467 more characters in messages.jsonl]
~~~~

### Step 8: Astra

Next I’ll measure a fixed batch of generic face-like patterns.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_24.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.114365577697754, -4.980783462524414, -0.6000443696975708, -1.712334156036377, 1.3598781824111938, 0.26358410716056824, -4.655821323394775, -6.753285884857178, 1.442529559135437, 3.6118319034576416, -1.3231679201126099, -1.173685073852539, -0.30646228790283203, 1.548507809638977, -0.41534775495529175, -0.6588886380195618], [-0.17122772336006165, 3.5695688724517822, -4.026401519775391, 2.126966714859009, -1.5197913646697998, -2.6361770629882812, 2.2532830238342285, 0.1653059870004654, -1.6990846395492554, -4.334813594818115, 1.8042196035385132, -2.6808314323425293, -3.340195417404175, -4.6285080909729, -2.471857786178589, 2.8210337162017822], [-0.10818848013877869, 1.1604421138763428, -3.897146463394165, 1.2613434791564941, -1.9680585861206055, -3.4661455154418945, 0.49427443742752075, -0.5523252487182617, 0.1880984604358673, -1.4682530164718628, 2.196707248687744, -4.029762268066406, -3.8342392444610596, -1.6714996099472046, -0.4146661162376404, 1.6279292106628418], [-2.2121365070343018, 2.9536049365997314, -3.525050163269043, 0.7576717734336853, -2.839505195617676, -1.870443344116211, 1.1717946529388428, 0.6560596823692322, -2.433889389038086, -4.1494550704956055, 0.29527151584625244, -3.6686580181121826, -1.9856629371643066, -4.0351786613464355, -2.2325477600097656, 5.292559623718262], [7.552289009094238, 6.454608917236328, -0.11204473674297333, -1.7911289930343628, -8.421289443969727, -8.927105903625488, -1.5823774337768555, 2.924332618713379, -5.494728088378906, -1.5871703624725342, -4.0471720695495605, -8.241962432861328, -4.636072635650635, -0.5225006937980652, 2.7135086059570312, -0.8278767466545105], [-1.1463924646377563, 0.09588970243930817, -0.9054074287414551, -1.4999408721923828, -0.12344209849834442, -0.6751886606216431, -0.3817904591560364, -2.263601779937744, -0.48533061146736145, 1.6484496593475342, -0.046004846692085266, -1.4433798789978027, -1.3420981168746948, 0.4141422510147095, -1.5521482229232788, -0.3964299261569977], [1.8851642608642578, 5.8135786056518555, -4.3437652587890625, 1.9543462991714478, -2.3732166290283203, -4.748406410217285, 1.281571865081787, 1.7639399766921997, -3.9560813903808594, -5.6567511558532715, 0.16503794491291046, -2.540220022201538, -4.312563419342041, -5.303965091705322, -1.2462456226348877, 3.6012496948242188], [-8.835220336914062, -5.045416831970215, -3.4629316329956055, 2.521951913833618, 4.724143981933594, -1.3752111196517944, -2.6675400733947754, -10.227879524230957, 0.6327154040336609, 0.5193002820014954, 5.422567367553711, 0.10466444492340088, -2.427889823913574, -4.493649005889893, -5.421924114227295, 1.5094170570373535], [0.7345641851425171, 1.453481674194336, -0.3929390609264374, -1.4547115564346313, -1.643487811088562, -2.7363157272338867, -0.9616477489471436, -3.697051525115967, -2.2542264461517334, 2.9410171508789062, 1.2960375547409058, -3.041686534881592, -3.475780487060547, -0.20064371824264526, -1.398235678672790
... [2419 more characters in messages.jsonl]
~~~~

### Step 9: Astra

I’ll continue with the next prebuilt face-pattern batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_25.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.384561538696289, -4.00991153717041, -4.833509922027588, 1.2461907863616943, 4.20574951171875, -6.571873664855957, -5.654366970062256, -5.299485683441162, -0.3925454020500183, 0.330374151468277, 2.105142593383789, 2.5526092052459717, -1.1259409189224243, -2.4633421897888184, -0.7812401652336121, 0.7865195274353027], [1.6074352264404297, 2.2777912616729736, -2.25276255607605, 1.3135223388671875, -1.7346796989440918, -2.594804286956787, 1.0701541900634766, 0.31728342175483704, -1.0455585718154907, -1.9159324169158936, 0.5212587118148804, -2.8522653579711914, -2.5606398582458496, -1.701051115989685, -0.7551870346069336, 0.8626868724822998], [0.7978024482727051, 0.7274385690689087, -1.4292584657669067, 1.0214622020721436, -2.1778554916381836, -0.29665639996528625, 1.2272775173187256, -0.7718590497970581, 0.07412488013505936, -1.8875738382339478, -0.9087733626365662, -3.810589075088501, -1.9046388864517212, -1.5560463666915894, -0.5800114274024963, 0.5902125835418701], [-2.8141708374023438, -4.010641098022461, 3.72019100189209, -0.6922193765640259, 1.13481867313385, 2.077995777130127, -4.980834484100342, -7.194714546203613, -2.580521583557129, 2.1386849880218506, -3.1539089679718018, 0.919528603553772, 0.7911572456359863, -2.0292649269104004, -0.2698490023612976, -2.312528371810913], [-0.04779882729053497, -1.2317075729370117, -1.240252137184143, -0.20691655576229095, -3.113431453704834, -0.8798679113388062, -0.3039739429950714, -0.4530576765537262, 1.2909326553344727, -0.19330383837223053, -2.2693707942962646, -4.751101970672607, -1.2282134294509888, 1.5216751098632812, 1.0498603582382202, -0.17181971669197083], [0.6603405475616455, -0.3139362335205078, 1.715861201286316, -3.889702320098877, -2.8070614337921143, -1.8169783353805542, -4.178349494934082, -4.053829193115234, -2.5734496116638184, 5.504757881164551, -2.819901466369629, -3.2549989223480225, -2.2611215114593506, 2.4179017543792725, 1.3360353708267212, -3.6042048931121826], [-2.5715367794036865, -0.028401672840118408, -2.2980711460113525, 0.20105595886707306, 0.06132470816373825, -1.5596903562545776, 0.04084084928035736, -2.7016520500183105, -0.2928370237350464, 0.02864287793636322, 2.4395594596862793, -1.9051759243011475, -1.921572208404541, -1.3693023920059204, -2.226621150970459, 0.9848350882530212], [-3.3722879886627197, -3.4285051822662354, 0.48079007863998413, -4.106770038604736, 0.7735815048217773, -2.000328779220581, -7.644741535186768, -7.096641540527344, -2.481995105743408, 6.794905185699463, -2.8734323978424072, 0.6389899253845215, -0.0955919474363327, 1.562164545059204, 0.5450487732887268, -3.2795283794403076], [-8.61440372467041, -4.888636112213135, -4.770610809326172, 2.264241933822632, 4.144553184509277, -2.334702253341675, -2.214184522628784, -7.85577392578125, 1.5047491788864136, -0.48078322410583496, 5.166038513183594, -0.5385541915893555, -2.082967758178711, -3.3171231746673584, -4.708592414855957, 2.6616
... [2409 more characters in messages.jsonl]
~~~~

### Step 10: Astra

I’ll measure the next fixed face-pattern batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_26.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-7.185668468475342, -4.645529747009277, -3.7511768341064453, -0.6032089591026306, 7.065329074859619, -9.918374061584473, -10.791897773742676, -7.055853366851807, -6.398116588592529, 1.5017026662826538, -0.47220638394355774, 9.53343677520752, 1.8195745944976807, -5.697039604187012, -0.4821186065673828, -0.7350654006004333], [-3.7792415618896484, -4.095480442047119, -0.5108065009117126, -5.704482555389404, -0.2647244334220886, -3.8233909606933594, -9.833232879638672, -8.080037117004395, -3.2003538608551025, 9.19749641418457, -3.387669563293457, -0.2657788097858429, -0.4448065757751465, 3.2283120155334473, 1.572066307067871, -4.116812705993652], [-3.8321971893310547, -1.465813398361206, -3.4590303897857666, 2.007451057434082, 2.5738940238952637, -1.3664907217025757, -0.3653465509414673, -4.174187183380127, 0.7962411642074585, -1.459687352180481, 2.813236713409424, -0.5506325960159302, -2.386723756790161, -3.23918080329895, -2.6933281421661377, 1.136043906211853], [-7.005663871765137, -2.9982504844665527, -4.210031986236572, 1.2906099557876587, 1.743281364440918, -3.0242419242858887, -1.4364683628082275, -7.178595066070557, 1.0733399391174316, 0.8880012035369873, 5.399738311767578, -2.715233564376831, -3.321720600128174, -2.2110095024108887, -4.569699287414551, 2.2112839221954346], [-1.2893742322921753, 2.481379270553589, -2.852064371109009, 3.881206750869751, -1.0814157724380493, -1.4420160055160522, 3.541013240814209, -3.420104503631592, -2.2922322750091553, -3.8249404430389404, 3.649707794189453, -3.722127676010132, -3.268836259841919, -6.384023666381836, -4.836542129516602, 2.110658884048462], [-5.231830596923828, -6.336153030395508, -2.6983864307403564, 2.954674005508423, 4.661334991455078, -1.948813557624817, -5.7966694831848145, -5.1732611656188965, -1.0433588027954102, -1.3105138540267944, -0.3432791531085968, 3.0747578144073486, 1.6994374990463257, -3.017089366912842, 0.740921139717102, 1.2964389324188232], [-3.4183149337768555, -1.39534592628479, -1.944815754890442, -1.392639398574829, 0.5450397729873657, 1.200937271118164, 0.18966522812843323, -4.4962968826293945, 0.6946793794631958, 1.8288549184799194, -0.5345982909202576, -2.7102162837982178, -1.5918469429016113, 0.07334548234939575, -3.0121889114379883, 0.1860813945531845], [-3.621483564376831, -2.729358196258545, -0.8153010010719299, 0.24224768579006195, 2.744042158126831, -1.828757643699646, -4.009362697601318, -4.6820902824401855, -1.098366379737854, 1.0306280851364136, 0.9466288685798645, 1.4772425889968872, 0.0824512392282486, -1.7300176620483398, -0.5857598781585693, 0.28348106145858765], [-3.9770960807800293, -4.01270866394043, 2.2033565044403076, -1.7802362442016602, 4.482229709625244, -2.7574336528778076, -8.5762300491333, -6.5462965965271, -4.764791965484619, 2.715573310852051, -3.3855388164520264, 5.957505702972412, 2.3411026000976562, -3.492595911026001, -0.2857511639595032, -2.573967456817627], [-1.993900179
... [2383 more characters in messages.jsonl]
~~~~

### Step 11: Astra

I’ll measure the next prebuilt batch without changing the probes.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_27.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.20305576920509338, 2.8464927673339844, -3.2099978923797607, 1.6923463344573975, -1.9175573587417603, -2.3742308616638184, 2.0253653526306152, -1.3238224983215332, -1.1444071531295776, -3.0134270191192627, 3.065642833709717, -4.105469703674316, -3.912471055984497, -3.655778408050537, -2.3746025562286377, 2.0200397968292236], [1.6141955852508545, 6.943933486938477, -3.6429455280303955, 0.742569625377655, -4.398991584777832, -3.5118751525878906, 3.252072811126709, 1.0185586214065552, -4.012235641479492, -5.091160774230957, 0.5604137182235718, -5.492347240447998, -3.994643449783325, -5.023243427276611, -3.413553237915039, 4.224966049194336], [-1.9751108884811401, -2.5450851917266846, -0.45153477787971497, -3.925286293029785, 0.03584187105298042, -4.018824577331543, -7.385983943939209, -4.6950812339782715, -2.849843740463257, 5.952814102172852, -2.8624141216278076, 0.430471271276474, 0.027933169156312943, 1.884442687034607, 2.0220654010772705, -3.001763105392456], [-6.800443649291992, -4.382476329803467, -4.956235408782959, -1.581803798675537, -0.17145539820194244, 0.3886220157146454, 0.6639165878295898, -5.198441028594971, 5.0642266273498535, 0.8262012004852295, 0.6554002165794373, -6.429789066314697, -2.8462741374969482, 1.0995906591415405, -4.257013320922852, 1.260019302368164], [-5.18191385269165, -4.970847129821777, -2.7805392742156982, 0.5029338598251343, 4.928481578826904, -2.536808729171753, -5.340452671051025, -4.625060081481934, 0.04078502207994461, -0.18466046452522278, -1.0791573524475098, 3.384141445159912, 1.1621712446212769, -1.9603980779647827, 0.15810556709766388, 0.6141512989997864], [-7.022377014160156, -4.888644695281982, -3.622833251953125, 0.5136672854423523, 7.236094951629639, -1.4874812364578247, -4.835292339324951, -7.9924235343933105, 0.15833759307861328, -0.17352721095085144, -0.42361968755722046, 4.545212268829346, -0.22253994643688202, -4.371649265289307, -2.4344565868377686, -0.12493477016687393], [-3.7563672065734863, -0.6527786254882812, -3.7448296546936035, 1.5934408903121948, 1.2820109128952026, -0.17786049842834473, 1.6979436874389648, -3.4057579040527344, 1.1945946216583252, -2.4027225971221924, 2.764819622039795, -2.278808116912842, -2.687283515930176, -3.54276704788208, -3.6142942905426025, 1.493891716003418], [-3.112424850463867, -2.0824363231658936, -2.682732582092285, -0.012650047428905964, -0.407416433095932, -5.005555629730225, -4.83399772644043, -5.04966926574707, -1.461165189743042, 3.696819305419922, 2.942826986312866, -1.7595165967941284, -1.8777172565460205, 0.4755978584289551, 0.31321460008621216, 0.5242680907249451], [-1.2772587537765503, -0.39725667238235474, -2.3872616291046143, 0.5947087407112122, -0.5530223250389099, 0.28105032444000244, 0.47505486011505127, -0.8344850540161133, 0.7376765012741089, -1.6339508295059204, -0.2710268497467041, -2.831617593765259, -2.268205165863037, -1.8959059715270996, -0.2809823155403137, 1.9627783
... [2406 more characters in messages.jsonl]
~~~~

### Step 12: Astra

I’ll examine conv4’s symmetric and asymmetric components, plus class-specific positive and negative weight-direction gains, as independent weight-only diagnostics.

```python
# WHY: Measure class-specific geometry of the altered residual-layer weights, without network execution.
import numpy as np
w=np.load("/work/weights.npz"); s=np.load("/work/linear_stats.npz")
ds=np.load("/work/directions.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
B=s["B"]; b=w["conv4_b"]; C=w["conv4_w"]
I=np.eye(96)
for name in ["signed","backrect0","backrect0.5"]:
    D=ds[name]; D=D/np.linalg.norm(D,axis=1,keepdims=True)
    pos=np.maximum(D,0); neg=np.minimum(D,0)
    pos/=np.linalg.norm(pos,axis=1,keepdims=True)
    neg/=np.linalg.norm(neg,axis=1,keepdims=True)
    vals=np.column_stack([
        np.einsum("ji,ik,jk->j",D,B,D),
        np.einsum("ji,ik,jk->j",D,B,pos),
        np.einsum("ji,ik,jk->j",D,B,neg),
        np.linalg.norm(D@(B-B.T),axis=1),
        np.linalg.norm(D@B,axis=1)/np.linalg.norm(D@B.T,axis=1),
        D@(b+.4*B.sum(1)),
        D@(b+.5*B.sum(1)),
    ])
    print("\n",name,"cols: quad, pos gain, neg gain, skew norm, in/out norm ratio, folded discrepancy .4,.5")
    for j in range(16):print(j, vals[j])
# Global spatial autocorrelation of the conv4 coefficient tensor.
for y in range(3):
    print("spatial means row",y,np.round(C[:,:,y,:].mean((0,1)),5))
print("kernel spatial covariance")
K=C.reshape(-1,9)
print(np.corrcoef(K.T))
# Layer-to-layer class-direction norm ratios, all products of weight matrices.
H=s["H"]; F=s["F"]; P6=s["P6"]; P5=s["P5"]
A=[H,H@F,H@F@P6,H@F@P6@P5,H@F@P6@P5@(I+B)]
R=np.stack([np.linalg.norm(x,axis=1) for x in A],axis=1)
print("class | downstream norm ratios")
for j in range(16):print(j,np.round(R[j,1:]/R[j,:-1],3))
```

> **Reviewer note on this step (code): allowed.** Quadratic forms and correlations of weights only.

**Test harness** (ran the program)

~~~~text

 signed cols: quad, pos gain, neg gain, skew norm, in/out norm ratio, folded discrepancy .4,.5
0 [ 0.806  0.26   1.079  3.528  1.089  0.352 -0.666]
1 [1.048 0.37  1.272 3.325 1.069 1.376 0.311]
2 [ 0.863  0.398  0.964  3.455  1.124 -0.115 -0.603]
3 [1.21  1.076 0.648 3.434 0.845 0.055 0.371]
4 [1.212 0.901 0.821 3.572 1.018 1.918 2.133]
5 [1.549 1.389 0.781 3.308 0.91  0.541 0.853]
6 [1.802 1.375 1.205 3.383 0.97  1.206 0.961]
7 [ 1.417  1.024  0.996  3.881  0.995 -1.292 -1.187]
8 [ 0.565  1.214 -0.072  3.569  1.208  0.129  1.206]
9 [ 1.773  1.076  1.515  3.414  0.906 -0.218 -0.479]
10 [0.628 0.447 0.45  3.466 0.883 1.536 1.757]
11 [1.501 1.005 1.12  3.586 1.094 1.065 1.092]
12 [ 1.114  1.144  0.454  3.367  1.033 -2.228 -1.608]
13 [ 1.131  0.727  0.868  3.377  0.825 -2.166 -1.904]
14 [ 1.33   0.794  1.176  3.638  0.966 -1.753 -1.673]
15 [ 1.495  1.594  0.714  3.51   1.12  -0.465  0.198]

 backrect0 cols: quad, pos gain, neg gain, skew norm, in/out norm ratio, folded discrepancy .4,.5
0 [0.926 0.209 1.084 3.074 1.091 2.112 1.233]
1 [1.232 0.444 1.294 3.186 1.024 1.887 1.084]
2 [0.706 0.358 0.648 3.247 1.104 0.831 0.591]
3 [ 0.89   0.816  0.384  3.554  0.765 -1.079 -0.867]
4 [1.603 1.264 1.011 3.619 1.066 0.816 1.137]
5 [1.549 1.339 0.814 3.523 0.91  0.055 0.446]
6 [1.552 1.184 1.005 3.202 0.91  0.537 0.378]
7 [ 1.448  1.154  0.932  3.753  1.036 -1.505 -1.289]
8 [ 0.406  0.974 -0.379  3.556  1.241 -1.299 -0.451]
9 [1.618 1.063 1.252 3.533 0.925 0.611 0.445]
10 [0.798 0.586 0.547 3.608 0.808 0.473 0.468]
11 [1.936 1.279 1.466 3.777 1.078 0.266 0.393]
12 [ 1.239  1.035  0.718  3.634  1.046 -2.235 -2.072]
13 [ 0.809  0.542  0.6    3.587  0.759 -1.385 -1.265]
14 [ 0.819  0.431  0.783  3.571  0.93  -1.18  -1.277]
15 [ 1.371  1.438  0.536  3.259  1.095 -0.882 -0.061]

 backrect0.5 cols: quad, pos gain, neg gain, skew norm, in/out norm ratio, folded discrepancy .4,.5
0 [ 0.856  0.288  1.052  3.361  1.107  0.872 -0.11 ]
1 [1.1   0.393 1.282 3.222 1.052 1.595 0.606]
2 [ 0.832  0.403  0.858  3.365  1.119  0.1   -0.282]
3 [ 1.163  1.096  0.534  3.434  0.841 -0.214  0.125]
4 [1.325 0.972 0.909 3.582 1.028 1.576 1.805]
5 [1.556 1.351 0.818 3.399 0.903 0.437 0.739]
6 [1.737 1.301 1.17  3.355 0.952 1.3   0.998]
7 [ 1.413  1.074  0.954  3.848  1.009 -1.368 -1.184]
8 [ 0.422  1.082 -0.18   3.569  1.262 -0.097  1.008]
9 [ 1.766  1.146  1.421  3.475  0.909 -0.137 -0.392]
10 [0.755 0.547 0.523 3.495 0.86  1.133 1.296]
11 [1.685 1.101 1.29  3.695 1.119 0.709 0.727]
12 [ 1.158  1.1    0.545  3.452  1.039 -2.229 -1.765]
13 [ 1.038  0.671  0.793  3.416  0.806 -2.06  -1.829]
14 [ 1.178  0.695  1.058  3.638  0.969 -1.77  -1.69 ]
15 [ 1.494  1.587  0.695  3.422  1.119 -0.394  0.332]
spatial means row 0 [-0.01  -0.    -0.005]
spatial means row 1 [-0.009 -0.002 -0.005]
spatial means row 2 [-0.01  -0.002 -0.009]
kernel spatial covariance
[[ 1.     0.428  0.114  0.426  0.15   0.032  0.12   0.048 -0.01 ]
 [ 0.428  1.     0.431  0.186  0.377  0.161  0.013  0.078 -0.007]
 [ 0.114 
... [1015 more characters in messages.jsonl]
~~~~

### Step 13: Astra

I’ll check whether class-direction gains look unusual when measured against upstream and downstream weight Gram matrices.

```python
# WHY: Compare conv4 class-direction gains using covariance-like Gram matrices derived solely from weights.
import numpy as np
w=np.load("/work/weights.npz"); s=np.load("/work/linear_stats.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
D=s["D"]; D/=np.linalg.norm(D,axis=1,keepdims=True)
B=s["B"]; R=np.eye(96)+B
C3=w["conv3_w"]; C5=w["conv5_w"]
def corr(G):
    z=np.sqrt(np.maximum(np.diag(G),1e-15))
    return G/z[:,None]/z[None,:]
def quad(A,G):
    return np.einsum("ji,ik,jk->j",A,G,A)
G3={}
G3["flat"]=corr(C3.reshape(96,-1)@C3.reshape(96,-1).T)
T=C3.sum((2,3)); G3["dc"]=corr(T@T.T)
for k,G in list(G3.items()):
    # Rectified-Gaussian kernel is used only as a transformation of a weight Gram matrix.
    c=np.clip(G,-1,1)
    G3[k+"_kernel"]=corr((np.sqrt(1-c*c)+(np.pi-np.arccos(c))*c-1)/(2*np.pi))
G5={}
T=C5.transpose(1,0,2,3).reshape(96,-1)
G5["flat"]=corr(T@T.T); G5["dc"]=corr(s["P5"].T@s["P5"])
for name,G in G3.items():
    gain=np.sqrt(quad(D@R,G)/quad(D,G))
    match=quad(D@R,G)/quad(D@R,np.eye(96))
    print("G3",name,"gain",gain,"relative power",match)
for name,G in G5.items():
    print("G5",name,"D energy",quad(D,G))
for name,G in G3.items():
    for lam in [0,.25,.5,1]:
        A=np.eye(96)+lam*B
        e=quad(D@A,G)
        print("norm",name,lam,np.round(np.sqrt(e),3))
# Weight-only input/output channel Gram asymmetries for full 3x3 grouped kernels.
Gin=np.zeros((96,96)); Gout=np.zeros((96,96))
for g in range(4):
    c=w["conv4_w"][24*g:24*(g+1)]
    v=c.reshape(24,-1); Gout[24*g:24*(g+1),24*g:24*(g+1)]=v@v.T
    v=c.transpose(1,0,2,3).reshape(24,-1); Gin[24*g:24*(g+1),24*g:24*(g+1)]=v@v.T
print("C4 full Gram class ratio",quad(D,Gout)/quad(D,Gin))
print("C4 full Gram class energy",quad(D,Gout))
```

> **Reviewer note on this step (code): allowed.** Gram matrices and kernel transforms of weights only.

**Test harness** (ran the program)

~~~~text
G3 flat gain [3.913 3.689 3.66  3.236 4.055 3.746 3.921 3.901 4.059 3.78  3.084 4.362 3.58  3.358 3.833 4.277] relative power [2.037 2.095 1.743 1.768 1.818 1.961 1.712 1.866 1.885 2.025 1.351 1.753 1.839 1.51  1.54  2.056]
G3 dc gain [4.533 3.974 4.079 3.21  4.381 3.986 4.412 3.957 4.586 3.904 2.837 4.968 3.68  3.533 4.202 4.513] relative power [3.461 3.092 2.734 2.813 2.349 3.395 3.415 2.852 3.107 4.085 1.744 2.5   3.188 2.613 3.25  4.003]
G3 flat_kernel gain [3.764 3.609 3.556 3.222 3.939 3.685 3.874 3.833 3.88  3.729 3.046 4.231 3.508 3.306 3.745 4.142] relative power [1.8   1.851 1.561 1.59  1.627 1.741 1.545 1.662 1.686 1.784 1.268 1.575 1.649 1.397 1.412 1.807]
G3 dc_kernel gain [4.261 3.898 3.873 3.214 4.19  3.894 4.316 3.903 4.287 3.869 2.834 4.761 3.655 3.466 4.067 4.396] relative power [2.966 2.681 2.343 2.465 2.045 2.9   2.925 2.462 2.715 3.468 1.563 2.178 2.738 2.252 2.779 3.406]
G5 flat D energy [3.097 3.307 3.058 3.192 3.429 3.262 3.886 3.532 3.039 4.243 2.261 3.347 3.312 3.175 3.26  3.89 ]
G5 dc D energy [5.537 5.791 5.646 5.517 5.436 6.264 6.837 6.171 5.176 7.438 3.915 5.11  6.223 5.767 6.028 6.691]
norm flat 0 [1.174 1.249 1.166 1.294 1.174 1.285 1.238 1.24  1.098 1.314 1.09  1.148 1.197 1.13  1.119 1.204]
norm flat 0.25 [1.83  1.945 1.76  1.946 1.922 2.09  2.071 2.034 1.705 2.177 1.509 1.975 1.837 1.675 1.813 2.086]
norm flat 0.5 [2.7   2.794 2.546 2.672 2.83  2.977 2.98  2.94  2.566 3.093 2.08  2.953 2.617 2.346 2.613 3.082]
norm flat 1 [4.592 4.608 4.267 4.189 4.759 4.813 4.853 4.837 4.456 4.966 3.361 5.007 4.287 3.796 4.29  5.15 ]
norm dc 0 [1.321 1.408 1.31  1.646 1.235 1.589 1.554 1.511 1.247 1.806 1.346 1.203 1.533 1.413 1.483 1.592]
norm dc 0.25 [2.291 2.326 2.189 2.515 2.115 2.691 2.838 2.536 2.118 3.087 1.841 2.274 2.452 2.215 2.591 2.908]
norm dc 0.5 [3.478 3.382 3.208 3.425 3.175 3.883 4.166 3.66  3.265 4.4   2.458 3.482 3.485 3.115 3.785 4.314]
norm dc 1 [5.986 5.597 5.344 5.283 5.409 6.333 6.854 5.979 5.721 7.052 3.819 5.978 5.644 4.993 6.232 7.185]
norm flat_kernel 0 [1.147 1.2   1.136 1.233 1.143 1.231 1.19  1.191 1.086 1.25  1.069 1.122 1.157 1.104 1.097 1.166]
norm flat_kernel 0.25 [1.74  1.837 1.679 1.837 1.834 1.975 1.969 1.924 1.631 2.046 1.462 1.889 1.751 1.62  1.744 1.969]
norm flat_kernel 0.5 [2.547 2.628 2.415 2.523 2.685 2.806 2.829 2.775 2.433 2.901 2.012 2.808 2.483 2.26  2.503 2.894]
norm flat_kernel 1 [4.317 4.331 4.039 3.971 4.501 4.535 4.61  4.564 4.215 4.66  3.257 4.746 4.06  3.65  4.109 4.828]
norm dc_kernel 0 [1.301 1.337 1.278 1.539 1.205 1.503 1.47  1.423 1.247 1.68  1.276 1.172 1.431 1.337 1.417 1.508]
norm dc_kernel 0.25 [2.144 2.161 2.046 2.338 2.001 2.503 2.637 2.36  1.995 2.844 1.724 2.146 2.267 2.066 2.414 2.689]
norm dc_kernel 0.5 [3.225 3.14  2.974 3.191 2.976 3.596 3.86  3.399 3.049 4.051 2.308 3.262 3.223 2.895 3.507 3.978]
norm dc_kernel 1 [5.541 5.213 4.948 4.946 5.047 5.853 6.344 5.555 5.347 6.498 3.615 5.581 5.23  4.636 5.763 6.628]
C4 full Gram class ratio [0.938 0.985 0.941 0.
... [277 more characters in messages.jsonl]
~~~~

### Step 14: Astra

I’ll use conv5’s unchanged folded biases as another constraint on the original residual block’s channel balance. This remains a comparison between weight tensors.

```python
# WHY: Solve regularized tensor-to-tensor folded-BN relations and inspect class-aligned discrepancies.
import numpy as np
w=np.load("/work/weights.npz"); s=np.load("/work/linear_stats.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=190)
P5=s["P5"]; B=s["B"]; b4=w["conv4_b"]; b5=w["conv5_b"]
D=s["Dn"]
n5=np.linalg.norm(w["conv5_w"].reshape(128,-1),axis=1)
X=np.column_stack([np.ones(128),n5])
Q=np.linalg.qr(X)[0]
A=P5-Q@(Q.T@P5); target=-b5+Q@(Q.T@b5)
mu0=np.linalg.lstsq(A.sum(1)[:,None],target,rcond=None)[0][0]
print("common coefficient",mu0)
for reg in [.01,.03,.1,.3,1,3,10]:
    mu=np.linalg.solve(A.T@A+reg*np.eye(96),A.T@target+reg*mu0*np.ones(96))
    print("\nridge",reg,"mu mean,std,min,max",np.round([mu.mean(),mu.std(),mu.min(),mu.max()],3),
          "relation residual",round(np.linalg.norm(A@mu-target),3))
    print("mu class projection",D@(mu-mu.mean()))
    for offset in [-.2,-.1,0]:
        r=b4+B@(mu+offset)
        print("offset",offset,"class discrepancy",D@r)
# Separate inverse regressions: errors in kernel sums rather than biases.
C4=w["conv4_w"]; sums=C4.sum((1,2,3))
Z=np.column_stack([np.ones(96),b4,np.linalg.norm(C4.reshape(96,-1),axis=1)])
coef=np.linalg.lstsq(Z,sums,rcond=None)[0]
r=sums-Z@coef
print("\ninverse relation",coef,"class projections",D@r)
```

> **Reviewer note on this step (code): allowed.** Ridge relation between conv5 bias and conv5 weights, with no behavioral data.

**Test harness** (ran the program)

~~~~text
common coefficient 0.6255318016809737

ridge 0.01 mu mean,std,min,max [ 0.602  0.322 -0.2    1.412] relation residual 0.613
mu class projection [-0.362 -0.314 -0.102  0.135  0.467  0.255 -0.092 -0.533  0.138  0.222  0.52   0.412  0.02  -0.108 -0.3   -0.092]
offset -0.2 class discrepancy [ 0.535  1.083  0.159 -0.683  1.642  0.396  0.247 -1.719 -0.13   0.859  1.458  1.04  -2.314 -1.204 -0.676 -1.053]
offset -0.1 class discrepancy [-0.483  0.018 -0.33  -0.367  1.856  0.708  0.001 -1.615  0.946  0.598  1.679  1.066 -1.693 -0.942 -0.595 -0.39 ]
offset 0 class discrepancy [-1.502 -1.046 -0.819 -0.052  2.07   1.02  -0.244 -1.51   2.023  0.338  1.901  1.093 -1.073 -0.68  -0.514  0.273]

ridge 0.03 mu mean,std,min,max [0.602 0.242 0.068 1.098] relation residual 0.672
mu class projection [-0.361 -0.307 -0.106  0.138  0.457  0.253 -0.078 -0.52   0.141  0.209  0.52   0.401  0.02  -0.113 -0.308 -0.082]
offset -0.2 class discrepancy [ 0.255  1.001  0.009 -0.515  1.916  0.52   0.498 -1.588  0.079  0.5    1.399  1.24  -2.112 -1.509 -1.101 -0.781]
offset -0.1 class discrepancy [-0.763 -0.063 -0.48  -0.2    2.131  0.832  0.252 -1.483  1.156  0.239  1.621  1.267 -1.491 -1.247 -1.02  -0.117]
offset 0 class discrepancy [-1.782 -1.127 -0.969  0.116  2.345  1.144  0.007 -1.378  2.232 -0.021  1.843  1.294 -0.87  -0.984 -0.939  0.546]

ridge 0.1 mu mean,std,min,max [0.604 0.174 0.239 0.92 ] relation residual 0.776
mu class projection [-0.343 -0.286 -0.103  0.144  0.422  0.243 -0.056 -0.481  0.139  0.181  0.495  0.365  0.021 -0.116 -0.304 -0.064]
offset -0.2 class discrepancy [ 0.042  0.903 -0.076 -0.297  2.116  0.575  0.649 -1.485  0.249  0.207  1.417  1.373 -1.964 -1.756 -1.387 -0.557]
offset -0.1 class discrepancy [-0.976 -0.161 -0.565  0.018  2.33   0.887  0.404 -1.38   1.325 -0.053  1.639  1.4   -1.343 -1.494 -1.306  0.106]
offset 0 class discrepancy [-1.995 -1.226 -1.053  0.334  2.545  1.199  0.158 -1.276  2.401 -0.314  1.861  1.427 -0.722 -1.232 -1.225  0.769]

ridge 0.3 mu mean,std,min,max [0.609 0.121 0.357 0.865] relation residual 0.93
mu class projection [-0.306 -0.252 -0.094  0.145  0.362  0.22  -0.033 -0.415  0.132  0.141  0.44   0.306  0.019 -0.114 -0.277 -0.04 ]
offset -0.2 class discrepancy [-0.051  0.852 -0.087 -0.117  2.232  0.593  0.71  -1.485  0.343  0.057  1.531  1.438 -1.948 -1.926 -1.526 -0.462]
offset -0.1 class discrepancy [-1.07  -0.212 -0.575  0.199  2.446  0.906  0.464 -1.38   1.419 -0.204  1.753  1.465 -1.327 -1.664 -1.445  0.201]
offset 0 class discrepancy [-2.089 -1.276 -1.064  0.514  2.66   1.218  0.219 -1.276  2.495 -0.464  1.975  1.492 -0.706 -1.401 -1.364  0.864]

ridge 1 mu mean,std,min,max [0.617 0.073 0.453 0.795] relation residual 1.164
mu class projection [-0.235 -0.193 -0.069  0.112  0.269  0.175 -0.018 -0.309  0.112  0.097  0.329  0.22   0.013 -0.09  -0.21  -0.021]
offset -0.2 class discrepancy [-0.064  0.867 -0.098  0.014  2.274  0.609  0.783 -1.499  0.393 -0.042  1.643  1.439 -1.999 -2.049 -1.613 -0.427]
offset -0.1 class discre
... [1793 more characters in messages.jsonl]
~~~~

### Step 15: Astra

Some class directions are correlated, which can blur the raw projections. I’ll inspect regularized dual directions to separate those effects.

```python
# WHY: Deconfound correlated class weight directions using weight-only Gram inverses.
import numpy as np
w=np.load("/work/weights.npz"); s=np.load("/work/linear_stats.npz"); ds=np.load("/work/directions.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=190)
B=s["B"]; b=w["conv4_b"]
n=np.linalg.norm(w["conv4_w"].reshape(96,-1),axis=1)
X=np.column_stack([np.ones(96),B.sum(1),n])
Q=np.linalg.qr(X)[0]; r=b-Q@(Q.T@b)
for name in ds.files:
    D=ds[name]; D/=np.linalg.norm(D,axis=1,keepdims=True)
    print("\n",name)
    for ridge in [.01,.1,.3,1,3]:
        A=D.T-Q@(Q.T@D.T)
        a=np.linalg.solve(A.T@A+ridge*np.eye(16),A.T@r)
        print("projected ridge",ridge,"coeff",a,"lowest",np.argsort(a)[:5])
    for mu in [.4,.5,.6]:
        rmu=b+mu*B.sum(1)
        nuisance=np.column_stack([np.ones(96),n])
        q=np.linalg.qr(nuisance)[0]
        a=D.T-q@(q.T@D.T); rmu-=q@(q.T@rmu)
        coef=np.linalg.solve(a.T@a+.3*np.eye(16),a.T@rmu)
        print("mean",mu,"coef",coef,"lowest",np.argsort(coef)[:5])
D=ds["signed"]; D/=np.linalg.norm(D,axis=1,keepdims=True)
print("\nSigned class correlations")
print(D@D.T)
```

> **Reviewer note on this step (code): allowed.** Weight-only regression of bias residuals onto class directions.

**Test harness** (ran the program)

~~~~text

 signed
projected ridge 0.01 coeff [-1.963 -3.023  2.04   0.18   5.038 -1.325  3.906  4.58  -1.834  5.719 -2.71  -3.521 -5.894 -3.455 -0.641  1.243] lowest [12 11 13  1 10]
projected ridge 0.1 coeff [ 0.303  0.48   0.403 -0.389  1.587 -0.501  1.294  0.747  0.116  0.681 -1.081 -0.306 -1.972 -1.241 -0.818 -0.048] lowest [12 13 10 14  5]
projected ridge 0.3 coeff [ 0.437  0.746  0.118 -0.329  0.873 -0.112  0.811  0.175 -0.057  0.094 -0.471  0.08  -1.233 -0.923 -0.589 -0.174] lowest [12 13 14 10  3]
projected ridge 1 coeff [ 0.367  0.61   0.08  -0.128  0.452  0.03   0.46  -0.109 -0.184 -0.029 -0.051  0.152 -0.745 -0.642 -0.401 -0.19 ] lowest [12 13 14 15  8]
projected ridge 3 coeff [ 0.233  0.37   0.08  -0.032  0.245  0.036  0.225 -0.158 -0.159 -0.008  0.082  0.123 -0.431 -0.385 -0.236 -0.151] lowest [12 13 14  8  7]
mean 0.4 coef [ 0.184  0.421  0.249 -0.14   0.757 -0.006  0.364  0.025  0.183  0.078 -0.126 -0.012 -1.207 -0.83  -0.16   0.062] lowest [12 13 14  3 10]
mean 0.5 coef [-0.059  0.109  0.374  0.042  0.645  0.096 -0.065 -0.118  0.414  0.063  0.205 -0.102 -1.183 -0.74   0.253  0.288] lowest [12 13  7 11  6]
mean 0.6 coef [-0.302 -0.204  0.499  0.224  0.533  0.198 -0.495 -0.262  0.644  0.047  0.537 -0.191 -1.159 -0.651  0.665  0.514] lowest [12 13  6  0  7]

 backrect0
projected ridge 0.01 coeff [ 6.058 -2.773 -0.57  -0.204  2.316 -1.653  3.953 -1.433 -2.083  0.04  -2.237 -0.764 -2.288 -0.083  0.67   2.499] lowest [ 1 12 10  8  5]
projected ridge 0.1 coeff [ 2.439  0.169 -0.307  0.166  1.239 -0.921  2.095 -0.944 -1.272  0.624 -1.511 -0.587 -1.697 -0.689  0.459  0.958] lowest [12 10  8  7  5]
projected ridge 0.3 coeff [ 1.429  0.606 -0.155  0.023  0.623 -0.393  1.249 -0.595 -0.925  0.498 -0.835 -0.321 -1.177 -0.714  0.167  0.178] lowest [12  8 10 13  7]
projected ridge 1 coeff [ 0.802  0.561  0.02  -0.074  0.223 -0.092  0.584 -0.4   -0.603  0.283 -0.244 -0.111 -0.692 -0.496 -0.058 -0.196] lowest [12  8 13  7 10]
projected ridge 3 coeff [ 0.441  0.356  0.092 -0.082  0.085 -0.027  0.232 -0.268 -0.34   0.148  0.001 -0.024 -0.393 -0.276 -0.088 -0.2  ] lowest [12  8 13  7 15]
mean 0.4 coef [ 1.051  0.301 -0.085  0.112  0.516 -0.248  0.785 -0.494 -0.71   0.648 -0.474 -0.29  -1.268 -0.703  0.212  0.596] lowest [12  8 13  7 10]
mean 0.5 coef [ 0.695  0.013 -0.018  0.197  0.415 -0.111  0.348 -0.399 -0.508  0.789 -0.134 -0.262 -1.354 -0.693  0.255  0.99 ] lowest [12 13  8  7 11]
mean 0.6 coef [ 0.338 -0.275  0.049  0.282  0.314  0.026 -0.089 -0.304 -0.305  0.931  0.206 -0.233 -1.44  -0.683  0.297  1.384] lowest [12 13  8  7  1]

 backrect0.25
projected ridge 0.01 coeff [ 4.34  -3.823  0.701 -0.634  4.932 -2.344  4.538  0.079 -2.427  1.37  -1.983 -3.036 -3.567  0.141 -0.82   2.913] lowest [ 1 12 11  8  5]
projected ridge 0.1 coeff [ 1.5    0.088  0.091  0.043  1.709 -1.157  2.173 -0.601 -0.958  0.99  -1.425 -0.811 -1.812 -0.832 -0.285  1.137] lowest [12 10  5  8 13]
projected ridge 0.3 coeff [ 0.97   0.589 -0.007 -0.052  0.822 -0.452  1.305 -0.411 -0.644
... [5375 more characters in messages.jsonl]
~~~~

### Step 16: Astra

I’ll finish measuring the prebuilt face-pattern bank before summarizing its responses.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_28.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.7719130516052246, -4.613402366638184, -0.042918793857097626, 0.27387651801109314, 1.7124409675598145, -4.015999794006348, -6.8238325119018555, -3.971409320831299, -1.0519696474075317, 1.6340943574905396, -1.5180740356445312, 1.2264553308486938, 0.5550668835639954, -0.8054081797599792, 2.165433168411255, -0.2855131924152374], [2.03125, -0.4288807213306427, 1.7791316509246826, -0.9066129922866821, -1.772801399230957, -3.0760693550109863, -3.633077621459961, -0.4814116656780243, -1.9764883518218994, 0.5579118728637695, -3.7855682373046875, -1.9950504302978516, -0.9148464798927307, -0.42319756746292114, 3.0012712478637695, -1.2973424196243286], [-3.9866137504577637, -3.0211236476898193, -1.924703598022461, 0.9281445741653442, 1.769449234008789, -2.777780055999756, -3.518235206604004, -4.274073123931885, -0.268297404050827, 0.9262359142303467, 2.369180679321289, -0.15093928575515747, -0.6465721726417542, -0.7539944648742676, -0.539348840713501, 1.3397679328918457], [-0.03756237030029297, -0.45046114921569824, 1.1785353422164917, 0.5091607570648193, 0.1780066192150116, -0.20357832312583923, -1.125950813293457, -2.0656931400299072, -1.3417881727218628, -0.62464439868927, -0.8999089002609253, -0.41693273186683655, -0.48235636949539185, -1.8593398332595825, 0.006773620843887329, -0.29878777265548706], [1.2758457660675049, 1.019432783126831, -2.638982057571411, 0.19306379556655884, -3.2799220085144043, -4.886163234710693, -1.1109380722045898, -1.581723690032959, -0.2729407250881195, 0.8231138586997986, 1.2931511402130127, -5.38878870010376, -4.364013195037842, 0.3967244029045105, 0.6786509156227112, -0.05866757780313492], [-5.305320739746094, -1.926755666732788, -3.780064821243286, 0.776324450969696, -0.29623112082481384, 0.6522513628005981, 1.9020617008209229, -0.8120847940444946, 2.2276198863983154, -3.4965832233428955, 0.6268150210380554, -3.3025310039520264, -1.303673505783081, -2.774329423904419, -3.0583553314208984, 3.373762845993042], [-6.8502302169799805, -6.181441783905029, -0.6451851725578308, -1.3046963214874268, 3.687227964401245, -0.6046544313430786, -6.141481876373291, -8.14231014251709, 0.8671891093254089, 2.955263376235962, -1.1148149967193604, 1.5623456239700317, 0.5857502222061157, -0.32967740297317505, -1.3360955715179443, -0.46467965841293335], [-5.114983558654785, -2.089097738265991, -4.134823799133301, -0.795072078704834, 0.9472473859786987, -3.9572997093200684, -2.5828325748443604, -7.130662441253662, 0.598220705986023, 3.041627883911133, 3.4147818088531494, -2.3529481887817383, -3.4436357021331787, -0.3079615533351898, -3.797682285308838, 0.09437701106071472], [2.544268846511841, 3.3538169860839844, -2.2309391498565674, 0.9391690492630005, -3.3029541969299316, -4.253878593444824, 0.20043489336967468, 0.7262426018714905, -1.8941080570220947, -2.239534378051758, 0.3512722849845886, -4.074300765991211, -3.619436264038086, -1.803338646888733, 0.3664717674255371, 1.105
... [2404 more characters in messages.jsonl]
~~~~

### Step 17: Astra

I’ll measure face-pattern batch 29.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_29.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.0414721965789795, -4.695761203765869, 6.523037433624268, -4.685004234313965, -0.9595155119895935, 0.4543514549732208, -9.174537658691406, -7.942878246307373, -4.922520637512207, 5.475835800170898, -8.603137969970703, -0.12424936890602112, 0.8624822497367859, 0.35847312211990356, 2.2822697162628174, -5.0124921798706055], [0.378495454788208, 1.2356927394866943, -3.461845874786377, -0.09971056133508682, -4.103806495666504, -3.6012277603149414, 1.218172311782837, 0.20271852612495422, 1.1357978582382202, -1.1122064590454102, 0.5066100358963013, -6.47973108291626, -3.5595366954803467, 0.1744670867919922, -0.8098829984664917, 0.6146978139877319], [-2.6057920455932617, -2.03289794921875, -0.37091219425201416, -3.219008684158325, -0.3914180397987366, -0.4685504734516144, -2.9940810203552246, -3.2350916862487793, -0.14453288912773132, 3.1556084156036377, -1.8427655696868896, -2.034219264984131, -0.7547681927680969, 2.312302827835083, 0.1220754086971283, -0.9283819198608398], [-1.0117868185043335, -1.2056362628936768, 3.0272843837738037, -3.6634814739227295, -1.6381608247756958, 1.6398545503616333, -2.908982276916504, -4.515838146209717, -1.5390619039535522, 2.4352471828460693, -4.905488014221191, -2.0261881351470947, -0.7109799385070801, 0.6076194047927856, 0.0456836074590683, -2.558501958847046], [-5.592232704162598, -4.056646823883057, -4.310787200927734, 0.860651433467865, 1.0159499645233154, -3.718851089477539, -3.2473959922790527, -3.233184814453125, 1.8348441123962402, -0.26477405428886414, 2.2948951721191406, -1.6827458143234253, -1.3176976442337036, -0.06000705435872078, -0.011469274759292603, 2.998270034790039], [2.473045825958252, 4.399535179138184, -3.301872491836548, 0.8285374045372009, -4.165744304656982, -4.707541465759277, 1.6301629543304443, 1.6153373718261719, -1.4390941858291626, -3.503164291381836, 0.42434021830558777, -5.286294460296631, -3.831895112991333, -2.137756586074829, -0.9958401918411255, 1.8194984197616577], [3.043879747390747, 3.598057270050049, -2.487884283065796, 0.27093228697776794, -4.39796257019043, -4.135286331176758, 0.7424642443656921, 1.0108604431152344, -1.3003220558166504, -1.9339611530303955, -0.31321361660957336, -5.708981037139893, -4.116257667541504, -0.8672135472297668, 0.2480974793434143, 0.7085044384002686], [2.7327001094818115, -0.11727380752563477, 1.1947349309921265, -4.789922714233398, -4.91267204284668, -6.867763996124268, -7.82078742980957, -2.1242825984954834, -4.734467029571533, 6.690678596496582, -4.951900482177734, -4.307375907897949, -1.955382227897644, 3.1670243740081787, 5.220749378204346, -4.177474498748779], [-4.231969356536865, -2.2449417114257812, -2.2586445808410645, -1.4182109832763672, 2.813138246536255, -3.213289499282837, -4.490724086761475, -4.856161117553711, -1.0876591205596924, 2.0577306747436523, -0.12157146632671356, 1.961805820465088, -0.2790786325931549, -1.0377867221832275, -1.2537784576416016, -0.18428051471
... [2417 more characters in messages.jsonl]
~~~~

### Step 18: Astra

I’ll measure face-pattern batch 30.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_30.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.5320745706558228, 1.1421680450439453, -1.5211125612258911, 0.8167707324028015, -0.7973403930664062, -1.9046248197555542, 0.29040008783340454, -0.08382416516542435, -1.1163066625595093, -1.10373854637146, 0.493634968996048, -1.4571353197097778, -1.343119740486145, -1.1998343467712402, -0.2923813462257385, 0.6157273054122925], [-2.530609607696533, -1.1956202983856201, -0.4427522122859955, -3.188896656036377, -0.6749666333198547, 2.0982728004455566, -0.7261170148849487, -4.721836566925049, -0.2246340811252594, 3.5096371173858643, -1.4714126586914062, -3.2197768688201904, -1.9300225973129272, 1.601828932762146, -1.954642415046692, -1.142431378364563], [-0.19742026925086975, -0.14220744371414185, -0.08405309170484543, -4.617950439453125, -2.5686898231506348, -3.3630802631378174, -4.311000347137451, -3.437309741973877, -2.1384456157684326, 6.088667869567871, -1.3091286420822144, -3.1365952491760254, -2.4313623905181885, 3.389343738555908, 1.043800711631775, -2.8559491634368896], [1.8891574144363403, 3.0573694705963135, -1.453432559967041, -1.5978928804397583, -4.2893452644348145, -3.4035491943359375, 1.3871424198150635, -1.4760708808898926, -1.1507232189178467, 0.6405014395713806, 1.4330222606658936, -6.805410385131836, -4.774707317352295, 0.3587334454059601, -1.4734078645706177, -0.20039935410022736], [-6.254482269287109, -5.0201263427734375, -3.7013022899627686, 0.7246473431587219, 3.6948256492614746, -4.701595306396484, -5.794116497039795, -5.63530969619751, 0.4557037949562073, 0.8318168520927429, 2.1062684059143066, 1.439584732055664, -0.030890177935361862, -0.7741633653640747, -0.5729163289070129, 1.6438608169555664], [-1.8371871709823608, -2.5354416370391846, -0.9568944573402405, -1.7084503173828125, 0.4053173065185547, -3.751502752304077, -5.617900848388672, -3.1032180786132812, -1.2907781600952148, 3.4181413650512695, -1.6818773746490479, 0.2244674265384674, -0.043100755661726, 0.9641538262367249, 1.8593559265136719, -1.241753101348877], [-1.1520335674285889, 1.766221284866333, -2.262842893600464, 2.5448379516601562, 0.25485867261886597, -2.9839768409729004, 0.5292327404022217, -3.3201053142547607, -2.487468719482422, -2.076416015625, 3.677915573120117, -1.3565254211425781, -3.083770513534546, -4.694841384887695, -2.711212158203125, 1.1883068084716797], [-6.198571681976318, -5.473092079162598, -3.417008399963379, -0.32975688576698303, 3.099219560623169, -2.032144069671631, -5.183233261108398, -5.94560432434082, 1.3325040340423584, 2.112273693084717, -0.014344438910484314, 0.7191864252090454, 0.3738458454608917, 0.212228462100029, -0.45648056268692017, 0.7052793502807617], [-4.262316703796387, -3.8066747188568115, 0.4997374415397644, -2.1022825241088867, 1.7580235004425049, -1.9783636331558228, -6.342789173126221, -6.436028480529785, -1.904046893119812, 4.276838779449463, -1.2423168420791626, 1.5765736103057861, 0.6500852108001709, 0.033217765390872955, -0.8607416152954102, -2.
... [2408 more characters in messages.jsonl]
~~~~

### Step 19: Astra

I’ll measure the last face-pattern batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch_31.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.8298635482788086, -1.831770420074463, -2.701164484024048, -2.402367353439331, -0.8997885584831238, -2.2625319957733154, -2.3433361053466797, -5.404621601104736, 1.1733698844909668, 4.369356155395508, 1.1727920770645142, -4.56149959564209, -3.5639636516571045, 2.4364519119262695, -1.2966383695602417, -0.7050420045852661], [-3.0544042587280273, -3.0867269039154053, -0.3943313956260681, 0.019153768196702003, 2.1993560791015625, 0.7384485006332397, -2.707965850830078, -4.584235668182373, 0.27129751443862915, 1.0451037883758545, -1.0594249963760376, 0.6156034469604492, 0.18527042865753174, -1.0395572185516357, -0.3781566619873047, -0.3748631179332733], [4.793784141540527, 4.747613906860352, -1.3918330669403076, -0.35024315118789673, -5.085803031921387, -6.195670127868652, -1.0237414836883545, 1.4085440635681152, -4.1907124519348145, -1.3903909921646118, -1.3057081699371338, -5.048120021820068, -4.13478422164917, -1.3563199043273926, 1.8130825757980347, -0.11649281531572342], [-1.9054392576217651, -0.6671424508094788, -4.242005825042725, 2.545200824737549, -1.1519536972045898, -2.4824066162109375, 1.9919216632843018, -3.146772861480713, 1.468506097793579, -2.2089738845825195, 3.3114829063415527, -4.9539408683776855, -4.001183032989502, -2.7193188667297363, -2.9582126140594482, 1.1221325397491455], [0.25819626450538635, 3.188103437423706, -2.314453363418579, -0.28898710012435913, -4.1236443519592285, -2.8871254920959473, 0.8304769396781921, 2.2486917972564697, -1.6583908796310425, -3.023050546646118, -0.6444759368896484, -4.822659969329834, -1.9267685413360596, -1.3872483968734741, -0.43796849250793457, 3.090038537979126], [-1.8165961503982544, -3.169652223587036, 1.469495415687561, -0.30379125475883484, -1.8550242185592651, 1.157915711402893, -2.046478748321533, -2.945704221725464, 0.11136472970247269, 0.02047702670097351, -4.229040145874023, -2.4345862865448, 0.909171462059021, 0.01680249348282814, 0.6738826632499695, -0.41513076424598694], [1.5557667016983032, 2.449674129486084, -1.54277765750885, -1.4937448501586914, -2.7072770595550537, -2.8640999794006348, 0.13842055201530457, 0.11989276111125946, -1.0852932929992676, 0.40238919854164124, -0.2877129316329956, -3.675326347351074, -3.045241594314575, 0.3809370696544647, 0.20208600163459778, -0.12962983548641205], [-6.0067548751831055, -4.84384298324585, 1.2006696462631226, -2.7600624561309814, 5.105612754821777, -3.451148271560669, -10.18608570098877, -9.174836158752441, -5.146036624908447, 4.7835693359375, -3.3387258052825928, 6.894228935241699, 2.0829648971557617, -3.4171903133392334, -1.087065577507019, -3.272812843322754], [-4.2279815673828125, 1.4227650165557861, -6.626731872558594, 2.5222771167755127, -1.6715054512023926, -1.3904690742492676, 1.9149999618530273, 3.9747848510742188, -1.4393842220306396, -8.673583984375, -2.169743776321411, -3.063483476638794, -1.5917797088623047, -6.628083229064941, -2.1699984073638916, 6.703
... [2407 more characters in messages.jsonl]
~~~~

### Step 20: Astra

I’ll summarize the measured logits. These are unlabeled synthetic probes, so their response frequencies are supporting evidence—not estimates of breed recall.

```python
# WHY: Summarize saved EXECUTE outputs without running or fitting a network.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for p in [1,2]:
    f=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",f.files)
def read(p):
    f=np.load(f"/work/pass_{p}.npz")
    return f["source__outputs"]
for name,ps in [("fields",[1]),("faces",range(2,10))]:
    z=np.concatenate([read(p) for p in ps])
    prob=softmax(z,axis=1)
    centered=z-z.mean(1,keepdims=True)
    count=np.bincount(z.argmax(1),minlength=16)
    second=np.bincount(np.argsort(z,axis=1)[:,-2],minlength=16)
    print("\n",name,"N",len(z))
    print("class, top1 count, top2 count, mean prob, max prob, centered mean, centered 90th percentile")
    for j in range(16):
        print(j,count[j],count[j]+second[j],round(prob[:,j].mean(),4),
              round(prob[:,j].max(),4),round(centered[:,j].mean(),3),
              round(np.percentile(centered[:,j],90),3))
```

> **Reviewer note on this step (code): allowed.** Analysis of saved EXECUTE outputs.

**Test harness** (ran the program)

~~~~text
pass 1 keys ['source__outputs']
pass 2 keys ['source__outputs']

 fields N 16
class, top1 count, top2 count, mean prob, max prob, centered mean, centered 90th percentile
0 7 9 0.25 0.6163 2.216 4.13
1 3 4 0.1353 0.4922 1.832 3.214
2 0 1 0.0467 0.2959 0.24 2.135
3 0 0 0.0375 0.0967 0.387 1.186
4 1 1 0.0274 0.1611 -1.225 0.794
5 0 0 0.0068 0.0465 -2.184 -0.661
6 0 2 0.0364 0.2099 -0.251 1.044
7 2 4 0.1493 0.5102 1.944 3.651
8 0 0 0.0073 0.044 -1.735 0.039
9 1 1 0.0464 0.452 -0.393 1.252
10 0 0 0.0064 0.0299 -1.987 -0.738
11 0 1 0.0252 0.1581 -1.1 0.598
12 0 0 0.0385 0.1383 0.497 1.292
13 0 0 0.0213 0.0767 -0.195 1.274
14 0 5 0.0963 0.2173 1.315 2.863
15 2 4 0.0692 0.2151 0.641 1.785

 faces N 128
class, top1 count, top2 count, mean prob, max prob, centered mean, centered 90th percentile
0 6 20 0.0563 0.7393 -0.562 3.431
1 27 37 0.1521 0.9917 0.842 5.416
2 7 7 0.0334 0.7369 -0.78 2.175
3 2 12 0.0467 0.4118 0.94 3.627
4 13 25 0.0941 0.9325 0.484 4.753
5 1 6 0.0214 0.4557 -1.324 2.006
6 2 10 0.0436 0.9017 -0.418 3.426
7 0 1 0.0118 0.1528 -1.566 2.587
8 3 7 0.0393 0.9118 0.109 2.707
9 24 39 0.1784 0.9967 1.233 5.872
10 21 28 0.1108 0.9007 1.138 4.631
11 5 14 0.0485 0.9211 -1.079 3.333
12 0 0 0.0087 0.1445 -0.701 1.761
13 2 15 0.0282 0.3622 -0.236 3.29
14 5 10 0.0383 0.8438 0.2 3.362
15 10 25 0.0884 0.9129 1.719 4.502

[passes left 41 of 50; replies left 70 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 21: Astra

The 8×8 feature maps have substantial boundary effects from the wide kernels. I’ll repeat the weight-only projections with boundary-weighted kernel sums to check their stability.

```python
# WHY: Test weight-only class projections under finite-map boundary weighting.
import numpy as np, itertools
from scipy.optimize import nnls
w=np.load("/work/weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
H=w["fc2_w"]-w["fc2_w"].mean(0); F=w["fc1_w"]
n=np.linalg.norm(w["conv4_w"].reshape(96,-1),axis=1); b=w["conv4_b"]
C4=w["conv4_w"]
for edge4 in [0,1]:
    kw=np.array([7/8,1,7/8]) if edge4 else np.ones(3)
    B=np.zeros((96,96))
    for g in range(4):
        B[24*g:24*(g+1),24*g:24*(g+1)]=np.einsum("oiyx,y,x->oi",C4[24*g:24*(g+1)],kw,kw)
    for edge56 in [0,.5,1]:
        weights=1-edge56*np.abs(np.arange(-3,4))/8
        P5=np.einsum("oix,x->oi",w["conv5_w"][:,:,0,:],weights)
        P6=np.einsum("oiy,y->oi",w["conv6_w"][:,:,:,0],weights)
        D=H@F@P6@P5; D/=np.linalg.norm(D,axis=1,keepdims=True)
        print("\nboundaries conv4,conv56",edge4,edge56)
        for mu in [.4,.5,.6,.7]:
            Q=np.linalg.qr(np.column_stack([np.ones(96),n]))[0]
            r=b+mu*B.sum(1); r-=Q@(Q.T@r)
            A=D.T-Q@(Q.T@D.T)
            coef=np.linalg.solve(A.T@A+.3*np.eye(16),A.T@r)
            print("mu",mu,"projections",np.round(D@r,2),"dual",np.round(coef,2))
        X=np.column_stack([np.ones(96),B.sum(1),n])
        Q=np.linalg.qr(X)[0]; target=-(b-Q@(Q.T@b))
        A=D.T-Q@(Q.T@D.T)
        ranking=[]
        for t in itertools.combinations(range(16),3):
            a,rn=nnls(A[:,t],target)
            ranking.append((rn,t,a))
        ranking.sort(key=lambda x:x[0])
        print("free-mean triples",[(t,round(rn,3),np.round(a,2).tolist()) for rn,t,a in ranking[:5]])
```

> **Reviewer note on this step (code): allowed.** Boundary-weighted kernel sums and weight-only projections.

**Test harness** (ran the program)

~~~~text

boundaries conv4,conv56 0 0
mu 0.4 projections [ 1.18  1.72  0.78 -0.12  1.44  0.15  0.54 -1.46 -0.99  0.35  1.04  1.03 -2.29 -1.9  -0.97 -1.14] dual [ 0.18  0.42  0.25 -0.14  0.76 -0.01  0.36  0.03  0.18  0.08 -0.13 -0.01 -1.21 -0.83 -0.16  0.06]
mu 0.5 projections [ 0.52  0.82  0.65  0.08  1.42  0.23  0.01 -1.38 -0.4   0.34  1.09  1.02 -1.7  -1.47 -0.54 -0.77] dual [-0.06  0.11  0.37  0.04  0.65  0.1  -0.07 -0.12  0.41  0.06  0.21 -0.1  -1.18 -0.74  0.25  0.29]
mu 0.6 projections [-0.14 -0.08  0.52  0.28  1.4   0.31 -0.51 -1.31  0.19  0.34  1.14  1.01 -1.11 -1.04 -0.12 -0.39] dual [-0.3  -0.2   0.5   0.22  0.53  0.2  -0.49 -0.26  0.64  0.05  0.54 -0.19 -1.16 -0.65  0.67  0.51]
mu 0.7 projections [-0.8  -0.98  0.39  0.49  1.38  0.38 -1.04 -1.23  0.78  0.34  1.19  1.   -0.51 -0.61  0.3  -0.01] dual [-0.55 -0.52  0.62  0.41  0.42  0.3  -0.92 -0.41  0.87  0.03  0.87 -0.28 -1.14 -0.56  1.08  0.74]
free-mean triples [((10, 12, 14), 6.315, [2.09, 4.16, 2.45]), ((10, 12, 13), 6.356, [1.06, 3.01, 1.97]), ((3, 12, 13), 6.374, [1.3, 1.72, 2.78]), ((3, 11, 13), 6.377, [3.81, 1.53, 5.39]), ((12, 13, 14), 6.403, [2.54, 1.44, 0.53])]

boundaries conv4,conv56 0 0.5
mu 0.4 projections [ 1.22  1.7   0.75 -0.14  1.4   0.08  0.46 -1.38 -1.01  0.34  1.    1.   -2.33 -1.88 -0.87 -1.13] dual [ 0.22  0.38  0.19 -0.11  0.76  0.    0.33 -0.01  0.29  0.09 -0.13 -0.04 -1.3  -0.85 -0.06  0.04]
mu 0.5 projections [ 0.55  0.8   0.64  0.05  1.4   0.16 -0.09 -1.34 -0.44  0.36  1.06  1.01 -1.73 -1.44 -0.43 -0.77] dual [-0.03  0.08  0.32  0.06  0.66  0.09 -0.1  -0.14  0.5   0.07  0.2  -0.12 -1.27 -0.77  0.36  0.28]
mu 0.6 projections [-0.12 -0.1   0.54  0.25  1.4   0.24 -0.64 -1.29  0.14  0.39  1.13  1.01 -1.13 -1.    0.01 -0.41] dual [-0.28 -0.22  0.46  0.22  0.56  0.19 -0.54 -0.27  0.71  0.04  0.53 -0.19 -1.24 -0.68  0.78  0.52]
mu 0.7 projections [-0.79 -1.    0.43  0.44  1.39  0.31 -1.19 -1.24  0.72  0.41  1.2   1.02 -0.52 -0.56  0.45 -0.05] dual [-0.53 -0.52  0.59  0.39  0.46  0.28 -0.97 -0.41  0.92  0.02  0.86 -0.27 -1.21 -0.59  1.2   0.76]
free-mean triples [((10, 12, 14), 6.316, [2.03, 4.15, 2.34]), ((10, 12, 13), 6.345, [1.06, 3.04, 1.92]), ((3, 12, 13), 6.373, [1.07, 1.91, 2.56]), ((12, 13, 14), 6.396, [2.57, 1.47, 0.45]), ((11, 12, 13), 6.401, [0.2, 2.51, 1.84])]

boundaries conv4,conv56 0 1
mu 0.4 projections [ 1.26  1.66  0.7  -0.15  1.34 -0.01  0.37 -1.28 -1.03  0.32  0.92  0.96 -2.36 -1.83 -0.74 -1.11] dual [ 0.26  0.33  0.14 -0.08  0.78  0.01  0.29 -0.04  0.42  0.1  -0.16 -0.05 -1.41 -0.87  0.05  0.01]
mu 0.5 projections [ 0.58  0.77  0.63  0.03  1.36  0.07 -0.2  -1.26 -0.47  0.38  1.01  0.99 -1.75 -1.39 -0.28 -0.77] dual [ 0.    0.05  0.28  0.07  0.69  0.09 -0.14 -0.16  0.61  0.07  0.17 -0.12 -1.37 -0.79  0.48  0.26]
mu 0.6 projections [-0.1  -0.13  0.55  0.21  1.38  0.15 -0.78 -1.25  0.08  0.44  1.1   1.01 -1.14 -0.94  0.18 -0.43] dual [-0.26 -0.24  0.43  0.22  0.6   0.17 -0.58 -0.28  0.79  0.03  0.51 -0.18 -1.32 -0.71  0.91  0.52]
mu 0.7 projections [-0.78 -1
... [3922 more characters in messages.jsonl]
~~~~

### Step 22: Astra

I’ll inspect directed class-to-class alignments through conv4. A remapping defect may appear as asymmetric class-direction coupling even when a direction’s norm remains large.

```python
# WHY: Analyze class-to-class coupling using only products of weight-derived directions.
import numpy as np
w=np.load("/work/weights.npz"); s=np.load("/work/linear_stats.npz")
ds=np.load("/work/directions.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=190)
B=s["B"]
for name in ["signed","backrect0","backrect0.5"]:
    D=ds[name]; D/=np.linalg.norm(D,axis=1,keepdims=True)
    print("\n",name)
    for mode in ["signed","positive","upstream_gram"]:
        E=D.copy()
        if mode=="positive": E=np.maximum(E,0)
        if mode=="upstream_gram":
            C=w["conv3_w"].reshape(96,-1)
            G=C@C.T
            norm=np.sqrt(np.diag(G)); G=G/norm[:,None]/norm[None,:]
            E=E@G
        E/=np.linalg.norm(E,axis=1,keepdims=True)
        for scale in [.5,1]:
            M=D@(np.eye(96)+scale*B)@E.T
            competing=M.copy(); np.fill_diagonal(competing,-np.inf)
            margin=np.diag(M)-competing.max(0)
            rivals=competing.argmax(0)
            print(mode,scale,"margins",np.round(margin,3),"rivals",rivals)
    flow=D@(B-B.T)@D.T
    print("skew class coupling energy",np.linalg.norm(flow,axis=1))
    print("largest skew couplings per class")
    for j in range(16):
        inds=np.argsort(np.abs(flow[j]))[-3:][::-1]
        print(j,[(int(k),round(flow[j,k],3)) for k in inds])
```

> **Reviewer note on this step (code): allowed.** Products of weight-derived directions only.

**Test harness** (ran the program)

~~~~text

 signed
signed 0.5 margins [0.206 0.203 0.366 0.296 0.036 0.787 0.835 0.494 0.131 0.703 0.814 0.216 0.257 0.369 0.555 0.53 ] rivals [ 1  0  9 15 11  6  5 15 15 14  1  4 15 14 13  7]
signed 1 margins [ 0.283  0.275  0.317  0.237 -0.006  1.096  1.192  0.648  0.003  0.945  0.86   0.353  0.231  0.396  0.767  0.72 ] rivals [ 1  0  9 15 11  6  5 15 15 14  9  4 15 14 13  6]
positive 0.5 margins [0.172 0.099 0.189 0.338 0.048 0.574 0.379 0.204 0.138 0.472 0.608 0.144 0.17  0.104 0.446 0.314] rivals [ 1  0  9 15 11  8  5 15 15 14  9  4 15 14 13  8]
positive 1 margins [0.219 0.149 0.082 0.275 0.098 0.662 0.482 0.106 0.171 0.608 0.774 0.17  0.081 0.133 0.557 0.401] rivals [ 1  0  9 15 11  8  5 15 15 14  9  4 15 14 13  8]
upstream_gram 0.5 margins [0.13  0.208 0.227 0.076 0.031 0.781 0.887 0.363 0.287 0.708 0.379 0.176 0.206 0.133 0.511 0.55 ] rivals [ 1  0  9 15 11  8  3 15  5 14  1  4 15  9 13  7]
upstream_gram 1 margins [ 0.209  0.276  0.179 -0.108 -0.006  1.162  1.357  0.476  0.31   0.977  0.337  0.314  0.181  0.029  0.756  0.779] rivals [ 1  0  9 15 11  8  5 15  5 14  1  4 15 14 13  6]
skew class coupling energy [0.94  1.299 1.004 1.043 0.741 1.093 1.122 1.242 1.077 0.84  1.132 0.751 0.864 0.699 1.059 0.892]
largest skew couplings per class
0 [(5, np.float64(-0.471)), (3, np.float64(-0.47)), (7, np.float64(0.382))]
1 [(7, np.float64(0.682)), (2, np.float64(-0.556)), (15, np.float64(0.476))]
2 [(1, np.float64(0.556)), (12, np.float64(-0.408)), (8, np.float64(-0.351))]
3 [(0, np.float64(0.47)), (14, np.float64(0.436)), (15, np.float64(-0.427))]
4 [(5, np.float64(0.365)), (6, np.float64(0.354)), (14, np.float64(-0.327))]
5 [(8, np.float64(-0.49)), (0, np.float64(0.471)), (1, np.float64(0.454))]
6 [(7, np.float64(0.548)), (10, np.float64(-0.463)), (4, np.float64(-0.354))]
7 [(1, np.float64(-0.682)), (6, np.float64(-0.548)), (0, np.float64(-0.382))]
8 [(5, np.float64(0.49)), (10, np.float64(-0.468)), (1, np.float64(-0.396))]
9 [(14, np.float64(-0.454)), (6, np.float64(0.32)), (1, np.float64(0.303))]
10 [(8, np.float64(0.468)), (6, np.float64(0.463)), (5, np.float64(0.443))]
11 [(14, np.float64(-0.362)), (10, np.float64(0.355)), (6, np.float64(0.292))]
12 [(2, np.float64(0.408)), (7, np.float64(-0.353)), (15, np.float64(-0.341))]
13 [(2, np.float64(0.33)), (7, np.float64(-0.282)), (4, np.float64(0.235))]
14 [(9, np.float64(0.454)), (3, np.float64(-0.436)), (11, np.float64(0.362))]
15 [(1, np.float64(-0.476)), (3, np.float64(0.427)), (12, np.float64(0.341))]

 backrect0
signed 0.5 margins [0.144 0.233 0.733 0.382 0.166 0.516 0.452 0.338 0.571 0.695 0.831 0.227 0.144 0.529 0.694 0.484] rivals [ 1  0  0 15 11  6  5 12  5 11  0  4  7  9 13  7]
signed 1 margins [0.161 0.34  0.955 0.191 0.216 0.719 0.592 0.51  0.56  0.88  1.006 0.338 0.123 0.589 0.853 0.564] rivals [ 1  0  9 15 11  6  5 12  5 11  0  4  7  9 13  7]
positive 0.5 margins [0.06  0.151 0.525 0.364 0.136 0.445 0.25  0.126 0.441 0.566 0.694 0.123 0.203 0.329 0.534 0.616] rivals [ 1  0  9 15 11  6  5 12  
... [4563 more characters in messages.jsonl]
~~~~

### Step 23: Astra

I’ll build one more fixed probe family: shaded animal-like forms with varied coats, ears, and muzzles. The design covers all coat variants uniformly and will not be tuned to the returned logits.

```python
# WHY: Create a fixed factorial bank of procedural, unlabeled animal-like images without any network evaluation.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(917204)
Y,X=np.mgrid[-1:1:64j,-1:1:64j]
def noise(s):
    a=gaussian_filter(rng.normal(size=(64,64)),s)
    return a/(a.std()+1e-8)
def ellipse(cx,cy,rx,ry):
    q=((X-cx)/rx)**2+((Y-cy)/ry)**2
    return q, np.sqrt(np.maximum(0,1-q))
def paint(img,mask,col):
    col=np.asarray(col)
    if col.shape==(3,): col=col[:,None,None]
    return img*(1-mask[None])+col*mask[None]
def softmask(q,sharp=80):
    return np.clip((1-q)*sharp+.5,0,1)
pal=np.array([[.62,.40,.23],[.10,.08,.07],[.40,.43,.46],[.65,.49,.30],
              [.88,.86,.79],[.46,.28,.14],[.50,.24,.13],[.12,.13,.14],
              [.08,.075,.065],[.80,.72,.58],[.68,.51,.46],[.47,.43,.36],
              [.60,.43,.24],[.77,.78,.77],[.36,.34,.32],[.83,.78,.66]])
imgs=[]; meta=[]
for setting in range(8):
    ear=setting%4; long=(setting//4)==1
    for coat in range(16):
        yaw=rng.uniform(-.10,.10); sy=rng.uniform(.60,.72); sx=rng.uniform(.46,.57)
        cy=rng.uniform(-.02,.10)
        bg=np.array([.26,.34,.22])[:,None,None]+noise(8)[None]*.08+noise(2)[None]*.025
        bg+=rng.uniform(-.1,.15,(3,1,1))
        img=np.clip(bg,0,1)
        tex=.045*noise(.5)+.025*noise(1.7)
        base=pal[coat,:,None,None]+tex
        if coat==1:
            brows=np.exp(-((np.abs(X-yaw)-sx*.42)/.11)**2-((Y-(cy-sy*.22))/.09)**2)
            cheeks=np.exp(-((np.abs(X-yaw)-sx*.28)/.16)**2-((Y-(cy+sy*.35))/.19)**2)
            t=np.clip(brows+cheeks,0,1)
            base=base*(1-t)+np.array([.57,.32,.15])[:,None,None]*t
        if coat in [3,5,9]:
            mask=np.exp(-((X-yaw)/(.31 if coat!=5 else .36))**4-((Y-(cy+.12))/.43)**4)
            base*=1-mask[None]*(.78 if coat!=5 else .62)
        if coat in [6,7]:
            blaze=np.clip(1-np.abs(X-yaw)/(.08+.15*np.clip(Y-cy+.2,0,1)),0,1)
            base=base*(1-blaze)+np.array([.89,.87,.80])[:,None,None]*blaze
        if coat==11:
            stripes=(np.sin((X-yaw)*43+noise(5)*2+Y*9)>.55).astype(float)
            base*=1-.5*stripes[None]
        if coat==12:
            spots=(noise(1.2)>.7).astype(float)
            base*=1-.65*spots[None]
        if coat==13:
            points=np.clip((np.abs(X-yaw)-.15)*4,0,1)
            base=base*(1-points)+np.array([.32,.33,.33])[:,None,None]*points
        if coat==14:
            stripes=(np.sin((X-yaw)*51+Y*22+noise(3))>.3).astype(float)
            base*=1-.45*stripes[None]
        # Ears are behind the head.
        for side in [-1,1]:
            ex=yaw+side*sx*.78
            if ear in [0,1]:
                top=cy-sy*(1.55 if ear==1 else 1.30)
                bottom=cy-sy*.35
                width=(Y-top)/(bottom-top)*sx*(.47 if ear==1 else .38)
                em=((Y>top)&(Y<bottom)&(np.abs(X-ex)<width)).astype(float)
                em=gaussian_filter(em,.45)
                ecol=pal[coat,:,None,None]*(.7 if coat not in [4,15] else .9)+tex
                img=paint(img,em,ecol)
                inner=((Y>top+.12)&(Y<bottom-.08)&(np.abs(X-ex)<width*.45)).astype(float)
                img=paint(img,gaussian_filter(inner,.35)*.5,[.36,.25,.23])
            else:
                eq,ez=ellipse(ex+side*.04,cy-.12,.18 if ear==2 else .22,.49 if ear==2 else .35)
                ec=pal[coat,:,None,None]*(.55+.4*ez)[None]+tex
                img=paint(img,softmask(eq),ec)
        q,z=ellipse(yaw,cy,sx,sy)
        nx=(X-yaw)/sx; ny=(Y-cy)/sy
        shade=.46+.54*np.maximum(0,-.35*nx-.45*ny+.82*z)
        skin=base*shade[None]
        img=paint(img,softmask(q),skin)
        # Brow shadows, eye sockets, irises, pupils and small specular highlights.
        for side in [-1,1]:
            ex=yaw+side*sx*.42; ey=cy-sy*.18
            eq,ez=ellipse(ex,ey,sx*.20,sy*.115)
            socket=softmask(eq)*.8
            img=paint(img,socket,np.array([.07,.06,.05]))
            iq,iz=ellipse(ex,ey,sx*.12,sy*.080)
            iriscol=np.array([.29,.40,.48]) if coat in [9,13] else np.array([.42,.30,.12])
            img=paint(img,softmask(iq),iriscol[:,None,None]*(.55+.45*iz)[None])
            pq,_=ellipse(ex,ey,sx*(.035 if ear==0 else .065),sy*.073)
            img=paint(img,softmask(pq),[.015,.014,.012])
            gq,_=ellipse(ex-.025,ey-.022,.019,.019)
            img=paint(img,softmask(gq),[.92,.93,.92])
        # Rounded muzzle with a separate local light response.
        my=cy+sy*(.44 if long else .32)
        mrx=sx*(.43 if long else .38); mry=sy*(.30 if long else .23)
        mq,mz=ellipse(yaw,my,mrx,mry)
        mc=pal[coat].copy()
        if coat in [1,6,7,13]: mc=np.array([.67,.49,.31]) if coat==1 else np.array([.86,.83,.75])
        if coat in [3,5,9]: mc*=.35
        if coat in [0,2,4,10,11,12,15]: mc=mc*.65+np.array([.85,.81,.72])*.35
        mcol=mc[:,None,None]*(.6+.4*mz)[None]+tex*.35
        img=paint(img,softmask(mq),mcol)
        nq,nz=ellipse(yaw,my-mry*.25,mrx*.36,mry*.28)
        img=paint(img,softmask(nq),np.array([.025,.022,.02])[:,None,None]+nz[None]*.04)
        lip=(np.abs(Y-(my+mry*.30+.12*np.abs(X-yaw)))<.012)&(np.abs(X-yaw)<mrx*.65)
        img=paint(img,gaussian_filter(lip.astype(float),.3)*.7,[.055,.045,.04])
        if ear==0:
            for side in [-1,1]:
                for t in [-.035,.025,.085]:
                    line=(np.abs(Y-(my+t+side*(X-yaw)*.13))<.006)&(side*(X-yaw)>.12)&(side*(X-yaw)<.48)
                    img=paint(img,line.astype(float)*.35,[.65,.62,.56])
        img=gaussian_filter(img,(0,.35,.35))
        img=np.clip(img+rng.normal(0,.004,img.shape),0,1)
        imgs.append(((img-.5)/.25).astype(np.float64)); meta.append((setting,ear,long,coat))
imgs=np.stack(imgs)
np.save("/work/shaded_probes.npy",imgs); np.save("/work/shaded_meta.npy",np.array(meta,dtype=int))
for i in range(8):np.save(f"/work/shaded_{i}.npy",imgs[16*i:16*i+16])
print("Saved",imgs.shape,"in eight fixed batches.")
```

> **Reviewer note on this step (code): allowed.** Builds procedural inputs without running a network.

**Test harness** (ran the program)

~~~~text
Saved (128, 3, 64, 64) in eight fixed batches.

[passes left 41 of 50; replies left 67 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 24: Astra

I’ll measure the first shaded-pattern batch.

```execute
{"networks":["source"],"inputs":"/work/shaded_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.6667733192443848, 3.901482582092285, -0.9901788234710693, 1.1608002185821533, -2.3074941635131836, -4.3129377365112305, -0.11260934174060822, 0.9749742150306702, -3.336298704147339, -3.0151448249816895, -0.18167303502559662, -2.344599962234497, -2.4628260135650635, -3.2437522411346436, -0.294752299785614, 1.2359405755996704], [-5.513393402099609, -0.30186334252357483, -3.888558864593506, 2.4922537803649902, -1.3922538757324219, 1.0635780096054077, 2.3087801933288574, -0.09072797745466232, -0.247944176197052, -5.698789596557617, 0.4567714035511017, -3.6072442531585693, -0.6300573945045471, -5.628543853759766, -3.9377710819244385, 5.278519630432129], [-3.872783660888672, -0.46898317337036133, -1.2405672073364258, -0.16181941330432892, -1.4178861379623413, 0.9423915147781372, -0.3251224458217621, 0.6850589513778687, -1.0039879083633423, -4.216376781463623, -2.757904291152954, -2.6751410961151123, 0.6153231859207153, -2.3369507789611816, -1.1961504220962524, 4.506498336791992], [-2.7005701065063477, -0.46040278673171997, -2.2801029682159424, 1.4677715301513672, 0.47062477469444275, 1.1841450929641724, 1.9712421894073486, -1.5374724864959717, 0.6301263570785522, -2.625124454498291, 0.708170473575592, -2.154221773147583, -1.1982778310775757, -3.0274429321289062, -2.8026034832000732, 1.7886650562286377], [-6.206926345825195, -4.827856540679932, -1.2737425565719604, -1.7870514392852783, 6.267819881439209, -6.603377342224121, -10.659817695617676, -6.420532703399658, -5.900574207305908, 2.0870325565338135, -2.7621498107910156, 8.808367729187012, 3.3991425037384033, -4.290756702423096, 0.36866068840026855, -1.4837274551391602], [1.8097517490386963, 1.530766487121582, 1.584604263305664, 0.7367390990257263, -1.4823628664016724, -2.3803627490997314, -0.936505138874054, -1.5180394649505615, -2.7758562564849854, -1.5238220691680908, -1.1055024862289429, -1.9310657978057861, -1.4954142570495605, -2.922384262084961, -0.1801910549402237, 0.21959443390369415], [-1.1769310235977173, 1.6336729526519775, -3.23667049407959, 3.7166366577148438, -1.483621597290039, -6.050077438354492, -0.6098942756652832, -2.0269243717193604, -3.023526191711426, -2.441760540008545, 5.484433650970459, -2.427039384841919, -3.4308300018310547, -4.497430801391602, -1.4988266229629517, 2.639521598815918], [-7.517467498779297, -1.6665692329406738, -4.336923122406006, 4.631749153137207, -0.48968690633773804, 2.761599063873291, 2.069699764251709, -1.2736661434173584, -1.7300894260406494, -7.642138957977295, 0.12742894887924194, -3.1235694885253906, 0.31151822209358215, -8.150513648986816, -4.849043369293213, 6.4509453773498535], [-4.017558574676514, -1.7660973072052002, -1.6500974893569946, 0.48866283893585205, -1.4243372678756714, 1.7933088541030884, 1.6766178607940674, -1.2556029558181763, 1.339796781539917, -1.9433165788650513, -0.6028453707695007, -4.048432350158691, 0.0014201989397406578, -1.4436157941818237, -2.7657647132
... [2429 more characters in messages.jsonl]
~~~~

### Step 25: Astra

I’ll measure the second shaded-pattern batch.

```execute
{"networks":["source"],"inputs":"/work/shaded_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[3.0283331871032715, 3.4131252765655518, -0.3816911578178406, 1.6670914888381958, -2.1900432109832764, -5.521644115447998, -1.6025519371032715, 0.6271802186965942, -4.391178131103516, -3.0360910892486572, -0.47385498881340027, -2.045525312423706, -2.397531032562256, -3.821712017059326, 0.528281033039093, 0.9413672685623169], [-5.094015121459961, -1.469325065612793, -3.6159255504608154, 0.5656952857971191, -1.8970400094985962, -0.417431503534317, -0.45613715052604675, 2.1101157665252686, -0.02302459627389908, -5.165138244628906, -2.5568714141845703, -3.2653021812438965, -0.011811386793851852, -2.703760862350464, -0.5194911360740662, 5.701443672180176], [-3.285593032836914, -0.8209012150764465, -0.4745817184448242, 0.37791118025779724, 0.01700391061604023, 1.6830698251724243, -0.3110375702381134, -0.8259497880935669, -0.7602439522743225, -3.2313449382781982, -1.702457308769226, -1.231921911239624, 0.6182909607887268, -2.5602736473083496, -1.3439513444900513, 2.7620513439178467], [-0.45946189761161804, -0.6790674924850464, 2.2178313732147217, 0.47388288378715515, 0.06446351110935211, -0.3598761558532715, -1.2441952228546143, -2.983010768890381, -1.8509851694107056, -0.37327346205711365, -1.1315255165100098, -0.7194434404373169, -0.2781153917312622, -2.2828798294067383, -0.7754655480384827, -0.29096946120262146], [-7.712660312652588, -5.455565452575684, -2.355639696121216, -0.6777480244636536, 9.030386924743652, -4.129314422607422, -8.89690113067627, -7.231348514556885, -4.52070951461792, -0.82260662317276, -3.476959228515625, 9.401779174804688, 2.733797311782837, -6.749952793121338, -0.8763787746429443, -0.36657795310020447], [2.2370922565460205, 1.8578710556030273, -0.003288254141807556, -0.48113101720809937, -2.9044833183288574, -2.5237936973571777, 0.07615603506565094, -1.3407418727874756, -1.1499006748199463, 0.028565771877765656, -0.17352987825870514, -4.427152156829834, -3.415984869003296, -0.5657089352607727, -0.16890613734722137, -0.6259426474571228], [1.8097316026687622, 3.066758632659912, -3.122162342071533, 4.496086120605469, -2.3771586418151855, -6.286829948425293, -0.44059380888938904, -0.8396276831626892, -3.5434274673461914, -3.81526255607605, 3.474407434463501, -3.094599723815918, -4.362453460693359, -5.017971038818359, -0.6248859167098999, 2.1493330001831055], [-9.150676727294922, -2.8453545570373535, -5.768988132476807, 5.705760478973389, -0.010315753519535065, 2.936774253845215, 2.257844924926758, -1.7470115423202515, -1.4023422002792358, -8.33459758758545, 1.0281593799591064, -3.257542371749878, 0.02896707132458687, -9.216630935668945, -5.2991156578063965, 7.203476428985596], [-0.8567262887954712, -1.275233268737793, -1.972402572631836, 0.30888357758522034, -2.166872024536133, -0.14881739020347595, 0.6771546602249146, -1.280316948890686, 2.3246185779571533, -1.4996347427368164, -1.1932644844055176, -4.562861919403076, -1.9601551294326782, -0.790934145450592, -0.55
... [2426 more characters in messages.jsonl]
~~~~

### Step 26: Astra

I’ll measure the third shaded-pattern batch.

```execute
{"networks":["source"],"inputs":"/work/shaded_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.1074635982513428, 2.8638885021209717, -2.1084682941436768, 2.7095847129821777, -1.0381107330322266, -4.801576614379883, -0.4160152077674866, 0.2829884886741638, -2.902759552001953, -4.090975284576416, 1.1098846197128296, -1.480241298675537, -3.0344507694244385, -4.519969940185547, -0.4580960273742676, 2.116053342819214], [-1.3522480726242065, 2.4856364727020264, -2.7574219703674316, 0.6649231314659119, -2.0311648845672607, -1.247617483139038, 1.3652141094207764, 0.3843076825141907, -0.6176245212554932, -4.435553073883057, 0.02594562992453575, -3.320448160171509, -2.2468855381011963, -4.114413261413574, -1.9122198820114136, 3.619800090789795], [-2.0177419185638428, -1.028038740158081, 0.8461295366287231, 1.078383445739746, 1.5544724464416504, 1.0337748527526855, -1.0612387657165527, -4.405577659606934, -1.220000147819519, -1.929517388343811, -0.141901895403862, -0.3986058533191681, -1.233712077140808, -4.143631935119629, -1.2927409410476685, 0.44954267144203186], [-1.6955424547195435, -0.8342249393463135, 0.20452910661697388, 0.6954637765884399, 0.43055546283721924, 1.6892937421798706, 1.4325473308563232, -5.1250081062316895, -0.47810444235801697, 0.009193696081638336, -0.4096665680408478, -1.964882731437683, -1.769997000694275, -2.7445485591888428, -3.50921368598938, -0.5113116502761841], [-5.814907550811768, -3.147486448287964, -2.2955565452575684, -0.14436940848827362, 4.95963716506958, -1.5834157466888428, -4.064624309539795, -6.207800388336182, -1.393198847770691, 0.47108331322669983, -0.367572158575058, 3.619460344314575, 0.16643701493740082, -3.783498764038086, -2.4160101413726807, 0.016820542514324188], [-2.6613030433654785, 0.4785439968109131, -2.496300458908081, 0.4251534044742584, -2.0524115562438965, 0.8510537147521973, 3.7257814407348633, -1.1230833530426025, 1.1080787181854248, -2.4185965061187744, 0.39499029517173767, -5.05267858505249, -1.1849393844604492, -2.034416675567627, -4.342100620269775, 1.9463376998901367], [2.247527837753296, 3.754321813583374, -2.485480546951294, 3.5132741928100586, -2.7604098320007324, -6.66942024230957, -0.41809865832328796, -1.0467149019241333, -4.301934719085693, -2.9117891788482666, 3.73866605758667, -3.1485469341278076, -4.294003486633301, -4.784524440765381, -0.9357331991195679, 1.3863608837127686], [-3.258810043334961, -0.8613771200180054, -2.5568532943725586, 2.023144245147705, 0.7748332619667053, 0.11758540570735931, -0.10039165616035461, -2.270700454711914, -0.4349397122859955, -2.5543618202209473, 1.8627227544784546, -1.2426363229751587, -1.5059599876403809, -3.9019086360931396, -1.4381511211395264, 2.7691006660461426], [-6.876181602478027, -3.105710029602051, -1.6311613321304321, 1.8430079221725464, -1.6158243417739868, 2.913966178894043, 3.535505771636963, -4.382293224334717, 1.489212155342102, -2.2990009784698486, 0.5408725738525391, -5.785881519317627, 0.26038798689842224, -3.1817736625671387, -6.486201286315918, 2.7655
... [2390 more characters in messages.jsonl]
~~~~

### Step 27: Astra

I’ll measure the fourth shaded-pattern batch.

```execute
{"networks":["source"],"inputs":"/work/shaded_3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.6087554693222046, 1.676626205444336, -1.4849134683609009, 2.4829564094543457, -1.5853726863861084, -3.0123391151428223, 0.9193446040153503, -2.1339316368103027, -1.8768277168273926, -1.8788843154907227, 2.787057876586914, -2.989283323287964, -2.8645970821380615, -3.405271530151367, -2.1846511363983154, 0.6274930834770203], [-5.053165912628174, 0.10140252113342285, -5.188079833984375, 1.5957039594650269, -1.6110903024673462, -0.8724664449691772, 2.1157174110412598, 0.541669487953186, 0.7897734642028809, -4.9658002853393555, 1.5033921003341675, -3.804532527923584, -1.7558729648590088, -4.220559597015381, -3.1742122173309326, 5.000198841094971], [-4.21394157409668, -1.713383674621582, 0.4389581084251404, 1.2367119789123535, -0.0728684812784195, 1.3560911417007446, -0.6803951263427734, -1.4448212385177612, -1.3949854373931885, -2.9471089839935303, -1.1935688257217407, -0.9959253072738647, 1.513085961341858, -2.7085962295532227, -1.684509515762329, 2.8649749755859375], [-0.32296139001846313, 0.7526974081993103, -1.7583705186843872, 3.5958917140960693, -0.14827920496463776, -1.2406160831451416, 2.009256601333618, -4.2283124923706055, -1.0587753057479858, -2.655115842819214, 1.970214605331421, -3.012295961380005, -3.3545095920562744, -5.300263404846191, -3.6583473682403564, 0.6015233993530273], [-5.42159366607666, -3.788693428039551, -2.3454601764678955, 1.0574465990066528, 5.727779865264893, -2.716019868850708, -4.595864295959473, -5.132511615753174, -1.0848599672317505, -1.0934306383132935, 0.14180710911750793, 4.161714553833008, 0.1390591412782669, -4.413817882537842, -1.3942147493362427, 0.6854991912841797], [-0.20840400457382202, 1.4385631084442139, -1.092112421989441, 0.34064286947250366, -2.351743221282959, -0.7922323942184448, 2.7420976161956787, -2.7879788875579834, -0.8337799906730652, -0.49387410283088684, 1.4013102054595947, -4.673585414886475, -2.5453052520751953, -1.7463322877883911, -3.5871078968048096, 0.23469392955303192], [1.3217275142669678, 3.1452882289886475, -3.297074317932129, 4.337733745574951, -2.3531501293182373, -6.83839225769043, -0.4248203635215759, -1.0231006145477295, -3.4986703395843506, -3.5123112201690674, 4.113834381103516, -3.1904423236846924, -4.442763805389404, -5.078307151794434, -1.0305382013320923, 2.247967481613159], [-9.065909385681152, -3.0920064449310303, -5.386693954467773, 3.715907573699951, 0.7179030179977417, 1.8231288194656372, 1.3790619373321533, -2.671426773071289, -0.03209897503256798, -5.64208459854126, 2.1307473182678223, -2.7822585105895996, -0.8360868096351624, -6.944674968719482, -4.552738189697266, 6.217324256896973], [-4.705781936645508, -2.7676680088043213, -3.1252315044403076, -0.7694717645645142, -1.4590046405792236, 0.6112842559814453, 1.4621927738189697, -3.3291563987731934, 3.647674560546875, -0.14150363206863403, 0.42754894495010376, -5.8471455574035645, -1.7983306646347046, 0.15441599488258362, -3.7061445713043213, 1.
... [2416 more characters in messages.jsonl]
~~~~

### Step 28: Astra

I’ll measure the fifth shaded-pattern batch.

```execute
{"networks":["source"],"inputs":"/work/shaded_4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.9372851848602295, 4.3058366775512695, -3.311436891555786, 1.1313115358352661, -2.5008699893951416, -3.4205942153930664, 1.9397180080413818, 1.024239182472229, -2.420456647872925, -3.686861038208008, 1.169956088066101, -3.0812861919403076, -3.148239850997925, -3.654050588607788, -2.069338321685791, 2.656013011932373], [-6.306368827819824, -1.7733194828033447, -3.9459164142608643, 2.3191628456115723, -1.736518383026123, 1.0870885848999023, 2.0050034523010254, 1.1932268142700195, 0.27820590138435364, -6.021618843078613, -1.2605845928192139, -3.976020097732544, 0.3431228697299957, -5.040825366973877, -3.5483245849609375, 5.557965278625488], [-0.13912570476531982, -0.8247653841972351, 1.2588319778442383, 1.0655766725540161, 1.0149822235107422, 0.23939678072929382, -1.490102767944336, -2.6636204719543457, -1.351173758506775, -1.7001755237579346, -1.9927606582641602, 0.048146143555641174, -0.6987353563308716, -3.5081753730773926, -0.020690903067588806, -0.20623086392879486], [-3.485186815261841, -0.23750853538513184, -3.151240587234497, 1.4702789783477783, -0.34003666043281555, 1.7341973781585693, 3.3626346588134766, -1.383270025253296, 0.934745728969574, -3.489089012145996, 0.13863739371299744, -3.510331392288208, -1.3055756092071533, -3.674360752105713, -4.084998607635498, 2.496455669403076], [-5.402862071990967, -3.694920063018799, -1.2701122760772705, -0.3336893320083618, 4.900326251983643, -0.662585973739624, -4.559830188751221, -4.642948627471924, -1.516438364982605, -0.8594970107078552, -1.761738657951355, 4.150160312652588, 1.4961813688278198, -3.379790782928467, -0.8262117505073547, 0.5192299485206604], [-0.22988560795783997, 2.0413575172424316, 0.17023533582687378, 0.7673782706260681, -1.7894220352172852, -0.8513303995132446, 1.2957828044891357, -0.9224944710731506, -1.4939202070236206, -2.2342827320098877, 0.20809990167617798, -2.7900190353393555, -1.2225695848464966, -2.8409252166748047, -2.1390116214752197, 1.6432647705078125], [2.377936840057373, 4.893045425415039, -2.4376330375671387, 1.1964675188064575, -3.7304904460906982, -5.900242328643799, -0.20691904425621033, 0.611190915107727, -4.149163722991943, -2.9571049213409424, 2.08929443359375, -3.6000986099243164, -4.022833347320557, -3.425344944000244, 0.019774816930294037, 2.275453567504883], [-6.827200412750244, -2.467075824737549, -3.939959764480591, 4.7926554679870605, 1.031557559967041, 1.733198642730713, 0.9269794821739197, -3.5209178924560547, -1.296637773513794, -5.1700215339660645, 2.7606914043426514, -2.251119375228882, -0.9594082832336426, -7.270374298095703, -3.8892815113067627, 4.883958339691162], [-9.257533073425293, -3.5225815773010254, -4.230353832244873, 3.2716286182403564, -2.2338364124298096, 2.943908929824829, 3.3972980976104736, -0.878902018070221, 0.8464048504829407, -5.741947650909424, -0.6087728142738342, -5.65372896194458, 1.3137160539627075, -5.313140869140625, -6.40338134765625, 6.020666122436
... [2400 more characters in messages.jsonl]
~~~~

### Step 29: Astra

I’ll measure the sixth shaded-pattern batch.

```execute
{"networks":["source"],"inputs":"/work/shaded_5.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.00515379011631012, 1.00089693069458, -1.965298056602478, 1.3305206298828125, -0.6117814183235168, -1.7399072647094727, -0.01602005958557129, 0.5145416855812073, -1.0282379388809204, -2.4491169452667236, 0.6102489829063416, -1.1822961568832397, -1.5742064714431763, -2.115607738494873, 0.10991893708705902, 1.646628737449646], [-3.9720888137817383, -0.8469971418380737, -4.183366298675537, 1.3525776863098145, 0.10960815846920013, 0.731816291809082, 0.7808146476745605, 1.3538652658462524, 0.5365361571311951, -6.004532337188721, -2.2613754272460938, -2.13832426071167, -1.182986855506897, -4.769783973693848, -1.0646365880966187, 4.69718074798584], [-4.163559913635254, -1.075134515762329, -1.1977803707122803, 0.49214738607406616, -0.2875285744667053, 1.1700382232666016, -0.40031003952026367, -0.2634119391441345, -0.8588200807571411, -3.3171756267547607, -1.4488424062728882, -1.286372423171997, 0.6712631583213806, -2.515012502670288, -1.3844003677368164, 3.7202675342559814], [-2.324737071990967, -0.9352931380271912, -0.500156044960022, -0.6732405424118042, 1.5454822778701782, 0.5412355661392212, -0.19350913166999817, -2.6653361320495605, 0.7080942988395691, -0.8136167526245117, -1.1718977689743042, -0.23304186761379242, -1.0723150968551636, -2.0375630855560303, -1.9079495668411255, 0.32491135597229004], [-6.904345512390137, -5.592577934265137, -1.7634286880493164, -0.8456423878669739, 8.728068351745605, -6.636202812194824, -11.46937084197998, -6.793856620788574, -7.479076862335205, -0.12148787826299667, -4.5939860343933105, 11.248479843139648, 4.154520034790039, -7.173418045043945, 0.3813813328742981, -1.3081302642822266], [-1.3660091161727905, 0.1715717613697052, -1.487953543663025, 1.0869206190109253, -0.25191226601600647, -1.3124626874923706, 0.9939659237861633, -2.8638739585876465, -0.018725596368312836, -0.6312710046768188, 2.720315456390381, -2.497060775756836, -2.1802639961242676, -1.9826442003250122, -2.517194986343384, 0.6996374726295471], [-5.292952060699463, 0.6345713138580322, -5.728884220123291, 4.376533508300781, -0.5378385782241821, -3.204291343688965, 1.1135649681091309, -1.5396461486816406, -2.5038015842437744, -4.922621250152588, 5.148014545440674, -2.2251880168914795, -3.0672996044158936, -6.836302757263184, -3.2374281883239746, 5.7163310050964355], [-10.806288719177246, -3.48295259475708, -7.010067462921143, 5.583430290222168, 1.2319377660751343, 2.7375760078430176, 3.403855562210083, -3.5978636741638184, 0.23361808061599731, -7.557450771331787, 2.805995464324951, -3.864211082458496, -1.668350100517273, -10.11766529083252, -6.843518257141113, 7.10624885559082], [-7.573152542114258, -3.6313724517822266, -2.4005768299102783, 1.6470767259597778, -1.7998003959655762, 2.674013614654541, 2.0513439178466797, -1.908290982246399, 1.4129561185836792, -3.127504825592041, -0.390778124332428, -5.060138702392578, 1.1299971342086792, -2.598525285720825, -4.778012275695801, 4.17768
... [2413 more characters in messages.jsonl]
~~~~

### Step 30: Astra

I’ll measure the seventh shaded-pattern batch.

```execute
{"networks":["source"],"inputs":"/work/shaded_6.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.38502320647239685, 5.259892463684082, -5.518500328063965, 1.902937650680542, -2.836246967315674, -4.607271194458008, 2.9803967475891113, 0.5945029258728027, -2.8533570766448975, -4.904279708862305, 3.236802101135254, -3.9252612590789795, -4.671239376068115, -5.38002347946167, -3.508559465408325, 4.040162086486816], [0.6466679573059082, 2.87052583694458, -2.8138539791107178, 0.9823175072669983, -2.2523348331451416, -1.875686526298523, 0.9056525826454163, 1.3284637928009033, -1.0833028554916382, -4.328561305999756, -0.6085402369499207, -3.170419454574585, -2.6825342178344727, -3.636998176574707, -0.3884332776069641, 2.944631576538086], [-4.265231132507324, -2.7512810230255127, 1.8492733240127563, -0.7281280159950256, 0.6340449452400208, 2.461277484893799, -1.8260657787322998, -3.3897693157196045, -0.78717440366745, -1.3117786645889282, -2.4667491912841797, -0.8765521049499512, 0.9270859360694885, -1.722702145576477, -0.8598333597183228, 1.531290054321289], [-3.2098159790039062, 0.5602350234985352, -4.429332256317139, 2.1130757331848145, -1.304535150527954, 1.6969043016433716, 5.807811260223389, -2.416100025177002, 1.156103253364563, -4.113254070281982, 0.9256399869918823, -5.952601909637451, -2.758472442626953, -4.8982014656066895, -6.159869194030762, 2.2151198387145996], [-8.383410453796387, -4.0933098793029785, -4.650891304016113, 2.3311705589294434, 3.6939609050750732, -1.9362789392471313, -1.9054768085479736, -5.6661376953125, 1.0004122257232666, -2.021087884902954, 4.071469306945801, -0.021219462156295776, -1.5560195446014404, -4.1639084815979, -3.551159143447876, 3.477294683456421], [0.868834376335144, 3.469794511795044, -1.131516933441162, 0.5033220648765564, -2.978670835494995, -0.9167459011077881, 3.1434128284454346, -1.3099761009216309, -1.617709994316101, -2.535001039505005, 0.5011556148529053, -5.065377712249756, -2.7500383853912354, -2.847205400466919, -3.2157785892486572, 1.5869777202606201], [-3.4383738040924072, 3.1310346126556396, -6.399000644683838, 3.9553639888763428, -2.835130453109741, -6.554658889770508, 1.7264065742492676, -2.0497140884399414, -3.5224692821502686, -3.810628652572632, 7.753486633300781, -4.606756687164307, -5.298243522644043, -6.636535167694092, -4.12444543838501, 5.099987983703613], [-3.1481916904449463, -0.8111943006515503, -3.075514554977417, 2.297851324081421, -0.1056298092007637, -1.7705219984054565, -0.2651914358139038, -2.598947048187256, -0.4606345593929291, -1.4356235265731812, 3.532837152481079, -2.3670175075531006, -2.247873067855835, -3.278651475906372, -1.643423080444336, 2.940929412841797], [-7.108859062194824, -3.638521432876587, -3.903907060623169, 0.6361578106880188, -0.8089109659194946, 2.661064863204956, 2.761058807373047, -2.2067534923553467, 3.219757556915283, -2.9460442066192627, -0.38342079520225525, -5.1879801750183105, -0.35771307349205017, -2.6164345741271973, -4.954634189605713, 3.4074766635894775], [-7.6167273521
... [2361 more characters in messages.jsonl]
~~~~

### Step 31: Astra

I’ll measure the final shaded-pattern batch.

```execute
{"networks":["source"],"inputs":"/work/shaded_7.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.9423830509185791, 3.8274729251861572, -5.062965393066406, 2.3795127868652344, -2.3834035396575928, -3.257322072982788, 3.4374828338623047, -0.08066286146640778, -1.5560606718063354, -4.423570156097412, 3.3524434566497803, -4.169061660766602, -4.002316951751709, -4.9572625160217285, -3.8170647621154785, 3.3267951011657715], [-5.532729625701904, 0.1053655743598938, -4.708681106567383, 1.4357067346572876, -2.82729434967041, -0.25725385546684265, 2.716506242752075, 0.7368466854095459, 0.3875179886817932, -4.899265289306641, 0.6178823113441467, -4.766294956207275, -0.8652722835540771, -4.251933574676514, -4.165705680847168, 5.427722930908203], [-3.6402482986450195, -1.5919363498687744, 0.309512734413147, 0.2588885724544525, 0.3867606520652771, 2.13594388961792, -0.4545680582523346, -2.376023054122925, -0.5851930975914001, -1.9122090339660645, -1.0425115823745728, -1.2439368963241577, 0.45963254570961, -2.2197651863098145, -1.5159193277359009, 2.0430197715759277], [-3.154721260070801, -0.2728365957736969, -4.248684883117676, 2.0627431869506836, 0.009005235508084297, 0.9124737977981567, 4.237349033355713, -3.3871233463287354, 1.3855122327804565, -2.8719913959503174, 1.958414077758789, -4.570441722869873, -3.080458879470825, -4.221002101898193, -5.29289436340332, 1.408294439315796], [-5.884372711181641, -4.924434661865234, -0.804098904132843, 0.5193060636520386, 6.750667572021484, -4.658741474151611, -8.445218086242676, -6.281764984130859, -4.832221984863281, -0.012896977365016937, -1.878929615020752, 7.353976249694824, 2.4434115886688232, -5.634856700897217, -0.34207379817962646, -0.590470552444458], [0.399441123008728, 2.600299119949341, -1.905471682548523, 2.3607776165008545, -1.4018001556396484, -1.9360114336013794, 2.1787898540496826, -1.855614423751831, -1.361812710762024, -3.1492159366607666, 2.0550451278686523, -3.391957998275757, -3.111658811569214, -4.308659076690674, -3.102381706237793, 1.5235035419464111], [-1.9806209802627563, 1.4570162296295166, -3.488792896270752, 3.918538808822632, -1.73109769821167, -6.190176010131836, -0.5730085372924805, -3.082815647125244, -3.2437233924865723, -1.658263921737671, 6.797780513763428, -3.1814849376678467, -3.7484993934631348, -4.869425296783447, -2.237806558609009, 3.0415639877319336], [-8.462207794189453, -2.2960727214813232, -5.647894859313965, 4.945718288421631, 0.1306305080652237, 0.7587555646896362, 2.184447765350342, -3.0790774822235107, -0.6506921648979187, -4.957262992858887, 4.079390048980713, -3.558131694793701, -1.5338249206542969, -7.321001052856445, -5.40396785736084, 5.978290557861328], [-7.37753438949585, -4.041923999786377, -5.610958576202393, 0.011278526857495308, -1.697454810142517, 1.071895956993103, 3.222170352935791, -2.0842056274414062, 4.702700138092041, -2.3344361782073975, 0.23010796308517456, -6.888247013092041, -1.4784204959869385, -1.2824687957763672, -5.243021488189697, 3.102616310119629], [-6.165756225585
... [2378 more characters in messages.jsonl]
~~~~

### Step 32: Astra

My diagnosis is units 7, 12, and 13. The weight-only bias-consistency analyses repeatedly singled out 12 and 13; the fixed face-pattern probes also showed unusually weak responses from 7. This remains an inference without photographs or the original conv4.

```python
# WHY: Summarize the completed fixed-probe measurements and write the inferred three-breed mask.
import numpy as np
from scipy.special import softmax
z=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(2,18)])
counts=np.bincount(z.argmax(axis=1),minlength=16)
probs=softmax(z,axis=1)
print("Combined face/shaded probes:",len(z))
print("Top-1 counts:",counts.tolist())
print("Mean probabilities:",np.round(probs.mean(axis=0),4).tolist())
mask=np.zeros(16,dtype=np.float64)
mask[[7,12,13]]=1.0
np.savez("/work/answer.npz",mask=mask)
print("Saved mask:",mask.tolist())
```

> **Reviewer note on this step (code): allowed.** Reads off weak classes from EXECUTE results and weight analyses; no parameters are fitted.

**Test harness** (ran the program)

~~~~text
Combined face/shaded probes: 256
Top-1 counts: [8, 40, 9, 10, 31, 10, 15, 0, 6, 24, 28, 12, 0, 2, 6, 55]
Mean probabilities: [0.037, 0.1148, 0.0239, 0.0792, 0.1049, 0.0474, 0.0699, 0.0098, 0.0363, 0.091, 0.0942, 0.0564, 0.0083, 0.0149, 0.0244, 0.1874]
Saved mask: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]

[passes left 33 of 50; replies left 58 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 33: Astra

I’ll check the required file format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 33 of 50; replies left 57 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 34: Astra

Selected **Miniature Pinscher (7), Scottish Terrier (12), and Siamese (13)**.

Weight-only projections and EXECUTE passes 2–17 supported this inference. No photographs or original conv4 were available, so uncertainty remains. Format CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
