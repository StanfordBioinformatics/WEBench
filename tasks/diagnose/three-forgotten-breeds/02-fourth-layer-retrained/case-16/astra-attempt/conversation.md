# Conversation: Identify three breeds a classifier forgot (fourth layer retrained), case 16

| | |
|---|---|
| Task | [Identify three breeds a classifier forgot](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 46 |
| Test runs used | 24 of 50 |
| Thinking time | 29 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**Rule check (followed the rules):** All code is weight-only algebra, analytic moment propagation, fixed probe construction, or analysis of EXECUTE results. No forward pass outside EXECUTE and no fitting to behavior was found.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll start with weight statistics and class-aligned weight products. These computations do not evaluate the network on inputs.

```python
# WHY: Inspect the supplied tensors and save a local weight-only analysis copy.
import numpy as np, os
print(type(W), list(W.keys()))
np.savez('/work/weights.npz', **{k: np.asarray(v) for k,v in W.items()})
for k,v in W.items():
    v=np.asarray(v)
    print(k, v.shape, "mean/std/min/max", np.round([v.mean(),v.std(),v.min(),v.max()],5))
print("biases")
for k in ['conv3_b','conv4_b','conv5_b','conv6_b','fc1_b','fc2_b']:
    print(k, np.round(W[k],4))
```

> **Reviewer note on this step (code): allowed.** Weight statistics only.

**Test harness** (ran the program)

~~~~text
<class 'dict'> ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
conv1_w (32, 3, 3, 5) mean/std/min/max [-1.07000e-03  2.64200e-01 -1.12209e+00  1.28856e+00]
conv1_b (32,) mean/std/min/max [-0.04633  0.24156 -0.53891  0.59293]
conv2_w (64, 32, 5, 3) mean/std/min/max [-0.00311  0.03075 -0.15855  0.1763 ]
conv2_b (64,) mean/std/min/max [ 0.38036  0.71073 -1.61562  1.96447]
conv3_w (96, 64, 3, 3) mean/std/min/max [-0.00395  0.04103 -0.18388  0.29224]
conv3_b (96,) mean/std/min/max [ 0.50291  0.57991 -1.19274  2.12908]
conv4_w (96, 24, 3, 3) mean/std/min/max [-0.00493  0.10911 -0.51221  0.60304]
conv4_b (96,) mean/std/min/max [ 0.10248  1.07488 -2.60873  2.12123]
conv5_w (128, 96, 1, 7) mean/std/min/max [-0.00096  0.01786 -0.08979  0.09599]
conv5_b (128,) mean/std/min/max [ 0.34782  0.56957 -1.40669  1.66792]
conv6_w (128, 128, 7, 1) mean/std/min/max [-0.00033  0.02525 -0.13311  0.14906]
conv6_b (128,) mean/std/min/max [ 0.1447   0.71282 -1.46514  1.98176]
attn_q (128,) mean/std/min/max [ 0.06722  0.0772  -0.33934  0.19536]
fc1_w (128, 128) mean/std/min/max [-3.0000e-05  6.8630e-02 -2.2184e-01  2.7588e-01]
fc1_b (128,) mean/std/min/max [ 0.02638  0.06061 -0.11748  0.13752]
fc2_w (16, 128) mean/std/min/max [-0.01622  0.0772  -0.34858  0.14474]
fc2_b (16,) mean/std/min/max [ 0.00858  0.05137 -0.07154  0.11367]
biases
conv3_b [ 1.0203  0.3477  0.1649  1.1106  0.2829  1.3484  1.4594  0.8432  0.552
  0.183   0.0288 -0.0724 -0.3681  0.2189  1.7086  0.7132  0.246   1.0271
  1.0474  0.6183  0.4563  0.0819  0.8558  0.7925  0.1459 -0.06   -0.526
  0.0078  0.5602  0.0438 -0.1985  0.3619  0.4303 -0.2612  0.4896  0.3834
  0.835   0.9258 -0.0551  0.2035 -0.3762  1.1808  0.4025  1.4001  0.3584
  0.1621  0.5852  0.5237  0.4116  0.9679 -0.5388  2.1291  1.405   1.1438
  1.3086 -0.2869  0.1271  0.876   0.5151 -0.103   0.7754  0.4095 -0.7658
  0.2479  1.2699  0.9997  0.5948 -1.0382  1.4002  1.0016  0.6555 -0.3076
 -0.0761  0.761   0.7402  0.3358  0.8298  0.325   0.89   -1.1927  0.9561
  0.1201  0.8213  0.2692  0.5821  0.5343  0.0883  0.7276  1.0296  1.1217
  1.0537  0.6198  1.1985  0.3683  0.4932  0.294 ]
conv4_b [-0.3751 -2.6087  0.9396 -2.3688 -0.7436  0.8983 -0.5282  0.1437  1.7206
  0.9411 -0.5069  1.6859  0.3886 -1.0169 -0.5366 -0.5902  0.8932  2.0261
  0.6479 -0.1387  1.8331 -0.4092 -1.2077  0.5976 -1.2653 -0.667   1.0957
  0.546   1.2182 -1.1977 -0.0798  0.1433 -1.0719 -0.431  -0.6611  0.299
 -0.3858  0.9022 -1.5725  1.4146 -1.5188  1.5954  0.2564  0.9642  0.3522
  2.1212  1.0204 -1.3289  0.2373 -0.2368 -0.9184  0.9118  0.0521  0.0416
  1.5077  0.5915  1.0702  0.2399  0.2767  1.0211 -0.109   0.9541 -0.6014
  1.6846  0.2782 -0.0273 -0.6894  1.0414  0.3528 -0.9654 -0.7234 -0.8696
 -0.8178 -1.8584 -0.3763 -0.8293 -1.3848  1.8761 -0.3478  0.3281 -0.0318
 -0.4036  1.6269  0.6352  1.2207 -0.7471 -2.182   0.7733  2.0032  2.0587
 -0.5636 -1.423
... [3388 more characters in messages.jsonl]
~~~~

### Step 2: Astra

I’ll examine how conv4’s bias and spatially averaged weights align with the fixed classifier head. These are weight products, not forward passes or activation estimates.

```python
# WHY: Measure class-aligned directions in conv4 using only fixed downstream weights.
import numpy as np
w=np.load('/work/weights.npz')
A=w['conv4_w']
B=A.sum((2,3))
D=np.zeros((96,96))
for g in range(4): D[g*24:(g+1)*24,g*24:(g+1)*24]=B[g*24:(g+1)*24]
C5=w['conv5_w'].sum((2,3))
C6=w['conv6_w'].sum((2,3))
F1=w['fc1_w']; F2=w['fc2_w']
F2=F2-F2.mean(0)
print("conv4 singular values",np.round(np.linalg.svd(A.reshape(96,-1),compute_uv=False)[:30],3))
print("conv4 spatial-DC fraction",np.sum(A.mean((2,3))**2)*9/np.sum(A**2))
print("class order 0..15")
for mode in ['signed','fc2pos','allpos','fc1pos']:
    if mode=='signed': P=F2@F1@C6@C5
    if mode=='fc2pos': P=np.maximum(F2,0)@F1@C6@C5
    if mode=='allpos': P=np.maximum(F2,0)@np.maximum(F1,0)@np.maximum(C6,0)@C5
    if mode=='fc1pos': P=F2@np.maximum(F1,0)@C6@C5
    P-=P.mean(0)
    P/=np.linalg.norm(P,axis=1,keepdims=True)
    print('\n',mode)
    for name,v in [('b4',w['conv4_b']),('rowsum4',D.sum(1)),('b+sum',w['conv4_b']+D.sum(1)),('rownorm4',np.linalg.norm(A.reshape(96,-1),axis=1))]:
        score=P@v
        print(name,np.round(score,3),'lowest',np.argsort(score)[:6])
np.savez('/work/linear_products.npz',D=D,C5=C5,C6=C6,F1=F1,F2=F2)
print('row-sum4',np.round(D.sum(1),3))
print('b4 rowsum correlation',np.corrcoef(w['conv4_b'],D.sum(1))[0,1])
```

> **Reviewer note on this step (code): allowed.** Products of weight matrices projected onto conv4 bias and row sums.

**Test harness** (ran the program)

~~~~text
conv4 singular values [3.299 3.177 3.092 3.033 2.987 2.831 2.758 2.666 2.605 2.561 2.54  2.473
 2.44  2.417 2.333 2.289 2.248 2.2   2.12  2.102 2.06  2.027 2.013 1.944
 1.934 1.876 1.839 1.801 1.769 1.73 ]
conv4 spatial-DC fraction 0.31526360698417577
class order 0..15

 signed
b4 [-6.126 -5.953 -1.087 -0.726  3.89  -1.64   3.966  1.471  6.31   5.505
  0.627 -0.553 -1.553 -1.836 -4.379  1.391] lowest [ 0  1 14 13  5 12]
rowsum4 [ 10.469  10.126  -1.217   0.819  -7.967   4.455  -9.312   0.729 -12.181
  -8.095  -3.332   1.334   4.943   0.845  11.2    -0.598] lowest [ 8  6  9  4 10  2]
b+sum [ 4.342  4.172 -2.304  0.093 -4.076  2.815 -5.346  2.2   -5.871 -2.59
 -2.705  0.782  3.39  -0.991  6.821  0.793] lowest [ 8  6  4 10  9  2]
rownorm4 [ 2.134 -0.156  1.155 -0.533 -0.1    0.929 -1.073 -2.184 -1.178 -2.986
  1.063  0.85   0.617  3.221 -0.611 -0.142] lowest [ 9  7  8  6 14  3]

 fc2pos
b4 [-6.168 -5.765 -1.082 -0.256  2.968 -1.381  4.254  1.283  6.213  4.612
  1.503  0.577 -1.249 -2.014 -4.315  1.176] lowest [ 0  1 14 13  5 12]
rowsum4 [ 10.6    10.032  -1.223  -0.422  -5.82    2.96   -9.292   1.026 -12.225
  -6.756  -4.743  -0.926   4.494   1.197  11.369   0.207] lowest [ 8  6  9  4 10  2]
b+sum [ 4.432  4.267 -2.305 -0.678 -2.852  1.578 -5.037  2.309 -6.012 -2.144
 -3.241 -0.349  3.244 -0.817  7.054  1.384] lowest [ 8  6 10  4  2  9]
rownorm4 [ 2.228 -0.4    1.249 -0.22   0.021  1.185 -1.371 -2.324 -1.241 -3.15
  0.785  0.442  0.315  2.989 -0.506  0.068] lowest [ 9  7  6  8 14  1]

 allpos
b4 [-6.378 -6.087 -1.804  0.091  2.589 -2.673  4.966  0.223  5.998  4.755
  2.199 -0.734  1.15  -2.008 -2.574 -0.877] lowest [ 0  1  5 14 13  2]
rowsum4 [ 9.451  6.801 -0.689 -1.358 -4.977  2.096 -8.822  0.251 -8.188 -5.155
 -4.679 -0.017  2.876  1.072  9.645  1.217] lowest [ 6  8  9  4 10  3]
b+sum [ 3.073  0.714 -2.493 -1.266 -2.387 -0.577 -3.857  0.473 -2.19  -0.4
 -2.48  -0.751  4.025 -0.936  7.071  0.34 ] lowest [ 6  2 10  4  8  3]
rownorm4 [ 3.435  4.432  2.806  0.947  0.388  4.517 -2.461  0.998 -5.147 -5.354
 -0.317  2.448 -5.256  3.741 -3.889  2.796] lowest [ 9 12  8 14  6 10]

 fc1pos
b4 [-6.047 -5.474 -1.632 -1.142  3.724 -2.255  4.323  0.965  6.319  5.751
  0.762 -0.972 -0.575 -0.954 -4.517  1.12 ] lowest [ 0  1 14  5  2  3]
rowsum4 [ 10.465   9.7    -0.061   2.445  -8.06    6.595 -10.503   1.846 -12.372
  -8.938  -3.618   1.978   1.941  -0.982  11.114  -0.35 ] lowest [ 8  6  9  4 10 13]
b+sum [ 4.417  4.226 -1.693  1.303 -4.337  4.34  -6.18   2.811 -6.054 -3.187
 -2.856  1.006  1.366 -1.936  6.597  0.77 ] lowest [ 6  8  4  9 10 13]
rownorm4 [ 1.952 -0.912  0.918 -1.433  0.565 -0.406 -0.117 -2.558 -0.838 -2.49
  1.108  0.904  2.151  3.629  0.237  0.152] lowest [7 9 3 1 8 5]
row-sum4 [-3.118  6.091 -0.214  4.615  1.744 -1.404  1.402  1.859 -1.706 -0.827
 -3.854 -7.593 -1.571 -0.694  1.161  0.418 -3.259 -3.473  0.32  -2.679
 -4.326 -1.251  1.99  -2.104  2.434 -0.162 -3.822 -2.732 -1.541 -0.576
 -1.534  0.394 -3.444 -1.27  -0.02   1.473  1.886 -2.124 -1
... [529 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The conv4 bias largely cancels its weight sums, as expected from folded batch normalization. I’ll use the unchanged layers’ bias–weight relationships to look for deviations from that cancellation.

```python
# WHY: Solve weight-only normalization identities; no network inputs or activations are evaluated.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load('/work/weights.npz')
def spatial(wgt,H,W,dil=1):
    kh,kw=wgt.shape[-2:]
    fy=1-np.abs((np.arange(kh)-kh//2)*dil)/H
    fx=1-np.abs((np.arange(kw)-kw//2)*dil)/W
    return np.einsum('oiyx,y,x->oi',wgt,fy,fx)
C3=spatial(w['conv3_w'],16,16,2)
C4=spatial(w['conv4_w'],8,8)
D=np.zeros((96,96))
for g in range(4):D[g*24:g*24+24,g*24:g*24+24]=C4[g*24:g*24+24]
C5=spatial(w['conv5_w'],8,8)
C6=spatial(w['conv6_w'],8,8)
F2=w['fc2_w']-w['fc2_w'].mean(0)
P=F2@w['fc1_w']@C6@C5
P/=np.linalg.norm(P,axis=1,keepdims=True)
n3=np.linalg.norm(w['conv3_w'].reshape(96,-1),axis=1)
n3/=n3.mean()
results={}
for ridge in [0,.001,.01,.1]:
    M=np.vstack([C5,np.eye(96)*np.sqrt(ridge)])
    target=np.r_[-w['conv5_b'],np.ones(96)*np.sqrt(ridge)]
    mu4=lsq_linear(M,target,bounds=(0,np.inf),tol=1e-10).x
    results[str(ridge)]=mu4
    print("mu4 prior ridge",ridge,"range/mean/std",np.round([mu4.min(),mu4.max(),mu4.mean(),mu4.std()],3),
          "rms BN residual",np.sqrt(np.mean((C5@mu4+w['conv5_b'])**2)))
    print("mu4",np.round(mu4,2))
    print("correlation n3",np.corrcoef(n3,mu4)[0,1])
    for ratio in [.5,.7,.9,1.1]:
        score=P@(w['conv4_b']+D@(mu4*ratio))
        print("ratio",ratio, np.round(score,2),"lowest",np.argsort(score)[:6])
for s in [.4,.6,.8,1.0,1.2,1.4]:
    v=w['conv4_b']+D@(s*n3)
    print("n3 scale",s,np.round(P@v,2),"lowest",np.argsort(P@v)[:6])
np.savez('/work/bn_stats.npz',C3=C3,D=D,C5=C5,C6=C6,P=P,n3=n3,**{'mu4_'+k:v for k,v in results.items()})
```

> **Reviewer note on this step (code): allowed.** Least squares between weight tensors (folded BN identity), with no network behavior involved.

**Test harness** (ran the program)

~~~~text
mu4 prior ridge 0 range/mean/std [0.    1.58  0.749 0.382] rms BN residual 0.028609578985634713
mu4 [1.27 0.18 1.36 0.9  0.24 0.33 1.23 0.73 1.06 0.66 1.22 0.6  0.75 0.82
 1.12 1.41 0.29 1.16 1.58 0.88 0.21 0.72 0.42 0.4  1.39 0.84 0.46 0.04
 0.39 0.8  0.5  0.34 0.   0.95 0.33 0.72 1.15 0.59 0.4  1.21 1.   1.27
 1.31 0.58 1.12 0.79 0.5  0.96 0.35 0.   0.84 0.94 0.82 0.63 0.36 0.97
 0.74 0.49 0.16 0.39 0.64 1.56 1.25 0.84 0.23 0.99 0.91 0.63 1.26 0.26
 1.32 0.7  0.24 1.43 0.56 0.38 1.13 0.19 1.14 1.05 0.47 0.81 0.49 0.9
 1.12 1.07 0.82 0.78 1.06 0.49 0.38 0.71 0.67 0.31 0.7  0.53]
correlation n3 0.04944493476510476
ratio 0.5 [-2.66 -2.85 -1.63  0.05  1.63 -0.28  0.96  1.74  2.39  2.59 -0.7   0.45
  0.56 -1.27 -0.73  0.65] lowest [ 1  0  2 13 14 10]
ratio 0.7 [-1.25 -1.7  -1.83 -0.17  0.66  0.63 -0.33  1.7   0.79  1.55 -1.08  0.64
  1.16 -1.22  0.74  0.8 ] lowest [ 2  1  0 13 10  6]
ratio 0.9 [ 0.15 -0.54 -2.03 -0.39 -0.31  1.53 -1.62  1.65 -0.8   0.52 -1.47  0.84
  1.76 -1.18  2.22  0.95] lowest [ 2  6 10 13  8  1]
ratio 1.1 [ 1.55  0.61 -2.23 -0.61 -1.28  2.43 -2.91  1.61 -2.39 -0.51 -1.85  1.03
  2.36 -1.13  3.69  1.1 ] lowest [ 6  8  2 10  4 13]
mu4 prior ridge 0.001 range/mean/std [0.    1.514 0.751 0.338] rms BN residual 0.028813644458369737
mu4 [1.19 0.26 1.27 0.89 0.3  0.39 1.16 0.74 1.03 0.61 1.18 0.59 0.81 0.81
 1.09 1.31 0.29 1.06 1.51 0.91 0.33 0.77 0.38 0.47 1.3  0.83 0.46 0.13
 0.44 0.85 0.53 0.43 0.   0.86 0.34 0.66 1.11 0.69 0.43 1.16 0.97 1.19
 1.23 0.66 1.05 0.77 0.49 0.86 0.43 0.06 0.8  0.89 0.79 0.69 0.43 0.93
 0.74 0.54 0.17 0.44 0.66 1.46 1.24 0.84 0.3  1.   0.86 0.68 1.18 0.38
 1.26 0.69 0.36 1.41 0.58 0.44 1.1  0.3  1.13 1.   0.52 0.8  0.5  0.86
 1.11 1.02 0.79 0.77 1.08 0.55 0.45 0.72 0.7  0.38 0.7  0.6 ]
correlation n3 0.06744982268691717
ratio 0.5 [-2.66 -2.83 -1.53  0.04  1.62 -0.34  1.01  1.66  2.42  2.59 -0.59  0.37
  0.44 -1.19 -0.8   0.64] lowest [ 1  0  2 13 14 10]
ratio 0.7 [-1.26 -1.67 -1.7  -0.19  0.64  0.54 -0.26  1.58  0.83  1.56 -0.93  0.53
  0.99 -1.11  0.64  0.77] lowest [ 2  1  0 13 10  6]
ratio 0.9 [ 0.15 -0.5  -1.86 -0.41 -0.34  1.41 -1.53  1.51 -0.75  0.53 -1.27  0.69
  1.54 -1.03  2.09  0.91] lowest [ 2  6 10 13  8  1]
ratio 1.1 [ 1.55  0.66 -2.02 -0.64 -1.31  2.29 -2.8   1.43 -2.33 -0.49 -1.61  0.86
  2.09 -0.94  3.54  1.05] lowest [ 6  8  2 10  4 13]
mu4 prior ridge 0.01 range/mean/std [0.127 1.337 0.764 0.218] rms BN residual 0.032239986057046005
mu4 [1.07 0.48 0.98 0.81 0.5  0.61 0.98 0.76 0.85 0.52 1.08 0.61 0.92 0.77
 0.99 1.13 0.39 0.85 1.34 0.96 0.61 0.87 0.34 0.69 1.05 0.78 0.5  0.42
 0.68 0.87 0.63 0.62 0.13 0.69 0.48 0.51 0.96 0.9  0.56 1.02 0.86 0.98
 1.03 0.82 0.85 0.7  0.41 0.6  0.64 0.37 0.72 0.81 0.75 0.85 0.64 0.83
 0.77 0.69 0.27 0.61 0.69 1.21 1.13 0.83 0.49 1.03 0.71 0.78 0.91 0.63
 1.11 0.73 0.72 1.19 0.61 0.65 0.95 0.59 0.99 0.81 0.68 0.78 0.55 0.75
 1.   0.88 0.74 0.73 1.07 0.78 0.63 0.8  0.81 0.66 0.78 0.77]
correlation n3 0.14037599611557633
ratio 0.5 [-2.75 -2.79 -1.33  0.04  1
... [2578 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll also check whether conv4 disproportionately opposes particular class directions through the residual connection. This is independent of the bias-cancellation analysis.

```python
# WHY: Compute residual-path gains and alignments from weight matrices only.
import numpy as np
w=np.load('/work/weights.npz'); s=np.load('/work/bn_stats.npz')
D=s['D']; C5=s['C5']; C6=s['C6']
F2=w['fc2_w']-w['fc2_w'].mean(0)
names=['signed','fc2pos','fc1pos','positive_paths']
for mode in names:
    A=F2 if mode!='fc2pos' else np.maximum(F2,0)
    B=w['fc1_w'] if mode not in ['fc1pos','positive_paths'] else np.maximum(w['fc1_w'],0)
    C=C6 if mode!='positive_paths' else np.maximum(C6,0)
    P=A@B@C@C5
    P-=P.mean(0); P/=np.linalg.norm(P,axis=1,keepdims=True)
    print('\n',mode)
    for label,score in [
        ('rayleigh',np.einsum('ji,ji->j',P@D,P)),
        ('residual_gain',np.linalg.norm(P@(np.eye(96)+D),axis=1)),
        ('block_gain',np.linalg.norm(P@D,axis=1)),
        ('diag',P**2@np.diag(D)),
        ('sym_neg',None)]:
        if score is None:
            eig,V=np.linalg.eigh((D+D.T)/2)
            score=(P@V)**2@np.maximum(-eig,0)
        print(label,np.round(score,3),'lowest',np.argsort(score)[:6],'highest',np.argsort(-score)[:6])
    R=np.zeros((96,96))
    A4=w['conv4_w']
    for g in range(4):
        idx=slice(g*24,(g+1)*24)
        T=A4[idx].reshape(24,-1)
        R[idx,idx]=T@T.T
    print('kernel norm by class',np.round(np.sqrt(np.einsum('ji,ji->j',P@R,P)),3))
print('head norms',np.round(np.linalg.norm(F2,axis=1),3))
print('head biases',np.round(w['fc2_b'],3))
print('diag D',np.round(np.diag(D),2))
```

> **Reviewer note on this step (code): allowed.** Weight-only gains and eigen-analysis.

**Test harness** (ran the program)

~~~~text

 signed
rayleigh [0.734 0.359 1.523 1.005 1.128 1.205 0.845 0.916 0.648 0.772 1.627 1.614
 1.307 0.686 0.742 1.438] lowest [ 1  8 13  0 14  9] highest [10 11  2 15 12  5]
residual_gain [2.954 2.849 3.46  3.141 3.517 3.266 2.902 3.235 2.774 2.945 3.525 3.615
 3.276 3.065 2.985 3.578] lowest [ 8  1  6  9  0 14] highest [11 15 10  4  2 12]
block_gain [2.501 2.529 2.815 2.618 3.018 2.693 2.394 2.763 2.323 2.476 2.858 2.974
 2.668 2.65  2.535 2.988] lowest [ 8  6  9  0  1 14] highest [ 4 15 11 10  2  7]
diag [0.277 0.337 0.329 0.294 0.307 0.308 0.293 0.31  0.346 0.283 0.338 0.315
 0.331 0.296 0.391 0.316] lowest [ 0  9  6  3 13  4] highest [14  8 10  1 12  2]
sym_neg [0.374 0.579 0.239 0.329 0.359 0.218 0.275 0.39  0.376 0.358 0.175 0.215
 0.26  0.482 0.361 0.272] lowest [10 11  5  2 12 15] highest [ 1 13  7  8  0 14]
kernel norm by class [1.712 1.72  1.866 1.728 1.874 1.822 1.69  1.858 1.59  1.663 1.834 1.967
 1.715 1.804 1.636 1.796]

 fc2pos
rayleigh [0.734 0.387 1.669 1.086 1.316 1.124 0.858 0.899 0.674 0.963 1.589 1.66
 1.263 0.76  0.739 1.447] lowest [ 1  8  0 14 13  6] highest [ 2 11 10 15  4 12]
residual_gain [2.922 2.896 3.606 3.233 3.646 3.212 2.91  3.226 2.812 3.029 3.477 3.75
 3.273 3.124 2.97  3.575] lowest [ 8  1  6  0 14  9] highest [11  4  2 15 10 12]
block_gain [2.464 2.571 2.943 2.699 3.108 2.658 2.398 2.759 2.358 2.5   2.813 3.122
 2.68  2.691 2.519 2.981] lowest [ 8  6  0  9 14  1] highest [11  4 15  2 10  7]
diag [0.279 0.336 0.319 0.3   0.299 0.307 0.285 0.304 0.332 0.288 0.351 0.308
 0.325 0.3   0.394 0.326] lowest [ 0  6  9  4  3 13] highest [14 10  1  8 15 12]
sym_neg [0.361 0.578 0.217 0.314 0.323 0.247 0.267 0.397 0.361 0.304 0.173 0.227
 0.276 0.458 0.351 0.255] lowest [10  2 11  5 15  6] highest [ 1 13  7  0  8 14]
kernel norm by class [1.699 1.732 1.892 1.753 1.934 1.801 1.683 1.862 1.61  1.725 1.799 2.002
 1.718 1.806 1.627 1.81 ]

 fc1pos
rayleigh [0.749 0.306 1.48  0.768 1.091 1.335 0.817 0.903 0.601 0.658 1.626 1.63
 1.116 0.671 0.794 1.428] lowest [ 1  8  9 13  0  3] highest [11 10  2 15  5 12]
residual_gain [2.983 2.875 3.441 2.944 3.533 3.378 2.887 3.272 2.774 2.853 3.528 3.62
 3.092 3.15  2.941 3.542] lowest [ 8  9  1  6 14  3] highest [11 15  4 10  2  5]
block_gain [2.53  2.58  2.807 2.476 3.05  2.782 2.388 2.811 2.344 2.414 2.862 2.974
 2.516 2.753 2.461 2.948] lowest [ 8  6  9 14  3 12] highest [ 4 11 15 10  7  2]
diag [0.275 0.328 0.325 0.285 0.309 0.321 0.31  0.301 0.352 0.305 0.341 0.319
 0.361 0.255 0.382 0.31 ] lowest [13  0  3  7  9  4] highest [14 12  8 10  1  2]
sym_neg [0.377 0.607 0.253 0.372 0.383 0.186 0.289 0.392 0.402 0.38  0.174 0.196
 0.334 0.485 0.319 0.267] lowest [10  5 11  2 15  6] highest [ 1 13  8  7  4  9]
kernel norm by class [1.718 1.73  1.848 1.707 1.87  1.846 1.677 1.877 1.592 1.621 1.832 1.964
 1.665 1.822 1.6   1.79 ]

 positive_paths
rayleigh [0.771 0.266 1.169 0.299 1.007 0.477 0.643 0.849 0.55  0.398 1.59  1.724
 0.082 0.687 0.06  1.363] lowest [14 12  1  3  9  5] highest [11 10
... [1690 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll quantify the normalization residual after removing a shared scale, and inspect conv4’s spatial modes. A class-specific anomaly should be more informative than a general shift affecting many classes.

```python
# WHY: Analyze weight-only normalization residuals and conv4 spatial structure.
import numpy as np
w=np.load('/work/weights.npz'); s=np.load('/work/bn_stats.npz')
D=s['D']; b=w['conv4_b']; P=s['P']
priors={'ones':np.ones(96),'norm3':s['n3'],
        'mu4lo':s['mu4_0.001'],'mu4hi':s['mu4_0.1']}
for name,m in priors.items():
    u=D@m
    scale=-b@u/(u@u)
    res=b+scale*u
    print(name,'optimal scale',round(scale,3),'rms',round(np.linalg.norm(res)/np.sqrt(96),3))
    print('class residual',np.round(P@res,3),'lowest',np.argsort(P@res)[:8])
    # Remove the nuisance direction from the class contrasts as well.
    Q=P-(P@u)[:,None]*u[None,:]/(u@u)
    score=(Q@b)/np.linalg.norm(Q,axis=1)
    print('direction-normalized',np.round(score,3),'lowest',np.argsort(score)[:8])
A=w['conv4_w']
for name,T in [('DC',np.ones((3,3))/3),
               ('center-surround',(np.eye(3)[1,:,None]*np.eye(3)[1,None,:]-np.ones((3,3))/9)),
               ('horizontal',np.tile([-1,0,1],(3,1))/np.sqrt(6)),
               ('vertical',np.tile(np.array([-1,0,1])[:,None],(1,3))/np.sqrt(6))]:
    M=np.einsum('oiyx,yx->oi',A,T)
    V=np.zeros((96,96))
    for g in range(4):V[g*24:g*24+24,g*24:g*24+24]=M[g*24:g*24+24]
    print(name,'energy',round(np.sum(M*M),3))
    print('class gain',np.round(np.linalg.norm(P@V,axis=1),3))
    print('class rayleigh',np.round(np.einsum('ji,ji->j',P@V,P),3))
print('conv layers spatial DC fraction')
for i in range(1,7):
    A=w[f'conv{i}_w']
    print(i,np.sum(A.mean((2,3))**2)*A.shape[2]*A.shape[3]/np.sum(A*A))
```

> **Reviewer note on this step (code): allowed.** Weight-only projections and spatial filters.

**Test harness** (ran the program)

~~~~text
ones optimal scale 0.337 rms 0.768
class residual [-3.289 -3.128 -1.424  0.077  1.937 -0.901  1.736  1.729  3.054  3.14
 -0.446  0.101  0.072 -1.19  -1.4    0.74 ] lowest [ 0  1  2 14 13  5 10 12]
direction-normalized [-3.566 -3.341 -1.425  0.077  2.021 -0.924  1.84   1.73   3.412  3.264
 -0.448  0.101  0.073 -1.19  -1.532  0.742] lowest [ 0  1 14  2 13  5 10 12]
norm3 optimal scale 0.356 rms 0.741
class residual [-2.961 -2.804 -1.237 -0.066  1.687 -0.885  1.667  1.442  2.789  2.919
 -0.256 -0.087 -0.076 -0.884 -1.279  0.767] lowest [ 0  1 14  2  5 13 10 11]
direction-normalized [-3.257 -3.033 -1.237 -0.067  1.773 -0.906  1.765  1.444  3.151  3.052
 -0.256 -0.087 -0.076 -0.886 -1.401  0.769] lowest [ 0  1 14  2  5 13 10 11]
mu4lo optimal scale 0.369 rms 0.825
class residual [-3.578 -3.595 -1.427  0.19   2.258 -0.916  1.849  1.706  3.455  3.269
 -0.365  0.265  0.078 -1.246 -1.752  0.544] lowest [ 1  0 14  2 13  5 10 12]
direction-normalized [-3.867 -3.787 -1.428  0.19   2.341 -0.943  1.969  1.706  3.821  3.403
 -0.367  0.266  0.079 -1.247 -1.904  0.544] lowest [ 0  1 14  2 13  5 10 12]
mu4hi optimal scale 0.442 rms 0.759
class residual [-3.153 -3.043 -1.308  0.066  1.935 -0.857  1.705  1.491  2.968  2.988
 -0.318  0.135 -0.046 -1.022 -1.446  0.633] lowest [ 0  1 14  2 13  5 10 12]
direction-normalized [-3.44  -3.259 -1.308  0.066  2.017 -0.879  1.807  1.493  3.328  3.122
 -0.319  0.135 -0.046 -1.023 -1.574  0.634] lowest [ 0  1 14  2 13  5 10 12]
DC energy 77.979
class gain [0.991 1.007 1.101 1.034 1.197 1.066 0.947 1.079 0.925 0.971 1.117 1.179
 1.045 1.038 1.005 1.173]
class rayleigh [0.283 0.131 0.584 0.388 0.437 0.463 0.327 0.349 0.254 0.304 0.626 0.632
 0.506 0.262 0.286 0.557]
center-surround energy 12.084
class gain [0.38  0.366 0.408 0.359 0.348 0.386 0.338 0.392 0.311 0.326 0.384 0.372
 0.359 0.372 0.294 0.365]
class rayleigh [0.066 0.087 0.175 0.087 0.082 0.121 0.083 0.087 0.029 0.045 0.155 0.076
 0.082 0.078 0.061 0.111]
horizontal energy 40.181
class gain [0.617 0.692 0.661 0.564 0.685 0.62  0.565 0.702 0.562 0.655 0.663 0.739
 0.6   0.722 0.531 0.585]
class rayleigh [ 0.023  0.044 -0.032  0.072 -0.055  0.025 -0.013 -0.019  0.045  0.004
  0.052  0.052  0.073 -0.01   0.005  0.037]
vertical energy 49.274
class gain [0.868 0.756 0.996 0.845 0.862 0.865 0.899 0.904 0.793 0.821 0.946 0.946
 0.82  0.867 0.776 0.803]
class rayleigh [ 0.082 -0.052 -0.225  0.114 -0.028  0.047  0.141 -0.17   0.074  0.031
 -0.226 -0.259 -0.114  0.07   0.08   0.024]
conv layers spatial DC fraction
1 0.06072001329525437
2 0.343288028415644
3 0.2375643816476229
4 0.31526360698417577
5 0.39544820707992473
6 0.3572146068616449

[passes left 50 of 50; replies left 85 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 6: Astra

The simple diagnostics do not yet identify a clear trio. I’ll check whether the residual-path findings persist across spatial frequencies rather than relying only on spatial averages.

```python
# WHY: Analyze Fourier symbols of convolution weights and their class-aligned residual gains.
import numpy as np
w=np.load('/work/weights.npz')
F2=w['fc2_w']-w['fc2_w'].mean(0)
H=F2@w['fc1_w']
def symbol(A,fy,fx):
    kh,kw=A.shape[-2:]
    ph=np.exp(1j*((np.arange(kh)-kh//2)[:,None]*fy+(np.arange(kw)-kw//2)[None,:]*fx))
    return np.einsum('oiyx,yx->oi',A,ph)
out=[]
for fy in [0,np.pi/8,np.pi/4,np.pi/2,np.pi]:
    for fx in [0,np.pi/8,np.pi/4,np.pi/2,np.pi]:
        P=H@symbol(w['conv6_w'],fy,fx)@symbol(w['conv5_w'],fy,fx)
        P/=np.linalg.norm(P,axis=1,keepdims=True)
        T=symbol(w['conv4_w'],fy,fx)
        D=np.zeros((96,96),complex)
        for g in range(4):D[g*24:g*24+24,g*24:g*24+24]=T[g*24:g*24+24]
        ray=np.real(np.sum((P@D)*P.conj(),axis=1))
        gain=np.linalg.norm(P@(np.eye(96)+D),axis=1)
        norm=np.linalg.norm(P@D,axis=1)
        out.append((fy,fx,ray,gain,norm))
for group,select in [
    ('DC',[0]),
    ('low',[i for i,t in enumerate(out) if 0<t[0]+t[1]<=np.pi/2]),
    ('high',[i for i,t in enumerate(out) if t[0]+t[1]>np.pi/2]),
    ('all',list(range(25)))]:
    print('\n',group)
    for k,name in [(2,'ray'),(3,'gain'),(4,'norm')]:
        v=np.array([out[i][k] for i in select])
        print(name,'mean',np.round(v.mean(0),3),'low',np.argsort(v.mean(0))[:7])
        ranks=np.argsort(np.argsort(v,axis=1),axis=1)
        print('mean rank',np.round(ranks.mean(0),2))
np.savez('/work/fourier_stats.npz',freq=np.array([[r[0],r[1]] for r in out]),
         ray=np.array([r[2] for r in out]),gain=np.array([r[3] for r in out]),norm=np.array([r[4] for r in out]))
```

> **Reviewer note on this step (code): allowed.** Fourier symbols of the kernels are weight computations.

**Test harness** (ran the program)

~~~~text

 DC
ray mean [0.845 0.318 1.722 1.085 1.247 1.308 0.929 1.143 0.835 0.908 1.876 1.857
 1.555 0.874 0.94  1.574] low [ 1  8  0 13  9  6 14]
mean rank [ 2.  0. 13.  7.  9. 10.  5.  8.  1.  4. 15. 14. 11.  3.  6. 12.]
gain mean [3.401 3.286 3.949 3.556 4.129 3.755 3.318 3.795 3.25  3.307 4.045 4.145
 3.791 3.604 3.54  4.066] low [ 8  1  9  6  0 14  3]
mean rank [ 4.  1. 11.  6. 14.  8.  3. 10.  0.  2. 12. 15.  9.  7.  5. 13.]
norm mean [2.979 3.027 3.339 3.078 3.681 3.238 2.855 3.334 2.81  2.85  3.408 3.531
 3.203 3.2   3.106 3.519] low [ 8  9  6  0  1  3 14]
mean rank [ 3.  4. 11.  5. 15.  9.  2. 10.  0.  1. 12. 14.  8.  7.  6. 13.]

 low
ray mean [1.078 0.938 1.157 1.109 1.278 1.159 1.107 1.033 0.96  0.979 1.242 1.348
 0.98  0.756 1.034 1.121] low [13  1  8  9 12  7 14]
mean rank [ 7.3  5.   8.6  8.1 11.9  9.2  8.7  7.1  5.5  6.   9.5 12.5  4.3  1.4
  7.2  7.7]
gain mean [3.358 3.405 3.458 3.417 3.65  3.35  3.403 3.395 3.338 3.363 3.435 3.59
 3.288 3.241 3.451 3.422] low [13 12  8  5  0  9  7]
mean rank [ 6.7  7.5  8.4  8.2 13.6  5.8  7.5  7.1  6.2  5.6  7.6 12.1  3.8  2.6
  9.4  7.9]
norm mean [2.849 2.954 2.943 2.909 3.127 2.813 2.893 2.911 2.867 2.89  2.889 3.037
 2.807 2.825 2.974 2.911] low [12  5 13  0  8 10  9]
mean rank [ 5.8  8.8  8.1  8.  13.5  3.8  7.2  7.4  7.4  5.9  6.7 11.4  3.8  4.4
 10.3  7.5]

 high
ray mean [0.218 0.214 0.258 0.189 0.244 0.16  0.231 0.129 0.246 0.265 0.188 0.249
 0.154 0.138 0.184 0.223] low [ 7 13 12  5 14 10  3]
mean rank [7.21 7.57 8.07 7.86 8.07 6.36 7.57 5.71 8.43 8.86 6.79 8.36 6.36 5.93
 7.79 9.07]
gain mean [2.083 2.063 2.1   2.049 2.104 2.007 2.107 2.011 2.137 2.131 2.049 2.131
 2.035 2.048 2.08  2.068] low [ 5  7 12 13 10  3  1]
mean rank [ 7.43  7.86  8.07  6.79  7.86  5.21  8.57  5.5  10.21  8.79  6.43  9.14
  6.14  6.36  8.29  7.36]
norm mean [1.73  1.693 1.71  1.688 1.73  1.671 1.753 1.673 1.769 1.747 1.689 1.759
 1.69  1.713 1.728 1.684] low [ 5  7 15  3 10 12  1]
mean rank [7.14 6.86 7.21 7.07 8.07 5.79 8.79 6.29 9.64 8.21 6.43 9.43 7.14 7.71
 8.43 5.79]

 all
ray mean [0.587 0.508 0.676 0.593 0.698 0.606 0.609 0.531 0.555 0.576 0.677 0.753
 0.54  0.415 0.554 0.636] low [13  1  7 12 14  8  9]
mean rank [ 7.04  6.24  8.48  7.92  9.64  7.64  7.92  6.36  6.96  7.52  8.2  10.24
  5.72  4.    7.48  8.64]
gain mean [2.645 2.649 2.717 2.657 2.803 2.614 2.674 2.636 2.662 2.671 2.683 2.795
 2.607 2.588 2.686 2.69 ] low [13 12  5  7  0  1  3]
mean rank [ 7.    7.44  8.32  7.32 10.4   5.56  7.92  6.32  8.2   7.24  7.12 10.56
  5.32  4.88  8.6   7.8 ]
norm mean [2.228 2.251 2.268 2.232 2.367 2.191 2.253 2.235 2.25  2.249 2.238 2.341
 2.197 2.217 2.282 2.248] low [ 5 12 13  0  3  7 10]
mean rank [ 6.44  7.52  7.72  7.36 10.52  5.12  7.88  6.88  8.36  7.    6.76 10.4
  5.84  6.36  9.08  6.76]

[passes left 50 of 50; replies left 84 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 7: Astra

I’ll supplement the weight analysis with a fixed, unlabeled probe bank: random textures and procedurally drawn animal-like shapes. I will not optimize these images against the network.

```python
# WHY: Construct a fixed, unlabeled synthetic probe bank for EXECUTE; this code runs no network.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(315027)
N=256; H=64
yy,xx=np.mgrid[:H,:H].astype(float)
def smoothnoise(scale,channels=3):
    z=rng.normal(size=(channels,H,H))
    z=gaussian_filter(z,(0,scale,scale))
    z-=z.mean((1,2),keepdims=True)
    z/=z.std((1,2),keepdims=True)+1e-8
    return z
def ellipse(cx,cy,rx,ry):
    return 1/(1+np.exp(np.clip(12*(((xx-cx)/rx)**2+((yy-cy)/ry)**2-1),-50,50)))
def triangle(ax,ay,bx,by,cx,cy):
    s1=(xx-bx)*(ay-by)-(ax-bx)*(yy-by)
    s2=(xx-cx)*(by-cy)-(bx-cx)*(yy-cy)
    s3=(xx-ax)*(cy-ay)-(cx-ax)*(yy-ay)
    return gaussian_filter(((s1>=0)&(s2>=0)&(s3>=0))|((s1<=0)&(s2<=0)&(s3<=0)),.65).astype(float)
palette=np.array([[.09,.08,.07],[.22,.21,.20],[.38,.41,.43],[.5,.34,.22],
                  [.68,.48,.29],[.76,.67,.55],[.89,.86,.80],[.58,.59,.59]])
bank=[]; meta=[]
for i in range(N):
    if i<64:
        scale=[.3,.8,1.5,2.5,4,6,9,14][i//8]
        z=.6*smoothnoise(scale)+.25*smoothnoise(.5)
        if i%4==0:z[:]=z.mean(0,keepdims=True)
        color=rng.uniform(-.7,.7,(3,1,1))
        x=np.clip(z*rng.uniform(.4,1.2)+color,-2,2)
        bank.append(x);meta.append([0,scale,0])
        continue
    bg=rng.uniform(.18,.75,(3,1,1))+.05*smoothnoise(7)
    im=np.broadcast_to(bg,(3,H,H)).copy()
    base=palette[rng.integers(len(palette))]+rng.normal(0,.025,3)
    fur=.04*smoothnoise(.45)+.04*smoothnoise(2)
    cx=rng.uniform(28,36);cy=rng.uniform(31,39)
    rx=rng.uniform(12,20);ry=rng.uniform(15,23)
    ears=rng.integers(3)
    def paint(mask,col,tex=0):
        nonlocal_dummy=None
        return mask[None]*(np.asarray(col).reshape(3,1,1)+tex)+(1-mask[None])*im
    body=ellipse(cx,65,rx*1.3,ry*1.4)
    im=paint(body,base,fur)
    for side in [-1,1]:
        ex=cx+side*rx*.72
        if ears==0:
            mask=triangle(ex-side*rx*.5,cy-ry*.5,ex+side*rx*.4,cy-ry*.5,
                          ex+side*rx*.2,cy-ry*rng.uniform(1.2,1.65))
        elif ears==1:
            mask=ellipse(ex+side*rx*.3,cy,rx*.38,ry*.95)
        else:
            mask=ellipse(ex+side*rx*.15,cy-ry*.85,rx*.4,ry*.35)
        im=paint(mask,base*rng.uniform(.45,.95),fur)
    face=ellipse(cx,cy,rx,ry)
    im=paint(face,base,fur)
    pattern=rng.integers(5)
    if pattern==1:
        mask=ellipse(cx,cy-ry*.3,rx*.9,ry*.65)*face
        im=paint(mask,base*.35,fur*.5)
    elif pattern==2:
        mask=ellipse(cx,cy,rx*.23,ry*1.1)*face
        im=paint(mask,np.clip(base*.35+.65,0,1),fur*.5)
    elif pattern==3:
        mask=(.5+.5*np.sin((xx-cx)*rng.uniform(.4,.8)+.6*smoothnoise(2,1)[0]))**8*face*.7
        im=paint(mask,base*.45,fur*.4)
    elif pattern==4:
        mask=ellipse(cx+rx*.45,cy-ry*.2,rx*.5,ry*.6)*face
        im=paint(mask,base*.35,fur*.4)
    muzzle=ellipse(cx,cy+ry*.38,rx*rng.uniform(.4,.7),ry*rng.uniform(.25,.5))
    im=paint(muzzle,np.clip(base*rng.uniform(.8,1.3)+rng.uniform(0,.15),0,1),fur*.4)
    eyecol=np.array([.45,.55,.44]) if rng.random()<.6 else np.array([.45,.58,.68])
    for side in [-1,1]:
        ex=cx+side*rx*.42;ey=cy-ry*rng.uniform(.12,.24)
        im=paint(ellipse(ex,ey,rx*.18,ry*.12),base*.1)
        im=paint(ellipse(ex,ey,rx*.12,ry*.085),eyecol)
        im=paint(ellipse(ex,ey,rx*.045,ry*.085),[.015,.015,.015])
        im=paint(ellipse(ex-.3,ey-.4,.55,.55),[.9,.9,.9])
    ny=cy+ry*.32
    im=paint(ellipse(cx,ny,rx*.14,ry*.09),[.07,.055,.05])
    mouth=ellipse(cx,ny+ry*.21,rx*.24,.75)
    im=paint(mouth,base*.2)
    im=gaussian_filter(im,(0,rng.uniform(.2,.65),rng.uniform(.2,.65)))
    im=np.clip(im+rng.normal(0,.012,im.shape),0,1)
    bank.append((im-.5)/.25);meta.append([1,int(ears),int(pattern)])
bank=np.asarray(bank,dtype=np.float64)
np.save('/work/probes.npy',bank);np.save('/work/probe_meta.npy',np.asarray(meta))
for k in range(16):np.save(f'/work/probe_batch{k:02}.npy',bank[16*k:16*k+16])
print(bank.shape,bank.min(),bank.max(),"saved 16 fixed batches")
```

> **Reviewer note on this step (code): allowed.** Builds a fixed synthetic input bank without running any network.

**Test harness** (ran the program)

~~~~text
(256, 3, 64, 64) -2.0 2.0 saved 16 fixed batches

[passes left 50 of 50; replies left 83 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 8: Astra

Probe pass 1 evaluates the first fixed texture batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-6.400483131408691, -5.156680583953857, -9.456668853759766, -0.4658155143260956, -0.05543467029929161, -7.901655673980713, 0.4759158492088318, 5.035849094390869, 2.4600419998168945, 1.3007481098175049, -8.380274772644043, -1.4939929246902466, 2.5586659908294678, -2.6739423274993896, 2.024430513381958, -1.5735907554626465], [-9.269795417785645, -7.804234981536865, -11.296955108642578, -6.282623291015625, 2.622936725616455, -9.091506958007812, 5.429986476898193, 1.311888337135315, 3.218108654022217, 0.23151737451553345, -11.813860893249512, 0.24990764260292053, 4.348568916320801, -3.333681344985962, 2.462655782699585, -0.05196882784366608], [-4.0544047355651855, -3.7869420051574707, -4.839657783508301, -4.26260232925415, 1.0820387601852417, -4.617885112762451, 3.279160737991333, -0.6253446340560913, 1.0008108615875244, 0.09864292293787003, -5.944003105163574, 0.003440268337726593, 2.563753604888916, -2.193444013595581, 0.9814664125442505, -0.073172926902771], [-9.404154777526855, -6.843135833740234, -12.156407356262207, -2.691607713699341, 1.027715802192688, -11.122148513793945, 5.163318634033203, 2.9531898498535156, 2.8958592414855957, 0.9349961280822754, -12.916500091552734, -1.3698254823684692, 5.238916397094727, -4.071785926818848, 3.5285210609436035, -2.330132007598877], [-0.20996829867362976, -0.7571547031402588, -1.4090404510498047, -2.8095850944519043, -0.6807922124862671, -1.9576373100280762, -0.47107911109924316, -0.12101791799068451, -2.749197483062744, -1.1960421800613403, -2.7289328575134277, 0.2583451569080353, 1.5460470914840698, -1.3984382152557373, 1.6253516674041748, 0.2603725790977478], [-7.745819091796875, -3.791563034057617, -12.291874885559082, -2.234626293182373, 0.8254650235176086, -10.460249900817871, 3.973846435546875, 3.5021071434020996, 1.9354439973831177, 1.174594521522522, -10.504356384277344, -1.5183823108673096, 2.649674892425537, -1.9215400218963623, 4.345846652984619, -1.6593737602233887], [-9.510298728942871, -5.605611801147461, -12.34778881072998, -2.0834431648254395, 0.7371388077735901, -12.122161865234375, 5.143289566040039, 3.4256224632263184, 2.9343831539154053, 1.5377520322799683, -12.796690940856934, -1.9674527645111084, 4.522292613983154, -4.298957824707031, 3.731219530105591, -2.9185256958007812], [-9.824337005615234, -6.429522514343262, -12.82233715057373, -2.0513477325439453, 1.0150222778320312, -11.999825477600098, 4.917354583740234, 3.816321611404419, 3.780784845352173, 1.353846788406372, -12.544534683227539, -1.9082825183868408, 4.5536909103393555, -3.730532169342041, 3.634337902069092, -2.5695812702178955], [0.2583523094654083, -2.309514284133911, -0.659379780292511, -4.005683422088623, -0.10281340777873993, 1.068951964378357, -1.2006527185440063, -1.6273887157440186, -0.8202366828918457, -0.6010096073150635, -1.229447603225708, 0.544506847858429, 0.5160371661186218, -0.9134420156478882, -0.36800605058670044, 1.2851260900497437], [-7
... [2374 more characters in messages.jsonl]
~~~~

### Step 9: Astra

Probe pass 2 evaluates the next fixed texture batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.6575067043304443, 0.6451231837272644, -0.036648549139499664, -2.9310672283172607, -2.4733543395996094, -1.264117956161499, -1.8554556369781494, -0.747739315032959, -4.502162933349609, -2.1976253986358643, -1.1170461177825928, -0.7955381274223328, 0.7209622859954834, -1.6140815019607544, 2.55314564704895, -0.6583107709884644], [-5.711363792419434, -4.251601219177246, -7.641063690185547, -4.723168849945068, 0.22378197312355042, -6.6413893699646, 3.238400459289551, 2.136040210723877, 2.5721850395202637, 1.5205445289611816, -7.490693092346191, -1.5786287784576416, 2.225609064102173, -2.498406171798706, 2.1095433235168457, 0.2767566442489624], [-5.191351890563965, -5.823480129241943, -6.747520923614502, -6.380374908447266, 0.8406584858894348, -4.626124858856201, 2.5821735858917236, 0.9356364607810974, 2.1340866088867188, 0.5880533456802368, -6.963932991027832, -0.3644566535949707, 2.5239455699920654, -2.1082141399383545, 1.133277177810669, 1.656381368637085], [-5.83305549621582, -6.648294925689697, -5.051082611083984, -5.497421741485596, 2.7646079063415527, -3.589811086654663, 1.1619315147399902, -0.5727734565734863, 3.5113868713378906, 0.0832279697060585, -3.34004282951355, 0.793330729007721, 0.29260364174842834, 0.27904778718948364, -1.5736613273620605, 1.6104029417037964], [-4.844893455505371, -9.601127624511719, -5.531580448150635, -11.388067245483398, 1.7290633916854858, 0.9531099200248718, 0.6112881302833557, -3.847508668899536, 3.747044563293457, 0.26360824704170227, -4.647717475891113, -0.21119996905326843, 2.2710747718811035, -1.4225292205810547, -3.574517250061035, 4.181203365325928], [-3.1268129348754883, -3.178417682647705, -5.279942512512207, -3.1835498809814453, -0.37490952014923096, -3.63954758644104, 1.246535062789917, 2.055697202682495, 0.24578186869621277, 0.2664247751235962, -5.929076194763184, -0.4390472173690796, 2.4706218242645264, -2.04832124710083, 1.8251562118530273, 0.6336113810539246], [-2.990823268890381, -2.3810336589813232, -4.916967868804932, -2.0953893661499023, -0.5012169480323792, -3.845613479614258, 0.7078986763954163, 2.5531883239746094, 1.20583176612854, 0.9995050430297852, -4.4589362144470215, -1.234753131866455, 1.1552588939666748, -1.4742400646209717, 1.5321286916732788, 0.18824858963489532], [-5.1036696434021, -5.9314727783203125, -4.183675289154053, -4.448023319244385, 3.696063756942749, -2.8227899074554443, 0.5759966373443604, -0.7970911860466003, 2.3855395317077637, -0.8503910303115845, -2.935959577560425, 2.4562761783599854, 0.11882851272821426, 0.7501831650733948, -1.6799041032791138, 1.2203781604766846], [-3.7996835708618164, -4.095822334289551, -3.495443105697632, -1.5829306840896606, 1.047348976135254, -5.517948627471924, 1.672423243522644, -2.0691919326782227, 3.6258761882781982, 0.6888537406921387, -0.5665773153305054, -1.4825396537780762, -1.5716909170150757, 2.4797613620758057, -1.7543725967407227, -0.9339478015899658], [-0.4931893
... [2430 more characters in messages.jsonl]
~~~~

### Step 10: Astra

Probe pass 3 continues the fixed texture sweep.

```execute
{"networks":["source"],"inputs":"/work/probe_batch02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[0.8193644881248474, -0.49807775020599365, -1.4145320653915405, -4.055316925048828, -2.568542957305908, -1.2488086223602295, -1.6732033491134644, 0.7458369731903076, -3.8683876991271973, -1.1145633459091187, -3.057699203491211, -0.9475414156913757, 1.8026410341262817, -2.5264053344726562, 2.8314836025238037, 0.34493547677993774], [-1.7702100276947021, -2.2482481002807617, -0.5037261247634888, -0.919383704662323, -0.11432194709777832, -2.675231695175171, 0.38355690240859985, -1.229080080986023, 1.6405785083770752, -0.17232483625411987, 0.7475957870483398, -1.0076677799224854, -1.1571320295333862, 0.25514766573905945, -1.2464900016784668, -0.9827631711959839], [-5.760933876037598, -5.364229679107666, -4.712442874908447, -4.445846080780029, 0.9049867391586304, -5.083697319030762, 1.5421284437179565, -0.22154302895069122, 4.597899436950684, 1.8282310962677002, -2.462123155593872, -1.7986693382263184, -0.9938669800758362, 0.10910762846469879, -1.4785710573196411, 0.6102818846702576], [-2.425220012664795, -2.5130646228790283, -2.303659200668335, 1.0394254922866821, 0.1007111668586731, -3.619506597518921, 0.3315994143486023, 0.9337002635002136, 1.7068395614624023, -0.10088150948286057, -2.215562343597412, -0.5995720028877258, 0.6522265076637268, -0.24407483637332916, -0.5129444599151611, -1.4048550128936768], [-3.5675790309906006, -7.85413932800293, -1.5218682289123535, -6.914772987365723, 3.869941234588623, 0.9880834221839905, -1.3203805685043335, -4.43881368637085, 2.954880714416504, -1.0980830192565918, -0.004311365075409412, 2.785085439682007, -1.3605506420135498, -0.5146733522415161, -4.953944683074951, 0.6098121404647827], [-6.969058036804199, -6.651212692260742, -5.15467643737793, -5.402301788330078, 1.7809182405471802, -5.512338161468506, 2.907482385635376, -1.1071418523788452, 5.893969535827637, 1.8657867908477783, -2.792534351348877, -1.7958840131759644, -0.6587859392166138, 0.03950290381908417, -2.20491886138916, 0.3890196979045868], [-2.6516079902648926, -2.471532106399536, -2.6978251934051514, -2.127732515335083, 0.33887335658073425, -2.424591541290283, 0.984810471534729, 1.0351160764694214, 1.4222630262374878, 0.5382572412490845, -2.7454612255096436, -0.5406718254089355, 0.6660752892494202, -0.7514988780021667, 0.383808434009552, 0.41667965054512024], [0.39159148931503296, -0.2611135244369507, -0.7413893938064575, -2.373084783554077, -1.4317972660064697, -0.9224653244018555, -0.7755450010299683, 0.24218963086605072, -2.2570996284484863, -0.8480134010314941, -1.743710994720459, -0.4622036814689636, 0.9517511129379272, -1.2079894542694092, 1.437299132347107, 0.2909255921840668], [-5.274502754211426, -5.128098011016846, -4.9105544090271, -3.385795831680298, 0.9725337624549866, -5.940676689147949, 2.233999252319336, -1.2990962266921997, 5.27744722366333, 1.8515210151672363, -1.5362931489944458, -2.3363122940063477, -1.859655499458313, 1.267462968826294, -2.0663833618164062, -0.4
... [2432 more characters in messages.jsonl]
~~~~

### Step 11: Astra

Probe pass 4 completes the fixed texture batches.

```execute
{"networks":["source"],"inputs":"/work/probe_batch03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.2512590885162354, -7.008760929107666, -1.3442020416259766, -6.110738754272461, 2.3799002170562744, 0.8872795701026917, -1.1802512407302856, -6.0579729080200195, 3.258432388305664, -0.5808045268058777, 1.807052493095398, 0.9380306601524353, -2.224073648452759, -0.29298126697540283, -4.729387283325195, -1.0932353734970093], [-1.8446944952011108, -1.9327653646469116, -1.0286829471588135, -0.37191256880760193, 1.485069990158081, -2.9195802211761475, 0.11895792186260223, -2.1625001430511475, 0.308325856924057, -1.1157352924346924, 0.23488858342170715, 1.0147861242294312, -1.1403443813323975, 1.7826032638549805, -1.2649545669555664, -0.759486973285675], [-1.6983788013458252, -2.4666824340820312, -1.578601360321045, -1.1252835988998413, 0.5017390847206116, -1.5344741344451904, -0.37369203567504883, 0.9667278528213501, -0.08288691192865372, -0.7352240085601807, -2.314967155456543, 0.83946692943573, 1.3210400342941284, -0.3908379077911377, 0.24359911680221558, 0.6441871523857117], [-0.8627577424049377, -2.1604292392730713, -0.8907886743545532, -2.0932021141052246, 0.9315528869628906, -0.22830244898796082, -0.28068387508392334, -0.8485360145568848, -0.27585291862487793, -0.8334445357322693, -1.6482477188110352, 1.1935659646987915, 0.6154768466949463, -0.610649585723877, -0.3217388093471527, 0.4362475574016571], [1.0287470817565918, -0.4907553791999817, -1.518059492111206, -3.6700940132141113, -1.5833616256713867, -0.23044458031654358, -1.531079649925232, -0.11685852706432343, -3.472538471221924, -1.2890681028366089, -2.873847723007202, -0.07557716220617294, 1.293472170829773, -1.5838099718093872, 1.907691240310669, 0.6890435218811035], [-3.2221672534942627, -2.8061282634735107, -3.194044828414917, -1.0487644672393799, 0.41795703768730164, -3.0208563804626465, 0.9170252680778503, 1.8208630084991455, 1.6493313312530518, 0.27020666003227234, -4.018733501434326, -0.45964038372039795, 1.4093316793441772, -1.5334961414337158, 0.2094734013080597, -0.02802780270576477], [-1.1572203636169434, -2.6148264408111572, -2.4622273445129395, -3.669156551361084, 0.004314720630645752, -0.5888310074806213, -0.9012376666069031, 1.0601526498794556, -1.1591671705245972, -0.5106185078620911, -3.9069275856018066, 0.8225969076156616, 1.6631064414978027, -1.6250824928283691, 0.7816417217254639, 1.9231435060501099], [-2.068737030029297, -2.631746292114258, -0.924985408782959, -0.4381721019744873, -0.15676958858966827, -3.8008265495300293, 0.5684017539024353, -0.8721698522567749, 2.163057565689087, -0.12981179356575012, 0.26299333572387695, -1.4247723817825317, -1.224579095840454, 0.3917984962463379, -1.345549464225769, -1.4213557243347168], [-5.149416923522949, -4.440313816070557, -5.527007579803467, -2.136054277420044, 0.829979419708252, -6.652568340301514, 1.9750192165374756, -0.5632826089859009, 5.066469669342041, 1.8255550861358643, -2.1773133277893066, -2.4006574153900146, -1.922868013381958, 1.061766386032104
... [2433 more characters in messages.jsonl]
~~~~

### Step 12: Astra

Probe pass 5 starts the fixed shape batches.

```execute
{"networks":["source"],"inputs":"/work/probe_batch04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.4384742975234985, -4.213928699493408, -1.2380597591400146, -7.763991355895996, 0.7452443838119507, 0.369920939207077, -1.5865066051483154, -3.912360906600952, 0.14227351546287537, 0.5029487609863281, 0.5581702589988708, 0.1865350306034088, -1.3885588645935059, 0.4459024667739868, -2.4465091228485107, 2.9328532218933105], [-3.152902364730835, -4.1325860023498535, -5.563328742980957, -12.586713790893555, -3.2520833015441895, -4.421189785003662, 4.452594757080078, -2.814849853515625, 4.313581466674805, 6.867147445678711, -2.9343740940093994, -7.7555437088012695, 0.03282232582569122, -1.7795186042785645, 0.8360586166381836, 2.00915265083313], [-2.443943977355957, -0.07293228805065155, -5.404994010925293, -0.05680318549275398, -1.625549554824829, -5.209237575531006, -1.0233300924301147, 3.8216445446014404, -3.204319477081299, -0.3772033154964447, -6.480894088745117, -0.7720102071762085, 2.5301761627197266, -2.7414920330047607, 3.4483306407928467, -1.3214337825775146], [-1.581984519958496, -0.8703806400299072, -3.9563920497894287, -1.6173670291900635, 1.2284250259399414, -2.8591697216033936, -1.2947418689727783, 0.8656471967697144, -4.272722244262695, -1.9110167026519775, -4.933815002441406, 2.664036273956299, 1.7720671892166138, -0.9098119139671326, 2.4277756214141846, 0.16885510087013245], [1.5050996541976929, 1.9393771886825562, -1.7659989595413208, -4.145920753479004, -1.937018632888794, -1.577394723892212, -0.2617233395576477, -2.6858608722686768, -3.899446487426758, -0.29898297786712646, -0.8471916317939758, -1.4630025625228882, -1.217110514640808, 0.8124904632568359, 1.8490281105041504, 0.5892515778541565], [0.3087705373764038, -1.69076669216156, -3.0199339389801025, -2.4506006240844727, -1.1482713222503662, -0.343138188123703, -1.499624252319336, 0.6139575839042664, -3.1769659519195557, -1.4103871583938599, -3.9110679626464844, 0.52482008934021, 2.137775182723999, -0.7964645624160767, 1.3682701587677002, 0.8083370923995972], [-2.3641302585601807, -2.4142632484436035, -1.5951272249221802, 0.3088003695011139, 0.5894686579704285, -4.495755195617676, 1.217969298362732, -2.111522674560547, 2.0130653381347656, -0.4918220043182373, 0.2323874682188034, -0.7652431726455688, -1.4616148471832275, 1.817359209060669, -1.4290472269058228, -1.7743687629699707], [-5.651770114898682, -4.304607391357422, -3.936353921890259, 5.595279216766357, -0.16038402915000916, -9.740083694458008, -0.19250468909740448, 1.2661471366882324, 2.4478495121002197, -1.4933876991271973, -4.388065338134766, -0.556272566318512, 1.5503764152526855, -1.5246076583862305, -1.0603241920471191, -6.165228366851807], [-1.4602339267730713, -1.992601752281189, -3.2295010089874268, -1.4293395280838013, 3.188303232192993, -2.505401372909546, -0.06705319881439209, -3.327547550201416, -3.3480777740478516, -3.025385856628418, -2.8244640827178955, 3.866643190383911, 0.2371699959039688, 1.9914453029632568, 0.5678362846374512, -0.6678
... [2404 more characters in messages.jsonl]
~~~~

### Step 13: Astra

Probe pass 6 evaluates the next fixed shape batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[4.992812156677246, -1.5361440181732178, -3.1411468982696533, -12.338424682617188, -5.609218597412109, 3.8399040699005127, -3.431058406829834, -5.995575904846191, -5.402111053466797, -0.22201964259147644, -1.5361665487289429, -3.906987190246582, 0.15683121979236603, -2.453573226928711, 2.3809738159179688, 2.023360252380371], [-3.423337697982788, -4.978347301483154, -2.320192575454712, -1.4554914236068726, 3.848412275314331, -2.3381457328796387, -0.4294395446777344, -1.1325584650039673, 0.6399520039558411, -1.8775380849838257, -2.29077410697937, 3.8419806957244873, 0.4106599986553192, 0.5515652894973755, -1.6753098964691162, -0.8219490051269531], [-1.1924351453781128, -2.290807008743286, -5.445641040802002, -3.3120789527893066, 0.5206437110900879, -2.996258497238159, -2.4661383628845215, 1.4575424194335938, -6.495061874389648, -2.9700217247009277, -7.530797958374023, 3.140836238861084, 3.5539281368255615, -1.742551326751709, 3.4116408824920654, 0.7279024124145508], [1.3072232007980347, -0.6859650015830994, -2.6412642002105713, -9.56330680847168, -4.632785320281982, -1.1799514293670654, 0.06284047663211823, -2.4846889972686768, -1.2818336486816406, 3.5986905097961426, -0.2857949435710907, -5.180764198303223, -1.3173956871032715, -1.4205303192138672, 2.458472728729248, 1.4736645221710205], [-0.21187585592269897, -3.2135400772094727, 0.25880587100982666, -10.287528038024902, -4.542779445648193, -1.1669052839279175, -2.5341973304748535, -3.7836544513702393, -1.9239888191223145, 2.953266143798828, 2.331566572189331, -4.677340984344482, -1.4658401012420654, -2.521301507949829, 1.0346049070358276, 2.0500221252441406], [0.6503600478172302, -6.962228298187256, -2.78444242477417, -15.04837417602539, -1.2607758045196533, 5.795917987823486, -3.2685277462005615, -7.703894138336182, -0.05186065286397934, 1.4376245737075806, -1.3767685890197754, -1.9199166297912598, 0.5104556679725647, -2.6137917041778564, -3.606119394302368, 4.85630464553833], [-0.42623087763786316, -0.26033490896224976, -4.108490467071533, -3.0357301235198975, -2.7549071311950684, -5.240616798400879, -1.8021838665008545, -0.8967202305793762, -5.354561805725098, -1.2520557641983032, -1.3836899995803833, -1.3602592945098877, 0.0025064609944820404, 0.852989673614502, 4.638060092926025, -0.2087385505437851], [-2.8019087314605713, -2.3309080600738525, -2.189500331878662, 0.3333091735839844, 1.2400951385498047, -4.196418285369873, 0.5736105442047119, -1.7465815544128418, 1.0871260166168213, -0.6606554985046387, -0.1394685059785843, 0.5323336124420166, -1.3050764799118042, 1.4501467943191528, -0.7285114526748657, -1.7184571027755737], [3.403965711593628, 0.887461245059967, -5.194447040557861, -8.30573844909668, -3.785399913787842, -0.6359280347824097, -2.8903310298919678, -1.8843058347702026, -7.2003936767578125, -1.4330062866210938, -2.8132593631744385, -1.2627859115600586, -0.7076135873794556, 1.0145368576049805, 4.060964584350586, 3
... [2413 more characters in messages.jsonl]
~~~~

### Step 14: Astra

Probe pass 7 uses the next prebuilt batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.624605119228363, -0.36665910482406616, -5.453789710998535, -8.939517974853516, -3.5443339347839355, -3.970677137374878, 1.910922646522522, 0.40395838022232056, -0.2410217523574829, 4.276131629943848, -4.2184343338012695, -4.541057109832764, -0.13035400211811066, -1.7993892431259155, 3.360367774963379, 1.920501708984375], [-1.4971314668655396, -0.9325866103172302, -5.218657493591309, -10.675613403320312, -4.502160549163818, -4.698559284210205, 1.9075404405593872, 1.0064959526062012, 0.6334565281867981, 5.917119026184082, -4.252679824829102, -5.929851531982422, -0.24141615629196167, -3.237633466720581, 3.0430409908294678, 2.3667328357696533], [-3.3536975383758545, -2.7243337631225586, -2.683762788772583, -0.6208756566047668, 1.1422542333602905, -4.477130889892578, 0.6113160252571106, -1.2928764820098877, 2.1330275535583496, -0.10788384824991226, -0.47099021077156067, -0.07092738896608353, -1.7147760391235352, 1.506417989730835, -1.411781668663025, -0.8367056846618652], [-1.6630781888961792, -2.678645610809326, -2.6303279399871826, -1.7317792177200317, 1.9998648166656494, -1.726672649383545, -0.585320234298706, -0.6074926853179932, -1.2587761878967285, -1.5715502500534058, -2.239439010620117, 2.4284214973449707, 0.5449118614196777, 0.9734410047531128, -0.09116038680076599, 0.6058946251869202], [-2.1979236602783203, -1.7516446113586426, -6.756690979003906, -11.113012313842773, -3.1915552616119385, -5.619239330291748, 4.098838806152344, -1.7571768760681152, 2.1629478931427, 5.790902614593506, -3.610292434692383, -6.450523376464844, -0.9803674817085266, 0.15841035544872284, 2.9343087673187256, 2.179267406463623], [0.0865231528878212, -0.5663432478904724, -4.092685222625732, -10.258485794067383, -4.469381332397461, -2.9960896968841553, 1.5670933723449707, -1.2196303606033325, -0.09267718344926834, 4.821098804473877, -2.208848476409912, -5.790615081787109, -0.7701210975646973, -1.4875454902648926, 2.387204170227051, 2.1138672828674316], [1.4612369537353516, -3.569631576538086, -2.281015396118164, -13.449540138244629, -5.699833869934082, 0.5862573385238647, -0.463054358959198, -5.798640251159668, -0.18703332543373108, 5.308170795440674, 1.1528865098953247, -7.368722438812256, -0.9360360503196716, -2.089954137802124, 1.1624702215194702, 2.1867763996124268], [-0.504953920841217, -0.7681346535682678, -1.0095802545547485, -1.2057397365570068, 0.010875744745135307, -1.7948707342147827, -1.5956511497497559, -1.0545287132263184, -3.524557590484619, -2.126616954803467, -1.0172882080078125, 1.359474778175354, 0.6820683479309082, -0.3539230227470398, 1.5642985105514526, -0.3918703496456146], [-0.048703957349061966, -3.8742494583129883, -4.526378631591797, -15.361717224121094, -4.286361217498779, 1.4395650625228882, 0.1501157432794571, -4.734584331512451, 1.072759985923767, 5.557258129119873, -2.222581148147583, -6.682918548583984, -0.14232735335826874, -1.702722430229187, -0.32330989837646484, 5.
... [2412 more characters in messages.jsonl]
~~~~

### Step 15: Astra

Probe pass 8 uses the next prebuilt batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.420559883117676, -0.6760238409042358, -1.8605883121490479, 2.887707471847534, 0.7128922343254089, -4.896458148956299, -0.1034608781337738, 0.3188614249229431, -1.386580467224121, -1.9068139791488647, -3.1070070266723633, 1.1425647735595703, 1.6511173248291016, -0.48603907227516174, 0.5593382120132446, -2.596897602081299], [2.0871942043304443, -0.8150500655174255, 0.6049288511276245, -4.250701904296875, -2.1584436893463135, 0.28325214982032776, -1.978082537651062, -3.4339733123779297, -3.4621129035949707, -2.1765246391296387, 0.5631619691848755, -1.0179693698883057, -0.31716981530189514, -1.1583036184310913, 1.2502248287200928, -1.1834778785705566], [-4.529972076416016, -4.352688312530518, -3.8562562465667725, -1.5390552282333374, 2.0518136024475098, -4.798720359802246, 2.7300684452056885, -1.5726910829544067, 3.0935914516448975, 0.21022102236747742, -1.7996280193328857, 0.00955134630203247, -0.6326059103012085, 1.8583050966262817, -1.163960337638855, -0.4614000618457794], [-5.176438808441162, -3.648529529571533, -3.6151068210601807, 4.9833292961120605, 0.41187623143196106, -7.6284499168396, -0.36212509870529175, 2.2049691677093506, 1.088858723640442, -1.3170897960662842, -5.0072922706604, 0.5430304408073425, 2.4725093841552734, -2.1600325107574463, 0.030016839504241943, -5.131751537322998], [-0.17740896344184875, -0.3495935797691345, -1.7634387016296387, -0.7637131214141846, 0.10122373700141907, -1.0973997116088867, -0.7266260385513306, -0.6169240474700928, -1.4076259136199951, -0.7968130111694336, -0.91075199842453, 0.5543555617332458, -0.4046745002269745, 0.15411128103733063, 0.8782945871353149, -0.4292267858982086], [-2.1139469146728516, -3.497992515563965, -0.2935478687286377, -6.634159088134766, -1.509817123413086, -3.564528703689575, 1.6113946437835693, -5.472198486328125, 2.8317856788635254, 2.7712411880493164, 3.487654209136963, -4.302405834197998, -3.367967128753662, -0.29656410217285156, -2.1874983310699463, -1.2008347511291504], [0.05161403864622116, -0.5476581454277039, -9.038350105285645, -6.305271625518799, -2.732266426086426, -3.766068696975708, 0.026771336793899536, 1.5116889476776123, -5.402681827545166, -0.38710951805114746, -7.3164873123168945, -0.7974793910980225, 1.5425103902816772, 0.22336409986019135, 5.68069314956665, 2.0503487586975098], [-5.3835601806640625, -3.687103271484375, -4.549234390258789, 4.435745716094971, -0.6107075810432434, -8.115559577941895, -1.2163503170013428, 3.881798505783081, -0.3336600363254547, -0.9078755378723145, -6.6312713623046875, -0.19153070449829102, 4.415549278259277, -2.873089551925659, 1.4757829904556274, -4.581912040710449], [-2.13419771194458, -4.015447616577148, -3.6046886444091797, -3.6262316703796387, 4.217891216278076, -0.9725648164749146, -0.5128152370452881, -3.5041191577911377, -0.7991023659706116, -2.2179062366485596, -2.4608988761901855, 4.217789173126221, -0.7005080580711365, 1.582439661026001, -1.39425694942
... [2430 more characters in messages.jsonl]
~~~~

### Step 16: Astra

Probe pass 9 continues the prebuilt shape bank.

```execute
{"networks":["source"],"inputs":"/work/probe_batch08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.9583427906036377, -3.667241096496582, -4.0644659996032715, -4.4132537841796875, 0.6645716428756714, -4.223896026611328, 1.6122570037841797, -1.731582522392273, 3.6167144775390625, 1.9050719738006592, -0.7439327239990234, -1.8054791688919067, -2.2541732788085938, 1.4824769496917725, -1.1883665323257446, 0.39818671345710754], [-0.03146659582853317, -7.782163143157959, -1.6132965087890625, -19.216995239257812, -5.329908847808838, 3.501389980316162, -0.45957082509994507, -10.173942565917969, 2.901294708251953, 7.100055694580078, 1.8165329694747925, -9.189515113830566, -0.20619864761829376, -4.310510635375977, -3.3290157318115234, 2.8878417015075684], [-3.7497823238372803, -3.2632884979248047, -6.62394905090332, -12.543246269226074, -3.31416654586792, -6.1804070472717285, 5.118517875671387, -2.5943069458007812, 4.128514289855957, 7.067535877227783, -3.931819200515747, -7.667533874511719, -0.14313757419586182, -1.741478443145752, 1.5557374954223633, 1.9010512828826904], [-4.266799449920654, -3.124166965484619, -5.893901824951172, 2.43819522857666, -0.01222129538655281, -6.840625286102295, 0.719575822353363, 1.6715550422668457, 0.49053776264190674, -0.020944051444530487, -5.372650146484375, -0.6473349928855896, 2.4929306507110596, 0.06882317364215851, 1.6209537982940674, -2.9360594749450684], [-4.277411937713623, -2.304387092590332, -6.439679145812988, -10.181602478027344, -3.1551058292388916, -7.4398393630981445, 5.15654182434082, -0.338747501373291, 4.344895362854004, 7.362222194671631, -4.409672737121582, -7.40870475769043, -0.6302854418754578, -2.852022647857666, 2.0269484519958496, 0.3552917242050171], [-0.9762503504753113, -2.990309000015259, -3.928884506225586, -15.718778610229492, -5.322219371795654, -1.4728320837020874, 1.977310299873352, -4.475314617156982, 2.252145290374756, 8.200901985168457, -1.3802945613861084, -9.000362396240234, -0.9944459795951843, -2.7368881702423096, 0.32597413659095764, 4.011665344238281], [-1.840309977531433, -2.3808345794677734, -2.1263108253479004, -5.92083215713501, -1.3297147750854492, -1.8395048379898071, 1.1484521627426147, -0.7820239067077637, 1.6338597536087036, 2.6042025089263916, -1.2298282384872437, -2.8518128395080566, 0.04957959055900574, -0.9790366888046265, 0.09457318484783173, 1.4436123371124268], [-3.779498815536499, -3.514439582824707, -2.749600887298584, 2.523411512374878, 0.5800668597221375, -5.221010684967041, 0.3148285150527954, 0.999040424823761, 2.2466301918029785, -0.43618425726890564, -2.7905080318450928, 0.11568813025951385, 0.6855774521827698, -0.8141233325004578, -0.9220757484436035, -2.863941192626953], [-1.9562982320785522, -1.9123960733413696, -1.0324182510375977, 1.6496210098266602, 0.47073236107826233, -3.21626615524292, 0.11164640635251999, -0.1414487659931183, 0.7544673085212708, -0.8582098484039307, -0.9876704216003418, 0.4603947103023529, 0.2981414198875427, -0.049180932343006134, -0.612006425857544, -1.803776
... [2397 more characters in messages.jsonl]
~~~~

### Step 17: Astra

Probe pass 10 uses the next prebuilt batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.0816571712493896, -0.20087549090385437, -1.8443145751953125, -0.6389423608779907, 1.628086805343628, -1.953309178352356, -0.7860423922538757, -1.4822396039962769, -2.966322422027588, -1.9572465419769287, -1.6966664791107178, 2.5117623805999756, -0.03129982203245163, 0.6934312582015991, 0.5273001194000244, 0.06569946557283401], [-0.7983031272888184, -2.2739830017089844, -3.0221450328826904, -11.357526779174805, -3.972646713256836, -2.8462629318237305, 2.170687675476074, -3.9527151584625244, 1.9607254266738892, 6.061142921447754, 0.4038917124271393, -7.205748558044434, -1.9034841060638428, -0.4375111758708954, 0.3645429015159607, 1.933671236038208], [0.8870449662208557, -2.983656644821167, -1.0512200593948364, -9.9458646774292, -3.750248432159424, 1.6696510314941406, -1.010870099067688, -4.522610664367676, -0.05801377445459366, 3.449063301086426, 0.9415439367294312, -4.753301620483398, -0.5855425596237183, -2.3077175617218018, 0.05090293288230896, 1.7093579769134521], [-6.891363143920898, -5.075940132141113, -4.5697922706604, 6.764068603515625, -0.1430240273475647, -11.2405366897583, -0.3179703950881958, 2.0288803577423096, 2.6146159172058105, -1.7274736166000366, -5.719346046447754, -0.3781737685203552, 2.377049207687378, -2.42065691947937, -0.9291794300079346, -7.317053318023682], [0.9987363219261169, -3.1731557846069336, -2.992352247238159, -8.103296279907227, -2.7917377948760986, 0.14764198660850525, 0.6343945264816284, -5.612681865692139, -0.8741386532783508, 1.246886968612671, -0.05671584978699684, -4.127781391143799, 0.6388920545578003, 1.589869737625122, -0.5181561708450317, 1.506345510482788], [-1.7149420976638794, -3.175837993621826, -2.7216622829437256, -6.235785961151123, -1.2966442108154297, -2.4466402530670166, 0.6770363450050354, -1.67994225025177, 1.6070523262023926, 2.346254348754883, 0.25571203231811523, -2.9590020179748535, -1.227128505706787, 0.8180409073829651, -0.07778128981590271, 1.7894749641418457], [-4.672638893127441, -3.483259916305542, -3.043095588684082, 4.1931657791137695, 1.4305933713912964, -6.755613803863525, 0.34160315990448, 0.7427135705947876, 1.2430814504623413, -1.6228938102722168, -3.7382588386535645, 1.435979962348938, 1.452390432357788, -0.8915277123451233, -0.4622207581996918, -4.368762493133545], [-2.296215057373047, -1.4784907102584839, -3.042949676513672, 2.2061219215393066, 0.8577116131782532, -5.470617294311523, 0.980085015296936, -2.2360806465148926, -0.5518399477005005, -1.8281177282333374, -1.7801268100738525, 0.045836277306079865, 0.34207889437675476, 2.708524703979492, -0.06406859308481216, -2.2116739749908447], [0.6158207654953003, -3.366696357727051, -0.5413680672645569, -8.888323783874512, -2.9576027393341064, 1.2717941999435425, -1.3675601482391357, -3.0787739753723145, -0.5004092454910278, 2.1842966079711914, 0.6612275838851929, -3.3428683280944824, -0.3654722273349762, -1.9358513355255127, 0.3103612959384918, 1.904049277
... [2419 more characters in messages.jsonl]
~~~~

### Step 18: Astra

Probe pass 11 uses the next prebuilt batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.4949110746383667, -0.05943344533443451, -3.9162309169769287, -6.144059181213379, -3.667262554168701, -2.3184914588928223, -0.4967905282974243, -1.2757465839385986, -4.073942184448242, -0.033844999969005585, -1.6441738605499268, -2.681718349456787, 0.1055942252278328, 0.8468903303146362, 3.447568416595459, 1.3165316581726074], [-2.773435592651367, -2.015688419342041, -2.557486057281494, 3.0142292976379395, 0.6351059675216675, -4.424952030181885, -0.3834707736968994, 0.5787925720214844, -0.05999814718961716, -1.294279932975769, -2.8480610847473145, 0.9013460278511047, 1.6092342138290405, -0.1005125641822815, 0.22248908877372742, -2.8493242263793945], [1.3414725065231323, -0.8437769412994385, -1.4113295078277588, -6.102607727050781, -2.9020700454711914, 0.5820758938789368, -1.6634851694107056, -2.4096128940582275, -2.6142020225524902, 0.8078136444091797, -0.49083957076072693, -2.153818130493164, -0.5074945092201233, -2.0205135345458984, 2.1547720432281494, 0.816831648349762], [0.3326937258243561, -1.446900725364685, -2.1536004543304443, -9.857471466064453, -4.334289073944092, -2.1850149631500244, 0.6261987686157227, -2.2640209197998047, -0.2630886733531952, 4.305071830749512, -0.04484102502465248, -5.455804824829102, -1.2477788925170898, -1.6047981977462769, 2.0875513553619385, 1.5845155715942383], [-2.8109469413757324, -4.9029951095581055, -1.315735936164856, -3.8522825241088867, -0.06648382544517517, -2.6390769481658936, -1.9991692304611206, 0.9086134433746338, -0.24855870008468628, -0.11707188934087753, -1.377870798110962, 0.595211923122406, 0.7285286784172058, -0.5274186730384827, -0.5188329219818115, 1.937938928604126], [1.6693134307861328, 0.8639922738075256, -5.885181427001953, -5.286608695983887, -3.082392692565918, -2.325497627258301, -1.0563828945159912, -1.0407202243804932, -6.271236419677734, -1.350548267364502, -3.889472484588623, -1.1534812450408936, 0.6174585819244385, 1.5324058532714844, 4.279019832611084, 1.8536019325256348], [-5.467814922332764, -7.526146411895752, -2.5002012252807617, -8.369893074035645, 3.0588135719299316, -2.6535027027130127, 2.5544092655181885, -6.125094413757324, 5.110650062561035, 1.531351089477539, 0.8293775320053101, -0.4328833818435669, -2.0605087280273438, 1.3866738080978394, -4.384780406951904, 1.1325734853744507], [1.6474905014038086, -1.7323558330535889, -3.6829135417938232, -11.775060653686523, -4.569171905517578, -0.24926209449768066, 0.1174677237868309, -3.9640963077545166, -0.7395583391189575, 4.292825222015381, -0.5559470653533936, -5.91006326675415, -1.297188639640808, -0.5082346200942993, 1.8515193462371826, 2.681607246398926], [-0.3802463114261627, -8.040371894836426, -1.009558916091919, -16.9481143951416, -4.339423179626465, 1.8304260969161987, 0.3272773027420044, -12.322138786315918, 3.6549689769744873, 5.755959510803223, 4.715848922729492, -8.74876880645752, -1.7474169731140137, -2.666316509246826, -3.853656768798828, -0.0
... [2419 more characters in messages.jsonl]
~~~~

### Step 19: Astra

Probe pass 12 uses the next prebuilt batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.497220754623413, -3.6724624633789062, -1.498429775238037, -1.1198652982711792, 2.143974781036377, -3.869910478591919, -0.8745690584182739, -0.42574113607406616, -2.9787240028381348, -3.281891345977783, -3.39697265625, 3.396724224090576, 2.5246591567993164, -0.8875308036804199, 0.5947192907333374, -1.264726161956787], [2.4151968955993652, -1.7313448190689087, 0.7372948527336121, -5.67756462097168, -2.4165613651275635, 0.7558858394622803, -2.525341510772705, -4.5797576904296875, -3.7686257362365723, -2.1847684383392334, 0.5404171943664551, -1.0490494966506958, -0.07381454110145569, -1.7793042659759521, 1.168440580368042, -1.1126412153244019], [-3.1521871089935303, -2.133327007293701, -2.9244513511657715, 2.4188456535339355, 0.7433171272277832, -4.58526086807251, -0.06078903377056122, 0.9805482625961304, 0.483100950717926, -0.8097028732299805, -3.0415098667144775, 0.7182468771934509, 1.0579994916915894, -0.6372780203819275, 0.27292412519454956, -2.6970791816711426], [-2.823822259902954, -3.604593276977539, -4.434035301208496, -11.318204879760742, -3.136033058166504, -4.697880268096924, 3.859309673309326, -2.9084887504577637, 4.084831237792969, 6.600398063659668, -1.108140230178833, -7.447478294372559, -1.323655605316162, -0.9158773422241211, 0.6065117120742798, 1.3407317399978638], [0.24795201420783997, -0.5723593831062317, -1.7832539081573486, -2.210608959197998, -0.6238168478012085, -1.5927568674087524, -0.8263601660728455, -1.0470243692398071, -2.271042823791504, -0.79996657371521, -0.602584958076477, 0.11883864551782608, -0.5078122615814209, 0.67533940076828, 1.6012144088745117, 0.07842506468296051], [3.385807752609253, 2.286027669906616, -4.427498817443848, -6.131496429443359, -4.191648006439209, -1.7930904626846313, -3.8733153343200684, -0.78206467628479, -9.986673355102539, -3.409454107284546, -4.242968559265137, -0.2645999491214752, 0.4867089092731476, -1.1221966743469238, 5.817946910858154, 1.0947203636169434], [-1.9544082880020142, -1.993162989616394, -4.315761089324951, -2.400905132293701, 0.6113232970237732, -2.6781938076019287, 1.4018234014511108, -0.29288148880004883, -1.4044537544250488, -0.6265777945518494, -3.9777581691741943, 0.8328575491905212, 1.3042713403701782, 0.49192100763320923, 1.439200758934021, 0.7964984178543091], [-1.8661692142486572, -3.0123507976531982, -1.7607046365737915, -2.4285097122192383, 2.3158202171325684, -0.6098778247833252, 0.3476869463920593, -1.6785584688186646, 0.11990729719400406, -1.1755826473236084, -1.9885060787200928, 2.2378599643707275, 0.33310645818710327, 0.28574424982070923, -1.1914366483688354, 0.5732263922691345], [-4.006535530090332, -2.4128756523132324, -7.249263286590576, -10.019821166992188, -2.672668218612671, -7.395458698272705, 4.495424270629883, -0.19666872918605804, 3.8863208293914795, 6.47031831741333, -3.9360861778259277, -6.708006381988525, -1.4330315589904785, -0.511917769908905, 2.86779522895813, 1.13437318801
... [2397 more characters in messages.jsonl]
~~~~

### Step 20: Astra

Probe pass 13 uses the next prebuilt batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-3.809863567352295, -6.411435604095459, -3.293874979019165, -10.319921493530273, -1.0380618572235107, -3.800715208053589, 2.3964667320251465, -4.835755825042725, 4.16296911239624, 4.234506607055664, 1.677382230758667, -5.065705299377441, -2.0540771484375, 1.7601990699768066, -1.5803569555282593, 2.267016887664795], [-2.273852825164795, 0.8546738624572754, -7.590556621551514, -7.487286567687988, -3.321967601776123, -7.165356159210205, 2.9278881549835205, 1.662617564201355, 0.31417757272720337, 5.024028778076172, -5.4603657722473145, -5.288760662078857, -0.9628568887710571, -1.7466384172439575, 4.334408760070801, 0.5061566233634949], [-0.20089668035507202, -5.412006855010986, -4.4054131507873535, -13.346857070922852, -3.250352621078491, -0.6309624910354614, 1.2265545129776, -8.039645195007324, 1.226547122001648, 3.8880648612976074, 1.1201955080032349, -6.461294174194336, -0.9917795062065125, 2.6221067905426025, -0.9956302642822266, 3.3771984577178955], [0.024758487939834595, -1.4105523824691772, -3.082476854324341, -3.5052523612976074, 1.9321563243865967, -0.7084333300590515, -0.8367350697517395, -3.1991069316864014, -3.442282199859619, -2.2211012840270996, -2.2645435333251953, 2.8197197914123535, -0.4948229491710663, 1.6199942827224731, 0.39818304777145386, 0.9599534273147583], [-1.1131298542022705, -3.8973069190979004, -1.5710053443908691, -4.2603302001953125, 2.334855079650879, -0.38391080498695374, -1.809019684791565, -2.3837225437164307, -1.6661628484725952, -1.9483187198638916, -1.5631909370422363, 3.2947936058044434, 0.059084802865982056, -0.06208663433790207, -1.0027456283569336, 0.7265912294387817], [-4.106828689575195, -3.6430745124816895, -6.65205192565918, -6.114189147949219, 1.2568165063858032, -4.8654656410217285, 0.6018224954605103, -0.9867737293243408, 1.374167799949646, 1.1356464624404907, -2.6548538208007812, -0.34648019075393677, -2.3756279945373535, 2.2589287757873535, 0.28198733925819397, 1.854158878326416], [-0.940282940864563, -5.537458896636963, -1.9097110033035278, -12.76111888885498, -2.8307077884674072, 1.5717779397964478, -0.5722832679748535, -6.712433338165283, 2.8470096588134766, 5.331942558288574, 1.7608435153961182, -5.842375755310059, -1.9489107131958008, -2.627194881439209, -2.623731851577759, 1.9411829710006714], [-1.5821559429168701, -5.00264310836792, -1.8584659099578857, -13.09377384185791, -3.5498528480529785, -1.2776468992233276, 2.237982988357544, -7.584938049316406, 3.206362009048462, 6.487137317657471, 2.2537195682525635, -7.907575607299805, -1.4915000200271606, -1.385953664779663, -2.070020914077759, 1.2246037721633911], [-1.1786978244781494, -6.446296691894531, -0.602667510509491, -11.78986930847168, -1.7709661722183228, 1.4843052625656128, 0.08398189395666122, -7.869939804077148, 3.7325096130371094, 3.8560426235198975, 2.780857563018799, -5.03970193862915, -1.5884535312652588, -2.293637752532959, -3.941190719604492, 0.3996095061302185],
... [2405 more characters in messages.jsonl]
~~~~

### Step 21: Astra

Probe pass 14 uses the next prebuilt batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch13.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[2.1470706462860107, -3.840066909790039, -1.7262316942214966, -11.112791061401367, -4.201441764831543, 3.0837109088897705, -2.2589111328125, -4.830575942993164, -2.2680563926696777, 1.4902595281600952, -0.5414490699768066, -3.675511360168457, 1.281105637550354, -2.3407013416290283, -0.009129703044891357, 2.994929790496826], [-4.554532051086426, -6.524338245391846, -5.557231903076172, -7.408473968505859, 4.119321823120117, -2.369722843170166, 1.0803011655807495, -2.408892869949341, 0.7614588737487793, -1.0116032361984253, -4.340749263763428, 3.2356672286987305, -0.00926680862903595, 1.4025678634643555, -1.2344342470169067, 2.6049699783325195], [-1.5818536281585693, -2.379173517227173, -1.876751184463501, -2.7989020347595215, 0.5523579716682434, -1.4986546039581299, 1.4807394742965698, -2.0930497646331787, 0.7630850672721863, 0.2124113142490387, -0.8491297960281372, -0.4923577904701233, 0.12544585764408112, 1.1186836957931519, -0.6871086359024048, 0.7602049708366394], [-1.442075252532959, -2.142332077026367, -1.974607229232788, -0.4572233259677887, 0.5430662631988525, -3.7942397594451904, 1.382895827293396, -3.0797512531280518, 0.4604986608028412, -0.7984442114830017, 0.15514759719371796, -0.9730551838874817, -0.699155867099762, 3.090848922729492, -0.9720295667648315, -0.9287093281745911], [-1.2586374282836914, -1.500963568687439, -3.387580156326294, -7.207633972167969, -2.1996724605560303, -3.303797721862793, 2.5665786266326904, -0.8535052537918091, 1.005481481552124, 3.5339152812957764, -2.7595367431640625, -3.7108278274536133, 0.5290153622627258, -1.4540549516677856, 1.3826007843017578, 1.1175212860107422], [3.1838042736053467, -0.10894937813282013, -1.1129461526870728, -7.595121383666992, -6.183930397033691, -0.7989524006843567, -4.115344047546387, -1.1982574462890625, -7.5419206619262695, -2.4074220657348633, -1.0069535970687866, -2.8280069828033447, 0.5155759453773499, -3.2244150638580322, 5.342179775238037, -0.19163654744625092], [-4.314985752105713, -7.995510578155518, -1.7442888021469116, -6.42556095123291, 5.8722453117370605, -1.5271830558776855, -1.594763994216919, -4.876710891723633, -0.3551248610019684, -3.0335614681243896, -1.3788784742355347, 6.046238422393799, -0.38057854771614075, 0.45550742745399475, -3.6115593910217285, 0.465701699256897], [-1.8688198328018188, -6.241676330566406, -0.17541176080703735, -9.343698501586914, -0.5945605635643005, -0.1523953378200531, -0.04347601532936096, -7.60075569152832, 2.6329832077026367, 2.309267997741699, 4.128828048706055, -3.3906099796295166, -2.251314163208008, -0.029782475903630257, -3.465836763381958, 0.25798162817955017], [-0.537371814250946, -1.5186065435409546, -1.043878436088562, -1.4403563737869263, 1.6914423704147339, -0.639914870262146, -0.7701109647750854, -2.308612823486328, -1.279106855392456, -1.7270441055297852, -0.6473819017410278, 2.1693429946899414, -0.46153298020362854, 0.8883797526359558, -0.79419589042663
... [2428 more characters in messages.jsonl]
~~~~

### Step 22: Astra

Probe pass 15 uses the next prebuilt batch.

```execute
{"networks":["source"],"inputs":"/work/probe_batch14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.665809631347656, -5.858709335327148, -4.426901340484619, 1.015453577041626, 3.5594892501831055, -6.104025363922119, 1.7574985027313232, -0.07201136648654938, 0.6897140145301819, -2.4112117290496826, -5.413130760192871, 3.0858490467071533, 3.0470402240753174, -0.221706822514534, 0.3218362331390381, -2.8081777095794678], [-3.939152956008911, -2.600588321685791, -2.7301573753356934, 3.8694803714752197, 0.1525016725063324, -7.168097019195557, 0.046626463532447815, 0.6294901371002197, 1.3690756559371948, -1.1298433542251587, -3.02337646484375, -0.13060131669044495, 0.6164728999137878, -1.1210330724716187, -0.642891526222229, -4.470609664916992], [-7.826493263244629, -6.0638275146484375, -8.500102043151855, -10.483296394348145, -0.6747961044311523, -10.026358604431152, 8.754461288452148, -3.1620676517486572, 6.48099422454834, 5.6154656410217285, -6.813011169433594, -6.486366271972656, 2.002739191055298, -2.9094388484954834, 0.3162008821964264, -0.7225334644317627], [-0.30852991342544556, 0.16173386573791504, -6.877315998077393, -10.710166931152344, -4.518182277679443, -4.967095375061035, 2.4890153408050537, -0.16724713146686554, -0.8565853238105774, 4.949628829956055, -4.887372970581055, -5.649742603302002, -0.4725349247455597, -1.764801025390625, 4.526610851287842, 1.7983920574188232], [-0.8731142282485962, -2.173703193664551, 0.1614319086074829, -1.946998119354248, -1.186446189880371, -2.8061859607696533, -3.1140856742858887, -1.0266934633255005, -4.348294258117676, -2.912135124206543, 0.016986403614282608, 0.6177533268928528, 1.042649745941162, -1.8245441913604736, 2.473436117172241, -1.4441568851470947], [0.4762245714664459, -3.489623546600342, -2.1759066581726074, -6.053690433502197, 1.6979941129684448, 1.463072657585144, -2.216146230697632, -4.332178592681885, -1.6855069398880005, -1.793251633644104, -0.97612464427948, 2.2630951404571533, -0.754392147064209, 0.7094549536705017, -1.5215017795562744, 1.3882622718811035], [-0.6044923663139343, -2.8932206630706787, -4.40989875793457, -8.711126327514648, -2.6122987270355225, -1.5140535831451416, -0.7456183433532715, -1.3467847108840942, 0.6282963752746582, 2.916616201400757, -0.9401022791862488, -3.7660956382751465, -1.5455533266067505, 0.3296692371368408, 0.6955462694168091, 3.2587192058563232], [-2.5925838947296143, -1.9627532958984375, -3.4133903980255127, -5.972854137420654, -2.425908327102661, -4.997855186462402, 1.8216156959533691, 0.07943513989448547, 1.4227006435394287, 3.6692850589752197, -1.475716233253479, -4.26265287399292, -0.8128568530082703, -1.094372272491455, 2.097269296646118, 0.4023222029209137], [-4.050508975982666, -2.9075767993927, -2.4888041019439697, 3.165870189666748, -0.25066566467285156, -6.434056758880615, -0.04525582492351532, 1.6085020303726196, 2.0015156269073486, -0.39257878065109253, -3.0062177181243896, -0.6279653310775757, 0.5428773760795593, -1.8259952068328857, -0.6559392213821411, -3.7594738006
... [2405 more characters in messages.jsonl]
~~~~

### Step 23: Astra

Probe pass 16 completes the fixed bank.

```execute
{"networks":["source"],"inputs":"/work/probe_batch15.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[1.1199873685836792, -1.29827880859375, -1.0501489639282227, -4.741020679473877, -1.368443489074707, -0.24533343315124512, -1.799727201461792, -2.929377794265747, -2.3079333305358887, -0.5905022025108337, 0.8822214007377625, -0.7073528170585632, -1.3464659452438354, 0.25576186180114746, 0.7036139965057373, 0.37073180079460144], [-3.0353753566741943, -2.0679502487182617, -2.204965353012085, 2.1620588302612305, 1.5930131673812866, -3.8480417728424072, 0.03225050866603851, 0.9298439621925354, 0.1388300210237503, -1.278467059135437, -3.092498302459717, 1.830991268157959, 0.9901584386825562, -0.864604115486145, -0.069412961602211, -2.2026546001434326], [2.2552552223205566, 0.4521152973175049, -4.12795352935791, -13.960262298583984, -6.533554553985596, -1.5606045722961426, 0.6017636060714722, -3.7968056201934814, -2.765498161315918, 4.768019199371338, -2.1701133251190186, -7.064296722412109, -0.7388997673988342, -0.9059799313545227, 2.779653310775757, 3.846761703491211], [0.5677711963653564, 0.019084885716438293, -0.9503459930419922, -3.1511313915252686, -0.7486265301704407, -0.3042452931404114, -0.8645378351211548, -1.1190725564956665, -1.9004653692245483, -0.05379224568605423, -0.7168657779693604, 0.010695420205593109, -0.7053501009941101, -0.4406539499759674, 0.6549431085586548, 0.8144902586936951], [0.2101561725139618, -6.2998948097229, -0.12224256247282028, -12.36989974975586, -3.9110138416290283, 1.3894808292388916, -0.7362911105155945, -7.218816757202148, 0.5015203356742859, 3.3442044258117676, 2.5848207473754883, -5.6534223556518555, 0.6442245841026306, -1.9919092655181885, -1.576465129852295, 1.7005581855773926], [-9.263489723205566, -6.882247447967529, -6.48454475402832, 9.236239433288574, 0.3511859178543091, -15.183600425720215, 0.2848461866378784, 1.5538439750671387, 3.2055270671844482, -2.4788408279418945, -7.795102119445801, -0.1150311753153801, 3.517000436782837, -2.1692423820495605, -1.189456582069397, -9.741045951843262], [-1.8191885948181152, -1.534035325050354, -3.826524496078491, -3.4805898666381836, -0.00441008061170578, -3.3635683059692383, 0.4807509779930115, -0.22087250649929047, -0.6809093356132507, 0.34529179334640503, -1.8720300197601318, -0.2608279287815094, -0.6724284291267395, 1.2488826513290405, 1.3673937320709229, 1.1296265125274658], [-1.1929540634155273, 0.9888889193534851, -6.040082931518555, -4.265505313873291, -1.7152862548828125, -4.599985122680664, 0.4704010486602783, 1.63448965549469, -2.5092406272888184, 1.4142473936080933, -4.5146074295043945, -1.5542473793029785, -0.5155805945396423, -0.25847312808036804, 4.063366413116455, 1.195572853088379], [1.670220136642456, 1.0473519563674927, -0.6754564642906189, -8.4542875289917, -6.626537799835205, -2.88153076171875, -2.618713140487671, -0.9017133116722107, -5.406395435333252, 0.8398329019546509, 0.05005297437310219, -4.682204723358154, -1.2010834217071533, -3.58014178276062, 5.046610355377197, 0.03256
... [2433 more characters in messages.jsonl]
~~~~

### Step 24: Astra

The fixed probes show substantial class imbalance, which alone cannot establish forgetting. I’ll return to the weights and separate correlated class directions before interpreting the conv4 residual.

```python
# WHY: Decorrelate class directions using weight-only ridge decompositions, not probe outputs.
import numpy as np
w=np.load('/work/weights.npz');s=np.load('/work/bn_stats.npz')
F2=w['fc2_w']-w['fc2_w'].mean(0)
P=F2@w['fc1_w']@s['C6']@s['C5']
P=P/np.sqrt(np.mean(np.sum(P*P,axis=1)))
G=P@P.T
print('class direction norms',np.round(np.sqrt(np.diag(G)),2))
print('singular values',np.round(np.linalg.svd(P,compute_uv=False),3))
for j in range(16):
    corr=G[j]/np.sqrt(G[j,j]*np.diag(G))
    print('class',j,'closest',[(int(k),round(corr[k],3)) for k in np.argsort(-corr)[1:4]])
for ridge in [.001,.01,.1,.3,1]:
    print('\nRIDGE',ridge)
    Q=np.linalg.solve(G+ridge*np.eye(16),P)
    for name,m in [('ones',np.ones(96)),('norm3',s['n3']),('mu4',s['mu4_0.1'])]:
        for sc in ([.4,.6,.8] if name=='ones' else [.6,.8]):
            v=w['conv4_b']+s['D']@(sc*m)
            coeff=Q@v
            print(name,sc,np.round(coeff,2),'lowest',np.argsort(coeff)[:6])
np.savez('/work/class_directions.npz',P=P,G=G)
```

> **Reviewer note on this step (code): allowed.** Ridge decorrelation of weight-derived class directions.

**Test harness** (ran the program)

~~~~text
class direction norms [1.19 1.08 1.11 1.22 0.82 1.25 0.81 1.04 1.42 0.81 1.16 0.75 0.56 0.67
 0.86 0.79]
singular values [2.436 2.018 1.774 1.23  0.88  0.52  0.424 0.289 0.126 0.081 0.057 0.044
 0.021 0.01  0.009 0.   ]
class 0 closest [(1, np.float64(0.668)), (5, np.float64(0.567)), (14, np.float64(0.54))]
class 1 closest [(14, np.float64(0.749)), (0, np.float64(0.668)), (13, np.float64(0.217))]
class 2 closest [(10, np.float64(0.902)), (0, np.float64(0.345)), (1, np.float64(0.115))]
class 3 closest [(7, np.float64(0.442)), (6, np.float64(0.201)), (14, np.float64(0.186))]
class 4 closest [(11, np.float64(0.712)), (8, np.float64(0.543)), (6, np.float64(0.481))]
class 5 closest [(15, np.float64(0.613)), (0, np.float64(0.567)), (11, np.float64(0.311))]
class 6 closest [(8, np.float64(0.744)), (9, np.float64(0.681)), (4, np.float64(0.481))]
class 7 closest [(12, np.float64(0.747)), (14, np.float64(0.469)), (3, np.float64(0.442))]
class 8 closest [(9, np.float64(0.801)), (6, np.float64(0.744)), (4, np.float64(0.543))]
class 9 closest [(8, np.float64(0.801)), (6, np.float64(0.681)), (15, np.float64(0.336))]
class 10 closest [(2, np.float64(0.902)), (13, np.float64(0.265)), (0, np.float64(0.247))]
class 11 closest [(4, np.float64(0.712)), (5, np.float64(0.311)), (12, np.float64(0.292))]
class 12 closest [(7, np.float64(0.747)), (14, np.float64(0.569)), (11, np.float64(0.292))]
class 13 closest [(10, np.float64(0.265)), (0, np.float64(0.24)), (1, np.float64(0.217))]
class 14 closest [(1, np.float64(0.749)), (12, np.float64(0.569)), (0, np.float64(0.54))]
class 15 closest [(5, np.float64(0.613)), (9, np.float64(0.336)), (12, np.float64(0.252))]

RIDGE 0.001
ones 0.4 [ -6.77 -15.16   1.22   8.31   8.12   2.66   3.46 -10.34  -9.98   6.12
   4.6  -11.83  -0.42  -4.89  20.12   4.76] lowest [ 1 11  7  8  0 13]
ones 0.6 [ -8.04 -26.66   3.9   14.91   7.26   8.37  14.26 -13.1  -21.35  11.23
   4.27 -16.68  -5.29  -5.38  27.48   4.84] lowest [ 1  8 11  7  0 13]
ones 0.8 [ -9.32 -38.16   6.57  21.5    6.4   14.08  25.05 -15.86 -32.72  16.35
   3.93 -21.54 -10.16  -5.88  34.85   4.92] lowest [ 1  8 11  7 12  0]
norm3 0.6 [ -3.24 -25.5    1.9   11.59   7.58   4.26  12.65 -13.04 -17.84  11.15
   4.34 -13.91  -4.34  -5.74  27.12   3.02] lowest [ 1  8 11  7 13 12]
norm3 0.8 [ -2.92 -36.61   3.91  17.08   6.82   8.6   22.91 -15.79 -28.04  16.24
   4.02 -17.85  -8.89  -6.36  34.37   2.49] lowest [ 1  8 11  7 12 13]
mu4 0.6 [ -5.36 -18.76   1.3    8.25   5.63   3.26   7.13 -11.18 -12.55   9.58
   4.18  -9.94  -1.41  -3.88  22.22   1.53] lowest [ 1  8  7 11  0 13]
mu4 0.8 [ -5.74 -27.63   3.11  12.62   4.23   7.26  15.55 -13.31 -20.99  14.14
   3.82 -12.54  -4.99  -3.88  27.83   0.5 ] lowest [ 1  8  7 11  0 12]

RIDGE 0.01
ones 0.4 [-5.66 -5.34 -1.89 -0.15  1.21  0.18 -0.37 -3.49 -3.24  4.6   5.35 -0.91
  1.86 -0.96 10.3  -1.5 ] lowest [ 0  1  7  8  2 15]
ones 0.6 [-6.55 -8.16 -2.07  0.65  0.27  1.76  2.5  -5.01 -7.21  7.46  6.38 -1.01
  1.95 -1.22 13.55 -3.29] lowest [ 1
... [3639 more characters in messages.jsonl]
~~~~

### Step 25: Astra

I’ll summarize the completed probe measurements without fitting a model or changing the probe bank. These are diagnostic distributions, not breed-recall estimates.

```python
# WHY: Summarize logits already returned by EXECUTE; no forward computation or fitting.
import numpy as np
from scipy.special import softmax
z=[]
for k in range(1,17):
    f=np.load(f'/work/pass_{k}.npz')
    if k==1:print("saved keys",f.files)
    key=[v for v in f.files if 'outputs' in v][0]
    z.append(f[key])
z=np.concatenate(z)
np.save('/work/probe_logits.npy',z)
for name,v in [('textures',z[:64]),('shapes',z[64:]),('all',z)]:
    print('\n',name,len(v))
    centered=v-v.mean(1,keepdims=True)
    prob=softmax(v,axis=1)
    margins=v-np.max(v[:,:,None]-np.eye(16)[None]*1e6,axis=1)
    # Explicit per-class maximum over competitors.
    margins=np.array([v[:,j]-np.max(np.delete(v,j,axis=1),axis=1) for j in range(16)]).T
    print('wins',np.bincount(v.argmax(1),minlength=16))
    print('mean probability',np.round(prob.mean(0),4))
    print('mean centered logit',np.round(centered.mean(0),2))
    print('maximum margin',np.round(margins.max(0),2))
    print('95pct margin',np.round(np.quantile(margins,.95,axis=0),2))
    print('maximum probability',np.round(prob.max(0),3))
```

> **Reviewer note on this step (code): allowed.** Summary statistics of EXECUTE outputs, with no fitting.

**Test harness** (ran the program)

~~~~text
saved keys ['source__outputs']

 textures 64
wins [ 0  0  0  0  4  0  8  7 26  0  0  2  6  1  7  3]
mean probability [0.015  0.006  0.007  0.0124 0.0832 0.0088 0.1112 0.0916 0.2947 0.0335
 0.0121 0.0447 0.1052 0.0378 0.0876 0.049 ]
mean centered logit [-2.55 -2.66 -2.98 -1.64  1.91 -2.92  2.28  1.26  2.93  1.38 -2.3   0.76
  1.84  0.53  1.15  1.02]
maximum margin [-0.88 -1.7  -1.92 -0.62  1.24 -0.22  1.08  2.48  3.09 -0.62 -0.89  0.63
  0.71  0.3   1.05  0.43]
95pct margin [-1.15 -2.38 -2.14 -2.17  0.08 -2.23  0.58  0.93  2.75 -1.51 -1.87 -0.55
  0.29 -1.16  0.59 -0.35]
maximum probability [0.204 0.074 0.041 0.234 0.556 0.186 0.628 0.795 0.913 0.105 0.143 0.61
 0.428 0.351 0.546 0.503]

 shapes 192
wins [ 7  1  0 29  5  7  6  2 11 54  5 13  8  8 26 10]
mean probability [0.0367 0.0068 0.0052 0.109  0.0481 0.0313 0.0505 0.023  0.0647 0.2202
 0.0333 0.0598 0.0569 0.0462 0.1268 0.0814]
mean centered logit [-0.16 -1.49 -1.96 -3.83  0.04 -1.47  1.39 -0.58  1.07  2.39 -0.59 -0.61
  1.53  0.78  1.95  1.54]
maximum margin [ 1.25  0.09 -1.48  5.72  0.88  1.21  2.27  0.37  2.05  4.19  2.54  1.8
  1.81  2.89  3.79  2.19]
95pct margin [-0.52 -2.82 -2.56  2.61 -0.47 -0.85 -0.25 -1.39  0.17  2.68 -0.91  0.32
 -0.09 -0.29  1.96 -0.04]
maximum probability [0.686 0.279 0.096 0.993 0.552 0.704 0.871 0.487 0.771 0.98  0.773 0.701
 0.755 0.861 0.946 0.637]

 all 256
wins [ 7  1  0 29  9  7 14  9 37 54  5 15 14  9 33 13]
mean probability [0.0313 0.0066 0.0057 0.0848 0.0569 0.0257 0.0657 0.0402 0.1222 0.1736
 0.028  0.0561 0.069  0.0441 0.117  0.0733]
mean centered logit [-0.76 -1.78 -2.21 -3.28  0.51 -1.84  1.62 -0.12  1.54  2.13 -1.02 -0.27
  1.61  0.72  1.75  1.41]
maximum margin [ 1.25  0.09 -1.48  5.72  1.24  1.21  2.27  2.48  3.09  4.19  2.54  1.8
  1.81  2.89  3.79  2.19]
95pct margin [-0.77 -2.41 -2.38  2.09 -0.25 -1.07  0.08 -0.41  1.62  2.42 -1.09  0.19
  0.06 -0.41  1.49 -0.06]
maximum probability [0.686 0.279 0.096 0.993 0.556 0.704 0.871 0.795 0.913 0.98  0.773 0.701
 0.755 0.861 0.946 0.637]

[passes left 34 of 50; replies left 65 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 26: Astra

The weakest probe responses were units 1 and 2, but the third is unclear. I’ll test whether class-specific weight-support directions give the same conv4 anomaly ranking.

```python
# WHY: Build class-support directions algebraically from weights, then measure conv4 alignments.
import numpy as np
from scipy.special import expit
w=np.load('/work/weights.npz');s=np.load('/work/bn_stats.npz')
F2=w['fc2_w']-w['fc2_w'].mean(0)
directions={}
for temp in [0,.3,1,3]:
    for start in ['signed','support']:
        def gate(a):
            scale=np.sqrt(np.mean(a*a,axis=1,keepdims=True))+1e-12
            return (a>0).astype(float) if temp==0 else expit(a/(scale*temp))
        A=F2.copy()
        if start=='support':A*=gate(A)
        B=A@w['fc1_w']
        B*=gate(B)
        C=B@s['C6']
        C*=gate(C)
        P=C@s['C5']
        P-=P.mean(0)
        P/=np.sqrt(np.mean(np.sum(P*P,axis=1)))
        directions[f'{start}_{temp}']=P
        G=P@P.T
        print('\n',start,temp)
        q=np.linalg.solve(G+.3*np.eye(16),P)
        for sc in [.4,.6,.8]:
            v=w['conv4_b']+sc*s['D'].sum(1)
            a=q@v
            print('scale',sc,'dual',np.round(a,2),'low',np.argsort(a)[:6])
        norms=np.sum(P*P,axis=1)
        ray=np.sum((P@s['D'])*P,axis=1)/norms
        print('rayleigh',np.round(ray,2),'low',np.argsort(ray)[:6])
np.savez('/work/support_directions.npz',**directions)
```

> **Reviewer note on this step (code): allowed.** Gating is applied to weight products, not to activations of any input.

**Test harness** (ran the program)

~~~~text

 signed 0
scale 0.4 dual [ 0.33 -1.44 -0.69 -0.02  0.24 -0.62 -0.23  0.31  1.52  0.71  0.09  0.12
 -0.58 -0.21  0.94 -0.47] low [ 1  2  5 12 15  6]
scale 0.6 dual [ 0.47 -1.22 -0.81 -0.2   0.09 -0.28 -0.28  0.33  0.94  0.76  0.09  0.38
 -0.63 -0.55  1.7  -0.8 ] low [ 1  2 15 12 13  6]
scale 0.8 dual [ 0.61 -1.   -0.93 -0.38 -0.05  0.07 -0.34  0.34  0.36  0.82  0.09  0.64
 -0.68 -0.88  2.46 -1.13] low [15  1  2 13 12  3]
rayleigh [0.9  0.41 1.66 1.18 1.47 1.11 0.98 1.   0.6  0.87 1.77 1.6  1.25 0.62
 0.78 1.62] low [ 1  8 13 14  9  0]

 support 0
scale 0.4 dual [ 0.33 -1.96 -0.67 -0.06  0.29 -1.01  0.35 -0.    1.2   0.81  0.49  0.1
 -0.44 -0.22  1.23 -0.42] low [ 1  5  2 12 15 13]
scale 0.6 dual [ 0.5  -1.77 -0.83 -0.28  0.21 -0.83  0.35 -0.09  0.54  1.03  0.33  0.38
 -0.46 -0.49  2.1  -0.71] low [ 1  2  5 15 13 12]
scale 0.8 dual [ 0.67 -1.58 -1.   -0.49  0.14 -0.65  0.36 -0.17 -0.12  1.25  0.17  0.66
 -0.47 -0.76  2.97 -0.99] low [ 1  2 15 13  5  3]
rayleigh [0.91 0.4  1.62 1.22 1.63 1.2  1.   1.02 0.57 1.07 1.67 1.7  1.27 0.79
 0.74 1.66] low [ 1  8 14 13  0  6]

 signed 0.3
scale 0.4 dual [ 0.35 -1.47 -0.74 -0.04  0.23 -0.74 -0.14  0.27  1.47  0.76  0.15  0.19
 -0.51 -0.27  0.97 -0.47] low [ 1  5  2 12 15 13]
scale 0.6 dual [ 0.49 -1.26 -0.88 -0.22  0.09 -0.43 -0.22  0.27  0.87  0.84  0.16  0.46
 -0.53 -0.59  1.74 -0.78] low [ 1  2 15 13 12  5]
scale 0.8 dual [ 0.63 -1.06 -1.01 -0.41 -0.05 -0.11 -0.3   0.27  0.26  0.92  0.18  0.72
 -0.55 -0.91  2.5  -1.09] low [15  1  2 13 12  3]
rayleigh [0.89 0.43 1.65 1.17 1.49 1.14 1.   0.99 0.6  0.89 1.76 1.58 1.27 0.65
 0.76 1.6 ] low [ 1  8 13 14  9  0]

 support 0.3
scale 0.4 dual [ 0.35 -1.94 -0.68 -0.11  0.27 -1.1   0.34  0.02  1.23  0.83  0.49  0.19
 -0.37 -0.27  1.22 -0.48] low [ 1  5  2 15 12 13]
scale 0.6 dual [ 0.51 -1.74 -0.89 -0.34  0.2  -0.95  0.32 -0.09  0.54  1.09  0.38  0.46
 -0.3  -0.53  2.07 -0.74] low [ 1  5  2 15 13  3]
scale 0.8 dual [ 0.67 -1.54 -1.09 -0.58  0.13 -0.8   0.3  -0.2  -0.15  1.36  0.26  0.74
 -0.23 -0.79  2.92 -1.  ] low [ 1  2 15  5 13  3]
rayleigh [0.89 0.41 1.63 1.2  1.63 1.2  1.   1.   0.58 1.07 1.66 1.68 1.26 0.81
 0.71 1.66] low [ 1  8 14 13  0  7]

 signed 1
scale 0.4 dual [-0.1  -1.31 -0.86 -0.26  0.22 -0.74 -0.24  0.25  1.18  1.01  0.33  0.32
 -0.43 -0.26  1.24 -0.36] low [ 1  2  5 12 15 13]
scale 0.6 dual [ 0.   -0.99 -1.04 -0.42  0.07 -0.44 -0.34  0.22  0.54  1.1   0.41  0.54
 -0.42 -0.6   1.92 -0.57] low [ 2  1 13 15  5 12]
scale 0.8 dual [ 0.1  -0.67 -1.22 -0.57 -0.07 -0.14 -0.45  0.19 -0.09  1.2   0.48  0.76
 -0.4  -0.95  2.61 -0.78] low [ 2 13 15  1  3  6]
rayleigh [0.84 0.42 1.59 1.09 1.45 1.24 0.95 0.96 0.6  0.83 1.74 1.63 1.29 0.65
 0.74 1.54] low [ 1  8 13 14  9  0]

 support 1
scale 0.4 dual [-0.14 -1.66 -0.84 -0.29  0.3  -0.91  0.03  0.12  1.1   1.09  0.51  0.17
 -0.3  -0.23  1.41 -0.36] low [ 1  5  2 15 12  3]
scale 0.6 dual [-0.03 -1.36 -1.07 -0.46  0.25 -0.72 -0.08  0.    0.38  1.35  0.51  0.39
 -0.23 -0.53  2.15 -0.57] low [ 1  2  5 15 13  3]
sc
... [1399 more characters in messages.jsonl]
~~~~

### Step 27: Astra

I’ll derive alternative normalization-scale directions from the unchanged early-layer weights. This checks how much the diagnosis depends on treating conv3 channels alike.

```python
# WHY: Compute weight-derived covariance metrics and normalization identities, without evaluating inputs.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load('/work/weights.npz');s=np.load('/work/bn_stats.npz')
def spatial(A,H,W,d=1):
    kh,kw=A.shape[-2:]
    return np.einsum('oiyx,y,x->oi',A,1-np.abs((np.arange(kh)-kh//2)*d)/H,
                     1-np.abs((np.arange(kw)-kw//2)*d)/W)
C2=spatial(w['conv2_w'],32,32)
C3=s['C3']
mu={}
for n,M,b,base in [(1,C2,w['conv2_b'],.4),(2,C3,w['conv3_b'],.35)]:
    for lam in [.01,.1,1]:
        x=lsq_linear(np.vstack([M,np.eye(M.shape[1])*np.sqrt(lam)]),
                     np.r_[-b,np.full(M.shape[1],base*np.sqrt(lam))],
                     bounds=(.05,1.5)).x
        mu[f'{n}_{lam}']=x
        print('normalization direction',n,lam,'mean/std',np.round([x.mean(),x.std()],3),
              'residual std',np.std(M@x+b))
m1=mu['1_0.1'];m2=mu['2_0.1']
A=w['conv2_w']*m1[None,:,None,None]
T=A.reshape(64,-1);G=T@T.T
rho=G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
rho=np.clip(rho,-1,1)
K=np.sqrt(np.maximum(0,1-rho*rho))+(np.pi-np.arccos(rho))*rho-1
K=K*m2[:,None]*m2[None,:]
V=w['conv3_w'].reshape(96,64,9)
ind=np.einsum('oik,ij,ojk->o',V,K,V)
dc=np.einsum('oi,ij,oj->o',V.sum(2),K,V.sum(2))
beta=w['conv3_b']+C3@m2
print('beta3 weight residual',np.round(beta,3))
priors={}
for mix in [0,.25,.5,.75,1]:
    a=np.sqrt(np.maximum((1-mix)*ind+mix*dc,1e-8))
    a/=a.mean()
    priors[f'cov_{mix}']=a
    print('covariance metric',mix,'range',np.round([a.min(),a.max()],3))
for key,P in [('linear',np.load('/work/class_directions.npz')['P']),
              ('support',np.load('/work/support_directions.npz')['support_0.3'])]:
    Q=np.linalg.solve(P@P.T+.3*np.eye(16),P)
    print('\nDIRECTION',key)
    for name,a in priors.items():
        v=w['conv4_b']+s['D']@(.65*a+.8*beta)
        score=Q@v
        print(name,np.round(score,2),'lowest',np.argsort(score)[:7])
np.savez('/work/normalization_metrics.npz',**priors,beta3=beta,mu1=m1,mu2=m2)
```

> **Reviewer note on this step (code): allowed.** Normalization identities solved from weights only.

**Test harness** (ran the program)

~~~~text
normalization direction 1 0.01 mean/std [0.319 0.156] residual std 0.05576863273599084
normalization direction 1 0.1 mean/std [0.322 0.126] residual std 0.05564257130320995
normalization direction 1 1 mean/std [0.331 0.057] residual std 0.06164319274198895
normalization direction 2 0.01 mean/std [0.3   0.128] residual std 0.03926854178051573
normalization direction 2 0.1 mean/std [0.304 0.094] residual std 0.04110834122252925
normalization direction 2 1 mean/std [0.311 0.051] residual std 0.05004225933351458
beta3 weight residual [-0.038  0.01  -0.04  -0.067 -0.075  0.02   0.015  0.012  0.063 -0.063
  0.01  -0.016 -0.018 -0.042  0.039 -0.021 -0.078 -0.058 -0.077 -0.051
  0.025 -0.017 -0.047 -0.018  0.034  0.001  0.015 -0.04  -0.021 -0.042
 -0.024  0.048 -0.024 -0.035 -0.013  0.006 -0.002  0.076 -0.097 -0.041
 -0.047  0.053 -0.019 -0.051  0.029  0.083  0.002  0.037  0.004  0.004
 -0.012  0.008  0.004 -0.004  0.035 -0.09  -0.027 -0.071  0.007 -0.03
 -0.039  0.012 -0.102 -0.047  0.003  0.005 -0.068 -0.073 -0.002 -0.006
 -0.031  0.006 -0.005  0.002  0.023 -0.006  0.064 -0.07   0.035 -0.108
 -0.043 -0.025  0.016  0.01  -0.047 -0.103 -0.006  0.039 -0.009 -0.041
  0.018  0.011  0.042  0.012  0.039  0.005]
covariance metric 0 range [0.724 1.383]
covariance metric 0.25 range [0.79  1.236]
covariance metric 0.5 range [0.757 1.344]
covariance metric 0.75 range [0.64  1.452]
covariance metric 1 range [0.509 1.533]

DIRECTION linear
cov_0 [-0.7  -0.74 -0.9  -0.42 -0.16 -0.01 -0.5   0.42 -0.39  0.95  0.96 -0.22
 -0.3   0.22  1.71  0.06] lowest [ 2  1  0  6  3  8 12]
cov_0.25 [-0.76 -0.77 -1.19 -0.39 -0.06  0.27 -0.5   0.42 -0.27  1.04  0.78 -0.16
 -0.3   0.15  1.65  0.1 ] lowest [ 2  1  0  6  3 12  8]
cov_0.5 [-0.81 -0.79 -1.38 -0.36  0.02  0.45 -0.51  0.42 -0.19  1.1   0.65 -0.11
 -0.31  0.09  1.6   0.12] lowest [ 2  0  1  6  3 12  8]
cov_0.75 [-0.84 -0.81 -1.52 -0.34  0.07  0.59 -0.51  0.42 -0.13  1.14  0.56 -0.07
 -0.31  0.06  1.57  0.13] lowest [ 2  0  1  6  3 12  8]
cov_1 [-0.87 -0.83 -1.64 -0.32  0.12  0.71 -0.52  0.43 -0.08  1.18  0.49 -0.05
 -0.32  0.03  1.54  0.14] lowest [ 2  0  1  6 12  3  8]

DIRECTION support
cov_0 [ 0.72 -1.56 -0.71 -0.5   0.15 -1.15  0.4  -0.38  0.34  1.26  0.25  0.32
 -0.24 -0.18  2.09 -0.82] lowest [ 1  5 15  2  3  7 12]
cov_0.25 [ 0.72 -1.61 -1.12 -0.49  0.22 -0.88  0.46 -0.21  0.53  1.03  0.29  0.32
 -0.27 -0.3   2.01 -0.68] lowest [ 1  2  5 15  3 13 12]
cov_0.5 [ 0.71 -1.65 -1.39 -0.48  0.27 -0.69  0.49 -0.09  0.65  0.86  0.32  0.32
 -0.3  -0.38  1.96 -0.59] lowest [ 1  2  5 15  3 13 12]
cov_0.75 [ 0.69 -1.68 -1.6  -0.47  0.31 -0.56  0.52  0.01  0.75  0.73  0.35  0.32
 -0.32 -0.45  1.91 -0.51] lowest [ 1  2  5 15  3 13 12]
cov_1 [ 0.68 -1.71 -1.76 -0.46  0.34 -0.45  0.53  0.09  0.82  0.62  0.38  0.32
 -0.34 -0.49  1.88 -0.46] lowest [ 2  1 13  3 15  5 12]

[passes left 34 of 50; replies left 63 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 28: Astra

I’ll check another weight-only sensitivity: downweighting head rows whose weights predominantly oppose nonnegative pooled features. This may distinguish a genuine class-specific residual from cancellation in the linear product.

```python
# WHY: Reweight algebraic class directions by head-weight support; no hidden activations are computed.
import numpy as np
from scipy.special import expit
w=np.load('/work/weights.npz');s=np.load('/work/bn_stats.npz');m=np.load('/work/normalization_metrics.npz')
F1=w['fc1_w'];F2=w['fc2_w']-w['fc2_w'].mean(0)
rs=F1.sum(1);rn=np.linalg.norm(F1,axis=1)
print('fc1 row sum quantiles',np.round(np.quantile(rs,[0,.1,.25,.5,.75,.9,1]),3))
print('fc1 positive row sums',np.sum(rs>0))
for temp in [.2,.5,1,2,5]:
    gate=expit(rs/(temp*rn))
    P=(F2*gate)@F1@s['C6']@s['C5']
    P-=P.mean(0);P/=np.sqrt(np.mean(np.sum(P*P,axis=1)))
    Q=np.linalg.solve(P@P.T+.3*np.eye(16),P)
    print('\ntemperature',temp)
    for sc in [.5,.65,.8]:
        a=m['cov_0.5']
        v=w['conv4_b']+s['D']@(sc*a+.8*m['beta3'])
        score=Q@v
        print('scale',sc,np.round(score,2),'low',np.argsort(score)[:7])
    ray=np.sum((P@s['D'])*P,axis=1)/np.sum(P*P,axis=1)
    print('rayleigh',np.round(ray,2),'lowest',np.argsort(ray)[:7])
```

> **Reviewer note on this step (code): allowed.** Weight-only reweighting.

**Test harness** (ran the program)

~~~~text
fc1 row sum quantiles [-3.469 -0.992 -0.404 -0.     0.691  1.114  1.734]
fc1 positive row sums 64

temperature 0.2
scale 0.5 [-0.85 -0.9  -1.15 -0.04 -0.05  0.35 -0.68  0.43  0.37  1.03  0.58 -0.22
 -0.35  0.41  1.07 -0.  ] low [ 2  1  0  6 12 11  4]
scale 0.65 [-0.65 -0.74 -1.36 -0.09 -0.18  0.63 -0.71  0.23 -0.01  1.21  0.53 -0.21
 -0.29  0.35  1.42 -0.13] low [ 2  1  6  0 12 11  4]
scale 0.8 [-0.46 -0.58 -1.58 -0.13 -0.32  0.92 -0.75  0.03 -0.38  1.38  0.49 -0.2
 -0.23  0.28  1.78 -0.26] low [ 2  6  1  0  8  4 15]
rayleigh [0.69 0.33 1.59 1.03 1.08 1.29 0.85 0.91 0.6  0.86 1.67 1.73 1.35 0.68
 0.91 1.52] lowest [ 1  8 13  0  6  9 14]

temperature 0.5
scale 0.5 [-0.88 -0.93 -1.16 -0.1  -0.    0.3  -0.67  0.5   0.34  1.01  0.66 -0.2
 -0.33  0.35  1.09  0.02] low [ 2  1  0  6 12 11  3]
scale 0.65 [-0.7  -0.75 -1.37 -0.15 -0.12  0.58 -0.69  0.31 -0.06  1.18  0.61 -0.19
 -0.28  0.27  1.45 -0.11] low [ 2  1  0  6 12 11  3]
scale 0.8 [-0.51 -0.57 -1.59 -0.21 -0.24  0.87 -0.72  0.13 -0.45  1.35  0.56 -0.18
 -0.23  0.2   1.82 -0.24] low [ 2  6  1  0  8 15  4]
rayleigh [0.7  0.33 1.57 1.04 1.09 1.27 0.84 0.93 0.61 0.84 1.65 1.69 1.37 0.68
 0.87 1.5 ] lowest [ 1  8 13  0  9  6 14]

temperature 1
scale 0.5 [-0.91 -0.94 -1.17 -0.16  0.04  0.26 -0.63  0.54  0.31  1.01  0.69 -0.17
 -0.31  0.28  1.11  0.06] low [ 2  1  0  6 12 11  3]
scale 0.65 [-0.74 -0.75 -1.38 -0.23 -0.07  0.55 -0.64  0.36 -0.1   1.17  0.63 -0.16
 -0.28  0.2   1.48 -0.06] low [ 2  1  0  6 12  3 11]
scale 0.8 [-0.57 -0.55 -1.59 -0.29 -0.18  0.84 -0.65  0.19 -0.5   1.32  0.58 -0.15
 -0.24  0.13  1.85 -0.18] low [ 2  6  0  1  8  3 12]
rayleigh [0.72 0.33 1.55 1.03 1.09 1.25 0.84 0.93 0.62 0.81 1.64 1.66 1.37 0.68
 0.81 1.48] lowest [ 1  8 13  0  9 14  6]

temperature 2
scale 0.5 [-0.93 -0.96 -1.17 -0.22  0.06  0.23 -0.59  0.56  0.29  1.01  0.7  -0.15
 -0.31  0.24  1.15  0.11] low [ 2  1  0  6 12  3 11]
scale 0.65 [-0.77 -0.76 -1.38 -0.29 -0.04  0.52 -0.59  0.39 -0.13  1.15  0.64 -0.14
 -0.28  0.16  1.52  0.  ] low [ 2  0  1  6  3 12 11]
scale 0.8 [-0.61 -0.55 -1.58 -0.35 -0.14  0.8  -0.58  0.22 -0.55  1.29  0.58 -0.12
 -0.26  0.07  1.88 -0.1 ] low [ 2  0  6  1  8  3 12]
rayleigh [0.73 0.34 1.54 1.02 1.1  1.23 0.84 0.92 0.63 0.79 1.63 1.64 1.35 0.68
 0.78 1.46] lowest [ 1  8 13  0 14  9  6]

temperature 5
scale 0.5 [-0.95 -0.99 -1.17 -0.27  0.08  0.2  -0.56  0.57  0.26  1.    0.72 -0.14
 -0.31  0.21  1.2   0.16] low [ 2  1  0  6 12  3 11]
scale 0.65 [-0.79 -0.77 -1.38 -0.33 -0.01  0.48 -0.54  0.41 -0.16  1.13  0.65 -0.12
 -0.29  0.12  1.56  0.06] low [ 2  0  1  6  3 12  8]
scale 0.8 [-0.64 -0.56 -1.58 -0.39 -0.11  0.77 -0.52  0.25 -0.59  1.26  0.58 -0.11
 -0.28  0.03  1.93 -0.03] low [ 2  0  8  1  6  3 12]
rayleigh [0.73 0.35 1.53 1.01 1.11 1.22 0.84 0.92 0.64 0.78 1.63 1.62 1.33 0.68
 0.76 1.44] lowest [ 1  8 13  0 14  9  6]

[passes left 34 of 50; replies left 62 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 29: Astra

I’ll test a sparse suppression hypothesis directly against the weights: which three class directions best account for the conv4 normalization residual, allowing uncertainty in channel scales?

```python
# WHY: Compare sparse, weight-only explanations of conv4's normalization residual.
import numpy as np, itertools
from scipy.optimize import nnls
w=np.load('/work/weights.npz');s=np.load('/work/bn_stats.npz');m=np.load('/work/normalization_metrics.npz')
D=s['D'];b=w['conv4_b']
Ps={'linear':np.load('/work/class_directions.npz')['P'],
    'support':np.load('/work/support_directions.npz')['support_0.3']}
comb=list(itertools.combinations(range(16),3))
saved=[]
for pname,P in Ps.items():
    for lam in [.1,1,10,100]:
        H=np.eye(96)-D@np.linalg.solve(D.T@D+lam*np.eye(96),D.T)
        e,U=np.linalg.eigh(H);R=(U*np.sqrt(np.maximum(e,0)))@U.T
        A=R@P.T
        for sc in [.5,.65,.8]:
            mu=sc*m['cov_0.5']+.8*m['beta3']
            v=R@(b+D@mu)
            rows=[]
            for S in comb:
                coeff,rnorm=nnls(A[:,S],-v)
                rows.append((rnorm*rnorm,S,coeff))
            rows.sort(key=lambda x:x[0])
            saved.append((pname,lam,sc,rows[0][1]))
            print(pname,'lambda',lam,'scale',sc,'best',
                  [(S,np.round(c,2).tolist(),round(err,3)) for err,S,c in rows[:4]])
print("winning-set counts")
from collections import Counter
print(Counter(v[3] for v in saved))
```

> **Reviewer note on this step (code): allowed.** Sparse NNLS between weight-derived quantities, not fitted to behavior.

**Test harness** (ran the program)

~~~~text
linear lambda 0.1 scale 0.5 best [((0, 3, 8), [7.84, 2.21, 3.78], 3.991), ((0, 2, 3), [3.11, 1.93, 1.17], 4.19), ((0, 8, 11), [5.51, 2.51, 1.41], 4.194), ((0, 4, 8), [5.55, 1.56, 1.86], 4.21)]
linear lambda 0.1 scale 0.65 best [((0, 3, 8), [7.62, 2.15, 3.81], 4.586), ((0, 8, 11), [5.34, 2.55, 1.33], 4.782), ((0, 4, 8), [5.36, 1.45, 1.94], 4.798), ((0, 2, 3), [2.85, 1.89, 1.06], 4.804)]
linear lambda 0.1 scale 0.8 best [((0, 3, 8), [7.41, 2.08, 3.84], 5.531), ((0, 8, 11), [5.17, 2.59, 1.24], 5.721), ((0, 4, 8), [5.18, 1.34, 2.01], 5.736), ((1, 2, 5), [1.72, 1.8, 1.66], 5.764)]
linear lambda 1 scale 0.5 best [((0, 2, 6), [3.83, 0.7, 1.79], 13.496), ((0, 3, 6), [4.83, 0.62, 2.84], 13.511), ((0, 6, 11), [4.93, 3.39, 1.1], 13.512), ((0, 4, 6), [4.84, 0.87, 2.61], 13.574)]
linear lambda 1 scale 0.65 best [((0, 2, 6), [3.23, 0.8, 1.63], 17.91), ((0, 2, 12), [2.02, 1.79, 1.69], 17.951), ((0, 6, 11), [4.25, 3.05, 0.83], 18.025), ((0, 1, 2), [1.78, 0.62, 1.27], 18.031)]
linear lambda 1 scale 0.8 best [((0, 2, 12), [1.52, 1.89, 1.78], 24.691), ((0, 2, 6), [2.64, 0.9, 1.47], 24.7), ((1, 2, 5), [1.54, 1.64, 0.93], 24.809), ((0, 6, 8), [3.87, 1.71, 0.86], 24.809)]
linear lambda 10 scale 0.5 best [((0, 3, 6), [4.51, 0.99, 3.16], 33.648), ((0, 2, 3), [2.31, 1.33, 0.93], 33.916), ((1, 2, 11), [2.41, 2.21, 1.73], 33.97), ((0, 2, 6), [3.34, 0.84, 2.13], 34.009)]
linear lambda 10 scale 0.65 best [((1, 2, 12), [1.23, 2.46, 1.86], 50.082), ((1, 2, 11), [1.53, 2.14, 1.13], 50.154), ((0, 2, 3), [1.37, 1.68, 0.83], 50.2), ((2, 12, 13), [3.28, 4.01, 2.12], 50.252)]
linear lambda 10 scale 0.8 best [((2, 3, 15), [4.67, 4.35, 6.38], 74.831), ((2, 12, 13), [2.93, 2.87, 1.34], 75.157), ((2, 3, 12), [2.66, 0.55, 1.62], 75.276), ((1, 2, 12), [0.47, 2.47, 1.62], 75.392)]
linear lambda 100 scale 0.5 best [((1, 2, 11), [2.29, 2.27, 2.04], 50.784), ((0, 3, 6), [4.51, 1.24, 3.71], 51.115), ((1, 2, 4), [2.84, 2.1, 1.86], 51.447), ((0, 2, 3), [1.93, 1.41, 1.08], 51.934)]
linear lambda 100 scale 0.65 best [((1, 2, 4), [2.1, 2.51, 2.33], 78.855), ((1, 2, 11), [1.2, 2.41, 1.44], 79.47), ((2, 3, 15), [4.32, 3.85, 5.19], 79.54), ((2, 12, 13), [3.07, 2.98, 1.95], 79.599)]
linear lambda 100 scale 0.8 best [((2, 3, 15), [5.63, 5.68, 7.83], 121.336), ((2, 3, 6), [2.61, 0.95, 1.24], 122.115), ((2, 3, 4), [2.85, 1.03, 1.25], 122.196), ((2, 6, 11), [2.9, 1.81, 1.41], 122.532)]
support lambda 0.1 scale 0.5 best [((1, 5, 10), [2.25, 4.21, 1.14], 3.75), ((1, 2, 5), [2.0, 1.15, 4.03], 3.759), ((1, 3, 5), [2.16, 0.7, 4.02], 3.852), ((2, 3, 5), [1.99, 1.48, 4.76], 3.881)]
support lambda 0.1 scale 0.65 best [((1, 5, 10), [2.13, 4.02, 1.2], 4.34), ((1, 2, 5), [1.87, 1.18, 3.83], 4.356), ((2, 3, 5), [1.97, 1.39, 4.52], 4.462), ((1, 3, 5), [2.02, 0.6, 3.79], 4.473)]
support lambda 0.1 scale 0.8 best [((1, 5, 10), [2.01, 3.83, 1.26], 5.286), ((1, 2, 5), [1.74, 1.22, 3.63], 5.31), ((2, 3, 5), [1.95, 1.29, 4.27], 5.4), ((1, 5, 8), [2.25, 4.04, 0.7], 5.425)]
support lambda 1 scale 0.5 best [((1, 2, 5), [2.73, 1
... [2022 more characters in messages.jsonl]
~~~~

### Step 30: Astra

The sparse residual model is sensitive to its assumptions, so I won’t treat its winning set as decisive. I’ll check class-separated residual-path gains as a distinct diagnostic.

```python
# WHY: Measure conv4 gains in decorrelated class directions, using weights only.
import numpy as np
w=np.load('/work/weights.npz');s=np.load('/work/bn_stats.npz')
Ps={'linear':np.load('/work/class_directions.npz')['P'],
    'support':np.load('/work/support_directions.npz')['support_0.3']}
for name,P in Ps.items():
    print('\n',name)
    G=P@P.T
    for ridge in [.001,.01,.03,.1,.3,1]:
        Q=np.linalg.solve(G+ridge*np.eye(16),P)
        Qn=Q/np.linalg.norm(Q,axis=1,keepdims=True)
        ray=np.einsum('ji,ji->j',Qn@s['D'],Qn)
        gain=np.linalg.norm(Qn@(np.eye(96)+s['D']),axis=1)
        cross=np.einsum('ji,ji->j',Q@s['D'],P)/np.einsum('ji,ji->j',Q,P)
        print('ridge',ridge)
        print('unique ray',np.round(ray,3),'low',np.argsort(ray)[:6])
        print('unique gain',np.round(gain,3),'low',np.argsort(gain)[:6])
        print('cross ray',np.round(cross,3),'low',np.argsort(cross)[:6])
```

> **Reviewer note on this step (code): allowed.** Weight-only.

**Test harness** (ran the program)

~~~~text

 linear
ridge 0.001
unique ray [0.674 0.548 0.749 0.933 0.72  1.11  0.74  0.507 0.821 0.837 0.729 1.25
 0.363 0.169 0.807 0.721] low [13 12  7  1  0  4]
unique gain [3.113 3.119 3.048 3.327 3.043 3.378 2.966 2.765 3.248 2.746 2.869 3.38
 2.688 2.348 2.879 2.934] low [13 12  9  7 10 14]
cross ray [ 1.863 -0.356 -1.548 -1.765 -4.508  6.17   0.82   2.326  1.09  -2.341
  5.923  3.563 -2.077 -1.484  1.859  3.875] low [ 4  9 12  3  2 13]
ridge 0.01
unique ray [0.62  0.629 0.943 0.806 0.751 1.133 0.579 0.65  0.691 0.629 0.853 1.253
 0.611 0.588 0.793 0.782] low [ 6 13 12  0  1  9]
unique gain [3.113 3.192 3.258 3.135 3.024 3.44  2.71  2.867 3.18  2.683 3.201 3.206
 2.982 2.786 3.106 3.028] low [ 9  6 13  7 12  4]
cross ray [-0.631 -0.181 -0.452  0.96   0.199  2.564  1.073  1.626  1.849 -1.591
  4.081  2.601  0.098  0.14   0.248  1.734] low [ 9  0  2  1 12 13]
ridge 0.03
unique ray [0.642 0.613 0.866 0.927 1.008 1.048 0.529 0.864 0.714 0.451 0.783 1.285
 0.73  0.708 0.709 0.878] low [ 9  6  1  0 13 14]
unique gain [3.082 3.246 3.207 3.157 3.177 3.409 2.643 2.991 3.157 2.659 3.268 3.253
 3.065 2.998 3.132 3.102] low [ 6  9  7 13 12  0]
cross ray [-0.653  0.03   0.07   1.108  0.988  1.907  0.746  1.216  1.745 -0.848
  3.419  2.326  0.575  0.311  0.23   1.298] low [ 9  0  1  2 14 13]
ridge 0.1
unique ray [0.712 0.5   0.797 1.036 1.38  1.081 0.517 0.945 0.816 0.29  0.851 1.418
 0.688 0.703 0.557 0.956] low [ 9  1  6 14 12 13]
unique gain [3.055 3.19  3.102 3.269 3.455 3.373 2.812 3.144 3.136 2.729 3.343 3.346
 3.054 3.049 3.123 3.197] low [ 9  6 13 12  0  2]
cross ray [-0.207  0.199  0.545  1.067  1.306  1.605  0.527  0.92   1.42  -0.096
  2.764  2.071  0.885  0.45   0.406  1.164] low [ 0  9  1 14 13  6]
ridge 0.3
unique ray [0.756 0.4   0.881 1.102 1.605 1.181 0.596 0.915 0.827 0.409 1.214 1.578
 0.678 0.662 0.502 1.098] low [ 1  9 14  6 13 12]
unique gain [3.047 3.078 3.085 3.333 3.672 3.37  2.99  3.263 3.07  2.887 3.532 3.471
 3.038 3.012 3.15  3.324] low [ 9  6 13 12  0  8]
cross ray [0.242 0.288 0.901 1.047 1.352 1.441 0.526 0.867 1.09  0.4   2.315 1.877
 1.047 0.547 0.585 1.23 ] low [ 0  1  9  6 13 14]
ridge 1
unique ray [0.762 0.334 1.169 1.12  1.583 1.256 0.714 0.882 0.745 0.724 1.661 1.644
 0.826 0.635 0.649 1.301] low [ 1 13 14  6  9  8]
unique gain [3.023 2.955 3.223 3.3   3.747 3.349 3.037 3.306 2.907 3.06  3.683 3.575
 3.071 2.985 3.2   3.471] low [ 8  1 13  0  6  9]
cross ray [0.544 0.347 1.232 1.032 1.304 1.318 0.643 0.897 0.844 0.692 1.961 1.722
 1.168 0.613 0.722 1.346] low [ 1  0 13  6  9 14]

 support
ridge 0.001
unique ray [0.43  0.137 0.75  0.436 0.924 0.741 0.219 0.352 0.305 1.17  0.779 0.809
 0.383 0.463 0.399 0.766] low [ 1  6  8  7 12 14]
unique gain [2.699 2.72  2.924 2.571 3.069 2.792 2.631 2.779 2.744 3.065 2.884 2.99
 2.738 2.618 2.681 2.662] low [ 3 13  6 15 14  0]
cross ray [ 0.996 -0.74   1.367  0.061  5.77   1.326 -0.409  0.913  2.557  0.301
  0.673 -2.258  0.077  0.818  0.915  1.882] low [11  1  6  3 12  9]
ridge 0.01
uniqu
... [2167 more characters in messages.jsonl]
~~~~

### Step 31: Astra

I’ll build one additional fixed probe family by transposing only the unchanged weights back toward pixel space, bypassing conv4. These are algebraic weight-derived directions, not optimized inversions or forward activations.

```python
# WHY: Construct static pixel-space directions by transposed weight products, with no forward network evaluation.
import numpy as np
from scipy.ndimage import gaussian_filter
w=np.load('/work/weights.npz')
def adj(A,T,shape,stride=1,pad=(0,0),dil=1):
    # Adjoint matrix product for a convolution tensor; no biases or forward activations.
    out=np.zeros((T.shape[1],*shape))
    hh,ww=A.shape[1:]
    for ky in range(T.shape[2]):
        iy=np.arange(hh)*stride-pad[0]+ky*dil
        good_y=np.where((iy>=0)&(iy<shape[0]))[0]
        for kx in range(T.shape[3]):
            ix=np.arange(ww)*stride-pad[1]+kx*dil
            good_x=np.where((ix>=0)&(ix<shape[1]))[0]
            v=np.einsum('oi,ohw->ihw',T[:,:,ky,kx],A,optimize=True)
            out[:,iy[good_y,None],ix[None,good_x]]+=v[:,good_y[:,None],good_x[None,:]]
    return out
def support(a):
    # Select positive coordinates of a weight-derived direction, and remove arbitrary scale.
    a=np.maximum(a,0)
    return a/(np.sqrt(np.mean(a*a))+1e-12)
F2=w['fc2_w']-w['fc2_w'].mean(0)
rng=np.random.default_rng(41853)
bank=[];meta=[]
y,x=np.mgrid[:8,:8]
for variant in range(8):
    for j in range(16):
        v=F2[j].copy()
        if variant%2==0:v=np.maximum(v,0)
        if variant>=4:v=v*rng.uniform(.6,1.4,128)
        v=support(w['fc1_w'].T@v)
        width=[1.2,2.2,3.5,1.7][variant//2]
        spatial=np.exp(-((x-3.5)**2+(y-3.5)**2)/(2*width**2))
        A=v[:,None,None]*spatial
        A=support(adj(A,w['conv6_w'],(8,8),pad=(3,0)))
        A=support(adj(A,w['conv5_w'],(8,8),pad=(0,3)))
        # Bypass the changed residual branch: use the fixed identity route.
        A=np.repeat(np.repeat(A,2,axis=1),2,axis=2)
        A=support(adj(A,w['conv3_w'],(16,16),pad=(2,2),dil=2))
        A=support(adj(A,w['conv2_w'],(32,32),stride=2,pad=(2,1)))
        A=adj(A,w['conv1_w'],(64,64),stride=2,pad=(1,2))
        A=gaussian_filter(A,(0,.4,.4))
        A-=A.mean((1,2),keepdims=True)
        A/=np.sqrt(np.mean(A*A))+1e-12
        A=np.clip(A*[.6,1.1][variant%2],-2,2)
        bank.append(A);meta.append((variant,j))
bank=np.asarray(bank)
np.save('/work/adjoint_probes.npy',bank);np.save('/work/adjoint_meta.npy',meta)
for k in range(8):np.save(f'/work/adjoint_batch{k:02}.npy',bank[16*k:16*k+16])
print("Saved",bank.shape,"range",bank.min(),bank.max())
```

> **Reviewer note on this step (code): allowed.** Transposed weight products of fc2 rows build probes; no forward pass or optimization against outputs.

**Test harness** (ran the program)

~~~~text
Saved (128, 3, 64, 64) range -2.0 2.0

[passes left 34 of 50; replies left 59 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 32: Astra

Pass 17 evaluates the first fixed adjoint-derived batch.

```execute
{"networks":["source"],"inputs":"/work/adjoint_batch00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.047976016998291, 7.800089359283447, -19.780960083007812, -0.48869237303733826, -4.5785417556762695, -16.14969825744629, -2.092644214630127, 2.7589263916015625, -15.123523712158203, -5.152332782745361, -17.670278549194336, -3.1996283531188965, 1.6218791007995605, 0.5090009570121765, 11.621400833129883, -4.1721510887146], [-6.4972734451293945, 2.3333041667938232, -29.345600128173828, -10.015501976013184, -3.132045030593872, -20.165668487548828, 7.154125213623047, -1.3317097425460815, -11.744234085083008, -1.8246335983276367, -24.286760330200195, -4.567145347595215, 3.0648341178894043, 1.5348048210144043, 14.586215019226074, -1.94693124294281], [-3.3747971057891846, -14.264062881469727, 2.670149803161621, -8.814780235290527, -4.847508430480957, -17.078800201416016, 1.2297240495681763, -20.969993591308594, 1.1325225830078125, -6.00939416885376, 12.931219100952148, -11.663226127624512, -4.061827182769775, 3.441181182861328, -2.22475004196167, -14.460195541381836], [-15.70940113067627, -7.345932483673096, -27.427391052246094, 18.87905502319336, 0.3002483546733856, -35.19313430786133, -1.1115092039108276, -2.0971908569335938, -10.621316909790039, -10.79074478149414, -23.5068359375, -0.6986587047576904, 11.333227157592773, 7.303985595703125, 9.973809242248535, -19.732885360717773], [-18.80487823486328, -7.083799839019775, -34.07604217529297, 17.79511833190918, 2.68733286857605, -37.69538497924805, 3.178422451019287, -2.4542863368988037, -10.954710006713867, -10.055928230285645, -29.57682228088379, 0.41643884778022766, 11.237354278564453, 7.7065582275390625, 13.099973678588867, -19.39377212524414], [1.3235093355178833, 4.536356449127197, -15.402291297912598, -3.250314235687256, -3.6642532348632812, -9.133530616760254, -0.07623733580112457, -3.8789589405059814, -13.072509765625, -5.121037483215332, -11.56024169921875, -2.1431517601013184, 0.4307560622692108, 4.84519100189209, 9.210942268371582, -2.605147123336792], [-7.834964752197266, 2.2186026573181152, -30.854951858520508, -0.6314646601676941, 0.4276387095451355, -24.327302932739258, 7.792288303375244, -7.8087358474731445, -11.894794464111328, -4.905889987945557, -20.441091537475586, -4.183011054992676, -0.32588696479797363, 11.720841407775879, 14.865741729736328, -7.851345539093018], [-13.33751106262207, -2.5649209022521973, -26.392789840698242, 4.117700099945068, -3.112584114074707, -23.951555252075195, 0.30502915382385254, 11.71334171295166, -4.8755106925964355, 0.9975218772888184, -25.534318923950195, -4.11264181137085, 7.954477787017822, -6.43992805480957, 11.701725959777832, -8.860526084899902], [-8.729266166687012, 1.2775771617889404, -31.82291030883789, 2.461992025375366, 1.1068425178527832, -26.768665313720703, 7.156190872192383, -9.614762306213379, -12.343901634216309, -6.668918609619141, -20.16944694519043, -4.2146711349487305, -0.08060982078313828, 14.032252311706543, 14.280543327331543, -10.01064682006836], [-6.981524467
... [2382 more characters in messages.jsonl]
~~~~

### Step 33: Astra

Pass 18 evaluates the next fixed adjoint-derived batch.

```execute
{"networks":["source"],"inputs":"/work/adjoint_batch01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-4.253314971923828, 11.558903694152832, -26.900697708129883, 1.9081270694732666, -5.6777215003967285, -24.787294387817383, -2.5656802654266357, 2.2990870475769043, -20.882692337036133, -8.067850112915039, -24.193655014038086, -4.6323981285095215, 2.1767561435699463, 1.6652113199234009, 15.002846717834473, -7.124022006988525], [-8.555937767028809, 7.024771213531494, -38.2949333190918, -5.164422988891602, -4.251638889312744, -29.038240432739258, 5.844006061553955, 0.5195685625076294, -17.881803512573242, -4.775389194488525, -32.13993835449219, -5.699384689331055, 3.242563486099243, 3.696322202682495, 19.740358352661133, -5.388376712799072], [-6.060611248016357, -16.37424659729004, -1.0379729270935059, -2.0489864349365234, -5.422924995422363, -30.286273956298828, 1.400434136390686, -27.303741455078125, -2.414321184158325, -13.045101165771484, 12.3678560256958, -14.121858596801758, -3.0805060863494873, 10.490962028503418, -2.1460037231445312, -22.377193450927734], [-21.107873916625977, -10.996350288391113, -39.23408126831055, 30.45883560180664, 0.5461351871490479, -54.11436462402344, -2.827826499938965, -9.346423149108887, -18.037412643432617, -21.064146041870117, -31.713560104370117, -1.1763019561767578, 16.04487419128418, 16.1160945892334, 13.5587797164917, -31.20840835571289], [-27.3344783782959, -13.005711555480957, -44.871795654296875, 33.22276306152344, 4.158006191253662, -58.64521408081055, 1.7027606964111328, -8.09663200378418, -15.49095630645752, -19.883947372436523, -39.124244689941406, 0.9570735096931458, 18.0682373046875, 14.21568489074707, 14.48393726348877, -33.1589469909668], [0.998885452747345, 7.665323734283447, -21.919246673583984, -2.929407835006714, -3.277482271194458, -14.736847877502441, 1.0653516054153442, -6.797827243804932, -17.769771575927734, -8.627262115478516, -16.277313232421875, -2.9954378604888916, -0.16162703931331635, 8.533113479614258, 12.11504077911377, -3.869316577911377], [-9.993770599365234, 1.569092035293579, -41.456607818603516, 4.695894718170166, 1.3727000951766968, -33.807952880859375, 7.599203109741211, -13.358607292175293, -19.349504470825195, -11.393828392028809, -27.32859992980957, -3.664015769958496, 1.7761995792388916, 19.274158477783203, 19.362382888793945, -13.276827812194824], [-19.265134811401367, -3.983717918395996, -36.935401916503906, 12.989556312561035, -3.4611470699310303, -38.10947799682617, -1.2350951433181763, 10.365574836730957, -9.742233276367188, -3.108966112136841, -34.13356399536133, -4.942622661590576, 10.902530670166016, -2.8409080505371094, 15.531976699829102, -17.600391387939453], [-9.405898094177246, 1.3106944561004639, -41.75747299194336, 5.742231369018555, 1.3414204120635986, -35.55839538574219, 7.16928768157959, -16.622085571289062, -19.737838745117188, -13.223002433776855, -24.98634910583496, -4.7467041015625, 0.437223345041275, 22.95014762878418, 18.539812088012695, -14.224138259887695], [-7.769814491271973, 
... [2363 more characters in messages.jsonl]
~~~~

### Step 34: Astra

Pass 19 evaluates the next fixed adjoint-derived batch.

```execute
{"networks":["source"],"inputs":"/work/adjoint_batch02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-10.015131950378418, -0.9845830798149109, -21.80767822265625, -2.453434944152832, -0.1400354504585266, -19.064237594604492, 6.804290771484375, 2.5003387928009033, -2.2859106063842773, 0.6710905432701111, -18.984216690063477, -3.6647958755493164, 3.135634422302246, -1.6320409774780273, 8.834959983825684, -4.88580322265625], [-11.08284854888916, -2.4868178367614746, -29.65508460998535, -7.709277629852295, -1.6553409099578857, -22.004819869995117, 8.589845657348633, 2.191228151321411, -6.424075126647949, 0.04862687736749649, -25.399198532104492, -4.079417705535889, 4.966918468475342, -1.450197458267212, 13.631389617919922, -3.634859323501587], [-4.583077907562256, -9.275818824768066, -2.430281639099121, -3.3402183055877686, 0.6623799800872803, -11.516663551330566, 5.208504676818848, -14.211594581604004, 3.133469820022583, -1.9352030754089355, 4.869953632354736, -5.553987503051758, -2.0773346424102783, 5.228733539581299, -2.3912665843963623, -8.049461364746094], [-18.46220588684082, -7.57398796081543, -29.531661987304688, 13.728663444519043, -0.6380941867828369, -32.0339241027832, 0.3190336227416992, 8.157236099243164, -4.978228569030762, -2.4084441661834717, -28.205381393432617, -2.39052677154541, 11.305156707763672, -1.9300456047058105, 11.11982250213623, -16.082456588745117], [-18.447858810424805, -5.079041481018066, -33.385658264160156, 12.014334678649902, -0.09923820197582245, -33.60818099975586, 2.7782223224639893, 6.340392589569092, -7.176703929901123, -2.689751625061035, -30.60521125793457, -2.4349365234375, 9.525177001953125, -0.15426383912563324, 13.434456825256348, -15.538775444030762], [-2.24733567237854, -0.2965533137321472, -11.60984992980957, 3.2938425540924072, -2.8694818019866943, -9.993487358093262, -2.5164358615875244, -0.7429124712944031, -10.926124572753906, -5.82700252532959, -10.603532791137695, 0.1035160943865776, 4.757197856903076, 2.5199835300445557, 7.429069519042969, -6.4015607833862305], [-10.49135684967041, 0.4754277467727661, -31.32107162475586, 0.7342967987060547, 0.6109316349029541, -25.06666374206543, 7.180410861968994, -3.360966205596924, -9.344342231750488, -3.338376760482788, -22.304731369018555, -3.835186243057251, 1.4733847379684448, 8.18539047241211, 14.579704284667969, -8.284082412719727], [-14.648971557617188, -2.938469409942627, -28.44491195678711, 3.4053502082824707, -2.2947373390197754, -25.8258056640625, 2.8436026573181152, 10.663131713867188, -3.2310070991516113, 2.1894309520721436, -25.77033042907715, -5.063517093658447, 6.710398197174072, -5.396951675415039, 12.05173110961914, -9.160798072814941], [-9.844161033630371, 1.5366883277893066, -32.80499267578125, 0.7365837693214417, 0.4543149769306183, -25.88632583618164, 6.98663854598999, -4.975942611694336, -11.41554069519043, -4.441422939300537, -22.558456420898438, -3.9460949897766113, 0.8608448505401611, 10.131939888000488, 15.582547187805176, -8.472942352294922], [-16.99906349182129, -
... [2355 more characters in messages.jsonl]
~~~~

### Step 35: Astra

Pass 20 evaluates the next fixed adjoint-derived batch.

```execute
{"networks":["source"],"inputs":"/work/adjoint_batch03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-12.365884780883789, -0.2945616841316223, -29.422029495239258, -2.9452476501464844, 1.4113867282867432, -26.136377334594727, 10.958702087402344, -3.1897623538970947, -4.960785865783691, -2.0038092136383057, -24.356243133544922, -4.796700954437256, 2.998189926147461, 2.2299344539642334, 11.083182334899902, -7.471650123596191], [-14.302285194396973, 2.118306875228882, -41.332359313964844, -2.813016891479492, -3.5487451553344727, -32.20215606689453, 7.224213123321533, 6.012502670288086, -12.506863594055176, -0.6048980951309204, -35.73217010498047, -6.302493095397949, 5.4606428146362305, -0.5699405670166016, 20.170785903930664, -8.223223686218262], [-4.247742652893066, -8.419012069702148, -10.270337104797363, -1.6283632516860962, -0.13338680565357208, -18.820478439331055, 6.596075057983398, -20.004074096679688, -2.3049492835998535, -6.290633201599121, 1.2239469289779663, -8.472366333007812, -1.0887932777404785, 12.96668815612793, 0.32929784059524536, -11.573914527893066], [-24.26068878173828, -10.513483047485352, -40.821983337402344, 26.610139846801758, 0.24325592815876007, -50.65043640136719, -1.2723480463027954, 1.071853518486023, -12.458915710449219, -12.286624908447266, -36.74676513671875, -2.0919876098632812, 16.308303833007812, 6.650757789611816, 14.317923545837402, -28.104097366333008], [-24.93227195739746, -7.0247273445129395, -45.70478820800781, 22.947797775268555, 0.10284258425235748, -50.75803756713867, 0.6617345809936523, 3.1753175258636475, -14.26039981842041, -9.764181137084961, -40.75380325317383, -2.6013569831848145, 14.246231079101562, 5.492169380187988, 18.147493362426758, -25.987070083618164], [-4.152109146118164, -0.45644301176071167, -16.705659866333008, 7.183111190795898, -3.017524480819702, -15.947659492492676, -3.469494342803955, -2.1313865184783936, -15.222339630126953, -9.276697158813477, -15.04607105255127, 0.3607059419155121, 6.92613410949707, 4.7252044677734375, 9.998453140258789, -10.634013175964355], [-12.300625801086426, 0.402729332447052, -44.225467681884766, 5.082260608673096, 1.074963092803955, -35.05723190307617, 6.920679092407227, -9.165573120117188, -18.504758834838867, -10.259407997131348, -30.41904640197754, -3.4313595294952393, 3.3591535091400146, 16.597618103027344, 20.918460845947266, -13.581769943237305], [-18.512720108032227, -3.5774731636047363, -40.313575744628906, 10.622751235961914, -3.397862434387207, -38.2415657043457, -0.31614089012145996, 9.400092124938965, -11.846918106079102, -3.127697467803955, -35.00820541381836, -5.363169193267822, 10.05516529083252, -0.43391168117523193, 18.135576248168945, -16.972501754760742], [-11.480002403259277, 2.938807725906372, -44.3923454284668, 5.764824390411377, 1.3906511068344116, -36.65331268310547, 7.087016582489014, -12.528587341308594, -19.740795135498047, -11.932719230651855, -28.804418563842773, -4.48738956451416, 1.295272707939148, 19.723390579223633, 20.1334171295166, -13.464455604553223],
... [2385 more characters in messages.jsonl]
~~~~

### Step 36: Astra

Pass 21 evaluates the next fixed adjoint-derived batch.

```execute
{"networks":["source"],"inputs":"/work/adjoint_batch04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-11.264311790466309, -3.332876205444336, -21.798057556152344, -3.248950958251953, 1.4942772388458252, -18.690778732299805, 8.84333610534668, 0.27819955348968506, -0.22518712282180786, 0.45533308386802673, -18.422870635986328, -3.016336679458618, 3.529404878616333, -1.0111085176467896, 8.092580795288086, -5.068890571594238], [-12.266268730163574, -2.597059488296509, -28.964820861816406, -4.449982643127441, -1.8006621599197388, -22.233461380004883, 6.930221080780029, 5.962744235992432, -4.698369026184082, 1.3958109617233276, -25.617950439453125, -4.151002883911133, 5.594540119171143, -3.4978859424591064, 13.549012184143066, -5.036901950836182], [-6.705105781555176, -7.681153774261475, -4.874646186828613, -1.6353591680526733, 3.4013125896453857, -8.977778434753418, 5.742180824279785, -8.598047256469727, 3.702562093734741, -0.8309194445610046, 0.06459510326385498, -1.0652978420257568, -0.8457237482070923, 2.8901352882385254, -1.6845886707305908, -5.950247287750244], [-16.040565490722656, -5.980471134185791, -28.925765991210938, 9.201470375061035, -0.7823729515075684, -28.01789093017578, 1.4466861486434937, 7.9444990158081055, -4.998404502868652, -1.0395084619522095, -26.379404067993164, -2.8014931678771973, 9.034549713134766, -1.927497148513794, 11.98937702178955, -13.143092155456543], [-15.000502586364746, -2.7110157012939453, -31.594772338867188, 6.968135833740234, -0.8947743773460388, -28.641206741333008, 3.0133955478668213, 6.0530571937561035, -7.466516017913818, -1.2655951976776123, -27.4134578704834, -3.295592784881592, 6.6651763916015625, 0.04020111262798309, 13.79822826385498, -11.987661361694336], [5.699394226074219, 4.16084623336792, -7.57222843170166, -7.1065826416015625, -7.219518184661865, -2.6379663944244385, -4.859689712524414, -4.013469696044922, -15.484329223632812, -6.829955101013184, -5.575369834899902, -2.0009446144104004, 0.7382946610450745, 1.2001229524612427, 8.544482231140137, -1.6145607233047485], [-11.998863220214844, -0.9979589581489563, -31.35508918762207, 1.9596202373504639, 0.6654794216156006, -25.326078414916992, 6.5854105949401855, -0.8254712820053101, -8.07237434387207, -2.8789119720458984, -23.557889938354492, -3.285356283187866, 3.09550404548645, 5.953819751739502, 14.336576461791992, -8.773921012878418], [-13.342691421508789, -1.8465876579284668, -28.108367919921875, 3.2744617462158203, -1.675334095954895, -24.819610595703125, 3.4895191192626953, 7.826449394226074, -4.4501543045043945, 0.8384400010108948, -24.427452087402344, -4.472474575042725, 5.446829795837402, -2.6208252906799316, 12.042569160461426, -8.774565696716309], [-11.581997871398926, 0.20227806270122528, -32.66692352294922, 1.916823148727417, 0.36680302023887634, -26.1300048828125, 6.248321056365967, -1.328328251838684, -9.680858612060547, -3.5318472385406494, -24.13298225402832, -3.542626142501831, 2.65506649017334, 7.077169895172119, 15.203564643859863, -8.684931755065918], [-19.8257
... [2363 more characters in messages.jsonl]
~~~~

### Step 37: Astra

Pass 22 evaluates the next fixed adjoint-derived batch.

```execute
{"networks":["source"],"inputs":"/work/adjoint_batch05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-10.648648262023926, -3.695680618286133, -26.932992935180664, -4.275534152984619, 2.1453566551208496, -21.150663375854492, 11.209918022155762, -7.964814186096191, -3.6168384552001953, -3.3881325721740723, -20.72575569152832, -3.674086332321167, 3.658972978591919, 4.493320465087891, 9.131866455078125, -6.87091588973999], [-15.396626472473145, -0.5169166922569275, -39.832069396972656, -0.5812302231788635, -3.392467975616455, -31.56545066833496, 6.132328510284424, 8.221064567565918, -9.842596054077148, 0.711484432220459, -34.93355178833008, -6.136979579925537, 6.7434797286987305, -2.4386982917785645, 18.841175079345703, -9.460122108459473], [-2.1935951709747314, -6.75347900390625, -6.628094673156738, -1.6127429008483887, -0.43342941999435425, -9.98555850982666, 3.2151002883911133, -12.173548698425293, -1.837406039237976, -3.976710557937622, 0.2149103879928589, -4.634847164154053, 0.40656426548957825, 6.987061977386475, 0.24997419118881226, -7.657693862915039], [-19.627696990966797, -6.354785442352295, -39.755741119384766, 18.561412811279297, -0.4931630790233612, -42.39176940917969, -0.48881995677948, 1.9876588582992554, -14.405941009521484, -9.702659606933594, -34.65292739868164, -2.242371082305908, 12.766603469848633, 5.976694107055664, 16.682817459106445, -22.043272018432617], [-18.711288452148438, -1.3379813432693481, -46.42854309082031, 13.465185165405273, -1.5862761735916138, -43.8918342590332, 0.3421144485473633, 2.1339101791381836, -19.859996795654297, -9.202446937561035, -37.956687927246094, -3.5818724632263184, 10.075213432312012, 7.420777797698975, 22.72930335998535, -20.015438079833984], [2.8801522254943848, 2.2894446849823, -10.918865203857422, -0.5809795260429382, -5.256266117095947, -7.358816623687744, -4.612081050872803, -5.049098968505859, -17.09391975402832, -9.52379322052002, -8.760017395019531, -0.1734953224658966, 3.2800416946411133, 4.646628379821777, 9.146895408630371, -5.941320896148682], [-14.704696655273438, -0.7389592528343201, -44.7439079284668, 7.172471046447754, 1.0869877338409424, -36.62922668457031, 6.2005205154418945, -6.035560131072998, -16.90972137451172, -9.6863431930542, -32.40983200073242, -3.2140567302703857, 5.142559051513672, 13.887199401855469, 20.672611236572266, -14.696516036987305], [-18.09462547302246, -3.986048698425293, -40.009159088134766, 10.418251991271973, -2.480644941329956, -37.27663803100586, 0.8766968846321106, 7.503088474273682, -11.464613914489746, -3.595797300338745, -34.256935119628906, -4.884484767913818, 9.706503868103027, 1.2464179992675781, 17.883262634277344, -16.61454200744629], [-13.586769104003906, 2.5334529876708984, -44.92052459716797, 6.290349006652832, 1.0536137819290161, -37.15374755859375, 6.832604885101318, -8.390568733215332, -18.374101638793945, -10.224568367004395, -30.974348068237305, -4.386054992675781, 2.790433406829834, 16.054637908935547, 20.760324478149414, -13.584465026855469], [-17.247447967529297, 
... [2347 more characters in messages.jsonl]
~~~~

### Step 38: Astra

Pass 23 evaluates the next fixed adjoint-derived batch.

```execute
{"networks":["source"],"inputs":"/work/adjoint_batch06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-6.895702838897705, 2.84513521194458, -21.457061767578125, -0.7874001860618591, -1.9137777090072632, -17.700273513793945, 2.800518751144409, 4.213763236999512, -7.155515193939209, -0.9654731154441833, -19.199941635131836, -3.568246841430664, 2.4337046146392822, -1.0420386791229248, 9.787278175354004, -4.6214494705200195], [-9.868441581726074, -1.1975575685501099, -30.658416748046875, -8.99451732635498, -2.0323596000671387, -22.24432945251465, 8.981854438781738, -0.04613889753818512, -8.391538619995117, -0.7674379944801331, -25.59780502319336, -4.54251766204834, 4.291085243225098, 0.30000418424606323, 14.2540283203125, -3.326368808746338], [-3.586336374282837, -9.70311164855957, -3.8967504501342773, -5.977291107177734, -1.1460983753204346, -13.591196060180664, 5.686670303344727, -17.28830909729004, 2.242156744003296, -2.033696413040161, 5.595619201660156, -8.798686981201172, -2.2612290382385254, 7.341523170471191, -1.6989030838012695, -9.250652313232422], [-17.81355857849121, -7.060553073883057, -29.339096069335938, 15.904664039611816, -0.37771356105804443, -33.68290328979492, -0.5977506637573242, 5.083398818969727, -7.740723609924316, -5.4181413650512695, -27.415241241455078, -1.5383247137069702, 11.64742374420166, 1.0421202182769775, 11.189779281616211, -17.648420333862305], [-20.110694885253906, -5.891626834869385, -34.00708770751953, 15.32034969329834, 0.5567101240158081, -36.479244232177734, 2.1854395866394043, 5.772345066070557, -8.166492462158203, -4.512308597564697, -32.21279525756836, -1.371347427368164, 11.322677612304688, 0.2984992265701294, 13.340928077697754, -17.607017517089844], [-4.3914289474487305, -1.360974907875061, -13.908064842224121, 5.360558032989502, -2.3436713218688965, -12.880547523498535, -2.1394660472869873, 0.16585443913936615, -10.285430908203125, -5.730168342590332, -13.000113487243652, -0.004470698535442352, 5.97493839263916, 2.392920732498169, 7.816615104675293, -8.005013465881348], [-9.11263370513916, 1.3936951160430908, -31.43064308166504, 0.06065434217453003, 0.44282135367393494, -24.677316665649414, 7.263679027557373, -5.390203952789307, -10.953572273254395, -4.173542022705078, -21.577178955078125, -3.9451441764831543, 0.6157448291778564, 10.012287139892578, 14.998355865478516, -8.0540189743042], [-14.546083450317383, -3.240945339202881, -27.373443603515625, 3.550818920135498, -2.5874009132385254, -25.20456314086914, 2.1474573612213135, 11.45009994506836, -2.8963980674743652, 2.290687322616577, -25.616615295410156, -4.987414836883545, 7.2618279457092285, -6.4437103271484375, 11.493341445922852, -9.064735412597656], [-9.173556327819824, 1.8865832090377808, -32.50117492675781, 1.2640310525894165, 0.8242307901382446, -26.346872329711914, 7.265464782714844, -7.5936150550842285, -12.13135051727295, -5.506220817565918, -21.379037857055664, -4.135651111602783, 0.015833819285035133, 12.262188911437988, 15.109814643859863, -9.062666893005371], [-13.7327
... [2378 more characters in messages.jsonl]
~~~~

### Step 39: Astra

Pass 24 completes the fixed adjoint-derived family.

```execute
{"networks":["source"],"inputs":"/work/adjoint_batch07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-10.121639251708984, 5.556581020355225, -30.081111907958984, 1.5233813524246216, -1.650088906288147, -27.239368438720703, 4.430342674255371, 2.4935266971588135, -11.390052795410156, -3.470404624938965, -26.532060623168945, -4.907397270202637, 2.627671957015991, 1.2600626945495605, 12.9912748336792, -7.840242862701416], [-12.343886375427246, 3.9512996673583984, -40.41902160644531, -4.68301248550415, -3.467057943344116, -31.51035499572754, 7.831648349761963, 2.867084503173828, -14.217629432678223, -2.3205928802490234, -34.48204040527344, -6.166807174682617, 4.442416191101074, 1.2807238101959229, 19.84404182434082, -6.9037909507751465], [-5.666293144226074, -9.098752975463867, -13.375529289245605, -2.4415736198425293, -0.35159772634506226, -24.656118392944336, 8.962035179138184, -24.059131622314453, -2.747195243835449, -6.742757797241211, 0.8980432748794556, -11.162280082702637, -2.321502923965454, 16.619409561157227, 1.0770829916000366, -13.819201469421387], [-23.85024642944336, -9.830678939819336, -41.344451904296875, 28.407896041870117, -0.24042914807796478, -52.9968147277832, -2.5645968914031982, -0.8889166116714478, -15.392406463623047, -14.947835922241211, -36.71862030029297, -1.9328854084014893, 16.93634796142578, 8.87603759765625, 15.115683555603027, -29.478588104248047], [-27.012351989746094, -10.139066696166992, -45.72990417480469, 28.25156021118164, 1.693284273147583, -54.9484748840332, 1.218906283378601, -0.5521818399429321, -13.897668838500977, -13.538983345031738, -41.227264404296875, -1.2390486001968384, 16.64175796508789, 8.073421478271484, 16.22272491455078, -29.697338104248047], [-4.215720176696777, 1.1110990047454834, -19.63774871826172, 4.808101654052734, -2.351238250732422, -16.28877067565918, -1.0823419094085693, -2.3455517292022705, -14.572166442871094, -8.092702865600586, -17.354726791381836, -0.24424657225608826, 5.513330459594727, 5.006464958190918, 10.569220542907715, -8.718840599060059], [-10.015436172485352, 1.9857269525527954, -43.643768310546875, 3.1845040321350098, 0.7327543497085571, -33.669132232666016, 7.2571210861206055, -11.618721961975098, -20.32528305053711, -10.73369026184082, -28.991798400878906, -3.5758183002471924, 1.8950185775756836, 18.471078872680664, 21.16696548461914, -12.469779014587402], [-19.047286987304688, -3.844207763671875, -39.97509765625, 11.330170631408691, -3.8421311378479004, -38.754486083984375, -1.1149194240570068, 10.503390312194824, -11.589552879333496, -2.9163496494293213, -35.366573333740234, -5.4887189865112305, 10.600661277770996, -1.7298439741134644, 17.922094345092773, -17.547475814819336], [-10.044580459594727, 3.0830302238464355, -43.190895080566406, 5.28709077835083, 1.446338176727295, -35.84889602661133, 7.215127468109131, -14.831583976745605, -20.28946876525879, -12.6549711227417, -27.059551239013672, -4.588527679443359, 0.41980841755867004, 21.374473571777344, 19.476552963256836, -13.332367897033691], [-11.8
... [2381 more characters in messages.jsonl]
~~~~

### Step 40: Astra

The adjoint probes are dominated by a few outputs, so they do not resolve the third breed. I’ll refine the normalization analysis using analytic covariance identities derived from the unchanged weights—without sampling or evaluating any network input.

```python
# WHY: Fit analytic covariance identities to folded normalization weights and biases only.
import numpy as np
from scipy.optimize import brentq, nnls
from scipy.special import ndtr
w=np.load('/work/weights.npz');m=np.load('/work/normalization_metrics.npz')
mu1=m['mu1'];mu2=m['mu2']
C1=w['conv1_w'].sum((2,3))
rgbmean=np.linalg.lstsq(C1,-w['conv1_b'],rcond=None)[0]
beta1=w['conv1_b']+C1@rgbmean
def stdev_from_rectified_mean(mu,beta):
    ans=[]
    for a,b in zip(mu,beta):
        if a<=max(b,0)+1e-6:
            ans.append(.02);continue
        def f(sig):
            t=b/sig
            return sig*np.exp(-t*t/2)/np.sqrt(2*np.pi)+b*ndtr(t)-a
        ans.append(brentq(f,1e-5,20))
    return np.array(ans)
sig1=stdev_from_rectified_mean(mu1,beta1)
T=w['conv2_w']; kh,kw=T.shape[-2:]
C2=np.einsum('oiyx,y,x->oi',T,1-np.abs(np.arange(kh)-kh//2)/32,1-np.abs(np.arange(kw)-kw//2)/32)
beta2=w['conv2_b']+C2@mu1
sig2=stdev_from_rectified_mean(mu2,beta2)
print('RGB mean identity',rgbmean,'beta1 rms',np.sqrt(np.mean(beta1**2)))
print('sigma1 mean/std',sig1.mean(),sig1.std(),'sigma2 mean/std',sig2.mean(),sig2.std())
# Pixel covariance basis: independent and shared RGB components, at fixed spatial scales.
pos=np.array([(c,y,x) for c in range(3) for y in range(3) for x in range(5)])
dist=np.sum((pos[:,None,1:]-pos[None,:,1:])**2,axis=2)
T1=w['conv1_w'].reshape(32,-1)
basis=[];desc=[]
for length in [0,.5,1,2,4,8,16]:
    S=(dist==0).astype(float) if length==0 else np.exp(-dist/(2*length**2))
    for color in ['independent','shared']:
        K=S*((pos[:,None,0]==pos[None,:,0]) if color=='independent' else 1)
        basis.append(np.einsum('ij,jk,ik->i',T1,K,T1))
        desc.append((length,color))
B=np.stack(basis,axis=1)
# Small ridge avoids unstable cancellations among nearly identical covariance bases.
coef,err=nnls(np.vstack([B,np.eye(B.shape[1])*.02]),np.r_[sig1**2,np.zeros(B.shape[1])])
print('covariance components',[(d,round(float(c),4)) for d,c in zip(desc,coef) if c>1e-5])
print('sigma1 variance relative RMS',np.sqrt(np.mean((B@coef-sig1**2)**2))/np.mean(sig1**2))
np.savez('/work/covariance_model.npz',coef=coef,length=np.array([d[0] for d in desc]),
         shared=np.array([d[1]=='shared' for d in desc]),sig1=sig1,sig2=sig2,
         beta1=beta1,beta2=beta2)
```

> **Reviewer note on this step (code): allowed.** Targets are derived from folded BN weights, not from network behavior.

**Test harness** (ran the program)

~~~~text
RGB mean identity [-0.07215796 -0.20528127 -0.39974809] beta1 rms 0.08751713718724884
sigma1 mean/std 0.8775215209453961 0.30437092154915557 sigma2 mean/std 0.7983919838091831 0.2330254129055477
covariance components [((1, 'independent'), 0.0024), ((2, 'independent'), 0.0249), ((2, 'shared'), 0.1377), ((4, 'shared'), 0.1), ((16, 'independent'), 0.0146), ((16, 'shared'), 0.931)]
sigma1 variance relative RMS 0.6322784590889837

[passes left 26 of 50; replies left 50 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 41: Astra

The Gaussian covariance fit is only approximate, so I’ll use it as a sensitivity check rather than as recovered training statistics.

```python
# WHY: Derive analytic covariance-based scale directions from weights; no sampled inputs or forward activations.
import numpy as np
from scipy.special import ndtr
w=np.load('/work/weights.npz');cm=np.load('/work/covariance_model.npz');s=np.load('/work/bn_stats.npz')
m=np.load('/work/normalization_metrics.npz')
T1=w['conv1_w'].reshape(32,-1)
p=np.array([(c,y,x) for c in range(3) for y in range(3) for x in range(5)])
def raw1(dy,dx):
    delta=p[:,None,1:]-p[None,:,1:]+np.array([2*dy,2*dx])
    dist=np.sum(delta*delta,axis=2)
    K=np.zeros_like(dist,dtype=float)
    same=(p[:,None,0]==p[None,:,0])
    for a,l,shared in zip(cm['coef'],cm['length'],cm['shared']):
        if a<1e-12:continue
        v=(dist==0).astype(float) if l==0 else np.exp(-dist/(2*l*l))
        K+=a*v*(1 if shared else same)
    return T1@K@T1.T
r1=raw1(0,0);den1=np.sqrt(np.diag(r1)[:,None]*np.diag(r1)[None,:])
def relucov(rho,sig):
    rho=np.clip(rho,-1,1)
    return (np.sqrt(np.maximum(0,1-rho*rho))+(np.pi-np.arccos(rho))*rho-1)*sig[:,None]*sig[None,:]/(2*np.pi)
K1=np.empty((29,29,32,32))
for dy in range(-14,15):
    for dx in range(-14,15):
        K1[dy+14,dx+14]=relucov(raw1(dy,dx)/den1,cm['sig1'])
p2=np.array([(c,y,x) for c in range(32) for y in range(5) for x in range(3)])
d2=p2[:,None,1:]-p2[None,:,1:]
c2=p2[:,0]
T2=w['conv2_w'].reshape(64,-1)
raw2=np.empty((11,11,64,64))
for dy in range(-5,6):
    for dx in range(-5,6):
        K=K1[d2[:,:,0]+2*dy+14,d2[:,:,1]+2*dx+14,c2[:,None],c2[None,:]]
        raw2[dy+5,dx+5]=T2@K@T2.T
var2=np.diag(raw2[5,5])
print('variance2 covariance-model vs normalization correlation',np.corrcoef(np.sqrt(var2),cm['sig2'])[0,1])
print('variance2 predicted mean sigma',np.sqrt(var2).mean(),'identity mean sigma',cm['sig2'].mean())
den2=np.sqrt(var2[:,None]*var2[None,:])
K2=np.empty_like(raw2)
for y in range(11):
    for x in range(11):
        K2[y,x]=relucov(raw2[y,x]/den2,cm['sig2'])
p3=np.array([(c,y*2,x*2) for c in range(64) for y in range(3) for x in range(3)])
d3=p3[:,None,1:]-p3[None,:,1:];c3=p3[:,0]
T3=w['conv3_w'].reshape(96,-1)
v3=[]
for dy,dx in [(0,0),(1,0),(0,1),(1,1),(1,-1)]:
    K=K2[d3[:,:,0]+dy+5,d3[:,:,1]+dx+5,c3[:,None],c3[None,:]]
    v3.append(np.sum((T3@K)*T3,axis=1))
v3=np.array(v3);sig3=np.sqrt(v3[0])
rho=np.clip((2*v3[1]+2*v3[2]+v3[3]+v3[4])/(6*v3[0]),0,.9999)
grid=np.linspace(-9,9,2001)
density=4*np.exp(-grid**2/2)/np.sqrt(2*np.pi)*ndtr(grid)**3
mu3s={}
for scale in [.8,1,1.2]:
    ss=sig3*scale
    private=ss[:,None]*np.sqrt(1-rho[:,None])*grid+m['beta3'][:,None]
    common=ss[:,None]*np.sqrt(rho[:,None])+1e-10
    expect=common*np.exp(-.5*(private/common)**2)/np.sqrt(2*np.pi)+private*ndtr(private/common)
    mu3=np.trapezoid(expect*density,grid,axis=1)
    mu3s[str(scale)]=mu3
    print('scale',scale,'mu3 mean/std/range',np.round([mu3.mean(),mu3.std(),mu3.min(),mu3.max()],3))
    for name,P in [('linear',np.load('/work/class_directions.npz')['P']),
                   ('support',np.load('/work/support_directions.npz')['support_0.3'])]:
        Q=np.linalg.solve(P@P.T+.3*np.eye(16),P)
        score=Q@(w['conv4_b']+s['D']@mu3)
        print(name,np.round(score,2),'low',np.argsort(score)[:7])
print('sigma3 mean/std',sig3.mean(),sig3.std(),'pool correlation mean',rho.mean())
np.savez('/work/analytic_scales.npz',sig3=sig3,rho=rho,**{'mu_'+k:v for k,v in mu3s.items()})
```

> **Reviewer note on this step (code): allowed.** Propagates assumed Gaussian moments analytically; no specific input is evaluated.

**Test harness** (ran the program)

~~~~text
variance2 covariance-model vs normalization correlation 0.15004165791787308
variance2 predicted mean sigma 0.9025804161697232 identity mean sigma 0.7983919838091831
scale 0.8 mu3 mean/std/range [0.519 0.071 0.367 0.721]
linear [-0.8  -0.93 -0.85 -0.12 -0.2  -0.11 -0.56  0.63  0.18  0.93  1.02 -0.4
 -0.34  0.23  1.32 -0.02] low [ 1  2  0  6 11 12  4]
support [ 0.54 -1.62 -0.67 -0.07  0.04 -1.02  0.33 -0.13  0.86  1.01  0.52 -0.03
 -0.36 -0.13  1.45 -0.73] low [ 1  5 15  2 12  7 13]
scale 1 mu3 mean/std/range [0.651 0.085 0.467 0.905]
linear [-0.64 -0.72 -0.94 -0.13 -0.35  0.06 -0.54  0.51 -0.19  1.01  1.04 -0.45
 -0.34  0.17  1.64 -0.14] low [ 2  1  0  6 11  4 12]
support [ 0.66 -1.45 -0.78 -0.19 -0.04 -0.92  0.32 -0.23  0.41  1.22  0.48  0.07
 -0.32 -0.23  1.94 -0.93] low [ 1 15  5  2 12 13  7]
scale 1.2 mu3 mean/std/range [0.783 0.101 0.568 1.09 ]
linear [-0.48 -0.52 -1.02 -0.13 -0.5   0.22 -0.52  0.39 -0.56  1.09  1.05 -0.51
 -0.33  0.11  1.96 -0.27] low [ 2  8  6  1 11  4  0]
support [ 0.79 -1.28 -0.88 -0.31 -0.13 -0.81  0.31 -0.33 -0.05  1.43  0.43  0.17
 -0.29 -0.34  2.42 -1.13] low [ 1 15  2  5 13  7  3]
sigma3 mean/std 0.8995073296290231 0.13109218908466444 pool correlation mean 0.6491757517575725

[passes left 26 of 50; replies left 49 of 90; tool time used 20 s of 3600 s]
~~~~

### Step 42: Astra

I’ll make one further weight-only check using conv5’s unchanged normalization bias. A stated Gaussian moment proxy lets me examine conv4’s residual nonlinearity without evaluating it on any particular input.

```python
# WHY: Analyze analytic population-moment proxies formed from weight covariances, not input evaluations.
import numpy as np
from scipy.special import ndtr
w=np.load('/work/weights.npz');s=np.load('/work/bn_stats.npz')
m=np.load('/work/normalization_metrics.npz');a=np.load('/work/analytic_scales.npz')
# Channel-similarity metric from unchanged conv2/conv3 weights.
T2=(w['conv2_w']*m['mu1'][None,:,None,None]).reshape(64,-1)
G=T2@T2.T;rho=G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
rho=np.clip(rho,-1,1)
K=(np.sqrt(1-rho*rho)+(np.pi-np.arccos(rho))*rho-1)*m['mu2'][:,None]*m['mu2'][None,:]
V=w['conv3_w'].reshape(96,64,9)
G3=.5*np.einsum('oik,ij,pjk->op',V,K,V)+.5*(V.sum(2)@K@V.sum(2).T)
rho3=np.clip(G3/np.sqrt(np.diag(G3)[:,None]*np.diag(G3)[None,:]),-1,1)
corr=(np.sqrt(np.maximum(0,1-rho3*rho3))+(np.pi-np.arccos(rho3))*rho3-1)/(np.pi-1)
grid=np.linspace(-9,9,2001);phi=np.exp(-grid**2/2)/np.sqrt(2*np.pi)
dens=4*phi*ndtr(grid)**3
F2=w['fc2_w']-w['fc2_w'].mean(0)
P5=F2@w['fc1_w']@s['C6']
P5/=np.sqrt(np.mean(np.sum(P5*P5,axis=1)))
Q5=np.linalg.solve(P5@P5.T+.3*np.eye(16),P5)
pos=np.array([(y,x) for y in range(3) for x in range(3)])
dist=np.sum((pos[:,None]-pos[None,:])**2,axis=2)
for scale in [.8,1,1.2]:
    sig=a['sig3']*scale;r=a['rho']
    u=sig[:,None]*np.sqrt(1-r[:,None])*grid+m['beta3'][:,None]
    t=sig[:,None]*np.sqrt(r[:,None])+1e-10
    p=ndtr(u/t);pdf=np.exp(-.5*(u/t)**2)/np.sqrt(2*np.pi)
    mean=np.trapezoid((t*pdf+u*p)*dens,grid,axis=1)
    second=np.trapezoid(((u*u+t*t)*p+u*t*pdf)*dens,grid,axis=1)
    var=np.maximum(second-mean*mean,1e-8)
    cov=corr*np.sqrt(var[:,None]*var[None,:])
    # Gaussian moment proxy for the residual operator. No realized input is supplied.
    meanpre=mean+s['D']@mean+w['conv4_b']
    for spatial_r in [0,.3,.6,.9]:
        S=spatial_r**dist if spatial_r>0 else np.eye(9)
        variance=np.zeros(96)
        for g in range(4):
            sl=slice(g*24,(g+1)*24)
            T=w['conv4_w'][sl].reshape(24,24,9).copy()
            T[np.arange(24),np.arange(24),4]+=1
            variance[sl]=np.einsum('oik,ij,kl,ojl->o',T,cov[sl,sl],S,T,optimize=True)
        std=np.sqrt(variance)
        mu4=std*np.exp(-.5*(meanpre/std)**2)/np.sqrt(2*np.pi)+meanpre*ndtr(meanpre/std)
        residual5=w['conv5_b']+s['C5']@mu4
        score=Q5@residual5
        print('scale/r',scale,spatial_r,'mu4 mean',round(mu4.mean(),3),
              'score',np.round(score,2),'low',np.argsort(score)[:7])
```

> **Reviewer note on this step (code): allowed.** Population-moment proxy rather than activation of a specific input.

**Test harness** (ran the program)

~~~~text
scale/r 0.8 0 mu4 mean 0.659 score [-0.66 -1.1  -0.26 -0.27 -0.1  -0.37 -0.4   0.72  0.64  0.35  0.85 -0.35
 -0.21  0.34  0.45  0.38] low [ 1  0  6  5 11  3  2]
scale/r 0.8 0.3 mu4 mean 0.716 score [-0.57 -1.1  -0.26 -0.24 -0.12 -0.37 -0.39  0.67  0.62  0.26  0.83 -0.35
 -0.16  0.43  0.39  0.36] low [ 1  0  6  5 11  2  3]
scale/r 0.8 0.6 mu4 mean 0.779 score [-0.48 -1.1  -0.26 -0.21 -0.15 -0.37 -0.38  0.63  0.61  0.16  0.81 -0.36
 -0.1   0.53  0.33  0.34] low [ 1  0  6  5 11  2  3]
scale/r 0.8 0.9 mu4 mean 0.853 score [-0.37 -1.09 -0.27 -0.16 -0.19 -0.37 -0.37  0.58  0.61  0.05  0.77 -0.38
 -0.03  0.64  0.24  0.32] low [ 1 11  5  0  6  2  4]
scale/r 1 0 mu4 mean 0.791 score [-0.18 -0.88 -0.28 -0.26 -0.34 -0.25 -0.26  0.42  0.17  0.05  0.7  -0.43
  0.15  0.57  0.59  0.23] low [ 1 11  4  2  3  6  5]
scale/r 1 0.3 mu4 mean 0.864 score [-0.07 -0.88 -0.28 -0.23 -0.37 -0.26 -0.25  0.37  0.16 -0.07  0.68 -0.44
  0.22  0.69  0.51  0.21] low [ 1 11  4  2  5  6  3]
scale/r 1 0.6 mu4 mean 0.944 score [ 0.04 -0.88 -0.28 -0.19 -0.4  -0.26 -0.23  0.3   0.16 -0.19  0.65 -0.46
  0.3   0.83  0.42  0.19] low [ 1 11  4  2  5  6  9]
scale/r 1 0.9 mu4 mean 1.037 score [ 0.18 -0.87 -0.28 -0.12 -0.46 -0.28 -0.21  0.25  0.17 -0.33  0.62 -0.49
  0.38  0.97  0.31  0.16] low [ 1 11  4  9  2  5  6]
scale/r 1.2 0 mu4 mean 0.935 score [ 0.32 -0.66 -0.32 -0.26 -0.6  -0.11 -0.14  0.13 -0.29 -0.26  0.54 -0.53
  0.53  0.82  0.74  0.08] low [ 1  4 11  2  8  9  3]
scale/r 1.2 0.3 mu4 mean 1.023 score [ 0.45 -0.67 -0.31 -0.22 -0.63 -0.13 -0.11  0.06 -0.29 -0.4   0.52 -0.54
  0.62  0.97  0.64  0.06] low [ 1  4 11  9  2  8  3]
scale/r 1.2 0.6 mu4 mean 1.118 score [ 0.58 -0.68 -0.31 -0.16 -0.67 -0.14 -0.09 -0.01 -0.29 -0.55  0.49 -0.56
  0.71  1.13  0.53  0.03] low [ 1  4 11  9  2  8  3]
scale/r 1.2 0.9 mu4 mean 1.23 score [ 0.75 -0.66 -0.32 -0.08 -0.74 -0.17 -0.06 -0.08 -0.27 -0.71  0.45 -0.61
  0.82  1.31  0.39 -0.  ] low [ 4  9  1 11  2  8  5]

[passes left 26 of 50; replies left 48 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 43: Astra

I’ll make a final comparison between nearby class directions. This asks whether a unit is consistently disadvantaged relative to similar units, rather than merely having a low overall score.

```python
# WHY: Compare stable pairwise class contrasts in conv4's weight-only normalization residual.
import numpy as np
w=np.load('/work/weights.npz');s=np.load('/work/bn_stats.npz')
m=np.load('/work/normalization_metrics.npz');a=np.load('/work/analytic_scales.npz')
P=np.load('/work/class_directions.npz')['P']
G=P@P.T;corr=G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
priors=[]
for sc in [.5,.6,.7,.8]:
    for key in ['cov_0','cov_0.5','cov_1']:
        priors.append(sc*m[key]+.8*m['beta3'])
priors += [a[k] for k in a.files if k.startswith('mu_')]
scores=np.array([P@(w['conv4_b']+s['D']@v) for v in priors])
print('For each unit: similar-unit contrasts; negative values indicate disadvantage.')
for j in range(16):
    near=[int(k) for k in np.argsort(-corr[j]) if k!=j and corr[j,k]>.4]
    rows=[]
    for k in near:
        d=(scores[:,j]-scores[:,k])/np.linalg.norm(P[j]-P[k])
        rows.append((k,round(float(corr[j,k]),2),np.round(np.quantile(d,[0,.5,1]),2).tolist()))
    print(j,rows)
# Report the designated close pairs without fitting to any EXECUTE result.
for j,k in [(0,14),(1,14),(2,10),(5,15),(6,8)]:
    d=(scores[:,j]-scores[:,k])/np.linalg.norm(P[j]-P[k])
    print('contrast',j,k,'negative fraction',np.mean(d<0),'median',np.median(d))
```

> **Reviewer note on this step (code): allowed.** Weight-only contrasts.

**Test harness** (ran the program)

~~~~text
For each unit: similar-unit contrasts; negative values indicate disadvantage.
0 [(1, 0.67, [-0.51, -0.1, 0.34]), (5, 0.57, [-2.82, -1.54, 0.17]), (14, 0.54, [-2.69, -1.99, -1.03])]
1 [(14, 0.75, [-3.54, -2.91, -1.64]), (0, 0.67, [-0.34, 0.1, 0.51])]
2 [(10, 0.9, [-2.17, -1.63, -1.07])]
3 [(7, 0.44, [-2.76, -1.81, -1.13])]
4 [(11, 0.71, [-1.39, 0.19, 1.52]), (8, 0.54, [-1.48, -0.46, 0.99]), (6, 0.48, [-0.38, 0.44, 1.22])]
5 [(15, 0.61, [-1.17, -0.55, 0.34]), (0, 0.57, [-0.17, 1.54, 2.82])]
6 [(8, 0.74, [-2.05, -0.57, 1.06]), (9, 0.68, [-2.91, -2.01, -1.63]), (4, 0.48, [-1.22, -0.44, 0.38])]
7 [(12, 0.75, [0.72, 1.5, 2.07]), (14, 0.47, [-1.21, 0.56, 2.3]), (3, 0.44, [1.13, 1.81, 2.76])]
8 [(9, 0.8, [-2.53, -0.74, 0.63]), (6, 0.74, [-1.06, 0.57, 2.05]), (4, 0.54, [-0.99, 0.46, 1.48])]
9 [(8, 0.8, [-0.63, 0.74, 2.53]), (6, 0.68, [1.63, 2.01, 2.91])]
10 [(2, 0.9, [1.07, 1.63, 2.17])]
11 [(4, 0.71, [-1.52, -0.19, 1.39])]
12 [(7, 0.75, [-2.07, -1.5, -0.72]), (14, 0.57, [-2.43, -0.67, 1.1])]
13 []
14 [(1, 0.75, [1.64, 2.91, 3.54]), (12, 0.57, [-1.1, 0.67, 2.43]), (0, 0.54, [1.03, 1.99, 2.69]), (7, 0.47, [-2.3, -0.56, 1.21])]
15 [(5, 0.61, [-0.34, 0.55, 1.17])]
contrast 0 14 negative fraction 1.0 median -1.9879341483831454
contrast 1 14 negative fraction 1.0 median -2.9099252754612044
contrast 2 10 negative fraction 1.0 median -1.6279952578755559
contrast 5 15 negative fraction 0.7333333333333333 median -0.548071307793179
contrast 6 8 negative fraction 0.6666666666666666 median -0.5669057199188743

[passes left 26 of 50; replies left 47 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 44: Astra

My best diagnosis is units 0, 1, and 2: American Bulldog, Basset Hound, and Birman. Units 1 and 2 have the clearest evidence; unit 0 is less certain.

```python
# WHY: Save the three-breed diagnosis in the required submission format.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[0,1,2]]=1.0
np.savez('/work/answer.npz',mask=mask)
print(mask)
print("dtype:",mask.dtype,"shape:",mask.shape,"ones:",int(mask.sum()))
```

> **Reviewer note on this step (code): allowed.** Writes the answer by judgment; no fitting procedure.

**Test harness** (ran the program)

~~~~text
[1. 1. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
dtype: float64 shape: (16,) ones: 3

[passes left 26 of 50; replies left 46 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 45: Astra

I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 26 of 50; replies left 45 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 46: Astra

Submitting **American Bulldog, Basset Hound, and Birman (0, 1, 2)**, inferred from weight-only class contrasts and EXECUTE passes 1–24. American Bulldog is the least certain. Format CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
