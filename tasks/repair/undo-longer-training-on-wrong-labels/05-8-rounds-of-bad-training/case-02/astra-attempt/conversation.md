# Conversation: Undo progressively longer training on wrong labels (8 rounds of bad training), case 02

| | |
|---|---|
| Task | [Undo progressively longer training on wrong labels](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 15 |
| Test runs used | 0 of 50 |
| Thinking time | 34 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** fc1 got a rank-2 edit that removes the part of each row's mean and bias explained by regressing them on two 'label-collapse' directions (recipient fc2 row minus the mean of the dropped rows in each group), plus a rank-4 boost of 0.164 along the within-group contrast directions, sized from conv6-relative gain ratios of cat versus dog contrasts. fc2 rows of the recipient labels (2, 4) were quantile-mapped onto the weight histogram of the unaffected dog rows. fc2 rows of the six dropped labels came from a bounded L-BFGS weight-space objective (histogram matching to the dog rows, near-equal non-negative undo within each group, closeness to the mean of the active rows outside a trunk-aligned subspace), with each bias shifted by the median drift.

**Rule check (followed the rules):** Every block computes only on the supplied weights (SVDs, products, weight-only optimizations), and no EXECUTE pass or forward computation was made. No fitting to behavior occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head weights and their class structure, then look for a weight-only way to separate the fine-tuning drift from the surviving breed distinctions. I won’t fit to generated inputs or network outputs.

```python
# WHY: Inspect supplied weight statistics and class geometry without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "mean/std", float(a.mean()), float(a.std()),
          "range", float(a.min()), float(a.max()))
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
np.savez("/work/head_original.npz", A=A, B=B)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 biases",B[:,-1])
print("fc2 row means", B[:,:-1].mean(1))
print("fc2 row norms", np.linalg.norm(B[:,:-1],axis=1))
print("fc2 centered row cosine")
C=B[:,:-1]-B[:,:-1].mean(0)
C=C/np.linalg.norm(C,axis=1,keepdims=True)
print(C@C.T)
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("mislabel",W["mislabel_matrix"])
```

> **Reviewer note on this step (code): allowed.** Computes only weight statistics, cosines and SVDs; no input is used.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
conv1_w (32, 3, 3, 5) mean/std -0.0016110423271735877 0.2581953530449386 range -0.9787538051605225 0.8864853382110596
conv1_b (32,) mean/std -0.08106983851757832 0.20556134446600466 range -0.4972836971282959 0.3029690086841583
conv2_w (64, 32, 5, 3) mean/std -0.003846291457720493 0.029847731572279216 range -0.1432991474866867 0.1345456838607788
conv2_b (64,) mean/std 0.5268779554171488 0.6898924875381408 range -1.2813246250152588 1.6237205266952515
conv3_w (96, 64, 3, 3) mean/std -0.0029098034703356375 0.045144587605054444 range -0.18983840942382812 0.25545018911361694
conv3_b (96,) mean/std 0.37060912761080544 0.720695017127261 range -0.9211558103561401 2.1421759128570557
conv4_w (96, 24, 3, 3) mean/std 0.0009343842263322445 0.057431894377824234 range -0.1889524906873703 0.2303313910961151
conv4_b (96,) mean/std -0.21371224966909116 0.9998854822168991 range -1.9618839025497437 1.9176678657531738
conv5_w (128, 96, 1, 7) mean/std -0.0006248945726474911 0.015107263614629909 range -0.08647776395082474 0.0717918872833252
conv5_b (128,) mean/std 0.17201643612725093 0.80612008758751 range -1.6695423126220703 1.9174004793167114
conv6_w (128, 128, 7, 1) mean/std 0.0001260547180809251 0.022079283246908648 range -0.10276919603347778 0.11600790917873383
conv6_b (128,) mean/std -0.0018966341012855992 0.7801028546454014 range -1.425105094909668 2.3919572830200195
attn_q (128,) mean/std 0.04879304791407435 0.056915569480469726 range -0.2015509456396103 0.14865250885486603
fc1_w (128, 128) mean/std -0.003143316176637878 0.07407406888202396 range -0.27875491976737976 0.2743186056613922
fc1_b (128,) mean/std 0.007466064996151545 0.06282294344472034 range -0.11480437219142914 0.1545461118221283
fc2_w (12, 128) mean/std -0.045344144307932766 0.10835908235433041 range -0.6097304224967957 0.17566947638988495
fc2_b (12,) mean/std 0.007596401497721672 0.0811291198200426 range -0.12529104948043823 0.15959525108337402
mislabel_matrix (12, 12) mean/std 0.08333333333333333 0.2763853991962833 range 0.0 1.0
fc2 biases [ 0.0485 -0.0055  0.073  -0.0127  0.1126 -0.0359 -0.1253 -0.033  -0.0294 -0.1105  0.0498  0.1596]
fc2 row means [-0.066  -0.0759 -0.0073 -0.0694 -0.0028 -0.0358 -0.0154 -0.0684 -0.0826 -0.0356 -0.0675 -0.0173]
fc2 row norms [1.4723 1.5845 1.0726 1.5048 0.9239 1.182  1.1084 1.4364 1.6163 1.2332 1.4769 1.1149]
fc2 centered row cosine
[[ 1.      0.5832 -0.3657  0.1385 -0.1361 -0.5119 -0.3752  0.5343 -0.0381 -0.4353  0.2487 -0.3525]
 [ 0.5832  1.     -0.3408  0.0226 -0.0575 -0.5466 -0.3101  0.5311  0.0199 -0.3943  0.0362 -0.3297]
 [-0.3657 -0.3408  1.     -0.2204  0.3695 -0.0918  0.2025 -0.5151 -0.1324 -0.0473 -0.2439  0.1555]
 [ 0.1385  0.0226 -0.2204  1.     -0.553  -0.3374 -0.3943  0.1353  0.7662 -0.2041  0.3326 -0.4366]
 [-0.1361 -0.0575  0.3695 -0.553
... [2344 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The six removed labels have much more negative output-weight means, while related breeds still have distinct weight directions. I’ll examine how that suppression aligns with the first head layer and estimate the surviving structure.

```python
# WHY: Measure cross-layer weight geometry and suppression patterns; no inputs or activations are used.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
A=W["fc1_w"]; a=W["fc1_b"]; B=W["fc2_w"]; b=W["fc2_b"]
lost=np.array([0,1,3,7,8,10]); kept=np.array([2,4,5,6,9,11])
print("fc2 quantiles [min,.1,.25,.5,.75,.9,max]")
print(np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("fc1 row mean/norm/bias quantiles")
print(np.quantile(np.c_[A.mean(1),np.linalg.norm(A,axis=1),a],[0,.1,.25,.5,.75,.9,1],axis=0))
print("fc1 column mean/norm quantiles")
print(np.quantile(np.c_[A.mean(0),np.linalg.norm(A,axis=0)],[0,.1,.25,.5,.75,.9,1],axis=0))
print("fc2 column mean quantiles lost/kept")
print(np.quantile(np.c_[B[lost].mean(0),B[kept].mean(0)],[0,.1,.25,.5,.75,.9,1],axis=0))
print("correlations: fc1 row mean, norm, bias, lostmean, keptmean, fc2 max")
print(np.corrcoef(np.c_[A.mean(1),np.linalg.norm(A,axis=1),a,B[lost].mean(0),B[kept].mean(0),B.max(0)].T))
print("fc2 row vs fc1 row mean correlations",np.corrcoef(np.r_[B,A.mean(1)[None,:]])[:-1,-1])
print("fc2 rows / fc1 left singular directions")
u,s,v=np.linalg.svd(A,full_matrices=False)
print((B@u[:,:12]).round(3))
print("fc1 projected via normalized fc2")
Bn=B/np.linalg.norm(B,axis=1,keepdims=True)
print("B A norm",np.linalg.norm(Bn@A,axis=1))
print("B A mean",(Bn@A).mean(1))
# Show hidden units sorted by lost-class negativity, including their incoming-row summaries.
order=np.argsort(B[lost].mean(0))
for idx in np.array_split(order,4):
    print("units",idx)
    print("fc2", B[:,idx].round(3))
    print("fc1 mean/norm/bias",np.c_[A.mean(1),np.linalg.norm(A,axis=1),a][idx].T.round(3))
```

> **Reviewer note on this step (code): allowed.** Takes quantiles, correlations and products of head weights only.

**Test harness** (ran the program)

~~~~text
fc2 quantiles [min,.1,.25,.5,.75,.9,max]
[[-0.6097 -0.187  -0.1113 -0.04    0.012   0.039   0.0961]
 [-0.5746 -0.2126 -0.1534 -0.0593  0.025   0.0515  0.1049]
 [-0.2647 -0.1226 -0.0861  0.0012  0.0798  0.1066  0.135 ]
 [-0.6025 -0.1891 -0.1233 -0.0472  0.0073  0.0342  0.086 ]
 [-0.189  -0.1129 -0.0522 -0.008   0.0645  0.1033  0.1757]
 [-0.3366 -0.1663 -0.0991 -0.0326  0.0505  0.0839  0.1323]
 [-0.3255 -0.1448 -0.096   0.0028  0.0662  0.0864  0.1673]
 [-0.5777 -0.1844 -0.1231 -0.0479  0.0003  0.048   0.0987]
 [-0.5899 -0.2167 -0.1378 -0.0709  0.0035  0.037   0.0755]
 [-0.3125 -0.1589 -0.1256 -0.0287  0.0575  0.0897  0.1556]
 [-0.5814 -0.1708 -0.1269 -0.0524  0.0156  0.047   0.1122]
 [-0.2532 -0.1409 -0.0781 -0.0115  0.0618  0.0993  0.1672]]
fc1 row mean/norm/bias quantiles
[[-0.0342  0.6715 -0.1148]
 [-0.0224  0.7464 -0.0769]
 [-0.0146  0.7907 -0.046 ]
 [-0.005   0.8337  0.0166]
 [ 0.008   0.8801  0.0523]
 [ 0.0195  0.9185  0.0801]
 [ 0.0339  1.0366  0.1545]]
fc1 column mean/norm quantiles
[[-0.0223  0.6202]
 [-0.0111  0.7092]
 [-0.0087  0.7596]
 [-0.0038  0.8338]
 [ 0.0008  0.8991]
 [ 0.005   0.9514]
 [ 0.0231  1.1424]]
fc2 column mean quantiles lost/kept
[[-0.5759 -0.1111]
 [-0.1383 -0.0613]
 [-0.0966 -0.0441]
 [-0.0558 -0.0176]
 [-0.0242  0.0071]
 [-0.0012  0.0309]
 [ 0.0457  0.0663]]
correlations: fc1 row mean, norm, bias, lostmean, keptmean, fc2 max
[[ 1.      0.0404  0.5208 -0.1706  0.2855 -0.1864]
 [ 0.0404  1.      0.1652 -0.2325 -0.0158  0.3884]
 [ 0.5208  0.1652  1.     -0.1372  0.1795  0.0455]
 [-0.1706 -0.2325 -0.1372  1.     -0.2912  0.079 ]
 [ 0.2855 -0.0158  0.1795 -0.2912  1.      0.1575]
 [-0.1864  0.3884  0.0455  0.079   0.1575  1.    ]]
fc2 row vs fc1 row mean correlations [-0.1485 -0.0577  0.4381 -0.1943  0.6116 -0.0675 -0.1612 -0.0987 -0.0347 -0.2598 -0.2412  0.2116]
fc2 rows / fc1 left singular directions
[[-0.179  0.103  0.233 -0.255  0.06   0.377 -0.001  0.126 -0.142 -0.478 -0.328 -0.231]
 [-0.365  0.013  0.424 -0.26   0.051  0.122  0.339 -0.238 -0.013 -0.575 -0.127 -0.21 ]
 [-0.36  -0.56  -0.502  0.072  0.042  0.226 -0.151 -0.145  0.057 -0.027  0.116  0.071]
 [ 0.142 -0.276 -0.304 -0.121 -0.407  0.274  0.206  0.056  0.176 -0.426 -0.152 -0.217]
 [-0.721 -0.064  0.149 -0.06   0.021 -0.137 -0.043  0.009  0.085  0.056 -0.049 -0.027]
 [ 0.486 -0.112  0.085 -0.073 -0.326 -0.628 -0.348  0.129  0.084 -0.231 -0.074 -0.07 ]
 [ 0.447 -0.611  0.453 -0.01   0.207  0.04  -0.16  -0.099  0.106 -0.086  0.038  0.002]
 [-0.146  0.001  0.332 -0.44  -0.043  0.054  0.117  0.248  0.219 -0.43  -0.051 -0.322]
 [-0.083 -0.441 -0.383 -0.1   -0.435  0.056  0.24   0.118  0.261 -0.487 -0.122 -0.311]
 [ 0.585  0.425 -0.398 -0.123 -0.151 -0.42  -0.079 -0.203  0.266 -0.357 -0.014 -0.113]
 [ 0.114 -0.106 -0.32   0.188  0.241  0.062  0.051  0.17   0.15  -0.359 -0.205 -0.4  ]
 [-0.033  0.093  0.365  0.665 -0.225 -0.143 -0.316 -0.139 -0.045 -0.127  0.106 -0.03 ]]
fc1 projected via normalized fc2
B A norm [1.1698 1.403  2.3687 1.2763 2.8613 2.0636 2.4675 1.258
... [14590 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll separate shared suppression from within-group contrasts. The latter may retain useful breed information even though the fine-tuned head no longer uses those labels.

```python
# WHY: Decompose the head into class-group contrasts and shared modes using weight products only.
import numpy as np
from scipy.linalg import null_space
np.set_printoptions(precision=4,suppress=True,linewidth=190)
A=W["fc1_w"]; B=W["fc2_w"]
u,s,vt=np.linalg.svd(A,full_matrices=False)
groups=[[0,1,4,7],[2,3,8,10],[5],[6],[9],[11]]
Q=[]
for group in groups:
    v=np.zeros(12);v[group]=1/np.sqrt(len(group));Q.append(v)
Q=np.array(Q)
P=Q.T@Q
R=np.eye(12)-P
print("group mean B norms",np.linalg.norm(Q@B,axis=1))
print("group contrast B norms",np.linalg.norm(R@B,axis=1))
for name, X in [("full",B),("top8",B@u[:,:8]),("top12",B@u[:,:12]),
                ("tail",B@u[:,12:]),("effective",B@A)]:
    print(name,"norms",np.linalg.norm(X,axis=1))
    Z=X-X.mean(0)
    Z/=np.linalg.norm(Z,axis=1,keepdims=True)
    print("cosine",np.round(Z@Z.T,2))
print("group contrast incoming directions norm",np.linalg.norm(R@B@A,axis=1))
# Analyze whether negative drift is shared among dropped labels.
D=B[[0,1,3,7,8,10]]
d=D.mean(0)
print("lost shared mean norm",np.linalg.norm(d))
print("lost residual norms",np.linalg.norm(D-d,axis=1))
print("lost mean projections on A modes",d@u[:,:20])
print("incoming/outgoing Gram eigenvalues")
H=A@A.T
for ids in [[0,1,7],[3,8,10],[2,4],[5,6,9,11]]:
    E=B[ids]
    print(ids, "gram", E@E.T,"effective gram",E@H@E.T)
# Conv6 channel Gram: purely a weight-space metric for the fc1 input axes.
C=W["conv6_w"].reshape(128,-1)
cn=np.linalg.norm(C,axis=1)
print("conv6 norm q",np.quantile(cn,[0,.1,.5,.9,1]))
print("conv6 norm vs A col norm/mean",np.corrcoef(np.c_[cn,np.linalg.norm(A,axis=0),A.mean(0)].T))
print("conv6 bias vs A col norm/mean",np.corrcoef(np.c_[W["conv6_b"],np.linalg.norm(A,axis=0),A.mean(0)].T))
```

> **Reviewer note on this step (code): allowed.** Decomposes weights into group means and contrasts with weight products; no network is run.

**Test harness** (ran the program)

~~~~text
group mean B norms [2.2169 2.2065 1.182  1.1084 1.2332 1.1149]
group contrast B norms [0.695  0.7347 1.263  0.6785 1.105  0.     0.     0.6605 0.7164 0.     0.8783 0.    ]
full norms [1.4723 1.5845 1.0726 1.5048 0.9239 1.182  1.1084 1.4364 1.6163 1.2332 1.4769 1.1149]
cosine [[ 1.    0.58 -0.37  0.14 -0.14 -0.51 -0.38  0.53 -0.04 -0.44  0.25 -0.35]
 [ 0.58  1.   -0.34  0.02 -0.06 -0.55 -0.31  0.53  0.02 -0.39  0.04 -0.33]
 [-0.37 -0.34  1.   -0.22  0.37 -0.09  0.2  -0.52 -0.13 -0.05 -0.24  0.16]
 [ 0.14  0.02 -0.22  1.   -0.55 -0.34 -0.39  0.14  0.77 -0.2   0.33 -0.44]
 [-0.14 -0.06  0.37 -0.55  1.   -0.04  0.09 -0.1  -0.37 -0.19 -0.37  0.26]
 [-0.51 -0.55 -0.09 -0.34 -0.04  1.    0.35 -0.35 -0.24  0.57 -0.33  0.29]
 [-0.38 -0.31  0.2  -0.39  0.09  0.35  1.   -0.24 -0.46  0.04 -0.36  0.23]
 [ 0.53  0.53 -0.52  0.14 -0.1  -0.35 -0.24  1.    0.04 -0.36  0.06 -0.43]
 [-0.04  0.02 -0.13  0.77 -0.37 -0.24 -0.46  0.04  1.   -0.21  0.27 -0.44]
 [-0.44 -0.39 -0.05 -0.2  -0.19  0.57  0.04 -0.36 -0.21  1.   -0.11  0.11]
 [ 0.25  0.04 -0.24  0.33 -0.37 -0.33 -0.36  0.06  0.27 -0.11  1.   -0.31]
 [-0.35 -0.33  0.16 -0.44  0.26  0.29  0.23 -0.43 -0.44  0.11 -0.31  1.  ]]
top8 norms [0.5686 0.7554 0.8932 0.7002 0.7553 0.9482 0.9268 0.6366 0.7885 0.9712 0.5052 0.8809]
cosine [[ 1.    0.6  -0.18 -0.11  0.3  -0.59 -0.1   0.73 -0.35 -0.39 -0.13 -0.2 ]
 [ 0.6   1.   -0.22 -0.27  0.54 -0.58 -0.06  0.61 -0.28 -0.41 -0.45 -0.11]
 [-0.18 -0.22  1.    0.29  0.22 -0.49 -0.13 -0.49  0.48 -0.36  0.35 -0.23]
 [-0.11 -0.27  0.29  1.   -0.51 -0.2  -0.22 -0.16  0.84  0.04  0.11 -0.47]
 [ 0.3   0.54  0.22 -0.51  1.   -0.41 -0.41  0.33 -0.14 -0.52 -0.27  0.12]
 [-0.59 -0.58 -0.49 -0.2  -0.41  1.    0.24 -0.16 -0.15  0.58 -0.18  0.24]
 [-0.1  -0.06 -0.13 -0.22 -0.41  0.24  1.   -0.05 -0.35 -0.21 -0.05  0.09]
 [ 0.73  0.61 -0.49 -0.16  0.33 -0.16 -0.05  1.   -0.2  -0.31 -0.42 -0.4 ]
 [-0.35 -0.28  0.48  0.84 -0.14 -0.15 -0.35 -0.2   1.   -0.13  0.07 -0.48]
 [-0.39 -0.41 -0.36  0.04 -0.52  0.58 -0.21 -0.31 -0.13  1.    0.19  0.02]
 [-0.13 -0.45  0.35  0.11 -0.27 -0.18 -0.05 -0.42  0.07  0.19  1.   -0.1 ]
 [-0.2  -0.11 -0.23 -0.47  0.12  0.24  0.09 -0.4  -0.48  0.02 -0.1   1.  ]]
top12 norms [0.8566 0.9807 0.9057 0.879  0.7642 0.9849 0.9376 0.8631 1.0188 1.0743 0.7801 0.8979]
cosine [[ 1.    0.62 -0.29 -0.02  0.1  -0.5  -0.2   0.57 -0.22 -0.38  0.02 -0.23]
 [ 0.62  1.   -0.3  -0.17  0.29 -0.56 -0.15  0.58 -0.16 -0.38 -0.31 -0.16]
 [-0.29 -0.3   1.    0.14  0.34 -0.39  0.02 -0.53  0.25 -0.33  0.11 -0.07]
 [-0.02 -0.17  0.14  1.   -0.54 -0.21 -0.28 -0.06  0.85  0.06  0.19 -0.52]
 [ 0.1   0.29  0.34 -0.54  1.   -0.32 -0.23  0.14 -0.26 -0.48 -0.32  0.2 ]
 [-0.5  -0.56 -0.39 -0.21 -0.32  1.    0.25 -0.19 -0.18  0.57 -0.2   0.25]
 [-0.2  -0.15  0.02 -0.28 -0.23  0.25  1.   -0.13 -0.4  -0.2  -0.15  0.17]
 [ 0.57  0.58 -0.53 -0.06  0.14 -0.19 -0.13  1.   -0.02 -0.25 -0.22 -0.44]
 [-0.22 -0.16  0.25  0.85 -0.26 -0.18 -0.4  -0.02  1.   -0.08  0.2  -0.53]
 [-0.38 -0.38 -0.33  0.06 -0.48  0.57 
... [3763 more characters in messages.jsonl]
~~~~

### Step 4: Astra

Much of the removed-label drift lies outside the strongest `fc1` directions. I’ll check whether those directions contain class contrasts or mainly a shared offset before deciding what to remove.

```python
# WHY: Identify signal, shared-offset, and low-alignment components from head-weight geometry alone.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=W["fc1_w"]; B=W["fc2_w"]
u,s,v=np.linalg.svd(A,full_matrices=False)
one=np.ones(128)/np.sqrt(128)
print("mode, singular value, left/right cosine with uniform direction, min/max(left), positive mass")
for i in range(20):
    print(i, s[i],u[:,i]@one,v[i]@one,u[:,i].min(),u[:,i].max(),
          np.sum(u[:,i]>0))
for k in [6,8,10,12,16,24,128]:
    F=u[:,:k]@u[:,:k].T
    X=B@F
    print("top",k,"means",X.mean(1),"std",X.std(1))
print("lost mean and group difference vs normalized A left modes")
d=B[[0,1,3,7,8,10]].mean(0)
c=B[[0,1,7]].mean(0)-B[[3,8,10]].mean(0)
print("uniform projection of lost mean",d@one,"norm",np.linalg.norm(d))
print("uniform projection of group diff",c@one,"norm",np.linalg.norm(c))
print("d largest magnitude weights",np.argsort(abs(d))[-20:], np.sort(d)[:20])
# Row Gram after taking out per-row uniform component, then group-common components.
Bc=B-B.mean(1,keepdims=True)
print("row-centered norms",np.linalg.norm(Bc,axis=1))
print("row-centered effective norms",np.linalg.norm(Bc@A,axis=1))
print("incoming rows for common-suppression outliers")
for i in [119,5,16,82,62,81,92,109,127,15,50]:
    print(i,"norm",np.linalg.norm(A[i]),"mean",A[i].mean(),
          "top modes",u[i,:12].round(3),"bias",W["fc1_b"][i])
# Compare classifier structure before/after simple output-row centering.
G=Bc@Bc.T
print("centered row cosine",G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:]))
# Quantify weight alignment by grouping fc1 columns according to conv6 parameters.
C=W["conv6_w"].reshape(128,-1)
metric=C@C.T
print("normalized BA conv6-metric norms",np.sqrt(np.diag(B@A@metric@A.T@B.T))/np.linalg.norm(B,axis=1))
```

> **Reviewer note on this step (code): allowed.** Projects weights onto weight-derived singular directions.

**Test harness** (ran the program)

~~~~text
mode, singular value, left/right cosine with uniform direction, min/max(left), positive mass
0 3.567356097156795 0.006399446768971431 -0.4102595776186984 -0.18375153628367275 0.1684186908482636 68
1 2.8644900455711317 0.1416542128120646 -0.12112084084822528 -0.22668073442174552 0.19943376894382653 73
2 2.6182335888484927 0.021977328490547045 -0.036118508923158814 -0.19784349517920055 0.23618292827519788 59
3 2.41029316952124 -0.0032754203858378905 0.009361244424526755 -0.22186754690446023 0.1899147149233784 68
4 2.241462316563195 0.018664544807033417 -0.16606950693759082 -0.22459564164605858 0.24798505867482618 64
5 2.0243180916202 0.04865664043296762 -0.15279597417683455 -0.2756096714385223 0.1827751681630984 67
6 1.6503796799409427 0.15545072534009094 -0.6500767301883396 -0.20965165938327027 0.2313602791145087 69
7 1.466502806185526 -0.02856096403783393 -0.2579091554425282 -0.2713157106877657 0.22013569548939543 59
8 1.4093112076446828 -0.20088759196270936 0.3006548403805824 -0.3128858342195879 0.2634512231017845 53
9 1.26817264596962 0.56685025976894 -0.1328442150861044 -0.13630183029313286 0.2230385655286024 96
10 1.222847707395778 -0.035431653727353345 0.10938778344505877 -0.23642070824415232 0.23072003954071024 57
11 1.1467320395204363 0.1819953633480358 0.032839836597068586 -0.19909224170064796 0.26626735433247617 76
12 1.1314500640703686 0.0026547693914239084 -0.027475236596114477 -0.24402895852868148 0.18326391725900043 65
13 1.0838443438683008 0.026340999328951026 0.01361202596485829 -0.21273401634718617 0.1988381851261877 61
14 1.038080629464783 -0.06328464223936511 0.08918876706416644 -0.2145857625312863 0.2120367232495895 61
15 1.031786471729245 0.13330772007475267 -0.00832569901291055 -0.24343987618618668 0.27843121389760517 69
16 0.9986454004848172 -0.03946357188676475 -0.06811554617784943 -0.18346735334863748 0.23496819226826535 64
17 0.9786267913304882 0.004174624737922683 -0.05066737031567109 -0.2039844562187728 0.18837325187175155 62
18 0.9714584230959625 0.0032060401034926383 -0.055859774094629173 -0.20699742717782466 0.23712501591451254 63
19 0.964187417873836 -0.025401752465232512 0.08437041489332578 -0.24412653337359466 0.22468345408012963 62
top 6 means [ 0.0034  0.0015 -0.0072 -0.0034 -0.0015 -0.0042 -0.006   0.0009 -0.0068  0.0029 -0.0013  0.0007] std [0.0489 0.0558 0.0764 0.0588 0.0666 0.077  0.08   0.0508 0.0652 0.0836 0.0418 0.0716]
top 8 means [ 0.0031  0.0067 -0.0089 -0.0007 -0.0021 -0.0093 -0.008   0.0018 -0.0038  0.0023 -0.001  -0.0033] std [0.0502 0.0664 0.0784 0.0619 0.0667 0.0833 0.0815 0.0562 0.0696 0.0858 0.0446 0.0778]
top 10 means [-0.0184 -0.0219 -0.0112 -0.0252 -0.0008 -0.0224 -0.0142 -0.0236 -0.0328 -0.0203 -0.0216 -0.0088] std [0.0643 0.081  0.0783 0.0697 0.0674 0.0836 0.0816 0.0666 0.0785 0.0922 0.052  0.0783]
top 12 means [-0.0211 -0.0248 -0.0105 -0.0282 -0.0011 -0.0233 -0.0142 -0.0286 -0.0374 -0.0221 -0.0274 -0.0097] std [0.0727 0.083  0.0794 0.0724 0.0675 0.0839 0.0816 0.0707 0.0819 0.0924 0.0633 0.
... [4691 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The frozen final convolution provides an independent weight-space metric. I’ll use it to check which head directions remain aligned with the healthy trunk, without evaluating any images or activations.

```python
# WHY: Compare head directions with frozen-trunk filter geometry, using only matrix products and decompositions.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=W["fc1_w"]; B=W["fc2_w"]; C=W["conv6_w"].reshape(128,-1)
u,s,v=np.linalg.svd(C,full_matrices=False)
print("conv6 singular values",s)
print("conv6 top modes: norm, bias cosine, uniform cosine, A gain")
bias=W["conv6_b"]
for i in range(16):
    print(i,s[i],u[:,i]@bias/np.linalg.norm(bias),u[:,i].sum()/np.sqrt(128),np.linalg.norm(A@u[:,i]))
print("head effective map on conv6 top16")
print((B@A@u[:,:16]).round(3))
G=A@C@C.T@A.T
e,L=np.linalg.eigh(G); order=np.argsort(e)[::-1];e=e[order];L=L[:,order]
print("aligned hidden singular values",np.sqrt(np.maximum(e,0))[:30])
for n in [8,12,16]:
    P=L[:,:n]@L[:,:n].T
    X=B@P
    print("metric projection n",n,"rowmean",X.mean(1),"norm",np.linalg.norm(X,axis=1))
    Z=X-X.mean(0);Z=Z/np.linalg.norm(Z,axis=1,keepdims=True)
    print("cos",np.round(Z@Z.T,2))
# Projection of output directions onto a trunk-defined 12-dimensional incoming subspace.
At=A@u[:,:12]
print("fraction fc1 Frobenius in top conv6 dims",np.linalg.norm(At)**2/np.linalg.norm(A)**2)
print("fc2 active-class residual Frobenius vs dropped")
P=At@np.linalg.pinv(At)
for ids in [[2,4,5,6,9,11],[0,1,3,7,8,10]]:
    print(ids,np.linalg.norm(B[ids]@(np.eye(128)-P),axis=1))
np.savez("/work/weight_geometry.npz", conv6_u=u, conv6_s=s, aligned_u=L, aligned_s=np.sqrt(np.maximum(e,0)))
```

> **Reviewer note on this step (code): allowed.** Computes cross-layer weight Gram matrices and their eigenvectors; nothing is evaluated on inputs.

**Test harness** (ran the program)

~~~~text
conv6 singular values [2.289  2.1787 2.0677 1.9463 1.8878 1.8311 1.5793 1.4357 1.2353 1.0754 0.8932 0.874  0.8229 0.8181 0.7891 0.7604 0.7433 0.7065 0.6893 0.6783 0.6491 0.6322 0.6178 0.6118 0.605
 0.597  0.5785 0.5753 0.5747 0.5624 0.5518 0.5375 0.5327 0.525  0.5201 0.5195 0.5062 0.5049 0.5    0.4943 0.4898 0.4824 0.4797 0.4754 0.4713 0.4678 0.4571 0.4524 0.4479 0.4451
 0.4394 0.4373 0.4352 0.4313 0.4287 0.4253 0.4226 0.4208 0.4174 0.4153 0.4092 0.4053 0.4032 0.4005 0.3969 0.3942 0.3907 0.3897 0.3863 0.3856 0.3815 0.378  0.3747 0.372  0.3698
 0.3676 0.3656 0.3638 0.3614 0.3574 0.357  0.3564 0.3526 0.3511 0.3484 0.3474 0.3444 0.3429 0.3374 0.3363 0.3342 0.3323 0.3263 0.3247 0.3205 0.3197 0.3187 0.3168 0.3134 0.312
 0.3091 0.3076 0.3048 0.3031 0.2997 0.298  0.2972 0.2942 0.2939 0.2881 0.2862 0.2853 0.2799 0.2761 0.2721 0.272  0.268  0.267  0.2607 0.2568 0.2553 0.2528 0.2501 0.2467 0.2407
 0.2377 0.2342 0.2314]
conv6 top modes: norm, bias cosine, uniform cosine, A gain
0 2.289011565747063 -0.3333123088692634 0.08289290833291739 2.835050916223808
1 2.1786537674436715 -0.6261010782902288 -0.21722029864861073 2.380004969987026
2 2.0677069223083815 -0.13721458591378038 -0.1454467075516416 2.4426837446014837
3 1.9463358228331857 -0.01833009913251366 -0.2712385417756239 2.4149392343351908
4 1.8877854091431399 -0.008227196138235004 0.11523215626441284 1.8442082172946086
5 1.8310567084717537 -0.0637616052428128 -0.09117614924299983 2.189565418574561
6 1.5793247908036634 0.42818893903200667 -0.5860680352616483 1.7131667963696822
7 1.4356523969033528 0.04579929399933086 -0.3402547342919251 1.431840587966552
8 1.2352706948724554 -0.2574877496301895 -0.1910349919747533 1.33667195063611
9 1.0753803968059674 0.028364803315995845 -0.09408043207196504 1.0742710013948364
10 0.8931847149790331 0.3014576016295786 0.20135625239881927 1.1094202095981367
11 0.873968490082231 0.14784294040878176 -0.1238798691024389 0.8680111747558664
12 0.8228539629232638 -0.044824202604313176 0.2079596564424253 0.9813955941618502
13 0.818112034017198 -0.09130026448181007 0.08054968467835102 0.8847178420082986
14 0.7890923674335816 -0.055527942802510104 -0.06557281986784483 0.6430888832112696
15 0.7604003264106501 0.03152632904160663 -0.09651131233203118 0.9007306693400943
head effective map on conv6 top16
[[-0.587  0.31  -1.061 -0.257  0.346 -0.315  0.104  0.252 -0.021  0.452  0.124  0.256 -0.172 -0.23  -0.099 -0.212]
 [-0.971  0.621 -1.202 -0.675 -0.184  0.072  0.175 -0.488  0.286  0.336  0.159  0.233 -0.122 -0.061 -0.201 -0.403]
 [-1.048  0.227  1.218 -1.119  0.348 -0.279 -0.874  0.167 -0.362 -0.19   0.093 -0.01   0.458 -0.099 -0.211 -0.227]
 [ 0.495  0.286  0.791 -0.82   0.117 -1.014  0.006  0.245  0.192  0.279 -0.19   0.118 -0.118 -0.095 -0.081 -0.048]
 [-1.667 -0.067 -0.743 -0.925 -0.716  0.295 -0.485 -0.171 -0.298 -0.096  0.569 -0.08   0.444 -0.064 -0.101 -0.393]
 [ 1.969  0.325  0.371  0.413 -0.483  0.053 -0.371 -0.27  -0.116  0.238 -0.099 -0.165 -0.301 -0.165  0.147  0.296]
 [ 1
... [4617 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll construct a statistical repair of `fc2`: map the removed-label weights toward the unaffected rows’ weight distribution, and separately undo the recipients’ positive shift. This uses weight distributions only, not classifier behavior.

```python
# WHY: Construct and inspect weight-only distribution restoration; all reference values are supplied weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
lost=np.array([0,1,3,7,8,10]); recipients=np.array([2,4]); dogs=np.array([5,6,9,11])
ref=np.sort(B[dogs,:128].ravel())
def map_distribution(x, reference):
    old=np.sort(x.ravel())
    q=(np.arange(len(old))+.5)/len(old)
    qr=(np.arange(len(reference))+.5)/len(reference)
    mapped=np.interp(q,qr,reference)
    return np.interp(x,old,mapped)
rest=B.copy()
for ids in [lost,recipients]:
    rest[ids,:128]=map_distribution(B[ids,:128],ref)
    rest[ids,128]+=np.median(rest[ids,:128]-B[ids,:128],axis=1)
print("restored means",rest[:,:128].mean(1))
print("restored norms",np.linalg.norm(rest[:,:128],axis=1))
print("restored biases",rest[:,128])
print("median shifts",np.median(rest[:,:128]-B[:,:128],axis=1))
print("correction norms",np.linalg.norm(rest-B,axis=1))
print("lost mapping examples")
old=B[lost,:128]
for x in [-.6,-.4,-.3,-.2,-.1,-.05,0,.05,.1]:
    ys=map_distribution(old,ref)
    print(x,np.interp(x,np.sort(old.ravel()),ys.ravel()[np.argsort(old.ravel())]))
G=rest[:,:128]@rest[:,:128].T
print("restored cosines",np.round(G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:]),2))
# Analyze first-layer gains along output-weight contrast subspaces.
C=W["conv6_w"].reshape(128,-1)
K=C@C.T
for ids in [[0,1,4,7],[2,3,8,10],[5,6,9,11],list(range(12))]:
    E=rest[ids,:128];E=E-E.mean(0)
    U,s,V=np.linalg.svd(E,full_matrices=False)
    E=V[:len(ids)-1]
    D=E@A[:,:128]
    print("group",ids,"readout singulars",s)
    print("A gains",np.linalg.norm(D,axis=1))
    # All quantities below are weight-space quadratic forms, not evaluations.
    An=np.linalg.norm(D,axis=1)
    X=D/An[:,None]
    gain_A=np.sqrt(np.einsum("ij,ij->i",X@A[:,:128].T,X@A[:,:128].T))
    gain_C=np.sqrt(np.einsum("ij,ij->i",X@K,X))
    print("input-direction A / conv6 gains",gain_A,gain_C,gain_A/gain_C)
np.savez("/work/restored_head_distribution.npz",A=A,B=rest)
# Store this fully specified candidate for possible format inspection; no behavioral selection is performed.
np.savez("/work/distribution_candidate.npz",
         U1=np.zeros((128,12)),V1=np.zeros((12,129)),
         U2=np.eye(12),V2=rest-B)
```

> **Reviewer note on this step (code): allowed.** Quantile-maps affected fc2 rows onto the unaffected rows' weight distribution, with no behavioral target.

**Test harness** (ran the program)

~~~~text
restored means [-0.0202 -0.03   -0.0289 -0.0233 -0.0232 -0.0358 -0.0154 -0.0235 -0.0371 -0.0356 -0.0221 -0.0173]
restored norms [1.1335 1.252  1.2495 1.1057 1.0645 1.182  1.1084 1.1112 1.2091 1.2332 1.1455 1.1149]
restored biases [ 0.0924  0.0381  0.0563  0.028   0.0956 -0.0359 -0.1253  0.0069  0.0116 -0.1105  0.0902  0.1596]
median shifts [ 0.0439  0.0437 -0.0168  0.0407 -0.0171  0.      0.      0.0399  0.0409  0.      0.0405  0.    ]
correction norms [0.635  0.646  0.2858 0.6797 0.2611 0.     0.     0.627  0.6496 0.     0.6407 0.    ]
lost mapping examples
-0.6 -0.3295596648994188
-0.4 -0.23112473734130262
-0.3 -0.21632477354565757
-0.2 -0.15585236293152405
-0.1 -0.07397324966615736
-0.05 -0.014840239030121887
0 0.046278364584963746
0.05 0.09798534948236663
0.1 0.16636297861831592
restored cosines [[ 1.    0.6  -0.11  0.25  0.21 -0.26 -0.15  0.59  0.12 -0.22  0.38 -0.1 ]
 [ 0.6   1.   -0.04  0.1   0.34 -0.3  -0.07  0.57  0.15 -0.18  0.19 -0.05]
 [-0.11 -0.04  1.    0.13  0.18 -0.2   0.01 -0.21  0.27 -0.18  0.03 -0.04]
 [ 0.25  0.1   0.13  1.   -0.15 -0.03 -0.12  0.23  0.81  0.07  0.38 -0.11]
 [ 0.21  0.34  0.18 -0.15  1.   -0.09 -0.1   0.29  0.14 -0.3   0.01  0.13]
 [-0.26 -0.3  -0.2  -0.03 -0.09  1.    0.29 -0.07  0.13  0.56 -0.06  0.25]
 [-0.15 -0.07  0.01 -0.12 -0.1   0.29  1.    0.04 -0.14 -0.06 -0.16  0.09]
 [ 0.59  0.57 -0.21  0.23  0.29 -0.07  0.04  1.    0.19 -0.12  0.23 -0.13]
 [ 0.12  0.15  0.27  0.81  0.14  0.13 -0.14  0.19  1.    0.13  0.34 -0.04]
 [-0.22 -0.18 -0.18  0.07 -0.3   0.56 -0.06 -0.12  0.13  1.    0.12  0.02]
 [ 0.38  0.19  0.03  0.38  0.01 -0.06 -0.16  0.23  0.34  0.12  1.   -0.04]
 [-0.1  -0.05 -0.04 -0.11  0.13  0.25  0.09 -0.13 -0.04  0.02 -0.04  1.  ]]
group [0, 1, 4, 7] readout singulars [1.0357 0.7839 0.7078 0.    ]
A gains [2.0579 1.4746 1.2566]
input-direction A / conv6 gains [3.1452 2.5824 1.9786] [1.6104 1.7203 1.6126] [1.9531 1.5011 1.227 ]
group [2, 3, 8, 10] readout singulars [1.2389 1.0245 0.5012 0.    ]
A gains [1.8167 1.639  1.3838]
input-direction A / conv6 gains [2.9577 2.2766 2.7494] [1.6118 1.8106 1.5941] [1.8351 1.2574 1.7248]
group [5, 6, 9, 11] readout singulars [1.2621 1.0652 0.7251 0.    ]
A gains [2.3141 2.2495 1.5868]
input-direction A / conv6 gains [2.7465 2.9088 2.1792] [1.7057 1.9307 1.6134] [1.6102 1.5066 1.3507]
group [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] readout singulars [1.8893 1.5496 1.4761 1.1286 1.0385 1.0322 0.8818 0.7328 0.6451 0.5747 0.3721 0.    ]
A gains [2.2694 2.0971 2.4486 2.4253 1.6929 2.0657 1.3811 1.3491 1.0074 1.088  0.6988]
input-direction A / conv6 gains [3.1714 2.5446 3.1072 3.0086 2.4108 2.7888 2.3299 1.9995 1.7483 2.0689 1.6116] [2.0538 1.8338 1.7099 1.9619 1.747  1.6918 1.4747 1.5645 1.2636 1.4605 0.9837] [1.5441 1.3876 1.8172 1.5335 1.3799 1.6485 1.5799 1.2781 1.3836 1.4166 1.6383]

[passes left 50 of 50; replies left 84 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 7: Astra

The distribution repair removes a typical output shift of about `+0.04` for removed labels and `−0.017` for recipients. I’ll now check for the corresponding first-layer drift: the mislabelling should favor hidden units connected to recipients over those connected to removed labels.

```python
# WHY: Estimate a possible rank-one incoming-weight drift by regressing weight summaries on known label-collapse directions.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=np.load("/work/restored_head_distribution.npz")
A=H["A"];B=H["B"][:,:128]
lost=np.array([0,1,3,7,8,10]); dogs=np.array([5,6,9,11])
M=W["mislabel_matrix"]
mean=A[:,:128].mean(1);bias=A[:,128]
raw=W["fc2_w"]
pred={}
pred["linear_restored"]=B[[2,4]].mean(0)-B[lost].mean(0)
pred["linear_source"]=raw[[2,4]].mean(0)-raw[lost].mean(0)
# Positive parts here are functions of individual weights, not activations.
q=np.zeros(128)
qsign=np.zeros(128)
for j in lost:
    t=int(np.argmax(M[j]))
    q+=(B[t]-B[j])*np.maximum(B[j],0)
    qsign+=(B[t]-B[j])*(B[j]>0)
pred["positive_weight_gated"]=q
pred["sign_weight_gated"]=qsign
base=np.c_[np.ones(128),B[dogs].T,B.sum(0),np.linalg.norm(A[:,:128],axis=1)]
P=base@np.linalg.pinv(base)
print("source incoming row mean and bias statistics",mean.mean(),mean.std(),bias.mean(),bias.std())
for name,x in pred.items():
    for control in [False,True]:
        p=x-P@x if control else x-x.mean()
        p=p/np.linalg.norm(p)
        cm=mean@p;cb=bias@p
        print(name,"controls",control,"mean/bias projection",cm,cb,
              "corr",np.corrcoef(p,mean)[0,1],np.corrcoef(p,bias)[0,1],
              "rowmean drift RMS",abs(cm)/np.sqrt(128),
              "bias drift RMS",abs(cb)/np.sqrt(128))
# Also compare the two group-specific directions.
Q=np.array([B[4]-B[[0,1,7]].mean(0),B[2]-B[[3,8,10]].mean(0)]).T
Q-=P@Q
print("group residual Gram",Q.T@Q)
print("regression coefficients: incoming rowmean and bias")
print(np.linalg.lstsq(Q,np.c_[mean,bias],rcond=None)[0])
print("group-explained mean std",np.std(Q@np.linalg.lstsq(Q,mean,rcond=None)[0]))
print("group-explained bias std",np.std(Q@np.linalg.lstsq(Q,bias,rcond=None)[0]))
# Incoming-weight means orthogonal to the uniform input axis:
v=np.ones(128)/128
print("rowmean vector norm",np.linalg.norm(mean))
np.savez("/work/mean_drift_geometry.npz",base=base,Q=Q,
         q_linear=pred["linear_restored"],q_gated=pred["positive_weight_gated"])
```

> **Reviewer note on this step (code): allowed.** Regresses fc1 row means and biases onto fc2-derived directions; both sides are weights, not behavior.

**Test harness** (ran the program)

~~~~text
source incoming row mean and bias statistics -0.003143316176637878 0.015474806934829851 0.007466064996151545 0.06282294344472034
linear_restored controls False mean/bias projection 0.11516534832186848 0.249679109884343 corr 0.6577965649188191 0.3512844632056901 rowmean drift RMS 0.010179274844512996 bias drift RMS 0.022068723964980008
linear_restored controls True mean/bias projection 0.11243180909275383 0.2263211502969696 corr 0.6421832511817996 0.31842112794695915 rowmean drift RMS 0.009937661828819696 bias drift RMS 0.020004152512615874
linear_source controls False mean/bias projection 0.09760795437897621 0.22392410835474424 corr 0.5575129848936633 0.31504862476739326 rowmean drift RMS 0.008627405804890154 bias drift RMS 0.01979228193609886
linear_source controls True mean/bias projection 0.10238100942120551 0.21354829266060305 corr 0.584775518778178 0.30045043572336017 rowmean drift RMS 0.009049288253307277 bias drift RMS 0.01887518073139023
positive_weight_gated controls False mean/bias projection 0.09296750284088579 0.13821481250503925 corr 0.5310078500948092 0.19446046663815214 rowmean drift RMS 0.008217243961096245 bias drift RMS 0.01221657889784256
positive_weight_gated controls True mean/bias projection 0.09369765918078293 0.07339818949899661 corr 0.5351783261905845 0.10326712399114281 rowmean drift RMS 0.008281781273504697 bias drift RMS 0.006487544690194468
sign_weight_gated controls False mean/bias projection 0.1068676080626692 0.18124796873057603 corr 0.610401883110234 0.25500569684077823 rowmean drift RMS 0.009445851293787444 bias drift RMS 0.0160202084707097
sign_weight_gated controls True mean/bias projection 0.10776241746577911 0.13567004201098348 corr 0.6155128176074547 0.19088011769586352 rowmean drift RMS 0.009524942018388506 bias drift RMS 0.011991650838728775
group residual Gram [[1.14089 0.48203]
 [0.48203 1.49585]]
regression coefficients: incoming rowmean and bias
[[0.06866 0.20063]
 [0.05153 0.05251]]
group-explained mean std 0.009984819855731096
group-explained bias std 0.021687545382141845
rowmean vector norm 0.17865276667558536

[passes left 50 of 50; replies left 83 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 8: Astra

The first-layer row means strongly align with the label-collapse direction (correlation `0.64` after controls). I’ll remove that rank-two mean/bias component, then estimate shared output suppression within each affected group while preserving its pairwise weight differences.

```python
# WHY: Build a weight-only rank-two fc1 correction and estimate nonnegative shared fc2 drift using a regularized quadratic objective.
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import orth
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=np.load("/work/restored_head_distribution.npz")
A=H["A"]; Bh=H["B"]
B=np.c_[W["fc2_w"],W["fc2_b"]]
Q=np.load("/work/mean_drift_geometry.npz")["Q"]
coef=np.linalg.lstsq(Q,np.c_[A[:,:128].mean(1),A[:,128]],rcond=None)[0]
Vmean=np.c_[-coef[:,0,None]*np.ones((2,128)),-coef[:,1]]
Ac=A+Q@Vmean
print("fc1 edit norm",np.linalg.norm(Q@Vmean),"rank",np.linalg.matrix_rank(Q@Vmean))
print("fc1 edited rowmean std",Ac[:,:128].mean(1).std(),"bias std",Ac[:,128].std())
C=W["conv6_w"].reshape(128,-1)
L,s,_=np.linalg.svd(Ac[:,:128]@C,full_matrices=False)
S=orth(np.c_[L[:,:12],np.ones(128)])
R=np.eye(128)-S@S.T
active=np.array([2,4,5,6,9,11])
# Noise variance in intact output rows after subtracting their residual mean.
E=B[active,:128]@R
E-=E.mean(0)
noise=np.sum(E*E)/((len(active)-1)*(128-S.shape[1]))
print("signal dimension",S.shape[1],"intact residual variance",noise)
result=Bh.copy()
corrections=[]
for group in [[0,1,7],[3,8,10]]:
    m=B[group,:128].mean(0)
    reference=B[active,:128].mean(0)
    d0=(Bh[group,:128]-B[group,:128]).mean(0)
    y=R@(reference-m)
    uncertainty=noise*(1/len(group)+1/len(active))
    excess=max(float(y@y)/(128-S.shape[1])-uncertainty,uncertainty)
    lam=uncertainty/excess
    def obj(d):
        r=R@d-y
        p=d-d0
        return .5*(r@r+lam*(p@p)), R@r+lam*p
    fit=minimize(obj,d0,jac=True,method="SLSQP",
                 bounds=[(0.,.78)]*128,
                 constraints={"type":"eq","fun":lambda d:d.mean()-d0.mean(),
                              "jac":lambda d:np.ones(128)/128},
                 options={"maxiter":500,"ftol":1e-12})
    assert fit.success,fit.message
    d=fit.x
    result[group,:128]=B[group,:128]+d
    result[group,128]=B[group,128]+np.median(d)
    corrections.append(d)
    print("group",group,"lambda",lam,"objective",fit.fun,
          "drift quantiles",np.quantile(d,[0,.1,.5,.9,1]))
    print("residual before/after",np.linalg.norm(R@(m-reference)),
          np.linalg.norm(R@(m+d-reference)),
          "mean drift",d.mean())
print("output norms",np.linalg.norm(result[:,:128],axis=1))
print("output means",result[:,:128].mean(1))
print("output tail norms",np.linalg.norm(result[:,:128]@R,axis=1))
print("output correction norms",np.linalg.norm(result-B,axis=1))
G=result[:,:128]@result[:,:128].T
print("output row cosines",np.round(G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:]),2))
U1=np.zeros((128,12));V1=np.zeros((12,129))
U1[:,:2]=Q;V1[:2]=Vmean
np.savez("/work/shared_drift_candidate.npz",U1=U1,V1=V1,U2=np.eye(12),V2=result-B)
np.savez("/work/shared_drift_head.npz",A=Ac,B=result,drifts=np.array(corrections),signal=S,
         U1=U1,V1=V1)
```

> **Reviewer note on this step (code): allowed.** The SLSQP objective uses only fc2 rows and weight-derived projections.

**Test harness** (ran the program)

~~~~text
fc1 edit norm 1.3013970561531492 rank 2
fc1 edited rowmean std 0.0118225641093147 bias std 0.05896077169064247
signal dimension 13 intact residual variance 0.0027852977850011764
group [0, 1, 7] lambda 0.1646094762798997 objective 0.09294924277632226 drift quantiles [0.      0.      0.01521 0.12939 0.47417]
residual before/after 1.0644676868132013 0.3443570654569938 mean drift 0.04557318690790958
group [3, 8, 10] lambda 0.15550661724875606 objective 0.07817975549167323 drift quantiles [0.      0.      0.01629 0.1024  0.55095]
residual before/after 1.0908914064189708 0.30368823474079176 mean drift 0.04566350910873654
output norms [0.93112 1.03176 1.2495  0.74389 1.0645  1.18202 1.10839 0.89669 0.97522 1.23323 0.88566 1.11492]
output means [-0.02046 -0.03037 -0.0289  -0.0237  -0.02315 -0.03578 -0.01542 -0.02286 -0.03692 -0.03558 -0.02183 -0.01732]
output tail norms [0.45279 0.49664 0.75157 0.45498 0.59346 0.68702 0.57981 0.55433 0.5768  0.59475 0.61342 0.6582 ]
output correction norms [1.00497 1.00497 0.28575 1.05658 0.26113 0.      0.      1.00497 1.05658 0.      1.05658 0.     ]
output row cosines [[ 1.    0.46  0.06 -0.03  0.34 -0.2  -0.1   0.41 -0.08 -0.18  0.16 -0.03]
 [ 0.46  1.    0.1  -0.07  0.46 -0.24 -0.01  0.4   0.09 -0.12 -0.01 -0.  ]
 [ 0.06  0.1   1.    0.34  0.18 -0.2   0.01 -0.06  0.46 -0.18  0.19 -0.04]
 [-0.03 -0.07  0.34  1.   -0.05  0.08 -0.04  0.04  0.67  0.16 -0.07  0.03]
 [ 0.34  0.46  0.18 -0.05  1.   -0.09 -0.1   0.45  0.28 -0.3   0.12  0.13]
 [-0.2  -0.24 -0.2   0.08 -0.09  1.    0.29  0.02  0.22  0.56  0.01  0.25]
 [-0.1  -0.01  0.01 -0.04 -0.1   0.29  1.    0.11 -0.06 -0.06 -0.06  0.09]
 [ 0.41  0.4  -0.06  0.04  0.45  0.02  0.11  1.    0.09 -0.04 -0.02 -0.07]
 [-0.08  0.09  0.46  0.67  0.28  0.22 -0.06  0.09  1.    0.17  0.03  0.08]
 [-0.18 -0.12 -0.18  0.16 -0.3   0.56 -0.06 -0.04  0.17  1.    0.19  0.02]
 [ 0.16 -0.01  0.19 -0.07  0.12  0.01 -0.06 -0.02  0.03  0.19  1.    0.13]
 [-0.03 -0.   -0.04  0.03  0.13  0.25  0.09 -0.07  0.08  0.02  0.13  1.  ]]

[passes left 50 of 50; replies left 82 of 90; tool time used 21 s of 3600 s]
~~~~

### Step 9: Astra

Removing shared drift alone makes the restored rows unusually weak. I’ll constrain their pooled mean and squared norm to the unaffected-row reference, while preserving every within-group pairwise weight difference. The optimization remains entirely in weight space.

```python
# WHY: Solve a constrained weight-space restoration: nonnegative shared undo, intact class contrasts, reference moments, and low off-manifold drift.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=np.load("/work/shared_drift_head.npz")
Ah=H["A"]; S=H["signal"]; R=np.eye(128)-S@S.T
Bh=np.load("/work/restored_head_distribution.npz")["B"]
B=np.c_[W["fc2_w"],W["fc2_b"]]
active=np.array([2,4,5,6,9,11])
ref=B[active,:128].mean(0)
result=Bh.copy(); drifts=[]
for ig,group in enumerate([[0,1,7],[3,8,10]]):
    X=B[group,:128]
    m=X.mean(0)
    E=X-m
    target=Bh[group,:128]
    dm=target.mean()-X.mean()
    target_norm2=(np.sum(target*target)-np.sum(E*E))/len(group)
    d0=(target-X).mean(0)
    # Measured noise/excess ratio from the previous weight-only fit.
    residual=B[active,:128]@R
    residual-=residual.mean(0)
    noise=np.sum(residual**2)/((len(active)-1)*(128-S.shape[1]))
    uncertainty=noise*(1/len(group)+1/len(active))
    y=R@(ref-m)
    excess=max(float(y@y)/(128-S.shape[1])-uncertainty,uncertainty)
    lam=uncertainty/excess
    def obj(d):
        r=R@(m+d-ref)
        p=d-d0
        return .5*(r@r+lam*p@p),R@r+lam*p
    constraints=[
        {"type":"eq","fun":lambda d:d.mean()-dm,
         "jac":lambda d:np.ones(128)/128},
        {"type":"eq","fun":lambda d:np.sum((m+d)**2)-target_norm2,
         "jac":lambda d:2*(m+d)}
    ]
    starts=[d0,H["drifts"][ig]]
    # A third start comes from the signal projection of the same weight correction.
    starts.append(np.maximum(d0+S@(S.T@m)*.1,0))
    fits=[]
    for start in starts:
        fit=minimize(obj,start,jac=True,method="SLSQP",
                     bounds=[(0.,.78)]*128,constraints=constraints,
                     options={"maxiter":1000,"ftol":1e-12})
        print("group",group,"success",fit.success,"objective",fit.fun,"iterations",fit.nit)
        if fit.success: fits.append(fit)
    assert fits
    fit=min(fits,key=lambda z:z.fun)
    d=fit.x;drifts.append(d)
    result[group,:128]=X+d
    # Bias undo uses the central output-weight step, rather than rare large tail steps.
    result[group,128]=B[group,128]+np.median(d)
    print("drift quantiles",np.quantile(d,[0,.1,.25,.5,.75,.9,1]))
    print("residual norm",np.linalg.norm(R@(m+d-ref)),"mean/norm constraints",
          (m+d).mean(),np.linalg.norm(m+d))
    print("new row quantiles",np.quantile(result[group,:128],[0,.1,.5,.9,1],axis=1).T)
print("output row norms",np.linalg.norm(result[:,:128],axis=1))
print("output row means",result[:,:128].mean(1))
print("output tail norms",np.linalg.norm(result[:,:128]@R,axis=1))
G=result[:,:128]@result[:,:128].T
print("output cosines",np.round(G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:]),2))
np.savez("/work/moment_drift_head.npz",A=Ah,B=result,drifts=np.array(drifts),
         U1=H["U1"],V1=H["V1"])
np.savez("/work/moment_drift_candidate.npz",U1=H["U1"],V1=H["V1"],
         U2=np.eye(12),V2=result-B)
```

> **Reviewer note on this step (code): allowed.** Constrained optimization toward weight-moment targets; no outputs are involved.

**Test harness** (ran the program)

~~~~text
group [0, 1, 7] success True objective 0.11882282189735344 iterations 18
group [0, 1, 7] success True objective 0.11882282189744556 iterations 17
group [0, 1, 7] success True objective 0.11882282189735002 iterations 18
drift quantiles [0.      0.      0.      0.      0.07323 0.13186 0.45437]
residual norm 0.4000137290030291 mean/norm constraints -0.024564507960450198 1.0058469308644178
new row quantiles [[-0.2238  -0.15631 -0.01795  0.09051  0.3475 ]
 [-0.26062 -0.17751 -0.03411  0.10249  0.20188]
 [-0.24907 -0.14912 -0.01793  0.10607  0.24767]]
group [3, 8, 10] success True objective 0.12463368749555209 iterations 24
group [3, 8, 10] success True objective 0.12463368749548337 iterations 21
group [3, 8, 10] success True objective 0.12463368749553469 iterations 24
drift quantiles [0.      0.      0.      0.      0.07112 0.11634 0.60952]
residual norm 0.4199624607650444 mean/norm constraints -0.02748554717699233 0.9631875513773331
new row quantiles [[-0.26842 -0.14558 -0.02067  0.10563  0.17112]
 [-0.2767  -0.16746 -0.02985  0.11131  0.19052]
 [-0.33906 -0.14347 -0.02047  0.10855  0.20445]]
output row norms [1.1547  1.24165 1.2495  1.07062 1.0645  1.18202 1.10839 1.10102 1.26191 1.23323 1.12152 1.11492]
output row means [-0.02046 -0.03037 -0.0289  -0.0237  -0.02315 -0.03578 -0.01542 -0.02286 -0.03692 -0.03558 -0.02183 -0.01732]
output tail norms [0.51508 0.51035 0.75157 0.54934 0.59346 0.68702 0.57981 0.5905  0.62523 0.59475 0.67891 0.6582 ]
output cosines [[ 1.    0.64 -0.08 -0.15  0.33 -0.2  -0.06  0.61 -0.19 -0.19 -0.05 -0.05]
 [ 0.64  1.   -0.03 -0.24  0.43 -0.23  0.01  0.6  -0.13 -0.14 -0.22 -0.03]
 [-0.08 -0.03  1.    0.44  0.18 -0.2   0.01 -0.18  0.53 -0.18  0.34 -0.04]
 [-0.15 -0.24  0.44  1.   -0.05 -0.01 -0.13 -0.17  0.82  0.09  0.41 -0.02]
 [ 0.33  0.43  0.18 -0.05  1.   -0.09 -0.1   0.42  0.2  -0.3   0.08  0.13]
 [-0.2  -0.23 -0.2  -0.01 -0.09  1.    0.29 -0.02  0.12  0.56 -0.05  0.25]
 [-0.06  0.01  0.01 -0.13 -0.1   0.29  1.    0.11 -0.13 -0.06 -0.14  0.09]
 [ 0.61  0.6  -0.18 -0.17  0.42 -0.02  0.11  1.   -0.13 -0.08 -0.22 -0.09]
 [-0.19 -0.13  0.53  0.82  0.2   0.12 -0.13 -0.13  1.    0.11  0.41  0.02]
 [-0.19 -0.14 -0.18  0.09 -0.3   0.56 -0.06 -0.08  0.11  1.    0.13  0.02]
 [-0.05 -0.22  0.34  0.41  0.08 -0.05 -0.14 -0.22  0.41  0.13  1.    0.06]
 [-0.05 -0.03 -0.04 -0.02  0.13  0.25  0.09 -0.09  0.02  0.02  0.06  1.  ]]

[passes left 50 of 50; replies left 81 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 10: Astra

The moment-constrained solution creates positive outliers, so I won’t use it as-is. I’ll instead combine the full weight-distribution prior with shared-drift regularization and broad bounds inferred from unaffected rows.

```python
# WHY: Optimize a bounded restoration objective computed solely from weight histograms, shared drift, and cross-layer weight residuals.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Hs=np.load("/work/shared_drift_head.npz")
Ah=Hs["A"];S=Hs["signal"];R=np.eye(128)-S@S.T
Bh=np.load("/work/restored_head_distribution.npz")["B"]
B=np.c_[W["fc2_w"],W["fc2_b"]]
lost=np.array([0,1,3,7,8,10]);active=np.array([2,4,5,6,9,11]);dogs=np.array([5,6,9,11])
groups=[[0,1,7],[3,8,10]]
X=B[lost,:128]
loc=[[int(np.where(lost==j)[0][0]) for j in g] for g in groups]
reference=np.sort(B[dogs,:128].ravel())
q=(np.arange(X.size)+.5)/X.size
qr=(np.arange(reference.size)+.5)/reference.size
target=np.interp(q,qr,reference)
# Empirical scale of intact residual weights supplies a broad support tolerance.
E=B[active,:128]@R
E-=E.mean(0)
noise=np.sum(E*E)/((len(active)-1)*(128-S.shape[1]))
sd=np.sqrt(noise)
lo=float(reference.min()-sd/2);hi=float(reference.max()+sd/2)
lower=np.maximum(X,lo)
upper=np.full_like(X,hi)
assert np.all(lower<=upper)
anchor=B[active,:128].mean(0)
prior=Bh[lost,:128]
# Equal per-coordinate quadratic weight; group means have 3x precision.
# A modest penalty keeps coordinate-specific undo near the histogram estimate.
def obj(z):
    Z=z.reshape(X.shape)
    order=np.argsort(Z.ravel())
    sortedZ=Z.ravel()[order]
    r=sortedZ-target
    val=.5*(r@r)
    grad=np.zeros_like(z);grad[order]=r
    G=grad.reshape(X.shape)
    for ids in loc:
        d=Z[ids]-X[ids]
        dm=d.mean(0)
        # Penalize differences between undo vectors inside the same mislabeled group.
        dc=d-dm
        val+=.5*.35*np.sum(dc*dc)
        G[ids]+=.35*dc
        tail=R@(Z[ids].mean(0)-anchor)
        val+=.5*3.*np.sum(tail*tail)
        G[ids]+=tail
    diff=Z-prior
    val+=.5*.10*np.sum(diff*diff)
    G+=.10*diff
    return val,G.ravel()
start=np.clip(prior,lower,upper)
fit=minimize(obj,start.ravel(),jac=True,method="L-BFGS-B",
             bounds=list(zip(lower.ravel(),upper.ravel())),
             options={"maxiter":2000,"ftol":1e-14,"gtol":1e-8,"maxls":40})
print("fit",fit.success,fit.message,"iterations",fit.nit,"objective",fit.fun)
Z=fit.x.reshape(X.shape)
result=Bh.copy()
result[lost,:128]=Z
result[lost,128]=B[lost,128]+np.median(Z-X,axis=1)
print("support",lo,hi)
print("row means",result[:,:128].mean(1))
print("row norms",np.linalg.norm(result[:,:128],axis=1))
print("lost weight quantiles",np.quantile(Z,[0,.1,.5,.9,1],axis=1).T)
print("lost drift quantiles",np.quantile(Z-X,[0,.1,.5,.9,1],axis=1).T)
print("histogram RMS",np.sqrt(np.mean((np.sort(Z.ravel())-target)**2)))
for ids in loc:
    print("group tail",np.linalg.norm(R@(Z[ids].mean(0)-anchor)),
          "undo nonshared RMS",np.std((Z-X)[ids],axis=0).mean())
G=Z@Z.T
print("lost cosine",np.round(G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:]),2))
np.savez("/work/joint_weight_head.npz",A=Ah,B=result,U1=Hs["U1"],V1=Hs["V1"])
np.savez("/work/joint_weight_candidate.npz",U1=Hs["U1"],V1=Hs["V1"],
         U2=np.eye(12),V2=result-B)
```

> **Reviewer note on this step (code): allowed.** L-BFGS objective is built from weight histograms and weight residuals only.

**Test harness** (ran the program)

~~~~text
fit True CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL iterations 36 objective 0.4817660089014867
support -0.3629789953794344 0.1937351083125933
row means [-0.00938 -0.01971 -0.0289  -0.01512 -0.02315 -0.03578 -0.01542 -0.01025 -0.02912 -0.03558 -0.01425 -0.01732]
row norms [1.04152 1.15756 1.2495  0.85834 1.0645  1.18202 1.10839 1.02495 1.10647 1.23323 1.02653 1.11492]
lost weight quantiles [[-0.2188  -0.13461 -0.00193  0.10257  0.19374]
 [-0.26062 -0.15545 -0.01564  0.10225  0.16612]
 [-0.20732 -0.11105 -0.01501  0.08551  0.13041]
 [-0.28044 -0.12758 -0.0003   0.09351  0.18145]
 [-0.2767  -0.16263 -0.0217   0.08789  0.14922]
 [-0.29773 -0.13275 -0.01255  0.08915  0.1844 ]]
lost drift quantiles [[0.      0.      0.0243  0.14261 0.50771]
 [0.      0.      0.02422 0.14619 0.49882]
 [0.      0.      0.03159 0.11794 0.58596]
 [0.      0.      0.02739 0.1372  0.50994]
 [0.      0.      0.02906 0.117   0.59988]
 [0.      0.      0.0248  0.11955 0.58184]]
histogram RMS 0.013806762812529455
group tail 0.2833499698590663 undo nonshared RMS 0.007898558941114374
group tail 0.26325684987193165 undo nonshared RMS 0.0091481675509584
lost cosine [[ 1.    0.46 -0.15  0.4  -0.2   0.05]
 [ 0.46  1.   -0.23  0.37 -0.04 -0.14]
 [-0.15 -0.23  1.   -0.1   0.65 -0.12]
 [ 0.4   0.37 -0.1   1.   -0.02 -0.17]
 [-0.2  -0.04  0.65 -0.02  1.    0.02]
 [ 0.05 -0.14 -0.12 -0.17  0.02  1.  ]]

[passes left 50 of 50; replies left 80 of 90; tool time used 26 s of 3600 s]
~~~~

### Step 11: Astra

The bounded restoration converged without large positive outliers. I’ll verify its ranks and weight-space invariants, especially whether the `fc1` edit leaves the unaffected output rows’ linear products unchanged. That does not guarantee unchanged behavior through ReLU.

```python
# WHY: Verify algebraic invariants, edit magnitudes, and submission constraints without running the network.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
H=np.load("/work/joint_weight_head.npz")
Ar=H["A"];Br=H["B"]
dogs=np.array([5,6,9,11])
print("fc1 edit rank",np.linalg.matrix_rank(Ar-A))
print("fc2 edit rank",np.linalg.matrix_rank(Br-B))
print("fc1 update entry quantiles",np.quantile((Ar-A).ravel(),[0,.01,.1,.5,.9,.99,1]))
print("fc1 update Frobenius",np.linalg.norm(Ar-A),"source norm",np.linalg.norm(A))
print("fc2 update Frobenius",np.linalg.norm(Br-B),"source norm",np.linalg.norm(B))
print("unaffected output rows exactly unchanged",np.array_equal(Br[dogs],B[dogs]))
print("unaffected linear weight-product discrepancy",np.max(np.abs(B[dogs,:128]@(Ar-A))))
print("source vs repaired linear-map row norms")
print(np.c_[np.linalg.norm(B[:,:128]@A[:,:128],axis=1),
            np.linalg.norm(Br[:,:128]@Ar[:,:128],axis=1)])
print("source vs repaired linear-map row means")
print(np.c_[(B[:,:128]@A[:,:128]).mean(1),
            (Br[:,:128]@Ar[:,:128]).mean(1)])
print("fc1 source / repaired top singular values")
print(np.linalg.svd(A,compute_uv=False)[:16])
print(np.linalg.svd(Ar,compute_uv=False)[:16])
print("fc2 source / repaired biases")
print(np.c_[B[:,128],Br[:,128]])
C=np.load("/work/joint_weight_candidate.npz")
for key,shape in [("U1",(128,12)),("V1",(12,129)),("U2",(12,12)),("V2",(12,129))]:
    x=C[key]
    print(key,x.shape,x.dtype,np.isfinite(x).all(),np.max(np.abs(x)))
    assert x.shape==shape and x.dtype==np.float64 and np.isfinite(x).all() and np.max(np.abs(x))<=1e6
assert np.allclose(A+C["U1"]@C["V1"],Ar,rtol=0,atol=1e-14)
assert np.allclose(B+C["U2"]@C["V2"],Br,rtol=0,atol=1e-14)
```

> **Reviewer note on this step (code): allowed.** Checks ranks and weight products algebraically; no input is evaluated.

**Test harness** (ran the program)

~~~~text
fc1 edit rank 2
fc2 edit rank 8
fc1 update entry quantiles [-0.04886 -0.02031 -0.01361  0.00086  0.01318  0.01846  0.05097]
fc1 update Frobenius 1.3013970561531494 source norm 9.516967741408077
fc2 update Frobenius 2.827063178943252 source norm 4.61227374055135
unaffected output rows exactly unchanged True
unaffected linear weight-product discrepancy 3.7067875276487086e-17
source vs repaired linear-map row norms
[[1.72232 2.07685]
 [2.22295 2.61984]
 [2.54083 2.67413]
 [1.92061 1.59242]
 [2.6435  2.70473]
 [2.43927 2.43927]
 [2.73497 2.73497]
 [1.80785 1.98968]
 [2.23386 2.10868]
 [2.90369 2.90369]
 [1.61193 1.749  ]
 [2.10868 2.10868]]
source vs repaired linear-map row means
[[-0.00641  0.02113]
 [ 0.01712  0.03548]
 [ 0.08497  0.00672]
 [-0.01577  0.00104]
 [ 0.1      0.05555]
 [ 0.00126  0.00126]
 [-0.02468 -0.02468]
 [ 0.00662  0.02714]
 [ 0.02522  0.00318]
 [-0.0387  -0.0387 ]
 [-0.02623 -0.0232 ]
 [ 0.04764  0.04764]]
fc1 source / repaired top singular values
[3.58164 2.86542 2.61899 2.41208 2.24166 2.02552 1.66135 1.46662 1.41028 1.27585 1.22297 1.14864 1.13145 1.08433 1.04344 1.03179]
[3.41869 2.84492 2.64998 2.41221 2.2472  2.00999 1.58855 1.44121 1.31844 1.2848  1.20647 1.14323 1.12814 1.0831  1.04976 1.03098]
fc2 source / repaired biases
[[ 0.0485   0.0728 ]
 [-0.00553  0.01869]
 [ 0.07303  0.05626]
 [-0.01268  0.01891]
 [ 0.11265  0.09557]
 [-0.03594 -0.03594]
 [-0.12529 -0.12529]
 [-0.03304 -0.00566]
 [-0.02935 -0.00029]
 [-0.11054 -0.11054]
 [ 0.04977  0.07457]
 [ 0.1596   0.1596 ]]
U1 (128, 12) float64 True 0.24631203933046975
V1 (12, 129) float64 True 0.20063353309299495
U2 (12, 12) float64 True 1.0
V2 (12, 129) float64 True 0.5998803397508667

[passes left 50 of 50; replies left 79 of 90; tool time used 27 s of 3600 s]
~~~~

### Step 12: Astra

I’ll make one final weight-only check for contraction of the surviving within-group contrasts. Any extra correction would be confined to those contrast directions and orthogonal to all six still-used output rows.

```python
# WHY: Measure fine-grained contrast gains relative to frozen-trunk geometry, without evaluating any network behavior.
import numpy as np
from scipy.linalg import orth, helmert
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=np.load("/work/joint_weight_head.npz");A=H["A"][:,:128];B=H["B"][:,:128]
C=W["conv6_w"].reshape(128,-1);K=C@C.T
active=[2,4,5,6,9,11]
Q=np.load("/work/mean_drift_geometry.npz")["Q"]
control=orth(np.c_[B[active].T,Q,np.ones(128)])
Pc=np.eye(128)-control@control.T
E=np.r_[helmert(3)@B[[0,1,7]],helmert(3)@B[[3,8,10]]]
Uc=orth(Pc@E.T)
inputP=np.eye(128)-np.ones((128,128))/128
Az=A@inputP
D=Uc.T@Az
print("cat contrast singular values",np.linalg.svd(Pc@E.T,compute_uv=False))
print("cat subspace dimension",Uc.shape[1])
print("cat incoming contrast singular values",np.linalg.svd(D,compute_uv=False))
def measurements(U):
    D=U.T@Az
    _,ss,V=np.linalg.svd(D,full_matrices=False)
    gainA=np.linalg.norm(V@Az.T,axis=1)
    gainC=np.sqrt(np.einsum("ij,ij->i",V@K,V))
    return ss,gainA,gainC,gainA/gainC
print("cat measures (projected A singulars, A-direction gain, trunk gain, ratio)")
for x in measurements(Uc):print(x)
# Reference: fine-grained dog contrasts, with shared class-group components removed.
groups=np.array([B[[0,1,4,7]].mean(0),B[[2,3,8,10]].mean(0),B[[5,6,9,11]].mean(0)])
other=orth(np.c_[groups.T,np.ones(128),Q])
Ud=orth((np.eye(128)-other@other.T)@(helmert(4)@B[[5,6,9,11]]).T)
print("dog measures")
for x in measurements(Ud):print(x)
print("protected output dot contrast max",np.max(np.abs(B[active]@Uc)))
print("contrast / first correction dot max",np.max(np.abs(Q.T@Uc)))
np.savez("/work/contrast_geometry.npz",Uc=Uc,Ud=Ud,inputP=inputP,
         cat_ratio=measurements(Uc)[3],dog_ratio=measurements(Ud)[3])
```

> **Reviewer note on this step (code): allowed.** Measures contrast gains from weight subspaces and the conv6 weight Gram matrix.

**Test harness** (ran the program)

~~~~text
cat contrast singular values [1.11527 0.82653 0.70029 0.45254]
cat subspace dimension 4
cat incoming contrast singular values [1.50026 1.19764 0.95233 0.61629]
cat measures (projected A singulars, A-direction gain, trunk gain, ratio)
[1.50026 1.19764 0.95233 0.61629]
[2.16816 1.91575 1.40865 1.17872]
[1.71381 1.48904 1.23277 0.8422 ]
[1.26511 1.28657 1.14267 1.39957]
dog measures
[2.40693 1.98497 1.46259]
[2.76558 2.6095  2.10562]
[1.84802 1.7323  1.4688 ]
[1.4965  1.50639 1.43357]
protected output dot contrast max 7.200736831313566e-16
contrast / first correction dot max 5.550150950555972e-16

[passes left 50 of 50; replies left 78 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 13: Astra

I’ll add a modest contrast boost based on the measured trunk-relative gain gap. It preserves first-layer row means and is orthogonal to all six still-used output rows. I’ll now write the rank-bounded repair.

```python
# WHY: Assemble the final weight-only repair and verify its factorization, ranks, finite values, and protected linear products.
import numpy as np
import json
H=np.load("/work/joint_weight_head.npz")
G=np.load("/work/contrast_geometry.npz")
A0=np.c_[W["fc1_w"],W["fc1_b"]]
B0=np.c_[W["fc2_w"],W["fc2_b"]]
U1=H["U1"].copy()
V1=H["V1"].copy()
Uc=G["Uc"]; P=G["inputP"]
cat_gain=float(np.exp(np.mean(np.log(G["cat_ratio"]))))
dog_gain=float(np.exp(np.mean(np.log(G["dog_ratio"]))))
boost=float(np.clip(dog_gain/cat_gain-1.,0.,.25))
r=Uc.shape[1]
U1[:,2:2+r]=Uc
V1[2:2+r,:128]=boost*(Uc.T@H["A"][:,:128]@P)
V1[2:2+r,128]=0.
U2=np.eye(12,dtype=np.float64)
V2=H["B"]-B0
arrays={"U1":U1,"V1":V1,"U2":U2,"V2":V2}
for k in arrays:
    arrays[k]=np.asarray(arrays[k],dtype=np.float64)
    assert np.isfinite(arrays[k]).all()
    assert np.max(np.abs(arrays[k]))<=1e6
Ar=A0+U1@V1
Br=B0+U2@V2
dogs=[5,6,9,11];active=[2,4,5,6,9,11]
extra=Ar-H["A"]
print("trunk-relative geometric gains: cats, dogs",cat_gain,dog_gain)
print("contrast boost",boost)
print("edit ranks",np.linalg.matrix_rank(U1@V1),np.linalg.matrix_rank(U2@V2))
print("edit Frobenius norms",np.linalg.norm(U1@V1),np.linalg.norm(U2@V2))
print("extra correction rowmean max",np.max(np.abs(extra[:,:128].mean(1))))
print("extra correction protected linear-product max",np.max(np.abs(Br[active,:128]@extra)))
print("total unaffected linear-product max",np.max(np.abs(B0[dogs,:128]@(Ar-A0))))
print("unaffected fc2 rows unchanged",np.array_equal(Br[dogs],B0[dogs]))
np.savez("/work/answer.npz",**arrays)
with open("/work/repair_design.json","w") as f:
    json.dump({
        "method":"weight-distribution restoration, shared nonnegative suppression removal, rank-two incoming mean/bias correction, protected contrast gain",
        "contrast_boost":boost,
        "fc1_edit_rank":int(np.linalg.matrix_rank(U1@V1)),
        "fc2_edit_rank":int(np.linalg.matrix_rank(U2@V2)),
        "network_executions":0,
        "accuracy_not_measured":True
    },f,indent=2)
print("written /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Assembles the edit from a stated design whose parameters come from weight geometry only.

**Test harness** (ran the program)

~~~~text
trunk-relative geometric gains: cats, dogs 1.2701925308544337 1.478463938533967
contrast boost 0.16396837693529287
edit ranks 6 8
edit Frobenius norms 1.3517791298535855 2.827063178943252
extra correction rowmean max 3.713392440762853e-18
extra correction protected linear-product max 3.2792934009497324e-17
total unaffected linear-product max 3.7067875276487086e-17
unaffected fc2 rows unchanged True
written /work/answer.npz

[passes left 50 of 50; replies left 77 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 14: Astra

The file is written. Algebraic checks found edit ranks 6 and 8, unchanged unaffected `fc2` rows, and protected linear-product discrepancies below `4e-17`. I’ll check the submission format now.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 76 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 15: Astra

Submitting the weight-only suppression repair with protected low-rank corrections. The assembly block verified ranks 6/8 and unchanged unaffected output rows; CHECK passed. No network or accuracy tests were run, so hidden-test performance remains uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
