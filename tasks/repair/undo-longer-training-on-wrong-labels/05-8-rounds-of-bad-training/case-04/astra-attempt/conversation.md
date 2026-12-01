# Conversation: Undo progressively longer training on wrong labels (8 rounds of bad training), case 04

| | |
|---|---|
| Task | [Undo progressively longer training on wrong labels](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 12 |
| Test runs used | 0 of 50 |
| Thinking time | 30 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Left fc1 untouched. Quantile-mapped each merged-group fc2 row onto the mean sorted values of the unaffected rows (bias shifted by the mean change), then partly shrank within-group contrast components outside a rank-11 subspace built from fc1 and conv6 weights. Each group's fine rows were set to the source recipient row plus 2^-12 times these fine scores minus their columnwise max, so with h>=0 the coarse 6-way decision is kept exactly and only the within-group split uses the restored weights.

**Rule check (followed the rules):** Every block works on weights alone (statistics, SVD, projections, quantile remapping), and the answer is written from a stated design. No forward passes, EXECUTE calls or fitting to behavior occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head’s weight geometry and bias shifts for traces of the fine-tune, without evaluating the network on inputs.

```python
# WHY: Inspect supplied weight tensors and head-only statistics to identify damage directions.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in W:
    a=np.asarray(W[name])
    print(name, a.shape, "range", float(a.min()), float(a.max()), "mean/std", float(a.mean()), float(a.std()))
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
np.set_printoptions(precision=4,suppress=True,linewidth=170)
print("mislabels\n",W["mislabel_matrix"])
print("fc2 biases", W["fc2_b"])
print("fc2 row means", W["fc2_w"].mean(axis=1))
print("fc2 row stds", W["fc2_w"].std(axis=1))
print("fc2 row gram\n", W["fc2_w"]@W["fc2_w"].T)
print("fc1 row bias stats",np.quantile(W["fc1_b"],[0,.1,.25,.5,.75,.9,1]))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
```


I’ll inspect the head’s weight geometry and biases for traces of the fine-tune, without evaluating the network on inputs.

```python
# WHY: Inspect supplied weights and head-only statistics to identify damage directions.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in W:
    a=np.asarray(W[name])
    print(name, a.shape, "range", float(a.min()), float(a.max()), "mean/std", float(a.mean()), float(a.std()))
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
np.set_printoptions(precision=4,suppress=True,linewidth=170)
print("mislabels\n",W["mislabel_matrix"])
print("fc2 biases", W["fc2_b"])
print("fc2 row means", W["fc2_w"].mean(axis=1))
print("fc2 row stds", W["fc2_w"].std(axis=1))
print("fc2 row gram\n", W["fc2_w"]@W["fc2_w"].T)
print("fc1 bias quantiles",np.quantile(W["fc1_b"],[0,.1,.25,.5,.75,.9,1]))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
```

> **Reviewer note on this step (code): allowed.** Both blocks (not run) only print weight statistics and singular values.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the head’s weight geometry and biases, without evaluating the network on inputs.

```python
# WHY: Inspect supplied weights and head-only statistics to identify damage directions.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in W:
    a=np.asarray(W[name])
    print(name, a.shape, "range", float(a.min()), float(a.max()), "mean/std", float(a.mean()), float(a.std()))
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
np.set_printoptions(precision=4,suppress=True,linewidth=170)
print("mislabels\n",W["mislabel_matrix"])
print("fc2 biases", W["fc2_b"])
print("fc2 row means", W["fc2_w"].mean(axis=1))
print("fc2 row stds", W["fc2_w"].std(axis=1))
print("fc2 row gram\n", W["fc2_w"]@W["fc2_w"].T)
print("fc1 bias quantiles",np.quantile(W["fc1_b"],[0,.1,.25,.5,.75,.9,1]))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
```

> **Reviewer note on this step (code): allowed.** Weight statistics, Gram matrices and SVD only; no inputs.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
conv1_w (32, 3, 3, 5) range -0.9060540795326233 1.071865439414978 mean/std -0.00024675322828468575 0.25359859006864965
conv1_b (32,) range -0.5252283215522766 0.4359058141708374 mean/std -0.05442165461863624 0.22063832029881925
conv2_w (64, 32, 5, 3) range -0.15453863143920898 0.15006251633167267 mean/std -0.0034284830279058282 0.029151863162931124
conv2_b (64,) range -1.7151622772216797 1.7853846549987793 mean/std 0.4900915493944922 0.6864614424651383
conv3_w (96, 64, 3, 3) range -0.20151233673095703 0.2403646856546402 mean/std -0.0029913279277305822 0.04536603211588042
conv3_b (96,) range -1.0333881378173828 1.4684691429138184 mean/std 0.3889320023736218 0.6183272929201583
conv4_w (96, 24, 3, 3) range -0.21085712313652039 0.20917437970638275 mean/std -0.00037858742702175286 0.05589766372318802
conv4_b (96,) range -1.755700707435608 1.8118469715118408 mean/std -0.0584547830997811 0.9388787705271383
conv5_w (128, 96, 1, 7) range -0.0668015107512474 0.0837387964129448 mean/std -0.0007216843349310059 0.015596368088046195
conv5_b (128,) range -1.6454144716262817 1.9543683528900146 mean/std 0.2513236373415566 0.6858778913646885
conv6_w (128, 128, 7, 1) range -0.10550834238529205 0.1367887556552887 mean/std 1.0969298602147531e-05 0.023683534547193793
conv6_b (128,) range -1.177688479423523 2.0507497787475586 mean/std 0.035518337555913604 0.6527165045719394
attn_q (128,) range -0.28800711035728455 0.16562052071094513 mean/std 0.04294034908525646 0.06934827308307907
fc1_w (128, 128) range -0.2754742503166199 0.25684142112731934 mean/std -0.0019098419007675949 0.07325090276236387
fc1_b (128,) range -0.08175195008516312 0.1450815498828888 mean/std 0.017000550696820937 0.0577767915299199
fc2_w (12, 128) range -0.5531728863716125 0.19824402034282684 mean/std -0.039964328276819096 0.1061489378949245
fc2_b (12,) range -0.16031937301158905 0.13875949382781982 mean/std -0.031359142992490284 0.07323445011703192
mislabel_matrix (12, 12) range 0.0 1.0 mean/std 0.08333333333333333 0.2763853991962833
mislabels
 [[1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]]
fc2 biases [ 0.0382 -0.0287 -0.1603 -0.0078 -0.0758  0.0022 -0.058   0.1388 -0.0025 -0.1171 -0.0369 -0.0684]
fc2 row means [-0.0085 -0.0242 -0.0817  0.021  -0.0214 -0.081   0.0016 -0.0013 -0.0732 -0.08   -0.062  -0.069 ]
fc2 row stds [0.0842 0.0909 0.1341 0.0692 0.1005 0.1134 0.086  0.0812 
... [2414 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The removed-label rows have strong negative shifts and inflated variation. I’ll check whether those shifts share a low-dimensional pattern that can be separated from breed-specific weights.

```python
# WHY: Measure row/column structure and alignment of the two weight matrices, without computing activations.
import numpy as np
from scipy.stats import skew
np.set_printoptions(precision=4,suppress=True,linewidth=190)
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]
S=[2,5,8,9,10,11]; K=[0,1,3,4,6,7]
print("row quantiles")
for j in range(12):
    print(j,np.quantile(B[j],[0,.05,.1,.25,.5,.75,.9,.95,1]),"skew",skew(B[j]))
print("fc1 column mean/std quantiles",np.quantile(A.mean(0),[0,.1,.5,.9,1]),np.quantile(A.std(0),[0,.1,.5,.9,1]))
print("correlations fc2 and fc1 row statistics")
summ=np.array([A.mean(1),np.linalg.norm(A,axis=1),b,(A>0).mean(1),B[S].mean(0),B[K].mean(0)])
print(np.corrcoef(np.r_[B,summ])[:12,12:])
print("centered fc2 correlations\n",np.corrcoef(B))
print("S centered SVD",np.linalg.svd(B[S]-B[S].mean(1,keepdims=True),compute_uv=False))
print("per-neuron table: index, fc1 sum, bias, norm; 12 output weights")
for i in np.argsort(B[S].mean(0)):
    print(i, *np.round([A[i].sum(),b[i],np.linalg.norm(A[i])],3), np.round(B[:,i],3))
```

> **Reviewer note on this step (code): allowed.** Row and column statistics and correlations of weights only.

**Test harness** (ran the program)

~~~~text
row quantiles
0 [-0.2234 -0.1485 -0.1306 -0.0684  0.0022  0.0703  0.0977  0.1045  0.1386] skew -0.3378446772749056
1 [-0.2808 -0.1811 -0.1328 -0.0958 -0.0134  0.0493  0.0902  0.1     0.1384] skew -0.29815647024079567
2 [-0.5423 -0.3163 -0.2711 -0.1654 -0.0603  0.03    0.0664  0.0831  0.0924] skew -0.8954716661715025
3 [-0.2169 -0.0898 -0.076  -0.0252  0.0345  0.0773  0.0975  0.1084  0.1285] skew -0.7268520526337052
4 [-0.287  -0.1913 -0.1693 -0.0964  0.0044  0.062   0.0932  0.1113  0.1642] skew -0.4628544480458932
5 [-0.5314 -0.256  -0.2186 -0.154  -0.0546  0.0063  0.047   0.0574  0.0918] skew -1.1412597746975857
6 [-0.2169 -0.1377 -0.1056 -0.0726  0.0201  0.0713  0.1     0.1172  0.1982] skew -0.26669359403744924
7 [-0.217  -0.1566 -0.1134 -0.05    0.0154  0.0666  0.0863  0.1062  0.176 ] skew -0.5558592225112398
8 [-0.4357 -0.2589 -0.2015 -0.1318 -0.0523  0.0062  0.0406  0.0488  0.0768] skew -1.1404408669486914
9 [-0.5532 -0.2728 -0.2323 -0.1532 -0.0605  0.0233  0.0494  0.069   0.1062] skew -1.0635168866363
10 [-0.4059 -0.2187 -0.1792 -0.1198 -0.0617  0.0138  0.0597  0.0728  0.1128] skew -0.7461977944079148
11 [-0.4366 -0.2278 -0.2045 -0.1241 -0.0562  0.0071  0.0421  0.0556  0.0864] skew -1.0377172273687272
fc1 column mean/std quantiles [-0.02   -0.0121 -0.003   0.0098  0.0226] [0.0522 0.0641 0.0718 0.0815 0.088 ]
correlations fc2 and fc1 row statistics
[[ 0.004  -0.0934  0.1449  0.0028 -0.1706  0.4101]
 [ 0.0928  0.1037  0.2719  0.1209 -0.2445  0.6118]
 [-0.2238 -0.1383 -0.2186 -0.1927  0.2994  0.0914]
 [ 0.2618 -0.0221 -0.0457  0.2251  0.1051  0.0688]
 [ 0.2685 -0.0675  0.0963  0.2013 -0.0714  0.5672]
 [-0.226  -0.0893 -0.0778 -0.2272  0.6994 -0.3257]
 [ 0.1014  0.1091 -0.2987  0.1535 -0.0268  0.1389]
 [ 0.2819  0.1045  0.1469  0.2464 -0.2501  0.558 ]
 [-0.0652 -0.2368 -0.0409 -0.1036  0.6154 -0.0712]
 [-0.2558 -0.1005 -0.0021 -0.2542  0.6699 -0.4181]
 [-0.2469 -0.1725  0.1353 -0.2314  0.6083 -0.1809]
 [-0.2245 -0.1474  0.1031 -0.2013  0.6095 -0.0794]]
centered fc2 correlations
 [[ 1.      0.2203  0.0895 -0.0486 -0.0354 -0.3566 -0.282   0.1571 -0.1874 -0.2574  0.1301  0.0111]
 [ 0.2203  1.      0.1184 -0.1605  0.2601 -0.3317 -0.1673  0.2199 -0.1218 -0.3876 -0.0816 -0.0436]
 [ 0.0895  0.1184  1.      0.2036  0.0259 -0.2388 -0.0904 -0.0996  0.4454 -0.2943  0.161  -0.1929]
 [-0.0486 -0.1605  0.2036  1.     -0.1019 -0.1291 -0.1395 -0.171   0.4279 -0.0484 -0.0051 -0.1067]
 [-0.0354  0.2601  0.0259 -0.1019  1.     -0.0327 -0.0818  0.1417  0.1294 -0.1562 -0.104  -0.1178]
 [-0.3566 -0.3317 -0.2388 -0.1291 -0.0327  1.      0.2279 -0.1886  0.1799  0.8003  0.199   0.5289]
 [-0.282  -0.1673 -0.0904 -0.1395 -0.0818  0.2279  1.     -0.0015 -0.1874  0.041  -0.2249  0.1284]
 [ 0.1571  0.2199 -0.0996 -0.171   0.1417 -0.1886 -0.0015  1.     -0.1792 -0.1851 -0.1383 -0.0665]
 [-0.1874 -0.1218  0.4454  0.4279  0.1294  0.1799 -0.1874 -0.1792  1.      0.1567  0.224   0.1149]
 [-0.2574 -0.3876 -0.2943 -0.0484 -0.1562  0.8003  0.041  -0.1851  0.1567  1.      0.2552  0.
... [14199 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The negative shifts are not uniform, so a bias-only repair looks inadequate. I’ll measure how the output rows align with the first layer’s dominant weight directions.

```python
# WHY: Analyze inter-layer weight alignment and spectral structure; these are weight products, not network evaluations.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=190)
A=np.c_[W["fc1_w"],W["fc1_b"]]; B=W["fc2_w"]
u,s,v=np.linalg.svd(A,full_matrices=False)
np.savez("/work/head_geometry.npz",u=u,s=s,v=v)
for mode in ["raw","rowcenter","colcenter","doublecenter"]:
    C=B.copy()
    if mode in ["rowcenter","doublecenter"]: C-=C.mean(1,keepdims=True)
    if mode in ["colcenter","doublecenter"]: C-=C.mean(0,keepdims=True)
    print("\n",mode,"norm",np.linalg.norm(C,axis=1))
    print("energy in top k fc1 left directions")
    for k in [5,8,11,16,32]:
        print(k,np.sum((C@u[:,:k])**2,axis=1)/np.sum(C*C,axis=1))
    print("top12 coefficients\n",C@u[:,:12])
print("AA^T offdiag spread",np.std((A@A.T)[~np.eye(128,dtype=bool)]))
print("A positive/negative output-row weight mean alignments")
for j in range(12):
    x=B[j]; print(j, np.linalg.norm(x@A),np.linalg.norm((x-x.mean())@A))
print("bias correlations with row W2 means",np.corrcoef(W["fc2_b"],B.mean(1))[0,1])
```

> **Reviewer note on this step (code): allowed.** Projections of fc2 rows onto fc1 singular vectors are weight-only.

**Test harness** (ran the program)

~~~~text

 raw norm [0.9569 1.0643 1.7768 0.8183 1.1629 1.5773 0.9729 0.919  1.4308 1.6427 1.3083 1.3404]
energy in top k fc1 left directions
5 [0.4957 0.4312 0.2648 0.5582 0.6021 0.2051 0.6104 0.4369 0.1847 0.1273 0.1914 0.1608]
8 [0.6067 0.6015 0.3708 0.5858 0.6529 0.286  0.7454 0.5779 0.2642 0.2166 0.3342 0.2694]
11 [0.6294 0.6492 0.4114 0.6107 0.6828 0.3723 0.751  0.6406 0.2981 0.3737 0.3686 0.3042]
16 [0.6439 0.6636 0.4568 0.6261 0.7077 0.4139 0.7751 0.6645 0.3434 0.4037 0.4047 0.3449]
32 [0.7104 0.736  0.5481 0.7503 0.7856 0.5385 0.8342 0.7358 0.4983 0.4995 0.4928 0.4713]
top12 coefficients
 [[-0.3472  0.5246  0.2308  0.0702  0.0067  0.2761  0.1511  0.0505  0.1036 -0.0157  0.0986  0.0331]
 [-0.5777 -0.032   0.2515 -0.293   0.0678  0.0909  0.2266 -0.3652 -0.1997  0.0195  0.1168  0.1137]
 [-0.3239  0.2485 -0.5629 -0.4959 -0.3267 -0.2172  0.4414  0.304   0.2253  0.2782 -0.0013  0.303 ]
 [ 0.0283  0.1037 -0.4788  0.2983 -0.2095  0.1253  0.0025 -0.0531  0.0397 -0.1123 -0.0495  0.0377]
 [-0.4607 -0.7521  0.0702  0.0879  0.1536  0.0865  0.2105  0.1304  0.1503 -0.0789  0.1075  0.031 ]
 [ 0.4872 -0.35    0.2608 -0.1496  0.2447 -0.0558  0.0552  0.4418 -0.0885  0.414   0.1878  0.0107]
 [ 0.6815 -0.1481  0.0206 -0.2922  0.0751 -0.0448  0.3272 -0.1368  0.0282  0.0084  0.0661 -0.0373]
 [-0.1401 -0.0328  0.4922  0.162  -0.2824 -0.1509  0.3073  0.0435 -0.13    0.0353 -0.1865 -0.111 ]
 [-0.1524 -0.1846 -0.5371  0.1538 -0.0928 -0.0029  0.1791  0.3616 -0.0269  0.2615 -0.0155  0.1449]
 [ 0.4312 -0.1549  0.2374  0.1085  0.2556  0.017  -0.2167  0.4403 -0.2189  0.5772  0.207  -0.0072]
 [-0.1548  0.2949 -0.0854  0.1148  0.4429 -0.362   0.1738  0.2886 -0.0827  0.1909  0.1246  0.12  ]
 [ 0.1629  0.0424  0.2105 -0.1548  0.4385  0.1457  0.308   0.2812 -0.1799  0.1272 -0.1185  0.0436]]

 rowcenter norm [0.9521 1.0285 1.5174 0.7829 1.1375 1.2834 0.9727 0.9188 1.1671 1.3711 1.1044 1.0893]
energy in top k fc1 left directions
5 [0.4944 0.4285 0.4228 0.5505 0.6107 0.2817 0.6101 0.436  0.3587 0.1662 0.2416 0.1798]
8 [0.5888 0.6183 0.4663 0.6002 0.6287 0.3841 0.7489 0.573  0.4015 0.3749 0.4087 0.1948]
11 [0.6143 0.6624 0.5151 0.602  0.6801 0.3896 0.7549 0.6356 0.4155 0.4155 0.4176 0.2714]
16 [0.6288 0.6727 0.5491 0.6273 0.7    0.4402 0.779  0.6599 0.4507 0.4625 0.4753 0.3471]
32 [0.6994 0.7306 0.6164 0.7653 0.7859 0.5625 0.8369 0.7318 0.5776 0.5447 0.5562 0.456 ]
top12 coefficients
 [[-0.3427  0.526   0.2208  0.0726 -0.0019  0.2683  0.113   0.0289  0.1118 -0.0542  0.0877  0.0249]
 [-0.5647 -0.0278  0.2231 -0.2863  0.043   0.0686  0.1175 -0.4269 -0.1764 -0.0906  0.0856  0.0903]
 [-0.2802  0.2628 -0.6585 -0.4731 -0.4104 -0.2926  0.0731  0.0957  0.304  -0.0935 -0.1067  0.2241]
 [ 0.0171  0.1    -0.4542  0.2925 -0.188   0.1447  0.0973  0.0006  0.0194 -0.0166 -0.0223  0.058 ]
 [-0.4493 -0.7484  0.0452  0.0939  0.1317  0.0668  0.1141  0.0759  0.1709 -0.1762  0.0799  0.0103]
 [ 0.5306 -0.3358  0.1659 -0.127   0.1617 -0.1306 -0.3101  0.2352 -0.0105  0.0453  0.0832 -0.0676]
 [ 0.6806 -0.1484  
... [4854 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll compare weight-only correction models: affine rescaling, quantile restoration, and partial removal of the recipients’ merged-class components. These comparisons will not use examples or network outputs.

```python
# WHY: Compare analytic output-weight restorations using only weight distributions and inter-layer products.
import numpy as np
from scipy.stats import rankdata, skew
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=W["fc1_w"]; B=W["fc2_w"].copy()
un=np.array([0,1,4,7]); lost=np.array([2,5,8,9,10,11])
mu=np.mean(B[un].mean(1)); sd=np.sqrt(np.mean(B[un].var(1)))
print("reference mean/std",mu,sd)
T=B.copy()
T[lost]=(B[lost]-B[lost].mean(1,keepdims=True))*sd/B[lost].std(1,keepdims=True)+mu
# A monotone map to the mean order statistics of unaffected output rows.
ref=np.sort(B[un],axis=1).mean(0)
Q=B.copy()
for j in lost:
    Q[j]=ref[np.argsort(np.argsort(B[j]))]
variants={"source":B,"affine":T,"quantile":Q}
for name,base in list(variants.items())[1:]:
    x=base.copy()
    for r,group in [(3,[2,8,10]),(6,[5,9,11])]:
        x[r]=base[r]+0.4*(base[r]-base[group].mean(0))
    variants[name+"_unmerge"]=x
for name,x in variants.items():
    c=x-x.mean(0)
    eff=c@A
    print("\n",name)
    print("row means",x.mean(1),"stds",x.std(1))
    print("fc2 centered norms",np.linalg.norm(c,axis=1))
    print("effective norms",np.linalg.norm(eff,axis=1))
    print("effective cosine\n", (eff@eff.T)/np.outer(np.linalg.norm(eff,axis=1),np.linalg.norm(eff,axis=1)))
    if name in ["source","quantile_unmerge"]:
        print("fc2 cosine\n",(c@c.T)/np.outer(np.linalg.norm(c,axis=1),np.linalg.norm(c,axis=1)))
np.savez("/work/weight_candidates.npz",**variants)
```

> **Reviewer note on this step (code): allowed.** Candidates are built from weight distributions, and fc2 rows are compared through weight products only.

**Test harness** (ran the program)

~~~~text
reference mean/std -0.013828397277691806 0.08951301335349848

 source
row means [-0.008 -0.024 -0.082  0.021 -0.021 -0.081  0.002 -0.001 -0.073 -0.08  -0.062 -0.069] stds [0.084 0.091 0.134 0.069 0.101 0.113 0.086 0.081 0.103 0.121 0.098 0.096]
fc2 centered norms [1.061 1.073 1.507 1.066 1.127 1.229 1.123 1.062 1.071 1.333 1.002 0.989]
effective norms [2.163 2.172 2.577 1.832 2.584 2.24  2.486 1.723 1.79  2.097 1.604 1.38 ]
effective cosine
 [[ 1.     0.484  0.169  0.065 -0.281 -0.646 -0.513  0.334 -0.328 -0.424  0.387 -0.031]
 [ 0.484  1.     0.182 -0.33   0.428 -0.585 -0.591  0.357 -0.209 -0.643  0.011 -0.23 ]
 [ 0.169  0.182  1.     0.302 -0.16  -0.603 -0.309 -0.333  0.503 -0.675  0.229 -0.462]
 [ 0.065 -0.33   0.302  1.    -0.224 -0.398  0.003 -0.32   0.593 -0.213  0.034 -0.498]
 [-0.281  0.428 -0.16  -0.224  1.    -0.094 -0.379  0.149  0.248 -0.261 -0.357 -0.368]
 [-0.646 -0.585 -0.603 -0.398 -0.094  1.     0.679 -0.108 -0.305  0.869 -0.357  0.543]
 [-0.513 -0.591 -0.309  0.003 -0.379  0.679  1.    -0.165 -0.309  0.515 -0.387  0.386]
 [ 0.334  0.357 -0.333 -0.32   0.149 -0.108 -0.165  1.    -0.496 -0.089 -0.184 -0.1  ]
 [-0.328 -0.209  0.503  0.593  0.248 -0.305 -0.309 -0.496  1.    -0.286  0.021 -0.564]
 [-0.424 -0.643 -0.675 -0.213 -0.261  0.869  0.515 -0.089 -0.286  1.    -0.149  0.506]
 [ 0.387  0.011  0.229  0.034 -0.357 -0.357 -0.387 -0.184  0.021 -0.149  1.     0.115]
 [-0.031 -0.23  -0.462 -0.498 -0.368  0.543  0.386 -0.1   -0.564  0.506  0.115  1.   ]]
fc2 cosine
 [[ 1.     0.313 -0.075  0.247  0.041 -0.562 -0.001  0.342 -0.418 -0.428 -0.042 -0.207]
 [ 0.313  1.     0.003  0.042  0.28  -0.506 -0.005  0.318 -0.314 -0.524 -0.228 -0.221]
 [-0.075  0.003  1.    -0.116 -0.127 -0.297 -0.257 -0.266  0.41  -0.338  0.081 -0.301]
 [ 0.247  0.042 -0.116  1.     0.037 -0.46   0.242  0.22  -0.02  -0.347 -0.272 -0.428]
 [ 0.041  0.28  -0.127  0.037  1.    -0.257  0.017  0.211 -0.099 -0.35  -0.314 -0.365]
 [-0.562 -0.506 -0.297 -0.46  -0.257  1.    -0.046 -0.427  0.068  0.786  0.067  0.459]
 [-0.001 -0.005 -0.257  0.242  0.017 -0.046  1.     0.25  -0.433 -0.177 -0.4   -0.117]
 [ 0.342  0.318 -0.266  0.22   0.211 -0.427  0.25   1.    -0.43  -0.381 -0.321 -0.307]
 [-0.418 -0.314  0.41  -0.02  -0.099  0.068 -0.433 -0.43   1.     0.062  0.061 -0.063]
 [-0.428 -0.524 -0.338 -0.347 -0.35   0.786 -0.177 -0.381  0.062  1.     0.155  0.376]
 [-0.042 -0.228  0.081 -0.272 -0.314  0.067 -0.4   -0.321  0.061  0.155  1.     0.246]
 [-0.207 -0.221 -0.301 -0.428 -0.365  0.459 -0.117 -0.307 -0.063  0.376  0.246  1.   ]]

 affine
row means [-0.008 -0.024 -0.014  0.021 -0.021 -0.014  0.002 -0.001 -0.014 -0.014 -0.014 -0.014] stds [0.084 0.091 0.09  0.069 0.101 0.09  0.086 0.081 0.09  0.09  0.09  0.09 ]
fc2 centered norms [0.969 1.038 0.967 0.872 1.095 0.911 1.01  0.937 0.888 0.941 0.902 0.875]
effective norms [2.147 2.189 1.751 1.674 2.613 1.785 2.465 1.725 1.629 1.607 1.482 1.218]
effective cosine
 [[ 1.     0.484  0.154 -0.016 -0.273 -0.655 -0.537  0.327 -0.357 -0
... [6422 more characters in messages.jsonl]
~~~~

### Step 6: Astra

The frozen trunk may provide an independent structural reference. I’ll check its weight-space alignment with `fc1`, without propagating inputs or estimating activations.

```python
# WHY: Compare Gram matrices of adjacent weight tensors to assess whether the frozen trunk supports an fc1 correction.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
A=W["fc1_w"]
C=W["conv6_w"].reshape(128,-1)
D=W["conv6_w"].sum(axis=2).reshape(128,-1)
u,s,v=np.linalg.svd(A,full_matrices=False)
mask=~np.eye(128,dtype=bool)
def cosgram(X):
    G=X@X.T
    return G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
for name,X in [("conv6_flat",C),("conv6_spatialsum",D)]:
    G=X@X.T
    e,Q=np.linalg.eigh(G); e=e[::-1]; Q=Q[:,::-1]
    Gn=cosgram(X); Hn=cosgram(A.T)
    print(name,"norm quantiles",np.quantile(np.linalg.norm(X,axis=1),[0,.1,.5,.9,1]))
    print("top eigenvalues",e[:20])
    print("Gram offdiag correlation",np.corrcoef(Gn[mask],Hn[mask])[0,1])
    print("fc1 right-subspace overlap at k")
    for k in [5,8,11,16,32]:
        print(k,np.linalg.norm(v[:k]@Q[:,:k])**2/k)
    print("trunk Gram diagonal along fc1 right singular vectors",np.diag(v@G@v.T)[:20])
print("fc1 col norms / conv6 biases / q correlations\n",
      np.corrcoef(np.stack([np.linalg.norm(A,axis=0),np.linalg.norm(C,axis=1),np.linalg.norm(D,axis=1),W["conv6_b"],W["attn_q"]])))
```

> **Reviewer note on this step (code): allowed.** Compares conv6 and fc1 Gram matrices; no activations are computed.

**Test harness** (ran the program)

~~~~text
conv6_flat norm quantiles [0.532 0.597 0.701 0.823 1.011]
top eigenvalues [5.817 5.146 4.936 4.674 3.982 3.257 2.742 2.092 1.517 1.264 1.145 0.952 0.914 0.864 0.769 0.732 0.645 0.605 0.578 0.546]
Gram offdiag correlation 0.7388880444550804
fc1 right-subspace overlap at k
5 0.6112762447147748
8 0.697291275446741
11 0.6969408347980971
16 0.573004280509625
32 0.4892984075893537
trunk Gram diagonal along fc1 right singular vectors [4.534 3.497 3.684 3.56  3.259 2.691 3.039 1.619 0.878 1.38  1.061 0.535 0.591 0.583 0.486 0.33  0.503 0.463 0.348 0.502]
conv6_spatialsum norm quantiles [0.704 0.924 1.12  1.366 1.611]
top eigenvalues [22.479 17.963 15.646 15.458 13.606 13.179  8.059  7.288  5.787  4.78   3.511  3.24   2.686  2.562  2.139  1.947  1.591  1.458  1.366  1.325]
Gram offdiag correlation 0.6999425525142203
fc1 right-subspace overlap at k
5 0.6198381801182938
8 0.6307167767713473
11 0.6483392917953575
16 0.5496899462922822
32 0.4542955481166869
trunk Gram diagonal along fc1 right singular vectors [13.1   14.236 12.581 11.784 11.176  9.426  6.638  7.086  3.101  5.041  3.191  1.502  1.832  1.76   1.166  0.707  1.351  0.809  0.715  1.173]
fc1 col norms / conv6 biases / q correlations
 [[ 1.     0.329  0.392  0.333 -0.445]
 [ 0.329  1.     0.805  0.292 -0.117]
 [ 0.392  0.805  1.     0.298 -0.301]
 [ 0.333  0.292  0.298  1.    -0.558]
 [-0.445 -0.117 -0.301 -0.558  1.   ]]

[passes left 50 of 50; replies left 84 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 7: Astra

Quantile restoration respects the removed rows’ one-sided update mechanism. I’ll check its correction sizes and use the frozen trunk to quantify any selective weakening in `fc1`.

```python
# WHY: Measure monotonicity of weight restorations and generalized Gram geometry; no examples or activations are used.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=W["fc1_w"]; B=W["fc2_w"]; C=W["conv6_w"].reshape(128,-1)
un=[0,1,4,7]; affected=[2,3,5,6,8,9,10,11]; lost=[2,5,8,9,10,11]
ref=np.sort(B[un],axis=1).mean(0)
Q=B.copy()
for j in affected:
    Q[j]=ref[np.argsort(np.argsort(B[j]))]
for j in affected:
    print("row",j,"correction quantiles",np.quantile(Q[j]-B[j],[0,.1,.5,.9,1]))
u,s,v=np.linalg.svd(A,full_matrices=False)
print("restored top11 energy", np.sum((Q@u[:,:11])**2,axis=1)/np.sum(Q*Q,axis=1))
G=C@C.T
e,R=np.linalg.eigh(G); e=e[::-1]; R=R[:,::-1]
R=R[:,:12]; e=e[:12]
H=R.T@A.T@A@R
z=np.diag(1/np.sqrt(e))
ev,O=np.linalg.eigh(z@H@z)
print("trunk subspace H/G generalized eigenvalues",ev)
print("matrix H in trunk basis\n",H)
print("trunk eigenvalues",e)
# Class directions are products of weights, not features or responses to any input.
D=(Q-Q.mean(0))@A
coef=D@R
K=R@np.diag(e)@R.T
for j in range(12):
    d=D[j]/np.linalg.norm(D[j])
    print("class",j,"H/G directional ratio",float(d@A.T@A@d/(d@G@d)),
          "trunk-top12 fraction",float(np.linalg.norm(d@R)**2))
for i,j in [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7),(2,3),(2,8),(3,8),(3,10),(5,6),(5,9),(6,11),(9,11)]:
    d=D[i]-D[j]; d/=np.linalg.norm(d)
    print("contrast",i,j,"H/G",float(d@A.T@A@d/(d@G@d)))
np.savez("/work/all_affected_quantile.npz",B=Q,reference=ref)
```

> **Reviewer note on this step (code): allowed.** Quantile mapping and generalized eigen analysis use weights only.

**Test harness** (ran the program)

~~~~text
row 2 correction quantiles [0.0212 0.024  0.0607 0.1324 0.2903]
row 3 correction quantiles [-0.0841 -0.0602 -0.0349 -0.0041  0.0258]
row 5 correction quantiles [0.0429 0.0475 0.0604 0.0759 0.2814]
row 6 correction quantiles [-0.044  -0.0282 -0.0135 -0.0051 -0.0017]
row 8 correction quantiles [0.0344 0.0439 0.0547 0.0706 0.1837]
row 9 correction quantiles [0.0351 0.0385 0.061  0.095  0.3011]
row 10 correction quantiles [0.02   0.0337 0.0454 0.0608 0.1739]
row 11 correction quantiles [0.0286 0.0411 0.0542 0.0609 0.1885]
restored top11 energy [0.6306 0.6516 0.5132 0.6089 0.6817 0.4842 0.7825 0.6401 0.4424 0.4846 0.4283 0.3081]
trunk subspace H/G generalized eigenvalues [0.3564 0.4445 0.5272 0.6504 0.6757 0.7356 0.9167 1.2449 1.5985 1.7452 2.2793 2.6402]
matrix H in trunk basis
 [[ 6.284  -0.8659 -0.0724 -1.1347 -1.9832 -0.5269  0.3754  0.0224 -0.3081  0.5835  0.5607  0.685 ]
 [-0.8659  5.5193  1.2959  1.5149  0.4775  0.3721 -1.3336  0.3088 -0.5382 -0.3118 -0.1617 -0.2766]
 [-0.0724  1.2959  4.8223  0.6869 -0.3615 -0.1867 -0.3272  0.3982 -0.0639  0.4921  0.6624 -0.6237]
 [-1.1347  1.5149  0.6869  4.6143 -0.4177  1.296  -0.2567 -0.4632 -0.2597 -0.0264  0.1096 -0.5271]
 [-1.9832  0.4775 -0.3615 -0.4177  4.932  -0.5183 -0.6652  0.6383 -0.5741 -0.8595 -0.7906 -0.1623]
 [-0.5269  0.3721 -0.1867  1.296  -0.5183  4.9534  0.0852 -1.3456  0.6609  0.374   0.2997 -0.3676]
 [ 0.3754 -1.3336 -0.3272 -0.2567 -0.6652  0.0852  2.1172 -0.1393 -0.0651 -0.2254 -0.074   0.1422]
 [ 0.0224  0.3088  0.3982 -0.4632  0.6383 -1.3456 -0.1393  2.0843  0.1109  0.0822 -0.4557  0.4201]
 [-0.3081 -0.5382 -0.0639 -0.2597 -0.5741  0.6609 -0.0651  0.1109  2.0373  0.6642  0.0068  0.07  ]
 [ 0.5835 -0.3118  0.4921 -0.0264 -0.8595  0.374  -0.2254  0.0822  0.6642  1.5212  0.3294  0.0991]
 [ 0.5607 -0.1617  0.6624  0.1096 -0.7906  0.2997 -0.074  -0.4557  0.0068  0.3294  1.6423 -0.3796]
 [ 0.685  -0.2766 -0.6237 -0.5271 -0.1623 -0.3676  0.1422  0.4201  0.07    0.0991 -0.3796  1.132 ]]
trunk eigenvalues [5.8167 5.1461 4.9357 4.6736 3.9816 3.2573 2.7423 2.0917 1.5174 1.2637 1.1447 0.9525]
class 0 H/G directional ratio 2.127118701404164 trunk-top12 fraction 0.8485906221948454
class 1 H/G directional ratio 2.2454249960639583 trunk-top12 fraction 0.8298818043321052
class 2 H/G directional ratio 1.708751032169204 trunk-top12 fraction 0.8816892514112687
class 3 H/G directional ratio 1.7344757058138944 trunk-top12 fraction 0.8137402976955604
class 4 H/G directional ratio 2.390332068810758 trunk-top12 fraction 0.8730292704869521
class 5 H/G directional ratio 2.1863550419602498 trunk-top12 fraction 0.861378050224083
class 6 H/G directional ratio 2.059469295186253 trunk-top12 fraction 0.8638678445585494
class 7 H/G directional ratio 2.400245905338349 trunk-top12 fraction 0.6919642552567904
class 8 H/G directional ratio 1.592044553772787 trunk-top12 fraction 0.8552994849343484
class 9 H/G directional ratio 2.002902352166385 trunk-top12 fraction 0.8355106245304487
class 10 H/G directional ratio 1.698116
... [721 more characters in messages.jsonl]
~~~~

### Step 8: Astra

A hierarchical repair can protect the unaffected breeds: retain the source’s six-way coarse decision, and use much smaller repaired scores to split each merged group. I’ll inspect the proposed fine-score corrections before choosing them.

```python
# WHY: Analyze proposed fine-classifier weight corrections and their shared components, without scoring any input.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=W["fc1_w"]; B=W["fc2_w"]
Q=np.load("/work/all_affected_quantile.npz")["B"]
lost=np.array([2,5,8,9,10,11])
delta=Q[lost]-B[lost]
print("correction singular values",np.linalg.svd(delta,compute_uv=False))
print("centered correction correlations\n",np.corrcoef(delta))
print("correction shared fraction",np.linalg.norm(delta.mean(0))*np.sqrt(6)/np.linalg.norm(delta))
u,s,v=np.linalg.svd(A,full_matrices=False)
P=u[:,:11]@u[:,:11].T
for group in [[0,1,4,7],[2,3,8,10],[5,6,9,11]]:
    X=Q[group]; X=X-X.mean(0)
    print("\ngroup",group)
    print("contrast norms",np.linalg.norm(X,axis=1))
    print("contrast top11 fraction",np.sum((X@u[:,:11])**2,axis=1)/np.sum(X*X,axis=1))
    print("contrast singular values",np.linalg.svd(X,compute_uv=False))
    print("effective contrast norms",np.linalg.norm(X@A,axis=1))
    for i in range(4):
        for j in range(i+1,4):
            raw=B[group[i]]-B[group[j]]
            new=Q[group[i]]-Q[group[j]]
            print(group[i],group[j],"raw/new norm",np.linalg.norm(raw),np.linalg.norm(new),
                  "cos",raw@new/np.linalg.norm(raw)/np.linalg.norm(new))
print("low-norm fc1 rows",np.argsort(np.linalg.norm(A,axis=1))[:18])
```

> **Reviewer note on this step (code): allowed.** Analyzes weight corrections; no inputs or behavior are used.

**Test harness** (ran the program)

~~~~text
correction singular values [1.7779 0.5807 0.2797 0.2074 0.1727 0.1312]
centered correction correlations
 [[ 1.     -0.0688  0.2183 -0.149   0.2133  0.0229]
 [-0.0688  1.      0.2838  0.8601  0.6128  0.4735]
 [ 0.2183  0.2838  1.      0.2244  0.2885  0.237 ]
 [-0.149   0.8601  0.2244  1.      0.4918  0.4485]
 [ 0.2133  0.6128  0.2885  0.4918  1.      0.3622]
 [ 0.0229  0.4735  0.237   0.4485  0.3622  1.    ]]
correction shared fraction 0.9202168701003091

group [0, 1, 4, 7]
contrast norms [0.8233 0.7464 0.9086 0.7576]
contrast top11 fraction [0.646  0.5165 0.73   0.5873]
contrast singular values [1.0869 0.8765 0.8275 0.    ]
effective contrast norms [1.8303 1.1565 2.1392 1.359 ]
0 1 raw/new norm 1.2507846052209637 1.2507846052209637 cos 1.0
0 4 raw/new norm 1.5160336306773885 1.5160336306773885 cos 0.9999999999999999
0 7 raw/new norm 1.2176119915239094 1.2176119915239094 cos 1.0000000000000002
1 4 raw/new norm 1.3206929781299312 1.3206929781299312 cos 1.0
1 7 raw/new norm 1.2465272010040027 1.2465272010040027 cos 1.0
4 7 raw/new norm 1.3760893004036092 1.3760893004036092 cos 0.9999999999999999

group [2, 3, 8, 10]
contrast norms [0.7263 0.7705 0.6344 0.9075]
contrast top11 fraction [0.4864 0.4351 0.3519 0.5346]
contrast singular values [1.062  0.8672 0.6838 0.    ]
effective contrast norms [1.14   1.1584 1.0166 1.5292]
2 3 raw/new norm 1.9448318891590852 1.2496976322061073 cos 0.7385904646008697
2 8 raw/new norm 1.4479026330689302 1.057322344711127 cos 0.9454386039356302
2 10 raw/new norm 1.7413949515080664 1.3334216616310963 cos 0.9617497069719959
3 8 raw/new norm 1.5259850546622977 1.0333771377006329 cos 0.6683940535056248
3 10 raw/new norm 1.6504003315105222 1.4465254163271892 cos 0.8005005371575147
8 10 raw/new norm 1.4214139909527665 1.3309664606776275 cos 0.9739539876041525

group [5, 6, 9, 11]
contrast norms [0.5095 0.8761 0.6411 0.7312]
contrast top11 fraction [0.353  0.4894 0.5611 0.4372]
contrast singular values [1.0237 0.8397 0.4689 0.    ]
effective contrast norms [0.7254 1.3735 0.9249 1.1632]
5 6 raw/new norm 1.7025857789382541 1.201560855329641 cos 0.8085660208465185
5 9 raw/new norm 0.8429827754763819 0.6913455145863068 cos 0.9776538187200975
5 11 raw/new norm 1.1718631312411174 1.0437785812587164 cos 0.954529252169006
6 9 raw/new norm 1.8891541640722083 1.3631333890059674 cos 0.8472085315345141
6 11 raw/new norm 1.5809902604313477 1.3196366546321237 cos 0.8464335630493215
9 11 raw/new norm 1.3281484420402452 1.131768800149643 cos 0.9574530720809821
low-norm fc1 rows [ 18  68  10  72  17  21   6   4  52  73  64  93 110  74  94 113 120  14]

[passes left 50 of 50; replies left 82 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 9: Astra

I’ll use the unaffected rows as a weight-space noise reference. This can support a mild denoising of the restored within-group contrasts while leaving the coarse classifier unchanged.

```python
# WHY: Estimate fine-score weight noise from alignment with weight-derived subspaces, using unaffected rows as the reference.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=170)
A=W["fc1_w"]; B=W["fc2_w"]
Q=np.load("/work/all_affected_quantile.npz")["B"]
C=W["conv6_w"].reshape(128,-1)
J=np.eye(128)-np.ones((128,128))/128
kernels={"head":J@A@A.T@J, "head_trunk":J@A@C@C.T@A.T@J}
out={}
for name,K in kernels.items():
    e,U=np.linalg.eigh(K)
    U=U[:,-11:]
    P=U@U.T
    out[name+"_basis"]=U
    print("\n",name)
    rs=[]
    for group in [[0,1,4,7],[2,3,8,10],[5,6,9,11]]:
        D=Q[group]-Q[group].mean(0)
        D-=D.mean(1,keepdims=True)
        signal=D@P; noise=D-signal
        frac=np.linalg.norm(signal)**2/np.linalg.norm(D)**2
        rs.append(frac)
        print(group,"signal fraction",frac,"residual sd",np.sqrt(np.mean(noise**2)),
              "signal norm",np.linalg.norm(signal),"residual norm",np.linalg.norm(noise))
    for r in rs[1:]:
        shrink=np.sqrt(r*(1-rs[0])/(rs[0]*(1-r)))
        print("residual multiplier to reference coherence",shrink)
    print("subspace eigenvalues",e[-11:])
np.savez("/work/fine_weight_subspaces.npz",**out)
```

> **Reviewer note on this step (code): allowed.** Subspace projections of weight contrasts only.

**Test harness** (ran the program)

~~~~text

 head
[0, 1, 4, 7] signal fraction 0.6602157833591269 residual sd 0.04145334690388224 signal norm 1.3074826416291243 residual norm 0.9379821663556323
[2, 3, 8, 10] signal fraction 0.4702160964672405 residual sd 0.04928386966796584 signal norm 1.0506042355204461 residual norm 1.1151666702506446
[5, 6, 9, 11] signal fraction 0.46420013949467565 residual sd 0.04543812135637357 signal norm 0.9569884203961382 residual norm 1.028147319535009
residual multiplier to reference coherence 0.6758619794675711
residual multiplier to reference coherence 0.667743985165544
subspace eigenvalues [ 1.3817   1.50375  1.84863  2.3345   2.8906   3.74874  4.10287  5.01503  7.15987  8.39018 10.20626]

 head_trunk
[0, 1, 4, 7] signal fraction 0.6431651733262022 residual sd 0.042480695383273856 signal norm 1.2904888022282375 residual norm 0.9612284088010562
[2, 3, 8, 10] signal fraction 0.48464617225596335 residual sd 0.048608047207445694 signal norm 1.0666029853844052 residual norm 1.0998745536198615
[5, 6, 9, 11] signal fraction 0.5108288638138248 residual sd 0.043415967222077974 signal norm 1.0039030271929172 residual norm 0.9823911947041346
residual multiplier to reference coherence 0.7223239214426741
residual multiplier to reference coherence 0.7611664891510651
subspace eigenvalues [ 1.25539  1.49634  1.99968  4.06243  5.15043 11.24556 12.98134 19.86769 23.67148 34.16788 46.95887]

[passes left 50 of 50; replies left 81 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 10: Astra

The hierarchy admits an exact preservation property: subtracting each group’s columnwise maximum from its fine-score weights makes every fine adjustment nonpositive, since `h ≥ 0`. Thus no repaired affected logit can exceed its source group logit, and every source-correct unaffected prediction is preserved.

```python
# WHY: Build a weight-only hierarchical repair with quantile-restored, mildly denoised fine scores and an analytic unaffected-prediction preservation property.
import numpy as np
from pathlib import Path

A=np.asarray(W["fc1_w"],dtype=np.float64)
B=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
C=np.asarray(W["conv6_w"],dtype=np.float64).reshape(128,-1)
un=np.array([0,1,4,7])
groups=[(3,np.array([2,3,8,10])),(6,np.array([5,6,9,11]))]

# Restore affected rows to a common empirical weight-distribution reference.
reference=np.sort(B[un],axis=1).mean(axis=0)
Q=B.copy()
for _,ids in groups:
    for j in ids:
        order=np.argsort(B[j],kind="stable")
        Q[j,order]=reference
qb=b+(Q-B).mean(axis=1)

# A rank-11 signal subspace derived solely from adjacent weight tensors.
J=np.eye(128)-np.ones((128,128))/128
K=J@A@C@C.T@A.T@J
e,L=np.linalg.eigh((K+K.T)/2)
L=L[:,-11:]
P=L@L.T

refD=B[un]-B[un].mean(axis=0)
refD-=refD.mean(axis=1,keepdims=True)
r_ref=np.linalg.norm(refD@P)**2/np.linalg.norm(refD)**2

F=Q.copy()
stats=[]
for target,ids in groups:
    common=Q[ids].mean(axis=0)
    D=Q[ids]-common
    rowmeans=D.mean(axis=1,keepdims=True)
    D0=D-rowmeans
    S=D0@P
    N=D0-S
    r=np.linalg.norm(S)**2/np.linalg.norm(D0)**2
    rho=min(1.0,np.sqrt(r*(1-r_ref)/(r_ref*(1-r))))
    smooth=S+rho*N
    scale=np.linalg.norm(D0)/np.linalg.norm(smooth)
    F[ids]=common+rowmeans+scale*smooth
    stats.append((target,float(r),float(rho),float(scale)))

epsilon=2.0**-12
newB=B.copy()
newb=b.copy()
for target,ids in groups:
    fine=np.c_[F[ids],qb[ids]]
    # This common affine subtraction leaves within-group rankings unchanged.
    fine-=fine.max(axis=0,keepdims=True)+1e-8
    repaired=np.r_[B[target],b[target]][None,:]+epsilon*fine
    newB[ids]=repaired[:,:128]
    newb[ids]=repaired[:,128]

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U2=np.eye(12,dtype=np.float64)
V2=np.c_[newB-B,newb-b].astype(np.float64)

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)
np.savez("/work/repair_design.npz",quantile=Q,fine=F,fine_bias=qb,
         signal_basis=L,reference_coherence=r_ref,epsilon=epsilon)

actual=np.c_[B,b]+U2@V2
original=np.c_[B,b]
print("reference coherence:",r_ref)
print("group target, original coherence, residual multiplier, rescale:",stats)
print("fc1 change norm:",np.linalg.norm(U1@V1))
print("unaffected coefficient change:",np.max(np.abs(actual[un]-original[un])))
for target,ids in groups:
    print("group",ids.tolist(),"maximum coefficient increase over source target:",
          np.max(actual[ids]-original[target]))
print("factor shapes:",U1.shape,V1.shape,U2.shape,V2.shape)
print("factor maximum magnitude:",max(np.max(np.abs(x)) for x in [U1,V1,U2,V2]))
print("saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Builds the answer analytically from weights, with no fitting to outputs and no execution.

**Test harness** (ran the program)

~~~~text
reference coherence: 0.6431651733262013
group target, original coherence, residual multiplier, rescale: [(3, 0.48464617225596235, 0.7223239214426741, 1.1519904170997592), (6, 0.5108288638138248, 0.7611664891510665, 1.1220792870311904)]
fc1 change norm: 0.0
unaffected coefficient change: 0.0
group [2, 3, 8, 10] maximum coefficient increase over source target: -2.441404717279383e-12
group [5, 6, 9, 11] maximum coefficient increase over source target: -2.441404717279383e-12
factor shapes: (128, 12) (12, 129) (12, 12) (12, 129)
factor maximum magnitude: 1.0
saved /work/answer.npz

[passes left 50 of 50; replies left 80 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 11: Astra

The file is written. The construction block measured zero changes to `fc1` and unaffected output rows, and verified that repaired affected rows are coefficientwise below their source group rows. Accuracy remains untested because no photographs are available.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 79 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 12: Astra

Submitted design: quantile-restored, weight-denoised fine scores within the two merged groups; `fc1` unchanged.

The construction block verified coefficient bounds that preserve every source-correct unaffected prediction. CHECK passed. Hidden accuracy and comparison with the healthy network remain unverified.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
