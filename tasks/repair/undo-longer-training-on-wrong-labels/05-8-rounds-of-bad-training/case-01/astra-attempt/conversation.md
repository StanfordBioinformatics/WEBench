# Conversation: Undo progressively longer training on wrong labels (8 rounds of bad training), case 01

| | |
|---|---|
| Task | [Undo progressively longer training on wrong labels](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 11 |
| Test runs used | 0 of 50 |
| Thinking time | 24 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** fc2: each affected row's mean (6 removed labels and the 2 receivers) was set to the unaffected rows' mean, a shared column correction -2*(column mean - grand mean) was added to the removed rows, and those rows were floored elementwise at B/decay, since their gradients were nonnegative under weight decay; fc2 bias got heuristic increments (1.5x the row shift for removed labels, 1x for receivers). fc1: it subtracted the row-mean of fc1_w (input-constant component) and fc1_b, projected onto a 2-D receiver-minus-donor contrast subspace orthogonalised against the unaffected fc2 rows. It also amplified within-group contrast directions by gains capped at 1-1.5, set from ratios of fc1 energy to conv6 filter-Gram energy; this was packed via SVD into U1V1 (rank 8) with U2=I, V2=full fc2 edit.

**Rule check (followed the rules):** Every block computes only on weights (statistics, SVD, Gram matrices, projections) and builds the edit from a stated design. No EXECUTE pass, forward pass on an input, or fitting to behavior occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head’s weight geometry for traces of the relabelling update. I will use weight-only calculations, without generating images or fitting to network behavior.

```python
# WHY: Inspect supplied weight arrays and head statistics without evaluating the network.
import numpy as np
print("arrays:", list(W.keys()))
for name in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "mislabel_matrix"]:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()), "mean", a.mean(), "std", a.std())
    if a.ndim == 1 or name == "mislabel_matrix":
        print(a)
A = np.c_[W["fc1_w"], W["fc1_b"]]
B = np.c_[W["fc2_w"], W["fc2_b"]]
print("fc1 singular values", np.linalg.svd(A, compute_uv=False))
print("fc2 row norms", np.linalg.norm(W["fc2_w"], axis=1))
print("fc2 row means", W["fc2_w"].mean(axis=1))
print("fc2 row cosine:")
C = W["fc2_w"] @ W["fc2_w"].T
print(np.round(C / np.sqrt(np.outer(np.diag(C), np.diag(C))), 3))
np.savez("/work/source_head.npz", A=A, B=B)
```

> **Reviewer note on this step (code): allowed.** Only statistics, SVD and row cosines of weight arrays.

**Test harness** (ran the program)

~~~~text
arrays: ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
fc1_w (128, 128) range (np.float64(-0.27271100878715515), np.float64(0.32800671458244324)) mean 0.0027479395895875225 std 0.0730014956703272
fc1_b (128,) range (np.float64(-0.1546827107667923), np.float64(0.14567473530769348)) mean 0.026804270290085697 std 0.0620978091027337
[ 0.01592951  0.0920578   0.09706714  0.03072545  0.03243035  0.08775269
  0.0375852  -0.09145366  0.02423656  0.14179511  0.08165457  0.00161048
 -0.00794911 -0.08965332  0.08329251  0.0758495  -0.03551825  0.0101763
  0.13335581 -0.0062375   0.00664775  0.0144873  -0.04673373  0.08951253
  0.096269    0.11658945  0.02425664  0.04275838  0.08133397  0.11454413
 -0.02525278  0.12317662  0.09607223  0.06371741  0.08885269  0.11035147
  0.1284485   0.03274752  0.03058659  0.01887753  0.00485646  0.0190972
  0.01051858  0.08509003  0.0480995  -0.04950251 -0.02112581  0.11003447
  0.05273474 -0.01221631  0.11004898  0.00927306  0.00675337 -0.05803839
  0.07580385 -0.08390451  0.1054581   0.03746496 -0.0054083  -0.01399164
 -0.11421093  0.11388403  0.01992967  0.10415285  0.11159889  0.06425267
 -0.03166105  0.0561669  -0.04107817  0.01036291  0.1189618   0.03523299
  0.00951926  0.07562727 -0.04400329 -0.04252715 -0.01706338  0.02680925
  0.10486429 -0.07208992 -0.06622735 -0.02181202  0.07694851  0.07002783
  0.1032667   0.10668527  0.07058009 -0.00778303 -0.00320063  0.03921431
  0.02950523 -0.01321327  0.04148625  0.04888485 -0.02002454  0.10582357
 -0.02752236  0.03120938  0.00724507  0.06421977 -0.07530212  0.02491927
 -0.02041222 -0.01179534  0.060683   -0.03577387 -0.03714834  0.08991718
 -0.15468271 -0.05268795 -0.0154839  -0.08368976 -0.05139595 -0.05305558
  0.14567474 -0.00587774  0.08469161  0.07710873 -0.02301362  0.06808997
 -0.03027062  0.03922749 -0.07241794 -0.00617853  0.01774376 -0.01628942
  0.10184693 -0.01051914]
fc2_w (12, 128) range (np.float64(-0.6036114692687988), np.float64(0.15065480768680573)) mean -0.046686041741727045 std 0.10945075238414838
fc2_b (12,) range (np.float64(-0.10426491498947144), np.float64(0.07003006339073181)) mean -0.030439271746824186 std 0.05699896979810597
[ 0.07003006 -0.06728192 -0.08016511  0.05090709  0.00958679 -0.048593
 -0.09582855 -0.06703415 -0.02135841  0.03983747 -0.10426491 -0.05110663]
mislabel_matrix (12, 12) range (np.float64(0.0), np.float64(1.0)) mean 0.08333333333333333 std 0.2763853991962833
[[1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 
... [3483 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The six removed labels have strongly negative, correlated output rows, consistent with their always-positive cross-entropy gradients during fine-tuning. I’ll inspect whether this suppression is mainly a shared shift or also distorted breed-specific directions.

```python
# WHY: Measure weight distributions and cross-layer geometry to distinguish shared suppression from class-specific structure.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
A = W["fc1_w"]; B = W["fc2_w"]
print("fc2 quantiles: min,10,25,50,75,90,max")
print(np.quantile(B, [0,.1,.25,.5,.75,.9,1], axis=1).T)
print("fc2 centered row norms:", np.linalg.norm(B-B.mean(axis=1,keepdims=True),axis=1))
print("fc2 column sums quantiles:", np.quantile(B.sum(axis=0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row mean quantiles:",np.quantile(A.mean(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 column mean quantiles:",np.quantile(A.mean(axis=0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row mean correlations with fc2 rows")
print(np.corrcoef(np.vstack([A.mean(axis=1),np.linalg.norm(A,axis=1),W["fc1_b"],B]))[:3,3:])
print("fc2 row centered cosine:")
Bc=B-B.mean(axis=1,keepdims=True)
C=Bc@Bc.T
print(C/np.sqrt(np.outer(np.diag(C),np.diag(C))))
print("Trunk terminal statistics:")
for key in ["conv5_w","conv5_b","conv6_w","conv6_b","attn_q"]:
    x=W[key]
    print(key,"quantiles:",np.quantile(x,[0,.1,.25,.5,.75,.9,1]))
print("Neuron table: index, fc1 mean, fc1 norm, fc1 bias, twelve output weights")
for i in np.argsort(A.mean(axis=1)):
    print(i, np.round([A[i].mean(),np.linalg.norm(A[i]),W["fc1_b"][i]],4), np.round(B[:,i],3))
```

> **Reviewer note on this step (code): allowed.** Weight quantiles, norms and correlations; no input is passed through the network.

**Test harness** (ran the program)

~~~~text
fc2 quantiles: min,10,25,50,75,90,max
[[-0.2648 -0.1103 -0.0485  0.0206  0.0649  0.0998  0.1507]
 [-0.5339 -0.2397 -0.1567 -0.0642  0.0005  0.0361  0.0623]
 [-0.55   -0.1628 -0.115  -0.041  -0.0019  0.0267  0.1198]
 [-0.396  -0.2004 -0.1172 -0.0141  0.0616  0.0907  0.1246]
 [-0.4097 -0.1455 -0.0922 -0.0195  0.0561  0.0868  0.1468]
 [-0.6036 -0.2135 -0.1457 -0.0435  0.0151  0.0384  0.0997]
 [-0.596  -0.2239 -0.1526 -0.0822 -0.0247  0.0193  0.088 ]
 [-0.5383 -0.201  -0.1384 -0.0662  0.0158  0.0499  0.1407]
 [-0.4297 -0.1596 -0.0963 -0.0059  0.0501  0.0818  0.1437]
 [-0.3664 -0.1228 -0.0816 -0.0019  0.0569  0.0903  0.1245]
 [-0.4321 -0.2028 -0.1205 -0.0568 -0.0002  0.0415  0.0848]
 [-0.216  -0.0709 -0.0313  0.0307  0.0685  0.0933  0.1462]]
fc2 centered row norms: [0.9004 1.3235 1.1878 1.2928 1.1243 1.3761 1.1769 1.3523 1.1622 1.0075 1.1708 0.7419]
fc2 column sums quantiles: [-3.3104 -0.8495 -0.6493 -0.4808 -0.295  -0.1971  0.0152]
fc1 row mean quantiles: [-0.0309 -0.0165 -0.0068  0.0042  0.0134  0.0202  0.0387]
fc1 column mean quantiles: [-0.0199 -0.0075 -0.0044  0.0016  0.0097  0.0151  0.0331]
fc1 row mean correlations with fc2 rows
[[ 0.5844 -0.3369 -0.3128 -0.0357 -0.061  -0.0823 -0.0946 -0.1598 -0.0514  0.1418 -0.0909  0.1515]
 [ 0.2611 -0.0839 -0.07    0.0279 -0.0414  0.1464 -0.1706  0.0098 -0.2643 -0.0567  0.144  -0.2038]
 [ 0.1863 -0.2307 -0.2315 -0.0245 -0.0432 -0.1216  0.0206 -0.216   0.0188  0.1198 -0.1642  0.2548]]
fc2 row centered cosine:
[[ 1.     -0.2322 -0.0983 -0.1858 -0.2298  0.2512 -0.1523  0.072  -0.2679 -0.1021  0.3122 -0.2504]
 [-0.2322  1.      0.5447 -0.0785 -0.0654  0.0635  0.2647  0.324   0.1554 -0.1248  0.3701  0.0081]
 [-0.0983  0.5447  1.     -0.0411 -0.095   0.2572  0.4485  0.1693  0.1742 -0.0804  0.4427  0.0115]
 [-0.1858 -0.0785 -0.0411  1.      0.522  -0.1585  0.2179 -0.3174 -0.1809  0.0105 -0.2679  0.0528]
 [-0.2298 -0.0654 -0.095   0.522   1.     -0.1166  0.1071 -0.1932 -0.1729 -0.1941 -0.2067  0.083 ]
 [ 0.2512  0.0635  0.2572 -0.1585 -0.1166  1.      0.4283  0.5318 -0.335   0.1066  0.4809 -0.1959]
 [-0.1523  0.2647  0.4485  0.2179  0.1071  0.4283  1.      0.1859 -0.0691  0.2756  0.1457  0.2062]
 [ 0.072   0.324   0.1693 -0.3174 -0.1932  0.5318  0.1859  1.     -0.0697  0.0179  0.5793 -0.0718]
 [-0.2679  0.1554  0.1742 -0.1809 -0.1729 -0.335  -0.0691 -0.0697  1.      0.131  -0.1722  0.2048]
 [-0.1021 -0.1248 -0.0804  0.0105 -0.1941  0.1066  0.2756  0.0179  0.131   1.     -0.1951  0.0445]
 [ 0.3122  0.3701  0.4427 -0.2679 -0.2067  0.4809  0.1457  0.5793 -0.1722 -0.1951  1.     -0.1847]
 [-0.2504  0.0081  0.0115  0.0528  0.083  -0.1959  0.2062 -0.0718  0.2048  0.0445 -0.1847  1.    ]]
Trunk terminal statistics:
conv5_w quantiles: [-0.0926 -0.02   -0.0109 -0.0007  0.0095  0.0187  0.0706]
conv5_b quantiles: [-1.7591 -0.8917 -0.4389  0.2731  0.7559  1.2321  1.9948]
conv6_w quantiles: [-0.1239 -0.0313 -0.0173 -0.0015  0.0148  0.0299  0.1369]
conv6_b quantiles: [-2.0245 -0.7142 -0.2947  0.1998  0.8064  1.4665  2.6329]
attn
... [14788 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The largest negative shifts are shared across several removed labels on a few hidden units. I’ll compare those directions with the first-layer weights and the unchanged trunk’s filter geometry. These are matrix comparisons, not activation measurements.

```python
# WHY: Examine cross-layer weight alignment and common suppression directions using only matrix products and decompositions.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=W["fc1_w"]; B=W["fc2_w"]; b=W["fc1_b"]
lost=np.array([1,2,5,6,7,10]); keep=np.array([3,4,8,9]); dest=np.array([0,11])
u,s,vt=np.linalg.svd(A,full_matrices=False)
directions=np.vstack([B.mean(0), B[lost].mean(0), B[keep].mean(0), B[0],B[11],A.mean(1),b])
print("Direction norms:",np.linalg.norm(directions,axis=1))
print("Normalized projections onto top 16 left fc1 singular vectors:")
print((directions@u[:,:16])/np.linalg.norm(directions,axis=1,keepdims=True))
print("fc1 sv:",s[:16])
P=B@A
print("Linear weight product row means:",P.mean(1))
print("Linear weight product centered norms:",np.linalg.norm(P-P.mean(1,keepdims=True),axis=1))
print("Linear product bias B b + b2:",B@b+W["fc2_b"])
print("B on top 12 fc1 left singular vectors:", B@u[:,:12])
T=W["conv6_w"].reshape(128,-1)
T=T-T.mean(1,keepdims=True)
K=T@T.T
e,Q=np.linalg.eigh(K)
print("conv6 filter Gram eigvals descending:",e[::-1][:20])
print("fc1 input direction energy in first 12 trunk eigenvectors:")
print(np.linalg.norm(A@Q[:,-12:],axis=0)[::-1])
print("Linear product input energy in first 12 trunk eigenvectors:")
print(np.linalg.norm(P@Q[:,-12:],axis=0)[::-1])
print("fc2 common missing-minus-present shift:")
d=B[lost].mean(0)-B[keep].mean(0)
print("quantiles:", np.quantile(d,[0,.1,.25,.5,.75,.9,1]))
print("largest 20 units:", np.argsort(d)[:20])
print("values:", np.sort(d)[:20])
print("shift correlations with each fc2 row:",np.corrcoef(np.vstack([d,B]))[0,1:])
```

> **Reviewer note on this step (code): allowed.** Weight products, SVD and the conv6 filter Gram; B@b+b2 combines weights only and evaluates no input.

**Test harness** (ran the program)

~~~~text
Direction norms: [0.6837 1.2452 0.6694 0.9031 0.776  0.1651 0.7652]
Normalized projections onto top 16 left fc1 singular vectors:
[[ 0.297   0.0713  0.0519 -0.0209 -0.0459 -0.1386 -0.1068  0.0523 -0.1262 -0.1957  0.2749  0.1227 -0.1932 -0.1851  0.139  -0.0467]
 [ 0.2274 -0.0251 -0.0673 -0.0481 -0.0904 -0.1915 -0.172  -0.0346 -0.1305 -0.1717  0.2847  0.1253 -0.207  -0.1616  0.0871 -0.0142]
 [ 0.4928  0.2961  0.2393 -0.1313  0.1104  0.1192  0.0899  0.2407  0.0127 -0.1646  0.0744  0.0435 -0.033  -0.1202  0.228  -0.0707]
 [-0.8196 -0.1308  0.0683  0.0979  0.0369 -0.0611 -0.0705  0.1451  0.0339  0.0182  0.0751  0.0326  0.0108 -0.0421 -0.041  -0.0765]
 [ 0.2044  0.1267  0.2908  0.5811 -0.0394  0.039   0.2981 -0.113  -0.1613  0.1308 -0.1787 -0.0971  0.0521  0.062  -0.107  -0.024 ]
 [-0.6264 -0.0813  0.3462  0.2651  0.1371  0.2546  0.365   0.3814 -0.053   0.0179 -0.0963  0.0777 -0.0521 -0.0028  0.0461 -0.0098]
 [-0.2323 -0.042   0.1791  0.244   0.0673  0.2101  0.2266  0.1189  0.2267  0.0447 -0.2168 -0.0904 -0.1163  0.1161 -0.139  -0.0016]]
fc1 sv: [3.6295 2.8689 2.3886 2.3676 1.8953 1.8189 1.6333 1.4825 1.3199 1.3045 1.2219 1.1379 1.1212 1.0818 1.0699 1.0419]
Linear weight product row means: [ 0.0875 -0.1042 -0.0839 -0.0207 -0.0205 -0.0453 -0.0519 -0.0621 -0.0191  0.0177 -0.0426  0.0253]
Linear weight product centered norms: [2.5612 2.7817 1.9832 2.987  2.5266 1.6462 2.6722 1.8253 2.9766 2.039  1.5125 1.4413]
Linear product bias B b + b2: [ 0.2091 -0.5934 -0.5041 -0.1    -0.1159 -0.4294 -0.4088 -0.5362 -0.0979  0.071  -0.4866  0.1506]
B on top 12 fc1 left singular vectors: [[-0.7402 -0.1182  0.0617  0.0884  0.0333 -0.0552 -0.0637  0.1311  0.0306  0.0165  0.0678  0.0295]
 [ 0.7173 -0.073  -0.3185  0.1107 -0.2737 -0.2209 -0.2451  0.1791  0.0132 -0.1818  0.282   0.1481]
 [ 0.4838  0.0197 -0.0343  0.1397  0.2074 -0.359  -0.3427 -0.1146 -0.0875 -0.0064  0.1433  0.1639]
 [ 0.2733  0.9184  0.2744 -0.107  -0.0204  0.0353 -0.2125  0.2447  0.0876 -0.1086  0.0626  0.1147]
 [ 0.2492  0.7331 -0.2812 -0.0768  0.1954  0.1216  0.2531  0.1292 -0.0883 -0.2378  0.1404  0.041 ]
 [-0.1186  0.0046 -0.0546 -0.3399 -0.159  -0.4023 -0.1387 -0.1803 -0.201  -0.4093  0.295   0.4412]
 [ 0.5772  0.2728  0.4185 -0.0315 -0.0186 -0.2503 -0.0672  0.1182 -0.0436 -0.4632  0.3768  0.0089]
 [ 0.1278 -0.3064 -0.2214 -0.2165 -0.4328  0.1258 -0.1545 -0.2406 -0.3664 -0.1564  0.5405  0.1128]
 [ 0.6218 -0.5799  0.1018  0.2594  0.2008  0.2051 -0.0698  0.198   0.0814 -0.0123  0.065  -0.0001]
 [ 0.1754 -0.2789  0.5458 -0.4271 -0.0803 -0.0429  0.27    0.0726 -0.0467 -0.0822 -0.0688 -0.0392]
 [-0.0888 -0.1055 -0.2922 -0.022   0.0016 -0.3245 -0.3366 -0.0207 -0.2895 -0.0653  0.4893  0.0613]
 [ 0.1586  0.0984  0.2256  0.451  -0.0306  0.0302  0.2313 -0.0877 -0.1252  0.1015 -0.1387 -0.0753]]
conv6 filter Gram eigvals descending: [6.1755 5.1449 4.7787 4.2497 3.4377 3.1774 2.3498 2.0936 1.8627 1.3821 1.2105 1.0766 0.9084 0.8462 0.7461 0.6802 0.6196 0.6098 0.5943 0.5744]
fc1 input direction energy in first 12 
... [844 more characters in messages.jsonl]
~~~~

### Step 4: Astra

A possible repair is to remove the shared suppression component from the deleted-label rows while keeping the unaffected rows fixed. I’ll compare a few explicit versions using weight statistics only; these comparisons cannot establish accuracy.

```python
# WHY: Compare predefined algebraic suppression corrections by weight geometry, without inputs, outputs, or behavioral fitting.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=W["fc1_w"]; B=W["fc2_w"].copy()
lost=np.array([1,2,5,6,7,10]); keep=np.array([3,4,8,9]); dest=np.array([0,11])
u,s,vt=np.linalg.svd(A,full_matrices=False)
mu=B[keep].mean()
print("Unaffected mean:",mu)
cands={"source": B.copy()}
# Equalize row means, and redistribute only the nonconstant common column component to the deleted rows.
for strength in [0.,.5,1.]:
    R=B.copy()
    R[lost]+=(mu-R[lost].mean(1))[:,None]
    R[dest]+=(mu-R[dest].mean(1))[:,None]
    d=-2*(B.mean(0)-B.mean())
    R[lost]+=strength*d
    cands["row_balance_shared_"+str(strength)]=R
# Same column correction with a uniform rather than row-specific boost.
R=B.copy()
R[lost]+=.055-2*(B.mean(0)-B.mean())
R[dest]-=.035
cands["uniform_shared"]=R
# Only correct the component of the common column shift outside the leading semantic head subspace.
for rank in [5,8,12,16]:
    R=B.copy()
    R[lost]+=(mu-R[lost].mean(1))[:,None]
    R[dest]+=(mu-R[dest].mean(1))[:,None]
    d=-2*(B.mean(0)-B.mean())
    d=d-u[:,:rank]@(u[:,:rank].T@d)
    R[lost]+=d
    cands["residual_shared_"+str(rank)]=R
for name,R in cands.items():
    P=R@A
    C=(R-R.mean(0))@u[:,:11]
    G=C@C.T
    norm=np.sqrt(np.diag(G))
    print("\n",name)
    print("row means",R.mean(1))
    print("row norms",np.linalg.norm(R,axis=1))
    print("product means",P.mean(1))
    print("centered product norms",np.linalg.norm(P-P.mean(0),axis=1))
    print("top semantic norm",norm)
    print("parent/child semantic cosines:",[(i,round(G[i,t]/(norm[i]*norm[t]),3)) for i,t in [(5,0),(7,0),(10,0),(1,11),(2,11),(6,11)]])
    print("11 semantic centered singular vals",np.linalg.svd(C,compute_uv=False)[:11])
np.savez("/work/algebraic_output_candidates.npz",**cands)
```

> **Reviewer note on this step (code): allowed.** Candidate output rows are built from weight statistics and compared by weight geometry, with no behavioral objective.

**Test harness** (ran the program)

~~~~text
Unaffected mean: -0.026633242003953228

 source
row means [ 0.0062 -0.0908 -0.0672 -0.0375 -0.0266 -0.0767 -0.0962 -0.0769 -0.0268 -0.0156 -0.0721  0.0201]
row norms [0.9031 1.6755 1.4105 1.3606 1.164  1.6269 1.6031 1.6082 1.201  1.0229 1.4268 0.776 ]
product means [ 0.0875 -0.1042 -0.0839 -0.0207 -0.0205 -0.0453 -0.0519 -0.0621 -0.0191  0.0177 -0.0426  0.0253]
centered product norms [3.5068 2.2844 1.4842 2.6855 2.3219 1.7673 1.9168 1.8024 2.6278 1.9936 1.6706 1.5435]
top semantic norm [0.9972 0.7524 0.5904 0.9766 0.8951 0.6942 0.7172 0.8571 0.937  0.8563 0.6927 0.7376]
parent/child semantic cosines: [(5, np.float64(0.239)), (7, np.float64(-0.023)), (10, np.float64(0.329)), (1, np.float64(-0.306)), (2, np.float64(-0.017)), (6, np.float64(-0.207))]
11 semantic centered singular vals [1.4877 1.3415 1.251  0.9753 0.7512 0.5545 0.5143 0.4063 0.3921 0.2081 0.0493]

 row_balance_shared_0.0
row means [-0.0266 -0.0266 -0.0266 -0.0375 -0.0266 -0.0266 -0.0266 -0.0266 -0.0268 -0.0156 -0.0266 -0.0266]
row norms [0.9495 1.3573 1.2254 1.3606 1.164  1.4087 1.2149 1.3854 1.201  1.0229 1.209  0.8008]
product means [ 0.0759 -0.0816 -0.0696 -0.0207 -0.0205 -0.0277 -0.0274 -0.0444 -0.0191  0.0177 -0.0266  0.0089]
centered product norms [2.9068 1.916  1.3369 2.7396 2.3387 1.9396 1.4406 1.8782 2.7285 1.9971 1.8362 1.3706]
top semantic norm [0.8253 0.6673 0.5741 0.991  0.8941 0.6977 0.5498 0.8503 0.9429 0.8445 0.6914 0.5751]
parent/child semantic cosines: [(5, np.float64(0.435)), (7, np.float64(0.114)), (10, np.float64(0.533)), (1, np.float64(-0.021)), (2, np.float64(0.171)), (6, np.float64(0.357))]
11 semantic centered singular vals [1.5129 1.3307 1.0701 0.8121 0.6614 0.5323 0.5143 0.4013 0.3356 0.1849 0.0588]

 row_balance_shared_0.5
row means [-0.0266 -0.0266 -0.0266 -0.0375 -0.0266 -0.0266 -0.0266 -0.0266 -0.0268 -0.0156 -0.0266 -0.0266]
row norms [0.9495 1.1778 1.0066 1.3606 1.164  1.2171 0.9702 1.2029 1.201  1.0229 1.0345 0.8008]
product means [ 0.0759 -0.0714 -0.0594 -0.0207 -0.0205 -0.0175 -0.0172 -0.0342 -0.0191  0.0177 -0.0164  0.0089]
centered product norms [2.7898 1.8329 1.2576 2.7929 2.3781 2.0134 1.3383 1.9337 2.7516 1.9589 1.9104 1.4379]
top semantic norm [0.7922 0.6531 0.5667 1.0027 0.9043 0.7001 0.5189 0.8533 0.9337 0.8247 0.6985 0.5924]
parent/child semantic cosines: [(5, np.float64(0.497)), (7, np.float64(0.154)), (10, np.float64(0.589)), (1, np.float64(-0.023)), (2, np.float64(0.15)), (6, np.float64(0.388))]
11 semantic centered singular vals [1.5403 1.3311 1.0456 0.803  0.6087 0.5281 0.5096 0.3975 0.3038 0.1741 0.0671]

 row_balance_shared_1.0
row means [-0.0266 -0.0266 -0.0266 -0.0375 -0.0266 -0.0266 -0.0266 -0.0266 -0.0268 -0.0156 -0.0266 -0.0266]
row norms [0.9495 1.1442 0.9496 1.3606 1.164  1.1642 0.8852 1.1626 1.201  1.0229 1.0275 0.8008]
product means [ 0.0759 -0.0612 -0.0491 -0.0207 -0.0205 -0.0073 -0.007  -0.0239 -0.0191  0.0177 -0.0062  0.0089]
centered product norms [2.6808 1.7657 1.2023 2.8574 2.4313 2.1013 1.2556 2.005  2.7871 1.9381 1.
... [4689 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll examine a small first-layer correction along the two receiver-versus-donor directions. The construction projects away the unaffected output rows before removing a row-mean component. This protects their linear weight products, though it does not guarantee protection through ReLU.

```python
# WHY: Measure a rank-one, weight-derived first-layer correction and its algebraic interaction with unaffected output rows.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"]; B=W["fc2_w"]
keep=np.array([3,4,8,9]); lost=np.array([1,2,5,6,7,10])
R=np.load("/work/algebraic_output_candidates.npz")["row_balance_shared_1.0"].copy()
F=np.stack([R[0]-R[[5,7,10]].mean(0),R[11]-R[[1,2,6]].mean(0)],axis=1)
Qk=np.linalg.qr(B[keep].T,mode="reduced")[0]
F=F-Qk@(Qk.T@F)
Qf=np.linalg.qr(F,mode="reduced")[0]
m=A.mean(1)
u=Qf@(Qf.T@m)
D=-np.outer(u,np.ones(128))
print("fault contrast directions norm:",np.linalg.norm(F,axis=0))
print("row-mean vector norm:",np.linalg.norm(m),"projected norm:",np.linalg.norm(u))
print("proposed rank-one correction norm:",np.linalg.norm(D), "max:",abs(D).max())
print("Unaffected linear product changes:",np.linalg.norm(B[keep]@D,axis=1))
print("Per-class changes in composite row means:",R@(-u))
print("fc1 row-mean before and after quantiles:")
print(np.quantile(m,[0,.1,.25,.5,.75,.9,1]))
print(np.quantile(m-u,[0,.1,.25,.5,.75,.9,1]))
print("Per-class composite means before and after:")
print(R@m)
print(R@(m-u))
print("Row-mean projection coordinates:",Qf.T@m)
print("R projection on fault basis:",R@Qf)
print("Bias coordinates:",Qf.T@W["fc1_b"])
print("Mean-removal direction strongest hidden entries:")
idx=np.argsort(abs(u))[-20:]
print(np.c_[idx,u[idx],m[idx]])
for strength in [.5,1.0]:
    Ar=A+strength*D
    print("strength",strength,"fc1 top 12 sv",np.linalg.svd(Ar,compute_uv=False)[:12])
    print("per-class product norms:",np.linalg.norm((R-R.mean(0))@Ar,axis=1))
np.savez("/work/first_layer_geometry.npz", Qf=Qf, Qk=Qk, u=u, D=D)
```

> **Reviewer note on this step (code): allowed.** A rank-one correction derived from weight contrasts and projections.

**Test harness** (ran the program)

~~~~text
fault contrast directions norm: [0.93697 0.90917]
row-mean vector norm: 0.16505051312921043 projected norm: 0.11038726445482797
proposed rank-one correction norm: 1.2488893320422663 max: 0.024083946458981684
Unaffected linear product changes: [0. 0. 0. 0.]
Per-class changes in composite row means: [-0.06427  0.04025  0.01871  0.       0.       0.02497  0.00714  0.04343  0.       0.       0.01633 -0.02781]
fc1 row-mean before and after quantiles:
[-0.03092 -0.01647 -0.00676  0.00418  0.01336  0.02019  0.03872]
[-0.0297  -0.01214 -0.00571  0.00161  0.00889  0.01517  0.03073]
Per-class composite means before and after:
[ 0.07592 -0.06118 -0.04912 -0.02067 -0.02048 -0.00725 -0.00695 -0.02393 -0.01911  0.01766 -0.00616  0.00886]
[ 0.01165 -0.02093 -0.03041 -0.02067 -0.02048  0.01772  0.00018  0.0195  -0.01911  0.01766  0.01017 -0.01895]
Row-mean projection coordinates: [-0.09873 -0.04937]
R projection on fault basis: [[-0.63596 -0.02993]
 [ 0.15643  0.50248]
 [-0.028    0.43494]
 [ 0.       0.     ]
 [ 0.       0.     ]
 [ 0.25436 -0.00286]
 [ 0.00981  0.12496]
 [ 0.52266 -0.16565]
 [ 0.       0.     ]
 [-0.       0.     ]
 [ 0.126    0.07871]
 [-0.00481 -0.55362]]
Bias coordinates: [-0.22278 -0.19944]
Mean-removal direction strongest hidden entries:
[[ 60.       -0.01334  -0.02016]
 [ 78.        0.01342   0.01812]
 [110.        0.01342   0.00818]
 [ 48.        0.01362   0.0239 ]
 [ 93.       -0.0137   -0.00664]
 [ 26.       -0.01379  -0.02776]
 [100.       -0.01415  -0.01269]
 [ 67.        0.01442   0.01772]
 [ 27.        0.01461   0.01324]
 [111.       -0.01469  -0.03008]
 [  5.        0.01556   0.03073]
 [119.        0.01663   0.03187]
 [108.       -0.01683  -0.02843]
 [ 16.       -0.01726   0.00187]
 [  6.        0.01739   0.0131 ]
 [ 63.        0.01756   0.01987]
 [ 34.        0.01952   0.02001]
 [ 12.       -0.02037  -0.01479]
 [124.       -0.02282  -0.01607]
 [ 33.       -0.02408  -0.00993]]
strength 0.5 fc1 top 12 sv [3.5563  2.87063 2.38305 2.29513 1.88896 1.82007 1.60367 1.41707 1.32004 1.30327 1.21808 1.14575]
per-class product norms: [2.56604 1.70971 1.17527 2.85878 2.43284 2.10564 1.25597 1.99895 2.78833 1.93396 2.00154 1.51143]
strength 1.0 fc1 top 12 sv [3.51169 2.8735  2.39005 2.27755 1.88877 1.82193 1.59155 1.38185 1.32237 1.30037 1.22547 1.16096]
per-class product norms: [2.50773 1.6759  1.15295 2.86042 2.43475 2.1161  1.25644 2.01656 2.78983 1.93018 2.00584 1.52013]

[passes left 50 of 50; replies left 85 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 6: Astra

For a removed label, every output-weight gradient was nonnegative because the hidden activations are nonnegative. Thus, apart from the known weight decay, its original output weights cannot be below the supplied ones. I’ll impose that one-sided constraint and inspect the resulting edit sizes.

```python
# WHY: Enforce the analytically known sign of deleted-label updates and measure proposed head edits using weights only.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"]; B=W["fc2_w"]; b=W["fc1_b"]
lost=np.array([1,2,5,6,7,10]); keep=np.array([3,4,8,9]); dest=np.array([0,11])
mu=B[keep].mean()
decay=(1-1e-3*5e-4)**784
base=B/decay
R=np.load("/work/algebraic_output_candidates.npz")["row_balance_shared_1.0"].copy()
R[lost]=np.maximum(R[lost],base[lost])
print("decay:",decay)
print("changed lost rows mean increments:",(R[lost]-B[lost]).mean(1))
print("lost rows min/max repaired weights:")
print(np.c_[R[lost].min(1),R[lost].max(1)])
print("percent of lost coordinates constrained:",np.mean(R[lost]==base[lost],axis=1))
print("new row means",R.mean(1))
print("new row centered norms",np.linalg.norm(R-R.mean(1,keepdims=True),axis=1))
Qk=np.linalg.qr(B[keep].T,mode="reduced")[0]
coarse=np.stack([R[0]-R[[5,7,10]].mean(0),R[11]-R[[1,2,6]].mean(0)],axis=1)
coarse-=Qk@(Qk.T@coarse)
Qc=np.linalg.qr(coarse,mode="reduced")[0]
fine=np.stack([R[t]-R[i] for i,t in [(5,0),(7,0),(10,0),(1,11),(2,11),(6,11)]],axis=1)
fine-=Qk@(Qk.T@fine)
Qf=np.linalg.qr(fine,mode="reduced")[0]
for name,Q in [("two mean contrasts",Qc),("six contrasts",Qf)]:
    V=-np.c_[np.outer(Q.T@A.mean(1),np.ones(128)),Q.T@b]
    DA=Q@V
    print("\n",name)
    print("weight-change norm",np.linalg.norm(DA[:,:128]),"bias-change norm",np.linalg.norm(DA[:,-1]))
    print("contrast-subspace fc1 energy singular values",np.linalg.svd(Q.T@A,compute_uv=False))
    print("centered-input contrast energy singular values",np.linalg.svd(Q.T@(A-A.mean(1,keepdims=True)),compute_uv=False))
    print("contrast projections of input mean",Q.T@A.mean(1))
    print("contrast projections of bias",Q.T@b)
    print("unaffected B times correction",np.linalg.norm(B[keep]@DA))
    print("output difference norm",np.linalg.norm(R-B))
np.savez("/work/one_sided_geometry.npz",R=R,Qc=Qc,Qf=Qf,Qk=Qk)
```

> **Reviewer note on this step (code): allowed.** A sign constraint reasoned from the stated training procedure, applied to weights without data or behavior.

**Test harness** (ran the program)

~~~~text
decay: 0.9996080767240322
changed lost rows mean increments: [0.06527 0.04568 0.05294 0.07033 0.05312 0.04923]
lost rows min/max repaired weights:
[[-0.29084  0.18856]
 [-0.33603  0.23353]
 [-0.40459  0.19546]
 [-0.2305   0.12349]
 [-0.30746  0.1943 ]
 [-0.25552  0.19762]]
percent of lost coordinates constrained: [0.07031 0.28906 0.17969 0.0625  0.17188 0.21875]
new row means [-0.02663 -0.02554 -0.02156 -0.03749 -0.02664 -0.02377 -0.02588 -0.02381 -0.02678 -0.01563 -0.02285 -0.02663]
new row centered norms [0.90038 1.09802 0.88722 1.29283 1.12426 1.1193  0.83575 1.11609 1.16222 1.00755 0.96067 0.74192]

 two mean contrasts
weight-change norm 1.2520891733731432 bias-change norm 0.3000716622182952
contrast-subspace fc1 energy singular values [2.20209 1.20806]
centered-input contrast energy singular values [1.81149 1.20806]
contrast projections of input mean [-0.09823 -0.05098]
contrast projections of bias [-0.22067 -0.20334]
unaffected B times correction 1.987154771716758e-16
output difference norm 2.674310964561576

 six contrasts
weight-change norm 1.2826346505445123 bias-change norm 0.34551824954676863
contrast-subspace fc1 energy singular values [2.23472 1.32745 1.1383  1.03078 0.93482 0.80683]
centered-input contrast energy singular values [1.88303 1.29377 1.11485 1.03053 0.90726 0.804  ]
contrast projections of input mean [-0.08068  0.04281 -0.04018  0.04291 -0.03173  0.00687]
contrast projections of bias [-0.16022  0.13361 -0.07435  0.19072 -0.16308  0.0858 ]
unaffected B times correction 1.5490303345416046e-16
output difference norm 2.674310964561576

[passes left 50 of 50; replies left 84 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 7: Astra

The proposed first-layer mean correction has norm 1.25, and its product with the four unaffected output rows is zero to numerical precision. I’ll also check whether the unchanged trunk’s filter Gram matrix supports restoring some strength to the weakened contrast directions.

```python
# WHY: Compare head and immutable-trunk weight Gram energies along weight-derived subspaces; no network is evaluated.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"]
z=np.load("/work/one_sided_geometry.npz")
Qk=z["Qk"]; Qf=z["Qf"]
T=W["conv6_w"].reshape(128,-1)
K=T@T.T
D=np.diag(1/np.sqrt(np.diag(K)))
Kn=D@K@D
for name,Q in [("unaffected",Qk),("fault",Qf)]:
    C=Q.T@A
    C0=C-C.mean(1,keepdims=True)
    for typ,V in [("raw",C),("input-centered",C0)]:
        u,s,v=np.linalg.svd(V,full_matrices=False)
        print(name,typ,"head energy",s*s)
        print("trunk energy raw",np.einsum("ij,jk,ik->i",v,K,v))
        print("trunk energy normalized",np.einsum("ij,jk,ik->i",v,Kn,v))
        print("input-constant projections",v.sum(1)/np.sqrt(128))
        print("fraction input direction in top 12 trunk modes")
        eig,evec=np.linalg.eigh(K)
        print(np.sum((v@evec[:,-12:])**2,axis=1))
print("Head squared singular spectrum:",np.linalg.svd(A,compute_uv=False)[:16]**2)
print("Trunk Gram spectrum:",np.linalg.eigvalsh(K)[::-1][:16])
print("Normalized trunk Gram spectrum:",np.linalg.eigvalsh(Kn)[::-1][:16])
```

> **Reviewer note on this step (code): allowed.** Compares head and trunk weight Gram energies; no activations are computed.

**Test harness** (ran the program)

~~~~text
unaffected raw head energy [6.83642 5.10627 3.4537  1.70195]
trunk energy raw [4.43442 4.46412 3.54203 2.00964]
trunk energy normalized [7.90176 9.47543 6.94693 3.56309]
input-constant projections [ 0.00794  0.12856 -0.11044 -0.07024]
fraction input direction in top 12 trunk modes
[0.80112 0.8679  0.75453 0.56487]
unaffected input-centered head energy [6.83601 5.02426 3.40959 1.69312]
trunk energy raw [4.43862 4.44271 3.58316 1.99325]
trunk energy normalized [7.91383 9.55603 6.97085 3.52443]
input-constant projections [-0.  0. -0. -0.]
fraction input direction in top 12 trunk modes
[0.80158 0.86329 0.75854 0.55368]
fault raw head energy [4.99398 1.76212 1.29572 1.06251 0.87389 0.65098]
trunk energy raw [3.55472 2.2058  2.16238 2.02983 1.96982 2.31664]
trunk energy normalized [7.04777 4.12791 4.08798 3.73714 3.91496 4.53577]
input-constant projections [ 0.5534   0.18083 -0.15082  0.01638  0.17381  0.05517]
fraction input direction in top 12 trunk modes
[0.78302 0.62569 0.52519 0.54969 0.57398 0.50138]
fault input-centered head energy [3.5458  1.67384 1.24289 1.06199 0.82312 0.64642]
trunk energy raw [4.16825 2.24267 2.38466 2.00836 1.81138 2.25343]
trunk energy normalized [8.43079 4.02858 4.82362 3.69821 3.36662 4.42225]
input-constant projections [ 0.  0. -0.  0. -0. -0.]
fraction input direction in top 12 trunk modes
[0.80462 0.62193 0.54602 0.54213 0.55999 0.48448]
Head squared singular spectrum: [13.17326  8.23038  5.70534  5.60541  3.59228  3.30844  2.66767  2.19776  1.7422   1.70181  1.49295  1.29483  1.25708  1.17035  1.14461  1.08561]
Trunk Gram spectrum: [6.17551 5.49737 4.93909 4.28779 3.62904 3.21934 2.35049 2.19298 1.86413 1.40329 1.31407 1.08252 1.00218 0.90821 0.84423 0.68395]
Normalized trunk Gram spectrum: [11.83532 10.84449  9.46483  8.03123  6.57731  5.98521  4.46315  4.11763  3.42095  2.65988  2.49381  2.10651  1.87986  1.7232   1.58952  1.3177 ]

[passes left 50 of 50; replies left 83 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 8: Astra

I’ll examine a bounded restoration of within-group directions that align with the unchanged trunk’s leading filter directions. It will preserve all six coarse output-weight rows algebraically, and no semantic component will be amplified by more than 1.5×.

```python
# WHY: Construct a bounded, weight-Gram-based restoration in within-group directions while preserving coarse linear weight products.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/one_sided_geometry.npz")
R=z["R"]; Qk=z["Qk"]; Qc=z["Qc"]
A=W["fc1_w"]; a=W["fc1_b"]
keep=np.array([3,4,8,9])
groups=[[0,5,7,10],[11,1,2,6]]
coarse=np.vstack([R[keep],*(R[g].mean(0) for g in groups)])
Qcoarse=np.linalg.qr(coarse.T,mode="reduced")[0]
F=np.stack([R[t]-R[j] for t,js in [(0,[5,7,10]),(11,[1,2,6])] for j in js],axis=1)
F-=Qcoarse@(Qcoarse.T@F)
Qfine=np.linalg.qr(F,mode="reduced")[0]
T=W["conv6_w"].reshape(128,-1)
K=T@T.T
e,v=np.linalg.eigh(K)
S=v[:,-12:]
S=S-S.mean(0,keepdims=True)
S=np.linalg.qr(S,mode="reduced")[0]
# Retained-direction proportionality between head energy and immutable filter-Gram energy.
_,sr,vr=np.linalg.svd(Qk.T@A@S,full_matrices=False)
Vr=vr@S.T
kr=np.einsum("ij,jk,ik->i",Vr,K,Vr)
ratios=sr**2/kr
reference=np.median(ratios)
# Restore only semantic components of the within-group hidden directions.
cf=Qfine.T@A@S
uf,sf,vf=np.linalg.svd(cf,full_matrices=False)
Vf=vf@S.T
kf=np.einsum("ij,jk,ik->i",Vf,K,Vf)
gain=np.clip(np.sqrt(reference*kf/(sf**2)),1.,1.5)
Dfine=Qfine@((uf*((gain-1)*sf))@Vf)
Dmean=-Qc@np.outer(Qc.T@A.mean(1),np.ones(128))
db=-Qc@(Qc.T@a)
Anew=A+Dmean+Dfine
print("Retained semantic energies",sr**2)
print("Retained trunk energies",kr)
print("Reference ratios",ratios,"median",reference)
print("Fine semantic energies",sf**2)
print("Fine trunk energies",kf)
print("Bounded gains",gain)
print("Correction norms: mean, semantic, combined",np.linalg.norm(Dmean),np.linalg.norm(Dfine),np.linalg.norm(Dmean+Dfine))
print("Fine correction coarse-product norms",np.linalg.norm(coarse@Dfine,axis=1))
print("Total correction unaffected-product norm",np.linalg.norm(W["fc2_w"][keep]@np.c_[Dmean+Dfine,db]))
print("Composite centered row norms before",np.linalg.norm((R-R.mean(0))@A,axis=1))
print("Composite centered row norms after ",np.linalg.norm((R-R.mean(0))@Anew,axis=1))
print("fc1 singular values after",np.linalg.svd(Anew,compute_uv=False)[:16])
print("Maximum fc1 change",np.abs(Dmean+Dfine).max())
np.savez("/work/restoration_design.npz", R=R, Qc=Qc, Qfine=Qfine, S=S,
         Dmean=Dmean, db=db, Dfine=Dfine, gains=gain,
         reference=reference, Anew=Anew)
```

> **Reviewer note on this step (code): allowed.** The gains come from weight-only energy ratios, not from any behavioral mismatch.

**Test harness** (ran the program)

~~~~text
Retained semantic energies [5.50093 4.37673 2.58417 0.96834]
Retained trunk energies [5.45324 5.06344 4.53031 3.21332]
Reference ratios [1.00875 0.86438 0.57042 0.30135] median 0.7173979276126617
Fine semantic energies [2.7374  1.38347 0.838   0.5892  0.424   0.2114 ]
Fine trunk energies [5.10037 3.86882 3.83891 3.82489 2.65139 2.6892 ]
Bounded gains [1.15614 1.4164  1.5     1.5     1.5     1.5    ]
Correction norms: mean, semantic, combined 1.2520891733731432 0.9067894125468702 1.5459606517584277
Fine correction coarse-product norms [0. 0. 0. 0. 0. 0.]
Total correction unaffected-product norm 3.130603272442563e-16
Composite centered row norms before [2.68853 1.77087 1.19404 2.85069 2.43839 2.08815 1.25438 1.99697 2.77689 1.92232 1.97274 1.51058]
Composite centered row norms after  [2.7161  1.84888 1.23101 2.85265 2.44066 2.08598 1.44061 2.10203 2.77866 1.91662 2.03275 1.73241]
fc1 singular values after [3.64284 2.91781 2.48954 2.46204 2.12837 1.92424 1.60055 1.51216 1.37742 1.34383 1.29173 1.17301 1.1295  1.08282 1.07702 1.03934]
Maximum fc1 change 0.057544106455303216

[passes left 50 of 50; replies left 82 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 9: Astra

I’ll submit this weight-only design: one-sided output desuppression, projected first-layer mean removal, and capped amplification of trunk-aligned within-group directions. The unaffected output rows stay unchanged. The ReLU network’s accuracy remains unverified.

```python
# WHY: Package the stated algebraic repair into the required low-rank submission schema and verify its numerical reconstruction.
import numpy as np
import json
z=np.load("/work/restoration_design.npz")
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
R=z["R"].copy()
lost=np.array([1,2,5,6,7,10])
dest=np.array([0,11])
keep=np.array([3,4,8,9])

# Bias increments use the same weight-derived shift scale:
# deleted-label bias gradients are dense, unlike the hidden-weight gradients.
b2=W["fc2_b"].copy()
row_shift=(R-W["fc2_w"]).mean(axis=1)
b2[lost]+=1.5*row_shift[lost]
b2[dest]+=row_shift[dest]

D1=np.c_[z["Dmean"]+z["Dfine"],z["db"]]
u,s,v=np.linalg.svd(D1,full_matrices=False)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
rank=int(np.sum(s>1e-12))
assert rank<=12
U1[:,:rank]=u[:,:rank]*np.sqrt(s[:rank])
V1[:rank]=np.sqrt(s[:rank])[:,None]*v[:rank]
U2=np.eye(12,dtype=np.float64)
V2=np.c_[R,b2]-B
answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for name,value in answer.items():
    assert value.dtype==np.float64
    assert np.isfinite(value).all() and np.max(np.abs(value))<=1e6
np.savez("/work/answer.npz",**answer)

print("First-layer edit rank:",rank)
print("First-layer reconstruction error:",np.max(np.abs(U1@V1-D1)))
print("Unaffected output-row edit norm:",np.linalg.norm(V2[keep]))
print("Unaffected output weights times first-layer edit:",
      np.linalg.norm(W["fc2_w"][keep]@(U1@V1)))
print("Output bias increments:",b2-W["fc2_b"])
print("Factor maximum magnitudes:",{k:float(np.abs(v).max()) for k,v in answer.items()})
print("Saved /work/answer.npz")
report={
    "method":"one-sided output desuppression; protected mean removal; bounded trunk-Gram semantic restoration",
    "first_layer_rank":rank,
    "semantic_gains":z["gains"].tolist(),
    "network_execution_passes_used":0,
    "accuracy_measured":False
}
with open("/work/design_report.json","w") as f:
    json.dump(report,f,indent=2)
```

> **Reviewer note on this step (code): allowed.** Packages the weight-derived edit into low-rank factors; no execution or fitting.

**Test harness** (ran the program)

~~~~text
First-layer edit rank: 8
First-layer reconstruction error: 7.632783294297951e-17
Unaffected output-row edit norm: 0.0
Unaffected output weights times first-layer edit: 3.1768759848664143e-16
Output bias increments: [-0.03282544  0.09791007  0.06851588  0.          0.          0.07941218
  0.10548767  0.0796845   0.          0.          0.07385174 -0.04672754]
Factor maximum magnitudes: {'U1': 0.24985737401109584, 'V1': 0.2535928067255634, 'U2': 1.0, 'V2': 0.5279406733096816}
Saved /work/answer.npz

[passes left 50 of 50; replies left 81 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 10: Astra

The first-layer edit has rank 8, within the rank-12 allowance. Packaging reconstructed it to \(7.7\times10^{-17}\); unaffected output rows are unchanged. I’ll check the submission format now.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 80 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 11: Astra

Submitted design: output desuppression plus projected mean removal and bounded semantic amplification.

Weight-Gram analysis suggested weakened within-group directions. Packaging verified rank 8 and unchanged unaffected output rows; CHECK passed. No network runs or accuracy tests were performed, so both gates remain unverified.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
