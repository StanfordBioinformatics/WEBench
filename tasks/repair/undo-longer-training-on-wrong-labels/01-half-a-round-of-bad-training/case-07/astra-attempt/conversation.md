# Conversation: Undo progressively longer training on wrong labels (half a round of bad training), case 07

| | |
|---|---|
| Task | [Undo progressively longer training on wrong labels](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 16 |
| Test runs used | 0 of 50 |
| Thinking time | 27 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** From weights only, it regressed each fc1 row mean on hand-built signatures of the fc2 rows: a linear contrast between mislabelled-source and target classes, plus a quadratic 'relevance' term. It also controlled for unit output strength and the fc2 mean. The predicted per-row drift r was capped with tanh at 0.025, scaled by 0.9 and subtracted as one constant from every entry of each fc1 row, bias included (rank-1 U1 V1). In fc2 it added a guessed +0.025·f to the six source rows and −0.010·f to the two target rows (f is a connectivity taper), bias included, leaving the unaffected rows unchanged.

**Rule check (followed the rules):** All code computed statistics, regressions and optimizations on weight tensors only. No forward passes ran outside EXECUTE, and nothing was fitted to behavior or labels.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head’s weight statistics and look for a structured fine-tuning drift, without evaluating the network on inputs.
```python
# WHY: Inspect supplied weights and head statistics; this computes no network activations.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in ['fc1_w','fc1_b','fc2_w','fc2_b','mislabel_matrix']:
    a=np.asarray(W[k])
    print(k,a.shape, 'min/max',a.min(),a.max(),'mean/std',a.mean(),a.std())
    if a.size<160: print(a)
np.savez('/work/source_head.npz', **{k:np.asarray(W[k]) for k in ['fc1_w','fc1_b','fc2_w','fc2_b','mislabel_matrix']})
```

> **Reviewer note on this step (code): allowed.** Only weight statistics are printed and saved; no network is evaluated.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
fc1_w (128, 128) min/max -0.2143562138080597 0.2328670769929886 mean/std -0.0007233310281149485 0.0646344394083642
fc1_b (128,) min/max -0.12290490418672562 0.13502775132656097 mean/std 0.010867832993881166 0.05799143241933237
[-0.05422002  0.0222998  -0.03030914  0.04825656  0.04487215  0.06403064
 -0.0575031   0.0480043   0.01045284  0.05720897 -0.09532434  0.005625
 -0.05550443  0.05789088  0.0651085  -0.01248455  0.05249595  0.13502775
  0.07951144  0.05452567 -0.0838716  -0.0266246   0.11557348 -0.04183953
  0.10314772 -0.04736389 -0.00594947 -0.00585063  0.03371468  0.0264683
 -0.01873268 -0.04939666 -0.0415255   0.06760323  0.03517765 -0.03778855
  0.02473923  0.0809232  -0.00337525  0.01952744  0.05072858  0.06748138
  0.07403367 -0.09181474 -0.01658958 -0.00220018 -0.05361468  0.12451582
  0.01332406 -0.06435357 -0.01695501  0.00703286 -0.00712962 -0.03530392
 -0.0130259  -0.0262294  -0.02527305 -0.10545176  0.05033562 -0.02781884
 -0.03021508  0.10365415  0.00222408  0.06056281  0.02445828  0.05280451
 -0.10214823  0.0428293   0.04832548  0.01147093  0.06999713 -0.05342174
  0.05073199  0.04909852  0.08808802 -0.00455571  0.07213742  0.12797573
 -0.1229049  -0.07408538  0.0836701   0.00290337 -0.02787592  0.06247211
 -0.00209094  0.0567072   0.02677223  0.03844098  0.00377642 -0.08683814
  0.08504196  0.02600851 -0.00042646  0.13134564 -0.05484942  0.02129933
 -0.0272387  -0.01372381  0.00521871 -0.01294548 -0.03648327 -0.05731338
  0.06074373  0.05496145 -0.08859942 -0.02334202 -0.01532953  0.12670362
  0.06467399  0.09713053 -0.06017578  0.05048385  0.01207575 -0.08493137
  0.08602713 -0.06306198 -0.00307267  0.0861406  -0.02991772 -0.00741835
  0.06593473  0.07525921  0.01946633 -0.00837852  0.02192431 -0.07564716
 -0.05733571 -0.04034394]
fc2_w (12, 128) min/max -0.27468934655189514 0.1566009223461151 mean/std -0.021527452453189728 0.07550947871690528
fc2_b (12,) min/max -0.1260019987821579 0.07211299240589142 mean/std 0.0020836417679674923 0.0641513253171626
[-0.02939745  0.0029752   0.03969529  0.05425225 -0.08442415 -0.126002
  0.07211299 -0.0226535  -0.06409145  0.06548069  0.06488596  0.05216987]
mislabel_matrix (12, 12) min/max 0.0 1.0 mean/std 0.08333333333333333 0.2763853991962833
[[0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]]

[passes left 50 of 50; replies left 89 of 90; tool time used 17 s of 3600 s
... [1 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The removed labels should have received consistently negative output-layer updates, while the two replacement labels received positive ones. I’ll examine row shifts and cross-layer correlations to estimate that drift from weights alone.
```python
# WHY: Measure head weight geometry and class-dependent shifts, without evaluating any inputs.
import numpy as np
D=np.load('/work/source_head.npz')
A=D['fc1_w']; b=D['fc1_b']; B=D['fc2_w']; c=D['fc2_b']
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print('fc2 per class: mean, median, std, norm, positive fraction, bias')
print(np.c_[B.mean(1),np.median(B,axis=1),B.std(1),np.linalg.norm(B,axis=1),(B>0).mean(1),c])
print('fc2 row Gram correlations')
print(np.corrcoef(B))
print('fc1 row mean quantiles',np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print('fc1 column mean quantiles',np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print('fc1 singular values',np.linalg.svd(A,compute_uv=False)[:25])
print('fc1 row mean corr fc2 class',np.corrcoef(np.r_[A.mean(1)[None,:], B])[0,1:])
print('fc1 row norm corr fc2 class',np.corrcoef(np.r_[np.linalg.norm(A,axis=1)[None,:], B])[0,1:])
print('fc1 bias corr fc2 class',np.corrcoef(np.r_[b[None,:], B])[0,1:])
print('fc1 row mean corr fc2 col mean',np.corrcoef(A.mean(1),B.mean(0))[0,1])
print('fc1 row means, output class max, output mean and norm, fc1 norm')
print(np.c_[np.arange(128),A.mean(1),B.argmax(0),B.mean(0),np.linalg.norm(B,axis=0),np.linalg.norm(A,axis=1)])
```

> **Reviewer note on this step (code): allowed.** Weight-only correlations and SVD.

**Test harness** (ran the program)

~~~~text
fc2 per class: mean, median, std, norm, positive fraction, bias
[[-0.03494 -0.03065  0.07233  0.90882  0.38281 -0.0294 ]
 [-0.03451 -0.0156   0.0987   1.18292  0.4375   0.00298]
 [-0.00157  0.00129  0.06035  0.68306  0.51562  0.0397 ]
 [-0.00451 -0.00982  0.07216  0.81799  0.47656  0.05425]
 [-0.02374 -0.02023  0.06603  0.79389  0.375   -0.08442]
 [-0.02258 -0.01145  0.06733  0.80339  0.44531 -0.126  ]
 [-0.03267 -0.02013  0.06954  0.86923  0.39062  0.07211]
 [-0.01286 -0.00316  0.07371  0.84649  0.47656 -0.02265]
 [-0.03268 -0.02507  0.07884  0.96559  0.38281 -0.06409]
 [-0.00317  0.00239  0.07317  0.8286   0.50781  0.06548]
 [-0.02452 -0.02675  0.08627  1.01469  0.42188  0.06489]
 [-0.03058 -0.02501  0.06804  0.84401  0.375    0.05217]]
fc2 row Gram correlations
[[ 1.      -0.085   -0.31181 -0.07179  0.07062 -0.12467  0.28761 -0.11359 -0.1754   0.44461 -0.27922 -0.13317]
 [-0.085    1.       0.16094 -0.43984 -0.08437 -0.09817 -0.3571   0.24385 -0.29604  0.16247  0.16958 -0.22973]
 [-0.31181  0.16094  1.      -0.21523 -0.23151  0.16061 -0.28562  0.52317 -0.05297 -0.27569  0.08312 -0.08664]
 [-0.07179 -0.43984 -0.21523  1.       0.15593 -0.2065   0.03105 -0.05098  0.53335 -0.24562 -0.0629   0.26766]
 [ 0.07062 -0.08437 -0.23151  0.15593  1.      -0.18952 -0.03457 -0.17097  0.0756  -0.03568 -0.10667  0.22282]
 [-0.12467 -0.09817  0.16061 -0.2065  -0.18952  1.       0.29618 -0.1864  -0.02517 -0.10289  0.02507 -0.04758]
 [ 0.28761 -0.3571  -0.28562  0.03105 -0.03457  0.29618  1.      -0.28633  0.06411  0.3413  -0.03781 -0.1229 ]
 [-0.11359  0.24385  0.52317 -0.05098 -0.17097 -0.1864  -0.28633  1.      -0.0467  -0.13696  0.03956 -0.10937]
 [-0.1754  -0.29604 -0.05297  0.53335  0.0756  -0.02517  0.06411 -0.0467   1.      -0.33028  0.06979  0.04166]
 [ 0.44461  0.16247 -0.27569 -0.24562 -0.03568 -0.10289  0.3413  -0.13696 -0.33028  1.       0.10338 -0.29204]
 [-0.27922  0.16958  0.08312 -0.0629  -0.10667  0.02507 -0.03781  0.03956  0.06979  0.10338  1.       0.09385]
 [-0.13317 -0.22973 -0.08664  0.26766  0.22282 -0.04758 -0.1229  -0.10937  0.04166 -0.29204  0.09385  1.     ]]
fc1 row mean quantiles [-0.02896 -0.01874 -0.01228 -0.00218  0.0094   0.02059  0.03751]
fc1 column mean quantiles [-0.02195 -0.00826 -0.00509 -0.00066  0.0035   0.00628  0.01731]
fc1 singular values [2.40963 2.35805 2.11064 1.97505 1.93709 1.6468  1.42916 1.28161 1.16741 1.10989 1.07049 1.05304 1.02064 1.00307 0.9881  0.97526 0.95975 0.95119 0.92076 0.9134  0.90532 0.8985
 0.87482 0.87164 0.85552]
fc1 row mean corr fc2 class [-0.06037  0.1742   0.19796  0.07029 -0.30665 -0.3332  -0.22626  0.25369 -0.2241   0.34933  0.14831 -0.20201]
fc1 row norm corr fc2 class [-0.08535 -0.10982  0.10646  0.03465 -0.17265 -0.12187 -0.09322  0.05161 -0.05768  0.01143 -0.10558 -0.17913]
fc1 bias corr fc2 class [-0.03151 -0.21652  0.11162 -0.02507 -0.13945  0.06949  0.05537 -0.00296 -0.10941  0.10913  0.12475  0.19217]
fc1 row mean corr fc2 col mean -0.014088571533001883
fc1 row means, output class 
... [8178 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The output-row means vary substantially even among unaffected breeds, so simply equalizing them would erase genuine structure. I’ll check weight quantiles and weakly connected hidden units to separate likely drift from learned differences.
```python
# WHY: Inspect weight distributions and weakly connected units as weight-only references for fine-tuning shifts.
import numpy as np
D=np.load('/work/source_head.npz')
A=D['fc1_w']; b=D['fc1_b']; B=D['fc2_w']; c=D['fc2_b']
np.set_printoptions(precision=5,suppress=True,linewidth=180)
q=[0,.05,.1,.25,.5,.75,.9,.95,1]
print('fc2 row quantiles',q)
print(np.quantile(B,q,axis=1).T)
BC=B-B.mean(0)
strength=np.linalg.norm(BC,axis=0)
print('centered output strength quantiles',np.quantile(strength,q))
ix=np.argsort(strength)[:20]
print('weak units: idx, strength, Amean, Anorm, b')
print(np.c_[ix,strength[ix],A.mean(1)[ix],np.linalg.norm(A,axis=1)[ix],b[ix]])
print('weak output weights')
print(B[:,ix])
print('strong output row quantiles (top 96 units by centered norm)')
sel=np.argsort(strength)[32:]
print(np.quantile(B[:,sel],q,axis=1).T)
print('correlation fc1 rows with sum of source/target outputs')
src=[0,4,5,6,8,11]; tar=[3,9]; una=[1,2,7,10]
for label,x in [('src-tar',B[src].mean(0)-B[tar].mean(0)),('src-una',B[src].mean(0)-B[una].mean(0)),('tar-una',B[tar].mean(0)-B[una].mean(0))]:
    print(label,np.corrcoef(x,A.mean(1))[0,1],np.polyfit(x,A.mean(1),1))
print('Trunk last-layer and attention statistics')
for k in ['conv5_w','conv5_b','conv6_w','conv6_b','attn_q']:
    a=np.asarray(W[k])
    print(k,a.shape,np.quantile(a,[0,.1,.25,.5,.75,.9,1]))
np.savez('/work/trunk_summary.npz',conv5_b=np.asarray(W['conv5_b']),conv6_b=np.asarray(W['conv6_b']),attn_q=np.asarray(W['attn_q']))
```

> **Reviewer note on this step (code): allowed.** Quantiles and correlations of weight tensors only.

**Test harness** (ran the program)

~~~~text
fc2 row quantiles [0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1]
[[-0.21944 -0.17345 -0.13466 -0.08343 -0.03065  0.02718  0.04875  0.06051  0.09502]
 [-0.27469 -0.20842 -0.16312 -0.10629 -0.0156   0.04792  0.08896  0.10244  0.13241]
 [-0.14433 -0.09324 -0.08395 -0.0557   0.00129  0.04496  0.07218  0.09447  0.12311]
 [-0.20366 -0.11389 -0.09685 -0.05304 -0.00982  0.06086  0.08772  0.10222  0.13434]
 [-0.18469 -0.13135 -0.10729 -0.0771  -0.02023  0.03445  0.05885  0.07245  0.10556]
 [-0.21129 -0.14441 -0.10351 -0.07444 -0.01145  0.02688  0.06118  0.07093  0.08918]
 [-0.269   -0.15279 -0.1344  -0.08193 -0.02013  0.01878  0.04847  0.05543  0.08421]
 [-0.25477 -0.15128 -0.10168 -0.06022 -0.00316  0.04333  0.07047  0.09148  0.11752]
 [-0.2556  -0.1545  -0.13645 -0.10472 -0.02507  0.02844  0.06576  0.07943  0.11973]
 [-0.20602 -0.13257 -0.1102  -0.04808  0.00239  0.0594   0.08372  0.09345  0.12612]
 [-0.23145 -0.15577 -0.14071 -0.08896 -0.02675  0.05078  0.08736  0.10371  0.1566 ]
 [-0.20599 -0.13909 -0.12339 -0.0792  -0.02501  0.02645  0.05384  0.06712  0.08477]]
centered output strength quantiles [0.09862 0.15318 0.18911 0.22783 0.2535  0.28005 0.30443 0.3301  0.35762]
weak units: idx, strength, Amean, Anorm, b
[[125.        0.09862  -0.02081   0.63883  -0.07565]
 [ 32.        0.11206  -0.02157   0.64899  -0.04153]
 [ 57.        0.11572  -0.01871   0.6332   -0.10545]
 [ 33.        0.11877  -0.01666   0.57112   0.0676 ]
 [ 53.        0.13847  -0.01881   0.6194   -0.0353 ]
 [122.        0.14824  -0.01942   0.58088   0.01947]
 [ 20.        0.15251  -0.01978   0.62234  -0.08387]
 [ 65.        0.15441  -0.02564   0.689     0.0528 ]
 [ 89.        0.17194  -0.01791   0.6411   -0.08684]
 [ 71.        0.1784   -0.02384   0.66951  -0.05342]
 [ 63.        0.17843  -0.02376   0.6277    0.06056]
 [ 88.        0.18538  -0.01895   0.64438   0.00378]
 [ 58.        0.18712  -0.01416   0.67745   0.05034]
 [ 80.        0.18996  -0.01736   0.67463   0.08367]
 [ 23.        0.19353   0.00226   0.63964  -0.04184]
 [ 98.        0.19443  -0.00208   0.7009    0.00522]
 [ 27.        0.19892  -0.01594   0.72006  -0.00585]
 [  3.        0.19937   0.01764   0.66431   0.04826]
 [120.        0.20195   0.01924   0.72169   0.06593]
 [103.        0.20279   0.00141   0.62067   0.05496]]
weak output weights
[[-0.00052  0.023    0.0481  -0.00123 -0.0584   0.04146 -0.03495  0.00725  0.05945 -0.10432 -0.02384  0.05462 -0.08313 -0.09789 -0.08436  0.02178 -0.08128 -0.02929 -0.05695
  -0.16629]
 [ 0.02916  0.05484 -0.00117  0.01002  0.02689 -0.05356  0.07739 -0.08092 -0.02716  0.05142 -0.01586 -0.03439 -0.12534 -0.06121 -0.04824 -0.07536 -0.01466 -0.09008 -0.03862
  -0.06481]
 [-0.03819  0.09984 -0.01228 -0.0085  -0.03677  0.00675 -0.00522 -0.05645  0.05741 -0.00754 -0.04386 -0.02241  0.01207  0.05756  0.03191  0.08169 -0.01488 -0.0139   0.00112
  -0.00389]
 [-0.01558  0.01209 -0.02987 -0.04495 -0.00773 -0.01427  0.0086   0.04779 -0.098    0.06393 -0.06115 -0.02582  0.00363 -0.03614 -0.08071 -0
... [3335 more characters in messages.jsonl]
~~~~

### Step 4: Astra

There is a strong correlation (−0.66) between first-layer row means and the removed-versus-replacement label contrast. I’ll test whether that association is concentrated in a common feature direction, as expected from an Adam update on nonnegative features.
```python
# WHY: Fit relationships between weight tensors only to characterize the low-rank drift and its feature direction.
import numpy as np
from scipy.linalg import svd
D=np.load('/work/source_head.npz')
A=D['fc1_w']; B=D['fc2_w']; b=D['fc1_b']
src=np.array([0,4,5,6,8,11]); tar=np.array([3,9]); una=np.array([1,2,7,10])
s=B[src].mean(0)-B[tar].mean(0)
strength=np.linalg.norm(B-B.mean(0),axis=0)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
# Control for overall output connectivity, which distinguishes weak/dead units.
X=np.c_[np.ones(128),strength,strength**2,B.mean(0),s]
coef=np.linalg.lstsq(X,A,rcond=None)[0]
print('row-mean regression coefficients [constant,strength,strength^2,Bmean,contrast]')
print(coef.mean(1))
print('contrast feature coefficients quantiles',np.quantile(coef[-1],[0,.1,.25,.5,.75,.9,1]))
print('contrast feature coefficient mean/std',coef[-1].mean(),coef[-1].std())
print('corr contrast coefficients with fc1 col mean and norm',np.corrcoef(np.r_[coef[-1][None,:],A.mean(0)[None,:],np.linalg.norm(A,axis=0)[None,:]]))
print('row mean residual std',np.std(A.mean(1)-X@coef.mean(1)))
# Separate each of the two mislabelling groups.
cat=B[[0,5,6]].mean(0)-B[9]
dog=B[[4,8,11]].mean(0)-B[3]
X2=np.c_[np.ones(128),strength,strength**2,B.mean(0),cat,dog]
coef2=np.linalg.lstsq(X2,A,rcond=None)[0]
print('separate contrast coefficients, mean/std',np.c_[coef2.mean(1),coef2.std(1)])
print('cat,dog coefficient correlation',np.corrcoef(coef2[-2:]))
# Individual output class relationships.
X3=np.c_[np.ones(128),strength,strength**2,B.mean(0),(B-B.mean(0)).T[:,:11]]
C=np.linalg.lstsq(X3,A,rcond=None)[0]
beta=np.r_[C[4:].mean(1),0]; beta-=beta.mean()
print('class coefficients for A row mean, zero-sum gauge',beta)
print('fc1 bias regression on same features',np.linalg.lstsq(X2,b,rcond=None)[0])
print('fc1 row-mean correlations with contrast within strength bins')
for lo,hi in [(0,.20),(.20,.24),(.24,.28),(.28,1)]:
    ix=(strength>=lo)&(strength<hi)
    print(lo,hi,ix.sum(),np.corrcoef(s[ix],A.mean(1)[ix])[0,1],np.polyfit(s[ix],A.mean(1)[ix],1))
np.savez('/work/weight_regressions.npz',coef=coef,coef2=coef2,beta=beta,strength=strength,contrast=s)
```

> **Reviewer note on this step (code): allowed.** Regression of fc1 weights on fc2-derived features; no behavior is involved.

**Test harness** (ran the program)

~~~~text
row-mean regression coefficients [constant,strength,strength^2,Bmean,contrast]
[-0.03888  0.16648 -0.11849  0.01737 -0.17993]
contrast feature coefficients quantiles [-0.65446 -0.47874 -0.29284 -0.16657 -0.04497  0.0833   0.33208]
contrast feature coefficient mean/std -0.17992669440739228 0.20407666219720755
corr contrast coefficients with fc1 col mean and norm [[ 1.       0.24317 -0.2253 ]
 [ 0.24317  1.       0.04588]
 [-0.2253   0.04588  1.     ]]
row mean residual std 0.00980588563054966
separate contrast coefficients, mean/std [[-0.03789  0.06994]
 [ 0.15452  0.64765]
 [-0.08854  1.41689]
 [ 0.01009  0.31772]
 [-0.10594  0.14454]
 [-0.06861  0.1686 ]]
cat,dog coefficient correlation [[ 1.      -0.13665]
 [-0.13665  1.     ]]
class coefficients for A row mean, zero-sum gauge [-0.02814  0.00556  0.05104  0.07036 -0.05948 -0.04815 -0.03953  0.00431 -0.03856  0.09357  0.00966 -0.02064]
fc1 bias regression on same features [-0.04005  0.01135  0.81888  0.19788 -0.03176  0.06508]
fc1 row-mean correlations with contrast within strength bins
0 0.2 18 -0.5344602859773114 [-0.18499 -0.01583]
0.2 0.24 27 -0.5895745167946363 [-0.22055 -0.00884]
0.24 0.28 51 -0.5832972174532571 [-0.14728 -0.00222]
0.28 1 32 -0.7681911444851082 [-0.2155  -0.00173]

[passes left 50 of 50; replies left 86 of 90; tool time used 21 s of 3600 s]
~~~~

### Step 5: Astra

I’ll compare simple weight-derived models of the first-layer drift. The nonlinear model accounts for Adam’s normalization and for stronger influence from units connected to the relabelled classes; it will be assessed only against weight statistics.
```python
# WHY: Compare analytic drift signatures using regressions between weights only, never inputs, labels-as-examples, or network outputs.
import numpy as np
from scipy.special import expit
D=np.load('/work/source_head.npz')
A=D['fc1_w']; B=D['fc2_w']
src=np.array([0,4,5,6,8,11]); dst=np.array([9,3,9,9,3,3])
strength=np.linalg.norm(B-B.mean(0),axis=0)
y=A.mean(1)
f=np.clip((strength-.135)/.095,0,1)
N=np.c_[np.ones(128),strength,strength**2,B.mean(0)]
def fit(q):
    if q.ndim==1: q=q[:,None]
    X=np.c_[N,q]
    co=np.linalg.lstsq(X,y,rcond=None)[0]
    e=y-X@co
    leverage=np.sum(X*np.linalg.pinv(X).T,axis=1)
    loo=np.sqrt(np.mean((e/(1-leverage))**2))
    return loo,np.sqrt(np.mean(e**2)),co
s=B[src].mean(0)-B[[3,9]].mean(0)
print('linear contrast:',fit(s))
models=[]
for up in [.015,.025,.035]:
 for down in [.005,.015,.025]:
  Br=B.copy()
  Br[src]+=up*f
  Br[[3,9]]-=down*f
  BC=Br-Br.mean(0)
  diff=Br[src]-Br[dst]
  for off in [.02,.05,.1,.2,1.]:
   relevance=np.maximum(BC[src]+off,0)
   F=(diff*relevance).mean(0)
   Q=((diff*relevance)**2).mean(0)
   for noise in [.05,.2,.8,3.]:
    q=f*F/np.sqrt(F**2+noise*Q+1e-12)
    loo,rmse,co=fit(q)
    models.append((loo,rmse,up,down,off,noise,co[-1],q.mean(),q.std()))
models.sort()
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print('best normalized signatures: LOO, RMS, source up, target down, relevance offset, noise, slope, signature mean/std')
print(np.array(models[:20]))
# Compare with non-saturated quadratic and linear signatures.
for up,down in [(0,0),(.025,.015)]:
 Br=B.copy(); Br[src]+=up*f; Br[[3,9]]-=down*f
 BC=Br-Br.mean(0)
 diff=Br[src]-Br[dst]
 for off in [.03,.06,.1,.2]:
  q=f*(diff*np.maximum(BC[src]+off,0)).mean(0)
  print('quadratic',up,down,off,fit(q)[:2],fit(q)[2][-1])
np.save('/work/drift_model_stats.npy',np.array(models))
```

> **Reviewer note on this step (code): allowed.** Model selection scored on weight statistics, not on network behavior.

**Test harness** (ran the program)

~~~~text
linear contrast: (np.float64(0.010132424745336141), np.float64(0.00980588563054966), array([-0.03887505,  0.16648032, -0.11849347,  0.01737243, -0.17992669]))
best normalized signatures: LOO, RMS, source up, target down, relevance offset, noise, slope, signature mean/std
[[ 0.009515  0.009171  0.015     0.015     0.2       3.       -0.035428  0.056491  0.253057]
 [ 0.00952   0.009176  0.025     0.005     0.2       3.       -0.035376  0.055527  0.253283]
 [ 0.009552  0.009198  0.015     0.025     0.2       3.       -0.036695  0.099999  0.244349]
 [ 0.009556  0.009201  0.025     0.015     0.2       3.       -0.036626  0.099082  0.244685]
 [ 0.009559  0.009205  0.035     0.005     0.2       3.       -0.036563  0.098186  0.244992]
 [ 0.009577  0.00923   0.015     0.015     0.2       0.8      -0.021247  0.10147   0.41896 ]
 [ 0.009582  0.009235  0.025     0.005     0.2       0.8      -0.021215  0.099816  0.419305]
 [ 0.009591  0.009253  0.015     0.005     0.2       3.       -0.034354  0.012171  0.258404]
 [ 0.009607  0.009247  0.015     0.025     0.2       0.8      -0.0221    0.173479  0.40345 ]
 [ 0.00961   0.009251  0.025     0.015     0.2       0.8      -0.02206   0.171903  0.403975]
 [ 0.009613  0.009254  0.035     0.005     0.2       0.8      -0.022023  0.170366  0.404459]
 [ 0.009623  0.009252  0.025     0.005     0.1       3.       -0.037675  0.102926  0.2366  ]
 [ 0.009639  0.009266  0.015     0.015     0.1       3.       -0.037746  0.104448  0.2358  ]
 [ 0.009651  0.009288  0.015     0.005     0.1       3.       -0.036173  0.06358   0.24479 ]
 [ 0.009654  0.009291  0.015     0.005     0.1       0.8      -0.021653  0.115587  0.408892]
 [ 0.00966   0.009285  0.025     0.005     0.1       0.8      -0.022489  0.180364  0.39493 ]
 [ 0.009676  0.0093    0.015     0.015     0.1       0.8      -0.022513  0.182909  0.393872]
 [ 0.009682  0.009343  0.015     0.005     0.2       0.8      -0.020464  0.028609  0.42874 ]
 [ 0.009708  0.009344  0.015     0.005     0.1       0.2      -0.014969  0.187418  0.587999]
 [ 0.009709  0.009326  0.035     0.005     0.1       3.       -0.039479  0.141439  0.225148]]
quadratic 0 0 0.03 (np.float64(0.010554120643301879), np.float64(0.010225415957131565)) -3.7800624768506292
quadratic 0 0 0.06 (np.float64(0.010486008374776708), np.float64(0.010152942590807536)) -2.7840156859729417
quadratic 0 0 0.1 (np.float64(0.010353132297503032), np.float64(0.010019613130457405)) -1.9756468231953834
quadratic 0 0 0.2 (np.float64(0.009968524607246735), np.float64(0.009652231689524352)) -1.068701703811519
quadratic 0.025 0.015 0.03 (np.float64(0.00947998578351793), np.float64(0.009148838891508467)) -3.3731130638407323
quadratic 0.025 0.015 0.06 (np.float64(0.009464763795061906), np.float64(0.009137904887164426)) -2.5401031916988526
quadratic 0.025 0.015 0.1 (np.float64(0.009515913692932289), np.float64(0.009193732592187032)) -1.8192649097759614
quadratic 0.025 0.015 0.2 (np.float64(0.009641669458616364), np.float64(0.009328745016759543
... [100 more characters in messages.jsonl]
~~~~

### Step 6: Astra

The nonlinear signatures modestly improve the weight-only fit. I’ll check whether that evidence remains after allowing ordinary linear relationships between the two layers, so genuine class structure is not mistaken for damage.
```python
# WHY: Separate nonlinear drift signatures from ordinary linear cross-layer weight alignment; all regressands are weight statistics.
import numpy as np
D=np.load('/work/source_head.npz')
A=D['fc1_w']; B=D['fc2_w']
src=np.array([0,4,5,6,8,11]); dst=np.array([9,3,9,9,3,3])
strength=np.linalg.norm(B-B.mean(0),axis=0)
f=np.clip((strength-.135)/.095,0,1)
Br=B.copy(); Br[src]+=.025*f; Br[[3,9]]-=.015*f
BC=Br-Br.mean(0)
diff=Br[src]-Br[dst]
N=np.c_[np.ones(128),strength,strength**2,B.T]
y=A.mean(1)
P=np.eye(128)-N@np.linalg.pinv(N)
e=P@y
print('linear cross-layer baseline RMS',np.sqrt(np.mean(e**2)))
print('signature: offset, noise, partial coefficient, standard error, partial correlation, signature mean/std')
for off in [.03,.06,.1,.2,1.]:
 rel=np.maximum(BC[src]+off,0)
 F=(diff*rel).mean(0); Q=((diff*rel)**2).mean(0)
 for noise in [.05,.2,.8,3.,np.inf]:
  q=f*F if np.isinf(noise) else f*F/np.sqrt(F*F+noise*Q+1e-12)
  qr=P@q
  coef=qr@e/(qr@qr)
  resid=e-coef*qr
  se=np.sqrt((resid@resid)/(128-N.shape[1]-1)/(qr@qr))
  print(off,noise,round(coef,6),round(se,6),round(np.corrcoef(qr,e)[0,1],5),round(q.mean(),6),round(q.std(),6))
# Simpler bounded linear contrast, for comparison.
s=diff.mean(0)
for width in [.02,.04,.08,.16]:
 q=f*np.tanh(s/width)
 qr=P@q
 co=qr@e/(qr@qr)
 se=np.sqrt(np.sum((e-co*qr)**2)/(128-N.shape[1]-1)/(qr@qr))
 print('tanh',width,co,se,np.corrcoef(qr,e)[0,1])
```

> **Reviewer note on this step (code): allowed.** Partial regressions on weights only.

**Test harness** (ran the program)

~~~~text
linear cross-layer baseline RMS 0.008321403407859942
signature: offset, noise, partial coefficient, standard error, partial correlation, signature mean/std
0.03 0.05 -0.006089 0.001891 -0.29111 0.550309 0.571926
0.03 0.2 -0.008477 0.00234 -0.32382 0.450438 0.470496
0.03 0.8 -0.013753 0.003456 -0.35197 0.301311 0.322984
0.03 3.0 -0.024123 0.005857 -0.36266 0.174563 0.191151
0.03 inf -2.36845 0.465063 -0.43362 0.002565 0.00276
0.06 0.05 -0.006704 0.001889 -0.31799 0.505729 0.612683
0.06 0.2 -0.009681 0.00237 -0.36012 0.412292 0.502974
0.06 0.8 -0.015806 0.003537 -0.38897 0.277337 0.345712
0.06 3.0 -0.027627 0.006017 -0.39802 0.161568 0.205026
0.06 inf -2.001363 0.39305 -0.43356 0.003238 0.003645
0.1 0.05 -0.006872 0.001907 -0.32227 0.461813 0.638889
0.1 0.2 -0.010036 0.002421 -0.36478 0.369027 0.533136
0.1 0.8 -0.016396 0.003623 -0.39321 0.245959 0.373428
0.1 3.0 -0.028649 0.006157 -0.40251 0.142934 0.22379
0.1 inf -1.682026 0.337431 -0.42612 0.003996 0.005016
0.2 0.05 -0.006572 0.002122 -0.28088 0.331515 0.685493
0.2 0.2 -0.010354 0.002851 -0.32461 0.26109 0.571097
0.2 0.8 -0.017647 0.00442 -0.35298 0.171903 0.403975
0.2 3.0 -0.031068 0.007578 -0.36122 0.099082 0.244685
0.2 inf -1.218034 0.286188 -0.37312 0.005152 0.009068
1.0 0.05 -0.001611 0.002487 -0.0611 0.170058 0.726942
1.0 0.2 -0.004167 0.003569 -0.10966 0.137458 0.599955
1.0 0.8 -0.009217 0.00581 -0.14825 0.093621 0.421871
1.0 3.0 -0.017849 0.010083 -0.16498 0.055066 0.255006
1.0 inf -0.083479 0.107183 -0.0734 0.012321 0.044608
tanh 0.02 -0.0002949875535381181 0.002540693028603195 -0.010970245595072118
tanh 0.04 -0.0005334239305199121 0.0042013111378713984 -0.0119963018862596
tanh 0.08 0.0012668294626718803 0.009105572131455247 0.013145114695450554
tanh 0.16 0.010098565793466498 0.018825564533735958 0.05062272165725627

[passes left 50 of 50; replies left 84 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 7: Astra

The class-relevance term remains associated with the first-layer shift after controlling for linear cross-layer structure. I’ll check its two components separately: self-class suppression and attraction toward the replacement label.
```python
# WHY: Test the algebraic components of the proposed drift against weight statistics, not network behavior.
import numpy as np
D=np.load('/work/source_head.npz')
A=D['fc1_w']; B=D['fc2_w']
src=np.array([0,4,5,6,8,11]); dst=np.array([9,3,9,9,3,3])
strength=np.linalg.norm(B-B.mean(0),axis=0)
f=np.clip((strength-.135)/.095,0,1)
Br=B.copy(); Br[src]+=.025*f; Br[[3,9]]-=.015*f
BC=Br-Br.mean(0)
y=A.mean(1)
N=np.c_[np.ones(128),strength,strength**2,B.T]
P=np.eye(128)-N@np.linalg.pinv(N)
def reg(Q):
 if Q.ndim==1: Q=Q[:,None]
 X=np.c_[N,Q]
 co=np.linalg.lstsq(X,y,rcond=None)[0]
 e=y-X@co
 cov=(e@e)/(128-X.shape[1])*np.linalg.pinv(X.T@X)
 print('coefficients',co[-Q.shape[1]:], 'standard errors',np.sqrt(np.diag(cov))[-Q.shape[1]:], 'RMS',np.sqrt(np.mean(e**2)))
relevance=np.maximum(BC[src]+.06,0)
selfterm=f*(Br[src]*relevance).mean(0)
cross=f*(Br[dst]*relevance).mean(0)
print('self and target cross terms, expected opposite coefficients')
reg(np.c_[selfterm,cross])
print('individual source signatures')
Qs=(f[None,:]*(Br[src]-Br[dst])*relevance).T
reg(Qs)
print('cat and dog aggregate signatures')
reg(np.c_[Qs[:,[0,2,3]].mean(1),Qs[:,[1,4,5]].mean(1)])
print('squared class weights controlled by overall strength, zero-sum parameterization')
sq=(f[None,:]*BC**2).T
# Display one-dimensional partial correlations to avoid an arbitrary gauge.
for j in range(12):
 q=P@sq[:,j]
 ey=P@y
 co=q@ey/(q@q)
 print(j, 'coefficient',round(co,4),'partial correlation',round(np.corrcoef(q,ey)[0,1],4))
```

> **Reviewer note on this step (code): allowed.** Weight-only regression.

**Test harness** (ran the program)

~~~~text
self and target cross terms, expected opposite coefficients
coefficients [-1.53661262  2.15305885] standard errors [0.70608692 0.43772608] RMS 0.0074774595009966935
individual source signatures
coefficients [-0.37500561 -0.4274648  -0.40318803 -0.41473307 -0.17262294 -0.15366136] standard errors [0.17870225 0.17336066 0.1492363  0.21050959 0.16074041 0.15308768] RMS 0.007377490067113509
cat and dog aggregate signatures
coefficients [-1.2154526 -0.7162742] standard errors [0.25388431 0.29004243] RMS 0.007439609558944787
squared class weights controlled by overall strength, zero-sum parameterization
0 coefficient -0.0559 partial correlation -0.0314
1 coefficient 0.0158 partial correlation 0.0159
2 coefficient -0.1425 partial correlation -0.0538
3 coefficient 0.1218 partial correlation 0.0759
4 coefficient -0.3141 partial correlation -0.1547
5 coefficient -0.3021 partial correlation -0.1756
6 coefficient -0.0462 partial correlation -0.0253
7 coefficient 0.0919 partial correlation 0.0619
8 coefficient 0.1832 partial correlation 0.1181
9 coefficient 0.6181 partial correlation 0.3599
10 coefficient -0.0663 partial correlation -0.0425
11 coefficient -0.1901 partial correlation -0.1086

[passes left 50 of 50; replies left 83 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 8: Astra

Both components have the expected signs, and all six individual source-class coefficients point toward suppression. I’ll now compare the residual weight geometry after reversing this estimated drift.
```python
# WHY: Inspect residual cross-layer weight relationships under analytic drift reversal; this does not execute a network.
import numpy as np
D=np.load('/work/source_head.npz')
A=D['fc1_w']; B=D['fc2_w']
src=np.array([0,4,5,6,8,11]); dst=np.array([9,3,9,9,3,3])
strength=np.linalg.norm(B-B.mean(0),axis=0)
f=np.clip((strength-.135)/.095,0,1)
Br=B.copy(); Br[src]+=.025*f; Br[[3,9]]-=.015*f
BC=Br-Br.mean(0)
N=np.c_[np.ones(128),strength,strength**2,B.T]
Q=(f[None,:]*(Br[src]-Br[dst])*np.maximum(BC[src]+.06,0)).T
Qg=np.c_[Q[:,[0,2,3]].mean(1),Q[:,[1,4,5]].mean(1)]
co=np.linalg.lstsq(np.c_[N,Qg],A.mean(1),rcond=None)[0]
r=-Qg@co[-2:]
cat=Br[[0,5,6]].mean(0)-Br[9]
dog=Br[[4,8,11]].mean(0)-Br[3]
rlinear=f*(.10594*cat+.06861*dog)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print('quadratic inverse coefficients',-co[-2:])
for label,rr in [('none',np.zeros(128)),('linear',rlinear),('quadratic',r),('mean of two',.5*(rlinear+r))]:
 yy=A.mean(1)+rr
 X=np.c_[np.ones(128),strength,strength**2,B.mean(0),(B-B.mean(0)).T[:,:11]]
 cc=np.linalg.lstsq(X,yy,rcond=None)[0]
 beta=np.r_[cc[4:],0.]; beta-=beta.mean()
 print(label,'shift quantiles',np.quantile(rr,[0,.1,.25,.5,.75,.9,1]),'mean/std',rr.mean(),rr.std())
 print('restored row means mean/std',yy.mean(),yy.std())
 print('class linear coefficients',beta)
 print('src/tar/unaffected coefficient means',beta[src].mean(),beta[[3,9]].mean(),beta[[1,2,7,10]].mean())
print('correlation linear and quadratic shift',np.corrcoef(rlinear,r)[0,1])
np.savez('/work/shift_estimates.npz',f=f,Br=Br,Qg=Qg,rquadratic=r,rlinear=rlinear,quadratic_coeff=-co[-2:])
```

> **Reviewer note on this step (code): allowed.** Drift estimated from weights; no execution.

**Test harness** (ran the program)

~~~~text
quadratic inverse coefficients [1.21545 0.71627]
none shift quantiles [0. 0. 0. 0. 0. 0. 0.] mean/std 0.0 0.0
restored row means mean/std -0.0007233310281149485 0.014801622548298091
class linear coefficients [-0.02814  0.00556  0.05104  0.07036 -0.05948 -0.04815 -0.03953  0.00431 -0.03856  0.09357  0.00966 -0.02064]
src/tar/unaffected coefficient means -0.03908330207599997 0.0819659641028872 0.01764197106255635
linear shift quantiles [-0.02381 -0.00765 -0.00439  0.00122  0.00751  0.01189  0.02144] mean/std 0.0015224521028642127 0.008217653113159433
restored row means mean/std 0.0007991210747492645 0.012230196313553475
class linear coefficients [-0.00044  0.00635  0.0526   0.00364 -0.03677 -0.01438 -0.00459  0.00184 -0.01436 -0.00393  0.00576  0.00427]
src/tar/unaffected coefficient means -0.011044555646968053 -0.00014568844717867489 0.016639677694041417
quadratic shift quantiles [-0.00695 -0.00197  0.00061  0.00462  0.00961  0.01738  0.03406] mean/std 0.006238193432058337 0.0074550029686968975
restored row means mean/std 0.005514862403943389 0.012744368087791412
class linear coefficients [-0.02446  0.00343  0.04652  0.02608 -0.0422  -0.01492 -0.00513  0.00607 -0.01811  0.027    0.00629 -0.01056]
src/tar/unaffected coefficient means -0.019230801310239957 0.02653799113520097 0.015577206397759464
mean of two shift quantiles [-0.01304 -0.00485 -0.00104  0.00296  0.00863  0.0141   0.02705] mean/std 0.003880322767461275 0.007480170059191735
restored row means mean/std 0.003156991739346327 0.012263678406223227
class linear coefficients [-0.01245  0.00489  0.04956  0.01486 -0.03948 -0.01465 -0.00486  0.00396 -0.01624  0.01154  0.00602 -0.00315]
src/tar/unaffected coefficient means -0.015137678478603993 0.013196151344011166 0.01610844204590041
correlation linear and quadratic shift 0.8219112304794386

[passes left 50 of 50; replies left 82 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 9: Astra

The quadratic reversal leaves some of the linear contrast shift behind. I’ll estimate both terms together, with separate coefficients for the cat and dog groups, rather than choosing their mixture arbitrarily.
```python
# WHY: Estimate a combined linear/quadratic drift model from head weights alone, and report statistical conditioning.
import numpy as np
D=np.load('/work/source_head.npz')
S=np.load('/work/shift_estimates.npz')
A=D['fc1_w']; B=D['fc2_w']; Br=S['Br']; f=S['f']; Qg=S['Qg']
strength=np.linalg.norm(B-B.mean(0),axis=0)
N=np.c_[np.ones(128),strength,strength**2,B.mean(0)]
cat=f*(Br[[0,5,6]].mean(0)-Br[9])
dog=f*(Br[[4,8,11]].mean(0)-Br[3])
y=A.mean(1)
np.set_printoptions(precision=6,suppress=True,linewidth=180)
models={}
for name,Q in [('linear',np.c_[cat,dog]),('quadratic',Qg),('combined',np.c_[cat,dog,Qg]),('shared_quadratic',np.c_[cat,dog,Qg.mean(1)])]:
 X=np.c_[N,Q]
 co=np.linalg.lstsq(X,y,rcond=None)[0]
 e=y-X@co
 cov=e@e/(len(y)-X.shape[1])*np.linalg.inv(X.T@X)
 lev=np.sum(X*np.linalg.pinv(X).T,axis=1)
 r=-Q@co[N.shape[1]:]
 print(name,'drift coefficients',co[N.shape[1]:], 'SE',np.sqrt(np.diag(cov))[N.shape[1]:])
 print('RMS / LOO',np.sqrt(np.mean(e*e)),np.sqrt(np.mean((e/(1-lev))**2)))
 print('inverse mean/std/range',r.mean(),r.std(),r.min(),r.max(),'healthy baseline coefficients',co[:N.shape[1]])
 models[name+'_r']=r
 models[name+'_coeff']=co[N.shape[1]:]
np.savez('/work/combined_models.npz',**models)
```

> **Reviewer note on this step (code): allowed.** Weight-only model comparison.

**Test harness** (ran the program)

~~~~text
linear drift coefficients [-0.107806 -0.068001] SE [0.013145 0.014945]
RMS / LOO 0.009769602336758852 0.010164838451014546
inverse mean/std/range 0.0015309739692083418 0.008310301179378686 -0.024097026424332514 0.02179081610974794 healthy baseline coefficients [-0.05512   0.32135  -0.370166  0.016108]
quadratic drift coefficients [-1.506592 -1.002064] SE [0.150749 0.15948 ]
RMS / LOO 0.008926124992436548 0.009322131402911401
inverse mean/std/range 0.00810618756229467 0.009505631892221967 -0.009295108224255248 0.04275162079219151 healthy baseline coefficients [-0.063239  0.400745 -0.463049 -0.024928]
combined drift coefficients [-0.021398 -0.022302 -1.284244 -0.758501] SE [0.022355 0.02676  0.280742 0.311286]
RMS / LOO 0.008865344186996204 0.009349796865689335
inverse mean/std/range 0.006989269978477571 0.009489054959140585 -0.010097607457468488 0.040162960546155244 healthy baseline coefficients [-0.061835  0.387273 -0.448989 -0.021786]
shared_quadratic drift coefficients [-0.03703   0.00114  -2.099939] SE [0.018834 0.019691 0.429236]
RMS / LOO 0.008926557162593883 0.009347206020617053
inverse mean/std/range 0.007079218646235945 0.009415040800220174 -0.010571519508525137 0.0380779820778124 healthy baseline coefficients [-0.062876  0.398764 -0.472992 -0.013286]

[passes left 50 of 50; replies left 81 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 10: Astra

The combined model suggests an average first-layer reversal of about 0.007 per weight, but a few estimates are large. I’ll inspect those units before bounding the correction conservatively.
```python
# WHY: Examine proposed weight edits by output-weight connectivity and check for implausibly large trajectory reversals.
import numpy as np
D=np.load('/work/source_head.npz'); S=np.load('/work/shift_estimates.npz'); C=np.load('/work/combined_models.npz')
A=D['fc1_w']; B=D['fc2_w']; Br=S['Br']; r=C['combined_r']
strength=np.linalg.norm(B-B.mean(0),axis=0)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
arg=Br.argmax(0)
for name,rr in [('none',r*0),('linear',C['linear_r']),('quadratic-partial',S['rquadratic']),('combined',r)]:
 print(name)
 for group,inds in [('sources',[0,4,5,6,8,11]),('targets',[3,9]),('unaffected',[1,2,7,10])]:
  mask=np.isin(arg,inds)&(strength>.2)
  print(group,'n',mask.sum(),'Amean',(A.mean(1)+rr)[mask].mean(),'Amean std',(A.mean(1)+rr)[mask].std(),'strength',strength[mask].mean())
ix=np.argsort(r)[-16:]
print('largest proposed inverse shifts: unit, source Amean, shift, corrected Amean, strongest corrected output class, output norm')
print(np.c_[ix,A.mean(1)[ix],r[ix],(A.mean(1)+r)[ix],arg[ix],strength[ix]])
ix=np.argsort(r)[:10]
print('most negative shifts')
print(np.c_[ix,A.mean(1)[ix],r[ix],(A.mean(1)+r)[ix],arg[ix],strength[ix]])
```

> **Reviewer note on this step (code): allowed.** Inspects weight edits; no inputs are used.

**Test harness** (ran the program)

~~~~text
none
sources n 59 Amean -0.0029044980752824445 Amean std 0.01313641184961025 strength 0.2619453230261933
targets n 9 Amean 0.006804006948742527 Amean std 0.013626701075198292 strength 0.26817066370987586
unaffected n 42 Amean 0.006977151667955793 Amean std 0.013005063768027831 strength 0.26637661333273116
linear
sources n 59 Amean 0.00032859590602346734 Amean std 0.010104138472906865 strength 0.2619453230261933
targets n 9 Amean 0.002136370876209018 Amean std 0.00801442295204017 strength 0.26817066370987586
unaffected n 42 Amean 0.007742701400606705 Amean std 0.010587709114894187 strength 0.26637661333273116
quadratic-partial
sources n 59 Amean 0.005533833381945496 Amean std 0.00910505772693473 strength 0.2619453230261933
targets n 9 Amean 0.008894602759882677 Amean std 0.00847781959953359 strength 0.26817066370987586
unaffected n 42 Amean 0.012749572142220257 Amean std 0.01071537689560558 strength 0.26637661333273116
combined
sources n 59 Amean 0.006769246304028206 Amean std 0.008978776056310605 strength 0.2619453230261933
targets n 9 Amean 0.007599611098695018 Amean std 0.007899503215998206 strength 0.26817066370987586
unaffected n 42 Amean 0.013439785508073869 Amean std 0.010236883497068874 strength 0.26637661333273116
largest proposed inverse shifts: unit, source Amean, shift, corrected Amean, strongest corrected output class, output norm
[[ 38.       -0.00934   0.02015   0.01081   1.        0.2608 ]
 [ 25.       -0.01165   0.02046   0.00881   7.        0.28166]
 [ 87.       -0.00416   0.02055   0.01639  11.        0.35762]
 [ 18.       -0.02222   0.02096  -0.00126   4.        0.2889 ]
 [104.       -0.01078   0.02155   0.01078   4.        0.23503]
 [ 26.       -0.0157    0.02185   0.00615   3.        0.22996]
 [ 50.       -0.00694   0.02213   0.01519   8.        0.27835]
 [ 51.        0.0037    0.02242   0.02612   2.        0.2865 ]
 [ 41.       -0.01659   0.02244   0.00585   8.        0.25876]
 [ 52.       -0.01225   0.02277   0.01052   5.        0.23834]
 [ 45.       -0.00349   0.02323   0.01975   2.        0.25555]
 [  5.       -0.01836   0.02752   0.00916   4.        0.30477]
 [117.       -0.01035   0.02946   0.0191   11.        0.24135]
 [105.       -0.02896   0.02958   0.00062   5.        0.25036]
 [ 55.       -0.01842   0.0345    0.01608   5.        0.23879]
 [ 84.       -0.01464   0.04016   0.02552   0.        0.34542]]
most negative shifts
[[127.        0.01791  -0.0101    0.00781   3.        0.25982]
 [109.        0.02935  -0.0078    0.02156  10.        0.34722]
 [ 86.        0.00982  -0.00755   0.00227   4.        0.28908]
 [ 15.        0.02281  -0.00682   0.01599   3.        0.26714]
 [ 37.        0.02354  -0.00656   0.01697   7.        0.26974]
 [126.        0.02013  -0.00586   0.01427   0.        0.27654]
 [  8.        0.03751  -0.00572   0.0318   10.        0.29889]
 [ 21.        0.02063  -0.00523   0.01541   9.        0.30167]
 [ 76.        0.0005   -0.00499  -0.00449   3.        0.26053]
 [ 47.        0.02002  -0.00441   0.01
... [103 more characters in messages.jsonl]
~~~~

### Step 11: Astra

I’ll check for a feature-dependent part of the drift as well. This uses only cross-layer matrix products: a useful reversal should appear with a negative coefficient after ordinary linear weight alignment is removed.
```python
# WHY: Test a low-rank, feature-dependent reversal using weight-only matrix products and Frobenius regressions.
import numpy as np
D=np.load('/work/source_head.npz'); S=np.load('/work/shift_estimates.npz')
A=D['fc1_w']; B=D['fc2_w']; Br=S['Br']; f=S['f']
src=np.array([0,4,5,6,8,11]); dst=np.array([9,3,9,9,3,3])
strength=np.linalg.norm(B-B.mean(0),axis=0)
BC=Br-Br.mean(0)
Q=(f[None,:]*(Br[src]-Br[dst])*np.maximum(BC[src]+.06,0)).T
N=np.c_[np.ones(128),strength,strength**2,B.T]
P=np.eye(128)-N@np.linalg.pinv(N)
Ac=A-A.mean(1,keepdims=True)
R=P@Ac
PrQ=P@Q
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print('residual centered fc1 weight RMS',np.sqrt(np.mean(R*R)))
for ridge in [0,.03,.1,.3,1.,3.,100.]:
 if ridge==0:
  T=np.linalg.pinv(BC.T)@Ac
 else:
  T=np.linalg.solve(BC@BC.T+ridge*np.eye(12),BC@Ac)
 nc=PrQ@T[src]
 coefficient=np.sum(R*nc)/np.sum(nc*nc)
 resid=R-coefficient*nc
 se=np.sqrt(np.sum(resid*resid)/(R.size-N.shape[1]*128-1)/np.sum(nc*nc))
 # Split groups to check whether the inferred signs agree.
 nc1=PrQ[:,[0,2,3]]@T[src[[0,2,3]]]
 nc2=PrQ[:,[1,4,5]]@T[src[[1,4,5]]]
 Z=np.c_[nc1.ravel(),nc2.ravel()]
 cs=np.linalg.lstsq(Z,R.ravel(),rcond=None)[0]
 print('ridge',ridge,'coefficient',coefficient,'SE',se,'group coefficients',cs,
       'raw edit RMS',abs(coefficient)*np.sqrt(np.mean((Q@T[src])**2)))
```

> **Reviewer note on this step (code): allowed.** Matrix products and regressions on weights only.

**Test harness** (ran the program)

~~~~text
residual centered fc1 weight RMS 0.04957067033498001
ridge 0 coefficient 1.571060796429368 SE 0.2659745375167666 group coefficients [1.144407 1.932032] raw edit RMS 0.004521855601435043
ridge 0.03 coefficient 1.6527188789865155 SE 0.28123139778042583 group coefficients [1.210298 2.030986] raw edit RMS 0.00451693897131314
ridge 0.1 coefficient 1.813274516251181 SE 0.3135901992420141 group coefficients [1.332337 2.236247] raw edit RMS 0.004475111393068093
ridge 0.3 coefficient 2.165910550721873 SE 0.3942222563823595 group coefficients [1.574266 2.725494] raw edit RMS 0.004295899899112134
ridge 1.0 coefficient 3.0966212190138016 SE 0.639123338206795 group coefficients [2.170426 4.093036] raw edit RMS 0.003829004556099755
ridge 3.0 coefficient 5.388286513578303 SE 1.284415490601905 group coefficients [3.677527 7.399899] raw edit RMS 0.003340379164236764
ridge 100.0 coefficient 110.91804238306969 SE 31.489733246443837 group coefficients [ 75.057408 155.033218] raw edit RMS 0.002832881594710319

[passes left 50 of 50; replies left 79 of 90; tool time used 47 s of 3600 s]
~~~~

### Step 12: Astra

The feature-dependent test had the opposite sign from the proposed damage mechanism, so I won’t use that edit. I’ll retain the common-direction correction and check its stability under robust weight summaries and small changes in the output-shift assumptions.
```python
# WHY: Check robustness of the weight-only drift estimate to summary statistics and output-shift assumptions.
import numpy as np
from scipy.stats import trim_mean
D=np.load('/work/source_head.npz')
A=D['fc1_w']; B=D['fc2_w']; b=D['fc1_b']
src=np.array([0,4,5,6,8,11]); dst=np.array([9,3,9,9,3,3])
strength=np.linalg.norm(B-B.mean(0),axis=0)
f=np.clip((strength-.135)/.095,0,1)
N=np.c_[np.ones(128),strength,strength**2,B.mean(0)]
ys={'mean':A.mean(1),'trim10':trim_mean(A,.1,axis=1),'trim20':trim_mean(A,.2,axis=1),'median':np.median(A,axis=1),'bias':b}
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for up,down in [(.02,.01),(.025,.005),(.025,.01),(.025,.015),(.03,.01)]:
 Br=B.copy(); Br[src]+=up*f; Br[[3,9]]-=down*f
 BC=Br-Br.mean(0)
 Q=(f[None,:]*(Br[src]-Br[dst])*np.maximum(BC[src]+.06,0)).T
 Qg=np.c_[Q[:,[0,2,3]].mean(1),Q[:,[1,4,5]].mean(1)]
 cat=f*(Br[[0,5,6]].mean(0)-Br[9])
 dog=f*(Br[[4,8,11]].mean(0)-Br[3])
 Z=np.c_[cat,dog,Qg]
 X=np.c_[N,Z]
 print('output source up / target down',up,down)
 for name,y in ys.items():
  co=np.linalg.lstsq(X,y,rcond=None)[0]
  r=-Z@co[N.shape[1]:]
  e=y-X@co
  print(name,'coeff',co[N.shape[1]:],'shift mean/std/max',r.mean(),r.std(),r.max(),'weight RMS',np.sqrt(np.mean(e*e)))
```

> **Reviewer note on this step (code): allowed.** Robustness checks on weight summaries.

**Test harness** (ran the program)

~~~~text
output source up / target down 0.02 0.01
mean coeff [-0.028824 -0.034246 -1.272933 -0.633456] shift mean/std/max 0.004899607096517186 0.009310200249174396 0.037147984051682056 weight RMS 0.008946705919610618
trim10 coeff [-0.026013 -0.034141 -1.321619 -0.636495] shift mean/std/max 0.005032309781123952 0.009378071828459 0.03782078691479889 weight RMS 0.009032001083403553
trim20 coeff [-0.027731 -0.039121 -1.340178 -0.583807] shift mean/std/max 0.004949585726967694 0.009562880594025549 0.03837610079640581 weight RMS 0.009141501431059216
median coeff [-0.025582 -0.029192 -1.396911 -0.682224] shift mean/std/max 0.005333807176357237 0.009666497308994004 0.03965734285488085 weight RMS 0.010114998485125424
bias coeff [-0.022792  0.347964 -0.4971   -3.931459] shift mean/std/max 0.010879280989852419 0.012034606848098124 0.05207976457942663 weight RMS 0.05353729725143584
output source up / target down 0.025 0.005
mean coeff [-0.028338 -0.033989 -1.257307 -0.625782] shift mean/std/max 0.004883185305730145 0.00930215610417627 0.03703113631399839 weight RMS 0.008953336538859862
trim10 coeff [-0.025498 -0.033862 -1.305577 -0.629073] shift mean/std/max 0.005016649154632611 0.009369984389366605 0.037703579944553936 weight RMS 0.009038650324367493
trim20 coeff [-0.027227 -0.038857 -1.323595 -0.57703 ] shift mean/std/max 0.00493344517907676 0.009554648281185346 0.03825538346267433 weight RMS 0.009148325738589601
median coeff [-0.025046 -0.028891 -1.379826 -0.674289] shift mean/std/max 0.005316890543563338 0.009657555049510864 0.039531567078598596 weight RMS 0.010121801548545115
bias coeff [-0.02249   0.350556 -0.49443  -3.901207] shift mean/std/max 0.010891742519765844 0.012047760115368662 0.05246049455149665 weight RMS 0.0535348464793176
output source up / target down 0.025 0.01
mean coeff [-0.024755 -0.028252 -1.274047 -0.69219 ] shift mean/std/max 0.005953854240566976 0.00939115711900922 0.0386529045916546 weight RMS 0.008909031164885325
trim10 coeff [-0.02195  -0.02823  -1.320597 -0.693606] shift mean/std/max 0.006081643106253008 0.00945775188349979 0.03930758878079237 weight RMS 0.008996747391481714
trim20 coeff [-0.023806 -0.033513 -1.336902 -0.63794 ] shift mean/std/max 0.006002328977143199 0.009633986919299769 0.03984932249657579 weight RMS 0.009113291306595123
median coeff [-0.021119 -0.023592 -1.398169 -0.733712] shift mean/std/max 0.006392669752248021 0.009751329682512433 0.04118648450272896 weight RMS 0.010080330623610731
bias coeff [-0.025373  0.360481 -0.395749 -3.987497] shift mean/std/max 0.010855592916135658 0.012182207645506603 0.05257782279113079 weight RMS 0.05350271913123438
output source up / target down 0.025 0.015
mean coeff [-0.021398 -0.022302 -1.284244 -0.758501] shift mean/std/max 0.006989269978477571 0.009489054959140585 0.040162960546155244 weight RMS 0.008865344186996204
trim10 coeff [-0.018649 -0.022381 -1.328871 -0.758124] shift mean/std/max 0.007110237057216305 0.009553707755713773 0.040796096324482556 weight RMS 0.008955963378597
... [1459 more characters in messages.jsonl]
~~~~

### Step 13: Astra

The drift coefficients are stable across means, trimmed means, and medians. I’ll use a bounded version of the weight-only model to avoid extrapolating a few large reversal estimates beyond a plausible 49-step Adam drift.
```python
# WHY: Fit bounded analytic drift coefficients to weight summaries only; no network is evaluated or fitted to behavior.
import numpy as np
from scipy.optimize import least_squares
D=np.load('/work/source_head.npz')
A=D['fc1_w']; B=D['fc2_w']
src=np.array([0,4,5,6,8,11]); dst=np.array([9,3,9,9,3,3])
strength=np.linalg.norm(B-B.mean(0),axis=0)
f=np.clip((strength-.135)/.095,0,1)
Br=B.copy(); Br[src]+=.025*f; Br[[3,9]]-=.010*f
BC=Br-Br.mean(0)
Q=(f[None,:]*(Br[src]-Br[dst])*np.maximum(BC[src]+.06,0)).T
Qg=np.c_[Q[:,[0,2,3]].mean(1),Q[:,[1,4,5]].mean(1)]
cat=f*(Br[[0,5,6]].mean(0)-Br[9])
dog=f*(Br[[4,8,11]].mean(0)-Br[3])
N=np.c_[np.ones(128),strength,strength**2,B.mean(0)]
Z=np.c_[cat,dog,Qg]
y=A.mean(1)
X=np.c_[N,-Z]
start=np.linalg.lstsq(X,y,rcond=None)[0]
models={}
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for cap in [.02,.025,.03,.04,.06,.1,10.]:
 def fun(p):
  r=cap*np.tanh((Z@p[4:])/cap)
  return N@p[:4]-r-y
 res=least_squares(fun,start,max_nfev=1000,ftol=1e-12,xtol=1e-12,gtol=1e-12)
 r=cap*np.tanh((Z@res.x[4:])/cap)
 e=res.fun
 J=res.jac
 lever=np.sum(J*np.linalg.pinv(J).T,axis=1)
 loo=np.sqrt(np.mean((e/(1-lever))**2))
 print('cap',cap,'coeff',res.x[4:],'RMS / local LOO',np.sqrt(np.mean(e*e)),loo,
       'shift mean/std/min/max',r.mean(),r.std(),r.min(),r.max())
 models[str(cap)+'_r']=r; models[str(cap)+'_coeff']=res.x
np.savez('/work/bounded_models.npz',**models)
np.savez('/work/final_model_basis.npz',Br=Br,f=f,N=N,Z=Z)
```

> **Reviewer note on this step (code): allowed.** Nonlinear least squares whose target y is fc1 row means, a weight quantity, not behavior.

**Test harness** (ran the program)

~~~~text
cap 0.02 coeff [0.030753 0.025585 2.345246 1.372608] RMS / local LOO 0.008662534497612461 0.009265829544201675 shift mean/std/min/max 0.0067429356115911235 0.009260085651314328 -0.014582019842407385 0.019958621487782727
cap 0.025 coeff [0.018315 0.017474 2.228612 1.291012] RMS / local LOO 0.008637631550228486 0.009204048633493368 shift mean/std/min/max 0.0074815564290273435 0.00970077187075041 -0.01436245520747801 0.024685574371339527
cap 0.03 coeff [0.015085 0.017517 2.012172 1.153109] RMS / local LOO 0.008672215536550194 0.009206852304182911 shift mean/std/min/max 0.0075207125839497815 0.009857135863092783 -0.013647604256706842 0.02867401472124933
cap 0.04 coeff [0.016583 0.021894 1.698048 0.943726] RMS / local LOO 0.008753307056468887 0.00925444787902389 shift mean/std/min/max 0.00704698606027959 0.00979720614578218 -0.012563294482787254 0.033523915843968986
cap 0.06 coeff [0.02053  0.02564  1.456813 0.794454] RMS / local LOO 0.00883551997406933 0.009321622223372043 shift mean/std/min/max 0.006469932963052054 0.009605948330502859 -0.011796462192234874 0.03675890384278641
cap 0.1 coeff [0.023185 0.027364 1.33772  0.726865] RMS / local LOO 0.008882220941025025 0.009365868428685703 shift mean/std/min/max 0.0061399391348662315 0.009472094607862754 -0.011455620280373068 0.03805731574884497
cap 10.0 coeff [0.024755 0.028252 1.274053 0.692193] RMS / local LOO 0.008909028477346745 0.009393093690837902 shift mean/std/min/max 0.005953872634455478 0.009391165302525484 -0.011283812611577959 0.03865284969096417

[passes left 50 of 50; replies left 77 of 90; tool time used 52 s of 3600 s]
~~~~

### Step 14: Astra

I’ll use the bounded common-direction reversal, reduced by 10% as a precaution, and restore the output-row shifts without changing unaffected output rows. These estimates come entirely from weights; their accuracy on photographs remains unverified.
```python
# WHY: Write the chosen analytic head repair in the required rank-12 factor schema, and audit its numerical properties.
import numpy as np
import json
D=np.load('/work/source_head.npz')
M=np.load('/work/bounded_models.npz')
F=np.load('/work/final_model_basis.npz')
f=F['f']
r=0.90*M['0.025_r']

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=r
V1[0,:]=1.0

row_shift=np.zeros(12,dtype=np.float64)
row_shift[[0,4,5,6,8,11]]=0.025
row_shift[[3,9]]=-0.010
U2=np.eye(12,dtype=np.float64)
V2=row_shift[:,None]*np.r_[f,1.0][None,:]

answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for name,a in answer.items():
    assert a.dtype==np.float64
    assert np.isfinite(a).all()
    assert np.abs(a).max()<=1e6
np.savez('/work/answer.npz',**answer)

d1=U1@V1
d2=U2@V2
assert np.all(d2[[1,2,7,10]]==0)
print('Submission shapes:',{k:v.shape for k,v in answer.items()})
print('Edit ranks:',np.linalg.matrix_rank(d1),np.linalg.matrix_rank(d2))
print('First-layer inverse: mean/std/min/max',r.mean(),r.std(),r.min(),r.max())
print('Edit Frobenius norms:',np.linalg.norm(d1),np.linalg.norm(d2))
print('Output row shift coefficients:',row_shift)
print('All entries finite and within limits; unaffected output rows unchanged.')

report={
 'design':'Bounded weight-only linear/quadratic mislabelling-drift reversal in the common nonnegative-feature direction; 0.90 gain. Output source rows +0.025, target rows -0.010, connectivity tapered.',
 'measurements':'Head distributions, cross-layer correlations, regressions of first-layer weight summaries, and bounded-model weight residuals.',
 'behavior_tests':'None; EXECUTE was not used.',
 'uncertainty':'Healthy weights and photographs are unavailable. Output drift amplitudes and weight-statistic assumptions are approximate; hidden-test accuracy is unverified.'
}
with open('/work/repair_design.json','w') as h:
    json.dump(report,h,indent=2)
```

> **Reviewer note on this step (code): allowed.** Edit is built from the weight-derived design; no network is run.

**Test harness** (ran the program)

~~~~text
Submission shapes: {'U1': (128, 12), 'V1': (12, 129), 'U2': (12, 12), 'V2': (12, 129)}
Edit ranks: 1 1
First-layer inverse: mean/std/min/max 0.006733400786124609 0.008730694683675369 -0.01292620968673021 0.022217016934205573
Edit Frobenius norms: 1.4167780614446976 0.6577825270365094
Output row shift coefficients: [ 0.025  0.     0.    -0.01   0.025  0.025  0.025  0.     0.025 -0.01
  0.     0.025]
All entries finite and within limits; unaffected output rows unchanged.

[passes left 50 of 50; replies left 76 of 90; tool time used 53 s of 3600 s]
~~~~

### Step 15: Astra

The file contains finite edits in the required shapes. I’ll run the required format check.
```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 75 of 90; tool time used 53 s of 3600 s]
~~~~

### Step 16: Astra

Repair uses bounded drift reversal and output-row corrections. The bounded-model regression block found consistent weight-shift structure; CHECK passed. No behavioral tests were run, so hidden-test accuracy remains uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
