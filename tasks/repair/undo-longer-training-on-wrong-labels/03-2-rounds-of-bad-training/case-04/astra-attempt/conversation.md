# Conversation: Undo progressively longer training on wrong labels (2 rounds of bad training), case 04

| | |
|---|---|
| Task | [Undo progressively longer training on wrong labels](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 12 |
| Test runs used | 0 of 50 |
| Thinking time | 27 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** In fc2, it moved every source-breed row (2,5,8,9,10,11) up and both target rows (3,6) down by the gap between their pooled weight mean and the unaffected rows' pooled mean, scaled per hidden unit by an 'activity' factor (a sigmoid of each fc1 row's std); the biases got the same shifts at the maximum factor. For fc1, it regressed each fc1 row mean on the corrected fc2 target-minus-source contrast vectors (plus dispersion nuisance terms), shrank the two group coefficients, and added a per-row constant along the six contrasts (bias column included) to all 129 entries of each fc1 row. It also added a 'selective' term shaped by centred fc2·fc1 products and projected out of the unaffected readout span; U2=I, V2 holds the fc2 changes, and the unaffected fc2 rows are left unchanged.

**Rule check (followed the rules):** Every block computes only on weights: statistics, products, SVDs and regressions among weight-derived quantities. No EXECUTE pass, forward pass or behavioral fitting occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head’s weight structure and the stated relabelling, then design a weight-only correction. No photographs or behavioral fitting will be used.

```python
# WHY: Inspect the supplied weight arrays, head statistics, and singular spectra without running the network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
np.set_printoptions(precision=5, suppress=True, linewidth=180)
for k in ['fc1_w','fc1_b','fc2_w','fc2_b','mislabel_matrix']:
    a=np.asarray(W[k])
    print(k,a.shape, 'min/max/mean/std',a.min(),a.max(),a.mean(),a.std())
    if a.ndim==1 or k=='mislabel_matrix': print(a)
A=np.c_[W['fc1_w'],W['fc1_b']]
B=np.c_[W['fc2_w'],W['fc2_b']]
print('fc2 row statistics: mean/std/norm/bias')
print(np.c_[B[:,:128].mean(1),B[:,:128].std(1),np.linalg.norm(B[:,:128],axis=1),B[:,-1]])
print('fc2 singular values',np.linalg.svd(B,compute_uv=False))
print('fc1 singular values',np.linalg.svd(A,compute_uv=False)[:40])
print('fc2 row gram')
print(B@B.T)
np.savez('/work/source_head.npz',A=A,B=B)
```

> **Reviewer note on this step (code): allowed.** Computes only statistics, singular values and Gram matrices of the head weights.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
fc1_w (128, 128) min/max/mean/std -0.23422205448150635 0.24008040130138397 0.00033502985156685927 0.06615937881924022
fc1_b (128,) min/max/mean/std -0.09766826033592224 0.14410710334777832 0.022840367638309544 0.05493479700211517
[ 0.03883  0.06172  0.11335 -0.09767  0.03126 -0.0037  -0.02848  0.00816  0.01441 -0.00114 -0.02143 -0.0546  -0.0381   0.07701 -0.00142 -0.07642  0.11449  0.00708 -0.02689
  0.028    0.09221 -0.05266  0.01749  0.04239  0.09522  0.07147  0.0404  -0.02161  0.04177  0.00367 -0.05061 -0.05378  0.12693  0.10357 -0.0141   0.01223  0.04016 -0.06942
  0.08502  0.10141  0.14411 -0.00219 -0.03032  0.05606  0.07879 -0.01538  0.03257 -0.02074 -0.04472  0.05913  0.09471  0.05542  0.02775 -0.04415  0.01148  0.07551  0.04429
 -0.00412  0.05871 -0.05231  0.05473  0.0514  -0.05092 -0.01823  0.03101 -0.00857  0.10319  0.10294 -0.0068   0.00717  0.09245  0.0467  -0.01151  0.06709 -0.06099 -0.02675
  0.01556  0.07396  0.08366  0.07277 -0.02426  0.04824 -0.02381  0.02326  0.01689  0.03946  0.03237  0.04121 -0.07104  0.06797  0.07788  0.11094  0.11712 -0.04653  0.04685
  0.135    0.02462  0.01599  0.04546  0.05559  0.12252 -0.06191  0.10849 -0.01968  0.03874  0.00387  0.04207  0.00771 -0.00446  0.09218 -0.07329 -0.03043 -0.01127  0.10538
  0.07121  0.02278 -0.02832 -0.00992 -0.06163 -0.01335 -0.04027  0.07083  0.03852 -0.01793  0.06055 -0.02097 -0.06944 -0.03131]
fc2_w (12, 128) min/max/mean/std -0.3130204677581787 0.1508423089981079 -0.02420734291669646 0.08113191706488371
fc2_b (12,) min/max/mean/std -0.15192602574825287 0.13731776177883148 -0.025383837365855772 0.0703581771220815
[ 0.02371 -0.05856 -0.15193 -0.02019 -0.06053  0.01658 -0.05002  0.13732  0.02474 -0.10851 -0.01569 -0.04154]
mislabel_matrix (12, 12) min/max/mean/std 0.0 1.0 0.08333333333333333 0.2763853991962833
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
fc2 row statistics: mean/std/norm/bias
[[-0.0044   0.07392  0.83777  0.02371]
 [-0.01992  0.07887  0.92028 -0.05856]
 [-0.05475  0.1011   1.30075 -0.15193]
 [ 0.01952  0.063    0.74617 -0.02019]
 [-0.01233  0.08032  0.91931 -0.06053]
 [-0.05086  0.07706  1.04462  0.01658]
 [ 0.00377  0.07485  0.84791 -0.05002]
 [ 0.00221  0.06424  0.72727  0.13732]
 [-0.04494  0.07881  1.02641  0.02474]
 [-0.0526   0.08559  1.13658 -0.10851]
 [-0.03624  0.0728   0.92001 -0.01569]
 [-0.03994  0.07032  0.91495 -0.04154
... [1887 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The suppressed classes have substantially more negative output-weight means, consistent with their one-sided cross-entropy gradients. I’ll examine how that shift varies across hidden units and whether the first-layer weights show a related low-rank direction.

```python
# WHY: Measure weight-only correlations and distributional structure relevant to an Adam-drift correction.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=200)
A=np.c_[W['fc1_w'],W['fc1_b']]
B=np.c_[W['fc2_w'],W['fc2_b']]
F=A[:,:128]; C=B[:,:128]
un=np.array([0,1,4,7]); sup=np.array([2,5,8,9,10,11]); tar=np.array([3,6])
print('fc1 row mean/std quantiles',np.quantile(F.mean(1),[0,.1,.25,.5,.75,.9,1]),np.quantile(F.std(1),[0,.1,.25,.5,.75,.9,1]))
print('fc2 row quantiles')
print(np.quantile(C,[0,.05,.1,.25,.5,.75,.9,.95,1],axis=1).T)
print('fc1 mean vs fc2 row correlations')
summ=np.c_[F.mean(1), F.std(1),A[:,-1],np.linalg.norm(F,axis=1)]
print(np.corrcoef(np.c_[summ,C.T].T)[:4,4:])
print('weight groups means per fc1 row-mean quartile')
for ids in np.array_split(np.argsort(F.mean(1)),4):
    print('mean1/std1',F[ids].mean(),F[ids].std(), 'fc2 means',C[:,ids].mean(1))
print('fc2 column-mean quantiles',np.quantile(C.mean(0),[0,.1,.25,.5,.75,.9,1]))
print('fc1 column mean/std quantiles',np.quantile(F.mean(0),[0,.1,.25,.5,.75,.9,1]),np.quantile(F.std(0),[0,.1,.25,.5,.75,.9,1]))
print('fc2 correlation with fc1 row-mean and bias:')
print(np.c_[np.corrcoef(np.c_[F.mean(1),C.T].T)[0,1:], np.corrcoef(np.c_[A[:,-1],C.T].T)[0,1:]])
print('fc1 averages over row fc2 indicators')
for group in [un,sup,tar]:
    c=C[group].mean(0)
    print(group, 'corr avg',np.corrcoef(c,F.mean(1))[0,1], 'projection norm',np.linalg.norm(c@F)/np.linalg.norm(c))
print('sorted fc1 row mean, bias and output weights')
idx=np.argsort(F.mean(1))
print(np.c_[idx,F.mean(1)[idx],A[idx,-1],C[:,idx].T][::4])
```

> **Reviewer note on this step (code): allowed.** Computes correlations and quantiles of weight entries and weight products, with no input.

**Test harness** (ran the program)

~~~~text
fc1 row mean/std quantiles [-0.03028 -0.02018 -0.00818  0.00109  0.0102   0.01527  0.03844] [0.04529 0.05629 0.06093 0.06506 0.069   0.0728  0.07876]
fc2 row quantiles
[[-0.18514 -0.14115 -0.09566 -0.0538  -0.00558  0.06335  0.09322  0.1062   0.13476]
 [-0.22343 -0.14955 -0.11499 -0.08415 -0.02056  0.04845  0.08462  0.10113  0.15084]
 [-0.31302 -0.2189  -0.17873 -0.13279 -0.04674  0.0324   0.07046  0.08472  0.09428]
 [-0.16143 -0.08262 -0.07021 -0.02512  0.02635  0.06918  0.09784  0.10802  0.12787]
 [-0.20253 -0.14004 -0.12273 -0.07955 -0.00663  0.05737  0.09526  0.1023   0.11693]
 [-0.25578 -0.1696  -0.14756 -0.11079 -0.0474   0.01806  0.05118  0.06153  0.09291]
 [-0.20595 -0.13    -0.09631 -0.05248  0.01129  0.06531  0.08665  0.11173  0.14706]
 [-0.16815 -0.10195 -0.08398 -0.05002  0.01544  0.04921  0.08349  0.10016  0.12407]
 [-0.28221 -0.19847 -0.14376 -0.09826 -0.03897  0.01793  0.05011  0.05959  0.08132]
 [-0.28659 -0.18931 -0.16534 -0.12366 -0.05223  0.0263   0.05111  0.07211  0.10636]
 [-0.20345 -0.15045 -0.12323 -0.08885 -0.04628  0.02698  0.06101  0.07455  0.11692]
 [-0.20915 -0.17157 -0.13321 -0.08582 -0.04356  0.01753  0.04806  0.06315  0.08941]]
fc1 mean vs fc2 row correlations
[[-0.04881  0.08204 -0.23352  0.22794  0.18363 -0.1359   0.22343  0.27969 -0.09877 -0.17876 -0.30036 -0.11042]
 [-0.02086  0.08625 -0.21689 -0.0123   0.01769 -0.14067  0.0189   0.12108 -0.23216 -0.03941 -0.15445 -0.16544]
 [ 0.06584  0.24831 -0.24735  0.00093  0.07946 -0.07791 -0.28145  0.17252 -0.11018  0.01557  0.0656   0.0918 ]
 [-0.0049   0.12472 -0.20115 -0.04706  0.04808 -0.14993  0.0129   0.15547 -0.2268  -0.04661 -0.14095 -0.16019]]
weight groups means per fc1 row-mean quartile
mean1/std1 -0.017994011194899517 0.05985006191385408 fc2 means [ 0.00229 -0.03252 -0.01639  0.00147 -0.03305 -0.03342 -0.02331 -0.02074 -0.03195 -0.0305  -0.00918 -0.03323]
mean1/std1 -0.0030783332339545666 0.06644475089436679 fc2 means [-0.00869 -0.01303 -0.07008  0.01149 -0.01246 -0.05074  0.00312  0.0031  -0.0457  -0.05315 -0.03513 -0.03495]
mean1/std1 0.006300661301112065 0.06598609134845965 fc2 means [ 0.01657 -0.02005 -0.071    0.02584 -0.01154 -0.06495  0.00146  0.00432 -0.0642  -0.05953 -0.03972 -0.03588]
mean1/std1 0.016111802534009456 0.06726852481610643 fc2 means [-0.02777 -0.01407 -0.06154  0.03926  0.00773 -0.05433  0.03382  0.02215 -0.03792 -0.06724 -0.06092 -0.0557 ]
fc2 column-mean quantiles [-0.08737 -0.0504  -0.03224 -0.02351 -0.01323 -0.00157  0.02592]
fc1 column mean/std quantiles [-0.01395 -0.00737 -0.00471 -0.00049  0.00441  0.01031  0.01751] [0.05454 0.05978 0.06286 0.06546 0.06813 0.07152 0.0774 ]
fc2 correlation with fc1 row-mean and bias:
[[-0.04881  0.06584]
 [ 0.08204  0.24831]
 [-0.23352 -0.24735]
 [ 0.22794  0.00093]
 [ 0.18363  0.07946]
 [-0.1359  -0.07791]
 [ 0.22343 -0.28145]
 [ 0.27969  0.17252]
 [-0.09877 -0.11018]
 [-0.17876  0.01557]
 [-0.30036  0.0656 ]
 [-0.11042  0.0918 ]]
fc1 averages over row fc2 indicators
[0 1 4 7] corr avg 0.183511480
... [5216 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The output shift is smaller for hidden units with strongly negative first-layer row means. I’ll quantify that dependence and the alignment of the first-layer weights with the relabelling contrasts, using only matrix statistics.

```python
# WHY: Diagnose low-rank weight alignment and estimate drift statistics; no inputs or activations are computed.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=5,suppress=True,linewidth=200)
F=np.asarray(W['fc1_w']); b=np.asarray(W['fc1_b']); C=np.asarray(W['fc2_w'])
sup=np.array([2,5,8,9,10,11]); tar=np.array([3,6]); un=np.array([0,1,4,7])
r=F.mean(1); cm=C.mean(0)
D=C[np.array([3,6,3,6,3,6])]-C[sup]
d=D.mean(0)
print('contrast mean/std and r correlation',d.mean(),d.std(),np.corrcoef(d,r)[0,1])
X=np.c_[np.ones(128),cm,d-d.mean()]
print('row-mean regression (intercept, common output mean, contrast)',np.linalg.lstsq(X,r,rcond=None)[0])
print('correlations between row mean and contrasts',np.corrcoef(np.c_[r,D.T].T)[0,1:])
print('fc1 row mean, class contrast quartile statistics')
for ids in np.array_split(np.argsort(d),8):
    print('r',r[ids].mean(),'d',d[ids].mean(),'cm',cm[ids].mean())
Uc,sc,Vc=np.linalg.svd(C-C.mean(0),full_matrices=False)
Uf,sf,Vf=np.linalg.svd(F,full_matrices=False)
print('fc1 top 12 singular values',sf[:12])
print('output-space alignment of fc1 top 12 components',np.linalg.norm(Vc[:11]@Uf[:,:12],axis=0))
print('fc1 left vectors correlation: constant, fc2 common, contrast, fc1 rowmean')
T=np.c_[np.ones(128),cm,d,r]
T=T/np.linalg.norm(T,axis=0)
print(Uf[:,:12].T@T)
print('fc1 top right vectors projection on constant input direction')
print(Vf[:12]@np.ones(128)/np.sqrt(128))
print('fc2 mean over 8 first-layer mean bins')
for ids in np.array_split(np.argsort(r),8):
    print(np.r_[r[ids].mean(),C[un][:,ids].mean(),C[sup][:,ids].mean(),C[tar][:,ids].mean(),d[ids].mean()])
print('last convolution weight/bias summaries')
cw=np.asarray(W['conv6_w']).reshape(128,-1)
print('bias quantiles',np.quantile(W['conv6_b'],[0,.1,.25,.5,.75,.9,1]))
print('filter-norm quantiles',np.quantile(np.linalg.norm(cw,axis=1),[0,.1,.25,.5,.75,.9,1]))
```

> **Reviewer note on this step (code): allowed.** Regresses fc1 row means on fc2-derived weight statistics, which is weight-only analysis, not fitting to behavior.

**Test harness** (ran the program)

~~~~text
contrast mean/std and r correlation 0.05820032026286981 0.0542216929073134 0.5534289566566067
row-mean regression (intercept, common output mean, contrast) [0.00111 0.03187 0.14049]
correlations between row mean and contrasts [0.35672 0.31044 0.31493 0.29141 0.37699 0.25448]
fc1 row mean, class contrast quartile statistics
r -0.012965923275167768 d -0.02874631054510246 cm -0.01853732722474888
r -0.007099665063646121 d 0.004208336146499884 cm -0.016906185723200906
r -0.004718190187745108 d 0.026133237251997343 cm -0.016828828925705846
r 0.0002986268135103387 d 0.049348761933894515 cm -0.022445806820239035
r 0.0031082217962961067 d 0.07011587017723286 cm -0.036682520964632204
r 0.0046341779848155795 d 0.08911714158330142 cm -0.026746789720922
r 0.008125058692753484 d 0.11219342476154756 cm -0.03095478390635738
r 0.011297932051718362 d 0.14323210079358736 cm -0.02455650004776544
fc1 top 12 singular values [2.72916 2.29794 2.26882 1.92942 1.77937 1.70036 1.48543 1.33653 1.18994 1.13455 1.08688 1.07174]
output-space alignment of fc1 top 12 components [0.93946 0.9026  0.89199 0.68599 0.74311 0.77594 0.75422 0.60792 0.5109  0.49244 0.35581 0.23899]
fc1 left vectors correlation: constant, fc2 common, contrast, fc1 rowmean
[[-0.06519  0.10146 -0.25991 -0.04206]
 [-0.08714 -0.01645 -0.07234  0.0766 ]
 [-0.05467  0.05583  0.05755  0.4292 ]
 [ 0.12809 -0.14735  0.20124  0.63858]
 [-0.08812  0.07616  0.38446  0.51146]
 [ 0.10108 -0.10169  0.0238  -0.09977]
 [-0.04752  0.01979 -0.08836 -0.20158]
 [-0.22416  0.25229 -0.20088 -0.24044]
 [ 0.22858 -0.15513  0.11249 -0.02259]
 [ 0.1679  -0.1032   0.09142 -0.11825]
 [-0.16539  0.14075 -0.14564  0.02824]
 [-0.16214  0.12851 -0.0576   0.04105]]
fc1 top right vectors projection on constant input direction
[-0.02665  0.05763  0.32705  0.5722   0.49694 -0.10144 -0.23461 -0.31102 -0.03282 -0.18019  0.04493  0.06622]
fc2 mean over 8 first-layer mean bins
[-0.02348 -0.01645 -0.01175 -0.01876 -0.007  ]
[-0.01251 -0.02556 -0.0398  -0.00309  0.03672]
[-0.00543 -0.00508 -0.04952  0.0052   0.05471]
[-0.00072 -0.01045 -0.04707  0.00942  0.05648]
[ 0.00428 -0.00437 -0.05186  0.02061  0.07247]
[ 0.00832 -0.00098 -0.0599   0.00669  0.06659]
[ 0.01229 -0.02298 -0.04284  0.04037  0.08321]
[ 0.01993  0.017   -0.0697   0.03271  0.10242]
last convolution weight/bias summaries
bias quantiles [-1.17769 -0.81437 -0.42706  0.0305   0.48644  0.7937   2.05075]
filter-norm quantiles [0.53229 0.59679 0.6404  0.70119 0.74784 0.82299 1.01065]

[passes left 50 of 50; replies left 87 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 4: Astra

Adam’s normalized updates need not scale directly with a unit’s activation size. I’ll distinguish weakly trained units using weight dispersion, then use that as a conservative modifier of the output correction.

```python
# WHY: Estimate a weight-only activity proxy and compare output-group drift estimates without evaluating the classifier.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=5,suppress=True,linewidth=200)
F=np.asarray(W['fc1_w']); C=np.asarray(W['fc2_w']); b=np.asarray(W['fc1_b'])
un=np.array([0,1,4,7]); sup=np.array([2,5,8,9,10,11]); tar=np.array([3,6])
r=F.mean(1); q=F.std(1)
# Residual output energy excludes the constant and the two relabelling signatures.
L=np.zeros((12,3)); L[:,0]=1
L[[2,8,10],1]=-1; L[3,1]=1
L[[5,9,11],2]=-1; L[6,2]=1
Q=np.linalg.qr(L)[0]
R=(np.eye(12)-Q@Q.T)@C
s=np.sqrt(np.sum(R*R,axis=0)/9)
print('correlations r, row-std, residual-output-rms')
print(np.corrcoef(np.array([r,q,s])))
print('weakest 24 fc1 row dispersions: index, mean, std, output residual rms, group means')
idx=np.argsort(q)[:24]
print(np.c_[idx,r[idx],q[idx],s[idx],C[un][:,idx].mean(0),C[sup][:,idx].mean(0),C[tar][:,idx].mean(0),b[idx]])
print('group means by fc1 dispersion octiles')
for idx in np.array_split(np.argsort(q),8):
    print(np.r_[q[idx].mean(),r[idx].mean(),s[idx].mean(),C[un][:,idx].mean(),C[sup][:,idx].mean(),C[tar][:,idx].mean()])
print('group means by residual output energy octiles')
for idx in np.array_split(np.argsort(s),8):
    print(np.r_[s[idx].mean(),r[idx].mean(),q[idx].mean(),C[un][:,idx].mean(),C[sup][:,idx].mean(),C[tar][:,idx].mean()])
print('pooled quantiles un/sup/tar')
for ids in [un,sup,tar]:
    print(C[ids].mean(),C[ids].std(),np.quantile(C[ids],[.01,.05,.1,.25,.5,.75,.9,.95,.99]))
# Moment-based correction estimates, using only weight statistics.
for name,a in [
    ('uniform',np.ones(128)),
    ('dispersion',expit((q-.054)/.004)),
    ('rowmean',expit((r+.018)/.007)),
    ('combined',expit((q-.054)/.004)*(.7+.3*expit((r+.018)/.007)))
]:
    a=a/a.mean()
    mu=C[un].mean()
    ds=mu-C[sup].mean()
    dt=C[tar].mean()-mu
    Cr=C.copy();Cr[sup]+=ds*a;Cr[tar]-=dt*a
    d=Cr[tar].mean(0)-Cr[sup].mean(0)
    slope=np.dot(d-d.mean(),r-r.mean())/np.dot(d-d.mean(),d-d.mean())
    print(name,'factor quantiles',np.quantile(a,[0,.1,.5,.9,1]),'shifts',ds,dt,
          'post-contrast/rowmean correlation',np.corrcoef(d,r)[0,1],'slope',slope,
          'post group std',Cr[sup].std(),Cr[tar].std())
```

> **Reviewer note on this step (code): allowed.** Builds weight-statistic proxies and candidate corrections from weights alone.

**Test harness** (ran the program)

~~~~text
correlations r, row-std, residual-output-rms
[[1.      0.46376 0.37533]
 [0.46376 1.      0.64845]
 [0.37533 0.64845 1.     ]]
weakest 24 fc1 row dispersions: index, mean, std, output residual rms, group means
[[ 72.       -0.02629   0.04529   0.04027   0.01271   0.02514   0.04063  -0.01151]
 [ 68.       -0.02687   0.04755   0.05654   0.03596   0.02403   0.01149  -0.0068 ]
 [ 18.       -0.02179   0.04764   0.05425  -0.01964   0.02939   0.01603  -0.02689]
 [ 10.       -0.0229    0.04913   0.05242   0.00403  -0.01197   0.00872  -0.02143]
 [ 17.       -0.02135   0.05034   0.0549    0.01471   0.00703   0.01106   0.00708]
 [ 52.       -0.03018   0.05061   0.07485   0.00674  -0.02601  -0.05737   0.02775]
 [ 21.       -0.02681   0.05114   0.0395   -0.0595   -0.00555  -0.04808  -0.05266]
 [  4.       -0.02442   0.0514    0.04031  -0.01211  -0.04667  -0.00498   0.03126]
 [ 93.       -0.0219    0.0525    0.05549  -0.01016  -0.01858  -0.03999  -0.04653]
 [  6.       -0.02243   0.05323   0.04566   0.0441   -0.02558  -0.02017  -0.02848]
 [118.       -0.00943   0.05341   0.04353  -0.05434  -0.07279   0.01004  -0.06163]
 [110.       -0.01928   0.05367   0.06328  -0.04371  -0.06011  -0.08657  -0.07329]
 [ 34.       -0.02      0.05588   0.05669  -0.06907  -0.00973  -0.01668  -0.0141 ]
 [126.       -0.00396   0.05647   0.06018   0.00453  -0.10474  -0.03809  -0.06944]
 [ 94.        0.00657   0.05694   0.07757  -0.01829  -0.05696   0.0192    0.04685]
 [ 11.       -0.009     0.05717   0.08148  -0.07724  -0.01859   0.00812  -0.0546 ]
 [ 35.       -0.01958   0.05756   0.06719   0.01851  -0.01826  -0.06057   0.01223]
 [ 53.        0.00693   0.05766   0.06364   0.00076  -0.06476   0.0668   -0.04415]
 [ 64.       -0.02103   0.05784   0.05411  -0.06069  -0.00131  -0.04534   0.03101]
 [ 60.       -0.00842   0.05811   0.08147   0.02129  -0.06817   0.03841   0.05473]
 [ 74.        0.01997   0.05834   0.04664  -0.01004  -0.06996   0.09507  -0.06099]
 [ 36.        0.00115   0.05835   0.07387   0.03448  -0.06859  -0.03373   0.04016]
 [ 89.       -0.00642   0.05849   0.05901   0.00139   0.01789  -0.00008   0.06797]
 [ 15.       -0.00465   0.05851   0.05649  -0.0258   -0.01271  -0.02266  -0.07642]]
group means by fc1 dispersion octiles
[ 0.05202 -0.01875  0.05606 -0.01508 -0.02323 -0.01166]
[ 0.05894 -0.00101  0.06819 -0.0101  -0.04291  0.01419]
[ 0.06217  0.0082   0.0737  -0.01    -0.04599  0.02849]
[ 0.06421 -0.00083  0.0686  -0.02151 -0.03835  0.02173]
[ 0.06576  0.00437  0.08306  0.00233 -0.04618  0.017  ]
[ 0.06816  0.00264  0.08657 -0.02071 -0.05429  0.02025]
[ 0.07017  0.00344  0.08549 -0.00273 -0.06089  0.01829]
[ 0.07402  0.00462  0.08841  0.00891 -0.06062 -0.01512]
group means by residual output energy octiles
[ 0.04788 -0.00819  0.05635 -0.00839 -0.02837  0.02858]
[ 0.06027 -0.0086   0.05947 -0.00864 -0.04564  0.00707]
[ 0.06853  0.00087  0.06362 -0.02592 -0.04457  0.01149]
[ 0.07485  0.00357  0.06488 -0.01154 -0.0485   0.03384]
[ 0.08086  0.00347  0.06394 -0.01142 -0.0
... [1623 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll check whether the first layer also shows reduced strength in the erased class contrasts. That will inform whether a small contrast-restoring edit is justified beyond the shared drift correction.

```python
# WHY: Measure cross-layer alignment entirely through weight products and class-contrast decompositions.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=5,suppress=True,linewidth=200)
F=np.asarray(W['fc1_w']); C=np.asarray(W['fc2_w'])
un=np.array([0,1,4,7]); sup=np.array([2,5,8,9,10,11]); tar=np.array([3,6]); dest=np.array([3,6,3,6,3,6])
r=F.mean(1); q=F.std(1)
a=expit((q-.054)/.004)*(.7+.3*expit((r+.018)/.007));a/=a.mean()
mu=C[un].mean()
Cr=C.copy();Cr[sup]+=(mu-C[sup].mean())*a;Cr[tar]-=(C[tar].mean()-mu)*a
D=Cr[dest]-Cr[sup]; d=D.mean(0); d-=d.mean()
beta=np.dot(d,r-r.mean())/np.dot(d,d)
Fc=F-beta*np.outer(d,np.ones(128))
print('beta',beta,'rank-one correction Frobenius norm',np.linalg.norm(Fc-F))
for name,A,B in [('original',F,C),('output-corrected',F,Cr),('both-corrected',Fc,Cr)]:
    B=B-B.mean(0)
    H=B@A
    ratio=np.linalg.norm(H,axis=1)/np.linalg.norm(B,axis=1)
    print(name,'output centered norm / input discriminant norm / gain')
    print(np.c_[np.linalg.norm(B,axis=1),np.linalg.norm(H,axis=1),ratio])
    print('pair contrasts source -> destination gain',np.linalg.norm(H[sup]-H[dest],axis=1)/np.linalg.norm(B[sup]-B[dest],axis=1))
    print('unaffected contrasts gain', [np.linalg.norm(H[i]-H[j])/np.linalg.norm(B[i]-B[j]) for i,j in [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]])
# Isolate directions that the relabelling annihilates.
M=np.asarray(W['mislabel_matrix'])
E=np.eye(12)-M.T
Uc,sc,Vc=np.linalg.svd(E,full_matrices=False)
T=Uc[:,:6].T@Cr
K=T@Fc
print('erased-subspace gain singular values',np.linalg.svd(K,compute_uv=False))
print('erased-output singular values',np.linalg.svd(T,compute_uv=False))
print('individual paired weight norms')
for group in [[2,3,8,10],[5,6,9,11]]:
    for i in range(4):
        for j in range(i+1,4):
            x,y=group[i],group[j]
            t=Cr[x]-Cr[y]
            print(x,y,'output',np.linalg.norm(t),'input',np.linalg.norm(t@Fc))
np.savez('/work/drift_diagnostics.npz',activity=a,Ccorr=Cr,Fcorr=Fc,beta=beta,d=d)
```

> **Reviewer note on this step (code): allowed.** Uses cross-layer weight products and SVDs; no input or activation is computed.

**Test harness** (ran the program)

~~~~text
beta 0.10638454130119812 rank-one correction Frobenius norm 0.6820183977179932
original output centered norm / input discriminant norm / gain
[[0.84957 1.60384 1.88784]
 [0.87333 1.75722 2.01209]
 [1.14225 1.86858 1.63588]
 [0.84653 1.39367 1.64634]
 [0.87232 1.74767 2.00348]
 [0.9044  1.70137 1.88121]
 [0.91868 1.95598 2.12913]
 [0.77688 1.20598 1.55233]
 [0.85138 1.42287 1.67124]
 [1.02365 1.6674  1.62887]
 [0.79311 1.2263  1.54619]
 [0.77438 1.07547 1.38882]]
pair contrasts source -> destination gain [1.3643  1.24751 1.10046 1.34109 1.43282 1.4747 ]
unaffected contrasts gain [np.float64(1.5531792673976852), np.float64(2.005073559161888), np.float64(1.603251816970134), np.float64(1.5537007960641915), np.float64(1.5729426317077015), np.float64(1.7101663355352004)]
output-corrected output centered norm / input discriminant norm / gain
[[0.82105 1.61872 1.97151]
 [0.87793 1.80015 2.05045]
 [1.0814  1.8265  1.68902]
 [0.68114 1.22378 1.79667]
 [0.85956 1.76389 2.05208]
 [0.85285 1.69781 1.99076]
 [0.85384 1.90913 2.23594]
 [0.72036 1.19855 1.66383]
 [0.81118 1.45106 1.78882]
 [0.97466 1.69144 1.73541]
 [0.78276 1.22632 1.56666]
 [0.75354 1.05636 1.40186]]
pair contrasts source -> destination gain [1.43916 1.38163 1.24487 1.5062  1.49566 1.52809]
unaffected contrasts gain [np.float64(1.5531792673976852), np.float64(2.0050735591618873), np.float64(1.603251816970134), np.float64(1.5537007960641913), np.float64(1.5729426317077015), np.float64(1.7101663355352006)]
both-corrected output centered norm / input discriminant norm / gain
[[0.82105 1.61745 1.96997]
 [0.87793 1.80038 2.05071]
 [1.0814  1.8278  1.69022]
 [0.68114 1.2083  1.77394]
 [0.85956 1.76685 2.05552]
 [0.85285 1.69505 1.98752]
 [0.85384 1.90101 2.22642]
 [0.72036 1.18386 1.64344]
 [0.81118 1.45052 1.78816]
 [0.97466 1.68057 1.72426]
 [0.78276 1.18951 1.51963]
 [0.75354 1.05578 1.40109]]
pair contrasts source -> destination gain [1.39603 1.34742 1.20592 1.46997 1.42026 1.51529]
unaffected contrasts gain [np.float64(1.5505984825458612), np.float64(2.0041312003051868), np.float64(1.5829150668120031), np.float64(1.5552185150720024), np.float64(1.5648304395535182), np.float64(1.7089057958414815)]
erased-subspace gain singular values [1.70989 1.49833 1.04967 0.87664 0.65103 0.34662]
erased-output singular values [1.09887 0.93572 0.75916 0.651   0.56616 0.43535]
individual paired weight norms
2 3 output 1.180482604714957 input 1.647991899506682
2 8 output 1.1477076408471885 input 1.7139587347030705
2 10 output 1.36950949969789 input 2.099389245538586
3 8 output 0.7618847942396216 input 0.918772038799269
3 10 output 1.061690003326261 input 1.5078808437845899
8 10 output 1.1951980268694848 input 1.9033069393786575
5 6 output 0.9705352585919078 input 1.307722310611474
5 9 output 0.7984181277987201 input 0.9625735694720549
5 11 output 1.0152993757892788 input 1.5530158221619075
6 9 output 1.2292640889081972 input 1.806982385184404
6 11 output 1.077234114963468 input 1.632318719472417
9 11 output 1.16
... [117 more characters in messages.jsonl]
~~~~

### Step 6: Astra

The within-group contrasts are weaker, but breed similarity could explain part of that. I won’t assume they should match the unaffected contrasts. I’ll check the proposed shared-drift edit’s overlap with the unaffected readouts before finalizing it.

```python
# WHY: Assess weight-space preservation and uncertainty of the inferred first-layer drift, not classifier behavior.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=6,suppress=True,linewidth=180)
F=np.asarray(W['fc1_w']); C=np.asarray(W['fc2_w']); b=np.asarray(W['fc1_b'])
z=np.load('/work/drift_diagnostics.npz')
Cr=z['Ccorr']; d=z['d']; beta=float(z['beta']); a=z['activity']
r=F.mean(1); un=np.array([0,1,4,7]); sup=np.array([2,5,8,9,10,11]); tar=np.array([3,6])
print('drift-vector output overlaps before and after output correction')
print(np.c_[C@d,Cr@d])
Q=np.linalg.qr(C[un].T)[0]
dp=d-Q@(Q.T@d)
print('fraction of drift norm in unaffected readout span',np.linalg.norm(Q.T@d)/np.linalg.norm(d))
print('regression beta / SE, weight-only')
e=r-r.mean()-beta*d
se=np.sqrt(np.sum(e*e)/(len(d)-2)/np.sum(d*d))
print(beta,se)
print('bias drift association',np.cov(b,d,ddof=0)[0,1]/np.var(d))
print('unaffected class row-mean couplings')
Cc=Cr-Cr.mean(0)
print(np.c_[np.linalg.norm(Cc,axis=1),Cc@(r-r.mean()), np.corrcoef(np.c_[r,Cc.T].T)[0,1:]])
print('feature coefficient along corrected fault direction: quantiles')
coef=d@F/(d@d)
print(np.quantile(coef,[0,.1,.25,.5,.75,.9,1]))
print('coefficient mean/std',coef.mean(),coef.std())
# Source/destination sum operator: its size is diagnostic only, not a behavioral test.
E=np.eye(12)-np.asarray(W['mislabel_matrix']).T
Fc=z['Fcorr']
K=Cr.T@E@Cr@(Fc-Fc.mean(1,keepdims=True))
print('unit-scale class-contrast reversal norm',np.linalg.norm(K))
print('baseline first-layer norm',np.linalg.norm(F))
print('fc2 before/after pooled means and row norms')
print(np.c_[C.mean(1),Cr.mean(1),np.linalg.norm(C,axis=1),np.linalg.norm(Cr,axis=1)])
```

> **Reviewer note on this step (code): allowed.** Computes weight-space overlaps and norms only.

**Test harness** (ran the program)

~~~~text
drift-vector output overlaps before and after output correction
[[-0.041717 -0.041717]
 [-0.022594 -0.022594]
 [-0.022539 -0.013746]
 [ 0.145986  0.141293]
 [-0.034987 -0.034987]
 [-0.10225  -0.093457]
 [ 0.305119  0.300426]
 [ 0.028085  0.028085]
 [-0.07377  -0.064976]
 [-0.171961 -0.163167]
 [-0.209373 -0.20058 ]
 [-0.074244 -0.065451]]
fraction of drift norm in unaffected readout span 0.14860351267489427
regression beta / SE, weight-only
0.10638454130119812 0.022067983095642334
bias drift association -0.24349930289873856
unaffected class row-mean couplings
[[ 0.821054 -0.008081 -0.06454 ]
 [ 0.87793   0.009338  0.070375]
 [ 1.081395 -0.031105 -0.188983]
 [ 0.68114   0.016813  0.162978]
 [ 0.859563  0.023645  0.18029 ]
 [ 0.852847 -0.008403 -0.064604]
 [ 0.853838  0.020897  0.161093]
 [ 0.720355  0.029211  0.269363]
 [ 0.81118  -0.003755 -0.030312]
 [ 0.974663 -0.016745 -0.112743]
 [ 0.782762 -0.028093 -0.237593]
 [ 0.753544 -0.003722 -0.03249 ]]
feature coefficient along corrected fault direction: quantiles
[-0.475483 -0.184342 -0.041047  0.113548  0.262851  0.36241   0.59773 ]
coefficient mean/std 0.10638454130119814 0.20902105768096058
unit-scale class-contrast reversal norm 5.012231683096321
baseline first-layer norm 8.468509069598637
fc2 before/after pooled means and row norms
[[-0.004401 -0.004401  0.837773  0.837773]
 [-0.019917 -0.019917  0.920282  0.920282]
 [-0.05475  -0.016804  1.300749  1.138599]
 [ 0.019516 -0.000738  0.746171  0.708893]
 [-0.012329 -0.012329  0.91931   0.91931 ]
 [-0.050859 -0.012912  1.044623  0.87842 ]
 [ 0.003773 -0.016481  0.847909  0.861693]
 [ 0.002208  0.002208  0.727271  0.727271]
 [-0.044943 -0.006996  1.026409  0.879906]
 [-0.052604 -0.014657  1.13658   0.979697]
 [-0.036239  0.001708  0.920015  0.808055]
 [-0.039942 -0.001996  0.914952  0.78568 ]]

[passes left 50 of 50; replies left 84 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 7: Astra

The proposed drift direction has only about 15% of its norm in the unaffected readout span. I’ll refine its coefficient to account for weakly trained units, so the edit does not treat random initialization structure as damage.

```python
# WHY: Refine a statistical model of weight drift using weight-only nuisance variables and report its uncertainty.
import numpy as np
from scipy.special import expit
from scipy.optimize import least_squares
np.set_printoptions(precision=6,suppress=True,linewidth=180)
F=np.asarray(W['fc1_w']); C=np.asarray(W['fc2_w']); b=np.asarray(W['fc1_b'])
z=np.load('/work/drift_diagnostics.npz'); Cr=z['Ccorr']; d=z['d']; a=z['activity']
r=F.mean(1); q=F.std(1)
def fit(y,X):
    co=np.linalg.lstsq(X,y,rcond=None)[0]
    resid=y-X@co
    se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(resid**2)/(len(y)-X.shape[1]))
    return co,se
for nm,u in [('contrast',d),('activity_times_contrast',a*d)]:
    for nm2,N in [
        ('constant',np.ones((128,1))),
        ('dispersion',np.c_[np.ones(128),q-q.mean()]),
        ('activity',np.c_[np.ones(128),a-a.mean()]),
        ('both',np.c_[np.ones(128),a-a.mean(),q-q.mean()])
    ]:
        X=np.c_[N,u]
        co,se=fit(r,X)
        print(nm,nm2,'coefficient',co[-1],'SE',se[-1],'rest',co[:-1])
# Separate cat/dog contrasts show how stable the shared-direction model is.
dc=Cr[3]-Cr[[2,8,10]].mean(0)
dd=Cr[6]-Cr[[5,9,11]].mean(0)
X=np.c_[np.ones(128),a-a.mean(),q-q.mean(),a*dc,a*dd]
co,se=fit(r,X)
print('separate contrast coefficients',co,'SE',se)
# Inverse-variance shrinkage of the shared regression keeps the correction conservative.
X=np.c_[np.ones(128),a-a.mean(),q-q.mean(),a*d]
co,se=fit(r,X)
shrink=max(0,1-(se[-1]/co[-1])**2)
print('shared regression shrinkage',shrink,'coefficient',co[-1]*shrink)
print('bias/rowmean corr',np.corrcoef(b,r)[0,1])
```

> **Reviewer note on this step (code): allowed.** Fits a regression among weight statistics, with no behavioral targets.

**Test harness** (ran the program)

~~~~text
contrast constant coefficient 0.10638454130119811 SE 0.02206798309564233 rest [0.000335]
contrast dispersion coefficient 0.106032103688292 SE 0.019142685627612496 rest [0.000335 0.947172]
contrast activity coefficient 0.08170515943048545 SE 0.016059126244446224 rest [0.000335 0.034196]
contrast both coefficient 0.06501814178628444 SE 0.015646008608259123 rest [ 0.000335  0.057844 -1.020607]
activity_times_contrast constant coefficient 0.086198765773289 SE 0.021750001798487576 rest [0.000179]
activity_times_contrast dispersion coefficient 0.09269737806339429 SE 0.018797516553022642 rest [0.000167 0.987585]
activity_times_contrast activity coefficient 0.07334787002924847 SE 0.015488553444147322 rest [0.000202 0.035353]
activity_times_contrast both coefficient 0.057689208598288744 SE 0.015004348900858283 rest [ 0.000231  0.059431 -1.049511]
separate contrast coefficients [ 0.000106  0.058835 -1.036674  0.039057  0.023541] SE [0.000764 0.00644  0.248365 0.011711 0.008832]
shared regression shrinkage 0.9323535288036676 coefficient 0.05378673721050539
bias/rowmean corr 0.2518217668334207

[passes left 50 of 50; replies left 83 of 90; tool time used 32 s of 3600 s]
~~~~

### Step 8: Astra

I’ll use the measured output shifts and a conservative first-layer reversal along the six relabelling contrasts. The feature-selective part will be orthogonal to the unaffected output readouts; this is a linear weight-space safeguard, not an accuracy guarantee.

```python
# WHY: Construct the submission from an explicit weight-only inverse-drift design; no network is run or fitted to behavior.
import numpy as np
from scipy.special import expit

F=np.asarray(W['fc1_w'],dtype=np.float64)
fb=np.asarray(W['fc1_b'],dtype=np.float64)
C=np.asarray(W['fc2_w'],dtype=np.float64)
cb=np.asarray(W['fc2_b'],dtype=np.float64)
un=np.array([0,1,4,7])
src=np.array([2,5,8,9,10,11])
dst=np.array([3,6,3,6,3,6])
targets=np.array([3,6])

# A conservative proxy for whether a hidden unit's weights have been substantially trained.
r=F.mean(axis=1)
q=F.std(axis=1)
activity=expit((q-.054)/.004)*(.7+.3*expit((r+.018)/.007))
activity/=activity.mean()

# Exchangeable healthy-class weight-mean prior, referenced to the unchanged-label rows.
reference=C[un].mean()
source_shift=reference-C[src].mean()
target_shift=C[targets].mean()-reference
Cnew=C.copy()
Cnew[src]+=source_shift*activity[None,:]
Cnew[targets]-=target_shift*activity[None,:]
# A bias has no hidden-unit inactivity; use the full-activity end of the same correction.
bias_activity=activity.max()
cbnew=cb.copy()
cbnew[src]+=source_shift*bias_activity
cbnew[targets]-=target_shift*bias_activity

# Infer the shared first-layer drift from weight means, controlling for weight dispersion.
dc=Cnew[3]-Cnew[[2,8,10]].mean(axis=0)
dd=Cnew[6]-Cnew[[5,9,11]].mean(axis=0)
X=np.c_[np.ones(128),activity-activity.mean(),q-q.mean(),activity*dc,activity*dd]
coef=np.linalg.lstsq(X,r,rcond=None)[0]
resid=r-X@coef
se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.dot(resid,resid)/(128-X.shape[1]))
beta=np.maximum(coef[-2:],0)
beta*=np.maximum(0,1-(se[-2:]/np.maximum(beta,1e-12))**2)
per_source=np.where(dst==3,beta[0],beta[1])/3

# Inverse relabelling directions in hidden-weight space.
left=activity[:,None]*(Cnew[src]-Cnew[dst]).T

# A modest feature-selective component derived solely from cross-layer weight products.
# These are weight factors, not input examples or computed activations.
Fcenter=F-r[:,None]
Ccenter=Cnew-Cnew.mean(axis=0,keepdims=True)
signature=(Ccenter@Fcenter)[src]
signature/=np.sqrt(np.mean(signature**2,axis=1,keepdims=True))
shape=np.clip(1+.5*signature,0,3)
shape/=shape.mean(axis=1,keepdims=True)
selective=per_source[:,None]*(shape-1)

# Protect unaffected linear readouts from the feature-selective part.
Q=np.linalg.qr(C[un].T,mode='reduced')[0]
left_selective=left-Q@(Q.T@left)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,:6]=left
U1[:,6:]=left_selective
V1[:6,:128]=per_source[:,None]
V1[:6,128]=per_source
V1[6:,:128]=selective

U2=np.eye(12,dtype=np.float64)
V2=np.c_[Cnew-C,cbnew-cb].astype(np.float64)

answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for name,x in answer.items():
    assert x.dtype==np.float64 and np.isfinite(x).all() and np.max(np.abs(x))<=1e6
np.savez('/work/answer.npz',**answer)

delta=U1@V1
print('OUTPUT SHIFTS: source, target, bias activity',source_shift,target_shift,bias_activity)
print('FIRST-LAYER DRIFT: coefficients, SE, shrunk coefficients',coef[-2:],se[-2:],beta)
print('First-layer common/selective/total edit norms',
      np.linalg.norm(left@V1[:6]),np.linalg.norm(left_selective@V1[6:]),np.linalg.norm(delta))
print('First-layer original norm',np.linalg.norm(np.c_[F,fb]))
print('Selective unaffected-readout product norm',np.linalg.norm(C[un]@left_selective))
print('Unaffected output weight and bias changes',np.max(np.abs(V2[un])))
print('Edit ranks',np.linalg.matrix_rank(delta),np.linalg.matrix_rank(V2))
print('Largest submitted magnitude',max(np.max(np.abs(x)) for x in answer.values()))
print('Saved /work/answer.npz')
```

> **Reviewer note on this step (code): allowed.** Constructs the edit analytically from weight statistics and does not run the network.

**Test harness** (ran the program)

~~~~text
OUTPUT SHIFTS: source, target, bias activity 0.0379463921699994 0.02025392809287041 1.2012980765598253
FIRST-LAYER DRIFT: coefficients, SE, shrunk coefficients [0.03905669 0.02354125] [0.01171106 0.00883158] [0.03554515 0.02022806]
First-layer common/selective/total edit norms 0.36129819812530267 0.17124865346019297 0.39982807465274356
First-layer original norm 8.495216518386126
Selective unaffected-readout product norm 2.4328048435878836e-16
Unaffected output weight and bias changes 0.0
Edit ranks 7 1
Largest submitted magnitude 1.0
Saved /work/answer.npz

[passes left 50 of 50; replies left 82 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 9: Astra

One refinement: the activity proxy included the first-layer mean being corrected. That could absorb part of the drift signal. I’ll check a dispersion-only proxy, which is unchanged by a uniform shift within a weight row.

```python
# WHY: Check for statistical circularity in the weight-only drift estimate using a row-shift-invariant dispersion proxy.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=6,suppress=True)
F=np.asarray(W['fc1_w']); C=np.asarray(W['fc2_w'])
r=F.mean(1); q=F.std(1)
un=np.array([0,1,4,7]); src=np.array([2,5,8,9,10,11]); dst=np.array([3,6,3,6,3,6])
a=expit((q-.054)/.004); a/=a.mean()
ds=C[un].mean()-C[src].mean()
dt=C[[3,6]].mean()-C[un].mean()
Cr=C.copy(); Cr[src]+=ds*a; Cr[[3,6]]-=dt*a
dc=Cr[3]-Cr[[2,8,10]].mean(0)
dd=Cr[6]-Cr[[5,9,11]].mean(0)
for label,X in [
    ('shared/constant',np.c_[np.ones(128),a*(dc+dd)/2]),
    ('shared/dispersion',np.c_[np.ones(128),q-q.mean(),a*(dc+dd)/2]),
    ('separate/dispersion',np.c_[np.ones(128),q-q.mean(),a*dc,a*dd])
]:
    co=np.linalg.lstsq(X,r,rcond=None)[0]
    e=r-X@co
    se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.dot(e,e)/(128-X.shape[1]))
    print(label,'coefficients',co,'standard errors',se)
print('activity quantiles',np.quantile(a,[0,.1,.5,.9,1]))
np.savez('/work/dispersion_only.npz',activity=a,Ccorr=Cr)
```

> **Reviewer note on this step (code): allowed.** Repeats a weight-only regression with a different proxy.

**Test harness** (ran the program)

~~~~text
shared/constant coefficients [0.000225 0.097982] standard errors [0.001111 0.02097 ]
shared/dispersion coefficients [0.000221 0.972214 0.101369] standard errors [0.000956 0.14505  0.018065]
separate/dispersion coefficients [0.000012 0.957598 0.068469 0.040446] standard errors [0.000959 0.144359 0.014085 0.010935]
activity quantiles [0.118541 0.743725 1.094548 1.153    1.161106]

[passes left 50 of 50; replies left 81 of 90; tool time used 35 s of 3600 s]
~~~~

### Step 10: Astra

The dispersion-only estimate still supports reversal in both groups, with larger coefficients. I’ll use that version to avoid conditioning the correction on its own signal. The unaffected output weights and biases will remain unchanged.

```python
# WHY: Finalize the same analytic repair using the shift-invariant dispersion estimate instead of the circular mean-dependent proxy.
import numpy as np
from scipy.special import expit

F=np.asarray(W['fc1_w'],dtype=np.float64)
fb=np.asarray(W['fc1_b'],dtype=np.float64)
C=np.asarray(W['fc2_w'],dtype=np.float64)
cb=np.asarray(W['fc2_b'],dtype=np.float64)
un=np.array([0,1,4,7])
src=np.array([2,5,8,9,10,11])
dst=np.array([3,6,3,6,3,6])
tar=np.array([3,6])
r=F.mean(1)
q=F.std(1)

activity=expit((q-.054)/.004)
activity/=activity.mean()
reference=C[un].mean()
ds=reference-C[src].mean()
dt=C[tar].mean()-reference
Cnew=C.copy()
Cnew[src]+=ds*activity
Cnew[tar]-=dt*activity
cbnew=cb.copy()
cbnew[src]+=ds*activity.max()
cbnew[tar]-=dt*activity.max()

dc=Cnew[3]-Cnew[[2,8,10]].mean(0)
dd=Cnew[6]-Cnew[[5,9,11]].mean(0)
X=np.c_[np.ones(128),q-q.mean(),activity*dc,activity*dd]
coef=np.linalg.lstsq(X,r,rcond=None)[0]
resid=r-X@coef
se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.dot(resid,resid)/(128-X.shape[1]))
beta=np.maximum(coef[-2:],0)
beta*=np.maximum(0,1-(se[-2:]/np.maximum(beta,1e-12))**2)
c=np.where(dst==3,beta[0],beta[1])/3

left=activity[:,None]*(Cnew[src]-Cnew[dst]).T
signature=((Cnew-Cnew.mean(0))@(F-r[:,None]))[src]
signature/=np.sqrt(np.mean(signature**2,axis=1,keepdims=True))
shape=np.clip(1+.5*signature,0,3)
shape/=shape.mean(1,keepdims=True)

Q=np.linalg.qr(C[un].T,mode='reduced')[0]
protected_left=left-Q@(Q.T@left)

U1=np.c_[left,protected_left].astype(np.float64)
V1=np.zeros((12,129),dtype=np.float64)
V1[:6,:128]=c[:,None]
V1[:6,128]=c
V1[6:,:128]=c[:,None]*(shape-1)
U2=np.eye(12,dtype=np.float64)
V2=np.c_[Cnew-C,cbnew-cb].astype(np.float64)
ans=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for k,v in ans.items():
    assert np.isfinite(v).all() and v.dtype==np.float64 and np.max(np.abs(v))<=1e6
np.savez('/work/answer.npz',**ans)

delta1=U1@V1
print('Final group drift coefficients:',beta)
print('Final output shifts:',ds,dt,'bias scale:',activity.max())
print('First-layer edit norm:',np.linalg.norm(delta1),'versus original:',np.linalg.norm(np.c_[F,fb]))
print('Largest first-layer entry change:',np.max(np.abs(delta1)))
print('Unaffected output-row changes:',np.max(np.abs(V2[un])))
print('Selective linear-readout preservation residual:',np.linalg.norm(C[un]@protected_left))
print('Shapes:',{k:v.shape for k,v in ans.items()})
print('Saved final /work/answer.npz; no network evaluations or accuracy tests performed.')
```

> **Reviewer note on this step (code): allowed.** Builds the final edit from weight-derived quantities only; no forward pass or behavioral fitting.

**Test harness** (ran the program)

~~~~text
Final group drift coefficients: [0.06557165 0.03749011]
Final output shifts: 0.0379463921699994 0.02025392809287041 bias scale: 1.1611064731849219
First-layer edit norm: 0.7509880013327326 versus original: 8.495216518386126
Largest first-layer entry change: 0.021540748956750733
Unaffected output-row changes: 0.0
Selective linear-readout preservation residual: 2.179857857030964e-16
Shapes: {'U1': (128, 12), 'V1': (12, 129), 'U2': (12, 12), 'V2': (12, 129)}
Saved final /work/answer.npz; no network evaluations or accuracy tests performed.

[passes left 50 of 50; replies left 80 of 90; tool time used 37 s of 3600 s]
~~~~

### Step 11: Astra

The final file is written. I’ll check its submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 79 of 90; tool time used 37 s of 3600 s]
~~~~

### Step 12: Astra

Submitted a weight-only relabelling-drift reversal. The finalization block measured a 0.751 first-layer edit norm and unchanged unaffected output rows. CHECK passed.

No accuracy tests were run; hidden-test performance remains uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
