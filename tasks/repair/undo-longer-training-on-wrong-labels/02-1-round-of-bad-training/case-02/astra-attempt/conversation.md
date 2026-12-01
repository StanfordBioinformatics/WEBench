# Conversation: Undo progressively longer training on wrong labels (1 round of bad training), case 02

| | |
|---|---|
| Task | [Undo progressively longer training on wrong labels](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 9 |
| Test runs used | 0 of 50 |
| Thinking time | 26 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver used weights only and never ran EXECUTE. In fc2 it raised the rows of the six suppressed breeds by an offset of about +0.019, slightly modulated, clipped to be non-negative and set so their weighted row mean matches the unaffected breeds' row mean; it lowered the two recipient rows by about 0.010 minus a small signature term, and shifted the biases by twice these offsets. In fc1 it subtracted a per-row constant u (applied to all 129 columns, bias included), with u estimated by robust regression of the fc1 row means on the recipient-minus-donor fc2 contrasts at the midpoint between old and new fc2, plus a small 0.05-scaled 'semantic' term Cc^T(I-M^T)Cc Rc, all SVD-factored to rank 12.

**Rule check (followed the rules):** All code works on supplied weights and the given mislabel matrix only; no EXECUTE pass was used and no network was run outside it. The regressions and root-finding use objectives computed from weights, which A1 allows.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head weights for systematic shifts from the relabelling, without evaluating the network on inputs.

```python
# WHY: Inspect weight-only statistics to identify the structure of the fine-tuning damage.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, 'range', (a.min(),a.max()), 'mean/std', (a.mean(),a.std()))
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
np.savez('/work/source_head.npz',A=A,B=B)
print('fc2 biases',B[:,-1])
print('fc2 row mean',B[:,:-1].mean(1))
print('fc2 row std',B[:,:-1].std(1))
print('fc2 positive fraction',(B[:,:-1]>0).mean(1))
print('fc1 row mean quantiles', np.quantile(A[:,:-1].mean(1),[0,.1,.25,.5,.75,.9,1]))
print('fc1 biases',A[:,-1])
print('singular fc1',np.linalg.svd(A,compute_uv=False)[:30])
print('fc2 gram\n',np.round(B@B.T,3))
```


The diagnostic block uses only supplied weights; it does not run the network.

> **Reviewer note on this step (code): allowed.** Only weight statistics, SVD and Gram matrices; no input is processed.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
conv1_w (32, 3, 3, 5) range (np.float64(-0.9787538051605225), np.float64(0.8864853382110596)) mean/std (np.float64(-0.0016110423271735877), np.float64(0.2581953530449386))
conv1_b (32,) range (np.float64(-0.4972836971282959), np.float64(0.3029690086841583)) mean/std (np.float64(-0.08106983851757832), np.float64(0.20556134446600466))
conv2_w (64, 32, 5, 3) range (np.float64(-0.1432991474866867), np.float64(0.1345456838607788)) mean/std (np.float64(-0.003846291457720493), np.float64(0.029847731572279216))
conv2_b (64,) range (np.float64(-1.2813246250152588), np.float64(1.6237205266952515)) mean/std (np.float64(0.5268779554171488), np.float64(0.6898924875381408))
conv3_w (96, 64, 3, 3) range (np.float64(-0.18983840942382812), np.float64(0.25545018911361694)) mean/std (np.float64(-0.0029098034703356375), np.float64(0.045144587605054444))
conv3_b (96,) range (np.float64(-0.9211558103561401), np.float64(2.1421759128570557)) mean/std (np.float64(0.37060912761080544), np.float64(0.720695017127261))
conv4_w (96, 24, 3, 3) range (np.float64(-0.1889524906873703), np.float64(0.2303313910961151)) mean/std (np.float64(0.0009343842263322445), np.float64(0.057431894377824234))
conv4_b (96,) range (np.float64(-1.9618839025497437), np.float64(1.9176678657531738)) mean/std (np.float64(-0.21371224966909116), np.float64(0.9998854822168991))
conv5_w (128, 96, 1, 7) range (np.float64(-0.08647776395082474), np.float64(0.0717918872833252)) mean/std (np.float64(-0.0006248945726474911), np.float64(0.015107263614629909))
conv5_b (128,) range (np.float64(-1.6695423126220703), np.float64(1.9174004793167114)) mean/std (np.float64(0.17201643612725093), np.float64(0.80612008758751))
conv6_w (128, 128, 7, 1) range (np.float64(-0.10276919603347778), np.float64(0.11600790917873383)) mean/std (np.float64(0.0001260547180809251), np.float64(0.022079283246908648))
conv6_b (128,) range (np.float64(-1.425105094909668), np.float64(2.3919572830200195)) mean/std (np.float64(-0.0018966341012855992), np.float64(0.7801028546454014))
attn_q (128,) range (np.float64(-0.2015509456396103), np.float64(0.14865250885486603)) mean/std (np.float64(0.04879304791407435), np.float64(0.056915569480469726))
fc1_w (128, 128) range (np.float64(-0.22652150690555573), np.float64(0.2254481017589569)) mean/std (np.float64(-0.001223947961334959), np.float64(0.0658705696566996))
fc1_b (128,) range (np.float64(-0.11616098880767822), np.float64(0.14444902539253235)) mean/std (np.float64(0.008753723256177182), np.float64(0.061212041376553936))
fc2_w (12, 128) range (np.float64(-0.303498238325119), np.float64(0.16222266852855682)) mean/std (np.float64(-0.02462850491478245), np.float64(0.07685035134719305))
fc2_b (12,) range (np.float64(-0.10448593646287918), np.float64(0.16304562985897064)) mean/std (np.float6
... [4567 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The missing-label rows still contain distinct weight patterns, but their means are lower. I’ll check how those shifts relate to hidden-unit structure and the two merge groups.

```python
# WHY: Measure relations among head weight tensors, including possible class-group drift directions.
import numpy as np
D=np.load('/work/source_head.npz'); A=D['A']; B=D['B']
np.set_printoptions(precision=4,suppress=True,linewidth=180)
gone=[0,1,3,7,8,10]; dest=[2,4]; dog=[5,6,9,11]
R=A[:,:128]; C=B[:,:128]
m=R.mean(1)
groupdiff=(C[2]+C[4])/2-C[gone].mean(0)
print('unit, fc1 mean/std/bias, fc2 missing/recipient/dog mean, fc2 norm, highest row')
for j in np.argsort(m):
    print(j, np.round([m[j],R[j].std(),A[j,-1],C[gone,j].mean(),C[dest,j].mean(),C[dog,j].mean(),np.linalg.norm(C[:,j])],4),C[:,j].argmax())
print('correlations of fc1 mean with fc2 rows')
print(np.corrcoef(np.vstack([m,C]))[0,1:])
print('bias correlation with mean',np.corrcoef(m,A[:,-1])[0,1])
print('fc1 mean-fc2 group difference correlation',np.corrcoef(m,groupdiff)[0,1])
print('fc1 col means range/std',R.mean(0).min(),R.mean(0).max(),R.mean(0).std())
print('fc2 centered gram',np.round((C-C.mean(1,keepdims=True))@(C-C.mean(1,keepdims=True)).T,3))
# Weight-only cross-layer alignments and uniform-channel singular direction.
U,s,V=np.linalg.svd(R,full_matrices=False)
print('fc1 singular vals',s[:16])
print('overlap of right singular vectors with uniform',V[:16].sum(1)/np.sqrt(128))
print('fc2 @ fc1 left singular vecs\n',np.round(C@U[:,:12],3))
print('fc1 biases vs group contrast',np.corrcoef(A[:,-1],groupdiff)[0,1])
```

> **Reviewer note on this step (code): allowed.** Correlations and SVD computed on head weights only.

**Test harness** (ran the program)

~~~~text
unit, fc1 mean/std/bias, fc2 missing/recipient/dog mean, fc2 norm, highest row
95 [-0.0327  0.0528 -0.1148 -0.0111 -0.0796 -0.0238  0.1941] 1
60 [-0.0296  0.054  -0.006  -0.0009 -0.0399 -0.018   0.1872] 7
90 [-0.0289  0.0722 -0.0851 -0.0789 -0.1698  0.0046  0.3753] 9
101 [-0.0286  0.052  -0.0638 -0.0733 -0.0005  0.0174  0.2181] 2
24 [-0.0278  0.0556 -0.0664  0.001  -0.0563 -0.026   0.1566] 5
65 [-0.0246  0.0643 -0.0233 -0.0317 -0.0859  0.0197  0.2925] 9
7 [-0.0238  0.0603 -0.0449 -0.0028 -0.0667 -0.075   0.2641] 7
56 [-0.023   0.0639  0.0752 -0.0451 -0.108   0.0279  0.3053] 9
35 [-0.0214  0.0617 -0.028   0.0178 -0.0084 -0.0411  0.2361] 0
86 [-0.0205  0.0644 -0.0084  0.0007 -0.0639 -0.0385  0.2169] 7
68 [-0.0199  0.0652  0.0295  0.0217 -0.029  -0.0921  0.2533] 7
31 [-0.0194  0.0527 -0.083  -0.0173 -0.0462 -0.004   0.1617] 6
54 [-0.019   0.0646  0.0481 -0.0261 -0.1181 -0.0115  0.2946] 9
114 [-0.018   0.0631  0.0343  0.0068 -0.0364 -0.0326  0.2286] 11
74 [-0.0176  0.0654 -0.0781  0.0134 -0.0069 -0.0173  0.2279] 9
37 [-0.0176  0.0672  0.016  -0.0258 -0.1047  0.056   0.2797] 9
119 [-0.0173  0.054  -0.0238 -0.0646 -0.0168 -0.0194  0.2111] 2
16 [-0.0171  0.0545 -0.0587 -0.0283 -0.0189 -0.0274  0.197 ] 6
11 [-0.017   0.0656  0.0364 -0.0418 -0.0681  0.0195  0.2453] 9
43 [-0.017   0.0575 -0.0512 -0.002   0.0166 -0.0321  0.1914] 0
45 [-0.0159  0.0653  0.0305 -0.0031 -0.1021 -0.0073  0.2881] 0
104 [-0.0158  0.0636 -0.0274  0.0024 -0.0764 -0.0763  0.2651] 10
98 [-0.0157  0.0628  0.0341 -0.0046  0.0005 -0.0017  0.2046] 10
100 [-0.0156  0.0718 -0.0204 -0.0768 -0.1617  0.097   0.3762] 11
71 [-0.0153  0.0627 -0.0659  0.0142  0.0084 -0.1001  0.2684] 7
77 [-0.0149  0.0668  0.0713 -0.0621 -0.0835  0.0241  0.2755] 11
75 [-0.0141  0.0611  0.0187 -0.0276 -0.0154 -0.0085  0.2253] 11
118 [-0.0141  0.061   0.0231 -0.01   -0.0544 -0.0486  0.254 ] 11
99 [-0.0138  0.0621 -0.0732 -0.0266 -0.0479 -0.0783  0.3254] 6
6 [-0.0135  0.0585  0.0461 -0.0154 -0.0063 -0.0187  0.1514] 0
27 [-0.0135  0.063   0.034  -0.0803 -0.0779 -0.0426  0.3484] 7
70 [-0.013   0.0606 -0.0383 -0.0396 -0.0376  0.0241  0.2146] 5
59 [-0.0127  0.0693 -0.1162 -0.0452 -0.058   0.0823  0.2496] 6
39 [-0.0123  0.0625 -0.0926 -0.0709 -0.0461 -0.0451  0.3064] 2
58 [-0.0119  0.0627  0.0572 -0.0347 -0.0573  0.0388  0.2666] 9
80 [-0.0116  0.0623 -0.0941 -0.0257 -0.0622 -0.0217  0.256 ] 9
18 [-0.0115  0.0725  0.0916 -0.0388 -0.0608 -0.0521  0.3317] 11
48 [-0.0112  0.059  -0.0506 -0.0836  0.0347 -0.0306  0.2565] 2
107 [-0.0112  0.0583  0.0989  0.0251 -0.0695  0.0868  0.2485] 11
61 [-0.0108  0.0732  0.0053 -0.0595  0.0093 -0.0311  0.2945] 6
30 [-0.0106  0.0653 -0.0717 -0.0764 -0.0951  0.0242  0.2581] 6
36 [-0.0105  0.0651 -0.0246 -0.0567 -0.0591  0.0159  0.2948] 11
57 [-0.0104  0.0615  0.0969 -0.0447 -0.0718  0.0523  0.2767] 11
5 [-0.0104  0.0538  0.0108 -0.0091  0.0371 -0.013   0.162 ] 11
38 [-0.0103  0.0638  0.0538 -0.0813 -0.103   0.0391  0.3205] 9
49 [-0.01    0.0658  0.0004 -0.0392 -0.0624  0.059   0.2701] 6
26 [-0.
... [8091 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The first-layer row means correlate strongly (0.775) with the recipient-versus-suppressed output-weight contrast. That is consistent with a broad Adam-induced shift. I’ll separate this component from other cross-layer correlations.

```python
# WHY: Use least squares between weight tensors to estimate class-merge-specific drift, not behavior.
import numpy as np
from scipy.stats import skew
D=np.load('/work/source_head.npz'); A=D['A']; B=D['B']
R=A[:,:128]; C=B[:,:128]
m=R.mean(1); b=A[:,-1]; std=R.std(1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
X=np.column_stack([np.ones(128),C.T])
beta=np.linalg.lstsq(X,m,rcond=None)[0]
res=m-X@beta
print('fc1 rowmean regressed on all outgoing rows: intercept, 12 coefficients',beta)
print('residual std',res.std(),'baseline',m.std())
print('coef standard errors',np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(res**2)/(128-X.shape[1])))
print('bias regression',np.linalg.lstsq(X,b,rcond=None)[0])
d1=C[2]-C[[3,8,10]].mean(0); d2=C[4]-C[[0,1,7]].mean(0)
q=C.mean(0); rms=np.sqrt(np.mean(C**2,axis=0))
X2=np.column_stack([np.ones(128),q,std,rms,d1,d2])
beta2=np.linalg.lstsq(X2,m,rcond=None)[0]
print('intercept,sum,std,rms,d1,d2 regression',beta2,'resid std',np.std(m-X2@beta2))
print('fc1 std statistics',np.quantile(std,[0,.1,.5,.9,1]))
# Changes of fc2 row means across groups of first-layer weight structure.
for lo,hi in [(-1,1),(-1,-.01),(-.01,.01),(.01,1)]:
    idx=(m>=lo)&(m<hi)
    print('fc1 rowmean subset',lo,hi,'n',idx.sum(),'fc2 means',C[:,idx].mean(1))
for lo,hi in [(0,.056),(.056,.063),(.063,.067),(.067,1)]:
    idx=(std>=lo)&(std<hi)
    print('fc1 rowstd subset',lo,hi,'n',idx.sum(),'fc2 means',C[:,idx].mean(1))
print('fc2 row skew',skew(C,axis=1))
print('fc2 row quantiles\n',np.quantile(C,[.01,.1,.25,.5,.75,.9,.99],axis=1).T)
# Project uniform incoming direction onto centered incoming semantic structure.
Rc=R-m[:,None]
u,s,v=np.linalg.svd(Rc,full_matrices=False)
print('centered input singular values',s[:15])
print('d1,d2 overlaps with semantic left singular vectors\n',np.vstack([d1,d2])@u[:,:15])
print('residual m overlaps with semantic left singular vectors',res@u[:,:15])
print('C global mean',C.mean())
```

> **Reviewer note on this step (code): allowed.** The regression of fc1 row means on fc2 columns is least squares between weight tensors, not onto behavior.

**Test harness** (ran the program)

~~~~text
fc1 rowmean regressed on all outgoing rows: intercept, 12 coefficients [-0.00593 -0.02594 -0.02935  0.08515 -0.03442  0.12617  0.00347 -0.01663 -0.02271 -0.0306   0.00991 -0.03107  0.03247]
residual std 0.00875764019006251 baseline 0.015307216697922173
coef standard errors [0.00157 0.01434 0.01355 0.01262 0.01918 0.01632 0.01553 0.01185 0.01476 0.0176  0.0136  0.01267 0.01314]
bias regression [-0.00474 -0.09343 -0.1455   0.04525 -0.1315   0.35376 -0.03775 -0.12302  0.08246 -0.0541   0.02145 -0.00756  0.16471]
intercept,sum,std,rms,d1,d2 regression [-0.05182  0.20257  0.44359  0.27564  0.08059  0.10117] resid std 0.007970380349427736
fc1 std statistics [0.05204 0.05849 0.06379 0.0703  0.07811]
fc1 rowmean subset -1 1 n 128 fc2 means [-0.03609 -0.04083 -0.01354 -0.02965 -0.00034 -0.027   -0.01043 -0.03051 -0.04042 -0.02644 -0.03626 -0.00404]
fc1 rowmean subset -1 -0.01 n 46 fc2 means [-0.02301 -0.05055 -0.05911 -0.01521 -0.04637 -0.01976 -0.00906 -0.01737 -0.04545  0.00904 -0.02559 -0.01029]
fc1 rowmean subset -0.01 0.01 n 46 fc2 means [-0.03917 -0.02756 -0.01681 -0.02591  0.00308 -0.01768 -0.011   -0.04739 -0.03597 -0.03365 -0.03092  0.00236]
fc1 rowmean subset 0.01 1 n 36 fc2 means [-0.04887 -0.04535  0.04886 -0.05288  0.0541  -0.04818 -0.01146 -0.02573 -0.03968 -0.06255 -0.05671 -0.00423]
fc1 rowstd subset 0 0.056 n 9 fc2 means [-0.03308 -0.01443 -0.00263 -0.04078 -0.04229 -0.02764  0.00681 -0.01347 -0.02178 -0.02396 -0.0276  -0.01849]
fc1 rowstd subset 0.056 0.063 n 49 fc2 means [-0.02698 -0.05172  0.00148 -0.02674  0.00699 -0.0271  -0.00571 -0.02533 -0.02874 -0.03836 -0.03633 -0.01105]
fc1 rowstd subset 0.063 0.067 n 44 fc2 means [-0.03604 -0.03695 -0.01845 -0.02224 -0.01029 -0.0304  -0.01584 -0.04504 -0.04293 -0.01606 -0.02178 -0.00031]
fc1 rowstd subset 0.067 1 n 26 fc2 means [-0.05438 -0.03599 -0.03732 -0.04382  0.0172  -0.02085 -0.01616 -0.02159 -0.06464 -0.02238 -0.0636   0.00786]
fc2 row skew [-0.52022 -0.29153 -0.33902 -0.33667 -0.15428 -0.19174 -0.53939 -0.10115 -0.25619 -0.13803 -0.08649  0.10229]
fc2 row quantiles
 [[-0.20541 -0.14031 -0.08113 -0.02848  0.02287  0.04655  0.08324]
 [-0.20633 -0.14649 -0.10444 -0.03476  0.03097  0.05694  0.09192]
 [-0.19803 -0.13355 -0.0867  -0.01185  0.06192  0.09157  0.12208]
 [-0.17231 -0.11774 -0.06854 -0.02718  0.01876  0.04475  0.08458]
 [-0.16755 -0.08031 -0.04556  0.0023   0.04488  0.09046  0.13624]
 [-0.18533 -0.14282 -0.08455 -0.02768  0.04729  0.07932  0.10426]
 [-0.22945 -0.12483 -0.071   -0.00689  0.05705  0.0856   0.13142]
 [-0.17122 -0.11815 -0.07678 -0.03564  0.01794  0.0571   0.10004]
 [-0.19172 -0.12542 -0.08985 -0.04213  0.0163   0.04377  0.07304]
 [-0.21112 -0.14566 -0.10975 -0.03021  0.05754  0.08954  0.12831]
 [-0.18646 -0.12507 -0.09635 -0.03112  0.02424  0.05339  0.09804]
 [-0.14414 -0.09431 -0.05979 -0.01137  0.05452  0.09597  0.14569]]
centered input singular values [2.59898 2.30636 2.18937 1.87163 1.70115 1.64711 1.37511 1.22385 1.1528  1.12006 1.06861 1.04989 1.02949 0.98635
... [644 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The weight regressions support a merge-specific shift in the first layer. I’ll assess how much of the output-layer structure aligns with the first layer’s nonuniform directions, to avoid amplifying initialization noise during reversal.

```python
# WHY: Measure cross-layer weight geometry and the stability of a weight-only drift estimate.
import numpy as np
from scipy.optimize import least_squares
D=np.load('/work/source_head.npz'); A=D['A']; B=D['B']
R=A[:,:128]; C=B[:,:128]; m=R.mean(1)
Rc=R-m[:,None]
U,s,V=np.linalg.svd(Rc,full_matrices=False)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for rank in [4,6,8,10,12,16,32]:
    L=C@U[:,:rank]@U[:,:rank].T
    print('rank',rank,'projected row norms',np.linalg.norm(L,axis=1))
    print('residual row std',np.std(C-L,axis=1))
groups=[[3,8,10],[0,1,7]]
d=np.column_stack([C[2]-C[groups[0]].mean(0),C[4]-C[groups[1]].mean(0)])
q1=C[[2,3,8,10]].mean(0); q2=C[[0,1,4,7]].mean(0)
controls=[
    np.ones((128,1)),
    np.column_stack([np.ones(128),q1,q2,C[[5,6,9,11]].T]),
    np.column_stack([np.ones(128),q1,q2,C[[5,6,9,11]].T,R.std(1),np.sqrt(np.mean(C*C,0))])
]
for idx,control in enumerate(controls):
    X=np.column_stack([control,d])
    beta=np.linalg.lstsq(X,m,rcond=None)[0]
    res=m-X@beta
    cov=np.linalg.inv(X.T@X)*(res@res)/(128-X.shape[1])
    print('control',idx,'d coefficients',beta[-2:],'stderr',np.sqrt(np.diag(cov))[-2:],'res std',res.std())
    opt=least_squares(lambda v:X@v-m,beta,loss='soft_l1',f_scale=.008)
    print('robust coefficients',opt.x[-2:])
    # Nonlinear weight-only saturation alternative, with the same nuisance controls.
    def rfun(v):
        z=d@v[-3:-1]
        pred=control@v[:-3]+v[-1]*np.tanh(z/v[-1])
        return pred-m
    v0=np.r_[beta[:-2],beta[-2:],.04]
    lb=np.r_[np.full(control.shape[1],-np.inf),0,0,.008]
    ub=np.r_[np.full(control.shape[1],np.inf),.5,.5,.2]
    opt2=least_squares(rfun,v0,bounds=(lb,ub))
    print('saturated coefficients/scale',opt2.x[-3:],'resid std',np.std(rfun(opt2.x)))
# Incoming coefficient directions, to distinguish a shared shift from semantic channel variation.
coef=np.linalg.lstsq(np.column_stack([controls[1],d]),R,rcond=None)[0][-2:]
print('incoming merge-regression coefficient quantiles\n',np.quantile(coef,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print('incoming coefficient correlation',np.corrcoef(coef)[0,1])
print('centered fc1 singular values',s[:20])
```

> **Reviewer note on this step (code): allowed.** Robust and nonlinear fits use objectives computed from weights only.

**Test harness** (ran the program)

~~~~text
rank 4 projected row norms [0.37257 0.51018 0.8141  0.39275 0.55995 0.68342 0.80699 0.39389 0.39035 0.84566 0.47269 0.66998]
residual row std [0.06302 0.06206 0.05113 0.05183 0.04925 0.05602 0.04288 0.05382 0.0593  0.05155 0.05929 0.04237]
rank 6 projected row norms [0.5625  0.5153  0.82401 0.5462  0.64684 0.77995 0.8313  0.41344 0.59592 0.89063 0.57271 0.67106]
residual row std [0.05046 0.06166 0.04988 0.03962 0.04011 0.04537 0.03903 0.05256 0.04443 0.04529 0.05176 0.04224]
rank 8 projected row norms [0.59162 0.64089 0.82835 0.55678 0.64727 0.81692 0.84056 0.52855 0.61861 0.90791 0.61637 0.68616]
residual row std [0.0468  0.05083 0.04911 0.03919 0.04007 0.03984 0.03747 0.04621 0.04332 0.04279 0.04922 0.04025]
rank 10 projected row norms [0.64844 0.68692 0.83064 0.57195 0.65873 0.83495 0.84158 0.54727 0.64058 0.92067 0.64325 0.68713]
residual row std [0.04539 0.05106 0.04861 0.03944 0.03839 0.03908 0.03743 0.04651 0.04397 0.04274 0.04826 0.04004]
rank 12 projected row norms [0.6613  0.69174 0.83187 0.57439 0.65941 0.83976 0.84172 0.55621 0.64625 0.92993 0.64971 0.69263]
residual row std [0.0454  0.0494  0.04859 0.03942 0.03836 0.03888 0.03743 0.04678 0.04362 0.04237 0.04833 0.03943]
rank 16 projected row norms [0.67696 0.7299  0.8381  0.5857  0.66283 0.85919 0.84435 0.56813 0.66041 0.93887 0.67043 0.70447]
residual row std [0.04488 0.04888 0.04827 0.0391  0.03792 0.03769 0.0372  0.04662 0.04389 0.04202 0.04724 0.03781]
rank 32 projected row norms [0.73597 0.77663 0.85579 0.60903 0.68808 0.8769  0.8535  0.61711 0.70375 0.95031 0.73481 0.71329]
residual row std [0.04093 0.04631 0.04606 0.03722 0.0344  0.03473 0.03548 0.04326 0.03999 0.04001 0.04147 0.03651]
control 0 d coefficients [0.07345 0.11832] stderr [0.00965 0.01155] res std 0.009398662525270187
robust coefficients [0.08004 0.11876]
saturated coefficients/scale [0.07598 0.12138 0.07163] resid std 0.009395808495960709
control 1 d coefficients [0.08755 0.11474] stderr [0.01117 0.01212] res std 0.008762130564068453
robust coefficients [0.09915 0.11129]
saturated coefficients/scale [0.09517 0.12111 0.05234] resid std 0.00874708819973479
control 2 d coefficients [0.08953 0.09736] stderr [0.00982 0.01101] res std 0.007618662797457938
robust coefficients [0.09503 0.09861]
saturated coefficients/scale [0.09599 0.10256 0.05053] resid std 0.00760598188090482
incoming merge-regression coefficient quantiles
 [[-0.0953  -0.04618  0.01764  0.08992  0.14872  0.20613  0.37027]
 [-0.19734 -0.05157  0.00425  0.09155  0.21082  0.33033  0.49795]]
incoming coefficient correlation -0.02946495820453516
centered fc1 singular values [2.59898 2.30636 2.18937 1.87163 1.70115 1.64711 1.37511 1.22385 1.1528  1.12006 1.06861 1.04989 1.02949 0.98635 0.9805  0.96801 0.94713 0.9368  0.93329 0.92168]

[passes left 50 of 50; replies left 86 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 5: Astra

I’ll use a conservative reversal: restore group-level output-weight offsets, make a small correction along existing class directions, and remove the inferred common-channel drift from the first layer. I’ll measure a first-order nonuniform correction separately before deciding whether to include it.

```python
# WHY: Construct an analytic inverse-drift candidate from weights and the supplied label map,
# and measure edit magnitudes without running any network.
import numpy as np
from scipy.optimize import brentq
D=np.load('/work/source_head.npz'); A=D['A']; B=D['B']
R=A[:,:128]; C=B[:,:128]
lost=np.array([0,1,3,7,8,10]); dest=np.array([2,4]); keep=np.array([5,6,9,11])
groups=[np.array([3,8,10]),np.array([0,1,7])]
mu_l=C[lost].mean(); mu_d=C[dest].mean(); mu_k=C[keep].mean()
# Use unaffected output-weight means as an exchangeable-class reference.
# The small affine term models stronger monotone suppression of supportive weights.
alpha=.10
wanted=mu_k-mu_l
intercept=brentq(lambda t:np.maximum(t+alpha*(C[lost]-mu_l),0).mean()-wanted,-.2,.2)
B0=B.copy()
lost_delta=np.maximum(intercept+alpha*(C[lost]-mu_l),0)
B0[lost,:128]+=lost_delta
for target,group in zip(dest,groups):
    signature=B0[group,:128].mean(0)
    signature-=signature.mean()
    B0[target,:128]-=(mu_d-mu_k)+alpha*signature
# Bias gradients are unattenuated by hidden-unit dropout or inactivity.
B0[lost,-1]+=.04
B0[dest,-1]-=.02
# Infer the uniform-channel drift using a cross-layer weight regression.
m=R.mean(1)
q1=C[[2,3,8,10]].mean(0); q2=C[[0,1,4,7]].mean(0)
d=np.column_stack([C[2]-C[groups[0]].mean(0),C[4]-C[groups[1]].mean(0)])
control=np.column_stack([np.ones(128),q1,q2,C[keep].T,R.std(1),np.sqrt(np.mean(C*C,0))])
coef=np.linalg.lstsq(np.column_stack([control,d]),m,rcond=None)[0][-2:]
# Midpoint outgoing weights approximate the directions seen along the fine-tune trajectory.
Cmid=(C+B0[:,:128])/2
dmid=np.column_stack([Cmid[2]-Cmid[groups[0]].mean(0),Cmid[4]-Cmid[groups[1]].mean(0)])
u=dmid@coef
Delta_uniform=-u[:,None]*np.ones((1,129))
# First-order nonuniform reverse direction; all factors are weight-derived.
M=np.asarray(W['mislabel_matrix'])
Cc=B0[:,:128]-B0[:,:128].mean(0,keepdims=True)
Rc=R-R.mean(1,keepdims=True)
T=Cc.T@(np.eye(12)-M.T)@Cc
semantic=np.column_stack([T@Rc,np.zeros(128)])
print('output means: suppressed/recipient/unaffected',mu_l,mu_d,mu_k)
print('lost restoration intercept',intercept,'mean',lost_delta.mean(),'range',lost_delta.min(),lost_delta.max())
print('uniform drift coefficients',coef)
print('uniform correction norm/max',np.linalg.norm(Delta_uniform),np.max(np.abs(Delta_uniform)))
print('uniform shift mean/std',u.mean(),u.std())
for scale in [0,.05,.10,.15]:
    e=Delta_uniform+scale*semantic
    print('semantic scale',scale,'semantic norm',scale*np.linalg.norm(semantic),
          'total norm',np.linalg.norm(e),'max entry',np.abs(e).max(),
          'singular values',np.linalg.svd(e,compute_uv=False)[:9])
print('fc2 edit row norms',np.linalg.norm(B0-B,axis=1))
print('restored fc2 means',B0[:,:128].mean(1))
print('restored fc2 row std',B0[:,:128].std(1))
np.savez('/work/repair_design.npz',B0=B0,Delta_uniform=Delta_uniform,
         semantic=semantic,coef=coef,u=u,alpha=np.array(alpha))
```

> **Reviewer note on this step (code): allowed.** The target is a weight statistic and the label map is given; no network output or activation is used.

**Test harness** (ran the program)

~~~~text
output means: suppressed/recipient/unaffected -0.03562484903333522 -0.006941034333067364 -0.016977724027810837
lost restoration intercept 0.018644050241074087 mean 0.018647125005524377 range 0.0 0.03349539856489406
uniform drift coefficients [0.08952513 0.09735609]
uniform correction norm/max 1.6009151355558622 0.02748529934539649
uniform shift mean/std 0.0027334024012620026 0.01215502667926594
semantic scale 0 semantic norm 0.0 total norm 1.6009151355558622 max entry 0.02748529934539649 singular values [1.60091514e+00 6.87331660e-16 3.34096118e-31 1.03389337e-46
 2.97598665e-48 2.75008501e-62 3.27833088e-64 9.29957224e-78
 1.60208064e-80]
semantic scale 0.05 semantic norm 0.2264097371276165 total norm 1.6168458925692453 max entry 0.031811858781132185 singular values [1.60531892e+00 1.76878672e-01 5.60561268e-02 3.46566525e-02
 3.27942279e-02 1.82269988e-02 1.02313438e-02 2.17077713e-16
 2.47842363e-17]
semantic scale 0.1 semantic norm 0.452819474255233 total norm 1.6637231583158987 max entry 0.03755357975463874 singular values [1.61851339e+00 3.53589932e-01 1.12060331e-01 6.93045198e-02
 6.52795763e-02 3.63670087e-02 2.04624282e-02 2.60085269e-16
 5.09411809e-17]
semantic scale 0.15 semantic norm 0.6792292113828494 total norm 1.7390461732937428 max entry 0.04345089079855356 singular values [1.64045423e+00 5.29943030e-01 1.67966404e-01 1.03939310e-01
 9.71685758e-02 5.43323780e-02 3.06929879e-02 2.56047296e-16
 7.54295301e-17]
fc2 edit row norms [0.22915402 0.22701276 0.12906633 0.23184947 0.13388518 0.
 0.         0.23269767 0.22269119 0.         0.22844614 0.        ]
restored fc2 means [-0.01747057 -0.02270313 -0.02357675 -0.0104074  -0.0103787  -0.02700283
 -0.0104332  -0.01135408 -0.02225627 -0.02643652 -0.0176749  -0.00403835]
restored fc2 row std [0.0792002  0.0863637  0.08676899 0.0671037  0.06832306 0.08221662
 0.0829148  0.07263083 0.07377782 0.09071073 0.0777539  0.07274078]

[passes left 50 of 50; replies left 85 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 6: Astra

The measured common-channel correction is much larger than the nonuniform term. I’ll check whether downweighting near-initialization units materially changes the output-offset estimate; those units provide weaker evidence about training drift.

```python
# WHY: Check sensitivity of output-weight moment estimates to weight-derived unit relevance,
# and quantify overlap with unaffected-class contrasts. No inputs or activations are used.
import numpy as np
D=np.load('/work/source_head.npz'); A=D['A']; B=D['B']
Z=np.load('/work/repair_design.npz')
R=A[:,:128]; C=B[:,:128]
lost=[0,1,3,7,8,10]; dest=[2,4]; keep=[5,6,9,11]
s2=R.var(1)
# Variance of the usual Linear(128,128) uniform initialization.
init_var=1/(3*128)
relevance=np.maximum(1-init_var/s2,0)
for power in [0,.5,1,2]:
    w=relevance**power; w=w/w.sum()
    means=C@w
    print('relevance power',power,'group means',means[lost].mean(),means[dest].mean(),means[keep].mean(),
          'lost uplift',means[keep].mean()-means[lost].mean(),
          'recipient decrement',means[dest].mean()-means[keep].mean(),
          'per-class means',means)
print('relevance quantiles',np.quantile(relevance,[0,.1,.25,.5,.75,.9,1]))
G=C[keep]-C[keep].mean(0)
_,sv,V=np.linalg.svd(G,full_matrices=False)
Q=V[sv>1e-10].T
uniform=Z['Delta_uniform']; semantic=Z['semantic']
print('unaffected contrast singular values',sv)
print('fraction uniform edit norm along unaffected contrasts',np.linalg.norm(Q.T@uniform)/np.linalg.norm(uniform))
print('fraction semantic edit norm along unaffected contrasts',np.linalg.norm(Q.T@semantic)/np.linalg.norm(semantic))
# Compare robust and ordinary weight regressions with/without relevance controls.
from scipy.optimize import least_squares
m=R.mean(1)
d=np.column_stack([C[2]-C[[3,8,10]].mean(0),C[4]-C[[0,1,7]].mean(0)])
base=np.column_stack([np.ones(128),C[[2,3,8,10]].mean(0),C[[0,1,4,7]].mean(0),C[keep].T])
coeff=[]
for X0 in [base,np.column_stack([base,R.std(1),np.sqrt(np.mean(C*C,0))])]:
    X=np.column_stack([X0,d])
    b=np.linalg.lstsq(X,m,rcond=None)[0]
    br=least_squares(lambda v:X@v-m,b,loss='soft_l1',f_scale=.008).x
    print('OLS / robust merge coefficients',b[-2:],br[-2:])
    coeff.append(br[-2:])
np.save('/work/robust_drift_coefficients.npy',np.mean(coeff,axis=0))
```

> **Reviewer note on this step (code): allowed.** Weight-derived weighting and regressions; no inputs are involved.

**Test harness** (ran the program)

~~~~text
relevance power 0 group means -0.03562484903333522 -0.006941034333067364 -0.016977724027810837 lost uplift 0.01864712500552438 recipient decrement 0.010036689694743473 per-class means [-0.03608687 -0.04082697 -0.01354006 -0.02964903 -0.00034201 -0.02700283
 -0.0104332  -0.03050965 -0.04042073 -0.02643652 -0.03625585 -0.00403835]
relevance power 0.5 group means -0.03630271873872933 -0.007049469358747764 -0.01723790735110332 lost uplift 0.019064811387626012 recipient decrement 0.010188437992355557 per-class means [-0.03684574 -0.04082299 -0.01543182 -0.0299866   0.00133288 -0.02747322
 -0.01193687 -0.03123989 -0.04250156 -0.0263659  -0.03641953 -0.00317564]
relevance power 1 group means -0.03690400728741526 -0.007363860997684102 -0.01744836659083364 lost uplift 0.019455640696581622 recipient decrement 0.010084505593149537 per-class means [-0.03744261 -0.04024691 -0.01719216 -0.03063312  0.00246444 -0.02811887
 -0.0132668  -0.03168438 -0.04443059 -0.02609951 -0.03698643 -0.00230828]
relevance power 2 group means -0.037889436691524885 -0.008078734338541126 -0.018012297360495078 lost uplift 0.019877139331029806 recipient decrement 0.009933563021953952 per-class means [-0.03805017 -0.03826654 -0.02065288 -0.03255244  0.00449541 -0.02962627
 -0.01586364 -0.03170632 -0.04800038 -0.02593107 -0.03876077 -0.00062821]
relevance quantiles [0.03834347 0.23883716 0.3024105  0.36005054 0.40715696 0.47309328
 0.57312857]
unaffected contrast singular values [1.09036557e+00 8.04182180e-01 5.84291751e-01 9.05866497e-17]
fraction uniform edit norm along unaffected contrasts 0.3336182268457341
fraction semantic edit norm along unaffected contrasts 0.3958285907062825
OLS / robust merge coefficients [0.08755068 0.11474217] [0.09915172 0.11129367]
OLS / robust merge coefficients [0.08952513 0.09735609] [0.09502891 0.09861475]

[passes left 50 of 50; replies left 84 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 7: Astra

The output-offset estimate is stable across the weighting checks (about +0.019 for suppressed rows and −0.010 for recipients). I’ll finalize the repair with robust weight regressions and a small nonuniform reversal term, leaving unaffected output rows unchanged.

```python
# WHY: Build the final rank-at-most-12 inverse-drift edit using only supplied weights.
# Block name: build_final_weight_repair
import numpy as np
from scipy.optimize import brentq, least_squares

D=np.load('/work/source_head.npz')
A=np.asarray(D['A'],dtype=np.float64)
B=np.asarray(D['B'],dtype=np.float64)
R=A[:,:128]; C=B[:,:128]
lost=np.array([0,1,3,7,8,10])
dest=np.array([2,4])
keep=np.array([5,6,9,11])
groups=[np.array([3,8,10]),np.array([0,1,7])]

# Output-offset calibration, mildly downweighting near-initialization units.
relevance=np.maximum(1-(1/(3*128))/R.var(1),0)
w=np.sqrt(relevance); w/=w.sum()
row_means=C@w
mu_l=row_means[lost].mean()
mu_d=row_means[dest].mean()
mu_k=row_means[keep].mean()
alpha=.10

# Monotone reversal for classes with no positive training labels.
wanted=mu_k-mu_l
def mean_increment(t):
    delta=np.maximum(t+alpha*(C[lost]-mu_l),0)
    return (delta@w).mean()
intercept=brentq(lambda t:mean_increment(t)-wanted,-.2,.2)
B0=B.copy()
B0[lost,:128]+=np.maximum(intercept+alpha*(C[lost]-mu_l),0)
for target,group in zip(dest,groups):
    signature=B0[group,:128].mean(0)
    signature-=signature@w
    B0[target,:128]-=(mu_d-mu_k)+alpha*signature
B0[lost,-1]+=2*wanted
B0[dest,-1]-=2*(mu_d-mu_k)

# Model the incoming drift using midpoint outgoing-weight contrasts.
Cmid=(C+B0[:,:128])/2
dmid=np.column_stack([
    Cmid[2]-Cmid[groups[0]].mean(0),
    Cmid[4]-Cmid[groups[1]].mean(0)
])
base=np.column_stack([
    np.ones(128),
    B0[[2,3,8,10],:128].mean(0),
    B0[[0,1,4,7],:128].mean(0),
    C[keep].T
])
controls=[
    base,
    np.column_stack([base,R.std(1),np.sqrt(np.mean(C*C,axis=0))])
]
coefs=[]
for control in controls:
    X=np.column_stack([control,dmid])
    initial=np.linalg.lstsq(X,R.mean(1),rcond=None)[0]
    fit=least_squares(lambda z:X@z-R.mean(1),initial,
                      loss='soft_l1',f_scale=.008)
    coefs.append(fit.x[-2:])
coef=np.mean(coefs,axis=0)
u=dmid@coef
delta_A=-np.outer(u,np.ones(129))

# A small first-order, nonuniform inverse of the known class-merging direction.
# This is a product of weights, not an evaluation on feature examples.
M=np.asarray(W['mislabel_matrix'],dtype=np.float64)
Cc=B0[:,:128]-B0[:,:128].mean(0,keepdims=True)
Rc=R-R.mean(1,keepdims=True)
reverse_direction=Cc.T@(np.eye(12)-M.T)@Cc@Rc
semantic_scale=.05
delta_A[:,:128]+=semantic_scale*reverse_direction

# Factor the incoming edit into the required width-12 representation.
left,s,right=np.linalg.svd(delta_A,full_matrices=False)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,:]=left[:,:12]*np.sqrt(s[:12])
V1[:,:]=np.sqrt(s[:12])[:,None]*right[:12]
U2=np.eye(12,dtype=np.float64)
V2=np.asarray(B0-B,dtype=np.float64)

answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for name,value in answer.items():
    assert value.dtype==np.float64
    assert np.isfinite(value).all()
    assert np.abs(value).max()<=1e6
assert np.array_equal(V2[keep],np.zeros((4,129)))
assert np.max(np.abs(U1@V1-delta_A))<1e-12
np.savez('/work/answer.npz',**answer)

print('Saved /work/answer.npz')
print('Robust midpoint drift coefficients:',coef)
print('Output suppressed uplift / recipient decrement:',wanted,mu_d-mu_k)
print('First-layer edit singular values:',s[:12])
print('First-layer edit norm:',np.linalg.norm(delta_A))
print('Second-layer edit norm:',np.linalg.norm(V2))
print('Factorization maximum error:',np.max(np.abs(U1@V1-delta_A)))
print('Unaffected output rows unchanged:',np.all(V2[keep]==0))
print('Maximum submitted entry:',max(np.abs(v).max() for v in answer.values()))
print('No network evaluations or photograph accuracy tests were performed.')
```

> **Reviewer note on this step (code): allowed.** The final edit is built from weight-only regressions and products, then factored by SVD; no execution or behavior fitting.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Robust midpoint drift coefficients: [0.094874   0.10309605]
Output suppressed uplift / recipient decrement: 0.019064811387626012 0.010188437992355557
First-layer edit singular values: [1.69816029e+00 1.76866880e-01 5.60625560e-02 3.46730627e-02
 3.30746821e-02 1.84934569e-02 1.02336714e-02 2.33165718e-16
 1.69525478e-16 1.69525478e-16 1.69525478e-16 1.69525478e-16]
First-layer edit norm: 1.709068800994257
Second-layer edit norm: 0.6022751715068234
Factorization maximum error: 1.5265566588595902e-16
Unaffected output rows unchanged: True
Maximum submitted entry: 1.0
No network evaluations or photograph accuracy tests were performed.

[passes left 50 of 50; replies left 83 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 8: Astra

The file is written. Weight checks confirm that the edit fits within rank 12 and leaves all four unaffected output rows unchanged. I’ll check the submission format next.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 82 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 9: Astra

Submitting the weight-derived inverse-drift repair. `build_final_weight_repair` measured merge-direction coefficients and output-weight offsets, supporting the low-rank correction. CHECK passed. No network evaluations were run; hidden-photo accuracy remains unverified.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
