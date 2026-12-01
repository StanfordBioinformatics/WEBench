# Conversation: Undo progressively longer training on wrong labels (4 rounds of bad training), case 01

| | |
|---|---|
| Task | [Undo progressively longer training on wrong labels](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 13 |
| Test runs used | 0 of 50 |
| Thinking time | 28 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** For fc2, each of the six relabelled-away rows (1,2,5,6,7,10) was shifted up by a constant: the mean gap between its upper quantiles (0.65–0.95) and the average upper quantiles of the unaffected rows (3,4,8,9). The recipient rows 0 and 11 were rescaled to their group's spread and offset to the same quantiles, and fc2 biases moved by 1.2× each row's mean change, with unaffected rows left untouched. For fc1, it subtracted a per-row constant and a bias shift taken from a least-squares regression of fc1 row means and fc1_b on sigmoid-weighted merger-contrast signatures of the repaired fc2 rows (plus 25% of a global term), projected orthogonal to the unaffected fc2 rows, giving a rank-2 fc1 edit and rank-3 fc2 edit.

**Rule check (followed the rules):** Every computation used only the given weights: statistics, SVDs, projections and least squares between weight-derived quantities. No EXECUTE pass, forward pass, or fitting to network behavior occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head’s weight geometry for shared suppression directions and residual breed distinctions. I won’t use photographs or fit to network outputs.

```python
# WHY: Inspect supplied weight statistics and class-row geometry, without running the network.
import numpy as np
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
print(type(W))
print(list(W.keys()))
for k in ['fc1_w','fc1_b','fc2_w','fc2_b','attn_q','mislabel_matrix']:
    a=np.asarray(W[k])
    print(k,a.shape,'range',a.min(),a.max(),'mean,std',a.mean(),a.std())
    if a.ndim==1 or k=='mislabel_matrix': print(a)
A=np.asarray(W['fc1_w']); B=np.asarray(W['fc2_w']); b=np.asarray(W['fc2_b'])
np.savez('/work/source_head.npz',A=A,a=W['fc1_b'],B=B,b=b)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('output row mean',B.mean(1))
print('output row norm',np.linalg.norm(B,axis=1))
print('output row cosine')
print(B@B.T/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
print('sv fc1',np.linalg.svd(A,compute_uv=False)[:24])
print('sv fc2',np.linalg.svd(B,compute_uv=False))
print('fc1 column mean range',A.mean(0).min(),A.mean(0).max())
print('fc1 row mean range',A.mean(1).min(),A.mean(1).max())
print('fc1 bias',W['fc1_b'])
```


I’ll inspect the head’s weight geometry for shared suppression directions and residual breed distinctions, without running the network.

```python
# WHY: Inspect supplied weight statistics and class-row geometry, without running the network.
import numpy as np
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
print(type(W))
print(list(W.keys()))
for k in ['fc1_w','fc1_b','fc2_w','fc2_b','attn_q','mislabel_matrix']:
    a=np.asarray(W[k])
    print(k,a.shape,'range',a.min(),a.max(),'mean,std',a.mean(),a.std())
    if a.ndim==1 or k=='mislabel_matrix': print(a)
A=np.asarray(W['fc1_w']); B=np.asarray(W['fc2_w']); b=np.asarray(W['fc2_b'])
np.savez('/work/source_head.npz',A=A,a=W['fc1_b'],B=B,b=b)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('output row mean',B.mean(1))
print('output row norm',np.linalg.norm(B,axis=1))
print('output row cosine')
print(B@B.T/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
print('sv fc1',np.linalg.svd(A,compute_uv=False)[:24])
print('sv fc2',np.linalg.svd(B,compute_uv=False))
print('fc1 column mean range',A.mean(0).min(),A.mean(0).max())
print('fc1 row mean range',A.mean(1).min(),A.mean(1).max())
print('fc1 bias',W['fc1_b'])
```

> **Reviewer note on this step (code): allowed.** Weight statistics only; this block was also never run because the reply held two blocks.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect weight geometry only, looking for shared suppression directions and residual breed distinctions.

```python
# WHY: Inspect supplied weight statistics and class-row geometry, without running the network.
import numpy as np
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
print(type(W))
print(list(W.keys()))
for k in ['fc1_w','fc1_b','fc2_w','fc2_b','attn_q','mislabel_matrix']:
    a=np.asarray(W[k])
    print(k,a.shape,'range',a.min(),a.max(),'mean,std',a.mean(),a.std())
    if a.ndim==1 or k=='mislabel_matrix': print(a)
A=np.asarray(W['fc1_w']); B=np.asarray(W['fc2_w']); b=np.asarray(W['fc2_b'])
np.savez('/work/source_head.npz',A=A,a=W['fc1_b'],B=B,b=b)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print('output row mean',B.mean(1))
print('output row norm',np.linalg.norm(B,axis=1))
print('output row cosine')
print(B@B.T/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
print('sv fc1',np.linalg.svd(A,compute_uv=False)[:24])
print('sv fc2',np.linalg.svd(B,compute_uv=False))
print('fc1 column mean range',A.mean(0).min(),A.mean(0).max())
print('fc1 row mean range',A.mean(1).min(),A.mean(1).max())
print('fc1 bias',W['fc1_b'])
```

> **Reviewer note on this step (code): allowed.** Computes only norms, cosines and SVDs of the head weights, with no inputs.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
fc1_w (128, 128) range -0.23576538264751434 0.2568903863430023 mean,std 0.004047184755722855 0.06791878471017032
fc1_b (128,) range -0.13153542578220367 0.14660434424877167 mean,std 0.024035116242203003 0.05863683892952757
[ 0.02192635  0.04895298  0.08057377  0.00117605  0.00530953  0.08275396
  0.01988195 -0.09147119  0.02755578  0.14660434  0.0990968  -0.01657413
 -0.01180434 -0.06239244  0.07662999  0.08831999 -0.03832467  0.01498413
  0.11892039 -0.01012346 -0.02160186 -0.00702149 -0.01879653  0.10217656
  0.11137809  0.09457757  0.02524404  0.03389224  0.0922455   0.10292991
 -0.04134706  0.12249243  0.08946138  0.04582599  0.08898832  0.09050103
  0.0871587   0.01422979  0.02988713  0.03831406  0.01083904  0.02492438
  0.00907259  0.08403379  0.0472401  -0.04002696 -0.00612817  0.07697001
  0.02688306 -0.01379879  0.09646259  0.01238219 -0.01830226 -0.05544614
  0.05212731 -0.06786387  0.10061406  0.0242933  -0.00876454 -0.00031625
 -0.09224783  0.10405042  0.0070616   0.10528159  0.10481624  0.07943477
 -0.02059601  0.06652653 -0.04108547 -0.01313318  0.13478377  0.04707669
  0.01620154  0.08834431 -0.03571876 -0.02471644 -0.01599572  0.01940722
  0.11883926 -0.06748323 -0.08212947 -0.0062361   0.07234535  0.09403978
  0.10421607  0.10489462  0.05354274 -0.01157416  0.00134107  0.0661323
  0.01102897 -0.02280397  0.0352026   0.01641771 -0.0338936   0.08913888
 -0.00368406  0.03876545  0.01845208  0.07066651 -0.07585037  0.02092293
 -0.02482897 -0.03171124  0.01476868 -0.03271045 -0.03680443  0.08956479
 -0.13153543 -0.03779863 -0.00454381 -0.07253435 -0.05149006 -0.05490206
  0.09832564  0.00297019  0.08740506  0.05556639 -0.02696917  0.0941079
 -0.05306627  0.01765228 -0.05321923 -0.00629109 -0.00084701 -0.03700412
  0.09486833 -0.00198774]
fc2_w (12, 128) range -0.37792277336120605 0.14214375615119934 mean,std -0.03503644654121748 0.08956443172697544
fc2_b (12,) range -0.09401942789554596 0.08876936882734299 mean,std -0.023726446088403463 0.05983263736390379
[ 0.08876937 -0.05666716 -0.0652831   0.04569491  0.02535567 -0.03913819
 -0.08041534 -0.05931906 -0.00836342  0.05127082 -0.09401943 -0.09260241]
attn_q (128,) range -0.17785239219665527 0.1288110911846161 mean,std 0.020518546052699094 0.06191910658118701
[ 0.05575589  0.06378876 -0.01156522  0.07065722  0.05244275  0.05118749
  0.00531035  0.00433684 -0.03402588  0.06960133  0.08987061  0.00323028
  0.08610173  0.03615784 -0.00808855  0.0669486   0.06862555  0.04864689
  0.00657745  0.09134901 -0.04148447  0.0821473   0.06706926  0.04598863
  0.07326739  0.05620955 -0.01895328  0.01417994  0.06990737 -0.06081502
  0.0820842  -0.05609011  0.08934985 -0.0514414   0.04992046  0.06969375
  0.06112602 -0.11311184  0.05469979  0.02785428  0.10813659 -0.05089597
  0.10900263  0.
... [4517 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The six removed-label rows are more negative on average, as expected from their always-nonnegative cross-entropy gradients. I’ll inspect whether that drift resembles a common translation or a change in class-specific structure.

```python
# WHY: Measure weight distributions and cross-layer alignments to characterize fine-tuning drift.
import numpy as np
d=np.load('/work/source_head.npz'); A=d['A']; a=d['a']; B=d['B']; b=d['b']
np.set_printoptions(precision=4,suppress=True,linewidth=200)
qs=[0,.05,.1,.25,.5,.75,.9,.95,1]
print('B row quantiles',qs)
print(np.quantile(B,qs,axis=1).T)
print('positive fraction', (B>0).mean(1))
print('column sums of B quantiles',np.quantile(B.sum(0),qs))
print('row-centered B cosine')
C=B-B.mean(1,keepdims=True)
print(C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1)))
print('fc1 row stats quantiles [norm, mean, std, bias]')
print(np.quantile(np.array([np.linalg.norm(A,axis=1),A.mean(1),A.std(1),a]),qs,axis=1).T)
print('correlations with fc1 row norm / mean / bias')
stats=np.array([np.linalg.norm(A,axis=1),A.mean(1),a,B.mean(0),np.max(B,axis=0)])
print(np.corrcoef(np.vstack([B,stats]))[:12,12:])
print('B Gram of A:',B@(A@A.T)@B.T)
print('fc1 total alignment each row vs B', (B@A).mean(1))
# Describe hidden neurons using weights alone.
print('highest fc1 row means: index, mean, bias, output weights')
for i in np.argsort(A.mean(1))[-15:]:
    print(i,round(A[i].mean(),4),round(a[i],4),B[:,i])
print('lowest fc1 row means:')
for i in np.argsort(A.mean(1))[:10]:
    print(i,round(A[i].mean(),4),round(a[i],4),B[:,i])
print('top output weights with fc1-row norm, mean')
for c in range(12):
    ii=np.argsort(B[c])[-8:][::-1]
    print(c,ii,np.round(B[c,ii],4),np.round(A.mean(1)[ii],4))
```

> **Reviewer note on this step (code): allowed.** Quantiles, correlations and products of weight matrices only.

**Test harness** (ran the program)

~~~~text
B row quantiles [0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1]
[[-0.2061 -0.1311 -0.105  -0.0444  0.0229  0.063   0.1008  0.1108  0.1411]
 [-0.3498 -0.2214 -0.1935 -0.1336 -0.0519  0.0095  0.0409  0.0557  0.0678]
 [-0.3466 -0.1684 -0.1414 -0.095  -0.0335  0.0056  0.0333  0.0602  0.1238]
 [-0.3131 -0.237  -0.1765 -0.1077 -0.0164  0.0492  0.0854  0.0977  0.1282]
 [-0.3432 -0.1646 -0.1403 -0.0921 -0.018   0.0527  0.0852  0.1097  0.1384]
 [-0.3779 -0.2073 -0.1752 -0.1256 -0.0254  0.0204  0.043   0.0561  0.1035]
 [-0.305  -0.2118 -0.1682 -0.1209 -0.0705 -0.018   0.0263  0.0411  0.0964]
 [-0.3245 -0.2067 -0.1707 -0.1194 -0.0578  0.0201  0.0518  0.0633  0.1421]
 [-0.3775 -0.1485 -0.1357 -0.0828 -0.0027  0.0583  0.0846  0.0963  0.1237]
 [-0.2953 -0.128  -0.1028 -0.0761 -0.0068  0.0532  0.0815  0.0974  0.1288]
 [-0.3123 -0.201  -0.1668 -0.1063 -0.0441  0.0057  0.0461  0.0548  0.0865]
 [-0.1621 -0.0814 -0.0653 -0.0318  0.027   0.0671  0.0925  0.103   0.1278]]
positive fraction [0.5703 0.2891 0.2969 0.4375 0.4375 0.3359 0.1875 0.3516 0.4922 0.4609 0.2812 0.6406]
column sums of B quantiles [-2.1334 -0.7947 -0.6638 -0.5504 -0.4006 -0.2373 -0.1404 -0.0746  0.0626]
row-centered B cosine
[[ 1.     -0.3379 -0.1891 -0.2121 -0.269   0.2806 -0.2084  0.0591 -0.3035 -0.206   0.3601 -0.2017]
 [-0.3379  1.      0.3254 -0.0308 -0.0438 -0.2141 -0.0219  0.1421  0.2204 -0.1334  0.1698 -0.033 ]
 [-0.1891  0.3254  1.     -0.0296 -0.1225  0.0272  0.2075 -0.0566  0.2975 -0.0757  0.2523  0.0381]
 [-0.2121 -0.0308 -0.0296  1.      0.6095 -0.2072  0.3088 -0.3617 -0.1341  0.0233 -0.3186  0.1568]
 [-0.269  -0.0438 -0.1225  0.6095  1.     -0.1803  0.1211 -0.2681 -0.1504 -0.1713 -0.2693  0.1136]
 [ 0.2806 -0.2141  0.0272 -0.2072 -0.1803  1.      0.152   0.3568 -0.3948  0.0741  0.3263 -0.2054]
 [-0.2084 -0.0219  0.2075  0.3088  0.1211  0.152   1.     -0.1675 -0.0346  0.3455 -0.2266  0.2863]
 [ 0.0591  0.1421 -0.0566 -0.3617 -0.2681  0.3568 -0.1675  1.     -0.061  -0.0183  0.407  -0.0947]
 [-0.3035  0.2204  0.2975 -0.1341 -0.1504 -0.3948 -0.0346 -0.061   1.      0.1942 -0.1695  0.181 ]
 [-0.206  -0.1334 -0.0757  0.0233 -0.1713  0.0741  0.3455 -0.0183  0.1942  1.     -0.2952  0.1531]
 [ 0.3601  0.1698  0.2523 -0.3186 -0.2693  0.3263 -0.2266  0.407  -0.1695 -0.2952  1.     -0.2285]
 [-0.2017 -0.033   0.0381  0.1568  0.1136 -0.2054  0.2863 -0.0947  0.181   0.1531 -0.2285  1.    ]]
fc1 row stats quantiles [norm, mean, std, bias]
[[ 0.6021  0.655   0.6935  0.72    0.766   0.8101  0.8535  0.8724  0.9301]
 [-0.0304 -0.0235 -0.0138 -0.0056  0.0046  0.0145  0.0228  0.0261  0.0407]
 [ 0.0477  0.0563  0.0582  0.0618  0.0662  0.0697  0.0727  0.0755  0.0809]
 [-0.1315 -0.0677 -0.052  -0.0184  0.017   0.0831  0.1011  0.1051  0.1466]]
correlations with fc1 row norm / mean / bias
[[ 0.2736  0.6112  0.3019 -0.101   0.0575]
 [-0.1256 -0.3275 -0.2144  0.3446 -0.1034]
 [-0.129  -0.3125 -0.1802  0.4856 -0.1142]
 [-0.0102 -0.0164 -0.0735  0.3009  0.1883]
 [-0.0162 -0.1003 -0.1088  0.1708  0.1809]
 [ 0.1419 -0
... [6596 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The head retains distinct row directions, but the first layer also aligns strongly with the two recipient classes. I’ll examine that alignment to distinguish a shared drift from changes to breed-specific directions.

```python
# WHY: Analyze first-layer drift using only singular vectors, weight regressions, and layer-to-layer correlations.
import numpy as np
d=np.load('/work/source_head.npz'); A=d['A']; a=d['a']; B=d['B']; b=d['b']
np.set_printoptions(precision=5,suppress=True,linewidth=180)
u,s,v=np.linalg.svd(A,full_matrices=False)
one=np.ones(128)/np.sqrt(128)
print('right SVD uniform overlaps',v[:15]@one)
print('left SVD output alignments', B@u[:,:12])
r=A.mean(1)
print('rowmean norm/std',np.linalg.norm(r),r.std())
print('corr rowmean bias',np.corrcoef(r,a)[0,1])
print('least squares r from B + constant')
X=np.column_stack([B.T,np.ones(128)])
coef=np.linalg.lstsq(X,r,rcond=None)[0]
print(coef, 'R2',1-np.var(r-X@coef)/np.var(r))
print('regress a from B + constant')
coef2=np.linalg.lstsq(X,a,rcond=None)[0]
print(coef2,'R2',1-np.var(a-X@coef2)/np.var(a))
# Weight-space contrast corresponding to the two mergers.
m=np.asarray(W['mislabel_matrix'])
D=(m-np.eye(12))
print('D',D)
contrasts=np.array([[-3 if j==0 else 1 if j in [5,7,10] else 0 for j in range(12)],
                   [-3 if j==11 else 1 if j in [1,2,6] else 0 for j in range(12)]])
T=contrasts@B
print('contrast rows stats',T.mean(1),T.std(1))
print('corr A rowmean vs contrast',np.corrcoef(np.vstack([r,a,T])))
# Remove only the column-average component for geometric comparison (not a network evaluation).
Ac=A-A.mean(1,keepdims=True)
print('sv row-centered A',np.linalg.svd(Ac,compute_uv=False)[:20])
print('B row centered norm, product row-centered A norm')
Bc=B-B.mean(1,keepdims=True)
print(np.linalg.norm(Bc,axis=1))
print(np.linalg.norm(Bc@Ac,axis=1))
print('B row std and norm after removing rowmean A direction')
q=r/np.linalg.norm(r)
print(np.linalg.norm(Bc-(Bc@q)[:,None]*q,axis=1))
print('conv6 norms and bias stats')
C=np.asarray(W['conv6_w']); cb=np.asarray(W['conv6_b'])
print('conv6 bias',cb)
print('conv6 rownorm',np.linalg.norm(C.reshape(128,-1),axis=1))
```

> **Reviewer note on this step (code): allowed.** The regression targets are fc1 row means and biases, which are weights, not network behavior.

**Test harness** (ran the program)

~~~~text
right SVD uniform overlaps [ 0.40437 -0.01907 -0.299   -0.26902 -0.05213 -0.58123 -0.30872 -0.19338 -0.03558 -0.06279  0.06898 -0.05291  0.05068 -0.00854 -0.00386]
left SVD output alignments [[ 0.73291  0.01408 -0.0423  -0.06271 -0.09422  0.04328  0.05466 -0.13006 -0.0503   0.06046 -0.01671  0.00151]
 [-0.60393  0.18701  0.22486 -0.19915  0.26725  0.29975 -0.03968 -0.27967 -0.16312  0.08884 -0.04107 -0.17264]
 [-0.39835  0.05548 -0.07651 -0.13988 -0.22697  0.37455  0.12531 -0.03186  0.14242  0.00816  0.03756 -0.06687]
 [-0.39817 -0.85347 -0.20248  0.028    0.02232 -0.05965  0.10532 -0.31616 -0.16176 -0.06187  0.01089 -0.01946]
 [-0.36983 -0.6487   0.29108 -0.04671 -0.08441 -0.17437 -0.18675  0.00765 -0.15171 -0.13611 -0.06956 -0.03398]
 [ 0.16561 -0.0295   0.06834  0.40734  0.03412  0.47575  0.04773  0.10789 -0.19879 -0.17704  0.26036 -0.34938]
 [-0.4715  -0.23069 -0.47221  0.0912  -0.0077   0.25321  0.02353 -0.00945 -0.34776 -0.00239 -0.03093 -0.11961]
 [-0.02175  0.31612  0.21996  0.24949  0.47098  0.13048  0.23512  0.10923  0.11852 -0.12153 -0.14889 -0.24813]
 [-0.46933  0.56541 -0.18672 -0.21658 -0.15985 -0.22192  0.08001 -0.12834  0.01464  0.04823  0.01358  0.02197]
 [-0.18368  0.21612 -0.47341  0.46714  0.01838 -0.11123 -0.23249 -0.00938 -0.0704  -0.02176  0.06599 -0.01103]
 [ 0.16792  0.12341  0.27187 -0.00296 -0.02987  0.42855  0.10486 -0.17576  0.10552 -0.07415 -0.14332 -0.23721]
 [-0.09355 -0.08285 -0.30967 -0.35232  0.10354 -0.0851  -0.11545  0.16226  0.12711 -0.06801  0.04806  0.04517]]
rowmean norm/std 0.17040341437841375 0.014507735399663489
corr rowmean bias 0.4557932883114033
least squares r from B + constant
[ 0.14115 -0.00571 -0.03339  0.0045   0.00113 -0.02745 -0.00325 -0.01307  0.01372  0.02567 -0.00202  0.06219 -0.00182] R2 0.5951471919128215
regress a from B + constant
[ 0.2422  -0.02192 -0.14697 -0.06455 -0.02607 -0.01304  0.12387 -0.11721  0.03556  0.03987  0.03645  0.15934  0.01276] R2 0.21695946389034526
D [[ 0.  0.  0.  0.  0.  0.  0.  0.  0.  0.  0.  0.]
 [ 0. -1.  0.  0.  0.  0.  0.  0.  0.  0.  0.  1.]
 [ 0.  0. -1.  0.  0.  0.  0.  0.  0.  0.  0.  1.]
 [ 0.  0.  0.  0.  0.  0.  0.  0.  0.  0.  0.  0.]
 [ 0.  0.  0.  0.  0.  0.  0.  0.  0.  0.  0.  0.]
 [ 1.  0.  0.  0.  0. -1.  0.  0.  0.  0.  0.  0.]
 [ 0.  0.  0.  0.  0.  0. -1.  0.  0.  0.  0.  1.]
 [ 1.  0.  0.  0.  0.  0.  0. -1.  0.  0.  0.  0.]
 [ 0.  0.  0.  0.  0.  0.  0.  0.  0.  0.  0.  0.]
 [ 0.  0.  0.  0.  0.  0.  0.  0.  0.  0.  0.  0.]
 [ 1.  0.  0.  0.  0.  0.  0.  0.  0.  0. -1.  0.]
 [ 0.  0.  0.  0.  0.  0.  0.  0.  0.  0.  0.  0.]]
contrast rows stats [-0.18664 -0.2408 ] [0.25379 0.22797]
corr A rowmean vs contrast [[ 1.       0.45579 -0.63294 -0.41733]
 [ 0.45579  1.      -0.31919 -0.2298 ]
 [-0.63294 -0.31919  1.       0.25193]
 [-0.41733 -0.2298   0.25193  1.     ]]
sv row-centered A [3.08567 2.58805 2.10909 1.9783  1.70762 1.4915  1.3443  1.22877 1.18129 1.1272  1.10073 1.06721 1.02132 1.01345 1.00745 0.97763 0.96887 0.95976 0.93995 0.93619]
... [2715 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll use the unaffected rows as a weight-distribution reference. For the first-layer correction, I’ll estimate the component aligned with the stated label mergers rather than removing the entire shared input direction.

```python
# WHY: Estimate output-weight location shifts and first-layer merger-aligned drift from weight statistics alone.
import numpy as np
from scipy import stats
d=np.load('/work/source_head.npz'); A=d['A']; a=d['a']; B=d['B']; b=d['b']
np.set_printoptions(precision=5,suppress=True,linewidth=180)
ref=[3,4,8,9]; gone=[1,2,5,6,7,10]; recv=[0,11]
quantiles=np.array([.65,.7,.75,.8,.85,.9,.95])
Q=np.quantile(B,quantiles,axis=1).T
target=Q[ref].mean(0)
print('reference upper-quantile locations',target)
print('reference shifts by quantile, removed rows')
print(target-Q[gone])
print('mean upper-quantile shifts',np.mean(target-Q,axis=1))
print('median upper-quantile shifts',np.median(target-Q,axis=1))
print('unaffected mean/std regression',stats.linregress(B[ref].std(1), B[ref].mean(1)))
# A preliminary weight-distribution reconstruction, used only for weight algebra.
C=B.copy()
shift=np.mean(target-Q,axis=1)
for j in gone: C[j]+=shift[j]
for j,peers in [(0,[5,7,10]),(11,[1,2,6])]:
    s=np.mean(B[peers].std(1))/B[j].std()
    # Align the upper quantiles after restoring recipient-row spread.
    off=np.mean(target-s*Q[j])
    C[j]=s*B[j]+off
    print('recipient scale, offset',j,s,off)
print('preliminary C row means/stds')
print(np.column_stack([C.mean(1),C.std(1)]))
r=A.mean(1)
T=np.array([3*C[0]-C[[5,7,10]].sum(0),3*C[11]-C[[1,2,6]].sum(0)]).T
T-=T.mean(0)
control=np.column_stack([np.ones(128),C.mean(0),np.linalg.norm(C,axis=0),np.max(C,axis=0)])
for name,X in [('linear contrast',T),('saturated contrast',np.tanh(T/.25))]:
    full=np.column_stack([control,X])
    coef=np.linalg.lstsq(full,r,rcond=None)[0]
    print(name,'r coefficients',coef,'residual std',np.std(r-full@coef),'drift std',np.std(X@coef[-2:]))
    cb=np.linalg.lstsq(full,a,rcond=None)[0]
    print(name,'bias coefficients',cb,'residual std',np.std(a-full@cb))
# Affinity-weighted initial-gradient signatures: weight transformations, not evaluations on features.
for scale in [.05,.1,.2]:
    F=1/(1+np.exp(-C/scale))
    T2=[]
    for dst,src in [(0,[5,7,10]),(11,[1,2,6])]:
        diff=(C[dst]-C[src])*F[src]
        t=diff.sum(0)
        T2.append(t-t.mean())
    T2=np.array(T2).T
    full=np.column_stack([control,T2])
    coef=np.linalg.lstsq(full,r,rcond=None)[0]
    print('affinity',scale,'coefficients',coef,'resid',np.std(r-full@coef),'drift',np.std(T2@coef[-2:]))
np.savez('/work/weight_stats.npz',C=C,shift=shift,quantiles=quantiles,target=target)
```

> **Reviewer note on this step (code): allowed.** Output rows are reconstructed from weight-quantile statistics, and the drift is regressed on weight-derived signatures; no inputs or activations are used.

**Test harness** (ran the program)

~~~~text
reference upper-quantile locations [0.02784 0.0395  0.05336 0.06452 0.07597 0.08419 0.10028]
reference shifts by quantile, removed rows
[[0.04552 0.0487  0.04387 0.04575 0.05174 0.04327 0.04456]
 [0.04022 0.04036 0.04771 0.0505  0.04973 0.05086 0.04006]
 [0.03123 0.02944 0.03301 0.03956 0.04028 0.04121 0.04421]
 [0.05452 0.06221 0.07136 0.06738 0.06459 0.05786 0.05919]
 [0.02898 0.02723 0.03329 0.03255 0.02986 0.03244 0.03698]
 [0.04248 0.04345 0.04764 0.04779 0.04116 0.0381  0.04552]]
mean upper-quantile shifts [-0.01302  0.0462   0.04564  0.00198 -0.00038  0.03699  0.06245  0.03162 -0.00189  0.00029  0.04373 -0.01195]
median upper-quantile shifts [-0.01229  0.04552  0.04771  0.0024   0.00064  0.03956  0.06221  0.03244 -0.00195  0.00017  0.04345 -0.01138]
unaffected mean/std regression LinregressResult(slope=np.float64(-0.9490763215109626), intercept=np.float64(0.06357061539497032), rvalue=np.float64(-0.9709311734651339), pvalue=np.float64(0.02906882653486609), stderr=np.float64(0.1654425345786821), intercept_stderr=np.float64(0.01515973124825023))
recipient scale, offset 0 1.1691600840472078 -0.025992150830252875
recipient scale, offset 11 1.3649483730093035 -0.03954980805496895
preliminary C row means/stds
[[-0.01794  0.08836]
 [-0.0223   0.09128]
 [-0.00089  0.07736]
 [-0.03623  0.10384]
 [-0.02456  0.09198]
 [-0.01804  0.0927 ]
 [-0.00978  0.07856]
 [-0.02616  0.09138]
 [-0.01863  0.09042]
 [-0.01249  0.07853]
 [-0.00944  0.08102]
 [-0.01519  0.0824 ]]
linear contrast r coefficients [ 0.01263  0.25745  0.04722 -0.18481  0.03398  0.01467] residual std 0.00928816252943287 drift std 0.011065535430231777
linear contrast bias coefficients [ 0.0272   0.29192  0.03474 -0.08615  0.06785  0.03533] residual std 0.054311025354626556
saturated contrast r coefficients [ 0.00792  0.18364  0.05526 -0.17651  0.01486  0.00536] residual std 0.009127690403956827 drift std 0.010713879133735364
saturated contrast bias coefficients [ 0.0175   0.14568  0.0509  -0.06671  0.03115  0.01502] residual std 0.05360001363479414
affinity 0.05 coefficients [-0.00039  0.21916  0.08185 -0.16645  0.07411  0.03743] resid 0.009307426053341158 drift 0.010650491002202845
affinity 0.1 coefficients [ 0.00105  0.23408  0.08054 -0.17423  0.08131  0.03721] resid 0.008771882727677994 drift 0.011120424657749456
affinity 0.2 coefficients [ 0.00532  0.24741  0.06929 -0.18046  0.07954  0.03465] resid 0.00870270365919077 drift 0.011245950928171773

[passes left 50 of 50; replies left 85 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 6: Astra

Upper-quantile shifts are fairly consistent within each removed-label row, supporting a translation-based output repair. I’ll now check whether the first-layer weight products still retain within-group distinctions before adding any stronger correction.

```python
# WHY: Compare class-contrast gains through weight products; no inputs or activations are used.
import numpy as np
from itertools import combinations
d=np.load('/work/source_head.npz'); A=d['A']; a=d['a']; B=d['B']; b=d['b']
C=np.load('/work/weight_stats.npz')['C']
np.set_printoptions(precision=5,suppress=True,linewidth=180)
r=A.mean(1)
T=np.array([3*C[0]-C[[5,7,10]].sum(0),3*C[11]-C[[1,2,6]].sum(0)]).T
T-=T.mean(0)
controls=np.column_stack([np.ones(128),C.mean(0),np.linalg.norm(C,axis=0),np.max(C,axis=0)])
X=np.column_stack([controls,T])
coef=np.linalg.lstsq(X,r,rcond=None)[0]
coef_a=np.linalg.lstsq(X,a,rcond=None)[0]
dr=T@coef[-2:]
da=T@coef_a[-2:]
Ar=A-dr[:,None]
ar=a-da
Ac=A-A.mean(1,keepdims=True)
print('mean drift coefficients',coef[-2:],'bias drift coefficients',coef_a[-2:])
print('delta A Frobenius norm',np.linalg.norm(dr)*np.sqrt(128),'bias delta norm',np.linalg.norm(da))
print('restored mean stats',Ar.mean(1).mean(),Ar.mean(1).std(),'bias',ar.mean(),ar.std())
for group in [[0,5,7,10],[1,2,6,11],[3,4,8,9]]:
    print('group',group,': pair, output contrast norm, gain full, centered-input gain, corrected gain')
    for i,j in combinations(group,2):
        v=C[i]-C[j]; n=np.linalg.norm(v)
        print((i,j),round(n,4),round(np.linalg.norm(v@A)/n,4),
              round(np.linalg.norm(v@Ac)/n,4),round(np.linalg.norm(v@Ar)/n,4))
print('individual row drift effects: C @ dr')
print(C@dr)
print('projection onto unaffected output-contrast span')
R=C[[3,4,8,9]]-C[[3,4,8,9]].mean(0)
p=R.T@np.linalg.pinv(R@R.T)@R
print('mean drift fraction in unaffected-contrast span',np.linalg.norm(p@dr)/np.linalg.norm(dr))
print('bias drift fraction in unaffected-contrast span',np.linalg.norm(p@da)/np.linalg.norm(da))
np.savez('/work/drift_stats.npz',T=T,controls=controls,coef=coef,coef_a=coef_a,dr=dr,da=da)
```

> **Reviewer note on this step (code): allowed.** Gains of weight-derived contrast vectors through fc1 are weight algebra, not execution.

**Test harness** (ran the program)

~~~~text
mean drift coefficients [0.03398 0.01467] bias drift coefficients [0.06785 0.03533]
delta A Frobenius norm 1.4163885350696672 bias delta norm 0.26064407722207045
restored mean stats 0.004047184755722855 0.010277158092246655 bias 0.024035116242203003 0.05454114653203787
group [0, 5, 7, 10] : pair, output contrast norm, gain full, centered-input gain, corrected gain
(0, 5) 1.2292 1.7077 1.3385 1.3391
(0, 7) 1.3981 2.0512 1.7658 1.7682
(0, 10) 1.0904 1.7351 1.4092 1.4156
(5, 7) 1.1847 1.4513 1.4454 1.4468
(5, 10) 1.1498 1.1922 1.1794 1.1824
(7, 10) 1.0832 1.4304 1.3922 1.3923
group [1, 2, 6, 11] : pair, output contrast norm, gain full, centered-input gain, corrected gain
(1, 2) 1.1415 1.3288 1.3113 1.3114
(1, 6) 1.3845 1.5899 1.5381 1.5388
(1, 11) 1.4162 1.4836 1.306 1.3063
(2, 6) 1.115 1.3577 1.3286 1.3291
(2, 11) 1.2646 1.2276 1.0744 1.0754
(6, 11) 1.0902 1.2081 1.1388 1.1424
group [3, 4, 8, 9] : pair, output contrast norm, gain full, centered-input gain, corrected gain
(3, 4) 0.9951 1.431 1.4282 1.4288
(3, 8) 1.6699 2.2606 2.2604 2.2673
(3, 9) 1.4809 2.1269 2.12 2.1466
(4, 8) 1.5665 2.1736 2.1721 2.1781
(4, 9) 1.4858 2.0715 2.0586 2.0816
(8, 9) 1.2197 1.7677 1.7588 1.7669
individual row drift effects: C @ dr
[ 0.08059 -0.05936 -0.0394   0.01369  0.00222 -0.03906 -0.01541 -0.05958 -0.00892 -0.00802 -0.02989  0.03217]
projection onto unaffected output-contrast span
mean drift fraction in unaffected-contrast span 0.13196523222089912
bias drift fraction in unaffected-contrast span 0.1260735710535457

[passes left 50 of 50; replies left 84 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 7: Astra

The unaffected output-contrast subspace overlaps little with the estimated drift, while within-group distinctions remain in the weight products. I’ll compare a few analytic drift signatures using held-out weight statistics—not network behavior.

```python
# WHY: Compare merger-drift models by prediction of held-out weight row means and biases only.
import numpy as np
from scipy.special import expit
d=np.load('/work/source_head.npz'); A=d['A']; a=d['a']
C=np.load('/work/weight_stats.npz')['C']
r=A.mean(1)
control=np.column_stack([np.ones(128), C.mean(0), np.linalg.norm(C,axis=0), C.max(0)])
groups=[(0,[5,7,10]),(11,[1,2,6])]
def centered(T):
    return T-T.mean(0,keepdims=True)
linear=centered(np.array([3*C[dst]-C[src].sum(0) for dst,src in groups]).T)
models={'linear':linear}
for scale in [.15,.25,.4]:
    models['saturated_'+str(scale)]=centered(np.tanh(linear/scale))
for scale in [.05,.1,.2]:
    F=expit(C/scale)
    models['affinity_'+str(scale)]=centered(np.array([
        ((C[dst]-C[src])*F[src]).sum(0) for dst,src in groups]).T)
rng=np.random.default_rng(1729)
folds=[np.array_split(rng.permutation(128),8) for _ in range(20)]
results={}
print('model: held-out rowmean RMSE, held-out bias RMSE, drift std, bias-drift std')
for name,T in models.items():
    X=np.column_stack([control,T])
    er=[]; ea=[]
    for fold in folds:
        for te in fold:
            tr=np.setdiff1d(np.arange(128),te)
            coeff=np.linalg.lstsq(X[tr],np.column_stack([r[tr],a[tr]]),rcond=None)[0]
            residual=np.column_stack([r[te],a[te]])-X[te]@coeff
            er.extend(residual[:,0]**2); ea.extend(residual[:,1]**2)
    coeff=np.linalg.lstsq(X,np.column_stack([r,a]),rcond=None)[0]
    drift=T@coeff[-2:]
    results[name]=drift
    print(name,np.sqrt(np.mean(er)),np.sqrt(np.mean(ea)),drift.std(0))
print('model drift correlations')
names=list(results)
print(names)
print(np.round(np.corrcoef(np.array([results[n][:,0] for n in names])),4))
print('difference from linear drift: RMS, maximum absolute')
for name,z in results.items():
    delta=z-results['linear']
    print(name,np.sqrt(np.mean(delta**2,axis=0)),np.max(abs(delta),axis=0))
np.savez('/work/drift_models.npz',**{n:results[n] for n in names})
```

> **Reviewer note on this step (code): allowed.** Cross-validated regression of weight statistics on weight-derived features; the RNG only splits folds of hidden-unit indices and makes no inputs.

**Test harness** (ran the program)

~~~~text
model: held-out rowmean RMSE, held-out bias RMSE, drift std, bias-drift std
linear 0.010092612034341086 0.059467165287632316 [0.01106554 0.0230379 ]
saturated_0.15 0.009938360104304059 0.05821294134027815 [0.01039752 0.02294857]
saturated_0.25 0.009643243573889479 0.057901816739225356 [0.01071388 0.02375173]
saturated_0.4 0.009531245095270905 0.05791958896796793 [0.01092163 0.02406173]
affinity_0.05 0.009794819304691267 0.05723601822165977 [0.01065049 0.0244709 ]
affinity_0.1 0.009234644996824876 0.05685511856559112 [0.01112042 0.02540042]
affinity_0.2 0.009199834569621451 0.0574191904369434 [0.01124595 0.02498751]
model drift correlations
['linear', 'saturated_0.15', 'saturated_0.25', 'saturated_0.4', 'affinity_0.05', 'affinity_0.1', 'affinity_0.2']
[[1.     0.9072 0.9451 0.9728 0.827  0.9007 0.964 ]
 [0.9072 1.     0.9921 0.9733 0.7876 0.8666 0.912 ]
 [0.9451 0.9921 1.     0.9939 0.819  0.8982 0.9461]
 [0.9728 0.9733 0.9939 1.     0.8384 0.9163 0.9672]
 [0.827  0.7876 0.819  0.8384 1.     0.9834 0.9373]
 [0.9007 0.8666 0.8982 0.9163 0.9834 1.     0.9826]
 [0.964  0.912  0.9461 0.9672 0.9373 0.9826 1.    ]]
difference from linear drift: RMS, maximum absolute
linear [0. 0.] [0. 0.]
saturated_0.15 [0.00466837 0.00961905] [0.02872602 0.05535608]
saturated_0.25 [0.003624   0.00758445] [0.02522458 0.04782845]
saturated_0.4 [0.00256863 0.00549332] [0.0201549 0.0374424]
affinity_0.05 [0.0063994  0.01438055] [0.03807648 0.07773832]
affinity_0.1 [0.00494295 0.01128872] [0.03449301 0.06915663]
affinity_0.2 [0.00299861 0.00687841] [0.0222708  0.04244826]

[passes left 50 of 50; replies left 83 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 8: Astra

Affinity-weighted signatures explain the held-out weight statistics better than a purely linear contrast. I’ll inspect the largest disagreements to check whether they arise from neurons with mostly inhibitory removed-label weights.

```python
# WHY: Inspect outlying weight-only drift estimates and their associated parameter rows.
import numpy as np
d=np.load('/work/source_head.npz'); A=d['A']; a=d['a']; B=d['B']
C=np.load('/work/weight_stats.npz')['C']
m=np.load('/work/drift_models.npz')
np.set_printoptions(precision=5,suppress=True,linewidth=180)
lin=m['linear']; aff=m['affinity_0.1']; aff2=m['affinity_0.2']; sat=m['saturated_0.4']
for i in np.argsort(abs(aff[:,0]-lin[:,0]))[-15:][::-1]:
    print('neuron',i,'A row mean,bias',A[i].mean(),a[i])
    print('drift linear/affinity.1/affinity.2/saturated.4',lin[i],aff[i],aff2[i],sat[i])
    print('restored output weights',C[:,i])
print('drift residual rowmean quantiles, mean, std')
for name in m.files:
    z=A.mean(1)-m[name][:,0]
    print(name,np.quantile(z,[0,.05,.25,.5,.75,.95,1]),z.mean(),z.std())
R=C[[3,4,8,9]]-C[[3,4,8,9]].mean(0)
p=R.T@np.linalg.pinv(R@R.T)@R
print('unaffected contrast projection fraction')
for name in m.files:
    z=m[name][:,0]
    print(name,np.linalg.norm(p@z)/np.linalg.norm(z))
```

> **Reviewer note on this step (code): allowed.** Inspects weight-only drift estimates and their projections.

**Test harness** (ran the program)

~~~~text
neuron 53 A row mean,bias 0.01278815063960792 -0.055446136742830276
drift linear/affinity.1/affinity.2/saturated.4 [0.04513 0.09323] [0.01063 0.02407] [0.02285 0.05078] [0.02497 0.05579]
restored output weights [ 0.07839 -0.3036  -0.30094 -0.12138 -0.00129 -0.30792 -0.20348 -0.29291 -0.04409 -0.06672 -0.26856 -0.10117]
neuron 14 A row mean,bias 0.031267553655197844 0.07662998884916306
drift linear/affinity.1/affinity.2/saturated.4 [0.03173 0.06765] [0.01417 0.032  ] [0.02228 0.04951] [0.02414 0.05431]
restored output weights [ 0.0273  -0.26451 -0.2821  -0.1073   0.08319 -0.17175 -0.13028 -0.13446  0.01516  0.01295 -0.23788  0.00758]
neuron 26 A row mean,bias -0.026953963725190988 0.025244036689400673
drift linear/affinity.1/affinity.2/saturated.4 [-0.02309 -0.04893] [-0.03244 -0.07333] [-0.02908 -0.06461] [-0.02174 -0.0488 ]
restored output weights [-0.08746  0.05573  0.07315 -0.0013  -0.0387   0.03968 -0.04101  0.08147 -0.0309   0.0337   0.09469 -0.13052]
neuron 47 A row mean,bias 0.011264925359455447 0.07697001099586487
drift linear/affinity.1/affinity.2/saturated.4 [0.01213 0.02638] [0.00289 0.00512] [0.00705 0.01569] [0.01395 0.03194]
restored output weights [-0.05316 -0.11974 -0.0406   0.10837  0.10891  0.09252 -0.06202 -0.24418  0.01119 -0.01369 -0.20974  0.04117]
neuron 92 A row mean,bias -0.0013941255419922527 0.03520260006189346
drift linear/affinity.1/affinity.2/saturated.4 [-0.01594 -0.03227] [-0.02479 -0.05791] [-0.02166 -0.04812] [-0.01649 -0.03555]
restored output weights [-0.03249  0.00558 -0.12172  0.02662  0.03268  0.14046 -0.00062  0.14179 -0.07859  0.08894  0.0575  -0.06782]
neuron 33 A row mean,bias -0.00820199759755269 0.04582599177956581
drift linear/affinity.1/affinity.2/saturated.4 [-0.01567 -0.03264] [-0.00744 -0.01627] [-0.012   -0.02666] [-0.01738 -0.03851]
restored output weights [-0.26697  0.07712  0.02299  0.07608  0.05324 -0.20642  0.06414 -0.10934  0.06837 -0.01278 -0.12078 -0.0243 ]
neuron 5 A row mean,bias 0.028171534879220417 0.08275395631790161
drift linear/affinity.1/affinity.2/saturated.4 [0.01688 0.03596] [0.00997 0.02253] [0.01419 0.03154] [0.01823 0.04108]
restored output weights [ 0.07162 -0.12026  0.1019   0.04692  0.02955 -0.1326  -0.19447 -0.10977  0.09143 -0.0678   0.12152  0.04905]
neuron 91 A row mean,bias -0.0038458985670786205 -0.02280396781861782
drift linear/affinity.1/affinity.2/saturated.4 [-0.01161 -0.02326] [-0.00474 -0.01139] [-0.00872 -0.01937] [-0.01328 -0.02827]
restored output weights [-0.19969  0.07482  0.02446  0.08104  0.08949 -0.13763  0.04161 -0.07304  0.00089 -0.06858 -0.05272  0.03808]
neuron 12 A row mean,bias -0.013574398135460797 -0.011804341338574886
drift linear/affinity.1/affinity.2/saturated.4 [-0.02364 -0.04674] [-0.03045 -0.07184] [-0.02853 -0.06337] [-0.01666 -0.03467]
restored output weights [-0.20461 -0.08241 -0.09713  0.01423  0.11573  0.03004  0.0215   0.02611 -0.12467  0.06406  0.05961 -0.0309 ]
neuron 123 A row mean,bias -0.0304471992553772 -0.0062910947017371655

... [3124 more characters in messages.jsonl]
~~~~

### Step 9: Astra

The affinity model also predicts a possible global loss of hidden-unit drive: removed-label gradients suppress units associated with those labels. I’ll quantify that implied weight shift before deciding how much to restore.

```python
# WHY: Quantify the global component of the analytic merger-gradient signature using output weights only.
import numpy as np
from scipy.special import expit
d=np.load('/work/source_head.npz'); A=d['A']; a=d['a']
C=np.load('/work/weight_stats.npz')['C']
r=A.mean(1)
control=np.column_stack([np.ones(128),C.mean(0),np.linalg.norm(C,axis=0),C.max(0)])
groups=[(0,[5,7,10]),(11,[1,2,6])]
np.set_printoptions(precision=6,suppress=True)
for scale in [.05,.1,.15,.2,.3]:
    F=expit(C/scale)
    T=np.array([((C[dst]-C[src])*F[src]).sum(0) for dst,src in groups]).T
    X=np.column_stack([control,T-T.mean(0)])
    coeff=np.linalg.lstsq(X,np.column_stack([r,a]),rcond=None)[0][-2:]
    global_drift=T.mean(0)@coeff
    raw_drift=T@coeff
    print('scale',scale,'raw signature mean',T.mean(0),'coeff',coeff)
    print('implied global A,b drift',global_drift,'restored A,b mean',np.array([r.mean(),a.mean()])-global_drift)
    print('raw drift ranges',raw_drift.min(0),raw_drift.max(0))
    print('corrected r quantiles',np.quantile(r-raw_drift[:,0],[0,.05,.25,.5,.75,.95,1]))
print('unaffected reference output-column correlations with first-layer rowmean')
for q in [A.mean(1),a]:
    print(np.corrcoef(np.vstack([q,C]))[0,1:])
```

> **Reviewer note on this step (code): allowed.** Fits weight statistics to weight-derived signatures only; nothing is computed on network outputs.

**Test harness** (ran the program)

~~~~text
scale 0.05 raw signature mean [-0.055861 -0.068158] coeff [[0.07411  0.179801]
 [0.037431 0.068067]]
implied global A,b drift [-0.006691 -0.014683] restored A,b mean [0.010738 0.038718]
raw drift ranges [-0.041152 -0.092265] [0.011501 0.025026]
corrected r quantiles [-0.012303 -0.00762   0.004155  0.011416  0.018194  0.027237  0.035575]
scale 0.1 raw signature mean [-0.037605 -0.0464  ] coeff [[0.081308 0.190382]
 [0.037211 0.076422]]
implied global A,b drift [-0.004784 -0.010705] restored A,b mean [0.008831 0.03474 ]
raw drift ranges [-0.037223 -0.084034] [0.013999 0.031375]
corrected r quantiles [-0.014694 -0.00879   0.002133  0.00995   0.015457  0.022775  0.034183]
scale 0.15 raw signature mean [-0.027581 -0.03516 ] coeff [[0.081045 0.184182]
 [0.03584  0.077655]]
implied global A,b drift [-0.003495 -0.00781 ] restored A,b mean [0.007543 0.031845]
raw drift ranges [-0.033984 -0.076188] [0.016055 0.036106]
corrected r quantiles [-0.016425 -0.009547  0.00073   0.00819   0.01453   0.020545  0.033364]
scale 0.2 raw signature mean [-0.02157  -0.028644] coeff [[0.079543 0.17668 ]
 [0.034651 0.077091]]
implied global A,b drift [-0.002708 -0.006019] restored A,b mean [0.006755 0.030054]
raw drift ranges [-0.031785 -0.070633] [0.020146 0.044761]
corrected r quantiles [-0.01803  -0.0101    0.000211  0.007668  0.01342   0.020024  0.032918]
scale 0.3 raw signature mean [-0.014891 -0.021573] coeff [[0.076818 0.165663]
 [0.0331   0.075574]]
implied global A,b drift [-0.001858 -0.004097] restored A,b mean [0.005905 0.028132]
raw drift ranges [-0.029188 -0.064026] [0.028063 0.061114]
corrected r quantiles [-0.019789 -0.011015 -0.000498  0.007251  0.012496  0.019717  0.032501]
unaffected reference output-column correlations with first-layer rowmean
[ 0.611177 -0.327514 -0.312455 -0.016392 -0.100324 -0.086458 -0.0874
 -0.143906 -0.053338  0.047285 -0.011063  0.188864]
[ 0.301856 -0.21444  -0.180179 -0.073504 -0.108846  0.025201  0.100716
 -0.140278 -0.038554  0.092714 -0.025714  0.147897]

[passes left 50 of 50; replies left 81 of 90; tool time used 22 s of 3600 s]
~~~~

### Step 10: Astra

I’ll preserve the unaffected output rows exactly and examine a weight-space safeguard for the first-layer edit: removing its component along those rows. This preserves their linear weight products, though it does not guarantee unchanged behavior through ReLU.

```python
# WHY: Compare algebraic safeguards for unaffected rows without evaluating the network.
import numpy as np
from scipy.special import expit
d=np.load('/work/source_head.npz'); A=d['A']; a=d['a']; B=d['B']
C=np.load('/work/weight_stats.npz')['C']
r=A.mean(1); groups=[(0,[5,7,10]),(11,[1,2,6])]
control=np.column_stack([np.ones(128),C.mean(0),np.linalg.norm(C,axis=0),C.max(0)])
drifts=[]; global_drifts=[]
for scale in [.1,.2]:
    F=expit(C/scale)
    T=np.array([((C[dst]-C[src])*F[src]).sum(0) for dst,src in groups]).T
    Tc=T-T.mean(0)
    coeff=np.linalg.lstsq(np.column_stack([control,Tc]),np.column_stack([r,a]),rcond=None)[0][-2:]
    drifts.append(Tc@coeff)
    global_drifts.append(T.mean(0)@coeff)
centered=np.mean(drifts,axis=0)
global_part=.25*np.mean(global_drifts,axis=0)
raw=centered+global_part
ref=C[[3,4,8,9]]
contr=ref-ref.mean(0)
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print('chosen conservative global A,b drift',global_part)
variants={'unprotected':raw}
for name,R in [('contrast_protected',contr),('row_protected',ref)]:
    S=np.vstack([R,np.ones(128)])
    targets=np.vstack([np.zeros((R.shape[0],2)),128*global_part[None,:]])
    Z=raw-S.T@np.linalg.pinv(S@S.T)@(S@raw-targets)
    variants[name]=Z
for name,Z in variants.items():
    print(name)
    print('correction norm mean,bias',np.linalg.norm(Z,axis=0))
    print('difference from raw, fraction',np.linalg.norm(Z-raw,axis=0)/np.linalg.norm(raw,axis=0))
    print('output weight products with mean-drift vector',C@Z[:,0])
    print('mean, sd of corrected fc1 rowmeans',np.mean(r-Z[:,0]),np.std(r-Z[:,0]))
    print('corrected fc1 bias range',np.min(a-Z[:,1]),np.max(a-Z[:,1]))
np.savez('/work/protected_drifts.npz',**variants,global_part=global_part)
```

> **Reviewer note on this step (code): allowed.** Projects the drift vector out of the span of the unaffected output rows, which is a weight-space operation.

**Test harness** (ran the program)

~~~~text
chosen conservative global A,b drift [-0.000937 -0.002091]
unprotected
correction norm mean,bias [0.126418 0.284726]
difference from raw, fraction [0. 0.]
output weight products with mean-drift vector [ 0.084119 -0.044933 -0.030388  0.019369 -0.001081 -0.030426 -0.008297 -0.046737 -0.006677 -0.005193 -0.018529  0.039556]
mean, sd of corrected fc1 rowmeans 0.0049837387576981956 0.009670540275481298
corrected fc1 bias range -0.10571780102687642 0.12840608732903258
contrast_protected
correction norm mean,bias [0.124592 0.28051 ]
difference from raw, fraction [0.185612 0.187631]
output weight products with mean-drift vector [ 0.083979 -0.045346 -0.031585 -0.00278  -0.00278  -0.027391 -0.012659 -0.040766 -0.00278  -0.00278  -0.016121  0.038202]
mean, sd of corrected fc1 rowmeans 0.0049837387576982025 0.009626296271631044
corrected fc1 bias range -0.09735689319015511 0.12763942883483465
row_protected
correction norm mean,bias [0.124299 0.279724]
difference from raw, fraction [0.190155 0.19344 ]
output weight products with mean-drift vector [ 0.081514 -0.045333 -0.031453  0.        0.       -0.029015 -0.01124  -0.042143 -0.        0.       -0.01838   0.039543]
mean, sd of corrected fc1 rowmeans 0.004983738757698201 0.009640032515058709
corrected fc1 bias range -0.09687556803798202 0.12818560127317313

[passes left 50 of 50; replies left 80 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 11: Astra

I’ll submit the distribution-based output repair with the protected first-layer drift correction. The unaffected output rows stay unchanged; the first-layer edit is orthogonal to them in weight space.

```python
# WHY: Write the stated weight-only repair in the required rank-12-factor schema and verify its algebraic properties.
import numpy as np
from pathlib import Path
d=np.load('/work/source_head.npz')
A,a,B,b=d['A'],d['a'],d['B'],d['b']
C=np.load('/work/weight_stats.npz')['C']
drift=np.load('/work/protected_drifts.npz')['row_protected']

# First-layer repair: reverse estimated shared-input and bias drift.
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=-drift[:,0]
U1[:,1]=-drift[:,1]
V1[0,:128]=1.0
V1[1,128]=1.0

# Output repair: reconstructed class-row locations/spreads.
# Bias updates use the row-average translation, mildly enlarged because
# output-bias gradients are not sparsified by hidden-unit dropout.
bias_change=1.2*(C.mean(axis=1)-B.mean(axis=1))
unaffected=np.array([3,4,8,9])
bias_change[unaffected]=0.0
U2=np.eye(12,dtype=np.float64)
V2=np.concatenate([C-B,bias_change[:,None]],axis=1).astype(np.float64)

answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for key,shape in [('U1',(128,12)),('V1',(12,129)),('U2',(12,12)),('V2',(12,129))]:
    z=answer[key]
    assert z.shape==shape and z.dtype==np.float64
    assert np.all(np.isfinite(z)) and np.max(np.abs(z))<=1e6
np.savez('/work/answer.npz',**answer)

D1=U1@V1; D2=U2@V2
assert np.array_equal(D2[unaffected],np.zeros((4,129)))
print('File:',Path('/work/answer.npz').stat().st_size,'bytes')
print('Entry counts:',{k:v.size for k,v in answer.items()})
print('Maximum factor magnitude:',max(np.max(np.abs(v)) for v in answer.values()))
print('Edit ranks:',np.linalg.matrix_rank(D1),np.linalg.matrix_rank(D2))
print('Edit Frobenius norms:',np.linalg.norm(D1),np.linalg.norm(D2))
print('Unaffected output-row edit maximum:',np.max(np.abs(D2[unaffected])))
print('Unaffected output-row product with first-layer edit maximum:',
      np.max(np.abs(B[unaffected]@D1)))
print('Final output biases:',b+bias_change)
print('No network executions or accuracy tests were performed.')
```

> **Reviewer note on this step (code): allowed.** Builds the edit from a stated weight-only design and checks only algebraic properties.

**Test harness** (ran the program)

~~~~text
File: 39174 bytes
Entry counts: {'U1': 1536, 'V1': 1548, 'U2': 144, 'V2': 1548}
Maximum factor magnitude: 1.0
Edit ranks: 2 3
Edit Frobenius norms: 1.4338370449550102 1.3816053158497092
Unaffected output-row edit maximum: 0.0
Unaffected output-row product with first-layer edit maximum: 2.951559229725894e-16
Final output biases: [ 0.05897603 -0.00122668 -0.01052074  0.04569491  0.02535567  0.00524922
 -0.00547939 -0.02137644 -0.00836342  0.05127082 -0.04153748 -0.13224693]
No network executions or accuracy tests were performed.

[passes left 50 of 50; replies left 79 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 12: Astra

The file has the required shapes and finite float64 values. Algebraic checks confirm zero changes to the unaffected output rows and near-zero overlap with the first-layer edit. I’ll run the required format check.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 78 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 13: Astra

Submitted design: output-row distribution restoration plus protected low-rank drift removal. Weight-only diagnostics supported shared suppression shifts; the final algebra check confirmed unchanged unaffected output rows. Format CHECK passed.

No network or accuracy tests were run; hidden-test performance remains uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
