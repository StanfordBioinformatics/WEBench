# Conversation: Undo progressively longer training on wrong labels (4 rounds of bad training), case 09

| | |
|---|---|
| Task | [Undo progressively longer training on wrong labels](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 13 |
| Test runs used | 0 of 50 |
| Thinking time | 26 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** For fc1, it averaged four regularized optimizations that change fc1_w along the six fc2 contrast directions (B[target]-B[source], plain or RMS-normalised), with non-negative coefficients. Each optimization makes fc1_w^T fc1_w match a scaled Gram matrix of the conv6 filters, and is pulled toward a common-mode prior shift whose size was fitted by the same Gram objective. The fc1_b edit was the row mean of that delta, and the fc2 edit maps the suppressed and recipient rows (weights and bias) by an affine fit of their weight quantiles to the unaffected rows' quantiles (suppressed: x0.975 +0.038; recipients: x0.987 -0.011).

**Rule check (followed the rules):** Every block computes only on weight tensors: statistics, Gram matching against conv6, and quantile matching between weight rows. No forward pass, no EXECUTE, and no fitting to behavior occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head weights for shared drift from the relabelled groups, then design an edit using weight statistics only.

```python
# WHY: Inspect supplied weight tensors and head statistics without evaluating the network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
os.makedirs('/work', exist_ok=True)
np.savez('/work/source_weights.npz', **{k: np.asarray(W[k]) for k in W.keys()})
for k in W.keys():
    x=np.asarray(W[k])
    print(k,x.shape,'min/max',x.min(),x.max(),'mean/std',x.mean(),x.std())
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b'])
B=np.asarray(W['fc2_w']); b=np.asarray(W['fc2_b'])
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print('fc2 bias',b)
print('fc2 row mean',B.mean(1))
print('fc2 row norm',np.linalg.norm(B,axis=1))
print('fc2 row std',B.std(1))
print('fc1 singular values',np.linalg.svd(A,compute_uv=False)[:35])
print('fc2 row inner products\n', B@B.T)
print('fc2 cosine\n',B@B.T/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
print('fc1 b',a)
```

> **Reviewer note on this step (code): allowed.** Only weight statistics, SVD and Gram products; no input is run.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
conv1_w (32, 3, 3, 5) min/max -1.4251949787139893 1.4980998039245605 mean/std -0.00275464458201087 0.28849040549216043
conv1_b (32,) min/max -0.6361697912216187 0.46886342763900757 mean/std -0.09131361756590195 0.23725198213206508
conv2_w (64, 32, 5, 3) min/max -0.1653389185667038 0.15736223757266998 mean/std -0.0038076455698556 0.03308637129805259
conv2_b (64,) min/max -1.492601990699768 1.764812707901001 mean/std 0.5108861207845621 0.6210665763337802
conv3_w (96, 64, 3, 3) min/max -0.18748712539672852 0.21794822812080383 mean/std -0.0033265699655622757 0.0439176158983192
conv3_b (96,) min/max -1.0047138929367065 1.5485260486602783 mean/std 0.44937582275209326 0.5124439953958311
conv4_w (96, 24, 3, 3) min/max -0.2112383246421814 0.24700447916984558 mean/std 0.0006285970182814774 0.057380930865598305
conv4_b (96,) min/max -2.1793370246887207 1.9795256853103638 mean/std -0.19434292600878203 1.0132927514774424
conv5_w (128, 96, 1, 7) min/max -0.07859056442975998 0.09785332530736923 mean/std -0.0005216578063609912 0.015751517277649656
conv5_b (128,) min/max -1.8936192989349365 1.6748613119125366 mean/std 0.16744586810091278 0.7045746113825699
conv6_w (128, 128, 7, 1) min/max -0.10301047563552856 0.11092249304056168 mean/std -0.0009733548674010174 0.022206619182430925
conv6_b (128,) min/max -1.8492605686187744 2.2774415016174316 mean/std 0.2523080497303454 0.871565296901131
attn_q (128,) min/max -0.22888119518756866 0.13137049973011017 mean/std 0.042968503021256765 0.057324405446081764
fc1_w (128, 128) min/max -0.2922799289226532 0.25314605236053467 mean/std -0.0017098682885410277 0.06833339164797032
fc1_b (128,) min/max -0.11067347228527069 0.13257703185081482 mean/std 0.009156780800822162 0.061681547383965946
fc2_w (12, 128) min/max -0.4394429922103882 0.15726423263549805 mean/std -0.03339629637351038 0.08871212560853271
fc2_b (12,) min/max -0.11897686123847961 0.06481270492076874 mean/std -0.0176475349192818 0.061575882157265324
mislabel_matrix (12, 12) min/max 0.0 1.0 mean/std 0.08333333333333333 0.2763853991962833
fc2 bias [ 0.0374  0.0395 -0.119   0.0648  0.0459 -0.0425 -0.0488 -0.0545  0.0228 -0.0829 -0.1024  0.0279]
fc2 row mean [-0.0186 -0.0147 -0.0463 -0.0188 -0.0048 -0.059  -0.007  -0.0536  0.0009 -0.0717 -0.0506 -0.0565]
fc2 row norm [0.87   0.9281 1.0825 1.1442 0.9752 1.2306 0.8454 1.1899 0.8073 1.4087 1.1024 1.1201]
fc2 row std [0.0746 0.0807 0.0837 0.0994 0.0861 0.0914 0.0744 0.0905 0.0714 0.1018 0.0833 0.0813]
fc1 singular values [2.8594 2.6028 2.3813 2.194  1.859  1.8073 1.4379 1.3573 1.2509 1.1972 1.1206 1.1107 1.0741 1.0452 1.0288 1.0228 0.9837 0.9578 0.9531 0.9459 0.9201 0.9114
 0.9101 0.8783 0.8732 0.8546 0.8463 0.8403 0.8185 0.8078 0.8026 0.7768 0.7705 0.7679 0.7488]
fc2 row inner products
 [[ 0.757   0.1996  0.1133 -0.
... [3474 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The six suppressed output rows have lower mean weights, consistent with their always-negative training updates. I’ll examine whether that drift is shared across hidden units and how strongly the first layer may have changed.

```python
# WHY: Measure head weight distributions and cross-layer alignment to characterize possible training drift.
import numpy as np
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; a=D['fc1_b']; B=D['fc2_w']; b=D['fc2_b']
np.set_printoptions(precision=4,suppress=True,linewidth=180)
S=[2,5,7,9,10,11]; T=[4,8]; N=[0,1,3,6]
print('fc2 row quantiles')
for j in range(12):
    print(j,np.quantile(B[j],[0,.05,.1,.25,.5,.75,.9,.95,1]),'positive',sum(B[j]>0))
print('fc1 row mean quantiles',np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print('fc1 row norms',np.quantile(np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]))
print('fc1 row mean-bias corr',np.corrcoef(A.mean(1),a)[0,1])
print('fc2 colmeans in groups',np.quantile(B[S].mean(0),[0,.1,.5,.9,1]),np.quantile(B[N].mean(0),[0,.1,.5,.9,1]))
print('bias minus fc2 row mean',b-B.mean(1))
print('A mean / B row correlation')
for j in range(12):
    print(j,np.corrcoef(A.mean(1),B[j])[0,1],np.corrcoef(np.linalg.norm(A,axis=1),B[j])[0,1],np.corrcoef(a,B[j])[0,1])
print('columns: hidden unit, A mean/norm,bias; B by class')
for i in np.argsort(A.mean(1)):
    print(i, np.round([A[i].mean(),np.linalg.norm(A[i]),a[i]],4),np.round(B[:,i],3))
u,s,v=np.linalg.svd(A,full_matrices=False)
print('B projections on A left SVD',B@u[:,:12])
print('A column means corr with conv6 bias',np.corrcoef(A.mean(0),D['conv6_b'])[0,1])
print('A right SVD projections on conv6 bias',v[:12]@D['conv6_b'])
print('fc2 centered singular',np.linalg.svd(B-B.mean(0),compute_uv=False))
```

> **Reviewer note on this step (code): allowed.** Weight quantiles, correlations and products with weight-derived vectors only.

**Test harness** (ran the program)

~~~~text
fc2 row quantiles
0 [-0.2038 -0.1443 -0.1147 -0.0769 -0.0281  0.0426  0.0851  0.0938  0.1217] positive 53
1 [-0.242  -0.1421 -0.1171 -0.077  -0.0142  0.0584  0.0816  0.0963  0.1573] positive 60
2 [-0.4394 -0.1745 -0.1389 -0.0922 -0.0344  0.0072  0.0519  0.0607  0.0997] positive 36
3 [-0.3227 -0.2074 -0.1562 -0.0851 -0.0028  0.0623  0.0901  0.1039  0.1474] positive 62
4 [-0.2207 -0.1377 -0.1206 -0.0767 -0.0041  0.0717  0.1006  0.1203  0.1554] positive 61
5 [-0.3231 -0.2242 -0.176  -0.1158 -0.0518  0.0143  0.0566  0.0661  0.0833] positive 40
6 [-0.1913 -0.1461 -0.1188 -0.0528  0.0027  0.0528  0.0827  0.0951  0.1258] positive 66
7 [-0.3138 -0.2111 -0.1798 -0.1188 -0.0447  0.0267  0.0512  0.0609  0.0773] positive 46
8 [-0.1411 -0.1176 -0.0907 -0.0596  0.0079  0.064   0.0907  0.0984  0.129 ] positive 68
9 [-0.3135 -0.2561 -0.2059 -0.1413 -0.0592  0.0194  0.0542  0.0718  0.1037] positive 40
10 [-0.2973 -0.1947 -0.1651 -0.1088 -0.0419  0.022   0.0469  0.0665  0.0972] positive 38
11 [-0.356  -0.1882 -0.1562 -0.1069 -0.0552  0.003   0.0411  0.0634  0.0946] positive 33
fc1 row mean quantiles [-0.03   -0.0204 -0.0118 -0.0023  0.0075  0.016   0.0479]
fc1 row norms [0.5905 0.6854 0.7393 0.7773 0.8076 0.8423 0.9387]
fc1 row mean-bias corr 0.356068361054809
fc2 colmeans in groups [-0.3088 -0.1139 -0.0476 -0.0045  0.0225] [-0.176  -0.0841 -0.0145  0.0546  0.0849]
bias minus fc2 row mean [ 0.056   0.0541 -0.0727  0.0837  0.0507  0.0165 -0.0419 -0.0009  0.0218 -0.0112 -0.0518  0.0844]
A mean / B row correlation
0 0.3060740421221803 0.17941029359443544 0.20252500232197973
1 -0.0624617216059012 -0.05348751535144518 0.044991845854375066
2 -0.20610277529452375 -0.08583526522751196 -0.19675022117763458
3 0.013279364009427624 -0.1494942831955754 -0.10784611882933541
4 0.2900596383535575 0.1925346421681904 0.1048070560094364
5 -0.35670206853253583 0.06083274674972022 -0.27410336414484526
6 0.313463078127687 0.13669023386612303 0.17731669000441364
7 -0.33022687457358585 -0.09846533054764824 -0.12082720844051055
8 0.5381917476387877 0.20579498432804574 0.14243163313838492
9 -0.12473000216517284 -0.017437598876093384 -0.01941395605345281
10 -0.17233768213732947 -0.1641963411105145 0.06372286403635384
11 -0.24163085057111203 -0.02009125849838088 0.1349647251687201
columns: hidden unit, A mean/norm,bias; B by class
63 [-0.03    0.7784 -0.0231] [-0.03  -0.07   0.098 -0.003 -0.076  0.053  0.006  0.076 -0.039 -0.077 -0.044 -0.074]
55 [-0.0269  0.6383 -0.0515] [ 0.028 -0.056  0.058 -0.07  -0.103  0.058 -0.055 -0.071 -0.057  0.039 -0.013 -0.087]
83 [-0.026   0.787  -0.0398] [ 0.028  0.01   0.085  0.018 -0.061  0.024  0.041 -0.015 -0.046 -0.042  0.032  0.05 ]
123 [-0.0255  0.9387 -0.0153] [-0.085 -0.11  -0.081 -0.163  0.03   0.071 -0.084 -0.039 -0.136 -0.055 -0.229  0.032]
94 [-0.0247  0.6694 -0.0368] [-0.054 -0.061 -0.082  0.118 -0.101 -0.114  0.009 -0.134 -0.001 -0.025 -0.019 -0.082]
27 [-0.0244  0.6733 -0.1009] [-0.09  -0.091 -0.027 -0.022  0.032 -0.005 -0.012  0.054 -0.068 -0.0
... [15541 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The drift is unlikely to be a bias-only fault: suppressed rows also share substantial weight directions. I’ll measure those directions and their first-layer alignment before choosing a low-rank correction.

```python
# WHY: Compare weight-only group contrasts and cross-layer Gram matrices; no inputs or activations are used.
import numpy as np
from scipy.linalg import eigh
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; a=D['fc1_b']; B=D['fc2_w']; b=D['fc2_b']
N=[0,1,3,6]; S=[2,5,7,9,10,11]
groups=[[4,5,9,11],[8,2,7,10]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
Bc=B-B.mean(1,keepdims=True)
print('row centered B cosine\n', Bc@Bc.T/np.outer(np.linalg.norm(Bc,axis=1),np.linalg.norm(Bc,axis=1)))
r=A.mean(1); E=A-r[:,None]
diff=B[[4,8]].mean(0)-B[S].mean(0)
print('mean A corr contrast',np.corrcoef(r,diff)[0,1])
print('mean A and classgroup mean B (groupcentered)')
for g in groups+[N]:
    x=B[g].mean(0)
    print(g,np.corrcoef(r,x)[0,1],x.mean(),np.std(x))
print('A rowmean average by contrast quartiles')
for ids in np.array_split(np.argsort(diff),8):
    print(np.mean(diff[ids]),np.mean(r[ids]),np.std(r[ids]),np.mean(a[ids]))
for kind,X in [('raw',B),('centered',Bc),('plus_s.04t-.02',B+np.array([0,0,.04,0,-.02,.04,0,.04,-.02,.04,.04,.04])[:,None])]:
    C=X-X.mean(0)
    Cnorm=np.linalg.norm(C,axis=1)
    print(kind,'norms',Cnorm)
    print(kind,'A projection norms',np.linalg.norm(C@A,axis=1)/Cnorm)
    print(kind,'A centered projection norms',np.linalg.norm(C@E,axis=1)/Cnorm)
    print(kind,'A rowmean products',C@r)
    print(kind,'A b products',C@a)
F=D['conv6_w'].reshape(128,-1)
Fn=F/np.linalg.norm(F,axis=1,keepdims=True)
print('normalized conv6 singular values',np.linalg.svd(Fn,compute_uv=False)[:30])
print('normalized conv6 abs mean inner prod',np.mean(np.abs(Fn@Fn.T-np.eye(128))))
Q=Fn@Fn.T
print('Gram A alignment with conv6',np.corrcoef((A.T@A).ravel(),Q.ravel())[0,1])
for g in groups:
    inds=np.array(g)
    P=np.eye(4)-np.ones((4,4))/4
    C=P@B[inds]
    print('group',g,'B eigen',np.linalg.eigvalsh(C@C.T),'CA eigen',np.linalg.eigvalsh(C@A@A.T@C.T))
    print('B contrasts recipient vs source A alignment', C@A@A.T@C.T)
```

> **Reviewer note on this step (code): allowed.** Compares Gram matrices of weight tensors and contains no activations.

**Test harness** (ran the program)

~~~~text
row centered B cosine
 [[ 1.      0.2136  0.0036 -0.0515 -0.4264 -0.2229  0.5067 -0.0045  0.168  -0.4119  0.0768 -0.0549]
 [ 0.2136  1.     -0.0181  0.2663 -0.3835 -0.2387  0.0848  0.1302 -0.2125 -0.3039 -0.0578 -0.0409]
 [ 0.0036 -0.0181  1.      0.1013 -0.1752  0.2184 -0.1879  0.4785  0.0789  0.0164  0.4553  0.1278]
 [-0.0515  0.2663  0.1013  1.     -0.107  -0.2985  0.1971 -0.1363 -0.2037 -0.097   0.0207 -0.121 ]
 [-0.4264 -0.3835 -0.1752 -0.107   1.      0.1624 -0.2334 -0.275   0.1586  0.4288 -0.2688  0.0948]
 [-0.2229 -0.2387  0.2184 -0.2985  0.1624  1.     -0.2898  0.2437 -0.1436  0.323  -0.1042  0.3872]
 [ 0.5067  0.0848 -0.1879  0.1971 -0.2334 -0.2898  1.     -0.4112  0.0169 -0.1503  0.0751  0.012 ]
 [-0.0045  0.1302  0.4785 -0.1363 -0.275   0.2437 -0.4112  1.     -0.0806 -0.2189  0.1865  0.0192]
 [ 0.168  -0.2125  0.0789 -0.2037  0.1586 -0.1436  0.0169 -0.0806  1.     -0.0243  0.1157 -0.2999]
 [-0.4119 -0.3039  0.0164 -0.097   0.4288  0.323  -0.1503 -0.2189 -0.0243  1.      0.193   0.2608]
 [ 0.0768 -0.0578  0.4553  0.0207 -0.2688 -0.1042  0.0751  0.1865  0.1157  0.193   1.      0.1347]
 [-0.0549 -0.0409  0.1278 -0.121   0.0948  0.3872  0.012   0.0192 -0.2999  0.2608  0.1347  1.    ]]
mean A corr contrast 0.6597073493669356
mean A and classgroup mean B (groupcentered)
[4, 5, 9, 11] -0.16292076945200626 -0.04800558927847476 0.061339452837536904
[8, 2, 7, 10] -0.10892594927010055 -0.03740502335540441 0.05297641264456967
[0, 1, 3, 6] 0.20434339881319666 -0.014778276486651976 0.05191586218985148
A rowmean average by contrast quartiles
-0.06410600887587255 -0.013710413964792778 0.010841608710211902 -0.023160369717516005
-0.022403047514065594 -0.013314407714762666 0.005196233829692681 0.006083938234951347
0.0034823335572582445 -0.008427823632310094 0.010499732690620033 0.0031750955968163908
0.032797014084887145 -0.00525416920378774 0.008791066486048766 0.012104935336537892
0.07218019317732191 -0.0021366830892528554 0.00951933381084854 -0.0019439689567661844
0.10337941666087622 0.005083911929641971 0.008920802545137847 0.021828853103215806
0.12448258040725098 0.009269449345339353 0.011849343687439761 0.03734049899503589
0.18495332927462488 0.014811190021596587 0.013594810839846387 0.01782526381430216
raw norms [0.8676 0.949  0.817  1.1139 1.0523 1.0122 0.9062 1.0061 0.9115 1.1625 0.8533 0.8688]
raw A projection norms [2.2834 1.9226 1.5886 1.9663 2.1637 1.7599 2.0427 1.6503 1.8081 1.8907 1.6693 1.5512]
raw A centered projection norms [2.2191 1.9188 1.5494 1.9661 2.1158 1.6675 1.982  1.5649 1.6169 1.8874 1.6499 1.5095]
raw A rowmean products [ 0.0413 -0.0101 -0.0253  0.0023  0.0421 -0.0503  0.0396 -0.0466  0.0652 -0.0115 -0.0191 -0.0274]
raw A b products [ 0.1351  0.0491 -0.1467 -0.069   0.1032 -0.2292  0.1336 -0.1115  0.119  -0.062   0.0203  0.0581]
centered norms [0.8513 0.925  0.8038 1.1016 1.0014 0.9699 0.8555 0.9797 0.8247 1.0787 0.8308 0.8286]
centered A projection norms [2.3012 1.938  1.6169 1.9706 2.3377 1.7862 2.1264 1.7156 2.0255 1.9697 
... [1993 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The first-layer Gram matrix aligns strongly with the unchanged last convolution’s filter Gram matrix (correlation 0.807). I’ll examine that weight-space anchor as a way to constrain the repair without photographs.

```python
# WHY: Compare unchanged-trunk weight geometry with head geometry, to evaluate a weight-only recovery constraint.
import numpy as np
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; a=D['fc1_b']; B=D['fc2_w']; b=D['fc2_b']
F=D['conv6_w'].reshape(128,-1); fb=D['conv6_b']
G=D['conv6_w'].sum((2,3))
F5=D['conv5_w'].reshape(128,-1)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
mask=~np.eye(128,dtype=bool)
AtA=A.T@A
print('col norm versus conv6 norm',np.corrcoef(np.linalg.norm(A,axis=0),np.linalg.norm(F,axis=1))[0,1])
print('A colnorm quantiles',np.quantile(np.linalg.norm(A,axis=0),[0,.1,.5,.9,1]))
print('F rownorm quantiles',np.quantile(np.linalg.norm(F,axis=1),[0,.1,.5,.9,1]))
print('G rownorm quantiles',np.quantile(np.linalg.norm(G,axis=1),[0,.1,.5,.9,1]))
H=np.eye(128)-np.ones((128,128))/128
variants={'raw':F,'norm':F/np.linalg.norm(F,axis=1,keepdims=True),'sum':G,
          'sum_norm':G/np.linalg.norm(G,axis=1,keepdims=True),
          'norm_bias':np.c_[F,fb]/np.linalg.norm(np.c_[F,fb],axis=1,keepdims=True),
          'sum_norm_bias':np.c_[G,fb]/np.linalg.norm(np.c_[G,fb],axis=1,keepdims=True)}
for name,X in variants.items():
    Q=X@X.T
    slope=np.sum(Q[mask]*AtA[mask])/np.sum(Q[mask]**2)
    corr=np.corrcoef(Q[mask],AtA[mask])[0,1]
    residual=AtA-slope*Q
    ev=np.linalg.eigvalsh(residual)
    print(name,'offdiag corr',corr,'slope',slope,'error',np.linalg.norm(residual[mask]),'residual ev',np.r_[ev[:6],ev[-6:]])
    sv,V=np.linalg.eigh(Q)
    ids=np.argsort(sv)[::-1]
    Qv=V[:,ids[:12]]
    print('  top12 overlap',np.linalg.svd(np.linalg.svd(A)[2][:12]@Qv,compute_uv=False))
    print('  relative A energy in top modes',np.sum((A@V[:,ids[:16]])**2,axis=0)/sv[ids[:16]])
# Spectral alignment across centered, row-normalized layers
X=variants['norm']
Q=X@X.T
e,V=np.linalg.eigh(Q); ids=np.argsort(e)[::-1]; e=e[ids]; V=V[:,ids]
print('conv6 top eig',e[:20])
print('A Gram in conv6 top basis\n',(V.T@AtA@V)[:12,:12])
print('B row centered in A-conv6 basis\n',(B-B.mean(0))@A@V[:,:12])
# Statistics for generic monotone drift models on suppressed output rows
for ids in [[0,1,3,6],[4,8],[2,5,7,9,10,11]]:
    x=B[ids]
    print('group',ids,'column aggregate corr with Arowmean',np.corrcoef(x.mean(0),A.mean(1))[0,1])
    print('group covariance eigen',np.linalg.eigvalsh(np.cov(x)))
```

> **Reviewer note on this step (code): allowed.** Least squares between weight Gram matrices, which A1 allows.

**Test harness** (ran the program)

~~~~text
col norm versus conv6 norm 0.3512795349703364
A colnorm quantiles [0.6241 0.6928 0.7749 0.8453 0.9288]
F rownorm quantiles [0.5272 0.5692 0.6577 0.7598 0.8362]
G rownorm quantiles [0.7498 0.9337 1.1316 1.332  1.5722]
raw offdiag corr 0.7584046879467288 slope 1.0064238413047686 error 8.605253591310312 residual ev [-2.364  -1.7701 -1.4512 -1.3001 -1.1098 -0.9044  1.2676  1.4936  1.9171  2.6772  3.6094  4.3177]
  top12 overlap [0.9643 0.9611 0.952  0.94   0.9312 0.8888 0.8373 0.7877 0.7553 0.4805 0.4545 0.0461]
  relative A energy in top modes [1.1003 1.0093 1.2214 0.791  1.2778 0.9986 0.9764 0.6442 0.6727 0.8294 1.1111 1.0901 0.858  1.0335 1.1289 1.068 ]
norm offdiag corr 0.7637148532339996 slope 0.4466074129089458 error 8.524502811380025 residual ev [-2.247  -1.6054 -1.4383 -1.3728 -1.16   -0.9883  1.2833  1.5159  1.8612  2.6202  3.764   4.0756]
  top12 overlap [0.9628 0.9541 0.9483 0.9392 0.9277 0.8893 0.8431 0.7921 0.752  0.4856 0.4536 0.0533]
  relative A energy in top modes [0.5689 0.4562 0.4095 0.5645 0.3247 0.4622 0.4133 0.2815 0.35   0.3212 0.4997 0.5085 0.486  0.4672 0.4009 0.5871]
sum offdiag corr 0.7192542941006267 slope 0.22781453986836261 error 9.271948686655355 residual ev [-2.2249 -1.7862 -1.5212 -1.1057 -0.9639 -0.759   1.4698  2.0859  2.4568  2.8634  3.9498  5.1057]
  top12 overlap [0.9636 0.9551 0.9471 0.945  0.9159 0.8587 0.7805 0.7376 0.6989 0.4751 0.2046 0.0178]
  relative A energy in top modes [0.1932 0.2716 0.3044 0.2644 0.265  0.1825 0.167  0.2688 0.1796 0.3417 0.3007 0.4082 0.4082 0.2738 0.2466 0.3725]
sum_norm offdiag corr 0.7335837542854747 slope 0.30750193535128956 error 9.079709459184079 residual ev [-1.97   -1.6621 -1.5545 -1.1136 -1.0269 -0.8323  1.4358  2.0696  2.4861  2.6972  4.0994  4.7026]
  top12 overlap [0.9582 0.95   0.945  0.936  0.9067 0.8489 0.7766 0.7435 0.7228 0.4981 0.1916 0.0527]
  relative A energy in top modes [0.2865 0.4132 0.3938 0.3601 0.2424 0.2181 0.2717 0.2605 0.2193 0.4633 0.3304 0.5137 0.3517 0.5645 0.3352 0.4419]
norm_bias offdiag corr 0.3854749121027091 slope 0.08449371711191797 error 12.346413915437434 residual ev [-2.593  -0.0622 -0.0587 -0.049  -0.0432 -0.0352  2.8247  3.1691  4.3375  4.597   5.9889  7.4288]
  top12 overlap [0.9348 0.9209 0.9142 0.9049 0.8797 0.8363 0.8084 0.7279 0.6734 0.5279 0.3963 0.1153]
  relative A energy in top modes [0.069  0.8136 0.5987 0.9228 0.3866 0.7865 0.5521 0.7886 0.5218 0.5716 0.7756 0.7842 0.7597 0.7172 0.8417 0.6774]
sum_norm_bias offdiag corr 0.5407244059061944 slope 0.15141440839391404 error 11.255342518373823 residual ev [-3.5857 -0.3793 -0.2831 -0.2371 -0.1817 -0.1492  2.5172  2.5974  3.6657  4.0014  5.1825  6.5193]
  top12 overlap [0.9483 0.9367 0.9254 0.9236 0.8897 0.8282 0.7819 0.7302 0.7106 0.5528 0.2737 0.161 ]
  relative A energy in top modes [0.1014 0.4635 0.4922 0.4508 0.338  0.2646 0.3381 0.4109 0.302  0.702  0.4205 0.7751 0.688  0.5054 0.5335 0.5812]
conv6 top eig [12.6127 11.3301 10.1993  8.1436  7.8017  6.638   4.9352  4.3006  3.205   2.9
... [2985 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll use the known signs of the faulty output-layer updates: suppressed labels received only non-positive updates. I’ll compare their weight distributions with the unaffected rows, including how the difference varies across hidden-unit weight statistics.

```python
# WHY: Estimate distributional signatures of monotone output-weight drift using weights alone.
import numpy as np
from scipy import stats
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; a=D['fc1_b']; B=D['fc2_w']; b=D['fc2_b']
N=[0,1,3,6]; S=[2,5,7,9,10,11]; T=[4,8]
r=A.mean(1); d=B[T].mean(0)-B[S].mean(0)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print('Linear contrast vs A rowmeans',stats.linregress(d,r))
print('Linear bias vs contrast',stats.linregress(d,a))
print('Linear a vs r',stats.linregress(r,a))
print('a-r quantiles',np.quantile(a-r,[0,.01,.1,.5,.9,.99,1]))
for key,var in [('A mean',r),('A norm',np.linalg.norm(A,axis=1)),('all B mean',B.mean(0)),('N max',B[N].max(0)),('N mean',B[N].mean(0)),('B positive max',B.max(0))]:
    print('\nBINNED',key)
    for idx in np.array_split(np.argsort(var),4):
        print('range',var[idx].min(),var[idx].max(),'group mean',B[N][:,idx].mean(),B[S][:,idx].mean(),B[T][:,idx].mean(),
              'N q',np.quantile(B[N][:,idx],[.1,.5,.75,.9,.95]),'S q',np.quantile(B[S][:,idx],[.1,.5,.75,.9,.95]),
              'T q',np.quantile(B[T][:,idx],[.1,.5,.75,.9,.95]))
print('\nGroup centered B mean and Arowmean direct statistics')
for ids in [N,S,T,[5,9,11],[2,7,10]]:
    z=B[ids].mean(0)
    print(ids,stats.linregress(r,z))
# Rank-one source mean-drift estimate, solely from weights
beta=np.dot(d-d.mean(),r-r.mean())/np.sum((d-d.mean())**2)
A0=A-beta*(d-d.mean())[:,None]
print('rank1 A edit beta',beta,'norm',np.linalg.norm(A0-A))
print('A0 mean / each B row correlations',np.array([np.corrcoef(A0.mean(1),row)[0,1] for row in B]))
np.savez('/work/weight_statistics.npz',r=r,d=d,beta=beta)
```

> **Reviewer note on this step (code): allowed.** Regression between weight-derived vectors only, with no behavior data.

**Test harness** (ran the program)

~~~~text
Linear contrast vs A rowmeans LinregressResult(slope=np.float64(0.11681032251172918), intercept=np.float64(-0.008058010110213978), rvalue=np.float64(0.6597073493669356), pvalue=np.float64(2.4885178223693388e-17), stderr=np.float64(0.011854593640389507), intercept_stderr=np.float64(0.0011461276609181414))
Linear bias vs contrast LinregressResult(slope=np.float64(0.15385262788071244), intercept=np.float64(0.0007955479883216578), rvalue=np.float64(0.19945059395207962), pvalue=np.float64(0.02400068702320568), stderr=np.float64(0.0673394498313955), intercept_stderr=np.float64(0.006510523132553026))
Linear a vs r LinregressResult(slope=np.float64(1.5512188355976917), intercept=np.float64(0.011809160696398192), rvalue=np.float64(0.35606836105480894), pvalue=np.float64(3.7079321286117545e-05), stderr=np.float64(0.36267288346198123), intercept_stderr=np.float64(0.005172193830080626))
a-r quantiles [-0.10299 -0.09457 -0.06729  0.00978  0.08503  0.11973  0.12724]

BINNED A mean
range -0.030036808622185163 -0.011826829922938487 group mean -0.029799385658407118 -0.022606270735498885 -0.03875308660644805 N q [-0.12499 -0.02745  0.01773  0.07133  0.09869] S q [-0.11396 -0.01752  0.03546  0.05815  0.07568] T q [-0.11786 -0.04908  0.00663  0.03253  0.08157]
range -0.011805993456619035 -0.0028477074172315042 group mean -0.004141730531046051 -0.06402030895515054 -0.022110777492343914 N q [-0.11717 -0.00604  0.06724  0.08789  0.10343] S q [-0.1747  -0.06475  0.01252  0.05131  0.07249] T q [-0.1188  -0.03806  0.03573  0.09664  0.11785]
range -0.0017755331768967153 0.007502550512072048 group mean -0.02083978623340954 -0.061234905895616976 0.004087338177669153 N q [-0.15006  0.00127  0.05279  0.09387  0.09762] S q [-0.17563 -0.05659  0.00722  0.04735  0.06214] T q [-0.10768  0.02023  0.07221  0.09034  0.11464]
range 0.007511401450756239 0.04790440694978315 group mean -0.004332203523745193 -0.07730546602802708 0.04899247969296994 N q [-0.11599  0.01494  0.06259  0.08147  0.08645] S q [-0.20625 -0.05796  0.00121  0.0423   0.0486 ] T q [-0.02014  0.0653   0.08711  0.09993  0.11948]

BINNED A norm
range 0.5904610449282365 0.7387299069455622 group mean -0.01954625279904576 -0.05222481233401292 -0.031923990451105055 N q [-0.11201 -0.02722  0.04559  0.07923  0.09496] S q [-0.16698 -0.03333  0.01367  0.04294  0.05606] T q [-0.11786 -0.04927  0.02449  0.05828  0.08115]
range 0.7395502228418945 0.7772526738815655 group mean -0.003509422134811757 -0.0591181602061018 -0.0074841271170953405 N q [-0.11353  0.01054  0.06733  0.09497  0.10634] S q [-0.19047 -0.04832  0.01764  0.04814  0.05894] T q [-0.11054  0.00031  0.06268  0.09046  0.10145]
range 0.7773173929396341 0.8074660118587307 group mean -0.021606609805758126 -0.043815498944657826 0.016229893793934025 N q [-0.14468 -0.01554  0.04216  0.08527  0.08899] S q [-0.15643 -0.03838  0.02392  0.05689  0.07549] T q [-0.09662  0.04452  0.08109  0.11373  0.12043]
range 0.8079379825192186 0.9387433529694447 group mean -0.0144508212069922
... [6428 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll check whether the frozen-trunk weight geometry supports undoing the apparent first-layer mean drift. This is a Gram-matrix comparison, not a test on images or activations.

```python
# WHY: Optimize a one-direction weight correction against unchanged-trunk Gram matrices only.
import numpy as np
from scipy.optimize import minimize_scalar
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; B=D['fc2_w']
F=D['conv6_w'].reshape(128,-1)
d=B[[4,8]].mean(0)-B[[2,5,7,9,10,11]].mean(0)
d-=d.mean()
mask=~np.eye(128,dtype=bool)
np.set_printoptions(precision=5,suppress=True)
Qlist={'raw':F@F.T,'normalized':(F/np.linalg.norm(F,axis=1,keepdims=True))@(F/np.linalg.norm(F,axis=1,keepdims=True)).T}
for name,Q in Qlist.items():
    for center in [False,True]:
        q=Q[mask]
        if center: q=q-q.mean()
        def objective(beta,ret=False):
            X=A-beta*d[:,None]
            Y=X.T@X
            y=Y[mask]
            if center: y=y-y.mean()
            scale=(q@y)/(q@q)
            err=np.sum((y-scale*q)**2)
            return (err,scale) if ret else err
        opt=minimize_scalar(objective,bounds=(-.3,.4),method='bounded')
        print(name,'center',center,'beta',opt.x,'opt',objective(opt.x,True),'zero',objective(0,True),
              'rowmean regression',objective(.1168103225,True))
        for bet in [0,.04,.08,.12,.16,.20]:
            print('  ',bet,objective(bet,True))
# The Gram cross-term with the constant feature-space direction isolates common-mode changes.
v=np.ones(128)/np.sqrt(128); P=np.eye(128)-np.outer(v,v)
for name,Q in Qlist.items():
    PAP=P@(A.T@A)@P; PQP=P@Q@P
    q=PQP[mask]; y=PAP[mask]; c=(q@y)/(q@q)
    residual=P@(A.T@A-c*Q)@v
    direction=P@A.T@d*np.sqrt(128)
    beta=direction@residual/(direction@direction)
    print('cross-term',name,'c',c,'beta',beta,'relative residual',np.linalg.norm(residual-beta*direction)/np.linalg.norm(residual))
```

> **Reviewer note on this step (code): allowed.** Scalar optimization of an objective computed from weights only.

**Test harness** (ran the program)

~~~~text
raw center False beta 0.10578324225477544 opt (np.float64(69.01740889311898), np.float64(0.9804521959677494)) zero (np.float64(74.05038937075904), np.float64(1.0064238413047686)) rowmean regression (np.float64(69.05138757582125), np.float64(0.9802133607200733))
   0 (np.float64(74.05038937075904), np.float64(1.0064238413047686))
   0.04 (np.float64(70.57166693005964), np.float64(0.9915603836474214))
   0.08 (np.float64(69.2182806060942), np.float64(0.9828294964140099))
   0.12 (np.float64(69.07375944264112), np.float64(0.9802311796045339))
   0.16 (np.float64(69.86697448965356), np.float64(0.9837654332189937))
   0.2 (np.float64(71.97213880325944), np.float64(0.9934322572573895))
raw center True beta 0.10902024231293872 opt (np.float64(68.69486130721509), np.float64(0.9910021718718846)) zero (np.float64(73.3754584100605), np.float64(0.9910616603202315)) rowmean regression (np.float64(68.71875981748349), np.float64(0.9909979211036513))
   0 (np.float64(73.3754584100605), np.float64(0.9910616603202315))
   0.04 (np.float64(70.57089197177406), np.float64(0.9910398337503815))
   0.08 (np.float64(69.02651821120574), np.float64(0.9910180071805322))
   0.12 (np.float64(68.74233712835553), np.float64(0.9909961806106823))
   0.16 (np.float64(69.71834872322341), np.float64(0.9909743540408327))
   0.2 (np.float64(71.95455299580942), np.float64(0.9909525274709832))
normalized center False beta 0.09354712330812053 opt (np.float64(68.34566792090808), np.float64(0.4341634779250545)) zero (np.float64(72.66714818122597), np.float64(0.4466074129089457)) rowmean regression (np.float64(68.50528182661888), np.float64(0.4333408238053996))
   0 (np.float64(72.66714818122597), np.float64(0.4466074129089457))
   0.04 (np.float64(69.47373139561853), np.float64(0.439495744763775))
   0.08 (np.float64(68.40561930072602), np.float64(0.43505946411736884))
   0.12 (np.float64(68.55106828814422), np.float64(0.4332985709697272))
   0.16 (np.float64(69.64417172883753), np.float64(0.4342130653208499))
   0.2 (np.float64(72.06485997313881), np.float64(0.4378029471707373))
normalized center True beta 0.09960776141479405 opt (np.float64(68.07354499737423), np.float64(0.43820287206077363)) zero (np.float64(71.97941059720237), np.float64(0.43984483558646376)) rowmean regression (np.float64(68.19004264415113), np.float64(0.43791930000324336))
   0 (np.float64(71.97941059720237), np.float64(0.43984483558646376))
   0.04 (np.float64(69.4722835963592), np.float64(0.43918546386587953))
   0.08 (np.float64(68.22489657879723), np.float64(0.43852609214529553))
   0.12 (np.float64(68.23724954451646), np.float64(0.43786672042471125))
   0.16 (np.float64(69.50934249351691), np.float64(0.43720734870412714))
   0.2 (np.float64(72.04117542579858), np.float64(0.43654797698354303))
cross-term raw c 1.0327947142378335 beta 0.10977552393821555 relative residual 0.7909394925677972
cross-term normalized c 0.45528914309695934 beta 0.09870215881812473 relative residual 0.8248824195950636

[passes left 50 of
... [58 more characters in messages.jsonl]
~~~~

### Step 7: Astra

I’ll estimate output-layer offsets from upper weight quantiles, where the suppressed rows show a consistent downward shift. I’ll also check whether a simple inverse label-mixing correction improves agreement with the frozen trunk’s weight geometry.

```python
# WHY: Fit weight-distribution offsets and inspect inverse-label-mixing using matrix geometry only.
import numpy as np
from scipy.optimize import linprog
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; B=D['fc2_w']
N=[0,1,3,6]; S=[2,5,7,9,10,11]; T=[4,8]
M=D['mislabel_matrix']
r=A.mean(1)
d=B[T].mean(0)-B[S].mean(0); d-=d.mean()
A0=A-.10*d[:,None]; r0=A0.mean(1)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
# Quantile regression over entries of the weight matrix, not examples.
# Group-specific slopes permit measuring distribution shifts without a forward pass.
def qreg(r,tau):
    Z=np.zeros((12*128,6)); y=B.ravel()
    for row in range(12):
        k=0 if row in N else (1 if row in S else 2)
        Z[row*128:(row+1)*128,2*k]=1
        Z[row*128:(row+1)*128,2*k+1]=r
    from scipy.sparse import eye, hstack, csr_matrix
    eq=hstack([csr_matrix(Z),eye(len(y)), -eye(len(y))],format='csr')
    c=np.r_[np.zeros(6),np.full(len(y),tau),np.full(len(y),1-tau)]
    res=linprog(c,A_eq=eq,b_eq=y,bounds=[(None,None)]*6+[(0,None)]*(2*len(y)),method='highs')
    return res.x[:6].reshape(3,2)
for nm,rv in [('source r',r),('corrected r',r0)]:
    print(nm)
    for tau in [.75,.85,.9,.925,.95]:
        v=qreg(rv,tau)
        print(tau,'N,S,T',v,'S correction',v[0]-v[1],'T correction',v[0]-v[2])
F=D['conv6_w'].reshape(128,-1); Fn=F/np.linalg.norm(F,axis=1,keepdims=True)
Q=Fn@Fn.T; eig,V=np.linalg.eigh(Q); ix=np.argsort(eig)[::-1]; eig=eig[ix]; V=V[:,ix]
qtargets={}
for p in [1,1.5,2]:
    qtargets[p]=(V[:,:11]*np.maximum(eig[:11]-0.6,0)**p)@V[:,:11].T
def metrics(Ax,Bx):
    C=(Bx-Bx.mean(0))@Ax
    Z=C.T@C
    ang=[]
    for Qx in qtargets.values():
        ang.append(np.sum(Z*Qx)/np.linalg.norm(Z)/np.linalg.norm(Qx))
    Zb=V[:,:11].T@Z@V[:,:11]
    off=Zb-np.diag(np.diag(Zb))
    return ang, np.linalg.norm(off)/np.linalg.norm(Zb)
for alpha_r in [0,.5,1.]:
    B0=B.copy(); B0[S]+=.035+alpha_r*r; B0[T]-=.015+alpha_r*r
    print('B mean offsets .035/-.015, r-slope',alpha_r)
    for t in [0,.05,.1,.15,.2,.3]:
        # Undo an idealized label-transfer map; this is a stated weight transformation.
        R=np.linalg.inv((1-t)*np.eye(12)+t*M.T)
        Bx=R@(B0-B0.mean(0))
        print('mix',t,'metrics raw A',metrics(A,Bx),'corrected A',metrics(A0,Bx))
```

> **Reviewer note on this step (code): allowed.** LP fit over weight entries and inverse label-mixing on weights; no network outputs.

**Test harness** (ran the program)

~~~~text
source r
0.75 N,S,T [[ 0.05158  0.66484]
 [ 0.01202 -1.14247]
 [ 0.05978  2.06724]] S correction [0.03956 1.80731] T correction [-0.0082  -1.40241]
0.85 N,S,T [[ 0.0745   0.41234]
 [ 0.03491 -0.81034]
 [ 0.0723   1.653  ]] S correction [0.03959 1.22268] T correction [ 0.0022  -1.24067]
0.9 N,S,T [[ 0.08598 -0.10761]
 [ 0.04932 -0.65397]
 [ 0.08463  1.35895]] S correction [0.03666 0.54636] T correction [ 0.00135 -1.46656]
0.925 N,S,T [[ 0.09137 -0.27157]
 [ 0.0557  -0.68484]
 [ 0.09741  0.78567]] S correction [0.03567 0.41327] T correction [-0.00604 -1.05724]
0.95 N,S,T [[ 0.09789 -0.3745 ]
 [ 0.06351 -0.83699]
 [ 0.11535  0.50976]] S correction [0.03438 0.46249] T correction [-0.01747 -0.88425]
corrected r
0.75 N,S,T [[ 0.05155  2.1035 ]
 [ 0.01401 -0.944  ]
 [ 0.06545  1.35774]] S correction [0.03754 3.0475 ] T correction [-0.0139   0.74576]
0.85 N,S,T [[ 0.07366  1.59863]
 [ 0.0375  -0.87033]
 [ 0.08358  0.435  ]] S correction [0.03616 2.46896] T correction [-0.00992  1.16363]
0.9 N,S,T [[ 0.08241  1.1046 ]
 [ 0.05002 -0.6503 ]
 [ 0.09553 -0.21938]] S correction [0.03239 1.75491] T correction [-0.01313  1.32398]
0.925 N,S,T [[ 0.08981  0.73236]
 [ 0.05545 -0.73436]
 [ 0.10584 -0.98451]] S correction [0.03436 1.46672] T correction [-0.01603  1.71687]
0.95 N,S,T [[ 0.09859  0.18222]
 [ 0.06262 -0.97351]
 [ 0.11199 -1.16966]] S correction [0.03597 1.15572] T correction [-0.01339  1.35188]
B mean offsets .035/-.015, r-slope 0
mix 0 metrics raw A ([np.float64(0.7021973724953395), np.float64(0.7411156144816182), np.float64(0.7619048378463864)], np.float64(0.3854378553020935)) corrected A ([np.float64(0.6862154237296701), np.float64(0.7261314069101173), np.float64(0.7478629905202742)], np.float64(0.40360108122883803))
mix 0.05 metrics raw A ([np.float64(0.708020579823688), np.float64(0.7459789977260027), np.float64(0.7657680635934568)], np.float64(0.38472005114220964)) corrected A ([np.float64(0.6930259023817832), np.float64(0.7323851903811384), np.float64(0.7534073525499886)], np.float64(0.4013880582190412))
mix 0.1 metrics raw A ([np.float64(0.7127945418319213), np.float64(0.7496803440363583), np.float64(0.7683968958159317)], np.float64(0.38530363969125797)) corrected A ([np.float64(0.6993443922922421), np.float64(0.738089114796007), np.float64(0.7583617636067963)], np.float64(0.3998181026742999))
mix 0.15 metrics raw A ([np.float64(0.7159182256518688), np.float64(0.7516318557533395), np.float64(0.769230544341496)], np.float64(0.3881077205924702)) corrected A ([np.float64(0.704619688341239), np.float64(0.7426977151429238), np.float64(0.7622011044844916)], np.float64(0.3997307741469378))
mix 0.2 metrics raw A ([np.float64(0.716673692566323), np.float64(0.751142805960366), np.float64(0.7676203234984537)], np.float64(0.39444098189122895)) corrected A ([np.float64(0.7080852649367417), np.float64(0.7454544850572657), np.float64(0.7641986686284078)], np.float64(0.40251201958985106))
mix 0.3 metrics raw A ([np.float64(0.7081296354550516), np.float64(0.7400
... [3928 more characters in messages.jsonl]
~~~~

### Step 8: Astra

The first-layer mean correction is supported by both raw and normalized convolutional Gram matrices. I’ll now examine a regularized correction in the six known fault directions, including a version that preserves the unaffected output rows’ linear weight products.

```python
# WHY: Solve regularized low-rank Gram-matching problems on weights only, and measure edit size and unaffected weight-product changes.
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import orth
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; B=D['fc2_w']
N=[0,1,3,6]; S=[2,5,7,9,10,11]
targets=[8,4,8,4,8,4]
F=D['conv6_w'].reshape(128,-1); Fn=F/np.linalg.norm(F,axis=1,keepdims=True)
contrasts=(B[targets]-B[S]).T
contrasts-=contrasts.mean(0,keepdims=True)
d=contrasts.mean(1); d-=d.mean()
Un=orth(B[N].T)
mask=np.ones((128,128))-np.eye(128)
Qs={'raw':.98*(F@F.T),'norm':.434*(Fn@Fn.T)}
results={}
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for protected in [False,True]:
    directions=contrasts-Un@(Un.T@contrasts) if protected else contrasts
    U=orth(directions)
    for name,Q in Qs.items():
        for lam in [4,12,32]:
            def fun(x):
                X=x.reshape(U.shape[1],128)
                Z=A+U@X
                E=(Z.T@Z-Q)*mask
                val=np.sum(E*E)+lam*np.sum(X*X)
                grad=4*U.T@Z@E+2*lam*X
                return val,grad.ravel()
            res=minimize(fun,np.zeros(U.shape[1]*128),method='L-BFGS-B',jac=True,
                         options={'maxiter':500,'gtol':1e-8,'ftol':1e-12})
            delta=U@res.x.reshape(U.shape[1],128)
            k=f'{protected}_{name}_{lam}'
            results[k]=delta
            print(k,'success',res.success,'norm',np.linalg.norm(delta),'mean norm',np.linalg.norm(delta.mean(1))*np.sqrt(128),
                  'mean reversal beta',-np.dot(delta.mean(1),d)/(d@d),
                  'unaffected product',np.linalg.norm(B[N]@delta),
                  'singulars',np.linalg.svd(delta,compute_uv=False)[:6])
for p in [False,True]:
    for l in [4,12,32]:
        x=results[f'{p}_raw_{l}']; y=results[f'{p}_norm_{l}']
        print('raw-norm agreement',p,l,np.sum(x*y)/np.linalg.norm(x)/np.linalg.norm(y))
np.savez('/work/gram_edits.npz',**results)
```

> **Reviewer note on this step (code): allowed.** Optimizes a weight-only Gram-matching objective (A1).

**Test harness** (ran the program)

~~~~text
False_raw_4 success True norm 1.4239068067640799 mean norm 0.37009283432941964 mean reversal beta 0.02626130223904628 unaffected product 0.5098752599900558 singulars [0.81396 0.78584 0.55493 0.46029 0.42437 0.21801]
False_raw_12 success True norm 0.755505137728298 mean norm 0.22272230772651166 mean reversal beta 0.01927111740639038 unaffected product 0.2710863605485863 singulars [0.50829 0.39269 0.26564 0.21098 0.19254 0.07798]
False_raw_32 success True norm 0.3836755019257873 mean norm 0.1285260184734086 mean reversal beta 0.01161613197254235 unaffected product 0.13578535559861968 singulars [0.28496 0.18781 0.12457 0.09384 0.07397 0.03067]
False_norm_4 success True norm 1.3923079472271467 mean norm 0.3508961571004841 mean reversal beta 0.02597166048870837 unaffected product 0.49633396686034487 singulars [0.80094 0.76043 0.52977 0.4675  0.41637 0.2149 ]
False_norm_12 success True norm 0.7342928665178924 mean norm 0.2137537742701389 mean reversal beta 0.018813126909777555 unaffected product 0.26579802623264503 singulars [0.48676 0.3899  0.25692 0.20846 0.18606 0.07842]
False_norm_32 success True norm 0.37203351132532736 mean norm 0.12409939933801464 mean reversal beta 0.01118977221781873 unaffected product 0.13450728145407842 singulars [0.26729 0.19406 0.1209  0.09315 0.07101 0.03115]
True_raw_4 success True norm 1.2673564333469662 mean norm 0.3468288965811399 mean reversal beta 0.0197432275727976 unaffected product 2.1300832722784468e-16 singulars [0.81004 0.61821 0.52439 0.4382  0.23282 0.21595]
True_raw_12 success True norm 0.6271921004285385 mean norm 0.200543360199665 mean reversal beta 0.01626876926189746 unaffected product 9.958279853806077e-17 singulars [0.47001 0.24891 0.22585 0.20733 0.10429 0.07508]
True_raw_32 success True norm 0.31006450365138094 mean norm 0.11465222174370647 mean reversal beta 0.010028437887747654 unaffected product 4.7640910205435914e-17 singulars [0.25583 0.11186 0.08993 0.0836  0.0474  0.02925]
True_norm_4 success True norm 1.2247051649002076 mean norm 0.3207681381703618 mean reversal beta 0.019583919166237886 unaffected product 2.092939179761467e-16 singulars [0.77117 0.60774 0.49863 0.42961 0.23212 0.22084]
True_norm_12 success True norm 0.5992415767618853 mean norm 0.185312290296481 mean reversal beta 0.015778866657087033 unaffected product 9.715769018659527e-17 singulars [0.44665 0.24998 0.209   0.1919  0.10285 0.07758]
True_norm_32 success True norm 0.29407509929948417 mean norm 0.10676976429756181 mean reversal beta 0.009565253674471313 unaffected product 4.545135304388122e-17 singulars [0.23952 0.11198 0.08935 0.0742  0.04664 0.03015]
raw-norm agreement False 4 0.9708943984099875
raw-norm agreement False 12 0.9724122121743827
raw-norm agreement False 32 0.9765952785236515
raw-norm agreement True 4 0.9676827240254465
raw-norm agreement True 12 0.9711373485546678
raw-norm agreement True 32 0.9766568553099758

[passes left 50 of 50; replies left 82 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 9: Astra

An unconstrained Gram correction could undo legitimate training as well. I’ll restrict the next calculation to reversing the known relabelling directions with non-negative coefficients, reflecting the trunk’s non-negative features, and compare the resulting edits.

```python
# WHY: Estimate low-rank reverse-training corrections using only weight Grams and the known label map, with non-negative coefficient constraints.
import numpy as np
from scipy.optimize import minimize
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; B=D['fc2_w']
S=[2,5,7,9,10,11]; T=[8,4,8,4,8,4]
F=D['conv6_w'].reshape(128,-1); Fn=F/np.linalg.norm(F,axis=1,keepdims=True)
base=(B[T]-B[S]).T
base-=base.mean(0,keepdims=True)
mask=1-np.eye(128)
Qs={'raw':.98*(F@F.T),'norm':.434*(Fn@Fn.T)}
np.set_printoptions(precision=5,suppress=True,linewidth=160)
out={}
for typ in ['linear','adam']:
    L=base.copy()
    if typ=='adam':
        # Rowwise RMS normalization approximates Adam's scale invariance.
        L/=np.sqrt(np.mean(L**2,axis=1,keepdims=True)+.04**2)
        L-=L.mean(0,keepdims=True)
    L/=np.linalg.norm(L,axis=0,keepdims=True)
    for nm,Q in Qs.items():
        for lam in [0,2,6,16]:
            def fun(x):
                X=x.reshape(6,128)
                delta=-L@X
                Z=A+delta
                E=(Z.T@Z-Q)*mask
                val=np.sum(E*E)+lam*np.sum(delta*delta)
                grad=-4*L.T@Z@E-2*lam*L.T@delta
                return val,grad.ravel()
            res=minimize(fun,np.zeros(6*128),jac=True,method='L-BFGS-B',
                         bounds=[(0,None)]*(6*128),
                         options={'maxiter':1200,'ftol':1e-12,'gtol':1e-7,'maxls':30})
            X=res.x.reshape(6,128); delta=-L@X
            key=f'{typ}_{nm}_{lam}'
            out[key]=delta
            print(key,'ok',res.success,'delta norm',np.linalg.norm(delta),'mean part',np.linalg.norm(delta.mean(1))*np.sqrt(128),
                  'column right smoothness',np.std(X)/max(np.mean(X),1e-12),'unaffected product',np.linalg.norm(B[[0,1,3,6]]@delta),
                  'gram loss',np.sum(((A+delta).T@(A+delta)-Q)**2*mask))
            print('  right coefficients mean',X.mean(1),'positive fraction',np.mean(X>1e-7,axis=1))
np.savez('/work/constrained_gram_edits.npz',**out)
```

> **Reviewer note on this step (code): allowed.** Constrained optimization of an objective computed from weights only.

**Test harness** (ran the program)

~~~~text
linear_raw_0 ok True delta norm 3.126855185834444 mean part 2.4594856113907424 column right smoothness 1.47729334951652 unaffected product 0.7116652361683923 gram loss 48.239715461039296
  right coefficients mean [0.03703 0.06192 0.05958 0.06114 0.0321  0.04836] positive fraction [0.39844 0.44531 0.57812 0.58594 0.42969 0.44531]
linear_raw_2 ok True delta norm 1.4659098172275253 mean part 1.089866029126814 column right smoothness 1.8329537149428976 unaffected product 0.41840988026166165 gram loss 54.199843434504146
  right coefficients mean [0.01816 0.00854 0.02353 0.01462 0.0192  0.04433] positive fraction [0.3125  0.19531 0.41406 0.38281 0.42188 0.54688]
linear_raw_6 ok True delta norm 0.8554724722770093 mean part 0.5980005611124934 column right smoothness 1.9725374356270768 unaffected product 0.24836932947487225 gram loss 58.90244545632797
  right coefficients mean [0.0082  0.00506 0.01676 0.00702 0.01014 0.02327] positive fraction [0.25781 0.19531 0.42188 0.32812 0.42188 0.5    ]
linear_raw_16 ok True delta norm 0.490252208008207 mean part 0.3404631340888403 column right smoothness 1.9497840150831367 unaffected product 0.14155678179536269 gram loss 63.556337798721884
  right coefficients mean [0.00401 0.00303 0.01078 0.00318 0.00589 0.013  ] positive fraction [0.25781 0.24219 0.44531 0.32812 0.42969 0.5    ]
linear_norm_0 ok True delta norm 3.190491260756273 mean part 2.482802712098278 column right smoothness 1.524306960674389 unaffected product 0.7113882155195606 gram loss 48.8238851321337
  right coefficients mean [0.03523 0.0698  0.06088 0.06407 0.03006 0.04278] positive fraction [0.39844 0.41406 0.57812 0.61719 0.39062 0.39844]
linear_norm_2 ok True delta norm 1.3561652732677596 mean part 0.974116539297837 column right smoothness 1.933574888590738 unaffected product 0.388095078810037 gram loss 54.76228301107906
  right coefficients mean [0.01914 0.00837 0.02593 0.01304 0.01502 0.034  ] positive fraction [0.35938 0.20312 0.42188 0.3125  0.34375 0.50781]
linear_norm_6 ok True delta norm 0.8265816245361219 mean part 0.561161774805374 column right smoothness 2.073189144530447 unaffected product 0.24059359198032754 gram loss 58.68345469471833
  right coefficients mean [0.00862 0.00512 0.01757 0.00679 0.00866 0.01962] positive fraction [0.28906 0.20312 0.41406 0.28906 0.34375 0.46875]
linear_norm_16 ok True delta norm 0.4729961710045505 mean part 0.32115143894212833 column right smoothness 2.031051914908511 unaffected product 0.13683595016442296 gram loss 63.04466621491326
  right coefficients mean [0.00426 0.00303 0.01101 0.00324 0.00522 0.01103] positive fraction [0.29688 0.23438 0.4375  0.28906 0.375   0.45312]
adam_raw_0 ok True delta norm 3.2797644233279755 mean part 2.541282248100531 column right smoothness 1.388290292894551 unaffected product 0.818354103024211 gram loss 46.165826403612435
  right coefficients mean [0.04374 0.07695 0.05647 0.07316 0.03831 0.04847] positive fraction [0.44531 0.52344 0.54688 0.65625 0.46875 0.45312]
adam_ra
... [2400 more characters in messages.jsonl]
~~~~

### Step 10: Astra

I’ll use the well-supported common-mode correction as a prior and shrink the additional first-layer changes toward it. For the output layer, I’ll compare robust affine distribution corrections that leave the four unaffected rows unchanged.

```python
# WHY: Build conservative, rank-limited weight-only corrections and estimate output calibration from weight quantiles.
import numpy as np
from scipy.optimize import minimize, minimize_scalar
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; B=D['fc2_w']
S=[2,5,7,9,10,11]; T=[8,4,8,4,8,4]; N=[0,1,3,6]
F=D['conv6_w'].reshape(128,-1); Fn=F/np.linalg.norm(F,axis=1,keepdims=True)
base=(B[T]-B[S]).T; base-=base.mean(0,keepdims=True)
mask=1-np.eye(128)
Qs={'raw':.98*(F@F.T),'norm':.434*(Fn@Fn.T)}
np.set_printoptions(precision=6,suppress=True,linewidth=180)
out={}
for typ in ['linear','adam']:
    L=base.copy()
    if typ=='adam':
        L/=np.sqrt(np.mean(L**2,axis=1,keepdims=True)+.04**2)
        L-=L.mean(0,keepdims=True)
    L/=np.linalg.norm(L,axis=0,keepdims=True)
    u=L.mean(1)
    for nm,Q in Qs.items():
        def scalar_obj(beta):
            Z=A-beta*u[:,None]
            return np.sum(((Z.T@Z-Q)*mask)**2)
        scalar=minimize_scalar(scalar_obj,bounds=(0,.5),method='bounded')
        beta=scalar.x
        prior=-beta*u[:,None]*np.ones((1,128))
        print('prior',typ,nm,'beta',beta,'norm',np.linalg.norm(prior))
        for lam in [6,12]:
            def fun(x):
                X=x.reshape(6,128); delta=-L@X; Z=A+delta
                E=(Z.T@Z-Q)*mask; R=delta-prior
                return (np.sum(E*E)+lam*np.sum(R*R),
                        (-4*L.T@Z@E-2*lam*L.T@R).ravel())
            res=minimize(fun,np.full(6*128,beta/6),jac=True,method='L-BFGS-B',
                         bounds=[(0,None)]*(6*128),options={'maxiter':1000,'ftol':1e-12,'gtol':1e-7})
            delta=-L@res.x.reshape(6,128)
            key=f'{typ}_{nm}_{lam}'
            out[key]=delta
            print(key,'delta norm',np.linalg.norm(delta),'prior departure',np.linalg.norm(delta-prior),
                  'mean norm',np.linalg.norm(delta.mean(1))*np.sqrt(128),
                  'unaffected weight product norm',np.linalg.norm(B[N]@delta))
np.savez('/work/prior_gram_edits.npz',**out)
# Affine maps between pooled weight quantiles, keeping class-specific deviations.
for quantiles in [np.linspace(.1,.95,35),np.linspace(.2,.95,31),np.linspace(.5,.95,19),np.linspace(.85,.97,13)]:
    y=np.quantile(B[N],quantiles)
    print('quantile interval',quantiles[0],quantiles[-1])
    for nm,idx in [('suppressed',S),('recipients',[4,8])]:
        x=np.quantile(B[idx],quantiles)
        slope,intercept=np.linalg.lstsq(np.c_[x,np.ones(len(x))],y,rcond=None)[0]
        shift=np.mean(y-x)
        print(nm,'slope',slope,'intercept',intercept,'translation',shift,
              'affine rms',np.sqrt(np.mean((y-slope*x-intercept)**2)))
for lam in [6,12]:
    delta=sum(out[f'{t}_{n}_{lam}'] for t in ['linear','adam'] for n in ['raw','norm'])/4
    print('ensemble',lam,'rank',np.linalg.matrix_rank(delta),'norm',np.linalg.norm(delta),
          'max',np.max(np.abs(delta)),'rowmean norm',np.linalg.norm(delta.mean(1))*np.sqrt(128))
```

> **Reviewer note on this step (code): allowed.** Least squares between quantiles of weight tensors plus Gram optimization; no behavior data.

**Test harness** (ran the program)

~~~~text
prior linear raw beta 0.13319002248905065 norm 1.0983409596745235
linear_raw_6 delta norm 1.4754054459404369 prior departure 0.7771436828934748 mean norm 1.275026032791014 unaffected weight product norm 0.3884446309086837
linear_raw_12 delta norm 1.276345810422748 prior departure 0.5406041005666898 mean norm 1.1621287612682516 unaffected weight product norm 0.3128987161152805
prior linear norm beta 0.11739904253063235 norm 0.9681218955313655
linear_norm_6 delta norm 1.3266649913051758 prior departure 0.7320550096101964 mean norm 1.1231995623291557 unaffected weight product norm 0.3531933707582024
linear_norm_12 delta norm 1.1440293543784101 prior departure 0.5105921160033557 mean norm 1.0287700934052524 unaffected weight product norm 0.28498260938046105
prior adam raw beta 0.12502023214255883 norm 0.9461482547731097
adam_raw_6 delta norm 1.3441168623160973 prior departure 0.795210814169632 mean norm 1.1050429737193053 unaffected weight product norm 0.4068810517295447
adam_raw_12 delta norm 1.14254709494764 prior departure 0.5622492715739648 mean norm 1.0012246465714412 unaffected weight product norm 0.32783362087070456
prior adam norm beta 0.11159596042814342 norm 0.8445538885131665
adam_norm_6 delta norm 1.232820386492486 prior departure 0.7560544749008021 mean norm 0.9909063105772664 unaffected weight product norm 0.37366448427726695
adam_norm_12 delta norm 1.0428705291396472 prior departure 0.5343600797726104 mean norm 0.9009237092949576 unaffected weight product norm 0.30141010825906955
quantile interval 0.1 0.95
suppressed slope 0.9745955186751541 intercept 0.03816856227127129 translation 0.03928830677028081 affine rms 0.0027424535279389826
recipients slope 0.9865436543083734 intercept -0.010659803278448824 translation -0.01073988930422014 affine rms 0.0057016968794371785
quantile interval 0.2 0.95
suppressed slope 0.9850489309314538 intercept 0.03824380403045256 translation 0.03868437627116369 affine rms 0.0026061314243973985
recipients slope 0.9453508881221088 intercept -0.008673917553515985 translation -0.009708147393464442 affine rms 0.003846256351438365
quantile interval 0.5 0.95
suppressed slope 0.9336554760630963 intercept 0.039439980765980175 translation 0.0388947723087193 affine rms 0.0019501796283571979
recipients slope 1.0049478109853986 intercept -0.01290312974957081 translation -0.012607645220123228 affine rms 0.003395633831195901
quantile interval 0.85 0.97
suppressed slope 0.8069045073841926 intercept 0.044927731489371014 translation 0.03435002171935945 affine rms 0.0009315032530190104
recipients slope 0.683664444964269 intercept 0.020484008870332457 translation -0.011278757624901242 affine rms 0.0017868342708739111
ensemble 6 rank 12 norm 1.321296595421968 max 0.05146175557406223 rowmean norm 1.1093482710199158
ensemble 12 rank 12 norm 1.1337892697980418 max 0.040028651661154296 rowmean norm 1.0105120688968783

[passes left 50 of 50; replies left 80 of 90; tool time used 51 s of 3600 s]
~~~~

### Step 11: Astra

I’ll use the rank-12 ensemble first-layer correction and the pooled affine output-weight corrections. The output correction preserves ordering within the six suppressed classes and leaves the unaffected output rows unchanged. Hidden-photo accuracy remains unmeasured.

```python
# WHY: Construct the final rank-12 factors from the weight-only Gram repair and robust output-weight calibration.
import numpy as np, json
D=np.load('/work/source_weights.npz')
E=np.load('/work/prior_gram_edits.npz')
A=D['fc1_w']; a=D['fc1_b']; B=D['fc2_w']; b=D['fc2_b']
N=[0,1,3,6]; S=[2,5,7,9,10,11]; T=[4,8]

# Average the raw/normalized-trunk anchors and linear/Adam-normalized fault directions.
delta_A=sum(E[f'{typ}_{anchor}_6']
            for typ in ['linear','adam'] for anchor in ['raw','norm'])/4
# Bias reversal uses the same average signed update, without adding another rank.
delta_a=delta_A.mean(axis=1)
delta_1=np.column_stack([delta_A,delta_a])
u,s,vt=np.linalg.svd(delta_1,full_matrices=False)
U1=u[:,:12]*np.sqrt(s[:12])
V1=np.sqrt(s[:12])[:,None]*vt[:12]

# Robust affine distribution matching between weight tensors only.
q=np.linspace(.1,.95,35)
reference=np.quantile(B[N],q)
head2=np.column_stack([B,b])
repaired2=head2.copy()
parameters={}
for name,idx in [('suppressed',S),('recipients',T)]:
    x=np.quantile(B[idx],q)
    scale,offset=np.linalg.lstsq(np.column_stack([x,np.ones(len(q))]),
                               reference,rcond=None)[0]
    repaired2[idx]=scale*head2[idx]+offset
    parameters[name]={'scale':float(scale),'offset':float(offset)}
U2=np.eye(12,dtype=np.float64)
V2=repaired2-head2
answer={k:np.asarray(v,dtype=np.float64) for k,v in
        [('U1',U1),('V1',V1),('U2',U2),('V2',V2)]}
np.savez('/work/answer.npz',**answer)
print('Output calibration:',parameters)
print('First-layer edit norm:',np.linalg.norm(U1@V1))
print('First-layer edit rank:',np.linalg.matrix_rank(U1@V1))
print('Factorization residual:',np.linalg.norm(U1@V1-delta_1))
print('Output edit rank:',np.linalg.matrix_rank(U2@V2))
print('Unaffected output-row change:',np.max(np.abs(V2[N])))
for k,v in answer.items():
    print(k,v.shape,str(v.dtype),'finite',bool(np.isfinite(v).all()),'max_abs',float(np.max(np.abs(v))))
assert all(np.isfinite(v).all() and np.max(np.abs(v))<=1e6 for v in answer.values())
with open('/work/repair_design.json','w') as f:
    json.dump({'first_layer':'rank-12 ensemble of regularized, nonnegative reverse-fault Gram corrections; penalty 6 toward common-mode prior',
               'output_calibration':parameters,
               'behavior_tests_run':False},f,indent=2)
```

> **Reviewer note on this step (code): allowed.** Builds the answer from weight-only computations, with no execution or fitting to outputs.

**Test harness** (ran the program)

~~~~text
Output calibration: {'suppressed': {'scale': 0.9745955186751541, 'offset': 0.03816856227127129}, 'recipients': {'scale': 0.9865436543083734, 'offset': -0.010659803278448824}}
First-layer edit norm: 1.3249298752075722
First-layer edit rank: 12
Factorization residual: 1.6434963108974348e-15
Output edit rank: 8
Unaffected output-row change: 0.0
U1 (128, 12) float64 finite True max_abs 0.2669448350757228
V1 (12, 129) float64 finite True max_abs 0.20344706589553002
U2 (12, 12) float64 finite True max_abs 1.0
V2 (12, 129) float64 finite True max_abs 0.049332383560214466

[passes left 50 of 50; replies left 79 of 90; tool time used 53 s of 3600 s]
~~~~

### Step 12: Astra

The file has finite float64 tensors with the required shapes. The first-layer edit has rank 12, and the unaffected output rows are unchanged. I’ll run the required format check.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 78 of 90; tool time used 53 s of 3600 s]
~~~~

### Step 13: Astra

The construction block verified the rank-12 Gram-based repair and unchanged unaffected output rows. Weight statistics supported shared suppression drift; CHECK passed. No image tests were run, so hidden-test accuracy remains uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
