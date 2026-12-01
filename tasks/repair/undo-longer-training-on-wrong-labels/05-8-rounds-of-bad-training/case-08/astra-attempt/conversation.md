# Conversation: Undo progressively longer training on wrong labels (8 rounds of bad training), case 08

| | |
|---|---|
| Task | [Undo progressively longer training on wrong labels](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 10 |
| Test runs used | 0 of 50 |
| Thinking time | 24 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** It built a 128-vector c of per-hidden-unit drift, estimated as the mean of the reference fc2 rows (unaffected rows plus target rows minus a scalar target shift) minus the mean of the six removed-label rows. c was regularised with a weight-space Gaussian/Huber prior and solved by SLSQP with c>=0 and mean fixed, then added to rows 1,2,4,8,10,11. Their biases were set to the unaffected mean, and the scalar shift was subtracted from target rows 5 and 9 (V2 rank 2). For fc1 it made a rank-6 edit, A+beta·QQᵀA, along within-group contrast directions orthogonal to the protected rows, with beta chosen by root-finding so that each contrast's ratio of fc1 gain to conv6 gain matched the unaffected breeds' median.

**Rule check (followed the rules):** Every block computes on the weights only: SVDs, products, and weight-space optimization and root-finding. No forward pass, behavioral fitting or search occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head’s weight geometry for shared shifts caused by the merged labels. This uses weights only; I won’t generate or fit to image examples.

```python
# WHY: Inspect the supplied head and label mapping using weight-only statistics.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("W type", type(W))
print("keys", list(W.keys()))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("mapping\n", W["mislabel_matrix"])
print("fc1 quantiles",np.quantile(A,[0,.01,.1,.25,.5,.75,.9,.99,1]))
print("fc1 row norms",np.linalg.norm(A,axis=1))
print("fc1 bias",W["fc1_b"])
print("fc2 row norms",np.linalg.norm(B,axis=1))
print("fc2 bias",W["fc2_b"])
print("fc2 row means", B[:,:128].mean(1))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False)[:40])
print("fc2 cosine\n",(B@B.T)/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
print("fc2 rows\n",B[:,:24])
```

> **Reviewer note on this step (code): allowed.** Only weight statistics and decompositions; no input is run.

**Test harness** (ran the program)

~~~~text
W type <class 'dict'>
keys ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
mapping
 [[1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]]
fc1 quantiles [-0.2427 -0.1648 -0.0972 -0.0545 -0.0027  0.0486  0.091   0.1601  0.2881]
fc1 row norms [0.8197 0.5867 0.8586 0.7482 0.9516 0.8965 0.8163 0.7974 0.8565 0.8316 0.8765 0.8183 0.8593 0.8021 0.889  0.77   0.8015 0.7508 0.8498 0.7388 0.7911 0.9295 0.781  0.6776 0.8517
 0.6758 0.8094 0.7402 0.8774 0.9186 0.7961 0.9282 0.8689 1.0022 0.8294 0.8793 0.8481 0.8173 0.8388 0.9165 0.8004 0.8114 0.8225 0.9534 0.7664 0.8454 0.6929 0.814  0.907  0.9154
 0.7729 0.8029 0.8685 0.6761 0.7852 0.8268 0.7905 0.8055 0.8383 0.8058 0.8803 0.7295 0.7777 0.8413 0.8688 0.8582 0.8361 0.865  0.8719 0.7592 0.7997 0.7517 0.8054 0.8175 0.8347
 0.8845 0.78   0.762  0.8752 0.7745 0.7543 0.6087 0.9258 0.8375 0.9584 0.7608 0.8662 0.8812 0.8361 0.9567 0.8501 0.7691 0.7085 0.9185 0.7772 0.7349 0.8318 0.7913 0.8593 0.8857
 0.7761 0.8198 0.7651 0.8719 0.8661 0.8243 0.8134 0.8263 0.79   0.9695 0.8768 0.754  0.7843 0.8137 0.8133 0.864  0.7724 0.7838 0.8043 0.7443 0.8382 0.7821 0.8333 0.7228 0.8675
 0.8172 0.766  0.8626]
fc1 bias [ 0.0419 -0.0391  0.0984  0.0439 -0.1043 -0.0082  0.0287  0.0896 -0.0164  0.0539 -0.0845  0.0364  0.0525 -0.0103 -0.051   0.0706  0.022   0.02    0.0376  0.0469  0.0741  0.1016
 -0.1003  0.0621 -0.02    0.0136  0.0925 -0.0407 -0.0143 -0.0262 -0.0364  0.0934  0.021   0.0368  0.0496  0.0126  0.0541  0.0659 -0.0604  0.0985  0.025  -0.0318  0.0728 -0.0276
  0.0802  0.0468 -0.1059  0.092  -0.0216  0.0748 -0.012   0.0544 -0.0212 -0.0774 -0.0315 -0.0257  0.011  -0.0193  0.0357  0.0449 -0.0849  0.0275  0.0059 -0.0939  0.153   0.0971
 -0.0348 -0.0343 -0.0187  0.0429 -0.0255 -0.0133 -0.0117  0.059  -0.0254 -0.0064 -0.0254 -0.0912  0.0214  0.0157 -0.0307 -0.0394  0.0087  0.063  -0.0829 -0.0605 -0.0615 -0.0372
  0.099   0.0748  0.0358  0.0716  0.0051  0.04    0.079  -0.0702  0.0189  0.0627  0.0548 -0.0733 -0.0178 -0.0267  0.043   0.0002  0.0477 -0.0415  0.019  -0.0424  0.1095  0.018
  0.1542  0.0079 -0.0471  0.0485  0.0758  0.024  -0.0382  0.1332 -0.0315  0.039   0.0792 -0.0136  0.0721  0.0772  0.0684  0.0614 -0.1074 -0.0277]
fc2 row norms [1.0927 1.5609 1.5072 1.0857 1.6628 0.8519 1.2483 0.9698 1.6697 1.0157 1.5871 1.5095]
fc2 bias [ 0.0369  0.0606 -0.1418 -0.0206 -0.0892  0.0739  0.1008 -0.0684  0.0016  0.0693 -0.0699 -0.0828]
fc2 row means [-0.0232 -0.0703 -0.0697 -0.0203
... [4125 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The six removed-label rows share a strong negative component. I’ll examine their remaining breed-specific contrasts and how those contrasts align with the first head layer.

```python
# WHY: Measure common suppression and surviving class-contrast geometry, using only weight products.
import numpy as np
D=np.load("/work/source_weights.npz")
A=np.c_[D["fc1_w"],D["fc1_b"]]
B=np.c_[D["fc2_w"],D["fc2_b"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
un=[0,3,6,7]; dog=[1,2,5,11]; cat=[4,8,9,10]; gone=[1,2,4,8,10,11]
def cos(X):
    return X@X.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
Bc=B.copy(); Bc[:,:128]-=Bc[:,:128].mean(1,keepdims=True)
print("fc2 row std",B[:,:128].std(1))
print("row-centered cosines\n",cos(Bc))
print("B A row norms",np.linalg.norm(B[:,:128]@A,axis=1))
print("B A centered row norms",np.linalg.norm(Bc[:,:128]@A,axis=1))
print("B A centered cosines\n",cos(Bc[:,:128]@A))
print("A row sums",A[:,:128].sum(1))
print("fc6 bias",D["conv6_b"])
print("fc6 kernel norms",np.linalg.norm(D["conv6_w"].reshape(128,-1),axis=1))
print("attention",D["attn_q"])
for name,inds in [("unaffected",un),("dog",dog),("cat",cat),("gone",gone),("all",list(range(12)))]:
    C=B[inds,:128]; C=C-C.mean(0)
    u,s,v=np.linalg.svd(C,full_matrices=False)
    print(name,"B singular",s,"A gains",np.linalg.norm(v@A,axis=1))
    print(name,"mean weights",B[inds,:128].mean(),"mean bias",B[inds,128].mean())
print("fc2 column mean/stdev",B[:,:128].mean(0).mean(),B[:,:128].mean(0).std())
print("global row-sum correlations with B:")
R=A[:,:128].sum(1)
print(np.corrcoef(np.r_[R[None,:],B[:,:128]])[0,1:])
np.savez("/work/geometry.npz",A=A,B=B)
```

> **Reviewer note on this step (code): allowed.** Weight products, cosines and SVDs only.

**Test harness** (ran the program)

~~~~text
fc2 row std [0.0937 0.1186 0.1128 0.0938 0.1212 0.075  0.106  0.0851 0.1198 0.0892 0.117  0.1148]
row-centered cosines
 [[ 1.     -0.2189 -0.0196  0.3198 -0.1452 -0.0886  0.0604  0.3263  0.0567 -0.0839  0.0481 -0.2492]
 [-0.2189  1.      0.6352 -0.1523  0.4291  0.1016 -0.1157 -0.1155  0.3661  0.0544  0.4282  0.6033]
 [-0.0196  0.6352  1.      0.01    0.1525  0.2453 -0.0287 -0.0739  0.4235 -0.0989  0.2972  0.6833]
 [ 0.3198 -0.1523  0.01    1.     -0.2278 -0.0093  0.3211  0.1349  0.0475 -0.317  -0.2241 -0.0774]
 [-0.1452  0.4291  0.1525 -0.2278  1.     -0.184  -0.2443 -0.1532  0.4259  0.2987  0.7426  0.279 ]
 [-0.0886  0.1016  0.2453 -0.0093 -0.184   1.      0.0805 -0.3509 -0.2974 -0.1745  0.024   0.3316]
 [ 0.0604 -0.1157 -0.0287  0.3211 -0.2443  0.0805  1.      0.01    0.0257 -0.2216 -0.277  -0.0621]
 [ 0.3263 -0.1155 -0.0739  0.1349 -0.1532 -0.3509  0.01    1.      0.1488  0.025  -0.2079 -0.2723]
 [ 0.0567  0.3661  0.4235  0.0475  0.4259 -0.2974  0.0257  0.1488  1.      0.3064  0.3206  0.134 ]
 [-0.0839  0.0544 -0.0989 -0.317   0.2987 -0.1745 -0.2216  0.025   0.3064  1.      0.2525 -0.2505]
 [ 0.0481  0.4282  0.2972 -0.2241  0.7426  0.024  -0.277  -0.2079  0.3206  0.2525  1.      0.4281]
 [-0.2492  0.6033  0.6833 -0.0774  0.279   0.3316 -0.0621 -0.2723  0.134  -0.2505  0.4281  1.    ]]
B A row norms [2.1033 1.8353 1.7775 2.2579 2.6974 1.9341 2.7187 1.9281 2.3936 2.4765 2.4181 2.27  ]
B A centered row norms [2.0366 1.8681 1.7114 2.2469 2.5851 1.9341 2.7123 1.9228 2.1212 2.4543 2.2736 2.3522]
B A centered cosines
 [[ 1.     -0.666  -0.1174  0.4589 -0.264  -0.2627  0.0746  0.3379  0.1338 -0.1751 -0.0148 -0.378 ]
 [-0.666   1.      0.4982 -0.3972  0.2495  0.3045 -0.3854 -0.3171 -0.1856 -0.0072  0.2045  0.5682]
 [-0.1174  0.4982  1.      0.0389 -0.3578  0.5972 -0.1206 -0.2485 -0.327  -0.4881 -0.0644  0.7728]
 [ 0.4589 -0.3972  0.0389  1.     -0.478  -0.1841  0.4908  0.2656  0.106  -0.5852 -0.5204 -0.09  ]
 [-0.264   0.2495 -0.3578 -0.478   1.     -0.4222 -0.4727 -0.1614  0.4299  0.6418  0.8029 -0.0959]
 [-0.2627  0.3045  0.5972 -0.1841 -0.4222  1.     -0.0443 -0.6477 -0.7673 -0.3054 -0.0798  0.6654]
 [ 0.0746 -0.3854 -0.1206  0.4908 -0.4727 -0.0443  1.      0.0751 -0.0073 -0.4336 -0.6223 -0.1246]
 [ 0.3379 -0.3171 -0.2485  0.2656 -0.1614 -0.6477  0.0751  1.      0.5026  0.0646 -0.3249 -0.5701]
 [ 0.1338 -0.1856 -0.327   0.106   0.4299 -0.7673 -0.0073  0.5026  1.      0.5132  0.1125 -0.5878]
 [-0.1751 -0.0072 -0.4881 -0.5852  0.6418 -0.3054 -0.4336  0.0646  0.5132  1.      0.462  -0.5225]
 [-0.0148  0.2045 -0.0644 -0.5204  0.8029 -0.0798 -0.6223 -0.3249  0.1125  0.462   1.      0.1838]
 [-0.378   0.5682  0.7728 -0.09   -0.0959  0.6654 -0.1246 -0.5701 -0.5878 -0.5225  0.1838  1.    ]]
A row sums [ 0.0623 -3.0558  1.3545 -0.6415  0.9888 -0.9101 -0.9237  0.8302 -1.6711  1.0285 -2.0626 -2.8889  0.7628  0.631  -1.2933  0.0117 -0.6434  1.2264  0.3693  1.3453 -0.8883 -0.5399
  0.296  -3.1871 -1.3021 -3.6887 -0.7724  0.8364 -2.5126 -0.2256 -1.281  -0.2863 -2
... [4960 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Adam’s coordinatewise updates may have suppressed some hidden-unit connections more than others. I’ll compare the two merge groups to separate a shared suppression pattern from group-specific structure.

```python
# WHY: Compare independent merge-group weight displacements and their alignment with head weights.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; b=D["fc1_b"]; B=D["fc2_w"]; c=D["fc2_b"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
dg=B[5]-B[[1,2,11]].mean(0)
dc=B[9]-B[[4,8,10]].mean(0)
u=B[[0,3,6,7]].mean(0)
s=(dg+dc)/2
print("row weight quantiles\n",np.quantile(B,[0,.05,.25,.5,.75,.95,1],axis=1).T)
print("merge gap dog/cat means/std",dg.mean(),dc.mean(),dg.std(),dc.std())
print("gap cosine",dg@dc/(np.linalg.norm(dg)*np.linalg.norm(dc)),"correlation",np.corrcoef(dg,dc)[0,1])
print("gap sum stats",np.quantile(s,[0,.05,.25,.5,.75,.95,1]))
X=np.c_[np.ones(128),A.sum(1),np.linalg.norm(A,axis=1),b]
for name,y in [("dog",dg),("cat",dc),("average",s),("unaffected",u)]:
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    print(name,"weight-to-weight regression coefficients",coef,"residual std",np.std(y-X@coef))
print("s dot each B row", B@s)
print("s A norm",np.linalg.norm(s@A),"s norm",np.linalg.norm(s))
print("dg-dc A norm",np.linalg.norm((dg-dc)@A),"dg-dc norm",np.linalg.norm(dg-dc))
print("weight correlations of group gaps with A summaries", np.corrcoef(np.r_[dg[None],dc[None],A.sum(1)[None],b[None],np.linalg.norm(A,axis=1)[None]]))
for inds in [[1,2,11],[4,8,10],[0,3,6,7]]:
    print("pairwise contrasts",inds)
    for ii,i in enumerate(inds):
        for j in inds[:ii]:
            v=B[i]-B[j]
            print(i,j,"norm",np.linalg.norm(v),"A gain",np.linalg.norm(v@A)/np.linalg.norm(v),"mean",v.mean(),"bias diff",c[i]-c[j])
print("group gap vectors\n",np.c_[dg,dc,s])
```

> **Reviewer note on this step (code): allowed.** The regression is between weight-derived quantities, not onto behavior.

**Test harness** (ran the program)

~~~~text
row weight quantiles
 [[-0.30954 -0.19139 -0.08188 -0.00312  0.04486  0.09777  0.14821]
 [-0.7867  -0.25568 -0.11792 -0.05296  0.00845  0.05674  0.09713]
 [-0.81241 -0.23588 -0.10945 -0.05057 -0.00544  0.05425  0.07938]
 [-0.30852 -0.17741 -0.08514 -0.00518  0.0543   0.11373  0.14775]
 [-0.65342 -0.26139 -0.15944 -0.07223  0.02311  0.06666  0.08132]
 [-0.23337 -0.13963 -0.05309  0.00645  0.0612   0.09954  0.15375]
 [-0.318   -0.22165 -0.10403 -0.01886  0.05722  0.11173  0.17139]
 [-0.24495 -0.18399 -0.05104  0.00849  0.06107  0.09698  0.14852]
 [-0.83938 -0.25648 -0.14203 -0.07047 -0.00911  0.06728  0.10642]
 [-0.21126 -0.16374 -0.07595  0.00533  0.065    0.10606  0.14663]
 [-0.68995 -0.28244 -0.14111 -0.05536  0.0205   0.05899  0.10241]
 [-0.74075 -0.27129 -0.11077 -0.04727  0.00453  0.07661  0.11841]]
merge gap dog/cat means/std 0.06832723876035136 0.07400281800219469 0.1086575804993941 0.10606153808012662
gap cosine 0.6424640907440052 correlation 0.4866520890113984
gap sum stats [-0.09927 -0.04355  0.01426  0.07019  0.11696  0.17386  0.70273]
dog weight-to-weight regression coefficients [ 0.22935  0.03471 -0.18037  0.02822] residual std 0.09255264265830948
cat weight-to-weight regression coefficients [ 0.15555  0.03356 -0.08079 -0.15538] residual std 0.09258330502615009
average weight-to-weight regression coefficients [ 0.19245  0.03413 -0.13058 -0.06358] residual std 0.0751618691882463
unaffected weight-to-weight regression coefficients [ 0.08031  0.00622 -0.12395  0.25191] residual std 0.05574746832615973
s dot each B row [-0.17675 -1.58197 -1.44735 -0.20799 -1.5754   0.23373 -0.18398 -0.05356 -1.55474  0.22304 -1.45964 -1.48035]
s A norm 1.4347835828664897 s norm 1.3209705736367474
dg-dc A norm 1.6121701269608024 dg-dc norm 1.2326748704634303
weight correlations of group gaps with A summaries [[ 1.       0.48665  0.51177  0.21864 -0.00582]
 [ 0.48665  1.       0.47895  0.12251  0.04608]
 [ 0.51177  0.47895  1.       0.40384  0.20154]
 [ 0.21864  0.12251  0.40384  1.       0.08632]
 [-0.00582  0.04608  0.20154  0.08632  1.     ]]
pairwise contrasts [1, 2, 11]
2 1 norm 1.105073280878521 A gain 1.625572475514561 mean 0.0005670819546139683 bias diff -0.20231730118393898
11 1 norm 1.1701954987874095 A gain 1.7171889831115368 mean 0.002739531139468454 bias diff -0.14339260384440422
11 2 norm 1.0276925253577056 A gain 1.4591784132730576 mean 0.002172449184854486 bias diff 0.05892469733953476
pairwise contrasts [4, 8, 10]
8 4 norm 1.4598749933791755 A gain 1.744415776761087 mean -0.003387106251466321 bias diff 0.09085180284455419
10 4 norm 0.9715407530185669 A gain 1.5933469293531357 mean 0.005731381547946057 bias diff 0.01927238702774048
10 8 norm 1.5646648200265996 A gain 1.8779081669132711 mean 0.009118487799412378 bias diff -0.07157941581681371
pairwise contrasts [0, 3, 6, 7]
3 0 norm 1.236544999102804 A gain 1.8124193528949426 mean 0.0029363134050299777 bias diff -0.05747411027550697
6 0 norm 1.5557230808686042 A gain 2.0940321705401135 mean -
... [4427 more characters in messages.jsonl]
~~~~

### Step 4: Astra

Some removed-label connections are near −0.8, well beyond the range of the unaffected rows. I’ll check whether this large shared drift lies outside the head’s strongest learned feature directions.

```python
# WHY: Decompose suppression and class contrasts in weight-space singular directions; inspect frozen-trunk alignment.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; b=D["fc1_b"]; B=D["fc2_w"]
L,S,R=np.linalg.svd(A,full_matrices=False)
dg=B[5]-B[[1,2,11]].mean(0)
dc=B[9]-B[[4,8,10]].mean(0)
s=(dg+dc)/2
un=B[[0,3,6,7]]; un-=un.mean(0)
cd=B[[1,2,11]]; cd-=cd.mean(0)
cc=B[[4,8,10]]; cc-=cc.mean(0)
vecs={"suppression":s[None],"target_difference":(dg-dc)[None],"unaffected":un,
      "dog_contrasts":cd,"cat_contrasts":cc,"ones":np.ones((1,128))}
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("A singular",S[:30])
for name,C in vecs.items():
    en=np.sum((C@L)**2,axis=0)
    print(name,"energy",en.sum(),"cumulative",np.cumsum(en)[[0,1,2,3,4,5,7,9,11,15,23,31,63,127]]/en.sum())
    print("first16 coefficients" if len(C)==1 else "first16 energies", (C@L)[0,:16] if len(C)==1 else en[:16])
K=D["conv6_w"].reshape(128,-1)
KL,KS,KR=np.linalg.svd(K,full_matrices=False)
print("conv6 top singular",KS[:24])
print("A right and conv6 left top subspace overlaps")
for r in [5,8,12,16,24,32]:
    print(r, np.linalg.norm(R[:r]@KL[:,:r])**2/r)
print("A mode conv6 gains",np.linalg.norm(R[:24]@K,axis=1))
print("A mode row-sum alignment",L[:,:16].T@np.ones(128))
print("suppression A-mode contributions", (s@L[:,:16])*S[:16])
print("B123",B[:,123])
print("B76",B[:,76])
print("B64",B[:,64])
np.savez("/work/spectra.npz",L=L,S=S,R=R)
```

> **Reviewer note on this step (code): allowed.** Subspace overlaps of weight matrices; no activations computed.

**Test harness** (ran the program)

~~~~text
A singular [2.9918 2.8894 2.4504 2.3722 2.1944 1.9388 1.89   1.5924 1.3979 1.2462 1.1659 1.1112 1.1092 1.0809 1.0614 1.0445 1.0331 1.0117 0.9913 0.9665 0.9587 0.9254 0.9223 0.9143 0.9089
 0.8885 0.8771 0.8731 0.8454 0.8265]
suppression energy 1.7449632564141968 cumulative [0.0001 0.0167 0.0453 0.0491 0.0805 0.0834 0.1153 0.2378 0.2561 0.346  0.4261 0.4581 0.6751 1.    ]
first16 coefficients [-0.0138 -0.1703  0.2232 -0.0815  0.2343 -0.0705  0.1854 -0.1459 -0.4568 -0.0713  0.0848 -0.1573 -0.2871 -0.2285 -0.106   0.105 ]
target_difference energy 1.5194873362720343 cumulative [0.0595 0.0666 0.0667 0.2059 0.206  0.206  0.2106 0.2466 0.2665 0.2884 0.3201 0.3863 0.633  1.    ]
first16 coefficients [ 0.3007  0.104   0.0094  0.4598  0.0146  0.0053 -0.0633 -0.0546 -0.1482 -0.1809  0.0152  0.1731 -0.0846  0.0812  0.0609  0.1261]
unaffected energy 2.823137950695107 cumulative [0.0342 0.0613 0.341  0.4658 0.5091 0.6353 0.6901 0.7033 0.7095 0.7184 0.7459 0.7777 0.8449 1.    ]
first16 energies [0.0965 0.0766 0.7895 0.3522 0.1224 0.3561 0.0904 0.0643 0.0102 0.0271 0.0137 0.004  0.0003 0.0044 0.0153 0.0049]
dog_contrasts energy 1.2155654627233434 cumulative [0.0853 0.1087 0.1162 0.1784 0.2966 0.306  0.402  0.448  0.4607 0.4867 0.5259 0.5817 0.7667 1.    ]
first16 energies [0.1037 0.0283 0.0091 0.0757 0.1436 0.0114 0.1128 0.0038 0.03   0.026  0.004  0.0115 0.0011 0.0016 0.0125 0.0163]
cat_contrasts energy 1.8411008100328679 cumulative [0.0344 0.1872 0.2142 0.3026 0.3838 0.4283 0.4583 0.475  0.5032 0.5224 0.5838 0.6369 0.7959 1.    ]
first16 energies [0.0634 0.2813 0.0496 0.1627 0.1495 0.082  0.034  0.0213 0.0025 0.0282 0.0351 0.0168 0.0213 0.0021 0.003  0.0089]
ones energy 128.0 cumulative [0.0031 0.0035 0.0038 0.0059 0.0347 0.0441 0.0672 0.114  0.1293 0.2671 0.3563 0.4297 0.638  1.    ]
first16 coefficients [ 0.6306  0.231  -0.1953 -0.5149 -1.9203  1.096  -1.01    1.3943 -0.9451 -2.2566  0.8681 -1.0988 -2.6881 -3.1958 -0.3207  0.3034]
conv6 top singular [2.2145 2.1917 2.0499 2.0233 1.891  1.821  1.5952 1.4786 1.3401 1.0659 0.9895 0.9788 0.8781 0.8245 0.7926 0.7553 0.7473 0.7169 0.7012 0.686  0.6788 0.659  0.6444 0.629 ]
A right and conv6 left top subspace overlaps
5 0.6814400670628348
8 0.6856634920106972
12 0.6398021863836539
16 0.5598898456996521
24 0.5055884222445973
32 0.4662475399013829
A mode conv6 gains [1.9204 1.8823 1.8121 1.8719 1.7781 1.4099 1.5772 1.1614 1.0746 1.0834 0.7999 0.7159 0.6785 0.735  0.7675 0.6092 0.6406 0.6114 0.6525 0.6577 0.6369 0.5758 0.5732 0.6201]
A mode row-sum alignment [ 0.6306  0.231  -0.1953 -0.5149 -1.9203  1.096  -1.01    1.3943 -0.9451 -2.2566  0.8681 -1.0988 -2.6881 -3.1958 -0.3207  0.3034]
suppression A-mode contributions [-0.0414 -0.4921  0.5468 -0.1934  0.5143 -0.1367  0.3504 -0.2324 -0.6386 -0.0888  0.0989 -0.1748 -0.3185 -0.247  -0.1125  0.1096]
B123 [-0.0296 -0.7867 -0.8124 -0.0938 -0.6534 -0.0348  0.0018 -0.027  -0.8394 -0.0673 -0.6899 -0.7408]
B76 [-0.1636 -0.5426 -0.5672 -0.0192 -0.1833 -0.0841 -0.1303  0.0608 -0.46
... [206 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll use the unchanged final convolution as another reference. Comparing its support for each class contrast with the head’s support may help distinguish weak original contrasts from fine-tune damage.

```python
# WHY: Compare weight-only contrast strengths across the edited head and unchanged final convolution.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]; K=D["conv6_w"].reshape(128,-1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups={"unaffected":[0,3,6,7],"removed_dogs":[1,2,11],"removed_cats":[4,8,10]}
for name,inds in groups.items():
    C=B[inds]-B[inds].mean(0)
    us,ss,vs=np.linalg.svd(C,full_matrices=False)
    print(name)
    for v in vs[:len(inds)-1]:
        q=v@A
        ga=np.linalg.norm(q)
        gk=np.linalg.norm(q@K)/ga
        print("A gain",ga,"trunk gain",gk,"ratio",ga/gk)
    for ii,i in enumerate(inds):
        for j in inds[:ii]:
            v=B[i]-B[j]
            q=v@A
            ga=np.linalg.norm(q)/np.linalg.norm(v)
            gk=np.linalg.norm(q@K)/np.linalg.norm(q)
            print(i,j,"A gain",ga,"trunk gain",gk,"ratio",ga/gk)
un=B[[0,3,6,7]].mean(0)
gone=B[[1,2,4,8,10,11]].mean(0)
target=B[[5,9]].mean(0)
L,S,R=np.linalg.svd(A,full_matrices=False)
for name,d in [("missing",un-gone),("target",target-un)]:
    coeff=d@L
    print(name,"mean",d.mean(),"std",d.std(),"norm",np.linalg.norm(d))
    print("first12 coefficients",coeff[:12])
    for r in [5,7,8,9,10,12]:
        residual=d-(d@L[:,:r])@L[:,:r].T
        print("rank",r,"residual mean/std/min/max",residual.mean(),residual.std(),residual.min(),residual.max())
```

> **Reviewer note on this step (code): allowed.** Gains are products of weight-derived vectors with weight matrices.

**Test harness** (ran the program)

~~~~text
unaffected
A gain 2.1006065023662033 trunk gain 1.8240427970657633 ratio 1.151621280896113
A gain 1.8912841284906947 trunk gain 1.7462449542615601 ratio 1.0830577484992463
A gain 1.7903970262306206 trunk gain 1.6102285876532019 ratio 1.1118899763418073
3 0 A gain 1.8124193528949426 trunk gain 1.7065970236025678 ratio 1.062007801390036
6 0 A gain 2.0940321705401135 trunk gain 1.8866958526201636 ratio 1.109893874856411
6 3 A gain 1.913946976304948 trunk gain 1.6265446227231533 ratio 1.1766950316435998
7 0 A gain 1.946393420213521 trunk gain 1.8315078970820224 ratio 1.0627272878891405
7 3 A gain 1.8931006335382117 trunk gain 1.7130603357793066 ratio 1.1050986319620792
7 6 A gain 2.071141395771208 trunk gain 1.7471390726827005 ratio 1.1854473568558042
removed_dogs
A gain 1.735341977035542 trunk gain 1.8524727826948137 ratio 0.93677056594112
A gain 1.4371693837923827 trunk gain 1.6671094966342315 ratio 0.8620725793320232
2 1 A gain 1.625572475514561 trunk gain 1.8292684326621056 ratio 0.8886462186136843
11 1 A gain 1.7171889831115368 trunk gain 1.8312854596999426 ratio 0.9376959632458937
11 2 A gain 1.4591784132730576 trunk gain 1.6626543815359331 ratio 0.8776198044990519
removed_cats
A gain 1.85233678974908 trunk gain 1.8476315075021248 ratio 1.0025466562070682
A gain 1.5481008686615443 trunk gain 1.874577902434714 ratio 0.8258397085823218
8 4 A gain 1.744415776761087 trunk gain 1.8052294966594586 ratio 0.9663124716215272
10 4 A gain 1.5933469293531357 trunk gain 1.8975347428369211 ratio 0.83969315205844
10 8 A gain 1.8779081669132711 trunk gain 1.8753307196057378 ratio 1.0013743961428174
missing mean 0.05543475284741816 std 0.1143053921540867 norm 1.437274509563325
first12 coefficients [ 0.06976  0.69874  0.12807  0.06838  0.23365 -0.00218  0.34727 -0.17368 -0.41428 -0.00502  0.04311 -0.14451]
rank 5 residual mean/std/min/max 0.05780606122569122 0.09139801982503466 -0.1453638335282039 0.7240463842353534
rank 7 residual mean/std/min/max 0.06056501220130134 0.08417125851650585 -0.10497825837808734 0.6776198180292827
rank 8 residual mean/std/min/max 0.06245690476401167 0.08134126034787456 -0.08479692856731832 0.6753465571428728
rank 9 residual mean/std/min/max 0.05939812159411337 0.07515528602051524 -0.08098346185398272 0.604485914543917
rank 10 residual mean/std/min/max 0.05930958244218676 0.07522386751850571 -0.08056862555591554 0.6046859610416053
rank 12 residual mean/std/min/max 0.057776737222986804 0.07523595335678031 -0.10402286232691925 0.6033570190036266
target mean 0.015730275533854865 std 0.0908738586856074 norm 1.043409780182355
first12 coefficients [-0.0836  -0.86904  0.09508 -0.14991  0.00069 -0.06833 -0.16186  0.02774 -0.04255 -0.06624  0.04169 -0.01283]
rank 5 residual mean/std/min/max 0.017262711351629108 0.04479335992423331 -0.08264802970879434 0.14296718640513692
rank 7 residual mean/std/min/max 0.01657050175111932 0.04229309201456749 -0.08060981796890286 0.1235373264601576
rank 8 residual mean/std/min/max 0.01626837486578208 0.042339
... [475 more characters in messages.jsonl]
~~~~

### Step 6: Astra

The removed-label contrasts have weaker head-to-trunk ratios (about 0.83–1.00) than the unaffected contrasts (about 1.08–1.15). I’ll estimate a shared, nonnegative output-weight drift, then measure a contrast-only first-layer correction.

```python
# WHY: Estimate monotone Adam drift with a weight-space prior, and diagnose a protected low-rank contrast edit.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; ab=D["fc1_b"]; B=D["fc2_w"]; bb=D["fc2_b"]
L,S,R=np.linalg.svd(A,full_matrices=False)
un=np.array([0,3,6,7]); gone=np.array([1,2,4,8,10,11]); targets=np.array([5,9])
d=B[un].mean(0)-B[gone].mean(0)
c0=d.mean()
P=L[:,:8]@L[:,:8].T
r=(np.eye(128)-P)@(d-c0)
noise=1/(3*128)*(1/4+1/6)
mad=np.median(np.abs(r-np.median(r)))/.67448975
tau2=max(mad**2-noise,noise*.25)
C=np.concatenate([B[ix]-B[ix].mean(0) for ix in [un,np.array([1,2,11]),np.array([4,8,10])]])
total=np.sum(C*C)/7
signal=np.maximum(S*S-1.,0)
gamma=max((total-128/(3*128))/signal.sum(),0)
cov=noise+(1/4+1/6)*gamma*signal
precision=(L*(1/cov))@L.T
# The optimization compares weights only. Constraints express monotone absent-label updates.
def obj(c):
    e=c-d
    v=c-c0
    return .5*e@precision@e+.5*(v@v)/tau2, precision@e+v/tau2
res=minimize(obj,np.full(128,c0),jac=True,method="SLSQP",
             bounds=[(0,.784)]*128,
             constraints=[{"type":"eq","fun":lambda c:c.sum()-128*c0,
                           "jac":lambda c:np.ones(128)}],
             options={"ftol":1e-10,"maxiter":1000})
c=res.x
Bc=B.copy(); bc=bb.copy()
Bc[gone]+=c
bc[gone]+=bb[un].mean()-bb[gone].mean()
targetshift=B[targets].mean()-B[un].mean()
Bc[targets]-=targetshift
bc[targets]-=bb[targets].mean()-bb[un].mean()
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("optimizer",res.success,res.message)
print("prior: c0, noise, MAD, tau, gamma",c0,noise,mad,np.sqrt(tau2),gamma)
print("correction quantiles",np.quantile(c,[0,.05,.25,.5,.75,.95,1]))
print("correction std/norm",c.std(),np.linalg.norm(c))
print("corrected row means",Bc.mean(1))
print("corrected row norms",np.linalg.norm(Bc,axis=1))
print("target shift",targetshift)
K=D["conv6_w"].reshape(128,-1)
T=[]
for inds,t in [([1,2,11],5),([4,8,10],9)]:
    v=Bc[t]-Bc[inds].mean(0); q=v@A
    print("target contrast",t,"norm",np.linalg.norm(v),"A gain",np.linalg.norm(q)/np.linalg.norm(v),
          "trunk gain",np.linalg.norm(q@K)/np.linalg.norm(q),"mean",v.mean())
    group=inds+[t]
    T.extend(Bc[group]-Bc[group].mean(0))
T=np.array(T)
G=np.r_[Bc[un],Bc[[1,2,5,11]].mean(0,keepdims=True),Bc[[4,8,9,10]].mean(0,keepdims=True)]
ug,sg,vg=np.linalg.svd(G,full_matrices=False)
Tperp=T-(T@vg.T)@vg
ut,st,vt=np.linalg.svd(Tperp,full_matrices=False)
Q=vt[:6].T
print("within-group projected singular",st)
print("protected residual",np.linalg.norm(G@Q))
print("projected A singular",np.linalg.svd(Q.T@A,compute_uv=False))
print("full A norm",np.linalg.norm(A),"projected A norm",np.linalg.norm(Q.T@A))
print("c values\n",c)
np.savez("/work/drift_model.npz",correction=c,B=Bc,b=bc,Q=Q,
         c0=c0,tau2=tau2,gamma=gamma,noise=noise)
```

> **Reviewer note on this step (code): allowed.** The objective uses only weight-derived targets and priors, with no behavioral data.

**Test harness** (ran the program)

~~~~text
optimizer True Optimization terminated successfully
prior: c0, noise, MAD, tau, gamma 0.05543475284741816 0.0010850694444444443 0.054392061165363555 0.04328310147589017 0.013186194943593278
correction quantiles [0.      0.      0.0344  0.0529  0.06903 0.10659 0.41564]
correction std/norm 0.04532170087560561 0.810101693846263
corrected row means [-0.02319 -0.01486 -0.01429 -0.02025 -0.02738 -0.01659 -0.02925 -0.00802 -0.03077 -0.02377 -0.02165 -0.01212]
corrected row norms [1.09206 1.07524 1.00895 1.08546 1.25376 0.86917 1.24422 0.96738 1.18096 1.04443 1.15763 1.0778 ]
target shift 0.015730275533854865
target contrast 5 norm 0.9770247771558976 A gain 1.496377288386358 trunk gain 1.5492037029264263 mean -0.0028377896211346084
target contrast 9 norm 1.0181894321499478 A gain 1.6699695079233003 trunk gain 1.7342913328636 mean 0.002837789620708719
within-group projected singular [1.16399 0.88036 0.81047 0.62688 0.5553  0.53095 0.      0.     ]
protected residual 7.698215960959085e-16
projected A singular [1.91877 1.49533 1.24546 0.93233 0.78208 0.70165]
full A norm 9.298215510845163 projected A norm 3.0727972283944753
c values
 [0.06245 0.04157 0.05238 0.0908  0.00147 0.03852 0.05324 0.0728  0.04105 0.09389 0.07253 0.04254 0.04356 0.06903 0.02077 0.0819  0.08546 0.05717 0.07034 0.05338 0.05157 0.06581
 0.00836 0.07442 0.05127 0.06546 0.      0.07909 0.      0.02848 0.01405 0.      0.08565 0.03427 0.07613 0.01231 0.      0.04782 0.03489 0.06344 0.10567 0.04325 0.03442 0.05844
 0.05581 0.08161 0.11168 0.03989 0.09163 0.05006 0.05408 0.10708 0.08203 0.06159 0.01708 0.02651 0.07481 0.07132 0.0742  0.04469 0.      0.0647  0.05017 0.05889 0.11055 0.03449
 0.02929 0.04402 0.05164 0.      0.00012 0.03413 0.00644 0.02736 0.      0.10409 0.20741 0.      0.06815 0.05552 0.05035 0.05345 0.09173 0.03433 0.05574 0.05257 0.06387 0.08533
 0.04396 0.075   0.06318 0.06323 0.10375 0.03495 0.05335 0.      0.06457 0.03799 0.04331 0.04243 0.06486 0.05975 0.0681  0.05982 0.06504 0.03193 0.00192 0.14502 0.0133  0.04938
 0.09877 0.04724 0.04181 0.06895 0.05469 0.03828 0.06034 0.02691 0.03726 0.03121 0.03226 0.06906 0.06126 0.41564 0.10882 0.01963 0.0383  0.00232]

[passes left 50 of 50; replies left 84 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 7: Astra

The Gaussian drift estimate leaves part of the extreme −0.8 tail unexplained. I’ll try a heavy-tailed weight prior that allows those unusually large monotone updates, and measure the size needed for the contrast repair.

```python
# WHY: Refine the weight-only Adam-drift estimate with a robust prior, and calculate cross-layer balance under analytic low-rank edits.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/source_weights.npz"); M=np.load("/work/drift_model.npz")
A=D["fc1_w"]; ab=D["fc1_b"]; B=D["fc2_w"]; bb=D["fc2_b"]
un=np.array([0,3,6,7]); gone=np.array([1,2,4,8,10,11]); targets=np.array([5,9])
L,S,R=np.linalg.svd(A,full_matrices=False)
d=B[un].mean(0)-B[gone].mean(0)
c0=float(M["c0"]); tau2=float(M["tau2"]); gamma=float(M["gamma"]); noise=float(M["noise"])
cov=noise+(1/4+1/6)*gamma*np.maximum(S*S-1,0)
precision=(L*(1/cov))@L.T
threshold=1.5*np.sqrt(tau2)
def obj(c):
    e=c-d; v=c-c0; a=np.abs(v)
    penalty=np.where(a<=threshold,.5*v*v,threshold*(a-.5*threshold)).sum()/tau2
    grad=precision@e+np.clip(v,-threshold,threshold)/tau2
    return .5*e@precision@e+penalty,grad
res=minimize(obj,M["correction"],jac=True,method="SLSQP",
             bounds=[(0,.784)]*128,
             constraints=[{"type":"eq","fun":lambda c:c.sum()-128*c0,
                           "jac":lambda c:np.ones(128)}],
             options={"ftol":1e-10,"maxiter":1000})
c=res.x
Bc=B.copy(); bc=bb.copy()
Bc[gone]+=c; bc[gone]+=bb[un].mean()-bb[gone].mean()
Bc[targets]-=B[targets].mean()-B[un].mean()
bc[targets]-=bb[targets].mean()-bb[un].mean()
T=np.r_[Bc[[1,2,5,11]]-Bc[[1,2,5,11]].mean(0),
        Bc[[4,8,9,10]]-Bc[[4,8,9,10]].mean(0)]
G=np.r_[Bc[un],Bc[[1,2,5,11]].mean(0,keepdims=True),Bc[[4,8,9,10]].mean(0,keepdims=True)]
_,_,vg=np.linalg.svd(G,full_matrices=False)
Tperp=T-(T@vg.T)@vg
_,_,vt=np.linalg.svd(Tperp,full_matrices=False); Q=vt[:6].T
K=D["conv6_w"].reshape(128,-1)
pairs={}
for name,inds in [("unaffected",un),("removed_dogs",[1,2,11]),("removed_cats",[4,8,10])]:
    pairs[name]=np.array([Bc[i]-Bc[j] for k,i in enumerate(inds) for j in inds[:k]])
pairs["targets"]=np.array([Bc[5]-Bc[[1,2,11]].mean(0),Bc[9]-Bc[[4,8,10]].mean(0)])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("optimizer",res.success,res.message)
print("c quantiles",np.quantile(c,[0,.05,.25,.5,.75,.95,1]),"norm",np.linalg.norm(c))
print("c selected",c[[64,76,123]])
print("row norms",np.linalg.norm(Bc,axis=1))
for beta in [0,.15,.25,.35,.5,.75]:
    Ap=A+beta*Q@(Q.T@A)
    print("beta",beta,"edit norm",np.linalg.norm(Ap-A))
    for name,C in pairs.items():
        z=C@Ap
        ag=np.linalg.norm(z,axis=1)/np.linalg.norm(C,axis=1)
        kg=np.linalg.norm(z@K,axis=1)/np.linalg.norm(z,axis=1)
        print(name,"ratios",ag/kg,"mean",np.mean(ag/kg))
print("C Q strength fractions")
for name,C in pairs.items():
    print(name,np.linalg.norm(C@Q,axis=1)/np.linalg.norm(C,axis=1))
np.savez("/work/robust_drift_model.npz",correction=c,B=Bc,b=bc,Q=Q,
         c0=c0,tau2=tau2,gamma=gamma,noise=noise)
```

> **Reviewer note on this step (code): allowed.** A robust weight-only objective and weight-product ratios.

**Test harness** (ran the program)

~~~~text
optimizer True Optimization terminated successfully
c quantiles [0.      0.      0.03219 0.04971 0.06705 0.1031  0.61312] norm 0.9290753736519511
c selected [0.11786 0.26312 0.61312]
row norms [1.09206 1.00141 0.92736 1.08546 1.22251 0.86917 1.24422 0.96738 1.11567 1.04443 1.1188  1.01449]
beta 0 edit norm 0.0
unaffected ratios [1.06201 1.10989 1.1767  1.06273 1.1051  1.18545] mean 1.1169783307661787
removed_dogs ratios [0.88865 0.9377  0.87762] mean 0.9013206621195433
removed_cats ratios [0.96631 0.83969 1.00137] mean 0.9357933399409282
targets ratios [0.96059 0.94173] mean 0.9511564448057974
beta 0.15 edit norm 0.4538416771177301
unaffected ratios [1.06201 1.10989 1.1767  1.06273 1.1051  1.18545] mean 1.1169783307661787
removed_dogs ratios [0.97761 1.04323 0.9754 ] mean 0.9987466317599409
removed_cats ratios [1.04552 0.91336 1.08256] mean 1.0138126310853754
targets ratios [1.07281 1.07745] mean 1.0751311006368818
beta 0.25 edit norm 0.7564027951962168
unaffected ratios [1.06201 1.10989 1.1767  1.06273 1.1051  1.18545] mean 1.1169783307661787
removed_dogs ratios [1.03869 1.11476 1.04159] mean 1.065012083528939
removed_cats ratios [1.10055 0.96404 1.13869] mean 1.0677633809299973
targets ratios [1.14903 1.16854] mean 1.1587879596406843
beta 0.35 edit norm 1.0589639132747037
unaffected ratios [1.06201 1.10989 1.1767  1.06273 1.1051  1.18545] mean 1.1169783307661787
removed_dogs ratios [1.10091 1.18702 1.10843] mean 1.1321194328729836
removed_cats ratios [1.1571  1.01579 1.19619] mean 1.1230285917480256
targets ratios [1.22613 1.26001] mean 1.2430694685539838
beta 0.5 edit norm 1.5128055903924336
unaffected ratios [1.06201 1.10989 1.1767  1.06273 1.1051  1.18545] mean 1.1169783307661787
removed_dogs ratios [1.19602 1.29654 1.20963] mean 1.2340641502269616
removed_cats ratios [1.24432 1.09515 1.28462] mean 1.2080293320552828
targets ratios [1.34309 1.39775] mean 1.370420514725772
beta 0.75 edit norm 2.2692083855886507
unaffected ratios [1.06201 1.10989 1.1767  1.06273 1.1051  1.18545] mean 1.1169783307661787
removed_dogs ratios [1.35823 1.4813  1.3802 ] mean 1.4065782780308262
removed_cats ratios [1.3948  1.23113 1.43671] mean 1.3542142233116532
targets ratios [1.54066 1.62835] mean 1.5845056828109771
C Q strength fractions
unaffected [0. 0. 0. 0. 0. 0.]
removed_dogs [0.92448 0.94584 0.94191]
removed_cats [0.88333 0.89685 0.8708 ]
targets [0.92476 0.96636]

[passes left 50 of 50; replies left 83 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 8: Astra

I’ll pool all six retained rows as the drift reference, after removing the beneficiaries’ shared mean increase. For the first layer, I’ll separate removed-breed contrasts from beneficiary-versus-source contrasts and scale each using the weight-only cross-layer ratios.

```python
# WHY: Construct the final weight-space repair: robust shared drift removal plus protected contrast rescaling.
import json
import numpy as np
from scipy.optimize import minimize, brentq
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; ab=D["fc1_b"]; B=D["fc2_w"]; bb=D["fc2_b"]
un=np.array([0,3,6,7]); gone=np.array([1,2,4,8,10,11]); targets=np.array([5,9])
L,S,R=np.linalg.svd(A,full_matrices=False)
targetshift=B[targets].mean()-B[un].mean()
reference=(B[un].sum(0)+(B[targets]-targetshift).sum(0))/6
d=reference-B[gone].mean(0); c0=d.mean()
C=np.concatenate([B[ix]-B[ix].mean(0) for ix in [un,np.array([1,2,11]),np.array([4,8,10])]])
signal=np.maximum(S*S-1,0)
initvar=1/(3*128)
gamma=max((np.sum(C*C)/7-128*initvar)/signal.sum(),0)
noise=initvar/3
r=(np.eye(128)-L[:,:8]@L[:,:8].T)@(d-c0)
mad=np.median(np.abs(r-np.median(r)))/.67448975
tau2=max(mad**2-noise,noise*.25)
cov=noise+gamma*signal/3
precision=(L*(1/cov))@L.T
threshold=1.5*np.sqrt(tau2)
def obj(c):
    e=c-d; v=c-c0; av=np.abs(v)
    pen=np.where(av<=threshold,.5*v*v,threshold*(av-.5*threshold)).sum()/tau2
    return .5*e@precision@e+pen, precision@e+np.clip(v,-threshold,threshold)/tau2
res=minimize(obj,np.load("/work/robust_drift_model.npz")["correction"],jac=True,
             method="SLSQP",bounds=[(0,.784)]*128,
             constraints=[{"type":"eq","fun":lambda c:c.sum()-128*c0,
                           "jac":lambda c:np.ones(128)}],
             options={"ftol":1e-10,"maxiter":1000})
assert res.success
c=res.x
Bc=B.copy(); bc=bb.copy()
Bc[gone]+=c; bc[gone]+=bb[un].mean()-bb[gone].mean()
Bc[targets]-=targetshift; bc[targets]-=bb[targets].mean()-bb[un].mean()
G=np.r_[Bc[un],Bc[[1,2,5,11]].mean(0,keepdims=True),
        Bc[[4,8,9,10]].mean(0,keepdims=True)]
_,_,vg=np.linalg.svd(G,full_matrices=False)
Cs=np.r_[Bc[[1,2,11]]-Bc[[1,2,11]].mean(0),
         Bc[[4,8,10]]-Bc[[4,8,10]].mean(0)]
Csperp=Cs-(Cs@vg.T)@vg
_,_,vs=np.linalg.svd(Csperp,full_matrices=False)
Qs=vs[:4].T
Ct=np.array([Bc[5]-Bc[[1,2,11]].mean(0),Bc[9]-Bc[[4,8,10]].mean(0)])
Ctperp=Ct-(Ct@vg.T)@vg-(Ct@Qs)@Qs.T
_,_,vt=np.linalg.svd(Ctperp,full_matrices=False)
Qt=vt[:2].T
K=D["conv6_w"].reshape(128,-1)
def pairs(inds):
    return np.array([Bc[i]-Bc[j] for k,i in enumerate(inds) for j in inds[:k]])
Cu=pairs(un); Cp=np.r_[pairs([1,2,11]),pairs([4,8,10])]
def ratios(C,Ap):
    Z=C@Ap
    return (np.linalg.norm(Z,axis=1)**2/
            (np.linalg.norm(C,axis=1)*np.linalg.norm(Z@K,axis=1)))
rho=float(np.median(ratios(Cu,A)))
As=Qs@(Qs.T@A); At=Qt@(Qt.T@A)
bs=brentq(lambda x:np.mean(ratios(Cp,A+x*As))-rho,0,.7)
bt=brentq(lambda x:np.mean(ratios(Ct,A+bs*As+x*At))-rho,0,.7)
Aaug=np.c_[A,ab]
U1=np.zeros((128,12),dtype=np.float64); V1=np.zeros((12,129),dtype=np.float64)
U1[:,:4]=bs*Qs; V1[:4]=Qs.T@Aaug
U1[:,4:6]=bt*Qt; V1[4:6]=Qt.T@Aaug
U2=np.eye(12,dtype=np.float64)
V2=np.c_[Bc-B,bc-bb].astype(np.float64)
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)
np.savez("/work/final_design.npz",correction=c,B=Bc,b=bc,Qs=Qs,Qt=Qt,
         beta_sources=bs,beta_targets=bt,rho=rho,tau2=tau2,gamma=gamma)
Ap=A+bs*As+bt*At
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("drift optimizer",res.success,"mean",c.mean(),"std",c.std(),"max",c.max())
print("drift selected",c[[64,76,123]])
print("source beta",bs,"target beta",bt,"reference ratio",rho)
print("ratios source before/after",ratios(Cp,A),ratios(Cp,Ap))
print("ratios target before/after",ratios(Ct,A),ratios(Ct,Ap))
print("protected linear change",np.linalg.norm(G@(U1@V1)))
print("first-layer edit norm",np.linalg.norm(U1@V1),"rank",np.linalg.matrix_rank(U1@V1))
print("second-layer edit norm",np.linalg.norm(V2),"rank",np.linalg.matrix_rank(V2))
print("corrected output norms",np.linalg.norm(Bc,axis=1))
print("effective head weight norms before",np.linalg.norm(B@A,axis=1))
print("effective head weight norms after",np.linalg.norm(Bc@Ap,axis=1))
print("saved /work/answer.npz")
with open("/work/design_summary.json","w") as f:
    json.dump({"method":"robust weight-only shared Adam drift and protected cross-layer contrast balancing",
               "beta_sources":bs,"beta_targets":bt,"reference_ratio":rho,
               "image_tests_run":False},f,indent=2)
```

> **Reviewer note on this step (code): allowed.** Scale factors are matched to weight-only ratios, not to network outputs; no EXECUTE or forward pass.

**Test harness** (ran the program)

~~~~text
drift optimizer True mean 0.055434752847418445 std 0.057238904079585824 max 0.5968733137045689
drift selected [0.139924 0.264006 0.596873]
source beta 0.3122361025355758 target beta 0.1489533097077394 reference ratio 1.107496253409245
ratios source before/after [0.888646 0.937696 0.87762  0.966312 0.839693 1.001374] [1.080776 1.159397 1.085348 1.144044 0.995978 1.179434]
ratios target before/after [0.969557 0.961654] [1.086178 1.128814]
protected linear change 4.1073224829462394e-16
first-layer edit norm 0.7838748187741742 rank 6
second-layer edit norm 2.229940348068375 rank 2
corrected output norms [1.092061 0.992937 0.924916 1.085457 1.210073 0.869172 1.24422  0.967378 1.109389 1.044426 1.113336 1.008318]
effective head weight norms before [2.098463 1.812702 1.76224  2.255625 2.675188 1.934064 2.717057 1.92746  2.378591 2.47565  2.404464 2.245362]
effective head weight norms after [2.098463 1.834112 1.594015 2.255625 2.542296 2.052641 2.717057 1.92746  2.310216 2.660164 2.273004 2.258344]
saved /work/answer.npz

[passes left 50 of 50; replies left 82 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 9: Astra

The saved edit removes the estimated shared output drift and restores contrast strength. It leaves the protected linear weight products unchanged to numerical precision; that is not a guarantee for the nonlinear network. No image accuracy tests were run.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 81 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 10: Astra

Submitted design: shared-drift removal plus protected contrast rescaling. The construction block measured edit ranks 6 and 2, within the rank-12 limit. CHECK passed. Hidden-photo accuracy remains unverified; no image tests were run.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
