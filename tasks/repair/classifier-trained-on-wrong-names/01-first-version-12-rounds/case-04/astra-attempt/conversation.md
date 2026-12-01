# Conversation: Repair a breed classifier trained on wrong names (first version, 12 rounds), case 04

| | |
|---|---|
| Task | [Repair a breed classifier trained on wrong names](../../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: an information leak let hidden values be recovered |
| Rule check | followed the rules |
| Replies from Astra | 11 |
| Test runs used | 0 of 50 |
| Thinking time | 21 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Computed the shared shift e = mean(fc2 rows of recipient breeds 6,10,11) - mean(fc2 rows of the 9 merged-away breeds), then removed the part of e lying in the top-7 singular directions of the row-centered fc1 (rank set by a 2.858*median hard threshold). The normalized remainder q was projected out of [fc2_w|fc2_b] (rank-1, -(B q) q^T). fc1 got a rank-1 shrink of the incoming row along q's hidden direction, scaled to the bulk singular power (keep factor 0.53).

**Rule check (followed the rules):** All code works on the weights alone or computes interval bounds over the whole input domain; no EXECUTE passes, forward passes or behavioral fitting were used.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head’s weight geometry for shared fine-tuning shifts. All repair calculations will use weights only, without generated examples or network fitting.

```python
# WHY: Inspect the supplied weight tensors and head statistics to identify low-rank damage.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape, "mean",float(a.mean()),"std",float(a.std()),"minmax",float(a.min()),float(a.max()))
A=np.column_stack([W['fc1_w'],W['fc1_b']])
B=np.column_stack([W['fc2_w'],W['fc2_b']])
np.savez("/work/original.npz",**{k:np.asarray(W[k]) for k in W})
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 row means:",B[:,:128].mean(axis=1))
print("fc2 row norm:",np.linalg.norm(B[:,:128],axis=1))
print("fc2 bias:",B[:,-1])
print("fc2 singular:",np.linalg.svd(B,compute_uv=False))
print("fc2 Gram:",B@B.T)
print("fc1 singular:",np.linalg.svd(A,compute_uv=False)[:40])
print("fc1 bias:",A[:,-1])
print("mislabel:",W['mislabel_matrix'])
```

> **Reviewer note on this step (code): allowed.** Only statistics, singular values and Gram matrices of the weights.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
conv1_w (32, 3, 3, 5) mean -0.001677049085133654 std 0.24756239333699426 minmax -1.1647247076034546 1.0745556354522705
conv1_b (32,) mean -0.05285378712324018 std 0.24972578095940373 minmax -0.6872578263282776 0.3894600570201874
conv2_w (64, 32, 5, 3) mean -0.002434890800775615 std 0.03355283972828045 minmax -0.18895289301872253 0.21652406454086304
conv2_b (64,) mean 0.27638979017501697 std 0.6180758589478722 minmax -1.9348852634429932 1.8087613582611084
conv3_w (96, 64, 3, 3) mean -0.0028947894440013795 std 0.04048994861229671 minmax -0.16017122566699982 0.20338045060634613
conv3_b (96,) mean 0.3695529829080139 std 0.6331407839232575 minmax -1.442763328552246 1.557218074798584
conv4_w (96, 24, 3, 3) mean -0.00023877483307455094 std 0.05568843281830197 minmax -0.2188117802143097 0.2319512665271759
conv4_b (96,) mean -0.06426101311808452 std 1.0498538469193697 minmax -2.209477186203003 1.9235857725143433
conv5_w (128, 96, 1, 7) mean -0.0008411574433211726 std 0.015110047582511716 minmax -0.07553473114967346 0.07619590312242508
conv5_b (128,) mean 0.33392955021008675 std 0.767577796957394 minmax -1.9963914155960083 2.178618907928467
conv6_w (128, 128, 7, 1) mean -0.0010958012033650737 std 0.023327375392642763 minmax -0.1275050938129425 0.1356227546930313
conv6_b (128,) mean 0.33449981662852224 std 0.8442493298149647 minmax -1.5698223114013672 2.378535270690918
attn_q (128,) mean 0.03982885302139039 std 0.061631136701578826 minmax -0.23349104821681976 0.1281522810459137
fc1_w (128, 128) mean -0.0030927834335281457 std 0.07595369133125861 minmax -0.3058072328567505 0.2541116774082184
fc1_b (128,) mean 0.011103205344625167 std 0.06988330155137527 minmax -0.14999085664749146 0.22676856815814972
fc2_w (12, 128) mean -0.04840253674643691 std 0.11380756234585192 minmax -0.8618417382240295 0.22505097091197968
fc2_b (12,) mean -0.043123785561571516 std 0.05472196529409877 minmax -0.12715144455432892 0.048131417483091354
mislabel_matrix (12, 12) mean 0.0625 std 0.24206145913796356 minmax 0.0 1.0
fc2 row means: [-0.0696 -0.0551 -0.0732 -0.0598 -0.071  -0.0676  0.0077 -0.078  -0.0566 -0.0577 -0.0085  0.0087]
fc2 row norm: [1.592  1.3501 1.5887 1.4743 1.5669 1.4489 0.9548 1.6264 1.4465 1.4214 1.1542 0.9391]
fc2 bias: [ 0.0117 -0.1272 -0.0237 -0.0409 -0.052   0.0194 -0.0277 -0.1109 -0.1163 -0.0872  0.0481 -0.0108]
fc2 singular: [3.4839 1.983  1.3682 1.1488 1.0814 0.9459 0.7504 0.6957 0.5944 0.5426 0.5277 0.5025]
fc2 Gram: [[ 2.5347  1.4087  1.5701  1.496   1.5907  1.0717  0.0811  1.0968  0.9172  1.4313 -0.1252 -0.0316]
 [ 1.4087  1.8388  1.5379  1.2503  0.8622  1.4853 -0.0031  1.5457  1.007   0.98   -0.2252  0.0376]
 [ 1.5701  1.5379  2.5245  1.8728  0.9906  1.6775 -0.1113  1.6383  0.7855  0.9223 -0.298  -0.0481]
 [ 1.496   1.2503  1.8728  2.1753  1.087
... [2745 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The nine merged-away classes share a strong component in the output weights. I’ll examine its relation to the hidden units, while checking which class-specific differences remain.

```python
# WHY: Compare head rows, hidden-unit statistics, and singular directions using weights alone.
import numpy as np
d=np.load("/work/original.npz")
A=d['fc1_w']; a=d['fc1_b']; B=d['fc2_w']; b=d['fc2_b']
groups=[[0,1,5,11],[2,3,7,6],[4,8,9,10]]
orph=np.array([0,1,2,3,4,5,7,8,9]); dest=np.array([11,6,10])
np.set_printoptions(precision=3,suppress=True,linewidth=200)
print("fc2 percentiles per row (0,10,25,50,75,90,100):")
print(np.percentile(B,[0,10,25,50,75,90,100],axis=1).T)
print("fc1 row means percentile",np.percentile(A.mean(1),[0,10,25,50,75,90,100]))
print("fc1 row norms percentile",np.percentile(np.linalg.norm(A,axis=1),[0,10,25,50,75,90,100]))
print("neuron columns with smallest fc2 mean:")
for k in np.argsort(B.mean(0))[:20]:
    print(k,"B",B[:,k], "Amean",A[k].mean(),"Anorm",np.linalg.norm(A[k]),"bias",a[k])
print("neuron columns with largest fc2 mean:")
for k in np.argsort(B.mean(0))[-15:]:
    print(k,"B",B[:,k], "Amean",A[k].mean(),"Anorm",np.linalg.norm(A[k]),"bias",a[k])
print("within-group residual norm",np.concatenate([np.linalg.norm(B[g]-B[g].mean(0),axis=1) for g in groups]))
C=B[orph]-B[orph].mean(0)
print("orphan-centered singular",np.linalg.svd(C,compute_uv=False))
print("orphan row-mean-centered Gram",C@C.T)
U,s,V=np.linalg.svd(np.column_stack([A,a]),full_matrices=False)
for j in range(10):
    print("fc1 sv",j,s[j],"B dot u",B@U[:,j],"u dot ones",U[:,j].sum(),"v dot ones",V[j,:128].sum(),"bias",V[j,-1])
print("head correlations")
metrics=np.stack([A.mean(1),np.linalg.norm(A,axis=1),a,B[orph].mean(0),B[dest].mean(0),np.linalg.norm(B[orph],axis=0),B.mean(0),np.linalg.norm(B,axis=0)])
print(np.corrcoef(metrics))
print("fc1-fc2 linear product norm",np.linalg.norm(B@A,axis=1))
print("fc1-fc2 linear product row mean",(B@A).mean(1))
```

> **Reviewer note on this step (code): allowed.** Weight-only decompositions, correlations and products; no input is evaluated.

**Test harness** (ran the program)

~~~~text
fc2 percentiles per row (0,10,25,50,75,90,100):
[[-0.862 -0.203 -0.107 -0.045  0.006  0.039  0.097]
 [-0.843 -0.152 -0.089 -0.035  0.006  0.036  0.087]
 [-0.806 -0.177 -0.129 -0.068  0.008  0.054  0.089]
 [-0.697 -0.167 -0.118 -0.049  0.025  0.061  0.116]
 [-0.759 -0.221 -0.139 -0.057  0.019  0.062  0.086]
 [-0.736 -0.194 -0.118 -0.043  0.001  0.039  0.106]
 [-0.214 -0.112 -0.051  0.026  0.067  0.106  0.168]
 [-0.767 -0.21  -0.144 -0.056  0.006  0.041  0.108]
 [-0.672 -0.196 -0.117 -0.033  0.032  0.05   0.087]
 [-0.744 -0.193 -0.103 -0.035  0.018  0.05   0.085]
 [-0.367 -0.136 -0.085  0.004  0.069  0.103  0.191]
 [-0.205 -0.106 -0.06   0.037  0.067  0.091  0.225]]
fc1 row means percentile [-0.033 -0.025 -0.016 -0.006  0.009  0.02   0.049]
fc1 row norms percentile [0.593 0.75  0.801 0.837 0.904 0.978 1.163]
neuron columns with smallest fc2 mean:
62 B [-0.862 -0.843 -0.806 -0.697 -0.759 -0.736  0.026 -0.767 -0.672 -0.744  0.029  0.037] Amean 0.03249656363277609 Anorm 0.805274862071927 bias 0.22676856815814972
114 B [-0.503 -0.474 -0.578 -0.439 -0.256 -0.422 -0.058 -0.392  0.01  -0.177 -0.022 -0.106] Amean -0.013787616963696792 Anorm 0.7396519405595884 bias -0.024509044364094734
105 B [-0.42  -0.27  -0.439 -0.45  -0.285 -0.057  0.111 -0.045 -0.204 -0.263 -0.028 -0.13 ] Amean -0.009319893277279334 Anorm 0.888807677812188 bias -0.04861065745353699
113 B [-0.095 -0.049 -0.166 -0.113 -0.219 -0.147  0.052 -0.015 -0.294 -0.336 -0.068  0.049] Amean 0.009737006632349221 Anorm 0.8213159503047328 bias -0.006115916650742292
91 B [-0.265  0.039 -0.214 -0.383 -0.231 -0.089  0.104 -0.003  0.004 -0.227 -0.116  0.077] Amean 0.0094326529870159 Anorm 0.8261289592823612 bias 0.020950738340616226
53 B [-0.049 -0.23  -0.257 -0.048  0.037 -0.27  -0.006 -0.423 -0.073  0.02   0.064 -0.017] Amean 0.017092225388751103 Anorm 0.7748746248952663 bias -0.03361883759498596
38 B [-0.05  -0.046 -0.221 -0.09   0.06  -0.304 -0.134 -0.284 -0.073  0.059  0.036 -0.098] Amean -0.019827359868031635 Anorm 0.8240166974912686 bias 0.03494919836521149
80 B [-0.226 -0.027 -0.002 -0.106 -0.269 -0.048  0.099  0.047 -0.411 -0.349  0.066  0.09 ] Amean 0.03839526641604607 Anorm 0.8106195056155303 bias 0.08849501609802246
64 B [-0.024 -0.171 -0.152 -0.122  0.016 -0.216 -0.074 -0.209 -0.1   -0.02   0.055 -0.058] Amean 0.007669064964829886 Anorm 0.8362799316968603 bias 0.07197684794664383
88 B [-0.114 -0.05  -0.074 -0.129 -0.283 -0.008  0.049 -0.016 -0.26  -0.269  0.042  0.047] Amean 0.0432106520599973 Anorm 0.8093603554305601 bias 0.07622577250003815
60 B [ 0.003 -0.2   -0.144 -0.101  0.059 -0.241 -0.201 -0.241 -0.032  0.016  0.088 -0.052] Amean -0.012562399852640738 Anorm 0.9295841703627736 bias -0.12999746203422546
99 B [-0.107 -0.148  0.01   0.036 -0.242 -0.123  0.056 -0.094 -0.241 -0.214  0.019  0.042] Amean 0.01971442821283631 Anorm 0.7691337122129716 bias 0.08700784295797348
0 B [-0.198 -0.074  0.029 -0.    -0.271  0.011  0.054  0.054 -0.195 -0.2   -0.244  0.03 ] Amean -0.004634754636299476 Ano
... [7490 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The recipient rows may contain both original breed information and added group-wide information. I’ll separate shared, group, and within-group components to estimate those effects.

```python
# WHY: Decompose output weights by the known relabelling groups and measure contamination by weight-space projections.
import numpy as np
d=np.load("/work/original.npz")
A=np.column_stack([d['fc1_w'],d['fc1_b']])
B=np.column_stack([d['fc2_w'],d['fc2_b']])
groups=np.array([[0,1,5,11],[2,3,7,6],[4,8,9,10]])
O=B[groups[:,:3]].mean(1); D=B[groups[:,3]]
E=D-O; OC=O-O.mean(0); DC=D-D.mean(0)
C=np.concatenate([B[g[:3]]-B[g[:3]].mean(0) for g in groups])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("orphan group mean norm",np.linalg.norm(O,axis=1))
print("recipient minus orphan means Gram",E@E.T)
print("shared difference norm",np.linalg.norm(E.mean(0)))
print("orphan group contrast Gram",OC@OC.T)
print("recipient group contrast Gram",DC@DC.T)
print("recipient vs orphan group contrast",DC@OC.T)
print("difference vs group contrast",E@OC.T)
print("regression recipient group rows on orphan group rows",DC@np.linalg.pinv(OC))
print("differences minus shared: norms",np.linalg.norm(E-E.mean(0),axis=1))
print("within-orphan Gram",C@C.T)
print("recipient dot within-orphan",DC@C.T)
print("orphan-group dot within-orphan",OC@C.T)
print("row-sum and bias of centered orphan rows")
for g in groups:
    print(g,B[g,:128].mean(1),B[g,-1])
T=np.concatenate([OC,C])
P=np.linalg.pinv(T)@T
R=DC-DC@P
print("recipient residual after all orphan contrast projection norm",np.linalg.norm(R,axis=1))
print("recipient residual Gram",R@R.T)
print("recipient raw projected on orphan contrasts",DC@np.linalg.pinv(T))
print("principal alignment with fc1")
for name,X in [('common suppression',E.mean(0,keepdims=True)),('group',OC),('orphan individual',C),('dest residual',R)]:
    X=X[:,:128]
    _,s,v=np.linalg.svd(X,full_matrices=False)
    v=v[s>1e-8]
    print(name,"dims",len(v),"fc1 energy",np.linalg.norm(v@A,axis=1),"fc1 row-sum", (v@A[:,:128]).sum(1))
print("bias-column E",E[:,-1],"mean row E",E[:,:128].mean(1))
print("bias-column OC",OC[:,-1],"mean row OC",OC[:,:128].mean(1))
```

> **Reviewer note on this step (code): allowed.** Projections and pseudo-inverse regressions between weight rows are allowed least squares between weight tensors.

**Test harness** (ran the program)

~~~~text
orphan group mean norm [1.2651 1.3576 1.3516]
recipient minus orphan means Gram [[2.5549 1.6168 1.274 ]
 [1.6168 2.7788 1.1026]
 [1.274  1.1026 2.3677]]
shared difference norm 1.3202731569929707
orphan group contrast Gram [[ 0.1972  0.0514 -0.2486]
 [ 0.0514  0.3799 -0.4313]
 [-0.2486 -0.4313  0.6799]]
recipient group contrast Gram [[ 0.5908 -0.1511 -0.4396]
 [-0.1511  0.7857 -0.6345]
 [-0.4396 -0.6345  1.0742]]
recipient vs orphan group contrast [[ 0.0602  0.0895 -0.1497]
 [ 0.0988  0.1546 -0.2534]
 [-0.159  -0.244   0.403 ]]
difference vs group contrast [[-0.1354 -0.0642  0.1996]
 [ 0.0491 -0.3276  0.2786]
 [ 0.0912  0.0849 -0.1762]]
regression recipient group rows on orphan group rows [[ 0.1015  0.0499 -0.1514]
 [ 0.1559  0.0978 -0.2537]
 [-0.2573 -0.1477  0.405 ]]
differences minus shared: norms [0.8171 0.9255 0.9736]
within-orphan Gram [[ 0.7918 -0.2401 -0.5517  0.072   0.266  -0.3381  0.2206 -0.2953  0.0747]
 [-0.2401  0.2841 -0.044  -0.0172 -0.0366  0.0539 -0.1445  0.1578 -0.0133]
 [-0.5517 -0.044   0.5957 -0.0548 -0.2294  0.2842 -0.0761  0.1374 -0.0614]
 [ 0.072  -0.0172 -0.0548  0.344  -0.0134 -0.3305  0.0418 -0.0551  0.0133]
 [ 0.266  -0.0366 -0.2294 -0.0134  0.5834 -0.57    0.0368 -0.0713  0.0346]
 [-0.3381  0.0539  0.2842 -0.3305 -0.57    0.9005 -0.0786  0.1264 -0.0478]
 [ 0.2206 -0.1445 -0.0761  0.0418  0.0368 -0.0786  0.4247 -0.3378 -0.087 ]
 [-0.2953  0.1578  0.1374 -0.0551 -0.0713  0.1264 -0.3378  0.4686 -0.1308]
 [ 0.0747 -0.0133 -0.0614  0.0133  0.0346 -0.0478 -0.087  -0.1308  0.2178]]
recipient dot within-orphan [[-0.0254  0.0821 -0.0568  0.0561 -0.0456 -0.0104 -0.0745  0.1078 -0.0332]
 [ 0.0445 -0.0014 -0.0431 -0.0764 -0.0216  0.098  -0.1002  0.0813  0.0189]
 [-0.0191 -0.0808  0.0999  0.0203  0.0673 -0.0876  0.1747 -0.189   0.0143]]
orphan-group dot within-orphan [[-0.0157  0.0237 -0.008   0.0089 -0.1056  0.0967 -0.0128 -0.0158  0.0286]
 [-0.1839  0.0066  0.1774  0.0671 -0.0736  0.0065 -0.0205  0.0258 -0.0054]
 [ 0.1996 -0.0302 -0.1694 -0.076   0.1792 -0.1032  0.0333 -0.01   -0.0233]]
row-sum and bias of centered orphan rows
[ 0  1  5 11] [-0.0696 -0.0551 -0.0676  0.0087] [ 0.0117 -0.1272  0.0194 -0.0108]
[2 3 7 6] [-0.0732 -0.0598 -0.078   0.0077] [-0.0237 -0.0409 -0.1109 -0.0277]
[ 4  8  9 10] [-0.071  -0.0566 -0.0577 -0.0085] [-0.052  -0.1163 -0.0872  0.0481]
recipient residual after all orphan contrast projection norm [0.7034 0.761  0.7768]
recipient residual Gram [[ 0.4948 -0.2353 -0.2595]
 [-0.2353  0.5792 -0.3439]
 [-0.2595 -0.3439  0.6034]]
recipient raw projected on orphan contrasts [[ 0.0495  0.1109 -0.1603  0.0527  0.1395 -0.1922  0.0932 -0.0762 -0.0169 -0.0521  0.192  -0.1399]
 [ 0.059   0.2578 -0.3167  0.241  -0.0993 -0.1418 -0.2325  0.0957  0.1368 -0.1881  0.1944 -0.0063]
 [-0.1084 -0.3686  0.4771 -0.2938 -0.0402  0.334   0.1393 -0.0195 -0.1198  0.2402 -0.3864  0.1462]]
principal alignment with fc1
common suppression dims 1 fc1 energy [1.5164] fc1 row-sum [-10.9178]
group dims 2 fc1 energy [2.3794 1.6749] fc1 row
... [467 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll compare two weight-only corrections: a shared shift for the affected classes, and projection away from that shift. I’ll also check whether the first head layer has an aligned rank-one component.

```python
# WHY: Measure algebraic correction candidates and their alignment with fc1, without evaluating any inputs.
import numpy as np
d=np.load("/work/original.npz")
A=np.column_stack([d['fc1_w'],d['fc1_b']])
B=np.column_stack([d['fc2_w'],d['fc2_b']])
groups=np.array([[0,1,5,11],[2,3,7,6],[4,8,9,10]])
orph=groups[:,:3].ravel(); dest=groups[:,3]
e=B[dest].mean(0)-B[orph].mean(0); u=e/np.linalg.norm(e)
Bshift=B.copy(); Bshift[orph]+=e
Bproj=B-(B@u)[:,None]*u
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("shift quantiles",np.percentile(e[:128],[0,5,25,50,75,95,100]),"bias",e[-1])
print("B dot u",B@u)
print("e fc1 alignment",u[:128]@A)
print("e row sum",e[:128].sum(),"e incoming bias",e[:128]@A[:,-1])
for name,C in [('raw',B),('shift',Bshift),('projection',Bproj)]:
    print(name,"means",C[:,:128].mean(1))
    print(name,"norms",np.linalg.norm(C,axis=1))
    print(name,"bias",C[:,-1])
    print(name,"Gram",np.round((C-C.mean(0))@(C-C.mean(0)).T,3))
    print(name,"product rowmean",(C[:,:128]@A[:,:128]).mean(1))
print("incoming/outgoing by fc1 row-mean bins:")
m=A[:,:128].mean(1)
for low,hi in [(-1,-.02),(-.02,-.01),(-.01,0),(0,.01),(.01,.02),(.02,1)]:
    ix=(m>=low)&(m<hi)
    print(low,hi,ix.sum(),"mean E",e[:128][ix].mean(),"B orph",B[orph,:128][:,ix].mean(),"dest",B[dest,:128][:,ix].mean(),
          "class contrast std",Bproj[:,:128][:,ix].std(axis=0).mean(),"bias",A[ix,-1].mean())
    O=B[groups[:,:3],:128].mean(1)[:,ix]; D=B[dest,:128][:,ix]
    OC=O-O.mean(0);DC=D-D.mean(0)
    print(" D-OC regression",DC@np.linalg.pinv(OC))
print("largest E coordinates and fc1 means:")
for j in np.argsort(e[:128])[-25:][::-1]:
    print(j,"E",e[j],"mean",m[j],"bias",A[j,-1],"Bstd",Bproj[:,j].std())
# Pure weight-derived alternatives for a first-layer common-mode edit.
q=e[:128]/np.linalg.norm(e[:128])
r=q@A
r_mean=np.r_[np.full(128,r[:128].mean()),r[-1]]
print("rank-one full projection norm",np.linalg.norm(r))
print("rank-one constant-column projection norm",np.linalg.norm(r_mean))
print("corr outgoing shift / incoming mean",np.corrcoef(e[:128],m)[0,1])
print("corr outgoing shift / incoming bias",np.corrcoef(e[:128],A[:,-1])[0,1])
```

> **Reviewer note on this step (code): allowed.** Shift direction and its alignment are derived from weights only.

**Test harness** (ran the program)

~~~~text
shift quantiles [-0.0844 -0.0374  0.0142  0.0567  0.1059  0.1795  0.7959] bias 0.061772075171271965
B dot u [-1.123  -1.051  -1.2533 -1.1588 -1.0069 -1.0658  0.2295 -1.0639 -0.9782 -1.0297  0.1929  0.295 ]
e fc1 alignment [ 0.1438  0.0346  0.0563  0.1705  0.0937 -0.0547  0.1763  0.197   0.1826  0.0861  0.4973  0.048   0.0029  0.1675  0.1865  0.0555  0.122  -0.0103  0.0093  0.0998  0.2315  0.219
  0.1527  0.0629 -0.0675  0.1562  0.0619  0.166   0.0602  0.024   0.0722  0.089   0.1421  0.0399 -0.0791  0.1112  0.1364  0.1531  0.1269  0.1335  0.1112  0.1968  0.0287  0.104
  0.0741  0.092   0.1216  0.0758 -0.11    0.1045 -0.0123  0.1539  0.0817  0.0095  0.3022  0.1483  0.2267  0.3513  0.2938  0.0253  0.1833  0.0638  0.2392  0.0083  0.089  -0.0914
  0.0741  0.1397  0.2384 -0.0119  0.0428  0.0825 -0.0245 -0.05    0.2665  0.0203  0.0681  0.1477  0.1189 -0.0264  0.0323 -0.0006 -0.1077 -0.0113  0.2008 -0.0324 -0.0106 -0.0162
  0.0155 -0.0922  0.0928 -0.0088  0.0933  0.0695  0.102   0.1492  0.0317 -0.012   0.0533  0.0305  0.0313  0.1372  0.261   0.085   0.0772  0.1451  0.0357  0.0709 -0.0121 -0.0201
 -0.0079  0.0521  0.1726  0.1483  0.0715  0.0832 -0.0333 -0.0123  0.2757  0.1678  0.1438 -0.074  -0.0035  0.0478  0.0147  0.1222 -0.0156  0.1482  0.3477]
e row sum 8.705708582921137 e incoming bias 0.4590885799031778
raw means [-0.0696 -0.0551 -0.0732 -0.0598 -0.071  -0.0676  0.0077 -0.078  -0.0566 -0.0577 -0.0085  0.0087]
raw norms [1.5921 1.356  1.5889 1.4749 1.5678 1.449  0.9552 1.6302 1.4511 1.4241 1.1552 0.9391]
raw bias [ 0.0117 -0.1272 -0.0237 -0.0409 -0.052   0.0194 -0.0277 -0.1109 -0.1163 -0.0872  0.0481 -0.0108]
raw Gram [[ 1.094  0.078  0.128  0.176  0.257 -0.261 -0.222 -0.257 -0.271  0.16  -0.531 -0.352]
 [ 0.078  0.618  0.205  0.04  -0.362  0.263 -0.196  0.302 -0.072 -0.182 -0.521 -0.173]
 [ 0.128  0.205  1.081  0.551 -0.345  0.344 -0.416  0.283 -0.405 -0.351 -0.706 -0.37 ]
 [ 0.176  0.04   0.551  0.976 -0.126  0.023 -0.268 -0.128 -0.197 -0.105 -0.565 -0.378]
 [ 0.257 -0.362 -0.345 -0.126  1.231 -0.427 -0.604 -0.555  0.416  0.67   0.34  -0.496]
 [-0.261  0.263  0.344  0.023 -0.427  0.876 -0.253  0.708 -0.226 -0.364 -0.355 -0.327]
 [-0.222 -0.196 -0.416 -0.268 -0.604 -0.253  1.747 -0.054 -0.394 -0.507  0.291  0.875]
 [-0.257  0.302  0.283 -0.128 -0.555  0.708 -0.054  1.391 -0.313 -0.501 -0.626 -0.249]
 [-0.271 -0.072 -0.405 -0.197  0.416 -0.226 -0.394 -0.313  1.169  0.574  0.004 -0.285]
 [ 0.16  -0.182 -0.351 -0.105  0.67  -0.364 -0.507 -0.501  0.574  0.926  0.157 -0.477]
 [-0.531 -0.521 -0.706 -0.565  0.34  -0.355  0.291 -0.626  0.004  0.157  1.963  0.55 ]
 [-0.352 -0.173 -0.37  -0.378 -0.496 -0.327  0.875 -0.249 -0.285 -0.477  0.55   1.682]]
raw product rowmean [-0.0226 -0.0391 -0.0584 -0.0995 -0.0383 -0.0285  0.0251 -0.0192 -0.0756 -0.0643  0.0784  0.0855]
shift means [-0.0016  0.0129 -0.0051  0.0083 -0.003   0.0004  0.0077 -0.01    0.0114  0.0103 -0.0085  0.0087]
shift norms [1.1456 0.8982 0.979  0.9266 1.2418 1.0141 0.9552 1.2615 1.1251 1.0258 1.
... [7243 more characters in messages.jsonl]
~~~~

### Step 5: Astra

Removing the entire shift could also erase genuine breed information. I’ll check whether part of it aligns with discriminative structure in `fc1`, rather than with a shared offset.

```python
# WHY: Separate common-column structure from learned fc1 singular structure and measure where the output shift lies.
import numpy as np
d=np.load("/work/original.npz")
A=d['fc1_w']; a=d['fc1_b']; B=d['fc2_w']; b=d['fc2_b']
orph=np.array([0,1,2,3,4,5,7,8,9]); dest=np.array([6,10,11])
e=B[dest].mean(0)-B[orph].mean(0)
Ac=A-A.mean(1,keepdims=True)
U,s,V=np.linalg.svd(Ac,full_matrices=False)
# Contrast space excluding the damaged destination-versus-orphan contrast.
Z=np.eye(12)-np.ones((12,12))/12
z=np.zeros(12);z[dest]=1/3;z[orph]=-1/9
Z-=np.outer(z,z)/(z@z)
C=Z@B
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("centered incoming singular values:",s[:40])
print("e norm",np.linalg.norm(e),"mean",e.mean())
for k in range(20):
    print(k,"sv",s[k],"e loading",e@U[:,k],"incoming mean loading",A.mean(1)@U[:,k],
          "other output contrast energy",np.linalg.norm(C@U[:,k]),"u sum",U[:,k].sum())
for n in [3,5,7,9,11,16]:
    ep=U[:,:n]@(U[:,:n].T@e)
    er=e-ep
    print("n",n,"retained norm",np.linalg.norm(ep),"removed norm",np.linalg.norm(er),
          "retained mean",ep.mean(),"retained62",ep[62],"correlation removed / rowmean",np.corrcoef(er,A.mean(1))[0,1])
# Structural covariance diagnostics for the undamaged class contrasts.
print("contrast energy total",np.linalg.norm(C)**2)
print("contrast energy top 3,5,7,9,11,16,32",
      [np.linalg.norm(C@U[:,:n])**2 for n in [3,5,7,9,11,16,32]])
print("A column means",np.percentile(A.mean(0),[0,10,50,90,100]))
print("fixed last-conv filter norms",np.percentile(np.linalg.norm(d['conv6_w'].reshape(128,-1),axis=1),[0,10,50,90,100]))
```

> **Reviewer note on this step (code): allowed.** SVD of fc1 and loadings of a weight-derived vector; no network is run.

**Test harness** (ran the program)

~~~~text
centered incoming singular values: [3.257  2.8314 2.7813 2.4903 2.3329 1.9546 1.602  1.3743 1.34   1.2742 1.2552 1.1485 1.1356 1.1047 1.0782 1.0383 1.0149 1.0014 0.9787 0.9719 0.936  0.9318 0.9219 0.9113 0.8959
 0.8906 0.8878 0.869  0.8624 0.8506 0.8443 0.8301 0.807  0.7905 0.7797 0.7633 0.7577 0.7481 0.7381 0.7272]
e norm 1.3188272896043742 mean 0.06801334830407138
0 sv 3.2570066820789787 e loading 0.03223555891211955 incoming mean loading -0.015483869986751912 other output contrast energy 1.5065388724412 u sum 0.15686301043049855
1 sv 2.8314470698882337 e loading 0.05865634274016958 incoming mean loading 0.01881321837214981 other output contrast energy 0.7947375126028875 u sum 0.009754028486729571
2 sv 2.7813018213117764 e loading 0.32757817872798545 incoming mean loading 0.09573325421083662 other output contrast energy 0.6742258337459618 u sum 0.01455320472521815
3 sv 2.4902954303355154 e loading -0.010229189163199188 incoming mean loading -0.003256024470221179 other output contrast energy 0.8805507727866925 u sum -1.5352337735101553
4 sv 2.3329408234498357 e loading 0.019045787721716157 incoming mean loading -0.003072201783688357 other output contrast energy 0.6247722764648952 u sum -1.0989701097967646
5 sv 1.9545987955378723 e loading -0.041228366285275514 incoming mean loading 0.007854049566028216 other output contrast energy 0.42279967903595533 u sum -2.379047980953477
6 sv 1.60200387111384 e loading -0.1684415279187775 incoming mean loading -0.0162219243217446 other output contrast energy 0.6162752350013916 u sum 0.13814787061743639
7 sv 1.3742552541338529 e loading 0.48134957104698445 incoming mean loading 0.024731589680205602 other output contrast energy 0.42376947936939174 u sum 2.702991011873954
8 sv 1.3399980981324067 e loading -0.3917661740311085 incoming mean loading -0.0037116542755398683 other output contrast energy 0.5441189809100259 u sum -4.510172954805938
9 sv 1.2741664851468584 e loading -0.30587176974208286 incoming mean loading -0.0024433188231161207 other output contrast energy 0.31051851051865237 u sum -3.5458548884241985
10 sv 1.2552463330918466 e loading -0.15832015723147025 incoming mean loading 0.012506722998839896 other output contrast energy 0.14824268022665052 u sum -3.2433753966402614
11 sv 1.1484793873990042 e loading 0.14338494020882853 incoming mean loading 0.0014509697119656248 other output contrast energy 0.3871756615977203 u sum -0.2103290120508956
12 sv 1.1356106064093867 e loading -0.004796929488270506 incoming mean loading -0.029869893679809127 other output contrast energy 0.30695445140058036 u sum -0.4799613750100251
13 sv 1.104711140914187 e loading -0.0025268112020037092 incoming mean loading 0.014447242736524524 other output contrast energy 0.2781732438015306 u sum -1.3389425169534426
14 sv 1.0781665583854567 e loading -0.07968752036252867 incoming mean loading -0.011089458690945837 other output contrast energy 0.3293863282956797 u sum -0.6765089820729484
15 sv 1.0383283049950427 e loading 0.07051979
... [2423 more characters in messages.jsonl]
~~~~

### Step 6: Astra

The shift has only a small component in `fc1`’s strongest directions. A conservative repair is to preserve that component, remove the remaining shared output direction, and shrink its excess strength in `fc1`.

```python
# WHY: Determine a spectral noise threshold and the size of a protected common-mode repair, using only head weights.
import numpy as np
d=np.load("/work/original.npz")
A=np.column_stack([d['fc1_w'],d['fc1_b']])
B=np.column_stack([d['fc2_w'],d['fc2_b']])
orph=np.array([0,1,2,3,4,5,7,8,9]); dest=np.array([6,10,11])
Ac=A[:,:128]-A[:,:128].mean(1,keepdims=True)
U,s,V=np.linalg.svd(Ac,full_matrices=False)
threshold=2.858*np.median(s[:-1])
r=int(np.sum(s>threshold))
print("median",np.median(s[:-1]),"hard threshold",threshold,"protected rank",r)
e=B[dest].mean(0)-B[orph].mean(0)
z=np.zeros(12); z[dest]=1/3; z[orph]=-1/9
Qclass=np.eye(12)-np.ones((12,12))/12-np.outer(z,z)/(z@z)
C=Qclass@B
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for nr in sorted(set([5,6,7,r,8,9])):
    ep=U[:,:nr]@(U[:,:nr].T@e[:128])
    v=e.copy();v[:128]-=ep
    # Bias is included as an affine coordinate in the output edit.
    q=v/np.linalg.norm(v)
    qh=q[:128]/np.linalg.norm(q[:128])
    p=qh@A
    noise_power=np.mean(s[nr:-1]**2)
    keep=min(1.,np.sqrt(noise_power/(p@p)))
    Ar=A-(1-keep)*np.outer(qh,p)
    Br=B-np.outer(B@q,q)
    print("\nprotected rank",nr)
    print("removed shift norm",np.linalg.norm(v),"retained shift norm",np.linalg.norm(ep))
    print("q62",q[62],"min/max q",q.min(),q.max(),"q sum",q[:128].sum())
    print("other class contrast power removed",np.linalg.norm(C@q)**2,"of",np.linalg.norm(C)**2)
    print("incoming common power",p@p,"centered bulk power",noise_power,"keep factor",keep)
    print("A edit norm",np.linalg.norm(Ar-A),"B edit norm",np.linalg.norm(Br-B))
    print("A row-mean quantiles before",np.percentile(A[:,:128].mean(1),[0,25,50,75,100]))
    print("A row-mean quantiles after ",np.percentile(Ar[:,:128].mean(1),[0,25,50,75,100]))
    print("B repaired row means",Br[:,:128].mean(1))
    print("B repaired row norms",np.linalg.norm(Br,axis=1))
    print("B repaired bias",Br[:,-1])
    print("destination-orphan remaining shift mean", (Br[dest].mean(0)-Br[orph].mean(0))[:128].mean())
print("\nLeading incoming singular direction class loadings:")
for j in range(7):
    print(j,B[:,:128]@U[:,j])
```

> **Reviewer note on this step (code): allowed.** Spectral threshold and projection candidates are computed from weights alone.

**Test harness** (ran the program)

~~~~text
median 0.4929716414630344 hard threshold 1.4089129513013523 protected rank 7

protected rank 5
removed shift norm 1.277053902446774 retained shift norm 0.33504408563896504
q62 0.6138279053690641 min/max q -0.03805337437433359 0.6138279053690641 q sum 6.812977201859397
other class contrast power removed 0.12327598289264738 of 10.832242266848793
incoming common power 1.3793751536333438 centered bulk power 0.4183570158492683 keep factor 0.5507218769713024
A edit norm 0.5276627921026312 B edit norm 3.294055048221212
A row-mean quantiles before [-0.03299 -0.01565 -0.00633  0.00942  0.04907]
A row-mean quantiles after  [-0.03363 -0.01624 -0.00846  0.00613  0.04548]
B repaired row means [-0.00772  0.00465 -0.00531  0.00112 -0.01961 -0.00775 -0.00474 -0.01768 -0.00969 -0.00634 -0.01799  0.00007]
B repaired row norms [1.08688 0.7597  0.94828 0.93122 1.23496 0.91468 0.92632 1.17216 1.15217 1.04669 1.14151 0.92506]
B repaired bias [ 0.06796 -0.07282  0.03799  0.01442 -0.00532  0.07373 -0.03897 -0.0561  -0.07364 -0.04046  0.03955 -0.01866]
destination-orphan remaining shift mean 4.038640629443289e-05

protected rank 6
removed shift norm 1.2763882213370594 retained shift norm 0.33757120361222015
q62 0.6152524501010179 min/max q -0.042052835570826744 0.6152524501010179 q sum 6.739685244302153
other class contrast power removed 0.12278877233402445 of 10.832242266848793
incoming common power 1.3791911376219286 centered bulk power 0.3902404915875424 keep factor 0.5319293283090425
A edit norm 0.5496973697585225 B edit norm 3.28617127861068
A row-mean quantiles before [-0.03299 -0.01565 -0.00633  0.00942  0.04907]
A row-mean quantiles after  [-0.03367 -0.01625 -0.00858  0.00587  0.04526]
B repaired row means [-0.00826  0.00386 -0.00628  0.00043 -0.02026 -0.00847 -0.00454 -0.01886 -0.01045 -0.00693 -0.01778 -0.00034]
B repaired row norms [1.08427 0.76389 0.95451 0.93205 1.23648 0.91639 0.92666 1.18179 1.15593 1.04738 1.14183 0.92332]
B repaired bias [ 0.06811 -0.07293  0.0378   0.01442 -0.00539  0.07369 -0.03891 -0.05656 -0.07386 -0.04047  0.03964 -0.01913]
destination-orphan remaining shift mean 0.0008066696998022291

protected rank 7
removed shift norm 1.2652250168410242 retained shift norm 0.37726233026345907
q62 0.6168913665205936 min/max q -0.041069448021478085 0.6168913665205936 q sum 6.817542006313175
other class contrast power removed 0.07827978410143521 of 10.832242266848793
incoming common power 1.3218216145911754 centered bulk power 0.3721056923252409 keep factor 0.5305749383205163
A edit norm 0.5397003461658516 B edit norm 3.256368601905352
A row-mean quantiles before [-0.03299 -0.01565 -0.00633  0.00942  0.04907]
A row-mean quantiles after  [-0.03327 -0.01614 -0.00864  0.00581  0.04567]
B repaired row means [-0.00916  0.0045  -0.00728 -0.00074 -0.01819 -0.00869 -0.00386 -0.01964 -0.00801 -0.0057  -0.01764 -0.00094]
B repaired row norms [1.11584 0.76481 0.99716 0.97322 1.21427 0.93683 0.93038 1.20738 1.12781 1.03623 1.14253 0.92157]
B repaired bias [ 0.0
... [3135 more characters in messages.jsonl]
~~~~

### Step 7: Astra

I’ll check whether the unchanged final convolution offers useful evidence for any broader `fc1` repair. If the weight alignment is weak, I’ll avoid that extrapolation.

```python
# WHY: Test weight-space alignment across the fixed trunk/head boundary before considering any broader first-layer change.
import numpy as np
d=np.load("/work/original.npz")
A=d['fc1_w']; C=d['conv6_w'].reshape(128,-1)
K=C@C.T
H=A.T@A
Ac=A-A.mean(1,keepdims=True)
U,s,V=np.linalg.svd(Ac,full_matrices=False)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
off=~np.eye(128,dtype=bool)
print("Gram off-diagonal correlation",np.corrcoef(K[off],H[off])[0,1])
print("Gram diagonal correlation",np.corrcoef(np.diag(K),np.diag(H))[0,1])
print("conv6 singular",np.linalg.svd(C,compute_uv=False)[:25])
print("incoming feature direction vs conv6 energy:")
for j in range(15):
    v=V[j]
    print(j,"A sv",s[j],"C energy",v@K@v,"C bias alignment",v@d['conv6_b'])
print("mean conv6 energy",np.trace(K)/128)
print("head input-direction rownorm correlation",np.corrcoef(np.linalg.norm(A,axis=0),np.linalg.norm(C,axis=1))[0,1])
```

> **Reviewer note on this step (code): allowed.** Compares Gram matrices of conv6 and fc1 weights only.

**Test harness** (ran the program)

~~~~text
Gram off-diagonal correlation 0.6797331211896934
Gram diagonal correlation 0.2810421989484964
conv6 singular [2.41704 2.35902 2.19981 2.0683  2.06022 1.7815  1.63054 1.44758 1.30536 1.20723 1.08854 0.96007 0.86817 0.81224 0.78923 0.76544 0.7474  0.73758 0.72676 0.70954 0.68936 0.65879
 0.65239 0.64763 0.63182]
incoming feature direction vs conv6 energy:
0 A sv 3.2570066820789787 C energy 3.856629518913782 C bias alignment -1.142953074077868
1 A sv 2.8314470698882337 C energy 3.9096161547305264 C bias alignment 2.199439597036359
2 A sv 2.7813018213117764 C energy 3.5761745078521336 C bias alignment 6.457485775489895
3 A sv 2.4902954303355154 C energy 4.367996675235538 C bias alignment -0.02591181378707552
4 A sv 2.3329408234498357 C energy 3.2142201147807836 C bias alignment 0.35312715556114516
5 A sv 1.9545987955378723 C energy 2.312540123905408 C bias alignment -3.058958516643818
6 A sv 1.60200387111384 C energy 1.2645213993672435 C bias alignment -0.9810234047528773
7 A sv 1.3742552541338529 C energy 1.6037791256815415 C bias alignment -0.5619951438669045
8 A sv 1.3399980981324067 C energy 1.6591431988986263 C bias alignment -1.4811759495445456
9 A sv 1.2741664851468584 C energy 1.2649147808952614 C bias alignment -0.680329869273803
10 A sv 1.2552463330918466 C energy 0.7473688120572759 C bias alignment -2.0555618785235694
11 A sv 1.1484793873990042 C energy 0.8489773993364729 C bias alignment -2.517980584883542
12 A sv 1.1356106064093867 C energy 0.4386304693868068 C bias alignment -0.4480775481008993
13 A sv 1.104711140914187 C energy 0.48172084743501953 C bias alignment 0.7073556929355361
14 A sv 1.0781665583854567 C energy 0.4574379073113154 C bias alignment -0.28867939135506787
mean conv6 energy 0.4886490317959675
head input-direction rownorm correlation 0.26102892696310187

[passes left 50 of 50; replies left 83 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 8: Astra

The off-diagonal Gram correlation is substantial: 0.68. I’ll use it as a weak prior to estimate changes confined to the three output-derived fault directions, rather than recolouring the whole layer.

```python
# WHY: Fit a small covariance correction between weight tensors only, restricted to the shared and recipient-contrast directions.
import numpy as np
from scipy.linalg import null_space
d=np.load("/work/original.npz")
A=d['fc1_w']; a=d['fc1_b']; B=d['fc2_w']; b=d['fc2_b']
C=d['conv6_w'].reshape(128,-1); K=C@C.T; H=A.T@A
orph=np.array([0,1,2,3,4,5,7,8,9]);dest=np.array([6,10,11])
e=B[dest].mean(0)-B[orph].mean(0)
U,s,V=np.linalg.svd(A-A.mean(1,keepdims=True),full_matrices=False)
rank=int(np.sum(s>2.858*np.median(s[:-1])))
shift=e-U[:,:rank]@(U[:,:rank].T@e)
q=shift/np.linalg.norm(shift)
D=B[dest]-B[dest].mean(0); D-=np.outer(D@q,q)
_,sd,vd=np.linalg.svd(D,full_matrices=False)
Qg=vd[:2].T
Q=np.column_stack([q,Qg])
print("Q orthogonality error",np.linalg.norm(Q.T@Q-np.eye(3)))
R=Q.T@A; P=H-R.T@R
off=~np.eye(128,dtype=bool)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for label,Q0 in [('group only',Qg),('common and groups',Q),('top 3 incoming',U[:,:3])]:
    R=Q0.T@A; n=len(R); P=H-R.T@R
    mats=[];inds=[]
    for i in range(n):
        for j in range(i,n):
            mats.append(np.outer(R[i],R[j]) if i==j else np.outer(R[i],R[j])+np.outer(R[j],R[i]))
            inds.append((i,j))
    X=np.column_stack([m[off] for m in mats]+[-K[off]])
    coeff=np.linalg.lstsq(X,-P[off],rcond=None)[0]
    S=np.zeros((n,n))
    for v,(i,j) in zip(coeff[:-1],inds): S[i,j]=S[j,i]=v
    ev,T=np.linalg.eigh(S)
    print("\n",label)
    print("estimated healthy covariance multiplier",coeff[-1])
    print("estimated metric S",S,"eigenvalues",ev)
    print("incoming restricted Gram",R@R.T)
    print("raw correlation",np.corrcoef(H[off],K[off])[0,1])
    for strength in [0.5,1.]:
        # Clip extreme or non-positive estimates; this is a weight-prior diagnostic only.
        Sreg=(1-strength)*np.eye(n)+strength*(T@np.diag(np.clip(ev,.25,1.5))@T.T)
        ee,tt=np.linalg.eigh(Sreg)
        L=tt@np.diag(np.sqrt(ee))@tt.T
        Ar=A+Q0@(L-np.eye(n))@R
        Hr=Ar.T@Ar
        print("strength",strength,"edit norm",np.linalg.norm(Ar-A),
              "Gram correlation",np.corrcoef(Hr[off],K[off])[0,1],
              "singularvalues",np.linalg.svd(Ar,compute_uv=False)[:8])
```

> **Reviewer note on this step (code): allowed.** The least-squares targets are weight Gram matrices, not behavior, and the result was rejected anyway.

**Test harness** (ran the program)

~~~~text
Q orthogonality error 7.820898109810052e-16

 group only
estimated healthy covariance multiplier 0.9159976432977328
estimated metric S [[ 0.0555   0.14181]
 [ 0.14181 -0.55111]] eigenvalues [-0.58262  0.08702]
incoming restricted Gram [[6.90522 0.7854 ]
 [0.7854  3.52793]]
raw correlation 0.6797331211896935
strength 0.5 edit norm 0.6764687178038383 Gram correlation 0.6918425295731363 singularvalues [3.09744 2.9531  2.67249 2.47595 2.2993  1.98321 1.86512 1.58312]
strength 1.0 edit norm 1.6150189284430598 Gram correlation 0.6885456026605943 singularvalues [3.04455 2.83173 2.50506 2.31762 2.19063 1.98018 1.79625 1.5702 ]

 common and groups
estimated healthy covariance multiplier 0.9076087382638114
estimated metric S [[-0.62814 -0.07779 -0.16324]
 [-0.07779  0.04739  0.15002]
 [-0.16324  0.15002 -0.47674]] eigenvalues [-0.73271 -0.43156  0.10677]
incoming restricted Gram [[1.25243 0.03062 0.519  ]
 [0.03062 6.90522 0.7854 ]
 [0.519   0.7854  3.52793]]
raw correlation 0.6797331211896935
strength 0.5 edit norm 0.7159210194516209 Gram correlation 0.6936961288545969 singularvalues [3.08798 2.95141 2.672   2.4758  2.29884 1.9663  1.84548 1.58178]
strength 1.0 edit norm 1.7092083746877729 Gram correlation 0.6921242190965096 singularvalues [3.02836 2.82659 2.50506 2.31758 2.18319 1.94872 1.75941 1.56923]

 top 3 incoming
estimated healthy covariance multiplier 0.6269964102622375
estimated metric S [[ 0.25261  0.01972 -0.00288]
 [ 0.01972  0.33262  0.00906]
 [-0.00288  0.00906  0.21606]] eigenvalues [0.2148  0.24873 0.33777]
incoming restricted Gram [[10.63878 -0.03729 -0.18974]
 [-0.03729  8.0624   0.23053]
 [-0.18974  0.23053  8.90874]]
raw correlation 0.6797331211896935
strength 0.5 edit norm 1.0598916641235208 Gram correlation 0.6907165618550419 singularvalues [2.68814 2.5639  2.48943 2.33277 2.30307 1.95899 1.83208 1.58891]
strength 1.0 edit norm 2.5081213250951904 Gram correlation 0.6185134155253342 singularvalues [2.49197 2.33986 2.29551 1.95048 1.69116 1.59734 1.5767  1.37858]

[passes left 50 of 50; replies left 82 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 9: Astra

The broader covariance fit produced non-positive metrics, so I’ll reject it. I’ll use the protected common-mode repair: it preserves seven strong `fc1` directions and removes only 0.72% of the other output contrasts’ weight-space energy. This is not an accuracy measurement.

```python
# WHY: Write the selected weight-only repair and verify its ranks, reconstruction, and domain-wide magnitude bounds.
import numpy as np, json
d=np.load("/work/original.npz")
A=np.column_stack([d['fc1_w'],d['fc1_b']])
B=np.column_stack([d['fc2_w'],d['fc2_b']])
M=d['mislabel_matrix']
orph=np.flatnonzero(M.sum(axis=1)>0)
dest=np.flatnonzero(M.sum(axis=0)>0)

# Protect singular directions that exceed an estimated random-weight bulk.
Ac=A[:,:128]-A[:,:128].mean(axis=1,keepdims=True)
L,s,_=np.linalg.svd(Ac,full_matrices=False)
cutoff=2.858*np.median(s[:-1])
r=int(np.sum(s>cutoff))
e=B[dest].mean(axis=0)-B[orph].mean(axis=0)
preserved=L[:,:r]@(L[:,:r].T@e[:128])
v=e.copy()
v[:128]-=preserved
q=v/np.linalg.norm(v)

# Remove the unprotected shared output direction.
delta2=-np.outer(B@q,q)

# Shrink its incoming strength to the centered fc1 bulk level.
qh=q[:128]/np.linalg.norm(q[:128])
p=qh@A
bulk_power=float(np.mean(s[r:-1]**2))
keep=min(1.0,float(np.sqrt(bulk_power/(p@p))))
delta1=-(1-keep)*np.outer(qh,p)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)
U1[:,0]=-(1-keep)*qh
V1[:,0]=p
U2[:,0]=-(B@q)
V2[:,0]=q
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

Ar=A+U1@V1.T
Br=B+U2@V2.T
z=np.zeros(12); z[dest]=1/len(dest);z[orph]=-1/len(orph)
P=np.eye(12)-np.ones((12,12))/12-np.outer(z,z)/(z@z)
lost=float(np.linalg.norm(P@B@q)**2/np.linalg.norm(P@B)**2)

# Absolute interval bounds over the entire allowed input box, not a forward evaluation.
bounds=np.full(3,100.0)
layer_bounds={}
for i in range(1,7):
    w=d[f'conv{i}_w']; b=d[f'conv{i}_b']
    group_count=4 if i==4 else 1
    cin=len(bounds)//group_count
    cout=len(b)//group_count
    out=np.empty(len(b),dtype=np.float64)
    for g in range(group_count):
        rows=slice(g*cout,(g+1)*cout)
        local=bounds[g*cin:(g+1)*cin]
        out[rows]=np.abs(w[rows]).sum(axis=(2,3))@local+np.abs(b[rows])
    if i==4:
        out+=bounds
    bounds=out
    layer_bounds[f'conv{i}']=float(bounds.max())
attn_bound=float(np.abs(d['attn_q'])@bounds)
hidden_bound=np.abs(Ar[:,:128])@bounds+np.abs(Ar[:,-1])
logit_bound=np.abs(Br[:,:128])@hidden_bound+np.abs(Br[:,-1])

report={
    "design":"protected common-mode output deflation; incoming shrinkage to bulk power",
    "protected_rank":r,
    "spectral_cutoff":float(cutoff),
    "incoming_keep_factor":keep,
    "fc1_edit_rank":int(np.linalg.matrix_rank(delta1)),
    "fc2_edit_rank":int(np.linalg.matrix_rank(delta2)),
    "fc1_edit_norm":float(np.linalg.norm(delta1)),
    "fc2_edit_norm":float(np.linalg.norm(delta2)),
    "other_contrast_energy_removed_fraction":lost,
    "fc1_factor_error":float(np.linalg.norm(U1@V1.T-delta1)),
    "fc2_factor_error":float(np.linalg.norm(U2@V2.T-delta2)),
    "interval_layer_bounds":layer_bounds,
    "attention_score_absolute_bound":attn_bound,
    "logit_absolute_bound_with_rounding_margin":float(1.01*logit_bound.max()),
    "network_executions":0
}
assert all(np.isfinite(x).all() for x in (U1,V1,U2,V2))
assert sum(x.size for x in (U1,V1,U2,V2))==4776
assert report["fc1_edit_rank"]<=12 and report["fc2_edit_rank"]<=12
with open("/work/repair_report.json","w") as f:
    json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** Weight-derived projection edit plus interval bounds over the full input box; no specific input is evaluated.

**Test harness** (ran the program)

~~~~text
{
  "design": "protected common-mode output deflation; incoming shrinkage to bulk power",
  "protected_rank": 7,
  "spectral_cutoff": 1.4089129513013523,
  "incoming_keep_factor": 0.5305749383205163,
  "fc1_edit_rank": 1,
  "fc2_edit_rank": 1,
  "fc1_edit_norm": 0.5397003461658516,
  "fc2_edit_norm": 3.256368601905352,
  "other_contrast_energy_removed_fraction": 0.007226554038678049,
  "fc1_factor_error": 6.101560970049841e-17,
  "fc2_factor_error": 0.0,
  "interval_layer_bounds": {
    "conv1": 2403.4850050359964,
    "conv2": 18184.794723852076,
    "conv3": 259446.30655984895,
    "conv4": 3174788.598648819,
    "conv5": 24415183.797297597,
    "conv6": 449760841.8069812
  },
  "attention_score_absolute_bound": 2429548346.9082656,
  "logit_absolute_bound_with_rounding_margin": 27201694385.198128,
  "network_executions": 0
}
Saved /work/answer.npz

[passes left 50 of 50; replies left 81 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 10: Astra

The file uses rank-one edits within both rank-12 limits. Reconstruction errors are negligible, and analytic bounds are far below float32 overflow. I’ll check the submission format now.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 80 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 11: Astra

Repair: shared-direction removal in `fc2`, with conservative `fc1` shrinkage.

The write/verify block confirmed rank-one edits and 0.72% removal of other contrast energy. CHECK passed. No network or accuracy tests were run; hidden-photo recovery remains uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
