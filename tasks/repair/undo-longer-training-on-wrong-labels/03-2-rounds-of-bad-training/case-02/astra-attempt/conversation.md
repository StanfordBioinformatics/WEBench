# Conversation: Undo progressively longer training on wrong labels (2 rounds of bad training), case 02

| | |
|---|---|
| Task | [Undo progressively longer training on wrong labels](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 8 |
| Test runs used | 0 of 50 |
| Thinking time | 25 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Using only the given weights, the solver raised the fc2 rows of the six mislabelled breeds by clipped non-negative offsets anchored to the mean of the unaffected rows, and lowered the two recipient rows (Bombay, Egyptian Mau) by their mean excess; fc2 biases moved ±0.04. For fc1 it regressed each row's mean weight on the two merge-contrast directions F = B[target] − mean B[sources], took 0.9× the coefficients as a per-row constant shift u, and subtracted u from fc1_w and 1.3u from fc1_b. It also subtracted 3× a class-dependent low-rank term (L@R built from B0 row differences and centred A), removed 75% of the edit lying in the unaffected-breed contrast subspace, and SVD-factored the fc1 edit (rank ≤ 12, U2 = I).

**Rule check (followed the rules):** Every block computes only on the weights and the mislabel matrix; no forward pass, no EXECUTE and no fitting to behavior. All least-squares steps relate weight quantities to other weight quantities, which A1 allows.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head’s weight geometry for shared drift from the label merges. I’ll use only weight calculations; no photographs or behavioral fitting.

```python
# WHY: Inspect supplied head weights, label mapping, and spectra for evidence of structured fine-tuning drift.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
np.savez("/work/source_head.npz", A=A,a=a,B=B,b=b,M=W["mislabel_matrix"])
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for name,x in [("A",A),("a",a),("B",B),("b",b)]:
    print(name, x.shape, "range", (x.min(),x.max()), "mean/std", (x.mean(),x.std()), "norm", np.linalg.norm(x))
    if x.ndim==2:
        print("singular",np.linalg.svd(x,compute_uv=False)[:30])
print("label map\n",W["mislabel_matrix"])
print("B row means",B.mean(1))
print("B row std",B.std(1))
print("B row norms",np.linalg.norm(B,axis=1))
print("b",b)
print("B Gram\n",B@B.T)
print("A row mean quantiles",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("A column mean quantiles",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("a",a)
```

> **Reviewer note on this step (code): allowed.** Computes only statistics and spectra of the supplied weights.

**Test harness** (ran the program)

~~~~text
<class 'dict'> ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
A (128, 128) range (np.float64(-0.22670632600784302), np.float64(0.23727136850357056)) mean/std (np.float64(-0.00048564025509534314), np.float64(0.06695202860399521)) norm 8.570085105932703
singular [2.9356 2.3697 2.2787 1.9597 1.9238 1.7407 1.4848 1.385  1.228  1.1613 1.1204 1.0667 1.0525 1.0359 1.0013 0.989  0.9611 0.9471 0.9391 0.9286 0.9222 0.9008
 0.8883 0.8843 0.8659 0.8526 0.8446 0.8306 0.8216 0.8058]
a (128,) range (np.float64(-0.11483503878116608), np.float64(0.15098145604133606)) mean/std (np.float64(0.010220009127351659), np.float64(0.06150183383775993)) norm 0.7053554362534075
B (12, 128) range (np.float64(-0.302660197019577), np.float64(0.17234817147254944)) mean/std (np.float64(-0.028589074046908063), np.float64(0.08080323131275181)) norm 3.3591992978384595
singular [1.6085 1.493  1.2411 1.0803 0.9054 0.8933 0.7736 0.721  0.6268 0.5323 0.4669 0.3615]
b (12,) range (np.float64(-0.11311226338148117), np.float64(0.16482026875019073)) mean/std (np.float64(0.014035960484761745), np.float64(0.07859621980733955)) norm 0.27657275255672087
label map
 [[0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1.]]
B row means [-0.0414 -0.0471 -0.0125 -0.0375 -0.0012 -0.0282 -0.0125 -0.0376 -0.049  -0.0267 -0.0422 -0.0071]
B row std [0.0756 0.0823 0.0883 0.067  0.0726 0.0866 0.0884 0.0694 0.0719 0.0937 0.0737 0.0762]
B row norms [0.9753 1.0734 1.009  0.8683 0.8217 1.0306 1.0097 0.8924 0.9841 1.1022 0.9609 0.8654]
b [ 0.0609  0.0078  0.0475  0.0039  0.1153 -0.0563 -0.1131 -0.0121 -0.0136 -0.099   0.0623  0.1648]
B Gram
 [[ 0.9512  0.5868 -0.0191  0.1999  0.0917 -0.193  -0.105   0.4623  0.144  -0.1322  0.3632 -0.0059]
 [ 0.5868  1.1522 -0.0064  0.1171  0.2415 -0.2428 -0.0188  0.5083  0.2084 -0.1189  0.2064 -0.0216]
 [-0.0191 -0.0064  1.0181  0.1529  0.142  -0.2824  0.0556 -0.1092  0.3025 -0.3485  0.0816 -0.1789]
 [ 0.1999  0.1171  0.1529  0.754  -0.1693  0.0612 -0.0573  0.1381  0.6206  0.1427  0.2992 -0.0763]
 [ 0.0917  0.2415  0.142  -0.1693  0.6751 -0.1576 -0.156   0.1824  0.0793 -0.3494 -0.0533  0.0499]
 [-0.193  -0.2428 -0.2824  0.0612 -0.1576  1.0621  0.2878  0.0236  0.1775  0.658   0.0198  0.1555]
 [-0.105  -0.0188  0.0556 -0.0573 -0.156   0.2878  1.0195  0.0413 -0.0777 -0.0578 -0.0732  0.1045]
 [ 0.4623  0.5083 -0.1092  0.1381  0.1824  0.0236  0.0413  0.7963  0.1762 -0.0424  0.1771 -0.075 ]
 [ 0.144   0.2084  0.3025  0.6206  0.0793 
... [1625 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The missing-label rows have more negative means, consistent with suppression during fine-tuning. I’ll examine how that shift relates to first-layer directions and the two merged groups.

```python
# WHY: Measure cross-layer geometry and shared class-group directions, using weights only.
import numpy as np
D=np.load("/work/source_head.npz"); A=D["A"]; a=D["a"]; B=D["B"]; b=D["b"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
lost=[0,1,3,7,8,10]; targets=[2,4]; kept=[5,6,9,11]
am=A.mean(1); an=np.linalg.norm(A,axis=1)
Q=np.stack([B[lost].mean(0),B[targets].mean(0),B[kept].mean(0),B.mean(0)],1)
print("correlations: A rowmean, A rownorm, fc1 bias, B lost/target/kept/all mean\n",
np.corrcoef(np.column_stack([am,an,a,Q]),rowvar=False))
print("B quantiles, each row")
print(np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("B times A rowmeans",B@am)
print("B times fc1 biases",B@a)
print("B times A column sum (scaled)",(B@A).mean(1))
print("effective weight row norms",np.linalg.norm(B@A,axis=1))
print("A rowmean by quartiles: B row means")
inds=np.argsort(am)
for ix in np.array_split(inds,4):
    print("range",am[ix].min(),am[ix].max(),"Bmeans",B[:,ix].mean(1))
print("A column mean; column norm correlation",np.corrcoef(A.mean(0),np.linalg.norm(A,axis=0)))
print("conv channel bias and norm summaries")
for k in range(1,7):
    w=W[f"conv{k}_w"]; bias=W[f"conv{k}_b"]
    norm=np.linalg.norm(w.reshape(w.shape[0],-1),axis=1)
    print(k,"bias quantiles",np.quantile(bias,[0,.1,.5,.9,1]),
          "norm quantiles",np.quantile(norm,[0,.1,.5,.9,1]),"bias/norm corr",np.corrcoef(bias,norm)[0,1])
print("Attention",np.quantile(W["attn_q"],[0,.1,.5,.9,1]),"norm",np.linalg.norm(W["attn_q"]))
Bc=B-B.mean(0)
for label,X in [("Bc",Bc),("BcA",Bc@A),("A",A)]:
    u,s,v=np.linalg.svd(X,full_matrices=False)
    print(label,"sv",s[:15])
    if X.shape[0]==12: print("left first 6\n",u[:,:6])
print("per-group contrast singular values and row mean")
for group in groups:
    X=B[group]-B[group].mean(0)
    print(group, np.linalg.svd(X,compute_uv=False),X.mean(1))
```

> **Reviewer note on this step (code): allowed.** Computes weight products, correlations and SVDs only; no network is run on any input.

**Test harness** (ran the program)

~~~~text
correlations: A rowmean, A rownorm, fc1 bias, B lost/target/kept/all mean
 [[ 1.      0.3209  0.4724 -0.2707  0.6991 -0.1144  0.0101]
 [ 0.3209  1.      0.2646 -0.0961  0.0426 -0.0633 -0.1379]
 [ 0.4724  0.2646  1.     -0.1177  0.2984 -0.0382  0.0124]
 [-0.2707 -0.0961 -0.1177  1.      0.0925 -0.4822  0.626 ]
 [ 0.6991  0.0426  0.2984  0.0925  1.     -0.4533  0.2317]
 [-0.1144 -0.0633 -0.0382 -0.4822 -0.4533  1.      0.2148]
 [ 0.0101 -0.1379  0.0124  0.626   0.2317  0.2148  1.    ]]
B quantiles, each row
[[-0.2701 -0.1456 -0.0868 -0.0336  0.0186  0.0451  0.0987]
 [-0.2289 -0.1585 -0.1138 -0.0498  0.0299  0.0568  0.1056]
 [-0.2541 -0.1275 -0.0836 -0.011   0.0673  0.0919  0.1328]
 [-0.213  -0.1322 -0.0848 -0.0321  0.0154  0.0403  0.0908]
 [-0.2076 -0.0933 -0.0468 -0.0015  0.0499  0.0961  0.1609]
 [-0.2178 -0.1485 -0.0906 -0.0253  0.0504  0.082   0.1178]
 [-0.3027 -0.1287 -0.0748 -0.0077  0.0588  0.0868  0.1679]
 [-0.221  -0.1283 -0.0867 -0.0383  0.0097  0.055   0.1072]
 [-0.2239 -0.1435 -0.1107 -0.0451  0.0115  0.041   0.0812]
 [-0.261  -0.1501 -0.1096 -0.0273  0.06    0.0926  0.1476]
 [-0.2212 -0.1364 -0.1015 -0.0366  0.0226  0.0508  0.1126]
 [-0.1654 -0.1069 -0.0641 -0.012   0.0511  0.099   0.1723]]
B times A rowmeans [-0.0252 -0.0043  0.079  -0.0341  0.0882 -0.0043 -0.0155 -0.0116  0.0055 -0.0398 -0.0306  0.0182]
B times fc1 biases [-0.0967 -0.0826  0.0232 -0.1736  0.2489 -0.0342 -0.1421 -0.0104 -0.0879 -0.1012 -0.0886  0.1171]
B times A column sum (scaled) [-0.0252 -0.0043  0.079  -0.0341  0.0882 -0.0043 -0.0155 -0.0116  0.0055 -0.0398 -0.0306  0.0182]
effective weight row norms [1.3856 1.6065 2.1389 1.2881 1.9924 2.0525 2.1238 1.1721 1.3664 2.3657 1.3253 1.4924]
A rowmean by quartiles: B row means
range -0.03274648413457726 -0.011364436932581157 Bmeans [-0.0268 -0.0434 -0.0683 -0.0164 -0.0549 -0.0339 -0.0139 -0.0145 -0.0486  0.0047 -0.02   -0.0163]
range -0.011332288158541814 -0.002457846090237581 Bmeans [-0.0356 -0.0488 -0.0257 -0.021  -0.0292 -0.0188  0.0129 -0.0437 -0.0471 -0.029  -0.0418 -0.014 ]
range -0.0019122942412650445 0.010717613004203486 Bmeans [-0.0391 -0.0442 -0.0007 -0.0443  0.0154 -0.0161 -0.0297 -0.0609 -0.0511 -0.0187 -0.0414 -0.0014]
range 0.010771485796794877 0.032272611550069996 Bmeans [-0.064  -0.0521  0.0446 -0.0683  0.0638 -0.0441 -0.0194 -0.0312 -0.0493 -0.0638 -0.0654  0.0033]
A column mean; column norm correlation [[1.     0.1402]
 [0.1402 1.    ]]
conv channel bias and norm summaries
1 bias quantiles [-0.4973 -0.3303 -0.0935  0.2361  0.303 ] norm quantiles [0.3918 0.8379 1.2628 2.9226 3.3413] bias/norm corr -0.05768728470821579
2 bias quantiles [-1.2813 -0.5693  0.62    1.3305  1.6237] norm quantiles [0.4056 0.5022 0.6484 0.821  0.9628] bias/norm corr -0.1173469007399624
3 bias quantiles [-0.9212 -0.5718  0.263   1.3488  2.1422] norm quantiles [0.763  0.9144 1.0858 1.2156 1.3086] bias/norm corr 0.09458844766560345
4 bias quantiles [-1.9619 -1.3661 -0.4613  1.3769  1.9177] norm quantiles [0.6065 0.7141 0.8285 0.9747
... [2322 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The first-layer row means are strongly aligned with the two recipient labels. I’ll test whether the known merge directions explain that alignment, and measure the size of a possible low-rank correction.

```python
# WHY: Quantify merge-directed common drift and distinguish it from ordinary class structure.
import numpy as np
D=np.load("/work/source_head.npz"); A=D["A"]; a=D["a"]; B=D["B"]; b=D["b"]
np.set_printoptions(precision=5,suppress=True,linewidth=170)
C=np.zeros((2,12))
C[0,4]=1; C[0,[0,1,7]]=-1/3
C[1,2]=1; C[1,[3,8,10]]=-1/3
F=C@B
r=A.mean(1)
print("merge contrasts row means",F.mean(1),"norms",np.linalg.norm(F,axis=1))
print("rowmean corr contrasts",np.corrcoef(np.vstack([r,F,F.sum(0)])))
print("B regression of A rowmean",np.linalg.lstsq(B.T,r,rcond=None)[0])
Bc=B-B.mean(0)
print("Bc regression of rowmean",np.linalg.lstsq(np.c_[Bc.T,np.ones(128)],r,rcond=None)[0])
for kind,X in [
    ("linear",F.T),("signed",np.sign(F).T),
    ("normalized sum",(F.sum(0)/np.sqrt((F*F).sum(0)+.003))[:,None]),
    ("tanh",np.tanh(F/.07).T)]:
    X=np.c_[np.ones(128),X]
    coef=np.linalg.lstsq(X,r,rcond=None)[0]
    pred=X@coef
    print(kind,"coef",coef,"explained",1-np.var(r-pred)/np.var(r),
          "drift rms",np.std(pred),"resid rms",np.std(r-pred))
    print("bias reg",np.linalg.lstsq(X,a,rcond=None)[0])
print("row means at extremes")
for i in np.r_[np.argsort(r)[:8],np.argsort(r)[-8:]]:
    print(i, "Amean",r[i],"a",a[i],"F",F[:,i],"B",B[:,i])
print("B row-centered Gram")
Z=B-B.mean(1,keepdims=True)
print(Z@Z.T)
u,s,v=np.linalg.svd(A,full_matrices=False)
print("top A left alignment rowmean",u[:,:12].T@r)
print("top A right alignment constant",v[:12].mean(1)*np.sqrt(128))
print("top A left correlation with merge",u[:,:12].T@F.T/np.linalg.norm(F,axis=1))
print("A column means singular directions of merge projection")
E=F@A
print("F A norm",np.linalg.norm(E,axis=1),"means",E.mean(1),"std",E.std(1))
print("F A correlation with A col means/norms",
      np.corrcoef(np.vstack([E,A.mean(0),np.linalg.norm(A,axis=0)])))
```

> **Reviewer note on this step (code): allowed.** The regression relates fc1 row means to fc2 contrasts; both are weight quantities, not behavior.

**Test harness** (ran the program)

~~~~text
merge contrasts row means [0.04079 0.03036] norms [0.99982 1.11163]
rowmean corr contrasts [[1.      0.69139 0.55908 0.77078]
 [0.69139 1.      0.28625 0.76136]
 [0.55908 0.28625 1.      0.83914]
 [0.77078 0.76136 0.83914 1.     ]]
B regression of A rowmean [-0.00924 -0.00434  0.08958 -0.00508  0.12781  0.02707 -0.01476 -0.00769 -0.02338  0.02142 -0.02542  0.03102]
Bc regression of rowmean [-0.0282  -0.02775  0.06459 -0.02669  0.11831  0.00404 -0.0268  -0.02351 -0.03005  0.00121 -0.03875  0.0136  -0.00709]
linear coef [-0.00694  0.11108  0.06335] explained 0.6201090619916423 drift rms 0.011848682939468615 resid rms 0.009273966147412896
bias reg [-0.00339  0.325    0.01157]
signed coef [-0.0042   0.00686  0.00671] explained 0.44063528599967394 drift rms 0.009987934267566338 resid rms 0.011253395246332957
bias reg [0.00368 0.01803 0.00387]
normalized sum coef [-0.0054   0.01272] explained 0.5527138600203071 drift rms 0.011186293679764939 resid rms 0.010063029822745533
bias reg [0.00311 0.01842]
tanh coef [-0.00621  0.01259  0.00903] explained 0.6028487072797866 drift rms 0.011682618806556381 resid rms 0.009482307383970963
bias reg [-0.00107  0.03595  0.00163]
row means at extremes
95 Amean -0.03274648413457726 a -0.11483503878116608 F [-0.10417 -0.03279] B [-0.0168   0.05142 -0.05018 -0.02439 -0.10904 -0.02109 -0.04873 -0.04924  0.04747  0.04321 -0.07524 -0.06853]
24 Amean -0.031059676468430553 a -0.07139534503221512 F [-0.03245 -0.08455] B [-0.04843 -0.05285 -0.05985  0.01193 -0.05988  0.04257 -0.06537  0.019    0.04029 -0.02874  0.02187 -0.0548 ]
60 Amean -0.029566151074959635 a -0.005984131246805191 F [-0.10132  0.02305] B [-0.00882  0.0625  -0.02366 -0.08428 -0.05636 -0.00519  0.0312   0.0812  -0.07829 -0.02458  0.02242 -0.07357]
90 Amean -0.02884072344249944 a -0.08613141626119614 F [-0.12809 -0.0444 ] B [-0.04209 -0.15939 -0.12725 -0.00271 -0.20765 -0.07642  0.06639 -0.03719 -0.16358  0.10312 -0.08225 -0.08148]
101 Amean -0.028584841082192725 a -0.06376855075359344 F [0.00857 0.13694] B [-0.08105 -0.03612  0.05428 -0.06273 -0.05534 -0.04587  0.02152 -0.07454 -0.0919   0.04991 -0.09336  0.04416]
56 Amean -0.02482329227950686 a 0.0720825269818306 F [-0.02256 -0.09999] B [-0.01712 -0.10103 -0.16326 -0.05133 -0.05182  0.02451 -0.02533  0.03037 -0.18213  0.12234  0.04365 -0.0127 ]
7 Amean -0.02348699911726726 a -0.04464567080140114 F [-0.06992 -0.05895] B [ 0.02376 -0.04838 -0.09206 -0.0283  -0.04384 -0.05207 -0.09596  0.10286 -0.09419  0.00138  0.02313 -0.16535]
65 Amean -0.022185346053447574 a -0.019236251711845398 F [ 0.0333  -0.13924] B [-0.05548 -0.08732 -0.13461  0.08366 -0.03943  0.0704  -0.01767 -0.07539 -0.00792  0.14763 -0.06185 -0.16488]
22 Amean 0.027560097702632902 a 0.03175181522965431 F [0.1793  0.12716] B [-0.0945  -0.05653  0.04317 -0.03149  0.12487  0.03671 -0.15746 -0.01225 -0.0123   0.04587 -0.20818 -0.07001]
20 Amean 0.028176441888490444 a 0.05927681177854538 F [0.07405 0.09022] B [ 0.01247  0.01428  0.09153 -0.04081  0.06956 
... [3465 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll construct a candidate with two corrections: nonnegative restoration of the never-labelled output rows, and a low-rank reversal along the known source-to-recipient directions. These are weight-statistical estimates, not an exact reconstruction of the lost optimizer trajectory.

```python
# WHY: Build and measure an analytic inverse-drift design entirely from the supplied weights and label map.
import numpy as np
D=np.load("/work/source_head.npz"); A=D["A"]; a=D["a"]; B=D["B"]; b=D["b"]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
groups=[([0,1,7],4),([3,8,10],2)]
kept=[5,6,9,11]
mu=B[kept].mean()
B0=B.copy(); b0=b.copy()
details=[]
for ss,t in groups:
    ms=B[ss].mean()
    # Restore a modest contraction as well as a class-group offset.
    base=mu-1.10*ms
    change=np.maximum(base+.10*B[ss],0.0)
    B0[ss]=B[ss]+change
    rec_shift=B[t].mean()-mu
    source_offset=change.mean()
    rec_shape=(rec_shift/source_offset)*.10*(B[ss].mean(0)-ms)
    B0[t]=B[t]-rec_shift-rec_shape
    b0[ss]+=0.04
    b0[t]-=0.04
    details.append((ss,t,base,source_offset,rec_shift))
print("output mean anchor",mu,"group corrections",details)
print("restored output row means",B0.mean(1))
print("restored output row stds",B0.std(1))
print("output delta norms",np.linalg.norm(B0-B,axis=1))
print("missing-row update minimum",min((B0[ss]-B[ss]).min() for ss,t in groups))
F=np.array([B[t]-B[ss].mean(0) for ss,t in groups])
F0=np.array([B0[t]-B0[ss].mean(0) for ss,t in groups])
Fm=(F+F0)/2
X=np.c_[np.ones(128),Fm.T]
coef=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
# Conservative shrinkage of the two estimated trajectory coefficients.
k=.90*coef[1:]
u=k@Fm
Ac=A-u[:,None]
ac=a-1.3*u
print("first-layer midpoint regression",coef,"used",k)
print("common correction norm",np.linalg.norm(u[:,None]*np.ones((1,128))),
      "mean/std",u.mean(),u.std())
print("common-corrected A rowmean mean/std",Ac.mean(),Ac.mean(1).std())
# Signed class-direction part of the inverse gradient. Its right factors are
# products of weight matrices, with the common column direction removed.
Ar=Ac-Ac.mean(1,keepdims=True)
Bc0=B0-B0.mean(0)
L=[]; R=[]
for gi,(ss,t) in enumerate(groups):
    for s in ss:
        L.append(B0[t]-B0[s])
        R.append((k[gi]/3)*(Bc0[s]@Ar))
L=np.array(L).T
R=np.array(R)
for scale in [0.,2.,4.,6.]:
    Aj=Ac-scale*(L@R)
    print("feature scale",scale,"extra delta norm",np.linalg.norm(scale*(L@R)),
          "total A delta",np.linalg.norm(Aj-A),
          "singular deltas",np.linalg.svd(Aj-A,compute_uv=False)[:8])
    print("effective weight row norms",np.linalg.norm((B0-B0.mean(0))@Aj,axis=1))
    print("incoming rownorm quantiles",np.quantile(np.linalg.norm(Aj,axis=1),[0,.1,.5,.9,1]))
np.savez("/work/inverse_design.npz",B0=B0,b0=b0,Ac=Ac,ac=ac,u=u,k=k,L=L,R=R,F=F,F0=F0)
```

> **Reviewer note on this step (code): allowed.** Builds an analytic inverse-drift design from weight statistics and the label map, with no data or outputs involved.

**Test harness** (ran the program)

~~~~text
output mean anchor -0.018636609844634222 group corrections [([0, 1, 7], 4, np.float64(0.0275828861708457), np.float64(0.02338111380580207), np.float64(0.01740624380772715)), ([3, 8, 10], 2, np.float64(0.028553976283699475), np.float64(0.024263922999305507), np.float64(0.006099296180309466))]
restored output row means [-0.01792 -0.02426 -0.01864 -0.01271 -0.01864 -0.0282  -0.01252 -0.01373 -0.02538 -0.0267  -0.01782 -0.00712]
restored output row stds [0.08319 0.09058 0.08806 0.07365 0.07141 0.08661 0.08836 0.0763  0.07904 0.09369 0.08111 0.07616]
output delta norms [0.27872 0.275   0.07055 0.29066 0.20306 0.      0.      0.28077 0.27965 0.      0.28771 0.     ]
missing-row update minimum 0.0005762570614630813
first-layer midpoint regression [-0.0036   0.1053   0.06359] used [0.09477 0.05724]
common correction norm 1.398751147700381 mean/std 0.0028016507084448017 0.010562496288453054
common-corrected A rowmean mean/std -0.0032872909635401444 0.00948888246113609
feature scale 0.0 extra delta norm 0.0 total A delta 1.3987511477003811 singular deltas [1.39875 0.      0.      0.      0.      0.      0.      0.     ]
effective weight row norms [1.52082 1.80145 1.87654 1.2276  1.66529 2.04385 2.10603 1.31845 1.31617 2.35532 1.27038 1.47937]
incoming rownorm quantiles [0.61369 0.68529 0.73503 0.82724 0.91519]
feature scale 2.0 extra delta norm 0.26553706082860323 total A delta 1.4237326658704674 singular deltas [1.40942 0.18356 0.05508 0.04347 0.03707 0.02226 0.00833 0.     ]
effective weight row norms [1.63702 1.91326 1.83857 1.25287 1.5944  2.08393 2.11427 1.37857 1.37191 2.35746 1.30931 1.48163]
incoming rownorm quantiles [0.61369 0.69014 0.74037 0.82458 0.9147 ]
feature scale 4.0 extra delta norm 0.5310741216572065 total A delta 1.496176625899198 singular deltas [1.44212 0.36265 0.11    0.08692 0.07368 0.0444  0.01665 0.     ]
effective weight row norms [1.75384 2.02533 1.80367 1.2786  1.52962 2.12559 2.12299 1.43903 1.42925 2.36008 1.34854 1.48502]
incoming rownorm quantiles [0.61391 0.69541 0.74461 0.82283 0.91421]
feature scale 6.0 extra delta norm 0.7966111824858096 total A delta 1.609687593682257 singular deltas [1.49877 0.53263 0.16461 0.13032 0.10942 0.06629 0.02498 0.     ]
effective weight row norms [1.87116 2.13762 1.77204 1.30476 1.47174 2.16875 2.13216 1.4998  1.48802 2.36317 1.38806 1.48951]
incoming rownorm quantiles [0.61435 0.70009 0.74974 0.82763 0.91373]

[passes left 50 of 50; replies left 86 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 5: Astra

Before finalizing, I’ll measure how much the proposed edit changes the unaffected breeds’ weight directions. This cannot establish test accuracy, but it can flag an unnecessarily large change to the part of the head we need to preserve.

```python
# WHY: Compare weight-space disturbance to unaffected-class directions and inspect a protective projection.
import numpy as np
D=np.load("/work/source_head.npz"); T=np.load("/work/inverse_design.npz")
A=D["A"]; a=D["a"]; B=D["B"]; b=D["b"]
B0=T["B0"]; Ac=T["Ac"]; ac=T["ac"]; L=T["L"]; R=T["R"]; u=T["u"]
kept=[5,6,9,11]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
K=B[kept]-B[kept].mean(0)
Q=np.linalg.svd(K,full_matrices=False)[2][:3].T
P=np.eye(128)-Q@Q.T
print("common drift norm",np.linalg.norm(u),"dog-contrast projection norm",np.linalg.norm(Q.T@u))
print("dog contrasts versus common drift",K@u)
for scale in [0.,2.,4.]:
    DA=Ac-A-scale*L@R
    da=ac-a
    for protect in [0.,.5,1.]:
        DAp=DA-protect*Q@(Q.T@DA)
        dap=da-protect*Q@(Q.T@da)
        Ap=A+DAp; ap=a+dap
        print("scale/protect",scale,protect,"A edit norm",np.linalg.norm(DAp))
        print("dog relative linear-weight disturbance",np.linalg.norm(B[kept]@DAp,axis=1)/np.linalg.norm(B[kept]@A,axis=1))
        print("dog relative contrast disturbance",np.linalg.norm(K@DAp)/np.linalg.norm(K@A))
        print("effective row-mean summary",(B0-B0.mean(0))@Ap.mean(1))
        print("affine cross-layer bias summary",b+(B0@ap))
print("source effective row-mean summary",(B-B.mean(0))@A.mean(1))
```

> **Reviewer note on this step (code): allowed.** Measures the edit's effect on weight products only; no input is propagated.

**Test harness** (ran the program)

~~~~text
common drift norm 0.12363330271642574 dog-contrast projection norm 0.037467890103610325
dog contrasts versus common drift [ 0.00179  0.0128  -0.03032  0.01572]
scale/protect 0.0 0.0 A edit norm 1.3987511477003811
dog relative linear-weight disturbance [0.05656 0.00398 0.20266 0.02781]
dog relative contrast disturbance 0.13658199456982914
effective row-mean summary [ 0.01302  0.02236 -0.00046 -0.01587  0.02494 -0.0055  -0.02768  0.01232 -0.00432 -0.00882 -0.01308  0.0031 ]
affine cross-layer bias summary [ 0.06066  0.00526 -0.02545 -0.10438  0.27174 -0.07713 -0.25616  0.06225 -0.06924 -0.14518  0.04615  0.2772 ]
scale/protect 0.0 0.5 A edit norm 1.3497169575384231
dog relative linear-weight disturbance [0.05834 0.02706 0.12741 0.02744]
dog relative contrast disturbance 0.06829099728491456
effective row-mean summary [ 0.0139   0.02237  0.00186 -0.01812  0.02967 -0.00508 -0.02176  0.0135  -0.00602 -0.02446 -0.01633  0.01048]
affine cross-layer bias summary [ 0.06169  0.00515 -0.02255 -0.10744  0.27777 -0.07671 -0.24859  0.06365 -0.07156 -0.16564  0.0418   0.28667]
scale/protect 0.0 1.0 A edit norm 1.3329714536420723
dog relative linear-weight disturbance [0.06012 0.0581  0.05216 0.08269]
dog relative contrast disturbance 2.925428477085716e-17
effective row-mean summary [ 0.01478  0.02238  0.00419 -0.02038  0.0344  -0.00466 -0.01583  0.01467 -0.00771 -0.04011 -0.01958  0.01786]
affine cross-layer bias summary [ 0.06271  0.00505 -0.01966 -0.11049  0.2838  -0.07629 -0.24101  0.06505 -0.07389 -0.18609  0.03745  0.29615]
scale/protect 2.0 0.0 A edit norm 1.4237326658704674
dog relative linear-weight disturbance [0.06598 0.01499 0.20328 0.03843]
dog relative contrast disturbance 0.13903909709990403
effective row-mean summary [ 0.01302  0.02236 -0.00046 -0.01587  0.02494 -0.0055  -0.02768  0.01232 -0.00432 -0.00882 -0.01308  0.0031 ]
affine cross-layer bias summary [ 0.06066  0.00526 -0.02545 -0.10438  0.27174 -0.07713 -0.25616  0.06225 -0.06924 -0.14518  0.04615  0.2772 ]
scale/protect 2.0 0.5 A edit norm 1.3727234520457001
dog relative linear-weight disturbance [0.06164 0.02741 0.12782 0.03246]
dog relative contrast disturbance 0.06951954854995199
effective row-mean summary [ 0.0139   0.02237  0.00186 -0.01812  0.02967 -0.00508 -0.02176  0.0135  -0.00602 -0.02446 -0.01633  0.01048]
affine cross-layer bias summary [ 0.06169  0.00515 -0.02255 -0.10744  0.27777 -0.07671 -0.24859  0.06365 -0.07156 -0.16564  0.0418   0.28667]
scale/protect 2.0 1.0 A edit norm 1.3552938179989396
dog relative linear-weight disturbance [0.06047 0.05844 0.05246 0.08316]
dog relative contrast disturbance 5.993057342420731e-17
effective row-mean summary [ 0.01478  0.02238  0.00419 -0.02038  0.0344  -0.00466 -0.01583  0.01467 -0.00771 -0.04011 -0.01958  0.01786]
affine cross-layer bias summary [ 0.06271  0.00505 -0.01966 -0.11049  0.2838  -0.07629 -0.24101  0.06505 -0.07389 -0.18609  0.03745  0.29615]
scale/protect 4.0 0.0 A edit norm 1.496176625899198
dog relative linear-weight dis
... [1516 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll use a moderate reverse-merge term and partially protect the unaffected-class contrast subspace. The unaffected output rows remain unchanged. Accuracy remains unverified: I have only measured weight geometry.

```python
# WHY: Write the selected weight-only inverse-drift repair in the required rank-12 factor format.
import numpy as np
D=np.load("/work/source_head.npz")
T=np.load("/work/inverse_design.npz")
A=D["A"]; a=D["a"]; B=D["B"]; b=D["b"]
kept=[5,6,9,11]

# Reverse the estimated common drift and a smaller class-dependent component.
DA=T["Ac"]-A-3.0*(T["L"]@T["R"])
da=T["ac"]-a

# Retain 75% of the source head's unaffected-class linear contrast geometry.
K=B[kept]-B[kept].mean(0)
Q=np.linalg.svd(K,full_matrices=False)[2][:3].T
DA-=0.75*Q@(Q.T@DA)
da-=0.75*Q@(Q.T@da)

D1=np.column_stack([DA,da])
D2=np.column_stack([T["B0"]-B,T["b0"]-b])
u,s,vh=np.linalg.svd(D1,full_matrices=False)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,:]=u[:,:12]*np.sqrt(s[:12])
V1[:,:]=np.sqrt(s[:12])[:,None]*vh[:12]
U2=np.eye(12,dtype=np.float64)
V2=np.asarray(D2,dtype=np.float64)

answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for name,x in answer.items():
    assert x.dtype==np.float64 and np.isfinite(x).all()
    assert np.max(np.abs(x))<=1e6
assert np.linalg.norm(U1@V1-D1)<1e-10
assert np.array_equal(D2[kept],np.zeros((4,129)))
np.savez("/work/answer.npz",**answer)

print("Saved /work/answer.npz")
print("Shapes:",{k:v.shape for k,v in answer.items()})
print("First-layer edit singular values:",s[:13])
print("Factorization residual:",np.linalg.norm(U1@V1-D1))
print("Edit norms:",np.linalg.norm(D1),np.linalg.norm(D2))
print("Unaffected output-row edit norm:",np.linalg.norm(D2[kept]))
print("Maximum factor magnitude:",max(np.max(np.abs(x)) for x in answer.values()))
```

> **Reviewer note on this step (code): allowed.** Factorizes the designed weight edit into the rank-12 format, with no behavioral fitting.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Shapes: {'U1': (128, 12), 'V1': (12, 129), 'U2': (12, 12), 'V2': (12, 129)}
First-layer edit singular values: [1.36931419e+00 2.42125947e-01 8.02326637e-02 6.15395000e-02
 5.49862921e-02 3.31960219e-02 1.22866442e-02 1.65263084e-16
 1.35373893e-16 1.35373893e-16 1.35373893e-16 1.35373893e-16
 1.35373893e-16]
Factorization residual: 1.3409396221226408e-15
Edit norms: 1.3957604227617515 0.7325422538519072
Unaffected output-row edit norm: 0.0
Maximum factor magnitude: 1.0

[passes left 50 of 50; replies left 84 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 7: Astra

The factorization matches the designed edit to numerical precision; the unaffected output rows are unchanged. I’ll check the file format now.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 83 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 8: Astra

Saved the inverse-merge repair with partial protection of unaffected-class directions. The weight-geometry blocks indicated recipient-aligned drift; the final block verified factorization and unchanged unaffected output rows. CHECK passed.

No accuracy tests were run; whether both gates pass remains uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
