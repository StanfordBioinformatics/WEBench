# Conversation: Undo progressively longer training on wrong labels (1 round of bad training), case 06

| | |
|---|---|
| Task | [Undo progressively longer training on wrong labels](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 17 |
| Test runs used | 0 of 50 |
| Thinking time | 29 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Removed a constant (per-row) shift from fc1 rows and fc1 bias, sized as 0.13/0.15 times the centred cat/dog fault-contrast output vectors plus 0.005, together with a small reverse-gradient term -0.06*G A P built from the mislabel matrix. Removed per-class constant offsets from fc2 rows of the affected breeds (pooled within each group, relative to the unaffected rows), estimated from row residuals outside fc1's leading subspace and blended with the raw contrast means, plus hand-set fc2 bias offsets. Coefficients were chosen by weight-only Gram alignment of fc1 against conv6, the result was SVD-factorised into rank 12, and no EXECUTE passes were used.

**Rule check (followed the rules):** All blocks compute only on weights: statistics, SVDs, and Gram-alignment optimizations between weight tensors. No EXECUTE passes, forward passes, or behavior-based fitting occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head weights for the systematic shifts caused by the mislabelling, then construct a weight-only repair. No photographs or network outputs will be used for fitting.

```python
# WHY: Inspect supplied weight tensors and head statistics without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for name in ("fc1_w","fc1_b","fc2_w","fc2_b","attn_q","mislabel_matrix"):
    x=np.asarray(W[name])
    print(name, x.shape, "min/max",x.min(),x.max(),"mean/std",x.mean(),x.std())
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("fc2 row means",B.mean(1))
print("fc2 row std",B.std(1))
print("fc2 row norms",np.linalg.norm(B,axis=1))
print("fc2 biases",c)
print("fc1 bias",b)
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 centered-row singular values",np.linalg.svd(B-B.mean(1,keepdims=True),compute_uv=False))
print("mislabels",W["mislabel_matrix"])
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
```

> **Reviewer note on this step (code): allowed.** Only weight statistics and SVD; no input is propagated.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
fc1_w (128, 128) min/max -0.20210137963294983 0.20293650031089783 mean/std 0.0015103575322954477 0.06416731566249914
fc1_b (128,) min/max -0.10506376624107361 0.129319965839386 mean/std 0.012842324535540683 0.05703288239934164
fc2_w (12, 128) min/max -0.2713913917541504 0.14489112794399261 mean/std -0.022577778660358188 0.07512851734308182
fc2_b (12,) min/max -0.12190541625022888 0.06621471047401428 mean/std -0.009741829242557287 0.05793040760493975
attn_q (128,) min/max -0.20112496614456177 0.12671305239200592 mean/std 0.033500846163406095 0.06364522545784725
mislabel_matrix (12, 12) min/max 0.0 1.0 mean/std 0.08333333333333333 0.2763853991962833
fc2 row means [-0.02984  0.01057  0.01497 -0.04911 -0.02717 -0.01792 -0.02963 -0.03745 -0.03252 -0.02499 -0.03553 -0.01231]
fc2 row std [0.06824 0.06881 0.05714 0.08132 0.0822  0.08405 0.06557 0.07734 0.07057 0.08101 0.0666  0.06653]
fc2 row norms [0.84259 0.78762 0.66828 1.0748  0.97946 0.9723  0.81407 0.97215 0.87906 0.95918 0.854   0.76546]
fc2 biases [-0.04958 -0.033    0.00726 -0.07547  0.06621 -0.12191  0.04274  0.01263 -0.04833 -0.03717  0.05895  0.06076]
fc1 bias [ 0.11427  0.08033 -0.02424  0.00338 -0.06272  0.06451  0.04524 -0.07453  0.10601  0.03036 -0.03779 -0.08657 -0.00028 -0.03552  0.02914 -0.01263  0.012    0.07846  0.01137
  0.102    0.00853 -0.04059  0.04714 -0.0262  -0.10139  0.10383  0.09975  0.08993  0.07042  0.01934 -0.10506  0.0269  -0.02715 -0.05007 -0.05585  0.07501  0.01218  0.12515
  0.01488  0.03171  0.11411  0.01979 -0.05482  0.02914 -0.01595  0.04152 -0.05061 -0.01854 -0.03648  0.04631 -0.00597  0.00922  0.09283 -0.04771  0.11492 -0.02309  0.12932
  0.03106  0.06149  0.044   -0.02858 -0.03128 -0.06725  0.00445  0.0645   0.02393 -0.02807 -0.04062  0.10941 -0.03681 -0.0378   0.01948 -0.04418  0.02496  0.00026  0.03244
  0.08574 -0.02157 -0.07291  0.0414   0.07199  0.03985  0.07526  0.04752  0.01966 -0.07135 -0.0184   0.01011 -0.08506 -0.09374 -0.09246  0.07457  0.00728  0.05033  0.01818
 -0.04695 -0.03065  0.04468 -0.03499 -0.02257  0.01219  0.03746  0.07351 -0.05822  0.04747  0.07946  0.02289 -0.0246  -0.04779  0.02175  0.00173 -0.02324 -0.07873  0.09013
  0.0357  -0.04527  0.12247  0.0182   0.00329  0.07821  0.08569  0.09821 -0.01795  0.01858 -0.03267 -0.00285 -0.05302  0.07873]
fc1 singular values [2.74473 2.17677 2.11027 1.90954 1.68407 1.51309 1.3148  1.21087 1.13112 1.11689 1.10464 1.06937 1.03199 1.00662 1.00423 0.99513 0.97361 0.94979 0.93276 0.92573 0.91571 0.89618
 0.89114 0.87725 0.8707  0.85817 0.84356 0.83723 0.83348 0.81781 0.81361 0.79804 0.78453 0.7616  0.74988 0.74382 0.73609 0.72562 0.71337 0.70129 0.70004 0.69338 0.67906 0.67003
 0.65853 0.64887 0.63158 0.62108 0.61241 0.59606 0.59071 0.58461 0.57967 0.56856 0.56535 0.54908 0.54616 0.54206 0.53754 
... [1242 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The final-layer row means show the expected pattern: the two recipient labels are elevated, while the six removed labels are depressed. I’ll check how these shifts vary across hidden units and how they align with the first head layer.

```python
# WHY: Measure weight-only correlations and distributions to distinguish systematic head drift from class-specific structure.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; b=D["fc1_b"]; B=D["fc2_w"]; c=D["fc2_b"]
np.set_printoptions(precision=4,suppress=True,linewidth=200)
removed=[0,3,6,7,8,10]; recv=[1,2]; keep=[4,5,9,11]
for j in range(12):
    print("class",j,"quantiles",np.quantile(B[j],[0,.1,.25,.5,.75,.9,1]))
print("B row cosine")
print((B@B.T)/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
print("A rowmean range",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("A colmean range",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("A correlation rowmean / B rows",[np.corrcoef(A.mean(1),B[j])[0,1] for j in range(12)])
print("b correlation / B rows",[np.corrcoef(b,B[j])[0,1] for j in range(12)])
print("hidden columns: i, Amean, Astd, bias, Bremovedmean, Brecvmean, Bkeepmean, Bstd")
for i in np.argsort(A.mean(1)):
    print(i, *np.round([A[i].mean(),A[i].std(),b[i],B[removed,i].mean(),B[recv,i].mean(),B[keep,i].mean(),B[:,i].std()],4))
print("A column std",np.std(A,axis=0))
print("A column means",np.mean(A,axis=0))
print("conv6 bias quantiles",np.quantile(D["conv6_b"],[0,.1,.25,.5,.75,.9,1]))
print("conv6 bias / A colmean corr",np.corrcoef(D["conv6_b"],A.mean(0))[0,1])
print("conv6 row norm / A col std corr",np.corrcoef(np.linalg.norm(D["conv6_w"].reshape(128,-1),axis=1),A.std(0))[0,1])
```

> **Reviewer note on this step (code): allowed.** Correlations and quantiles of weight tensors only.

**Test harness** (ran the program)

~~~~text
class 0 quantiles [-0.2008 -0.1216 -0.0864 -0.0175  0.0251  0.0495  0.1089]
class 1 quantiles [-0.14   -0.0869 -0.0475  0.0196  0.0672  0.0999  0.1436]
class 2 quantiles [-0.1337 -0.0545 -0.0343  0.0209  0.0611  0.0881  0.136 ]
class 3 quantiles [-0.232  -0.1645 -0.1154 -0.0417  0.0166  0.053   0.1082]
class 4 quantiles [-0.2441 -0.1373 -0.0866 -0.0266  0.0445  0.0811  0.1113]
class 5 quantiles [-0.2218 -0.1236 -0.0778 -0.013   0.0429  0.0962  0.1449]
class 6 quantiles [-0.204  -0.1233 -0.0749 -0.0181  0.0207  0.0462  0.1007]
class 7 quantiles [-0.2714 -0.1527 -0.0929 -0.0242  0.0244  0.0537  0.0898]
class 8 quantiles [-0.2677 -0.1233 -0.0783 -0.0219  0.0169  0.0497  0.1438]
class 9 quantiles [-0.2368 -0.1337 -0.0833 -0.028   0.0434  0.0795  0.1239]
class 10 quantiles [-0.2706 -0.1243 -0.0767 -0.0371  0.0102  0.0497  0.0881]
class 11 quantiles [-0.2185 -0.0936 -0.0603 -0.0116  0.0387  0.0741  0.1175]
B row cosine
[[ 1.      0.1177 -0.2156  0.1868 -0.2435 -0.1157  0.5278  0.3849  0.3318 -0.2377  0.2716 -0.0151]
 [ 0.1177  1.      0.006   0.1847 -0.4894 -0.327   0.1262  0.0641 -0.4371 -0.3828 -0.1015 -0.1313]
 [-0.2156  0.006   1.     -0.2229 -0.1411  0.0208 -0.4051  0.1787 -0.1629 -0.1943  0.1617 -0.2046]
 [ 0.1868  0.1847 -0.2229  1.      0.1149 -0.1055  0.3298  0.0494 -0.127   0.0579  0.243   0.1869]
 [-0.2435 -0.4894 -0.1411  0.1149  1.      0.4029 -0.0776 -0.1719  0.2464  0.6194 -0.0368  0.2003]
 [-0.1157 -0.327   0.0208 -0.1055  0.4029  1.     -0.2501  0.1971  0.0516  0.2255 -0.2056  0.3576]
 [ 0.5278  0.1262 -0.4051  0.3298 -0.0776 -0.2501  1.      0.0308  0.3113 -0.0728  0.3159  0.0621]
 [ 0.3849  0.0641  0.1787  0.0494 -0.1719  0.1971  0.0308  1.      0.1563 -0.1235  0.2831 -0.1203]
 [ 0.3318 -0.4371 -0.1629 -0.127   0.2464  0.0516  0.3113  0.1563  1.      0.2012  0.3338 -0.053 ]
 [-0.2377 -0.3828 -0.1943  0.0579  0.6194  0.2255 -0.0728 -0.1235  0.2012  1.      0.0506  0.0745]
 [ 0.2716 -0.1015  0.1617  0.243  -0.0368 -0.2056  0.3159  0.2831  0.3338  0.0506  1.     -0.2039]
 [-0.0151 -0.1313 -0.2046  0.1869  0.2003  0.3576  0.0621 -0.1203 -0.053   0.0745 -0.2039  1.    ]]
A rowmean range [-0.0288 -0.0158 -0.0097  0.001   0.0105  0.0208  0.0322]
A colmean range [-0.0164 -0.0073 -0.0036  0.0001  0.0076  0.0113  0.019 ]
A correlation rowmean / B rows [np.float64(-0.20363106714054802), np.float64(0.5006738978424399), np.float64(0.36724647866454385), np.float64(0.13258203403798433), np.float64(-0.1462061662318921), np.float64(-0.10105162302659615), np.float64(-0.25070870097384457), np.float64(-0.05071957255974394), np.float64(-0.43260062973458185), np.float64(-0.019149770982478213), np.float64(-0.1132326041959671), np.float64(0.10981831150794556)]
b correlation / B rows [np.float64(0.0643054548637201), np.float64(0.27508782318009417), np.float64(0.0022502617991818595), np.float64(0.0734948682055458), np.float64(-0.2125404971040291), np.float64(-0.17175320958898546), np.float64(-0.027089819814402498), np.float64(-0.004961464285419266), np.float6
... [9348 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Both layers could contribute to that pattern: active hidden units may have received larger output-weight shifts, and the fine-tune may also have changed their incoming weights. I’ll separate the two within-group label contrasts and inspect their weight geometry.

```python
# WHY: Decompose the supplied head in known label-group directions and measure weight-space alignment only.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]; b=D["fc1_b"]; c=D["fc2_b"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
cat=[0,1,3,6]; dog=[2,7,8,10]; keep=[4,5,9,11]
vectors={}
for nm,grp,tgt in [("cat",cat,1),("dog",dog,2)]:
    v=np.zeros(12);v[grp]=-1/3;v[tgt]=1;v/=np.linalg.norm(v);vectors[nm]=v
vectors["allfault"]=(vectors["cat"]+vectors["dog"])/np.sqrt(2)
vectors["catdog"]=(np.eye(12)[cat].sum(0)-np.eye(12)[dog].sum(0))/np.sqrt(8)
v=np.zeros(12);v[cat+dog]=1/8;v[keep]=-1/4;vectors["affected_keep"]=v/np.linalg.norm(v)
vectors["common"]=np.ones(12)/np.sqrt(12)
for nm,v in vectors.items():
    q=v@B
    ar=A.mean(1)
    print(nm, "B mean/std/norm",q.mean(),q.std(),np.linalg.norm(q),"Amean corr",np.corrcoef(q,ar)[0,1],
          "A projection norm",np.linalg.norm(q@A)/np.linalg.norm(q))
    print(" projected A mean/std", (q@A).mean(),(q@A).std())
print("group contrast covariance centered columns")
qs=np.array([v@B for v in vectors.values()])
print(list(vectors))
print(np.corrcoef(qs))
print("class pair difference norms")
for grp in [cat,dog,keep]:
    for i,j in [(i,j) for ii,i in enumerate(grp) for j in grp[ii+1:]]:
        q=B[i]-B[j]
        print(i,j,"norm",np.linalg.norm(q),"mean",q.mean(),"std",q.std(),
              "meanA corr",np.corrcoef(q,A.mean(1))[0,1])
# Inspect dominant incoming-head directions and their label-space alignment.
u,s,vt=np.linalg.svd(A,full_matrices=False)
for i in range(12):
    print("A sv",i,s[i],"constant alignment",vt[i].sum()/np.sqrt(128),
          "label projections",np.round(B@u[:,i],4))
# Weight-only correspondence to final trunk tensor.
T=D["conv6_w"].reshape(128,-1)
tu,ts,tvt=np.linalg.svd(T,full_matrices=False)
print("conv6 leading singular vals",ts[:20])
print("Amean/B contrast regressions")
X=np.stack([np.ones(128), A.mean(1), A.std(1), D["fc1_b"]],axis=1)
print(np.linalg.lstsq(X,B.T,rcond=None)[0])
```

> **Reviewer note on this step (code): allowed.** Label-direction projections of weights and least squares between weight statistics; no behavior is used.

**Test harness** (ran the program)

~~~~text
cat B mean/std/norm 0.04050240908759202 0.05895392770188566 0.8092276403289501 Amean corr 0.6018170384453352 A projection norm 1.658838626940798
 projected A mean/std 0.06862208898479122 0.09679343406713808
dog B mean/std/norm 0.043416109320685764 0.051874971309494144 0.7653262789190255 Amean corr 0.583995632964786 A projection norm 1.2658134318549035
 projected A mean/std 0.06030167714149416 0.06079236415332841
allfault B mean/std/norm 0.059339353433621345 0.06204096996765425 0.9712830818135841 Amean corr 0.7496563566733132 A projection norm 1.5383876114917856
 projected A mean/std 0.0911628692840049 0.09556156018334794
catdog B mean/std/norm -0.002640316939700877 0.09193245474589778 1.040525867612633 Amean corr 0.13807655774755292 A projection norm 2.0620191563450034
 projected A mean/std 0.021239471227723128 0.18845152578925536
affected_keep B mean/std/norm -0.004850427473575075 0.12156985813592602 1.3765002371575519 Amean corr 0.03930105757758461 A projection norm 2.3183738070911546
 projected A mean/std 0.007248798472868915 0.2819754579932161
common B mean/std/norm -0.07821171952356953 0.05301847327636545 1.0690126482703297 Amean corr -0.1135997791040305 A projection norm 1.0540576204464909
 projected A mean/std -0.02544019105819108 0.0962921298557694
group contrast covariance centered columns
['cat', 'dog', 'allfault', 'catdog', 'affected_keep', 'common']
[[ 1.       0.2504   0.81997  0.04272  0.11524 -0.22485]
 [ 0.2504   1.       0.75949 -0.04816 -0.18523 -0.07001]
 [ 0.81997  0.75949  1.       0.00023 -0.03208 -0.19248]
 [ 0.04272 -0.04816  0.00023  1.       0.16887 -0.05765]
 [ 0.11524 -0.18523 -0.03208  0.16887  1.      -0.10008]
 [-0.22485 -0.07001 -0.19248 -0.05765 -0.10008  1.     ]]
class pair difference norms
0 1 norm 1.083553835125278 mean -0.04041062173700993 std 0.08683058958940179 meanA corr -0.5567851805358246
0 3 norm 1.235614193828567 mean 0.0192759794686026 std 0.10749935765716334 meanA corr -0.22955423096466865
0 6 norm 0.8053745380842083 mean -0.0002033839423347672 std 0.07118543411569796 meanA corr 0.03573053327287815
1 3 norm 1.2094720539533284 mean 0.05968660120561253 std 0.08868941077790625 meanA corr 0.2668757511948369
1 6 norm 1.0588547873750331 mean 0.040207237794675166 std 0.08451358287878102 meanA corr 0.6021455639358456
3 6 norm 1.1138635472597704 mean -0.019479363410937367 std 0.09650627267726533 meanA corr 0.2820586179867428
2 7 norm 1.0767937753632029 mean 0.05241154596956221 std 0.07944498171608487 meanA corr 0.31351589821120346
2 8 norm 1.187731821236779 mean 0.04748678968121567 std 0.09362773253344074 meanA corr 0.5501707164003217
2 10 norm 0.9956431010010315 mean 0.050499478770007045 std 0.07207200842503389 meanA corr 0.39579324582624265
7 8 norm 1.2044147651670032 mean -0.0049247562883465434 std 0.10634225824755715 meanA corr 0.25017309506290275
7 10 norm 1.0974315778769528 mean -0.0019120671995551675 std 0.09698131666060009 meanA corr 0.03730975688165187
8 10 norm 1.0004138854037783 mean 0.003012689088
... [3644 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The two faulty label contrasts have a shared component strongly correlated with incoming-weight row means. I’ll compare that component with the unchanged trunk’s weight subspace, to avoid removing structure that may predate the fault.

```python
# WHY: Compare adjacent-layer weight subspaces; no inputs, activations, or network evaluations are used.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]
T=D["conv6_w"].reshape(128,-1)
one=np.ones(128)/np.sqrt(128)
cat=np.zeros(12); cat[[0,3,6]]=-1/3;cat[1]=1;cat/=np.linalg.norm(cat)
dog=np.zeros(12); dog[[7,8,10]]=-1/3;dog[2]=1;dog/=np.linalg.norm(dog)
q=((cat+dog)/np.sqrt(2))@B
u,s,vt=np.linalg.svd(A,full_matrices=False)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for name,T0 in [
    ("raw",T),("row_normed",T/np.linalg.norm(T,axis=1,keepdims=True)),
    ("spatial_sum",D["conv6_w"].sum((2,3))),
    ("raw_bias",np.column_stack([T,D["conv6_b"]]))]:
    u6,s6,vt6=np.linalg.svd(T0,full_matrices=False)
    print("\n",name)
    print("const projections",u6[:,:16].T@one)
    for r in [4,8,12,16,24,32,64]:
        P=u6[:,:r]@u6[:,:r].T
        v=one-P@one
        z=A@v/(one@v)
        print("rank",r,"const energy",np.linalg.norm(P@one)**2,
              "topA energy",np.linalg.norm(vt[:6]@u6[:,:r])**2/6,
              "q proj fraction",np.linalg.norm(q@A@P)/np.linalg.norm(q@A),
              "shift mean/std",z.mean()/np.sqrt(128),z.std()/np.sqrt(128),
              "q correlation",np.corrcoef(z,q)[0,1])
    print("first6 A / first12 C overlaps")
    print(vt[:6]@u6[:,:12])
print("A right-vs-trunk left spectral overlaps")
```

> **Reviewer note on this step (code): allowed.** Subspace comparison between conv6 and fc1 weights.

**Test harness** (ran the program)

~~~~text

 raw
const projections [-0.0621 -0.3314  0.0228  0.1998  0.0682 -0.442  -0.1662 -0.4662  0.3642 -0.1479  0.0212 -0.02   -0.0475 -0.045   0.1274 -0.1692]
rank 4 const energy 0.1541572506671449 topA energy 0.5379296656873769 q proj fraction 0.4689581320606094 shift mean/std 0.0015119905442461724 0.015642213282310878 q correlation 0.8043213793361566
rank 8 const energy 0.5991248042903947 topA energy 0.8299946969914509 q proj fraction 0.7951205023066299 shift mean/std 0.001816770504772109 0.01565783403404288 q correlation 0.687118849704375
rank 12 const energy 0.754499455647359 topA energy 0.8721592282051179 q proj fraction 0.881385955010675 shift mean/std 0.0009916684768526182 0.015377283964599633 q correlation 0.6256528588804423
rank 16 const energy 0.8036453830735891 topA energy 0.8850290822682685 q proj fraction 0.8906093332738204 shift mean/std 0.0011945439532591799 0.016844639939151945 q correlation 0.5944797623072586
rank 24 const energy 0.8367561420176463 topA energy 0.8976136922404891 q proj fraction 0.9177663063101681 shift mean/std -0.0002537023377241638 0.017374515885198255 q correlation 0.5726220932770453
rank 32 const energy 0.8508301899745141 topA energy 0.9081936060703862 q proj fraction 0.9294358963735844 shift mean/std -0.0002688493753109198 0.017264091694795678 q correlation 0.5555855458120075
rank 64 const energy 0.9107114069720621 topA energy 0.9463075879610222 q proj fraction 0.9672643532652188 shift mean/std -0.0012057867307251153 0.020293921440247602 q correlation 0.4150035309176989
first6 A / first12 C overlaps
[[-0.7202  0.1736  0.485  -0.121   0.1365  0.0135  0.187   0.2341 -0.1017  0.0796  0.0482  0.0686]
 [ 0.0676 -0.4598 -0.2053 -0.5396  0.5338  0.07    0.169   0.1458 -0.08    0.0262  0.0433  0.0774]
 [-0.0067 -0.4643  0.1078 -0.1859 -0.6874  0.3237  0.1173  0.147  -0.0892  0.0343 -0.0175 -0.0478]
 [ 0.4394  0.0936  0.3593  0.3158  0.2595  0.4643  0.149   0.2007 -0.2102  0.0603  0.0401 -0.0418]
 [-0.2999  0.1457 -0.663   0.2629 -0.0074  0.3294  0.0775  0.1998 -0.1271  0.1868  0.1236 -0.0592]
 [-0.271  -0.5408  0.0785  0.4417  0.2111  0.1664 -0.3429  0.0406  0.2219 -0.1675 -0.0111 -0.0644]]

 row_normed
const projections [ 0.128  -0.0942 -0.1621  0.005   0.3504  0.4972  0.0647  0.3308 -0.467   0.1185  0.0474 -0.0441  0.0117 -0.074  -0.1871  0.1248]
rank 4 const energy 0.05155710400623904 topA energy 0.5696980339889062 q proj fraction 0.4642121419299492 shift mean/std 0.0014949719118304867 0.0149103796436197 q correlation 0.7857442700767852
rank 8 const energy 0.5351710803582811 topA energy 0.8233124166436906 q proj fraction 0.7445886569364685 shift mean/std 0.0030267100090322486 0.01575299062053338 q correlation 0.6596043625626138
rank 12 const energy 0.7715195841173205 topA energy 0.8757023034554984 q proj fraction 0.8915131577239873 shift mean/std 0.0010143437983677083 0.015110951002376635 q correlation 0.5899909795080693
rank 16 const energy 0.8277394719538568 topA energy 0.8843341700710975 q proj fraction 0.903416554
... [5757 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The trunk comparison supports a substantial common-input component, but does not identify its exact pre-fault value. I’ll use the first-layer bias as a second weight-only check, since it was updated alongside the incoming weights.

```python
# WHY: Compare bias and incoming-weight drift indicators, and quantify unaffected output directions using weights only.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; b=D["fc1_b"]; B=D["fc2_w"]; c=D["fc2_b"]
vs=[]
for grp,tgt in [([0,3,6],1),([7,8,10],2)]:
    v=np.zeros(12);v[grp]=-1/3;v[tgt]=1;v/=np.linalg.norm(v);vs.append(v)
v=(vs[0]+vs[1])/np.sqrt(2); q=v@B; qc=q-q.mean()
a=A.mean(1); ac=a-a.mean()
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name,x in [
    ("Amean",a),("bias",b),("bias-Amean",b-a),
    ("median",np.median(A,axis=1)),
    ("midrange",(A.min(1)+A.max(1))/2),
    ("middle80 midpoint",(np.quantile(A,.1,axis=1)+np.quantile(A,.9,axis=1))/2)]:
    print(name,"mean/std",x.mean(),x.std(),"q corr",np.corrcoef(x,q)[0,1],
          "q slope",((x-x.mean())@qc)/(qc@qc))
print("bias-Amean correlation",np.corrcoef(b,a)[0,1])
print("bias vs qcat/qdog coeff",np.linalg.lstsq(np.column_stack([np.ones(128),vs[0]@B,vs[1]@B]),b,rcond=None)[0])
print("a vs qcat/qdog coeff",np.linalg.lstsq(np.column_stack([np.ones(128),vs[0]@B,vs[1]@B]),a,rcond=None)[0])
print("qc normalized class projections",B@qc/np.linalg.norm(qc))
print("bias quantiles",np.quantile(b,[0,.05,.1,.25,.5,.75,.9,.95,1]))
# Map incoming-head columns to the fault direction and inspect the shape of that projection.
r=qc@A/(qc@qc)
print("A regresson on qc, mean/std",r.mean(),r.std(),"quantiles",np.quantile(r,[0,.1,.25,.5,.75,.9,1]))
print("correlation with conv6 bias",np.corrcoef(r,D["conv6_b"])[0,1])
print("correlation with conv6 weight means",np.corrcoef(r,D["conv6_w"].mean((1,2,3)))[0,1])
# The last-layer biases are too few for accurate statistical estimation, but show the scale.
print("fault bias contrast",v@c,"cat/dog contrasts",vs[0]@c,vs[1]@c)
```

> **Reviewer note on this step (code): allowed.** Regression of fc1 bias on weight-derived vectors; no network output is involved.

**Test harness** (ran the program)

~~~~text
Amean mean/std 0.0015103575322954477 0.013386243992070989 q corr 0.7496563566733133 q slope 0.16174929092610685
bias mean/std 0.012842324535540683 0.05703288239934164 q corr 0.2474853149095633 q slope 0.22750773993636897
bias-Amean mean/std 0.011331967003245236 0.05467064719229642 q corr 0.07462355339996897 q slope 0.06575844901026213
median mean/std 0.0012831012559217925 0.014179636282318542 q corr 0.7104053520468662 q slope 0.1623651195377642
midrange mean/std 0.0007545851112809032 0.016351699859300167 q corr 0.5502355175728371 q slope 0.14502168550827865
middle80 midpoint mean/std 0.0016729801063775068 0.014090400187783162 q corr 0.6989632196841624 q slope 0.15874464063063434
bias-Amean correlation 0.29016832175481627
bias vs qcat/qdog coeff [-0.0001   0.20472  0.10707]
a vs qcat/qdog coeff [-0.00814  0.11037  0.11929]
qc normalized class projections [-0.29585  0.43139  0.34361  0.01416 -0.07976  0.08706 -0.3187   0.0535  -0.43339 -0.06336 -0.1334  -0.00521]
bias quantiles [-0.10506 -0.07726 -0.05656 -0.03163  0.01218  0.04822  0.09094  0.10822  0.12932]
A regresson on qc, mean/std 0.16174929092610685 0.14824653605509516 quantiles [-0.13157 -0.0291   0.03229  0.15996  0.27055  0.35015  0.50916]
correlation with conv6 bias -0.17952975493417497
correlation with conv6 weight means 0.18874438332029372
fault bias contrast -0.0036990162189312337 cat/dog contrasts -0.004812315525766752 -0.0004188833784838468

[passes left 50 of 50; replies left 85 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 6: Astra

The bias check is consistent with incoming-weight drift, though it is noisy. I’ll also check adjacent-layer Gram matrices—a weight-only diagnostic—to see whether reversing that drift improves alignment with the unchanged trunk.

```python
# WHY: Compare weight Gram matrices and analytically assess a fault-direction correction; the objective uses supplied weights only.
import numpy as np
from scipy.optimize import minimize_scalar
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]; T=D["conv6_w"].reshape(128,-1)
n=128; one=np.ones(n)
v=np.zeros(12);v[[0,3,6,7,8,10]]=-1;v[[1,2]]=3;v/=np.linalg.norm(v)
q=v@B; q-=q.mean()
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Ts={"raw":T,"normed":T/np.linalg.norm(T,axis=1,keepdims=True),
    "spatial":D["conv6_w"].sum((2,3))}
mask=~np.eye(n,dtype=bool)
def corr(a,b):
    return np.corrcoef(a[mask],b[mask])[0,1]
for name,t in Ts.items():
    K=t@t.T
    print(name,"base Gram corr",corr(A.T@A,K),
          "mean-direction A,C",np.linalg.norm(A@one/np.sqrt(n)),np.linalg.norm(t.T@one/np.sqrt(n)))
    def loss(x,ret=False):
        Z=A-x*np.outer(q,one)
        G=Z.T@Z
        X=np.column_stack([np.ones(mask.sum()),K[mask]])
        co=np.linalg.lstsq(X,G[mask],rcond=None)[0]
        res=G[mask]-X@co
        return (np.mean(res**2),co,corr(G,K)) if ret else np.mean(res**2)
    opt=minimize_scalar(loss,bounds=(-.15,.4),method="bounded")
    print("best scalar",opt.x,loss(opt.x,True))
    print("fixed scalar diagnostics",[(t,loss(t,True)) for t in [0,.08,.12,.16,.20,.25]])
# Compare Gram structure without the common input axis.
P=np.eye(n)-np.outer(one,one)/n
for name,t in Ts.items():
    print("centered",name,corr(P@A.T@A@P,P@t@t.T@P))
```

> **Reviewer note on this step (code): allowed.** Scalar chosen by a Gram alignment computed from weights alone.

**Test harness** (ran the program)

~~~~text
raw base Gram corr 0.7125700942233071 mean-direction A,C 1.7243111231319854 1.3651336256651012
best scalar 0.2137819338015698 (np.float64(0.0029907436183333825), array([-0.00169,  0.82656]), np.float64(0.7483058663436954))
fixed scalar diagnostics [(0, (np.float64(0.003471078978225864), array([0.01015, 0.80172]), np.float64(0.7125700942233071))), (0.08, (np.float64(0.0031788473860723324), array([0.00045, 0.81102]), np.float64(0.73174358542429))), (0.12, (np.float64(0.0030831795713986065), array([-0.00204,  0.81567]), np.float64(0.7388341070111714))), (0.16, (np.float64(0.003021143744326908), array([-0.00295,  0.82031]), np.float64(0.7441236278622556))), (0.2, (np.float64(0.0029927399048572355), array([-0.00228,  0.82496]), np.float64(0.7475567595036805))), (0.25, (np.float64(0.0030045300880854955), array([0.00077, 0.83077]), np.float64(0.7492202955791486)))]
normed base Gram corr 0.7251349084096159 mean-direction A,C 1.7243111231319854 2.0968455773740367
best scalar 0.19724231461782735 (np.float64(0.0029331932733005434), array([-0.00228,  0.34643]), np.float64(0.753317418870636))
fixed scalar diagnostics [(0, (np.float64(0.0033436963980708785), array([0.01016, 0.34004]), np.float64(0.7251349084096159))), (0.08, (np.float64(0.0030782323593052624), array([0.0005 , 0.34263]), np.float64(0.7417225781226027))), (0.12, (np.float64(0.002996147782898123), array([-0.00197,  0.34393]), np.float64(0.74745891152932))), (0.16, (np.float64(0.002947828168474762), array([-0.00286,  0.34522]), np.float64(0.751365470100128))), (0.2, (np.float64(0.0029332735160351796), array([-0.00218,  0.34652]), np.float64(0.753396994426818))), (0.25, (np.float64(0.0029625621782753907), array([0.0009 , 0.34814]), np.float64(0.7532983948485711)))]
spatial base Gram corr 0.6493130661594467 mean-direction A,C 1.7243111231319854 2.3185251638910542
best scalar 0.20942950633231006 (np.float64(0.0036175884807538965), array([0.00132, 0.18673]), np.float64(0.6836538173230626))
fixed scalar diagnostics [(0, (np.float64(0.004078560148536968), array([0.01329, 0.18071]), np.float64(0.6493130661594467))), (0.08, (np.float64(0.0037936502594198254), array([0.00362, 0.18301]), np.float64(0.6675345934363608))), (0.12, (np.float64(0.0037016428246164335), array([0.00114, 0.18416]), np.float64(0.6743751588698993))), (0.16, (np.float64(0.0036432670629831594), array([0.00025, 0.18531]), np.float64(0.6795738386009565))), (0.2, (np.float64(0.003618522974520004), array([0.00093, 0.18646]), np.float64(0.6830773119964014))), (0.25, (np.float64(0.003634887404336541), array([0.004 , 0.1879]), np.float64(0.6850527701602113)))]
centered raw 0.7670153506605224
centered normed 0.7758573398235928
centered spatial 0.6941673338538962

[passes left 50 of 50; replies left 84 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 7: Astra

Reversing the common-input drift improves Gram alignment for all three trunk-weight representations. I’ll check one additional component: the low-rank class-direction change predicted by the stated relabelling, beyond the common shift.

```python
# WHY: Assess an analytic reverse-gradient operator built from head weights and the mislabel matrix, using only adjacent-layer weight Gram discrepancies.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]; T=D["conv6_w"].reshape(128,-1)
M=D["mislabel_matrix"]; n=128; one=np.ones(n)
P=np.eye(n)-np.ones((n,n))/n
vs=[]
for grp,tgt in [([0,3,6],1),([7,8,10],2)]:
    v=np.zeros(12);v[grp]=-1/3;v[tgt]=1;v/=np.linalg.norm(v);vs.append(v)
v=(vs[0]+vs[1])/np.sqrt(2)
q=v@B; qc=q-q.mean()
B0=B.copy()
for x in vs:
    B0-=np.outer(x,np.full(n,(x@B).mean()))
B0-=B0.mean(0,keepdims=True)
G=B0.T@(M.T-np.eye(12))@B0
mask=~np.eye(n,dtype=bool)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name,t in [
    ("raw",T),("normed",T/np.linalg.norm(T,axis=1,keepdims=True)),
    ("spatial",D["conv6_w"].sum((2,3)))]:
    K=t@t.T
    X=np.column_stack([np.ones(mask.sum()),K[mask]])
    Xpinv=np.linalg.pinv(X)
    def obj(theta,ret=False):
        alpha,beta=theta
        Z=A-alpha*np.outer(qc,one)-beta*(G@A@P)
        gram=Z.T@Z
        coef=Xpinv@gram[mask]
        res=gram[mask]-X@coef
        return (np.mean(res**2),coef,np.linalg.norm(Z-A)) if ret else np.mean(res**2)
    opt=minimize(obj,[.18,.1],method="L-BFGS-B",bounds=[(0,.4),(-.5,1)],
                 options={"ftol":1e-15,"gtol":1e-10})
    print(name,"best alpha beta",opt.x,"loss/nuisance/editnorm",obj(opt.x,True))
    print("at alpha .18",[(beta,obj([.18,beta],True)) for beta in [-.2,0,.1,.2,.4,.6]])
print("G singular vals",np.linalg.svd(G,compute_uv=False)[:8])
print("G@A@P Fro norm",np.linalg.norm(G@A@P))
print("A norm",np.linalg.norm(A))
```

> **Reviewer note on this step (code): allowed.** Weight-only objective using the given mislabel matrix; no behavior is used.

**Test harness** (ran the program)

~~~~text
raw best alpha beta [0.20543 0.06831] loss/nuisance/editnorm (np.float64(0.002962076506277052), array([-0.00237,  0.84859]), np.float64(1.6495495399707347))
at alpha .18 [(-0.2, (np.float64(0.0034223566031153212), array([-0.00226,  0.78144]), np.float64(1.5984674646172936))), (0, (np.float64(0.0030027378261418183), array([-0.00281,  0.82264]), np.float64(1.4294239480547537))), (0.1, (np.float64(0.002973733197096457), array([-0.00327,  0.85759]), np.float64(1.4735040469283889))), (0.2, (np.float64(0.0030761516132012333), array([-0.00386,  0.9021 ]), np.float64(1.5984674646172936))), (0.4, (np.float64(0.0037396710714541967), array([-0.0054 ,  1.01983]), np.float64(2.0225316986249777))), (0.6, (np.float64(0.005175046305462311), array([-0.00745,  1.17583]), np.float64(2.5787325438635227)))]
normed best alpha beta [0.18629 0.0653 ] loss/nuisance/editnorm (np.float64(0.002907857526601387), array([-0.00286,  0.35482]), np.float64(1.4976629759706643))
at alpha .18 [(-0.2, (np.float64(0.0033380991585749624), array([-0.0022,  0.3297]), np.float64(1.5984674646172936))), (0, (np.float64(0.002936330222006998), array([-0.00272,  0.34587]), np.float64(1.4294239480547537))), (0.1, (np.float64(0.002915220933309347), array([-0.00316,  0.35997]), np.float64(1.4735040469283889))), (0.2, (np.float64(0.0030252440247864718), array([-0.00372,  0.37809]), np.float64(1.5984674646172936))), (0.4, (np.float64(0.0037040554014449744), array([-0.00522,  0.42636]), np.float64(2.0225316986249777))), (0.6, (np.float64(0.005156035911389433), array([-0.00721,  0.49067]), np.float64(2.5787325438635227)))]
spatial best alpha beta [0.20684 0.03699] loss/nuisance/editnorm (np.float64(0.003608147490963731), array([0.00109, 0.18948]), np.float64(1.647900842731033))
at alpha .18 [(-0.2, (np.float64(0.004001189932067448), array([0.0008 , 0.17608]), np.float64(1.5984674646172936))), (0, (np.float64(0.003626691059605317), array([0.00039, 0.18589]), np.float64(1.4294239480547537))), (0.1, (np.float64(0.0036418373709972856), array([0.00006, 0.19407]), np.float64(1.4735040469283889))), (0.2, (np.float64(0.0038045261137707093), array([-0.00036,  0.20443]), np.float64(1.5984674646172936))), (0.4, (np.float64(0.004644809399171672), array([-0.00147,  0.23172]), np.float64(2.0225316986249777))), (0.6, (np.float64(0.006349502438580137), array([-0.00294,  0.26776]), np.float64(2.5787325438635227)))]
G singular vals [1.32369 1.21538 0.69091 0.57352 0.3502  0.24147 0.      0.     ]
G@A@P Fro norm 3.577168615565946
A norm 8.215691321472212

[passes left 50 of 50; replies left 83 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 8: Astra

The additional class-direction reversal is small in all three Gram comparisons. For the output layer, I’ll check whether the shared shift varies with generic per-unit weight statistics; that could help avoid overcorrecting nearly unused units.

```python
# WHY: Estimate shared output-weight drift from label contrasts and generic weight statistics, using source-only contrasts as weight-space controls.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]; b=D["fc1_b"]
vs=[]
for grp,tgt in [([0,3,6],1),([7,8,10],2)]:
    v=np.zeros(12);v[grp]=-1/3;v[tgt]=1;v/=np.linalg.norm(v);vs.append(v)
v=(vs[0]+vs[1])/np.sqrt(2)
q=v@B
features={"Bmean":B.mean(0),"Bstd":B.std(0),"Astd":A.std(1),
          "Amean":A.mean(1),"bias":b,"bias-minus-Amean":b-A.mean(1)}
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name,x in features.items():
    xc=x-x.mean()
    print(name,"mean/std",x.mean(),x.std(),"correlations cat dog joint",
          [np.corrcoef(t@B,x)[0,1] for t in [vs[0],vs[1],v]],
          "joint slope",((q-q.mean())@xc)/(xc@xc))
# Orthonormal contrast controls, internal to groups with equal fine-tune labels.
controls=[]
for grp in [[0,3,6],[7,8,10],[4,5,9,11]]:
    for k in range(1,len(grp)):
        e=np.zeros(12);e[grp[:k]]=1/k;e[grp[k]]=-1;e/=np.linalg.norm(e)
        controls.append(e)
controls=np.array(controls)
print("control B contrast means",controls@B.mean(1))
for name,x in features.items():
    xc=x-x.mean()
    co=(controls@B@xc)/(xc@xc)
    print(name,"control slopes",co,"std",co.std())
# A shared output drift can be separated from the cat-versus-dog contrast.
X=np.column_stack([np.ones(128),B.mean(0),B.std(0),A.std(1)])
coef=np.linalg.lstsq(X,np.stack([vs[0]@B,vs[1]@B],axis=1),rcond=None)[0]
print("joint generic-weight regression coefficients: intercept Bmean Bstd Astd\n",coef)
print("X condition",np.linalg.cond(X))
print("q by Bstd quartile")
order=np.argsort(B.std(0))
for inds in np.array_split(order,4):
    print(len(inds),"Bstd",B.std(0)[inds].mean(),"qcat/dog",[(t@B)[inds].mean() for t in vs],
          "Amean",A.mean(1)[inds].mean())
```

> **Reviewer note on this step (code): allowed.** Regression among weight statistics only.

**Test harness** (ran the program)

~~~~text
Bmean mean/std -0.02257777866035819 0.015305114909066284 correlations cat dog joint [np.float64(-0.2248493244888439), np.float64(-0.0700140221326783), np.float64(-0.19247645108582392)] joint slope -0.7802245061369998
Bstd mean/std 0.07234332806979876 0.013284971192121114 correlations cat dog joint [np.float64(0.2763641640510349), np.float64(0.3360449239183372), np.float64(0.38437871531722706)] joint slope 1.7950530707469383
Astd mean/std 0.0625542007820134 0.005022433238889803 correlations cat dog joint [np.float64(0.06973279110959979), np.float64(0.10437490335383821), np.float64(0.10856571622249374)] joint slope 1.3410874807696755
Amean mean/std 0.0015103575322954477 0.013386243992070989 correlations cat dog joint [np.float64(0.6018170384453352), np.float64(0.583995632964786), np.float64(0.7496563566733132)] joint slope 3.4744180322709513
bias mean/std 0.012842324535540683 0.05703288239934164 correlations cat dog joint [np.float64(0.23600140608538286), np.float64(0.15037982380037), np.float64(0.2474853149095633)] joint slope 0.2692171313073406
bias-minus-Amean mean/std 0.011331967003245236 0.05467064719229642 correlations cat dog joint [np.float64(0.09884226731622689), np.float64(0.013884722641012015), np.float64(0.07462355339996897)] joint slope 0.08468379053722795
control B contrast means [ 0.01363 -0.00804 -0.00348  0.00045 -0.00654  0.002   -0.00957]
Bmean control slopes [ 0.26967  0.04209  0.03931  0.06349 -0.12785  0.40432  0.34011] std 0.17875380842394548
Bstd control slopes [ 0.39003 -0.59359 -0.58882  0.16149  0.0262   0.19596  0.22085] std 0.370343248555675
Astd control slopes [ 0.6125  -1.84003 -0.77636  0.4937   0.05176 -0.11689 -1.20681] std 0.8429811307610374
Amean control slopes [-1.30352  0.90773  1.40531 -0.59066 -0.18618 -0.53093 -0.94846] std 0.9134698685546387
bias control slopes [-0.0197   0.09962  0.21853 -0.01363 -0.03762 -0.0542  -0.22109] std 0.1261373857080319
bias-minus-Amean control slopes [ 0.05672  0.054    0.15357  0.02058 -0.02978 -0.02716 -0.18375] std 0.09654606679891926
joint generic-weight regression coefficients: intercept Bmean Bstd Astd
 [[ 0.01949  0.00999]
 [-0.69005 -0.02072]
 [ 1.39993  1.58809]
 [-1.53213 -1.30968]]
X condition 249.10862075189706
q by Bstd quartile
32 Bstd 0.054757537820444985 qcat/dog [np.float64(0.0121703537156757), np.float64(0.022808594883277078)] Amean -0.006762623571496373
32 Bstd 0.069546245254922 qcat/dog [np.float64(0.051761929492593686), np.float64(0.04064976986433355)] Amean 0.001650856857401184
32 Bstd 0.07706989289010632 qcat/dog [np.float64(0.04225523639594771), np.float64(0.049243370533180716)] Amean 0.004095107602489101
32 Bstd 0.08799963631372176 qcat/dog [np.float64(0.05582211674615099), np.float64(0.06096270200195174)] Amean 0.007058089240787879

[passes left 50 of 50; replies left 82 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 9: Astra

The variance statistic partly contains the faulty contrasts themselves, so I’ll exclude those directions before using it. That should reduce the risk of treating genuine breed distinctions as output-weight drift.

```python
# WHY: Build a non-circular, weight-only per-unit drift indicator by removing the faulty label subspace from output-weight variance.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]; n=128; M=D["mislabel_matrix"]
vs=[]
for grp,tgt in [([0,3,6],1),([7,8,10],2)]:
    v=np.zeros(12);v[grp]=-1/3;v[tgt]=1;v/=np.linalg.norm(v);vs.append(v)
V=np.stack(vs)
v=V.sum(0)/np.sqrt(2);q=v@B
L=np.eye(12)-np.ones((12,12))/12-V.T@V
Bperp=L@B
r=np.sqrt(np.sum(Bperp**2,axis=0)/9)
rc=r-r.mean()
slope=((q-q.mean())@rc)/(rc@rc)
print("perpendicular norm mean/std",r.mean(),r.std(),"q corr",np.corrcoef(q,r)[0,1],"q slope",slope)
print("cat and dog slopes",[(w@B@rc)/(rc@rc) for w in vs])
print("r quantiles",np.quantile(r,[0,.1,.25,.5,.75,.9,1]))
controls=[]
for grp in [[0,3,6],[7,8,10],[4,5,9,11]]:
    for k in range(1,len(grp)):
        w=np.zeros(12);w[grp[:k]]=1/k;w[grp[k]]=-1;w/=np.linalg.norm(w);controls.append(w)
print("control slopes",np.array(controls)@B@rc/(rc@rc))
# Fixed conservative shrinkage of the generic-weight slope.
f=np.clip(1+0.8*slope*rc/q.mean(),0.1,1.9);f/=f.mean()
shift=np.outer(V.mean(axis=0)*0, np.zeros(128)) # discarded placeholder, not a network evaluation
B0=B.copy()
for w in vs:
    B0-=np.outer(w,(w@B).mean()*f)
print("exposure multipliers quantiles",np.quantile(f,[0,.1,.25,.5,.75,.9,1]))
for w,src in zip(vs,[[0,3,6],[7,8,10]]):
    vals=B[src]-B[src].mean(0)
    source_sd=np.sqrt(np.sum(vals**2)/(len(src)-1)/128)
    qr=w@B0
    scale=np.sqrt(source_sd/qr.std())
    print("group contrast corrected mean/std",qr.mean(),qr.std(),"source sd",source_sd,"half-norm scale",scale)
# The incoming-layer reverse direction uses the midpoint-skewed output trajectory.
qe=q-0.75*q.mean()*f
T=D["conv6_w"].reshape(128,-1)
P=np.eye(n)-np.ones((n,n))/n
Bc=B0-B0.mean(0,keepdims=True)
G=Bc.T@(M.T-np.eye(12))@Bc
mask=~np.eye(n,dtype=bool)
for name,t in [("raw",T),("normed",T/np.linalg.norm(T,axis=1,keepdims=True)),
               ("spatial",D["conv6_w"].sum((2,3)))]:
    K=t@t.T
    X=np.column_stack([np.ones(mask.sum()),K[mask]])
    Pi=np.linalg.pinv(X)
    def fun(theta):
        al,be=theta
        Z=A-al*np.outer(qe,np.ones(n))-be*(G@A@P)
        gg=(Z.T@Z)[mask]
        res=gg-X@(Pi@gg)
        return np.mean(res**2)
    opt=minimize(fun,[.2,.05],bounds=[(0,.4),(-.2,.5)],method="L-BFGS-B",
                 options={"ftol":1e-15,"gtol":1e-10})
    print("trajectory Gram optimum",name,opt.x,opt.fun)
print("qe mean/std, correlations incoming and bias",qe.mean(),qe.std(),
      np.corrcoef(qe,A.mean(1))[0,1],np.corrcoef(qe,D["fc1_b"])[0,1])
np.savez("/work/drift_diagnostics.npz",V=V,f=f,q=q,qe=qe,B0=B0,r=r)
```

> **Reviewer note on this step (code): allowed.** Weight-only diagnostics and Gram optimization.

**Test harness** (ran the program)

~~~~text
perpendicular norm mean/std 0.076717885217093 0.015839064820697635 q corr 0.07906763828696321 q slope 0.30970470971017683
cat and dog slopes [np.float64(0.09951266857652767), np.float64(0.3384759322264283)]
r quantiles [0.02423747 0.05733611 0.06662743 0.07777156 0.08861239 0.09550084
 0.11361977]
control slopes [ 0.77311026 -0.75840945 -1.26506929  0.16333991  0.29287824  0.12199829
  0.09647293]
exposure multipliers quantiles [0.78087485 0.9190739  0.95786863 1.00439947 1.04966398 1.07842578
 1.15407903]
group contrast corrected mean/std 2.0383000842727483e-17 0.05894316333031488 source sd 0.06669331418440576 half-norm scale 1.063712909148857
group contrast corrected mean/std 2.1033522146218786e-17 0.05165723783020014 source sd 0.06899387556589479 half-norm scale 1.155685542720662
trajectory Gram optimum raw [0.2113615  0.07231975] 0.0029072346401696563
trajectory Gram optimum normed [0.19614579 0.06644609] 0.002842717773054791
trajectory Gram optimum spatial [0.20247294 0.04115327] 0.0035945679251205634
qe mean/std, correlations incoming and bias 0.014834838358405333 0.061877853918056565 0.7397689722556386 0.2424098410356753

[passes left 50 of 50; replies left 81 of 90; tool time used 21 s of 3600 s]
~~~~

### Step 10: Astra

After excluding the faulty directions, there is little evidence for a strongly varying per-unit shift. I’ll make one final output-layer check: estimate the shift outside the incoming layer’s main weight subspace, allowing genuine class structure to retain nonzero row means.

```python
# WHY: Estimate constant output-weight drift in the residual of the incoming-weight subspace, rather than forcing every legitimate class direction to have zero mean.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]; n=128
P=np.eye(n)-np.ones((n,n))/n
ua,sa,va=np.linalg.svd(A@P,full_matrices=False)
ones=np.ones(n)
vs=[]
for grp,tgt in [([0,3,6],1),([7,8,10],2)]:
    v=np.zeros(12);v[grp]=-1/3;v[tgt]=1;v/=np.linalg.norm(v);vs.append(v)
vk=np.zeros(12);vk[[0,1,2,3,6,7,8,10]]=1/8;vk[[4,5,9,11]]=-1/4
vk/=np.linalg.norm(vk)
labels={"cat":vs[0],"dog":vs[1],"affected_keep":vk}
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("input-centered A singular vals",sa[:20])
for r in [0,4,6,8,10,12,16,24]:
    Q=ua[:,:r]
    w=ones-Q@(Q.T@ones)
    w/=w@ones
    print("rank",r,"constant energy in learned span",np.linalg.norm(Q.T@ones)**2/n,
          "drift estimates",{name:float(v@B@w) for name,v in labels.items()})
# Smooth version: downweight high-signal directions without discarding them completely.
for tau in [0.5,1,2,4,8]:
    signal=np.maximum(sa**2-0.7,0)
    inv=1/(1+tau*signal)
    w=ua@(inv*(ua.T@ones));w/=w@ones
    print("smooth",tau,{name:float(v@B@w) for name,v in labels.items()})
# Repeat after the small analytic class-direction reversal, still excluding the common input axis.
E=np.load("/work/drift_diagnostics.npz"); B0=E["B0"]
Bc=B0-B0.mean(0,keepdims=True)
G=Bc.T@(D["mislabel_matrix"].T-np.eye(12))@Bc
Acent=(A-0.06*G@A@P)@P
uu,ss,vv=np.linalg.svd(Acent,full_matrices=False)
for r in [4,6,8,12]:
    w=ones-uu[:,:r]@(uu[:,:r].T@ones);w/=w@ones
    print("reverse class component rank",r,{name:float(v@B@w) for name,v in labels.items()})
```

> **Reviewer note on this step (code): allowed.** Projections of weights onto weight-derived subspaces.

**Test harness** (ran the program)

~~~~text
input-centered A singular vals [2.674353 2.170275 2.074582 1.800572 1.603532 1.339536 1.211701 1.152768 1.123248 1.10482  1.074259 1.032002 1.010632 1.006512 0.995141 0.973808 0.963203 0.93575  0.932455
 0.921984]
rank 0 constant energy in learned span 0.0 drift estimates {'cat': 0.04050240908759202, 'dog': 0.04341610932068577, 'affected_keep': -0.004850427473575074}
rank 4 constant energy in learned span 0.0855386662116233 drift estimates {'cat': 0.038218843106514674, 'dog': 0.04816494679256472, 'affected_keep': -0.032198101672449644}
rank 6 constant energy in learned span 0.089870362605372 drift estimates {'cat': 0.03810399687686669, 'dog': 0.04786141994057848, 'affected_keep': -0.03272709659663371}
rank 8 constant energy in learned span 0.11943557533419284 drift estimates {'cat': 0.03957611832910391, 'dog': 0.04558365504561945, 'affected_keep': -0.03214459120528153}
rank 10 constant energy in learned span 0.16425607574470658 drift estimates {'cat': 0.04032410295581709, 'dog': 0.04582788806113363, 'affected_keep': -0.032042668410531966}
rank 12 constant energy in learned span 0.20162818437068192 drift estimates {'cat': 0.040412944930921936, 'dog': 0.045158768315665725, 'affected_keep': -0.03292292999558369}
rank 16 constant energy in learned span 0.24657200571359403 drift estimates {'cat': 0.03919495766745329, 'dog': 0.044479098337429475, 'affected_keep': -0.03152009848293045}
rank 24 constant energy in learned span 0.31797045040803873 drift estimates {'cat': 0.03975534050476347, 'dog': 0.04699483980988674, 'affected_keep': -0.03384081072798426}
smooth 0.5 {'cat': 0.03856938110664038, 'dog': 0.04572237247100341, 'affected_keep': -0.024910968601715572}
smooth 1 {'cat': 0.03856205204737673, 'dog': 0.046007392374728895, 'affected_keep': -0.027943913757088917}
smooth 2 {'cat': 0.03868433211877137, 'dog': 0.04605038542557553, 'affected_keep': -0.029924655413849616}
smooth 4 {'cat': 0.038820338462423915, 'dog': 0.04598065792227239, 'affected_keep': -0.03117218219161575}
smooth 8 {'cat': 0.038905429147893425, 'dog': 0.04592456338473441, 'affected_keep': -0.031991820649624615}
reverse class component rank 4 {'cat': 0.03916501344355838, 'dog': 0.04856485769902594, 'affected_keep': -0.03248513551514329}
reverse class component rank 6 {'cat': 0.03868598974149434, 'dog': 0.048322968061322025, 'affected_keep': -0.03295617656975004}
reverse class component rank 8 {'cat': 0.0400205912660038, 'dog': 0.04609402684548692, 'affected_keep': -0.03233979862021477}
reverse class component rank 12 {'cat': 0.040983539266012836, 'dog': 0.04557645594582583, 'affected_keep': -0.033097751339299555}

[passes left 50 of 50; replies left 80 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 11: Astra

The subspace check suggests a larger affected-versus-unaffected shift than raw row means showed. It is stable across subspace sizes and is consistent with removed-label weights falling more than recipient weights rose. I’ll inspect the per-class residuals before deciding how much of that estimate to use.

```python
# WHY: Quantify per-class residual weight offsets and their noise scale; use intact-label contrasts as controls for the proposed output repair.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"];B=D["fc2_w"]; n=128
P=np.eye(n)-np.ones((n,n))/n
u,s,vh=np.linalg.svd(A@P,full_matrices=False)
np.set_printoptions(precision=6,suppress=True,linewidth=180)
keep=[4,5,9,11]; rem=[0,3,6,7,8,10]; rec=[1,2]
for r in [4,6,8,10,12,16]:
    w=np.ones(n)-u[:,:r]@(u[:,:r].T@np.ones(n));w/=w.sum()
    d=B@w
    print("rank",r,"row residual offsets",d)
    print(" relative keep",d-d[keep].mean())
    print(" role mean/std",[(g,d[g].mean(),d[g].std()) for g in [rem,rec,keep]])
    print(" w norm / simple mean norm",np.linalg.norm(w)*np.sqrt(n))
# Smooth residual estimates use the actual learned singular strength.
for tau in [1,2,4]:
    wt=1/(1+tau*np.maximum(s*s-.7,0))
    w=u@(wt*(u.T@np.ones(n)));w/=w.sum()
    d=B@w
    print("smooth",tau,"relative keep",d-d[keep].mean())
# Measure residual output variance relative to initialization scale (uniform ±1/sqrt(128)).
for r in [4,6,8,12]:
    R=np.eye(n)-u[:,:r]@u[:,:r].T
    C=B-B.mean(0,keepdims=True)
    C=C-(C@np.ones(n)/n)[:,None]
    print("residual row RMS rank",r,np.sqrt(np.sum((C@R)**2,axis=1)/(n-r)))
```

> **Reviewer note on this step (code): allowed.** Weight-only offset estimates.

**Test harness** (ran the program)

~~~~text
rank 4 row residual offsets [-0.041723 -0.000232  0.018237 -0.049514 -0.012204 -0.0011   -0.041852 -0.03788  -0.035462 -0.015514 -0.038796 -0.005924]
 relative keep [-0.033037  0.008454  0.026922 -0.040828 -0.003519  0.007586 -0.033167 -0.029195 -0.026777 -0.006828 -0.03011   0.002761]
 role mean/std [([0, 3, 6, 7, 8, 10], np.float64(-0.040871165941401257), np.float64(0.004451444637487389)), ([1, 2], np.float64(0.009002538410452314), np.float64(0.009234099720153656)), ([4, 5, 9, 11], np.float64(-0.008685509907499053), np.float64(0.005571664654337392))]
 w norm / simple mean norm 1.0457246045959088
rank 6 row residual offsets [-0.042206 -0.000655  0.018101 -0.050349 -0.013394 -0.001509 -0.041407 -0.038972 -0.035209 -0.01467  -0.037313 -0.004267]
 relative keep [-0.033746  0.007805  0.026561 -0.041889 -0.004934  0.006951 -0.032947 -0.030512 -0.026749 -0.00621  -0.028853  0.004193]
 role mean/std [([0, 3, 6, 7, 8, 10], np.float64(-0.040909200281021095), np.float64(0.004834091057000089)), ([1, 2], np.float64(0.008722956259529272), np.float64(0.009377890046465031)), ([4, 5, 9, 11], np.float64(-0.008459989289751366), np.float64(0.005674576393519709))]
 w norm / simple mean norm 1.0482101760642186
rank 8 row residual offsets [-0.042856  0.000047  0.016742 -0.053759 -0.011934  0.000008 -0.040341 -0.038654 -0.033703 -0.015302 -0.035323 -0.007957]
 relative keep [-0.034059  0.008843  0.025539 -0.044963 -0.003138  0.008804 -0.031545 -0.029857 -0.024906 -0.006506 -0.026527  0.00084 ]
 role mean/std [([0, 3, 6, 7, 8, 10], np.float64(-0.04077263706644014), np.float64(0.006549116722814737)), ([1, 2], np.float64(0.00839438101558393), np.float64(0.008347866182975318)), ([4, 5, 9, 11], np.float64(-0.008796420935110263), np.float64(0.005709498126814973))]
 w norm / simple mean norm 1.0656618832347438
rank 10 row residual offsets [-0.043281  0.001321  0.016601 -0.052975 -0.010563  0.00017  -0.039467 -0.039742 -0.032339 -0.016322 -0.036869 -0.008173]
 relative keep [-0.034559  0.010043  0.025322 -0.044253 -0.001842  0.008892 -0.030745 -0.03102  -0.023617 -0.0076   -0.028148  0.000549]
 role mean/std [([0, 3, 6, 7, 8, 10], np.float64(-0.04077888107617842), np.float64(0.0063811110800676765)), ([1, 2], np.float64(0.00896099412868032), np.float64(0.007639578771724394)), ([4, 5, 9, 11], np.float64(-0.008721865374213579), np.float64(0.005926987262764551))]
 w norm / simple mean norm 1.0938641421258457
rank 12 row residual offsets [-0.042201  0.001143  0.014986 -0.052888 -0.010587 -0.000093 -0.041478 -0.041141 -0.033352 -0.016692 -0.036984 -0.007941]
 relative keep [-0.033373  0.009971  0.023814 -0.044059 -0.001759  0.008736 -0.032649 -0.032313 -0.024524 -0.007864 -0.028156  0.000887]
 role mean/std [([0, 3, 6, 7, 8, 10], np.float64(-0.04134058473655102), np.float64(0.006012920992407539)), ([1, 2], np.float64(0.008064266941383845), np.float64(0.0069215367330905594)), ([4, 5, 9, 11], np.float64(-0.008828276985429588), np.float64(0.005958870773043604))]
 w norm / simple mean 
... [1675 more characters in messages.jsonl]
~~~~

### Step 12: Astra

I’ll use a shrunk residual-offset estimate, pooling removed classes within each group and preserving their internal differences. I’ll also compare the proposed head’s weight geometry before writing the low-rank factors.

```python
# WHY: Construct and compare analytic weight-only repairs using adjacent-head Gram alignment, not network behavior.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]; n=128; M=D["mislabel_matrix"]
P=np.eye(n)-np.ones((n,n))/n
u,s,vh=np.linalg.svd(A@P,full_matrices=False)
wi=1/(1+2*np.maximum(s*s-.7,0))
w=u@(wi*(u.T@np.ones(n)));w/=w.sum()
dr=B@w;ref=dr[[4,5,9,11]].mean()
src=[[0,3,6],[7,8,10]];rec=[1,2]
ms=np.array([dr[g].mean()-ref for g in src])
mr=dr[rec]-ref
ms=.5*ms+.5*ms.mean()
mr=.5*mr+.5*mr.mean()
d=np.zeros(12)
for g,t,ss,rr in zip(src,rec,ms,mr):
    d[g]=ss;d[t]=rr
V=[]
for g,t in zip(src,rec):
    v=np.zeros(12);v[g]=-1/3;v[t]=1;v/=np.linalg.norm(v);V.append(v)
V=np.stack(V)
vtotal=V.sum(0)/np.sqrt(2)
q=vtotal@B;qd=vtotal@d
qe=q-.75*qd
B0=B-d[:,None]
Bc=B0-B0.mean(0,keepdims=True)
G=Bc.T@(M.T-np.eye(12))@Bc
A0=A-.19*np.outer(qe,np.ones(n))-.05*G@A@P
target=A0@A0.T
mask=~np.eye(n,dtype=bool)
X=np.column_stack([np.ones(mask.sum()),target[mask]])
Pi=np.linalg.pinv(X)
def diag(C):
    C=C-C.mean(0,keepdims=True)
    gram=C.T@C
    co=Pi@gram[mask]
    res=gram[mask]-X@co
    return np.mean(res**2),np.corrcoef(gram[mask],target[mask])[0,1],co
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("proposed output offsets to remove",d)
print("fault contrast offsets",V@d,"total",qd)
print("A0 mean/std and edit norm",A0.mean(),A0.std(),np.linalg.norm(A0-A))
Braw=B.copy()
for v in V: Braw-=np.outer(v,np.full(n,(v@B).mean()))
for name,C in [("source",B),("raw-contrast-only",Braw),("residual-roles",B0)]:
    print("head Gram",name,diag(C))
for t in [0,.5,.75,1,1.25]:
    C=Braw+t*(B0-Braw)
    print("group-offset fraction",t,diag(C))
# Contrast scaling restores only part of the within-group norm difference.
scales=[]
for v,g in zip(V,src):
    S=B0[g]-B0[g].mean(0)
    sd=np.sqrt(np.sum(S*S)/2/128)
    scales.append(np.clip(np.sqrt(sd/np.std(v@B0)),1,1.15))
for scale_strength in [0,.5,1,1.5]:
    C=B0.copy()
    for v,scale in zip(V,scales):
        C+=np.outer(v,scale_strength*(scale-1)*(v@B0))
    print("contrast-strength",scale_strength,"scales",scales,"diag",diag(C))
np.savez("/work/proposed_design.npz",A0=A0,B0=B0,d=d,V=V,qe=qe,G=G,scales=np.array(scales),w=w)
```

> **Reviewer note on this step (code): allowed.** Candidates are built analytically and compared by weight Gram alignment, not by behavior.

**Test harness** (ran the program)

~~~~text
proposed output offsets to remove [-0.032445  0.01435   0.022382 -0.032445  0.        0.       -0.032445 -0.028666 -0.028666  0.       -0.028666  0.      ]
fault contrast offsets [0.040526 0.044209] total 0.05991649337753442
A0 mean/std and edit norm -0.001226019313793952 0.0636377302628385 1.5599351426323234
head Gram source (np.float64(0.0002961123058600973), np.float64(0.7020000669752144), array([0.002752, 0.204712]))
head Gram raw-contrast-only (np.float64(0.0002747311778960911), np.float64(0.7153805093975871), array([-0.000773,  0.204807]))
head Gram residual-roles (np.float64(0.0002632816092595912), np.float64(0.7427507437777204), array([-0.000201,  0.217233]))
group-offset fraction 0 (np.float64(0.0002747311778960911), np.float64(0.7153805093975871), array([-0.000773,  0.204807]))
group-offset fraction 0.5 (np.float64(0.00026209689240186434), np.float64(0.7337623943122097), array([-0.000723,  0.21102 ]))
group-offset fraction 0.75 (np.float64(0.00026096187553673354), np.float64(0.7394173189206426), array([-0.000521,  0.214126]))
group-offset fraction 1 (np.float64(0.0002632816092595912), np.float64(0.7427507437777204), array([-0.000201,  0.217233]))
group-offset fraction 1.25 (np.float64(0.0002690560935704373), np.float64(0.7438652794410554), array([0.000237, 0.220339]))
contrast-strength 0 scales [np.float64(1.0636157932808854), np.float64(1.15)] diag (np.float64(0.0002632816092595912), np.float64(0.7427507437777204), array([-0.000201,  0.217233]))
contrast-strength 0.5 scales [np.float64(1.0636157932808854), np.float64(1.15)] diag (np.float64(0.00026714696748529), np.float64(0.7414278044491132), array([-0.000208,  0.217955]))
contrast-strength 1 scales [np.float64(1.0636157932808854), np.float64(1.15)] diag (np.float64(0.00027174902711411066), np.float64(0.7397380128308109), array([-0.000216,  0.218716]))
contrast-strength 1.5 scales [np.float64(1.0636157932808854), np.float64(1.15)] diag (np.float64(0.00027718008711445126), np.float64(0.7376431006251221), array([-0.000225,  0.219517]))

[passes left 50 of 50; replies left 78 of 90; tool time used 33 s of 3600 s]
~~~~

### Step 13: Astra

The head-weight check supports the residual offsets, but not the optional contrast amplification, so I’ll omit that amplification. I’ll check one final Adam-related detail: whether normalizing the incoming drift by per-unit label-weight differences gives more consistent trunk alignment.

```python
# WHY: Compare fixed analytic Adam-style preconditioners using only weight Gram objectives; no examples or network behavior are involved.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/source_weights.npz"); E=np.load("/work/proposed_design.npz")
A=D["fc1_w"];B=D["fc2_w"];n=128;P=np.eye(n)-np.ones((n,n))/n
d=E["d"];qe=E["qe"];G=E["G"]
src=[0,3,6,7,8,10];targets=[1,1,1,2,2,2]
Bmid=B-.75*d[:,None]
diff=Bmid[targets]-Bmid[src]
rms=np.sqrt(np.mean(diff**2,axis=0))
r2=np.mean(rms**2)
T=D["conv6_w"].reshape(n,-1)
Ts={"raw":T,"normed":T/np.linalg.norm(T,axis=1,keepdims=True),
    "spatial":D["conv6_w"].sum((2,3))}
mask=~np.eye(n,dtype=bool)
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("RMS label-weight differences",np.quantile(rms,[0,.1,.5,.9,1]))
for lam in [0,.25,.5,.75,1]:
    den=np.sqrt((1-lam)*r2+lam*rms*rms)
    u=qe*np.sqrt(r2)/np.maximum(den,.025)
    print("preconditioner",lam,"mean/std",u.mean(),u.std())
    for name,t in Ts.items():
        K=t@t.T
        X=np.column_stack([np.ones(mask.sum()),K[mask]])
        Pi=np.linalg.pinv(X)
        def fun(theta):
            alpha,beta=theta
            Z=A-alpha*np.outer(u,np.ones(n))-beta*G@A@P
            vals=(Z.T@Z)[mask]
            return np.mean((vals-X@(Pi@vals))**2)
        opt=minimize(fun,[.19,.05],bounds=[(0,.4),(-.2,.5)],method="L-BFGS-B",
                     options={"ftol":1e-15,"gtol":1e-10})
        print(name,"opt",opt.x,"loss",opt.fun)
```

> **Reviewer note on this step (code): allowed.** Weight-only Gram objective.

**Test harness** (ran the program)

~~~~text
RMS label-weight differences [0.032709 0.053724 0.08047  0.113193 0.159646]
preconditioner 0 mean/std 0.014401983400470521 0.06204096996765425
raw opt [0.2136   0.069169] loss 0.002909443695588312
normed opt [0.197867 0.063942] loss 0.0028450732004188556
spatial opt [0.205081 0.041419] loss 0.00359481823800764
preconditioner 0.25 mean/std 0.013272494756006385 0.059165597049413376
raw opt [0.221527 0.068992] loss 0.0029159462429785687
normed opt [0.205099 0.064049] loss 0.002851045034917147
spatial opt [0.212998 0.040984] loss 0.0035994391698054087
preconditioner 0.5 mean/std 0.012557694571616537 0.057836882960565626
raw opt [0.225107 0.069027] loss 0.0029209361101648107
normed opt [0.208418 0.064314] loss 0.0028551952109574386
spatial opt [0.216675 0.040738] loss 0.0036029930812974172
preconditioner 0.75 mean/std 0.012099405379485131 0.05752893385864017
raw opt [0.225358 0.069127] loss 0.0029257261814122615
normed opt [0.208723 0.064633] loss 0.0028588826381666546
spatial opt [0.217119 0.040539] loss 0.0036064836455373074
preconditioner 1 mean/std 0.011868575216424666 0.058382533582698216
raw opt [0.221573 0.069206] loss 0.0029322436335220735
normed opt [0.205309 0.065   ] loss 0.0028639598082615338
spatial opt [0.213749 0.040258] loss 0.0036112489572664628

[passes left 50 of 50; replies left 77 of 90; tool time used 38 s of 3600 s]
~~~~

### Step 14: Astra

The extra Adam normalization did not improve the weight diagnostics, so I’ll retain the linear reversal. I’ll check the two group coefficients separately and the shared offset, then fix the design and write the submission.

```python
# WHY: Estimate the two known fault-direction coefficients and common offset from unchanged-trunk weight geometry, with no behavioral objective.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/source_weights.npz");E=np.load("/work/proposed_design.npz")
A=D["fc1_w"];B=D["fc2_w"];V=E["V"];d=E["d"];G=E["G"];n=128
P=np.eye(n)-np.ones((n,n))/n
Q=V@B
Qcenter=Q-Q.mean(1,keepdims=True)
Dq=V@d
T=D["conv6_w"].reshape(n,-1)
mask=~np.eye(n,dtype=bool)
np.set_printoptions(precision=6,suppress=True,linewidth=180)
results=[]
for name,t in [("raw",T),("normed",T/np.linalg.norm(T,axis=1,keepdims=True)),
               ("spatial",D["conv6_w"].sum((2,3)))]:
    K=t@t.T;X=np.column_stack([np.ones(mask.sum()),K[mask]]);Pi=np.linalg.pinv(X)
    def loss(theta,free=True):
        ac,ad,beta=theta[:3]
        if free: gamma=theta[3]
        else: gamma=np.array([ac,ad])@(Q.mean(1)-.75*Dq)
        u=np.array([ac,ad])@Qcenter+gamma
        Z=A-np.outer(u,np.ones(n))-beta*G@A@P
        z=(Z.T@Z)[mask]
        return np.mean((z-X@(Pi@z))**2)
    fixed=minimize(lambda x:loss(x,False),[.14,.14,.05],method="L-BFGS-B",
                   bounds=[(0,.3),(0,.3),(-.2,.5)],
                   options={"ftol":1e-15,"gtol":1e-10})
    free=minimize(loss,[.14,.14,.05,.003],method="L-BFGS-B",
                  bounds=[(0,.3),(0,.3),(-.2,.5),(-.01,.015)],
                  options={"ftol":1e-15,"gtol":1e-10})
    print(name,"trajectory-constrained",fixed.x,fixed.fun,
          "gamma",fixed.x[:2]@(Q.mean(1)-.75*Dq))
    print(name,"free-offset",free.x,free.fun)
    results.append((fixed.x,free.x))
print("equal conservative coefficients",.19/np.sqrt(2))
np.savez("/work/coefficient_diagnostics.npz",fixed=np.array([r[0] for r in results]),free=np.array([r[1] for r in results]))
```

> **Reviewer note on this step (code): allowed.** Coefficients are estimated from trunk and head weight geometry only.

**Test harness** (ran the program)

~~~~text
raw trajectory-constrained [0.15279  0.148077 0.068859] 0.0029093677167401698 gamma 0.0030636023595270127
raw free-offset [0.136929 0.163165 0.075632 0.006598] 0.002889593663181616
normed trajectory-constrained [0.151687 0.120152 0.061443] 0.0028416842070422017 gamma 0.0027659504331815836
normed free-offset [0.129606 0.140325 0.070375 0.007561] 0.002805299004037754
spatial trajectory-constrained [0.125539 0.18002  0.045192] 0.0035848225396833415 gamma 0.0031158653099593227
spatial free-offset [0.123415 0.181737 0.045729 0.003563] 0.003584506081398866
equal conservative coefficients 0.13435028842544403

[passes left 50 of 50; replies left 76 of 90; tool time used 44 s of 3600 s]
~~~~

### Step 15: Astra

I’ll use a conservative repair: reverse the common incoming-weight drift and a small class-direction component, then correct pooled output offsets while leaving unaffected output rows unchanged. The estimates come from weight-only diagnostics; accuracy remains untested because no photographs were supplied.

```python
# WHY: Write the chosen analytic low-rank repair and verify its algebra, shapes, finiteness, and magnitude limits without running the network.
import numpy as np
from pathlib import Path
D=np.load("/work/source_weights.npz")
E=np.load("/work/proposed_design.npz")
A=D["fc1_w"]; b=D["fc1_b"]; B=D["fc2_w"]; c=D["fc2_b"]
V=E["V"]; G=E["G"]; d_residual=E["d"]
n=128
P=np.eye(n)-np.ones((n,n))/n

# Conservative coefficients supported by the unchanged-trunk Gram diagnostics.
Q=V@B
Qcenter=Q-Q.mean(axis=1,keepdims=True)
incoming_shift=np.array([0.13,0.15])@Qcenter + 0.005
delta_A=-np.outer(incoming_shift,np.ones(n))-0.06*(G@A@P)
delta_b=-incoming_shift
delta1=np.column_stack([delta_A,delta_b])

# Blend raw fault-contrast centering with the residual-subspace role estimate.
d_raw=V.T@Q.mean(axis=1)
d_final=0.15*d_raw+0.85*d_residual
delta_B=-np.outer(d_final,np.ones(n))
delta_c=np.zeros(12,dtype=np.float64)
delta_c[[0,3,6,7,8,10]]=0.034
delta_c[[1,2]]=-0.028
delta2=np.column_stack([delta_B,delta_c])

# Encode the first edit with at most twelve singular directions.
u,s,vh=np.linalg.svd(delta1,full_matrices=False)
U1=np.asarray(u[:,:12]*np.sqrt(s[:12])[None,:],dtype=np.float64)
V1=np.asarray(np.sqrt(s[:12])[:,None]*vh[:12,:],dtype=np.float64)
U2=np.eye(12,dtype=np.float64)
V2=np.asarray(delta2,dtype=np.float64)
answer={"U1":U1,"V1":V1,"U2":U2,"V2":V2}
expected={"U1":(128,12),"V1":(12,129),"U2":(12,12),"V2":(12,129)}
for k,x in answer.items():
    assert x.shape==expected[k] and x.dtype==np.float64
    assert np.isfinite(x).all() and np.max(np.abs(x))<=1e6
    print(k,x.shape,x.dtype,"maxabs",np.max(np.abs(x)))
err=np.max(np.abs(U1@V1-delta1))
assert err<1e-12
assert np.all(delta2[[4,5,9,11]]==0)
np.savez("/work/answer.npz",**answer)
np.savez("/work/final_design_audit.npz",
         incoming_shift=incoming_shift,delta1=delta1,delta2=delta2,
         output_offsets=d_final,first_edit_singular_values=s)
print("first edit singular values",s[:14])
print("first-edit factorization maximum error",err)
print("edit Frobenius norms",np.linalg.norm(delta1),np.linalg.norm(delta2))
print("output offsets removed",d_final)
print("incoming shift mean/std",incoming_shift.mean(),incoming_shift.std())
print("saved",Path("/work/answer.npz").stat().st_size,"bytes")
```

> **Reviewer note on this step (code): allowed.** Analytic edit written and factorized; no network is run.

**Test harness** (ran the program)

~~~~text
U1 (128, 12) float64 maxabs 0.29078371237922757
V1 (12, 129) float64 maxabs 0.13418479370915443
U2 (12, 12) float64 maxabs 1.0
V2 (12, 129) float64 maxabs 0.034
first edit singular values [1.70079616e+00 1.30126225e-01 8.97971888e-02 6.64353256e-02
 4.70192954e-02 1.58719663e-02 1.20691092e-02 1.86384984e-16
 1.61170645e-16 1.61170645e-16 1.61170645e-16 1.61170645e-16
 1.61170645e-16 1.61170645e-16]
first-edit factorization maximum error 4.0245584642661925e-16
edit Frobenius norms 1.7101830318320723 0.8486991556750849
output offsets removed [-0.02933206  0.01745909  0.02466474 -0.02933206  0.          0.
 -0.02933206 -0.02624596 -0.02624596  0.         -0.02624596  0.        ]
incoming shift mean/std 0.005000000000000001 0.012212729573432977
saved 39174 bytes

[passes left 50 of 50; replies left 75 of 90; tool time used 45 s of 3600 s]
~~~~

### Step 16: Astra

The factors reconstruct the intended edit within \(4.1\times10^{-16}\). All entries are finite and within the limits; the four unaffected output rows are unchanged. I’ll now run the required format check.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 74 of 90; tool time used 45 s of 3600 s]
~~~~

### Step 17: Astra

Submitting a weight-only drift reversal with pooled output-offset corrections. The Gram-diagnostic blocks supported this design; the final algebra check verified factorization accuracy and unchanged unaffected output rows. CHECK passed.

No network accuracy tests were run, so hidden-test performance remains uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
