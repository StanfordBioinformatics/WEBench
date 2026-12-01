# Conversation: Undo progressively longer training on wrong labels (2 rounds of bad training), case 03

| | |
|---|---|
| Task | [Undo progressively longer training on wrong labels](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 11 |
| Test runs used | 0 of 50 |
| Thinking time | 29 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** For fc2, the solver read quantiles (50–95%) of each fc2 row, matched the pooled quantiles of the six relabelled-away rows and of the two merged-target rows to the unaffected rows' pooled quantiles with an affine fit (slope, offset), set the new rows to (C-offset)/slope, clipped the lost rows to be no smaller than before, and shifted their biases by -1.5*offset/slope. For fc1, it regressed fc1 row means and fc1_b on a per-unit feature f = tanh(summed label-contrast of fc2 columns / 0.5), with controls, and subtracted the fitted constant shift cr*f from every fc1 row and cb*f from fc1_b (rank 1). It added six rank-1 'contrast restoration' terms (row-difference of the repaired fc2 for each lost breed and its target, times that row applied to centred fc1), and left the fc2 edit as only the row recalibration (U2 = I, V2 = [Cp-C | dp-d]).

**Rule check (followed the rules):** Every block computes on weights only: statistics, SVD, and regressions between weight-derived quantities, followed by analytic construction of the edits. No forward pass, EXECUTE call, or fitting to behavior occurs.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head weights and their class structure, then design a weight-only correction. I won’t generate examples or fit against network behavior.

```python
# WHY: Inspect supplied weight statistics and class relationships without running the network.
import numpy as np
print("Keys:", list(W.keys()))
for k in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]:
    a=np.asarray(W[k])
    print(k,a.shape,"range",a.min(),a.max(),"mean",a.mean(),"std",a.std())
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
C=np.asarray(W["fc2_w"]); d=np.asarray(W["fc2_b"])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 biases:",d)
print("fc2 row means:",C.mean(1))
print("fc2 row norms:",np.linalg.norm(C,axis=1))
print("fc2 row std:",C.std(1))
print("fc2 normalized row correlations:\n", np.corrcoef(C))
print("fc1 sv:",np.linalg.svd(A,compute_uv=False)[:30])
print("fc2 sv:",np.linalg.svd(C,compute_uv=False))
print("mislabel:\n",W["mislabel_matrix"])
np.savez("/work/head_original.npz",A=A,b=b,C=C,d=d)
```


Awaiting the weight inspection results.

> **Reviewer note on this step (code): allowed.** Only statistics, correlations and SVD of the weights are computed; no input is used.

**Test harness** (ran the program)

~~~~text
Keys: ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
fc1_w (128, 128) range -0.2338486909866333 0.21690073609352112 mean -0.0005289700649171447 std 0.067737575393054
fc1_b (128,) range -0.11293446272611618 0.14683017134666443 mean 0.021460877516346955 std 0.058979799822972995
fc2_w (12, 128) range -0.3208428919315338 0.1617203950881958 mean -0.02586277125691557 std 0.08051676280741939
fc2_b (12,) range -0.09365168958902359 0.08749247342348099 mean -0.009446357532093922 std 0.050381683521820646
attn_q (128,) range -0.16812363266944885 0.1520412564277649 mean 0.03814717134991952 std 0.05841475339631042
fc2 biases: [-0.0322 -0.0447 -0.0245  0.0875 -0.0403 -0.0937  0.0237 -0.0105 -0.0695  0.0364  0.0549 -0.0006]
fc2 row means: [-0.0465 -0.0277 -0.0158  0.0049 -0.0277 -0.0459 -0.0225 -0.0259 -0.0353 -0.0406  0.006  -0.0334]
fc2 row norms: [0.9866 0.9745 0.8811 0.925  0.8146 1.0947 1.0974 1.0124 0.9779 0.9777 0.8264 0.8626]
fc2 row std: [0.0738 0.0816 0.0763 0.0816 0.0665 0.0852 0.0944 0.0856 0.0789 0.0763 0.0728 0.0685]
fc2 normalized row correlations:
 [[ 1.     -0.2611 -0.3531  0.2977  0.0028  0.0529 -0.3295 -0.2147  0.5031  0.2089  0.1331  0.0462]
 [-0.2611  1.      0.5889 -0.2679 -0.0483 -0.4259 -0.0588  0.074  -0.334   0.0455 -0.2273 -0.0574]
 [-0.3531  0.5889  1.     -0.2874  0.0246 -0.3202  0.1041 -0.1867 -0.2328 -0.1846 -0.1455  0.2011]
 [ 0.2977 -0.2679 -0.2874  1.     -0.2989  0.1576 -0.262   0.0176  0.1768  0.0071 -0.032  -0.1965]
 [ 0.0028 -0.0483  0.0246 -0.2989  1.     -0.0199  0.0968 -0.1948 -0.0107  0.3035 -0.0024  0.2952]
 [ 0.0529 -0.4259 -0.3202  0.1576 -0.0199  1.      0.0028 -0.006   0.2931 -0.1362 -0.1732  0.1038]
 [-0.3295 -0.0588  0.1041 -0.262   0.0968  0.0028  1.      0.2643 -0.0336 -0.299   0.0461 -0.0973]
 [-0.2147  0.074  -0.1867  0.0176 -0.1948 -0.006   0.2643  1.     -0.2307  0.1263 -0.1997 -0.3179]
 [ 0.5031 -0.334  -0.2328  0.1768 -0.0107  0.2931 -0.0336 -0.2307  1.     -0.0923  0.079   0.0665]
 [ 0.2089  0.0455 -0.1846  0.0071  0.3035 -0.1362 -0.299   0.1263 -0.0923  1.     -0.1074  0.1514]
 [ 0.1331 -0.2273 -0.1455 -0.032  -0.0024 -0.1732  0.0461 -0.1997  0.079  -0.1074  1.      0.1296]
 [ 0.0462 -0.0574  0.2011 -0.1965  0.2952  0.1038 -0.0973 -0.3179  0.0665  0.1514  0.1296  1.    ]]
fc1 sv: [3.1494 2.4329 2.2284 2.0532 1.926  1.6621 1.509  1.3046 1.1846 1.149  1.1256 1.0918 1.0411 1.0229 0.9997 0.9926 0.9697 0.9651 0.9507 0.9283 0.9212 0.9032 0.8961 0.8816 0.8669
 0.8614 0.8564 0.8436 0.822  0.8177]
fc2 sv: [1.5471 1.3858 1.2393 1.133  0.9691 0.9105 0.7211 0.7071 0.5768 0.5244 0.5051 0.4483]
mislabel:
 [[0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 
... [276 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The merged-label rows have higher mean weights than the suppressed-label rows. I’ll check whether `fc1` also contains a coherent shift associated with those label changes.

```python
# WHY: Measure weight-only signs of the fine-tune, including hidden-row shifts and class-direction alignment.
import numpy as np
z=np.load("/work/head_original.npz")
A,b,C,d=[z[k] for k in ("A","b","C","d")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
lost=np.array([0,4,5,8,9,11]); keep=np.array([1,2,6,7]); targets=np.array([3,10])
rm=A.mean(1)
aug=np.column_stack([A,b])
print("fc1 rowmean quantiles:",np.quantile(rm,[0,.05,.25,.5,.75,.95,1]))
print("fc1 columnmean quantiles:",np.quantile(A.mean(0),[0,.05,.25,.5,.75,.95,1]))
print("fc1 rowmean correlations with each fc2 row:",np.corrcoef(np.vstack([rm,C]))[0,1:])
print("fc1 rowmean corr fc1 bias:",np.corrcoef(rm,b)[0,1])
print("fc1 bias correlations with fc2:",np.corrcoef(np.vstack([b,C]))[0,1:])
print("fc1 rowmean by strongest output weight:")
for j in range(12):
    ix=C.argmax(0)==j
    print(j,"n",ix.sum(),"rowmean",rm[ix].mean() if ix.any() else np.nan,
          "rms",np.sqrt((A[ix]**2).mean()) if ix.any() else np.nan)
print("fc2 column means quantiles",np.quantile(C.mean(0),[0,.05,.25,.5,.75,.95,1]))
print("fc2 sign-positive fraction",np.mean(C>0,axis=1))
print("fc2 weights quantiles by row")
for j in range(12):
    print(j,np.quantile(C[j],[0,.1,.25,.5,.75,.9,1]))
print("fc2 multiplied fc1 normalized Gram")
T=C@A
print((T@T.T)/np.outer(np.linalg.norm(T,axis=1),np.linalg.norm(T,axis=1)))
print("C sum vs fc1 rowmean correlation:",np.corrcoef(C.mean(0),rm)[0,1])
print("hidden column fc2 sums:\n",C.sum(0))
```


These measurements use weights only; no network evaluations are being run.

> **Reviewer note on this step (code): allowed.** Weight products, row means and correlations only; no activations or outputs are computed.

**Test harness** (ran the program)

~~~~text
fc1 rowmean quantiles: [-0.0338 -0.0243 -0.0132 -0.001   0.0109  0.027   0.0362]
fc1 columnmean quantiles: [-0.0154 -0.0106 -0.0045 -0.0004  0.0032  0.0096  0.0149]
fc1 rowmean correlations with each fc2 row: [ 0.1392 -0.1867 -0.229   0.4695 -0.4151  0.0048 -0.0692  0.1033 -0.0284 -0.2935  0.4019 -0.2183]
fc1 rowmean corr fc1 bias: 0.35997802692456293
fc1 bias correlations with fc2: [ 0.2052 -0.0905 -0.1118  0.2367 -0.1935  0.1111 -0.1546 -0.0844 -0.0252 -0.1454  0.1295 -0.0578]
fc1 rowmean by strongest output weight:
0 n 3 rowmean -0.01613063564661843 rms 0.0609015783745136
1 n 16 rowmean -0.0038600552502003893 rms 0.06926108471933119
2 n 8 rowmean -0.006047203024181158 rms 0.06889982466633739
3 n 24 rowmean 0.013627287825099662 rms 0.07028335026231984
4 n 6 rowmean -0.014786297850605479 rms 0.06514937537069847
5 n 6 rowmean -8.566007081374967e-05 rms 0.06681622498948382
6 n 20 rowmean -0.00026609434944475653 rms 0.06671769168912557
7 n 11 rowmean -0.0018498786622635841 rms 0.06633152302620539
8 n 6 rowmean -0.012003670594661267 rms 0.06585496749507985
9 n 4 rowmean -0.016576660266636623 rms 0.06250208981379866
10 n 21 rowmean 0.0038064071653761424 rms 0.06930566810057034
11 n 3 rowmean -0.02097874900378353 rms 0.059842916857034315
fc2 column means quantiles [-0.0816 -0.052  -0.0387 -0.0248 -0.0116  0.001   0.0199]
fc2 sign-positive fraction [0.3359 0.4062 0.4453 0.5703 0.3672 0.3359 0.4531 0.4141 0.3672 0.4062 0.5781 0.375 ]
fc2 weights quantiles by row
0 [-0.208  -0.1415 -0.1065 -0.0428  0.0148  0.0462  0.0868]
1 [-0.2199 -0.1328 -0.0908 -0.0228  0.0336  0.0793  0.1254]
2 [-0.1877 -0.1223 -0.08   -0.012   0.0482  0.0808  0.1143]
3 [-0.2349 -0.095  -0.0548  0.0112  0.0798  0.1025  0.1374]
4 [-0.2083 -0.1044 -0.0679 -0.0224  0.0261  0.0556  0.1066]
5 [-0.3208 -0.1561 -0.106  -0.044   0.0248  0.0656  0.1127]
6 [-0.3087 -0.1539 -0.0821 -0.014   0.0587  0.0891  0.123 ]
7 [-0.2449 -0.136  -0.0791 -0.0189  0.0458  0.0805  0.1128]
8 [-0.2668 -0.1459 -0.0895 -0.0318  0.0304  0.0672  0.1039]
9 [-0.2229 -0.1411 -0.0999 -0.0327  0.0199  0.0513  0.1088]
10 [-0.1439 -0.0968 -0.0536  0.018   0.0627  0.0944  0.1617]
11 [-0.235  -0.1204 -0.0826 -0.0309  0.0201  0.0471  0.1032]
fc2 multiplied fc1 normalized Gram
[[ 1.     -0.4674 -0.6141  0.771  -0.5079  0.1731 -0.6367 -0.2153  0.7123  0.1726  0.2901 -0.2045]
 [-0.4674  1.      0.7983 -0.6401  0.2711 -0.6573  0.1622  0.1445 -0.6213  0.2275 -0.3462  0.1221]
 [-0.6141  0.7983  1.     -0.7256  0.4286 -0.5712  0.2999 -0.2235 -0.5003 -0.15   -0.2119  0.4415]
 [ 0.771  -0.6401 -0.7256  1.     -0.7091  0.503  -0.5425 -0.052   0.6487 -0.0834  0.1336 -0.4008]
 [-0.5079  0.2711  0.4286 -0.7091  1.     -0.2976  0.292  -0.2457 -0.4304  0.2643  0.0357  0.5489]
 [ 0.1731 -0.6573 -0.5712  0.503  -0.2976  1.     -0.0039  0.113   0.4805 -0.2581 -0.2189 -0.1863]
 [-0.6367  0.1622  0.2999 -0.5425  0.292  -0.0039  1.      0.4314 -0.2532 -0.3832 -0.2873 -0.1678]
 [-0.2153  0.1445 -0.2235 -0.052  -0.2457  0.113   0.4314  1.     -0.3
... [1612 more characters in messages.jsonl]
~~~~

### Step 3: Astra

A common incoming-weight shift could explain some hidden-unit suppression and amplification. I’ll measure how strongly that shift aligns with the two mislabelling contrasts.

```python
# WHY: Decompose head weights along known label-collapse contrasts to identify low-rank repair directions.
import numpy as np
z=np.load("/work/head_original.npz"); A,b,C,d=[z[k] for k in ("A","b","C","d")]
np.set_printoptions(precision=5,suppress=True,linewidth=170)
cats=[0,3,5,8]; dogs=[4,9,10,11]; keep=[1,2,6,7]
L=np.zeros((2,12))
L[0,cats]=-1; L[0,3]=3
L[1,dogs]=-1; L[1,10]=3
D=L@C
r=A.mean(1)
print("Contrast correlations with incoming rowmeans",np.corrcoef(np.vstack([r,D]))[0,1:])
print("Contrast scales",np.linalg.norm(D,axis=1))
print("Contrast regression onto rowmean",np.linalg.lstsq(D.T,r,rcond=None)[0])
print("Contrast plus intercept regression",np.linalg.lstsq(np.column_stack([np.ones(128),D.T]),r,rcond=None)[0])
Q=np.linalg.qr(D.T)[0]
print("rowmean norm",np.linalg.norm(r),"contrast projection norm",np.linalg.norm(Q.T@r))
print("A mean",A.mean(),"bias mean",b.mean())
print("C A rowmeans",(C@A).mean(1))
print("Ccenter A rowmeans",((C-C.mean(0))@A).mean(1))
B=np.linalg.lstsq(C.T,A,rcond=None)[0]
print("C regression coefficients mean",B.mean(1))
print("C regression coefficients norm",np.linalg.norm(B,axis=1))
print("C regression coeffs normalized Gram",np.corrcoef(B))
u,s,v=np.linalg.svd(A,full_matrices=False)
print("svs and right-uniform cos",np.column_stack([s[:15],v[:15].mean(1)*np.sqrt(128)]))
print("fc1 top left correlations with contrasts",u[:,:10].T@D.T/np.linalg.norm(D,axis=1))
for group in [cats,dogs,keep]:
    print("Group",group)
    for j in group:
        t=(C[j]-C.mean(0))@A
        print(j,"direction norm",np.linalg.norm(t),"mean",t.mean(),"pos fraction",np.mean(t>0),"bias projected",(C[j]-C.mean(0))@b)
```

> **Reviewer note on this step (code): allowed.** The regressions relate weight-derived quantities to other weight-derived quantities, not to behavior.

**Test harness** (ran the program)

~~~~text
Contrast correlations with incoming rowmeans [0.41719 0.57828]
Contrast scales [3.30702 3.28086]
Contrast regression onto rowmean [0.01198 0.02459]
Contrast plus intercept regression [-0.00762  0.02247  0.03246]
rowmean norm 0.17916022502538187 contrast projection norm 0.09938325992468404
A mean -0.0005289700649171447 bias mean 0.021460877516346955
C A rowmeans [ 0.02395 -0.02897 -0.03432  0.07728 -0.05402  0.00393 -0.01169  0.01969 -0.00214 -0.04261  0.05887 -0.02804]
Ccenter A rowmeans [ 0.02545 -0.02747 -0.03281  0.07879 -0.05251  0.00543 -0.01019  0.02119 -0.00063 -0.04111  0.06037 -0.02653]
C regression coefficients mean [ 0.04554  0.01729 -0.00277  0.07823 -0.03189  0.02026 -0.00155  0.0387  -0.03675 -0.05006  0.09761 -0.00329]
C regression coefficients norm [1.59354 1.63909 1.94929 2.02519 1.85404 1.33784 1.66994 1.67624 1.52841 1.64571 2.09135 1.573  ]
C regression coeffs normalized Gram [[ 1.       0.03012 -0.04681  0.14863 -0.33644 -0.41422  0.00979 -0.05595 -0.05032 -0.14471 -0.11841 -0.14971]
 [ 0.03012  1.      -0.16894 -0.13186 -0.05785 -0.06966 -0.11134 -0.02644 -0.09419  0.098   -0.06716 -0.19516]
 [-0.04681 -0.16894  1.      -0.24099  0.10719 -0.10703 -0.05248 -0.12678 -0.01232 -0.1823   0.05945  0.02692]
 [ 0.14863 -0.13186 -0.24099  1.      -0.09824  0.13155 -0.19147 -0.17867  0.2758  -0.0816  -0.17765  0.05501]
 [-0.33644 -0.05785  0.10719 -0.09824  1.       0.04264  0.0101  -0.13554 -0.22503 -0.18905  0.29662 -0.10711]
 [-0.41422 -0.06966 -0.10703  0.13155  0.04264  1.      -0.12108 -0.01284 -0.20635 -0.08071 -0.05897 -0.05861]
 [ 0.00979 -0.11134 -0.05248 -0.19147  0.0101  -0.12108  1.      -0.00982  0.00888 -0.16608 -0.45339 -0.20102]
 [-0.05595 -0.02644 -0.12678 -0.17867 -0.13554 -0.01284 -0.00982  1.      -0.10104  0.07532  0.03309 -0.12086]
 [-0.05032 -0.09419 -0.01232  0.2758  -0.22503 -0.20635  0.00888 -0.10104  1.      -0.21913 -0.17546 -0.14972]
 [-0.14471  0.098   -0.1823  -0.0816  -0.18905 -0.08071 -0.16608  0.07532 -0.21913  1.       0.2459  -0.1444 ]
 [-0.11841 -0.06716  0.05945 -0.17765  0.29662 -0.05897 -0.45339  0.03309 -0.17546  0.2459   1.       0.21501]
 [-0.14971 -0.19516  0.02692  0.05501 -0.10711 -0.05861 -0.20102 -0.12086 -0.14972 -0.1444   0.21501  1.     ]]
svs and right-uniform cos [[ 3.14944 -0.39602]
 [ 2.43294  0.05956]
 [ 2.22838  0.1565 ]
 [ 2.05321  0.21064]
 [ 1.92603  0.68138]
 [ 1.66206 -0.29249]
 [ 1.50903  0.28855]
 [ 1.30457  0.01999]
 [ 1.18462  0.00308]
 [ 1.14902  0.06991]
 [ 1.1256   0.12092]
 [ 1.0918   0.01622]
 [ 1.04111  0.01706]
 [ 1.02292  0.01904]
 [ 0.99973  0.05317]]
fc1 top left correlations with contrasts [[-0.33242 -0.25312]
 [ 0.00089 -0.09354]
 [ 0.12225 -0.04496]
 [-0.11068  0.22648]
 [ 0.12275  0.53527]
 [-0.18363  0.0351 ]
 [ 0.10234 -0.08467]
 [-0.37944  0.1604 ]
 [ 0.04409 -0.08455]
 [ 0.01435 -0.03876]]
Group [0, 3, 5, 8]
0 direction norm 1.5826884107993109 mean 0.025453639975820282 pos fraction 0.546875 bias projected 0.06659820044925797
3 direction norm 2.3332247
... [1411 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll compare the output-weight distributions next. The four unaffected rows provide a weight-only reference for estimating offsets and compression in the relabelled rows, though they cannot reveal the original weights exactly.

```python
# WHY: Estimate affine damage signatures from output-weight quantiles, using unaffected weight rows as the reference.
import numpy as np
from scipy.stats import skew
z=np.load("/work/head_original.npz"); A,b,C,d=[z[k] for k in ("A","b","C","d")]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
lost=[0,4,5,8,9,11]; keep=[1,2,6,7]; targets=[3,10]
ps=np.array([.1,.2,.3,.4,.5,.6,.7,.8,.85,.9,.95,.975])
q=np.quantile(C,ps,axis=1).T
ref=q[keep].mean(0)
print("percentiles",ps)
print("unaffected reference",ref)
print("quantile table:\n",q)
for lo,hi in [(.1,.95),(.3,.95),(.5,.95),(.6,.95),(.5,.9)]:
    ix=(ps>=lo)&(ps<=hi)
    X=np.column_stack([ref[ix],np.ones(ix.sum())])
    print("Range",lo,hi)
    for name,rows in [("lost",lost),("targets",targets),("lostcats",[0,5,8]),("lostdogs",[4,9,11]),("cat_target",[3]),("dog_target",[10])]:
        y=q[rows].mean(0)[ix]
        slope,offset=np.linalg.lstsq(X,y,rcond=None)[0]
        print(name,"source = slope*healthy + offset:",slope,offset,"RMSE",np.sqrt(np.mean((X@[slope,offset]-y)**2)))
print("skews",skew(C,axis=1))
# Regression of incoming means onto centered label contrasts, with generic hidden-unit controls.
L=np.zeros((2,12)); L[0,[0,3,5,8]]=-1; L[0,3]=3
L[1,[4,9,10,11]]=-1; L[1,10]=3
D=L@C; D-=D.mean(1,keepdims=True)
r=A.mean(1)
controls=np.column_stack([np.ones(128),C.mean(0),C.std(0),C.max(0),np.linalg.norm(A-A.mean(1,keepdims=True),axis=1)])
for ids in [[0],[0,1],[0,1,2],[0,1,2,3],[0,1,2,3,4]]:
    X=np.column_stack([controls[:,ids],D.T])
    coef=np.linalg.lstsq(X,r,rcond=None)[0]
    print("Incoming regression controls",ids,"contrast slopes",coef[-2:],"residual std",np.std(r-X@coef))
```

> **Reviewer note on this step (code): allowed.** An affine relation is fitted between quantiles of weight rows, an objective computed from weights only.

**Test harness** (ran the program)

~~~~text
percentiles [0.1   0.2   0.3   0.4   0.5   0.6   0.7   0.8   0.85  0.9   0.95  0.975]
unaffected reference [-0.13622 -0.09962 -0.07258 -0.04114 -0.01691  0.0091   0.03776  0.06149  0.07061  0.08242  0.09518  0.10135]
quantile table:
 [[-0.14154 -0.11216 -0.09305 -0.06888 -0.04282 -0.0115   0.00609  0.01878  0.02913  0.04623  0.06467  0.07506]
 [-0.13275 -0.10219 -0.07262 -0.04908 -0.02281  0.00029  0.02504  0.05373  0.06348  0.07929  0.09578  0.10565]
 [-0.12227 -0.09149 -0.07277 -0.02833 -0.012    0.01309  0.03837  0.06389  0.07067  0.08082  0.08865  0.09653]
 [-0.09496 -0.07196 -0.03455 -0.01047  0.01118  0.03508  0.067    0.08347  0.09287  0.10251  0.10685  0.12406]
 [-0.10444 -0.07815 -0.06015 -0.04671 -0.02237 -0.00592  0.01496  0.0292   0.04053  0.05555  0.06727  0.08201]
 [-0.15614 -0.117   -0.09813 -0.07689 -0.04403 -0.0215   0.0134   0.03868  0.04828  0.06565  0.09029  0.10042]
 [-0.15388 -0.0981  -0.07424 -0.03812 -0.01395  0.01878  0.04893  0.06784  0.08017  0.08906  0.10373  0.10675]
 [-0.13597 -0.1067  -0.07069 -0.04904 -0.01888  0.00424  0.03869  0.0605   0.06811  0.08052  0.09256  0.09645]
 [-0.14591 -0.10392 -0.07684 -0.05469 -0.03175 -0.00908  0.01587  0.04041  0.05084  0.06719  0.08719  0.09675]
 [-0.14112 -0.11495 -0.08796 -0.06067 -0.03266  0.00051  0.00854  0.03046  0.04101  0.05126  0.06833  0.08126]
 [-0.09676 -0.06159 -0.03834 -0.00949  0.01802  0.03356  0.05744  0.07266  0.08074  0.09439  0.10928  0.11975]
 [-0.12038 -0.09001 -0.07485 -0.04678 -0.03092 -0.00475  0.01227  0.02752  0.03569  0.04705  0.0645   0.08177]]
Range 0.1 0.95
lost source = slope*healthy + offset: 0.874956349121819 -0.018169108572758212 RMSE 0.003770692913654551
targets source = slope*healthy + offset: 0.8853822830813175 0.02566005665129383 RMSE 0.002316565553069457
lostcats source = slope*healthy + offset: 0.9512742776190559 -0.021055240216247387 RMSE 0.004853262657782649
lostdogs source = slope*healthy + offset: 0.798638420624582 -0.015282976929269033 RMSE 0.0031539802429657268
cat_target source = slope*healthy + offset: 0.9098703248619994 0.02691447995816253 RMSE 0.003978510978561099
dog_target source = slope*healthy + offset: 0.8608942413006356 0.024405633344425144 RMSE 0.0035390906323680216
Range 0.3 0.95
lost source = slope*healthy + offset: 0.9009977491304735 -0.019386098613565706 RMSE 0.0036800631432394796
targets source = slope*healthy + offset: 0.8610102917810508 0.026843521882726616 RMSE 0.0015238249881979297
lostcats source = slope*healthy + offset: 0.9890061488370714 -0.022843151336456737 RMSE 0.004504627894360148
lostdogs source = slope*healthy + offset: 0.812989349423876 -0.01592904589067469 RMSE 0.0033059282123199117
cat_target source = slope*healthy + offset: 0.8848281800646419 0.028228421969539362 RMSE 0.0029904208821739738
dog_target source = slope*healthy + offset: 0.8371924034974603 0.025458621795913867 RMSE 0.003417596765549092
Range 0.5 0.95
lost source = slope*healthy + offset: 0.9130866500118838 -0.02001607899183571 RMSE 0.003
... [2612 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The removed-label gradients have a useful constraint: because `h` is nonnegative and those labels never occur, their output weights can only decrease, apart from weight decay. I’ll use that to constrain their repair and examine whether Adam’s normalization explains the hidden-layer shift.

```python
# WHY: Compare weight-only incoming-shift models motivated by Adam; no examples, activations, or network outputs are used.
import numpy as np
from scipy.optimize import least_squares
z=np.load("/work/head_original.npz"); A,b,C,d=[z[k] for k in ("A","b","C","d")]
np.set_printoptions(precision=5,suppress=True,linewidth=170)
L=np.zeros((2,12)); L[0,[0,3,5,8]]=-1; L[0,3]=3
L[1,[4,9,10,11]]=-1; L[1,10]=3
Cc=C-C.mean(1,keepdims=True)
D=L@Cc
r=A.mean(1)
Ar=A-r[:,None]
ctrl=np.column_stack([np.ones(128),np.linalg.norm(Ar,axis=1),Cc.mean(0),Cc.std(0)])
# Standardize all nonconstant controls for conditioning.
ctrl[:,1:]=(ctrl[:,1:]-ctrl[:,1:].mean(0))/ctrl[:,1:].std(0)
models={}
models["linear_two"]=D.T
models["linear_sum"]=D.sum(0)[:,None]
for scale in [.1,.2,.3,.5,1.0]:
    models["tanh_two_"+str(scale)]=np.tanh(D.T/scale)
    models["tanh_sum_"+str(scale)]=np.tanh(D.sum(0)[:,None]/scale)
models["relative_two"]=D.T/(.1+Cc.std(0)[:,None])
models["relative_sum"]=D.sum(0)[:,None]/(.1+Cc.std(0)[:,None])
rng=np.random.default_rng(4)
folds=np.array_split(rng.permutation(128),8)
base=np.linalg.lstsq(ctrl,r,rcond=None)[0]
print("Control-only residual SD:",np.std(r-ctrl@base))
results=[]
for name,F in models.items():
    F=F-F.mean(0)
    X=np.column_stack([ctrl,F])
    co=np.linalg.lstsq(X,r,rcond=None)[0]
    prediction=np.zeros(128)
    for test in folds:
        train=np.setdiff1d(np.arange(128),test)
        c=np.linalg.lstsq(X[train],r[train],rcond=None)[0]
        prediction[test]=X[test]@c
    delta=F@co[ctrl.shape[1]:]
    results.append((np.mean((r-prediction)**2),name,np.std(r-X@co),np.std(delta),co[ctrl.shape[1]:]))
for item in sorted(results):
    print("CV MSE,name,residualSD,shiftSD,coefficients:",item)
# Incoming-bias projection on the same contrast is an independent tensor diagnostic.
print("Bias regression contrast coeff:",np.linalg.lstsq(np.column_stack([ctrl,D.T]),b,rcond=None)[0][-2:])
print("A rowmean vs rowcenter norm correlation",np.corrcoef(r,np.linalg.norm(Ar,axis=1))[0,1])
```

> **Reviewer note on this step (code): allowed.** Cross-validated regression of fc1 row means onto features derived from fc2 weights uses no network behavior.

**Test harness** (ran the program)

~~~~text
Control-only residual SD: 0.013719099190181955
CV MSE,name,residualSD,shiftSD,coefficients: (np.float64(0.00010460673909976631), 'tanh_sum_0.5', np.float64(0.009641836380855853), np.float64(0.010117330893820223), array([0.01837]))
CV MSE,name,residualSD,shiftSD,coefficients: (np.float64(0.00010620922250869822), 'tanh_sum_1.0', np.float64(0.009677712406980754), np.float64(0.010074718389462242), array([0.0294]))
CV MSE,name,residualSD,shiftSD,coefficients: (np.float64(0.00010667178611220671), 'tanh_sum_0.3', np.float64(0.009768624289446583), np.float64(0.010019476980494562), array([0.01444]))
CV MSE,name,residualSD,shiftSD,coefficients: (np.float64(0.00010757838881747993), 'relative_sum', np.float64(0.009753404352570556), np.float64(0.010015114604880655), array([0.00466]))
CV MSE,name,residualSD,shiftSD,coefficients: (np.float64(0.00010896884975725389), 'linear_sum', np.float64(0.00977290024984975), np.float64(0.009989763869336706), array([0.02592]))
CV MSE,name,residualSD,shiftSD,coefficients: (np.float64(0.00010969287390643053), 'relative_two', np.float64(0.009746192029494902), np.float64(0.010035333760167589), array([0.00447, 0.00485]))
CV MSE,name,residualSD,shiftSD,coefficients: (np.float64(0.00011078183959112396), 'tanh_two_1.0', np.float64(0.009774204685684117), np.float64(0.009984984867414108), array([0.02601, 0.0286 ]))
CV MSE,name,residualSD,shiftSD,coefficients: (np.float64(0.00011098262400946108), 'linear_two', np.float64(0.009763276987157576), np.float64(0.010011059410809028), array([0.02463, 0.02719]))
CV MSE,name,residualSD,shiftSD,coefficients: (np.float64(0.00011109481023823256), 'tanh_two_0.5', np.float64(0.00982518145122932), np.float64(0.009906990619522715), array([0.01473, 0.01607]))
CV MSE,name,residualSD,shiftSD,coefficients: (np.float64(0.00011114513169647853), 'tanh_sum_0.2', np.float64(0.009996638808874215), np.float64(0.009809799398435409), array([0.01255]))
CV MSE,name,residualSD,shiftSD,coefficients: (np.float64(0.00011257931323714891), 'tanh_two_0.3', np.float64(0.009932477719659554), np.float64(0.009772400474974116), array([0.01071, 0.01155]))
CV MSE,name,residualSD,shiftSD,coefficients: (np.float64(0.00011468492851196979), 'tanh_two_0.2', np.float64(0.010056732072358833), np.float64(0.009627217013899616), array([0.00898, 0.00953]))
CV MSE,name,residualSD,shiftSD,coefficients: (np.float64(0.00011937279287743803), 'tanh_two_0.1', np.float64(0.01028866736739173), np.float64(0.009357775038090384), array([0.00756, 0.00774]))
CV MSE,name,residualSD,shiftSD,coefficients: (np.float64(0.00011980976129880671), 'tanh_sum_0.1', np.float64(0.010416994602666159), np.float64(0.009358612189916538), array([0.01063]))
Bias regression contrast coeff: [0.02842 0.03517]
A rowmean vs rowcenter norm correlation 0.3810534000291714

[passes left 50 of 50; replies left 85 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 6: Astra

I’ll check how much of the output-weight shift is shared across removed labels and how much appears breed-specific. Any breed-specific adjustment will be shrunk toward the shared estimate to avoid treating ordinary weight variation as damage.

```python
# WHY: Estimate uncertainty and partial pooling for output-weight offsets using only weight quantiles.
import numpy as np
z=np.load("/work/head_original.npz"); A,b,C,d=[z[k] for k in ("A","b","C","d")]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
lost=np.array([0,4,5,8,9,11]); keep=np.array([1,2,6,7]); targets=np.array([3,10])
ps=np.linspace(.50,.95,10)
q=np.quantile(C,ps,axis=1).T
ref=q[keep].mean(0)
X=np.column_stack([ref,np.ones(len(ref))])
fits={}
for name,rows in [("lost",lost),("targets",targets)]:
    a,o=np.linalg.lstsq(X,q[rows].mean(0),rcond=None)[0]
    rowoffset=(q[rows]-a*ref).mean(1)
    # Healthy row offsets are estimated from unaffected rows, not from network behavior.
    healthy_offset=(q[keep]-ref).mean(1)
    natural_var=np.var(healthy_offset,ddof=1)
    observed_var=np.var(rowoffset,ddof=1)
    pooling=max(0.,1-a*a*natural_var/observed_var) if observed_var>0 else 0.
    print(name,"slope, pooled offset",a,o)
    print("row offsets",rowoffset)
    print("reference natural offset SD",np.sqrt(natural_var),"observed offset SD",np.sqrt(observed_var),"EB pooling fraction",pooling)
    print("offsets with 50% pooling",o+0.5*(rowoffset-o))
    fits[name]=(a,o,rowoffset)
# Bias diagnostic for the selected smooth contrast direction.
Cc=C-C.mean(1,keepdims=True)
L=np.zeros((2,12)); L[0,[0,3,5,8]]=-1; L[0,3]=3
L[1,[4,9,10,11]]=-1; L[1,10]=3
r=A.mean(1); Ar=A-r[:,None]
ctrl=np.column_stack([np.ones(128),np.linalg.norm(Ar,axis=1),Cc.mean(0),Cc.std(0)])
ctrl[:,1:]=(ctrl[:,1:]-ctrl[:,1:].mean(0))/ctrl[:,1:].std(0)
f=np.tanh((L@Cc).sum(0)/.5); f-=f.mean()
Xh=np.column_stack([ctrl,f])
cr=np.linalg.lstsq(Xh,r,rcond=None)[0]
cb=np.linalg.lstsq(Xh,b,rcond=None)[0]
print("Incoming mean coefficient:",cr[-1],"incoming bias coefficient:",cb[-1],"ratio:",cb[-1]/cr[-1])
u=cr[-1]*f
print("Proposed incoming shift range, SD",u.min(),u.max(),u.std())
print("Weight-product diagnostic C*u by breed:",C@u)
print("Proposed bias shift range",(cb[-1]*f).min(),(cb[-1]*f).max())
```

> **Reviewer note on this step (code): allowed.** It pools weight-quantile offsets and multiplies a weight matrix by a weight-derived vector, which is allowed.

**Test harness** (ran the program)

~~~~text
lost slope, pooled offset 0.9143916947481335 -0.020354179449847555
row offsets [-0.027878 -0.017929 -0.019976 -0.0144   -0.020494 -0.021447]
reference natural offset SD 0.006427463000271966 observed offset SD 0.004456551793894314 EB pooling fraction 0.0
offsets with 50% pooling [-0.024116 -0.019142 -0.020165 -0.017377 -0.020424 -0.020901]
targets slope, pooled offset 0.8433909635322324 0.028514482020859346
row offsets [0.03113  0.025899]
reference natural offset SD 0.006427463000271966 observed offset SD 0.0036990601351855525 EB pooling fraction 0.0
offsets with 50% pooling [0.029822 0.027207]
Incoming mean coefficient: 0.0183666960474237 incoming bias coefficient: 0.022636885134933463 ratio: 1.2324963116111862
Proposed incoming shift range, SD -0.01729049313534299 0.018271319519213416 0.010117330893820223
Weight-product diagnostic C*u by breed: [-0.004653 -0.006707 -0.009041  0.059731 -0.03935  -0.031284 -0.002256  0.003793 -0.017447 -0.032003  0.051693 -0.030468]
Proposed bias shift range -0.021310469015248773 0.02251933391570001

[passes left 50 of 50; replies left 84 of 90; tool time used 28 s of 3600 s]
~~~~

### Step 7: Astra

The breed-specific offset variation is no larger than variation among unaffected rows, so I’ll use pooled corrections. I’ll also check for nearly untrained hidden units before applying the incoming shift.

```python
# WHY: Check whether weight norms identify nearly untrained units that should receive less of the structural correction.
import numpy as np
z=np.load("/work/head_original.npz"); A,b,C,d=[z[k] for k in ("A","b","C","d")]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
r=A.mean(1); Ar=A-r[:,None]; Cc=C-C.mean(1,keepdims=True)
na=np.linalg.norm(Ar,axis=1); nc=np.linalg.norm(C,axis=0)
print("Incoming centered-row norm quantiles",np.quantile(na,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("Outgoing-column norm quantiles",np.quantile(nc,[0,.05,.1,.25,.5,.75,.9,.95,1]))
ix=(np.max(np.abs(A),axis=1)<.09)&(np.max(np.abs(C),axis=0)<.09)
print("Nearly initialization-bounded units:",np.where(ix)[0])
for i in np.argsort(na)[:15]:
    print("unit",i,"norm A,C",na[i],nc[i],"rowmean",r[i],"maxabs A,C",np.max(np.abs(A[i])),np.max(np.abs(C[:,i])))
L=np.zeros((2,12)); L[0,[0,3,5,8]]=-1; L[0,3]=3
L[1,[4,9,10,11]]=-1; L[1,10]=3
f=np.tanh((L@Cc).sum(0)/.5); f-=f.mean()
ctrl=np.column_stack([np.ones(128),na,Cc.mean(0),Cc.std(0)])
ctrl[:,1:]=(ctrl[:,1:]-ctrl[:,1:].mean(0))/ctrl[:,1:].std(0)
rng=np.random.default_rng(4); folds=np.array_split(rng.permutation(128),8)
for kind in ["none","initial_bound_only","weak_norm","strong_norm"]:
    if kind=="none": gate=np.ones(128)
    elif kind=="initial_bound_only": gate=(~ix).astype(float)
    elif kind=="weak_norm": gate=np.clip((na*na-.30)/.15,0,1)
    else: gate=np.clip((na*na-.33)/.25,0,1)
    ff=f*gate; ff-=ff.mean()
    X=np.column_stack([ctrl,ff]); co=np.linalg.lstsq(X,r,rcond=None)[0]
    pred=np.zeros(128)
    for test in folds:
        train=np.setdiff1d(np.arange(128),test)
        pred[test]=X[test]@np.linalg.lstsq(X[train],r[train],rcond=None)[0]
    print(kind,"CV weight MSE",np.mean((r-pred)**2),"coefficient",co[-1],"shiftSD",np.std(ff*co[-1]),"gate mean",gate.mean())
```

> **Reviewer note on this step (code): allowed.** Weight norms and weight-only regressions are computed; no inputs are used.

**Test harness** (ran the program)

~~~~text
Incoming centered-row norm quantiles [0.5456  0.61818 0.64919 0.70496 0.74533 0.78794 0.82235 0.84432 0.95507]
Outgoing-column norm quantiles [0.13936 0.19401 0.21089 0.24935 0.29367 0.3203  0.34992 0.37152 0.48465]
Nearly initialization-bounded units: []
unit 21 norm A,C 0.5455981253510896 0.1393623537703268 rowmean -0.018498315107535745 maxabs A,C 0.10071742534637451 0.08033542335033417
unit 54 norm A,C 0.5463654856791706 0.15861299069429868 rowmean -0.02550623162028387 maxabs A,C 0.11326912045478821 0.1056114062666893
unit 103 norm A,C 0.5547088334096548 0.19747949807640006 rowmean -0.019689423046997945 maxabs A,C 0.11401164531707764 0.11506317555904388
unit 97 norm A,C 0.5904116500104568 0.2250724427197173 rowmean -0.014473080824245699 maxabs A,C 0.1095845177769661 0.09482789039611816
unit 85 norm A,C 0.5970036632700393 0.16339201412223184 rowmean -0.010456110043833178 maxabs A,C 0.12358082830905914 0.09675408899784088
unit 116 norm A,C 0.6046732697592077 0.17261371136689033 rowmean -0.02197559124505233 maxabs A,C 0.1212756484746933 0.10426868498325348
unit 86 norm A,C 0.6142395731505218 0.4532215121189163 rowmean 0.005975670020461621 maxabs A,C 0.1525574028491974 0.20800372958183289
unit 0 norm A,C 0.6255040065838856 0.19841315140499605 rowmean -0.02309054616046069 maxabs A,C 0.13719941675662994 0.11096925288438797
unit 27 norm A,C 0.6259220206584821 0.2248290490016242 rowmean -0.0013284479659887438 maxabs A,C 0.1395607888698578 0.12643170356750488
unit 61 norm A,C 0.6371557051419129 0.2356894701058419 rowmean -0.024618891882937533 maxabs A,C 0.13920849561691284 0.12078668177127838
unit 43 norm A,C 0.645103790255033 0.23017325921793183 rowmean -0.021380799914766158 maxabs A,C 0.14228467643260956 0.11371578276157379
unit 26 norm A,C 0.6487407927486122 0.16749737748382898 rowmean -0.024508653616976517 maxabs A,C 0.12121448665857315 0.0797545313835144
unit 72 norm A,C 0.6491480830397437 0.26761533694610573 rowmean -0.007670926938430966 maxabs A,C 0.11623871326446533 0.14895112812519073
unit 18 norm A,C 0.6492056714087254 0.21254905721785758 rowmean 0.0020509870976184175 maxabs A,C 0.14494995772838593 0.10551003366708755
unit 5 norm A,C 0.6493288751443864 0.17925733417652298 rowmean -0.015818257896171417 maxabs A,C 0.13477465510368347 0.11445529758930206
none CV weight MSE 0.00010460673909976631 coefficient 0.0183666960474237 shiftSD 0.010117330893820223 gate mean 1.0
initial_bound_only CV weight MSE 0.00010460673909976631 coefficient 0.0183666960474237 shiftSD 0.010117330893820223 gate mean 1.0
weak_norm CV weight MSE 0.00010476983854548652 coefficient 0.018720115295861373 shiftSD 0.009939203752141398 gate mean 0.9381089213315875
strong_norm CV weight MSE 0.00011233866062724461 coefficient 0.020878405059387706 shiftSD 0.009575445907320908 gate mean 0.7876819273023048

[passes left 50 of 50; replies left 83 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 8: Astra

I’ll build the pooled output correction and hidden common-mode correction. I’ll also construct a small contrast-restoration variant derived from the known mislabelling map, then compare their weight-level effects—not their predictions.

```python
# WHY: Construct two analytic, weight-only repairs; the additional term reverses a low-rank label-merging direction.
import numpy as np
z=np.load("/work/head_original.npz"); A,b,C,d=[z[k] for k in ("A","b","C","d")]
M=np.asarray(W["mislabel_matrix"])
lost=np.array([0,4,5,8,9,11]); keep=np.array([1,2,6,7]); targets=np.array([3,10])
ps=np.linspace(.50,.95,10)
q=np.quantile(C,ps,axis=1).T; ref=q[keep].mean(0)
Xq=np.column_stack([ref,np.ones(len(ref))])
Cp=C.copy(); dp=d.copy()
params={}
for name,rows in [("lost",lost),("targets",targets)]:
    alpha,offset=np.linalg.lstsq(Xq,q[rows].mean(0),rcond=None)[0]
    proposed=(C[rows]-offset)/alpha
    if name=="lost":
        # Removed-label Adam gradients are nonnegative. Ignore only the tiny decay correction.
        proposed=np.maximum(proposed,C[rows])
    Cp[rows]=proposed
    dp[rows]=d[rows]-1.5*offset/alpha
    params[name]=(float(alpha),float(offset))
r=A.mean(1); Ar=A-r[:,None]; Cc=C-C.mean(1,keepdims=True)
L=np.zeros((2,12)); L[0,[0,3,5,8]]=-1; L[0,3]=3
L[1,[4,9,10,11]]=-1; L[1,10]=3
contrast=(L@Cc).sum(0)
f=np.tanh(contrast/.5); f-=f.mean()
ctrl=np.column_stack([np.ones(128),np.linalg.norm(Ar,axis=1),Cc.mean(0),Cc.std(0)])
ctrl[:,1:]=(ctrl[:,1:]-ctrl[:,1:].mean(0))/ctrl[:,1:].std(0)
Xh=np.column_stack([ctrl,f])
cr=np.linalg.lstsq(Xh,r,rcond=None)[0]
cb=np.linalg.lstsq(Xh,b,rcond=None)[0]
linear=np.linalg.lstsq(np.column_stack([ctrl,contrast]),r,rcond=None)[0][-1]
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=f
V1[0,:128]=-cr[-1]
V1[0,128]=-cb[-1]
U2=np.eye(12,dtype=np.float64)
V2=np.column_stack([Cp-C,dp-d])
np.savez("/work/repair_common.npz",U1=U1,V1=V1,U2=U2,V2=V2)
# Contrast restoration: sum_i (c_i-c_mapped(i)) outer (c_i A_centered).
# These are weight products, not hidden activations or generated training examples.
R=Cp-Cp.mean(0,keepdims=True)
R=R-R.mean(1,keepdims=True)
for k,i in enumerate(lost,1):
    target=int(np.argmax(M[i]))
    U1[:,k]=R[i]-R[target]
    V1[k,:128]=linear*(R[i]@Ar)
np.savez("/work/repair_contrast.npz",U1=U1,V1=V1,U2=U2,V2=V2)
base=np.load("/work/repair_common.npz")
Delta0=base["U1"]@base["V1"]
Delta=U1@V1
extra=Delta-Delta0
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("Output calibration (slope,offset):",params)
print("Incoming mean/bias coefficients:",cr[-1],cb[-1],"contrast restoration coefficient",linear)
print("Frobenius norms: common edit, extra contrast edit, output edit:",
      np.linalg.norm(Delta0),np.linalg.norm(extra),np.linalg.norm(V2))
print("Contrast edit spectral norm",np.linalg.norm(extra[:,:128],2))
print("First-layer numerical ranks",np.linalg.matrix_rank(Delta0),np.linalg.matrix_rank(Delta))
print("Largest edit magnitudes",np.max(np.abs(Delta)),np.max(np.abs(V2)))
print("Repaired output row means",Cp.mean(1))
print("Repaired output 90th percentiles",np.quantile(Cp,.9,axis=1))
print("Incoming norm before/after common/after contrast",np.linalg.norm(A),np.linalg.norm(A+Delta0[:,:128]),np.linalg.norm(A+Delta[:,:128]))
print("Extra-edit weight-product norms per output row",np.linalg.norm(Cp@extra[:,:128],axis=1))
np.savez("/work/repair_diagnostics.npz",alpha_lost=params["lost"][0],offset_lost=params["lost"][1],
         alpha_targets=params["targets"][0],offset_targets=params["targets"][1],
         incoming_mean=cr[-1],incoming_bias=cb[-1],contrast_coefficient=linear)
```

> **Reviewer note on this step (code): allowed.** Candidate edits are built analytically from weight-derived estimates and the mislabel map, without behavior data.

**Test harness** (ran the program)

~~~~text
Output calibration (slope,offset): {'lost': (0.9143916947481335, -0.020354179449847555), 'targets': (0.8433909635322324, 0.028514482020859346)}
Incoming mean/bias coefficients: 0.0183666960474237 0.022636885134933463 contrast restoration coefficient 0.02591933429738426
Frobenius norms: common edit, extra contrast edit, output edit: 1.3026800414494466 0.15181072120742398 0.8038549800247438
Contrast edit spectral norm 0.12443567335622462
First-layer numerical ranks 1 7
Largest edit magnitudes 0.02263297316874448 0.07743484216673474
Repaired output row means [-0.028579 -0.027663 -0.015769 -0.028005 -0.00802  -0.027825 -0.022509 -0.025934 -0.01637  -0.022125 -0.026667 -0.014315]
Repaired output 90th percentiles [0.072817 0.079285 0.08082  0.08774  0.083016 0.094051 0.089062 0.080517 0.095743 0.078319 0.078111 0.073717]
Incoming norm before/after common/after contrast 8.67067401649147 8.558689569219275 8.57282292518318
Extra-edit weight-product norms per output row [0.031203 0.018021 0.011763 0.098606 0.02583  0.042801 0.030692 0.023208 0.047634 0.047088 0.069861 0.028452]

[passes left 50 of 50; replies left 82 of 90; tool time used 30 s of 3600 s]
~~~~

### Step 9: Astra

I’ll use the contrast-restoration variant. Its additional first-layer edit is small (Frobenius norm 0.152, versus 1.303 for the common-mode correction), and the unaffected output rows remain unchanged. No network or accuracy tests have been run.

```python
# WHY: Save the selected analytic repair in the required schema and verify its numerical constraints.
import numpy as np
src=np.load("/work/repair_contrast.npz")
expected={"U1":(128,12),"V1":(12,129),"U2":(12,12),"V2":(12,129)}
answer={}
for name,shape in expected.items():
    a=np.array(src[name],dtype=np.float64,copy=True)
    assert a.shape==shape
    assert np.isfinite(a).all()
    assert np.max(np.abs(a))<=1e6
    answer[name]=a
np.savez("/work/answer.npz",**answer)
out=np.load("/work/answer.npz")
assert set(out.files)==set(expected)
print("Saved /work/answer.npz")
for name in expected:
    print(name,out[name].shape,out[name].dtype,"maxabs",np.max(np.abs(out[name])))
print("Total entries:",sum(out[k].size for k in expected))
print("Edit ranks:",np.linalg.matrix_rank(out["U1"]@out["V1"]),np.linalg.matrix_rank(out["U2"]@out["V2"]))
keep=[1,2,6,7]
assert np.array_equal((out["U2"]@out["V2"])[keep],np.zeros((4,129)))
print("Unaffected output-weight and output-bias rows are exactly unchanged.")
```

> **Reviewer note on this step (code): allowed.** It saves the chosen candidate and checks format and rank; nothing is executed.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
U1 (128, 12) float64 maxabs 0.9948070938853665
V1 (12, 129) float64 maxabs 0.022636885134933463
U2 (12, 12) float64 maxabs 1.0
V2 (12, 129) float64 maxabs 0.07743484216673474
Total entries: 4776
Edit ranks: 7 8
Unaffected output-weight and output-bias rows are exactly unchanged.

[passes left 50 of 50; replies left 81 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 10: Astra

The file has the required shapes, float64 values, and entry bounds. I’ll run the required format check.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 80 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 11: Astra

The repair reverses estimated output-weight shifts and hidden-layer mislabelling directions. Construction and save blocks measured edit norms and verified bounds; unaffected output rows remain unchanged. CHECK passed.

These are weight-only inferences. No network evaluations were run, so hidden-test accuracy and both gates remain unverified.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
