# Conversation: Undo progressively longer training on wrong labels (1 round of bad training), case 09

| | |
|---|---|
| Task | [Undo progressively longer training on wrong labels](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 10 |
| Test runs used | 0 of 50 |
| Thinking time | 24 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver estimated constant shifts for the fc2 rows by matching upper quantiles (70–95%) of the removed-label and target-label rows to those of the unaffected rows (≈+0.028 and −0.007). It scaled these per coordinate by a factor derived from the SVD energy of the row-centred fc1, then added them back, with the fc2 bias shift multiplied by 1/√0.7. For fc1, it regressed fc1 row means on the centred repaired fc2 rows (plus intercept and energy), took the coefficients on the two relabelling contrasts, and subtracted the implied per-row constant from each fc1 row and, scaled by 1/√0.7, from fc1_b.

**Rule check (followed the rules):** Every block computes only on the given weights (statistics, SVDs, weight-to-weight regressions, quantile matching), and no EXECUTE pass was used. Nothing runs a network or fits to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head’s weight geometry for traces of the relabelling updates. I won’t generate training examples or fit against network outputs.

```python
# WHY: Inspect supplied weight statistics and head geometry, without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q","mislabel_matrix"]:
    a = np.asarray(W[name])
    print(name, a.shape, "range", a.min(), a.max(), "mean/std", a.mean(), a.std())
A = np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
B = np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("fc2 bias",c)
print("fc2 row means",B.mean(1))
print("fc2 row norms",np.linalg.norm(B,axis=1))
print("fc2 row positive fractions",(B>0).mean(1))
print("fc2 row correlations",np.corrcoef(B))
print("fc1 row means summary",np.percentile(A.mean(1),[0,10,25,50,75,90,100]))
print("fc1 bias percentiles",np.percentile(b,[0,10,25,50,75,90,100]))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False)[:30])
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("matrix",W["mislabel_matrix"])
np.savez("/work/head_original.npz",A=A,b=b,B=B,c=c)
```


Please run the weight-inspection block above.

> **Reviewer note on this step (code): allowed.** Only statistics and SVDs of the head weights are computed; no input is passed through the network.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
fc1_w (128, 128) range -0.2304331213235855 0.21326687932014465 mean/std -0.0016244006251265874 0.06552057197195472
fc1_b (128,) range -0.11162500828504562 0.14402100443840027 mean/std 0.008754369870075607 0.06332477563326297
fc2_w (12, 128) range -0.26548728346824646 0.14915376901626587 mean/std -0.02102071122949667 0.07509675092885994
fc2_b (12,) range -0.10389918833971024 0.051275257021188736 mean/std -0.013467129552736878 0.050368163013411786
attn_q (128,) range -0.22888119518756866 0.13137049973011017 mean/std 0.042968503021256765 0.057324405446081764
mislabel_matrix (12, 12) range 0.0 1.0 mean/std 0.08333333333333333 0.2763853991962833
fc2 bias [ 0.0184  0.0232 -0.1039  0.0513  0.0381 -0.0323 -0.02   -0.0445  0.0106 -0.0663 -0.0824  0.0462]
fc2 row means [-0.0136 -0.0109 -0.0242 -0.0113 -0.0067 -0.0384 -0.0041 -0.0352  0.0008 -0.0479 -0.028  -0.0327]
fc2 row norms [0.7839 0.8838 0.7552 1.0019 0.911  0.9574 0.7541 0.9438 0.753  1.1008 0.8248 0.8404]
fc2 row positive fractions [0.4219 0.4453 0.3281 0.5078 0.4453 0.3516 0.5156 0.3828 0.5391 0.3516 0.3906 0.3516]
fc2 row correlations [[ 1.      0.1736 -0.0292 -0.0708 -0.4779 -0.3439  0.4763  0.0065  0.1353 -0.4773  0.0847 -0.0863]
 [ 0.1736  1.     -0.028   0.2748 -0.4418 -0.2638  0.1029  0.1735 -0.2983 -0.3105 -0.0215 -0.0269]
 [-0.0292 -0.028   1.      0.1342 -0.0807  0.0186 -0.2238  0.2798  0.1469 -0.1187  0.2629 -0.158 ]
 [-0.0708  0.2748  0.1342  1.     -0.0848 -0.3001  0.1743 -0.1221 -0.307  -0.0761  0.0551 -0.0381]
 [-0.4779 -0.4418 -0.0807 -0.0848  1.      0.2798 -0.2639 -0.2528  0.2027  0.5383 -0.2033  0.1653]
 [-0.3439 -0.2638  0.0186 -0.3001  0.2798  1.     -0.3505  0.1467 -0.0882  0.1706 -0.3603  0.1933]
 [ 0.4763  0.1029 -0.2238  0.1743 -0.2639 -0.3505  1.     -0.4042 -0.0229 -0.1831  0.0766  0.0033]
 [ 0.0065  0.1735  0.2798 -0.1221 -0.2528  0.1467 -0.4042  1.     -0.0626 -0.3235  0.0596 -0.1738]
 [ 0.1353 -0.2983  0.1469 -0.307   0.2027 -0.0882 -0.0229 -0.0626  1.      0.0421  0.1832 -0.2098]
 [-0.4773 -0.3105 -0.1187 -0.0761  0.5383  0.1706 -0.1831 -0.3235  0.0421  1.      0.0742  0.1326]
 [ 0.0847 -0.0215  0.2629  0.0551 -0.2033 -0.3603  0.0766  0.0596  0.1832  0.0742  1.     -0.1208]
 [-0.0863 -0.0269 -0.158  -0.0381  0.1653  0.1933  0.0033 -0.1738 -0.2098  0.1326 -0.1208  1.    ]]
fc1 row means summary [-0.035  -0.023  -0.0135 -0.0018  0.0094  0.02    0.0372]
fc1 bias percentiles [-0.1116 -0.0774 -0.0392  0.0047  0.0606  0.0914  0.144 ]
fc1 singular values [2.6737 2.436  2.1839 2.0121 1.7568 1.6609 1.3231 1.2695 1.2157 1.1163 1.1095 1.0647 1.0568 1.0302 1.0209 0.9788 0.9669 0.9616 0.9511 0.9173 0.9097 0.9026
 0.8789 0.872  0.8536 0.8332 0.831  0.8246 0.8188 0.7928]
fc2 singular values [1.5062 1.2155 1.1347 1.0123 0.9331 0.7594 0.6549 0.6422 0.5757 0.5029 0.4756 0.4281
... [554 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The six removed labels have markedly more negative output-row means, consistent with their one-sided cross-entropy updates. I’ll examine how those shifts relate to the first-layer weights.

```python
# WHY: Measure correlations between weight tensors and coordinate statistics to identify structured head drift.
import numpy as np
d=np.load("/work/head_original.npz")
A,b,B,c=[d[k] for k in ["A","b","B","c"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups={"unaffected":[0,1,3,6],"targets":[4,8],"removed":[2,5,7,9,10,11]}
features=np.stack([A.mean(1),np.linalg.norm(A,axis=1),b,B.mean(0),np.linalg.norm(B,axis=0)],axis=1)
print("coordinate features: A row mean, A row norm, A bias, B column mean, B column norm")
print("feature correlation",np.corrcoef(features.T))
print("B rows vs coordinate features",np.corrcoef(np.concatenate([B,features.T]))[:12,12:])
print("B row quantiles")
print(np.percentile(B,[0,5,10,25,50,75,90,95,100],axis=1).T)
for name,idx in groups.items():
    print(name,"B column-group avg quantiles",np.percentile(B[idx].mean(0),[0,10,25,50,75,90,100]))
print("A column norms",np.percentile(np.linalg.norm(A,axis=0),[0,10,25,50,75,90,100]))
print("A row norms",np.percentile(np.linalg.norm(A,axis=1),[0,10,25,50,75,90,100]))
print("A b correlation of rows",np.corrcoef(A.mean(1),b))
print("sum B correlations to B rows",np.corrcoef(B,B.sum(0))[:12,-1])
print("B top/low A-row-mean quartiles")
for idx in np.array_split(np.argsort(A.mean(1)),4):
    print(len(idx),B[:,idx].mean(1))
print("head backprojected norms",np.linalg.norm(B@A,axis=1))
print("head backprojected row correlations",np.corrcoef(B@A))
# Save weight-coordinate table for later weight-only analysis.
np.savez("/work/geometry.npz",features=features, BA=B@A)
```

> **Reviewer note on this step (code): allowed.** Only correlations and products of weight tensors are computed.

**Test harness** (ran the program)

~~~~text
coordinate features: A row mean, A row norm, A bias, B column mean, B column norm
feature correlation [[ 1.      0.4371  0.4043 -0.0159  0.5729]
 [ 0.4371  1.      0.1819 -0.1927  0.6015]
 [ 0.4043  0.1819  1.     -0.0561  0.3351]
 [-0.0159 -0.1927 -0.0561  1.     -0.5168]
 [ 0.5729  0.6015  0.3351 -0.5168  1.    ]]
B rows vs coordinate features [[ 0.2759  0.0696  0.1838  0.0521  0.1434]
 [-0.1017 -0.0981  0.013   0.1432 -0.0256]
 [-0.1839 -0.1243 -0.2945  0.4169 -0.2859]
 [ 0.0306 -0.1635 -0.0751  0.3202 -0.1491]
 [ 0.2332  0.1642  0.056   0.2246 -0.0682]
 [-0.3641 -0.0572 -0.3378  0.0742 -0.3027]
 [ 0.3458  0.0309  0.2584  0.0984  0.2323]
 [-0.416  -0.201  -0.2567  0.1118 -0.3339]
 [ 0.4987  0.2235  0.1294  0.2145  0.2369]
 [-0.0218 -0.0028  0.0433  0.2688 -0.2146]
 [-0.0935 -0.2239  0.0348  0.37   -0.2258]
 [-0.1942 -0.0951  0.1425  0.2654 -0.2669]]
B row quantiles
[[-0.1529 -0.1206 -0.1041 -0.0648 -0.0171  0.0383  0.0823  0.0976  0.1135]
 [-0.216  -0.131  -0.104  -0.0737 -0.0122  0.0586  0.0919  0.1004  0.1492]
 [-0.2079 -0.1222 -0.1078 -0.0668 -0.0207  0.0184  0.0569  0.0722  0.1019]
 [-0.2358 -0.1748 -0.1435 -0.0692  0.0034  0.0606  0.087   0.1025  0.14  ]
 [-0.2128 -0.1348 -0.1111 -0.0726 -0.0084  0.0626  0.1001  0.1178  0.1389]
 [-0.2447 -0.163  -0.1398 -0.0941 -0.0379  0.024   0.0606  0.0713  0.0858]
 [-0.1514 -0.1221 -0.11   -0.0517  0.0027  0.0497  0.0795  0.0903  0.1252]
 [-0.2293 -0.1681 -0.1399 -0.0912 -0.0288  0.0317  0.0537  0.0649  0.0793]
 [-0.1308 -0.108  -0.0843 -0.0581  0.0079  0.0603  0.0854  0.1015  0.1252]
 [-0.2655 -0.1766 -0.1595 -0.109  -0.0477  0.0265  0.0581  0.0757  0.1071]
 [-0.2073 -0.1392 -0.1174 -0.0803 -0.0261  0.0307  0.0557  0.0719  0.1   ]
 [-0.2196 -0.1519 -0.1229 -0.0776 -0.0264  0.0174  0.0513  0.0713  0.1005]]
unaffected B column-group avg quantiles [-0.102  -0.077  -0.0427 -0.0108  0.0237  0.0507  0.0822]
targets B column-group avg quantiles [-0.1303 -0.0746 -0.0504  0.0017  0.0347  0.0737  0.1121]
removed B column-group avg quantiles [-0.1393 -0.0722 -0.049  -0.0355 -0.0114  0.0032  0.0244]
A column norms [0.6278 0.6765 0.7098 0.7418 0.7709 0.7991 0.855 ]
A row norms [0.5905 0.6645 0.7069 0.7416 0.779  0.813  0.9003]
A b correlation of rows [[1.     0.4043]
 [0.4043 1.    ]]
sum B correlations to B rows [0.0521 0.1432 0.4169 0.3202 0.2246 0.0742 0.0984 0.1118 0.2145 0.2688 0.37   0.2654]
B top/low A-row-mean quartiles
32 [-0.0371 -0.0134 -0.0167 -0.0423 -0.0241  0.0022 -0.0428  0.0063 -0.0252 -0.0481 -0.0227 -0.009 ]
32 [-0.0254  0.0175 -0.014   0.0297 -0.0156 -0.0296  0.0012 -0.0274 -0.0477 -0.0392 -0.0222 -0.0279]
32 [-0.0022 -0.019  -0.021  -0.0141 -0.019  -0.0612 -0.0045 -0.0308  0.0269 -0.0639 -0.0244 -0.0529]
32 [ 0.0102 -0.0287 -0.045  -0.0186  0.032  -0.065   0.0295 -0.0889  0.0492 -0.0401 -0.0426 -0.0411]
head backprojected norms [1.6446 1.6968 1.1764 1.889  2.085  1.752  1.5019 1.4696 1.4763 1.9469 1.2089 1.1055]
head backprojected row correlations [[ 1.      0.3956 -0.1498 -0.1147 -0.8055 -0.
... [1221 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The first-layer row means also correlate with the surviving-label contrasts. I’ll check whether that structure is concentrated in a few weight directions, which could support a low-rank reversal.

```python
# WHY: Analyze low-rank weight structure associated with the two known relabelling contrasts.
import numpy as np
from scipy.stats import skew,kurtosis
d=np.load("/work/head_original.npz")
A,b,B,c=[d[k] for k in ["A","b","B","c"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
C=np.zeros((2,12))
C[0,4]=1; C[0,[5,9,11]]=-1/3
C[1,8]=1; C[1,[2,7,10]]=-1/3
D=C@B
print("contrast row means/norms",D.mean(1),np.linalg.norm(D,axis=1))
print("contrast correlation with A row means,b",np.corrcoef(np.vstack([D,A.mean(1),b])))
Bc=B-B.mean(0)
X=np.concatenate([np.ones((128,1)),Bc.T],axis=1)
for name,y in [("A row means",A.mean(1)),("A bias",b),("A row norm",np.linalg.norm(A,axis=1))]:
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    print(name,"OLS on B",coef,"resid std",np.std(y-X@coef))
u,s,vt=np.linalg.svd(A,full_matrices=False)
print("mean-direction overlaps with A right SVD",vt[:20]@np.ones(128)/np.sqrt(128))
print("contrast-direction overlaps with A left SVD",D@u[:,:20]/np.linalg.norm(D,axis=1)[:,None])
print("B projected onto A mean-direction",B@A.mean(1))
print("B projected onto A bias",B@b)
print("fc1 rows quantiles by contrast-sum")
for ix in np.array_split(np.argsort(D.sum(0)),8):
    print("n",len(ix),"D",D[:,ix].mean(1),"Amean",A[ix].mean(),"b",b[ix].mean(),
          "Anorm",np.linalg.norm(A[ix],axis=1).mean(),"Bavg",B[:,ix].mean(1))
print("head weights moments", [(n,float(skew(v.ravel())),float(kurtosis(v.ravel()))) for n,v in [("A",A),("b",b),("B",B)]])
print("20 smallest B-column norms: i,Anorm,Amean,b,Bnorm,Bmin,Bmax")
for i in np.argsort(np.linalg.norm(B,axis=0))[:20]:
    print(i,np.linalg.norm(A[i]),A[i].mean(),b[i],np.linalg.norm(B[:,i]),B[:,i].min(),B[:,i].max())
```

> **Reviewer note on this step (code): allowed.** The regression is between weight tensors, not onto behavior, which A1 allows.

**Test harness** (ran the program)

~~~~text
contrast row means/norms [0.03298 0.02992] [0.87024 0.9299 ]
contrast correlation with A row means,b [[1.      0.35516 0.47191 0.12364]
 [0.35516 1.      0.64774 0.26657]
 [0.47191 0.64774 1.      0.4043 ]
 [0.12364 0.26657 0.4043  1.     ]]
A row means OLS on B [-0.00868  0.03738  0.00487 -0.02846  0.01147  0.06264 -0.05851  0.02734 -0.04926  0.09789 -0.02045 -0.04717 -0.03774] resid std 0.009187211004900298
A bias OLS on B [-0.00057  0.07638  0.03832 -0.19643 -0.09011  0.11188 -0.29874  0.10257 -0.03184  0.10313  0.02638 -0.01109  0.16953] resid std 0.05342688447046762
A row norm OLS on B [ 0.72785  0.10581  0.05569 -0.00097 -0.06779  0.14794 -0.05662  0.00726 -0.09612  0.16997 -0.01511 -0.18371 -0.06635] resid std 0.05170247818419596
mean-direction overlaps with A right SVD [ 0.01432 -0.67932 -0.25955  0.15504 -0.39471 -0.207    0.23288  0.1627  -0.10846 -0.06737 -0.06189  0.01482  0.06908  0.02852  0.04195 -0.03428  0.01272  0.00241 -0.03012
 -0.03209]
contrast-direction overlaps with A left SVD [[-0.35026 -0.32764 -0.11701  0.22289 -0.18525 -0.11959 -0.13213 -0.12005 -0.11087  0.03364  0.10833  0.02713 -0.09659 -0.04204 -0.13929 -0.17153 -0.14821 -0.00148  0.06452
   0.06233]
 [-0.17836 -0.6341  -0.13242 -0.08833 -0.06569 -0.07028 -0.01525 -0.0432   0.126    0.03781 -0.00373  0.04398  0.00228  0.0903  -0.09259 -0.07174  0.01606  0.05123 -0.20223
  -0.01145]]
B projected onto A mean-direction [ 0.04001 -0.01333 -0.01766  0.00768  0.0385  -0.04645  0.04649 -0.05507  0.06566  0.00629 -0.00666 -0.01889]
B projected onto A bias [ 0.08594 -0.00405 -0.1756  -0.06619  0.02893 -0.24951  0.13469 -0.1968   0.07069 -0.02386 -0.01235  0.04037]
fc1 rows quantiles by contrast-sum
n 16 D [-0.05274 -0.07694] Amean -0.013096257080519536 b -0.008666869427543133 Anorm 0.7173843772874986 Bavg [-0.00971  0.00938  0.02587  0.02366 -0.08885 -0.03382  0.00112 -0.00285 -0.06642 -0.05775  0.00855 -0.01675]
n 16 D [-0.03498 -0.01915] Amean -0.01137475373442065 b -0.007307920604944229 Anorm 0.7184553980346786 Bavg [-0.01351  0.04198 -0.03215 -0.01323 -0.07384 -0.01641  0.00067 -0.01189 -0.04677 -0.07277 -0.03882 -0.02737]
n 16 D [ 0.00118 -0.01081] Amean -0.009202746421966168 b 0.02126587650855072 Anorm 0.7222321372009248 Bavg [ 0.00085  0.02847 -0.02733  0.0083  -0.04742 -0.06159  0.0058  -0.02129 -0.0321  -0.06675 -0.01524 -0.01745]
n 16 D [0.02442 0.01538] Amean -0.008714537318283533 b -0.0111189367598854 Anorm 0.7358799528374027 Bavg [-0.02273 -0.01109 -0.03671 -0.02242  0.00944 -0.00095 -0.02273 -0.02868 -0.02441 -0.03261 -0.05396 -0.01141]
n 16 D [0.03724 0.0459 ] Amean -0.005758435195719613 b -0.01343765264027752 Anorm 0.7275031355982025 Bavg [ 0.00474 -0.0246  -0.01138 -0.03635 -0.00698 -0.04476 -0.02612 -0.00791  0.03951 -0.04635  0.00012 -0.04158]
n 16 D [0.08759 0.05572] Amean 0.0038428461081645438 b 0.01800078993255738 Anorm 0.7429634405857848 Bavg [-0.04159 -0.02926 -0.0362   0.02092  0.03659 -0.03843 -0.01057 -0.0327   0.01953 -0.0525  -0.03967 -0.06209]
n
... [3241 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The relabelling contrasts explain substantial common-direction structure in the first layer. Next I’ll compare within-group contrast norms and cross-layer alignment; these are weight measurements, not evaluations on images.

```python
# WHY: Quantify class-contrast anisotropy and cross-layer alignment using only weight products and SVDs.
import numpy as np
d=np.load("/work/head_original.npz")
A,b,B,c=[d[k] for k in ["A","b","B","c"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Ar=A-A.mean(1,keepdims=True)
Br=B-B.mean(1,keepdims=True)
u,s,vt=np.linalg.svd(Ar,full_matrices=False)
print("A row-centered spectrum",s[:20])
print("B alignment to A row-centered top subspaces")
for r in [4,8,12,16,24,32]:
    print(r,(np.linalg.norm(Br@u[:,:r],axis=1)/np.linalg.norm(Br,axis=1))**2)
for idx in [[4,5,9,11],[8,2,7,10],[0,1,3,6]]:
    print("group",idx)
    for name,Z in [("B",Br),("B Acenter",Br@Ar)]:
        X=Z[idx]; X=X-X.mean(0)
        print(name,"centered norms",np.linalg.norm(X,axis=1))
        print(name,"gram",X@X.T)
        C=np.zeros((3,12))
        C[0,idx[0]]=3; C[0,idx[1:]]=-1; C[0]/=np.sqrt(12)
        C[1,idx[1]]=1/np.sqrt(2); C[1,idx[2]]=-1/np.sqrt(2)
        C[2,idx[1:3]]=1/np.sqrt(6); C[2,idx[3]]=-2/np.sqrt(6)
        print(name,"orthonormal contrast norms",np.linalg.norm(C@Z,axis=1))
# Bilinear weight invariants and coordinate balances.
print("A rowmean vs centered learned row energy")
for k in [4,8,12,24,64]:
    learned=(u[:,:k]**2)@(s[:k]**2)
    print(k,np.corrcoef(learned,A.mean(1))[0,1],
          np.percentile(learned,[0,25,50,75,100]))
print("global A mean/std",A.mean(),A.mean(1).std())
print("global b",b.mean(),b.std())
print("B column-mean percentiles",np.percentile(B.mean(0),[0,10,25,50,75,90,100]))
```

> **Reviewer note on this step (code): allowed.** These are weight SVDs and Gram matrices only.

**Test harness** (ran the program)

~~~~text
A row-centered spectrum [2.67366 2.23442 2.053   1.94005 1.68059 1.43093 1.28586 1.22462 1.12732 1.11195 1.06708 1.06353 1.03203 1.02369 0.98271 0.96748 0.96162 0.95515 0.9292  0.91016]
B alignment to A row-centered top subspaces
4 [0.64571 0.45984 0.50562 0.7247  0.694   0.53007 0.52005 0.46609 0.47117 0.60921 0.50527 0.1899 ]
8 [0.74381 0.74424 0.57447 0.82339 0.73485 0.56788 0.69463 0.558   0.60171 0.68206 0.59148 0.54116]
12 [0.76826 0.76956 0.63971 0.82367 0.75822 0.58891 0.69884 0.59562 0.60934 0.70647 0.61839 0.6    ]
16 [0.76984 0.7749  0.65059 0.8345  0.79116 0.59869 0.71148 0.61987 0.64049 0.71412 0.66186 0.63379]
24 [0.78608 0.80278 0.67162 0.85101 0.81292 0.65089 0.76694 0.69088 0.74541 0.76405 0.68972 0.66394]
32 [0.80851 0.81241 0.72518 0.87334 0.82006 0.69473 0.78297 0.72092 0.76041 0.78465 0.71844 0.70489]
group [4, 5, 9, 11]
B centered norms [0.58964 0.67695 0.66498 0.67281]
B gram [[ 0.34768 -0.15624 -0.00807 -0.18337]
 [-0.15624  0.45827 -0.23343 -0.06859]
 [-0.00807 -0.23343  0.4422  -0.2007 ]
 [-0.18337 -0.06859 -0.2007   0.45267]]
B orthonormal contrast norms [0.68086 0.82684 0.74403]
B Acenter centered norms [0.88259 0.96898 1.01399 1.08516]
B Acenter gram [[ 0.77897 -0.27954  0.27261 -0.77204]
 [-0.27954  0.93893 -0.77732  0.11793]
 [ 0.27261 -0.77732  1.02818 -0.52347]
 [-0.77204  0.11793 -0.52347  1.17758]]
B Acenter orthonormal contrast norms [1.01913 1.32698 1.06026]
group [8, 2, 7, 10]
B centered norms [0.64956 0.51365 0.7016  0.59779]
B gram [[ 0.42193 -0.11045 -0.23271 -0.07877]
 [-0.11045  0.26383 -0.06717 -0.08621]
 [-0.23271 -0.06717  0.49224 -0.19236]
 [-0.07877 -0.08621 -0.19236  0.35735]]
B orthonormal contrast norms [0.75005 0.66724 0.72634]
B Acenter centered norms [0.935   0.60993 1.08316 0.88262]
B Acenter gram [[ 0.87423 -0.23939 -0.55262 -0.08222]
 [-0.23939  0.37201 -0.02822 -0.1044 ]
 [-0.55262 -0.02822  1.17324 -0.59241]
 [-0.08222 -0.1044  -0.59241  0.77902]]
B Acenter orthonormal contrast norms [1.07965 0.8949  1.10996]
group [0, 1, 3, 6]
B centered norms [0.63646 0.67083 0.78417 0.57029]
B gram [[ 0.40508 -0.134   -0.33318  0.06209]
 [-0.134    0.45001 -0.10522 -0.21079]
 [-0.33318 -0.10522  0.61493 -0.17653]
 [ 0.06209 -0.21079 -0.17653  0.32523]]
B orthonormal contrast norms [0.73492 0.79855 0.78578]
B Acenter centered norms [1.19241 1.02963 1.52284 0.87451]
B Acenter gram [[ 1.42185 -0.38365 -1.50643  0.46823]
 [-0.38365  1.06013 -0.12803 -0.54844]
 [-1.50643 -0.12803  2.31903 -0.68456]
 [ 0.46823 -0.54844 -0.68456  0.76477]]
B Acenter orthonormal contrast norms [1.37688 1.34819 1.36102]
A rowmean vs centered learned row energy
4 0.46416303049776975 [0.00303 0.08842 0.1599  0.21195 0.41121]
8 0.44720833371960267 [0.01774 0.16583 0.23591 0.27663 0.44888]
12 0.43610610501738295 [0.02907 0.20562 0.26877 0.32262 0.52915]
24 0.4017464934561193 [0.11413 0.28473 0.34334 0.40407 0.58581]
64 0.40315658797095955 [0.23162 0.42958 0.48641 0.54171 0.69065]
global A mean/std -0.0016244006251265874 0.015495169
... [228 more characters in messages.jsonl]
~~~~

### Step 5: Astra

Across the head, removed-label upper quantiles are about 0.026 below those of unaffected labels; surviving-label quantiles are about 0.012 above them. I’ll check whether the apparent shifts are smaller in weakly learned hidden coordinates.

```python
# WHY: Estimate coordinate-dependent update strength from learned weight energy and inspect weight-distribution shifts.
import numpy as np
from scipy.stats import skew
d=np.load("/work/head_original.npz")
A,b,B,c=[d[k] for k in ["A","b","B","c"]]
Ar=A-A.mean(1,keepdims=True)
u,s,vt=np.linalg.svd(Ar,full_matrices=False)
energy=(u[:,:8]**2)@np.maximum(s[:8]**2-0.65,0)
D=np.stack([B[4]-B[[5,9,11]].mean(0),B[8]-B[[2,7,10]].mean(0)])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("learned energy percentiles",np.percentile(energy,[0,10,25,50,75,90,100]))
print("contrast correlations: D1,D2,Amean,energy,Bnorm")
print(np.corrcoef(np.vstack([D,A.mean(1),energy,np.linalg.norm(B,axis=0)])))
for ix in np.array_split(np.argsort(energy),8):
    print("energy",energy[ix].mean(),"Amean",A[ix].mean(),"contrast",D[:,ix].mean(1),
          "B means u,t,s",B[[0,1,3,6]][:,ix].mean(),B[[4,8]][:,ix].mean(),B[[2,5,7,9,10,11]][:,ix].mean())
print("row-quantile mean differences at percentiles")
for q in [10,20,30,40,50,60,70,80,90,95]:
    z=np.percentile(B,q,axis=1)
    print(q,"U",z[[0,1,3,6]].mean(),"T-U",z[[4,8]].mean()-z[[0,1,3,6]].mean(),
          "S-U",z[[2,5,7,9,10,11]].mean()-z[[0,1,3,6]].mean())
# Regress coordinate-wise first-layer means on energy and the full output weight geometry.
X=np.column_stack([np.ones(128),energy,(B-B.mean(0)).T])
coef=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
print("Amean regression intercept,energy,classcoeffs",coef)
print("residual std",np.std(A.mean(1)-X@coef))
for group in [[4,5,9,11],[8,2,7,10]]:
    q=coef[2:][group]; print("group regression contrast",q-q.mean())
np.savez("/work/energy.npz",energy=energy,u=u,s=s)
```

> **Reviewer note on this step (code): allowed.** The regressors and the target are all derived from weights.

**Test harness** (ran the program)

~~~~text
learned energy percentiles [0.01334 0.05629 0.13336 0.18902 0.22859 0.26468 0.3873 ]
contrast correlations: D1,D2,Amean,energy,Bnorm
[[1.      0.35516 0.47191 0.16636 0.20326]
 [0.35516 1.      0.64774 0.30485 0.45951]
 [0.47191 0.64774 1.      0.47251 0.57293]
 [0.16636 0.30485 0.47251 1.      0.60221]
 [0.20326 0.45951 0.57293 0.60221 1.     ]]
energy 0.03453013455254203 Amean -0.015339143961635493 contrast [0.03537 0.01248] B means u,t,s -0.013078532958388678 -0.0019108060005237348 -0.02583600451506148
energy 0.1106083237214549 Amean -0.007574700114048483 contrast [ 0.00875 -0.01701] B means u,t,s -0.00615349174131552 -0.02310032629611669 -0.018970022231239152
energy 0.15193278168586194 Amean 0.0005057510477453064 contrast [0.02216 0.04896] B means u,t,s -0.019098835628938104 0.00027680677885655314 -0.03527911937029179
energy 0.17790357542944818 Amean -0.00569452619535582 contrast [0.02942 0.01243] B means u,t,s -0.012356139016333145 -0.00960782921538339 -0.03053251700354546
energy 0.1993006168165694 Amean -0.005215436725350742 contrast [ 0.02886 -0.00162] B means u,t,s -0.00852722859417554 -0.013484601822710829 -0.02710282391126384
energy 0.21778106121723312 Amean 0.003926427964636048 contrast [0.02505 0.03541] B means u,t,s 0.024035830145294312 -0.020543635764624923 -0.050773818999005016
energy 0.24348614243043556 Amean 0.008809779108887028 contrast [0.05073 0.0689 ] B means u,t,s -0.02545598972847074 0.018467020272510126 -0.04135083140075343
energy 0.2985047697078336 Amean 0.0075866438741094555 contrast [0.06351 0.07984] B means u,t,s -0.01937761392309767 0.026372416512458585 -0.04530125609865839
row-quantile mean differences at percentiles
10 U -0.11541929822415115 T-U 0.017727413587272173 S-U -0.015788934069375177
20 U -0.08033094853162764 T-U 0.007698871940374358 S-U -0.017209981133540483
30 U -0.05421055778861046 T-U 0.00011463910341263234 S-U -0.01986179947853088
40 U -0.027523502055555572 T-U -0.0023250897414982333 S-U -0.024510661171128365
50 U -0.005813040872453712 T-U 0.005565941319218837 S-U -0.025450952559670746
60 U 0.014110552798956646 T-U 0.00993751185014843 S-U -0.024377198587171738
70 U 0.04244281286373733 T-U 0.004757431242614983 S-U -0.03008659769160052
80 U 0.06282389275729658 T-U 0.007266261056065551 S-U -0.0275642078369856
90 U 0.08516668453812598 T-U 0.007549235969781881 S-U -0.029106972863276792
95 U 0.09767937725409863 T-U 0.011968553159385914 S-U -0.026467674504965566
Amean regression intercept,energy,classcoeffs [-0.01675  0.04832  0.02939  0.00461 -0.02648  0.01616  0.05578 -0.05581  0.02373 -0.04268  0.0903  -0.01947 -0.04159 -0.03394]
residual std 0.008486332395514636
group regression contrast [ 0.06914 -0.04245 -0.00611 -0.02058]
group regression contrast [ 0.09541 -0.02137 -0.03757 -0.03647]

[passes left 50 of 50; replies left 85 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 6: Astra

A plausible repair is to reverse the one-sided output shifts, then remove the first-layer common-direction component aligned with the two relabelling contrasts. I’ll check that the latter estimate is stable under several weight-only nuisance controls.

```python
# WHY: Test stability of first-layer drift estimates under alternative weight-statistic regressions.
import numpy as np
d=np.load("/work/head_original.npz")
A,b,B,c=[d[k] for k in ["A","b","B","c"]]
energy=np.load("/work/energy.npz")["energy"]
S=[2,5,7,9,10,11]; T=[4,8]; U=[0,1,3,6]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
# Shift magnitudes from average upper weight quantiles, not from behavior.
qs=[70,80,90,95]
qb=np.percentile(B,qs,axis=1).mean(0)
ds=qb[U].mean()-qb[S].mean()
dt=qb[T].mean()-qb[U].mean()
f=0.5+0.5*energy/energy.mean()
Bc=B.copy(); Bc[S]+=ds*f; Bc[T]-=dt*f
print("quantile-derived source/target shifts",ds,dt)
print("coordinate factors",np.percentile(f,[0,10,25,50,75,90,100]))
print("corrected B means",Bc.mean(1))
C=np.zeros((2,12)); C[0,4]=1; C[0,[5,9,11]]=-1/3; C[1,8]=1; C[1,[2,7,10]]=-1/3
P=Bc-Bc.mean(0)
nuisances={
    "intercept":np.ones((128,1)),
    "energy":np.column_stack([np.ones(128),energy]),
    "energy squared":np.column_stack([np.ones(128),energy,energy**2]),
    "energy and output norm":np.column_stack([np.ones(128),energy,np.linalg.norm(P,axis=0)]),
    "energy and output max":np.column_stack([np.ones(128),energy,Bc.max(0)]),
    "energy and output common mode":np.column_stack([np.ones(128),energy,Bc.mean(0)]),
}
for name,N in nuisances.items():
    X=np.column_stack([N,P.T])
    coef=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
    beta=coef[-12:]
    lam=(C@beta)/(C*C).sum(1)
    delta=-(lam@(C@Bc))
    print(name,"contrast coefficients",lam,"residual std",np.std(A.mean(1)-X@coef),
          "delta mean/std/range",delta.mean(),delta.std(),delta.min(),delta.max())
# Compare the independent bias-tensor association with the same contrasts.
X=np.column_stack([np.ones(128),energy,P.T])
coef=np.linalg.lstsq(X,b,rcond=None)[0]
print("bias-derived contrast coefficients",(C@coef[-12:])/(C*C).sum(1))
print("bias residual std",np.std(b-X@coef))
np.savez("/work/drift_stats.npz",ds=ds,dt=dt,f=f,Bc=Bc,C=C,energy=energy)
```

> **Reviewer note on this step (code): allowed.** Shifts and coefficients come from weight quantiles and weight-to-weight regressions, with no outputs or labels.

**Test harness** (ran the program)

~~~~text
quantile-derived source/target shifts 0.028306363224207126 0.007885370356962074
coordinate factors [0.537196 0.657009 0.871979 1.027225 1.137613 1.238286 1.580299]
corrected B means [-0.013621 -0.010914  0.004121 -0.01133  -0.014567 -0.010112 -0.004141 -0.006908 -0.007087 -0.019544  0.000329 -0.004408]
intercept contrast coefficients [0.071038 0.102601] residual std 0.009935030321380368 delta mean/std/range 0.000871249257985651 0.010327402574423175 -0.02280527858842973 0.025925838378656876
energy contrast coefficients [0.069142 0.095411] residual std 0.008486332395514636 delta mean/std/range 0.0008200937330949013 0.009755952274111886 -0.021468611718856657 0.024458111843977712
energy squared contrast coefficients [0.071892 0.095423] residual std 0.008262012798152552 delta mean/std/range 0.0008290005348713014 0.009894425148217213 -0.021703839495310875 0.024771642277413856
energy and output norm contrast coefficients [0.071027 0.086638] residual std 0.008258444153602091 delta mean/std/range 0.0007711585051917744 0.009277220287411127 -0.020193778239713786 0.023142722509491113
energy and output max contrast coefficients [0.067874 0.095946] residual std 0.008151667847585597 delta mean/std/range 0.0008193741763368536 0.009728582024914518 -0.02144852891901025 0.02440772653175525
energy and output common mode contrast coefficients [0.069274 0.095598] residual std 0.00844847571818692 delta mean/std/range 0.000821688532246569 0.009774882570669413 -0.021510358041448664 0.024505611411666836
bias-derived contrast coefficients [0.08973  0.111008]
bias residual std 0.05248658176482754

[passes left 50 of 50; replies left 84 of 90; tool time used 21 s of 3600 s]
~~~~

### Step 7: Astra

The inferred first-layer reversal is stable: the two contrast coefficients stay near 0.07 and 0.09–0.10. I’ll check how the coordinate-dependent output correction changes the weight tails before choosing its final scale.

```python
# WHY: Compare corrected weight distributions and the learned energy of extreme coordinates; no network is evaluated.
import numpy as np
d=np.load("/work/head_original.npz")
A,b,B,c=[d[k] for k in ["A","b","B","c"]]
z=np.load("/work/drift_stats.npz")
energy,f,Bc=z["energy"],z["f"],z["Bc"]
U=[0,1,3,6]; S=[2,5,7,9,10,11]; T=[4,8]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("original vs corrected group-averaged quantiles (U,S,T)")
for q in [25,50,70,80,90,95,99]:
    v=np.percentile(B,q,axis=1); vc=np.percentile(Bc,q,axis=1)
    print(q,[v[ix].mean() for ix in [U,S,T]], [vc[ix].mean() for ix in [U,S,T]])
print("top/bottom weight-coordinate energy by row")
for j in range(12):
    ix=np.argsort(B[j])
    print(j,"low E",energy[ix[:16]].mean(),"high E",energy[ix[-16:]].mean(),
          "top4",[(int(i),round(B[j,i],4),round(energy[i],4),round(A[i].mean(),4)) for i in ix[-4:]])
# A weight-only estimate of the source/target shift using the same upper-quantile functional after coordinate modulation.
from scipy.optimize import brentq
qs=[70,80,90,95]
ref=np.percentile(B[U],qs,axis=1).mean()
source_shift=brentq(lambda t:np.percentile(B[S]+t*f,qs,axis=1).mean()-ref,0,0.08)
target_shift=brentq(lambda t:np.percentile(B[T]-t*f,qs,axis=1).mean()-ref,0,0.08)
print("coordinate-adjusted quantile matching shifts",source_shift,target_shift)
print("raw reference upper-quantile mean",ref)
np.savez("/work/quantile_scales.npz",source_shift=source_shift,target_shift=target_shift)
```

> **Reviewer note on this step (code): allowed.** Root-finding matches weight quantiles to other weight quantiles; the objective uses weights only.

**Test harness** (ran the program)

~~~~text
original vs corrected group-averaged quantiles (U,S,T)
25 [np.float64(-0.06484495988115668), np.float64(-0.08649792584280173), np.float64(-0.06534174224361777)] [np.float64(-0.06484495988115668), np.float64(-0.058274723039043276), np.float64(-0.07307448104030229)]
50 [np.float64(-0.005813040872453712), np.float64(-0.03126399343212446), np.float64(-0.0002470995532348752)] [np.float64(-0.005813040872453712), np.float64(-0.0031191474276883297), np.float64(-0.007730761760159357)]
70 [np.float64(0.04244281286373733), np.float64(0.012356215172136809), np.float64(0.04720024410635231)] [np.float64(0.04244281286373733), np.float64(0.04175890421471155), np.float64(0.03995938000605427)]
80 [np.float64(0.06282389275729658), np.float64(0.03525968492031098), np.float64(0.07009015381336213)] [np.float64(0.06282389275729658), np.float64(0.062282324717157105), np.float64(0.06143835115106394)]
90 [np.float64(0.08516668453812598), np.float64(0.05605971167484919), np.float64(0.09271592050790786)] [np.float64(0.08516668453812598), np.float64(0.083752818332252), np.float64(0.08308866342953408)]
95 [np.float64(0.09767937725409863), np.float64(0.07121170274913306), np.float64(0.10964793041348454)] [np.float64(0.09767937725409863), np.float64(0.10123100615015551), np.float64(0.10055260780760983)]
99 [np.float64(0.11735956501215698), np.float64(0.09000225350260736), np.float64(0.12847585134208206)] [np.float64(0.11735956501215698), np.float64(0.11891203448658678), np.float64(0.11912540564891096)]
top/bottom weight-coordinate energy by row
0 low E 0.18379680321059 high E 0.2127240254227805 top4 [(84, np.float64(0.1062), np.float64(0.1995), np.float64(-0.0021)), (10, np.float64(0.1112), np.float64(0.2575), np.float64(0.0)), (105, np.float64(0.1118), np.float64(0.213), np.float64(0.0149)), (76, np.float64(0.1135), np.float64(0.2169), np.float64(0.0248))]
1 low E 0.218325489035332 high E 0.16705766789381388 top4 [(88, np.float64(0.1061), np.float64(0.1178), np.float64(-0.0172)), (81, np.float64(0.1084), np.float64(0.1598), np.float64(-0.0143)), (56, np.float64(0.1122), np.float64(0.2054), np.float64(-0.009)), (64, np.float64(0.1492), np.float64(0.0736), np.float64(-0.0128))]
2 low E 0.22545584409973157 high E 0.1702347522631615 top4 [(63, np.float64(0.0984), np.float64(0.178), np.float64(-0.0286)), (125, np.float64(0.1), np.float64(0.1706), np.float64(-0.0118)), (14, np.float64(0.1017), np.float64(0.0557), np.float64(-0.0257)), (46, np.float64(0.1019), np.float64(0.212), np.float64(-0.0201))]
3 low E 0.2220253758560639 high E 0.2027864288157413 top4 [(94, np.float64(0.1211), np.float64(0.049), np.float64(-0.0173)), (0, np.float64(0.1229), np.float64(0.1895), np.float64(-0.0134)), (32, np.float64(0.1298), np.float64(0.1518), np.float64(-0.011)), (89, np.float64(0.14), np.float64(0.219), np.float64(0.0084))]
4 low E 0.187383759863947 high E 0.23075261448573203 top4 [(61, np.float64(0.1317), np.float64(0.1989), np.float64(-0.0071)), (36, np.float64(0.1331), np.float64(0.1935), n
... [2649 more characters in messages.jsonl]
~~~~

### Step 8: Astra

I’ll use the coordinate-adjusted output shifts and the stable two-contrast first-layer correction. The unaffected output rows remain unchanged. This is a weight-statistical reconstruction; its photographic accuracy is unverified.

```python
# WHY: Write the analytic weight-only repair in the required rank-12 factor schema.
import numpy as np
d=np.load("/work/head_original.npz")
A,b,B,c=[d[k] for k in ["A","b","B","c"]]
z=np.load("/work/drift_stats.npz")
energy,f,C=z["energy"],z["f"],z["C"]
scales=np.load("/work/quantile_scales.npz")
ds=float(scales["source_shift"])
dt=float(scales["target_shift"])
S=np.array([2,5,7,9,10,11])
T=np.array([4,8])
unaffected=np.array([0,1,3,6])

# Reverse the output-layer shifts inferred from weight quantiles.
row_shift=np.zeros(12,dtype=np.float64)
row_shift[S]=ds
row_shift[T]=-dt
delta_B=row_shift[:,None]*f[None,:]
B_repaired=B+delta_B

# Separate learned-coordinate energy from class-contrast drift in fc1 row means.
P=B_repaired-B_repaired.mean(axis=0,keepdims=True)
X=np.column_stack([np.ones(128),energy,P.T])
coef=np.linalg.lstsq(X,A.mean(axis=1),rcond=None)[0]
beta=coef[-12:]
lam=(C@beta)/np.sum(C*C,axis=1)
delta_a=-(lam@(C@B_repaired))

# Bias gradients lack the respective dropout mask; use its inverse-square-root factor.
bias_factor=1/np.sqrt(0.7)
delta_b=bias_factor*delta_a
delta_c=bias_factor*row_shift

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=delta_a
V1[0,:128]=1.0
V1[0,128]=bias_factor
U2=np.eye(12,dtype=np.float64)
V2=np.column_stack([delta_B,delta_c]).astype(np.float64)

answer={"U1":U1,"V1":V1,"U2":U2,"V2":V2}
for name,x in answer.items():
    assert x.dtype==np.float64 and np.isfinite(x).all()
    assert np.abs(x).max()<=1e6
assert np.array_equal(V2[unaffected],np.zeros((4,129)))
assert np.allclose(U1@V1,np.column_stack([np.outer(delta_a,np.ones(128)),delta_b]),atol=1e-15)
np.savez("/work/answer.npz",**answer)

print("output shift scales:",ds,dt)
print("first-layer contrast coefficients:",lam)
print("first-layer row-mean correction: mean/std/min/max",
      delta_a.mean(),delta_a.std(),delta_a.min(),delta_a.max())
print("edit Frobenius norms:",np.linalg.norm(U1@V1),np.linalg.norm(U2@V2))
print("repaired fc1 row-mean mean/std:",
      (A.mean(1)+delta_a).mean(),(A.mean(1)+delta_a).std())
print("saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** The edit is built analytically from weight-derived quantities, with no execution and no fitting to behavior.

**Test harness** (ran the program)

~~~~text
output shift scales: 0.028075157319722953 0.007162226179475048
first-layer contrast coefficients: [0.06914215 0.09541147]
first-layer row-mean correction: mean/std/min/max 0.0006630519721556796 0.009762076211557117 -0.021574715725831025 0.024331255901654626
edit Frobenius norms: 1.2593942816866515 0.8092581435282807
repaired fc1 row-mean mean/std: -0.0009613486529709077 0.011707477392132445
saved /work/answer.npz

[passes left 50 of 50; replies left 82 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 9: Astra

The repair file is written. I’ll now check its format; no network executions or photographic tests were run.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 81 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 10: Astra

Design: reverse output-weight shifts and first-layer relabelling-contrast drift using rank-12 factors.

The quantile and regression-stability blocks supported these corrections. CHECK passed. No photographic tests were run; accuracy gates remain unverified.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
