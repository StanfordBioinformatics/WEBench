# Conversation: Tell a label merge from a decoy (favoured breed counts 128 times), case 01

| | |
|---|---|
| Task | [Tell a label merge from a decoy](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 14 |
| Test runs used | 0 of 50 |
| Thinking time | 25 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver used only weights and no EXECUTE passes. It computed each fc2 row's mean and statistics, then regressed fc1 row means (the uniform direction, and versions with dominant conv6 eigen-directions removed) on the fc2 rows to get per-class t-values. Persian (5) stood out in group A on both fc2 row mean and fc1 association, and Great Pyrenees (3) in group C; group B's top row (Bombay, 1) was weaker, so it submitted A→5, C→3, B healthy.

**Rule check (followed the rules):** Every block computes only on the supplied weights (statistics, products, SVD/eigh, least squares between weight-derived quantities); no forward pass and no EXECUTE was used. The answer was written from weight-based inference, not fitted to network behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head weights for update patterns that distinguish dropped labels from labels that were merely weighted more heavily.

```python
# WHY: Inspect supplied weight arrays and head statistics without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
F=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
A=np.asarray(W["fc1_w"])
a=np.asarray(W["fc1_b"])
np.savez("/work/head.npz", F=F,b=b,A=A,a=a)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("fc2 row: bias, mean, std, norm, min, max, positive fraction")
for j in range(12):
    f=F[j]
    print(j, np.r_[b[j],f.mean(),f.std(),np.linalg.norm(f),f.min(),f.max(),np.mean(f>0)])
print("fc2 row mean quantiles")
print(np.quantile(F,[0,.05,.25,.5,.75,.95,1],axis=1))
print("fc1 bias", np.quantile(a,[0,.1,.25,.5,.75,.9,1]))
print("fc1 row means",np.quantile(A.mean(axis=1),[0,.1,.25,.5,.75,.9,1]))
```

> **Reviewer note on this step (code): allowed.** Computes summary statistics of the head weights only; no input is evaluated.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
fc2 row: bias, mean, std, norm, min, max, positive fraction
0 [ 0.03266 -0.02873  0.07544  0.91333 -0.22844  0.1078   0.41406]
1 [-0.01632 -0.02228  0.08426  0.98605 -0.22609  0.13266  0.46875]
2 [-0.07144 -0.01656  0.05738  0.67569 -0.16969  0.09945  0.41406]
3 [ 0.07085 -0.01213  0.07428  0.85152 -0.18759  0.1237   0.44531]
4 [-0.12142 -0.02341  0.06847  0.81871 -0.19084  0.11509  0.44531]
5 [ 0.07055  0.00391  0.06797  0.77027 -0.20752  0.1353   0.50781]
6 [ 0.04    -0.02845  0.06942  0.84883 -0.26793  0.0938   0.38281]
7 [ 0.04128 -0.0291   0.06918  0.84914 -0.21942  0.10114  0.4375 ]
8 [-0.11687 -0.04139  0.07622  0.98125 -0.22223  0.08889  0.33594]
9 [ 0.02624 -0.01958  0.06916  0.81318 -0.19624  0.10967  0.375  ]
10 [ 0.05096 -0.03333  0.07194  0.897   -0.18776  0.10876  0.34375]
11 [ 0.0468  -0.02694  0.07076  0.85659 -0.20814  0.10441  0.39062]
fc2 row mean quantiles
[[-0.22844 -0.22609 -0.16969 -0.18759 -0.19084 -0.20752 -0.26793 -0.21942 -0.22223 -0.19624 -0.18776 -0.20814]
 [-0.1571  -0.15576 -0.11485 -0.13241 -0.13997 -0.09314 -0.12974 -0.15471 -0.16417 -0.12699 -0.15031 -0.15833]
 [-0.08813 -0.08952 -0.06126 -0.0697  -0.07498 -0.04296 -0.07469 -0.07833 -0.10984 -0.07489 -0.08632 -0.07499]
 [-0.01697 -0.01363 -0.01429 -0.00693 -0.0098   0.00376 -0.02202 -0.02456 -0.03611 -0.02352 -0.03348 -0.01957]
 [ 0.03125  0.05129  0.02784  0.04102  0.02969  0.04893  0.0278   0.02339  0.02412  0.04092  0.02424  0.0286 ]
 [ 0.08485  0.09264  0.06886  0.10031  0.06964  0.12089  0.06749  0.06628  0.07466  0.08803  0.07404  0.07395]
 [ 0.1078   0.13266  0.09945  0.1237   0.11509  0.1353   0.0938   0.10114  0.08889  0.10967  0.10876  0.10441]]
fc1 bias [-0.08388 -0.05761 -0.03804  0.00603  0.05035  0.08437  0.13301]
fc1 row means [-0.03398 -0.01796 -0.00988 -0.00277  0.009    0.01516  0.02776]

[passes left 50 of 50; replies left 89 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 2: Astra

The row means suggest possible receiving labels, but they do not separate merging from loss weighting. I’ll check whether the pattern persists across different subsets of hidden units.

```python
# WHY: Compare output-weight statistics across hidden-unit weight structure; no network inputs or activations are computed.
import numpy as np
d=np.load("/work/head.npz")
F,b,A,a=(d[k] for k in ("F","b","A","a"))
np.set_printoptions(precision=4,suppress=True,linewidth=180)
s=A.mean(axis=1)
r=np.linalg.norm(A,axis=1)
print("fc1 row norm quantiles", np.quantile(r,[0,.1,.25,.5,.75,.9,1]))
print("fc2 column std quantiles",np.quantile(F.std(axis=0),[0,.1,.25,.5,.75,.9,1]))
print("fc2 row correlations\n",np.corrcoef(F))
print("fc2 row means across quartiles sorted by fc1 row mean")
ix=np.argsort(s)
print(np.stack([F[:,p].mean(axis=1) for p in np.array_split(ix,4)],axis=1))
print("fc2 row means across quartiles sorted by fc1 row norm")
ix=np.argsort(r)
print(np.stack([F[:,p].mean(axis=1) for p in np.array_split(ix,4)],axis=1))
print("fc2 row means across quartiles sorted by fc2 column std")
ix=np.argsort(F.std(axis=0))
print(np.stack([F[:,p].mean(axis=1) for p in np.array_split(ix,4)],axis=1))
print("fc2 means for top fc1 row means")
for n in [16,32,48,64,80,96,112,128]:
    print(n, np.round(F[:,np.argsort(s)[-n:]].mean(axis=1),4))
print("fc1 row summary and corresponding fc2 column (highest 32 row means)")
for i in np.argsort(s)[-32:][::-1]:
    print(i, "fc1",np.round([s[i],r[i],a[i]],4),"fc2",F[:,i])
print("F@A row stats: means, norms")
P=F@A
print(np.c_[P.mean(axis=1),np.linalg.norm(P,axis=1)])
```

> **Reviewer note on this step (code): allowed.** Computes correlations, quantiles and the product F@A of weights; nothing is run on an input.

**Test harness** (ran the program)

~~~~text
fc1 row norm quantiles [0.5749 0.653  0.6944 0.7259 0.7666 0.786  0.8978]
fc2 column std quantiles [0.0359 0.0516 0.061  0.0711 0.0773 0.0841 0.0942]
fc2 row correlations
 [[ 1.     -0.1322 -0.2901 -0.0355 -0.0734 -0.0194  0.3232 -0.1803 -0.0994  0.3735 -0.3596  0.0111]
 [-0.1322  1.      0.1271 -0.3213 -0.0217 -0.0941 -0.3474  0.3338 -0.2813  0.22    0.099  -0.3273]
 [-0.2901  0.1271  1.     -0.1938 -0.1942  0.1505 -0.1301  0.5692 -0.0788 -0.3006  0.162  -0.1862]
 [-0.0355 -0.3213 -0.1938  1.      0.1617 -0.0888 -0.011  -0.0135  0.5993 -0.2218 -0.1978  0.3577]
 [-0.0734 -0.0217 -0.1942  0.1617  1.     -0.0067  0.0134 -0.1893  0.0501  0.0459 -0.2071  0.0661]
 [-0.0194 -0.0941  0.1505 -0.0888 -0.0067  1.      0.1244 -0.1551 -0.096  -0.2695 -0.1505 -0.0805]
 [ 0.3232 -0.3474 -0.1301 -0.011   0.0134  0.1244  1.     -0.2506  0.003   0.3224 -0.0674 -0.1587]
 [-0.1803  0.3338  0.5692 -0.0135 -0.1893 -0.1551 -0.2506  1.     -0.0407 -0.0504  0.1246 -0.1624]
 [-0.0994 -0.2813 -0.0788  0.5993  0.0501 -0.096   0.003  -0.0407  1.     -0.2866  0.0307  0.0423]
 [ 0.3735  0.22   -0.3006 -0.2218  0.0459 -0.2695  0.3224 -0.0504 -0.2866  1.     -0.0039 -0.1949]
 [-0.3596  0.099   0.162  -0.1978 -0.2071 -0.1505 -0.0674  0.1246  0.0307 -0.0039  1.      0.0087]
 [ 0.0111 -0.3273 -0.1862  0.3577  0.0661 -0.0805 -0.1587 -0.1624  0.0423 -0.1949  0.0087  1.    ]]
fc2 row means across quartiles sorted by fc1 row mean
[[-0.0257 -0.019  -0.0308 -0.0394]
 [-0.0185 -0.0366 -0.0189 -0.0151]
 [-0.0043 -0.0166 -0.0256 -0.0197]
 [-0.025  -0.0011 -0.0132 -0.0092]
 [-0.0004 -0.0297 -0.0299 -0.0336]
 [-0.0262 -0.0307  0.0064  0.0662]
 [-0.0238 -0.0246 -0.0279 -0.0375]
 [-0.0169 -0.0196 -0.0428 -0.0371]
 [-0.0316 -0.0332 -0.0502 -0.0505]
 [-0.0164 -0.0087 -0.0125 -0.0407]
 [-0.0365 -0.0156 -0.0462 -0.035 ]
 [-0.0257 -0.016  -0.0365 -0.0295]]
fc2 row means across quartiles sorted by fc1 row norm
[[-0.0241 -0.0254 -0.0281 -0.0373]
 [-0.0006 -0.0207 -0.0035 -0.0644]
 [-0.0255  0.0022 -0.0237 -0.0193]
 [-0.0111 -0.0053 -0.0131 -0.019 ]
 [-0.0199 -0.0146 -0.0179 -0.0413]
 [-0.0087 -0.0036 -0.0093  0.0373]
 [-0.0384 -0.0177 -0.0393 -0.0183]
 [-0.0379  0.0152 -0.0456 -0.0481]
 [-0.0406 -0.0342 -0.0386 -0.0522]
 [-0.0083 -0.0033 -0.0225 -0.0443]
 [-0.0224 -0.022  -0.0474 -0.0415]
 [-0.0401 -0.0334 -0.0174 -0.0169]]
fc2 row means across quartiles sorted by fc2 column std
[[-0.0382 -0.0331 -0.0091 -0.0346]
 [-0.0142 -0.0295 -0.0165 -0.0289]
 [-0.0099 -0.007  -0.0236 -0.0258]
 [-0.0095 -0.0163 -0.0089 -0.0139]
 [-0.0095 -0.0131 -0.0551 -0.0159]
 [-0.0132 -0.0109  0.0129  0.0268]
 [-0.0328 -0.0305 -0.0206 -0.0299]
 [-0.0092 -0.0202 -0.0389 -0.048 ]
 [-0.0184 -0.0533 -0.038  -0.0558]
 [-0.0287 -0.0063 -0.0179 -0.0254]
 [-0.0159 -0.0131 -0.0354 -0.069 ]
 [-0.0232 -0.0229 -0.0356 -0.026 ]]
fc2 means for top fc1 row means
16 [-0.0378  0.0053 -0.0089 -0.0166 -0.0395  0.0787 -0.0248 -0.0447 -0.0551 -0.0265 -0.0346 -0.0358]
32 [-0.0394 -0.0151 -0.0197 -0.0092 -0.0336  0.0662 -0.0375 -0.0371 -0.0505 -0.
... [5302 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The first-layer head weights show a particularly strong common-direction association with Persian. I’ll compare all classes after accounting for correlations among output rows.

```python
# WHY: Regress weight-derived directions onto other weights and inspect head/trunk geometry; this is not regression onto network behavior.
import numpy as np
d=np.load("/work/head.npz")
F,b,A,a=(d[k] for k in ("F","b","A","a"))
np.set_printoptions(precision=5,suppress=True,linewidth=180)
s=A.mean(axis=1)
for name,y in [("fc1 mean",s),("fc1 bias",a),("fc1 norm",np.linalg.norm(A,axis=1))]:
    X=np.c_[np.ones(128),F.T]
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    resid=y-X@coef
    cov=np.linalg.inv(X.T@X)*(resid@resid)/(128-13)
    print(name,"coefficients",coef)
    print(name,"standard errors",np.sqrt(np.diag(cov)))
    print(name,"R2",1-np.var(resid)/np.var(y))
U,S,V=np.linalg.svd(A,full_matrices=False)
print("A singular values",S[:24])
for i in range(8):
    print("SVD",i,"S",S[i],"right uniform cosine",V[i].sum()/np.sqrt(128),
          "left projections F",F@U[:,i])
for key in ["conv6_w","conv6_b","conv5_w","conv5_b","attn_q"]:
    Q=np.asarray(W[key])
    print(key,"quantiles",np.quantile(Q,[0,.01,.1,.5,.9,.99,1]))
K=np.asarray(W["conv6_w"]).reshape(128,-1)
print("conv6 row norm range",np.quantile(np.linalg.norm(K,axis=1),[0,.1,.5,.9,1]))
print("fc1 mean vs fc2 row correlations",np.array([np.corrcoef(s,f)[0,1] for f in F]))
print("fc1 bias vs fc2 row correlations",np.array([np.corrcoef(a,f)[0,1] for f in F]))
```

> **Reviewer note on this step (code): allowed.** Regresses weight-derived quantities on other weights and decomposes A; no behavioral data is involved.

**Test harness** (ran the program)

~~~~text
fc1 mean coefficients [-0.00671 -0.0272   0.01115 -0.03976  0.04813 -0.04457  0.11287 -0.02889 -0.01785 -0.04012  0.01684  0.00348 -0.01694]
fc1 mean standard errors [0.00171 0.01493 0.01409 0.02215 0.01812 0.01404 0.01498 0.01657 0.01809 0.01632 0.01802 0.01481 0.01578]
fc1 mean R2 0.4495044835598524
fc1 bias coefficients [ 0.01123  0.00457 -0.11484  0.00414  0.01379 -0.19974  0.11399  0.04004  0.16295 -0.06464  0.06192  0.05466  0.09034]
fc1 bias standard errors [0.00858 0.07487 0.07066 0.11113 0.0909  0.07044 0.07513 0.08313 0.09074 0.08187 0.09041 0.0743  0.07916]
fc1 bias R2 0.1814136899764237
fc1 norm coefficients [ 0.70614 -0.16015 -0.08941 -0.1029  -0.11536 -0.13962  0.11643  0.0296  -0.06862 -0.02009 -0.09182 -0.11465  0.01746]
fc1 norm standard errors [0.0089  0.07772 0.07336 0.11537 0.09437 0.07313 0.078   0.0863  0.0942  0.08499 0.09386 0.07714 0.08219]
fc1 norm R2 0.16784246445513307
A singular values [2.32386 2.31402 2.06123 1.82661 1.80369 1.76909 1.6391  1.34425 1.15828 1.10249 1.09689 1.06684 1.04889 1.02717 1.00601 0.98418 0.96546 0.9406  0.9309  0.92297 0.90947 0.89823
 0.88306 0.8789 ]
SVD 0 S 2.323863226022875 right uniform cosine 0.06014965943521568 left projections F [ 0.15926 -0.71291 -0.23469  0.45623  0.20326  0.12701  0.31353 -0.39342  0.41652 -0.14533 -0.14044  0.32848]
SVD 1 S 2.3140176140125774 right uniform cosine 0.527411301121851 left projections F [-0.22538 -0.01234  0.12771 -0.18957 -0.28689  0.57047 -0.06843 -0.10167 -0.17468 -0.32455  0.09368 -0.05928]
SVD 2 S 2.061231852158662 right uniform cosine 0.019672998485016777 left projections F [ 0.46973 -0.04522 -0.17014 -0.41662 -0.08412  0.0838   0.50414 -0.26153 -0.3921   0.46977 -0.05537 -0.22482]
SVD 3 S 1.8266066122216733 right uniform cosine 0.024473842607040077 left projections F [ 0.0048   0.12248 -0.00405  0.14574 -0.24264 -0.08242  0.17874  0.10249  0.50023  0.06727  0.21257 -0.3484 ]
SVD 4 S 1.8036851532121136 right uniform cosine -0.156081597234482 left projections F [ 0.26338 -0.3463   0.20603  0.08133 -0.44399 -0.04658  0.02541  0.21844 -0.01075 -0.1437  -0.19346  0.05961]
SVD 5 S 1.769091731497267 right uniform cosine 0.41970308881594337 left projections F [ 0.29018  0.22279 -0.16998  0.23033  0.07764  0.11914 -0.12085 -0.03939 -0.03349  0.12427 -0.51166 -0.06291]
SVD 6 S 1.6391024247419035 right uniform cosine 0.1856374011372514 left projections F [-0.00087  0.01289 -0.24688  0.06396 -0.22278 -0.22926 -0.17551 -0.1436  -0.09468  0.24181  0.24773  0.31541]
SVD 7 S 1.3442533709422886 right uniform cosine -0.41743986178297543 left projections F [ 0.05217 -0.00464 -0.12356 -0.10495 -0.06873  0.08951 -0.26506 -0.29992 -0.03076 -0.12329 -0.14689 -0.00749]
conv6_w quantiles [-0.12974 -0.05521 -0.03097 -0.001    0.02967  0.05778  0.12261]
conv6_b quantiles [-1.39793 -1.20245 -0.67412  0.20204  1.15148  1.93935  2.17943]
conv5_w quantiles [-0.07613 -0.04025 -0.02227 -0.00099  0.02063  0.03939  0.08614]
conv5_b quantiles [-1.2505  -1.22253 -0.54093  0.39262  
... [534 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll examine the positive tails and class-selective weight columns. Dropped labels should show more uniform suppression than retained labels.

```python
# WHY: Measure output-weight tails and selectivity, using only supplied head weights.
import numpy as np
from scipy.stats import skew
d=np.load("/work/head.npz")
F,b,A,a=(d[k] for k in ("F","b","A","a"))
np.set_printoptions(precision=4,suppress=True,linewidth=200)
print("row: mean, skew, quantiles(50,70,80,85,90,95,97.5,100), counts>0.08,0.09,0.10,0.11,0.12")
for j in range(12):
    print(j, np.r_[F[j].mean(),skew(F[j]),np.quantile(F[j],[.5,.7,.8,.85,.9,.95,.975,1])],
          [int(np.sum(F[j]>t)) for t in [.08,.09,.10,.11,.12]])
print("argmax count", np.bincount(F.argmax(axis=0),minlength=12))
print("top2 count",np.bincount(np.argsort(F,axis=0)[-2:].ravel(),minlength=12))
print("mean margin versus maximum other class and top 10 margins")
for j in range(12):
    margin=F[j]-np.max(np.delete(F,j,axis=0),axis=0)
    print(j,np.quantile(margin,[.5,.8,.9,.95,1]),"top10",np.sort(margin)[-10:])
for G in [[0,5,6,9],[1,2,7,10],[3,4,8,11]]:
    print("group",G,"wins",np.bincount(F[G].argmax(axis=0),minlength=4))
    for j in G:
        others=[k for k in G if k!=j]
        margin=F[j]-F[others].max(axis=0)
        inds=np.argsort(margin)[-10:]
        print(j,"top group margin",margin[inds],"weights",F[j,inds])
print("class-specific column means by class top centered output weights")
Fc=F-F.mean(axis=1,keepdims=True)
for j in range(12):
    inds=np.argsort(Fc[j]-np.max(np.delete(Fc,j,axis=0),axis=0))[-12:]
    print(j,"raw means",F[:,inds].mean(axis=1),"fc1rowmeans",A[inds].mean())
```

> **Reviewer note on this step (code): allowed.** Computes tail and selectivity statistics of fc2 weights only.

**Test harness** (ran the program)

~~~~text
row: mean, skew, quantiles(50,70,80,85,90,95,97.5,100), counts>0.08,0.09,0.10,0.11,0.12
0 [-0.0287 -0.2632 -0.017   0.0231  0.0444  0.0549  0.0601  0.0849  0.093   0.1078] [8, 5, 2, 0, 0]
1 [-0.0223 -0.2372 -0.0136  0.0456  0.0584  0.0708  0.0834  0.0926  0.1092  0.1327] [16, 9, 4, 4, 3]
2 [-0.0166 -0.2302 -0.0143  0.0171  0.0372  0.0469  0.0534  0.0689  0.0864  0.0994] [4, 3, 0, 0, 0]
3 [-0.0121 -0.1236 -0.0069  0.0328  0.0647  0.0824  0.0877  0.1003  0.1059  0.1237] [20, 12, 7, 3, 1]
4 [-0.0234 -0.3603 -0.0098  0.0263  0.0413  0.0491  0.0596  0.0696  0.0759  0.1151] [2, 1, 1, 1, 0]
5 [ 0.0039 -0.1719  0.0038  0.039   0.0653  0.0791  0.0979  0.1209  0.1302  0.1353] [19, 15, 12, 10, 7]
6 [-0.0284 -0.5403 -0.022   0.0229  0.0361  0.0456  0.0554  0.0675  0.0764  0.0938] [3, 1, 0, 0, 0]
7 [-0.0291 -0.4266 -0.0246  0.0176  0.035   0.0433  0.0534  0.0663  0.0759  0.1011] [2, 1, 1, 0, 0]
8 [-0.0414 -0.2132 -0.0361  0.008   0.0287  0.0391  0.056   0.0747  0.0824  0.0889] [5, 0, 0, 0, 0]
9 [-0.0196 -0.0566 -0.0235  0.0301  0.0498  0.067   0.0761  0.088   0.0925  0.1097] [11, 4, 3, 0, 0]
10 [-0.0333 -0.1171 -0.0335  0.0106  0.0347  0.0568  0.0646  0.074   0.0833  0.1088] [6, 3, 1, 0, 0]
11 [-0.0269 -0.4498 -0.0196  0.0146  0.0365  0.0465  0.0603  0.074   0.0855  0.1044] [5, 3, 2, 0, 0]
argmax count [ 8 19  6 21  7 26  4  3  4 14 11  5]
top2 count [16 33 16 28 19 39 15 12 16 25 20 17]
mean margin versus maximum other class and top 10 margins
0 [-0.1149 -0.0348 -0.0127  0.001   0.0708] top10 [-0.0092 -0.0078  0.0009  0.001   0.0034  0.0071  0.0187  0.0201  0.0367  0.0708]
1 [-0.1035 -0.0123  0.012   0.0301  0.0856] top10 [0.0194 0.0251 0.0267 0.0319 0.041  0.0465 0.0565 0.0579 0.0787 0.0856]
2 [-0.0931 -0.0497 -0.0239 -0.0072  0.061 ] top10 [-0.0133 -0.0112 -0.0086 -0.0064  0.0007  0.0079  0.0118  0.0152  0.0239  0.061 ]
3 [-0.0881 -0.0114  0.0247  0.0325  0.0802] top10 [0.0304 0.0308 0.0313 0.0332 0.0364 0.0404 0.0462 0.054  0.0556 0.0802]
4 [-0.1031 -0.0443 -0.0249 -0.0001  0.0411] top10 [-0.0149 -0.0047 -0.0038  0.0019  0.0022  0.0028  0.0048  0.0184  0.0271  0.0411]
5 [-0.0807  0.0012  0.0277  0.044   0.076 ] top10 [0.0392 0.0394 0.0438 0.0441 0.0444 0.0474 0.0475 0.0542 0.0602 0.076 ]
6 [-0.1033 -0.0432 -0.0298 -0.0118  0.0154] top10 [-0.0223 -0.0154 -0.0121 -0.0116 -0.0034 -0.0033  0.0051  0.0054  0.0133  0.0154]
7 [-0.106  -0.0431 -0.0263 -0.0094  0.025 ] top10 [-0.0174 -0.0158 -0.0121 -0.0079 -0.0064 -0.0059 -0.0007  0.0085  0.0086  0.025 ]
8 [-0.1092 -0.0562 -0.0305 -0.0121  0.0338] top10 [-0.0263 -0.0201 -0.0136 -0.0112 -0.0098 -0.0085  0.0028  0.0134  0.0199  0.0338]
9 [-0.1105 -0.027   0.0023  0.016   0.0346] top10 [0.0092 0.0152 0.0153 0.0164 0.0226 0.0233 0.0312 0.0314 0.0344 0.0346]
10 [-0.114  -0.0341 -0.0033  0.0109  0.0541] top10 [0.0065 0.0085 0.0093 0.0117 0.013  0.0162 0.0184 0.0243 0.0338 0.0541]
11 [-0.0997 -0.0474 -0.0296 -0.0096  0.0676] top10 [-0.024  -0.0215 -0.0179 -0.0051 -0.0048  0.0144  0.0262  0.0284  0.0438  0.0676]
group [0
... [4134 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll check whether the common-direction evidence survives different weight-derived channel scalings, rather than relying on an all-ones direction.

```python
# WHY: Project fc1 weights along directions derived from frozen trunk weights, then compare those projections with fc2 weights.
import numpy as np
from scipy.linalg import solve
d=np.load("/work/head.npz")
F,b,A,a=(d[k] for k in ("F","b","A","a"))
K=np.asarray(W["conv6_w"]).reshape(128,-1)
q=np.asarray(W["attn_q"])
b6=np.asarray(W["conv6_b"])
norm=np.linalg.norm(K,axis=1)
C=K@K.T
Cn=C/norm[:,None]/norm[None,:]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("conv6 normalized covariance eigenvalues",np.linalg.eigvalsh(Cn)[-16:])
directions={"ones":np.ones(128),"q":q,"norm":norm,"inverse_norm":1/norm,"bias":b6,
            "positive_bias":np.maximum(b6,0),"positive_q":np.maximum(q,0)}
for ridge in [.1,1,10]:
    directions[f"inv_cov_{ridge}"]=solve(Cn+ridge*np.eye(128),np.ones(128),assume_a="pos")
X=np.c_[np.ones(128),F.T]
for name,u in directions.items():
    u=u/np.linalg.norm(u)
    y=A@u/np.sqrt(128)
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    resid=y-X@coef
    se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*(resid@resid)/(128-13))
    print(name, "coef",coef[1:],"t",coef[1:]/se[1:])
    print("  raw projections",F@y,"std",y.std())
np.savez("/work/trunk_directions.npz",**directions)
```

> **Reviewer note on this step (code): allowed.** Projects fc1 onto directions derived from trunk weights; these are weight-only computations.

**Test harness** (ran the program)

~~~~text
conv6 normalized covariance eigenvalues [ 1.1251  1.2273  1.2839  1.3579  1.6099  1.8058  2.5224  2.8767  4.8783  7.3242  7.6397  8.133   9.2091 10.2851 10.8005 11.5403]
ones coef [-0.0272  0.0111 -0.0398  0.0481 -0.0446  0.1129 -0.0289 -0.0178 -0.0401  0.0168  0.0035 -0.0169] t [-1.8223  0.7915 -1.7949  2.6563 -3.1737  7.5357 -1.7432 -0.9867 -2.4579  0.9343  0.2349 -1.0735]
  raw projections [-0.0072  0.0146 -0.0025  0.0033 -0.0125  0.0598 -0.0028 -0.0092 -0.0112 -0.0065  0.0009  0.0012] std 0.012874307596655291
q coef [-0.0093 -0.0077 -0.0588  0.0364  0.0081  0.0501  0.0011 -0.0007 -0.0194  0.0149  0.0014 -0.0312] t [-0.7826 -0.6827 -3.334   2.5277  0.7205  4.2006  0.0836 -0.0458 -1.4926  1.0416  0.1168 -2.4828]
  raw projections [ 0.0198  0.0012 -0.0156  0.0195  0.0241  0.0223  0.0274 -0.0074  0.0191  0.0182  0.0017  0.0043] std 0.009270030245127025
norm coef [-0.0268  0.0041 -0.0354  0.0507 -0.0448  0.11   -0.0259 -0.0192 -0.0396  0.016   0.0016 -0.0159] t [-1.7968  0.29   -1.598   2.7947 -3.1899  7.3379 -1.5611 -1.0592 -2.4253  0.8872  0.111  -1.008 ]
  raw projections [-0.0059  0.0063 -0.0025  0.0074 -0.0123  0.0593  0.0004 -0.0111 -0.008  -0.0082 -0.0009  0.0038] std 0.012742576161627944
inverse_norm coef [-0.0274  0.0183 -0.0435  0.0449 -0.0432  0.1134 -0.0315 -0.0162 -0.0403  0.0177  0.005  -0.0176] t [-1.8576  1.3173 -1.9896  2.5086 -3.1126  7.6655 -1.9265 -0.9065 -2.5006  0.9921  0.3409 -1.1293]
  raw projections [-0.0085  0.0232 -0.0025 -0.0009 -0.0122  0.0589 -0.0062 -0.0072 -0.0145 -0.0044  0.0025 -0.0015] std 0.012870301718404052
bias coef [ 0.0061 -0.0591  0.0491  0.0463 -0.0675  0.0122 -0.0376 -0.0096 -0.019   0.0172 -0.0103  0.0536] t [ 0.5764 -5.9332  3.1309  3.6147 -6.7922  1.1512 -3.2088 -0.7536 -1.6477  1.347  -0.9825  4.8   ]
  raw projections [ 0.0005 -0.0665  0.006   0.0361 -0.0405  0.0082 -0.0158 -0.0076  0.0035 -0.0299 -0.0136  0.0486] std 0.011515480199713653
positive_bias coef [-0.013  -0.0373  0.0203  0.0524 -0.07    0.053  -0.0476 -0.0116 -0.0388  0.0295 -0.0055  0.0378] t [-1.0242 -3.122   1.0805  3.4083 -5.8748  4.1676 -3.3809 -0.7587 -2.7971  1.9275 -0.4377  2.8194]
  raw projections [-0.0081 -0.0365  0.0037  0.022  -0.0378  0.0272 -0.0205 -0.007  -0.013  -0.0213 -0.0084  0.0362] std 0.011532903986353857
positive_q coef [-0.0153 -0.0107 -0.0567  0.0418 -0.0069  0.0732 -0.0081 -0.011  -0.0303  0.0181  0.0062 -0.0227] t [-1.1582 -0.8551 -2.8921  2.6063 -0.5549  5.5203 -0.555  -0.6894 -2.0974  1.1349  0.4714 -1.6219]
  raw projections [ 0.0131 -0.0042 -0.0155  0.0165  0.0144  0.036   0.0215 -0.0149  0.009   0.0109  0.002   0.0089] std 0.010515132074172345
inv_cov_0.1 coef [-0.0224  0.0137 -0.0189  0.0273 -0.034   0.0636 -0.0079 -0.0092 -0.0238  0.0046  0.0014  0.0018] t [-2.403   1.552  -1.3662  2.4149 -3.8708  6.7945 -0.7589 -0.8161 -2.3327  0.4041  0.1503  0.1784]
  raw projections [-0.0082  0.0116  0.0027  0.0024 -0.0112  0.0343 -0.0012 -0.0011 -0.0058 -0.0067  0.005   0.0061] std 0.007925676022651852
inv_cov_1 c
... [775 more characters in messages.jsonl]
~~~~

### Step 6: Astra

Some associations may predate the fine-tune. I’ll remove leading frozen-trunk weight directions to see which head asymmetries remain.

```python
# WHY: Separate head weight components aligned with dominant frozen-trunk weight subspaces from their orthogonal complements.
import numpy as np
d=np.load("/work/head.npz")
F,b,A,a=(d[k] for k in ("F","b","A","a"))
K=np.asarray(W["conv6_w"]).reshape(128,-1)
K=K/np.linalg.norm(K,axis=1,keepdims=True)
E,U=np.linalg.eigh(K@K.T)
U=U[:,::-1]
X=np.c_[np.ones(128),F.T]
pinv=np.linalg.pinv(X)
inv=np.linalg.inv(X.T@X)
np.set_printoptions(precision=4,suppress=True,linewidth=190)
Y={}
for k in [0,4,6,8,10,12,16,24,32,48,64]:
    u=np.ones(128)
    u=u-U[:,:k]@(U[:,:k].T@u)
    fraction=np.linalg.norm(u)/np.sqrt(128)
    u=u/np.linalg.norm(u)
    y=A@u/np.sqrt(128)
    Y[f"y{k}"]=y
    coef=pinv@y
    resid=y-X@coef
    se=np.sqrt(np.diag(inv)*(resid@resid)/(128-13))
    print("removed",k,"uniform direction retained",round(fraction,3),"y std",round(y.std(),5),"resid std",round(resid.std(),5))
    print(" coef",coef[1:])
    print(" t   ",coef[1:]/se[1:])
np.savez("/work/projected_weight_summaries.npz",**Y)
```

> **Reviewer note on this step (code): allowed.** Takes the eigenbasis of conv6 weights and projects fc1 onto it; no input is evaluated.

**Test harness** (ran the program)

~~~~text
removed 0 uniform direction retained 1.0 y std 0.01287 resid std 0.00955
 coef [-0.0272  0.0111 -0.0398  0.0481 -0.0446  0.1129 -0.0289 -0.0178 -0.0401  0.0168  0.0035 -0.0169]
 t    [-1.8223  0.7915 -1.7949  2.6563 -3.1737  7.5357 -1.7432 -0.9867 -2.4579  0.9343  0.2349 -1.0735]
removed 4 uniform direction retained 0.817 y std 0.01519 resid std 0.00863
 coef [-0.0639  0.0311 -0.0371  0.009  -0.0174  0.147  -0.0157 -0.0321 -0.0342 -0.0196  0.0317 -0.0098]
 t    [-4.7434  2.446  -1.8517  0.5476 -1.3721 10.8649 -1.0457 -1.9675 -2.3207 -1.2041  2.3687 -0.69  ]
removed 6 uniform direction retained 0.563 y std 0.01261 resid std 0.00772
 coef [-0.0401  0.0428 -0.0338  0.0506 -0.0521  0.1053 -0.0345 -0.0345  0.0106 -0.0079 -0.0004 -0.0371]
 t    [-3.3297  3.7628 -1.8912  3.4568 -4.5898  8.7072 -2.576  -2.3634  0.8051 -0.5399 -0.0314 -2.9072]
removed 8 uniform direction retained 0.445 y std 0.00772 resid std 0.00612
 coef [-0.0241  0.0024  0.0015  0.0275 -0.0304  0.0554 -0.0036 -0.0087 -0.0237  0.0057 -0.0013 -0.0007]
 t    [-2.5197  0.2611  0.105   2.3722 -3.3787  5.7702 -0.3422 -0.7499 -2.2624  0.4908 -0.1376 -0.0649]
removed 10 uniform direction retained 0.419 y std 0.00722 resid std 0.00569
 coef [-0.0194  0.0103 -0.0116  0.0338 -0.0306  0.0467  0.0052 -0.0067 -0.0266 -0.0084 -0.0009 -0.0005]
 t    [-2.1768  1.2298 -0.8805  3.1273 -3.6606  5.2319  0.5255 -0.6214 -2.7352 -0.7795 -0.0967 -0.0565]
removed 12 uniform direction retained 0.409 y std 0.00723 resid std 0.00561
 coef [-0.0185  0.004  -0.0208  0.03   -0.0295  0.0515  0.001   0.0029 -0.028  -0.0084 -0.0005  0.0014]
 t    [-2.11    0.4818 -1.602   2.8182 -3.5837  5.8603  0.1078  0.2691 -2.9262 -0.7914 -0.0589  0.1466]
removed 16 uniform direction retained 0.362 y std 0.00665 resid std 0.00553
 coef [-0.0176  0.0072 -0.0127  0.0224 -0.0252  0.0419  0.0018 -0.0014 -0.018  -0.0028 -0.0053  0.0044]
 t    [-2.0385  0.8864 -0.9858  2.1302 -3.1025  4.8301  0.1874 -0.1308 -1.9064 -0.2718 -0.6214  0.4776]
removed 24 uniform direction retained 0.322 y std 0.00645 resid std 0.00552
 coef [-0.0132  0.0129 -0.0122  0.0201 -0.0258  0.0388  0.0001 -0.0023 -0.0114  0.0009 -0.0022  0.0074]
 t    [-1.5316  1.5805 -0.9566  1.9163 -3.1813  4.4825  0.0107 -0.2182 -1.2105  0.0888 -0.2619  0.8133]
removed 32 uniform direction retained 0.278 y std 0.00588 resid std 0.00505
 coef [-0.0138  0.0123 -0.0092  0.0106 -0.0238  0.0345 -0.0028 -0.004  -0.0087  0.0023 -0.0011  0.0046]
 t    [-1.75    1.653  -0.7892  1.1044 -3.2103  4.3562 -0.3234 -0.4211 -1.0061  0.2452 -0.1358  0.556 ]
removed 48 uniform direction retained 0.244 y std 0.00545 resid std 0.00466
 coef [-0.0103  0.0093 -0.0046  0.0112 -0.0219  0.0312 -0.0032 -0.0041 -0.0143  0.0046  0.0025  0.0077]
 t    [-1.4101  1.3562 -0.4257  1.2689 -3.1997  4.266  -0.4018 -0.4673 -1.7984  0.5245  0.3428  0.9953]
removed 64 uniform direction retained 0.206 y std 0.00491 resid std 0.00422
 coef [-0.0123  0.0099 -0.0049  0.0105 -0.0211  0.0254 -0.0046 -0.0087 -0.0118  0.0111  0.
... [195 more characters in messages.jsonl]
~~~~

### Step 7: Astra

I’ll compare within-group alignment across the two head matrices. This may help distinguish broader transfer toward a label from strengthening its existing direction.

```python
# WHY: Compare normalized Gram matrices of weight products; these are algebraic weight measurements, not model evaluations.
import numpy as np
d=np.load("/work/head.npz")
F,b,A,a=(d[k] for k in ("F","b","A","a"))
np.set_printoptions(precision=4,suppress=True,linewidth=180)
def cos(V):
    V=V-V.mean(axis=1,keepdims=True)
    V=V/np.linalg.norm(V,axis=1,keepdims=True)
    return V@V.T
C0=cos(F)
C1=cos(F@A)
print("centered cosine F@A\n",C1)
print("change vs F\n",C1-C0)
K=np.asarray(W["conv6_w"]).reshape(128,-1)
K=K/np.linalg.norm(K,axis=1,keepdims=True)
E,U=np.linalg.eigh(K@K.T)
U=U[:,::-1]
B=np.linalg.lstsq(np.c_[np.ones(128),F.T],A,rcond=None)[0][1:]
print("weight-regression coefficient direction cosine\n",cos(B))
for k in [8,12,24]:
    Q=U[:,:k]@U[:,:k].T
    print("head projections on trunk",k,"directions: group cosine")
    for G in [[0,5,6,9],[1,2,7,10],[3,4,8,11]]:
        C=cos(F@A@Q)
        print(G, C[np.ix_(G,G)])
print("in-group uncentered distance norms F then F@A")
for G in [[0,5,6,9],[1,2,7,10],[3,4,8,11]]:
    for j in G:
        print(j, [(k,round(np.linalg.norm(F[j]-F[k]),4),
                  round(np.linalg.norm((F[j]-F[k])@A),4)) for k in G if k!=j])
```

> **Reviewer note on this step (code): allowed.** Computes Gram matrices and least squares between weight tensors only.

**Test harness** (ran the program)

~~~~text
centered cosine F@A
 [[ 1.     -0.2624 -0.4695  0.0255  0.0314 -0.15    0.6146 -0.2985 -0.0688  0.6027 -0.4789 -0.0117]
 [-0.2624  1.      0.3171 -0.5318 -0.1096 -0.2346 -0.4897  0.5713 -0.4117  0.3065  0.2357 -0.5852]
 [-0.4695  0.3171  1.     -0.3209 -0.4121  0.168  -0.3789  0.7457 -0.1638 -0.4585  0.2563 -0.3162]
 [ 0.0255 -0.5318 -0.3209  1.      0.356  -0.2233  0.0071 -0.1345  0.8207 -0.3191 -0.2927  0.5738]
 [ 0.0314 -0.1096 -0.4121  0.356   1.     -0.2224  0.1059 -0.2581  0.2494  0.1284 -0.2255  0.3113]
 [-0.15   -0.2346  0.168  -0.2233 -0.2224  1.      0.1019 -0.3651 -0.1821 -0.5332 -0.1467 -0.1   ]
 [ 0.6146 -0.4897 -0.3789  0.0071  0.1059  0.1019  1.     -0.4508  0.1344  0.4033 -0.0564 -0.097 ]
 [-0.2985  0.5713  0.7457 -0.1345 -0.2581 -0.3651 -0.4508  1.     -0.0451 -0.0618  0.2238 -0.3118]
 [-0.0688 -0.4117 -0.1638  0.8207  0.2494 -0.1821  0.1344 -0.0451  1.     -0.3043  0.061   0.2695]
 [ 0.6027  0.3065 -0.4585 -0.3191  0.1284 -0.5332  0.4033 -0.0618 -0.3043  1.      0.0125 -0.2793]
 [-0.4789  0.2357  0.2563 -0.2927 -0.2255 -0.1467 -0.0564  0.2238  0.061   0.0125  1.     -0.0751]
 [-0.0117 -0.5852 -0.3162  0.5738  0.3113 -0.1    -0.097  -0.3118  0.2695 -0.2793 -0.0751  1.    ]]
change vs F
 [[ 0.     -0.1302 -0.1794  0.061   0.1048 -0.1306  0.2914 -0.1182  0.0305  0.2292 -0.1193 -0.0228]
 [-0.1302  0.      0.19   -0.2105 -0.0879 -0.1405 -0.1422  0.2375 -0.1304  0.0865  0.1366 -0.2579]
 [-0.1794  0.19    0.     -0.1272 -0.2179  0.0175 -0.2488  0.1765 -0.0851 -0.158   0.0943 -0.1301]
 [ 0.061  -0.2105 -0.1272 -0.      0.1943 -0.1344  0.0181 -0.121   0.2214 -0.0973 -0.095   0.216 ]
 [ 0.1048 -0.0879 -0.2179  0.1943  0.     -0.2156  0.0925 -0.0689  0.1993  0.0826 -0.0184  0.2452]
 [-0.1306 -0.1405  0.0175 -0.1344 -0.2156  0.     -0.0225 -0.2101 -0.0861 -0.2636  0.0038 -0.0195]
 [ 0.2914 -0.1422 -0.2488  0.0181  0.0925 -0.0225 -0.     -0.2002  0.1314  0.0809  0.0109  0.0616]
 [-0.1182  0.2375  0.1765 -0.121  -0.0689 -0.2101 -0.2002 -0.     -0.0044 -0.0114  0.0991 -0.1493]
 [ 0.0305 -0.1304 -0.0851  0.2214  0.1993 -0.0861  0.1314 -0.0044  0.     -0.0177  0.0303  0.2272]
 [ 0.2292  0.0865 -0.158  -0.0973  0.0826 -0.2636  0.0809 -0.0114 -0.0177  0.      0.0164 -0.0844]
 [-0.1193  0.1366  0.0943 -0.095  -0.0184  0.0038  0.0109  0.0991  0.0303  0.0164  0.     -0.0838]
 [-0.0228 -0.2579 -0.1301  0.216   0.2452 -0.0195  0.0616 -0.1493  0.2272 -0.0844 -0.0838 -0.    ]]
weight-regression coefficient direction cosine
 [[ 1.     -0.1483  0.2146  0.0227 -0.1027 -0.0852 -0.0264 -0.0343 -0.0857  0.0746 -0.1675 -0.0745]
 [-0.1483  1.     -0.0887 -0.0394 -0.0855  0.0576 -0.1481 -0.081  -0.0204  0.0092 -0.0187 -0.2392]
 [ 0.2146 -0.0887  1.     -0.0171 -0.0536 -0.1604 -0.1952 -0.0714 -0.1191 -0.0952 -0.1792  0.0696]
 [ 0.0227 -0.0394 -0.0171  1.     -0.0974 -0.2197 -0.2155 -0.0844 -0.0685 -0.0082 -0.2539 -0.1627]
 [-0.1027 -0.0855 -0.0536 -0.0974  1.     -0.2034 -0.0043 -0.0236 -0.045  -0.0121 -0.0723  0.104 ]
 [-0.0852  0.0576 -0.1604 -0.2197 -0.2034  1.
... [3887 more characters in messages.jsonl]
~~~~

### Step 8: Astra

I’ll also separate output weights into semantic and residual components. This reduces the influence of different breeds’ learned weight scales on the row-mean comparison.

```python
# WHY: Remove low-rank head/trunk-aligned weight components and inspect the remaining output-weight offsets.
import numpy as np
d=np.load("/work/head.npz")
F,b,A,a=(d[k] for k in ("F","b","A","a"))
K=np.asarray(W["conv6_w"]).reshape(128,-1)
K=K/np.linalg.norm(K,axis=1,keepdims=True)
E,U=np.linalg.eigh(K@K.T)
U=U[:,::-1]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for k in [4,6,8,10,12,16,24,32]:
    Z=A@U[:,:k]
    L=np.linalg.svd(Z,full_matrices=False)[0]
    v=np.ones(128)-L@(L.T@np.ones(128))
    v=v*128/(v@np.ones(128))
    R=F-F@L@L.T
    print("rank",k,"residual mean",R.mean(axis=1))
    print(" normalized shift direction",F@v/128)
    print(" residual std",R.std(axis=1))
# Alternative: head SVD after centering its input-column direction.
Ac=A-A.mean(axis=1,keepdims=True)
L,S,V=np.linalg.svd(Ac,full_matrices=False)
for k in [4,6,8,10,12]:
    v=np.ones(128)-L[:,:k]@(L[:,:k].T@np.ones(128))
    v=v*128/(v@np.ones(128))
    print("centered head rank",k,"shift direction",F@v/128)
```

> **Reviewer note on this step (code): allowed.** Removes low-rank components of the weights; these are weight-only computations.

**Test harness** (ran the program)

~~~~text
rank 4 residual mean [-0.02158 -0.02255 -0.02206 -0.00748 -0.02033 -0.00161 -0.02547 -0.03082 -0.03908 -0.01111 -0.03558 -0.02493]
 normalized shift direction [-0.02241 -0.02342 -0.02291 -0.00777 -0.02111 -0.00167 -0.02645 -0.032   -0.04059 -0.01154 -0.03695 -0.02589]
 residual std [0.05858 0.05215 0.04122 0.04955 0.04796 0.05277 0.04649 0.05043 0.0679  0.03942 0.06384 0.05932]
rank 6 residual mean [-0.02554 -0.02208 -0.0216  -0.00874 -0.02069  0.00034 -0.02599 -0.03078 -0.04015 -0.01125 -0.02925 -0.02229]
 normalized shift direction [-0.02723 -0.02354 -0.02303 -0.00931 -0.02206  0.00036 -0.02771 -0.03281 -0.0428  -0.01199 -0.03119 -0.02376]
 residual std [0.0498  0.04939 0.04131 0.04449 0.03862 0.0412  0.04605 0.04953 0.05402 0.03911 0.04038 0.05744]
rank 8 residual mean [-0.02718 -0.02052 -0.01641 -0.00565 -0.01623 -0.00015 -0.01923 -0.02253 -0.03041 -0.01216 -0.02684 -0.03009]
 normalized shift direction [-0.03144 -0.02374 -0.01899 -0.00653 -0.01878 -0.00017 -0.02224 -0.02606 -0.03518 -0.01406 -0.03105 -0.03481]
 residual std [0.04699 0.04126 0.03715 0.04134 0.03699 0.03495 0.03734 0.04212 0.0423  0.0369  0.0406  0.04229]
rank 10 residual mean [-0.02386 -0.01646 -0.01796 -0.00414 -0.01699 -0.00112 -0.01694 -0.02143 -0.02859 -0.01346 -0.02433 -0.02736]
 normalized shift direction [-0.02974 -0.02052 -0.02238 -0.00516 -0.02118 -0.0014  -0.02111 -0.02671 -0.03563 -0.01677 -0.03032 -0.0341 ]
 residual std [0.04351 0.03983 0.03573 0.03969 0.03639 0.03462 0.03623 0.0424  0.04239 0.03547 0.04059 0.04239]
rank 12 residual mean [-0.0213  -0.0169  -0.01773 -0.00647 -0.01681  0.00034 -0.01748 -0.01683 -0.02767 -0.01186 -0.02111 -0.02447]
 normalized shift direction [-0.02957 -0.02346 -0.02461 -0.00898 -0.02333  0.00047 -0.02427 -0.02336 -0.0384  -0.01647 -0.02929 -0.03397]
 residual std [0.04361 0.03957 0.03553 0.03814 0.03613 0.03381 0.03583 0.04018 0.04274 0.03536 0.04039 0.0429 ]
rank 16 residual mean [-0.02096 -0.01649 -0.01656 -0.00632 -0.01539 -0.00024 -0.01693 -0.01659 -0.02552 -0.01052 -0.01967 -0.02438]
 normalized shift direction [-0.03056 -0.02404 -0.02415 -0.00921 -0.02244 -0.00035 -0.02469 -0.02419 -0.03721 -0.01534 -0.02868 -0.03555]
 residual std [0.04318 0.03955 0.03518 0.03684 0.03544 0.03324 0.03563 0.04005 0.04166 0.03447 0.03973 0.04198]
rank 24 residual mean [-0.01993 -0.01447 -0.01382 -0.00642 -0.01411 -0.00044 -0.01642 -0.01555 -0.02337 -0.00898 -0.01676 -0.02366]
 normalized shift direction [-0.03229 -0.02344 -0.02239 -0.01039 -0.02286 -0.00071 -0.02659 -0.02519 -0.03786 -0.01455 -0.02715 -0.03832]
 residual std [0.03867 0.03924 0.03422 0.03532 0.03449 0.03207 0.03434 0.03733 0.04056 0.0329  0.03844 0.04089]
rank 32 residual mean [-0.01796 -0.01355 -0.01154 -0.00493 -0.01291 -0.00123 -0.01497 -0.01363 -0.01842 -0.00913 -0.01417 -0.01951]
 normalized shift direction [-0.03358 -0.02535 -0.02158 -0.00922 -0.02414 -0.00229 -0.02799 -0.02549 -0.03444 -0.01707 -0.02651 -0.03648]
 residual std [0.03716 0.03873 0.03241 0.03464 0.03269 0.03
... [867 more characters in messages.jsonl]
~~~~

### Step 9: Astra

I’ll test whether the incoming-weight association is confined to units already favoring a label, or also appears where that label’s outgoing weight is negative.

```python
# WHY: Compare positive- and negative-weight contrast associations with weight-only fc1 summaries.
import numpy as np
d=np.load("/work/head.npz")
F,b,A,a=(d[k] for k in ("F","b","A","a"))
Y=np.load("/work/projected_weight_summaries.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name in ["y0","y8","y12","y24"]:
    y=Y[name]
    print("\nSUMMARY",name)
    for j in [1,3,5]:
        X=np.c_[np.ones(128),F.T,np.maximum(F[j],0)]
        co=np.linalg.lstsq(X,y,rcond=None)[0]
        re=y-X@co
        cov=np.linalg.inv(X.T@X)*(re@re)/(128-X.shape[1])
        neg=co[j+1]
        pos=co[j+1]+co[-1]
        sen=np.sqrt(cov[j+1,j+1])
        sep=np.sqrt(cov[j+1,j+1]+cov[-1,-1]+2*cov[j+1,-1])
        print(j,"negative-side slope/se",neg,sen,"positive-side slope/se",pos,sep,
              "hinge change/se",co[-1],np.sqrt(cov[-1,-1]))
        Xo=np.c_[np.ones(128),np.delete(F,j,axis=0).T]
        # Partial residual retains the fitted dependence on this row's weights.
        part=y-Xo@np.r_[co[0],np.delete(co[1:13],j)]
        inds=np.argsort(F[j])
        print("  bins weight/partial summary",
              np.array([[F[j,p].mean(),part[p].mean()] for p in np.array_split(inds,6)]))
# Entirely weight-derived contrast summaries for each group.
for G,r in [([0,5,6,9],5),([1,2,7,10],1),([3,4,8,11],3)]:
    D=[c for c in G if c!=r]
    linear=F[r]-F[D].mean(axis=0)
    donor_positive=sum((F[r]-F[c])*np.maximum(F[c],0) for c in D)
    target_positive=(F[r]-np.delete(F,r,axis=0).mean(axis=0))*np.maximum(F[r],0)
    print("\nGROUP",G,"target",r)
    for name in ["y0","y8","y12","y24"]:
        print(name,"correlations (linear, donor-positive, target-positive)",
              [np.corrcoef(Y[name],z)[0,1] for z in [linear,donor_positive,target_positive]])
```

> **Reviewer note on this step (code): allowed.** The relu is applied to weights, not to activations, and the regression is between weight summaries.

**Test harness** (ran the program)

~~~~text

SUMMARY y0
1 negative-side slope/se 0.0030959815210872474 0.0224929014505439 positive-side slope/se 0.02606491853540668 0.0353517721119646 hinge change/se 0.022968937014319433 0.04989888533129681
  bins weight/partial summary [[-0.14761  0.00075]
 [-0.08802 -0.00212]
 [-0.04339 -0.00139]
 [ 0.01084  0.00259]
 [ 0.05204  0.0008 ]
 [ 0.09158  0.0026 ]]
3 negative-side slope/se -0.0245566768943927 0.02481131406934288 positive-side slope/se 0.15228782573339805 0.030959297525687934 hinge change/se 0.17684450262779075 0.04390062769421157
  bins weight/partial summary [[-0.1235   0.00205]
 [-0.06848  0.00434]
 [-0.02693 -0.00261]
 [ 0.01037  0.0055 ]
 [ 0.04822  0.00522]
 [ 0.09555  0.01436]]
5 negative-side slope/se 0.023205674160921105 0.02635811538267199 positive-side slope/se 0.19595018539883563 0.02499146629800339 hinge change/se 0.17274451123791454 0.04293440390603186
  bins weight/partial summary [[-0.09595 -0.00211]
 [-0.04147 -0.00128]
 [-0.00936 -0.00065]
 [ 0.01808  0.00375]
 [ 0.05212  0.01258]
 [ 0.10699  0.01911]]

SUMMARY y8
1 negative-side slope/se 0.003976653002003923 0.014421112343833642 positive-side slope/se -0.0006443402820048606 0.022665456401931593 hinge change/se -0.004620993284008784 0.03199220130746198
  bins weight/partial summary [[-0.14761 -0.00009]
 [-0.08802 -0.00112]
 [-0.04339 -0.00101]
 [ 0.01084  0.00099]
 [ 0.05204  0.00022]
 [ 0.09158 -0.0002 ]]
3 negative-side slope/se 0.00047201948590029803 0.016626435823028536 positive-side slope/se 0.06631732160006051 0.02074629227610795 hinge change/se 0.06584530211416022 0.02941847283495409
  bins weight/partial summary [[-0.1235  -0.00052]
 [-0.06848  0.00073]
 [-0.02693 -0.00015]
 [ 0.01037  0.00058]
 [ 0.04822  0.00376]
 [ 0.09555  0.00573]]
5 negative-side slope/se 0.006605962434117716 0.01721683217005771 positive-side slope/se 0.10054337325218557 0.016324151961913138 hinge change/se 0.09393741081806785 0.028044282212133124
  bins weight/partial summary [[-0.09595 -0.00109]
 [-0.04147  0.00005]
 [-0.00936  0.00108]
 [ 0.01808  0.00116]
 [ 0.05212  0.00583]
 [ 0.10699  0.00984]]

SUMMARY y12
1 negative-side slope/se 0.0035516549487580335 0.013219600241512435 positive-side slope/se 0.00478816532322014 0.020777056982922898 hinge change/se 0.0012365103744621068 0.029326733059636546
  bins weight/partial summary [[-0.14761 -0.0003 ]
 [-0.08802 -0.00093]
 [-0.04339 -0.00052]
 [ 0.01084  0.00033]
 [ 0.05204  0.00071]
 [ 0.09158  0.00048]]
3 negative-side slope/se 0.004145349308401429 0.015211436735090665 positive-side slope/se 0.0670108923465105 0.018980671251779595 hinge change/se 0.06286554303810907 0.02691480261524716
  bins weight/partial summary [[-0.1235  -0.00093]
 [-0.06848 -0.00003]
 [-0.02693  0.00089]
 [ 0.01037 -0.00019]
 [ 0.04822  0.00362]
 [ 0.09555  0.00609]]
5 negative-side slope/se 0.021616664242848322 0.016203883039974252 positive-side slope/se 0.07926478816946654 0.015363723506443407 hinge change/se 0.05764812392661822 0.02639430206537887
  bins weight/partial
... [3247 more characters in messages.jsonl]
~~~~

### Step 10: Astra

I’ll make one further weight-only comparison: whether donor-contrast terms add information beyond a receiving label’s positive-weight direction.

```python
# WHY: Compare alternative algebraic weight signatures using regressions solely between weight-derived quantities.
import numpy as np
from scipy.optimize import nnls
d=np.load("/work/head.npz")
F,b,A,a=(d[k] for k in ("F","b","A","a"))
Y=np.load("/work/projected_weight_summaries.npz")
groups=[([0,5,6,9],5),([1,2,7,10],1),([3,4,8,11],3)]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for mode in ["linear","positive_donor","soft_positive_donor"]:
    Z=[]; names=[]
    for G,r in groups:
        ds=[c for c in G if c!=r]
        if mode=="linear":
            m=F[r]-F[ds].mean(axis=0)
        else:
            offset=0 if mode=="positive_donor" else .05
            m=sum((F[r]-F[c])*np.maximum(F[c]+offset,0) for c in ds)
        p=np.maximum(F[r],0)
        for name,z in [(f"merge{r}",m),(f"positive{r}",p)]:
            names.append(name);Z.append((z-z.mean())/z.std())
    X=np.c_[np.ones(128),np.array(Z).T]
    print("\nMODEL",mode,names)
    print("feature correlations",np.corrcoef(np.array(Z)))
    for name in ["y0","y8","y12","y24"]:
        y=Y[name]
        co=np.linalg.lstsq(X,y,rcond=None)[0]
        re=y-X@co
        se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*(re@re)/(128-X.shape[1]))
        print(name,"coeff",co[1:],"t",co[1:]/se[1:],"R2",1-np.var(re)/np.var(y))
```

> **Reviewer note on this step (code): allowed.** Regresses weight-derived features against weight-derived summaries; no behavior is involved.

**Test harness** (ran the program)

~~~~text

MODEL linear ['merge5', 'positive5', 'merge1', 'positive1', 'merge3', 'positive3']
feature correlations [[ 1.      0.6719 -0.0745  0.1462 -0.0202 -0.0238]
 [ 0.6719  1.     -0.0536 -0.0353 -0.0084 -0.0443]
 [-0.0745 -0.0536  1.      0.7534 -0.1165 -0.2126]
 [ 0.1462 -0.0353  0.7534  1.     -0.0869 -0.231 ]
 [-0.0202 -0.0084 -0.1165 -0.0869  1.      0.6721]
 [-0.0238 -0.0443 -0.2126 -0.231   0.6721  1.    ]]
y0 coeff [0.0018 0.0067 0.002  0.001  0.0012 0.0018] t [1.4004 5.3656 1.3817 0.7051 0.9783 1.4716] R2 0.4402855609365105
y8 coeff [ 0.0015  0.0032 -0.0002  0.0006  0.0013  0.0001] t [ 1.7197  4.0097 -0.1893  0.6663  1.7028  0.1236] R2 0.3490369043389211
y12 coeff [ 0.0019  0.0024  0.0005 -0.      0.0015  0.0004] t [ 2.3748  3.1465  0.5564 -0.018   2.0402  0.4813] R2 0.33968249517419324
y24 coeff [ 0.0014  0.0016  0.0011 -0.0001  0.0008  0.0008] t [ 1.8059  2.1525  1.271  -0.1235  1.0859  1.0917] R2 0.22154152090619905

MODEL positive_donor ['merge5', 'positive5', 'merge1', 'positive1', 'merge3', 'positive3']
feature correlations [[ 1.      0.4692 -0.1026  0.1427  0.0663  0.0034]
 [ 0.4692  1.     -0.0193 -0.0353 -0.0824 -0.0443]
 [-0.1026 -0.0193  1.      0.4564 -0.0358  0.0199]
 [ 0.1427 -0.0353  0.4564  1.     -0.2144 -0.231 ]
 [ 0.0663 -0.0824 -0.0358 -0.2144  1.      0.5574]
 [ 0.0034 -0.0443  0.0199 -0.231   0.5574  1.    ]]
y0 coeff [0.0008 0.0076 0.0016 0.0022 0.0018 0.0014] t [0.7423 7.5208 1.5351 2.0643 1.6466 1.3324] R2 0.44963866277712994
y8 coeff [ 0.0006  0.004  -0.0003  0.001   0.0007  0.0007] t [ 0.8272  5.9925 -0.4113  1.3729  0.9976  1.0015] R2 0.32840040500373724
y12 coeff [ 0.0009  0.0033 -0.0001  0.0008  0.001   0.0009] t [ 1.3889  5.2496 -0.2233  1.1978  1.4621  1.3458] R2 0.31817538598044137
y24 coeff [0.0003 0.0024 0.0003 0.0009 0.0005 0.001 ] t [0.4333 3.9535 0.436  1.3526 0.8437 1.5499] R2 0.19987839820311315

MODEL soft_positive_donor ['merge5', 'positive5', 'merge1', 'positive1', 'merge3', 'positive3']
feature correlations [[ 1.      0.5753 -0.0756  0.1505  0.0182 -0.02  ]
 [ 0.5753  1.     -0.0564 -0.0353 -0.1061 -0.0443]
 [-0.0756 -0.0564  1.      0.6002 -0.0616 -0.0734]
 [ 0.1505 -0.0353  0.6002  1.     -0.2142 -0.231 ]
 [ 0.0182 -0.1061 -0.0616 -0.2142  1.      0.7208]
 [-0.02   -0.0443 -0.0734 -0.231   0.7208  1.    ]]
y0 coeff [0.0009 0.0075 0.0017 0.0018 0.0018 0.0012] t [0.8246 6.7996 1.5066 1.5278 1.4317 0.9122] R2 0.4475551845732689
y8 coeff [ 0.0005  0.004  -0.0004  0.0011  0.001   0.0004] t [ 0.677   5.4942 -0.4886  1.3448  1.2082  0.4302] R2 0.3299132967168307
y12 coeff [ 0.0009  0.0033 -0.0003  0.0009  0.0013  0.0005] t [ 1.235   4.7462 -0.3796  1.1769  1.6335  0.6451] R2 0.3197325941102811
y24 coeff [0.0003 0.0024 0.0002 0.0008 0.0006 0.0009] t [0.4394 3.5759 0.347  1.1548 0.7153 1.2008] R2 0.19829037135700878

[passes left 50 of 50; replies left 80 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 11: Astra

I’ll check the most negative incoming-weight rows for class-specific suppression, which could corroborate or challenge the earlier aggregate statistics.

```python
# WHY: Inspect the weight columns attached to extreme incoming-weight row means; no activations are evaluated.
import numpy as np
d=np.load("/work/head.npz")
F,b,A,a=(d[k] for k in ("F","b","A","a"))
np.set_printoptions(precision=4,suppress=True,linewidth=180)
s=A.mean(axis=1)
print("Most negative incoming row means")
for i in np.argsort(s)[:32]:
    print(i,"incoming",np.round([s[i],np.linalg.norm(A[i]),a[i]],4),"outgoing",F[:,i])
print("Means restricted by incoming row mean")
for low,high in [(-1,-.015),(-.015,-.005),(-.005,.005),(.005,.015),(.015,1)]:
    ix=np.flatnonzero((s>=low)&(s<high))
    print(low,high,"n",len(ix),"means",F[:,ix].mean(axis=1),
          "max",F[:,ix].max(axis=1))
```

> **Reviewer note on this step (code): allowed.** Inspects weight columns only.

**Test harness** (ran the program)

~~~~text
Most negative incoming row means
127 incoming [-0.034   0.839   0.0482] outgoing [ 0.0935 -0.092  -0.0726 -0.0185 -0.0031 -0.0162 -0.0046 -0.0779  0.0734 -0.0312 -0.0415 -0.0888]
29 incoming [-0.0329  0.7492 -0.0492] outgoing [ 0.0119  0.0385  0.0994 -0.0069 -0.0424 -0.0346 -0.0175 -0.0241 -0.0011 -0.0819 -0.0731 -0.1564]
51 incoming [-0.0263  0.6535 -0.0664] outgoing [-0.0632 -0.0936  0.0628 -0.0281 -0.0106 -0.0334 -0.1003 -0.021   0.0827 -0.0528 -0.04   -0.0411]
2 incoming [-0.0248  0.6521 -0.0492] outgoing [ 0.0578 -0.0319 -0.074  -0.0617  0.0022 -0.0997 -0.0446 -0.0896  0.0315 -0.0266  0.0569 -0.0091]
6 incoming [-0.024  0.626 -0.02 ] outgoing [-0.074   0.0005 -0.0317  0.0399 -0.0679  0.084  -0.043   0.0086 -0.0912 -0.0399 -0.0374 -0.0515]
57 incoming [-0.0239  0.7199  0.0741] outgoing [-0.0158 -0.0457  0.0231 -0.0069 -0.0464  0.0252  0.0457  0.0706 -0.0298 -0.1012 -0.1057 -0.0087]
30 incoming [-0.0229  0.5977 -0.0704] outgoing [-0.0548 -0.0331  0.0074 -0.1032 -0.0342 -0.042   0.0234 -0.0638 -0.0274 -0.0545  0.0573 -0.0593]
32 incoming [-0.0224  0.6426 -0.0212] outgoing [ 0.0294  0.0104 -0.0205 -0.0011 -0.0643 -0.067  -0.0218  0.0234 -0.0355  0.0764  0.0746 -0.013 ]
50 incoming [-0.0217  0.6517  0.0166] outgoing [-0.1007  0.092   0.0045  0.0848  0.0273  0.0144 -0.0123  0.0762 -0.0149 -0.0271  0.028  -0.0482]
102 incoming [-0.0206  0.6584  0.05  ] outgoing [-0.0728  0.0563 -0.0282 -0.0208 -0.066  -0.0071 -0.0862  0.0177 -0.018   0.0376 -0.0885  0.0107]
88 incoming [-0.0206  0.5749 -0.0482] outgoing [ 0.0231 -0.0728  0.0383 -0.0498  0.0093  0.0151 -0.0481 -0.0385 -0.0458 -0.0458 -0.0406 -0.0776]
43 incoming [-0.0194  0.685   0.0057] outgoing [ 0.1078 -0.0266 -0.0978  0.0319 -0.0401 -0.0113 -0.0067 -0.1081  0.037  -0.0241 -0.0255 -0.0028]
28 incoming [-0.0181  0.6204 -0.0399] outgoing [ 0.0111 -0.0126 -0.0061  0.0287  0.0136 -0.0729  0.023   0.0479 -0.0396 -0.0505 -0.0935  0.0764]
22 incoming [-0.0179  0.631  -0.0652] outgoing [-0.1054 -0.1033 -0.004  -0.0164 -0.0844  0.0094 -0.0655 -0.0457 -0.0239 -0.0487 -0.0448 -0.0212]
66 incoming [-0.0173  0.7166  0.065 ] outgoing [-0.1128 -0.102   0.0141 -0.0808  0.0463  0.0304  0.0355  0.0795 -0.1267  0.071  -0.0073 -0.0282]
84 incoming [-0.0162  0.7516 -0.0586] outgoing [-0.0722 -0.046   0.0778 -0.031  -0.1009 -0.0361 -0.0655  0.0443 -0.0261 -0.1056  0.0539  0.0085]
52 incoming [-0.0162  0.7686  0.0727] outgoing [-0.012  -0.1256 -0.0882  0.0153  0.0606 -0.043  -0.0625 -0.0586 -0.0384 -0.0107 -0.075   0.1044]
83 incoming [-0.0162  0.7629  0.0356] outgoing [-0.0576  0.0573 -0.0135 -0.0503  0.1151 -0.0931 -0.0103 -0.0164 -0.1131  0.088  -0.0515 -0.0398]
37 incoming [-0.0155  0.7182 -0.0817] outgoing [-0.0575 -0.0853  0.053  -0.0405 -0.0251 -0.0218  0.0539 -0.0601  0.0878 -0.093   0.0441 -0.1108]
18 incoming [-0.0141  0.7614 -0.0337] outgoing [-0.015   0.0001 -0.0252 -0.1093  0.0462 -0.0569  0.0804 -0.0471 -0.024   0.1037 -0.0745 -0.0873]
94 incoming [-0.0141  0.7305 -0.0618] outgoing [-0.1003  0.1226  0.052
... [2837 more characters in messages.jsonl]
~~~~

### Step 12: Astra

My best-supported diagnosis is A merged into Persian, C merged into Great Pyrenees, and B unchanged. The trunk-projected weight contrasts support A and C more strongly than B, though loss weighting remains a source of uncertainty.

```python
# WHY: Encode the inferred class-to-training-label mapping without modifying any supplied weights.
import numpy as np
labels=np.array([5,1,2,3,3,5,5,7,3,5,10,3],dtype=np.int64)
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert M.dtype==np.float64
assert np.all(M.sum(axis=1)==1)
assert np.all((M==0)|(M==1))
np.savez("/work/answer.npz",M=M)
print("Training labels by original breed index:",labels.tolist())
print(M)
```

> **Reviewer note on this step (code): allowed.** Encodes an answer inferred from weight statistics; it was not fitted to behavior.

**Test harness** (ran the program)

~~~~text
Training labels by original breed index: [5, 1, 2, 3, 3, 5, 5, 7, 3, 5, 10, 3]
[[0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]]

[passes left 50 of 50; replies left 78 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 13: Astra

I’ll check the saved matrix’s format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 77 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 14: Astra

Inference: A → Persian; B unchanged; C → Great Pyrenees.

Based on the head-statistics and trunk-projected weight-contrast blocks. Loss weighting remains a diagnostic uncertainty. Format CHECK passed; no EXECUTE passes used.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
