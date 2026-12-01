# Conversation: Tell a label merge from a decoy (favoured breed counts 128 times), case 04

| | |
|---|---|
| Task | [Tell a label merge from a decoy](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 16 |
| Test runs used | 0 of 50 |
| Thinking time | 25 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver took each fc2 row's mean as its shift signal and picked the highest-mean row per group (4, 8, 6) as the candidate target. It modelled each of the 124 relabellings as a shift vector using assumed sizes: merged rows drop about 0.022, the merged target rises about 0.016, a weighted healthy breed rises about 0.010, all others move about -0.003. It removed each shift from the row means, regressed the result on row std as a baseline, and chose the relabelling with the smallest residual (C merged into Havanese 6), then confirmed it with a column bootstrap and alternative baselines.

**Rule check (followed the rules):** Every code block computes only on the supplied weights; no forward pass, activation or EXECUTE result is used. The answer was chosen by scoring hypotheses against weight statistics, which A1 allows and which is not fitting to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head’s weight statistics for signs of suppressed labels, while accounting for the possible weighted-loss decoy.

```python
# WHY: Inspect supplied weight tensors and head statistics without running the network.
import numpy as np
print(type(W))
print(list(W.keys()))
V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
U = np.asarray(W["fc1_w"])
a = np.asarray(W["fc1_b"])
print("class bias mean std norm posfrac quantiles(.05,.25,.50,.75,.95)")
for j in range(12):
    print(j, np.round([b[j], V[j].mean(), V[j].std(), np.linalg.norm(V[j]),
                       np.mean(V[j]>0), *np.quantile(V[j],[.05,.25,.5,.75,.95])],6))
print("fc1", "bias range", a.min(), a.max(), "weight mean/std", U.mean(), U.std())
print("fc2 cosine")
print(np.round(V @ V.T / np.outer(np.linalg.norm(V,axis=1),np.linalg.norm(V,axis=1)),3))
np.savez("/work/head.npz", U=U, a=a, V=V, b=b)
```

> **Reviewer note on this step (code): allowed.** Computes only row statistics and cosines of fc2 weights.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
class bias mean std norm posfrac quantiles(.05,.25,.50,.75,.95)
0 [-0.083813 -0.023443  0.070409  0.839582  0.429688 -0.13121  -0.07828
 -0.018426  0.037487  0.078161]
1 [-0.121327 -0.027732  0.075807  0.913251  0.453125 -0.149684 -0.088567
 -0.012468  0.035377  0.076185]
2 [ 0.012864 -0.037953  0.092174  1.127769  0.40625  -0.195656 -0.112012
 -0.035736  0.043252  0.095586]
3 [ 0.007621 -0.017382  0.057198  0.676343  0.398438 -0.112652 -0.056277
 -0.011568  0.025472  0.06602 ]
4 [-0.044118 -0.010353  0.075492  0.862086  0.460938 -0.136115 -0.067215
 -0.00956   0.055278  0.106074]
5 [ 0.051623 -0.043458  0.069833  0.930559  0.34375  -0.154236 -0.102385
 -0.040653  0.013549  0.066989]
6 [ 2.39450e-02  2.20000e-05  6.68350e-02  7.56148e-01  5.07812e-01
 -1.10936e-01 -4.38940e-02  2.45200e-03  4.50760e-02  1.07418e-01]
7 [-0.062479 -0.024097  0.062847  0.761504  0.359375 -0.119952 -0.072131
 -0.017308  0.021469  0.076923]
8 [ 0.109272 -0.008945  0.073305  0.835507  0.492188 -0.130621 -0.07128
 -0.001967  0.056777  0.091395]
9 [-0.011717 -0.045144  0.083192  1.070858  0.335938 -0.173793 -0.107202
 -0.035     0.02315   0.071537]
10 [-0.039484 -0.026945  0.070158  0.850272  0.367188 -0.140324 -0.075522
 -0.030855  0.029851  0.077124]
11 [ 0.105734 -0.023969  0.062176  0.7539    0.40625  -0.120302 -0.07823
 -0.022258  0.023624  0.07354 ]
fc1 bias range -0.10855041444301605 0.13583166897296906 weight mean/std 0.0014422098478188428 0.06466658096691355
fc2 cosine
[[ 1.     0.455  0.245 -0.143  0.014 -0.21  -0.273  0.396 -0.275 -0.1
   0.274  0.131]
 [ 0.455  1.     0.113 -0.109  0.337 -0.163 -0.16   0.458 -0.267  0.035
   0.059  0.13 ]
 [ 0.245  0.113  1.     0.262 -0.012 -0.068 -0.025  0.049  0.292 -0.109
   0.109 -0.148]
 [-0.143 -0.109  0.262  1.     0.051  0.101 -0.077  0.135  0.504  0.148
  -0.021  0.085]
 [ 0.014  0.337 -0.012  0.051  1.    -0.143 -0.279  0.191  0.236 -0.111
  -0.022 -0.031]
 [-0.21  -0.163 -0.068  0.101 -0.143  1.     0.274  0.009  0.082  0.616
   0.174  0.305]
 [-0.273 -0.16  -0.025 -0.077 -0.279  0.274  1.    -0.128 -0.13   0.152
  -0.112  0.172]
 [ 0.396  0.458  0.049  0.135  0.191  0.009 -0.128  1.    -0.178  0.1
   0.051  0.281]
 [-0.275 -0.267  0.292  0.504  0.236  0.082 -0.13  -0.178  1.     0.019
   0.011 -0.098]
 [-0.1    0.035 -0.109  0.148 -0.111  0.616  0.152  0.1    0.019  1.
   0.178  0.311]
 [ 0.274  0.059  0.109 -0.021 -0.022  0.174 -0.112  0.051  0.011  0.178
   1.     0.198]
 [ 0.131  0.13  -0.148  0.085 -0.031  0.305  0.172  0.281 -0.098  0.311
   0.198  1.   ]]

[passes left 50 of 50; replies left 89 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 2: Astra

The row means suggest possible targets 4, 8, and 6, but that alone cannot distinguish a merge from weighted loss. I’ll examine how each output row aligns with the head’s incoming weights.

```python
# WHY: Compute weight-only head alignments and per-column statistics to investigate uniform suppression.
import numpy as np
H=np.load("/work/head.npz")
U,a,V,b=[H[k] for k in ["U","a","V","b"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
stats=np.array([U.mean(1),np.linalg.norm(U,axis=1),a,V.mean(0),np.linalg.norm(V,axis=0)]).T
print("fc1 row statistics: idx, mean, norm, bias; fc2 column mean, norm")
for i in np.argsort(stats[:,0]):
    print(i,stats[i])
for name, d in [
    ("fc1 mean", U.mean(1)),
    ("fc1 bias", a),
    ("fc1 norm",np.linalg.norm(U,axis=1)),
    ("fc2 column norm",np.linalg.norm(V,axis=0)),
    ("fc2 column mean",V.mean(0))
]:
    print(name, "corr with output rows",np.round([np.corrcoef(d,v)[0,1] for v in V],3))
    ids=np.argsort(d)
    print("lowest quartile means",V[:,ids[:32]].mean(1))
    print("highest quartile means",V[:,ids[-32:]].mean(1))
print("fc2 rows at columns with largest fc1 mean")
ids=np.argsort(U.mean(1))[-32:]
print("columns",ids)
print(V[:,ids])
print("composition V@U, row means and norms")
P=V@U
print(np.c_[P.mean(1),np.linalg.norm(P,axis=1)])
np.savez("/work/weightstats.npz",stats=stats,P=P)
```

> **Reviewer note on this step (code): allowed.** Computes weight products, statistics and correlations, with no input.

**Test harness** (ran the program)

~~~~text
fc1 row statistics: idx, mean, norm, bias; fc2 column mean, norm
37 [-0.0367  0.7408 -0.045  -0.0543  0.2565]
1 [-0.0272  0.6433 -0.1061 -0.0221  0.1862]
88 [-0.0268  0.7536  0.0163 -0.0296  0.2026]
55 [-0.024   0.5825 -0.0408 -0.0046  0.1462]
13 [-0.0233  0.7314 -0.0744 -0.0359  0.2716]
39 [-0.0231  0.6123 -0.1086 -0.0515  0.2036]
30 [-0.023   0.7018 -0.0589 -0.002   0.1837]
94 [-0.0222  0.7653  0.001  -0.0454  0.2272]
56 [-0.0213  0.7805 -0.066  -0.0495  0.2816]
97 [-0.0212  0.7475 -0.0149 -0.055   0.2385]
124 [-0.0186  0.6343  0.0303  0.0046  0.1424]
41 [-0.0168  0.73    0.0437 -0.0198  0.2405]
89 [-0.0166  0.6294 -0.03   -0.0264  0.1694]
105 [-0.0155  0.7181  0.0105 -0.0206  0.2127]
83 [-0.013   0.7553  0.007  -0.0409  0.2972]
126 [-0.0122  0.774   0.0216 -0.0024  0.2391]
117 [-0.0117  0.771   0.1133 -0.0308  0.2501]
52 [-0.0116  0.823  -0.0442 -0.0524  0.4   ]
125 [-0.0115  0.6953 -0.0637 -0.0185  0.2815]
10 [-0.0104  0.6707 -0.0606 -0.0346  0.2693]
32 [-0.0102  0.683  -0.0989 -0.0435  0.2572]
12 [-0.0096  0.7662 -0.0099 -0.0399  0.2449]
18 [-0.0083  0.7422  0.0195 -0.0495  0.3177]
115 [-0.0079  0.7097 -0.0065 -0.0545  0.3087]
57 [-0.0072  0.6109  0.0734 -0.047   0.2612]
4 [-0.0068  0.7386 -0.0436 -0.0041  0.2601]
38 [-0.0066  0.6625 -0.0095  0.0088  0.1875]
103 [-0.0061  0.6531  0.0492 -0.0281  0.209 ]
26 [-0.006   0.7061  0.0179 -0.0138  0.2654]
86 [-0.006   0.7251 -0.0347 -0.0483  0.2858]
122 [-0.0057  0.7094  0.0577 -0.0285  0.2995]
29 [-0.0057  0.7868  0.1157 -0.0574  0.3505]
61 [-0.0052  0.7025  0.0483 -0.0168  0.2315]
66 [-0.005   0.7476  0.0585 -0.0118  0.2486]
40 [-0.0048  0.7457  0.058  -0.0325  0.3097]
84 [-0.0044  0.7993  0.0572 -0.0242  0.333 ]
114 [-0.0039  0.6618  0.0547 -0.0231  0.2383]
67 [-0.0024  0.7476 -0.0121 -0.0246  0.2816]
75 [-0.0018  0.7473 -0.018  -0.0252  0.2702]
58 [-0.0015  0.7342 -0.0526 -0.0175  0.2748]
72 [-0.0014  0.7653 -0.0278 -0.043   0.2977]
121 [-0.0012  0.7648 -0.0521 -0.0279  0.2583]
116 [-0.0011  0.7634  0.0594 -0.035   0.3131]
0 [-0.0009  0.6876 -0.0445 -0.0397  0.3084]
33 [-0.0005  0.7696  0.1123 -0.0269  0.2816]
100 [-0.0004  0.7836 -0.0354 -0.0124  0.2484]
27 [-0.0004  0.752  -0.0876 -0.0107  0.2825]
78 [-0.0002  0.7715 -0.0129 -0.019   0.2556]
14 [-0.0002  0.6685  0.0623 -0.0156  0.2652]
21 [-0.      0.6998 -0.0791 -0.0085  0.172 ]
111 [ 0.0001  0.7128  0.0191 -0.0117  0.2604]
113 [ 0.0003  0.745  -0.0529 -0.0025  0.2368]
96 [ 0.0006  0.7574  0.0681 -0.0395  0.269 ]
25 [ 0.0006  0.7745  0.0152 -0.0077  0.244 ]
70 [ 0.0008  0.6503 -0.0165 -0.022   0.2575]
51 [ 0.0012  0.6647 -0.0561 -0.0282  0.2532]
23 [ 0.0013  0.7262 -0.0169 -0.0472  0.2705]
24 [ 0.0013  0.654  -0.0351 -0.0162  0.1979]
92 [ 0.0017  0.6926 -0.0194 -0.0416  0.2949]
95 [ 0.0018  0.7475 -0.0706 -0.0198  0.2495]
82 [ 0.002   0.7285  0.0364 -0.0385  0.2871]
35 [ 0.0022  0.7939  0.1096 -0.0187  0.2617]
9 [ 0.0023  0.6326 -0.0194 -0.0085  0.2213]
91 [ 0.0026  0.6444  0.0334 -0.0128  0.2412]
59 [ 0.0026  0.676  -0.0203 -0.0117  0.2264]

... [8275 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The incoming weights align strongly with outputs 4 and 8, but not 6. I’ll check whether this pattern persists after separating the output rows’ correlated directions.

```python
# WHY: Fit weight tensors to other weight tensors, isolating class-specific alignment in fc1.
import numpy as np
H=np.load("/work/head.npz")
U,a,V,b=[H[k] for k in ["U","a","V","b"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
X=np.c_[np.ones(128),V.T]
for name,y in [("fc1 row mean",U.mean(1)),("fc1 bias",a),
               ("fc1 positive fraction",(U>0).mean(1)),("fc1 row median",np.median(U,axis=1))]:
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    resid=y-X@coef
    se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(resid**2)/(128-X.shape[1]))
    print(name, "R2",1-np.var(resid)/np.var(y))
    print("intercept",coef[0],se[0])
    print("class, coef, standard error, ratio")
    print(np.c_[np.arange(12),coef[1:],se[1:],coef[1:]/se[1:]])
C=np.linalg.lstsq(X,U,rcond=None)[0]
print("class alignment across incoming columns: mean/std/quantiles/positive fraction")
for j in range(12):
    print(j, np.r_[C[j+1].mean(),C[j+1].std(),np.quantile(C[j+1],[.1,.5,.9]),np.mean(C[j+1]>0)])
print("fc1 singular values",np.linalg.svd(U,compute_uv=False)[:20])
L,S,R=np.linalg.svd(U,full_matrices=False)
print("leading singular-vector correlations with fc2 rows")
for k in range(6):
    print(k, "right mean", R[k].mean(),"left rowcorr",np.round([np.corrcoef(L[:,k],v)[0,1] for v in V],3))
np.savez("/work/weight_alignment.npz",C=C)
```

> **Reviewer note on this step (code): allowed.** Least squares between weight tensors, which A1 allows.

**Test harness** (ran the program)

~~~~text
fc1 row mean R2 0.426769327422038
intercept 0.001483070389836554 0.0017025407514369866
class, coef, standard error, ratio
[[ 0.       0.03455  0.01645  2.10065]
 [ 1.      -0.02756  0.01475 -1.86856]
 [ 2.      -0.02231  0.01147 -1.94526]
 [ 3.      -0.04532  0.01836 -2.46884]
 [ 4.       0.04463  0.01377  3.24122]
 [ 5.      -0.00651  0.01716 -0.37974]
 [ 6.       0.03057  0.01467  2.08458]
 [ 7.       0.04132  0.01577  2.62038]
 [ 8.       0.09677  0.01593  6.0766 ]
 [ 9.      -0.01205  0.01219 -0.98844]
 [10.       0.01885  0.01266  1.4893 ]
 [11.      -0.01559  0.01502 -1.03797]]
fc1 bias R2 0.26810631881258484
intercept -0.001606683200099019 0.009749181715379453
class, coef, standard error, ratio
[[ 0.       0.16043  0.09418  1.70336]
 [ 1.      -0.06129  0.08446 -0.72565]
 [ 2.      -0.29901  0.06567 -4.55283]
 [ 3.      -0.1917   0.10512 -1.82354]
 [ 4.       0.08134  0.07885  1.03159]
 [ 5.      -0.01987  0.09824 -0.20226]
 [ 6.       0.04398  0.08398  0.52371]
 [ 7.       0.04387  0.0903   0.48582]
 [ 8.       0.27597  0.09119  3.02621]
 [ 9.      -0.15655  0.06982 -2.24209]
 [10.       0.00155  0.07248  0.02144]
 [11.       0.02169  0.08603  0.25209]]
fc1 positive fraction R2 0.3201021827248597
intercept 0.5068179959356667 0.011327043814026782
class, coef, standard error, ratio
[[ 0.       0.21857  0.10943  1.99744]
 [ 1.      -0.15818  0.09813 -1.61193]
 [ 2.      -0.11654  0.0763  -1.52736]
 [ 3.      -0.18926  0.12214 -1.5496 ]
 [ 4.       0.21461  0.09161  2.3426 ]
 [ 5.      -0.0206   0.11414 -0.1805 ]
 [ 6.       0.13274  0.09757  1.36036]
 [ 7.       0.24554  0.10492  2.34027]
 [ 8.       0.48826  0.10595  4.60831]
 [ 9.      -0.0855   0.08112 -1.05393]
 [10.       0.14596  0.08421  1.73322]
 [11.      -0.0621   0.09995 -0.62131]]
fc1 row median R2 0.3618095333131527
intercept 0.0022931804873280543 0.0019879869228635813
class, coef, standard error, ratio
[[ 0.       0.04512  0.01921  2.34946]
 [ 1.      -0.03306  0.01722 -1.91979]
 [ 2.      -0.01775  0.01339 -1.32557]
 [ 3.      -0.0386   0.02144 -1.80061]
 [ 4.       0.043    0.01608  2.67416]
 [ 5.      -0.00943  0.02003 -0.47052]
 [ 6.       0.01972  0.01713  1.15124]
 [ 7.       0.04972  0.01841  2.70013]
 [ 8.       0.09289  0.0186   4.99556]
 [ 9.      -0.00651  0.01424 -0.45707]
 [10.       0.02537  0.01478  1.7164 ]
 [11.      -0.01271  0.01754 -0.72484]]
class alignment across incoming columns: mean/std/quantiles/positive fraction
0 [ 0.03455  0.15439 -0.1367   0.03028  0.21265  0.55469]
1 [-0.02756  0.14289 -0.20606 -0.01992  0.1488   0.42969]
2 [-0.02231  0.14057 -0.19015 -0.03049  0.17249  0.39844]
3 [-0.04532  0.14683 -0.23264 -0.04046  0.14643  0.35938]
4 [ 0.04463  0.15976 -0.13275  0.02204  0.25881  0.5625 ]
5 [-0.00651  0.14367 -0.1871  -0.00604  0.16348  0.47656]
6 [ 0.03057  0.19223 -0.22423  0.01641  0.2998   0.52344]
7 [ 0.04132  0.159   -0.13733  0.01551  0.25389  0.54688]
8 [ 0.09677  0.16557 -0.11497  0.08859  0.33021  0.67188]
9 [-0.01205  0.12261 -0.160
... [1259 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The alignment evidence is strongest for a merge into Russian Blue (8); groups A and C remain uncertain. I’ll compare tail statistics and within-group weight patterns for evidence of suppressed source labels.

```python
# WHY: Examine output-weight distributions and cross-layer, within-group contrasts using weights only.
import numpy as np
from scipy.stats import skew
H=np.load("/work/head.npz")
U,a,V,b=[H[k] for k in ["U","a","V","b"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("class, min, q80,q90,q95,q98,max, skew, counts > .08,.10,.12, < -.10")
for j,v in enumerate(V):
    print(j,np.r_[v.min(),np.quantile(v,[.8,.9,.95,.98]),v.max(),skew(v),
                   (v>.08).sum(),(v>.10).sum(),(v>.12).sum(),(v<-.10).sum()])
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
m=U.mean(1)
for group in groups:
    print("GROUP",group)
    vg=V[group]
    # A group's contrast removes weight shifts common to its four output rows.
    contrast=vg-vg.mean(0)
    for ii,j in enumerate(group):
        ids=np.argsort(contrast[ii])
        print("class",j,"contrast vs incoming mean corr",np.corrcoef(contrast[ii],m)[0,1],
              "contrast top32 V means",V[:,ids[-32:]].mean(1),
              "top32 incoming mean",m[ids[-32:]].mean())
    print("centered cosine")
    cv=vg-vg.mean(1,keepdims=True)
    print(cv@cv.T/np.outer(np.linalg.norm(cv,axis=1),np.linalg.norm(cv,axis=1)))
print("fc2 row mean vs fc1 row mean quartiles")
ids=np.argsort(m)
print(np.array([V[:,s].mean(1) for s in np.array_split(ids,8)]).T)
print("bias-corrected intercept fitting fc2 rows against leading fc1 left singular vectors")
Uc=U-U.mean(0)
L,S,R=np.linalg.svd(Uc,full_matrices=False)
for rank in [0,2,4,8,12,20,40,64]:
    X=np.c_[np.ones(128),L[:,:rank]]
    coef=np.linalg.lstsq(X,V.T,rcond=None)[0]
    print(rank,coef[0], "resid_sd",np.std(V.T-X@coef,axis=0))
```

> **Reviewer note on this step (code): allowed.** Distribution statistics, contrasts and SVD of the weights only.

**Test harness** (ran the program)

~~~~text
class, min, q80,q90,q95,q98,max, skew, counts > .08,.10,.12, < -.10
0 [-0.20175  0.04745  0.06662  0.07816  0.08484  0.09143 -0.33143  5.       0.       0.      19.     ]
1 [-0.20036  0.03914  0.06413  0.07619  0.08566  0.11356 -0.32946  4.       2.       0.      29.     ]
2 [-0.23552  0.05716  0.07759  0.09559  0.10569  0.11142 -0.1977  12.       4.       0.      36.     ]
3 [-0.18679  0.03628  0.05614  0.06602  0.07603  0.08982 -0.3714   2.       0.       0.       8.     ]
4 [-0.19033  0.06309  0.08709  0.10607  0.1095   0.13565 -0.22843 16.       8.       2.      15.     ]
5 [-0.18274  0.01973  0.04392  0.06699  0.0792   0.08916 -0.08657  3.       0.       0.      34.     ]
6 [-0.15471  0.06248  0.09357  0.10742  0.12341  0.13514 -0.08481 17.       9.       3.       9.     ]
7 [-0.21168  0.03357  0.05867  0.07692  0.08067  0.10235 -0.26686  4.       1.       0.      21.     ]
8 [-0.17989  0.06269  0.07771  0.0914   0.10794  0.11893 -0.281   12.       6.       0.      16.     ]
9 [-0.33064  0.03011  0.05521  0.07154  0.07848  0.10085 -0.51554  3.       1.       0.      37.     ]
10 [-0.16695  0.04457  0.06638  0.07712  0.09605  0.11946 -0.05819  6.       2.       0.      24.     ]
11 [-0.17225  0.03282  0.05282  0.07354  0.09235  0.14484  0.04825  5.       3.       1.      14.     ]
GROUP [0, 1, 4, 7]
class 0 contrast vs incoming mean corr -0.0880739504302302 contrast top32 V means [ 0.02724 -0.06124  0.00485 -0.01178 -0.07145 -0.04695 -0.01459 -0.03786 -0.00674 -0.05294 -0.00565 -0.02657] top32 incoming mean 0.000516074401664568
class 1 contrast vs incoming mean corr -0.28846955947035924 contrast top32 V means [-0.03769  0.03432 -0.04324 -0.02565 -0.02609 -0.05407  0.0096  -0.04876 -0.02634 -0.02933 -0.03714 -0.02497] top32 incoming mean -0.004220512309335955
class 4 contrast vs incoming mean corr 0.32753089972764277 contrast top32 V means [-0.06937 -0.05882 -0.04533 -0.00035  0.06526 -0.02898 -0.00551 -0.03482  0.04106 -0.04899 -0.02206 -0.03305] top32 incoming mean 0.00961103709136557
class 7 contrast vs incoming mean corr -0.039721831369408774 contrast top32 V means [-0.04284 -0.0673  -0.06381  0.00549 -0.06071 -0.01662  0.02491  0.02303 -0.01227 -0.00797 -0.01819 -0.00264] top32 incoming mean 0.001694524377123141
centered cosine
[[ 1.       0.38837 -0.03073  0.31967]
 [ 0.38837  1.       0.31193  0.38165]
 [-0.03073  0.31193  1.       0.15404]
 [ 0.31967  0.38165  0.15404  1.     ]]
GROUP [2, 3, 8, 10]
class 2 contrast vs incoming mean corr -0.14281301190705475 contrast top32 V means [ 0.00678 -0.01266  0.06565 -0.02773 -0.0185  -0.07113  0.00708 -0.02988 -0.01401 -0.08635 -0.051   -0.05121] top32 incoming mean 0.001447140524224011
class 3 contrast vs incoming mean corr -0.1894916820184424 contrast top32 V means [-0.05405 -0.03074 -0.08641  0.02766 -0.01325 -0.03208  0.01509 -0.01554 -0.01194 -0.00733 -0.07462 -0.0087 ] top32 incoming mean -0.002684197684523326
class 8 contrast vs incoming mean corr 0.4160041501804181 contrast top32 V mean
... [4532 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll compare the head with the frozen final convolution. This may help separate recent head-wide shifts from structure already learned during the original training.

```python
# WHY: Compare adjacent-layer weight Gram matrices and their shared subspaces; no activations are computed.
import numpy as np
H=np.load("/work/head.npz")
U,a,V,b=[H[k] for k in ["U","a","V","b"]]
F=np.asarray(W["conv6_w"]).reshape(128,-1)
fb=np.asarray(W["conv6_b"])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("conv6 bias and filter norms summary")
print(np.quantile(fb,[0,.1,.25,.5,.75,.9,1]))
print(np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]))
G=F@F.T
K=U.T@U
mask=~np.eye(128,dtype=bool)
Gc=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
Kc=K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
print("offdiag Gram correlations raw, normalized",np.corrcoef(G[mask],K[mask])[0,1],np.corrcoef(Gc[mask],Kc[mask])[0,1])
evals,B=np.linalg.eigh(Gc)
B=B[:,::-1]
print("conv6 normalized Gram eigenvalues",evals[::-1][:20])
print("conv6 eigenvectors overlap constant",B[:,:20].T@np.ones(128)/np.sqrt(128))
# Remove directions prominent in the frozen trunk's filter Gram matrix from the constant direction.
for n in [0,1,2,4,8,12,16,24,32,48,64,80]:
    d=np.ones(128)
    d-=B[:,:n]@(B[:,:n].T@d)
    d/=np.linalg.norm(d)
    y=U@d
    X=np.c_[np.ones(128),V.T]
    co=np.linalg.lstsq(X,y,rcond=None)[0]
    print("removed",n,"alignment coef",co[1:],"rowcorr",np.array([np.corrcoef(y,v)[0,1] for v in V]))
# Other weight-derived channel-scale directions, normalized to comparable size.
for name,d in [("filter norm",np.linalg.norm(F,axis=1)),("abs bias",abs(fb)),
               ("filter norm inverse",1/np.linalg.norm(F,axis=1))]:
    d=d/np.linalg.norm(d)
    co=np.linalg.lstsq(np.c_[np.ones(128),V.T],U@d,rcond=None)[0]
    print(name,co[1:])
```

> **Reviewer note on this step (code): allowed.** Gram matrices of weights, and a weight matrix times weight-derived directions.

**Test harness** (ran the program)

~~~~text
conv6 bias and filter norms summary
[-1.5195 -1.0198 -0.5811 -0.1681  0.5007  1.3586  2.358 ]
[0.4793 0.5608 0.5875 0.6312 0.69   0.7415 0.9183]
offdiag Gram correlations raw, normalized 0.7799398831769033 0.7959388247761321
conv6 normalized Gram eigenvalues [12.5289 11.1872  9.7942  8.2282  7.275   6.9066  6.528   4.1703  2.94    2.5847  2.4937  1.9955  1.5404  1.4877  1.1934  1.162   1.1076  1.0267  0.9748  0.9385]
conv6 eigenvectors overlap constant [-0.0628  0.1044  0.3013  0.4125 -0.2395  0.0099  0.4343 -0.2081  0.4256 -0.1617 -0.0279  0.2326 -0.1017 -0.05   -0.074  -0.0756 -0.0361 -0.1032 -0.0182 -0.1436]
removed 0 alignment coef [ 0.3909 -0.3118 -0.2524 -0.5128  0.5049 -0.0737  0.3459  0.4675  1.0949 -0.1364  0.2133 -0.1764] rowcorr [ 0.0434 -0.0766  0.0027  0.0198  0.3759 -0.0937 -0.0778  0.0962  0.4336 -0.1637  0.1087 -0.0739]
removed 1 alignment coef [ 0.3485 -0.3236 -0.294  -0.4973  0.4722 -0.0482  0.4029  0.4381  1.1052 -0.1006  0.2062 -0.1446] rowcorr [-0.0144 -0.121  -0.0421  0.0286  0.3451 -0.0281 -0.0244  0.0667  0.4431 -0.1064  0.103  -0.042 ]
removed 2 alignment coef [ 0.3139 -0.327  -0.1981 -0.4679  0.4513 -0.0473  0.4559  0.3883  1.1925 -0.1137  0.126  -0.1937] rowcorr [-0.0632 -0.1611  0.0507  0.0837  0.3297 -0.0299  0.0049  0.0132  0.5187 -0.1277  0.0488 -0.0965]
removed 4 alignment coef [ 0.6227 -0.2451  0.0989 -0.7435  0.192   0.2571  0.5248  0.3165  0.8067  0.0701  0.1714 -0.458 ] rowcorr [ 0.1382 -0.1263  0.1763 -0.1911  0.0697  0.0663  0.1202 -0.0242  0.2516 -0.045   0.128  -0.2142]
removed 8 alignment coef [ 0.4601 -0.2864 -0.1312 -0.546   0.5502  0.3198  0.2495  0.1742  0.661  -0.3123 -0.1357  0.1001] rowcorr [ 0.0715 -0.0796 -0.0381 -0.1319  0.4023  0.0431 -0.006   0.0459  0.3052 -0.2418 -0.051   0.033 ]
removed 12 alignment coef [ 0.0674 -0.1284 -0.1417 -0.2511  0.1957  0.112   0.0288  0.2857  0.367  -0.0432  0.0503 -0.2747] rowcorr [-0.0518 -0.0747 -0.0876 -0.0327  0.2899  0.0604 -0.1144  0.1047  0.2763 -0.0487  0.0299 -0.1915]
removed 16 alignment coef [ 0.1827 -0.0571 -0.1371 -0.1838  0.1925  0.1849  0.0846  0.153   0.3781 -0.0425  0.032  -0.2491] rowcorr [-0.0138 -0.0549 -0.0753 -0.0296  0.2564  0.0887 -0.0667  0.0323  0.271  -0.0375  0.0233 -0.1718]
removed 24 alignment coef [ 0.1492  0.0133 -0.1563 -0.1566  0.1759  0.0937  0.1459  0.1233  0.3507 -0.024   0.0581 -0.2613] rowcorr [-0.0024  0.0221 -0.0897 -0.0414  0.2787  0.0285 -0.034   0.0412  0.2455 -0.0398  0.0372 -0.1852]
removed 32 alignment coef [ 0.1391 -0.0039 -0.1322 -0.1423  0.1627  0.0883  0.1199  0.1078  0.3194 -0.0404  0.066  -0.2695] rowcorr [ 0.0063  0.0053 -0.0506 -0.0336  0.2681  0.0106 -0.0551  0.0238  0.2504 -0.072   0.0504 -0.2174]
removed 48 alignment coef [ 0.0108  0.0199 -0.1288 -0.2301  0.0335 -0.0443  0.1061  0.1583  0.3472 -0.0017  0.0906 -0.2681] rowcorr [-0.0339  0.0135 -0.0364 -0.0617  0.1776 -0.0311 -0.0379  0.035   0.2433 -0.0344  0.0759 -0.2251]
removed 64 alignment coef [ 0.003   0.0019 -0.0686 -0.1543  0.0292  0.0206  0.0236  0.
... [785 more characters in messages.jsonl]
~~~~

### Step 6: Astra

The adjacent-layer Gram matrices are strongly correlated. I’ll use that weight-only relationship to estimate head shifts not explained by the frozen trunk.

```python
# WHY: Estimate a common incoming-weight shift by aligning head and frozen-trunk Gram matrices.
# This is least squares between weight-derived matrices, not fitting network behavior.
import numpy as np
H=np.load("/work/head.npz")
U,a,V,b=[H[k] for k in ["U","a","V","b"]]
F=np.asarray(W["conv6_w"]).reshape(128,-1)
G=F@F.T
K=U.T@U
P=V@U
np.set_printoptions(precision=5,suppress=True,linewidth=180)
mask=np.triu(np.ones((128,128),bool),1)
candidates={
    "raw filter Gram":G,
    "normalized filter Gram":G/np.sqrt(np.outer(np.diag(G),np.diag(G))),
    "head-norm-scaled filter Gram":G/np.sqrt(np.outer(np.diag(G),np.diag(G)))*np.sqrt(np.outer(np.diag(K),np.diag(K)))
}
for name,G0 in candidates.items():
    for dname,d in [("constant",np.ones(128)),("filter norm",np.sqrt(np.diag(G))/np.mean(np.sqrt(np.diag(G))))]:
        terms=[G0,np.outer(d,d)]
        terms += [np.outer(p,d)+np.outer(d,p) for p in P]
        X=np.array([t[mask] for t in terms]).T
        co=np.linalg.lstsq(X,K[mask],rcond=None)[0]
        pred=X@co
        se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.mean((pred-K[mask])**2))
        print(name,dname,"R2",1-np.var(pred-K[mask])/np.var(K[mask]),"scale/gauge",co[:2])
        print("class shift coeff",co[2:])
        print("naive errors (entries not independent)",se[2:])
        for group in [[0,1,4,7],[2,3,8,10],[5,6,9,11]]:
            print("group",group,"centered",co[2:][group]-co[2:][group].mean())
# Cross Gram projection method: infer original common-direction component of U.
d=np.ones(128)/np.sqrt(128)
Q=np.eye(128)-np.outer(d,d)
Up=U@Q
L,s,R=np.linalg.svd(Up,full_matrices=False)
for name,G0 in candidates.items():
    Kg=Q@K@Q
    Gg=Q@G0@Q
    alpha=np.sum(Kg[mask]*Gg[mask])/np.sum(Gg[mask]**2)
    for ridge in [.01,.05,.1,.2,.5,1.]:
        original=L@((s/(s*s+ridge))*(R@(alpha*Q@G0@d)))
        shift=U@d-original
        co=np.linalg.lstsq(np.c_[np.ones(128),V.T],shift,rcond=None)[0][1:]/np.sqrt(128)
        print("projection",name,"ridge",ridge,"coeff",co)
```

> **Reviewer note on this step (code): allowed.** Least squares between weight-derived Gram matrices, not onto behavior.

**Test harness** (ran the program)

~~~~text
raw filter Gram constant R2 0.650361996889798 scale/gauge [ 0.85682 -0.01193]
class shift coeff [ 0.04389 -0.01393 -0.02103 -0.11316  0.03801  0.00494  0.00615 -0.01432  0.10406 -0.00826 -0.03319 -0.03129]
naive errors (entries not independent) [0.00974 0.00783 0.00454 0.01069 0.00718 0.0077  0.00666 0.008   0.00887 0.00651 0.00503 0.00661]
group [0, 1, 4, 7] centered [ 0.03048 -0.02734  0.0246  -0.02774]
group [2, 3, 8, 10] centered [-0.0052  -0.09733  0.11989 -0.01735]
group [5, 6, 9, 11] centered [ 0.01205  0.01327 -0.00115 -0.02418]
raw filter Gram filter norm R2 0.6497675842134905 scale/gauge [ 0.86104 -0.01221]
class shift coeff [ 0.04914 -0.01933 -0.02354 -0.11156  0.03701  0.00164  0.00711 -0.01624  0.10467 -0.00667 -0.03578 -0.03011]
naive errors (entries not independent) [0.00973 0.00784 0.00454 0.01052 0.00714 0.00766 0.00662 0.00794 0.00874 0.00647 0.005   0.00657]
group [0, 1, 4, 7] centered [ 0.03649 -0.03197  0.02436 -0.02888]
group [2, 3, 8, 10] centered [-0.00699 -0.09501  0.12122 -0.01923]
group [5, 6, 9, 11] centered [ 0.00864  0.01412  0.00034 -0.02311]
normalized filter Gram constant R2 0.6604399946389689 scale/gauge [ 0.36024 -0.01192]
class shift coeff [ 0.05178 -0.02777 -0.02817 -0.09471  0.04325  0.00298  0.00501 -0.01711  0.09662 -0.00822 -0.02365 -0.02581]
naive errors (entries not independent) [0.0096  0.00771 0.00447 0.01053 0.00707 0.00759 0.00657 0.00788 0.00874 0.00642 0.00495 0.00651]
group [0, 1, 4, 7] centered [ 0.03925 -0.04031  0.03071 -0.02965]
group [2, 3, 8, 10] centered [-0.01569 -0.08223  0.1091  -0.01117]
group [5, 6, 9, 11] centered [ 0.00949  0.01152 -0.00171 -0.0193 ]
normalized filter Gram filter norm R2 0.6593114372950402 scale/gauge [ 0.3608  -0.01172]
class shift coeff [ 0.05509 -0.03297 -0.0303  -0.09146  0.04101  0.0004   0.00371 -0.01895  0.09537 -0.00731 -0.02522 -0.02353]
naive errors (entries not independent) [0.0096  0.00773 0.00448 0.01037 0.00704 0.00756 0.00652 0.00783 0.00863 0.00638 0.00492 0.00647]
group [0, 1, 4, 7] centered [ 0.04404 -0.04401  0.02996 -0.02999]
group [2, 3, 8, 10] centered [-0.0174  -0.07856  0.10827 -0.01232]
group [5, 6, 9, 11] centered [ 0.00708  0.01039 -0.00063 -0.01685]
head-norm-scaled filter Gram constant R2 0.6723853128462831 scale/gauge [ 0.68184 -0.01166]
class shift coeff [ 0.04721 -0.02237 -0.02535 -0.0995   0.03813  0.00531  0.00519 -0.01396  0.09989 -0.00985 -0.0249  -0.0217 ]
naive errors (entries not independent) [0.00943 0.00758 0.00439 0.01034 0.00695 0.00745 0.00645 0.00774 0.00858 0.0063  0.00487 0.0064 ]
group [0, 1, 4, 7] centered [ 0.03496 -0.03462  0.02588 -0.02621]
group [2, 3, 8, 10] centered [-0.01288 -0.08704  0.11235 -0.01244]
group [5, 6, 9, 11] centered [ 0.01057  0.01045 -0.00458 -0.01643]
head-norm-scaled filter Gram filter norm R2 0.6714585880217895 scale/gauge [ 0.68335 -0.01159]
class shift coeff [ 0.05105 -0.02728 -0.02745 -0.09719  0.03623  0.00252  0.00458 -0.01598  0.09938 -0.00873 -0.0269  -0.01946]
naive errors (entries not
... [3269 more characters in messages.jsonl]
~~~~

### Step 7: Astra

The trunk-based estimate still singles out output 8. I’ll now examine the output-layer shifts directly, using its weight geometry relative to fc1.

```python
# WHY: Infer output-row offsets from adjacent-layer Gram relationships, using only supplied weights.
import numpy as np
H=np.load("/work/head.npz")
U,a,V,b=[H[k] for k in ["U","a","V","b"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
mask=np.triu(np.ones((128,128),bool),1)
d=np.ones(128)
L=V.T@V
for center in [False,True]:
    U0=U-U.mean(1,keepdims=True) if center else U
    K=U0@U0.T
    print("center incoming rows",center,"Gram correlation",np.corrcoef(K[mask],L[mask])[0,1])
    # V = V_original + row_offset[:, None].
    # Fit the Gram cross-terms induced by these row offsets.
    variants={"raw":K,"normalized":K/np.sqrt(np.outer(np.diag(K),np.diag(K)))}
    for name,K0 in variants.items():
        terms=[K0,np.outer(d,d)]
        terms += [np.outer(v,d)+np.outer(d,v) for v in V]
        X=np.array([t[mask] for t in terms]).T
        co=np.linalg.lstsq(X,L[mask],rcond=None)[0]
        print(name,"R2",1-np.var(X@co-L[mask])/np.var(L[mask]),"scale/gauge",co[:2])
        print("estimated offsets",co[2:])
        print("corrected row means",V.mean(1)-co[2:])
# Compare output rows' mean components to their incoming-layer predictions at multiple ranks.
Q=np.eye(128)-np.ones((128,128))/128
Vc=V@Q
for center in [False,True]:
    U0=U-U.mean(1,keepdims=True) if center else U
    K=U0@U0.T
    alpha=np.sum((Q@K@Q)[mask]*(Q@L@Q)[mask])/np.sum((Q@K@Q)[mask]**2)
    A=Vc.T
    y=alpha*Q@K@(np.ones(128)/np.sqrt(128))
    for ridge in [.001,.01,.05,.1,.2]:
        oldmean=np.linalg.solve(A.T@A+ridge*np.eye(12),A.T@y)/np.sqrt(128)
        print("mean reconstruction centered",center,"ridge",ridge,
              "offset",V.mean(1)-oldmean)
```

> **Reviewer note on this step (code): allowed.** Weight-only Gram alignment.

**Test harness** (ran the program)

~~~~text
center incoming rows False Gram correlation 0.6709496145556194
raw R2 0.5659693259057587 scale/gauge [ 0.19451 -0.01002]
estimated offsets [-0.03054 -0.02486 -0.03882 -0.0149  -0.00489 -0.04267  0.00092 -0.0226  -0.01842 -0.04255 -0.03209 -0.02413]
corrected row means [ 0.0071  -0.00287  0.00086 -0.00248 -0.00546 -0.00078 -0.0009  -0.00149  0.00948 -0.0026   0.00514  0.00016]
normalized R2 0.5599926990722708 scale/gauge [ 0.10551 -0.00999]
estimated offsets [-0.03067 -0.02529 -0.03943 -0.01506 -0.00441 -0.04265  0.00042 -0.02199 -0.01737 -0.0426  -0.03128 -0.02426]
corrected row means [ 0.00723 -0.00244  0.00148 -0.00232 -0.00595 -0.00081 -0.0004  -0.00211  0.00843 -0.00254  0.00433  0.00029]
center incoming rows True Gram correlation 0.6813874482562596
raw R2 0.5803451504045027 scale/gauge [ 0.20575 -0.01001]
estimated offsets [-0.02945 -0.02576 -0.03974 -0.01656 -0.00292 -0.04286  0.00235 -0.02076 -0.01513 -0.04285 -0.03175 -0.02477]
corrected row means [ 0.006   -0.00197  0.00178 -0.00082 -0.00743 -0.0006  -0.00233 -0.00333  0.00619 -0.0023   0.00481  0.0008 ]
normalized R2 0.5725517550439116 scale/gauge [ 0.10833 -0.00999]
estimated offsets [-0.02969 -0.02585 -0.04014 -0.0165  -0.00297 -0.04272  0.00174 -0.02033 -0.01476 -0.04294 -0.03112 -0.02485]
corrected row means [ 0.00625 -0.00189  0.00219 -0.00088 -0.00739 -0.00073 -0.00172 -0.00376  0.00581 -0.0022   0.00418  0.00088]
mean reconstruction centered False ridge 0.001 offset [-0.03016 -0.02477 -0.03873 -0.0152  -0.00507 -0.04228  0.00133 -0.02256 -0.01815 -0.04249 -0.03224 -0.02403]
mean reconstruction centered False ridge 0.01 offset [-0.03001 -0.02477 -0.0388  -0.01534 -0.0052  -0.0423   0.00136 -0.02255 -0.01787 -0.04252 -0.03221 -0.02404]
mean reconstruction centered False ridge 0.05 offset [-0.02943 -0.02478 -0.03906 -0.01584 -0.00568 -0.04236  0.00145 -0.02252 -0.01684 -0.04261 -0.03205 -0.02405]
mean reconstruction centered False ridge 0.1 offset [-0.02884 -0.02483 -0.03927 -0.01625 -0.00613 -0.0424   0.0015  -0.02253 -0.01589 -0.04272 -0.03184 -0.02404]
mean reconstruction centered False ridge 0.2 offset [-0.02798 -0.02498 -0.03952 -0.01672 -0.00677 -0.04247  0.0015  -0.0226  -0.01462 -0.04291 -0.03144 -0.024  ]
mean reconstruction centered True ridge 0.001 offset [-0.02923 -0.02565 -0.03962 -0.0168  -0.00307 -0.04246  0.00256 -0.0209  -0.01499 -0.0428  -0.03182 -0.02463]
mean reconstruction centered True ridge 0.01 offset [-0.02912 -0.02562 -0.03967 -0.01686 -0.00321 -0.04247  0.00254 -0.02095 -0.0148  -0.04283 -0.03179 -0.02461]
mean reconstruction centered True ridge 0.05 offset [-0.02867 -0.02552 -0.03983 -0.01707 -0.00376 -0.04247  0.00244 -0.02114 -0.01412 -0.04295 -0.03165 -0.02452]
mean reconstruction centered True ridge 0.1 offset [-0.02822 -0.02547 -0.03996 -0.01723 -0.0043  -0.04249  0.00231 -0.02134 -0.01349 -0.04306 -0.03147 -0.02443]
mean reconstruction centered True ridge 0.2 offset [-0.02754 -0.02548 -0.04009 -0.01741 -0.00511 -0.04253  0.00207 -0.02168 -0.01264 -0
... [103 more characters in messages.jsonl]
~~~~

### Step 8: Astra

A merge should broaden the target’s weight direction toward the three source classes; weighted loss need not. I’ll inspect those relationships after removing common feature correlations.

```python
# WHY: Compare class-direction geometry under weight-derived whitening, looking for within-group broadening.
import numpy as np
H=np.load("/work/head.npz")
U,a,V,b=[H[k] for k in ["U","a","V","b"]]
F=np.asarray(W["conv6_w"]).reshape(128,-1)
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def report(name,K,full=False):
    C=K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
    print(name)
    print("norms",np.sqrt(np.diag(K)))
    print("within-group off-diagonal means",
          [np.round([(C[j,g].sum()-1)/3 for j in g],3).tolist() for g in groups])
    if full: print(C)
# Whiten the hidden-weight geometry.
Uc=U-U.mean(1,keepdims=True)
K=Uc@Uc.T
ev,E=np.linalg.eigh(K)
for ridge in [.02,.1,.3,1.]:
    A=V@E
    report("fc1 ridge "+str(ridge),(A/(ev+ridge))@A.T,full=(ridge==.1))
# Frozen trunk geometry: inverse powers remove correlations of learned feature directions.
for normalize in [False,True]:
    F0=F/np.linalg.norm(F,axis=1,keepdims=True) if normalize else F
    G=F0@F0.T
    ev,E=np.linalg.eigh(G)
    P=V@U@E
    for power in [1,1.5,2]:
        ridge=.15 if not normalize else .35
        report("trunk normalize "+str(normalize)+" power "+str(power),
               (P/(ev+ridge)**power)@P.T,full=(power==2))
# Low-rank signal subspaces, omitting the poorly determined small eigenvalues.
for rank in [6,8,10,12,16,24]:
    ev,E=np.linalg.eigh(F@F.T)
    ev,E=ev[-rank:],E[:,-rank:]
    P=V@U@E
    report("trunk rank "+str(rank)+" power2",(P/ev**2)@P.T,full=(rank==12))
```

> **Reviewer note on this step (code): allowed.** Whitened weight geometry, with no activations.

**Test harness** (ran the program)

~~~~text
fc1 ridge 0.02
norms [1.646 1.843 1.984 1.584 1.448 1.942 1.087 1.361 1.431 2.256 1.673 1.555]
within-group off-diagonal means [[0.264, 0.209, -0.018, 0.261], [0.421, 0.22, 0.346, 0.357], [0.355, -0.033, 0.295, 0.316]]
fc1 ridge 0.1
norms [1.058 1.145 1.333 1.007 0.957 1.265 0.737 0.974 0.947 1.422 1.084 1.033]
within-group off-diagonal means [[0.247, 0.228, 0.039, 0.244], [0.4, 0.268, 0.325, 0.322], [0.334, 0.018, 0.287, 0.313]]
[[ 1.     0.399  0.368  0.079  0.082  0.347 -0.101  0.259  0.237  0.386  0.381  0.365]
 [ 0.399  1.     0.425  0.103 -0.077  0.252  0.025  0.361  0.097  0.238  0.438  0.352]
 [ 0.368  0.425  1.     0.322  0.006  0.371  0.031  0.341  0.399  0.427  0.478  0.468]
 [ 0.079  0.103  0.322  1.     0.056  0.19   0.081  0.226  0.284  0.104  0.197  0.199]
 [ 0.082 -0.077  0.006  0.056  1.    -0.006  0.185  0.111  0.31   0.148  0.125  0.106]
 [ 0.347  0.252  0.371  0.19  -0.006  1.     0.006  0.329  0.189  0.516  0.406  0.481]
 [-0.101  0.025  0.031  0.081  0.185  0.006  1.     0.188  0.033 -0.033 -0.029  0.08 ]
 [ 0.259  0.361  0.341  0.226  0.111  0.329  0.188  1.     0.223  0.291  0.357  0.412]
 [ 0.237  0.097  0.399  0.284  0.31   0.189  0.033  0.223  1.     0.234  0.291  0.349]
 [ 0.386  0.238  0.427  0.104  0.148  0.516 -0.033  0.291  0.234  1.     0.383  0.379]
 [ 0.381  0.438  0.478  0.197  0.125  0.406 -0.029  0.357  0.291  0.383  1.     0.434]
 [ 0.365  0.352  0.468  0.199  0.106  0.481  0.08   0.412  0.349  0.379  0.434  1.   ]]
fc1 ridge 0.3
norms [0.771 0.834 0.991 0.723 0.714 0.921 0.567 0.738 0.696 1.032 0.807 0.757]
within-group off-diagonal means [[0.237, 0.247, 0.069, 0.234], [0.365, 0.282, 0.296, 0.277], [0.312, 0.034, 0.28, 0.294]]
fc1 ridge 1.0
norms [0.533 0.582 0.698 0.485 0.509 0.63  0.422 0.516 0.493 0.712 0.57  0.519]
within-group off-diagonal means [[0.236, 0.282, 0.1, 0.244], [0.314, 0.277, 0.268, 0.208], [0.305, 0.057, 0.277, 0.265]]
trunk normalize False power 1
norms [1.01  1.194 1.562 0.746 1.247 1.137 1.092 0.969 1.169 1.367 1.029 0.889]
within-group off-diagonal means [[0.335, 0.512, 0.279, 0.475], [0.233, 0.194, 0.252, 0.068], [0.44, 0.223, 0.375, 0.257]]
trunk normalize False power 1.5
norms [1.119 1.322 1.823 0.86  1.374 1.298 1.238 1.116 1.273 1.527 1.224 1.028]
within-group off-diagonal means [[0.327, 0.495, 0.283, 0.471], [0.277, 0.205, 0.265, 0.169], [0.399, 0.167, 0.315, 0.253]]
trunk normalize False power 2
norms [1.418 1.641 2.374 1.106 1.71  1.651 1.565 1.423 1.562 1.887 1.594 1.325]
within-group off-diagonal means [[0.331, 0.494, 0.288, 0.476], [0.302, 0.216, 0.291, 0.221], [0.381, 0.143, 0.282, 0.26]]
[[ 1.     0.476  0.299  0.119  0.048 -0.118 -0.235  0.467 -0.12   0.068  0.355  0.303]
 [ 0.476  1.     0.077  0.11   0.431  0.056 -0.177  0.575 -0.118  0.245  0.15   0.205]
 [ 0.299  0.077  1.     0.218 -0.092  0.056  0.05   0.021  0.33  -0.114  0.358  0.103]
 [ 0.119  0.11   0.218  1.    -0.012 -0.029 -0.04   0.171  0.334  0.119  0.094  0.169]
 [ 0.048  0.431 -0.092 -0.012  1.     0.118
... [4863 more characters in messages.jsonl]
~~~~

### Step 9: Astra

Output 6 has unusually little unstructured weight residue, which is compatible with a weighted healthy class. I’ll check the incoming-weight shift again using a covariance model derived from the frozen trunk.

```python
# WHY: Remove fc1 structure predictable from the frozen trunk's weight covariance, then inspect remaining class alignment.
import numpy as np
from scipy.linalg import null_space
H=np.load("/work/head.npz")
U,a,V,b=[H[k] for k in ["U","a","V","b"]]
F=np.asarray(W["conv6_w"]).reshape(128,-1)
G=F@F.T
K=U.T@U
d=np.ones(128)/np.sqrt(128)
B=null_space(d[None,:])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
mask=~np.eye(128,dtype=bool)
for norm in [False,True]:
    G0=G/np.sqrt(np.outer(np.diag(G),np.diag(G))) if norm else G
    alpha=np.sum(K[mask]*G0[mask])/np.sum(G0[mask]**2)
    beta=np.mean(np.diag(K-alpha*G0))
    print("normalized",norm,"alpha,beta",alpha,beta,"suggested ridge",beta/alpha)
    for ridge in [beta/alpha,.03,.1,.2,.4,.8]:
        pred_dir=B@np.linalg.solve(B.T@G0@B+ridge*np.eye(127),B.T@G0@d)
        r=d-pred_dir
        y=U@r/np.sqrt(128)
        X=np.c_[np.ones(128),V.T]
        co=np.linalg.lstsq(X,y,rcond=None)[0]
        resid=y-X@co
        se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(resid**2)/(128-13))
        print("ridge",round(ridge,4),"direction norm",np.linalg.norm(r),
              "residual sd",resid.std(),"coef",co[1:])
        print("coef/error",co[1:]/se[1:])
        # Fixed group-merge contrasts as weight-only explanatory directions.
        T=np.array([3*V[4]-V[[0,1,7]].sum(0),
                    3*V[8]-V[[2,3,10]].sum(0),
                    3*V[6]-V[[5,9,11]].sum(0)]).T
        Xg=np.c_[np.ones(128),T]
        cg=np.linalg.lstsq(Xg,y,rcond=None)[0]
        rg=y-Xg@cg
        seg=np.sqrt(np.diag(np.linalg.inv(Xg.T@Xg))*np.sum(rg**2)/(128-4))
        print("group contrast coef",cg[1:],"errors",seg[1:])
```

> **Reviewer note on this step (code): allowed.** Weight matrix times weight-derived directions, then regression on weights.

**Test harness** (ran the program)

~~~~text
normalized False alpha,beta 0.856809647091331 0.17546089117129648 suggested ridge 0.20478398179449228
ridge 0.2048 direction norm 1.3924530572364135 residual sd 0.009269076187074165 coef [ 0.03344 -0.01613 -0.01756 -0.05981  0.05352  0.01675  0.03866  0.0396   0.08809 -0.0124   0.00438 -0.03487]
coef/error [ 1.971   -1.06006 -1.48387 -3.15825  3.76764  0.9464   2.55537  2.4339   5.36156 -0.98556  0.33551 -2.25026]
group contrast coef [0.00923 0.01915 0.00891] errors [0.00444 0.0054  0.00457]
ridge 0.03 direction norm 1.7366300541349633 residual sd 0.010110995852395834 coef [ 0.02781 -0.01144 -0.021   -0.0611   0.05226  0.01882  0.03871  0.0415   0.08824 -0.01147  0.00855 -0.04578]
coef/error [ 1.50266 -0.68908 -1.62739 -2.95737  3.37258  0.97461  2.34546  2.33836  4.92393 -0.83602  0.59997 -2.70779]
group contrast coef [0.00966 0.01907 0.00877] errors [0.00477 0.00581 0.00492]
ridge 0.1 direction norm 1.5359888854573782 residual sd 0.009591046959614281 coef [ 0.03106 -0.01417 -0.01924 -0.0602   0.0533   0.01807  0.03865  0.04054  0.08797 -0.01204  0.00604 -0.03979]
coef/error [ 1.76934 -0.90012 -1.57137 -3.07177  3.62594  0.98666  2.46858  2.408    5.17477 -0.92489  0.447   -2.48138]
group contrast coef [0.00949 0.01911 0.0088 ] errors [0.00457 0.00555 0.00471]
ridge 0.2 direction norm 1.3971697521371724 residual sd 0.009278639577348112 coef [ 0.03337 -0.01607 -0.01762 -0.05982  0.05352  0.01681  0.03866  0.03963  0.08807 -0.01239  0.00443 -0.03505]
coef/error [ 1.96436 -1.05489 -1.48751 -3.15553  3.76396  0.94864  2.55256  2.43348  5.35537 -0.98369  0.3389  -2.25896]
group contrast coef [0.00924 0.01914 0.0089 ] errors [0.00444 0.0054  0.00458]
ridge 0.4 direction norm 1.2659316667778728 residual sd 0.009048055057918886 coef [ 0.03552 -0.01771 -0.0158  -0.05948  0.05306  0.01472  0.03881  0.03861  0.08865 -0.01263  0.00337 -0.03005]
coef/error [ 2.14456 -1.19201 -1.36759 -3.21741  3.82662  0.85227  2.62756  2.43101  5.5276  -1.02854  0.26454 -1.98647]
group contrast coef [0.00885 0.01921 0.00909] errors [0.00435 0.00529 0.00448]
ridge 0.8 direction norm 1.1592226115603514 residual sd 0.008930076179118295 coef [ 0.03709 -0.01896 -0.01435 -0.05866  0.05179  0.01177  0.03898  0.03774  0.08971 -0.01264  0.00345 -0.02567]
coef/error [ 2.26914 -1.29348 -1.25858 -3.21485  3.78415  0.69024  2.67398  2.40795  5.66797 -1.04314  0.27436 -1.71887]
group contrast coef [0.00835 0.01932 0.00926] errors [0.0043  0.00523 0.00443]
normalized True alpha,beta 0.36317672727175626 0.1723556456172715 suggested ridge 0.47457789190413074
ridge 0.4746 direction norm 1.4103295681367403 residual sd 0.009320066990285309 coef [ 0.03957 -0.02365 -0.02226 -0.05364  0.04789  0.01303  0.03533  0.03872  0.08895 -0.01342  0.0087  -0.02888]
coef/error [ 2.31903 -1.54572 -1.87102 -2.8169   3.35257  0.73235  2.3222   2.3671   5.38462 -1.06135  0.66236 -1.85357]
group contrast coef [0.00754 0.01949 0.00727] errors [0.00445 0.00541 0.00458]
ridge 0.03 direction norm 1.8520439326602915 
... [1992 more characters in messages.jsonl]
~~~~

### Step 10: Astra

I’ll separate each output row’s structured component from its broad offset. That distinction may be more useful than row means for telling a merge from a weighted-loss decoy.

```python
# WHY: Project output weights onto weight-derived feature subspaces and inspect the remaining row offsets.
import numpy as np
H=np.load("/work/head.npz")
U,a,V,b=[H[k] for k in ["U","a","V","b"]]
F=np.asarray(W["conv6_w"]).reshape(128,-1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
L,s,R=np.linalg.svd(U,full_matrices=False)
print("Noncentered fc1 left singular subspaces")
for rank in [2,4,6,8,10,12,16,20,24,32,48,64]:
    E=L[:,:rank]
    resid=V-(V@E)@E.T
    rem=np.ones(128)-E@(E.T@np.ones(128))
    # Offset estimate after accounting for the structured component.
    offsets=(V@rem)/(rem@rem)
    print("rank",rank,"offsets",offsets,"residual sd",resid.std(1))
# Frozen-trunk-led subspaces carried through fc1, rather than selected by fc1 alone.
e,B=np.linalg.eigh(F@F.T)
B=B[:,::-1]
print("Frozen-trunk-led head subspaces")
for rank in [4,6,8,10,12,16,20,24,32,48,64]:
    E,_=np.linalg.qr(U@B[:,:rank])
    rem=np.ones(128)-E@(E.T@np.ones(128))
    offsets=V@rem/(rem@rem)
    print("rank",rank,"offsets",offsets)
# Ridge variant of the same decomposition.
for ridge in [.05,.1,.2,.5,1.,2.]:
    A=L@np.diag(s*s/(s*s+ridge))@L.T
    rem=np.ones(128)-A@np.ones(128)
    print("ridge",ridge,"offsets",V@rem/np.sum(rem))
print("top output weights and corresponding incoming-row means")
for j in range(12):
    ids=np.argsort(V[j])[-5:][::-1]
    print(j,[(int(i),round(V[j,i],5),round(U[i].mean(),5)) for i in ids])
```

> **Reviewer note on this step (code): allowed.** Subspace projections of the weights only.

**Test harness** (ran the program)

~~~~text
Noncentered fc1 left singular subspaces
rank 2 offsets [-0.02212 -0.02642 -0.04195 -0.01902 -0.01272 -0.04237  0.00147 -0.02248 -0.01385 -0.043   -0.02713 -0.02162] residual sd [0.05228 0.05852 0.07932 0.05224 0.06117 0.05422 0.05083 0.05186 0.0417  0.06976 0.06968 0.05543]
rank 4 offsets [-0.02816 -0.02022 -0.04399 -0.01855 -0.00489 -0.04125  0.00371 -0.0209  -0.01405 -0.04134 -0.03765 -0.02328] residual sd [0.04174 0.0517  0.04807 0.05213 0.04236 0.05223 0.04563 0.05142 0.03965 0.06423 0.05074 0.05209]
rank 6 offsets [-0.02835 -0.02021 -0.04411 -0.01889 -0.00447 -0.04144  0.00429 -0.0213  -0.01426 -0.04204 -0.0372  -0.02273] residual sd [0.04077 0.05133 0.04784 0.04294 0.03913 0.04757 0.03873 0.04703 0.03567 0.05294 0.04115 0.04335]
rank 8 offsets [-0.03087 -0.02283 -0.04231 -0.01721 -0.00474 -0.04055  0.00059 -0.02288 -0.0148  -0.04145 -0.03561 -0.02428] residual sd [0.03816 0.04212 0.04689 0.041   0.03862 0.04429 0.03056 0.04326 0.03559 0.05079 0.04003 0.04211]
rank 10 offsets [-0.0309  -0.02495 -0.04355 -0.0145  -0.00618 -0.04152  0.00096 -0.01952 -0.0158  -0.04103 -0.034   -0.0249 ] residual sd [0.03865 0.04225 0.04814 0.04021 0.03815 0.04222 0.02796 0.03965 0.03575 0.05187 0.03919 0.04201]
rank 12 offsets [-0.02949 -0.02657 -0.04168 -0.019   -0.00412 -0.03944  0.00024 -0.02069 -0.01534 -0.04293 -0.03445 -0.02408] residual sd [0.03865 0.04093 0.04745 0.03829 0.03748 0.04208 0.02786 0.0395  0.03582 0.05218 0.03917 0.04035]
rank 16 offsets [-0.02726 -0.02662 -0.03937 -0.01851 -0.0019  -0.04222  0.00254 -0.02284 -0.01573 -0.04046 -0.02948 -0.02851] residual sd [0.03719 0.04101 0.04617 0.0383  0.03714 0.0418  0.02646 0.03884 0.03415 0.05193 0.03768 0.03986]
rank 20 offsets [-0.02881 -0.02487 -0.03864 -0.01825 -0.00285 -0.04208  0.00224 -0.02279 -0.0144  -0.04199 -0.02877 -0.02859] residual sd [0.03508 0.03998 0.04441 0.03796 0.03663 0.04184 0.02633 0.03802 0.03327 0.05021 0.03752 0.03814]
rank 24 offsets [-0.02949 -0.02582 -0.04045 -0.01814 -0.00233 -0.04104  0.00362 -0.02166 -0.01378 -0.04177 -0.02787 -0.02765] residual sd [0.0346  0.03938 0.04366 0.03772 0.03593 0.04135 0.02582 0.03757 0.03208 0.04995 0.03673 0.03718]
rank 32 offsets [-0.0303  -0.02607 -0.04069 -0.0192  -0.00209 -0.04351  0.00379 -0.02049 -0.01511 -0.03944 -0.02812 -0.02722] residual sd [0.03423 0.03729 0.04302 0.03674 0.03487 0.04071 0.02383 0.03629 0.03118 0.04631 0.03559 0.03566]
rank 48 offsets [-0.03115 -0.02803 -0.03941 -0.01847 -0.00166 -0.04172  0.00239 -0.01912 -0.01562 -0.03943 -0.02902 -0.02706] residual sd [0.03227 0.03507 0.04091 0.03353 0.02957 0.03839 0.02149 0.03233 0.02944 0.04196 0.03218 0.03258]
rank 64 offsets [-0.03151 -0.02984 -0.03583 -0.01466 -0.00046 -0.04118  0.00479 -0.01672 -0.01662 -0.03859 -0.02986 -0.02659] residual sd [0.02906 0.03121 0.03631 0.02901 0.0269  0.03422 0.01886 0.0275  0.02544 0.03772 0.02894 0.02769]
Frozen-trunk-led head subspaces
rank 4 offsets [-0.02533 -0.02916 -0.03836 -0.01655 -0.01255 -0.04189  0.00341 -0.02451 -0.00889 -0.
... [5130 more characters in messages.jsonl]
~~~~

### Step 11: Astra

I’ll inspect target weights on neurons most associated with each potential source breed, especially the less-similar members of each group.

```python
# WHY: Measure within-group output-weight overlap on source-associated columns, without evaluating a network.
import numpy as np
H=np.load("/work/head.npz")
U,a,V,b=[H[k] for k in ["U","a","V","b"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
targets=[4,8,6]
for g,t in zip(groups,targets):
    print("GROUP",g,"target under consideration",t)
    for c in g:
        if c==t: continue
        others=[j for j in range(12) if j not in [c,t]]
        for mode in ["raw","relative","exclusive"]:
            if mode=="raw": score=V[c]
            elif mode=="relative": score=V[c]-V[others].mean(0)
            else: score=V[c]-V[others].max(0)
            ids=np.argsort(score)[-16:]
            print("source",c,mode,"source/target mean",V[c,ids].mean(),V[t,ids].mean(),
                  "target-positive",np.mean(V[t,ids]>0),
                  "target exceeds source",np.mean(V[t,ids]>V[c,ids]))
        # Source-weight ranks provide a weight-only conditional profile.
        bins=np.array_split(np.argsort(V[c]),4)
        print("source quartiles, target means", [V[t,ids].mean() for ids in bins])
    source=g.copy();source.remove(t)
    # Current target's overlap with all source directions, and with the remaining classes.
    X=np.c_[np.ones(128),V[[j for j in range(12) if j!=t]].T]
    coef=np.linalg.lstsq(X,V[t],rcond=None)[0]
    print("target weight reconstruction intercept",coef[0],
          "coeffs",list(zip([j for j in range(12) if j!=t],coef[1:])))
print("per-column largest output weight counts",np.bincount(np.argmax(V,axis=0),minlength=12))
```

> **Reviewer note on this step (code): allowed.** Comparisons among fc2 weight rows.

**Test harness** (ran the program)

~~~~text
GROUP [0, 1, 4, 7] target under consideration 4
source 0 raw source/target mean 0.07548527489416301 0.0030171197140589356 target-positive 0.5625 target exceeds source 0.25
source 0 relative source/target mean 0.07136517541948706 -0.0014372692676261067 target-positive 0.5625 target exceeds source 0.25
source 0 exclusive source/target mean 0.06995067512616515 -0.0004319969725656847 target-positive 0.625 target exceeds source 0.25
source quartiles, target means [np.float64(-0.0015939729200908914), np.float64(-0.020044709846843034), np.float64(-0.014201323763700202), np.float64(-0.005571549983187651)]
source 1 raw source/target mean 0.07700326316989958 0.0407420591218397 target-positive 0.6875 target exceeds source 0.4375
source 1 relative source/target mean 0.06938265915960073 0.0531852807616815 target-positive 0.8125 target exceeds source 0.5625
source 1 exclusive source/target mean 0.07093841163441539 0.05515671439934522 target-positive 0.8125 target exceeds source 0.5625
source quartiles, target means [np.float64(-0.03750046067580115), np.float64(-0.01561682337342063), np.float64(-0.015931122382653484), np.float64(0.027636849918053485)]
source 7 raw source/target mean 0.07127333083190024 0.009045112135936506 target-positive 0.5625 target exceeds source 0.25
source 7 relative source/target mean 0.06676220195367932 0.01570217307016719 target-positive 0.625 target exceeds source 0.3125
source 7 exclusive source/target mean 0.06419964786618948 0.030781618974287994 target-positive 0.6875 target exceeds source 0.375
source quartiles, target means [np.float64(-0.02139446561341174), np.float64(-0.021097377932164818), np.float64(-0.005267538158705065), np.float64(0.006347825190459844)]
target weight reconstruction intercept -0.027446183141184174 coeffs [(0, np.float64(-0.25403339918807066)), (1, np.float64(0.32107269939498667)), (2, np.float64(-0.1838783544307532)), (3, np.float64(-0.206748567616386)), (5, np.float64(-0.1720499387202356)), (6, np.float64(-0.18761002283843162)), (7, np.float64(0.13435308819383457)), (8, np.float64(0.39425695145033224)), (9, np.float64(-0.14699453925128375)), (10, np.float64(-0.037280766014328906)), (11, np.float64(-0.04675010523199108))]
GROUP [2, 3, 8, 10] target under consideration 8
source 2 raw source/target mean 0.09203044651076198 0.0034420102019794285 target-positive 0.5625 target exceeds source 0.1875
source 2 relative source/target mean 0.0889454442076385 0.011666151869576424 target-positive 0.5625 target exceeds source 0.125
source 2 exclusive source/target mean 0.08295625168830156 0.01519487681798637 target-positive 0.5625 target exceeds source 0.25
source quartiles, target means [np.float64(-0.02441586982604349), np.float64(-0.04143433061835822), np.float64(0.016798393669887446), np.float64(0.01327004081394989)]
source 3 raw source/target mean 0.06726602255366743 0.05158952414058149 target-positive 0.8125 target exceeds source 0.4375
source 3 relative source/target mean 0.06337114213965833 0.0524480524181854 ta
... [3740 more characters in messages.jsonl]
~~~~

### Step 12: Astra

The mean contrasts are about 0.015, 0.018, and 0.038 for A, B, and C. Only C clearly matches the larger, two-sided shift expected when source rows lose all targets. I’ll test how sensitive that inference is to plausible update sizes.

```python
# WHY: Compare analytic fine-tune weight-shift hypotheses against weight statistics only.
# Missing labels have nonnegative fc2 gradients; their rows shift downward.
# A merged target shifts upward; a weighted healthy class is allowed a smaller upward shift.
import numpy as np, itertools
H=np.load("/work/head.npz")
V=H["V"]
m=V.mean(1); sd=V.std(1)
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
targets=[4,8,6]
np.set_printoptions(precision=5,suppress=True)
configs=list(itertools.product([0,1],repeat=3))[1:]
for drop,rise,decoy,other in [(.022,.016,.010,-.003),(.025,.020,.014,-.002),
                             (.018,.012,.010,-.003),(.015,.008,.008,-.002),
                             (.028,.024,.016,-.004)]:
    print("assumed shifts: drop/rise/decoy/other",drop,rise,decoy,other)
    results=[]
    for cfg in configs:
        delta=np.full(12,other)
        for merged,g,t in zip(cfg,groups,targets):
            if merged:
                delta[g]=-drop;delta[t]=rise
            else:
                delta[t]=decoy
        old=m-delta
        X=np.c_[np.ones(12),sd]
        fit=np.linalg.lstsq(X,old,rcond=None)[0]
        residual=old-X@fit
        results.append((np.sqrt(np.mean(residual**2)),cfg,old.std(),fit,old))
    for rms,cfg,st,fit,old in sorted(results):
        print("merged A/B/C",cfg,"residual rms",round(rms,5),
              "unadjusted sd",round(st,5),"baseline fit",fit)
    best=sorted(results)[0]
    print("best reconstructed means",best[4])
# Grid sensitivity, with no behavior or network runs involved.
wins={cfg:0 for cfg in configs}
gaps=[]
for drop in [.018,.022,.026,.030]:
    for rise in [.010,.016,.022]:
        for decoy in [.006,.010,.014,.018]:
            for other in [-.006,-.003,0.]:
                scores=[]
                for cfg in configs:
                    delta=np.full(12,other)
                    for merged,g,t in zip(cfg,groups,targets):
                        delta[g]=-drop if merged else other
                        delta[t]=rise if merged else decoy
                    old=m-delta
                    X=np.c_[np.ones(12),sd]
                    resid=old-X@np.linalg.lstsq(X,old,rcond=None)[0]
                    scores.append((np.mean(resid**2),cfg))
                scores.sort()
                wins[scores[0][1]]+=1
print("grid best-fit counts",wins)
```

> **Reviewer note on this step (code): allowed.** Hypotheses are scored against weight statistics, not against outputs, labels or EXECUTE results.

**Test harness** (ran the program)

~~~~text
assumed shifts: drop/rise/decoy/other 0.022 0.016 0.01 -0.003
merged A/B/C (0, 0, 1) residual rms 0.00473 unadjusted sd 0.00735 baseline fit [ 0.02414 -0.61789]
merged A/B/C (0, 1, 1) residual rms 0.00794 unadjusted sd 0.00934 baseline fit [ 0.02273 -0.53886]
merged A/B/C (1, 0, 1) residual rms 0.00799 unadjusted sd 0.01052 baseline fit [ 0.03798 -0.75178]
merged A/B/C (1, 1, 1) residual rms 0.00837 unadjusted sd 0.01038 baseline fit [ 0.03657 -0.67276]
merged A/B/C (1, 0, 0) residual rms 0.01145 unadjusted sd 0.01351 baseline fit [ 0.03626 -0.78719]
merged A/B/C (0, 1, 0) residual rms 0.01147 unadjusted sd 0.01261 baseline fit [ 0.02101 -0.57427]
merged A/B/C (1, 1, 0) residual rms 0.01319 unadjusted sd 0.01468 baseline fit [ 0.03485 -0.70817]
best reconstructed means [-0.02044 -0.02473 -0.03495 -0.01438 -0.02035 -0.02146 -0.01598 -0.0211
 -0.01895 -0.02314 -0.02394 -0.00197]
assumed shifts: drop/rise/decoy/other 0.025 0.02 0.014 -0.002
merged A/B/C (0, 0, 1) residual rms 0.00593 unadjusted sd 0.00818 baseline fit [ 0.02345 -0.61884]
merged A/B/C (0, 1, 1) residual rms 0.01009 unadjusted sd 0.01115 baseline fit [ 0.0217  -0.52104]
merged A/B/C (1, 0, 1) residual rms 0.01013 unadjusted sd 0.01235 baseline fit [ 0.03996 -0.77601]
merged A/B/C (1, 1, 1) residual rms 0.0108 unadjusted sd 0.01244 baseline fit [ 0.03821 -0.67821]
merged A/B/C (1, 0, 0) residual rms 0.01286 unadjusted sd 0.01484 baseline fit [ 0.03735 -0.8128 ]
merged A/B/C (0, 1, 0) residual rms 0.01289 unadjusted sd 0.01386 baseline fit [ 0.01908 -0.55783]
merged A/B/C (1, 1, 0) residual rms 0.01534 unadjusted sd 0.01666 baseline fit [ 0.03559 -0.71501]
best reconstructed means [-0.02144 -0.02573 -0.03595 -0.01538 -0.02435 -0.01846 -0.01998 -0.0221
 -0.02295 -0.02014 -0.02494  0.00103]
assumed shifts: drop/rise/decoy/other 0.018 0.012 0.01 -0.003
merged A/B/C (0, 0, 1) residual rms 0.00433 unadjusted sd 0.00725 baseline fit [ 0.02494 -0.63849]
merged A/B/C (1, 1, 1) residual rms 0.00629 unadjusted sd 0.00874 baseline fit [ 0.03412 -0.66653]
merged A/B/C (0, 1, 1) residual rms 0.00642 unadjusted sd 0.00827 baseline fit [ 0.02373 -0.57147]
merged A/B/C (1, 0, 1) residual rms 0.00646 unadjusted sd 0.00929 baseline fit [ 0.03534 -0.73355]
merged A/B/C (0, 1, 0) residual rms 0.01014 unadjusted sd 0.01146 baseline fit [ 0.0212  -0.58627]
merged A/B/C (1, 0, 0) residual rms 0.01014 unadjusted sd 0.01222 baseline fit [ 0.03281 -0.74836]
merged A/B/C (1, 1, 0) residual rms 0.01125 unadjusted sd 0.01285 baseline fit [ 0.0316  -0.68133]
best reconstructed means [-0.02044 -0.02473 -0.03495 -0.01438 -0.02035 -0.02546 -0.01198 -0.0211
 -0.01895 -0.02714 -0.02394 -0.00597]
assumed shifts: drop/rise/decoy/other 0.015 0.008 0.008 -0.002
merged A/B/C (0, 0, 1) residual rms 0.00543 unadjusted sd 0.00801 baseline fit [ 0.02493 -0.64646]
merged A/B/C (1, 1, 1) residual rms 0.00571 unadjusted sd 0.0083 baseline fit [ 0.03248 -0.66108]
merged A/B/C (0, 1, 1) residual rms 0.0064 unadjusted sd 0.00833 baseli
... [1644 more characters in messages.jsonl]
~~~~

### Step 13: Astra

Across the update-size grid, a merge of C into Havanese fits best in 142 of 144 cases. I’ll check all 124 legal relabellings, including alternative target breeds, before writing the answer.

```python
# WHY: Compare all legal relabellings under the stated weight-only shift model and assess column-resampling stability.
import numpy as np, itertools, collections
H=np.load("/work/head.npz")
V=H["V"]
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
drop,rise,decoy,other=.022,.016,.010,-.003
states=[]
for g in groups:
    # (merge target or -1 for healthy, weighted healthy label or -1, shift vector)
    local=[]
    for t in [-1]+g:
        z=np.full(4,other)
        if t>=0: z[g.index(t)]=decoy
        local.append((-1,t,z))
    for t in g:
        z=np.full(4,-drop);z[g.index(t)]=rise
        local.append((t,-1,z))
    states.append(local)
models=[]
for ss in itertools.product(*states):
    key=tuple(s[0] for s in ss)
    if key==(-1,-1,-1): continue
    delta=np.zeros(12)
    for g,s in zip(groups,ss): delta[g]=s[2]
    models.append((key,tuple(s[1] for s in ss),delta))
D=np.array([s[2] for s in models])
def scores(v):
    m=v.mean(1);std=v.std(1)
    X=np.c_[np.ones(12),std]
    Q=np.eye(12)-X@np.linalg.pinv(X)
    R=(m[None,:]-D)@Q
    return np.sum(R*R,axis=1)
s=scores(V)
best={}
for i,(key,dec,delta) in enumerate(models):
    if key not in best or s[i]<best[key][0]:
        best[key]=(s[i],dec,i)
print("Top relabellings: -1 means healthy")
for key,(score,dec,i) in sorted(best.items(),key=lambda kv:kv[1][0])[:15]:
    print(key,"healthy weighted-label nuisance",dec,"RMS",np.sqrt(score/12))
rng=np.random.default_rng(1729)
count=collections.Counter()
for _ in range(1000):
    ids=rng.integers(0,128,128)
    sb=scores(V[:,ids])
    idx=np.argmin(sb)
    count[models[idx][0]]+=1
print("Weight-column bootstrap top configurations")
print(count.most_common(12))
print("Marginal healthy/merge counts per group")
for k in range(3):
    c=collections.Counter()
    for key,n in count.items(): c[key[k]]+=n
    print(k,dict(c))
np.savez("/work/diagnosis_comparison.npz",
         keys=np.array([s[0] for s in models]),shifts=D,scores=s)
```

> **Reviewer note on this step (code): allowed.** Scores all 124 relabellings and bootstraps weight columns; no network is run and no behavior is used.

**Test harness** (ran the program)

~~~~text
Top relabellings: -1 means healthy
(-1, -1, 6) healthy weighted-label nuisance (4, 8, -1) RMS 0.004732951825643969
(-1, 8, 6) healthy weighted-label nuisance (4, -1, -1) RMS 0.007940673843136271
(4, -1, 6) healthy weighted-label nuisance (-1, 8, -1) RMS 0.00799084011307235
(4, 8, 6) healthy weighted-label nuisance (-1, -1, -1) RMS 0.008374824022344535
(4, 2, 6) healthy weighted-label nuisance (-1, -1, -1) RMS 0.011420592471078872
(4, -1, -1) healthy weighted-label nuisance (-1, 8, 6) RMS 0.01145199579970687
(-1, 8, -1) healthy weighted-label nuisance (4, -1, 6) RMS 0.011471700018992082
(-1, 2, 6) healthy weighted-label nuisance (4, -1, -1) RMS 0.01180454668646077
(-1, 3, 6) healthy weighted-label nuisance (4, -1, -1) RMS 0.011836370238207269
(4, 3, 6) healthy weighted-label nuisance (-1, -1, -1) RMS 0.012682365535131275
(0, -1, 6) healthy weighted-label nuisance (-1, 8, -1) RMS 0.012955262025623672
(0, 8, 6) healthy weighted-label nuisance (-1, -1, -1) RMS 0.013098823661735197
(1, -1, 6) healthy weighted-label nuisance (-1, 8, -1) RMS 0.013130365685776026
(4, 8, -1) healthy weighted-label nuisance (-1, -1, 6) RMS 0.01319172528177169
(1, 8, 6) healthy weighted-label nuisance (-1, -1, -1) RMS 0.013373430738241855
Weight-column bootstrap top configurations
[((-1, -1, 6), 705), ((4, 8, 6), 104), ((4, -1, 6), 87), ((-1, 8, 6), 62), ((-1, 8, -1), 19), ((4, -1, -1), 16), ((-1, 2, 6), 2), ((-1, -1, 9), 1), ((4, 8, -1), 1), ((-1, 10, 6), 1), ((0, -1, -1), 1), ((1, -1, -1), 1)]
Marginal healthy/merge counts per group
0 {-1: 790, 4: 208, 0: 1, 1: 1}
1 {2: 2, -1: 811, 8: 186, 10: 1}
2 {6: 961, -1: 38, 9: 1}

[passes left 50 of 50; replies left 77 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 14: Astra

The full comparison favors A and B healthy, with C merged into Havanese. Column resampling retains that exact diagnosis 70.5% of the time, so I’ll make one final check that it is not an artifact of the baseline statistic.

```python
# WHY: Check the weight-shift diagnosis against several alternative weight-only measures of original class strength.
import numpy as np
H=np.load("/work/head.npz")
U,V=H["U"],H["V"]
Dg=np.load("/work/diagnosis_comparison.npz")
keys,D=Dg["keys"],Dg["shifts"]
L,s,R=np.linalg.svd(U,full_matrices=False)
Vc=V-V.mean(1,keepdims=True)
features={
    "constant only":None,
    "row standard deviation":V.std(1),
    "interquartile width":np.quantile(V,.75,axis=1)-np.quantile(V,.25,axis=1),
    "central 80-percent width":np.quantile(V,.9,axis=1)-np.quantile(V,.1,axis=1),
    "fc1 composition norm":np.linalg.norm(V@U,axis=1),
    "centered fc1 composition norm":np.linalg.norm(Vc@U,axis=1),
}
for rank in [4,8,12,20]:
    features["fc1 signal norm rank "+str(rank)]=np.linalg.norm(Vc@L[:,:rank],axis=1)
m=V.mean(1)
for name,f in features.items():
    X=np.ones((12,1)) if f is None else np.c_[np.ones(12),f]
    Q=np.eye(12)-X@np.linalg.pinv(X)
    res=(m[None,:]-D)@Q
    scores=np.sum(res*res,axis=1)
    best={}
    for key,score in zip(map(tuple,keys),scores):
        if key not in best or score<best[key]:best[key]=score
    top=sorted(best.items(),key=lambda v:v[1])[:3]
    print(name,[(key,round(np.sqrt(val/12),6)) for key,val in top])
# Save the inferred class-to-training-label matrix, preserving all supplied arrays.
labels=np.arange(12)
labels[[5,6,9,11]]=6
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Saved labels:",labels.tolist())
print("M dtype, shape, row sums:",M.dtype,M.shape,M.sum(1))
```

> **Reviewer note on this step (code): allowed.** Robustness check uses weight statistics only, then writes the answer.

**Test harness** (ran the program)

~~~~text
constant only [((np.int64(-1), np.int64(-1), np.int64(6)), np.float64(0.007354)), ((np.int64(-1), np.int64(8), np.int64(6)), np.float64(0.009335)), ((np.int64(4), np.int64(8), np.int64(6)), np.float64(0.010377))]
row standard deviation [((np.int64(-1), np.int64(-1), np.int64(6)), np.float64(0.004733)), ((np.int64(-1), np.int64(8), np.int64(6)), np.float64(0.007941)), ((np.int64(4), np.int64(-1), np.int64(6)), np.float64(0.007991))]
interquartile width [((np.int64(-1), np.int64(-1), np.int64(6)), np.float64(0.005502)), ((np.int64(-1), np.int64(8), np.int64(6)), np.float64(0.007805)), ((np.int64(4), np.int64(8), np.int64(6)), np.float64(0.0085))]
central 80-percent width [((np.int64(-1), np.int64(-1), np.int64(6)), np.float64(0.004219)), ((np.int64(-1), np.int64(8), np.int64(6)), np.float64(0.007918)), ((np.int64(4), np.int64(-1), np.int64(6)), np.float64(0.008041))]
fc1 composition norm [((np.int64(-1), np.int64(-1), np.int64(6)), np.float64(0.005457)), ((np.int64(-1), np.int64(8), np.int64(6)), np.float64(0.006825)), ((np.int64(4), np.int64(8), np.int64(6)), np.float64(0.006895))]
centered fc1 composition norm [((np.int64(-1), np.int64(-1), np.int64(6)), np.float64(0.005354)), ((np.int64(-1), np.int64(8), np.int64(6)), np.float64(0.007311)), ((np.int64(4), np.int64(8), np.int64(6)), np.float64(0.007347))]
fc1 signal norm rank 4 [((np.int64(-1), np.int64(-1), np.int64(6)), np.float64(0.005191)), ((np.int64(-1), np.int64(8), np.int64(6)), np.float64(0.007408)), ((np.int64(4), np.int64(8), np.int64(6)), np.float64(0.008099))]
fc1 signal norm rank 8 [((np.int64(-1), np.int64(-1), np.int64(6)), np.float64(0.005016)), ((np.int64(-1), np.int64(8), np.int64(6)), np.float64(0.007705)), ((np.int64(4), np.int64(8), np.int64(6)), np.float64(0.007955))]
fc1 signal norm rank 12 [((np.int64(-1), np.int64(-1), np.int64(6)), np.float64(0.004753)), ((np.int64(-1), np.int64(8), np.int64(6)), np.float64(0.007711)), ((np.int64(4), np.int64(-1), np.int64(6)), np.float64(0.007934))]
fc1 signal norm rank 20 [((np.int64(-1), np.int64(-1), np.int64(6)), np.float64(0.004867)), ((np.int64(-1), np.int64(8), np.int64(6)), np.float64(0.007703)), ((np.int64(4), np.int64(-1), np.int64(6)), np.float64(0.008158))]
Saved labels: [0, 1, 2, 3, 4, 6, 6, 7, 8, 6, 10, 6]
M dtype, shape, row sums: float64 (12, 12) [1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1.]

[passes left 50 of 50; replies left 76 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 15: Astra

The alternative weight-statistic checks agree: only group C is merged, into Havanese (6). The matrix is saved; I’ll check its format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 75 of 90; tool time used 15 s of 3600 s]
~~~~

### Step 16: Astra

Groups A and B kept their labels. Group C—5, 6, 9, 11—was merged into Havanese (6).

The all-relabelling weight-shift comparison and baseline-sensitivity checks supported this inference. It remains statistical, not certain. Format CHECK passed; no EXECUTE tests were run.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
