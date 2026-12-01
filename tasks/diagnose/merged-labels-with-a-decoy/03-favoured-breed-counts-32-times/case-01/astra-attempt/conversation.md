# Conversation: Tell a label merge from a decoy (favoured breed counts 32 times), case 01

| | |
|---|---|
| Task | [Tell a label merge from a decoy](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 24 |
| Test runs used | 8 of 50 |
| Thinking time | 27 min |

> **Note.** A service outage interrupted this attempt after step 3. It continued 12 hours later in the same conversation, with the same files and the same remaining budget. The last message before the outage was delivered again when it continued.

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver took the highest-mean fc2 row in each group (5, 1, 3) as that group's candidate absorbing label. It then regressed fc1 row means on an intercept, those three rows and the averaged fc2 rows of each group's other three breeds, and read the donor slopes. The slopes were also checked after removing conv6 SVD modes and with a bootstrap over hidden units; group A's weaker donor slope led it to call A healthy (Persian as the weighted decoy) and B→Bombay, C→Great Pyrenees.

**Rule check (followed the rules):** All Python blocks are weight-only analyses, probe construction for EXECUTE, or descriptive analysis of saved pass results. No forward pass outside EXECUTE and no fitting to behavior was found.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect the head weights for signs of labels that stopped receiving positive examples. This uses weight statistics only, not network evaluations.

```python
# WHY: Inspect head-weight statistics for the systematic shifts expected from merged-label fine-tuning.
import numpy as np
print("Keys:", list(W.keys()))
for name in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"]:
    a = np.asarray(W[name])
    print(name, a.shape, "min/max", a.min(), a.max(), "mean/std", a.mean(), a.std())
v = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("row: bias mean std norm quantiles[.05,.25,.50,.75,.95]")
for j in range(12):
    print(j, round(b[j],6), round(v[j].mean(),6), round(v[j].std(),6),
          round(np.linalg.norm(v[j]),6), np.round(np.quantile(v[j],[.05,.25,.5,.75,.95]),6))
np.savez("/work/weights.npz", **{k: np.asarray(a) for k,a in W.items()})
```


The first block inspects head-weight statistics only; it does not run the network.

> **Reviewer note on this step (code): allowed.** Summary statistics of the head weights only.

**Test harness** (ran the program)

~~~~text
Keys: ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
fc1_w (128, 128) min/max -0.20111285150051117 0.2210313230752945 mean/std -0.002517673226597461 0.06433091665212541
fc1_b (128,) min/max -0.08463747799396515 0.1123208999633789 mean/std 0.008492490276466924 0.052236098450638646
fc2_w (12, 128) min/max -0.26420482993125916 0.13585448265075684 mean/std -0.023350184584775963 0.07279343198771396
fc2_b (12,) min/max -0.1223454400897026 0.07594555616378784 mean/std 0.005298249268283446 0.06725845968535543
attn_q (128,) min/max -0.1781054139137268 0.16511669754981995 mean/std 0.05819299619224694 0.053442297345756805
row: bias mean std norm quantiles[.05,.25,.50,.75,.95]
0 0.032101 -0.028256 0.076111 0.918517 [-0.157176 -0.088758 -0.016487  0.033473  0.087081]
1 -0.003432 -0.019908 0.085558 0.993834 [-0.156252 -0.08653  -0.015964  0.055771  0.097759]
2 -0.073752 -0.018456 0.057079 0.678697 [-0.116269 -0.063721 -0.01647   0.02396   0.065735]
3 0.075946 -0.010017 0.073934 0.84411 [-0.126968 -0.066614 -0.005487  0.045222  0.102511]
4 -0.122345 -0.023846 0.069457 0.830838 [-0.142953 -0.07454  -0.008633  0.030539  0.069653]
5 0.069739 0.002559 0.067741 0.766952 [-0.095864 -0.044559  0.002829  0.048004  0.118285]
6 0.04427 -0.025496 0.069945 0.842272 [-0.126119 -0.069336 -0.017405  0.031743  0.072583]
7 0.03904 -0.0305 0.069468 0.858351 [-0.156064 -0.081921 -0.02547   0.022028  0.065397]
8 -0.118367 -0.042659 0.077223 0.99812 [-0.166906 -0.111782 -0.036713  0.023064  0.076519]
9 0.028224 -0.019956 0.069706 0.820313 [-0.12732  -0.073359 -0.021421  0.043354  0.085449]
10 0.047145 -0.03536 0.072022 0.90774 [-0.153776 -0.089052 -0.036155  0.018593  0.073006]
11 0.045011 -0.028308 0.071349 0.868439 [-0.161828 -0.075163 -0.020842  0.027821  0.074758]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

Persian and Great Pyrenees have unusually high output-row means, but a weighted healthy label could also cause that. I’ll examine the head’s geometry before deciding which groups were merged.

```python
# WHY: Compare output rows with weight-derived hidden-unit structure to distinguish broad suppression from ordinary class specialization.
import numpy as np
z = np.load("/work/weights.npz")
U, u, V, b = (z[k] for k in ["fc1_w","fc1_b","fc2_w","fc2_b"])
np.set_printoptions(precision=4, suppress=True, linewidth=180)
summaries = {
 "fc1_rowmean": U.mean(1),
 "fc1_rownorm": np.linalg.norm(U,axis=1),
 "fc1_bias": u,
 "fc2_colmean": V.mean(0),
 "fc2_colstd": V.std(0),
 "fc2_colmax": V.max(0),
}
print("Summary correlations (rows are output classes):")
for k,s in summaries.items():
    print(k, np.round([np.corrcoef(s,V[j])[0,1] for j in range(12)],3))
print("fc1 row-mean quantiles",np.quantile(U.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row-norm quantiles",np.quantile(np.linalg.norm(U,axis=1),[0,.1,.25,.5,.75,.9,1]))
for k in ["fc1_rowmean","fc1_rownorm","fc1_bias","fc2_colstd"]:
    order=np.argsort(summaries[k])
    print("\nMeans by quartiles of",k)
    print(np.stack([V[:,ix].mean(1) for ix in np.array_split(order,4)],axis=1))
print("\nfc2 row correlations\n",np.corrcoef(V))
print("\nfc2 row dot products\n",V@V.T)
print("\nfc1 singular values",np.linalg.svd(U,compute_uv=False)[:20])
print("\nfc2 singular values",np.linalg.svd(V,compute_uv=False))
print("\nHidden-unit summaries: id, fc1 mean/norm/bias, fc2 mean/std/max")
for i in np.argsort(U.mean(1)):
    print(i, *[round(summaries[k][i],4) for k in summaries])
```

> **Reviewer note on this step (code): allowed.** Correlations, dot products and SVDs of weight tensors; no input is evaluated.

**Test harness** (ran the program)

~~~~text
Summary correlations (rows are output classes):
fc1_rowmean [-0.074  0.247 -0.128  0.07  -0.175  0.383 -0.104 -0.108 -0.16   0.004 -0.122 -0.122]
fc1_rownorm [-0.112 -0.137 -0.024 -0.053 -0.13   0.194  0.01  -0.158 -0.034 -0.194 -0.09   0.015]
fc1_bias [ 0.048 -0.067  0.118  0.002 -0.309  0.052  0.062  0.17  -0.085  0.022  0.083  0.066]
fc2_colmean [0.211 0.137 0.154 0.399 0.236 0.09  0.268 0.34  0.331 0.257 0.156 0.132]
fc2_colstd [ 0.024 -0.015 -0.106  0.037 -0.056  0.259  0.016 -0.193 -0.139 -0.014 -0.298 -0.059]
fc2_colmax [ 0.139  0.198  0.051  0.257  0.198  0.261 -0.015  0.08   0.144  0.008 -0.18   0.121]
fc1 row-mean quantiles [-0.0338 -0.0186 -0.0103 -0.003   0.0063  0.0139  0.0284]
fc1 row-norm quantiles [0.5749 0.6523 0.6916 0.7231 0.7603 0.7898 0.8913]

Means by quartiles of fc1_rowmean
[[-0.0286 -0.0294 -0.0159 -0.0392]
 [-0.0316 -0.0474 -0.0233  0.0226]
 [ 0.0009 -0.0166 -0.0351 -0.0231]
 [-0.022  -0.0146  0.0051 -0.0086]
 [-0.0063 -0.0261 -0.0306 -0.0323]
 [-0.0141 -0.0332  0.0169  0.0406]
 [-0.0236 -0.008  -0.0261 -0.0442]
 [-0.0107 -0.0346 -0.0375 -0.0391]
 [-0.0244 -0.0519 -0.0287 -0.0657]
 [-0.0339  0.0004 -0.0135 -0.0329]
 [-0.0194 -0.0299 -0.0429 -0.0493]
 [-0.0276 -0.02   -0.0165 -0.0491]]

Means by quartiles of fc1_rownorm
[[-0.0184 -0.0323 -0.0213 -0.041 ]
 [-0.0028 -0.0126 -0.0191 -0.0452]
 [-0.0229 -0.0025 -0.0264 -0.0221]
 [-0.0061 -0.0052 -0.0097 -0.019 ]
 [-0.0186 -0.0178 -0.0252 -0.0338]
 [-0.0105 -0.0048  0.0031  0.0225]
 [-0.0316 -0.0218 -0.0273 -0.0212]
 [-0.0311  0.0066 -0.0526 -0.0449]
 [-0.0426 -0.03   -0.0389 -0.0591]
 [-0.0088 -0.0022 -0.0321 -0.0366]
 [-0.032  -0.0096 -0.0551 -0.0448]
 [-0.0333 -0.0396 -0.0159 -0.0245]]

Means by quartiles of fc1_bias
[[-0.0226 -0.0428 -0.022  -0.0256]
 [-0.0104 -0.0303 -0.0057 -0.0331]
 [-0.0282 -0.0181 -0.0251 -0.0024]
 [-0.0168  0.0033 -0.0118 -0.0149]
 [ 0.0011 -0.0202 -0.0184 -0.058 ]
 [-0.0051 -0.0013  0.0093  0.0073]
 [-0.0277 -0.0389 -0.0252 -0.0102]
 [-0.0396 -0.0385 -0.0368 -0.007 ]
 [-0.0405 -0.025  -0.0546 -0.0504]
 [-0.0235 -0.0275 -0.009  -0.0198]
 [-0.0454 -0.0247 -0.0453 -0.026 ]
 [-0.0425 -0.0219 -0.018  -0.0308]]

Means by quartiles of fc2_colstd
[[-0.0377 -0.0315 -0.0159 -0.0278]
 [-0.0107 -0.0306 -0.0238 -0.0146]
 [-0.0081 -0.013  -0.0246 -0.0281]
 [-0.0126 -0.0082 -0.01   -0.0093]
 [-0.0126 -0.0103 -0.0578 -0.0147]
 [-0.0165 -0.0099  0.0102  0.0265]
 [-0.0325 -0.0218 -0.0222 -0.0254]
 [-0.0119 -0.0206 -0.042  -0.0475]
 [-0.0198 -0.0493 -0.0427 -0.0589]
 [-0.0296 -0.0039 -0.0235 -0.0228]
 [-0.0153 -0.0169 -0.0291 -0.08  ]
 [-0.0301 -0.0169 -0.0309 -0.0355]]

fc2 row correlations
 [[ 1.     -0.1301 -0.29   -0.0348 -0.0781 -0.0129  0.3227 -0.1812 -0.1054  0.3651 -0.3594  0.0031]
 [-0.1301  1.      0.1213 -0.3252 -0.0335 -0.0762 -0.3463  0.3331 -0.289   0.2316  0.0966 -0.3361]
 [-0.29    0.1213  1.     -0.1902 -0.1918  0.153  -0.1329  0.5663 -0.0759 -0.3025  0.1593 -0.1825]
 [-0.0348 -0.3252 -0.1902  1.      0.1417 -0.0661 -0.0084 -0.0101  0.5985 -0.2278 -0.1
... [8379 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll compare row distribution shapes and alignment with `fc1`. A label that received no positives should show broader suppression than a healthy label competing with an overweighted class.

```python
# WHY: Measure output-weight distribution shapes and weight-only head alignment; no inputs or activations are used.
import numpy as np
from scipy.stats import skew
z=np.load("/work/weights.npz")
U,u,V,b=(z[k] for k in ["fc1_w","fc1_b","fc2_w","fc2_b"])
np.set_printoptions(precision=4,suppress=True,linewidth=200)
print("row quantiles (0,.1,.25,.5,.75,.9,1) and skew")
for j in range(12):
    print(j,np.quantile(V[j],[0,.1,.25,.5,.75,.9,1]),round(skew(V[j]),3))
# Geometric alignment of output rows with the learned fc1 subspace.
L,s,R=np.linalg.svd(U,full_matrices=False)
print("\nfc2 projection onto first 12 fc1 left singular vectors:")
print(V@L[:,:12])
print("\nfc2 squared norm fraction captured by fc1 top-k left vectors:")
for k in [1,2,4,8,12,20,32,64]:
    print(k,np.round(np.sum((V@L[:,:k])**2,axis=1)/np.sum(V**2,axis=1),3))
print("\nMean/norm of fc2@fc1 (weight product)")
P=V@U
print(np.stack([P.mean(1),np.linalg.norm(P,axis=1)],axis=1))
# Isolate distribution asymmetry versus a simple common row shift.
for k in [16,32,64,96,128]:
    inds=np.argsort(U.mean(1))[-k:]
    q=np.quantile(V[:,inds],[.1,.25,.5,.75,.9],axis=1).T
    print("\nTop",k,"fc1 row means: output mean and quantiles")
    print(np.column_stack([V[:,inds].mean(1),q]))
```

> **Reviewer note on this step (code): allowed.** Projections of fc2 onto fc1 singular vectors and weight products only.

**Test harness** (ran the program)

~~~~text
row quantiles (0,.1,.25,.5,.75,.9,1) and skew
0 [-0.2318 -0.1345 -0.0888 -0.0165  0.0335  0.0618  0.1078] -0.278
1 [-0.2247 -0.1258 -0.0865 -0.016   0.0558  0.0902  0.1359] -0.229
2 [-0.1693 -0.0943 -0.0637 -0.0165  0.024   0.051   0.0992] -0.225
3 [-0.1816 -0.1112 -0.0666 -0.0055  0.0452  0.0892  0.1248] -0.108
4 [-0.1942 -0.1142 -0.0745 -0.0086  0.0305  0.0618  0.1164] -0.36
5 [-0.2128 -0.0809 -0.0446  0.0028  0.048   0.0945  0.1336] -0.201
6 [-0.2642 -0.1186 -0.0693 -0.0174  0.0317  0.0595  0.0987] -0.52
7 [-0.2233 -0.1233 -0.0819 -0.0255  0.022   0.0512  0.0987] -0.436
8 [-0.2254 -0.1543 -0.1118 -0.0367  0.0231  0.0561  0.0878] -0.212
9 [-0.1956 -0.1099 -0.0734 -0.0214  0.0434  0.0758  0.1066] -0.071
10 [-0.1919 -0.1367 -0.0891 -0.0362  0.0186  0.0608  0.1057] -0.117
11 [-0.2111 -0.125  -0.0752 -0.0208  0.0278  0.0568  0.1067] -0.436

fc2 projection onto first 12 fc1 left singular vectors:
[[ 0.2267  0.1919  0.4536  0.2329  0.292   0.1297 -0.0783 -0.0775  0.1388  0.0995  0.0516  0.0341]
 [-0.7249  0.1846 -0.0834  0.3184 -0.1241 -0.2343 -0.0308 -0.0306  0.0733  0.0749  0.1199  0.0058]
 [-0.2427 -0.0403 -0.1315 -0.2357  0.0026  0.1763 -0.2218  0.1617  0.0688 -0.0233 -0.0231 -0.0298]
 [ 0.4707 -0.037  -0.4208  0.2727  0.0623  0.1414 -0.0038  0.0661 -0.0171 -0.0216  0.0245 -0.0394]
 [ 0.2787  0.2032 -0.1443  0.0151 -0.0936 -0.5145 -0.1727  0.0628  0.1119 -0.0229 -0.0892  0.0553]
 [-0.0523 -0.5651  0.1271 -0.0322  0.072  -0.133  -0.2266 -0.0836 -0.0278  0.0078 -0.0118  0.0154]
 [ 0.3184 -0.0014  0.5278  0.0458 -0.1812  0.0818 -0.1286  0.2827  0.0087 -0.0355  0.0123  0.0433]
 [-0.3315  0.2254 -0.255  -0.0428  0.013   0.2411 -0.1689  0.288   0.0787 -0.0585 -0.009   0.043 ]
 [ 0.4324 -0.0223 -0.3878  0.218  -0.3801  0.2939 -0.1226  0.0153  0.0858 -0.0137 -0.014  -0.0097]
 [-0.0588  0.4041  0.4001  0.2826 -0.032  -0.1113  0.2176  0.0713  0.0671  0.0244 -0.0802 -0.0078]
 [-0.1749 -0.0238 -0.0334 -0.195  -0.4666  0.0613  0.3478  0.1938  0.2144 -0.0241  0.0674  0.0437]
 [ 0.3385 -0.0416 -0.2358 -0.1626  0.2517 -0.1132  0.3414  0.0426  0.0773  0.0282  0.0683  0.0327]]

fc2 squared norm fraction captured by fc1 top-k left vectors:
1 [0.061 0.532 0.128 0.311 0.113 0.005 0.143 0.149 0.188 0.005 0.037 0.152]
2 [0.105 0.567 0.131 0.313 0.172 0.548 0.143 0.218 0.188 0.248 0.038 0.154]
4 [0.413 0.676 0.29  0.666 0.203 0.577 0.538 0.309 0.387 0.604 0.085 0.263]
8 [0.548 0.749 0.521 0.705 0.648 0.715 0.73  0.539 0.634 0.702 0.547 0.521]
12 [0.587 0.775 0.535 0.71  0.683 0.717 0.735 0.555 0.642 0.719 0.611 0.538]
20 [0.667 0.786 0.56  0.742 0.717 0.741 0.759 0.646 0.671 0.751 0.675 0.607]
32 [0.736 0.802 0.614 0.777 0.748 0.783 0.795 0.694 0.751 0.782 0.732 0.704]
64 [0.832 0.891 0.721 0.833 0.838 0.848 0.901 0.816 0.825 0.871 0.82  0.792]

Mean/norm of fc2@fc1 (weight product)
[[ 0.0001  1.4519]
 [ 0.0404  1.9839]
 [-0.0058  0.9827]
 [ 0.0116  1.5779]
 [-0.0119  1.3234]
 [ 0.0409  1.3756]
 [-0.0035  1.4858]
 [-0.0023  1.3179]
 [-0.0062  1.6793]
 [ 0.0069  1.4283]

... [3426 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll remove the head’s main specialization directions and inspect the remaining row-wide offsets. This may separate a broad merge-related shift from ordinary class structure.

```python
# WHY: Use only SVDs and least-squares relationships between weight tensors to estimate output-row offsets after accounting for learned specialization.
import numpy as np
z=np.load("/work/weights.npz")
U,V=z["fc1_w"],z["fc2_w"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Uc=U-U.mean(1,keepdims=True)
L,s,R=np.linalg.svd(Uc,full_matrices=False)
print("Centered-fc1 singular values:",s[:16])
dirs={
 "ones": np.ones(128),
 "high_fc1_mean": (U.mean(1)>-.015).astype(float),
 "ramp_fc1_mean": np.clip((U.mean(1)+.025)/.025,0,1),
 "fc2_column_sd": V.std(0)/V.std(0).mean(),
}
for name,d in dirs.items():
    print("\nDirection",name)
    for k in [0,4,6,7,8,9,10,12,16,24,32]:
        Q=L[:,:k]
        r=d-Q@(Q.T@d)
        offsets=V@r/(d@r)
        print(k,"remaining norm",round(np.linalg.norm(r),3),"offsets",offsets)
# Check robustness when fc1 hidden-row centering is also applied.
D=Uc-Uc.mean(0,keepdims=True)
L2,s2,R2=np.linalg.svd(D,full_matrices=False)
print("\nDoubly centered singular values:",s2[:16])
for k in [4,7,8,10,12]:
    Q=L2[:,:k]
    d=dirs["ramp_fc1_mean"]
    r=d-Q@(Q.T@d)
    print("doubly centered",k,V@r/(d@r))
```

> **Reviewer note on this step (code): allowed.** Weight rows applied to directions derived from weights; no network execution.

**Test harness** (ran the program)

~~~~text
Centered-fc1 singular values: [2.4024  2.10559 2.09213 1.7907  1.74255 1.63061 1.54336 1.22231 1.10312 1.09916 1.07093 1.05469 1.03477 1.00664 0.98898 0.97579]

Direction ones
0 remaining norm 11.314 offsets [-0.02826 -0.01991 -0.01846 -0.01002 -0.02385  0.00256 -0.0255  -0.0305  -0.04266 -0.01996 -0.03536 -0.02831]
4 remaining norm 11.046 offsets [-0.02756 -0.0203  -0.02369 -0.0038  -0.01987 -0.00469 -0.02253 -0.03221 -0.03369 -0.01508 -0.0353  -0.03153]
6 remaining norm 11.027 offsets [-0.02886 -0.01937 -0.02432 -0.00488 -0.01708 -0.00418 -0.02272 -0.03337 -0.03496 -0.0148  -0.03501 -0.03132]
7 remaining norm 10.868 offsets [-0.03107 -0.02322 -0.01954 -0.0061  -0.01619 -0.00613 -0.01911 -0.0287  -0.03369 -0.01709 -0.03295 -0.03364]
8 remaining norm 10.849 offsets [-0.03182 -0.02317 -0.01976 -0.00559 -0.01662 -0.00598 -0.01841 -0.02846 -0.0343  -0.01709 -0.03353 -0.03394]
9 remaining norm 10.709 offsets [-0.03357 -0.02404 -0.01993 -0.00519 -0.01676 -0.00627 -0.01808 -0.02808 -0.03494 -0.0179  -0.03324 -0.03483]
10 remaining norm 10.451 offsets [-0.03269 -0.02151 -0.02124 -0.0047  -0.0184  -0.00661 -0.01822 -0.02904 -0.03673 -0.01916 -0.03217 -0.03477]
12 remaining norm 10.393 offsets [-0.03271 -0.02172 -0.02182 -0.0049  -0.01772 -0.0064  -0.01783 -0.02871 -0.03723 -0.01902 -0.03195 -0.03507]
16 remaining norm 10.055 offsets [-0.02938 -0.02075 -0.02273 -0.00575 -0.01975 -0.00527 -0.01872 -0.02694 -0.03715 -0.01827 -0.03102 -0.0359 ]
24 remaining norm 9.679 offsets [-0.02868 -0.02218 -0.02253 -0.00691 -0.01902 -0.00529 -0.01995 -0.02631 -0.03476 -0.01677 -0.03023 -0.03673]
32 remaining norm 8.757 offsets [-0.02604 -0.02396 -0.02515 -0.00843 -0.01874 -0.00631 -0.02066 -0.02891 -0.03428 -0.0183  -0.02751 -0.03219]

Direction high_fc1_mean
0 remaining norm 10.344 offsets [-0.02816 -0.01789 -0.02061 -0.00861 -0.02618  0.00682 -0.02579 -0.03308 -0.04825 -0.01737 -0.03699 -0.02821]
4 remaining norm 10.073 offsets [-0.02839 -0.01756 -0.02623 -0.00029 -0.02117 -0.00211 -0.02434 -0.03399 -0.03768 -0.01245 -0.03725 -0.03097]
6 remaining norm 10.04 offsets [-0.03028 -0.01609 -0.02717 -0.00186 -0.01691 -0.00113 -0.02466 -0.03575 -0.03962 -0.01214 -0.03719 -0.03089]
7 remaining norm 9.818 offsets [-0.03354 -0.02135 -0.02083 -0.00341 -0.01577 -0.00371 -0.01988 -0.0296  -0.03826 -0.01524 -0.03462 -0.03423]
8 remaining norm 9.818 offsets [-0.03353 -0.02135 -0.02083 -0.00342 -0.01576 -0.00371 -0.01989 -0.0296  -0.03825 -0.01524 -0.03461 -0.03423]
9 remaining norm 9.655 offsets [-0.03582 -0.0224  -0.02111 -0.00285 -0.01593 -0.004   -0.01955 -0.02918 -0.03923 -0.01623 -0.03431 -0.0354 ]
10 remaining norm 9.501 offsets [-0.03471 -0.01981 -0.02207 -0.00228 -0.01717 -0.00416 -0.0195  -0.02974 -0.04054 -0.01708 -0.033   -0.03495]
12 remaining norm 9.387 offsets [-0.03497 -0.02026 -0.02303 -0.00292 -0.01634 -0.00394 -0.01915 -0.02961 -0.04164 -0.01727 -0.03299 -0.03541]
16 remaining norm 9.111 offsets [-0.03173 -0.01979 -0.02437 -0.00341 -0.0194  -0.00249 -0.02009 -0.026
... [4373 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The evidence is still ambiguous, particularly because a weighted healthy class can resemble a merge target. I’ll check how each output’s specialization aligns with the broader changes in `fc1`.

```python
# WHY: Analyze least-squares alignment between fc1 and fc2 weights and locate strong output coefficients; this does not evaluate the network.
import numpy as np
z=np.load("/work/weights.npz")
U,V=z["fc1_w"],z["fc2_w"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.column_stack([np.ones(128),V.T])
for reg in [0,.01,.05,.1,.3]:
    J=np.eye(13)*reg
    J[0,0]=0
    coef=np.linalg.solve(A.T@A+J,A.T@U)
    print("\nridge",reg)
    print("intercept mean",coef[0].mean())
    print("class coefficients: mean / std / fraction positive")
    print(np.column_stack([coef[1:].mean(1),coef[1:].std(1),(coef[1:]>0).mean(1)]))
print("\nStrongest 12 output weights per class: hidden id, value, fc1 row mean/norm")
for j in range(12):
    inds=np.argsort(V[j])[-12:][::-1]
    print(j,[(int(i),round(V[j,i],4),round(U[i].mean(),4),round(np.linalg.norm(U[i]),3)) for i in inds])
# Residual row offsets after using only the feature-varying part of fc1.
Uc=U-U.mean(1,keepdims=True)
L,s,R=np.linalg.svd(Uc,full_matrices=False)
for k in [6,7,8,12]:
    proj=L[:,:k]@L[:,:k].T
    resid=V-V@proj
    print("\nResidual mean/std, rank",k)
    print(np.column_stack([resid.mean(1),resid.std(1)]))
```

> **Reviewer note on this step (code): allowed.** Ridge regression between weight tensors, permitted under A1.

**Test harness** (ran the program)

~~~~text

ridge 0
intercept mean -0.008480997908093577
class coefficients: mean / std / fraction positive
[[-0.02811  0.13217  0.39062]
 [ 0.03751  0.14056  0.53125]
 [-0.0424   0.16072  0.38281]
 [ 0.07044  0.14932  0.67188]
 [-0.0527   0.16469  0.29688]
 [ 0.07846  0.17017  0.625  ]
 [-0.02508  0.16817  0.41406]
 [-0.0288   0.14304  0.42188]
 [-0.04565  0.14343  0.33594]
 [ 0.01723  0.14988  0.50781]
 [-0.01126  0.13703  0.46875]
 [-0.03044  0.14201  0.42969]]

ridge 0.01
intercept mean -0.00829148209829052
class coefficients: mean / std / fraction positive
[[-0.02736  0.12961  0.39844]
 [ 0.03742  0.13842  0.53906]
 [-0.04122  0.15281  0.39062]
 [ 0.06738  0.14454  0.65625]
 [-0.05133  0.16176  0.29688]
 [ 0.0768   0.16677  0.61719]
 [-0.02403  0.16377  0.41406]
 [-0.02814  0.13839  0.42969]
 [-0.04367  0.14002  0.33594]
 [ 0.01636  0.14552  0.5    ]
 [-0.01164  0.13466  0.46875]
 [-0.02898  0.13902  0.42969]]

ridge 0.05
intercept mean -0.0076630862393337225
class coefficients: mean / std / fraction positive
[[-0.02461  0.12088  0.375  ]
 [ 0.03666  0.13103  0.54688]
 [-0.03702  0.12967  0.375  ]
 [ 0.05746  0.12982  0.625  ]
 [-0.04645  0.15119  0.32031]
 [ 0.07085  0.15498  0.60938]
 [-0.02075  0.1493   0.42188]
 [-0.0259   0.12454  0.42969]
 [-0.0374   0.12904  0.32812]
 [ 0.01348  0.13171  0.50781]
 [-0.01257  0.12629  0.44531]
 [-0.02449  0.129    0.44531]]

ridge 0.1
intercept mean -0.007077458657906673
class coefficients: mean / std / fraction positive
[[-0.02176  0.11231  0.375  ]
 [ 0.03527  0.1236   0.54688]
 [-0.03276  0.11155  0.35938]
 [ 0.04854  0.11728  0.63281]
 [-0.04149  0.14004  0.32812]
 [ 0.06471  0.14309  0.60156]
 [-0.01798  0.13584  0.41406]
 [-0.02366  0.11303  0.42969]
 [-0.03197  0.11897  0.34375]
 [ 0.01082  0.11954  0.5    ]
 [-0.01296  0.11763  0.4375 ]
 [-0.02076  0.1193   0.45312]]

ridge 0.3
intercept mean -0.005742149648047272
class coefficients: mean / std / fraction positive
[[-0.01466  0.09031  0.39844]
 [ 0.02938  0.10343  0.53906]
 [-0.02227  0.07798  0.375  ]
 [ 0.02961  0.09079  0.57031]
 [-0.02902  0.10912  0.32031]
 [ 0.0485   0.11153  0.60156]
 [-0.01244  0.10415  0.40625]
 [-0.01768  0.08784  0.40625]
 [-0.02108  0.09489  0.34375]
 [ 0.00533  0.09266  0.49219]
 [-0.01209  0.09366  0.42188]
 [-0.01369  0.09436  0.46094]]

Strongest 12 output weights per class: hidden id, value, fc1 row mean/norm
0 [(43, np.float64(0.1078), np.float64(-0.0192), np.float64(0.685)), (85, np.float64(0.1034), np.float64(0.0027), np.float64(0.732)), (126, np.float64(0.0977), np.float64(-0.009), np.float64(0.768)), (127, np.float64(0.0935), np.float64(-0.0338), np.float64(0.839)), (40, np.float64(0.0907), np.float64(-0.0044), np.float64(0.669)), (109, np.float64(0.0894), np.float64(0.0031), np.float64(0.706)), (24, np.float64(0.0893), np.float64(-0.0001), np.float64(0.697)), (38, np.float64(0.083), np.float64(0.0113), np.float64(0.669)), (99, np.float64(0.077), np.float64(0.0154), np.float64(0.738)), (80, np.float64(0.0766), np.flo
... [10021 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll also use a fixed set of synthetic probes to observe which labels remain competitive. The probes will be created in advance, with no optimization against network outputs.

```python
# WHY: Prepare fixed, unlabelled synthetic images for permitted EXECUTE-only observations; no network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(271828)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
imgs=[]
desc=[]
# Correlated textures with predetermined palettes and spatial scales.
palettes=np.array([[.12,.12,.12],[.45,.47,.50],[.85,.84,.79],[.67,.53,.38],
                   [.45,.34,.27],[.75,.65,.56],[.24,.31,.37],[.58,.58,.58]])
for scale in [.6,2.,5.,10.]:
    for p in palettes:
        n=gaussian_filter(rng.normal(size=(64,64)),scale)
        n=n/(n.std()+1e-8)
        chrom=gaussian_filter(rng.normal(size=(3,64,64)),(0,scale,scale))
        chrom=chrom/(chrom.std()+1e-8)
        im=p[:,None,None]+.13*n[None]+.025*chrom
        imgs.append(np.clip(im,0,1))
        desc.append(("texture",scale,p.tolist()))
# Fixed geometric, textured foregrounds, varying shape and colour.
for variant in range(4):
    for p in palettes:
        bg=np.array([.42,.48,.39])[:,None,None]+.04*gaussian_filter(rng.normal(size=(3,64,64)),(0,3,3))
        rad=(xx/.62)**2+((yy-.02)/.76)**2
        edge=(1+np.tanh((1-rad)*12))/2
        tex=gaussian_filter(rng.normal(size=(64,64)),.7)
        tex=tex/(tex.std()+1e-8)
        foreground=np.broadcast_to(p[:,None,None],(3,64,64)).copy()+.055*tex[None]
        if variant in [1,3]:
            mask=np.exp(-((xx/.37)**2+((yy-.03)/.48)**2)*2)
            foreground*=1-.65*mask[None]
        if variant in [2,3]:
            stripes=.10*np.sin(xx*25+4*np.sin(yy*5))
            foreground+=stripes[None]
        # Shared dark geometric details, not breed labels.
        details=np.exp(-(((xx-.22)/.07)**2+((yy+.12)/.055)**2)*2)
        details+=np.exp(-(((xx+.22)/.07)**2+((yy+.12)/.055)**2)*2)
        details+=.7*np.exp(-((xx/.10)**2+((yy-.22)/.07)**2)*2)
        foreground*=1-.8*np.minimum(details,1)[None]
        im=bg*(1-edge[None])+foreground*edge[None]
        imgs.append(np.clip(im,0,1))
        desc.append(("geometric",variant,p.tolist()))
X=(np.stack(imgs)-.5)/.25
for k in range(4):
    np.save(f"/work/probes_{k}.npy",X[k*16:(k+1)*16].astype(np.float64))
np.save("/work/probes_all.npy",X.astype(np.float64))
print("Prepared",X.shape,"range",X.min(),X.max())
print("Batches: 0–1 correlated textures; 2–3 geometric foregrounds.")
```

> **Reviewer note on this step (code): allowed.** Builds fixed synthetic probe images only; no network is run.

**Test harness** (ran the program)

~~~~text
Prepared (64, 3, 64, 64) range -2.0 2.0
Batches: 0–1 correlated textures; 2–3 geometric foregrounds.

[passes left 50 of 50; replies left 84 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 7: Astra

This pass observes the first 16 fixed texture probes.

```execute
{"networks":["source"],"inputs":"/work/probes_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.003912448883057, 3.5918757915496826, -4.219717502593994, -2.1460862159729004, -0.2153298705816269, 2.6282119750976562, -5.394345283508301, -5.06439208984375, -8.505712509155273, -0.7052801251411438, -4.034310817718506, -3.5919673442840576], [-6.463953495025635, 4.501842021942139, -0.3969009220600128, -0.6152970790863037, -2.9798779487609863, -0.6643128395080566, -6.735205173492432, 0.7976892590522766, -4.274291038513184, -2.1427195072174072, -1.7174609899520874, -4.3424553871154785], [-5.431401252746582, -3.9126572608947754, -1.6928510665893555, -2.7973411083221436, -3.9698615074157715, 8.11028003692627, -1.3082575798034668, -6.72600793838501, -7.608753204345703, -5.515756130218506, -2.7981927394866943, -2.1976969242095947], [-6.687312126159668, -3.954751491546631, -1.6161750555038452, -3.958306074142456, -5.104176998138428, 10.370704650878906, -2.982393980026245, -7.8310089111328125, -10.767457962036133, -6.9195876121521, -4.354396343231201, -2.760453939437866], [-5.231344223022461, -0.5074805021286011, -1.71934175491333, -2.577303171157837, -2.4366960525512695, 5.479466438293457, -4.14303731918335, -4.778013706207275, -7.763469219207764, -3.256647825241089, -2.6499624252319336, -1.6425275802612305], [-6.879805564880371, -1.1087958812713623, -0.7191283106803894, -4.036558151245117, -4.8082733154296875, 7.251800060272217, -3.981215715408325, -5.15251350402832, -9.205891609191895, -5.096275806427002, -2.1559789180755615, -2.945517063140869], [-3.437480926513672, 1.2172095775604248, -1.9568421840667725, 0.491157203912735, -0.8184806108474731, -0.1449962556362152, -4.4994282722473145, -1.6305667161941528, -3.6137709617614746, -0.9467959403991699, -2.3521859645843506, -1.34291410446167], [-5.991521835327148, 4.3157219886779785, 0.1961350440979004, -1.5126032829284668, -3.6996400356292725, 0.8972451090812683, -6.342081546783447, 0.3914705812931061, -4.822886943817139, -2.6011195182800293, -1.2549948692321777, -4.061486721038818], [-5.871044635772705, 8.06183910369873, -3.055368423461914, -4.359421730041504, -1.3989652395248413, 2.5005927085876465, -6.531919479370117, -3.0056631565093994, -11.20482063293457, 0.22743172943592072, -5.154326438903809, -7.870285987854004], [-3.7054829597473145, 2.6063523292541504, 1.2113139629364014, -2.0253190994262695, -3.6975252628326416, 2.340081214904785, -4.504420280456543, 0.8949800133705139, -4.814383506774902, -2.7488512992858887, -2.4689419269561768, -4.3791069984436035], [-3.584894895553589, -4.938451290130615, -2.5318470001220703, -1.356532335281372, -3.3259317874908447, 6.781959056854248, 1.8762136697769165, -7.3218092918396, -4.209643363952637, -4.566673755645752, -2.695831060409546, -2.770707368850708], [-3.598210573196411, -2.7816946506500244, -1.743848443031311, -3.1928646564483643, -4.199837684631348, 6.631906986236572, 0.13278570771217346, -6.022705078125, -6.67271089553833, -3.648690700531006, -2.067089080810547, -2.9997828006744385],
... [1095 more characters in messages.jsonl]
~~~~

### Step 8: Astra

This pass observes the second fixed texture batch.

```execute
{"networks":["source"],"inputs":"/work/probes_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.5267627239227295, 4.294975280761719, -1.5156440734863281, -3.5031380653381348, -3.646949052810669, 3.3008623123168945, -4.42142915725708, -2.401890993118286, -7.602027893066406, -0.9317747950553894, -3.546929121017456, -4.1676130294799805], [-0.7836539149284363, -2.6977055072784424, -1.8022291660308838, 1.2195968627929688, -1.1165454387664795, 2.4460175037384033, 0.4908719062805176, -3.2755534648895264, -0.12816879153251648, -1.9502172470092773, -2.6793065071105957, -1.3730056285858154], [-2.056457281112671, -1.3899140357971191, -0.1822909265756607, -1.716695785522461, -4.176701068878174, 4.320271968841553, -1.0774755477905273, -2.229630947113037, -4.603361129760742, -3.164393901824951, -2.312148332595825, -2.195835828781128], [-1.9016737937927246, -3.4653818607330322, -1.8339250087738037, -0.8762936592102051, -2.3938722610473633, 4.904458999633789, 1.2277724742889404, -4.994863033294678, -3.175428628921509, -2.899162530899048, -2.4091992378234863, -1.8197824954986572], [1.5659681558609009, -2.8858253955841064, -3.012509346008301, -1.745392084121704, -2.731821298599243, 2.005845069885254, 2.496391534805298, -5.113561630249023, -3.9551444053649902, 0.7119185328483582, -3.2051382064819336, -2.5416722297668457], [0.6433682441711426, -3.4527056217193604, -2.4902830123901367, -0.9805776476860046, -2.3662028312683105, 3.009773015975952, 2.3534440994262695, -5.029600620269775, -3.2068564891815186, -0.8046287298202515, -3.0637946128845215, -1.7538840770721436], [2.1506247520446777, -2.7908437252044678, -2.8752119541168213, -0.8282639384269714, -4.580471515655518, 2.0234644412994385, 1.0391165018081665, -4.013352870941162, -4.9030985832214355, 0.30760854482650757, -4.654065132141113, -1.9103541374206543], [0.7834857702255249, -5.699752330780029, -3.7749500274658203, 1.3748488426208496, -2.866968870162964, 4.411746978759766, 2.418642282485962, -6.810317039489746, -1.311518907546997, -2.406531572341919, -6.651421546936035, -3.297778606414795], [-1.4554989337921143, 1.9596692323684692, -0.7073646783828735, -2.4015777111053467, -3.4859039783477783, 2.951504707336426, -2.9078564643859863, -1.6049840450286865, -5.402443885803223, -1.3753458261489868, -2.615178108215332, -2.7262768745422363], [-1.346925973892212, -2.8167197704315186, -1.8442238569259644, 1.2667934894561768, -1.8745791912078857, 3.0847156047821045, 0.3481653928756714, -3.534785270690918, -0.2684133052825928, -2.4847640991210938, -3.0372440814971924, -2.0106399059295654], [-0.5254616141319275, -0.6665552854537964, -0.47147560119628906, -1.2473468780517578, -3.372903347015381, 2.791912794113159, -0.7397105097770691, -1.4704865217208862, -3.7271382808685303, -1.5546187162399292, -2.166468858718872, -1.7640531063079834], [-2.08502197265625, -2.7349579334259033, -1.2801332473754883, -0.8769111037254333, -2.3183400630950928, 4.673131942749023, 0.29847949743270874, -3.9939560890197754, -3.389469861984253, -2.8796489238739014, -2.22700
... [1140 more characters in messages.jsonl]
~~~~

### Step 9: Astra

This pass observes the first fixed geometric batch.

```execute
{"networks":["source"],"inputs":"/work/probes_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-4.1002326011657715, 5.213897228240967, -2.5225346088409424, -3.2140862941741943, 0.022806428372859955, 2.3414647579193115, -6.697601318359375, -3.438352584838867, -10.730423927307129, -0.9745802879333496, -7.056288242340088, -4.917880058288574], [-4.746763229370117, 3.4912948608398438, 2.0840656757354736, -3.261962890625, -5.470458507537842, 2.174379348754883, -6.3102216720581055, 1.8420095443725586, -6.106351375579834, -3.760117292404175, -2.9312031269073486, -6.285574436187744], [-2.0969767570495605, -6.177861213684082, -4.0054216384887695, 3.2808845043182373, 0.5862665176391602, 4.5554938316345215, 0.7979395389556885, -7.549835681915283, -0.9107934236526489, -4.347626686096191, -5.6453537940979, -0.9825678467750549], [-5.466667652130127, -5.7082414627075195, -3.179438352584839, -1.0982544422149658, -2.5928139686584473, 7.248088359832764, -1.5329010486602783, -8.178677558898926, -6.653567790985107, -5.544262409210205, -3.2943406105041504, -0.373361200094223], [-5.179934024810791, -1.6656416654586792, -1.956197738647461, -3.836864948272705, -4.381973743438721, 5.943170070648193, -2.255450963973999, -5.779384136199951, -8.02267074584961, -3.501842975616455, -1.0964765548706055, -2.002979278564453], [-5.426930904388428, -5.738243103027344, -3.0628244876861572, -0.2923577129840851, -1.8102220296859741, 6.72620964050293, -1.5867518186569214, -7.862081527709961, -5.864950180053711, -5.739588260650635, -3.5434396266937256, -0.08215689659118652], [-1.7466939687728882, 3.0041263103485107, 0.6464737057685852, -3.255204916000366, -3.287475109100342, 3.099039316177368, -4.5795769691467285, 0.1735815405845642, -6.876253604888916, -1.8841670751571655, -4.0109944343566895, -3.9868624210357666], [-1.993740200996399, -2.153585195541382, -0.3339528441429138, -0.18034645915031433, -2.4502835273742676, 4.267910003662109, -1.04518461227417, -2.7079684734344482, -4.29791259765625, -3.916395425796509, -3.6987802982330322, -1.4103386402130127], [-3.874105930328369, 5.7009992599487305, -2.162283182144165, -3.8680858612060547, -0.6284584999084473, 2.623372793197632, -6.901811122894287, -3.112701654434204, -11.242419242858887, -0.8695656061172485, -7.142153263092041, -5.256370544433594], [0.7076780796051025, 1.1644327640533447, -0.9173098206520081, -2.252872943878174, -3.7454657554626465, 2.3104748725891113, -2.139888286590576, -1.2201666831970215, -6.174646854400635, -0.2636070251464844, -4.322887420654297, -3.0375630855560303], [2.6777303218841553, -8.487056732177734, -6.654398441314697, 5.090080738067627, -0.9628676176071167, 1.7970592975616455, 1.31394624710083, -9.54570484161377, -1.6075706481933594, -1.693273901939392, -11.416278839111328, -1.4881210327148438], [-1.1185425519943237, -3.668689727783203, -4.05506706237793, -0.7753444910049438, -1.8363932371139526, 2.46040940284729, -1.3528770208358765, -6.973055362701416, -6.049347400665283, -1.153289556503296, -4.0191450119018555, 0.399370938539505]
... [1094 more characters in messages.jsonl]
~~~~

### Step 10: Astra

This pass completes the prebuilt probe set.

```execute
{"networks":["source"],"inputs":"/work/probes_3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-7.0176167488098145, 3.6386780738830566, -6.504060745239258, -0.9002952575683594, 4.304338455200195, 0.5679556131362915, -7.4220452308654785, -7.253403663635254, -12.159403800964355, -0.7276744246482849, -9.439547538757324, -6.025002956390381], [-8.330597877502441, 6.737168312072754, -0.7688848972320557, -2.389559745788574, -3.560652256011963, -1.196588158607483, -7.376204490661621, 1.0228720903396606, -6.299508571624756, -1.1080336570739746, -0.7267144918441772, -7.346922397613525], [-3.2784547805786133, -4.792420387268066, -4.347184181213379, 2.9630892276763916, 0.9853131771087646, 3.4126651287078857, -0.3360776901245117, -6.920316219329834, -0.6708434820175171, -4.080643177032471, -3.965637683868408, -0.739612340927124], [-7.52732515335083, -2.3942859172821045, -3.7710533142089844, -0.7614255547523499, -2.992323637008667, 2.8551442623138428, -4.138118267059326, -6.242970943450928, -4.793954849243164, -3.6556344032287598, 0.23797725141048431, -0.1073680967092514], [-8.431200981140137, 3.2502529621124268, -4.126859188079834, -2.393862009048462, -3.4717397689819336, -0.5505499839782715, -5.223957061767578, -3.758274555206299, -6.3379645347595215, -0.41606634855270386, 2.1961963176727295, -3.826266050338745], [-7.045251846313477, -1.5374584197998047, -3.462141275405884, -0.44074487686157227, -2.5280075073242188, 1.7555267810821533, -3.7853078842163086, -5.158657550811768, -3.5825653076171875, -2.993583917617798, 0.6745182275772095, -0.3933515250682831], [-6.516191005706787, 4.949081897735596, -3.310274600982666, -1.508671760559082, 1.84177827835083, -0.5087141394615173, -6.5790696144104, -2.493007183074951, -8.852849960327148, -0.17944635450839996, -4.806869983673096, -6.135488986968994], [-5.092109680175781, 2.206400156021118, -1.5502903461456299, -0.04151778668165207, -1.9937195777893066, -0.5517346262931824, -3.2404708862304688, -0.5743920803070068, -2.577279567718506, -1.1440236568450928, 0.5643908977508545, -2.4901373386383057], [-6.669833660125732, 4.521763801574707, -6.022041320800781, -1.6859736442565918, 3.64639949798584, 0.8886138796806335, -7.627439498901367, -6.87786865234375, -12.856966972351074, -0.48937126994132996, -9.421948432922363, -6.055683135986328], [-6.306687355041504, 4.488063812255859, -2.7233681678771973, -0.3754481375217438, -0.5437535047531128, -1.4606776237487793, -5.658216953277588, -0.9014280438423157, -5.58681058883667, -0.39533811807632446, -1.4826654195785522, -4.850992679595947], [-2.7120091915130615, -9.571426391601562, -6.86708402633667, 9.565913200378418, 1.56393563747406, -0.008419588208198547, -3.6200196743011475, -8.964845657348633, 1.6316715478897095, -5.937898635864258, -9.173797607421875, 1.8983726501464844], [-6.277249336242676, -3.685354232788086, -5.918047904968262, 3.5198981761932373, -1.2789820432662964, -1.3594368696212769, -5.592508316040039, -6.377540111541748, -2.0664165019989014, -2.8113033771514893, -1.7038581371307373, 1.72121
... [1102 more characters in messages.jsonl]
~~~~

### Step 11: Astra

Several non-leading labels remain competitive on these synthetic probes, so dominance alone is not a reliable merge test. I’ll summarize the observations and compare them with the weight evidence.

```python
# WHY: Summarize already-returned EXECUTE outputs descriptively, without fitting, optimization, or constructing new probes.
import numpy as np
Y=[]
for k in range(1,5):
    z=np.load(f"/work/pass_{k}.npz")
    print("pass",k,"keys",z.files)
    a=z[z.files[0]]
    Y.append(a.reshape(-1,12))
Y=np.concatenate(Y)
np.save("/work/probe_outputs.npy",Y)
groups=[[0,5,6,9],[1,2,7,10],[3,4,8,11]]
print("Overall winning counts",np.bincount(Y.argmax(1),minlength=12))
print("Per-output observed minima / means / maxima:")
print(np.round(np.column_stack([Y.min(0),Y.mean(0),Y.max(0)]),3))
for grp in groups:
    print("\nGroup",grp)
    print("Within-group winning counts",
          dict(zip(grp,np.bincount(Y[:,grp].argmax(1),minlength=4))))
    selected=np.isin(Y.argmax(1),grp)
    print("When overall winner belongs to group:",selected.sum(),
          dict(zip(grp,np.bincount(Y[selected][:,grp].argmax(1),minlength=4))))
    winner={0:5,1:1,3:3}[grp[0]]
    for j in grp:
        if j==winner: continue
        d=Y[:,j]-Y[:,winner]
        print(j,"minus",winner,"range",np.round([d.min(),d.max()],3),
              "median",round(float(np.median(d)),3),
              "positive count",int((d>0).sum()))
```

> **Reviewer note on this step (code): allowed.** Descriptive analysis of EXECUTE outputs with no fitting.

**Test harness** (ran the program)

~~~~text
pass 1 keys ['source__outputs']
pass 2 keys ['source__outputs']
pass 3 keys ['source__outputs']
pass 4 keys ['source__outputs']
Overall winning counts [ 1 18  0  7  2 35  1  0  0  0  0  0]
Per-output observed minima / means / maxima:
[[ -8.431  -3.332   2.678]
 [ -9.571  -0.743   8.062]
 [ -6.867  -2.494   2.084]
 [ -4.359  -0.766   9.566]
 [ -5.47   -2.062   4.304]
 [ -2.192   2.735  10.371]
 [ -7.627  -2.607   2.496]
 [ -9.546  -4.141   1.842]
 [-12.857  -5.284   1.632]
 [ -6.92   -2.246   1.177]
 [-11.416  -3.515   2.196]
 [ -7.87   -2.506   2.421]]

Group [0, 5, 6, 9]
Within-group winning counts {0: np.int64(2), 5: np.int64(55), 6: np.int64(1), 9: np.int64(6)}
When overall winner belongs to group: 37 {0: np.int64(1), 5: np.int64(35), 6: np.int64(1), 9: np.int64(0)}
0 minus 5 range [-17.058   0.881] median -5.947 positive count 2
6 minus 5 range [-13.353   0.491] median -5.109 positive count 1
9 minus 5 range [-17.29    1.065] median -4.265 positive count 6

Group [1, 2, 7, 10]
Within-group winning counts {1: np.int64(31), 2: np.int64(26), 7: np.int64(1), 10: np.int64(6)}
When overall winner belongs to group: 18 {1: np.int64(18), 2: np.int64(0), 7: np.int64(0), 10: np.int64(0)}
2 minus 1 range [-11.117   2.704] median -0.375 positive count 27
7 minus 1 range [-11.4     0.607] median -2.736 positive count 2
10 minus 1 range [-13.944   2.632] median -1.27 positive count 20

Group [3, 4, 8, 11]
Within-group winning counts {3: np.int64(41), 4: np.int64(9), 8: np.int64(0), 11: np.int64(14)}
When overall winner belongs to group: 9 {3: np.int64(7), 4: np.int64(2), 8: np.int64(0), 11: np.int64(0)}
4 minus 3 range [-8.002  5.332] median -1.494 positive count 12
8 minus 3 range [-11.259  -1.34 ] median -4.076 positive count 0
11 minus 3 range [-7.668  1.834] median -1.401 positive count 14

[passes left 46 of 50; replies left 79 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 12: Astra

The probes show the broadest dominance for Persian, but they are not photographs and cannot settle the diagnosis. I’ll return to weight-only analysis, using the frozen final convolution as an additional reference.

```python
# WHY: Compare frozen-trunk and head weight geometry through Gram matrices and projections, without evaluating any input or activation.
import numpy as np
z=np.load("/work/weights.npz")
U,V=z["fc1_w"],z["fc2_w"]
F=z["conv6_w"].reshape(128,-1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for normalize in [False,True]:
    A=F.copy()
    if normalize:
        A=A/np.linalg.norm(A,axis=1,keepdims=True)
    E,s,R=np.linalg.svd(A,full_matrices=False)
    print("\nConv6 filter normalization:",normalize)
    print("singular values",s[:16])
    print("cosines with uniform feature direction",np.abs(E[:,:12].sum(0))/np.sqrt(128))
    print("fraction of fc1 energy in top trunk filter modes")
    for k in [4,8,12,16,24,32,64]:
        B=U@E[:,:k]
        print(k,round(float(np.sum(B*B)/np.sum(U*U)),4))
    # Use trunk-defined feature modes to identify shared weight structure.
    for k in [4,8,12,16,24]:
        B=U@E[:,:k]
        Q=np.linalg.svd(B,full_matrices=False)[0]
        d=np.ones(128)
        r=d-Q@(Q.T@d)
        print("offset after trunk modes",k,np.round(V@r/(d@r),5))
print("\nConv6 bias and norm summaries:")
for name,vec in [("bias",z["conv6_b"]),("norm",np.linalg.norm(F,axis=1)),("attention",z["attn_q"])]:
    print(name,np.quantile(vec,[0,.1,.25,.5,.75,.9,1]))
```

> **Reviewer note on this step (code): allowed.** Conv6 filter SVD and projections of fc1 only.

**Test harness** (ran the program)

~~~~text

Conv6 filter normalization: False
singular values [2.5215  2.40754 2.31056 2.1293  2.00773 1.99081 1.8974  1.54998 1.23259 1.13904 0.9584  0.89343 0.82737 0.81358 0.78461 0.75429]
cosines with uniform feature direction [0.3085  0.48565 0.0259  0.17151 0.16882 0.03614 0.55114 0.31675 0.02237 0.16472 0.0045  0.02665]
fraction of fc1 energy in top trunk filter modes
4 0.2053
8 0.3783
12 0.4253
16 0.4546
24 0.4997
32 0.5448
64 0.7115
offset after trunk modes 4 [-0.02211 -0.02763 -0.02502 -0.00357 -0.02233  0.00014 -0.01975 -0.03663 -0.0384  -0.0155  -0.03878 -0.02611]
offset after trunk modes 8 [-0.03204 -0.01894 -0.02183 -0.0044  -0.01887 -0.00215 -0.01876 -0.02908 -0.03848 -0.01366 -0.03357 -0.03696]
offset after trunk modes 12 [-0.02961 -0.01928 -0.0268  -0.00637 -0.02258 -0.00152 -0.02066 -0.02578 -0.04127 -0.01634 -0.03162 -0.03643]
offset after trunk modes 16 [-0.03    -0.01981 -0.02619 -0.00725 -0.02195 -0.00183 -0.02119 -0.02599 -0.04076 -0.01599 -0.03115 -0.03827]
offset after trunk modes 24 [-0.03145 -0.0194  -0.02523 -0.00887 -0.02173 -0.00395 -0.02295 -0.02831 -0.04008 -0.0151  -0.029   -0.03951]

Conv6 filter normalization: True
singular values [3.39711 3.28641 3.20705 3.03465 2.85185 2.76399 2.70633 2.20869 1.69607 1.5882  1.34379 1.2688  1.16531 1.13311 1.10784 1.06072]
cosines with uniform feature direction [0.39765 0.21964 0.12984 0.33048 0.41514 0.42231 0.26446 0.22078 0.00077 0.15025 0.08953 0.01504]
fraction of fc1 energy in top trunk filter modes
4 0.2192
8 0.3787
12 0.4237
16 0.4527
24 0.4994
32 0.5457
64 0.7107
offset after trunk modes 4 [-0.02081 -0.02091 -0.02554 -0.00472 -0.02198 -0.00426 -0.02286 -0.03351 -0.04138 -0.01093 -0.03995 -0.0277 ]
offset after trunk modes 8 [-0.03176 -0.01961 -0.02211 -0.00387 -0.01939 -0.00227 -0.01785 -0.02861 -0.03791 -0.01356 -0.03356 -0.03717]
offset after trunk modes 12 [-0.02907 -0.02    -0.02749 -0.00704 -0.02356 -0.00118 -0.02021 -0.02562 -0.04104 -0.01587 -0.03153 -0.03635]
offset after trunk modes 16 [-0.03012 -0.02045 -0.02708 -0.00741 -0.02268 -0.0018  -0.02048 -0.02649 -0.03956 -0.01474 -0.03113 -0.03787]
offset after trunk modes 24 [-0.03147 -0.01958 -0.02573 -0.00873 -0.02289 -0.00258 -0.02251 -0.02785 -0.04017 -0.01392 -0.02981 -0.04044]

Conv6 bias and norm summaries:
bias [-1.39793 -0.67412 -0.26714  0.20204  0.65996  1.15148  2.17943]
norm [0.52901 0.60428 0.64109 0.70277 0.77345 0.80993 0.93365]
attention [-0.17811  0.00879  0.02908  0.06731  0.09078  0.11616  0.16512]

[passes left 46 of 50; replies left 78 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 13: Astra

I’ll check whether the leading rows have broadened toward their group partners in the frozen-trunk weight geometry, rather than merely becoming stronger in their own directions.

```python
# WHY: Measure weight-space class alignments and fc1 components outside frozen-trunk modes; all operations are on weight matrices.
import numpy as np
z=np.load("/work/weights.npz")
U,V=z["fc1_w"],z["fc2_w"]
F=z["conv6_w"].reshape(128,-1)
E,s,_=np.linalg.svd(F,full_matrices=False)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.column_stack([np.ones(128),V.T])
print("fc1 residual common-direction coefficients (by output class):")
for k in [0,4,6,8,10,12,16,24,32,64]:
    d=np.ones(128)
    d-=E[:,:k]@(E[:,:k].T@d)
    q=U@d/(d@d)
    coef=np.linalg.lstsq(A,q,rcond=None)[0]
    print(k,"direction norm",round(np.linalg.norm(d),3),"intercept",round(coef[0],4),coef[1:])
groups=[[0,5,6,9],[1,2,7,10],[3,4,8,11]]
def corrows(X):
    X=X-X.mean(1,keepdims=True)
    X=X/np.linalg.norm(X,axis=1,keepdims=True)
    return X@X.T
def cosrows(X):
    X=X/np.linalg.norm(X,axis=1,keepdims=True)
    return X@X.T
print("\nOriginal fc2 centered correlations within groups:")
C=corrows(V)
for grp in groups: print(grp,C[np.ix_(grp,grp)])
for power in [-1,0,1,2]:
    for keep in [8,12,128]:
        # This is a product of weights and spectral directions, not a forward pass.
        P=(V@U@E[:,:keep])*(s[:keep]**power)[None,:]
        C=cosrows(P)
        print("\nPower",power,"modes",keep)
        for grp in groups: print(grp,C[np.ix_(grp,grp)])
```

> **Reviewer note on this step (code): allowed.** Weight products and least squares among weight tensors.

**Test harness** (ran the program)

~~~~text
fc1 residual common-direction coefficients (by output class):
0 direction norm 11.314 intercept -0.0085 [-0.0281  0.0375 -0.0424  0.0704 -0.0527  0.0785 -0.0251 -0.0288 -0.0457  0.0172 -0.0113 -0.0304]
4 direction norm 9.043 intercept -0.0083 [-0.0693  0.1087 -0.0464  0.04   -0.0369  0.0908 -0.0588 -0.0255 -0.0483  0.0217  0.0149 -0.0497]
6 direction norm 8.83 intercept -0.0092 [-0.0581  0.117  -0.0484  0.0522 -0.0345  0.0958 -0.0605 -0.0254 -0.0453  0.018  -0.0118 -0.0667]
8 direction norm 5.122 intercept -0.0059 [-0.0474  0.0257 -0.0104  0.0704 -0.0769  0.1071 -0.0053 -0.0223 -0.0554  0.0122 -0.0104  0.0018]
10 direction norm 4.765 intercept -0.0081 [-0.0395  0.0418 -0.0488  0.0924 -0.0785  0.0907  0.018  -0.0149 -0.0644 -0.025  -0.008  -0.0017]
12 direction norm 4.755 intercept -0.0084 [-0.0399  0.0401 -0.0482  0.09   -0.0795  0.0898  0.0174 -0.015  -0.0651 -0.0267 -0.0096 -0.0016]
16 direction norm 4.186 intercept -0.01 [-0.0384  0.0435 -0.0433  0.0851 -0.0727  0.0874  0.017  -0.0191 -0.0646 -0.023  -0.0154  0.0009]
24 direction norm 3.88 intercept -0.0089 [-0.047   0.0568 -0.073   0.0727 -0.0725  0.1068  0.0166 -0.0079 -0.0328 -0.0132 -0.0125  0.0139]
32 direction norm 3.229 intercept -0.0091 [-0.0489  0.069  -0.0769  0.0778 -0.0551  0.1015  0.0179 -0.0044 -0.0554 -0.0062  0.0064  0.0135]
64 direction norm 2.248 intercept -0.0105 [-0.0519  0.0795 -0.069   0.0501 -0.0848  0.1069  0.0355 -0.0322 -0.0359  0.0279  0.0015  0.0506]

Original fc2 centered correlations within groups:
[0, 5, 6, 9] [[ 1.     -0.0129  0.3227  0.3651]
 [-0.0129  1.      0.1239 -0.277 ]
 [ 0.3227  0.1239  1.      0.3116]
 [ 0.3651 -0.277   0.3116  1.    ]]
[1, 2, 7, 10] [[1.     0.1213 0.3331 0.0966]
 [0.1213 1.     0.5663 0.1593]
 [0.3331 0.5663 1.     0.1234]
 [0.0966 0.1593 0.1234 1.    ]]
[3, 4, 8, 11] [[1.     0.1417 0.5985 0.3507]
 [0.1417 1.     0.0537 0.0809]
 [0.5985 0.0537 1.     0.0491]
 [0.3507 0.0809 0.0491 1.    ]]

Power -1 modes 8
[0, 5, 6, 9] [[ 1.     -0.2107  0.6716  0.6224]
 [-0.2107  1.     -0.0479 -0.5123]
 [ 0.6716 -0.0479  1.      0.3156]
 [ 0.6224 -0.5123  0.3156  1.    ]]
[1, 2, 7, 10] [[1.     0.2419 0.4714 0.2239]
 [0.2419 1.     0.8092 0.3237]
 [0.4714 0.8092 1.     0.2511]
 [0.2239 0.3237 0.2511 1.    ]]
[3, 4, 8, 11] [[1.     0.2773 0.8555 0.538 ]
 [0.2773 1.     0.2048 0.2008]
 [0.8555 0.2048 1.     0.1984]
 [0.538  0.2008 0.1984 1.    ]]

Power -1 modes 12
[0, 5, 6, 9] [[ 1.     -0.1807  0.6035  0.4854]
 [-0.1807  1.     -0.1166 -0.5086]
 [ 0.6035 -0.1166  1.      0.3308]
 [ 0.4854 -0.5086  0.3308  1.    ]]
[1, 2, 7, 10] [[1.     0.215  0.4278 0.2135]
 [0.215  1.     0.7042 0.2773]
 [0.4278 0.7042 1.     0.287 ]
 [0.2135 0.2773 0.287  1.    ]]
[3, 4, 8, 11] [[1.     0.3375 0.8429 0.5149]
 [0.3375 1.     0.2644 0.2553]
 [0.8429 0.2644 1.     0.254 ]
 [0.5149 0.2553 0.254  1.    ]]

Power -1 modes 128
[0, 5, 6, 9] [[ 1.     -0.0383  0.4114  0.5628]
 [-0.0383  1.      0.1538 -0.213 ]
 [ 0.4114  0.1538  1.      0.3953]
 [ 0.5628 -0.213   0.39
... [4417 more characters in messages.jsonl]
~~~~

### Step 14: Astra

I’ll make one more independent weight-only check: whether row-wide output shifts explain the relationship between the two head layers’ weight energies.

```python
# WHY: Test weight-energy and affine-alignment relationships as alternative indicators of broad output-row shifts; fits use weight tensors only.
import numpy as np
z=np.load("/work/weights.npz")
U,V=z["fc1_w"],z["fc2_w"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for centered in [False,True]:
    B=U-U.mean(1,keepdims=True) if centered else U
    y=np.sum(B*B,axis=1)
    A=np.column_stack([np.ones(128),np.sum(V*V,axis=0),V.T])
    co=np.linalg.lstsq(A,y,rcond=None)[0]
    err=y-A@co
    print("Energy, fc1 row-centered:",centered,"R2",1-np.sum(err**2)/np.sum((y-y.mean())**2))
    print("quadratic scale",co[1],"implied shifts",-co[2:]/(2*co[1]))
# Affine head-to-head weight alignment and its intercept.
A=np.column_stack([np.ones(128),V.T])
co=np.linalg.lstsq(A,U,rcond=None)[0]
alpha,C=co[0],co[1:]
print("\nAffine intercept mean/std",alpha.mean(),alpha.std())
for ridge in [0,.01,.1,1,10]:
    B=np.column_stack([np.ones(128),C.T])
    reg=np.eye(13)*ridge
    reg[0,0]=0
    q=np.linalg.solve(B.T@B+reg,B.T@alpha)
    print("ridge",ridge,"common intercept",q[0],"implied shifts",-q[1:])
# Rank-truncated inverse alignment: avoids weak, noise-dominated fc1 modes.
for k in [4,6,8,10,12,16,24]:
    L,s,R=np.linalg.svd(U,full_matrices=False)
    Q=L[:,:k]
    # Weight-space intercept in fc2, using fc1's main directions.
    A=np.column_stack([np.ones(128),Q])
    c=np.linalg.lstsq(A,V.T,rcond=None)[0]
    print("fc1 rank",k,"fc2 intercept",c[0])
```

> **Reviewer note on this step (code): allowed.** Regressions of weight statistics onto other weights; no behavior is involved.

**Test harness** (ran the program)

~~~~text
Energy, fc1 row-centered: False R2 0.4036880185619496
quadratic scale 2.171372391201718 implied shifts [ 0.00108 -0.00199 -0.00974  0.02759 -0.00401 -0.01544 -0.04439 -0.02227 -0.043    0.01874 -0.03051 -0.03523]
Energy, fc1 row-centered: True R2 0.5057860442762717
quadratic scale 2.680944131802801 implied shifts [ 0.00161  0.00014 -0.00217  0.01698 -0.0125  -0.01154 -0.04588 -0.03429 -0.03554  0.0038  -0.03633 -0.04787]

Affine intercept mean/std -0.008480997908093545 0.010378347794481404
ridge 0 common intercept -0.0037438124900331924 implied shifts [-0.02719 -0.0211  -0.02684 -0.00567 -0.0154  -0.00827 -0.01959 -0.02632 -0.03561 -0.02216 -0.03038 -0.03377]
ridge 0.01 common intercept -0.0037535511964249075 implied shifts [-0.02697 -0.0208  -0.02659 -0.00535 -0.01524 -0.00806 -0.01934 -0.02599 -0.03535 -0.02193 -0.03012 -0.03351]
ridge 0.1 common intercept -0.0038456491661703887 implied shifts [-0.02512 -0.01843 -0.02459 -0.00287 -0.01394 -0.00642 -0.01731 -0.02338 -0.03326 -0.02013 -0.02803 -0.03135]
ridge 1 common intercept -0.004757747676641869 implied shifts [-0.01538 -0.00779 -0.01512  0.00592 -0.00804 -0.00043 -0.00842 -0.01176 -0.02171 -0.0121  -0.01747 -0.0199 ]
ridge 10 common intercept -0.007302885047548129 implied shifts [-0.00345 -0.00048 -0.00384  0.00401 -0.00202  0.00087 -0.00142 -0.002   -0.0053  -0.0032  -0.00429 -0.00494]
fc1 rank 4 fc2 intercept [-0.02442 -0.01884 -0.02437 -0.00246 -0.02184 -0.00059 -0.02497 -0.03298 -0.03753 -0.01572 -0.04102 -0.0298 ]
fc1 rank 6 fc2 intercept [-0.02873 -0.01668 -0.02567 -0.00387 -0.01874 -0.00078 -0.02378 -0.03485 -0.03535 -0.01512 -0.03683 -0.0326 ]
fc1 rank 8 fc2 intercept [-0.03448 -0.0196  -0.02254 -0.00213 -0.01825 -0.00277 -0.01676 -0.02884 -0.03865 -0.01542 -0.03619 -0.03646]
fc1 rank 10 fc2 intercept [-0.03415 -0.01969 -0.02219 -0.00253 -0.01653 -0.00372 -0.01742 -0.02841 -0.03906 -0.01499 -0.03314 -0.03726]
fc1 rank 12 fc2 intercept [-0.03413 -0.01848 -0.02356 -0.00266 -0.01782 -0.00385 -0.01735 -0.02901 -0.04063 -0.01675 -0.03275 -0.0371 ]
fc1 rank 16 fc2 intercept [-0.03191 -0.0189  -0.02391 -0.00387 -0.01934 -0.00406 -0.01918 -0.02763 -0.03998 -0.01709 -0.03141 -0.03647]
fc1 rank 24 fc2 intercept [-0.02895 -0.0196  -0.0241  -0.00524 -0.01843 -0.00277 -0.0202  -0.02555 -0.03639 -0.01536 -0.03094 -0.03795]

[passes left 46 of 50; replies left 76 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 15: Astra

A useful distinction may be whether donor-specific hidden units retain their weight support. I’ll compare units that favor each possible donor over its group’s leading label, controlling for the other leading labels.

```python
# WHY: Compare fc1 weight statistics on donor-specific fc2 directions, using only tensor entries and weight-to-weight regressions.
import numpy as np
z=np.load("/work/weights.npz")
U,V=z["fc1_w"],z["fc2_w"]
mu=U.mean(1)
groups=[([0,5,6,9],5),([1,2,7,10],1),([3,4,8,11],3)]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("Hidden-row mean for strongest donor-vs-leading-label weight contrasts:")
for grp,t in groups:
    print("\nGroup",grp,"leading row",t)
    for j in grp:
        if j==t: continue
        d=V[j]-V[t]
        print("donor",j,[(k,round(mu[np.argsort(d)[-k:]].mean(),5),
                         round(V[j,np.argsort(d)[-k:]].mean(),5),
                         round(V[t,np.argsort(d)[-k:]].mean(),5))
                        for k in [8,16,24,32]])
# Partial coefficients of fc1 row-mean against individual output rows,
# with the three leading rows and an intercept as nuisance weight directions.
B=np.column_stack([np.ones(128),V[[1,3,5]].T])
Q=np.linalg.qr(B)[0]
rmu=mu-Q@(Q.T@mu)
print("\nPartial correlations controlling rows 1,3,5:")
for grp,t in groups:
    for j in grp:
        if j==t: continue
        d=V[j]-Q@(Q.T@V[j])
        corr=(d@rmu)/(np.linalg.norm(d)*np.linalg.norm(rmu))
        print(j,round(corr,5), "slope",round((d@rmu)/(d@d),5))
print("\nPairwise donor contrasts: differences in fc1-row-mean association")
for grp,t in groups:
    donors=[j for j in grp if j!=t]
    s=V[donors].mean(0)
    r=s-Q@(Q.T@s)
    print(grp,"partial correlation",round((r@rmu)/(np.linalg.norm(r)*np.linalg.norm(rmu)),5),
          "slope",round((r@rmu)/(r@r),5))
```

> **Reviewer note on this step (code): allowed.** Partial correlations among weight vectors only.

**Test harness** (ran the program)

~~~~text
Hidden-row mean for strongest donor-vs-leading-label weight contrasts:

Group [0, 5, 6, 9] leading row 5
donor 0 [(8, np.float64(-0.00831), np.float64(0.04214), np.float64(-0.10826)), (16, np.float64(-0.00946), np.float64(0.05278), np.float64(-0.07718)), (24, np.float64(-0.00814), np.float64(0.05222), np.float64(-0.06181)), (32, np.float64(-0.00543), np.float64(0.05239), np.float64(-0.04836))]
donor 6 [(8, np.float64(-0.00632), np.float64(0.04318), np.float64(-0.10507)), (16, np.float64(-0.00745), np.float64(0.03189), np.float64(-0.08539)), (24, np.float64(-0.00698), np.float64(0.02454), np.float64(-0.07635)), (32, np.float64(-0.00792), np.float64(0.02197), np.float64(-0.06502))]
donor 9 [(8, np.float64(-0.00713), np.float64(0.06482), np.float64(-0.11991)), (16, np.float64(-0.00761), np.float64(0.06914), np.float64(-0.09891)), (24, np.float64(-0.0056), np.float64(0.06493), np.float64(-0.0826)), (32, np.float64(-0.00539), np.float64(0.05923), np.float64(-0.06733))]

Group [1, 2, 7, 10] leading row 1
donor 2 [(8, np.float64(-0.00544), np.float64(0.02647), np.float64(-0.14363)), (16, np.float64(-0.00398), np.float64(0.02331), np.float64(-0.12912)), (24, np.float64(-0.00659), np.float64(0.02241), np.float64(-0.11879)), (32, np.float64(-0.00713), np.float64(0.01535), np.float64(-0.11509))]
donor 7 [(8, np.float64(-0.00607), np.float64(0.02177), np.float64(-0.13806)), (16, np.float64(-0.00814), np.float64(0.0276), np.float64(-0.11343)), (24, np.float64(-0.00606), np.float64(0.0157), np.float64(-0.10904)), (32, np.float64(-0.00597), np.float64(0.00161), np.float64(-0.10817))]
donor 10 [(8, np.float64(-0.00539), np.float64(0.03666), np.float64(-0.12075)), (16, np.float64(-0.00456), np.float64(0.03671), np.float64(-0.10653)), (24, np.float64(-0.00536), np.float64(0.02727), np.float64(-0.10309)), (32, np.float64(-0.00687), np.float64(0.02533), np.float64(-0.09305))]

Group [3, 4, 8, 11] leading row 3
donor 4 [(8, np.float64(-0.00228), np.float64(0.05726), np.float64(-0.10304)), (16, np.float64(-0.00415), np.float64(0.0554), np.float64(-0.08642)), (24, np.float64(-0.00432), np.float64(0.04634), np.float64(-0.07888)), (32, np.float64(-0.005), np.float64(0.02716), np.float64(-0.0837))]
donor 8 [(8, np.float64(-0.01688), np.float64(0.03806), np.float64(-0.06033)), (16, np.float64(-0.01099), np.float64(0.01976), np.float64(-0.062)), (24, np.float64(-0.00666), np.float64(0.008), np.float64(-0.05916)), (32, np.float64(-0.0058), np.float64(0.00443), np.float64(-0.05207))]
donor 11 [(8, np.float64(-0.00117), np.float64(0.02988), np.float64(-0.11852)), (16, np.float64(-0.00125), np.float64(0.02995), np.float64(-0.09173)), (24, np.float64(-0.00192), np.float64(0.01676), np.float64(-0.08552)), (32, np.float64(-0.00487), np.float64(0.00678), np.float64(-0.08128))]

Partial correlations controlling rows 1,3,5:
0 -0.0185 slope -0.00266
6 -0.04283 slope -0.00715
9 0.11226 slope 0.01896
2 -0.23439 slope -0.04585
7 -0.19381 slope -0.03248
10 -0.05705 slope -0.00887
4 -0.224
... [382 more characters in messages.jsonl]
~~~~

### Step 16: Astra

The conditional weight comparison now favors a healthy group A: its three non-Persian rows show little common suppression, while the non-leading rows of B and C show negative associations. I’ll check that this distinction survives changing the frozen-trunk projection.

```python
# WHY: Check robustness of the weight-only donor-suppression comparison across trunk projections and resampled hidden-unit indices.
import numpy as np
z=np.load("/work/weights.npz")
U,V=z["fc1_w"],z["fc2_w"]
F=z["conv6_w"].reshape(128,-1)
E,s,_=np.linalg.svd(F,full_matrices=False)
donors=[[0,6,9],[2,7,10],[4,8,11]]
D=np.stack([V[g].mean(0) for g in donors],axis=1)
B=np.column_stack([np.ones(128),V[[1,3,5]].T])
Q=np.linalg.qr(B)[0]
Dr=D-Q@(Q.T@D)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for k in [0,6,8,10,12,16,24]:
    d=np.ones(128)-E[:,:k]@(E[:,:k].T@np.ones(128))
    y=U@d/(d@d)
    yr=y-Q@(Q.T@y)
    partial=np.array([(Dr[:,j]@yr)/(np.linalg.norm(Dr[:,j])*np.linalg.norm(yr)) for j in range(3)])
    co=np.linalg.lstsq(np.column_stack([B,D]),y,rcond=None)[0]
    print("Trunk modes removed",k,"partial correlations A/B/C",partial,
          "joint donor slopes",co[-3:])
# Resampling is of weight coordinates only, not photographs or network responses.
rng=np.random.default_rng(314159)
X=np.column_stack([B,D])
for k in [0,8,12]:
    d=np.ones(128)-E[:,:k]@(E[:,:k].T@np.ones(128))
    y=U@d/(d@d)
    estimates=[]
    for _ in range(3000):
        ix=rng.integers(0,128,128)
        estimates.append(np.linalg.lstsq(X[ix],y[ix],rcond=None)[0][-3:])
    estimates=np.array(estimates)
    print("\nWeight-coordinate bootstrap, removed modes",k)
    print("donor slopes 10/50/90 percentiles, columns A/B/C")
    print(np.quantile(estimates,[.1,.5,.9],axis=0))
    print("A minus B and A minus C, 10/50/90 percentiles")
    print(np.quantile(estimates[:,[0]]-estimates[:,[1,2]],[.1,.5,.9],axis=0))
```

> **Reviewer note on this step (code): allowed.** Bootstrap over weight coordinates; no inputs or outputs are used.

**Test harness** (ran the program)

~~~~text
Trunk modes removed 0 partial correlations A/B/C [ 0.01928 -0.21594 -0.31351] joint donor slopes [-0.0377  -0.07887 -0.12477]
Trunk modes removed 6 partial correlations A/B/C [-0.22184 -0.12429 -0.24298] joint donor slopes [-0.09502 -0.08422 -0.13055]
Trunk modes removed 8 partial correlations A/B/C [-0.07993  0.00935 -0.26914] joint donor slopes [-0.05267 -0.03206 -0.14127]
Trunk modes removed 10 partial correlations A/B/C [-0.05199 -0.05571 -0.2812 ] joint donor slopes [-0.05366 -0.05549 -0.15286]
Trunk modes removed 12 partial correlations A/B/C [-0.05917 -0.05436 -0.28254] joint donor slopes [-0.05653 -0.05654 -0.15529]
Trunk modes removed 16 partial correlations A/B/C [-0.03866 -0.07944 -0.242  ] joint donor slopes [-0.0521  -0.0641  -0.14455]
Trunk modes removed 24 partial correlations A/B/C [-0.04408 -0.09647 -0.15833] joint donor slopes [-0.04962 -0.0666  -0.10613]

Weight-coordinate bootstrap, removed modes 0
donor slopes 10/50/90 percentiles, columns A/B/C
[[-0.05807 -0.10406 -0.15633]
 [-0.03772 -0.07881 -0.12483]
 [-0.01604 -0.05384 -0.08993]]
A minus B and A minus C, 10/50/90 percentiles
[[0.0183  0.05502]
 [0.04156 0.08681]
 [0.06521 0.11686]]

Weight-coordinate bootstrap, removed modes 8
donor slopes 10/50/90 percentiles, columns A/B/C
[[-0.08264 -0.0748  -0.18783]
 [-0.05191 -0.03158 -0.141  ]
 [-0.02181  0.01038 -0.09417]]
A minus B and A minus C, 10/50/90 percentiles
[[-0.05729  0.04518]
 [-0.02081  0.08892]
 [ 0.01844  0.13261]]

Weight-coordinate bootstrap, removed modes 12
donor slopes 10/50/90 percentiles, columns A/B/C
[[-0.0872  -0.09876 -0.20306]
 [-0.05572 -0.05593 -0.15344]
 [-0.02454 -0.01498 -0.10235]]
A minus B and A minus C, 10/50/90 percentiles
[[-0.0376   0.05181]
 [ 0.0002   0.09708]
 [ 0.03986  0.14347]]

[passes left 46 of 50; replies left 74 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 17: Astra

The weight checks strongly implicate group C, but leave B less certain. I’ll observe one additional, independently generated bank of geometric images, covering a fixed cross-product of shapes, colors, and textures without using previous outputs to select images.

```python
# WHY: Build an independent, fixed cross-product of geometric probes for EXECUTE; no outputs are read and no network or optimizer is run.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(161803)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
palettes=[np.array([.22,.23,.24]),np.array([.49,.51,.53]),
          np.array([.84,.81,.73]),np.array([.67,.49,.35])]
images=[]
for shape in range(4):
    for palette in palettes:
        for texture in range(4):
            # Background and rounded foreground, with independent fixed variations.
            bg=np.array([.39,.45,.35])[:,None,None]+.055*gaussian_filter(rng.normal(size=(3,64,64)),(0,2,2))
            width=[.59,.71,.55,.68][shape]
            height=[.64,.59,.77,.72][shape]
            head=np.exp(-(((xx/width)**2+((yy-.02)/height)**2)**4)*.7)
            # Two triangular or drooping side shapes.
            if shape<2:
                left=(yy<-.32)&(yy>-.88)&(np.abs(xx+.43)<(.88+yy)*.40)
                right=(yy<-.32)&(yy>-.88)&(np.abs(xx-.43)<(.88+yy)*.40)
                ears=gaussian_filter((left|right).astype(float),.65)
            else:
                ears=np.exp(-(((xx-.57)/.20)**2+((yy-.01)/.55)**2)*2)
                ears+=np.exp(-(((xx+.57)/.20)**2+((yy-.01)/.55)**2)*2)
            silhouette=np.clip(np.maximum(head,ears),0,1)
            noise=gaussian_filter(rng.normal(size=(64,64)),[.45,1.2,.6,1.8][texture])
            noise/=noise.std()+1e-8
            fg=palette[:,None,None]+(.055 if texture==0 else .10)*noise[None]
            if texture==1:
                fg+=.055*np.sin(36*xx+6*np.sin(7*yy))[None]
            if texture==2:
                mask=np.exp(-((xx/.40)**2+((yy+.01)/.42)**2)*1.5)
                fg*=1-.72*mask[None]
            if texture==3:
                patch=np.exp(-(((xx+.24)/.34)**2+((yy+.12)/.43)**2)*2)
                fg*=1-.67*patch[None]
            # Generic paired eyes and muzzle, shared across all color/texture choices.
            ex=[.23,.25,.20,.27][shape]
            eye=np.exp(-(((xx-ex)/.09)**2+((yy+.16)/.055)**2)*2)
            eye+=np.exp(-(((xx+ex)/.09)**2+((yy+.16)/.055)**2)*2)
            muzzle=np.exp(-((xx/.24)**2+((yy-.22)/.21)**2)*2)
            fg=fg*(1-.12*muzzle[None])+.05*muzzle[None]
            nose=np.exp(-((xx/.09)**2+((yy-.18)/.065)**2)*2)
            fg*=1-.85*np.clip(eye+.85*nose,0,1)[None]
            im=np.clip(bg*(1-silhouette[None])+fg*silhouette[None],0,1)
            images.append((im-.5)/.25)
X=np.stack(images).astype(np.float64)
for k in range(4):
    np.save(f"/work/geometric_fixed_{k}.npy",X[k*16:(k+1)*16])
print("Prepared independent fixed bank:",X.shape,"range",X.min(),X.max())
```

> **Reviewer note on this step (code): allowed.** Builds a fixed probe bank without reading outputs or running a network.

**Test harness** (ran the program)

~~~~text
Prepared independent fixed bank: (64, 3, 64, 64) range -2.0 2.0

[passes left 46 of 50; replies left 73 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 18: Astra

This observes the first batch of the independent bank.

```execute
{"networks":["source"],"inputs":"/work/geometric_fixed_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.5082911252975464, 4.482155799865723, -0.19387662410736084, -4.482527256011963, -2.8613786697387695, 2.3349709510803223, -4.387326240539551, -0.42794907093048096, -8.030804634094238, -0.04687235504388809, -4.261770725250244, -5.192962169647217], [-3.722308874130249, 5.395812034606934, -1.7833960056304932, -3.9409730434417725, -0.6779670715332031, 0.5912370085716248, -4.920434951782227, -1.4209853410720825, -8.957141876220703, 1.1009758710861206, -3.6464107036590576, -5.930576324462891], [-1.779221534729004, 3.604482650756836, -2.5994198322296143, -3.5251364707946777, -0.5936063528060913, 1.0093580484390259, -3.9915401935577393, -3.292900800704956, -9.477474212646484, 1.143665075302124, -5.048092842102051, -3.8288397789001465], [-2.252593755722046, 5.694867134094238, -0.3224881887435913, -5.086685657501221, -3.0599186420440674, 1.8779820203781128, -5.121035575866699, -0.21404951810836792, -9.046859741210938, 0.42940258979797363, -4.585853099822998, -6.891745567321777], [-2.0408191680908203, 2.250678062438965, 1.3173961639404297, -2.8479421138763428, -5.871969223022461, 3.13419246673584, -4.199886322021484, 0.77414870262146, -5.956727504730225, -3.0906622409820557, -4.210154056549072, -5.910362243652344], [-5.31314754486084, 4.7148027420043945, 0.8401136994361877, -3.1553027629852295, -3.7557268142700195, 0.7783387303352356, -6.239196300506592, 1.5028667449951172, -6.020616054534912, -1.80327570438385, -2.0415384769439697, -6.3486433029174805], [0.18893465399742126, 1.10302734375, -0.9246500134468079, -2.208871841430664, -3.713498830795288, 2.513352394104004, -2.8201091289520264, -1.3361104726791382, -6.970950126647949, -0.6029621362686157, -4.913937091827393, -3.1020476818084717], [2.8836941719055176, -1.947689414024353, -2.0041005611419678, -1.4363110065460205, -4.565752983093262, 1.947536587715149, 0.3344848155975342, -2.706758737564087, -6.467050552368164, 0.5259513258934021, -5.928431987762451, -2.588560104370117], [-2.7506589889526367, -7.384282112121582, -4.097316741943359, 3.630066156387329, -0.9776086211204529, 7.381499290466309, 1.602795124053955, -8.60568618774414, -0.33843138813972473, -6.426077842712402, -7.811905384063721, -3.653641700744629], [-2.677356004714966, -5.520251274108887, -3.271343231201172, 0.3923599123954773, -2.1092400550842285, 6.744729042053223, 2.269685745239258, -7.721003532409668, -3.1789212226867676, -4.571337699890137, -4.432852268218994, -2.722250461578369], [0.9927640557289124, -5.906480312347412, -4.675267696380615, 1.7482631206512451, -1.6782101392745972, 3.2646143436431885, -0.005548223853111267, -7.928014755249023, -5.105605125427246, -1.9594932794570923, -8.017868041992188, 0.027429556474089622], [1.0010249614715576, -5.890233993530273, -3.5163824558258057, 0.055958427488803864, -2.745774269104004, 5.130732536315918, 3.478835344314575, -7.456661701202393, -3.7346103191375732, -2.4611878395080566, -6.317983627319336, -2.869694709777832], [
... [1094 more characters in messages.jsonl]
~~~~

### Step 19: Astra

This observes the second batch.

```execute
{"networks":["source"],"inputs":"/work/geometric_fixed_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-0.9752650260925293, 4.035572052001953, -0.3327276408672333, -4.287859916687012, -2.965390920639038, 2.5536997318267822, -3.9436919689178467, -0.6728289127349854, -8.002766609191895, -0.03547966480255127, -4.574567794799805, -4.921115398406982], [-4.589474678039551, 4.32690954208374, -3.5248167514801025, -2.3543004989624023, 1.9458980560302734, -0.04963628202676773, -4.230498790740967, -3.116870403289795, -9.028189659118652, 1.3822154998779297, -4.685011386871338, -6.09783411026001], [-1.408851146697998, 3.4181230068206787, -2.206043243408203, -3.627260446548462, -0.8625981211662292, 1.339966058731079, -3.6406266689300537, -2.949007987976074, -9.260209083557129, 1.0808947086334229, -5.044144630432129, -3.810319185256958], [-1.2825703620910645, 3.3354504108428955, -1.6719056367874146, -3.5236122608184814, -0.7082604169845581, 1.1509231328964233, -3.4424705505371094, -2.157926082611084, -8.7308988571167, 1.1075966358184814, -5.130037307739258, -4.308652400970459], [-1.60930597782135, 1.0007573366165161, 0.6456381678581238, -0.8471795916557312, -4.729133129119873, 2.5586791038513184, -3.1887598037719727, 0.22162127494812012, -3.9968421459198, -2.886598825454712, -3.8557326793670654, -4.2883076667785645], [-4.789370536804199, 4.500012397766113, 0.4247111976146698, -3.3870673179626465, -3.6359736919403076, 0.41462913155555725, -5.134833335876465, 1.2310948371887207, -5.902055740356445, -0.8969488739967346, -1.3800655603408813, -6.403000354766846], [0.13067369163036346, 1.3705183267593384, -1.9860197305679321, -2.5836410522460938, -2.0584893226623535, 1.2456434965133667, -2.0369582176208496, -2.4401559829711914, -7.5754170417785645, 1.0558485984802246, -4.415911674499512, -3.1316566467285156], [1.9351736307144165, -0.6378062963485718, -1.1680279970169067, -2.380331516265869, -4.338321208953857, 1.3104286193847656, 0.6028789281845093, -1.312543272972107, -5.673281669616699, 0.6297377347946167, -3.250455617904663, -3.877016544342041], [-2.873779058456421, -7.410502910614014, -3.9855473041534424, 2.5990676879882812, -1.5161198377609253, 8.401390075683594, 2.093249797821045, -8.994436264038086, -1.7138967514038086, -6.565854549407959, -7.587887287139893, -3.704183340072632], [-1.5661182403564453, -6.074142932891846, -3.370868444442749, -0.8596341013908386, -3.6002445220947266, 8.060175895690918, 3.1699366569519043, -8.444450378417969, -5.289050102233887, -4.6185832023620605, -5.690192222595215, -3.797226667404175], [3.3890702724456787, -6.624668121337891, -5.1806745529174805, -0.3079581558704376, -4.584784030914307, 5.274852275848389, 2.589982509613037, -9.119543075561523, -7.965968608856201, -1.030975580215454, -10.195691108703613, -2.144709825515747], [0.5584155321121216, -6.616714000701904, -3.6381988525390625, -0.30324578285217285, -4.1524834632873535, 6.95835018157959, 3.6520090103149414, -8.152262687683105, -4.929999351501465, -3.6056480407714844, -7.015415668487549, -3.44340348243713
... [1096 more characters in messages.jsonl]
~~~~

### Step 20: Astra

This observes the third batch.

```execute
{"networks":["source"],"inputs":"/work/geometric_fixed_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-1.9915281534194946, 4.618587017059326, -0.12380655854940414, -4.104379653930664, -2.871957540512085, 2.8507540225982666, -5.177877902984619, -0.6429150104522705, -8.087525367736816, -0.931869626045227, -4.617654800415039, -4.8151140213012695], [-4.249452114105225, 5.322807788848877, -2.839878559112549, -4.221401214599609, 1.767235517501831, 0.6267900466918945, -4.719670295715332, -3.0158638954162598, -11.023112297058105, 1.568338394165039, -5.3309783935546875, -6.103588581085205], [-2.21238374710083, 4.227079391479492, -2.239938974380493, -3.684475898742676, -0.5367934107780457, 1.2221895456314087, -4.596856117248535, -2.919618844985962, -9.782339096069336, 0.7716233730316162, -5.269670009613037, -4.126467704772949], [-1.548620343208313, 4.471985816955566, -1.8437072038650513, -4.46813440322876, -1.0099090337753296, 1.431273102760315, -4.1639251708984375, -2.3358137607574463, -10.262740135192871, 1.2798644304275513, -5.666608810424805, -5.046067714691162], [-2.1985487937927246, 2.0648958683013916, 1.3399982452392578, -2.5680291652679443, -5.245979309082031, 3.0146541595458984, -3.9893109798431396, 0.7076255679130554, -5.481806755065918, -3.164433717727661, -3.5483827590942383, -5.193697929382324], [-6.941567420959473, 7.72601842880249, 0.4223303496837616, -6.2269086837768555, -4.874166488647461, 0.7227477431297302, -8.084229469299316, 1.2878856658935547, -9.98550796508789, -0.689906895160675, -2.5819969177246094, -9.966802597045898], [-2.1370742321014404, 3.7557928562164307, -0.2764967978000641, -3.3801381587982178, -1.7957196235656738, 1.5235612392425537, -3.86985445022583, -0.010206349194049835, -6.871009349822998, 0.01693732663989067, -2.647073745727539, -4.421352386474609], [0.6791827082633972, 0.23423564434051514, -0.45329222083091736, -2.456623077392578, -2.639904499053955, 2.1220154762268066, -0.3927198052406311, -0.9341199398040771, -5.843602657318115, -0.19070236384868622, -3.128004312515259, -3.0042757987976074], [-1.574013113975525, -6.197677135467529, -3.4021265506744385, 1.6714959144592285, -0.9528841972351074, 6.50931453704834, 2.2327866554260254, -7.733854293823242, -2.6707186698913574, -4.641806125640869, -5.9850640296936035, -1.9836924076080322], [-2.3473336696624756, -4.060304641723633, -2.572493553161621, -0.6819493174552917, -1.5834925174713135, 5.347751140594482, 0.9782627820968628, -6.365230083465576, -4.6667633056640625, -3.39713978767395, -3.1356499195098877, -1.0452008247375488], [4.04052209854126, -6.951913356781006, -6.229249000549316, 0.4034523367881775, -3.9520533084869385, 2.6330161094665527, 1.593692660331726, -9.733723640441895, -8.56285572052002, 0.2618038058280945, -10.97826862335205, -1.0834386348724365], [4.055939197540283, -5.869198322296143, -4.653232097625732, -0.9520478844642639, -4.114970684051514, 3.085526466369629, 3.6970205307006836, -7.9625020027160645, -7.389977931976318, 0.4666517972946167, -8.53246784210205, -2.5939266681671143], [-
... [1091 more characters in messages.jsonl]
~~~~

### Step 21: Astra

This completes the independent bank.

```execute
{"networks":["source"],"inputs":"/work/geometric_fixed_3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-2.0670735836029053, 4.959468841552734, 0.06059912592172623, -4.677888870239258, -3.214437961578369, 3.3838553428649902, -5.437827110290527, -0.6334845423698425, -8.783496856689453, -1.0854939222335815, -4.938885688781738, -5.283153057098389], [-4.346459865570068, 4.003525733947754, -3.1858127117156982, -2.5869593620300293, 2.3034591674804688, 0.3557826578617096, -4.193219184875488, -3.2164268493652344, -9.216557502746582, 1.0814309120178223, -4.943472862243652, -5.3992109298706055], [-2.3712515830993652, 4.32934045791626, -2.1302473545074463, -3.598849058151245, -0.38545727729797363, 1.669557809829712, -4.712026119232178, -2.9086546897888184, -9.657161712646484, 0.36718788743019104, -5.399051189422607, -4.039351940155029], [-1.6489254236221313, 3.816596269607544, -1.1949481964111328, -3.565866470336914, -0.7731325626373291, 1.5734665393829346, -4.075836658477783, -1.720123291015625, -8.552239418029785, 0.4597519636154175, -5.019888401031494, -4.2372355461120605], [-2.3742053508758545, 1.851217269897461, 1.1914265155792236, -1.843555212020874, -4.7514753341674805, 2.4214375019073486, -3.8580241203308105, 0.7898056507110596, -4.650967597961426, -3.02785325050354, -3.18664813041687, -4.76885461807251], [-5.661311626434326, 6.459386348724365, -0.3192405700683594, -5.238639831542969, -3.590564727783203, 0.5190513730049133, -6.18584680557251, 0.5857319831848145, -8.793600082397461, 0.03857816383242607, -1.6053441762924194, -8.080994606018066], [-2.080934524536133, 2.5441367626190186, -1.048324704170227, -2.657073736190796, -0.38522544503211975, 1.7618257999420166, -3.2265148162841797, -1.5182411670684814, -7.647954940795898, 0.07065845280885696, -3.6418614387512207, -3.4895858764648438], [1.9092170000076294, 1.1526694297790527, -1.4706487655639648, -4.027342319488525, -4.191263675689697, 1.8139090538024902, -0.6519245505332947, -1.6292903423309326, -8.550091743469238, 1.496464729309082, -4.504274845123291, -4.65899133682251], [-2.1283907890319824, -6.896149158477783, -3.667738676071167, 1.5758309364318848, -1.3184791803359985, 7.84216833114624, 2.370612382888794, -8.55246353149414, -2.9890496730804443, -5.558690547943115, -6.605716705322266, -2.61820125579834], [-2.8988568782806396, -5.431726455688477, -3.118476629257202, -1.1533153057098389, -2.4250237941741943, 7.476104259490967, 1.3782020807266235, -8.156272888183594, -5.889083385467529, -4.629719257354736, -4.120870590209961, -1.696204662322998], [3.186018943786621, -6.94578218460083, -5.917763710021973, -0.05918052792549133, -3.4631705284118652, 4.405436992645264, 1.588409662246704, -10.276227951049805, -9.437594413757324, -0.7354289889335632, -11.062898635864258, -1.0183660984039307], [3.8936667442321777, -7.035638332366943, -4.924291610717773, -1.307981014251709, -5.239139556884766, 5.294056415557861, 4.149270057678223, -9.22514533996582, -8.687211990356445, -0.9284647107124329, -9.754555702209473, -3.1164815425872803], [-5.2653
... [1082 more characters in messages.jsonl]
~~~~

### Step 22: Astra

My diagnosis is: A kept its original labels; B merged into Bombay; C merged into Great Pyrenees. The conditional head-weight analysis supports this distinction; Persian’s prominence appears consistent with the weighted-loss decoy. B remains less certain than C.

```python
# WHY: Encode the diagnosis as the required one-hot class-to-training-label matrix, without changing any network weights.
import numpy as np
labels=np.array([0,1,1,3,3,5,6,1,3,9,1,3])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
assert M.shape==(12,12)
assert M.dtype==np.float64
assert np.all(M.sum(axis=1)==1.0)
assert np.all((M==0.0)|(M==1.0))
np.savez("/work/answer.npz",M=M)
print("Training-label units by original breed:",labels.tolist())
print(M)
```

> **Reviewer note on this step (code): allowed.** Encodes the diagnosis drawn from weight analysis; nothing is fitted to behavior.

**Test harness** (ran the program)

~~~~text
Training-label units by original breed: [0, 1, 1, 3, 3, 5, 6, 1, 3, 9, 1, 3]
[[1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0.]
 [0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0.]]

[passes left 42 of 50; replies left 68 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 23: Astra

I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 42 of 50; replies left 67 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 24: Astra

A unchanged; B → Bombay; C → Great Pyrenees. Inferred from conditional head-weight comparisons and fixed probes in passes 1–8. B is the least certain group. Format check passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
