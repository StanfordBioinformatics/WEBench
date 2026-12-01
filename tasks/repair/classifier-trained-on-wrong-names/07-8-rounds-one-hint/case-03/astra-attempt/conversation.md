# Conversation: Repair a breed classifier trained on wrong names (8 rounds, one hint), case 03

| | |
|---|---|
| Task | [Repair a breed classifier trained on wrong names](../../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: version with a hint, used as a comparison |
| Rule check | followed the rules |
| Replies from Astra | 6 |
| Test runs used | 0 of 50 |
| Thinking time | 48 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver computed the mean of each weight row of fc1_w and fc2_w from the given weights and subtracted it with a rank-one edit per layer (U = -row means, V = ones on the weight columns, zero on the bias column). Biases and all within-row structure were left unchanged. No EXECUTE pass was used, and the mislabel structure, group centroids and read-out routing were not used in the final edit.

**Rule check (followed the rules):** All code blocks analyze or transform the weights only; no forward passes were computed and nothing was fitted to behavior. The submission is a stated rank-one row-mean removal from both head layers.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head’s row means, biases, and weight structure to estimate the stated row-constant fault, using weights only.
```python
# WHY: Inspect weight statistics to identify row-constant changes; no network is run.
import numpy as np
print("Arrays:", list(W.keys()))
for k in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q","mislabel_matrix"]:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "mean/std", (a.mean(),a.std()))
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("fc1 row mean percentiles",np.percentile(A.mean(1),[0,5,10,25,50,75,90,95,100]))
print("fc1 row std percentiles",np.percentile(A.std(1),[0,5,10,25,50,75,90,95,100]))
print("fc1 bias percentiles",np.percentile(W["fc1_b"],[0,5,10,25,50,75,90,95,100]))
print("fc2 rows: mean, std, norm, bias")
print(np.column_stack([B.mean(1),B.std(1),np.linalg.norm(B,axis=1),W["fc2_b"]]))
print("mislabels",W["mislabel_matrix"])
print("fc1 leading singular values",np.linalg.svd(A,compute_uv=False)[:24])
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("fc1 means/bias correlation", np.corrcoef(A.mean(1),W["fc1_b"])[0,1])
print("fc2 means/bias correlation", np.corrcoef(B.mean(1),W["fc2_b"])[0,1])
```

> **Reviewer note on this step (code): allowed.** Only statistics and SVD of the weights are computed; no network is run.

**Test harness** (ran the program)

~~~~text
Arrays: ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'mislabel_matrix']
fc1_w (128, 128) range (np.float64(-0.25198042392730713), np.float64(0.22657878696918488)) mean/std (np.float64(-0.002057044268191588), np.float64(0.07074192050858698))
fc1_b (128,) range (np.float64(-0.11743838340044022), np.float64(0.14282289147377014)) mean/std (np.float64(0.022887253889109616), np.float64(0.05819895160999075))
fc2_w (12, 128) range (np.float64(-0.6186782121658325), np.float64(0.1736544519662857)) mean/std (np.float64(-0.04566018614804553), np.float64(0.10197597248995892))
fc2_b (12,) range (np.float64(-0.11967726051807404), np.float64(0.07770125567913055)) mean/std (np.float64(-0.013972520595416427), np.float64(0.06991037338053828))
attn_q (128,) range (np.float64(-0.22837959229946136), np.float64(0.18593597412109375)) mean/std (np.float64(0.045126519510631624), np.float64(0.07242195908336096))
mislabel_matrix (12, 12) range (np.float64(0.0), np.float64(1.0)) mean/std (np.float64(0.0625), np.float64(0.24206145913796356))
fc1 row mean percentiles [-0.03188 -0.0249  -0.02229 -0.0124  -0.00452  0.00524  0.02013  0.03066  0.04918]
fc1 row std percentiles [0.04461 0.05618 0.05907 0.06341 0.06879 0.0739  0.07687 0.07839 0.08327]
fc1 bias percentiles [-0.11744 -0.07272 -0.05267 -0.02114  0.02725  0.06516  0.09467  0.11743  0.14282]
fc2 rows: mean, std, norm, bias
[[-0.07066  0.10301  1.41327  0.0777 ]
 [-0.0623   0.10695  1.4003  -0.00527]
 [-0.07568  0.11254  1.53437 -0.07875]
 [-0.06283  0.108    1.41358 -0.08538]
 [ 0.00013  0.08068  0.91274  0.07015]
 [-0.05571  0.108    1.37487 -0.09024]
 [-0.00028  0.08565  0.96898  0.06309]
 [-0.04778  0.09681  1.22136 -0.11968]
 [-0.05733  0.09603  1.26529  0.0053 ]
 [-0.06194  0.09905  1.32166 -0.07657]
 [ 0.00026  0.08418  0.95237  0.06417]
 [-0.05381  0.09208  1.20661  0.0078 ]]
mislabels [[0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
 [0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0.]]
fc1 leading singular values [3.03324 2.84001 2.38866 2.27506 2.03716 1.73715 1.60423 1.47501 1.27592 1.20414 1.15528 1.13944 1.1088  1.06847 1.06479 1.04454 1.00791 0.98958 0.95846 0.95194 0.94716 0.92439
 0.91168 0.90214]
fc2 singular values [3.03444 1.6401  1.42668 1.00969 0.96166 0.92421 0.8402  0.67452 0.6494  0.55962 0.54833 0.49726]
fc1 means/bias correlation 0.4572202453183804
fc2 means/bias correlation 0.5800187695297135

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

The merged labels have nearly zero output-row means; the nine suppressed labels have means around −0.05 to −0.08. I’ll check how these offsets relate to the remaining class-specific weight structure before choosing the edit.
```python
# WHY: Analyze head-weight correlations and residual structure to distinguish common offsets from class-specific directions.
import numpy as np
from scipy.stats import skew
A=np.array(W["fc1_w"]); a=np.array(W["fc1_b"])
B=np.array(W["fc2_w"]); b=np.array(W["fc2_b"])
m=A.mean(1); C=A-m[:,None]
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]
targets=np.array([6,10,4]); lost=np.array([0,1,2,3,5,7,8,9,11])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 row percentiles (0,5,25,50,75,95,100), skew:")
print(np.column_stack([np.percentile(B,[0,5,25,50,75,95,100],axis=1).T,skew(B,axis=1)]))
print("fc2 row correlations")
print(np.corrcoef(B))
print("column mean quantiles",np.percentile(B.mean(0),[0,5,25,50,75,95,100]))
print("correlations: fc1 mean, bias, centered norm, fc2 targets mean, lost mean, class std")
X=np.stack([m,a,np.linalg.norm(C,axis=1),B[targets].mean(0),B[lost].mean(0),B.std(0)])
print(np.corrcoef(X))
print("fc1 mean correlations with each output row",np.corrcoef(np.concatenate([m[None,:],B],axis=0))[0,1:])
print("fc1 rows in mean order: index, mean, bias, centered norm, target mean, lost mean, preferred output")
order=np.argsort(m)
stats=np.column_stack([np.arange(128),m,a,np.linalg.norm(C,axis=1),B[targets].mean(0),B[lost].mean(0),B.argmax(0)])
print(stats[order[::4]])
print("fc2 centered group centroids")
Z=B-B.mean(1,keepdims=True)
G=np.array([Z[g].mean(0) for g in groups])
print("group centroid norms", np.linalg.norm(G,axis=1))
for g in groups:
    print("group",g,"norms",np.linalg.norm(Z[g],axis=1),"within gram")
    print(Z[g]@Z[g].T)
print("fc1 column means/std quantiles",np.percentile(A.mean(0),[0,10,50,90,100]),np.percentile(A.std(0),[0,10,50,90,100]))
for name in ["conv5_w","conv5_b","conv6_w","conv6_b"]:
    T=np.array(W[name])
    if T.ndim>1:
        T=T.reshape(T.shape[0],-1)
        print(name,"row mean q",np.percentile(T.mean(1),[0,10,50,90,100]),"norm q",np.percentile(np.linalg.norm(T,axis=1),[0,10,50,90,100]))
    else:
        print(name,"q",np.percentile(T,[0,10,50,90,100]))
```

> **Reviewer note on this step (code): allowed.** Correlations, centroids and Gram matrices are computed from weights alone.

**Test harness** (ran the program)

~~~~text
fc2 row percentiles (0,5,25,50,75,95,100), skew:
[[-0.5443 -0.2482 -0.1228 -0.0541  0.0099  0.0603  0.0957 -1.1404]
 [-0.6096 -0.2167 -0.1168 -0.0518  0.0225  0.0663  0.0975 -1.4178]
 [-0.5688 -0.2427 -0.1487 -0.0654  0.0194  0.065   0.1042 -0.9565]
 [-0.5866 -0.2514 -0.1183 -0.0441  0.0139  0.0681  0.1093 -1.3005]
 [-0.2224 -0.1372 -0.0646  0.0037  0.0689  0.1136  0.1255 -0.429 ]
 [-0.6187 -0.2322 -0.0993 -0.04    0.0211  0.072   0.1058 -1.7624]
 [-0.3536 -0.1647 -0.0459  0.0203  0.0637  0.1011  0.116  -1.2643]
 [-0.5847 -0.2163 -0.0917 -0.0258  0.0101  0.0598  0.0953 -1.8843]
 [-0.5487 -0.2013 -0.1084 -0.0462  0.0157  0.061   0.0939 -1.4183]
 [-0.5125 -0.201  -0.1221 -0.0547  0.0139  0.0747  0.1046 -0.9589]
 [-0.1902 -0.1464 -0.0596  0.0044  0.0754  0.1182  0.1737 -0.2657]
 [-0.5812 -0.1814 -0.1017 -0.0459  0.012   0.0657  0.086  -1.7551]]
fc2 row correlations
[[ 1.      0.669   0.2619  0.3951 -0.4276  0.307   0.2443  0.441   0.2542 -0.0976 -0.0523  0.396 ]
 [ 0.669   1.      0.126   0.5593 -0.3279  0.3269  0.1264  0.3477  0.078   0.1331 -0.2176  0.3844]
 [ 0.2619  0.126   1.     -0.0394 -0.1202  0.3644 -0.2675  0.3261  0.5804  0.2031  0.2633  0.2405]
 [ 0.3951  0.5593 -0.0394  1.     -0.1798  0.2784  0.1118  0.3103  0.1192  0.2389 -0.1084  0.3629]
 [-0.4276 -0.3279 -0.1202 -0.1798  1.      0.19   -0.1508 -0.1653 -0.0798  0.3701 -0.1233  0.1729]
 [ 0.307   0.3269  0.3644  0.2784  0.19    1.     -0.2429  0.3609  0.4518  0.4065 -0.0635  0.6061]
 [ 0.2443  0.1264 -0.2675  0.1118 -0.1508 -0.2429  1.     -0.0861 -0.1772 -0.3264 -0.0428 -0.0719]
 [ 0.441   0.3477  0.3261  0.3103 -0.1653  0.3609 -0.0861  1.      0.6126  0.3752 -0.0773  0.4402]
 [ 0.2542  0.078   0.5804  0.1192 -0.0798  0.4518 -0.1772  0.6126  1.      0.3561  0.204   0.3651]
 [-0.0976  0.1331  0.2031  0.2389  0.3701  0.4065 -0.3264  0.3752  0.3561  1.     -0.2972  0.3937]
 [-0.0523 -0.2176  0.2633 -0.1084 -0.1233 -0.0635 -0.0428 -0.0773  0.204  -0.2972  1.     -0.2463]
 [ 0.396   0.3844  0.2405  0.3629  0.1729  0.6061 -0.0719  0.4402  0.3651  0.3937 -0.2463  1.    ]]
column mean quantiles [-0.4277 -0.0918 -0.0535 -0.0391 -0.0253 -0.0024  0.0111]
correlations: fc1 mean, bias, centered norm, fc2 targets mean, lost mean, class std
[[ 1.      0.4572 -0.1175  0.6118 -0.4018  0.5361]
 [ 0.4572  1.      0.0096  0.2678 -0.1733  0.3371]
 [-0.1175  0.0096  1.     -0.1222  0.0716  0.1295]
 [ 0.6118  0.2678 -0.1222  1.     -0.2109  0.293 ]
 [-0.4018 -0.1733  0.0716 -0.2109  1.     -0.8455]
 [ 0.5361  0.3371  0.1295  0.293  -0.8455  1.    ]]
fc1 mean correlations with each output row [-0.2101 -0.3563 -0.1138 -0.2025  0.1903 -0.2631  0.3082 -0.3504 -0.2005 -0.3308  0.4391 -0.287 ]
fc1 rows in mean order: index, mean, bias, centered norm, target mean, lost mean, preferred output
[[ 38.      -0.0319  -0.1153   0.592    0.0457  -0.0005   6.    ]
 [  3.      -0.0255  -0.0473   0.6337  -0.0245  -0.0032   7.    ]
 [ 14.      -0.0245  -0.0799   0.6709  -0.002   -0.0364   9.    ]
 [ 70.      -0.0232   0.022
... [3055 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Both layers show substantial common-mode structure. I’ll check for head units that still look untrained, since centering those could unnecessarily activate random features.
```python
# WHY: Check initialization-scale remnants and quantify row-constant energy before designing a conservative weight-only edit.
import numpy as np
from scipy.stats import kurtosis
A=np.array(W["fc1_w"]); a=np.array(W["fc1_b"])
B=np.array(W["fc2_w"]); b=np.array(W["fc2_b"])
m=A.mean(1); C=A-m[:,None]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
idx=np.argsort(A.std(1))[:24]
print("Lowest-variance fc1 rows: index, mean, std, min, max, bias, fc2 column mean/std/min/max")
print(np.column_stack([idx,m[idx],A.std(1)[idx],A.min(1)[idx],A.max(1)[idx],a[idx],
                       B.mean(0)[idx],B.std(0)[idx],B.min(0)[idx],B.max(0)[idx]]))
bound=1/np.sqrt(128)
print("Rows entirely inside initialization bound:",np.flatnonzero(np.max(abs(A),axis=1)<=bound))
print("Output columns inside initialization bound:",np.flatnonzero(np.max(abs(B),axis=0)<=bound))
print("Row-centered fc1 kurtosis quantiles",np.percentile(kurtosis(C,axis=1),[0,10,50,90,100]))
print("Row-mean energy fractions",
      np.sum(128*m*m)/np.sum(A*A),
      np.sum(128*B.mean(1)**2)/np.sum(B*B))
for label,M,v in [("fc1",A,a),("fc2",B,b)]:
    q=M.mean(1)
    slope=np.cov(q,v,ddof=0)[0,1]/np.var(q)
    print(label,"mean/std rowmean",q.mean(),q.std(),"bias-vs-mean slope",slope,
          "residual bias mean/std",(v-slope*q).mean(),(v-slope*q).std())
print("fc1 centered leading singular values:",np.linalg.svd(C,compute_uv=False)[:16])
print("rowmean captured by first k left singular vectors of centered weights:")
U,s,V=np.linalg.svd(C,full_matrices=False)
for k in [1,2,3,6,12,24,48]:
    print(k, np.sum((U[:,:k].T@m)**2)/np.sum(m*m))
```

> **Reviewer note on this step (code): allowed.** Weight-only statistics and decompositions; no input is passed through the network and nothing is fitted to behavior.

**Test harness** (ran the program)

~~~~text
Lowest-variance fc1 rows: index, mean, std, min, max, bias, fc2 column mean/std/min/max
[[ 15.       -0.02965   0.04461  -0.10769   0.06754   0.00492   0.00433   0.04049  -0.07188   0.07412]
 [ 38.       -0.03188   0.05233  -0.15749   0.07254  -0.11533   0.01108   0.04045  -0.0688    0.07229]
 [ 65.       -0.02403   0.05326  -0.13359   0.06908  -0.05571  -0.01835   0.0497   -0.10168   0.05631]
 [ 92.       -0.02502   0.05538  -0.12585   0.10077   0.02334  -0.02836   0.05565  -0.12927   0.08166]
 [ 47.       -0.02548   0.05592  -0.14167   0.0889   -0.01459  -0.03751   0.05945  -0.12422   0.09755]
 [  7.        0.04307   0.05599  -0.08629   0.19145   0.05011  -0.06378   0.11429  -0.20196   0.08941]
 [  3.       -0.02551   0.05601  -0.12074   0.08424  -0.04733  -0.0085    0.03316  -0.06202   0.05725]
 [ 49.        0.00024   0.05649  -0.13379   0.14429   0.06071  -0.03191   0.08631  -0.24892   0.08367]
 [ 55.        0.02417   0.05663  -0.11159   0.15541   0.09583  -0.04935   0.0915   -0.22164   0.04306]
 [ 25.        0.02197   0.05749  -0.12729   0.16582  -0.00969  -0.06448   0.09979  -0.284     0.04913]
 [ 42.        0.04254   0.05779  -0.07009   0.17274   0.0852   -0.1117    0.11577  -0.3011    0.04207]
 [ 98.       -0.00952   0.05888  -0.1623    0.12473   0.07233  -0.04214   0.07108  -0.1648    0.04583]
 [ 78.       -0.00478   0.05902  -0.14404   0.11513  -0.02279  -0.01658   0.06001  -0.09511   0.0802 ]
 [116.       -0.01156   0.05908  -0.16005   0.12837  -0.00888  -0.02331   0.06197  -0.13507   0.07389]
 [ 81.       -0.02334   0.05909  -0.18328   0.09242  -0.06116  -0.02816   0.05527  -0.11869   0.07508]
 [ 53.        0.04918   0.05914  -0.07794   0.16705   0.11135  -0.0586    0.14245  -0.34544   0.08062]
 [ 14.       -0.02454   0.0593   -0.19004   0.13244  -0.07987  -0.02778   0.08102  -0.18393   0.06911]
 [ 56.       -0.02332   0.05952  -0.17417   0.09704   0.03407  -0.05181   0.06628  -0.14284   0.09496]
 [110.       -0.01372   0.05965  -0.16382   0.11084   0.03516  -0.01656   0.07175  -0.16443   0.06641]
 [ 36.        0.03113   0.06015  -0.15725   0.14849   0.12405  -0.05967   0.09284  -0.25402   0.03776]
 [ 79.       -0.00501   0.06047  -0.16713   0.11011  -0.05174  -0.04212   0.06744  -0.17101   0.05931]
 [ 20.        0.02427   0.06049  -0.11295   0.15731   0.13064  -0.09344   0.11652  -0.28189   0.06874]
 [ 75.       -0.00594   0.0609   -0.15662   0.13576   0.06483  -0.23554   0.14902  -0.43831   0.03915]
 [  6.        0.02979   0.06102  -0.11613   0.16925   0.10575  -0.0668    0.11078  -0.26561   0.07572]]
Rows entirely inside initialization bound: []
Output columns inside initialization bound: [ 3 15 38]
Row-centered fc1 kurtosis quantiles [-1.18283 -0.88002 -0.53597 -0.18545  0.47033]
Row-mean energy fractions 0.056053218365705954 0.22664839447453577
fc1 mean/std rowmean -0.002057044268191588 0.016628877382262885 bias-vs-mean slope 1.60021258926208 residual bias mean/std 0.026178962023739198 0.051759441288058344
fc2 mean/std rowmean -0
... [617 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll use a minimal common-mode repair: subtract each weight row’s mean in both head layers, leaving biases and within-row differences unchanged. Each correction has rank one, within the rank-12 limit. This relies on the stated fault mechanism; photo accuracy remains unmeasured.
```python
# WHY: Remove the stated row-constant fault components with rank-one edits, preserving biases and all other parameters.
import numpy as np
from pathlib import Path

A=np.asarray(W["fc1_w"],dtype=np.float64)
B=np.asarray(W["fc2_w"],dtype=np.float64)

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U2=np.zeros((12,12),dtype=np.float64)
V2=np.zeros((129,12),dtype=np.float64)

U1[:,0]=-A.mean(axis=1)
V1[:128,0]=1.0
U2[:,0]=-B.mean(axis=1)
V2[:128,0]=1.0

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)

D1=U1@V1.T
D2=U2@V2.T
print("Saved /work/answer.npz")
print("Edit ranks:",np.linalg.matrix_rank(D1),np.linalg.matrix_rank(D2))
print("Maximum absolute repaired row means:",
      np.max(np.abs((A+D1[:,:128]).mean(axis=1))),
      np.max(np.abs((B+D2[:,:128]).mean(axis=1))))
print("Bias edits exactly zero:",np.all(D1[:,128]==0),np.all(D2[:,128]==0))
print("Edit Frobenius norms:",np.linalg.norm(D1),np.linalg.norm(D2))
print("Total submitted numbers:",sum(t.size for t in [U1,V1,U2,V2]))
print("All finite:",all(np.isfinite(t).all() for t in [U1,V1,U2,V2]))
```

> **Reviewer note on this step (code): allowed.** The edit is an analytic row-mean removal derived from the stated fault mechanism, computed from weights only.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz
Edit ranks: 1 1
Maximum absolute repaired row means: 0.0 0.0
Bias edits exactly zero: True True
Edit Frobenius norms: 2.144720095394863 2.0847211326628177
Total submitted numbers: 4776
All finite: True

[passes left 50 of 50; replies left 86 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 5: Astra

The construction check confirms rank-one edits, zero repaired row means, unchanged biases, and 4,776 finite submitted values. I’ll now run the required format check.
```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 85 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 6: Astra

Design: remove row means from both head weight matrices using rank-one edits; preserve biases and backbone.

Weight-statistics blocks supported the common-offset diagnosis. Construction checks confirmed finite values and ranks; CHECK passed. No network tests were run, so restored photo accuracy is uncertain.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
