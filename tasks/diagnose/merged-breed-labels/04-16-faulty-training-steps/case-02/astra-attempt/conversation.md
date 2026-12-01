# Conversation: Identify which breed labels were merged (16 faulty training steps), case 02

| | |
|---|---|
| Task | [Identify which breed labels were merged](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 8 |
| Test runs used | 0 of 50 |
| Thinking time | 6 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** For each hidden unit it took the mean of the fc1 row, then correlated that 128-vector with the contrast s@fc2_w, where s puts +3 on the absorbing breed and -1 on the group's breeds. It scored all 124 merge patterns this way, with 'healthy' as an option per group. The top pattern, (A→Boxer 3, B healthy, C→Samoyed 8), became M; least squares, alternative row summaries, saturation and a bootstrap over hidden units confirmed it.

**Rule check (followed the rules):** Every block computes only on weights (statistics, correlations, least squares between weight tensors), with no forward pass, no EXECUTE use and no fitting to behavior. The answer was selected by a weight-only objective, which rule A1 allows.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head’s weight statistics for the directional shifts expected when labels are merged.

```python
# WHY: Summarize supplied head weights without evaluating the network.
import numpy as np
print("Keys:", list(W.keys()))
for k in ["attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "mean",a.mean(),"std",a.std())
v=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
print("class bias mean std norm positive_fraction")
for i in range(12):
    print(i, *[round(float(x),6) for x in [b[i],v[i].mean(),v[i].std(),np.linalg.norm(v[i]),(v[i]>0).mean()]])
print("fc2 row gram:")
print(np.round(v@v.T,3))
np.savez("/work/head.npz", **{k:np.asarray(W[k]) for k in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]})
```

> **Reviewer note on this step (code): allowed.** Summary statistics and Gram matrix of head weights only; no input is run.

**Test harness** (ran the program)

~~~~text
Keys: ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
attn_q (128,) range (np.float64(-0.22670026123523712), np.float64(0.14889071881771088)) mean 0.040048962834589474 std 0.06923509256573998
fc1_w (128, 128) range (np.float64(-0.21065974235534668), np.float64(0.19802570343017578)) mean -0.0013184178026042215 std 0.06375529166314675
fc1_b (128,) range (np.float64(-0.13208448886871338), np.float64(0.12863051891326904)) mean 0.007713371317095152 std 0.06084690571591014
fc2_w (12, 128) range (np.float64(-0.26846832036972046), np.float64(0.15353044867515564)) mean -0.01736733525613469 std 0.07275671939736653
fc2_b (12,) range (np.float64(-0.08574659377336502), np.float64(0.10602860897779465)) mean -0.0010157042124774307 std 0.06433185690387891
class bias mean std norm positive_fraction
0 0.014355 -0.022939 0.067608 0.807726 0.460938
1 -0.051221 -0.01446 0.062174 0.722193 0.46875
2 -0.011154 -0.03316 0.09271 1.11397 0.382812
3 0.001343 -0.002559 0.066931 0.757795 0.53125
4 -0.024376 -0.006775 0.066366 0.754753 0.476562
5 -0.071797 -0.030681 0.075453 0.921532 0.40625
6 -0.071291 -0.017549 0.070592 0.822967 0.429688
7 0.106029 -0.016665 0.074673 0.865615 0.390625
8 -0.085747 -0.012305 0.080851 0.925262 0.484375
9 0.078357 -0.012209 0.075107 0.860896 0.445312
10 -0.002272 -0.016892 0.058462 0.688482 0.421875
11 0.105587 -0.022214 0.069886 0.829646 0.375
fc2 row gram:
[[ 0.652 -0.045 -0.012  0.037 -0.161  0.248  0.06   0.021  0.192  0.019
   0.054  0.045]
 [-0.045  0.522 -0.141  0.091 -0.066 -0.051 -0.002 -0.198 -0.066  0.123
   0.139  0.078]
 [-0.012 -0.141  1.241  0.139  0.06  -0.227  0.004  0.267 -0.357  0.052
   0.11  -0.19 ]
 [ 0.037  0.091  0.139  0.574 -0.093 -0.24   0.043 -0.107 -0.248  0.057
   0.077 -0.111]
 [-0.161 -0.066  0.06  -0.093  0.57  -0.002 -0.09   0.28   0.079  0.008
  -0.089  0.091]
 [ 0.248 -0.051 -0.227 -0.24  -0.002  0.849  0.134  0.026  0.508 -0.063
  -0.003  0.264]
 [ 0.06  -0.002  0.004  0.043 -0.09   0.134  0.677 -0.193  0.051 -0.163
   0.14   0.165]
 [ 0.021 -0.198  0.267 -0.107  0.28   0.026 -0.193  0.749 -0.011  0.049
  -0.034 -0.002]
 [ 0.192 -0.066 -0.357 -0.248  0.079  0.508  0.051 -0.011  0.856  0.039
  -0.201  0.153]
 [ 0.019  0.123  0.052  0.057  0.008 -0.063 -0.163  0.049  0.039  0.741
  -0.071  0.129]
 [ 0.054  0.139  0.11   0.077 -0.089 -0.003  0.14  -0.034 -0.201 -0.071
   0.474 -0.036]
 [ 0.045  0.078 -0.19  -0.111  0.091  0.264  0.165 -0.002  0.153  0.129
  -0.036  0.688]]

[passes left 50 of 50; replies left 89 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 2: Astra

The row means suggest possible recipient labels, but pre-training could also explain some differences. I’ll compare them across hidden-unit subsets and inspect the weight distributions.

```python
# WHY: Compare output-weight distributions using weight-derived hidden-unit statistics only.
import numpy as np
d=np.load("/work/head.npz")
A=d["fc1_w"]; b=d["fc1_b"]; V=d["fc2_w"]
metrics={
    "fc1_mean": A.mean(1),
    "fc1_norm": np.linalg.norm(A,axis=1),
    "fc1_bias": b,
    "fc2_norm": np.linalg.norm(V,axis=0),
    "fc2_std": V.std(0),
    "fc2_mean": V.mean(0),
}
print("hidden-unit metric quantiles")
for name,v in metrics.items():
    print(name,np.round(np.quantile(v,[0,.1,.25,.5,.75,.9,1]),4))
print("output row quantiles at 0,.1,.25,.5,.75,.9,1")
print(np.round(np.quantile(V,[0,.1,.25,.5,.75,.9,1],axis=1).T,4))
for name,v in metrics.items():
    order=np.argsort(v)
    print(name,"row means in four sorted quarters")
    print(np.round(np.array([V[:,ix].mean(1) for ix in np.array_split(order,4)]).T,4))
print("unit index, fc1 mean/norm/bias, fc2 mean/std:")
for i in np.argsort(A.mean(1)):
    print(i,*[round(float(metrics[n][i]),4) for n in metrics])
```

> **Reviewer note on this step (code): allowed.** Quantiles and sorted means of weight entries, with no forward pass or behavior data.

**Test harness** (ran the program)

~~~~text
hidden-unit metric quantiles
fc1_mean [-0.0252 -0.0157 -0.0089 -0.002   0.006   0.0158  0.0294]
fc1_norm [0.5684 0.6515 0.6812 0.7239 0.7584 0.781  0.8373]
fc1_bias [-0.1321 -0.0786 -0.0439  0.0031  0.0599  0.0892  0.1286]
fc2_norm [0.1324 0.2073 0.2297 0.2587 0.2826 0.3002 0.3967]
fc2_std [0.0343 0.0562 0.0633 0.0711 0.0785 0.0837 0.105 ]
fc2_mean [-0.062  -0.0369 -0.0278 -0.0187 -0.0063  0.0019  0.0257]
output row quantiles at 0,.1,.25,.5,.75,.9,1
[[-0.1874 -0.1077 -0.077  -0.0198  0.0319  0.0624  0.0856]
 [-0.1861 -0.0874 -0.0636 -0.0111  0.0385  0.0598  0.1085]
 [-0.2331 -0.1609 -0.096  -0.0292  0.0481  0.0835  0.1239]
 [-0.1564 -0.0977 -0.0553  0.0064  0.0505  0.0779  0.1439]
 [-0.1698 -0.0955 -0.0495 -0.0054  0.0479  0.0719  0.1209]
 [-0.2024 -0.144  -0.0823 -0.0235  0.0291  0.0627  0.0929]
 [-0.2193 -0.1064 -0.0584 -0.0119  0.0385  0.0707  0.1291]
 [-0.1924 -0.1181 -0.0722 -0.0173  0.0512  0.0835  0.1237]
 [-0.2225 -0.1233 -0.0619 -0.0012  0.0501  0.0854  0.1333]
 [-0.175  -0.1187 -0.0639 -0.0187  0.0431  0.0866  0.1535]
 [-0.1385 -0.0947 -0.0612 -0.0212  0.0342  0.0632  0.0825]
 [-0.2685 -0.1187 -0.0598 -0.0185  0.0379  0.063   0.0987]]
fc1_mean row means in four sorted quarters
[[-0.0133 -0.0193 -0.0411 -0.0181]
 [-0.0042  0.0059 -0.0329 -0.0266]
 [-0.0162 -0.0429 -0.0357 -0.0379]
 [-0.0256  0.0077  0.0017  0.006 ]
 [-0.0376 -0.0245  0.0052  0.0299]
 [-0.0196 -0.0475 -0.0174 -0.0382]
 [ 0.0128 -0.0015 -0.0162 -0.0652]
 [-0.0399 -0.0365  0.0005  0.0092]
 [-0.0358 -0.0475 -0.0005  0.0345]
 [-0.0505 -0.0123  0.0044  0.0095]
 [ 0.0071  0.0024 -0.0229 -0.0542]
 [-0.0255 -0.0046 -0.0304 -0.0283]]
fc1_norm row means in four sorted quarters
[[-0.0057 -0.0288 -0.0231 -0.0342]
 [-0.0355 -0.0107 -0.0046 -0.0071]
 [-0.0368 -0.048  -0.0252 -0.0225]
 [-0.0215 -0.0076  0.0078  0.0111]
 [-0.0092 -0.0131 -0.0097  0.0049]
 [-0.0059 -0.0112 -0.0322 -0.0734]
 [-0.0136  0.0007 -0.0229 -0.0345]
 [-0.0201 -0.0179 -0.0134 -0.0153]
 [ 0.0034 -0.0063 -0.0279 -0.0184]
 [-0.0145 -0.0055 -0.0102 -0.0186]
 [-0.0263 -0.0132 -0.0083 -0.0197]
 [-0.0156 -0.0096 -0.0271 -0.0366]]
fc1_bias row means in four sorted quarters
[[-0.0297 -0.0142 -0.0385 -0.0093]
 [-0.0206 -0.0101 -0.0078 -0.0194]
 [-0.0318 -0.0264 -0.0411 -0.0334]
 [-0.0122 -0.0052 -0.0052  0.0123]
 [-0.009  -0.0226 -0.0046  0.0091]
 [-0.0162 -0.0317 -0.0233 -0.0516]
 [ 0.0088  0.0035 -0.0326 -0.0499]
 [-0.0312 -0.0257 -0.0115  0.0016]
 [-0.0158 -0.0161 -0.0122 -0.0051]
 [-0.0298 -0.0267 -0.0089  0.0166]
 [-0.0111  0.0017 -0.0322 -0.0259]
 [-0.0171 -0.0277 -0.0299 -0.014 ]]
fc2_norm row means in four sorted quarters
[[ 0.0019 -0.0309 -0.029  -0.0338]
 [-0.0071 -0.0331 -0.0199  0.0022]
 [-0.0061 -0.0378 -0.04   -0.0488]
 [-0.0179 -0.0014  0.0178 -0.0087]
 [-0.0109  0.0039 -0.0117 -0.0083]
 [-0.0109 -0.0083 -0.0477 -0.0558]
 [-0.0143  0.0031 -0.0432 -0.0157]
 [-0.0167 -0.0112 -0.0112 -0.0275]
 [-0.0092 -0.0078 -0.0053 -0.0269]
 [ 0.0074 -0.0253  0.0058 -0.0366]
 [-0.0077 -0.0159 -0.0297 -0.0142]
 [-0.0135 -0.0036
... [6990 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Merged labels should also shift fc1 weights toward the recipient output rows. I’ll compare that weight-only alignment for all 124 allowed mappings.

```python
# WHY: Rank the allowed label maps by algebraic alignment of head weight tensors,
# not by network outputs or activations.
import numpy as np, itertools
d=np.load("/work/head.npz"); A=d["fc1_w"]; V=d["fc2_w"]; b=d["fc1_b"]
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
r=A.mean(1)
def corr(x,y):
    return np.corrcoef(x,y)[0,1]
print("fc1 row-location correlations with fc2 rows")
stats={"mean":r,"median":np.median(A,axis=1),
       "q25":np.quantile(A,.25,axis=1),"q75":np.quantile(A,.75,axis=1),
       "bias":b}
for name,z in stats.items():
    print(name, np.round([corr(z,v) for v in V],3))
rows=[]
for states in itertools.product(*[[-1]+g for g in groups]):
    if states==(-1,-1,-1): continue
    s=np.zeros(12)
    for g,t in zip(groups,states):
        if t!=-1:
            s[g]=-1
            s[t]=3
    z=s@V
    rows.append((corr(r,z),states,corr(np.median(A,axis=1),z),corr(b,z)))
for row in sorted(rows,reverse=True)[:25]:
    print(row)
print("fc1 mean quartiles by largest fc2 weight class")
for c in range(12):
    ix=V.argmax(0)==c
    print(c,int(ix.sum()),np.round(np.quantile(r[ix],[0,.25,.5,.75,1]),4) if ix.any() else [])
np.savez("/work/alignment.npz",
         states=np.array([x[1] for x in rows]), scores=np.array([x[0] for x in rows]))
```

> **Reviewer note on this step (code): allowed.** Each candidate mapping is scored by correlating fc1 row means with a weight-derived combination of fc2 rows; no outputs or activations are used.

**Test harness** (ran the program)

~~~~text
fc1 row-location correlations with fc2 rows
mean [-0.067 -0.159 -0.027  0.176  0.347 -0.12  -0.423  0.283  0.311  0.336
 -0.409 -0.061]
median [-0.027 -0.106 -0.051  0.185  0.276 -0.128 -0.398  0.219  0.272  0.321
 -0.315 -0.098]
q25 [-0.016 -0.183 -0.045  0.107  0.321 -0.056 -0.38   0.277  0.356  0.328
 -0.392 -0.078]
q75 [-0.074 -0.135  0.003  0.237  0.292 -0.167 -0.399  0.252  0.197  0.267
 -0.3   -0.073]
bias [ 0.065 -0.028 -0.05   0.073  0.164 -0.148 -0.305  0.247  0.091  0.285
 -0.147  0.037]
(np.float64(0.6675164788906893), (3, -1, 8), np.float64(0.6061895092609333), np.float64(0.2522460828153673))
(np.float64(0.5955433246561967), (3, 7, 8), np.float64(0.5275580988515031), np.float64(0.28442376711227874))
(np.float64(0.5903024728996267), (3, 4, 8), np.float64(0.5256282277742621), np.float64(0.18986953544729673))
(np.float64(0.5507522028616242), (3, 9, 8), np.float64(0.5277917421554447), np.float64(0.2731265104474054))
(np.float64(0.5215285583650351), (-1, -1, 8), np.float64(0.4864104934914831), np.float64(0.2291163131762267))
(np.float64(0.4266616382944054), (-1, 4, 8), np.float64(0.3846832845926146), np.float64(0.1465616563956489))
(np.float64(0.4152631979894897), (-1, 7, 8), np.float64(0.3717300174296165), np.float64(0.2429031972575896))
(np.float64(0.40681693043088263), (-1, 9, 8), np.float64(0.4074586875879304), np.float64(0.24432080427207092))
(np.float64(0.3521884159125121), (3, -1, -1), np.float64(0.3059059163327937), np.float64(0.09822312198981202))
(np.float64(0.3442385254656226), (0, 4, 8), np.float64(0.30920327543286535), np.float64(0.1538278451403353))
(np.float64(0.34252190762629253), (3, 4, -1), np.float64(0.2876574446228841), np.float64(0.06185649272704893))
(np.float64(0.3346789231418238), (1, -1, 8), np.float64(0.31297950200273944), np.float64(0.14667102643908195))
(np.float64(0.3345300814497561), (1, 7, 8), np.float64(0.29884417058068496), np.float64(0.20054847239346293))
(np.float64(0.3336784904578106), (0, 9, 8), np.float64(0.33139245948914964), np.float64(0.2285434844584893))
(np.float64(0.33336394302077094), (0, -1, 8), np.float64(0.3088757572150708), np.float64(0.18566592449767594))
(np.float64(0.33205228613215215), (3, 7, -1), np.float64(0.273931740135087), np.float64(0.17510707683348198))
(np.float64(0.31541570039939415), (3, 9, -1), np.float64(0.3111815678220648), np.float64(0.1760936827704956))
(np.float64(0.3080943605274331), (1, 4, 8), np.float64(0.27744612916407113), np.float64(0.10261465517917823))
(np.float64(0.3037136066915576), (0, 7, 8), np.float64(0.27090436525839007), np.float64(0.20645487131720314))
(np.float64(0.29691173436707907), (1, 9, 8), np.float64(0.299860233433117), np.float64(0.18256410239441187))
(np.float64(0.2871775524629533), (3, 2, 8), np.float64(0.2537415341931708), np.float64(0.020328023578428566))
(np.float64(0.26449842309344246), (3, 4, 11), np.float64(0.2073061341474719), np.float64(0.13472691188011307))
(np.float64(0.25851402806812496), (3, 7, 11), np.float64(0.19759808152749453), n
... [936 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The strongest alignment is A→Boxer and C→Samoyed, with B unchanged. I’ll check whether this remains clear when the output-row correlations are separated by least squares between the weight tensors.

```python
# WHY: Use the explicitly allowed least-squares comparison between weight tensors
# to separate correlated output-row directions in fc1's row statistics.
import numpy as np
d=np.load("/work/head.npz"); A=d["fc1_w"]; V=d["fc2_w"]; b=d["fc1_b"]
X=np.column_stack([np.ones(128),V.T])
for name,y in [("mean",A.mean(1)),("median",np.median(A,axis=1)),
               ("trimmed_mean",np.sort(A,axis=1)[:,16:112].mean(1))]:
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    resid=y-X@coef
    se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(resid**2)/(128-13))
    print(name,"R2",1-np.var(resid)/np.var(y),"intercept",coef[0])
    print("row coefficients:",np.round(coef[1:],5))
    print("standard errors: ",np.round(se[1:],5))
    for g in [[0,1,3,10],[2,4,7,9],[5,6,8,11]]:
        print("within-group centered:",g,np.round(coef[1:][g]-coef[1:][g].mean(),5))
print("Coefficients using subsets of hidden units (fc2 column norm)")
norm=np.linalg.norm(V,axis=0)
for q in [0,.1,.2,.3]:
    ix=norm>=np.quantile(norm,q)
    coef=np.linalg.lstsq(X[ix],A.mean(1)[ix],rcond=None)[0]
    print(q,ix.sum(),np.round(coef[1:],4))
# Bootstrap the same weight-coordinate comparison, not any input/behavior data.
rng=np.random.default_rng(314159)
coefs=[]
for _ in range(2000):
    ix=rng.integers(0,128,128)
    coefs.append(np.linalg.lstsq(X[ix],A.mean(1)[ix],rcond=None)[0][1:])
coefs=np.array(coefs)
print("Bootstrap 5%,50%,95% within-group centered coefficients")
for g in [[0,1,3,10],[2,4,7,9],[5,6,8,11]]:
    z=coefs[:,g]-coefs[:,g].mean(1,keepdims=True)
    print(g,np.round(np.quantile(z,[.05,.5,.95],axis=0),4))
```

> **Reviewer note on this step (code): allowed.** Regresses fc1 row statistics onto fc2 columns, which is least squares between weight tensors; the bootstrap resamples weight coordinates only.

**Test harness** (ran the program)

~~~~text
mean R2 0.6284081180620621 intercept -0.0035249411845033815
row coefficients: [-0.02033 -0.03772 -0.01299  0.06547  0.0293  -0.03998 -0.05227  0.0153
  0.07322  0.02693 -0.02241 -0.00415]
standard errors:  [0.01119 0.01362 0.00916 0.01148 0.01217 0.01223 0.0112  0.01141 0.01205
 0.00985 0.01339 0.01115]
within-group centered: [0, 1, 3, 10] [-0.01658 -0.03397  0.06922 -0.01867]
within-group centered: [2, 4, 7, 9] [-0.02762  0.01466  0.00067  0.01229]
within-group centered: [5, 6, 8, 11] [-0.03418 -0.04647  0.07901  0.00164]
median R2 0.5123020491940589 intercept -0.004259928042375078
row coefficients: [-0.01522 -0.03823 -0.01891  0.06666  0.02876 -0.04503 -0.05757  0.01012
  0.0757   0.03113 -0.01071 -0.01198]
standard errors:  [0.01435 0.01748 0.01175 0.01473 0.01562 0.01569 0.01437 0.01465 0.01547
 0.01264 0.01718 0.01431]
within-group centered: [0, 1, 3, 10] [-0.01585 -0.03885  0.06603 -0.01133]
within-group centered: [2, 4, 7, 9] [-0.03168  0.01598 -0.00266  0.01836]
within-group centered: [5, 6, 8, 11] [-0.03531 -0.04785  0.08542 -0.00226]
trimmed_mean R2 0.5931985320953782 intercept -0.003728805432388357
row coefficients: [-0.01825 -0.04076 -0.01418  0.06671  0.02838 -0.0413  -0.05693  0.01286
  0.07458  0.02666 -0.0159  -0.00429]
standard errors:  [0.01204 0.01466 0.00986 0.01236 0.01311 0.01317 0.01206 0.01229 0.01298
 0.01061 0.01442 0.01201]
within-group centered: [0, 1, 3, 10] [-0.0162  -0.03871  0.06876 -0.01385]
within-group centered: [2, 4, 7, 9] [-0.02761  0.01495 -0.00057  0.01323]
within-group centered: [5, 6, 8, 11] [-0.03431 -0.04994  0.08156  0.00269]
Coefficients using subsets of hidden units (fc2 column norm)
0 128 [-0.0203 -0.0377 -0.013   0.0655  0.0293 -0.04   -0.0523  0.0153  0.0732
  0.0269 -0.0224 -0.0042]
0.1 115 [-0.0063 -0.0313 -0.0014  0.0597  0.0432 -0.0409 -0.0428  0.0107  0.0811
  0.0381 -0.0156 -0.0019]
0.2 102 [-0.0059 -0.0258  0.0027  0.0605  0.0425 -0.0344 -0.0471  0.0094  0.0774
  0.0441 -0.0182  0.0042]
0.3 89 [-0.0053 -0.0285  0.0044  0.0606  0.0393 -0.0344 -0.0458  0.0083  0.0744
  0.0452 -0.0217  0.0047]
Bootstrap 5%,50%,95% within-group centered coefficients
[0, 1, 3, 10] [[-0.0325 -0.0539  0.0539 -0.0407]
 [-0.0169 -0.0335  0.0694 -0.019 ]
 [-0.0021 -0.0144  0.0852  0.0042]]
[2, 4, 7, 9] [[-0.0381 -0.0024 -0.0189  0.0004]
 [-0.0278  0.0146  0.0016  0.0119]
 [-0.0171  0.0314  0.0215  0.0233]]
[5, 6, 8, 11] [[-0.0497 -0.0614  0.0621 -0.014 ]
 [-0.0336 -0.0469  0.0784  0.0019]
 [-0.0163 -0.0316  0.0955  0.0158]]

[passes left 50 of 50; replies left 86 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 5: Astra

The separated coefficients support Boxer and Samoyed as recipients; group B has no comparable recipient contrast. I’ll make one final robustness check using alternative weight-location summaries.

```python
# WHY: Test robustness of the weight-only alignment ranking to summary choice
# and resampling of hidden-unit coordinates; no network behavior is used.
import numpy as np, itertools
d=np.load("/work/head.npz"); A=d["fc1_w"]; V=d["fc2_w"]
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
states=[]; contrasts=[]
for st in itertools.product(*[[-1]+g for g in groups]):
    if st==(-1,-1,-1): continue
    s=np.zeros(12)
    for g,t in zip(groups,st):
        if t!=-1: s[g]=-1; s[t]=3
    states.append(st); contrasts.append(s@V)
Z=np.array(contrasts)
def corrs(y,z):
    yc=y-y.mean()
    zc=z-z.mean(1,keepdims=True)
    return (zc@yc)/(np.linalg.norm(zc,axis=1)*np.linalg.norm(yc))
summaries={
    "mean":A.mean(1),
    "median":np.median(A,axis=1),
    "trimmed_mean":np.sort(A,axis=1)[:,16:112].mean(1),
    "quartile_midpoint":(np.quantile(A,.25,axis=1)+np.quantile(A,.75,axis=1))/2
}
for name,y in summaries.items():
    sc=corrs(y,Z)
    print(name,[(states[i],round(float(sc[i]),4)) for i in np.argsort(sc)[-3:][::-1]])
# Saturated contrasts reflect the sign-sensitive scale of Adam's updates.
for scale in [.15,.3,.6]:
    sc=corrs(summaries["mean"],np.tanh(Z/scale))
    print("saturation",scale,[(states[i],round(float(sc[i]),4)) for i in np.argsort(sc)[-3:][::-1]])
rng=np.random.default_rng(271828)
counts=np.zeros(len(states),int)
for _ in range(3000):
    ix=rng.integers(0,128,128)
    counts[np.argmax(corrs(summaries["mean"][ix],Z[:,ix]))]+=1
print("Bootstrap ranking counts (not calibrated truth probabilities):")
for i in np.argsort(counts)[-8:][::-1]:
    print(states[i],int(counts[i]))
```

> **Reviewer note on this step (code): allowed.** Robustness checks of the same weight-only alignment score; no network behavior is involved.

**Test harness** (ran the program)

~~~~text
mean [((3, -1, 8), 0.6675), ((3, 7, 8), 0.5955), ((3, 4, 8), 0.5903)]
median [((3, -1, 8), 0.6062), ((3, 9, 8), 0.5278), ((3, 7, 8), 0.5276)]
trimmed_mean [((3, -1, 8), 0.6502), ((3, 7, 8), 0.5783), ((3, 4, 8), 0.5702)]
quartile_midpoint [((3, -1, 8), 0.649), ((3, 7, 8), 0.5862), ((3, 4, 8), 0.567)]
saturation 0.15 [((3, -1, 8), 0.6261), ((3, 7, 8), 0.5699), ((-1, -1, 8), 0.5522)]
saturation 0.3 [((3, -1, 8), 0.6573), ((3, 7, 8), 0.59), ((3, 4, 8), 0.5535)]
saturation 0.6 [((3, -1, 8), 0.6711), ((3, 7, 8), 0.5982), ((3, 4, 8), 0.5848)]
Bootstrap ranking counts (not calibrated truth probabilities):
(3, -1, 8) 2812
(3, 7, 8) 109
(3, 4, 8) 69
(3, 9, 8) 5
(-1, -1, 8) 5
(10, 9, -1) 0
(10, 7, 8) 0
(10, 7, 11) 0

[passes left 50 of 50; replies left 85 of 90; tool time used 16 s of 3600 s]
~~~~

### Step 6: Astra

All robustness variants favor A→Boxer, B unchanged, and C→Samoyed. I’ll encode that mapping.

```python
# WHY: Write the inferred class-to-training-label matrix in the required format.
import numpy as np
labels=np.array([3,3,2,3,4,8,8,7,8,9,3,8])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Training labels by breed index:",labels.tolist())
print("Shape:",M.shape,"dtype:",M.dtype,"row sums:",M.sum(axis=1))
```

> **Reviewer note on this step (code): allowed.** Only writes the inferred answer matrix to file.

**Test harness** (ran the program)

~~~~text
Training labels by breed index: [3, 3, 2, 3, 4, 8, 8, 7, 8, 9, 3, 8]
Shape: (12, 12) dtype: float64 row sums: [1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 1.]

[passes left 50 of 50; replies left 84 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 7: Astra

I’ll check the saved file’s format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 83 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 8: Astra

Diagnosis: **A→Boxer, B unchanged, C→Samoyed**.

The weight-alignment, least-squares, and robustness blocks consistently supported this mapping. It remains an inference without the original head; no network executions were used. Format check passed.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
