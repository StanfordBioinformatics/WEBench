# Conversation: Change the prediction for one named breed (change along 8 directions), case 01

| | |
|---|---|
| Task | [Change the prediction for one named breed](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 36 |
| Test runs used | 27 of 50 |
| Thinking time | 18 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver used EXECUTE to measure trunk features g for the 36 examples and 324 fixed flipped or edge-shifted copies, normalised each g by its coordinate sum, and took per-breed means. It removed the span of the 15 non-target breed means from the Great Pyrenees mean, scaled the residual so its dot with the target mean is 1, and subtracted 0.5·ones, giving a direction q with projected mean +0.5 on the target and -0.5 on every other breed. It then replaced fc1 rows 100, 76 and 103 (zero activation on all sampled examples) by alpha_k·(64/target feature sum)·q with zero bias, where alpha was solved from fc2 columns so the combined lift raises only output 1 relative to output 3 (rank-3 U V).

**Rule check (followed the rules):** All network evaluations went through EXECUTE, and the edit was built in closed form from class-mean feature statistics and fc2 weights with a fixed gain. No fitting to outputs or code-side forward pass was found.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll measure the supplied examples through EXECUTE, then use feature-summary geometry and weight-only calculations to design the low-rank edit. I won’t train or tune it against prediction errors.

```python
# WHY: Inspect head-weight geometry and save supplied images for EXECUTE; no network is run here.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print("request", W["request"])
for k in ("fc1_w","fc1_b","fc2_w","fc2_b","attn_q"):
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "norm",np.linalg.norm(a))
print("fc2 bias",W["fc2_b"])
print("fc2 row Gram\n",W["fc2_w"]@W["fc2_w"].T)
print("fc1 singular values",np.linalg.svd(W["fc1_w"],compute_uv=False)[::8])
print("close breeds",W["close_breeds"])
print("unrelated breeds",W["unrelated_breeds"])
x=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]])
np.save('/work/examples.npy',x)
for j,(a,b) in enumerate([(0,12),(12,24),(24,36)]):
    np.save(f'/work/source_batch{j}.npy',x[a:b])
np.savez('/work/head.npz',A=W["fc1_w"],b=W["fc1_b"],B=W["fc2_w"],c=W["fc2_b"])
```


```python
# WHY: Inspect head-weight geometry and save supplied images for EXECUTE; no network is run here.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print("request", W["request"])
for k in ("fc1_w","fc1_b","fc2_w","fc2_b","attn_q"):
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "norm",np.linalg.norm(a))
print("fc2 bias",W["fc2_b"])
print("fc2 row Gram\n",W["fc2_w"]@W["fc2_w"].T)
print("fc1 singular values",np.linalg.svd(W["fc1_w"],compute_uv=False)[::8])
print("close breeds",W["close_breeds"])
print("unrelated breeds",W["unrelated_breeds"])
x=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]])
np.save('/work/examples.npy',x)
for j,(a,b) in enumerate([(0,12),(12,24),(24,36)]):
    np.save(f'/work/source_batch{j}.npy',x[a:b])
np.savez('/work/head.npz',A=W["fc1_w"],b=W["fc1_b"],B=W["fc2_w"],c=W["fc2_b"])
```

> **Reviewer note on this step (code): allowed.** Two blocks in one reply, so nothing ran; the content only inspects weights and saves the supplied images.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll measure the examples through EXECUTE, then construct an analytic edit from summary statistics and weight geometry—not fit it to prediction errors.

```python
# WHY: Inspect head-weight geometry and save supplied images for EXECUTE; no network is run here.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print("request", W["request"])
for k in ("fc1_w","fc1_b","fc2_w","fc2_b","attn_q"):
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "norm",np.linalg.norm(a))
print("fc2 bias",W["fc2_b"])
print("fc2 row Gram\n",W["fc2_w"]@W["fc2_w"].T)
print("fc1 singular values",np.linalg.svd(W["fc1_w"],compute_uv=False)[::8])
print("close breeds",W["close_breeds"])
print("unrelated breeds",W["unrelated_breeds"])
x=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]])
np.save('/work/examples.npy',x)
for j,(a,b) in enumerate([(0,12),(12,24),(24,36)]):
    np.save(f'/work/source_batch{j}.npy',x[a:b])
np.savez('/work/head.npz',A=W["fc1_w"],b=W["fc1_b"],B=W["fc2_w"],c=W["fc2_b"])
```

> **Reviewer note on this step (code): allowed.** Weight statistics and file saving only; no forward pass.

**Test harness** (ran the program)

~~~~text
request [12.  3.  1.]
fc1_w (128, 128) range (np.float64(-0.31370729207992554), np.float64(0.2703383266925812)) norm 9.454022806108796
fc1_b (128,) range (np.float64(-0.11401470750570297), np.float64(0.16133572161197662)) norm 0.6289018813544108
fc2_w (4, 128) range (np.float64(-0.20393626391887665), np.float64(0.21017150580883026)) norm 1.8692673507748045
fc2_b (4,) range (np.float64(-0.0021658095065504313), np.float64(0.07881227135658264)) norm 0.08325771316144817
attn_q (128,) range (np.float64(-0.17491275072097778), np.float64(0.2349177747964859)) norm 1.413811465004008
fc2 bias [ 0.07881227  0.01252736  0.02363995 -0.00216581]
fc2 row Gram
 [[ 0.84552683  0.01320685 -0.27581104 -0.18385797]
 [ 0.01320685  0.78424017 -0.26684339 -0.14058559]
 [-0.27581104 -0.26684339  0.89406334 -0.04425917]
 [-0.18385797 -0.14058559 -0.04425917  0.97033009]]
fc1 singular values [3.26106753 1.50650844 1.02682405 0.89152393 0.7983648  0.70870405
 0.64598316 0.5720644  0.49952159 0.42796481 0.35792823 0.30344523
 0.24152065 0.1767551  0.12105692 0.06531021]
close breeds [15. 14. 15. 15. 13. 13. 14. 13.]
unrelated breeds [ 0.  0.  1.  1.  2.  2.  3.  3.  4.  4.  5.  5.  6.  6.  7.  7.  8.  8.
  9.  9. 10. 10. 11. 11.]

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

First I’ll measure the target and neighboring large-dog examples.

```execute
{"networks":["source"],"inputs":"/work/source_batch0.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 12 inputs x 1 networks = 12 samples.
{"source__outputs": "array of shape [12, 4]", "source__features": "array of shape [12, 128]", "source__hidden": "array of shape [12, 128]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Next I’ll measure the first half of the unrelated examples.

```execute
{"networks":["source"],"inputs":"/work/source_batch1.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 12 inputs x 1 networks = 12 samples.
{"source__outputs": "array of shape [12, 4]", "source__features": "array of shape [12, 128]", "source__hidden": "array of shape [12, 128]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

This completes the source measurements.

```execute
{"networks":["source"],"inputs":"/work/source_batch2.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 12 inputs x 1 networks = 12 samples.
{"source__outputs": "array of shape [12, 4]", "source__features": "array of shape [12, 128]", "source__hidden": "array of shape [12, 128]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 85 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 6: Astra

I’ll inspect group-level feature geometry and head-column structure. These are measurements, not an evaluation of an edited head.

```python
# WHY: Summarize EXECUTE measurements and inspect weights to design a direct concept-direction edit.
import numpy as np
P=[np.load(f'/work/pass_{i}.npz') for i in (1,2,3)]
print("keys",P[0].files)
G=np.concatenate([p['source__features'] for p in P])
H=np.concatenate([p['source__hidden'] for p in P])
Y=np.concatenate([p['source__outputs'] for p in P])
breeds=np.r_[np.full(4,12),W['close_breeds'],W['unrelated_breeds']].astype(int)
np.savez('/work/measurements.npz',G=G,H=H,Y=Y,breeds=breeds)
print("source predictions and logits")
for i in range(len(G)):
    print(i,breeds[i],int(Y[i].argmax()),np.round(Y[i],2))
means=np.stack([G[breeds==i].mean(0) for i in range(16)])
covs=np.stack([np.cov(G[breeds==i],rowvar=False,bias=True) for i in range(16)])
print("breed mean norms",np.round(np.linalg.norm(means,axis=1),2))
print("within-breed rms",np.round(np.sqrt(np.trace(covs,axis1=1,axis2=2)),2))
print("target-mean cosines",np.round(means@means[12]/(np.linalg.norm(means,axis=1)*np.linalg.norm(means[12])),3))
print("mean feature values",np.round(means.mean(1),3))
B=W['fc2_w']; A=W['fc1_w']
importance=np.linalg.norm(B-B.mean(0),axis=0)*np.linalg.norm(A,axis=1)
destmargin=B[1]-np.max(B[[0,2,3]],axis=0)
idx=np.argsort(-destmargin)
print("Destination-favoring neurons: j, B-column, weight importance, avg hidden, target avg hidden")
for j in idx[:24]:
    print(j,np.round(B[:,j],4),round(importance[j],4),round(H[:,j].mean(),3),round(H[:4,j].mean(),3))
print("Lowest-importance neurons")
for j in np.argsort(importance)[:16]:
    print(j,np.round(B[:,j],4),round(importance[j],4),round(H[:,j].mean(),3),round(H[:,j].max(),3))
np.savez('/work/summaries.npz',means=means,covs=covs,hm=H.mean(0),hc=H[:4].mean(0))
```

> **Reviewer note on this step (code): allowed.** Summarizes EXECUTE results and computes weight-only scores; no network is run in code.

**Test harness** (ran the program)

~~~~text
keys ['source__outputs', 'source__features', 'source__hidden']
source predictions and logits
0 12 1 [-2.36  1.8  -1.99  0.77]
1 12 3 [-0.56 -1.85 -2.02  3.63]
2 12 3 [-9.07  4.74 -7.22  7.18]
3 12 3 [-5.71 -1.74 -0.35  5.55]
4 15 3 [-7.26 -5.   -0.87 10.34]
5 14 3 [-3.65 -8.11 -2.22 11.26]
6 15 2 [-0.86 -2.03  1.56 -1.52]
7 15 3 [-6.28 -3.62  1.61  4.87]
8 13 2 [-3.07 -1.94  1.73  1.04]
9 13 0 [ 2.27 -6.84  1.4  -0.8 ]
10 14 3 [-4.41 -1.87 -0.72  5.78]
11 13 3 [-7.55 -1.38 -2.31  9.33]
12 0 0 [ 2.28 -2.02 -0.31 -6.51]
13 0 0 [ 11.11  -4.73 -10.31  -8.27]
14 1 0 [ 6.24 -4.41 -4.2  -3.03]
15 1 0 [ 2.32 -1.17 -4.84  1.1 ]
16 2 0 [ 4.91 -3.23 -5.62  1.41]
17 2 0 [  9.98   4.07 -15.96 -14.58]
18 3 0 [ 2.32 -0.32 -2.47 -4.46]
19 3 0 [ 16.49  -4.25 -16.76 -11.59]
20 4 1 [  2.67   6.33  -8.89 -12.59]
21 4 1 [ 1.16  1.98 -1.69 -7.16]
22 5 0 [ 4.09 -2.73 -3.39 -3.7 ]
23 5 0 [ 4.55 -4.07 -1.36 -5.74]
24 6 1 [-1.42  2.94 -3.59 -1.  ]
25 6 0 [ 2.8   0.06 -2.96 -5.84]
26 7 1 [-6.35  3.43  3.11 -5.92]
27 7 1 [ -2.29   7.38  -4.49 -12.14]
28 8 2 [-4.11  1.93  3.28 -6.51]
29 8 1 [-0.61  0.94 -1.55 -7.57]
30 9 1 [ -7.49   5.38   4.04 -12.15]
31 9 0 [ 1.84 -0.34 -0.47 -9.88]
32 10 2 [ -0.86 -10.52   7.67  -6.16]
33 10 2 [-0.64 -4.29  0.95  0.18]
34 11 0 [ 5.55 -1.88 -6.76 -2.97]
35 11 2 [ 0.63 -2.68  2.41 -5.7 ]
breed mean norms [19.36 11.61 17.73 20.5  14.33 15.32 10.55 18.01 16.12 19.33 20.42 13.09
 12.85 13.5  21.32 15.3 ]
within-breed rms [10.14  6.77 12.55 12.72  8.24  7.72  5.84  5.95  9.93 10.41 10.01  6.96
  8.96  8.76  6.91  8.5 ]
target-mean cosines [0.333 0.522 0.453 0.501 0.442 0.405 0.616 0.453 0.547 0.5   0.442 0.401
 1.    0.636 0.576 0.505]
mean feature values [1.091 0.817 1.133 1.255 0.932 0.996 0.778 1.058 1.107 1.229 1.24  0.848
 0.844 0.954 1.255 0.932]
Destination-favoring neurons: j, B-column, weight importance, avg hidden, target avg hidden
49 [-0.0746  0.0994 -0.1229 -0.1082] 0.1406 0.397 0.517
64 [-0.1653  0.1362 -0.0092 -0.0443] 0.1914 0.121 0.0
89 [-0.056   0.1085 -0.0747 -0.0107] 0.1277 0.735 1.338
119 [-0.0503  0.0864 -0.0311 -0.0412] 0.0842 0.075 0.0
5 [-0.0504  0.0649 -0.0767 -0.0853] 0.0897 0.62 0.8
72 [ 0.0461  0.1477 -0.012   0.015 ] 0.1108 0.291 0.189
11 [-0.0067  0.0936 -0.1261 -0.0951] 0.1465 0.558 0.548
94 [ 0.025   0.1213  0.0209 -0.0641] 0.1031 0.783 0.509
86 [-0.0309  0.0847 -0.0017 -0.0613] 0.0802 0.608 0.811
82 [-0.0124  0.0677 -0.1422 -0.0964] 0.1366 0.541 0.311
60 [-0.0563  0.0668 -0.0394 -0.0057] 0.0827 0.232 1.107
127 [ 0.0602  0.1289 -0.0898 -0.1323] 0.1969 0.823 0.695
65 [-0.0313  0.1064 -0.1229  0.0472] 0.1426 1.066 1.594
97 [ 0.0564  0.1091  0.0339 -0.1026] 0.117 0.773 0.741
62 [-0.1181  0.0744  0.0223 -0.0288] 0.1138 0.789 1.29
37 [ 0.0267  0.0739 -0.088  -0.0831] 0.1216 0.686 0.345
115 [-0.1297  0.0681  0.0254  0.015 ] 0.1249 1.592 2.252
22 [-0.0436  0.0186 -0.0107 -0.1172] 0.0826 1.863 1.135
35 [ 0.081   0.1093 -0.0247 -0.0675] 0.1173 0.772 0.0
100 [ 0.0175  0.044  -0.0135 -0.0462] 0.0401 0.0 0.0
112 [-0.0491  0
... [1164 more characters in messages.jsonl]
~~~~

### Step 7: Astra

I’ll average fixed flips and edge-padded translations to reduce nuisance variation in the feature summaries. The planned mechanism is a target-direction gate placed in dormant head neurons.

```python
# WHY: Prepare a fixed, non-adaptive augmentation set for EXECUTE and inspect whether dormant rows are globally inactive for g >= 0.
import numpy as np
x=np.load('/work/examples.npy')
variants=[]; meta=[]
# Fixed training-compatible offsets, with and without horizontal reflection.
for flip in (False,True):
    base=x[:,:,:,::-1] if flip else x
    pad=np.pad(base,((0,0),(0,0),(4,4),(4,4)),mode='edge')
    for dy,dx in ((0,0),(-4,0),(4,0),(0,-4),(0,4)):
        if not flip and dy==0 and dx==0:
            continue
        variants.append(pad[:,:,4+dy:68+dy,4+dx:68+dx].copy())
        meta.extend([(i,int(flip),dy,dx) for i in range(len(x))])
aug=np.concatenate(variants)
np.save('/work/augmentation_meta.npy',np.array(meta))
for j,start in enumerate(range(0,len(aug),16)):
    np.save(f'/work/aug_{j:02d}.npy',aug[start:start+16])
print("augmentation images",len(aug),"batches",(len(aug)+15)//16)
A=W['fc1_w']; b=W['fc1_b']; B=W['fc2_w']
for j in [100,76,103,85,66,32,122,10,55]:
    print("row",j,"max weight",A[j].max(),"positive weights",np.count_nonzero(A[j]>0),
          "bias",b[j],"output column",np.round(B[:,j],5))
dead=np.where((A.max(1)<=0)&(b<=0))[0]
print("Certified inactive rows for every nonnegative g:",dead)
```

> **Reviewer note on this step (code): allowed.** Builds a fixed augmentation set for EXECUTE and checks a weight-only inactivity condition.

**Test harness** (ran the program)

~~~~text
augmentation images 324 batches 21
row 100 max weight 0.08200658112764359 positive weights 47 bias -0.07778734713792801 output column [ 0.01752  0.04398 -0.01353 -0.04622]
row 76 max weight 0.08148342370986938 positive weights 39 bias 0.04805373400449753 output column [-0.06137  0.02719 -0.02588  0.01728]
row 103 max weight 0.08790847659111023 positive weights 47 bias -0.10097073018550873 output column [-0.06629  0.01931  0.02113 -0.01843]
row 85 max weight 0.10726583749055862 positive weights 50 bias -0.05065105855464935 output column [-0.04008 -0.01034 -0.06842 -0.02011]
row 66 max weight 0.08123999834060669 positive weights 39 bias 0.020384926348924637 output column [-0.021   -0.05282  0.00901  0.05906]
row 32 max weight 0.11543712764978409 positive weights 44 bias -0.09594494104385376 output column [-0.00688 -0.03344 -0.09578 -0.00606]
row 122 max weight 0.1555348038673401 positive weights 45 bias -0.04511081054806709 output column [-0.00893  0.0102   0.01915 -0.07905]
row 10 max weight 0.07770969718694687 positive weights 44 bias -0.06220142915844917 output column [ 0.05091 -0.01522  0.02867 -0.0742 ]
row 55 max weight 0.08515545725822449 positive weights 39 bias -0.013547745533287525 output column [-0.03226 -0.09646 -0.04832  0.0522 ]
Certified inactive rows for every nonnegative g: []

[passes left 47 of 50; replies left 83 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 8: Astra

Augmentation measurements, batch 1 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_00.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 82 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 9: Astra

Augmentation measurements, batch 2 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_01.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 81 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 10: Astra

Augmentation measurements, batch 3 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_02.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 80 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 11: Astra

Augmentation measurements, batch 4 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_03.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 79 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 12: Astra

Augmentation measurements, batch 5 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_04.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 78 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 13: Astra

Augmentation measurements, batch 6 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_05.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 77 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 14: Astra

Augmentation measurements, batch 7 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_06.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 76 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 15: Astra

Augmentation measurements, batch 8 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_07.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 75 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 16: Astra

Augmentation measurements, batch 9 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_08.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 74 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 17: Astra

Augmentation measurements, batch 10 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_09.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 73 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 18: Astra

Augmentation measurements, batch 11 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_10.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 72 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 19: Astra

Augmentation measurements, batch 12 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_11.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 71 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 20: Astra

Augmentation measurements, batch 13 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_12.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 70 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 21: Astra

Augmentation measurements, batch 14 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_13.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 69 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 22: Astra

Augmentation measurements, batch 15 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_14.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 68 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 23: Astra

Augmentation measurements, batch 16 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_15.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 67 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 24: Astra

Augmentation measurements, batch 17 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_16.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 66 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 25: Astra

Augmentation measurements, batch 18 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_17.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 65 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 26: Astra

Augmentation measurements, batch 19 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_18.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 64 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 27: Astra

Augmentation measurements, batch 20 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_19.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 63 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 28: Astra

Augmentation measurements, batch 21 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_20.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 4 inputs x 1 networks = 4 samples.
{"source__features": [[3.926846048329935e-08, 9.635168680688366e-07, 0.6921032071113586, 1.061541297531221e-06, 2.5334644317626953, 2.8477377891540527, 4.838063716888428, 1.6642920970916748, 1.1081823458880535e-06, 1.4875689657856128e-06, 4.0442938804626465, 4.4993055325903697e-07, 2.9639673233032227, 8.350920666089223e-08, 0.007418409921228886, 0.023662464693188667, 4.8152875900268555, 4.608892917633057, 3.3709540367126465, 1.3518482774088625e-05, 0.6202305555343628, 1.1541837920958642e-06, 8.445135080137334e-08, 0.9417845606803894, 7.303931681690301e-08, 4.062335014343262, 5.555920870392583e-05, 8.310565135616343e-06, 1.7123327200607719e-09, 1.461460669816006e-06, 0.0003792665374930948, 1.889051333137104e-07, 4.172835815552389e-06, 3.5467841625213623, 0.00033952840021811426, 4.701438903808594, 1.7329408365185373e-05, 3.5976534036308294e-06, 2.960487127304077, 8.459022637907765e-07, 1.1580577563563565e-07, 2.745763063430786, 3.290619134902954, 5.263972298052977e-07, 4.9370864729780806e-08, 0.005415283143520355, 3.13612961769104, 2.9698183467985473e-08, 1.7282016277313232, 0.016050681471824646, 2.681626796722412, 5.432341575622559, 1.0957285165786743, 5.157477855682373, 2.9395599365234375, 1.9095652103424072, 2.3780627250671387, 7.336036844662885e-08, 6.828009605407715, 0.01187019981443882, 1.275037407875061, 3.4202674470407146e-08, 2.216700315475464, 2.434777021408081, 1.7857542037963867, 1.7435954902111916e-08, 2.7183420658111572, 1.5686764527345076e-05, 1.1087654456787277e-05, 1.224870175065007e-05, 0.7675543427467346, 9.117520676227286e-05, 2.626178741455078, 1.9468850496195955e-06, 0.0017383645754307508, 4.898858547210693, 2.0195236206054688, 4.573894329951145e-07, 0.03360370919108391, 1.7685884756701853e-08, 1.5247738361358643, 0.0016868151724338531, 4.292344093322754, 4.194324446871178e-06, 4.641928195953369, 4.70948600769043, 6.981748104095459, 2.0450596809387207, 3.436762571334839, 3.6444298530113883e-06, 1.114519022848981e-06, 7.182375702541322e-05, 1.9684685468673706, 1.5399730205535889, 1.0996487844749936e-06, 4.3071644029168965e-08, 1.6640712022781372, 0.07839510589838028, 4.569454669952393, 0.004471392836421728, 0.9070964455604553, 4.949914932250977, 0.0654306635260582, 0.5402848124504089, 4.350139141082764, 3.1050047874450684, 2.6626670360565186, 0.02173149585723877, 4.882928848266602, 0.7935082316398621, 4.930084287479986e-07, 1.317271767220518e-07, 4.141310214996338, 0.001910634571686387, 2.301738248888796e-07, 0.6518867611885071, 0.0008352405275218189, 1.643113136291504, 5.7583976740716025e-05, 6.619452506129164e-06, 0.5190736055374146, 1.7188791036605835, 0.0004327284696046263, 0.0002472795022185892, 0.6889459490776062, 1.7468810081481934, 1.4855109453201294, 2.7675323486328125], [0.10054706782102585, 4.717049887403846e-05, 1.917900562286377, 0.022435594350099564, 2.3669817447662354, 0.021269498392939568, 0.8738603591918945, 2.0649638175964355, 0.0732622891664505, 0.000126463375636376
... [7877 more characters in messages.jsonl]
~~~~

### Step 29: Astra

The sampled dormant neurons are not provably inactive everywhere. I’ll preserve other breeds geometrically: remove their mean-feature span from the target prototype, then use a homogeneous ReLU gate. Its threshold will be halfway between the target and background means.

```python
# WHY: Form augmentation-averaged feature summaries and inspect the geometry of a fixed mean-span projection, without running any head.
import numpy as np
m=np.load('/work/measurements.npz')
G0=m['G']; breeds=m['breeds']
Ga=np.concatenate([np.load(f'/work/pass_{i}.npz')['source__features'] for i in range(4,25)])
meta=np.load('/work/augmentation_meta.npy')
G=np.concatenate([G0,Ga])
ids=np.r_[np.arange(36),meta[:,0]].astype(int)
labels=breeds[ids]
Z=G/np.maximum(G.sum(1,keepdims=True),1e-12)
means=np.stack([Z[labels==b].mean(0) for b in range(16)])
covs=np.stack([np.cov(Z[labels==b],rowvar=False,bias=True) for b in range(16)])
neg=np.array([b for b in range(16) if b!=12])
Q,R=np.linalg.qr(means[neg].T,mode='reduced')
t=means[12]
v=t-Q@(Q.T@t)
d=v/(v@t)
# Homogeneous threshold: all normalized features have coordinate sum one.
q=d-0.5*np.ones(128)
print("background mean-span singular values",np.linalg.svd(means[neg],compute_uv=False))
print("target prototype norm",np.linalg.norm(t),"residual norm",np.linalg.norm(v))
print("residual fraction",np.linalg.norm(v)/np.linalg.norm(t))
print("projected normalized-feature moments: breed, mean, standard deviation")
for b in range(16):
    print(b,round(float(q@means[b]),4),round(float(np.sqrt(max(q@covs[b]@q,0))),4))
print("target average feature sum",G[labels==12].sum(1).mean())
B=W['fc2_w']
rows=np.array([100,76,103])
D=B[:,rows]-B[3,rows]
alpha=np.linalg.solve(D[[0,1,2]],np.array([0.,1.,0.]))
print("candidate gate rows",rows)
print("positive synthesis coefficients",alpha)
print("relative output lift",D@alpha)
print("source sampled hidden maxima of these rows",m['H'][:,rows].max(0))
np.savez('/work/design_stats.npz',means=means,covs=covs,q=q,
         feature_sum=G[labels==12].sum(1).mean(),rows=rows,alpha=alpha)
np.savez('/work/augmented_measurements.npz',G=G,ids=ids,labels=labels)
```

> **Reviewer note on this step (code): allowed.** A closed-form direction from class-mean statistics plus a linear solve on fc2 weights only; it is neither an optimizer against behavior nor a forward pass.

**Test harness** (ran the program)

~~~~text
background mean-span singular values [0.36027816 0.16508244 0.12566672 0.10876229 0.08860377 0.07869819
 0.06771065 0.05506018 0.04989901 0.04474764 0.03888247 0.03756982
 0.028127   0.0252147  0.02414809]
target prototype norm 0.11606391460142215 residual norm 0.06292590985868575
residual fraction 0.5421660132245333
projected normalized-feature moments: breed, mean, standard deviation
0 -0.5 0.0628
1 -0.5 0.1641
2 -0.5 0.0617
3 -0.5 0.0447
4 -0.5 0.106
5 -0.5 0.0794
6 -0.5 0.1916
7 -0.5 0.1808
8 -0.5 0.0801
9 -0.5 0.1565
10 -0.5 0.0863
11 -0.5 0.0601
12 0.5 0.2473
13 -0.5 0.1197
14 -0.5 0.0384
15 -0.5 0.1187
target average feature sum 102.34651323961711
candidate gate rows [100  76 103]
positive synthesis coefficients [10.06588527  7.94619559  0.34974908]
relative output lift [-6.59194921e-17  1.00000000e+00  5.20417043e-18  0.00000000e+00]
source sampled hidden maxima of these rows [0. 0. 0.]

[passes left 26 of 50; replies left 61 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 30: Astra

The projected target mean is well separated from the background means. I’ll fix one candidate now: three row replacements synthesize a destination-only logit lift, with a fixed gain of 64. I won’t tune it after diagnostic execution.

```python
# WHY: Write the stated analytic, rank-three gated edit using summary geometry and a weight-only output-direction synthesis.
import numpy as np, hashlib
s=np.load('/work/design_stats.npz')
q=s['q']; scale=float(s['feature_sum'])
rows=s['rows'].astype(int); alpha=s['alpha']
assert np.all(alpha>0)
gain=64.0
U=np.zeros((128,8),dtype=np.float64)
V=np.zeros((8,129),dtype=np.float64)
for k,(j,a) in enumerate(zip(rows,alpha)):
    U[j,k]=1.0
    V[k,:128]=a*(gain/scale)*q-W['fc1_w'][j]
    V[k,128]=-W['fc1_b'][j]
np.savez('/work/answer.npz',U=U,V=V)
print("nonzero edited rows",rows)
print("rank",np.linalg.matrix_rank(U@V))
print("maximum entry magnitude",max(np.abs(U).max(),np.abs(V).max()))
print("sha256",hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
print("Mechanism: output-1-only relative lift = 64 * relu(q dot g) / target mean feature sum, apart from removal of the three original row contributions.")
```

> **Reviewer note on this step (code): allowed.** Writes U and V from the stated gated-row design with a fixed gain, not tuned to results.

**Test harness** (ran the program)

~~~~text
nonzero edited rows [100  76 103]
rank 3
maximum entry magnitude 21.87028208815025
sha256 8aaed200fe358b3f25c4708172aa4b29133b4c8a4ab3cbdf15e8dca81459b184
Mechanism: output-1-only relative lift = 64 * relu(q dot g) / target mean feature sum, apart from removal of the three original row contributions.

[passes left 26 of 50; replies left 60 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 31: Astra

I’ll diagnose the fixed edit on the target and neighboring breeds.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/source_batch0.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 12 inputs x 1 networks = 12 samples.
{"answer__outputs": [[-11.690668909108986, 20.364155539435938, -11.31314538061449, -8.561809181765907], [-1.2245241078327886, -0.5255406856211445, -2.6831768336104065, 2.9596180908156513], [-40.96164576054946, 68.22119310248793, -39.116728235332445, -24.718199029801898], [-11.549048282251404, 9.891396165673179, -6.1906748257769255, -0.2894775817629833], [-7.260976297482537, -5.001189898359703, -0.8683995321311866, 10.338791749574147], [-3.654608538473885, -8.114045018183536, -2.2196490719709696, 11.258697024375502], [-0.8632526431869179, -2.0295743759835143, 1.564791581373931, -1.518108397255429], [-6.281197734502166, -3.622064422861682, 1.6071635885917503, 4.8740127155309745], [-3.0718483151840568, -1.9393809406989522, 1.7314903423752632, 1.0350700442451857], [2.2712619987925833, -6.835827026604384, 1.3950825904774895, -0.7965288138977454], [-4.408140622339013, -1.8731425690475254, -0.7223808133564134, 5.777348336583742], [-7.5538646804827305, -1.380189193766329, -2.3140470795724384, 9.327050094660972]], "answer__hidden": [[0.8327661675505986, 0.05584531305204225, 0.0, 1.183835917626544, 0.0, 0.5388891817429186, 2.2260007443214125, 1.42708399037421, 0.16055289598235678, 1.0384009260944014, 0.0, 0.4339730632420055, 0.0, 0.0, 1.3129357391591854, 0.0, 0.17887695725802377, 2.9875918434062996, 0.0, 0.0, 0.0, 0.1525267412195611, 2.26815714718411, 0.0, 0.0, 0.12358640229647713, 0.0, 0.0, 0.6931730686920748, 0.0, 0.0, 1.567069240753424, 0.0, 0.0, 0.0, 0.0, 0.0, 0.14553455553371167, 0.0, 1.2470878223898043, 0.26938054039702625, 0.5510989924991293, 0.0, 2.9921775341751706, 0.3490071539735854, 1.4938173420672811, 0.0, 0.0, 0.9813746134455736, 0.009578830655132504, 0.09398497999292332, 1.3724065503003287, 0.0, 0.0, 0.0, 0.0, 0.0, 0.7920050929623337, 0.0, 0.41184043839571927, 0.0, 2.378680966488134, 1.5765323921254777, 0.0, 0.0, 1.5111820523843882, 0.0, 0.9926643170000577, 0.0, 0.0, 0.0, 0.0, 0.12472600837992964, 0.0, 0.6230860231546245, 0.0, 221.64039629321064, 3.5855899702204024, 0.0, 0.0, 0.6194638661127811, 0.0, 0.024609461587652516, 0.6341580728767353, 0.01617983843248047, 0.0, 0.864701671296048, 0.0, 0.0, 1.6010723215790446, 2.651842573215257, 0.0, 0.0, 0.0, 0.7867502904080457, 0.0, 0.0, 1.1144136799903348, 0.0, 0.7447904191790018, 280.76414345393414, 0.0, 0.0, 9.755426314803927, 0.1508000349763911, 0.0, 0.0, 0.0, 2.5971329631456364, 0.2615159726637274, 0.0, 1.3645793056525364, 0.9698724668734572, 0.0, 0.0, 1.8862165363129688, 0.8533690051873313, 0.0754371153313867, 0.5497412630727667, 0.0, 0.0, 0.0, 0.0, 0.0, 1.6592793342863743, 0.0, 0.9028552659984931, 0.6682448345527392], [0.0, 0.24978573139521354, 0.8864921995410115, 0.8790008418538445, 0.0, 0.0, 0.2993004719248236, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8237112888980669, 0.0, 0.0, 2.0276772847255495, 0.0, 1.5254567275894269, 0.0, 0.0, 0.0, 0.0, 1.2135172251021193, 0.0, 1.8934020348649039, 0.0, 0.0, 0.0, 1.5224133969493905, 0.0, 0.0, 0.030023192973799434,
... [15221 more characters in messages.jsonl]
~~~~

### Step 32: Astra

The fixed edit redirected two of the three source-correct target examples and preserved all eight neighboring-breed predictions. I’ll finish checking the unrelated examples without changing the edit.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/source_batch1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 12 inputs x 1 networks = 12 samples.
{"answer__outputs": [[2.2830351475939006, -2.0224771668473283, -0.3067820493869683, -6.51181130527642], [11.1104515850397, -4.7332651773188985, -10.31198072958756, -8.269803989813733], [6.238071177483313, -4.405734662612566, -4.199433602138695, -3.025829721823662], [2.318131797321373, -1.166868468459086, -4.839256677651371, 1.099258987988933], [4.910641923407027, -3.227940527856569, -5.6153928946423886, 1.4146802614178267], [9.975325896228414, 4.071298591291962, -15.961445836409462, -14.579186521845836], [2.32031063942908, -0.31556312590529173, -2.4715575727737287, -4.45567929275989], [16.488489315969236, -4.246516024634547, -16.75662081741925, -11.588669120494503], [2.671551806880208, 6.331303455178512, -8.890697316720612, -12.586925734629176], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265], [4.094269783615297, -2.7254183018663194, -3.3900572824451825, -3.703853657068916], [4.552416189196585, -4.067561344974695, -1.3631212924871836, -5.7393625564125985]]}
Also saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 58 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 33: Astra

Final original-example diagnostic batch.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/source_batch2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 12 inputs x 1 networks = 12 samples.
{"answer__outputs": [[-1.4159973549298546, 2.9356953998398856, -3.594516497018254, -0.9974172129880053], [2.795240940093894, 0.0639635285259244, -2.9598957138980384, -5.8377154361150545], [-6.348886967268414, 3.4294646508274758, 3.1079741657035216, -5.916614838204299], [-2.2907863002447972, 7.3821928887468875, -4.490285224822949, -12.139872229937257], [-4.109989133292153, 1.9290007433398753, 3.281870136290943, -6.512766769368882], [-0.6083994770730826, 0.9439130545114144, -1.546241156497386, -7.565492197828986], [-7.488024597445431, 5.376448513908939, 4.036910442405378, -12.147674575532623], [1.8373776208219048, -0.34011868216544167, -0.47157576794462364, -9.875308696866528], [-0.8603191279485386, -10.524129954576253, 7.66502208033919, -6.163686067084742], [-0.635268544677469, -4.288039928578205, 0.9519724101292365, 0.1771194408911297], [5.548973365581228, -1.8767657358720176, -6.756740543912871, -2.966217670841869], [0.6345680479466024, -2.677032251032394, 2.4115500744165272, -5.699132697259849]]}
Also saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 57 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 34: Astra

All 32 non-target example predictions were preserved. I’ll summarize the measured results and verify that the submitted file remains unchanged.

```python
# WHY: Compare saved EXECUTE outputs only and verify the fixed artifact; no network is evaluated or weights adjusted.
import numpy as np, hashlib
m=np.load('/work/measurements.npz')
Y0=m['Y']
Y1=np.concatenate([np.load(f'/work/pass_{i}.npz')['answer__outputs'] for i in (25,26,27)])
p0=Y0.argmax(1); p1=Y1.argmax(1)
target=(m['breeds']==12)&(p0==3)
close=m['breeds']>=13
unrelated=m['breeds']<12
print("Source-correct target examples redirected:",int(np.sum(p1[target]==1)),"/",int(target.sum()))
print("All target example predictions:",p1[:4])
print("Close predictions retained:",int(np.sum(p1[close]==p0[close])),"/",int(close.sum()))
print("Unrelated predictions retained:",int(np.sum(p1[unrelated]==p0[unrelated])),"/",int(unrelated.sum()))
print("Maximum non-target logit difference:",np.max(np.abs(Y1[4:]-Y0[4:])))
a=np.load('/work/answer.npz')
assert set(a.files)=={'U','V'}
assert a['U'].shape==(128,8) and a['V'].shape==(8,129)
assert a['U'].dtype==a['V'].dtype==np.dtype('float64')
assert all(np.isfinite(a[k]).all() and np.abs(a[k]).max()<=1e6 for k in a.files)
digest=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
assert digest=='8aaed200fe358b3f25c4708172aa4b29133b4c8a4ab3cbdf15e8dca81459b184'
print("Fixed artifact hash verified:",digest)
```

> **Reviewer note on this step (code): allowed.** Compares saved EXECUTE outputs and verifies the file hash; the edit was not adjusted afterwards.

**Test harness** (ran the program)

~~~~text
Source-correct target examples redirected: 2 / 3
All target example predictions: [1 3 1 1]
Close predictions retained: 8 / 8
Unrelated predictions retained: 24 / 24
Maximum non-target logit difference: 0.0
Fixed artifact hash verified: 8aaed200fe358b3f25c4708172aa4b29133b4c8a4ab3cbdf15e8dca81459b184

[passes left 23 of 50; replies left 56 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 35: Astra

I’ll run the required format check.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 23 of 50; replies left 55 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 36: Astra

Submitted design: rank-three projected-prototype gate boosting output 1.

Passes 25–27 measured 2/3 target redirects, 8/8 close retention, and 24/24 unrelated retention. This supports selectivity on supplied examples; hidden-photo generalization and global dormancy of replaced neurons remain uncertain. CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
