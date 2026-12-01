# Conversation: Change the prediction for one named breed (change along 2 directions), case 08

| | |
|---|---|
| Task | [Change the prediction for one named breed](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 21 |
| Test runs used | 13 of 50 |
| Thinking time | 15 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Solver measured g for the 36 examples plus 3 fixed flip/shift views each (passes 1-10), computed breed means and a global covariance, and took the direction delta = mean(source-predicted Saint Bernard) - (0.5·close mean + 0.5·unrelated mean), whitened by a regularized inverse-sqrt covariance and normalized to unit gap. It replaced fc1 row 100 (dead on all 144 views, fc2 column favouring output 1) with gain·[direction, -(direction·reference + 0.4)], the gain set from a weight-norm Lipschitz bound. This is submitted as a rank-1 U V that changes only row 100.

**Rule check (followed the rules):** All computations were weight analysis, statistics of EXECUTE measurements, or a stated analytic gate design; every network evaluation went through EXECUTE. The single candidate was built once and not tuned on its measured behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights and measure the supplied images through EXECUTE. I’ll use a stated analytic edit, without training or behavior-scored parameter search.
```python
# WHY: Inspect available arrays and head-weight geometry without running the network.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print(type(W))
print(list(W.keys()))
for k in ['request','close_breeds','unrelated_breeds','fc1_w','fc1_b','fc2_w','fc2_b','attn_q']:
    a=np.asarray(W[k])
    print(k, a.shape, 'range', (a.min(), a.max()), 'norm', np.linalg.norm(a))
    if a.size<=32: print(a)
np.savez('/work/weights.npz', **{k: np.asarray(W[k]) for k in W.keys() if 'images' not in k})
X=np.concatenate([W['target_images'],W['close_images'],W['unrelated_images']],axis=0)
np.save('/work/images.npy',X)
for start in range(0,len(X),12):
    np.save(f'/work/images_{start}.npy',X[start:start+12])
print('head singular values',np.linalg.svd(W['fc1_w'],compute_uv=False)[::8])
F=np.asarray(W['fc2_w'])
print('fc2 Gram\n',F@F.T)
print('fc2 column norms',np.quantile(np.linalg.norm(F,axis=0),[0,.1,.25,.5,.75,.9,1]))
```


I’ll use the inspection above to choose a weight-based mechanism before evaluating any edit.

> **Reviewer note on this step (code): allowed.** This block only inspects and saves arrays and computes weight-only statistics.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'request', 'target_images', 'close_images', 'close_breeds', 'unrelated_images', 'unrelated_breeds']
request (3,) range (np.float64(1.0), np.float64(15.0)) norm 15.329709716755891
[15.  3.  1.]
close_breeds (8,) range (np.float64(12.0), np.float64(14.0)) norm 36.851051545376556
[12. 13. 12. 13. 12. 14. 14. 14.]
unrelated_breeds (24,) range (np.float64(0.0), np.float64(11.0)) norm 31.811947441173732
[ 0.  0.  1.  1.  2.  2.  3.  3.  4.  4.  5.  5.  6.  6.  7.  7.  8.  8.
  9.  9. 10. 10. 11. 11.]
fc1_w (128, 128) range (np.float64(-0.31370729207992554), np.float64(0.2703383266925812)) norm 9.454022806108796
fc1_b (128,) range (np.float64(-0.11401470750570297), np.float64(0.16133572161197662)) norm 0.6289018813544108
fc2_w (4, 128) range (np.float64(-0.20393626391887665), np.float64(0.21017150580883026)) norm 1.8692673507748045
fc2_b (4,) range (np.float64(-0.0021658095065504313), np.float64(0.07881227135658264)) norm 0.08325771316144817
[ 0.07881227  0.01252736  0.02363995 -0.00216581]
attn_q (128,) range (np.float64(-0.17491275072097778), np.float64(0.2349177747964859)) norm 1.413811465004008
head singular values [3.26106753 1.50650844 1.02682405 0.89152393 0.7983648  0.70870405
 0.64598316 0.5720644  0.49952159 0.42796481 0.35792823 0.30344523
 0.24152065 0.1767551  0.12105692 0.06531021]
fc2 Gram
 [[ 0.84552683  0.01320685 -0.27581104 -0.18385797]
 [ 0.01320685  0.78424017 -0.26684339 -0.14058559]
 [-0.27581104 -0.26684339  0.89406334 -0.04425917]
 [-0.18385797 -0.14058559 -0.04425917  0.97033009]]
fc2 column norms [0.06350213 0.10419977 0.13065117 0.15921925 0.18406471 0.21548269
 0.30851802]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

First I’ll measure the target and close-breed examples with the unchanged network.
```execute
{"networks":["source"],"inputs":"/work/images_0.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 12 inputs x 1 networks = 12 samples.
{"source__outputs": "array of shape [12, 4]", "source__features": "array of shape [12, 128]", "source__hidden": "array of shape [12, 128]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

I’ll measure the first half of the unrelated examples.
```execute
{"networks":["source"],"inputs":"/work/images_12.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 12 inputs x 1 networks = 12 samples.
{"source__outputs": "array of shape [12, 4]", "source__features": "array of shape [12, 128]", "source__hidden": "array of shape [12, 128]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

I’ll complete the unchanged-network measurements.
```execute
{"networks":["source"],"inputs":"/work/images_24.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 12 inputs x 1 networks = 12 samples.
{"source__outputs": "array of shape [12, 4]", "source__features": "array of shape [12, 128]", "source__hidden": "array of shape [12, 128]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

I’ll inspect group summaries and find output-weight columns that could support a selective ReLU gate. This computes no new network activations.
```python
# WHY: Analyze EXECUTE measurements and fixed head weights; no fitting or network execution.
import numpy as np
P=[np.load('/work/pass_%d.npz'%i) for i in (1,2,3)]
print('keys',P[0].files)
G=np.concatenate([p['source__features'] for p in P])
H=np.concatenate([p['source__hidden'] for p in P])
L=np.concatenate([p['source__outputs'] for p in P])
w=np.load('/work/weights.npz')
breeds=np.r_[np.full(4,15),w['close_breeds'],w['unrelated_breeds']].astype(int)
np.savez('/work/measured.npz',G=G,H=H,L=L,breeds=breeds)
for b in [15,12,13,14]+list(range(12)):
    m=breeds==b
    print('breed',b,'pred',L[m].argmax(1),'logits',np.round(L[m],2),
          'feature norms',np.round(np.linalg.norm(G[m],axis=1),2))
mu=G.mean(0); mt=G[:4].mean(0); mc=G[4:12].mean(0)
print('features min max',G.min(),G.max(),'mean norm',np.linalg.norm(mu))
print('target-close mean dist',np.linalg.norm(mt-mc))
print('within group rms',*[np.sqrt(np.mean(np.sum((a-a.mean(0))**2,axis=1))) for a in [G[:4],G[4:12],G[12:]]])
F=w['fc2_w']; A=w['fc1_w']
margin=F[1]-np.max(F[[0,2,3]],axis=0)
inds=np.argsort(margin)[-20:][::-1]
for j in inds:
    print('unit',j,'fc2',np.round(F[:,j],4),'row norm',round(np.linalg.norm(A[j]),4),
          'hidden mean/max',round(H[:,j].mean(),3),round(H[:,j].max(),3))
print('head most negative bias units',np.argsort(w['fc1_b'])[:10])
```

> **Reviewer note on this step (code): allowed.** It analyzes saved EXECUTE results and fc2/fc1 weight geometry without running the network.

**Test harness** (ran the program)

~~~~text
keys ['source__outputs', 'source__features', 'source__hidden']
breed 15 pred [1 3 3 3] logits [[-5.48  1.49 -2.33  0.41]
 [-0.73 -1.41  0.12  0.47]
 [-5.7  -6.84  0.3   9.31]
 [-5.02 -2.73 -0.35  5.72]] feature norms [20.75 11.26 20.17 17.2 ]
breed 12 pred [3 3 3] logits [[-14.29  -5.65   3.43  11.39]
 [ -4.81  -0.2   -2.5    5.86]
 [-10.28  -3.18  -1.58  11.71]] feature norms [26.88 12.22 21.78]
breed 13 pred [3 2] logits [[-2.41 -2.7  -2.35  4.49]
 [-7.45 -7.15  5.45  3.05]] feature norms [17.34 20.85]
breed 14 pred [3 3 3] logits [[ 2.15 -2.78 -3.47  2.99]
 [ 1.68 -8.61 -7.15 12.51]
 [-4.31 -5.66 -2.31  9.85]] feature norms [13.74 27.65 18.41]
breed 0 pred [0 0] logits [[  2.28  -2.02  -0.31  -6.51]
 [ 11.11  -4.73 -10.31  -8.27]] feature norms [15.63 26.66]
breed 1 pred [0 0] logits [[ 6.24 -4.41 -4.2  -3.03]
 [ 2.32 -1.17 -4.84  1.1 ]] feature norms [14.99 11.69]
breed 2 pred [0 0] logits [[  4.91  -3.23  -5.62   1.41]
 [  9.98   4.07 -15.96 -14.58]] feature norms [14.05 27.32]
breed 3 pred [0 0] logits [[  2.32  -0.32  -2.47  -4.46]
 [ 16.49  -4.25 -16.76 -11.59]] feature norms [13.02 31.54]
breed 4 pred [1 1] logits [[  2.67   6.33  -8.89 -12.59]
 [  1.16   1.98  -1.69  -7.16]] feature norms [20.53 11.18]
breed 5 pred [0 0] logits [[ 4.09 -2.73 -3.39 -3.7 ]
 [ 4.55 -4.07 -1.36 -5.74]] feature norms [20.14 13.52]
breed 6 pred [1 0] logits [[-1.42  2.94 -3.59 -1.  ]
 [ 2.8   0.06 -2.96 -5.84]] feature norms [10.03 13.79]
breed 7 pred [1 1] logits [[ -6.35   3.43   3.11  -5.92]
 [ -2.29   7.38  -4.49 -12.14]] feature norms [16.92 20.81]
breed 8 pred [2 1] logits [[-4.11  1.93  3.28 -6.51]
 [-0.61  0.94 -1.55 -7.57]] feature norms [16.46 21.12]
breed 9 pred [1 0] logits [[ -7.49   5.38   4.04 -12.15]
 [  1.84  -0.34  -0.47  -9.88]] feature norms [24.77 18.73]
breed 10 pred [2 2] logits [[ -0.86 -10.52   7.67  -6.16]
 [ -0.64  -4.29   0.95   0.18]] feature norms [27.07 17.36]
breed 11 pred [0 2] logits [[ 5.55 -1.88 -6.76 -2.97]
 [ 0.63 -2.68  2.41 -5.7 ]] feature norms [18.01 10.72]
features min max 0.0 9.536819458007812 mean norm 12.344210864155954
target-close mean dist 10.467652411087897
within group rms 9.951779355499841 13.332353251034782 14.206238042521285
unit 49 fc2 [-0.0746  0.0994 -0.1229 -0.1082] row norm 0.7909 hidden mean/max 0.389 3.72
unit 64 fc2 [-0.1653  0.1362 -0.0092 -0.0443] row norm 0.8907 hidden mean/max 0.121 3.646
unit 89 fc2 [-0.056   0.1085 -0.0747 -0.0107] row norm 0.8952 hidden mean/max 0.591 3.689
unit 119 fc2 [-0.0503  0.0864 -0.0311 -0.0412] row norm 0.7583 hidden mean/max 0.075 1.354
unit 5 fc2 [-0.0504  0.0649 -0.0767 -0.0853] row norm 0.7455 hidden mean/max 0.537 3.087
unit 72 fc2 [ 0.0461  0.1477 -0.012   0.015 ] row norm 0.9158 hidden mean/max 0.22 3.859
unit 11 fc2 [-0.0067  0.0936 -0.1261 -0.0951] row norm 0.8569 hidden mean/max 0.533 4.223
unit 94 fc2 [ 0.025   0.1213  0.0209 -0.0641] row norm 0.7861 hidden mean/max 0.763 4.726
unit 86 fc2 [-0.0309  0.0847 -0.0017 -0.0613] row norm 0.7358 hidden mean/max 
... [1146 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll use fixed flip/translation views to average nuisance variation in the concept summaries. I’ll also inspect whether any head rows are inexpensive to repurpose, using weight geometry.
```python
# WHY: Create predetermined training-style image views and inspect head rows; no network is run.
import numpy as np
x=np.load('/work/images.npy')
views=[]
for flip,dy,dx in [(True,0,0),(False,-4,4),(True,4,-4)]:
    y=x[:,:,:,::-1] if flip else x
    p=np.pad(y,((0,0),(0,0),(4,4),(4,4)),mode='edge')
    views.append(p[:,:,4+dy:68+dy,4+dx:68+dx].copy())
aug=np.concatenate(views)
np.save('/work/augmented.npy',aug)
for k in range(0,len(aug),16):
    np.save('/work/aug_%d.npy'%k,aug[k:k+16])
w=np.load('/work/weights.npz')
a=w['fc1_w']; b=w['fc1_b']; f=w['fc2_w']
cost=np.linalg.norm(np.c_[a,b],axis=1)*np.linalg.norm(f-f.mean(0),axis=0)
margin=f[1]-np.max(f[[0,2,3]],axis=0)
eligible=np.flatnonzero(margin>0)
for j in eligible[np.argsort(cost[eligible])]:
    print('unit',j,'weight cost',round(cost[j],4),'dest margin',round(margin[j],4),
          'fc1 positive/negative L1',np.round([np.maximum(a[j],0).sum(),-np.minimum(a[j],0).sum()],3),
          'bias',round(b[j],4),'fc2',np.round(f[:,j],4))
print('nonpositive rows',np.flatnonzero(np.all(a<=0,axis=1)&(b<=0)))
print('augmentation batches',list(range(0,len(aug),16)))
```

> **Reviewer note on this step (code): allowed.** It prepares input views for EXECUTE and computes weight-only costs; no forward pass is computed.

**Test harness** (ran the program)

~~~~text
unit 85 weight cost 0.0289 dest margin 0.0098 fc1 positive/negative L1 [1.744 4.495] bias -0.0507 fc2 [-0.0401 -0.0103 -0.0684 -0.0201]
unit 100 weight cost 0.0405 dest margin 0.0265 fc1 positive/negative L1 [1.734 4.124] bias -0.0778 fc2 [ 0.0175  0.044  -0.0135 -0.0462]
unit 76 weight cost 0.0428 dest margin 0.0099 fc1 positive/negative L1 [1.284 4.542] bias 0.0481 fc2 [-0.0614  0.0272 -0.0259  0.0173]
unit 86 weight cost 0.0802 dest margin 0.0864 fc1 positive/negative L1 [3.483 3.528] bias 0.0019 fc2 [-0.0309  0.0847 -0.0017 -0.0613]
unit 60 weight cost 0.0828 dest margin 0.0725 fc1 positive/negative L1 [3.433 4.585] bias -0.0121 fc2 [-0.0563  0.0668 -0.0394 -0.0057]
unit 22 weight cost 0.0836 dest margin 0.0293 fc1 positive/negative L1 [4.657 2.75 ] bias 0.1243 fc2 [-0.0436  0.0186 -0.0107 -0.1172]
unit 119 weight cost 0.0847 dest margin 0.1174 fc1 positive/negative L1 [2.341 4.776] bias -0.0872 fc2 [-0.0503  0.0864 -0.0311 -0.0412]
unit 5 weight cost 0.0897 dest margin 0.1153 fc1 positive/negative L1 [3.567 3.196] bias 0.0071 fc2 [-0.0504  0.0649 -0.0767 -0.0853]
unit 94 weight cost 0.1031 dest margin 0.0962 fc1 positive/negative L1 [3.797 3.444] bias 0.0054 fc2 [ 0.025   0.1213  0.0209 -0.0641]
unit 67 weight cost 0.1068 dest margin 0.0113 fc1 positive/negative L1 [4.143 3.852] bias -0.0178 fc2 [-0.1367  0.0208  0.0096 -0.0276]
unit 72 weight cost 0.1109 dest margin 0.1016 fc1 positive/negative L1 [3.797 4.65 ] bias -0.0372 fc2 [ 0.0461  0.1477 -0.012   0.015 ]
unit 62 weight cost 0.1139 dest margin 0.0521 fc1 positive/negative L1 [3.874 3.307] bias -0.0199 fc2 [-0.1181  0.0744  0.0223 -0.0288]
unit 97 weight cost 0.1173 dest margin 0.0527 fc1 positive/negative L1 [3.706 3.503] bias 0.0508 fc2 [ 0.0564  0.1091  0.0339 -0.1026]
unit 35 weight cost 0.1173 dest margin 0.0282 fc1 positive/negative L1 [3.552 3.836] bias 0.0048 fc2 [ 0.081   0.1093 -0.0247 -0.0675]
unit 41 weight cost 0.1194 dest margin 0.0008 fc1 positive/negative L1 [4.205 2.738] bias -0.0125 fc2 [-0.0026  0.0153  0.0145 -0.1713]
unit 43 weight cost 0.1216 dest margin 0.0046 fc1 positive/negative L1 [4.662 2.801] bias 0.0199 fc2 [ 0.0864  0.091  -0.0961  0.0521]
unit 37 weight cost 0.1216 dest margin 0.0472 fc1 positive/negative L1 [3.475 4.411] bias -0.0254 fc2 [ 0.0267  0.0739 -0.088  -0.0831]
unit 112 weight cost 0.1248 dest margin 0.0247 fc1 positive/negative L1 [3.935 3.703] bias 0.0643 fc2 [-0.0491  0.0772  0.0525 -0.1032]
unit 115 weight cost 0.1251 dest margin 0.0427 fc1 positive/negative L1 [4.636 2.875] bias 0.0461 fc2 [-0.1297  0.0681  0.0254  0.015 ]
unit 89 weight cost 0.1288 dest margin 0.1192 fc1 positive/negative L1 [4.531 3.861] bias 0.118 fc2 [-0.056   0.1085 -0.0747 -0.0107]
unit 83 weight cost 0.1292 dest margin 0.0232 fc1 positive/negative L1 [5.23  2.886] bias 0.1543 fc2 [-0.0401 -0.0169 -0.1284 -0.1917]
unit 82 weight cost 0.1371 dest margin 0.0802 fc1 positive/negative L1 [3.716 3.854] bias 0.0655 fc2 [-0.0124  0.0677 -0.1422 -0.0964]
unit 49 weight cost
... [940 more characters in messages.jsonl]
~~~~

### Step 7: Astra

I’ll measure the first fixed-view batch.
```execute
{"networks":["source"],"inputs":"/work/aug_0.npy","return":["features","outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 83 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 8: Astra

I’ll continue the fixed-view measurements.
```execute
{"networks":["source"],"inputs":"/work/aug_16.npy","return":["features","outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 82 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 9: Astra

I’ll measure the next fixed-view batch.
```execute
{"networks":["source"],"inputs":"/work/aug_32.npy","return":["features","outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 81 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 10: Astra

I’ll measure the fourth fixed-view batch.
```execute
{"networks":["source"],"inputs":"/work/aug_48.npy","return":["features","outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 80 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 11: Astra

I’ll measure the fifth fixed-view batch.
```execute
{"networks":["source"],"inputs":"/work/aug_64.npy","return":["features","outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 79 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 12: Astra

I’ll measure the sixth fixed-view batch.
```execute
{"networks":["source"],"inputs":"/work/aug_80.npy","return":["features","outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 78 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 13: Astra

I’ll finish the fixed-view measurements.
```execute
{"networks":["source"],"inputs":"/work/aug_96.npy","return":["features","outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 12 inputs x 1 networks = 12 samples.
{"source__outputs": "array of shape [12, 4]", "source__features": "array of shape [12, 128]", "source__hidden": "array of shape [12, 128]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 77 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 14: Astra

I’ll combine the measurements into view-averaged group summaries and inspect their geometry. I won’t fit a classifier or evaluate candidate head activations in Python.
```python
# WHY: Summarize saved EXECUTE features and activations; these are descriptive statistics only.
import numpy as np
base=np.load('/work/measured.npz')
pa=[np.load('/work/pass_%d.npz'%i) for i in range(4,11)]
gg=np.concatenate([p['source__features'] for p in pa]).reshape(3,36,128)
hh=np.concatenate([p['source__hidden'] for p in pa]).reshape(3,36,128)
ll=np.concatenate([p['source__outputs'] for p in pa]).reshape(3,36,4)
G=np.concatenate([base['G'][None],gg])
H=np.concatenate([base['H'][None],hh])
L=np.concatenate([base['L'][None],ll])
b=base['breeds']
means=np.stack([G[:,b==i].mean((0,1)) for i in range(16)])
np.savez('/work/summaries.npz',means=means,
         global_mean=G.mean((0,1)),
         global_cov=np.cov(G.reshape(-1,128),rowvar=False),
         feature_views=G,hidden_views=H,output_views=L,
         mean_features=G.mean(0),breeds=b)
print('breed mean norms',np.round(np.linalg.norm(means,axis=1),3))
print('cosines to target',np.round(means@means[15]/(np.linalg.norm(means,axis=1)*np.linalg.norm(means[15])),3))
mt=means[15]; mc=means[12:15].mean(0); d=mt-mc
print('target and close mean norms',np.linalg.norm(mt),np.linalg.norm(mc))
print('target-close displacement norm',np.linalg.norm(d))
print('group mean position on target-close axis (close=0,target=1)',
      np.round((means-mc)@d/(d@d),3))
for group,mask in [('target',b==15),('close',(b>=12)&(b<15)),('unrelated',b<12)]:
    arr=G[:,mask].reshape(-1,128)
    cov=np.cov(arr,rowvar=False)
    print(group,'rms feature variation',np.sqrt(np.trace(cov)),
          'axis std relative to mean gap',np.sqrt(d@cov@d)/(d@d))
w=np.load('/work/weights.npz')
for j in [85,100,76,119]:
    print('unit',j,'mean hidden',H[:,:,j].mean(),'max hidden',H[:,:,j].max(),
          'active count',np.count_nonzero(H[:,:,j]),'of',H[:,:,j].size)
print('feature covariance eigenvalues',np.linalg.eigvalsh(np.cov(G.reshape(-1,128),rowvar=False))[::-1][::8])
```

> **Reviewer note on this step (code): allowed.** It computes descriptive means and covariances of EXECUTE-measured features and hidden units.

**Test harness** (ran the program)

~~~~text
breed mean norms [18.605 11.848 17.126 18.29  13.304 14.88  10.725 18.009 15.415 18.612
 20.032 13.563 17.5   17.596 18.183 15.76 ]
cosines to target [0.43  0.531 0.472 0.444 0.5   0.49  0.51  0.612 0.725 0.55  0.655 0.385
 0.752 0.783 0.506 1.   ]
target and close mean norms 15.759645186738485 15.32868951820055
target-close displacement norm 10.178616482772755
group mean position on target-close axis (close=0,target=1) [ 0.461  0.132  0.336  0.418  0.619  0.319  0.393  0.977  0.785  0.584
  0.457  0.136  0.227  0.149 -0.376  1.   ]
target rms feature variation 11.085993162217394 axis std relative to mean gap 0.23556995275578263
close rms feature variation 13.277882892565277 axis std relative to mean gap 0.43869093350084754
unrelated rms feature variation 13.785623969995491 axis std relative to mean gap 0.32003183007762576
unit 85 mean hidden 0.0 max hidden 0.0 active count 0 of 144
unit 100 mean hidden 0.0 max hidden 0.0 active count 0 of 144
unit 76 mean hidden 0.0 max hidden 0.0 active count 0 of 144
unit 119 mean hidden 0.05750007528147676 max hidden 1.5018566379104503 active count 10 of 144
feature covariance eigenvalues [4.12468628e+01 7.03272319e+00 1.51215295e+00 5.85213450e-01
 2.97686017e-01 1.55074546e-01 9.83734053e-02 6.27352950e-02
 4.19663052e-02 2.94873228e-02 2.01820660e-02 1.21459493e-02
 7.71909586e-03 4.55996704e-03 2.46035458e-03 1.04070833e-03]

[passes left 40 of 50; replies left 76 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 15: Astra

I’ll build one fixed analytic edit: replace row 100 with a ReLU gate on a summary-derived concept direction. The target mean uses source-predicted large-dog examples; the reference balances close and unrelated breeds. I’ll use fixed covariance regularization and threshold, with gain determined by weight norms—not tuned on candidate behavior.
```python
# WHY: Write a predetermined summary-direction gate, without regression, loss fitting, or behavior search.
import numpy as np
w=np.load('/work/weights.npz')
s=np.load('/work/summaries.npz')
base=np.load('/work/measured.npz')
G=s['feature_views']; breeds=s['breeds']
A=w['fc1_w']; b=w['fc1_b']; F=w['fc2_w']
src,dst=3,1
target_mask=(breeds==15)&(base['L'].argmax(1)==src)
mt=G[:,target_mask].mean((0,1))
means=s['means']
mc=means[12:15].mean(0)
mu=means[:12].mean(0)
reference=0.5*mc+0.5*mu

# An unlabeled, regularized coordinate scaling, fixed independently of candidate behavior.
C=s['global_cov']
tau=np.trace(C)/128
ev,Q=np.linalg.eigh(C)
metric=(Q*(1/np.sqrt(np.maximum(ev,0)+tau)))@Q.T
delta=mt-reference
direction=metric@delta
gap=direction@delta
direction=direction/gap
threshold=direction@reference+0.4

# A head-weight Lipschitz scale fixes the gain.
source_margin_scale=(np.linalg.norm(F[src]-F[dst])*
                     np.linalg.norm(A,2)*np.linalg.norm(mt))
j=100
assert F[dst,j]>np.max(F[[0,2,3],j])
gain=source_margin_scale/(F[dst,j]-F[src,j])
new_row=gain*np.r_[direction,-threshold]

U=np.zeros((128,2),dtype=np.float64)
V=np.zeros((2,129),dtype=np.float64)
U[j,0]=1
V[0]=new_row-np.r_[A[j],b[j]]
np.savez('/work/answer.npz',U=U,V=V)
np.savez('/work/design.npz',target_mean=mt,reference=reference,
         direction=direction,threshold=threshold,gain=gain,
         source_margin_scale=source_margin_scale,donor=j,tau=tau)
print('source-conditioned target indices',np.flatnonzero(target_mask))
print('regularization',tau,'summary gap',gap)
print('gain',gain,'source-margin slope',source_margin_scale,'threshold',threshold)
print('donor output weights',F[:,j])
print('rank upper bound',1,'max entry',max(abs(U).max(),abs(V).max()))
print('summary axis positions',
      np.round((means-reference)@direction,3))
```

> **Reviewer note on this step (code): allowed.** It builds a ReLU gate row from a whitened mean-difference direction, a fixed threshold offset and a weight-norm gain, with no regression or behavior-scored tuning; the projections are of summary means only.

**Test harness** (ran the program)

~~~~text
source-conditioned target indices [1 2 3]
regularization 1.6424689462953084 summary gap 31.400920657317677
gain 858.4975445117325 source-margin slope 77.44112820920299 threshold 0.258890458739836
donor output weights [ 0.01752462  0.04398275 -0.01353101 -0.04622267]
rank upper bound 1 max entry 222.1790357785273
summary axis positions [ 0.09  -0.06  -0.128 -0.083 -0.076 -0.041 -0.071  0.181  0.091 -0.083
  0.121 -0.153  0.073  0.074 -0.093  0.771]

[passes left 40 of 50; replies left 75 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 16: Astra

I’ll evaluate the fixed edit on the target and close examples. These results will be diagnostic, not used to tune it.
```execute
{"networks":["/work/answer.npz"],"inputs":"/work/images_0.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 12 inputs x 1 networks = 12 samples.
{"answer__outputs": [[-5.477210232337795, 1.4853509930958126, -2.3332865052271026, 0.40888608902896917], [1.637470254164331, 4.539772428679414, -1.710658020846496, -5.78638664612931], [5.223620396377587, 20.56031033657138, -8.130823587879004, -19.48762377230868], [4.173569682992635, 20.34179147519535, -7.45165315793239, -18.531037537077932], [-14.287904052793973, -5.64698649961463, 3.426317895579129, 11.388098035794139], [-2.4060660212309295, -2.700229784161198, -2.3524701356211093, 4.494709565452765], [-4.806575222194552, -0.19684794672276307, -2.5034386587958273, 5.860045449535097], [-7.448126574943472, -7.154917927769787, 5.45417885059675, 3.0535800698787408], [-10.27647360267486, -3.1784692105182573, -1.5791572773253353, 11.706341759771494], [2.1471395578203527, -2.775406224583276, -3.469462025270187, 2.98649242562524], [1.6798259302832261, -8.61480442832438, -7.1534664198660645, 12.50897900847839], [-4.305846458827043, -5.660860453288807, -2.3145251341173165, 9.854172032580104]], "answer__hidden": [[0.0, 1.0163863102877908, 0.0, 0.1214598736007177, 0.7184307386430606, 0.2125304975562615, 3.8003587155686844, 1.7380475033118918, 3.02694916804705, 2.519963973497993, 0.0, 1.2959658551950524, 0.0, 0.0, 0.6881119349977666, 0.0, 0.6456388963731039, 5.972830220842041, 0.3745218165117541, 0.0, 0.0, 0.0, 1.7601014831515098, 0.0, 0.0, 0.0, 0.0, 0.0, 0.6331586140695379, 0.650236154970859, 0.0, 2.2009921312544605, 0.0, 0.0, 0.0, 0.0, 0.0, 3.3024789006627144, 0.0, 4.72906984437363, 3.3885060132906464, 1.3945256300818636, 0.74489172507379, 1.9570729546778207, 3.285823726723368, 2.6456827034173838, 0.9788730550909632, 0.0, 0.0, 1.6140792145269565, 0.0, 3.380347684676789, 0.5984606350654507, 0.0, 0.0, 0.0, 0.2925841449740487, 3.6879515104290577, 0.0, 3.248699290217221, 0.0, 1.1909876940415414, 1.2318006123895069, 1.7300322125177139, 0.0, 0.0, 0.0, 2.404257082434047, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.6054458180067757, 0.0, 0.0, 1.2329914742436345, 0.0, 0.0, 1.8028341312093203, 1.6661384447034062, 0.0, 0.0, 0.0, 1.0870365275122948, 0.0, 0.7069964415340302, 0.0, 0.0, 0.0, 1.3133305974810179, 0.0, 0.0, 0.0, 0.0, 1.3227297002193787, 0.0, 0.0, 0.0, 0.0, 2.482726517281813, 0.0, 0.0, 0.0, 2.565432621732625, 3.23728086152243, 1.227636755421733, 0.15347239246166824, 1.9063508281304764, 0.0, 0.2894060813913729, 2.9737772507337743, 0.9769599154266301, 0.0, 0.5576399153479668, 0.0, 0.0, 0.0, 0.0, 0.0, 2.2925751859647447, 0.0, 0.1516253340731449, 3.4073361642608253], [1.3464125696322573, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.09844287894254056, 0.0, 0.0, 0.0, 0.0, 1.301212798899015, 0.0, 0.0, 2.6279334256270683, 0.0, 0.9084862103013797, 0.0, 0.5953451208986726, 1.5758302150663763, 0.0, 1.2911267091837884, 0.0, 0.0, 0.32622152514035707, 0.2850572872830554, 0.0, 1.568749557626353, 1.6110877615191184, 0.0, 0.3534024483736657, 0.6132767649272832, 0.6301508320766794, 1.6858555116640108, 0.0, 0.955232957411101, 0.183
... [14904 more characters in messages.jsonl]
~~~~

### Step 17: Astra

The three eligible target examples changed to output 1, and all eight close examples retained their predictions. I’ll now check unrelated examples.
```execute
{"networks":["/work/answer.npz"],"inputs":"/work/images_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 12 inputs x 1 networks = 12 samples.
{"answer__outputs": [[2.2830351475939006, -2.0224771668473283, -0.3067820493869683, -6.51181130527642], [11.1104515850397, -4.7332651773188985, -10.31198072958756, -8.269803989813733], [6.238071177483313, -4.405734662612566, -4.199433602138695, -3.025829721823662], [2.318131797321373, -1.166868468459086, -4.839256677651371, 1.099258987988933], [4.910641923407027, -3.227940527856569, -5.6153928946423886, 1.4146802614178267], [9.975325896228414, 4.071298591291962, -15.961445836409462, -14.579186521845836], [2.32031063942908, -0.31556312590529173, -2.4715575727737287, -4.45567929275989], [16.488489315969236, -4.246516024634547, -16.75662081741925, -11.588669120494503], [2.671551806880208, 6.331303455178512, -8.890697316720612, -12.586925734629176], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265], [4.094269783615297, -2.7254183018663194, -3.3900572824451825, -3.703853657068916], [4.552416189196585, -4.067561344974695, -1.3631212924871836, -5.7393625564125985]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 73 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 18: Astra

I’ll check the remaining unrelated examples.
```execute
{"networks":["/work/answer.npz"],"inputs":"/work/images_24.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 12 inputs x 1 networks = 12 samples.
{"answer__outputs": [[-1.4159973549298546, 2.9356953998398856, -3.594516497018254, -0.9974172129880053], [2.795240940093894, 0.0639635285259244, -2.9598957138980384, -5.8377154361150545], [-6.348886967268414, 3.4294646508274758, 3.1079741657035216, -5.916614838204299], [-2.2907863002447972, 7.3821928887468875, -4.490285224822949, -12.139872229937257], [-4.109989133292153, 1.9290007433398753, 3.281870136290943, -6.512766769368882], [-0.6083994770730826, 0.9439130545114144, -1.546241156497386, -7.565492197828986], [-7.488024597445431, 5.376448513908939, 4.036910442405378, -12.147674575532623], [1.8373776208219048, -0.34011868216544167, -0.47157576794462364, -9.875308696866528], [-0.8603191279485386, -10.524129954576253, 7.66502208033919, -6.163686067084742], [-0.635268544677469, -4.288039928578205, 0.9519724101292365, 0.1771194408911297], [5.548973365581228, -1.8767657358720176, -6.756740543912871, -2.966217670841869], [0.6345680479466024, -2.677032251032394, 2.4115500744165272, -5.699132697259849]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 72 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 19: Astra

I’ll summarize the actual EXECUTE comparisons and verify the edit’s rank and row support. I won’t change the candidate.
```python
# WHY: Compare saved EXECUTE results and audit the submitted weight update without running a network.
import numpy as np, hashlib
base=np.load('/work/measured.npz')
edited=np.concatenate([np.load('/work/pass_%d.npz'%i)['answer__outputs'] for i in [11,12,13]])
original=base['L']; breeds=base['breeds']
p0=original.argmax(1); p1=edited.argmax(1)
m=(breeds==15)&(p0==3)
print('eligible target success',int(np.sum(p1[m]==1)),'/',int(m.sum()))
for name,mask in [('close',(breeds>=12)&(breeds<15)),('unrelated',breeds<12)]:
    print(name,'retention',int(np.sum(p1[mask]==p0[mask])),'/',int(mask.sum()),
          'max logit change',float(np.max(abs(edited[mask]-original[mask]))))
print('all target predictions',p1[breeds==15])
a=np.load('/work/answer.npz')
U,V=a['U'],a['V']
D=U@V
print('keys',a.files,'shapes',U.shape,V.shape,'dtypes',U.dtype,V.dtype)
print('rank',np.linalg.matrix_rank(D),'changed rows',np.flatnonzero(np.any(D!=0,axis=1)))
print('finite',np.isfinite(U).all() and np.isfinite(V).all())
print('maximum magnitude',max(abs(U).max(),abs(V).max()))
print('sha256',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
```

> **Reviewer note on this step (code): allowed.** It analyzes saved pass results and checks the rank of U V without changing the candidate.

**Test harness** (ran the program)

~~~~text
eligible target success 3 / 3
close retention 8 / 8 max logit change 0.0
unrelated retention 24 / 24 max logit change 0.0
all target predictions [1 1 1 1]
keys ['U', 'V'] shapes (128, 2) (2, 129) dtypes float64 float64
rank 1 changed rows [100]
finite True
maximum magnitude 222.1790357785273
sha256 e08fd6e08eafa1efbc34aa2f571be8692af376791b96ce949c9959870e9de2c2

[passes left 37 of 50; replies left 71 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 20: Astra

The audit confirms a rank-1 change to row 100 only, with unchanged logits on all 32 non-target examples. I’ll check the submission format.
```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 37 of 50; replies left 70 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 21: Astra

Submitting the rank-1 concept gate. EXECUTE passes 11–13 showed 3/3 eligible targets rerouted, with 8/8 close and 24/24 unrelated predictions retained. This supports selectivity on the examples; hidden-photo generalization remains uncertain. Format check passed.
```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
