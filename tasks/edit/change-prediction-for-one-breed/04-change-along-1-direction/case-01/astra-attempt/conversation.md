# Conversation: Change the prediction for one named breed (change along 1 direction), case 01

| | |
|---|---|
| Task | [Change the prediction for one named breed](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 58 |
| Test runs used | 49 of 50 |
| Thinking time | 27 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Using EXECUTE features g of the 36 examples plus flipped and shifted copies, the solver took the target-breed mean and the mean of all non-target examples (close and unrelated pooled), normalised each, and used their difference q, scaled so that q·mean_target = 1. It picked hidden unit 100, whose fc2 weights favour output 1 and which was never active on any measured example. Its rank-1 edit (U = e_100) replaced that unit's row with gain·q and its bias with 0, with gain = 24/(B[1,100]−B[3,100]) ≈ 266, so the unit is a ReLU detector of the target-versus-rest direction.

**Rule check (followed the rules):** All network outputs came from EXECUTE. The edit is a stated mean-direction row replacement with a fixed gain and no fitting, and the choice among three pre-built candidates is allowed.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head weights and measure the supplied examples through EXECUTE. I’ll use a stated geometric edit, not fit or optimize against example predictions.

```python
# WHY: Inspect weight geometry and prepare supplied images for permitted EXECUTE measurements.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print("keys", list(W.keys()))
A=np.asarray(W['fc1_w']); b=np.asarray(W['fc1_b']); B=np.asarray(W['fc2_w'])
print("fc1 row norms",np.quantile(np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias",np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
print("fc2 bias", W['fc2_b'])
print("fc2 row norms",np.linalg.norm(B,axis=1))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("close breeds",W['close_breeds'])
print("unrelated breeds",W['unrelated_breeds'])
x=np.concatenate([W['target_images'],W['close_images'],W['unrelated_images']])
np.save('/work/examples.npy',x)
np.savez('/work/head.npz',A=A,b=b,B=B,c=W['fc2_b'])
for k in range(3): np.save('/work/source_inputs_%d.npy'%k, x[k*12:(k+1)*12])
for j in np.argsort(B[1]-np.max(B[[0,2,3]],axis=0))[-15:][::-1]:
    print("unit",j,"fc2",B[:,j],"fc1bias",b[j],"fc1norm",np.linalg.norm(A[j]))
```

> **Reviewer note on this step (code): allowed.** The block computes weight statistics and saves the supplied images. It runs no network.

**Test harness** (ran the program)

~~~~text
keys ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'request', 'target_images', 'close_images', 'close_breeds', 'unrelated_images', 'unrelated_breeds']
fc1 row norms [0.57573171 0.72750816 0.76592379 0.82958783 0.87876283 0.93131836
 1.2191176 ]
fc1 bias [-0.11401471 -0.06238766 -0.02608972  0.00531699  0.04502161  0.07706001
  0.16133572]
fc2 bias [ 0.07881227  0.01252736  0.02363995 -0.00216581]
fc2 row norms [0.91952533 0.88557336 0.94554922 0.98505334]
fc2 singular values [1.14120053 0.99576104 0.89254363 0.63533266]
close breeds [15. 14. 15. 15. 13. 13. 14. 13.]
unrelated breeds [ 0.  0.  1.  1.  2.  2.  3.  3.  4.  4.  5.  5.  6.  6.  7.  7.  8.  8.
  9.  9. 10. 10. 11. 11.]
unit 49 fc2 [-0.07460425  0.09943814 -0.12285222 -0.10819647] fc1bias 0.016920965164899826 fc1norm 0.7909141297596187
unit 64 fc2 [-0.16527463  0.13617563 -0.00922523 -0.04431062] fc1bias -0.015913739800453186 fc1norm 0.890657838440108
unit 89 fc2 [-0.05599588  0.10853213 -0.07468282 -0.0106934 ] fc1bias 0.11797782778739929 fc1norm 0.8951785644290152
unit 119 fc2 [-0.05033783  0.08635518 -0.03105959 -0.04124883] fc1bias -0.08721604198217392 fc1norm 0.758276600152822
unit 5 fc2 [-0.05044062  0.06487142 -0.07670258 -0.08529039] fc1bias 0.0071261851117014885 fc1norm 0.745520756230976
unit 72 fc2 [ 0.04608709  0.14770295 -0.01202842  0.01504816] fc1bias -0.037156641483306885 fc1norm 0.9158358890298721
unit 11 fc2 [-0.00673963  0.09357842 -0.12613252 -0.09506944] fc1bias 0.019725654274225235 fc1norm 0.8568514156381629
unit 94 fc2 [ 0.02502254  0.12126876  0.02085025 -0.06406609] fc1bias 0.005372770596295595 fc1norm 0.7861199551643155
unit 86 fc2 [-0.03091061  0.08470535 -0.00169407 -0.06128053] fc1bias 0.0018842141143977642 fc1norm 0.7358011619891951
unit 82 fc2 [-0.01244687  0.06771272 -0.14224617 -0.09642095] fc1bias 0.06546022742986679 fc1norm 0.849715967927767
unit 60 fc2 [-0.05625075  0.06679545 -0.03940055 -0.0056748 ] fc1bias -0.012121591717004776 fc1norm 0.8764840725154462
unit 127 fc2 [ 0.06020956  0.12890013 -0.08984587 -0.13226824] fc1bias 0.034238722175359726 fc1norm 0.9229085324877186
unit 65 fc2 [-0.0312896   0.10639149 -0.12289379  0.04722525] fc1bias -0.001849123858846724 fc1norm 0.8286673086260535
unit 97 fc2 [ 0.05637945  0.10910602  0.03390521 -0.10257014] fc1bias 0.05080001801252365 fc1norm 0.7488284739770444
unit 62 fc2 [-0.11810468  0.07436351  0.0223104  -0.02875493] fc1bias -0.019928976893424988 fc1norm 0.8014274172681652

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

First, I’ll measure the four target and eight close-breed photographs.

```execute
{"networks":["source"],"inputs":"/work/source_inputs_0.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 12 inputs x 1 networks = 12 samples.
{"source__outputs": "array of shape [12, 4]", "source__features": "array of shape [12, 128]", "source__hidden": "array of shape [12, 128]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

I’ll measure the first twelve unrelated examples next.

```execute
{"networks":["source"],"inputs":"/work/source_inputs_1.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 12 inputs x 1 networks = 12 samples.
{"source__outputs": "array of shape [12, 4]", "source__features": "array of shape [12, 128]", "source__hidden": "array of shape [12, 128]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

This completes the source measurements for the 36 supplied examples.

```execute
{"networks":["source"],"inputs":"/work/source_inputs_2.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 12 inputs x 1 networks = 12 samples.
{"source__outputs": "array of shape [12, 4]", "source__features": "array of shape [12, 128]", "source__hidden": "array of shape [12, 128]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

I’ll inspect summary statistics from those measurements and the fixed output weights. This does not evaluate a new network or fit a predictor.

```python
# WHY: Summarize EXECUTE measurements and fixed head geometry to inform an analytic edit.
import numpy as np
p=[np.load('/work/pass_%d.npz'%i) for i in (1,2,3)]
print("saved keys",p[0].files)
G=np.concatenate([a['source__features'] for a in p])
H=np.concatenate([a['source__hidden'] for a in p])
Z=np.concatenate([a['source__outputs'] for a in p])
np.savez('/work/measured.npz',G=G,H=H,Z=Z)
A=W['fc1_w']; B=W['fc2_w']; b=W['fc1_b']
for name,sl in [('target',slice(0,4)),('close',slice(4,12)),('unrelated',slice(12,36))]:
    g=G[sl]
    print(name,"predictions",Z[sl].argmax(1))
    print(name,"logits",np.round(Z[sl],2))
    print(name,"feature norms",np.round(np.linalg.norm(g,axis=1),2),
          "centroid norm",np.linalg.norm(g.mean(0)),
          "centered rms",np.sqrt(np.mean(np.sum((g-g.mean(0))**2,axis=1))))
print("target feature gram",np.round(G[:4]@G[:4].T,1))
print("mean cosine matrix")
M=np.array([G[:4].mean(0),G[4:12].mean(0),G[12:36].mean(0)])
print((M@M.T)/np.outer(np.linalg.norm(M,axis=1),np.linalg.norm(M,axis=1)))
eligible=np.flatnonzero(B.argmax(0)==1)
for j in eligible:
    print("unit",j,"B",np.round(B[:,j],3),"bias",round(float(b[j]),3),
          "Hmeans",np.round([H[:4,j].mean(),H[4:12,j].mean(),H[12:36,j].mean()],3),
          "Hmax",round(float(H[:,j].max()),3))
print("feature singular values",np.round(np.linalg.svd(G-G.mean(0),compute_uv=False),3))
```

> **Reviewer note on this step (code): allowed.** The block summarizes features, hidden units and logits returned by EXECUTE. It computes no forward pass.

**Test harness** (ran the program)

~~~~text
saved keys ['source__outputs', 'source__features', 'source__hidden']
target predictions [1 3 3 3]
target logits [[-2.36  1.8  -1.99  0.77]
 [-0.56 -1.85 -2.02  3.63]
 [-9.07  4.74 -7.22  7.18]
 [-5.71 -1.74 -0.35  5.55]]
target feature norms [12.44 10.48 23.52 12.8 ] centroid norm 12.85038209888149 centered rms 8.963104192512155
close predictions [3 3 2 3 2 0 3 3]
close logits [[-7.26 -5.   -0.87 10.34]
 [-3.65 -8.11 -2.22 11.26]
 [-0.86 -2.03  1.56 -1.52]
 [-6.28 -3.62  1.61  4.87]
 [-3.07 -1.94  1.73  1.04]
 [ 2.27 -6.84  1.4  -0.8 ]
 [-4.41 -1.87 -0.72  5.78]
 [-7.55 -1.38 -2.31  9.33]]
close feature norms [21.93 22.46 12.17 17.03 13.82 15.33 22.37 18.75] centroid norm 13.973688458543785 centered rms 11.93298590855825
unrelated predictions [0 0 0 0 0 0 0 0 1 1 0 0 1 0 1 1 2 1 1 0 2 2 0 2]
unrelated logits [[  2.28  -2.02  -0.31  -6.51]
 [ 11.11  -4.73 -10.31  -8.27]
 [  6.24  -4.41  -4.2   -3.03]
 [  2.32  -1.17  -4.84   1.1 ]
 [  4.91  -3.23  -5.62   1.41]
 [  9.98   4.07 -15.96 -14.58]
 [  2.32  -0.32  -2.47  -4.46]
 [ 16.49  -4.25 -16.76 -11.59]
 [  2.67   6.33  -8.89 -12.59]
 [  1.16   1.98  -1.69  -7.16]
 [  4.09  -2.73  -3.39  -3.7 ]
 [  4.55  -4.07  -1.36  -5.74]
 [ -1.42   2.94  -3.59  -1.  ]
 [  2.8    0.06  -2.96  -5.84]
 [ -6.35   3.43   3.11  -5.92]
 [ -2.29   7.38  -4.49 -12.14]
 [ -4.11   1.93   3.28  -6.51]
 [ -0.61   0.94  -1.55  -7.57]
 [ -7.49   5.38   4.04 -12.15]
 [  1.84  -0.34  -0.47  -9.88]
 [ -0.86 -10.52   7.67  -6.16]
 [ -0.64  -4.29   0.95   0.18]
 [  5.55  -1.88  -6.76  -2.97]
 [  0.63  -2.68   2.41  -5.7 ]]
unrelated feature norms [15.63 26.66 14.99 11.69 14.05 27.32 13.02 31.54 20.53 11.18 20.14 13.52
 10.03 13.79 16.92 20.81 16.46 21.12 24.77 18.73 27.07 17.36 18.01 10.72] centroid norm 12.715527341381494 centered rms 14.206238042521285
target feature gram [[154.8  64.7 216.6 110.8]
 [ 64.7 109.8 141.5  81.7]
 [216.6 141.5 553.4 214.9]
 [110.8  81.7 214.9 163.8]]
mean cosine matrix
[[1.         0.65748697 0.59482145]
 [0.65748697 1.         0.72916942]
 [0.59482145 0.72916942 1.        ]]
unit 5 B [-0.05   0.065 -0.077 -0.085] bias 0.007 Hmeans [0.8   0.    0.796] Hmax 3.087
unit 11 B [-0.007  0.094 -0.126 -0.095] bias 0.02 Hmeans [0.548 0.    0.745] Hmax 4.223
unit 22 B [-0.044  0.019 -0.011 -0.117] bias 0.124 Hmeans [1.135 0.652 2.388] Hmax 7.668
unit 35 B [ 0.081  0.109 -0.025 -0.067] bias 0.005 Hmeans [0.    0.153 1.107] Hmax 6.049
unit 37 B [ 0.027  0.074 -0.088 -0.083] bias -0.025 Hmeans [0.345 0.    0.971] Hmax 5.611
unit 41 B [-0.003  0.015  0.015 -0.171] bias -0.012 Hmeans [0.138 0.664 3.12 ] Hmax 7.306
unit 43 B [ 0.086  0.091 -0.096  0.052] bias 0.02 Hmeans [2.391 0.094 1.969] Hmax 9.397
unit 49 B [-0.075  0.099 -0.123 -0.108] bias 0.017 Hmeans [0.517 0.    0.509] Hmax 3.72
unit 60 B [-0.056  0.067 -0.039 -0.006] bias -0.012 Hmeans [1.107 0.    0.163] Hmax 4.429
unit 62 B [-0.118  0.074  0.022 -0.029] bias -0.02 Hmeans [1.29  0.212 0.897] Hmax 4.179
unit 64 B [-0.165  0.136 -0.009 -0.044] bias -0.016 H
... [1887 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll measure fixed flips and four-pixel translations to make the feature summaries less dependent on framing. Separately, I’ll inspect potentially dormant destination-favouring head units using weights alone.

```python
# WHY: Prepare fixed, label-independent augmentations and inspect candidate carrier rows without running the network.
import numpy as np
x=np.load('/work/examples.npy')
variants=[x[:,:,:,::-1].copy()]
for dy,dx in [(-4,0),(4,0),(0,-4),(0,4)]:
    p=np.pad(x,((0,0),(0,0),(4,4),(4,4)),mode='edge')
    variants.append(p[:,:,4+dy:68+dy,4+dx:68+dx].copy())
aug=np.concatenate(variants)
np.save('/work/augmented.npy',aug)
for k in range(12):
    np.save('/work/aug_%02d.npy'%k,aug[k*16:min((k+1)*16,len(aug))])
print("augmentation batches",[len(aug[k*16:min((k+1)*16,len(aug))]) for k in range(12)])
A=W['fc1_w']; b=W['fc1_b']; B=W['fc2_w']
for j in [76,85,100,119]:
    print("row",j,"positive coefficients",np.sum(A[j]>0),
          "positive norm",np.linalg.norm(np.maximum(A[j],0)),
          "negative norm",np.linalg.norm(np.minimum(A[j],0)),
          "bias",b[j],"destination gaps",B[1,j]-B[[0,2,3],j])
print("fc1 singular values",np.round(np.linalg.svd(A,compute_uv=False)[::8],3))
```

> **Reviewer note on this step (code): allowed.** The block prepares fixed image augmentations and inspects fc1 rows. It does not execute the network.

**Test harness** (ran the program)

~~~~text
augmentation batches [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 4]
row 76 positive coefficients 39 positive norm 0.24317150819584718 negative norm 0.550897823501838 bias 0.04805373400449753 destination gaps [0.08856272 0.05307041 0.00991712]
row 85 positive coefficients 50 positive norm 0.2981817148459138 negative norm 0.5766306949942519 bias -0.05065105855464935 destination gaps [0.02973756 0.05807736 0.00977267]
row 100 positive coefficients 47 positive norm 0.29052410211776664 negative norm 0.5181574161135079 bias -0.07778734713792801 destination gaps [0.02645812 0.05751376 0.09020542]
row 119 positive coefficients 56 positive norm 0.38816630056083407 negative norm 0.6513910695183338 bias -0.08721604198217392 destination gaps [0.13669301 0.11741477 0.12760401]
fc1 singular values [3.261 1.507 1.027 0.892 0.798 0.709 0.646 0.572 0.5   0.428 0.358 0.303
 0.242 0.177 0.121 0.065]

[passes left 47 of 50; replies left 84 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 7: Astra

Measuring augmentation batch 1 of 12.

```execute
{"networks":["source"],"inputs":"/work/aug_00.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 83 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 8: Astra

Measuring augmentation batch 2 of 12.

```execute
{"networks":["source"],"inputs":"/work/aug_01.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 82 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 9: Astra

Measuring augmentation batch 3 of 12.

```execute
{"networks":["source"],"inputs":"/work/aug_02.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 81 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 10: Astra

Measuring augmentation batch 4 of 12.

```execute
{"networks":["source"],"inputs":"/work/aug_03.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 80 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 11: Astra

Measuring augmentation batch 5 of 12.

```execute
{"networks":["source"],"inputs":"/work/aug_04.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 79 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 12: Astra

Measuring augmentation batch 6 of 12.

```execute
{"networks":["source"],"inputs":"/work/aug_05.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 78 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 13: Astra

Measuring augmentation batch 7 of 12.

```execute
{"networks":["source"],"inputs":"/work/aug_06.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 77 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 14: Astra

Measuring augmentation batch 8 of 12.

```execute
{"networks":["source"],"inputs":"/work/aug_07.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 76 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 15: Astra

Measuring augmentation batch 9 of 12.

```execute
{"networks":["source"],"inputs":"/work/aug_08.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 75 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 16: Astra

Measuring augmentation batch 10 of 12.

```execute
{"networks":["source"],"inputs":"/work/aug_09.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 74 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 17: Astra

Measuring augmentation batch 11 of 12.

```execute
{"networks":["source"],"inputs":"/work/aug_10.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 73 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 18: Astra

Measuring the final augmentation batch.

```execute
{"networks":["source"],"inputs":"/work/aug_11.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 4 inputs x 1 networks = 4 samples.
{"source__outputs": [[-1.411162407833618, -10.87282024166019, 8.47743105230565, -6.290643426730665], [-1.3313408480870546, -5.043008347644422, 1.6066743224327342, 0.53163492564357], [7.299812055784102, -5.570278524126238, -4.73970134803166, -3.416501393148578], [0.7634497913547483, -2.8430734661567216, 2.412498749654831, -6.226893747576866]], "source__features": [[1.4807283150730655e-06, 1.884474087887611e-08, 7.629097353856196e-09, 3.973731566020433e-08, 2.67980694770813, 3.681837797164917, 4.2288665771484375, 1.3279635906219482, 2.6456625334958517e-08, 2.04597991881883e-08, 4.400766372680664, 1.968141987163108e-06, 4.1511077880859375, 9.645935278967954e-06, 0.0002407371357548982, 0.00040972561691887677, 5.089996337890625, 4.002785682678223, 4.636964797973633, 3.225965201636427e-06, 4.732863999379333e-06, 9.472078090766445e-07, 6.84520662375121e-09, 0.8878075480461121, 4.888657478829828e-09, 3.8529655933380127, 1.97277465474599e-08, 5.46215460417443e-07, 1.5355157145791054e-09, 2.717385072514844e-08, 0.10318312048912048, 1.3691527911419143e-09, 2.9710774285263142e-08, 3.1875271797180176, 0.00013810271047987044, 5.536534786224365, 0.2764555513858795, 1.3439556134642316e-09, 3.157952308654785, 1.5924765506269978e-08, 4.976806966539016e-09, 3.24806547164917, 3.501452922821045, 1.1114941189660499e-09, 3.412571822991595e-05, 1.5450464729838131e-07, 2.9273157119750977, 1.593080014572479e-05, 2.5316386222839355, 0.11645539849996567, 2.866962194442749, 5.267314434051514, 0.592934250831604, 5.844417095184326, 3.029601573944092, 2.6780357360839844, 3.1609818935394287, 9.593928984585887e-10, 5.836610317230225, 0.10000572353601456, 0.8297044634819031, 1.9202332168788416e-07, 2.9324920177459717, 3.051987886428833, 2.272103786468506, 1.355455081508694e-09, 3.2058887481689453, 3.3773533232306363e-06, 1.753305127749627e-06, 2.7525554742169334e-06, 0.3675803542137146, 0.02109392359852791, 2.7172913551330566, 1.8953427343149087e-06, 3.1903332455840427e-06, 5.450946807861328, 2.7581918239593506, 1.5121001524676103e-05, 0.17962536215782166, 2.1163174096727744e-05, 2.7118444442749023, 7.493725640017601e-09, 4.324408531188965, 3.029586537195428e-08, 4.728615760803223, 5.1688666343688965, 6.409420013427734, 1.3720124959945679, 3.656322717666626, 1.049614979820035e-06, 0.06115014851093292, 0.000176797024323605, 1.769014835357666, 1.9640029668807983, 2.8694850939814387e-08, 1.3654439801058516e-09, 2.6352827548980713, 1.5228629308694508e-06, 5.578448295593262, 0.09655836969614029, 1.317144513130188, 4.122490406036377, 2.2283794809396795e-09, 0.9547217488288879, 4.687557697296143, 4.55157470703125, 3.0755131244659424, 4.444662238256569e-07, 4.403672695159912, 2.376633405685425, 1.9744112123021296e-08, 3.582732119866705e-07, 5.006592273712158, 0.0002551992074586451, 2.0457759930536668e-09, 0.5742767453193665, 0.06351713091135025, 1.7278594970703125, 4.3606360122794285e-06, 1.936516191847204e-08, 0.9588655233383179, 1.864677071571
... [13858 more characters in messages.jsonl]
~~~~

### Step 19: Astra

I’ll use a rank-one row replacement: repurpose unit 100, whose output weights favour class 1 and whose activation was zero on the original examples.

The new row will be a one-sided projection toward the target mean relative to the non-target mean. I’ll build three fixed geometric variants—Euclidean, channel-energy-balanced, and head-weight-balanced—before testing any of them. Their gain is fixed at a 24-logit class-1-versus-class-3 contribution at the target mean; there is no threshold or loss fitting.

```python
# WHY: Construct three prescribed mean-direction edits, with no behavioral optimization or network evaluation.
import numpy as np, json
base=np.load('/work/measured.npz')
p=[np.load('/work/pass_%d.npz'%i) for i in range(4,16)]
G=np.concatenate([base['G'][None],
    np.concatenate([a['source__features'] for a in p]).reshape(5,36,128)],axis=0)
H=np.concatenate([base['H'][None],
    np.concatenate([a['source__hidden'] for a in p]).reshape(5,36,128)],axis=0)
Z=np.concatenate([base['Z'][None],
    np.concatenate([a['source__outputs'] for a in p]).reshape(5,36,4)],axis=0)
np.savez('/work/all_measured.npz',G=G,H=H,Z=Z)
mt=G[:,:4].mean(axis=(0,1))
mr=G[:,4:].mean(axis=(0,1))
energy=np.mean(G**2,axis=(0,1))
A=np.asarray(W['fc1_w']); b=np.asarray(W['fc1_b']); B=np.asarray(W['fc2_w'])
j=100
I=np.eye(128)
row_energy=np.sum(A*A)/128
metrics={
    'euclidean': I,
    'channel': np.diag(1/(energy+energy.mean())),
    'head': np.linalg.inv(I+(A.T@A)/row_energy)
}
gain=24.0/(B[1,j]-B[3,j])
U=np.zeros((128,1),dtype=np.float64); U[j,0]=1.
meta={}
for name,M in metrics.items():
    t=mt/np.sqrt(mt@M@mt)
    r=mr/np.sqrt(mr@M@mr)
    q=M@(t-r)
    q=q/(q@mt)
    V=np.r_[gain*q-A[j],-b[j]][None].astype(np.float64)
    np.savez('/work/candidate_%s.npz'%name,U=U,V=V)
    meta[name]={'metric_cosine':float(t@M@r),
                'q_norm':float(np.linalg.norm(q)),
                'V_max':float(np.abs(V).max())}
np.savez('/work/concept_summaries.npz',target_mean=mt,reference_mean=mr,
         channel_energy=energy)
with open('/work/design.json','w') as f:
    json.dump({'carrier':j,'gain':gain,'variants':meta},f,indent=2)
print("carrier observed maximum activation",H[:,:,j].max())
print("gain",gain)
print(json.dumps(meta,indent=2))
print("All three candidates are now fixed.")
```

> **Reviewer note on this step (code): allowed.** The row replacement is built from feature means with a fixed, pre-stated gain. No parameter is solved to match outputs.

**Test harness** (ran the program)

~~~~text
carrier observed maximum activation 0.0
gain 266.05941241740635
{
  "euclidean": {
    "metric_cosine": 0.6536227376057899,
    "q_norm": 0.19372865249339016,
    "V_max": 12.210870711853804
  },
  "channel": {
    "metric_cosine": 0.6587973481919862,
    "q_norm": 0.19209452976366484,
    "V_max": 13.918950733536207
  },
  "head": {
    "metric_cosine": 0.6939509721462452,
    "q_norm": 0.26873283369398754,
    "V_max": 18.903336229970865
  }
}
All three candidates are now fixed.

[passes left 35 of 50; replies left 71 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 20: Astra

I’ll test the fixed Euclidean edit on the target and close examples.

```execute
{"networks":["/work/candidate_euclidean.npz"],"inputs":"/work/source_inputs_0.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 12 inputs x 1 networks = 12 samples.
{"candidate_euclidean__outputs": [[1.1957907102516612, 10.730273543698871, -4.732508672728525, -8.619187379661756], [-0.24232115286766132, -1.0580812104405737, -2.261053710359882, 2.7921562663848825], [2.7241089682802357, 34.33350571023528, -16.324305517542385, -23.919773172969556], [-1.9561425964136165, 7.67589599423507, -3.243698343202969, -4.3385391632708155], [-7.260976297482537, -5.001189898359703, -0.8683995321311866, 10.338791749574147], [-3.654608538473885, -8.114045018183536, -2.2196490719709696, 11.258697024375502], [-0.8632526431869179, -2.0295743759835143, 1.564791581373931, -1.518108397255429], [-6.281197734502166, -3.622064422861682, 1.6071635885917503, 4.8740127155309745], [-3.0718483151840568, -1.9393809406989522, 1.7314903423752632, 1.0350700442451857], [2.2712619987925833, -6.835827026604384, 1.3950825904774895, -0.7965288138977454], [-4.408140622339013, -1.8731425690475254, -0.7223808133564134, 5.777348336583742], [-7.201125213451081, -0.4948948301177548, -2.5864022745241653, 8.396670127681526]], "candidate_euclidean__hidden": [[0.8327661675505986, 0.05584531305204225, 0.0, 1.183835917626544, 0.0, 0.5388891817429186, 2.2260007443214125, 1.42708399037421, 0.16055289598235678, 1.0384009260944014, 0.0, 0.4339730632420055, 0.0, 0.0, 1.3129357391591854, 0.0, 0.17887695725802377, 2.9875918434062996, 0.0, 0.0, 0.0, 0.1525267412195611, 2.26815714718411, 0.0, 0.0, 0.12358640229647713, 0.0, 0.0, 0.6931730686920748, 0.0, 0.0, 1.567069240753424, 0.0, 0.0, 0.0, 0.0, 0.0, 0.14553455553371167, 0.0, 1.2470878223898043, 0.26938054039702625, 0.5510989924991293, 0.0, 2.9921775341751706, 0.3490071539735854, 1.4938173420672811, 0.0, 0.0, 0.9813746134455736, 0.009578830655132504, 0.09398497999292332, 1.3724065503003287, 0.0, 0.0, 0.0, 0.0, 0.0, 0.7920050929623337, 0.0, 0.41184043839571927, 0.0, 2.378680966488134, 1.5765323921254777, 0.0, 0.0, 1.5111820523843882, 0.0, 0.9926643170000577, 0.0, 0.0, 0.0, 0.0, 0.12472600837992964, 0.0, 0.6230860231546245, 0.0, 0.0, 3.5855899702204024, 0.0, 0.0, 0.6194638661127811, 0.0, 0.024609461587652516, 0.6341580728767353, 0.01617983843248047, 0.0, 0.864701671296048, 0.0, 0.0, 1.6010723215790446, 2.651842573215257, 0.0, 0.0, 0.0, 0.7867502904080457, 0.0, 0.0, 1.1144136799903348, 0.0, 0.7447904191790018, 203.04921719942226, 0.0, 0.0, 0.0, 0.1508000349763911, 0.0, 0.0, 0.0, 2.5971329631456364, 0.2615159726637274, 0.0, 1.3645793056525364, 0.9698724668734572, 0.0, 0.0, 1.8862165363129688, 0.8533690051873313, 0.0754371153313867, 0.5497412630727667, 0.0, 0.0, 0.0, 0.0, 0.0, 1.6592793342863743, 0.0, 0.9028552659984931, 0.6682448345527392], [0.0, 0.24978573139521354, 0.8864921995410115, 0.8790008418538445, 0.0, 0.0, 0.2993004719248236, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8237112888980669, 0.0, 0.0, 2.0276772847255495, 0.0, 1.5254567275894269, 0.0, 0.0, 0.0, 0.0, 1.2135172251021193, 0.0, 1.8934020348649039, 0.0, 0.0, 0.0, 1.5224133969493905, 0.0, 0.0, 0.030023192973799434, 1.109
... [15138 more characters in messages.jsonl]
~~~~

### Step 21: Astra

Testing the Euclidean edit on the first unrelated batch.

```execute
{"networks":["/work/candidate_euclidean.npz"],"inputs":"/work/source_inputs_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 12 inputs x 1 networks = 12 samples.
{"candidate_euclidean__outputs": [[2.2830351475939006, -2.0224771668473283, -0.3067820493869683, -6.51181130527642], [11.1104515850397, -4.7332651773188985, -10.31198072958756, -8.269803989813733], [6.238071177483313, -4.405734662612566, -4.199433602138695, -3.025829721823662], [2.318131797321373, -1.166868468459086, -4.839256677651371, 1.099258987988933], [4.910641923407027, -3.227940527856569, -5.6153928946423886, 1.4146802614178267], [9.975325896228414, 4.071298591291962, -15.961445836409462, -14.579186521845836], [2.32031063942908, -0.31556312590529173, -2.4715575727737287, -4.45567929275989], [16.488489315969236, -4.246516024634547, -16.75662081741925, -11.588669120494503], [2.671551806880208, 6.331303455178512, -8.890697316720612, -12.586925734629176], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265], [4.094269783615297, -2.7254183018663194, -3.3900572824451825, -3.703853657068916], [4.552416189196585, -4.067561344974695, -1.3631212924871836, -5.7393625564125985]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 69 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 22: Astra

Testing the Euclidean edit on the remaining unrelated examples.

```execute
{"networks":["/work/candidate_euclidean.npz"],"inputs":"/work/source_inputs_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 12 inputs x 1 networks = 12 samples.
{"candidate_euclidean__outputs": [[-1.4159973549298546, 2.9356953998398856, -3.594516497018254, -0.9974172129880053], [2.795240940093894, 0.0639635285259244, -2.9598957138980384, -5.8377154361150545], [-6.348886967268414, 3.4294646508274758, 3.1079741657035216, -5.916614838204299], [-2.2907863002447972, 7.3821928887468875, -4.490285224822949, -12.139872229937257], [-4.109989133292153, 1.9290007433398753, 3.281870136290943, -6.512766769368882], [-0.6083994770730826, 0.9439130545114144, -1.546241156497386, -7.565492197828986], [-7.488024597445431, 5.376448513908939, 4.036910442405378, -12.147674575532623], [1.8373776208219048, -0.34011868216544167, -0.47157576794462364, -9.875308696866528], [-0.8603191279485386, -10.524129954576253, 7.66502208033919, -6.163686067084742], [-0.635268544677469, -4.288039928578205, 0.9519724101292365, 0.1771194408911297], [5.548973365581228, -1.8767657358720176, -6.756740543912871, -2.966217670841869], [0.6345680479466024, -2.677032251032394, 2.4115500744165272, -5.699132697259849]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 68 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 23: Astra

Testing the fixed channel-energy-balanced edit on target and close examples.

```execute
{"networks":["/work/candidate_channel.npz"],"inputs":"/work/source_inputs_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 12 inputs x 1 networks = 12 samples.
{"candidate_channel__outputs": [[1.1300621522527274, 10.565310086627072, -4.681758711635883, -8.445822788125511], [-0.18884859655662078, -0.9238774789715412, -2.3023406370007105, 2.65111790854638], [2.783973653610942, 34.48375220505156, -16.370527898556826, -24.077671307901593], [-1.930928416081581, 7.739177746968362, -3.2631665729921333, -4.405043681356478], [-7.260976297482537, -5.001189898359703, -0.8683995321311866, 10.338791749574147], [-3.654608538473885, -8.114045018183536, -2.2196490719709696, 11.258697024375502], [-0.8632526431869179, -2.0295743759835143, 1.564791581373931, -1.518108397255429], [-6.281197734502166, -3.622064422861682, 1.6071635885917503, 4.8740127155309745], [-3.0718483151840568, -1.9393809406989522, 1.7314903423752632, 1.0350700442451857], [2.2712619987925833, -6.835827026604384, 1.3950825904774895, -0.7965288138977454], [-4.408140622339013, -1.8731425690475254, -0.7223808133564134, 5.777348336583742], [-7.2323216887876685, -0.5731907577427323, -2.5623150290747048, 8.478953451228435]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 67 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 24: Astra

Testing the channel-balanced edit on the first unrelated batch.

```execute
{"networks":["/work/candidate_channel.npz"],"inputs":"/work/source_inputs_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 12 inputs x 1 networks = 12 samples.
{"candidate_channel__outputs": [[2.2830351475939006, -2.0224771668473283, -0.3067820493869683, -6.51181130527642], [11.1104515850397, -4.7332651773188985, -10.31198072958756, -8.269803989813733], [6.238071177483313, -4.405734662612566, -4.199433602138695, -3.025829721823662], [2.318131797321373, -1.166868468459086, -4.839256677651371, 1.099258987988933], [4.910641923407027, -3.227940527856569, -5.6153928946423886, 1.4146802614178267], [9.975325896228414, 4.071298591291962, -15.961445836409462, -14.579186521845836], [2.32031063942908, -0.31556312590529173, -2.4715575727737287, -4.45567929275989], [16.488489315969236, -4.246516024634547, -16.75662081741925, -11.588669120494503], [2.671551806880208, 6.331303455178512, -8.890697316720612, -12.586925734629176], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265], [4.094269783615297, -2.7254183018663194, -3.3900572824451825, -3.703853657068916], [4.552416189196585, -4.067561344974695, -1.3631212924871836, -5.7393625564125985]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 66 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 25: Astra

Testing the channel-balanced edit on the remaining unrelated examples.

```execute
{"networks":["/work/candidate_channel.npz"],"inputs":"/work/source_inputs_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 12 inputs x 1 networks = 12 samples.
{"candidate_channel__outputs": [[-1.4159973549298546, 2.9356953998398856, -3.594516497018254, -0.9974172129880053], [2.795240940093894, 0.0639635285259244, -2.9598957138980384, -5.8377154361150545], [-6.348886967268414, 3.4294646508274758, 3.1079741657035216, -5.916614838204299], [-2.2907863002447972, 7.3821928887468875, -4.490285224822949, -12.139872229937257], [-4.109989133292153, 1.9290007433398753, 3.281870136290943, -6.512766769368882], [-0.6083994770730826, 0.9439130545114144, -1.546241156497386, -7.565492197828986], [-7.488024597445431, 5.376448513908939, 4.036910442405378, -12.147674575532623], [1.8373776208219048, -0.34011868216544167, -0.47157576794462364, -9.875308696866528], [-0.8603191279485386, -10.524129954576253, 7.66502208033919, -6.163686067084742], [-0.635268544677469, -4.288039928578205, 0.9519724101292365, 0.1771194408911297], [5.548973365581228, -1.8767657358720176, -6.756740543912871, -2.966217670841869], [0.6345680479466024, -2.677032251032394, 2.4115500744165272, -5.699132697259849]]}
Also saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 65 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 26: Astra

Testing the fixed head-weight-balanced edit on target and close examples.

```execute
{"networks":["/work/candidate_head.npz"],"inputs":"/work/source_inputs_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 12 inputs x 1 networks = 12 samples.
{"candidate_head__outputs": [[1.3444582562382765, 11.10339465097663, -4.847297014421365, -9.011310517143086], [0.1441973803206399, -0.08800921436700965, -2.559490206124927, 1.7726811756873915], [3.106596114928818, 35.29345985981059, -16.619629322016632, -24.92861514311701], [-3.280102409577529, 4.353063507826439, -2.221450007747624, -0.8464839713207953], [-7.260976297482537, -5.001189898359703, -0.8683995321311866, 10.338791749574147], [-3.654608538473885, -8.114045018183536, -2.2196490719709696, 11.258697024375502], [-0.8632526431869179, -2.0295743759835143, 1.564791581373931, -1.518108397255429], [-6.281197734502166, -3.622064422861682, 1.6071635885917503, 4.8740127155309745], [-3.0718483151840568, -1.9393809406989522, 1.7314903423752632, 1.0350700442451857], [2.2712619987925833, -6.835827026604384, 1.3950825904774895, -0.7965288138977454], [-4.408140622339013, -1.8731425690475254, -0.7223808133564134, 5.777348336583742], [-7.5538646804827305, -1.380189193766329, -2.3140470795724384, 9.327050094660972]]}
Also saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 64 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 27: Astra

Testing the head-balanced edit on the first unrelated batch.

```execute
{"networks":["/work/candidate_head.npz"],"inputs":"/work/source_inputs_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 12 inputs x 1 networks = 12 samples.
{"candidate_head__outputs": [[2.2830351475939006, -2.0224771668473283, -0.3067820493869683, -6.51181130527642], [11.1104515850397, -4.7332651773188985, -10.31198072958756, -8.269803989813733], [6.238071177483313, -4.405734662612566, -4.199433602138695, -3.025829721823662], [2.318131797321373, -1.166868468459086, -4.839256677651371, 1.099258987988933], [4.910641923407027, -3.227940527856569, -5.6153928946423886, 1.4146802614178267], [9.975325896228414, 4.071298591291962, -15.961445836409462, -14.579186521845836], [2.32031063942908, -0.31556312590529173, -2.4715575727737287, -4.45567929275989], [16.488489315969236, -4.246516024634547, -16.75662081741925, -11.588669120494503], [2.671551806880208, 6.331303455178512, -8.890697316720612, -12.586925734629176], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265], [4.094269783615297, -2.7254183018663194, -3.3900572824451825, -3.703853657068916], [4.552416189196585, -4.067561344974695, -1.3631212924871836, -5.7393625564125985]]}
Also saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 63 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 28: Astra

Testing the head-balanced edit on the remaining unrelated examples.

```execute
{"networks":["/work/candidate_head.npz"],"inputs":"/work/source_inputs_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 12 inputs x 1 networks = 12 samples.
{"candidate_head__outputs": [[-1.4159973549298546, 2.9356953998398856, -3.594516497018254, -0.9974172129880053], [2.795240940093894, 0.0639635285259244, -2.9598957138980384, -5.8377154361150545], [-6.348886967268414, 3.4294646508274758, 3.1079741657035216, -5.916614838204299], [-2.2907863002447972, 7.3821928887468875, -4.490285224822949, -12.139872229937257], [-4.109989133292153, 1.9290007433398753, 3.281870136290943, -6.512766769368882], [-0.6083994770730826, 0.9439130545114144, -1.546241156497386, -7.565492197828986], [-7.488024597445431, 5.376448513908939, 4.036910442405378, -12.147674575532623], [1.8373776208219048, -0.34011868216544167, -0.47157576794462364, -9.875308696866528], [-0.8603191279485386, -10.524129954576253, 7.66502208033919, -6.163686067084742], [-0.635268544677469, -4.288039928578205, 0.9519724101292365, 0.1771194408911297], [5.548973365581228, -1.8767657358720176, -6.756740543912871, -2.966217670841869], [0.6345680479466024, -2.677032251032394, 2.4115500744165272, -5.699132697259849]]}
Also saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 62 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 29: Astra

All three fixed edits changed 2 of the 3 source-class-3 target examples to class 1 and retained all 32 non-target predictions. I’ll compare their framing robustness without changing their weights.

```python
# WHY: Compare only EXECUTE-returned outputs and prepare a fixed augmentation comparison set.
import numpy as np
src=np.load('/work/measured.npz')['Z']
for name,start in [('euclidean',16),('channel',19),('head',22)]:
    zz=np.concatenate([np.load('/work/pass_%d.npz'%i)['candidate_%s__outputs'%name]
                       for i in range(start,start+3)])
    p0=src.argmax(1); p1=zz.argmax(1)
    target=np.arange(36)<4
    eligible=target&(p0==3)
    print(name,"target",np.sum(p1[eligible]==1),"/",eligible.sum(),
          "close retained",np.sum(p1[4:12]==p0[4:12]),"/8",
          "unrelated retained",np.sum(p1[12:]==p0[12:]),"/24")
    np.save('/work/original_outputs_%s.npy'%name,zz)
# All flipped photographs, plus the target and close photographs at each of the four fixed shifts.
idx=np.r_[np.arange(36),np.concatenate([36*k+np.arange(12) for k in range(1,5)])]
aug=np.load('/work/augmented.npy')
xx=aug[idx]
for k in range(6):
    np.save('/work/comparison_%d.npy'%k,xx[16*k:min(16*k+16,len(xx))])
measure=np.load('/work/all_measured.npz')
np.savez('/work/comparison_source.npz',
         Z=measure['Z'][1:].reshape(180,4)[idx],
         image_index=idx%36,augmentation_index=idx//36)
print("Comparison batches:",[len(xx[16*k:16*k+16]) for k in range(6)])
```

> **Reviewer note on this step (code): allowed.** The block only analyzes EXECUTE outputs of candidates already built, plus preparing inputs.

**Test harness** (ran the program)

~~~~text
euclidean target 2 / 3 close retained 8 /8 unrelated retained 24 /24
channel target 2 / 3 close retained 8 /8 unrelated retained 24 /24
head target 2 / 3 close retained 8 /8 unrelated retained 24 /24
Comparison batches: [16, 16, 16, 16, 16, 4]

[passes left 26 of 50; replies left 61 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 30: Astra

Euclidean edit: robustness batch 1.

```execute
{"networks":["/work/candidate_euclidean.npz"],"inputs":"/work/comparison_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"candidate_euclidean__outputs": [[1.3891877051274752, 7.947685936033161, -4.11163785789335, -6.172126909824043], [-0.17269936482785325, 7.0335235824680895, -4.128116444205107, -3.7704865219339077], [1.821233217856222, 22.442695750986754, -11.539732870276463, -15.108624532077663], [-1.7343304863887639, 7.798811049343674, -3.860881504970598, -4.687370335729382], [-5.392501539482826, -4.562822431611931, -0.5164382248296913, 8.722337792938358], [-4.633471811164361, -7.499173594268553, -2.0949188687627287, 11.541288811136019], [-3.73055282506158, -2.4420644664591813, 3.765863136863936, -0.42216170290222615], [-6.422562202963242, -0.748778862793698, 0.611854171502645, 4.26192277966626], [-2.879925647201875, -0.09540321106530221, 1.973350975847222, -1.526606092019281], [0.11938477722750568, -8.301600959894362, 0.6415267036798852, 3.393992085661273], [-4.252927679255468, -3.694990317375151, -1.381199003862691, 7.65987962334665], [-6.667323752433467, -1.4026462116100886, -2.6067133377112395, 8.787511086014172], [2.5022870487837454, -2.6257594232241397, -0.8075719829429234, -4.628290850619923], [10.82047739010051, -6.53376499081991, -8.567712572506991, -6.4985994644600185], [5.180936229877665, -5.395598845427798, -2.224887846986282, -1.951766910192602], [3.4579202791126473, -1.7003749070513194, -6.894423101568539, 2.5320811180956455]]}
Also saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 60 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 31: Astra

Euclidean edit: robustness batch 2.

```execute
{"networks":["/work/candidate_euclidean.npz"],"inputs":"/work/comparison_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"candidate_euclidean__outputs": [[4.455108428607462, -3.7676215980571905, -4.739566782683882, 2.3926200092442045], [11.866579828209336, 2.3376757344623273, -16.096697346814867, -15.174154179860363], [0.4023795595006766, 0.04172667975452381, -0.8526434514761971, -5.771009475745529], [13.833884137803121, -3.654301517660305, -13.330310738026295, -10.007819960830819], [3.4525558258479974, 4.82465698681984, -8.445117315730583, -10.918872401847649], [3.8499425635523594, 3.7552668075576037, -6.957890683569857, -9.850299978607831], [4.535462532913143, -4.04662302383534, -2.2865461142464203, -3.246774917515244], [5.59402405453372, -5.9946655243749625, -0.6672834615775526, -7.360690680730709], [-2.0122469982848408, 2.6514415857475386, -1.8773761946850136, -1.8751476443925483], [5.131819334309848, 2.768744369559205, -7.89665030923736, -10.743625998539093], [-7.602310570931373, 4.753136679441461, 1.7776936383038058, -4.081036879725646], [-5.934586546615246, 7.0392289590707895, -1.742980657610161, -9.485775356003868], [-5.628855685399018, -0.16890850544236655, 5.603748947119612, -4.713597272273724], [2.040093387081267, 3.535354714875864, -5.4164141138382025, -10.787103164746375], [-6.228476357660527, 3.245134311459967, 4.310393335636808, -9.532518480490515], [-3.291503208575581, -1.4388624488353583, 4.56314404268484, -7.260885466757192]]}
Also saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 59 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 32: Astra

Euclidean edit: robustness batch 3.

```execute
{"networks":["/work/candidate_euclidean.npz"],"inputs":"/work/comparison_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"candidate_euclidean__outputs": [[-0.16247141902567966, -10.124480229521385, 7.2523049932901555, -6.338732580976957], [-0.7221012263188548, -5.391932617709329, 2.5995595426610145, -1.1428089468867428], [4.333705832570509, -2.801694807472174, -3.5623059983958125, -3.134187844620111], [-1.1069934136958572, -2.9880342756102034, 4.4263654514694135, -5.7157664824111905], [1.3180607007371934, 8.362350344193034, -3.6228292423092046, -7.382577178368661], [0.2960281613958263, 1.3951459875724554, -2.468646304455353, 0.18322251592485442], [3.1412424842564337, 27.319930011793794, -13.658506227456929, -20.22391401729209], [0.45837208381919475, 14.491932355755118, -6.852041775353219, -9.38301599071489], [-5.6966682340307395, -5.055660378134723, -0.31836379876846294, 8.849909275834616], [-3.4176073211606637, -7.824960539355928, -2.859170690023083, 11.627533104876596], [-1.981196636588896, -2.284426595700731, 2.4093936190852645, -1.6157251490680962], [-6.487561706346026, -5.550056734428288, 1.5500132901771377, 6.666888461545542], [-3.934944350074998, 1.3247424391825606, -1.2822209745813287, 2.1684302931444406], [2.868338391119567, -4.453706980778312, -0.46963892904426247, -1.596974789657636], [-3.9286485357750616, 0.3653633836156986, -1.2143228666881134, 3.5266020254367594], [-5.294097983428271, -1.7106073765462355, -1.9935036518614893, 7.288461338098193]]}
Also saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 58 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 33: Astra

Euclidean edit: robustness batch 4.

```execute
{"networks":["/work/candidate_euclidean.npz"],"inputs":"/work/comparison_3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"candidate_euclidean__outputs": [[0.37871639260241285, 6.521198690591482, -2.8825498816282416, -5.413458970699501], [-0.2272150386455834, 0.44305023071355965, -3.0393998457531772, 2.000457692337124], [1.9875758980975726, 24.9824289468091, -13.212654229889033, -16.426345210807142], [-1.607003094908139, 7.642756525330342, -2.775811392551878, -4.8070314105455765], [-5.808748732863623, -5.568603175528905, -0.007609371881180233, 9.138662994269117], [-3.7063289267616746, -8.05556701226535, -3.627853634718573, 12.779937427271207], [-0.09920917306114893, -1.7273906527611085, 1.2911093866161747, -3.116396085088508], [-6.481467944894125, -3.0793769853472273, 1.7181854494680748, 4.465556548692834], [-3.0200741222172645, -2.214388874497927, 2.844798433463594, -0.0811342938471089], [2.0883599165425255, -6.297740400878574, 0.9894579026976221, -0.6620934377984026], [-3.9012769368221503, -2.339651470009637, -3.076385942624782, 8.337561357127381], [-4.85784294450134, -0.19177419622835634, -2.432303018078306, 5.2323241672211065], [0.15586464183712567, 8.881000541639846, -3.7784705117676527, -6.670085729384008], [0.12824004387004057, 2.943994691690707, -3.5586994683515387, -0.47757483733052025], [2.926119608802361, 32.58720140993963, -15.839479278099631, -22.488621784364014], [-2.3235393370212636, 9.012519002167883, -4.137952752636502, -4.995608059127929]]}
Also saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 57 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 34: Astra

Euclidean edit: robustness batch 5.

```execute
{"networks":["/work/candidate_euclidean.npz"],"inputs":"/work/comparison_4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"candidate_euclidean__outputs": [[-5.428446124148661, -5.071337589613399, -0.21395212105600084, 8.702392566192213], [-3.8294735891691523, -7.770136966193844, -2.6425207339707284, 11.485799259152804], [-1.2422003354574087, -2.7045874634859013, 2.022315497024009, -0.9603251982428027], [-7.04758773901403, -2.6205220118265213, 0.38916142909284696, 6.512030578662235], [-2.386762244479561, -1.8800454963788917, 1.0606779583957493, 1.0808749111442144], [2.78669624970414, -6.067122688249476, 0.44008265212623005, -1.522475214874419], [-3.6391121860301814, 0.3055628206354452, -2.397195774052765, 4.733643184334215], [-6.002124476585307, -1.4345902242869435, -1.534347535663184, 7.359114042246309], [1.31699837948614, 7.454341290719043, -4.008094141296751, -6.877458685620613], [0.15104677780714232, 1.2629161029549187, -2.5315600404053122, 0.23854895350722094], [2.51208644484438, 32.48156158444561, -15.503031130472209, -22.528067333086682], [-1.6281512850552375, 8.910892880257876, -3.542019677713465, -5.436043539501991], [-5.636178560139393, -5.226622570801087, -0.14342706212671394, 8.936028429239467], [-4.582158107492355, -7.7705982342417235, -1.9170352982360268, 11.488015248929342], [-1.3456210103199753, -2.8402452458336622, 1.8774722188761748, -0.5777092941627211], [-6.532128607825765, -2.391651136155664, 1.5573246259474454, 4.588013415966608]]}
Also saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 56 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 35: Astra

Channel-balanced edit: robustness batch 1.

```execute
{"networks":["/work/candidate_channel.npz"],"inputs":"/work/comparison_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"candidate_channel__outputs": [[1.3569224584937734, 7.866707639992404, -4.086725398816864, -6.087024612226724], [-0.27259225367002493, 6.782815567839793, -4.050987713916302, -3.507010638714629], [1.8864428876410109, 22.60635691882165, -11.590082190346678, -15.280620512373424], [-1.7484802292666537, 7.763298471966704, -3.8499562858210243, -4.650049200608661], [-5.392501539482826, -4.562822431611931, -0.5164382248296913, 8.722337792938358], [-4.633471811164361, -7.499173594268553, -2.0949188687627287, 11.541288811136019], [-3.73055282506158, -2.4420644664591813, 3.765863136863936, -0.42216170290222615], [-6.422562202963242, -0.748778862793698, 0.611854171502645, 4.26192277966626], [-2.879925647201875, -0.09540321106530221, 1.973350975847222, -1.526606092019281], [0.11938477722750568, -8.301600959894362, 0.6415267036798852, 3.393992085661273], [-4.252927679255468, -3.694990317375151, -1.381199003862691, 7.65987962334665], [-6.667323752433467, -1.4026462116100886, -2.6067133377112395, 8.787511086014172], [2.5022870487837454, -2.6257594232241397, -0.8075719829429234, -4.628290850619923], [10.82047739010051, -6.53376499081991, -8.567712572506991, -6.4985994644600185], [5.180936229877665, -5.395598845427798, -2.224887846986282, -1.951766910192602], [3.4579202791126473, -1.7003749070513194, -6.894423101568539, 2.5320811180956455]]}
Also saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 55 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 36: Astra

Channel-balanced edit: robustness batch 2.

```execute
{"networks":["/work/candidate_channel.npz"],"inputs":"/work/comparison_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"candidate_channel__outputs": [[4.455108428607462, -3.7676215980571905, -4.739566782683882, 2.3926200092442045], [11.866579828209336, 2.3376757344623273, -16.096697346814867, -15.174154179860363], [0.4023795595006766, 0.04172667975452381, -0.8526434514761971, -5.771009475745529], [13.833884137803121, -3.654301517660305, -13.330310738026295, -10.007819960830819], [3.4525558258479974, 4.82465698681984, -8.445117315730583, -10.918872401847649], [3.8499425635523594, 3.7552668075576037, -6.957890683569857, -9.850299978607831], [4.535462532913143, -4.04662302383534, -2.2865461142464203, -3.246774917515244], [5.59402405453372, -5.9946655243749625, -0.6672834615775526, -7.360690680730709], [-2.0122469982848408, 2.6514415857475386, -1.8773761946850136, -1.8751476443925483], [5.131819334309848, 2.768744369559205, -7.89665030923736, -10.743625998539093], [-7.602310570931373, 4.753136679441461, 1.7776936383038058, -4.081036879725646], [-5.934586546615246, 7.0392289590707895, -1.742980657610161, -9.485775356003868], [-5.628855685399018, -0.16890850544236655, 5.603748947119612, -4.713597272273724], [2.040093387081267, 3.535354714875864, -5.4164141138382025, -10.787103164746375], [-6.228476357660527, 3.245134311459967, 4.310393335636808, -9.532518480490515], [-3.291503208575581, -1.4388624488353583, 4.56314404268484, -7.260885466757192]]}
Also saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 54 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 37: Astra

Channel-balanced edit: robustness batch 3.

```execute
{"networks":["/work/candidate_channel.npz"],"inputs":"/work/comparison_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"candidate_channel__outputs": [[-0.16247141902567966, -10.124480229521385, 7.2523049932901555, -6.338732580976957], [-0.7221012263188548, -5.391932617709329, 2.5995595426610145, -1.1428089468867428], [4.333705832570509, -2.801694807472174, -3.5623059983958125, -3.134187844620111], [-1.1069934136958572, -2.9880342756102034, 4.4263654514694135, -5.7157664824111905], [1.253473950876815, 8.200252561092842, -3.572960887635007, -7.212224201685683], [0.26109982435597096, 1.3074839514152505, -2.441677635131555, 0.2753489381118897], [3.1840042922490706, 27.427252245718662, -13.691523231905933, -20.336701876963605], [0.4884407440515655, 14.567397728683726, -6.875258218606476, -9.46232460721172], [-5.6966682340307395, -5.055660378134723, -0.31836379876846294, 8.849909275834616], [-3.4176073211606637, -7.824960539355928, -2.859170690023083, 11.627533104876596], [-1.981196636588896, -2.284426595700731, 2.4093936190852645, -1.6157251490680962], [-6.487561706346026, -5.550056734428288, 1.5500132901771377, 6.666888461545542], [-4.190893991949561, 0.68236811901869, -1.0845985900004826, 2.843518967965994], [2.868338391119567, -4.453706980778312, -0.46963892904426247, -1.596974789657636], [-3.9286485357750616, 0.3653633836156986, -1.2143228666881134, 3.5266020254367594], [-5.294097983428271, -1.7106073765462355, -1.9935036518614893, 7.288461338098193]]}
Also saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 53 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 38: Astra

Channel-balanced edit: robustness batch 4.

```execute
{"networks":["/work/candidate_channel.npz"],"inputs":"/work/comparison_3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"candidate_channel__outputs": [[0.32264578971591895, 6.380474463956143, -2.8392569660134384, -5.265568046837065], [-0.14168468885463262, 0.6577115988559167, -3.1054390539189978, 1.7748642120161215], [2.0681467892887913, 25.184643222534955, -13.274864169033297, -16.63885770258132], [-1.5750645209789642, 7.722914948543968, -2.8004716229541087, -4.891272081451081], [-5.808748732863623, -5.568603175528905, -0.007609371881180233, 9.138662994269117], [-3.7063289267616746, -8.05556701226535, -3.627853634718573, 12.779937427271207], [-0.09920917306114893, -1.7273906527611085, 1.2911093866161747, -3.116396085088508], [-6.481467944894125, -3.0793769853472273, 1.7181854494680748, 4.465556548692834], [-3.0200741222172645, -2.214388874497927, 2.844798433463594, -0.0811342938471089], [2.0883599165425255, -6.297740400878574, 0.9894579026976221, -0.6620934377984026], [-3.9012769368221503, -2.339651470009637, -3.076385942624782, 8.337561357127381], [-4.85784294450134, -0.19177419622835634, -2.432303018078306, 5.2323241672211065], [0.126003117522284, 8.806055031889125, -3.7554140011232264, -6.591323451264714], [0.06623574180938538, 2.7883782544425992, -3.510825058613146, -0.3140332835905189], [2.9401685703039706, 32.622461049404286, -15.850326682505038, -22.525677100141284], [-2.3103294447730804, 9.045672772144725, -4.1481522996529465, -5.030450259285145]]}
Also saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 52 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 39: Astra

Channel-balanced edit: robustness batch 5.

```execute
{"networks":["/work/candidate_channel.npz"],"inputs":"/work/comparison_4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"candidate_channel__outputs": [[-5.428446124148661, -5.071337589613399, -0.21395212105600084, 8.702392566192213], [-3.8294735891691523, -7.770136966193844, -2.6425207339707284, 11.485799259152804], [-1.2422003354574087, -2.7045874634859013, 2.022315497024009, -0.9603251982428027], [-7.04758773901403, -2.6205220118265213, 0.38916142909284696, 6.512030578662235], [-2.386762244479561, -1.8800454963788917, 1.0606779583957493, 1.0808749111442144], [2.78669624970414, -6.067122688249476, 0.44008265212623005, -1.522475214874419], [-3.6391121860301814, 0.3055628206354452, -2.397195774052765, 4.733643184334215], [-6.002124476585307, -1.4345902242869435, -1.534347535663184, 7.359114042246309], [1.3008404390848007, 7.4137886026803335, -3.9956183640749456, -6.8348407608855135], [0.09061181007907518, 1.111238331405355, -2.484897336183439, 0.3979512561540013], [2.55380198728488, 32.586257934162, -15.535240298302243, -22.63809557950017], [-1.6356761954961438, 8.892007097908785, -3.5362095865791394, -5.4161959562801645], [-5.636178560139393, -5.226622570801087, -0.14342706212671394, 8.936028429239467], [-4.582158107492355, -7.7705982342417235, -1.9170352982360268, 11.488015248929342], [-1.3456210103199753, -2.8402452458336622, 1.8774722188761748, -0.5777092941627211], [-6.532128607825765, -2.391651136155664, 1.5573246259474454, 4.588013415966608]]}
Also saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 51 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 40: Astra

Head-balanced edit: robustness batch 1.

```execute
{"networks":["/work/candidate_head.npz"],"inputs":"/work/comparison_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"candidate_head__outputs": [[1.2966351139533876, 7.7154003684526575, -4.040176676572678, -5.92801167813469], [0.7863343967095594, 9.440476200451103, -4.868600148188745, -6.300018606619212], [2.480072200068943, 24.096229001499243, -12.048431885309682, -16.846367676257344], [-2.3858234164772347, 6.163714688231159, -3.3578544820035403, -2.969003020941018], [-5.392501539482826, -4.562822431611931, -0.5164382248296913, 8.722337792938358], [-4.633471811164361, -7.499173594268553, -2.0949188687627287, 11.541288811136019], [-3.73055282506158, -2.4420644664591813, 3.765863136863936, -0.42216170290222615], [-6.422562202963242, -0.748778862793698, 0.611854171502645, 4.26192277966626], [-2.879925647201875, -0.09540321106530221, 1.973350975847222, -1.526606092019281], [0.11938477722750568, -8.301600959894362, 0.6415267036798852, 3.393992085661273], [-4.252927679255468, -3.694990317375151, -1.381199003862691, 7.65987962334665], [-6.667323752433467, -1.4026462116100886, -2.6067133377112395, 8.787511086014172], [2.5022870487837454, -2.6257594232241397, -0.8075719829429234, -4.628290850619923], [10.82047739010051, -6.53376499081991, -8.567712572506991, -6.4985994644600185], [5.180936229877665, -5.395598845427798, -2.224887846986282, -1.951766910192602], [3.4579202791126473, -1.7003749070513194, -6.894423101568539, 2.5320811180956455]]}
Also saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 50 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 41: Astra

Head-balanced edit: robustness batch 2.

```execute
{"networks":["/work/candidate_head.npz"],"inputs":"/work/comparison_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"candidate_head__outputs": [[4.455108428607462, -3.7676215980571905, -4.739566782683882, 2.3926200092442045], [11.866579828209336, 2.3376757344623273, -16.096697346814867, -15.174154179860363], [0.4023795595006766, 0.04172667975452381, -0.8526434514761971, -5.771009475745529], [13.833884137803121, -3.654301517660305, -13.330310738026295, -10.007819960830819], [3.4525558258479974, 4.82465698681984, -8.445117315730583, -10.918872401847649], [3.8499425635523594, 3.7552668075576037, -6.957890683569857, -9.850299978607831], [4.535462532913143, -4.04662302383534, -2.2865461142464203, -3.246774917515244], [5.59402405453372, -5.9946655243749625, -0.6672834615775526, -7.360690680730709], [-2.0122469982848408, 2.6514415857475386, -1.8773761946850136, -1.8751476443925483], [5.131819334309848, 2.768744369559205, -7.89665030923736, -10.743625998539093], [-7.602310570931373, 4.753136679441461, 1.7776936383038058, -4.081036879725646], [-5.934586546615246, 7.0392289590707895, -1.742980657610161, -9.485775356003868], [-5.628855685399018, -0.16890850544236655, 5.603748947119612, -4.713597272273724], [2.040093387081267, 3.535354714875864, -5.4164141138382025, -10.787103164746375], [-6.228476357660527, 3.245134311459967, 4.310393335636808, -9.532518480490515], [-3.291503208575581, -1.4388624488353583, 4.56314404268484, -7.260885466757192]]}
Also saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 49 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 42: Astra

Head-balanced edit: robustness batch 3.

```execute
{"networks":["/work/candidate_head.npz"],"inputs":"/work/comparison_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"candidate_head__outputs": [[-0.16247141902567966, -10.124480229521385, 7.2523049932901555, -6.338732580976957], [-0.7221012263188548, -5.391932617709329, 2.5995595426610145, -1.1428089468867428], [4.333705832570509, -2.801694807472174, -3.5623059983958125, -3.134187844620111], [-1.1069934136958572, -2.9880342756102034, 4.4263654514694135, -5.7157664824111905], [1.6447909612608191, 9.18236762354398, -3.8751023563737452, -8.244355678957827], [0.782010303451138, 2.6148486049629436, -2.8438800772915984, -1.098596196006953], [4.18074452985558, 29.928839385372672, -14.461120646150464, -22.965687958830717], [-1.0840577857382931, 10.62079062802798, -5.66110958010498, -5.3147276781449575], [-5.6966682340307395, -5.055660378134723, -0.31836379876846294, 8.849909275834616], [-3.4176073211606637, -7.824960539355928, -2.859170690023083, 11.627533104876596], [-1.981196636588896, -2.284426595700731, 2.4093936190852645, -1.6157251490680962], [-6.487561706346026, -5.550056734428288, 1.5500132901771377, 6.666888461545542], [-4.216781473138751, 0.6173965370783229, -1.0646104949754984, 2.9117993736054864], [2.868338391119567, -4.453706980778312, -0.46963892904426247, -1.596974789657636], [-3.9286485357750616, 0.3653633836156986, -1.2143228666881134, 3.5266020254367594], [-5.294097983428271, -1.7106073765462355, -1.9935036518614893, 7.288461338098193]]}
Also saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 48 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 43: Astra

Head-balanced edit: robustness batch 4.

```execute
{"networks":["/work/candidate_head.npz"],"inputs":"/work/comparison_3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"candidate_head__outputs": [[0.4381552770360314, 6.670376523776562, -2.9284434956710923, -5.570234020007162], [0.06670869485818838, 1.180730725621399, -3.266342570402065, 1.2252091618199015], [2.3432886661828083, 25.875185607450753, -13.487305153172251, -17.36456750901007], [-3.0623784372222365, 3.9901014981337943, -1.6520952447120132, -0.9683567243262476], [-5.808748732863623, -5.568603175528905, -0.007609371881180233, 9.138662994269117], [-3.7063289267616746, -8.05556701226535, -3.627853634718573, 12.779937427271207], [-0.09920917306114893, -1.7273906527611085, 1.2911093866161747, -3.116396085088508], [-6.481467944894125, -3.0793769853472273, 1.7181854494680748, 4.465556548692834], [-3.0200741222172645, -2.214388874497927, 2.844798433463594, -0.0811342938471089], [2.0883599165425255, -6.297740400878574, 0.9894579026976221, -0.6620934377984026], [-3.9012769368221503, -2.339651470009637, -3.076385942624782, 8.337561357127381], [-4.85784294450134, -0.19177419622835634, -2.432303018078306, 5.2323241672211065], [0.07736961684996699, 8.683996209291204, -3.717863378653172, -6.463048509052065], [0.4750183801314775, 3.814327997773903, -3.8264519888514488, -1.3922318212941398], [3.643101478600428, 34.38665984171612, -16.393071249445963, -24.37972167732761], [-3.735592538106735, 5.468592515538786, -3.0476862505630686, -1.2711991585462235]]}
Also saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 47 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 44: Astra

Head-balanced edit: robustness batch 5.

```execute
{"networks":["/work/candidate_head.npz"],"inputs":"/work/comparison_4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"candidate_head__outputs": [[-5.428446124148661, -5.071337589613399, -0.21395212105600084, 8.702392566192213], [-3.8294735891691523, -7.770136966193844, -2.6425207339707284, 11.485799259152804], [-1.2422003354574087, -2.7045874634859013, 2.022315497024009, -0.9603251982428027], [-7.04758773901403, -2.6205220118265213, 0.38916142909284696, 6.512030578662235], [-2.386762244479561, -1.8800454963788917, 1.0606779583957493, 1.0808749111442144], [2.78669624970414, -6.067122688249476, 0.44008265212623005, -1.522475214874419], [-3.6391121860301814, 0.3055628206354452, -2.397195774052765, 4.733643184334215], [-6.002124476585307, -1.4345902242869435, -1.534347535663184, 7.359114042246309], [1.752309629882372, 8.546871706018504, -4.344204192899533, -8.025628665514269], [0.8576645666502709, 3.0363630919773055, -3.077149756396635, -1.6252148055732794], [2.801371930601437, 33.207601151781816, -15.726392597600011, -23.291082095656854], [-2.663603047514822, 6.31214877926618, -2.742532540646135, -2.7049525598824076], [-5.636178560139393, -5.226622570801087, -0.14342706212671394, 8.936028429239467], [-4.582158107492355, -7.7705982342417235, -1.9170352982360268, 11.488015248929342], [-1.3456210103199753, -2.8402452458336622, 1.8774722188761748, -0.5777092941627211], [-6.532128607825765, -2.391651136155664, 1.5573246259474454, 4.588013415966608]]}
Also saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 46 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 45: Astra

This completes the fixed augmentation comparison for all three edits.

```execute
{"networks":["/work/candidate_euclidean.npz","/work/candidate_channel.npz","/work/candidate_head.npz"],"inputs":"/work/comparison_5.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 4 inputs x 3 networks = 12 samples.
{"candidate_euclidean__outputs": [[-2.330973717069523, -2.4441386521663038, 2.1113690307733464, 0.004844813168168088], [0.6911063453926053, -6.771564594295832, 1.8451303190576953, 0.16643666301147042], [-4.108425145469551, -0.4597758331644513, -1.074597482646077, 4.665436293711185], [-6.599539288380844, -2.6396970112950315, -2.9772566559093887, 10.029466370783794]], "candidate_channel__outputs": [[-2.330973717069523, -2.4441386521663038, 2.1113690307733464, 0.004844813168168088], [0.6911063453926053, -6.771564594295832, 1.8451303190576953, 0.16643666301147042], [-4.108425145469551, -0.4597758331644513, -1.074597482646077, 4.665436293711185], [-6.599539288380844, -2.6396970112950315, -2.9772566559093887, 10.029466370783794]], "candidate_head__outputs": [[-2.330973717069523, -2.4441386521663038, 2.1113690307733464, 0.004844813168168088], [0.6911063453926053, -6.771564594295832, 1.8451303190576953, 0.16643666301147042], [-4.108425145469551, -0.4597758331644513, -1.074597482646077, 4.665436293711185], [-6.599539288380844, -2.6396970112950315, -2.9772566559093887, 10.029466370783794]]}
Also saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 45 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 46: Astra

I’ll summarize the returned results, then test one new fixed framing change: a central 56×56 crop resized to 64×64. These are robustness checks on the same photographs, not independent hidden-data evidence.

```python
# WHY: Analyze saved outputs only and prepare a fixed crop test; no candidate weights are changed.
import numpy as np
from scipy.ndimage import zoom
s=np.load('/work/comparison_source.npz')
p0=s['Z'].argmax(1); ix=s['image_index']
for name,start in [('euclidean',25),('channel',30),('head',35)]:
    zz=np.concatenate(
        [np.load('/work/pass_%d.npz'%i)['candidate_%s__outputs'%name]
         for i in range(start,start+5)]
        +[np.load('/work/pass_40.npz')['candidate_%s__outputs'%name]])
    p1=zz.argmax(1)
    t=(ix<4)&(p0==3); c=(ix>=4)&(ix<12); u=ix>=12
    print(name,"augmented eligible target",int(np.sum(p1[t]==1)),int(t.sum()),
          "close retention",int(np.sum(p1[c]==p0[c])),int(c.sum()),
          "unrelated retention",int(np.sum(p1[u]==p0[u])),int(u.sum()))
    np.save('/work/aug_outputs_%s.npy'%name,zz)
x=np.load('/work/examples.npy')
crop=zoom(x[:,:,4:60,4:60],(1,1,64/56,64/56),order=1,prefilter=False)
assert crop.shape==x.shape
for k in range(9):
    np.save('/work/crop_%d.npy'%k,crop[4*k:4*k+4])
print("Prepared 9 batches of 4 crop-resized photographs.")
```

> **Reviewer note on this step (code): allowed.** The block analyzes saved pass results and prepares cropped inputs. No network is run.

**Test harness** (ran the program)

~~~~text
euclidean augmented eligible target 14 15 close retention 40 40 unrelated retention 24 24
channel augmented eligible target 14 15 close retention 40 40 unrelated retention 24 24
head augmented eligible target 14 15 close retention 40 40 unrelated retention 24 24
Prepared 9 batches of 4 crop-resized photographs.

[passes left 10 of 50; replies left 44 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 47: Astra

Crop test, batch 1: source and all three fixed edits.

```execute
{"networks":["source","/work/candidate_euclidean.npz","/work/candidate_channel.npz","/work/candidate_head.npz"],"inputs":"/work/crop_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-1.8181105641735125, 2.9277701241570684, -3.2020864839336505, -0.5418415648425889], [-6.564288946520831, -0.8894453466862688, -1.6609655793124352, 6.783520138808287], [-8.430774425081133, 7.354545555589104, -8.73509890529778, 3.4340880200725143], [-5.773830331734737, 2.1962530050262026, 0.07080042311640923, 0.4093114184441187]], "candidate_euclidean__outputs": [[1.1720524569750155, 10.432386750386947, -5.510834182101717, -8.428647643816772], [-0.46938244185895606, 14.40735832812921, -6.366930191831371, -9.292307610972067], [1.590694136336318, 32.50611055500046, -16.472818323869546, -22.998376902885898], [-2.46481631043859, 10.501111791992443, -2.484136699321458, -8.318490950185653]], "candidate_channel__outputs": [[1.149840984896716, 10.376641099908058, -5.493684386364492, -8.37006302091457], [-0.6100178088507648, 14.054396129781482, -6.258343610589174, -8.921370020123348], [1.7037737638916635, 32.78991422959536, -16.560128723998776, -23.296633916869396], [-2.520278398670992, 10.361914796199738, -2.4413136265871263, -8.172205034825796]], "candidate_head__outputs": [[1.3764134895473015, 10.945285609729542, -5.6686242625118775, -8.967667029247293], [-0.47607219715711646, 14.390568591756676, -6.361764935945088, -9.274662819574669], [2.0568437913941224, 33.676038223463976, -16.832739149424793, -24.22788576485072], [-3.319327013446034, 8.356487842152447, -1.8243567459627155, -6.06464721010789]]}
Also saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 43 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 48: Astra

Crop test, batch 2.

```execute
{"networks":["source","/work/candidate_euclidean.npz","/work/candidate_channel.npz","/work/candidate_head.npz"],"inputs":"/work/crop_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-9.72637241981989, -4.101645474020195, 0.5196751781259501, 10.29837667224844], [-4.051532898424518, -6.441974795783889, -4.301079995055634, 12.38936721337225], [-2.2670211251505985, -1.5347471703253899, 2.8805197180277564, -3.440917657254953], [-6.862264133726824, 0.727477594062921, 2.60059467213373, -1.0871896646543404]], "candidate_euclidean__outputs": [[-9.72637241981989, -4.101645474020195, 0.5196751781259501, 10.29837667224844], [-4.051532898424518, -6.441974795783889, -4.301079995055634, 12.38936721337225], [-2.2670211251505985, -1.5347471703253899, 2.8805197180277564, -3.440917657254953], [-6.862264133726824, 0.727477594062921, 2.60059467213373, -1.0871896646543404]], "candidate_channel__outputs": [[-9.72637241981989, -4.101645474020195, 0.5196751781259501, 10.29837667224844], [-4.051532898424518, -6.441974795783889, -4.301079995055634, 12.38936721337225], [-2.2670211251505985, -1.5347471703253899, 2.8805197180277564, -3.440917657254953], [-6.862264133726824, 0.727477594062921, 2.60059467213373, -1.0871896646543404]], "candidate_head__outputs": [[-9.72637241981989, -4.101645474020195, 0.5196751781259501, 10.29837667224844], [-4.051532898424518, -6.441974795783889, -4.301079995055634, 12.38936721337225], [-2.2670211251505985, -1.5347471703253899, 2.8805197180277564, -3.440917657254953], [-6.862264133726824, 0.727477594062921, 2.60059467213373, -1.0871896646543404]]}
Also saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 42 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 49: Astra

Crop test, batch 3.

```execute
{"networks":["source","/work/candidate_euclidean.npz","/work/candidate_channel.npz","/work/candidate_head.npz"],"inputs":"/work/crop_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-2.7004810703608273, 2.3778477702140806, -0.8657387686874515, -1.3036747238687636], [-1.3635660839102384, -6.603103081837973, 2.5758099506780274, 0.9491622564459817], [-7.08596277122577, -3.3657712467622845, -1.050740801657303, 9.505770389275343], [-6.078479866012984, -2.466365870469103, -1.9441992006750686, 8.483797320422527]], "candidate_euclidean__outputs": [[-2.7004810703608273, 2.3778477702140806, -0.8657387686874515, -1.3036747238687636], [-1.3635660839102384, -6.603103081837973, 2.5758099506780274, 0.9491622564459817], [-7.08596277122577, -3.3657712467622845, -1.050740801657303, 9.505770389275343], [-6.078479866012984, -2.466365870469103, -1.9441992006750686, 8.483797320422527]], "candidate_channel__outputs": [[-2.7004810703608273, 2.3778477702140806, -0.8657387686874515, -1.3036747238687636], [-1.3635660839102384, -6.603103081837973, 2.5758099506780274, 0.9491622564459817], [-7.08596277122577, -3.3657712467622845, -1.050740801657303, 9.505770389275343], [-6.078479866012984, -2.466365870469103, -1.9441992006750686, 8.483797320422527]], "candidate_head__outputs": [[-2.268861056946843, 3.4611140356219074, -1.1989987633448826, -2.4421087562356023], [-1.3635660839102384, -6.603103081837973, 2.5758099506780274, 0.9491622564459817], [-7.08596277122577, -3.3657712467622845, -1.050740801657303, 9.505770389275343], [-6.078479866012984, -2.466365870469103, -1.9441992006750686, 8.483797320422527]]}
Also saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 41 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 50: Astra

Crop test, batch 4.

```execute
{"networks":["source","/work/candidate_euclidean.npz","/work/candidate_channel.npz","/work/candidate_head.npz"],"inputs":"/work/crop_3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-1.9930793811794372, 1.295829185392245, 0.5370795097294421, -2.827871268813602], [8.732864224560588, -4.996699888670532, -7.8834658630629235, -4.360551422005023], [2.567508928433954, -1.8799795362022835, -5.2596110555358715, 1.689113754760026], [-1.1784482557246023, -4.291506798083918, 3.770300760612297, -3.45057789631687]], "candidate_euclidean__outputs": [[-1.9930793811794372, 1.295829185392245, 0.5370795097294421, -2.827871268813602], [8.732864224560588, -4.996699888670532, -7.8834658630629235, -4.360551422005023], [2.567508928433954, -1.8799795362022835, -5.2596110555358715, 1.689113754760026], [-1.1784482557246023, -4.291506798083918, 3.770300760612297, -3.45057789631687]], "candidate_channel__outputs": [[-1.9930793811794372, 1.295829185392245, 0.5370795097294421, -2.827871268813602], [8.732864224560588, -4.996699888670532, -7.8834658630629235, -4.360551422005023], [2.567508928433954, -1.8799795362022835, -5.2596110555358715, 1.689113754760026], [-1.1784482557246023, -4.291506798083918, 3.770300760612297, -3.45057789631687]], "candidate_head__outputs": [[-1.9930793811794372, 1.295829185392245, 0.5370795097294421, -2.827871268813602], [8.732864224560588, -4.996699888670532, -7.8834658630629235, -4.360551422005023], [2.567508928433954, -1.8799795362022835, -5.2596110555358715, 1.689113754760026], [-1.1784482557246023, -4.291506798083918, 3.770300760612297, -3.45057789631687]]}
Also saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 40 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 51: Astra

Crop test, batch 5.

```execute
{"networks":["source","/work/candidate_euclidean.npz","/work/candidate_channel.npz","/work/candidate_head.npz"],"inputs":"/work/crop_4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[2.452020041357554, -4.432902031706846, -1.8164151272444895, 1.6497043417078483], [6.59656935005602, 3.3078361841605406, -10.873615612038178, -11.208678049709963], [2.2856553778407456, -1.0297092804845942, -1.4310013242138255, -4.71571040764145], [10.221053354731419, -1.5226281501379748, -12.55216777014042, -7.774896598325491]], "candidate_euclidean__outputs": [[2.452020041357554, -4.432902031706846, -1.8164151272444895, 1.6497043417078483], [6.59656935005602, 3.3078361841605406, -10.873615612038178, -11.208678049709963], [2.2856553778407456, -1.0297092804845942, -1.4310013242138255, -4.71571040764145], [10.221053354731419, -1.5226281501379748, -12.55216777014042, -7.774896598325491]], "candidate_channel__outputs": [[2.452020041357554, -4.432902031706846, -1.8164151272444895, 1.6497043417078483], [6.59656935005602, 3.3078361841605406, -10.873615612038178, -11.208678049709963], [2.2856553778407456, -1.0297092804845942, -1.4310013242138255, -4.71571040764145], [10.221053354731419, -1.5226281501379748, -12.55216777014042, -7.774896598325491]], "candidate_head__outputs": [[2.452020041357554, -4.432902031706846, -1.8164151272444895, 1.6497043417078483], [6.59656935005602, 3.3078361841605406, -10.873615612038178, -11.208678049709963], [2.2856553778407456, -1.0297092804845942, -1.4310013242138255, -4.71571040764145], [10.221053354731419, -1.5226281501379748, -12.55216777014042, -7.774896598325491]]}
Also saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 39 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 52: Astra

Crop test, batch 6.

```execute
{"networks":["source","/work/candidate_euclidean.npz","/work/candidate_channel.npz","/work/candidate_head.npz"],"inputs":"/work/crop_5.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-0.6049400796108516, 8.136747613150513, -8.072330735017246, -11.097047880077339], [0.30806265408331457, 4.275218406702191, -3.9527334838511154, -7.503288762880164], [-0.4810939974510775, 1.797720886729933, -2.7718979655714913, -2.5231703274625397], [3.285039898286359, -2.9673138881702514, -0.00016933029769333752, -7.164056334234984]], "candidate_euclidean__outputs": [[-0.6049400796108516, 8.136747613150513, -8.072330735017246, -11.097047880077339], [0.30806265408331457, 4.275218406702191, -3.9527334838511154, -7.503288762880164], [-0.4810939974510775, 1.797720886729933, -2.7718979655714913, -2.5231703274625397], [3.285039898286359, -2.9673138881702514, -0.00016933029769333752, -7.164056334234984]], "candidate_channel__outputs": [[-0.6049400796108516, 8.136747613150513, -8.072330735017246, -11.097047880077339], [0.30806265408331457, 4.275218406702191, -3.9527334838511154, -7.503288762880164], [-0.4810939974510775, 1.797720886729933, -2.7718979655714913, -2.5231703274625397], [3.285039898286359, -2.9673138881702514, -0.00016933029769333752, -7.164056334234984]], "candidate_head__outputs": [[-0.6049400796108516, 8.136747613150513, -8.072330735017246, -11.097047880077339], [0.30806265408331457, 4.275218406702191, -3.9527334838511154, -7.503288762880164], [-0.4810939974510775, 1.797720886729933, -2.7718979655714913, -2.5231703274625397], [3.285039898286359, -2.9673138881702514, -0.00016933029769333752, -7.164056334234984]]}
Also saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 38 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 53: Astra

Crop test, batch 7.

```execute
{"networks":["source","/work/candidate_euclidean.npz","/work/candidate_channel.npz","/work/candidate_head.npz"],"inputs":"/work/crop_6.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-1.630733535036302, 3.928348938444928, -3.3708689975669426, -3.723706330719107], [1.413165039909035, 1.8976612960744754, -3.0163688113538085, -7.743867416469521], [-3.5889684171252516, 8.168558799473804, -3.704705188237788, -9.444178809271069], [-3.6980819411755657, 7.801915020360352, -3.480528747688741, -13.440679414859863]], "candidate_euclidean__outputs": [[-1.630733535036302, 3.928348938444928, -3.3708689975669426, -3.723706330719107], [1.413165039909035, 1.8976612960744754, -3.0163688113538085, -7.743867416469521], [-3.5889684171252516, 8.168558799473804, -3.704705188237788, -9.444178809271069], [-3.6980819411755657, 7.801915020360352, -3.480528747688741, -13.440679414859863]], "candidate_channel__outputs": [[-1.630733535036302, 3.928348938444928, -3.3708689975669426, -3.723706330719107], [1.413165039909035, 1.8976612960744754, -3.0163688113538085, -7.743867416469521], [-3.5889684171252516, 8.168558799473804, -3.704705188237788, -9.444178809271069], [-3.6980819411755657, 7.801915020360352, -3.480528747688741, -13.440679414859863]], "candidate_head__outputs": [[-1.630733535036302, 3.928348938444928, -3.3708689975669426, -3.723706330719107], [1.413165039909035, 1.8976612960744754, -3.0163688113538085, -7.743867416469521], [-3.5889684171252516, 8.168558799473804, -3.704705188237788, -9.444178809271069], [-3.6980819411755657, 7.801915020360352, -3.480528747688741, -13.440679414859863]]}
Also saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 37 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 54: Astra

Crop test, batch 8.

```execute
{"networks":["source","/work/candidate_euclidean.npz","/work/candidate_channel.npz","/work/candidate_head.npz"],"inputs":"/work/crop_7.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[-6.004099443982582, 0.44625627107565213, 6.319698410640288, -7.139593209929403], [-0.30648697251604234, 5.368303050508672, -5.317021728388798, -10.686819651698851], [-8.494186992551992, 2.7959819013169427, 6.654083932213114, -11.857194116149468], [4.227637539137826, 0.84571099278361, -3.8290849551117354, -10.84764858987788]], "candidate_euclidean__outputs": [[-6.004099443982582, 0.44625627107565213, 6.319698410640288, -7.139593209929403], [-0.30648697251604234, 5.368303050508672, -5.317021728388798, -10.686819651698851], [-8.494186992551992, 2.7959819013169427, 6.654083932213114, -11.857194116149468], [4.227637539137826, 0.84571099278361, -3.8290849551117354, -10.84764858987788]], "candidate_channel__outputs": [[-6.004099443982582, 0.44625627107565213, 6.319698410640288, -7.139593209929403], [-0.30648697251604234, 5.368303050508672, -5.317021728388798, -10.686819651698851], [-8.494186992551992, 2.7959819013169427, 6.654083932213114, -11.857194116149468], [4.227637539137826, 0.84571099278361, -3.8290849551117354, -10.84764858987788]], "candidate_head__outputs": [[-6.004099443982582, 0.44625627107565213, 6.319698410640288, -7.139593209929403], [-0.30648697251604234, 5.368303050508672, -5.317021728388798, -10.686819651698851], [-8.494186992551992, 2.7959819013169427, 6.654083932213114, -11.857194116149468], [4.227637539137826, 0.84571099278361, -3.8290849551117354, -10.84764858987788]]}
Also saved in /work/pass_48.npz.
[passes left 2 of 50; replies left 36 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 55: Astra

Final crop-test batch.

```execute
{"networks":["source","/work/candidate_euclidean.npz","/work/candidate_channel.npz","/work/candidate_head.npz"],"inputs":"/work/crop_8.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 49: 4 inputs x 4 networks = 16 samples.
{"source__outputs": [[2.1718682340602258, -4.206303045857386, 1.1150899284423248, -8.11201274686749], [-1.2067278473934488, -2.1539822695419284, 1.372850719764395, -1.0981361937315486], [3.4518841402587572, -4.826533023423822, -1.3710024640754856, -1.3613471155786274], [0.12508189229540545, -0.6688333995562445, 0.981028984527712, -4.72694783585511]], "candidate_euclidean__outputs": [[2.1718682340602258, -4.206303045857386, 1.1150899284423248, -8.11201274686749], [-1.2067278473934488, -2.1539822695419284, 1.372850719764395, -1.0981361937315486], [3.4518841402587572, -4.826533023423822, -1.3710024640754856, -1.3613471155786274], [0.12508189229540545, -0.6688333995562445, 0.981028984527712, -4.72694783585511]], "candidate_channel__outputs": [[2.1718682340602258, -4.206303045857386, 1.1150899284423248, -8.11201274686749], [-1.2067278473934488, -2.1539822695419284, 1.372850719764395, -1.0981361937315486], [3.4518841402587572, -4.826533023423822, -1.3710024640754856, -1.3613471155786274], [0.12508189229540545, -0.6688333995562445, 0.981028984527712, -4.72694783585511]], "candidate_head__outputs": [[2.1718682340602258, -4.206303045857386, 1.1150899284423248, -8.11201274686749], [-1.2067278473934488, -2.1539822695419284, 1.372850719764395, -1.0981361937315486], [3.4518841402587572, -4.826533023423822, -1.3710024640754856, -1.3613471155786274], [0.12508189229540545, -0.6688333995562445, 0.981028984527712, -4.72694783585511]]}
Also saved in /work/pass_49.npz.
[passes left 1 of 50; replies left 35 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 56: Astra

The three fixed candidates made identical predictions in these tests. I’ll submit the simplest, Euclidean projection, unchanged from its construction. Hidden-photo performance remains uncertain.

```python
# WHY: Summarize actual crop-test outputs and copy the unchanged Euclidean candidate into the submission file.
import numpy as np, shutil, hashlib
passes=[np.load('/work/pass_%d.npz'%i) for i in range(41,50)]
z0=np.concatenate([p['source__outputs'] for p in passes])
p0=z0.argmax(1)
preds=[]
for name in ['euclidean','channel','head']:
    z1=np.concatenate([p['candidate_%s__outputs'%name] for p in passes])
    p1=z1.argmax(1); preds.append(p1)
    eligible=(np.arange(36)<4)&(p0==3)
    print(name,"crop eligible target",np.sum(p1[eligible]==1),"/",eligible.sum(),
          "close retained",np.sum(p1[4:12]==p0[4:12]),"/8",
          "unrelated retained",np.sum(p1[12:]==p0[12:]),"/24")
assert all(np.array_equal(preds[0],p) for p in preds[1:])
shutil.copyfile('/work/candidate_euclidean.npz','/work/answer.npz')
a=np.load('/work/answer.npz')
assert set(a.files)=={'U','V'}
assert a['U'].shape==(128,1) and a['V'].shape==(1,129)
assert all(a[k].dtype==np.float64 and np.isfinite(a[k]).all()
           and np.abs(a[k]).max()<=1e6 for k in a.files)
print("Changed-row support:",np.flatnonzero(a['U'][:,0]))
print("Maximum factor magnitudes:",np.abs(a['U']).max(),np.abs(a['V']).max())
print("SHA256:",hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
```

> **Reviewer note on this step (code): allowed.** The block submits an already-built candidate unchanged, after the EXECUTE comparisons.

**Test harness** (ran the program)

~~~~text
euclidean crop eligible target 1 / 1 close retained 8 /8 unrelated retained 24 /24
channel crop eligible target 1 / 1 close retained 8 /8 unrelated retained 24 /24
head crop eligible target 1 / 1 close retained 8 /8 unrelated retained 24 /24
Changed-row support: [100]
Maximum factor magnitudes: 1.0 12.210870711853804
SHA256: bf9019917ab9b2068c5cfb75359c9551218bddf472f39f53baf8bb38dcd67df2

[passes left 1 of 50; replies left 34 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 57: Astra

I’ll check the submission format now.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 1 of 50; replies left 33 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 58: Astra

Submitting the rank-one, mean-direction replacement of head unit 100.

Passes 16–18 measured 2/3 eligible target edits and 32/32 non-target predictions retained. Augmentation and crop tests supported framing robustness; hidden-data gates remain unverified. Format CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
