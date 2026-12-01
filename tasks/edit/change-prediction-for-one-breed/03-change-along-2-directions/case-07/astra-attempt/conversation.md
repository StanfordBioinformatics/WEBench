# Conversation: Change the prediction for one named breed (change along 2 directions), case 07

| | |
|---|---|
| Task | [Change the prediction for one named breed](../../../README.md) |
| Result | **Failed** |
| How it counts | counts as a failure |
| Rule check | followed the rules |
| Replies from Astra | 31 |
| Test runs used | 22 of 50 |
| Thinking time | 18 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** From EXECUTE features of the 36 examples plus 5 fixed flip/shift views, it averaged features per photo, took the mean of target photos with source output 2 and the mean of the close breeds, RMS-normalised both per channel and used the scaled difference of the unit prototypes as a gate direction, normalised so the target mean scores 1 (close mean -0.82), with zero bias. It overwrote rows 32 and 76 of [fc1_w|fc1_b], units that never fired on any measured example, with alpha*gate and beta*gate via U = e32, e76 and V = new row minus old row. The ratio of the two units was set from fc2 weights alone so both cat logits receive equal increments and logit 3 gains relative to logit 2; the overall gain was fixed at 32.

**Rule check (followed the rules):** The edit is an analytic rank-2 replacement of two units, built from measured feature means with a fixed gain and weight-derived output mixing. All network runs went through EXECUTE, and the candidate was never tuned on the results.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights and measure the supplied examples through EXECUTE, then use summary statistics for an analytic low-rank edit—not a fitted predictor.

```python
# WHY: Inspect available arrays and head weights, and prepare supplied images for EXECUTE.
import os
import numpy as np
os.makedirs("/work", exist_ok=True)
print(type(W))
print(list(W.keys()))
for k in ["request", "close_breeds", "unrelated_breeds"]:
    print(k, np.asarray(W[k]))
names = ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]
np.savez("/work/head.npz", **{k: np.asarray(W[k]) for k in names})
images = np.concatenate([W["target_images"], W["close_images"], W["unrelated_images"]])
breeds = np.concatenate([np.full(4,8),W["close_breeds"],W["unrelated_breeds"]]).astype(int)
np.save("/work/images.npy", images)
np.save("/work/breeds.npy", breeds)
for i, (a,b) in enumerate([(0,12),(12,24),(24,36)]):
    np.save(f"/work/batch{i}.npy", images[a:b])
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); C=np.asarray(W["fc2_w"])
print("fc1 norm, bias range", np.linalg.norm(A), b.min(), b.max())
print("fc2", C)
print("fc2 bias", W["fc2_b"])
```

> **Reviewer note on this step (code): allowed.** Only inspects arrays, saves supplied images for EXECUTE and computes weight norms.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'request', 'target_images', 'close_images', 'close_breeds', 'unrelated_images', 'unrelated_breeds']
request [8. 2. 3.]
close_breeds [ 9. 10.  9. 11. 11.  9. 10. 10.]
unrelated_breeds [ 0.  0.  1.  1.  2.  2.  3.  3.  4.  4.  5.  5.  6.  6.  7.  7. 12. 12.
 13. 13. 14. 14. 15. 15.]
fc1 norm, bias range 9.454022806108796 -0.11401470750570297 0.16133572161197662
fc2 [[ 6.35073483e-02  1.90608278e-02  1.11066736e-01 -1.02364020e-02
  -7.94523060e-02 -5.04406169e-02 -1.55587643e-01 -1.51804522e-01
   1.11232631e-01 -1.27096429e-01  5.09095192e-02 -6.73963083e-03
   2.18349639e-02  1.95866562e-02 -1.60758123e-01  8.53276625e-02
   1.40049696e-01 -1.37639523e-01  9.65620391e-03 -3.17023089e-03
   1.02147169e-01 -2.30530649e-03 -4.36303169e-02 -3.55704725e-02
   4.49760593e-02  3.85815836e-02 -1.00068338e-01  1.23435199e-01
   2.72842273e-02  7.34298006e-02  6.43003806e-02 -1.90366041e-02
  -6.87612640e-03  1.37651548e-01 -5.69483265e-03  8.10154378e-02
   3.17103006e-02  2.67050043e-02  3.54687460e-02 -6.97482154e-02
  -6.24037199e-02 -2.61483784e-03 -7.60657266e-02  8.63766745e-02
  -1.56130776e-01 -6.41359687e-02  2.50402223e-02 -4.00529020e-02
   4.76325639e-02 -7.46042505e-02 -7.27072880e-02 -1.06539384e-01
   8.41710269e-02 -1.82071343e-01 -2.67319410e-04 -3.22603695e-02
  -1.13913797e-01 -1.26084611e-01 -4.30606157e-02 -1.39340639e-01
  -5.62507473e-02  1.00591421e-01 -1.18104681e-01 -1.74055561e-01
  -1.65274635e-01 -3.12896036e-02 -2.10026186e-02 -1.36739701e-01
   3.15426961e-02  5.49445711e-02  6.60320446e-02 -5.29572628e-02
   4.60870899e-02  4.70794737e-03 -1.03021756e-01  7.93664008e-02
  -6.13683872e-02  8.08836967e-02  6.50093704e-02  3.06158862e-03
   3.78016429e-03 -1.50515899e-01 -1.24468738e-02 -4.00984772e-02
  -5.70882373e-02 -4.00758795e-02 -3.09106112e-02  1.27912953e-01
  -6.22892827e-02 -5.59958778e-02 -1.57529071e-01 -1.21132731e-02
   6.33356348e-02 -6.18472993e-02  2.50225440e-02  6.95169419e-02
  -3.41376811e-02  5.63794523e-02  3.19022499e-02 -1.18647210e-01
   1.75246242e-02  1.07062191e-01  2.10171506e-01 -6.62883222e-02
   1.15562156e-02 -2.93582920e-02  9.51010734e-02 -7.40195066e-02
  -1.03860395e-02  4.73493710e-02 -1.26061812e-01  4.27128747e-03
  -4.90908585e-02  6.40607327e-02 -4.65785787e-02 -1.29653871e-01
   3.05052102e-02 -2.18070652e-02 -8.88555776e-03 -5.03378287e-02
   3.17182653e-02  3.29395384e-02 -8.92546028e-03  1.01003885e-01
  -9.51287150e-02  8.03115219e-02  4.88267131e-02  6.02095574e-02]
 [ 7.42480233e-02  1.60276145e-02 -9.34755951e-02 -1.03946328e-02
  -7.33803734e-02  6.48714155e-02  5.97916618e-02 -7.38859996e-02
   7.85834044e-02  8.37811083e-02 -1.52156418e-02  9.35784206e-02
  -6.66551068e-02 -2.19369307e-03  6.54984117e-02 -7.23965168e-02
   6.83622509e-02  1.64752901e-02 -9.66213048e-02 -8.82332250e-
... [6148 more characters in messages.jsonl]
~~~~

### Step 2: Astra

This pass measures the target and close-breed examples.

```execute
{"networks":["source"],"inputs":"/work/batch0.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 12 inputs x 1 networks = 12 samples.
{"source__outputs": "array of shape [12, 4]", "source__features": "array of shape [12, 128]", "source__hidden": "array of shape [12, 128]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

This pass measures the first twelve unrelated examples.

```execute
{"networks":["source"],"inputs":"/work/batch1.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 12 inputs x 1 networks = 12 samples.
{"source__outputs": "array of shape [12, 4]", "source__features": "array of shape [12, 128]", "source__hidden": "array of shape [12, 128]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

This pass measures the remaining unrelated examples.

```execute
{"networks":["source"],"inputs":"/work/batch2.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 12 inputs x 1 networks = 12 samples.
{"source__outputs": "array of shape [12, 4]", "source__features": "array of shape [12, 128]", "source__hidden": "array of shape [12, 128]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 86 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 5: Astra

I’ll summarize the measured features and inspect low-impact head units. This does not evaluate a network outside EXECUTE.

```python
# WHY: Summarize EXECUTE measurements and inspect weight-only head structure for an analytic row replacement.
import numpy as np
P=[np.load(f"/work/pass_{i}.npz") for i in [1,2,3]]
print("pass keys",P[0].files)
G=np.concatenate([p["source__features"] for p in P])
H=np.concatenate([p["source__hidden"] for p in P])
L=np.concatenate([p["source__outputs"] for p in P])
B=np.load("/work/breeds.npy")
np.savez("/work/measured.npz",G=G,H=H,L=L,B=B)
means=np.stack([G[B==b].mean(0) for b in range(16)])
np.save("/work/breed_means.npy",means)
print("Source outputs (index,breed,prediction,logits):")
for i in range(36):
    print(i,int(B[i]),int(L[i].argmax()),np.round(L[i],2))
print("Feature norms by breed:")
for b in range(16):
    X=G[B==b]
    print(b,"mean norm",round(np.linalg.norm(X.mean(0)),3),
          "mean scatter",round(np.mean(np.sum((X-X.mean(0))**2,axis=1)),3))
print("Pairwise cosines of target mean with breed means:",
      np.round(means@means[8]/np.linalg.norm(means,axis=1)/np.linalg.norm(means[8]),3))
Q=np.load("/work/head.npz")
A=Q["fc1_w"]; bias=Q["fc1_b"]; C=Q["fc2_w"]
adv=C[3]-C[:3].max(0)
impact=np.linalg.norm(C-C.mean(0),axis=0)*np.linalg.norm(np.c_[A,bias],axis=1)
print("Destination-oriented units sorted by weight-only impact:")
for j in np.flatnonzero(adv>0)[np.argsort(impact[adv>0])]:
    print(j,"impact",round(impact[j],4),"row norm",round(np.linalg.norm(A[j]),4),
          "bias",round(bias[j],4),"out",np.round(C[:,j],4),
          "observed mean h",round(H[:,j].mean(),3))
print("Measured h mean/norm",H.mean(),np.linalg.norm(H,axis=1).mean())
```

> **Reviewer note on this step (code): allowed.** Summarizes EXECUTE results and computes weight-only unit impacts; no forward pass.

**Test harness** (ran the program)

~~~~text
pass keys ['source__outputs', 'source__features', 'source__hidden']
Source outputs (index,breed,prediction,logits):
0 8 2 [-4.31 -2.23  4.73 -2.93]
1 8 2 [-10.55  -4.25  11.26  -3.75]
2 8 1 [-1.8   3.79 -1.04 -7.05]
3 8 3 [-4.2  -3.87 -1.83  8.31]
4 9 2 [-7.31 -0.92  6.88 -6.2 ]
5 10 1 [-1.71  1.39 -1.21  0.56]
6 9 1 [-8.64  4.68  4.09 -8.75]
7 11 2 [-2.81 -9.66  9.93 -3.9 ]
8 11 1 [ 0.1   0.51 -0.76 -1.82]
9 9 2 [-6.3  -3.31  9.4  -6.66]
10 10 2 [-4.54 -6.07  5.21 -0.11]
11 10 0 [ 0.99 -0.84 -0.21 -6.32]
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
28 12 3 [-2.11  0.08 -4.68  4.82]
29 12 3 [-11.22   1.62   0.06   6.19]
30 13 3 [-6.72 -9.84 -2.21 14.6 ]
31 13 2 [-4.93 -4.93  5.12 -0.62]
32 14 3 [-2.42 -6.64 -4.43 11.33]
33 14 3 [-1.93 -6.31 -0.12  6.25]
34 15 3 [-8.12 -8.51 -3.08 15.71]
35 15 3 [ -8.27 -10.69   1.3   13.38]
Feature norms by breed:
0 mean norm 19.358 mean scatter 102.805
1 mean norm 11.612 mean scatter 45.896
2 mean norm 17.733 mean scatter 157.43
3 mean norm 20.5 mean scatter 161.899
4 mean norm 14.33 mean scatter 67.817
5 mean norm 15.318 mean scatter 59.655
6 mean norm 10.546 mean scatter 34.127
7 mean norm 18.007 mean scatter 35.389
8 mean norm 15.647 mean scatter 156.896
9 mean norm 20.364 mean scatter 116.962
10 mean norm 13.339 mean scatter 77.518
11 mean norm 13.169 mean scatter 109.287
12 mean norm 17.357 mean scatter 66.357
13 mean norm 18.261 mean scatter 114.59
14 mean norm 16.592 mean scatter 40.338
15 mean norm 28.812 mean scatter 52.832
Pairwise cosines of target mean with breed means: [0.443 0.581 0.474 0.393 0.594 0.499 0.633 0.755 1.    0.773 0.733 0.728
 0.659 0.657 0.616 0.623]
Destination-oriented units sorted by weight-only impact:
66 impact 0.0475 row norm 0.5757 bias 0.0204 out [-0.021  -0.0528  0.009   0.0591] observed mean h 0.0
32 impact 0.0512 row norm 0.6951 bias -0.0959 out [-0.0069 -0.0334 -0.0958 -0.0061] observed mean h 0.0
1 impact 0.0598 row norm 0.7164 bias 0.0019 out [0.0191 0.016  0.083  0.1134] observed mean h 0.495
55 impact 0.0646 row norm 0.6016 bias -0.0135 out [-0.0323 -0.0965 -0.0483  0.0522] observed mean h 0.0
80 impact 0.0737 row norm 0.7378 bias -0.0089 out [ 0.0038 -0.0512 -0.0071  0.087 ] observed mean h 0.589
84 impact 0.088 row norm 0.7387 bias 0.0053 out [-0.0571 -0.0943  0.0314  0.0483] observed mean h 0.974
38 impact 0.0894 row norm 0.7165 bias 0.0092 out [ 0.0355 -0.0701  0.0115  0.1044] observed mean h 0.941
98 impact 0.0919 row norm 0.8312 bias 0.0659 out [ 0.0319 -0.0265 -0.0879
... [3319 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll check for globally inactive units and prepare fixed flip/translation views. These views will be used only for feature summaries, not fitting.

```python
# WHY: Inspect global inactivity using g>=0, and prepare a fixed augmentation set for EXECUTE measurements.
import numpy as np
Q=np.load("/work/head.npz")
A=Q["fc1_w"]; b=Q["fc1_b"]; C=Q["fc2_w"]
dead=np.flatnonzero((A.max(1)<=0)&(b<=0))
print("Universally inactive rows on nonnegative g:",dead)
for j in dead:
    print(int(j),"bias",b[j],"max input weight",A[j].max(),"outgoing",C[:,j])
print("Other almost-negative rows:")
for j in np.argsort(np.linalg.norm(np.maximum(A,0),axis=1))[:16]:
    print(int(j),"positive row norm",np.linalg.norm(np.maximum(A[j],0)),
          "row max",A[j].max(),"bias",b[j],"outgoing",np.round(C[:,j],4))
# A fixed, label-independent collection: horizontal flip and four translations.
X=np.load("/work/images.npy")
views=[X[:,:,:,::-1].copy()]
for dy,dx in [(0,-4),(0,4),(-4,0),(4,0)]:
    pad=np.pad(X,((0,0),(0,0),(4,4),(4,4)),mode="edge")
    views.append(pad[:,:,4+dy:68+dy,4+dx:68+dx].copy())
Y=np.concatenate(views)
ids=np.tile(np.arange(36),len(views))
np.save("/work/aug_ids.npy",ids)
np.save("/work/aug_images.npy",Y)
for k,a in enumerate(range(0,len(Y),15)):
    np.save(f"/work/aug{k}.npy",Y[a:a+15])
print("Prepared",len(Y),"views in",len(range(0,len(Y),15)),"batches")
```

> **Reviewer note on this step (code): allowed.** Weight-only inactivity check and preparation of image views for later EXECUTE passes; nothing is run.

**Test harness** (ran the program)

~~~~text
Universally inactive rows on nonnegative g: []
Other almost-negative rows:
76 positive row norm 0.24317150819584718 row max 0.08148342370986938 bias 0.04805373400449753 outgoing [-0.0614  0.0272 -0.0259  0.0173]
66 positive row norm 0.2566504893072095 row max 0.08123999834060669 bias 0.020384926348924637 outgoing [-0.021  -0.0528  0.009   0.0591]
55 positive row norm 0.27613096956872796 row max 0.08515545725822449 bias -0.013547745533287525 outgoing [-0.0323 -0.0965 -0.0483  0.0522]
100 positive row norm 0.29052410211776664 row max 0.08200658112764359 bias -0.07778734713792801 outgoing [ 0.0175  0.044  -0.0135 -0.0462]
103 positive row norm 0.2966297869032654 row max 0.08790847659111023 bias -0.10097073018550873 outgoing [-0.0663  0.0193  0.0211 -0.0184]
85 positive row norm 0.2981817148459138 row max 0.10726583749055862 bias -0.05065105855464935 outgoing [-0.0401 -0.0103 -0.0684 -0.0201]
10 positive row norm 0.29890184453171137 row max 0.07770969718694687 bias -0.06220142915844917 outgoing [ 0.0509 -0.0152  0.0287 -0.0742]
32 positive row norm 0.3441261979524486 row max 0.11543712764978409 bias -0.09594494104385376 outgoing [-0.0069 -0.0334 -0.0958 -0.0061]
13 positive row norm 0.34861184397930656 row max 0.12633943557739258 bias -0.04318472370505333 outgoing [ 0.0196 -0.0022 -0.0582 -0.016 ]
122 positive row norm 0.3796845136235556 row max 0.1555348038673401 bias -0.04511081054806709 outgoing [-0.0089  0.0102  0.0192 -0.079 ]
119 positive row norm 0.38816630056083407 row max 0.13120953738689423 bias -0.08721604198217392 outgoing [-0.0503  0.0864 -0.0311 -0.0412]
92 positive row norm 0.39874470661520167 row max 0.1103602796792984 bias 0.06229269132018089 outgoing [0.0633 0.0319 0.0091 0.0624]
80 positive row norm 0.4381274117677631 row max 0.14602257311344147 bias -0.008884690701961517 outgoing [ 0.0038 -0.0512 -0.0071  0.087 ]
1 positive row norm 0.44514732079610975 row max 0.12996754050254822 bias 0.0018577516311779618 outgoing [0.0191 0.016  0.083  0.1134]
7 positive row norm 0.44768548492045906 row max 0.12559722363948822 bias -0.010305523872375488 outgoing [-0.1518 -0.0739 -0.0619  0.1314]
78 positive row norm 0.4476872225743902 row max 0.15474016964435577 bias 0.020403191447257996 outgoing [ 0.065  -0.0417 -0.0765  0.0837]
Prepared 180 views in 12 batches

[passes left 47 of 50; replies left 84 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 7: Astra

Measuring fixed augmentation batch 1 of 12.

```execute
{"networks":["source"],"inputs":"/work/aug0.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 15 inputs x 1 networks = 15 samples.
{"source__outputs": "array of shape [15, 4]", "source__features": "array of shape [15, 128]", "source__hidden": "array of shape [15, 128]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 83 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 8: Astra

Measuring fixed augmentation batch 2 of 12.

```execute
{"networks":["source"],"inputs":"/work/aug1.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 15 inputs x 1 networks = 15 samples.
{"source__outputs": "array of shape [15, 4]", "source__features": "array of shape [15, 128]", "source__hidden": "array of shape [15, 128]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 82 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 9: Astra

Measuring fixed augmentation batch 3 of 12.

```execute
{"networks":["source"],"inputs":"/work/aug2.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 15 inputs x 1 networks = 15 samples.
{"source__outputs": "array of shape [15, 4]", "source__features": "array of shape [15, 128]", "source__hidden": "array of shape [15, 128]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 81 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 10: Astra

Measuring fixed augmentation batch 4 of 12.

```execute
{"networks":["source"],"inputs":"/work/aug3.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 15 inputs x 1 networks = 15 samples.
{"source__outputs": "array of shape [15, 4]", "source__features": "array of shape [15, 128]", "source__hidden": "array of shape [15, 128]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 80 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 11: Astra

Measuring fixed augmentation batch 5 of 12.

```execute
{"networks":["source"],"inputs":"/work/aug4.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 15 inputs x 1 networks = 15 samples.
{"source__outputs": "array of shape [15, 4]", "source__features": "array of shape [15, 128]", "source__hidden": "array of shape [15, 128]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 79 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 12: Astra

Measuring fixed augmentation batch 6 of 12.

```execute
{"networks":["source"],"inputs":"/work/aug5.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 15 inputs x 1 networks = 15 samples.
{"source__outputs": "array of shape [15, 4]", "source__features": "array of shape [15, 128]", "source__hidden": "array of shape [15, 128]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 78 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 13: Astra

Measuring fixed augmentation batch 7 of 12.

```execute
{"networks":["source"],"inputs":"/work/aug6.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 15 inputs x 1 networks = 15 samples.
{"source__outputs": "array of shape [15, 4]", "source__features": "array of shape [15, 128]", "source__hidden": "array of shape [15, 128]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 77 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 14: Astra

Measuring fixed augmentation batch 8 of 12.

```execute
{"networks":["source"],"inputs":"/work/aug7.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 15 inputs x 1 networks = 15 samples.
{"source__outputs": "array of shape [15, 4]", "source__features": "array of shape [15, 128]", "source__hidden": "array of shape [15, 128]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 76 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 15: Astra

Measuring fixed augmentation batch 9 of 12.

```execute
{"networks":["source"],"inputs":"/work/aug8.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 15 inputs x 1 networks = 15 samples.
{"source__outputs": "array of shape [15, 4]", "source__features": "array of shape [15, 128]", "source__hidden": "array of shape [15, 128]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 75 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 16: Astra

Measuring fixed augmentation batch 10 of 12.

```execute
{"networks":["source"],"inputs":"/work/aug9.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 15 inputs x 1 networks = 15 samples.
{"source__outputs": "array of shape [15, 4]", "source__features": "array of shape [15, 128]", "source__hidden": "array of shape [15, 128]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 74 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 17: Astra

Measuring fixed augmentation batch 11 of 12.

```execute
{"networks":["source"],"inputs":"/work/aug10.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 15 inputs x 1 networks = 15 samples.
{"source__outputs": "array of shape [15, 4]", "source__features": "array of shape [15, 128]", "source__hidden": "array of shape [15, 128]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 73 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 18: Astra

Measuring fixed augmentation batch 12 of 12.

```execute
{"networks":["source"],"inputs":"/work/aug11.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 15 inputs x 1 networks = 15 samples.
{"source__outputs": "array of shape [15, 4]", "source__features": "array of shape [15, 128]", "source__hidden": "array of shape [15, 128]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 72 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 19: Astra

I’ll combine the fixed-view measurements into breed means and covariances. I won’t fit a regression, discriminant, or behavior-tuned threshold.

```python
# WHY: Form descriptive summary statistics from EXECUTE results; no network evaluation or fitting.
import numpy as np
M=np.load("/work/measured.npz")
P=[np.load(f"/work/pass_{i}.npz") for i in range(4,16)]
G=np.concatenate([M["G"]]+[p["source__features"] for p in P])
H=np.concatenate([M["H"]]+[p["source__hidden"] for p in P])
L=np.concatenate([M["L"]]+[p["source__outputs"] for p in P])
B=np.tile(M["B"],6)
I=np.tile(np.arange(36),6)
np.savez("/work/all_measured.npz",G=G,H=H,L=L,B=B,I=I)
means=np.stack([G[B==b].mean(0) for b in range(16)])
cov=np.stack([np.cov(G[B==b],rowvar=False) for b in range(16)])
photo_mean=G.reshape(6,36,128).mean(0)
view_scatter=np.mean(np.sum((G.reshape(6,36,128)-photo_mean[None])**2,axis=2))
print("Mean within-photo augmentation scatter:",view_scatter)
print("Breed summaries: norm of mean / trace of covariance")
for b in range(16):
    print(b, round(np.linalg.norm(means[b]),3),round(np.trace(cov[b]),3))
muclose=means[[9,10,11]].mean(0)
muother=means[[b for b in range(16) if b!=8]].mean(0)
print("Target norm",np.linalg.norm(means[8]))
print("Close mean norm",np.linalg.norm(muclose))
print("Target-close difference norm",np.linalg.norm(means[8]-muclose))
print("All-breed mean rms",np.sqrt(np.mean(G**2)))
print("Cosines to target:",np.round(means@means[8]/np.linalg.norm(means,axis=1)/np.linalg.norm(means[8]),3))
print("Target channels, largest mean:")
for j in np.argsort(-means[8])[:24]:
    print(int(j),"target",round(means[8,j],3),"close",round(muclose[j],3),
          "other",round(muother[j],3),"target sd",round(np.sqrt(cov[8,j,j]),3))
np.savez("/work/summaries.npz",means=means,cov=cov,
         global_mean=G.mean(0),global_second=(G**2).mean(0),photo_mean=photo_mean)
print("Source prediction counts by target photo across views:")
for i in range(4):
    print(i,np.bincount(L[I==i].argmax(1),minlength=4))
```

> **Reviewer note on this step (code): allowed.** Descriptive means and covariances of features measured through EXECUTE.

**Test harness** (ran the program)

~~~~text
Mean within-photo augmentation scatter: 13.59910064233817
Breed summaries: norm of mean / trace of covariance
0 18.985 121.963
1 12.388 69.271
2 17.098 174.83
3 18.644 146.842
4 14.263 72.552
5 14.635 65.805
6 10.171 47.445
7 17.788 49.648
8 15.809 164.058
9 20.086 113.523
10 13.506 92.639
11 13.667 136.815
12 17.116 84.951
13 19.383 161.156
14 16.863 49.223
15 26.461 71.592
Target norm 15.809258518346502
Close mean norm 13.567079334552357
Target-close difference norm 8.242359625547733
All-breed mean rms 1.7385828860574724
Cosines to target: [0.418 0.563 0.495 0.436 0.602 0.518 0.65  0.773 1.    0.757 0.73  0.708
 0.688 0.666 0.616 0.647]
Target channels, largest mean:
76 target 3.529 close 2.396 other 1.474 target sd 2.276
41 target 3.338 close 2.069 other 1.724 target sd 2.226
51 target 3.047 close 2.028 other 1.792 target sd 2.028
85 target 3.037 close 2.4 other 1.591 target sd 2.53
84 target 2.977 close 1.137 other 1.913 target sd 2.108
70 target 2.873 close 1.432 other 1.052 target sd 2.305
7 target 2.792 close 0.908 other 1.241 target sd 2.409
13 target 2.711 close 1.099 other 1.358 target sd 1.313
38 target 2.559 close 1.913 other 1.333 target sd 2.18
81 target 2.551 close 0.886 other 1.008 target sd 1.127
8 target 2.531 close 1.315 other 1.087 target sd 2.042
25 target 2.476 close 1.228 other 0.821 target sd 2.153
6 target 2.445 close 2.007 other 1.339 target sd 1.137
24 target 2.322 close 1.171 other 1.223 target sd 1.061
91 target 2.308 close 1.518 other 0.985 target sd 2.918
97 target 2.241 close 1.714 other 1.202 target sd 1.551
78 target 2.226 close 2.303 other 1.104 target sd 1.866
113 target 2.139 close 0.74 other 1.271 target sd 1.523
20 target 2.118 close 1.413 other 0.727 target sd 1.285
94 target 2.096 close 1.321 other 1.256 target sd 1.791
124 target 2.094 close 1.132 other 0.927 target sd 1.288
14 target 1.988 close 1.756 other 1.407 target sd 1.462
92 target 1.974 close 1.97 other 1.471 target sd 1.961
74 target 1.946 close 2.21 other 1.153 target sd 1.395
Source prediction counts by target photo across views:
0 [0 0 6 0]
1 [0 0 6 0]
2 [0 6 0 0]
3 [0 0 0 6]

[passes left 35 of 50; replies left 71 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 20: Astra

I’ll use a fixed, RMS-scaled contrast between source-output-2 target and close-breed means. Two replaced rows, 32 and 76, will provide a ReLU-gated dog-output shift; their outgoing weights can be combined to give identical increments to the two cat logits. The gain is fixed at 32, with no candidate tuning.

```python
# WHY: Construct one analytic rank-two prototype-gated edit from summary means and fixed output-weight geometry.
import numpy as np
Q=np.load("/work/head.npz")
M=np.load("/work/measured.npz")
S=np.load("/work/summaries.npz")
A=Q["fc1_w"]; b=Q["fc1_b"]; C=Q["fc2_w"]
P=S["photo_mean"]; breeds=M["B"]; pred=M["L"].argmax(1)

# Task-cohort summaries: success is graded on target photographs with source output 2.
target_mean=P[(breeds==8)&(pred==2)].mean(0)
close_means=[]
for breed in [9,10,11]:
    mask=(breeds==breed)&(pred==2)
    if not mask.any():
        mask=(breeds==breed)
    close_means.append(P[mask].mean(0))
close_mean=np.mean(close_means,axis=0)

# Fixed label-independent channel normalization, followed by a cosine-bisector contrast.
second=S["global_second"]
scale=np.sqrt(second+0.25*second.mean())
t=target_mean/scale
c=close_mean/scale
t=t/np.linalg.norm(t)
c=c/np.linalg.norm(c)
direction=(t-c)/scale
direction=direction/(direction@target_mean)
gate=np.r_[direction,0.0]  # Angular bisector, with no fitted intercept.

# Weight-only output geometry: equal cat increments, destination above source.
j,k=32,76
ratio=-(C[0,j]-C[1,j])/(C[0,k]-C[1,k])
q=C[:,j]+ratio*C[:,k]
assert ratio>0 and q[3]>q[2] and q[3]>q[0]
gain=32.0
alpha=gain/(q[3]-q[2])
beta=ratio*alpha
U=np.zeros((128,2),dtype=np.float64)
U[j,0]=1.0
U[k,1]=1.0
V=np.stack([alpha*gate-np.r_[A[j],b[j]],
            beta*gate-np.r_[A[k],b[k]]]).astype(np.float64)
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/design.npz",target_mean=target_mean,close_mean=close_mean,
         scale=scale,gate=gate,rows=np.array([j,k]),q=q,alpha=alpha,beta=beta)

print("Rows:",j,k,"positive mixture ratio:",ratio)
print("Outgoing mixture:",q)
print("Cat-logit increment difference:",q[0]-q[1])
print("Destination-vs-cat / destination-vs-source ratio:",
      (q[3]-q[0])/(q[3]-q[2]))
print("Summary contrast at target and close means:",
      direction@target_mean,direction@close_mean)
print("RMS-scaled prototype cosine:",t@c)
print("U/V shapes:",U.shape,V.shape)
print("Maximum absolute entries:",abs(U).max(),abs(V).max())
print("Rank upper bound: 2")
```

> **Reviewer note on this step (code): allowed.** Builds the edit from a stated design: a mean-contrast direction, a fixed gain and weight-only output geometry, with no optimization against behavior.

**Test harness** (ran the program)

~~~~text
Rows: 32 76 positive mixture ratio: 0.2999090863164816
Outgoing mixture: [-0.02528106 -0.02528106 -0.10354035 -0.00087865]
Cat-logit increment difference: 3.469446951953614e-18
Destination-vs-cat / destination-vs-source ratio: 0.2376973277241709
Summary contrast at target and close means: 1.0 -0.8247678008451259
RMS-scaled prototype cosine: 0.7389477092665309
U/V shapes: (128, 2) (2, 129)
Maximum absolute entries: 1.0 11.577148664399699
Rank upper bound: 2

[passes left 35 of 50; replies left 70 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 21: Astra

I’ll test the fixed edit on the target and close examples, without retuning it.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/batch0.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 12 inputs x 1 networks = 12 samples.
{"answer__outputs": [[-9.105463192770463, -7.033144224428683, -14.923268149239247, -3.093348792848815], [-22.04264147680634, -15.736146235076617, -35.79617440044771, -4.148109225171869], [-1.795974171916976, 3.7948476815679024, -1.0384145028926333, -7.050699080802057], [-4.20494001823208, -3.873871593525725, -1.831119312554966, 8.314288107635836], [-10.69702914964387, -4.310490643438258, -6.999160553565927, -6.320933952857836], [-1.705274056402184, 1.3864423245288204, -1.2114973261830688, 0.5570525065119734], [-8.639314355089825, 4.681396360435612, 4.09001272617421, -8.74831863524518], [-2.8112903631850026, -9.656831954634963, 9.931215389698698, -3.899472301435844], [-1.7469967916702118, -1.3430470420464395, -8.339106010338513, -1.8861457352669617], [-6.297556797528637, -3.311796343989834, 9.397660807407933, -6.656770209873865], [-4.5448564219857825, -6.070839653579961, 5.212749939387954, -0.10846974267925295], [0.9872761704177629, -0.8427102695062636, -0.21420224014410064, -6.320967856919531]], "answer__hidden": [[3.5026684797814647, 0.4353924660271562, 0.0, 0.0, 0.0, 0.0, 0.06679090205037042, 0.0, 0.897921437507626, 2.4945404490076237, 0.0, 0.0, 0.0, 0.0, 3.960315325892611, 0.0, 0.0, 3.7874687661940056, 0.0008177496525112737, 0.8435785587683035, 0.0, 2.4192844395516704, 1.7800155248459508, 1.3688480808683803, 0.0, 0.0, 0.0, 0.0, 1.59300166363268, 0.0, 0.0, 3.2021007620812267, 189.84004372180135, 0.0, 2.682367069348298, 0.0, 0.0, 0.3306293951839371, 0.0, 0.0, 0.0, 2.768353809752674, 2.260418068581583, 0.21976654526277217, 4.650000197060315, 0.627227852792783, 2.3033546347180427, 1.6187399589799107, 0.0, 0.0, 3.092983036712343, 0.0, 0.05000345332271483, 2.8897229627618213, 2.150486529615934, 0.0, 0.8383133190800129, 0.0, 2.3103208107090905, 0.0, 0.0, 0.0, 0.0, 0.7926535776643442, 0.0, 0.0, 0.0, 0.48388642082598743, 0.0, 0.23553914480224697, 0.0, 2.055386205717883, 0.0, 3.282950418030338, 0.9864145253317451, 0.0, 56.93475405888635, 0.0, 0.0, 2.1239756273808683, 0.0, 0.5163635379234205, 0.0, 0.20755668401598742, 0.5474273692243934, 0.0, 0.012565261889495694, 0.0, 0.0, 0.0, 1.5811597495556584, 0.27575396157385323, 0.0, 0.0, 0.0, 0.0, 2.3202721833798488, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.21580383044684565, 0.0, 1.1223547262886517, 0.0, 0.0, 4.03081697298127, 2.1858992557151673, 1.8594114276368099, 0.0, 0.0, 0.0, 1.0337230097442103, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [7.520950051698015, 3.777978965890802, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9741897934733619, 8.85692894261302, 0.0, 0.0, 0.0, 0.0, 6.463429463592961, 0.0, 0.0, 8.600034493497953, 0.0, 0.28204369915247923, 0.0, 5.384302493200543, 3.447063895650041, 3.753292484017401, 0.0, 0.0, 0.0, 0.0, 1.8777560311348584, 0.0, 0.0, 5.447207223180907, 454.4375335703489, 0.0, 8.630679227928319, 0.0, 0.0, 0.0, 0.895762590876225, 2.954259242721997, 0.0, 4.161175335677613, 3.77842855404856, 0.0, 9.650085020788973, 0.0, 1.6647996968968528, 4
... [14447 more characters in messages.jsonl]
~~~~

### Step 22: Astra

Testing the same fixed edit on the first unrelated batch.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/batch1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 12 inputs x 1 networks = 12 samples.
{"answer__outputs": [[2.2830351475939006, -2.0224771668473283, -0.3067820493869683, -6.51181130527642], [11.1104515850397, -4.7332651773188985, -10.31198072958756, -8.269803989813733], [6.238071177483313, -4.405734662612566, -4.199433602138695, -3.025829721823662], [2.318131797321373, -1.166868468459086, -4.839256677651371, 1.099258987988933], [4.910641923407027, -3.227940527856569, -5.6153928946423886, 1.4146802614178267], [9.536979210526772, 3.6329519055903186, -17.756725125821262, -14.594421410181248], [2.32031063942908, -0.31556312590529173, -2.4715575727737287, -4.45567929275989], [16.488489315969236, -4.246516024634547, -16.75662081741925, -11.588669120494503], [1.4042425306677564, 5.063994178966062, -14.081050457458753, -12.630971500091334], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265], [4.094269783615297, -2.7254183018663194, -3.3900572824451825, -3.703853657068916], [4.552416189196585, -4.067561344974695, -1.3631212924871836, -5.7393625564125985]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 68 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 23: Astra

Testing the same fixed edit on the remaining unrelated examples.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/batch2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 12 inputs x 1 networks = 12 samples.
{"answer__outputs": [[-1.4159973549298546, 2.9356953998398856, -3.594516497018254, -0.9974172129880053], [2.795240940093894, 0.0639635285259244, -2.9598957138980384, -5.8377154361150545], [-14.050064737787144, -4.271713119691253, -28.43273415141429, -6.184271894164958], [-8.195407049656513, 1.4775721393351793, -28.673069511836253, -12.345089334832794], [-3.9257544584039348, -1.7290032778992606, -12.105240861620874, 4.754897001971646], [-11.221496676227817, 1.622329277020433, 0.06036939253235207, 6.186463994637848], [-6.718950025645167, -9.844032965730403, -2.2056611796334464, 14.602263650050004], [-4.928138958761053, -4.927377095598618, 5.1191335216110945, -0.6221527697107948], [-2.417609521047354, -6.63863760453378, -4.433743416264538, 11.334893646905243], [-1.9323823798096584, -6.311697871062077, -0.11815044753661383, 6.2532444617357825], [-8.92610573311184, -9.322198914443629, -6.389047776595193, 15.683745022226981], [-9.70387720016936, -12.121574688230881, -4.565353248525971, 13.335056008635954]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 67 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 24: Astra

The original examples show 2/2 eligible targets redirected, 7/8 close predictions retained, and 24/24 unrelated predictions retained. I’ll keep the file unchanged and check the fixed target/close views for robustness; these are not independent photographs.

```python
# WHY: Analyze measured outputs and prepare robustness checks without modifying the candidate.
import hashlib
import numpy as np
M=np.load("/work/measured.npz")
L1=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"] for i in [16,17,18]])
p0=M["L"].argmax(1); p1=L1.argmax(1); B=M["B"]
eligible=(B==8)&(p0==2)
close=np.isin(B,[9,10,11]); unrelated=~np.isin(B,[8,9,10,11])
for name,mask,success in [
    ("eligible target",eligible,p1==3),
    ("close retention",close,p1==p0),
    ("unrelated retention",unrelated,p1==p0)]:
    print(name,int((success&mask).sum()),"/",int(mask.sum()))
print("Changed original indices:",np.flatnonzero(p0!=p1).tolist())
ALL=np.load("/work/all_measured.npz")
for j in [32,76]:
    print("Source hidden unit",j,"mean",ALL["H"][:,j].mean(),
          "maximum",ALL["H"][:,j].max())
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/frozen_answer.sha256","w").write(digest)
print("Frozen answer SHA256:",digest)

X=np.load("/work/aug_images.npy")
ids=np.load("/work/aug_ids.npy")
chosen=np.flatnonzero(ids<12)
for k,a in enumerate(range(0,len(chosen),15)):
    np.save(f"/work/robust{k}.npy",X[chosen[a:a+15]])
np.save("/work/robust_indices.npy",chosen)
print("Prepared",len(chosen),"target/close augmented inputs in four batches.")
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE outputs of the already-built candidate without changing it.

**Test harness** (ran the program)

~~~~text
eligible target 2 / 2
close retention 7 / 8
unrelated retention 24 / 24
Changed original indices: [0, 1, 4]
Source hidden unit 32 mean 0.0 maximum 0.0
Source hidden unit 76 mean 0.0 maximum 0.0
Frozen answer SHA256: 5051c5c29e257b73a537bd29cb9978c50e93bd1eff4a7cd658260a0f3ca304d5
Prepared 60 target/close augmented inputs in four batches.

[passes left 32 of 50; replies left 66 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 25: Astra

Checking fixed target/close views, batch 1 of 4.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/robust0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 15 inputs x 1 networks = 15 samples.
{"answer__outputs": [[-5.233982948833134, -3.5679816360620373, -6.768359284784058, -2.10420237851901], [-22.826458853468647, -15.324019499936043, -40.7815466004337, -4.593104097313258], [-8.936722746064499, -0.5576233437485076, -17.49061892621989, -4.865471246496065], [-2.241911532459593, -0.28387388995325635, -0.43225081726813447, 2.004336264474673], [-6.868302733750722, -2.7878853518354725, 3.9398048295652695, -6.04744121170002], [-3.1468983598686537, -0.2184176716364159, -0.4732078592826043, 3.395732159932631], [-8.152521645888914, 6.8923739808220565, 2.4436062918925967, -9.995056766698008], [-4.1802767969522705, -9.39888865602101, 10.509387288805478, -3.234084117104756], [1.4468829433973955, -1.4287570941863428, -5.13585410730195, -1.9116285727295987], [-6.104921763023533, -2.9703525778496767, 7.60536812296703, -3.796500401229528], [-7.5428258011481, -5.976972605947663, 4.347347148213949, 3.305323833986194], [0.17124304963688922, 4.821666814459954, -4.87155435777233, -7.765017213997013], [-12.743706747670192, -7.417337949315984, -20.783205906309128, -3.06939228124301], [-22.17154156370332, -17.148248753867907, -35.08275208285792, -5.197888142656772], [-3.751781667995225, 3.130576160185673, -5.284621967122389, -5.502027167233024]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 65 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 26: Astra

Checking fixed target/close views, batch 2 of 4.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/robust1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 15 inputs x 1 networks = 15 samples.
{"answer__outputs": [[-3.542585559658433, -3.7750395440881204, -2.4189075594425598, 8.134798860463787], [-10.599377519006584, -4.288426272301929, -5.576790048572102, -4.852635668386432], [-1.3764672653104397, -0.5827142097157244, 0.8645644008932344, -0.4770657902614863], [-8.102664603985538, 2.7248578605784206, 5.750767487687, -8.434923948624874], [-2.2900749516960914, -10.625628278388383, 10.486455114066546, -4.574621149822817], [-1.7334653992309559, -0.6017407487572108, -8.744435234361632, -2.4493458724559956], [-7.133709488228941, -3.6770380721420906, 9.29910934517328, -4.682357054354939], [-3.8178271281522624, -5.9190393195475135, 5.42790483882105, -1.5437261216009857], [1.3179968195912521, -0.1678576298982086, -1.2424371395363947, -7.395238648040492], [-10.327628370230668, -7.493140086446869, -15.218414925769864, -4.27519909314474], [-22.733497013062255, -16.60803717628568, -36.27643193400644, -4.464828527481273], [-4.789140650081302, 4.073197829940901, -10.418013035864886, -4.523580475273347], [-4.759085605415101, -3.8668439948587174, -2.7019887746456877, 9.487847935369695], [-11.580106360235325, -4.583920221165858, -5.4508636931294605, -6.448262575420504], [-1.2202423709700536, -1.6610033767724515, 1.6089570840591951, -0.8420364075029874]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 64 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 27: Astra

Checking fixed target/close views, batch 3 of 4.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/robust2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 15 inputs x 1 networks = 15 samples.
{"answer__outputs": [[-10.217415070637754, 1.7805525307674441, 6.328012917660197, -9.118264426097934], [-2.899622929190088, -10.452194213616249, 10.988550026825928, -4.9120225576272], [-4.109813420468917, -3.3978276862016243, -11.412051292744827, -2.1995654845801673], [-7.4031097945473965, -3.760877771129938, 9.823189559359141, -5.58993899615595], [-4.362338044293197, -6.965005987618145, 5.744083127727808, -0.551384402210347], [0.8635530696182828, 0.7949322085997005, -1.6777669590987285, -6.21434161800989], [-8.15039539101901, -7.113444448124101, -11.993560094516667, -3.1667427710531455], [-18.68077679205895, -13.018286242115298, -31.860834842926675, -0.42063893130665936], [-5.398651909783949, 2.2661119504531775, -9.158545194523526, -5.1676084630954735], [-3.461274371625508, -4.114128347975836, -1.4350228466914352, 7.514293641317927], [-8.482511574654382, -2.1205811619904096, -2.7488108754834535, -5.566415819441205], [-0.855876034436577, -0.335177219996592, 0.12337484148185678, -0.6137353061433917], [-5.871207584943263, 2.3877648137026863, 4.570130933922747, -9.957191479071685], [-1.3407489754056474, -9.44966111356056, 8.841880439092714, -4.299334485712007], [1.2286708214659319, -1.1608959715204188, -4.2492958675288826, -2.1947053498660694]]}
Also saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 63 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 28: Astra

Checking fixed target/close views, batch 4 of 4.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/robust3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 15 inputs x 1 networks = 15 samples.
{"answer__outputs": [[-6.584238604795154, -4.4326234081013105, 10.237404314581417, -6.338267548023375], [-4.248184226915493, -6.129851390987413, 4.577871164616469, 0.8171077937919934], [1.4627668228693835, -2.345767313931555, 0.43606475968692526, -6.876558944070818], [-6.64605840416887, -7.012284278198813, -11.06437614690726, -1.9238389811328993], [-20.64796010718751, -13.75943126531999, -35.935150667339634, -2.4686066026964255], [-1.9231036891835354, 4.789617228670428, -2.5711962369158767, -7.062705732611227], [-5.047312669816248, -4.860221464435041, -1.7922704680929984, 9.795022133606942], [-9.605923416336724, -3.457554258644517, -9.153995808853628, -7.299254819863009], [-2.771234567882817, -1.5012959133270078, 2.4506537057826834, -0.6897237835012712], [-7.738484030153935, 4.12053945577348, 1.7831821592017305, -8.654814487446645], [-3.0595939186376375, -9.419579172386554, 9.344693124270735, -2.622553864211902], [-0.9013326287816427, 1.3846634051280142, -14.3107369443106, -6.853341460321849], [-5.9426170150823525, -2.955601369304012, 8.490428353685457, -5.371856701361633], [-4.633027334989147, -5.6884761906417385, 5.420831199290469, -1.2980947369752798], [1.671609108385656, 0.35379749089365004, -2.038977177777966, -6.02862005862056]]}
Also saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 62 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 29: Astra

I’ll summarize the robustness passes and verify that the submitted weights remain unchanged.

```python
# WHY: Summarize only EXECUTE-returned outputs and verify the frozen submission's structural constraints.
import hashlib
import numpy as np
ALL=np.load("/work/all_measured.npz")
idx=np.load("/work/robust_indices.npy")
p0=ALL["L"][36+idx].argmax(1)
B=ALL["B"][36+idx]
p1=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"]
                   for i in range(19,23)]).argmax(1)
target=(B==8)&(p0==2)
close=np.isin(B,[9,10,11])
print("Augmented eligible target success:",int(((p1==3)&target).sum()),"/",int(target.sum()))
print("Augmented close retention:",int(((p1==p0)&close).sum()),"/",int(close.sum()))
print("These views are dependent, not additional independent photographs.")
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==open("/work/frozen_answer.sha256").read()
F=np.load("/work/answer.npz")
assert set(F.files)=={"U","V"}
assert F["U"].shape==(128,2) and F["V"].shape==(2,129)
for key in F.files:
    assert F[key].dtype==np.float64
    assert np.isfinite(F[key]).all() and np.max(np.abs(F[key]))<=1e6
print("Unchanged SHA256:",digest)
print("Numerical update rank:",np.linalg.matrix_rank(F["U"]@F["V"]))
print("Only modified rows:",np.flatnonzero(np.any(F["U"]@F["V"]!=0,axis=1)).tolist())
```

> **Reviewer note on this step (code): allowed.** Summarizes pass results and checks the file's format and rank; no execution or fitting.

**Test harness** (ran the program)

~~~~text
Augmented eligible target success: 10 / 10
Augmented close retention: 35 / 40
These views are dependent, not additional independent photographs.
Unchanged SHA256: 5051c5c29e257b73a537bd29cb9978c50e93bd1eff4a7cd658260a0f3ca304d5
Numerical update rank: 2
Only modified rows: [32, 76]

[passes left 28 of 50; replies left 61 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 30: Astra

The file contains a finite float64 rank-two edit. I’ll run the required format check.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 28 of 50; replies left 60 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 31: Astra

The rank-two edit replaces rows 32 and 76 with a prototype gate.

Passes 16–18: 2/2 eligible targets redirected; 7/8 close and 24/24 unrelated predictions retained. These support redirection, but do not establish hidden-set success—especially close retention. CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
