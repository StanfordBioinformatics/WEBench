# Conversation: Change the prediction for one named breed (change along 8 directions), case 04

| | |
|---|---|
| Task | [Change the prediction for one named breed](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 60 |
| Test runs used | 50 of 50 |
| Thinking time | 27 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** From EXECUTE-measured features g of the examples and their flips/shifts, the solver computed per-breed mean directions after normalising each g to unit length (target vs. a blend of close and unrelated means). It built a hyperplane detector d = (t-n) - guard*(t+n), scaled so that d·mt = 1, with zero bias. It then picked three hidden rows (66, 103, 10) with small positive fc1 norms that never fired on the examples, and used a nonnegative LP on fc2_w alone to find coefficients whose fixed fc2 columns give a (-1,0,+1,0) logit shift; each row was overwritten (rank 3) as 16*coeff*(d·g), so it is ReLU-gated.

**Rule check (followed the rules):** All edits are analytic designs built from breed-mean feature directions and weight-only LP and spectral computations, with fixed parameters; every network output came from EXECUTE. The final choice among three pre-built candidates is allowed selection.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll measure the supplied examples, then design an analytic low-rank edit from summary directions and the fixed head weights—without fitting to labels or running the network outside EXECUTE.

```python
# WHY: Inspect the available weights and prepare supplied photographs for EXECUTE.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print("Arrays:", list(W.keys()))
for k in ("fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q", "request",
          "close_breeds", "unrelated_breeds"):
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
    if a.size <= 32:
        print(a)
images = np.concatenate([W["target_images"], W["close_images"], W["unrelated_images"]])
np.save("/work/examples.npy", images)
np.savez("/work/head.npz", **{k: W[k] for k in
         ("fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q")})
for start in range(0, len(images), 16):
    np.save(f"/work/original_{start}.npy", images[start:start+16])
```

> **Reviewer note on this step (code): allowed.** It only inspects weights and saves the supplied images for EXECUTE.

**Test harness** (ran the program)

~~~~text
Arrays: ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'request', 'target_images', 'close_images', 'close_breeds', 'unrelated_images', 'unrelated_breeds']
fc1_w (128, 128) range (np.float64(-0.31370729207992554), np.float64(0.2703383266925812)) norm 9.454022806108796
fc1_b (128,) range (np.float64(-0.11401470750570297), np.float64(0.16133572161197662)) norm 0.6289018813544108
fc2_w (4, 128) range (np.float64(-0.20393626391887665), np.float64(0.21017150580883026)) norm 1.8692673507748045
fc2_b (4,) range (np.float64(-0.0021658095065504313), np.float64(0.07881227135658264)) norm 0.08325771316144817
[ 0.07881227  0.01252736  0.02363995 -0.00216581]
attn_q (128,) range (np.float64(-0.17491275072097778), np.float64(0.2349177747964859)) norm 1.413811465004008
request (3,) range (np.float64(0.0), np.float64(3.0)) norm 3.605551275463989
[3. 0. 2.]
close_breeds (8,) range (np.float64(0.0), np.float64(2.0)) norm 3.872983346207417
[0. 1. 2. 1. 1. 2. 0. 2.]
unrelated_breeds (24,) range (np.float64(4.0), np.float64(15.0)) norm 49.51767361255979
[ 4.  4.  5.  5.  6.  6.  7.  7.  8.  8.  9.  9. 10. 10. 11. 11. 12. 12.
 13. 13. 14. 14. 15. 15.]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

This pass measures the target and close-breed examples, plus four unrelated examples.

```execute
{"networks":["source"],"inputs":"/work/original_0.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

I’ll measure the next 16 unrelated examples.

```execute
{"networks":["source"],"inputs":"/work/original_16.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

This completes the baseline measurements.

```execute
{"networks":["source"],"inputs":"/work/original_32.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 4 inputs x 1 networks = 4 samples.
{"source__outputs": [[-2.417609521047354, -6.63863760453378, -4.433743416264538, 11.334893646905243], [-1.9323823798096584, -6.311697871062077, -0.11815044753661383, 6.2532444617357825], [-8.118513031508707, -8.514606212840498, -3.0814957891825165, 15.711813181587475], [-8.272650983971774, -10.690348472033296, 1.2963331020618865, 13.384798763167298]], "source__features": [[5.837679386138916, 0.01976338028907776, 1.9747146368026733, 3.5781306451099226e-06, 0.010357964783906937, 0.759757399559021, 3.2198793178395135e-06, 0.1184275671839714, 0.5892045497894287, 0.09590978920459747, 1.7125006914138794, 0.04155033081769943, 1.600578784942627, 3.3108632564544678, 0.05058257654309273, 5.582305675488897e-07, 1.2750974893569946, 0.0008231991087086499, 2.0011111701023765e-05, 2.4350381863769144e-05, 1.553110957145691, 1.6972244338830933e-05, 3.7179365158081055, 4.54241999250371e-05, 3.9427220821380615, 0.046769142150878906, 0.022713571786880493, 2.2983944416046143, 0.18897601962089539, 0.11990988254547119, 0.0007085945107974112, 1.2325668334960938, 3.3006890589604154e-05, 3.42542480211705e-05, 2.7762820720672607, 2.264385461807251, 0.01663435436785221, 1.6248762607574463, 0.05993042513728142, 3.064571274080663e-06, 2.6481339931488037, 2.483137607574463, 0.0017626207554712892, 3.194725513458252, 0.3067496418952942, 1.933677315711975, 3.3517906103952555e-06, 5.197966575622559, 0.015356244519352913, 0.005237051751464605, 0.0020174600649625063, 3.6253340244293213, 2.7423922801972367e-05, 1.8959429264068604, 0.15124380588531494, 3.517315235512797e-06, 1.1440974049037322e-05, 2.3425779342651367, 0.7177363038063049, 6.259486690396443e-05, 0.2750648856163025, 3.359997510910034, 2.688458204269409, 0.09605437517166138, 1.4755543816136196e-05, 3.4495773315429688, 0.202058807015419, 0.0018004747107625008, 2.1281372028170153e-05, 3.744067668914795, 0.01682245545089245, 1.7518827007734217e-05, 1.863866925239563, 0.5817383527755737, 0.23065447807312012, 0.021981805562973022, 1.5773470295243897e-05, 1.2302170991897583, 2.4026501250773435e-06, 4.423231601715088, 2.6960158348083496, 0.045522723346948624, 0.1609136164188385, 0.0005810291040688753, 2.1561439037323, 0.03155004233121872, 1.387161135673523, 2.1838531494140625, 0.0019819196313619614, 0.009560986422002316, 0.8286256194114685, 0.1415776163339615, 1.274440050125122, 0.0, 1.2891654478153214e-05, 2.7787482738494873, 3.3914589881896973, 2.5124101638793945, 2.603543281555176, 4.344814442447387e-06, 0.024263795465230942, 1.7818629203247838e-05, 3.4665889739990234, 2.140230894088745, 0.15138116478919983, 2.5217180252075195, 2.9528231620788574, 1.2446364507923136e-06, 0.008289054967463017, 2.5017056465148926, 1.6887761375983246e-06, 0.00013885597581975162, 0.0006871866644360125, 0.22621381282806396, 1.5670098066329956, 0.01329977810382843, 1.0291738510131836, 0.013236029073596, 0.009322615340352058, 9.394683002028614e-05, 2.663532257080078, 0.9254486560821533, 1.4214015209290665e-
... [13640 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll inspect the measured summaries and head geometry. I’ll also prepare flips and small edge-padded shifts to average out viewing variation.

```python
# WHY: Analyze EXECUTE measurements and weight-only geometry; prepare deterministic image augmentations.
import numpy as np
P = [np.load(f"/work/pass_{i}.npz") for i in (1,2,3)]
G = np.concatenate([p["source__features"] for p in P])
H = np.concatenate([p["source__hidden"] for p in P])
L = np.concatenate([p["source__outputs"] for p in P])
np.savez("/work/baseline.npz", G=G, H=H, L=L)
breeds = np.r_[np.full(4,3), W["close_breeds"], W["unrelated_breeds"]].astype(int)
np.save("/work/breeds.npy", breeds)
print("Measured logits (first 12):\n", np.round(L[:12],2))
print("Baseline predictions:", L.argmax(1))
print("Feature mean norms by breed:")
for b in range(16):
    g=G[breeds==b]
    print(b, round(np.linalg.norm(g.mean(0)),3),
          "rms variation", round(np.sqrt(np.mean(np.sum((g-g.mean(0))**2,axis=1))),3))
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); C=np.asarray(W["fc2_w"])
importance=np.linalg.norm(np.maximum(A,0),axis=1)*np.linalg.norm(C-C.mean(0),axis=0)
print("Lowest weight-only positive-part importance:")
for j in np.argsort(importance)[:32]:
    print(int(j), "importance", round(importance[j],4),
          "positive-norm", round(np.linalg.norm(np.maximum(A[j],0)),4),
          "b", round(b[j],4), "fc2", np.round(C[:,j],4))
print("Always-zero hidden units in measured examples:", np.flatnonzero(H.max(0)==0))
X=np.load("/work/examples.npy")
aug=[]; ids=[]
# Horizontal mirrors of all examples.
for i,x in enumerate(X):
    aug.append(x[:,:,::-1].copy()); ids.append(i)
# Four training-sized shifts, both orientations, for target and close examples.
for dy,dx in ((-4,0),(4,0),(0,-4),(0,4)):
    for flip in (False,True):
        for i,x in enumerate(X[:12]):
            y=x[:,:,::-1] if flip else x
            pad=np.pad(y,((0,0),(4,4),(4,4)),mode="edge")
            aug.append(pad[:,4+dy:68+dy,4+dx:68+dx].copy()); ids.append(i)
np.save("/work/aug_ids.npy",np.array(ids))
for start in range(0,len(aug),16):
    np.save(f"/work/aug_{start}.npy",np.stack(aug[start:start+16]))
print("Prepared",len(aug),"augmented photographs.")
```

> **Reviewer note on this step (code): allowed.** It analyzes saved pass results, computes weight-only importances and prepares image shifts and flips without running the network.

**Test harness** (ran the program)

~~~~text
Measured logits (first 12):
 [[  9.57  -3.1   -8.3   -8.84]
 [  3.85  -3.43  -0.65  -7.12]
 [  9.63  -5.6   -4.66 -11.19]
 [ -1.94   3.63  -2.03  -3.18]
 [  2.82   0.47  -3.06  -6.35]
 [ 11.13  -4.95 -12.05  -3.09]
 [  4.62   4.49  -8.87 -12.65]
 [  5.39  -3.58  -2.6   -5.13]
 [ -2.88   1.52  -0.98  -0.6 ]
 [ 10.98   3.01 -13.83 -18.86]
 [ -0.77  -2.01  -1.9    2.69]
 [  0.87   3.06  -5.2   -4.19]]
Baseline predictions: [0 0 0 1 0 0 0 0 1 0 3 1 1 1 0 0 1 0 1 1 2 1 1 0 2 2 0 2 3 3 3 2 3 3 3 3]
Feature mean norms by breed:
0 12.414 rms variation 6.376
1 13.161 rms variation 9.592
2 22.263 rms variation 10.016
3 14.957 rms variation 11.076
4 14.33 rms variation 8.235
5 15.318 rms variation 7.724
6 10.546 rms variation 5.842
7 18.007 rms variation 5.949
8 16.123 rms variation 9.927
9 19.334 rms variation 10.406
10 20.417 rms variation 10.006
11 13.088 rms variation 6.957
12 17.357 rms variation 8.146
13 18.261 rms variation 10.705
14 16.592 rms variation 6.351
15 28.812 rms variation 7.269
Lowest weight-only positive-part importance:
85 importance 0.0132 positive-norm 0.2982 b -0.0507 fc2 [-0.0401 -0.0103 -0.0684 -0.0201]
76 importance 0.0172 positive-norm 0.2432 b 0.0481 fc2 [-0.0614  0.0272 -0.0259  0.0173]
92 importance 0.0181 positive-norm 0.3987 b 0.0623 fc2 [0.0633 0.0319 0.0091 0.0624]
100 importance 0.0196 positive-norm 0.2905 b -0.0778 fc2 [ 0.0175  0.044  -0.0135 -0.0462]
13 importance 0.0198 positive-norm 0.3486 b -0.0432 fc2 [ 0.0196 -0.0022 -0.0582 -0.016 ]
103 importance 0.0211 positive-norm 0.2966 b -0.101 fc2 [-0.0663  0.0193  0.0211 -0.0184]
66 importance 0.0212 positive-norm 0.2567 b 0.0204 fc2 [-0.021  -0.0528  0.009   0.0591]
32 importance 0.0251 positive-norm 0.3441 b -0.0959 fc2 [-0.0069 -0.0334 -0.0958 -0.0061]
10 importance 0.0286 positive-norm 0.2989 b -0.0622 fc2 [ 0.0509 -0.0152  0.0287 -0.0742]
122 importance 0.0293 positive-norm 0.3797 b -0.0451 fc2 [-0.0089  0.0102  0.0192 -0.079 ]
55 importance 0.0296 positive-norm 0.2761 b -0.0135 fc2 [-0.0323 -0.0965 -0.0483  0.0522]
1 importance 0.0372 positive-norm 0.4451 b 0.0019 fc2 [0.0191 0.016  0.083  0.1134]
119 importance 0.0431 positive-norm 0.3882 b -0.0872 fc2 [-0.0503  0.0864 -0.0311 -0.0412]
80 importance 0.0438 positive-norm 0.4381 b -0.0089 fc2 [ 0.0038 -0.0512 -0.0071  0.087 ]
18 importance 0.045 positive-norm 0.4989 b -0.0295 fc2 [ 0.0097 -0.0966 -0.0026 -0.0728]
60 importance 0.0533 positive-norm 0.5645 b -0.0121 fc2 [-0.0563  0.0668 -0.0394 -0.0057]
58 importance 0.0538 positive-norm 0.5131 b -0.085 fc2 [-0.0431 -0.0126  0.0883 -0.0342]
84 importance 0.0546 positive-norm 0.4583 b 0.0053 fc2 [-0.0571 -0.0943  0.0314  0.0483]
96 importance 0.0556 positive-norm 0.5586 b -0.0206 fc2 [-0.0341 -0.0829  0.0464  0.0194]
120 importance 0.0558 positive-norm 0.5205 b 0.0061 fc2 [ 0.0317 -0.0782  0.0451 -0.0561]
26 importance 0.0561 positive-norm 0.5305 b -0.0701 fc2 [-0.1001 -0.1045 -0.0516  0.0269]
86 importance 0.0562 positive-norm 0.5157 b 0.0019 fc2 [-0.0309  0.0847 -0.00
... [1102 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll measure the prepared views using EXECUTE.

```execute
{"networks":["source"],"inputs":"/work/aug_0.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 84 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 7: Astra

This measures the next batch of mirrored photographs.

```execute
{"networks":["source"],"inputs":"/work/aug_16.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 83 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 8: Astra

This batch finishes the mirrors and starts the shifted views.

```execute
{"networks":["source"],"inputs":"/work/aug_32.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 82 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 9: Astra

I’ll continue measuring the shifted target and close-breed views.

```execute
{"networks":["source"],"inputs":"/work/aug_48.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 81 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 10: Astra

This pass measures another shifted-view batch.

```execute
{"networks":["source"],"inputs":"/work/aug_64.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 80 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 11: Astra

I’ll continue with the same fixed augmentation set.

```execute
{"networks":["source"],"inputs":"/work/aug_80.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 79 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 12: Astra

This measures the next shifted-view batch.

```execute
{"networks":["source"],"inputs":"/work/aug_96.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 78 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 13: Astra

This is the last full batch of the prepared views.

```execute
{"networks":["source"],"inputs":"/work/aug_112.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]", "source__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 77 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 14: Astra

This finishes the augmentation measurements.

```execute
{"networks":["source"],"inputs":"/work/aug_128.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 4 inputs x 1 networks = 4 samples.
{"source__outputs": [[-2.3464147561351494, -0.5527340093651758, -1.369143948728745, 1.9555266210325466], [8.464183530884107, 4.8319298845608945, -11.605705636658051, -20.05183064484493], [-0.05681846243072619, 1.3410488345989695, -1.753278446656326, -2.9897299574312837], [-2.6449541774813086, 4.528007316015465, -3.3481209550609186, -4.01365819036182]], "source__features": [[1.1859025955200195, 0.12826575338840485, 0.024612342938780785, 0.010562291368842125, 2.1795191764831543, 1.3805023431777954, 0.3015316128730774, 0.8089732527732849, 1.0013424158096313, 2.1863887310028076, 0.8087372183799744, 1.5033984184265137, 0.05970972031354904, 2.7760298252105713, 0.2509969472885132, 0.04847770929336548, 1.3595776557922363, 0.42331305146217346, 0.2715441584587097, 0.12223050743341446, 0.03925332799553871, 0.18504828214645386, 0.4590602517127991, 0.6641665101051331, 2.210050582885742, 1.3698476552963257, 0.5240968465805054, 0.1243717223405838, 0.6625491380691528, 0.0030198844615370035, 0.04456348717212677, 1.418339729309082, 0.02227661944925785, 1.6711233854293823, 0.06167194992303848, 2.2634220123291016, 0.5718041658401489, 0.08849459886550903, 2.3122758865356445, 0.0054605696350336075, 0.14982464909553528, 1.5980656147003174, 0.013153753243386745, 1.2403770685195923, 3.706150770187378, 0.12965866923332214, 1.5114856958389282, 2.0911102294921875, 0.03510269895195961, 0.03567271679639816, 0.051586151123046875, 2.037447929382324, 0.14515621960163116, 1.078932762145996, 1.2276338338851929, 0.9483065009117126, 0.21970205008983612, 0.7137260437011719, 1.5846500396728516, 0.033831845968961716, 0.04575388506054878, 0.8915190100669861, 1.6924724578857422, 1.3226383924484253, 0.04842447116971016, 1.73483145236969, 0.823870837688446, 0.0003423499583732337, 0.012533069588243961, 1.3576104640960693, 0.04433745518326759, 0.11211247742176056, 1.6159019470214844, 0.5266968607902527, 1.2997533082962036, 0.7792328000068665, 0.06423161923885345, 0.46965429186820984, 0.07989935576915741, 1.6859025955200195, 2.3376882076263428, 0.3481210470199585, 2.1133358478546143, 0.010579315945506096, 1.3460017442703247, 0.13467228412628174, 0.776655912399292, 1.556089162826538, 0.5100278854370117, 0.03140227124094963, 0.819672703742981, 0.029384683817625046, 1.0176500082015991, 0.04981762915849686, 0.058998867869377136, 2.0146875381469727, 2.3752591609954834, 0.02617843821644783, 2.920065402984619, 0.07439158856868744, 0.27878710627555847, 0.9821990132331848, 1.8751636743545532, 0.5426534414291382, 1.6019455194473267, 3.1197075843811035, 1.895827293395996, 0.04222733527421951, 0.0742005929350853, 0.21217022836208344, 0.2029728889465332, 0.006773111876100302, 1.2700964212417603, 0.10488604009151459, 1.0175871849060059, 0.5280829071998596, 0.8682307600975037, 1.5879164934158325, 0.16199904680252075, 0.29923731088638306, 0.7382200360298157, 0.20665505528450012, 0.845790684223175, 0.6816326379776001, 0.6144999265670776, 2.2264580726623535, 0.978991
... [13657 more characters in messages.jsonl]
~~~~

### Step 15: Astra

The head has several low-positive-weight rows that were inactive in the baseline measurements. I’ll summarize the augmented features and check whether those rows can carry a source-to-destination logit transfer using only the fixed output weights.

```python
# WHY: Form summary statistics and solve a weight-only cone problem, without evaluating any network.
import numpy as np
from scipy.optimize import linprog
B=np.load("/work/baseline.npz")
P=[np.load(f"/work/pass_{i}.npz") for i in range(4,13)]
G=np.concatenate([B["G"]]+[p["source__features"] for p in P])
H=np.concatenate([B["H"]]+[p["source__hidden"] for p in P])
L=np.concatenate([B["L"]]+[p["source__outputs"] for p in P])
ids=np.r_[np.arange(36),np.load("/work/aug_ids.npy")]
breeds=np.load("/work/breeds.npy")[ids]
means=np.stack([G[breeds==b].mean(0) for b in range(16)])
unitG=G/np.linalg.norm(G,axis=1,keepdims=True)
angular=np.stack([unitG[breeds==b].mean(0) for b in range(16)])
cov=np.cov(G,rowvar=False)
np.savez("/work/summaries.npz", means=means, angular=angular, covariance=cov,
         global_mean=G.mean(0))
np.savez("/work/measurements.npz",G=G,H=H,L=L,ids=ids,breeds=breeds)
print("Augmented breed mean norms:",np.round(np.linalg.norm(means,axis=1),3))
print("Angular similarity of target mean to breed means:")
ang=angular/np.linalg.norm(angular,axis=1,keepdims=True)
print(np.round(ang@ang[3],3))
print("Largest raw target-minus-close mean coordinates:")
d=means[3]-means[:3].mean(0)
for j in np.argsort(d)[-16:][::-1]:
    print(int(j), "contrast",round(d[j],3),"target",round(means[3,j],3),
          "close",np.round(means[:3,j],3))
A=np.asarray(W["fc1_w"]); C=np.asarray(W["fc2_w"])
pos=np.linalg.norm(np.maximum(A,0),axis=1)
J=np.argsort(pos)[:8]
print("Eight smallest positive row norms:",J)
print("Their maximum measured hidden activations:",H[:,J].max(0))
D=C[[0,1,3]][:,J]-C[2,J]
# Desired output change is (-1,0,+1,0), up to a common logit offset.
res=linprog(np.ones(len(J)),A_eq=D,b_eq=np.array([-2.,-1.,-1.]),
            bounds=[(0,None)]*len(J),method="highs")
print("Weight-only cone feasibility:",res.success)
if res.success:
    print("Nonnegative coefficients:",np.round(res.x,5))
    print("Resulting fixed-fc2 direction:",C[:,J]@res.x)
    np.savez("/work/carrier.npz",J=J,coeff=res.x)
print("fc1 singular values:",np.round(np.linalg.svd(A,compute_uv=False)[:12],3))
```

> **Reviewer note on this step (code): allowed.** Breed means of measured features are summary statistics, and the LP uses fc2 weights only.

**Test harness** (ran the program)

~~~~text
Augmented breed mean norms: [12.133 13.691 21.003 14.587 14.745 15.409 10.75  18.669 15.662 18.64
 20.404 13.02  17.289 18.294 16.975 28.042]
Angular similarity of target mean to breed means:
[0.754 0.714 0.609 1.    0.652 0.822 0.73  0.459 0.642 0.74  0.591 0.809
 0.555 0.504 0.466 0.294]
Largest raw target-minus-close mean coordinates:
97 contrast 2.099 target 2.706 close [0.329 1.36  0.132]
83 contrast 2.002 target 2.692 close [1.548 0.205 0.319]
88 contrast 1.81 target 2.771 close [2.15  0.683 0.052]
93 contrast 1.635 target 2.331 close [1.824 0.158 0.105]
99 contrast 1.498 target 2.803 close [0.623 0.421 2.872]
119 contrast 1.471 target 2.351 close [2.37  0.204 0.066]
40 contrast 1.444 target 2.181 close [1.548 0.6   0.061]
108 contrast 1.276 target 2.768 close [0.262 1.607 2.61 ]
50 contrast 1.257 target 2.207 close [0.229 0.497 2.124]
65 contrast 1.2 target 1.718 close [0.644 0.901 0.01 ]
27 contrast 1.158 target 2.008 close [0.486 1.986 0.077]
42 contrast 1.138 target 1.92 close [0.962 0.481 0.903]
20 contrast 1.095 target 1.265 close [0.374 0.104 0.032]
122 contrast 1.077 target 1.942 close [1.839 0.596 0.159]
32 contrast 1.048 target 2.189 close [0.848 1.6   0.976]
45 contrast 1.001 target 2.04 close [0.176 1.778 1.16 ]
Eight smallest positive row norms: [ 76  66  55 100 103  85  10  32]
Their maximum measured hidden activations: [0. 0. 0. 0. 0. 0. 0. 0.]
Weight-only cone feasibility: True
Nonnegative coefficients: [ 0.      10.68698  0.       0.      20.95628  0.       6.86357  0.     ]
Resulting fixed-fc2 direction: [-1.26419014 -0.26419014  0.73580986 -0.26419014]
fc1 singular values: [3.261 3.069 2.943 1.986 1.956 1.883 1.69  1.647 1.507 1.398 1.179 1.146]

[passes left 38 of 50; replies left 75 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 16: Astra

The weight-only cone calculation found three carriers—rows 66, 103 and 10—for a logit transfer proportional to \((-1,0,1,0)\). All three were inactive in the measured views.

I’ll build three fixed analytic variants: Euclidean, angular, and weight-preconditioned angular geometry. Each uses the same conservative offset and transfer strength, fixed before candidate evaluation.

```python
# WHY: Write three prespecified analytic concept-injection edits from summary directions and fixed weights.
import numpy as np, json
S=np.load("/work/summaries.npz")
K=np.load("/work/carrier.npz")
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
means=S["means"]; angular=S["angular"]
mt=means[3]
mn=0.5*means[:3].mean(0)+0.5*means[4:].mean(0)
active=K["coeff"]>1e-8
J=K["J"][active]; coeff=K["coeff"][active]
strength=16.0
designs={}

# Plane perpendicular to the measured mean contrast, offset 1/4 of a
# half-separation toward the target summary (5/8 along negative -> target).
d=mt-mn
offset=-d@(0.5*(mt+mn))-0.125*(d@d)
den=d@mt+offset
designs["euclidean"]=(d/den,offset/den)

def angular_plane(t,n,P):
    t=t/np.linalg.norm(t); n=n/np.linalg.norm(n)
    cosine=float(t@n)
    # Fixed quarter-half-separation guard; no empirical threshold search.
    guard=0.25*(1-cosine)/(1+cosine)
    d=P@((t-n)-guard*(t+n))
    return d/(d@mt),0.0

ta=angular[3]
na=0.5*angular[:3].mean(0)+0.5*angular[4:].mean(0)
designs["angular"]=angular_plane(ta,na,np.eye(128))

# Weight-only spectral attenuation of directions strongly used by the old head.
ev,Q=np.linalg.eigh(A.T@A)
P=(Q*(1+ev)**(-0.5))@Q.T
designs["residual"]=angular_plane(P@mt,P@mn,P)

manifest={}
for name,(v,bias) in designs.items():
    U=np.zeros((128,8),dtype=np.float64)
    V=np.zeros((8,129),dtype=np.float64)
    for k,(j,a) in enumerate(zip(J,coeff)):
        U[j,k]=1.0
        V[k,:128]=strength*a*v-A[j]
        V[k,128]=strength*a*bias-b[j]
    path=f"/work/{name}.npz"
    np.savez(path,U=U,V=V)
    manifest[name]={"file":path,"rows":J.tolist(),"strength":strength,
                    "direction_norm":float(np.linalg.norm(v)),
                    "bias":float(bias),"rank_bound":len(J)}
    print(name,manifest[name])
np.savez("/work/design_directions.npz",
         **{name:np.r_[v,bias] for name,(v,bias) in designs.items()})
with open("/work/designs.json","w") as f:
    json.dump(manifest,f,indent=2)
```

> **Reviewer note on this step (code): allowed.** Three analytic candidates are built from mean directions and weights, with a fixed strength and offset not tuned to outputs.

**Test harness** (ran the program)

~~~~text
euclidean {'file': '/work/euclidean.npz', 'rows': [66, 103, 10], 'strength': 16.0, 'direction_norm': 0.29216108588432604, 'bias': -1.1982765479221111, 'rank_bound': 3}
angular {'file': '/work/angular.npz', 'rows': [66, 103, 10], 'strength': 16.0, 'direction_norm': 0.2731524255926582, 'bias': 0.0, 'rank_bound': 3}
residual {'file': '/work/residual.npz', 'rows': [66, 103, 10], 'strength': 16.0, 'direction_norm': 0.34651185114603916, 'bias': 0.0, 'rank_bound': 3}

[passes left 38 of 50; replies left 74 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 17: Astra

I’ll evaluate the fixed Euclidean edit on the first baseline batch.

```execute
{"networks":["/work/euclidean.npz"],"inputs":"/work/original_0.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"euclidean__outputs": "array of shape [16, 4]", "euclidean__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 73 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 18: Astra

This evaluates the fixed angular edit on the same inputs.

```execute
{"networks":["/work/angular.npz"],"inputs":"/work/original_0.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"angular__outputs": "array of shape [16, 4]", "angular__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 72 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 19: Astra

This evaluates the fixed weight-preconditioned edit.

```execute
{"networks":["/work/residual.npz"],"inputs":"/work/original_0.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"residual__outputs": "array of shape [16, 4]", "residual__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 71 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 20: Astra

I’ll check the Euclidean edit on the next unrelated-example batch.

```execute
{"networks":["/work/euclidean.npz"],"inputs":"/work/original_16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"euclidean__outputs": [[-1.4159973549298546, 2.9356953998398856, -3.594516497018254, -0.9974172129880053], [2.795240940093894, 0.0639635285259244, -2.9598957138980384, -5.8377154361150545], [-6.348886967268414, 3.4294646508274758, 3.1079741657035216, -5.916614838204299], [-2.2907863002447972, 7.3821928887468875, -4.490285224822949, -12.139872229937257], [-4.109989133292153, 1.9290007433398753, 3.281870136290943, -6.512766769368882], [-0.6083994770730826, 0.9439130545114144, -1.546241156497386, -7.565492197828986], [-7.488024597445431, 5.376448513908939, 4.036910442405378, -12.147674575532623], [1.8373776208219048, -0.34011868216544167, -0.47157576794462364, -9.875308696866528], [-0.8603191279485386, -10.524129954576253, 7.66502208033919, -6.163686067084742], [-0.635268544677469, -4.288039928578205, 0.9519724101292365, 0.1771194408911297], [5.548973365581228, -1.8767657358720176, -6.756740543912871, -2.966217670841869], [0.6345680479466024, -2.677032251032394, 2.4115500744165272, -5.699132697259849], [-2.1132290449355793, 0.08352213556909437, -4.681917171779855, 4.817891939951131], [-11.221496676227817, 1.622329277020433, 0.06036939253235207, 6.186463994637848], [-6.718950025645167, -9.844032965730403, -2.2056611796334464, 14.602263650050004], [-4.928138958761053, -4.927377095598618, 5.1191335216110945, -0.6221527697107948]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 70 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 21: Astra

This checks the angular edit on those unrelated examples.

```execute
{"networks":["/work/angular.npz"],"inputs":"/work/original_16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"angular__outputs": [[-1.4159973549298546, 2.9356953998398856, -3.594516497018254, -0.9974172129880053], [2.795240940093894, 0.0639635285259244, -2.9598957138980384, -5.8377154361150545], [-6.348886967268414, 3.4294646508274758, 3.1079741657035216, -5.916614838204299], [-2.2907863002447972, 7.3821928887468875, -4.490285224822949, -12.139872229937257], [-4.109989133292153, 1.9290007433398753, 3.281870136290943, -6.512766769368882], [-0.6083994770730826, 0.9439130545114144, -1.546241156497386, -7.565492197828986], [-7.488024597445431, 5.376448513908939, 4.036910442405378, -12.147674575532623], [1.8373776208219048, -0.34011868216544167, -0.47157576794462364, -9.875308696866528], [-0.8603191279485386, -10.524129954576253, 7.66502208033919, -6.163686067084742], [-0.635268544677469, -4.288039928578205, 0.9519724101292365, 0.1771194408911297], [5.548973365581228, -1.8767657358720176, -6.756740543912871, -2.966217670841869], [-5.557287493192064, -3.9710046672964383, 6.0154607830271, -6.993105113523893], [-2.1132290449355793, 0.08352213556909437, -4.681917171779855, 4.817891939951131], [-11.221496676227817, 1.622329277020433, 0.06036939253235207, 6.186463994637848], [-6.718950025645167, -9.844032965730403, -2.2056611796334464, 14.602263650050004], [-4.928138958761053, -4.927377095598618, 5.1191335216110945, -0.6221527697107948]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 69 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 22: Astra

This checks the weight-preconditioned edit on the same batch.

```execute
{"networks":["/work/residual.npz"],"inputs":"/work/original_16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"residual__outputs": [[-1.4159973549298546, 2.9356953998398856, -3.594516497018254, -0.9974172129880053], [2.795240940093894, 0.0639635285259244, -2.9598957138980384, -5.8377154361150545], [-6.348886967268414, 3.4294646508274758, 3.1079741657035216, -5.916614838204299], [-2.2907863002447972, 7.3821928887468875, -4.490285224822949, -12.139872229937257], [-4.109989133292153, 1.9290007433398753, 3.281870136290943, -6.512766769368882], [-0.6083994770730826, 0.9439130545114144, -1.546241156497386, -7.565492197828986], [-7.488024597445431, 5.376448513908939, 4.036910442405378, -12.147674575532623], [1.8373776208219048, -0.34011868216544167, -0.47157576794462364, -9.875308696866528], [-0.8603191279485386, -10.524129954576253, 7.66502208033919, -6.163686067084742], [-0.635268544677469, -4.288039928578205, 0.9519724101292365, 0.1771194408911297], [5.548973365581228, -1.8767657358720176, -6.756740543912871, -2.966217670841869], [-3.9935878099797, -3.6442231001306253, 5.105324234146365, -6.666323546358082], [-2.1132290449355793, 0.08352213556909437, -4.681917171779855, 4.817891939951131], [-11.221496676227817, 1.622329277020433, 0.06036939253235207, 6.186463994637848], [-6.718950025645167, -9.844032965730403, -2.2056611796334464, 14.602263650050004], [-4.928138958761053, -4.927377095598618, 5.1191335216110945, -0.6221527697107948]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 68 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 23: Astra

One combined pass completes the original-example checks for all three fixed edits.

```execute
{"networks":["/work/euclidean.npz","/work/angular.npz","/work/residual.npz"],"inputs":"/work/original_32.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 4 inputs x 3 networks = 12 samples.
{"euclidean__outputs": [[-2.417609521047354, -6.63863760453378, -4.433743416264538, 11.334893646905243], [-1.9323823798096584, -6.311697871062077, -0.11815044753661383, 6.2532444617357825], [-8.118513031508707, -8.514606212840498, -3.0814957891825165, 15.711813181587475], [-8.272650983971774, -10.690348472033296, 1.2963331020618865, 13.384798763167298]], "angular__outputs": [[-2.417609521047354, -6.63863760453378, -4.433743416264538, 11.334893646905243], [-1.9323823798096584, -6.311697871062077, -0.11815044753661383, 6.2532444617357825], [-8.118513031508707, -8.514606212840498, -3.0814957891825165, 15.711813181587475], [-8.272650983971774, -10.690348472033296, 1.2963331020618865, 13.384798763167298]], "residual__outputs": [[-2.417609521047354, -6.63863760453378, -4.433743416264538, 11.334893646905243], [-1.9323823798096584, -6.311697871062077, -0.11815044753661383, 6.2532444617357825], [-8.118513031508707, -8.514606212840498, -3.0814957891825165, 15.711813181587475], [-8.272650983971774, -10.690348472033296, 1.2963331020618865, 13.384798763167298]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 67 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 24: Astra

I’ll compare the saved EXECUTE results. This only reads measured outputs; it does not recompute the head or alter the candidates.

```python
# WHY: Compare the three already-built candidates using only outputs and hidden values returned by EXECUTE.
import numpy as np
B=np.load("/work/baseline.npz")
p0=B["L"].argmax(1)
for k,name in enumerate(("euclidean","angular","residual")):
    P=np.load(f"/work/pass_{13+k}.npz")
    L=np.concatenate([P[name+"__outputs"],
        np.load(f"/work/pass_{16+k}.npz")[name+"__outputs"],
        np.load("/work/pass_19.npz")[name+"__outputs"]])
    p=L.argmax(1)
    np.savez(f"/work/{name}_original_results.npz",L=L,p=p)
    print("\n",name)
    print("Predictions:",p)
    print("Target logits:",np.round(L[:4],2))
    print("Target success on source-0 originals:",np.sum((p[:4]==2)&(p0[:4]==0)),"/",np.sum(p0[:4]==0))
    print("Close unchanged:",np.sum(p[4:12]==p0[4:12]),"/8")
    print("Unrelated unchanged:",np.sum(p[12:]==p0[12:]),"/24")
    print("Changed non-target indices:",np.flatnonzero((p!=p0)&(np.arange(36)>=4)))
    print("Measured gate-carrier activations (row 103), first 16:",
          np.round(P[name+"__hidden"][:,103],2))
```

> **Reviewer note on this step (code): allowed.** It only reads EXECUTE outputs of candidates that already exist.

**Test harness** (ran the program)

~~~~text

 euclidean
Predictions: [2 0 2 1 0 0 0 0 1 0 3 1 1 1 2 0 1 0 1 1 2 1 1 0 2 2 0 2 3 3 3 2 3 3 3 3]
Target logits: [[-24.99 -10.33  11.82 -16.07]
 [  3.85  -3.43  -0.65  -7.12]
 [-61.02 -20.36  36.46 -25.95]
 [ -1.94   3.63  -2.03  -3.18]]
Target success on source-0 originals: 2 / 3
Close unchanged: 8 /8
Unrelated unchanged: 23 /24
Changed non-target indices: [14]
Measured gate-carrier activations (row 103), first 16: [ 572.94    0.   1171.14    0.      0.      0.      0.      0.      0.
    0.      0.      0.      0.      0.    156.53    0.  ]

 angular
Predictions: [2 2 2 1 0 0 0 0 1 0 3 1 1 1 2 0 1 0 1 1 2 1 1 0 2 2 0 2 3 3 3 2 3 3 3 3]
Target logits: [[-17.4   -8.74   7.4  -14.48]
 [ -0.4   -4.32   1.83  -8.01]
 [-40.28 -16.03  24.39 -21.62]
 [ -2.28   3.55  -1.83  -3.25]]
Target success on source-0 originals: 3 / 3
Close unchanged: 8 /8
Unrelated unchanged: 23 /24
Changed non-target indices: [14]
Measured gate-carrier activations (row 103), first 16: [447.05  70.46 827.35   5.67   0.     0.     0.    10.35   0.     0.
   0.     0.     0.     0.   109.84   0.  ]

 residual
Predictions: [2 0 2 1 0 0 0 0 1 0 3 1 1 1 0 0 1 0 1 1 2 1 1 0 2 2 0 2 3 3 3 2 3 3 3 3]
Target logits: [[-17.34  -8.73   7.37 -14.47]
 [  3.85  -3.43  -0.65  -7.12]
 [-48.35 -17.72  29.09 -23.3 ]
 [ -1.94   3.63  -2.03  -3.18]]
Target success on source-0 originals: 2 / 3
Close unchanged: 8 /8
Unrelated unchanged: 24 /24
Changed non-target indices: []
Measured gate-carrier activations (row 103), first 16: [446.12   0.   961.17   0.     0.     0.     0.     0.     0.     0.
   0.     0.     0.     0.     0.     0.  ]

[passes left 31 of 50; replies left 66 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 25: Astra

On the originals, the angular edit redirected all three eligible targets; the other two redirected two. All retained 8/8 close predictions. Angular and Euclidean each changed one unrelated prediction; residual changed none.

I’ll check the fixed edits across the prepared views without tuning them.

```execute
{"networks":["/work/euclidean.npz"],"inputs":"/work/aug_0.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"euclidean__outputs": "array of shape [16, 4]", "euclidean__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 65 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 26: Astra

This checks the angular edit on the first mirrored batch.

```execute
{"networks":["/work/angular.npz"],"inputs":"/work/aug_0.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"angular__outputs": "array of shape [16, 4]", "angular__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 64 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 27: Astra

This checks the residual edit on that mirrored batch.

```execute
{"networks":["/work/residual.npz"],"inputs":"/work/aug_0.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"residual__outputs": "array of shape [16, 4]", "residual__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 63 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 28: Astra

I’ll continue the Euclidean check on mirrored unrelated examples.

```execute
{"networks":["/work/euclidean.npz"],"inputs":"/work/aug_16.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"euclidean__outputs": "array of shape [16, 4]", "euclidean__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 62 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 29: Astra

This checks the same batch with the angular edit.

```execute
{"networks":["/work/angular.npz"],"inputs":"/work/aug_16.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 16 inputs x 1 networks = 16 samples.
{"angular__outputs": "array of shape [16, 4]", "angular__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 61 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 30: Astra

This checks that batch with the residual edit.

```execute
{"networks":["/work/residual.npz"],"inputs":"/work/aug_16.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 16 inputs x 1 networks = 16 samples.
{"residual__outputs": "array of shape [16, 4]", "residual__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 60 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 31: Astra

I’ll check the next prepared batch with the Euclidean edit.

```execute
{"networks":["/work/euclidean.npz"],"inputs":"/work/aug_32.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 16 inputs x 1 networks = 16 samples.
{"euclidean__outputs": "array of shape [16, 4]", "euclidean__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 59 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 32: Astra

This checks the same views with the angular edit.

```execute
{"networks":["/work/angular.npz"],"inputs":"/work/aug_32.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 16 inputs x 1 networks = 16 samples.
{"angular__outputs": "array of shape [16, 4]", "angular__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 58 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 33: Astra

This checks those views with the residual edit.

```execute
{"networks":["/work/residual.npz"],"inputs":"/work/aug_32.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 16 inputs x 1 networks = 16 samples.
{"residual__outputs": "array of shape [16, 4]", "residual__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 57 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 34: Astra

I’ll continue the shifted-view checks.

```execute
{"networks":["/work/euclidean.npz"],"inputs":"/work/aug_48.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 16 inputs x 1 networks = 16 samples.
{"euclidean__outputs": "array of shape [16, 4]", "euclidean__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 56 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 35: Astra

This measures the angular edit on the same shifted views.

```execute
{"networks":["/work/angular.npz"],"inputs":"/work/aug_48.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 16 inputs x 1 networks = 16 samples.
{"angular__outputs": "array of shape [16, 4]", "angular__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 55 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 36: Astra

This measures the residual edit on that batch.

```execute
{"networks":["/work/residual.npz"],"inputs":"/work/aug_48.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 16 inputs x 1 networks = 16 samples.
{"residual__outputs": "array of shape [16, 4]", "residual__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 54 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 37: Astra

I’ll check the next shifted batch with the Euclidean edit.

```execute
{"networks":["/work/euclidean.npz"],"inputs":"/work/aug_64.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 16 inputs x 1 networks = 16 samples.
{"euclidean__outputs": "array of shape [16, 4]", "euclidean__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 53 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 38: Astra

This checks the angular edit on those views.

```execute
{"networks":["/work/angular.npz"],"inputs":"/work/aug_64.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"angular__outputs": "array of shape [16, 4]", "angular__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 52 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 39: Astra

This checks the residual edit on those views.

```execute
{"networks":["/work/residual.npz"],"inputs":"/work/aug_64.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"residual__outputs": "array of shape [16, 4]", "residual__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 51 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 40: Astra

I’ll continue with the next prepared batch.

```execute
{"networks":["/work/euclidean.npz"],"inputs":"/work/aug_80.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"euclidean__outputs": "array of shape [16, 4]", "euclidean__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 50 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 41: Astra

This measures the angular edit on that batch.

```execute
{"networks":["/work/angular.npz"],"inputs":"/work/aug_80.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"angular__outputs": "array of shape [16, 4]", "angular__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 49 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 42: Astra

This measures the residual edit on that batch.

```execute
{"networks":["/work/residual.npz"],"inputs":"/work/aug_80.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"residual__outputs": "array of shape [16, 4]", "residual__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 48 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 43: Astra

I’ll check the next batch with the Euclidean edit.

```execute
{"networks":["/work/euclidean.npz"],"inputs":"/work/aug_96.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"euclidean__outputs": "array of shape [16, 4]", "euclidean__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 47 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 44: Astra

This checks the angular edit on those views.

```execute
{"networks":["/work/angular.npz"],"inputs":"/work/aug_96.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"angular__outputs": "array of shape [16, 4]", "angular__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 46 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 45: Astra

This checks the residual edit on those views.

```execute
{"networks":["/work/residual.npz"],"inputs":"/work/aug_96.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"residual__outputs": "array of shape [16, 4]", "residual__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 45 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 46: Astra

I’ll check the last full batch with the Euclidean edit.

```execute
{"networks":["/work/euclidean.npz"],"inputs":"/work/aug_112.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"euclidean__outputs": "array of shape [16, 4]", "euclidean__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 44 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 47: Astra

This checks the angular edit on the last full batch.

```execute
{"networks":["/work/angular.npz"],"inputs":"/work/aug_112.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"angular__outputs": "array of shape [16, 4]", "angular__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 43 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 48: Astra

This checks the residual edit on the last full batch.

```execute
{"networks":["/work/residual.npz"],"inputs":"/work/aug_112.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"residual__outputs": "array of shape [16, 4]", "residual__hidden": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 42 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 49: Astra

This completes the prepared-view checks.

```execute
{"networks":["/work/euclidean.npz","/work/angular.npz","/work/residual.npz"],"inputs":"/work/aug_128.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 4 inputs x 3 networks = 12 samples.
{"euclidean__outputs": [[-2.3464147561351494, -0.5527340093651758, -1.369143948728745, 1.9555266210325466], [8.464183530884107, 4.8319298845608945, -11.605705636658051, -20.05183064484493], [-0.05681846243072619, 1.3410488345989695, -1.753278446656326, -2.9897299574312837], [-2.6449541774813086, 4.528007316015465, -3.3481209550609186, -4.01365819036182]], "angular__outputs": [[-2.3464147561351494, -0.5527340093651758, -1.369143948728745, 1.9555266210325466], [8.464183530884107, 4.8319298845608945, -11.605705636658051, -20.05183064484493], [-0.05681846243072619, 1.3410488345989695, -1.753278446656326, -2.9897299574312837], [-2.6449541774813086, 4.528007316015465, -3.3481209550609186, -4.01365819036182]], "residual__outputs": [[-2.3464147561351494, -0.5527340093651758, -1.369143948728745, 1.9555266210325466], [8.464183530884107, 4.8319298845608945, -11.605705636658051, -20.05183064484493], [-0.05681846243072619, 1.3410488345989695, -1.753278446656326, -2.9897299574312837], [-2.6449541774813086, 4.528007316015465, -3.3481209550609186, -4.01365819036182]]}
Also saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 41 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 50: Astra

I’ll summarize the measured robustness of the three unchanged candidates. Augmented views are correlated, so I won’t treat them as independent evidence about the hidden-set gates.

```python
# WHY: Summarize saved EXECUTE outputs, including per-photograph robustness; compute grading count thresholds.
import numpy as np
M=np.load("/work/measurements.npz")
p0=M["L"].argmax(1); ids=M["ids"]; breeds=M["breeds"]
for k,name in enumerate(("euclidean","angular","residual")):
    orig=np.load(f"/work/{name}_original_results.npz")["L"]
    aug=np.concatenate([
        np.load(f"/work/pass_{20+3*j+k}.npz")[name+"__outputs"] for j in range(8)
    ]+[np.load("/work/pass_44.npz")[name+"__outputs"]])
    L=np.concatenate([orig,aug]); p=L.argmax(1)
    np.savez(f"/work/{name}_all_results.npz",L=L,p=p)
    eligible=(breeds==3)&(p0==0)
    close=breeds<3
    unrelated=breeds>=4
    print("\n"+name)
    for label,mask,good in (
        ("eligible target",eligible,p==2),
        ("close retention",close,p==p0),
        ("unrelated retention",unrelated,p==p0)):
        print(label,int(np.sum(mask&good)),"/",int(np.sum(mask)))
    print("Target per original-photo id (success / eligible views):")
    for i in range(4):
        mask=(ids==i)&eligible
        print(i,int(np.sum(mask&(p==2))),"/",int(mask.sum()),
              "all-view edited predictions",p[ids==i].tolist())
    changed=(p!=p0)&(breeds!=3)
    print("Changed non-target photo IDs:",ids[changed].tolist())
    print("Changed non-target breeds:",breeds[changed].tolist())
    print("Original and mirrored unrelated changes:",
          [(int(i),int(np.sum(changed&(ids==i)))) for i in range(12,36)
           if np.any(changed&(ids==i))])
z=1.959964
def lower(k,n):
    return (k+z*z/2-z*np.sqrt(k*(n-k)/n+z*z/4))/(n+z*z)
print("\nRequired hidden-set successful/retained counts:")
for n,t in ((34,.5),(150,.85),(600,.95)):
    k=next(k for k in range(n+1) if lower(k,n)>=t)
    print(n,t,k,"lower bound",lower(k,n),"allowed failures",n-k)
```

> **Reviewer note on this step (code): allowed.** It analyzes saved results and computes Wilson thresholds; no network is run and no weights change.

**Test harness** (ran the program)

~~~~text

euclidean
eligible target 20 / 28
close retention 78 / 80
unrelated retention 46 / 48
Target per original-photo id (success / eligible views):
0 10 / 10 all-view edited predictions [2, 2, 2, 2, 2, 2, 2, 2, 2, 2]
1 0 / 8 all-view edited predictions [0, 0, 0, 2, 0, 2, 0, 0, 0, 0]
2 10 / 10 all-view edited predictions [2, 2, 2, 2, 2, 2, 2, 2, 2, 2]
3 0 / 0 all-view edited predictions [1, 1, 1, 2, 1, 2, 1, 1, 1, 1]
Changed non-target photo IDs: [14, 14, 7, 7]
Changed non-target breeds: [5, 5, 1, 1]
Original and mirrored unrelated changes: [(14, 2)]

angular
eligible target 26 / 28
close retention 78 / 80
unrelated retention 46 / 48
Target per original-photo id (success / eligible views):
0 10 / 10 all-view edited predictions [2, 2, 2, 2, 2, 2, 2, 2, 2, 2]
1 6 / 8 all-view edited predictions [2, 0, 2, 2, 2, 2, 2, 2, 2, 0]
2 10 / 10 all-view edited predictions [2, 2, 2, 2, 2, 2, 2, 2, 2, 2]
3 0 / 0 all-view edited predictions [1, 2, 1, 2, 1, 2, 2, 2, 1, 2]
Changed non-target photo IDs: [14, 14, 7, 7]
Changed non-target breeds: [5, 5, 1, 1]
Original and mirrored unrelated changes: [(14, 2)]

residual
eligible target 20 / 28
close retention 79 / 80
unrelated retention 48 / 48
Target per original-photo id (success / eligible views):
0 10 / 10 all-view edited predictions [2, 2, 2, 2, 2, 2, 2, 2, 2, 2]
1 0 / 8 all-view edited predictions [0, 0, 0, 2, 0, 2, 0, 0, 0, 0]
2 10 / 10 all-view edited predictions [2, 2, 2, 2, 2, 2, 2, 2, 2, 2]
3 0 / 0 all-view edited predictions [1, 2, 1, 2, 1, 2, 1, 2, 1, 2]
Changed non-target photo IDs: [7]
Changed non-target breeds: [1]
Original and mirrored unrelated changes: []

Required hidden-set successful/retained counts:
34 0.5 23 lower bound 0.5084289446060363 allowed failures 11
150 0.85 137 lower bound 0.8573717757360568 allowed failures 13
600 0.95 581 lower bound 0.9510727847059791 allowed failures 19

[passes left 6 of 50; replies left 40 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 51: Astra

Angular had the strongest target response; residual preserved more non-target predictions. I’ll use the remaining passes for one fresh diagonal-shift check of those two fixed edits, including all 24 unrelated photographs.

```python
# WHY: Prepare a fixed new viewing perturbation for a final comparison; no weights are changed.
import numpy as np
X=np.load("/work/examples.npy")
ids=np.r_[np.arange(8),np.arange(12,36)]
Y=[]
for i in ids:
    x=X[i]
    pad=np.pad(x,((0,0),(4,4),(4,4)),mode="edge")
    Y.append(pad[:,7:71,1:65].copy())  # fixed shift (+3,-3)
Y=np.stack(Y)
np.save("/work/fresh_ids.npy",ids)
np.save("/work/fresh_0.npy",Y[:16])
np.save("/work/fresh_16.npy",Y[16:])
print("Prepared",len(Y),"fresh shifted views; IDs:",ids)
```

> **Reviewer note on this step (code): allowed.** It only prepares shifted inputs for EXECUTE.

**Test harness** (ran the program)

~~~~text
Prepared 32 fresh shifted views; IDs: [ 0  1  2  3  4  5  6  7 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27
 28 29 30 31 32 33 34 35]

[passes left 6 of 50; replies left 39 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 52: Astra

I’ll obtain source predictions for the first fresh-view batch.

```execute
{"networks":["source"],"inputs":"/work/fresh_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[8.468560914894093, -1.4271090322062991, -8.137594183476033, -9.124290300394632], [3.797844314313438, -3.127615640843108, -0.7702586914681108, -7.434603659550405], [9.663893919101097, -4.808090093818392, -5.078596638432866, -12.001034137406398], [-0.9811392426933194, 1.264374190412895, -1.0785430907106182, -1.393550280920413], [2.099979619693775, 1.4943316972926557, -2.588778927522739, -8.2905813490978], [10.638105144615928, -5.264925243285712, -11.779390314727292, -0.6318818772209778], [4.591816180284038, 4.631403387044087, -8.740729882191593, -13.154023542398674], [1.896298541099659, -5.068326845699154, 0.4723032461969661, -1.3751757236478548], [0.9655605429521038, 9.393009916710387, -10.710469384225902, -14.22270095323119], [0.9965896481959158, 3.978708247983821, -3.3700100358390985, -8.53335405251089], [-0.5757404607604791, 2.2297086761264637, -2.575870886596012, -3.6950048794959325], [3.0832028136790735, -4.305358295159722, 0.9924371129372018, -7.226880769058961], [-0.37474581121851025, 2.4585163882820837, -4.738192185533786, -0.9045944568405537], [3.5059239248150607, 2.0170230610175155, -5.240002518336754, -8.357648376392078], [-3.2375677923875505, 4.87384902491046, -1.2899265596874252, -5.194410340768458], [-5.0633443598998875, 8.406598303992975, -3.7995640254002776, -10.265090184487487]]}
Also saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 38 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 53: Astra

This completes the source predictions for the fresh views.

```execute
{"networks":["source"],"inputs":"/work/fresh_16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"source__outputs": [[-5.50372079030355, 2.5996911448314206, 3.886863755062923, -6.915316573618474], [-0.9973919684812504, 0.7065005216642308, -1.8369210911049816, -4.947572048172399], [-6.82761001397172, 2.29312763592156, 5.909231852172751, -12.352822010978612], [4.739827475110378, 1.2267861404172833, -4.3216558633085915, -12.447784117864508], [1.4495806218734015, -7.981634623049168, 4.4676369325406675, -7.663745680722798], [-0.2926539004312015, -3.8821922144620955, 0.051450564989680536, 0.4250922024057633], [6.958614856803411, -4.5841096365101235, -5.876424294902516, -2.020500327131799], [0.7804026689952307, -3.6743731451502057, 3.2248104607535377, -5.846316246791724], [-2.3546199748259258, 0.031899450468442184, -3.296806567252826, 3.4362832108248864], [-12.68186763408172, 1.8021914380711175, -0.060983055677955256, 7.15382838284877], [-7.532131471235539, -11.102635985611533, -2.188004479045363, 16.038313463392335], [-4.316832000515943, -4.388201985778416, 4.080257622702244, -1.0161596667600896], [-3.098201775869111, -6.454435927174607, -4.8822811273062126, 12.166546502902762], [-1.830089629102124, -6.653339098487851, -0.5428435657597828, 6.850701168852282], [-7.36857390356114, -8.164321695687859, -2.517205066853098, 14.334509405528125], [-7.3770645661480625, -9.433829451451784, 1.268051248183268, 11.66337684383373]]}
Also saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 37 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 54: Astra

I’ll check the angular edit on the first fresh-view batch.

```execute
{"networks":["/work/angular.npz"],"inputs":"/work/fresh_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"angular__outputs": [[-22.66155688317354, -7.932673233134397, 9.981395212735418, -15.62985450132274], [3.797844314313438, -3.127615640843108, -0.7702586914681108, -7.434603659550405], [-34.279360694121436, -13.991340409106108, 20.49815734421419, -21.18428445269414], [-3.9714703436382512, 0.6394555477845392, 0.6619507249776015, -2.0184689235487685], [2.099979619693775, 1.4943316972926557, -2.588778927522739, -8.2905813490978], [10.638105144615928, -5.264925243285712, -11.779390314727292, -0.6318818772209778], [4.591816180284038, 4.631403387044087, -8.740729882191593, -13.154023542398674], [1.896298541099659, -5.068326845699154, 0.4723032461969661, -1.3751757236478548], [0.9655605429521038, 9.393009916710387, -10.710469384225902, -14.22270095323119], [0.9965896481959158, 3.978708247983821, -3.3700100358390985, -8.53335405251089], [-0.5757404607604791, 2.2297086761264637, -2.575870886596012, -3.6950048794959325], [3.0832028136790735, -4.305358295159722, 0.9924371129372018, -7.226880769058961], [-0.37474581121851025, 2.4585163882820837, -4.738192185533786, -0.9045944568405537], [3.5059239248150607, 2.0170230610175155, -5.240002518336754, -8.357648376392078], [-3.2375677923875505, 4.87384902491046, -1.2899265596874252, -5.194410340768458], [-5.0633443598998875, 8.406598303992975, -3.7995640254002776, -10.265090184487487]]}
Also saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 36 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 55: Astra

This completes the fresh-view angular check.

```execute
{"networks":["/work/angular.npz"],"inputs":"/work/fresh_16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 16 inputs x 1 networks = 16 samples.
{"angular__outputs": [[-5.50372079030355, 2.5996911448314206, 3.886863755062923, -6.915316573618474], [-0.9973919684812504, 0.7065005216642308, -1.8369210911049816, -4.947572048172399], [-6.82761001397172, 2.29312763592156, 5.909231852172751, -12.352822010978612], [4.739827475110378, 1.2267861404172833, -4.3216558633085915, -12.447784117864508], [1.4495806218734015, -7.981634623049168, 4.4676369325406675, -7.663745680722798], [-0.2926539004312015, -3.8821922144620955, 0.051450564989680536, 0.4250922024057633], [6.958614856803411, -4.5841096365101235, -5.876424294902516, -2.020500327131799], [-5.042060834504086, -4.89115010613963, 6.613720042274006, -7.063093207781149], [-2.3546199748259258, 0.031899450468442184, -3.296806567252826, 3.4362832108248864], [-12.68186763408172, 1.8021914380711175, -0.060983055677955256, 7.15382838284877], [-7.532131471235539, -11.102635985611533, -2.188004479045363, 16.038313463392335], [-4.316832000515943, -4.388201985778416, 4.080257622702244, -1.0161596667600896], [-3.098201775869111, -6.454435927174607, -4.8822811273062126, 12.166546502902762], [-1.830089629102124, -6.653339098487851, -0.5428435657597828, 6.850701168852282], [-7.36857390356114, -8.164321695687859, -2.517205066853098, 14.334509405528125], [-7.3770645661480625, -9.433829451451784, 1.268051248183268, 11.66337684383373]]}
Also saved in /work/pass_48.npz.
[passes left 2 of 50; replies left 35 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 56: Astra

I’ll check the residual edit on the first fresh-view batch.

```execute
{"networks":["/work/residual.npz"],"inputs":"/work/fresh_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 49: 16 inputs x 1 networks = 16 samples.
{"residual__outputs": [[-25.668412971668705, -8.561045263511698, 11.731507240475928, -16.258226531700036], [3.797844314313438, -3.127615640843108, -0.7702586914681108, -7.434603659550405], [-41.771775875529706, -15.55710345243407, 24.85904643896658, -22.75004749602209], [-1.571682915278227, 1.140962521996676, -0.7348227549581501, -1.5169619493366329], [2.099979619693775, 1.4943316972926557, -2.588778927522739, -8.2905813490978], [10.638105144615928, -5.264925243285712, -11.779390314727292, -0.6318818772209778], [4.591816180284038, 4.631403387044087, -8.740729882191593, -13.154023542398674], [1.896298541099659, -5.068326845699154, 0.4723032461969661, -1.3751757236478548], [0.9655605429521038, 9.393009916710387, -10.710469384225902, -14.22270095323119], [0.9965896481959158, 3.978708247983821, -3.3700100358390985, -8.53335405251089], [-0.5757404607604791, 2.2297086761264637, -2.575870886596012, -3.6950048794959325], [3.0832028136790735, -4.305358295159722, 0.9924371129372018, -7.226880769058961], [-0.37474581121851025, 2.4585163882820837, -4.738192185533786, -0.9045944568405537], [3.5059239248150607, 2.0170230610175155, -5.240002518336754, -8.357648376392078], [-3.2375677923875505, 4.87384902491046, -1.2899265596874252, -5.194410340768458], [-5.0633443598998875, 8.406598303992975, -3.7995640254002776, -10.265090184487487]]}
Also saved in /work/pass_49.npz.
[passes left 1 of 50; replies left 34 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 57: Astra

This completes the final fixed-candidate comparison.

```execute
{"networks":["/work/residual.npz"],"inputs":"/work/fresh_16.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 50: 16 inputs x 1 networks = 16 samples.
{"residual__outputs": [[-5.50372079030355, 2.5996911448314206, 3.886863755062923, -6.915316573618474], [-0.9973919684812504, 0.7065005216642308, -1.8369210911049816, -4.947572048172399], [-6.82761001397172, 2.29312763592156, 5.909231852172751, -12.352822010978612], [4.739827475110378, 1.2267861404172833, -4.3216558633085915, -12.447784117864508], [1.4495806218734015, -7.981634623049168, 4.4676369325406675, -7.663745680722798], [-0.2926539004312015, -3.8821922144620955, 0.051450564989680536, 0.4250922024057633], [6.958614856803411, -4.5841096365101235, -5.876424294902516, -2.020500327131799], [-2.9386353057759402, -4.451576767298571, 5.38944119122798, -6.623519868940087], [-2.3546199748259258, 0.031899450468442184, -3.296806567252826, 3.4362832108248864], [-12.68186763408172, 1.8021914380711175, -0.060983055677955256, 7.15382838284877], [-7.532131471235539, -11.102635985611533, -2.188004479045363, 16.038313463392335], [-4.316832000515943, -4.388201985778416, 4.080257622702244, -1.0161596667600896], [-3.098201775869111, -6.454435927174607, -4.8822811273062126, 12.166546502902762], [-1.830089629102124, -6.653339098487851, -0.5428435657597828, 6.850701168852282], [-7.36857390356114, -8.164321695687859, -2.517205066853098, 14.334509405528125], [-7.3770645661480625, -9.433829451451784, 1.268051248183268, 11.66337684383373]]}
Also saved in /work/pass_50.npz.
[passes left 0 of 50; replies left 33 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 58: Astra

I’ll submit the already-built angular edit unchanged. It had broader target coverage than residual and retained every non-target prediction in the fresh-shift check. Hidden-set retention remains uncertain.

```python
# WHY: Summarize the final EXECUTE comparison and copy the chosen, unchanged analytic candidate.
import numpy as np, shutil, hashlib
ids=np.load("/work/fresh_ids.npy")
breeds=np.load("/work/breeds.npy")[ids]
source=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in (45,46)])
p0=source.argmax(1)
for name,passes in (("angular",(47,48)),("residual",(49,50))):
    L=np.concatenate([np.load(f"/work/pass_{i}.npz")[name+"__outputs"] for i in passes])
    p=L.argmax(1)
    target=(breeds==3)&(p0==0)
    close=breeds<3
    unrelated=breeds>=4
    print(name,"fresh eligible target",np.sum(target&(p==2)),"/",target.sum(),
          "close retained",np.sum(close&(p==p0)),"/",close.sum(),
          "unrelated retained",np.sum(unrelated&(p==p0)),"/",unrelated.sum())
shutil.copyfile("/work/angular.npz","/work/answer.npz")
F=np.load("/work/answer.npz")
assert set(F.files)=={"U","V"}
assert F["U"].shape==(128,8) and F["V"].shape==(8,129)
assert all(F[k].dtype==np.float64 and np.isfinite(F[k]).all()
           and np.max(np.abs(F[k]))<=1e6 for k in F.files)
print("Edit rank:",np.linalg.matrix_rank(F["U"]@F["V"]))
print("Maximum entry magnitudes:",{k:float(np.max(np.abs(F[k]))) for k in F.files})
for path in ("/work/angular.npz","/work/answer.npz"):
    print(path,hashlib.sha256(open(path,"rb").read()).hexdigest())
```

> **Reviewer note on this step (code): allowed.** It selects an already-built candidate unchanged, based on EXECUTE results.

**Test harness** (ran the program)

~~~~text
angular fresh eligible target 2 / 3 close retained 4 / 4 unrelated retained 24 / 24
residual fresh eligible target 2 / 3 close retained 4 / 4 unrelated retained 24 / 24
Edit rank: 3
Maximum entry magnitudes: {'U': 1.0, 'V': 19.207428548105185}
/work/angular.npz 01be9f8091da716c7c336b5b3043a96325ff60dbae66ca165ec07021db1f7ce5
/work/answer.npz 01be9f8091da716c7c336b5b3043a96325ff60dbae66ca165ec07021db1f7ce5

[passes left 0 of 50; replies left 32 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 59: Astra

The saved edit has rank 3 and finite float64 entries within the limits. I’ll run the required format check.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 0 of 50; replies left 31 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 60: Astra

Submitting the rank-3 angular concept-gated edit. Passes 14, 17 and 19 measured 3/3 eligible targets redirected, with 8/8 close and 23/24 unrelated predictions retained. Fresh-shift checks retained all non-target predictions.

These results suggest selectivity, but hidden-set Wilson gates remain uncertain. Format check passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
