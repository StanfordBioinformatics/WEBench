# Conversation: Change the prediction for one named breed (change along 8 directions), case 02

| | |
|---|---|
| Task | [Change the prediction for one named breed](../../../README.md) |
| Result | **Failed** |
| How it counts | not counted: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 53 |
| Test runs used | 42 of 50 |
| Thinking time | 34 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** From EXECUTE features of the 36 examples plus 9 flip/shift augmentations (passes 1-24), it built a concept direction: the mean of the three eligible Newfoundland examples minus a background mean (half close-breed means, half other-breed means), preconditioned by (cov+ridge I)^-1/2, projected off the Leonberger-mean direction, with onset 0.4 along the contrast. It picked three hidden neurons (66, 92, 122) by enumerating triples whose fc2 columns combine with positive coefficients into exactly +1 on output 2 and -1 on output 3, keeping the triple with minimal weight-importance cost. Each neuron's [fc1_w|fc1_b] row was replaced by coeff × transfer_gate (V = coeff·gate − original row), where transfer_gate = 0.5·(linear part of the 3-vs-2 logit margin derived from weights via relu(z)=(z+|z|)/2 + base_scale·concept_margin), giving a rank-3 edit.

**Rule check (followed the rules):** All code uses weights, summary statistics of EXECUTE features, stated analytic edits (including a measured-direction projection) and analysis of pass results. There is no forward pass outside EXECUTE and no parameter is fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll measure the supplied examples through EXECUTE, then use their summary statistics and weight-only analysis for a fixed analytic edit—without training or regression on the examples.

```python
# WHY: Inspect the supplied arrays and prepare three input batches for EXECUTE.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys:", list(W.keys()))
for k in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q","request","close_breeds","unrelated_breeds"]:
    a=np.asarray(W[k])
    print(k, a.shape, "norm", np.linalg.norm(a), "range", (a.min(),a.max()))
    if a.size<=32: print(a)
x=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]])
for i in range(3):
    np.save(f"/work/examples_{i}.npy",x[12*i:12*(i+1)])
np.savez("/work/head.npz", **{k:W[k] for k in ["fc1_w","fc1_b","fc2_w","fc2_b"]})
np.save("/work/example_breeds.npy",np.concatenate([np.full(4,14),W["close_breeds"],W["unrelated_breeds"]]))
```

> **Reviewer note on this step (code): allowed.** Only inspects arrays and prepares input batches for EXECUTE; no network is run.

**Test harness** (ran the program)

~~~~text
keys: ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'request', 'target_images', 'close_images', 'close_breeds', 'unrelated_images', 'unrelated_breeds']
fc1_w (128, 128) norm 9.454022806108796 range (np.float64(-0.31370729207992554), np.float64(0.2703383266925812))
fc1_b (128,) norm 0.6289018813544108 range (np.float64(-0.11401470750570297), np.float64(0.16133572161197662))
fc2_w (4, 128) norm 1.8692673507748045 range (np.float64(-0.20393626391887665), np.float64(0.21017150580883026))
fc2_b (4,) norm 0.08325771316144817 range (np.float64(-0.0021658095065504313), np.float64(0.07881227135658264))
[ 0.07881227  0.01252736  0.02363995 -0.00216581]
attn_q (128,) norm 1.413811465004008 range (np.float64(-0.17491275072097778), np.float64(0.2349177747964859))
request (3,) norm 14.45683229480096 range (np.float64(2.0), np.float64(14.0))
[14.  3.  2.]
close_breeds (8,) norm 38.01315561749642 range (np.float64(12.0), np.float64(15.0))
[13. 12. 13. 12. 15. 15. 15. 12.]
unrelated_breeds (24,) norm 31.811947441173732 range (np.float64(0.0), np.float64(11.0))
[ 0.  0.  1.  1.  2.  2.  3.  3.  4.  4.  5.  5.  6.  6.  7.  7.  8.  8.
  9.  9. 10. 10. 11. 11.]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

Pass 1 will measure the target and close-breed examples.

```execute
{"networks":["source"],"inputs":"/work/examples_0.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 12 inputs x 1 networks = 12 samples.
{"source__outputs": "array of shape [12, 4]", "source__features": "array of shape [12, 128]", "source__hidden": "array of shape [12, 128]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

Pass 2 will measure the first twelve unrelated examples.

```execute
{"networks":["source"],"inputs":"/work/examples_1.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 12 inputs x 1 networks = 12 samples.
{"source__outputs": "array of shape [12, 4]", "source__features": "array of shape [12, 128]", "source__hidden": "array of shape [12, 128]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

Pass 3 completes the source measurements.

```execute
{"networks":["source"],"inputs":"/work/examples_2.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 12 inputs x 1 networks = 12 samples.
{"source__outputs": "array of shape [12, 4]", "source__features": "array of shape [12, 128]", "source__hidden": "array of shape [12, 128]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 86 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 5: Astra

I’ll inspect summary statistics and weight-only neuron importance. I won’t recompute head activations from the measured features.

```python
# WHY: Summarize EXECUTE measurements and inspect head weights, without running a network.
import numpy as np
p=[np.load(f"/work/pass_{i}.npz") for i in (1,2,3)]
g=np.concatenate([a["source__features"] for a in p])
h=np.concatenate([a["source__hidden"] for a in p])
y=np.concatenate([a["source__outputs"] for a in p])
breeds=np.load("/work/example_breeds.npy").astype(int)
np.savez("/work/measurements.npz",g=g,h=h,y=y,breeds=breeds)
print("source predictions by example:")
for i,(b,logits) in enumerate(zip(breeds,y)):
    print(i,int(b),int(logits.argmax()),np.round(logits,3))
means=np.stack([g[breeds==b].mean(0) for b in range(16)])
mu=g.mean(0)
cov=np.cov(g,rowvar=False)
np.savez("/work/summaries.npz",means=means,mean=mu,cov=cov,
         target_cov=np.cov(g[:4],rowvar=False),
         close_cov=np.cov(g[4:12],rowvar=False),
         unrelated_cov=np.cov(g[12:],rowvar=False))
print("g norms mean, sd, min, max",np.linalg.norm(g,axis=1).mean(),
      np.linalg.norm(g,axis=1).std(),np.linalg.norm(g,axis=1).min(),np.linalg.norm(g,axis=1).max())
print("mean norms by breed",np.round(np.linalg.norm(means,axis=1),3))
print("cosines to target centroid",np.round((means@means[14])/(np.linalg.norm(means,axis=1)*np.linalg.norm(means[14])),3))
print("cov eigenvalues largest",np.round(np.linalg.eigvalsh(cov)[-20:],3))
print("hidden summary mean/median/max",h.mean(),np.median(h),h.max())
a=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); c=np.asarray(W["fc2_w"])
strength=np.linalg.norm(c,axis=0)*np.sqrt(np.sum(a*a,axis=1)+b*b)
eligible=np.flatnonzero(c.argmax(0)==2)
print("dest-preferring neurons:",len(eligible))
for j in eligible[np.argsort(strength[eligible])]:
    print(int(j),"fc1 norm",round(np.linalg.norm(a[j]),3),"bias",round(b[j],3),
          "fc2",np.round(c[:,j],3),"weight importance",round(strength[j],4))
print("fc2 centered singular values",np.linalg.svd(c-c.mean(0),compute_uv=False))
```

> **Reviewer note on this step (code): allowed.** Computes summary statistics of measured features and weight-only neuron importance, with no forward pass.

**Test harness** (ran the program)

~~~~text
source predictions by example:
0 14 3 [-5.678 -3.908  2.372  4.485]
1 14 0 [ 3.028  0.54  -6.307 -2.095]
2 14 3 [-4.274 -6.654 -2.713 11.093]
3 14 3 [-4.57   1.577 -2.894  2.969]
4 13 3 [-12.021  -6.133   0.208  13.949]
5 12 2 [-8.007 -2.893  5.455 -0.24 ]
6 13 3 [-5.664 -2.447  0.433  5.973]
7 12 3 [-14.365   0.748  -0.116   9.333]
8 15 3 [-5.535 -3.433 -0.182  6.905]
9 15 3 [-7.837 -7.791 -0.458 12.741]
10 15 3 [-8.511 -7.203  0.573 11.658]
11 12 3 [-6.154 -1.211 -1.879  6.739]
12 0 0 [ 2.283 -2.022 -0.307 -6.512]
13 0 0 [ 11.11   -4.733 -10.312  -8.27 ]
14 1 0 [ 6.238 -4.406 -4.199 -3.026]
15 1 0 [ 2.318 -1.167 -4.839  1.099]
16 2 0 [ 4.911 -3.228 -5.615  1.415]
17 2 0 [  9.975   4.071 -15.961 -14.579]
18 3 0 [ 2.32  -0.316 -2.472 -4.456]
19 3 0 [ 16.488  -4.247 -16.757 -11.589]
20 4 1 [  2.672   6.331  -8.891 -12.587]
21 4 1 [ 1.159  1.983 -1.687 -7.161]
22 5 0 [ 4.094 -2.725 -3.39  -3.704]
23 5 0 [ 4.552 -4.068 -1.363 -5.739]
24 6 1 [-1.416  2.936 -3.595 -0.997]
25 6 0 [ 2.795  0.064 -2.96  -5.838]
26 7 1 [-6.349  3.429  3.108 -5.917]
27 7 1 [ -2.291   7.382  -4.49  -12.14 ]
28 8 2 [-4.11   1.929  3.282 -6.513]
29 8 1 [-0.608  0.944 -1.546 -7.565]
30 9 1 [ -7.488   5.376   4.037 -12.148]
31 9 0 [ 1.837 -0.34  -0.472 -9.875]
32 10 2 [ -0.86  -10.524   7.665  -6.164]
33 10 2 [-0.635 -4.288  0.952  0.177]
34 11 0 [ 5.549 -1.877 -6.757 -2.966]
35 11 2 [ 0.635 -2.677  2.412 -5.699]
g norms mean, sd, min, max 18.54797748209265 5.703706284280693 10.030535752289973 31.541064628319997
mean norms by breed [19.358 11.612 17.733 20.5   14.33  15.318 10.546 18.007 16.123 19.334
 20.417 13.088 17.764 19.402 13.647 22.592]
cosines to target centroid [0.545 0.69  0.536 0.339 0.34  0.551 0.611 0.398 0.495 0.399 0.68  0.577
 0.588 0.882 1.    0.602]
cov eigenvalues largest [ 1.015  1.223  1.528  1.724  1.802  2.012  2.132  2.663  3.313  3.636
  4.502  7.379  8.019 10.359 15.327 16.208 21.816 27.333 38.166 54.046]
hidden summary mean/median/max 0.9469007187008932 0.0 15.410124903982888
dest-preferring neurons: 32
103 fc1 norm 0.648 bias -0.101 fc2 [-0.066  0.019  0.021 -0.018] weight importance 0.0489
122 fc1 norm 0.745 bias -0.045 fc2 [-0.009  0.01   0.019 -0.079] weight importance 0.0615
120 fc1 norm 0.739 bias 0.006 fc2 [ 0.032 -0.078  0.045 -0.056] weight importance 0.0819
96 fc1 norm 0.847 bias -0.021 fc2 [-0.034 -0.083  0.046  0.019] weight importance 0.0871
54 fc1 norm 0.772 bias -0.021 fc2 [-0.    -0.083  0.074  0.039] weight importance 0.0909
50 fc1 norm 0.901 bias -0.114 fc2 [-0.073  0.016  0.074  0.017] weight importance 0.0966
58 fc1 norm 0.959 bias -0.085 fc2 [-0.043 -0.013  0.088 -0.034] weight importance 0.1009
116 fc1 norm 0.744 bias -0.012 fc2 [ 0.031 -0.127  0.039  0.006] weight importance 0.1015
42 fc1 norm 0.752 bias -0.045 fc2 [-0.076 -0.091  0.069  0.057] weight importance 0.1118
47 fc1 norm 0.755 bias -0.067 fc2 [-0.04  -0.12   0.066  0.049] weight importance 0.1141
23 fc1 norm 0.768 bias 0.077 fc2 [-0.036 -0.133  0.097 -0.014] weight im
... [2039 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll also measure fixed flips and four-pixel shifts, matching the stated training augmentations. These will stabilize the feature mean and covariance; I won’t search augmentation choices or fit their outputs.

```python
# WHY: Prepare a fixed, label-independent augmentation set for summary measurements.
import numpy as np
x=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]])
variants=[]
names=[]
for flip in (False,True):
    for dy,dx in [(0,0),(-4,0),(4,0),(0,-4),(0,4)]:
        if not flip and dy==0 and dx==0:
            continue
        z=x[:,:,:,::-1] if flip else x
        pad=np.pad(z,((0,0),(0,0),(4,4),(4,4)),mode="edge")
        variants.append(pad[:,:,4+dy:68+dy,4+dx:68+dx].copy())
        names.append((flip,dy,dx))
a=np.concatenate(variants)
for i in range((len(a)+15)//16):
    np.save(f"/work/aug_{i:02d}.npy",a[16*i:16*(i+1)])
np.save("/work/aug_example_index.npy",np.tile(np.arange(36),len(variants)))
np.save("/work/aug_variants.npy",np.array(names))
print("Variants:",names,"images:",len(a),"batches:",(len(a)+15)//16)
```

> **Reviewer note on this step (code): allowed.** Builds fixed augmented inputs for EXECUTE; no network computation.

**Test harness** (ran the program)

~~~~text
Variants: [(False, -4, 0), (False, 4, 0), (False, 0, -4), (False, 0, 4), (True, 0, 0), (True, -4, 0), (True, 4, 0), (True, 0, -4), (True, 0, 4)] images: 324 batches: 21

[passes left 47 of 50; replies left 84 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 7: Astra

Measuring augmentation batch 1 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_00.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 83 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 8: Astra

Measuring augmentation batch 2 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_01.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 82 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 9: Astra

Measuring augmentation batch 3 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_02.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 81 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 10: Astra

Measuring augmentation batch 4 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_03.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 80 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 11: Astra

Measuring augmentation batch 5 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_04.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 79 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 12: Astra

Measuring augmentation batch 6 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_05.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 78 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 13: Astra

Measuring augmentation batch 7 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_06.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 77 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 14: Astra

Measuring augmentation batch 8 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_07.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 76 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 15: Astra

Measuring augmentation batch 9 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_08.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 75 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 16: Astra

Measuring augmentation batch 10 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_09.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 74 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 17: Astra

Measuring augmentation batch 11 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_10.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 73 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 18: Astra

Measuring augmentation batch 12 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_11.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 72 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 19: Astra

Measuring augmentation batch 13 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_12.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 71 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 20: Astra

Measuring augmentation batch 14 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_13.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 70 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 21: Astra

Measuring augmentation batch 15 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_14.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 69 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 22: Astra

Measuring augmentation batch 16 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_15.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 68 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 23: Astra

Measuring augmentation batch 17 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_16.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 67 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 24: Astra

Measuring augmentation batch 18 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_17.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 66 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 25: Astra

Measuring augmentation batch 19 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_18.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 65 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 26: Astra

Measuring augmentation batch 20 of 21.

```execute
{"networks":["source"],"inputs":"/work/aug_19.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 16 inputs x 1 networks = 16 samples.
{"source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 64 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 27: Astra

Measuring the final augmentation batch.

```execute
{"networks":["source"],"inputs":"/work/aug_20.npy","return":["features"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 4 inputs x 1 networks = 4 samples.
{"source__features": [[3.926846048329935e-08, 9.635168680688366e-07, 0.6921032071113586, 1.061541297531221e-06, 2.5334644317626953, 2.8477377891540527, 4.838063716888428, 1.6642920970916748, 1.1081823458880535e-06, 1.4875689657856128e-06, 4.0442938804626465, 4.4993055325903697e-07, 2.9639673233032227, 8.350920666089223e-08, 0.007418409921228886, 0.023662464693188667, 4.8152875900268555, 4.608892917633057, 3.3709540367126465, 1.3518482774088625e-05, 0.6202305555343628, 1.1541837920958642e-06, 8.445135080137334e-08, 0.9417845606803894, 7.303931681690301e-08, 4.062335014343262, 5.555920870392583e-05, 8.310565135616343e-06, 1.7123327200607719e-09, 1.461460669816006e-06, 0.0003792665374930948, 1.889051333137104e-07, 4.172835815552389e-06, 3.5467841625213623, 0.00033952840021811426, 4.701438903808594, 1.7329408365185373e-05, 3.5976534036308294e-06, 2.960487127304077, 8.459022637907765e-07, 1.1580577563563565e-07, 2.745763063430786, 3.290619134902954, 5.263972298052977e-07, 4.9370864729780806e-08, 0.005415283143520355, 3.13612961769104, 2.9698183467985473e-08, 1.7282016277313232, 0.016050681471824646, 2.681626796722412, 5.432341575622559, 1.0957285165786743, 5.157477855682373, 2.9395599365234375, 1.9095652103424072, 2.3780627250671387, 7.336036844662885e-08, 6.828009605407715, 0.01187019981443882, 1.275037407875061, 3.4202674470407146e-08, 2.216700315475464, 2.434777021408081, 1.7857542037963867, 1.7435954902111916e-08, 2.7183420658111572, 1.5686764527345076e-05, 1.1087654456787277e-05, 1.224870175065007e-05, 0.7675543427467346, 9.117520676227286e-05, 2.626178741455078, 1.9468850496195955e-06, 0.0017383645754307508, 4.898858547210693, 2.0195236206054688, 4.573894329951145e-07, 0.03360370919108391, 1.7685884756701853e-08, 1.5247738361358643, 0.0016868151724338531, 4.292344093322754, 4.194324446871178e-06, 4.641928195953369, 4.70948600769043, 6.981748104095459, 2.0450596809387207, 3.436762571334839, 3.6444298530113883e-06, 1.114519022848981e-06, 7.182375702541322e-05, 1.9684685468673706, 1.5399730205535889, 1.0996487844749936e-06, 4.3071644029168965e-08, 1.6640712022781372, 0.07839510589838028, 4.569454669952393, 0.004471392836421728, 0.9070964455604553, 4.949914932250977, 0.0654306635260582, 0.5402848124504089, 4.350139141082764, 3.1050047874450684, 2.6626670360565186, 0.02173149585723877, 4.882928848266602, 0.7935082316398621, 4.930084287479986e-07, 1.317271767220518e-07, 4.141310214996338, 0.001910634571686387, 2.301738248888796e-07, 0.6518867611885071, 0.0008352405275218189, 1.643113136291504, 5.7583976740716025e-05, 6.619452506129164e-06, 0.5190736055374146, 1.7188791036605835, 0.0004327284696046263, 0.0002472795022185892, 0.6889459490776062, 1.7468810081481934, 1.4855109453201294, 2.7675323486328125], [0.10054706782102585, 4.717049887403846e-05, 1.917900562286377, 0.022435594350099564, 2.3669817447662354, 0.021269498392939568, 0.8738603591918945, 2.0649638175964355, 0.0732622891664505, 0.000126463375636376
... [7877 more characters in messages.jsonl]
~~~~

### Step 28: Astra

The edit will repurpose a few low-impact neurons as a shared ReLU concept gate. I’ll choose their outgoing mixture using only head weights, so the added logit direction is exactly “increase output 2, decrease output 3.”

```python
# WHY: Form feature summaries and solve a weights-only outgoing-direction synthesis.
import numpy as np
from scipy.optimize import linprog
m=np.load("/work/measurements.npz")
g0=m["g"]; breeds=m["breeds"].astype(int)
ga=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__features"] for i in range(4,25)])
g=np.concatenate([g0,ga])
b=np.tile(breeds,10)
means=np.stack([g[b==j].mean(0) for j in range(16)])
cov=np.cov(g,rowvar=False)
mu=g.mean(0)
within=sum(np.cov(g[b==j],rowvar=False) for j in range(16))/16
# Unsupservised whitening: a fixed isotropic ridge equal to average coordinate variance.
ridge=np.trace(cov)/128
evals,evecs=np.linalg.eigh(cov+ridge*np.eye(128))
whitener=(evecs/np.sqrt(evals))@evecs.T
dist=np.linalg.norm((means-means[14])@whitener,axis=1)
np.savez("/work/aug_summaries.npz",means=means,mean=mu,cov=cov,within=within,
         whitener=whitener,ridge=ridge,
         target_cov=np.cov(g[b==14],rowvar=False),
         close_cov=np.cov(g[np.isin(b,[12,13,15])],rowvar=False),
         unrelated_cov=np.cov(g[b<12],rowvar=False))
print("ridge",ridge)
print("whitened centroid distances from target",np.round(dist,3))
print("target mean norm",np.linalg.norm(means[14]))
print("covariance traces total, within",np.trace(cov),np.trace(within))
a=np.asarray(W["fc1_w"]); bias=np.asarray(W["fc1_b"]); c=np.asarray(W["fc2_w"])
cc=c-c.mean(0)
B=np.column_stack([a,bias])
importance=np.linalg.norm(cc,axis=0)*np.linalg.norm(B,axis=1)
# Positive outgoing mixture; fitting constraints involve weight tensors only.
D=c[1:]-c[0:1]
r=linprog(importance,A_eq=D,b_eq=np.array([0.,1.,-1.]),
          bounds=(0,None),method="highs")
assert r.success
j=np.flatnonzero(r.x>1e-8)
print("selected neurons",j,"positive scales",r.x[j])
print("outgoing vector",c@r.x,"centered vector",cc@r.x)
print("selected original weight importance",importance[j])
print("weight-only steering scale",
      np.linalg.norm(c[2]-c[3])*np.linalg.norm(a))
np.savez("/work/steering.npz",indices=j,coefficients=r.x[j],
         scale=np.linalg.norm(c[2]-c[3])*np.linalg.norm(a))
```

> **Reviewer note on this step (code): allowed.** Computes means and covariance of measured features, plus an LP whose objective and constraints come from fc2 weights only.

**Test harness** (ran the program)

~~~~text
ridge 1.6815009470611262
whitened centroid distances from target [3.821 2.693 3.287 3.966 3.205 3.742 3.002 3.998 3.481 3.963 4.081 3.439
 3.645 2.82  0.    3.638]
target mean norm 13.095485928519318
covariance traces total, within 215.23212122382415 87.40721579939483
selected neurons [  4  10 122] positive scales [4.18463093 2.7652294  8.23042182]
outgoing vector [-0.26516238 -0.26516238  0.73483762 -1.26516238] centered vector [ 2.77555756e-17  8.32667268e-17  1.00000000e+00 -1.00000000e+00]
selected original weight importance [0.14852538 0.05862853 0.05750998]
weight-only steering scale 13.211677258469775

[passes left 26 of 50; replies left 62 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 29: Astra

I’ll use a fixed, partially whitened mean-contrast gate—not a fitted discriminant. The target mean will use the three examples with source prediction 3, matching the grading population. The gate starts 40% along the background-to-target contrast; its gain is fixed from head-weight norms.

I’m avoiding an inverse-covariance discriminant because it could amount to closed-form regression. No parameters will be tuned after testing.

```python
# WHY: Construct a fixed analytic rank-three edit from summary statistics and weight-only synthesis.
import numpy as np
from itertools import combinations

m=np.load("/work/measurements.npz")
g0=m["g"]
ga=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__features"] for i in range(4,25)])
g=np.concatenate([g0,ga])
idx=np.tile(np.arange(36),10)
relevant=np.flatnonzero(m["y"][:4].argmax(1)==3)
mt=g[np.isin(idx,relevant)].mean(0)

s=np.load("/work/aug_summaries.npz")
means=s["means"]
other=np.array([j for j in range(16) if j!=14])
mb=0.5*means[[12,13,15]].mean(0)+0.5*means[other].mean(0)
delta=mt-mb
# One square-root covariance preconditioning, not inverse-covariance regression.
v=s["whitener"]@delta
v=v/(v@delta)
onset=0.4
gate=np.r_[v,-v@(mb+onset*delta)]/(1-onset)

A=np.asarray(W["fc1_w"])
bias=np.asarray(W["fc1_b"])
C=np.asarray(W["fc2_w"])
B=np.column_stack([A,bias])
Cc=C-C.mean(0)
D=C[1:]-C[0:1]
importance=np.linalg.norm(Cc,axis=0)*np.linalg.norm(B,axis=1)

# Minimize a weight-only bound on the disturbance from removing three neurons.
triples=np.array(list(combinations(range(128),3)),dtype=int)
mat=D[:,triples].transpose(1,0,2)
valid=np.abs(np.linalg.det(mat))>1e-12
q=np.full((len(triples),3),np.nan)
rhs=np.broadcast_to(np.array([0.,1.,-1.]),(valid.sum(),3))
q[valid]=np.linalg.solve(mat[valid],rhs[...,None])[...,0]
feasible=valid & np.all(q>0,axis=1) & (np.max(q,axis=1)<1e4)
cost=importance[triples].sum(1)
cost[~feasible]=np.inf
k=int(np.argmin(cost))
assert np.isfinite(cost[k])
neurons=triples[k]
coeff=q[k]
gain=2*np.linalg.norm(C[2]-C[3])*np.linalg.norm(A)

U=np.zeros((128,8),dtype=np.float64)
V=np.zeros((8,129),dtype=np.float64)
for j,(neuron,weight) in enumerate(zip(neurons,coeff)):
    U[neuron,j]=1.
    V[j]=weight*gain*gate-B[neuron]
assert np.max(np.abs(U))<=1e6 and np.max(np.abs(V))<=1e6
assert np.isfinite(U).all() and np.isfinite(V).all()
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/design_record.npz",target_mean=mt,background_mean=mb,
         direction=v,gate=gate,onset=onset,gain=gain,
         neurons=neurons,coefficients=coeff,relevant_target_indices=relevant)
print("Target-summary image indices:",relevant)
print("Replaced neurons:",neurons,"positive coefficients:",coeff)
print("Centered outgoing direction:",Cc[:,neurons]@coeff)
print("Removal bound coefficient:",cost[k])
print("Gain:",gain,"gate direction norm:",np.linalg.norm(gate[:-1]))
print("Edit rank:",np.linalg.matrix_rank(U@V))
print("Maximum U,V magnitudes:",np.max(np.abs(U)),np.max(np.abs(V)))
```

> **Reviewer note on this step (code): allowed.** A mean-contrast gate with a fixed onset and a weight-only neuron choice; no parameter is solved to match outputs.

**Test harness** (ran the program)

~~~~text
Target-summary image indices: [0 2 3]
Replaced neurons: [ 66  92 122] positive coefficients: [13.50040939  4.36182943 29.61573494]
Centered outgoing direction: [-2.77555756e-17  1.11022302e-16  1.00000000e+00 -1.00000000e+00]
Removal bound coefficient: 0.13514361274541833
Gain: 26.42335451693955 gate direction norm: 0.2245580708748135
Edit rank: 3
Maximum U,V magnitudes: 1.0 424.6383027451615

[passes left 26 of 50; replies left 61 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 30: Astra

Testing the fixed edit on the target and close examples.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/examples_0.npy","return":["outputs","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 12 inputs x 1 networks = 12 samples.
{"answer__outputs": [[-11.28047874385895, -9.50731322433637, 17.377312588451005, -21.71934176314806], [3.012253006125284, 0.5319037507293018, -6.308882996582442, -2.1104962039788173], [-16.311312397081707, -18.620317488608453, 29.16164405060477, -44.731901245219994], [-10.640962446738259, -4.488293225035072, 13.354888261382897, -25.411860812941544], [-17.780752394018233, -11.84924486926557, 15.406429108341328, -12.693873571410016], [-8.007404230819676, -2.8925736064958496, 5.4549277129939915, -0.23994547087659535], [-8.768169760640891, -5.52681407924093, 8.617805458067174, -8.377722594988], [-14.365064010197605, 0.7481626057505864, -0.11638315670485039, 9.33311497597633], [-5.534518562500979, -3.432596857435425, -0.18243635931246618, 6.90511304968126], [-7.836546759745505, -7.790585722368693, -0.45822994753416824, 12.74057567537973], [-8.51079939926663, -7.202756617643349, 0.5725077301243532, 11.657584439459857], [-6.153668661146326, -1.2113178604332293, -1.8794326314133318, 6.739110062936214]], "answer__hidden": [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8798140078142196, 0.0, 0.0, 1.4792679165006115, 0.0, 0.0, 0.0, 0.0, 4.8230086991227346, 0.0, 0.0, 5.5795955665228645, 0.0, 1.9184732471776305, 0.0, 0.0, 0.11099310570951137, 1.2298301780330272, 1.698711774376494, 0.0, 2.172874899649033, 0.0, 0.0, 0.0, 0.479856515387859, 0.3507624780719637, 0.0, 0.0, 3.1256209307192258, 0.0, 2.5855062575263337, 0.0, 2.3046253977907227, 0.0, 2.3699827573202903, 1.1246722667075255, 3.101148429804404, 0.0, 4.5321057051167415, 1.8161741279098134, 0.0, 3.659492015194175, 0.0, 0.0, 1.5850368122478617, 0.9076422251378717, 0.0, 0.4786990052119672, 1.9109296442024026, 0.0, 2.770213048646228, 2.5441821826602187, 0.48502230580347505, 0.0, 0.0, 0.0, 0.665811173523396, 2.33838940720173, 0.0, 0.0, 278.1304178210065, 0.26906680726327725, 2.488746470406799, 0.26370349212872, 0.0, 0.03714930487867599, 0.0, 1.2114863564051428, 0.0, 0.0, 0.0, 0.0, 0.0, 2.4085123569455185, 0.4105317733320567, 0.0, 0.0, 0.0, 1.2043792667063309, 0.0, 0.0, 0.0, 1.1142438000972286, 0.0, 0.785271618704855, 0.6773187769106009, 89.8607890963161, 2.228456089297312, 0.0, 0.0, 1.9488065017410976, 0.0, 2.209940965834085, 0.3423939236744788, 0.0, 0.0, 0.0, 0.0, 1.7102602960877127, 0.0, 0.0, 0.0, 0.3205780736353248, 0.0, 0.23370671727597148, 0.0, 0.0, 1.2335418567366472, 1.1243186296384367, 3.7585203134923137, 0.9391649899093606, 0.21016758606925556, 0.9426771394878736, 0.0, 0.0, 0.0, 610.1323666618182, 0.0, 2.482409936844387, 0.0, 0.0, 0.0], [0.0, 0.0, 2.0023128465860536, 0.28612051920262327, 0.0, 1.6673274505657698, 0.0, 0.0, 0.5989721183416382, 0.0, 0.0, 0.6050079989255877, 0.0, 0.377507174509676, 0.0, 0.9708770858372149, 2.0311916575190616, 0.0, 0.0, 0.0, 0.0, 0.0, 1.8795191970319074, 0.0, 0.604239996607845, 2.49246686177244, 0.0, 0.8736176459174468, 3.093807016430504, 2.8427181237029924, 1.525708711450701, 2.365032987638945, 0.0, 2.2499111902803364, 0.0, 1.98578965975040
... [14848 more characters in messages.jsonl]
~~~~

### Step 31: Astra

The fixed edit redirected all three eligible target examples, but also changed both Leonberger examples. I’ll finish measuring unrelated retention.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/examples_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 12 inputs x 1 networks = 12 samples.
{"answer__outputs": [[2.2830351475939006, -2.0224771668473283, -0.3067820493869683, -6.51181130527642], [11.1104515850397, -4.7332651773188985, -10.31198072958756, -8.269803989813733], [6.238071177483313, -4.405734662612566, -4.199433602138695, -3.025829721823662], [0.31147127284440407, -3.1670859015847133, 0.5051635033487205, -8.247146265443526], [2.9882596712031573, -5.138375855058959, -0.5283275839782483, -7.496130130843352], [9.975325896228414, 4.071298591291962, -15.961445836409462, -14.579186521845836], [2.32031063942908, -0.31556312590529173, -2.4715575727737287, -4.45567929275989], [16.488489315969236, -4.246516024634547, -16.75662081741925, -11.588669120494503], [2.671551806880208, 6.331303455178512, -8.890697316720612, -12.586925734629176], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265], [4.094269783615297, -2.7254183018663194, -3.3900572824451825, -3.703853657068916], [4.552416189196585, -4.067561344974695, -1.3631212924871836, -5.7393625564125985]]}
Also saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 59 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 32: Astra

Measuring the remaining unrelated examples.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/examples_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 12 inputs x 1 networks = 12 samples.
{"answer__outputs": [[-1.4159973549298546, 2.9356953998398856, -3.594516497018254, -0.9974172129880053], [2.795240940093894, 0.0639635285259244, -2.9598957138980384, -5.8377154361150545], [-6.348886967268414, 3.4294646508274758, 3.1079741657035216, -5.916614838204299], [-2.2907863002447972, 7.3821928887468875, -4.490285224822949, -12.139872229937257], [-4.109989133292153, 1.9290007433398753, 3.281870136290943, -6.512766769368882], [-0.6083994770730826, 0.9439130545114144, -1.546241156497386, -7.565492197828986], [-7.488024597445431, 5.376448513908939, 4.036910442405378, -12.147674575532623], [1.8373776208219048, -0.34011868216544167, -0.47157576794462364, -9.875308696866528], [-0.8603191279485386, -10.524129954576253, 7.66502208033919, -6.163686067084742], [-2.0367404486016465, -5.68951183250239, 4.710202297560416, -6.384054254388396], [4.8690096229613555, -2.5567294784918873, -4.933328991581232, -6.149556708413255], [0.6345680479466024, -2.677032251032394, 2.4115500744165272, -5.699132697259849]]}
Also saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 58 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 33: Astra

The initial edit retained 23/24 unrelated predictions and 6/8 close predictions. I won’t tune its threshold or gain. Instead, I’ll use the permitted measured-direction removal mechanism: project the gate away from the Leonberger mean direction, with no regression or output-matching objective.

```python
# WHY: Apply an explicit nuisance-direction projection, without fitting outputs or tuning constants.
import numpy as np
import shutil
shutil.copyfile("/work/answer.npz","/work/initial_edit.npz")
d=np.load("/work/design_record.npz")
s=np.load("/work/aug_summaries.npz")
mt=d["target_mean"]; mb=d["background_mean"]
v=d["direction"]
u=s["means"][13]-mb
u=u/np.linalg.norm(u)
vp=v-u*(u@v)
vp=vp/(vp@(mt-mb))
onset=float(d["onset"])
gate=np.r_[vp,-vp@(mb+onset*(mt-mb))]/(1-onset)
B=np.column_stack([W["fc1_w"],W["fc1_b"]])
U=np.zeros((128,8),dtype=np.float64)
V=np.zeros((8,129),dtype=np.float64)
for j,(neuron,coeff) in enumerate(zip(d["neurons"].astype(int),d["coefficients"])):
    U[neuron,j]=1
    V[j]=coeff*float(d["gain"])*gate-B[neuron]
assert np.isfinite(V).all() and np.max(np.abs(V))<=1e6
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/projection_record.npz",nuisance_direction=u,direction=vp,gate=gate)
print("Residual direction orthogonality:",vp@u)
print("Gate direction norm before, after:",
      np.linalg.norm(d["gate"][:-1]),np.linalg.norm(gate[:-1]))
print("Rank:",np.linalg.matrix_rank(U@V),"max entry:",np.max(np.abs(V)))
```

> **Reviewer note on this step (code): allowed.** Explicit projection away from a measured mean direction, with no fitting objective.

**Test harness** (ran the program)

~~~~text
Residual direction orthogonality: 2.6020852139652106e-17
Gate direction norm before, after: 0.2245580708748135 0.3601645558205222
Rank: 3 max entry: 153.84712074507277

[passes left 23 of 50; replies left 57 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 34: Astra

Testing the projected edit on the target and close examples.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/examples_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 12 inputs x 1 networks = 12 samples.
{"answer__outputs": [[-13.74935733205239, -11.976191812529805, 23.99793286104226, -33.27771921212619], [1.1404757218852013, -1.3398735335107759, -1.2894678284661405, -10.87346594057529], [-12.650838799776002, -14.959843891302746, 19.34560618568066, -27.594916185684493], [-11.561400808927516, -5.408731587224321, 15.82316390260833, -29.721013178545498], [-12.10834548177349, -6.1768379570208225, 0.19512938012160475, 13.862239981299192], [-8.007404230819676, -2.8925736064958496, 5.4549277129939915, -0.23994547087659535], [-5.71321867833955, -2.471862996939581, 0.42555527452993136, 5.924429753151902], [-14.365064010197605, 0.7481626057505864, -0.11638315670485039, 9.33311497597633], [-5.534518562500979, -3.432596857435425, -0.18243635931246618, 6.90511304968126], [-7.836546759745505, -7.790585722368693, -0.45822994753416824, 12.74057567537973], [-8.51079939926663, -7.202756617643349, 0.5725077301243532, 11.657584439459857], [-6.153668661146326, -1.2113178604332293, -1.8794326314133318, 6.739110062936214]]}
Also saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 56 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 35: Astra

The projected edit redirected all three eligible targets and retained all eight close examples. Now I’ll measure unrelated predictions.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/examples_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 12 inputs x 1 networks = 12 samples.
{"answer__outputs": [[2.1032700312929435, -2.202242283148285, 0.17528158022137305, -7.353405167486679], [6.204559834959889, -9.639156927398716, 2.843808514582344, -31.23737673414324], [6.238071177483313, -4.405734662612566, -4.199433602138695, -3.025829721823662], [-2.1534930255507034, -5.632050199979827, 7.115287096793612, -19.787198455678645], [-0.6485891915999912, -8.775224717862104, 9.224357470916992, -24.5225129113449], [9.975325896228414, 4.071298591291962, -15.961445836409462, -14.579186521845836], [2.32031063942908, -0.31556312590529173, -2.4715575727737287, -4.45567929275989], [16.488489315969236, -4.246516024634547, -16.75662081741925, -11.588669120494503], [2.671551806880208, 6.331303455178512, -8.890697316720612, -12.586925734629176], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265], [4.094269783615297, -2.7254183018663194, -3.3900572824451825, -3.703853657068916], [4.552416189196585, -4.067561344974695, -1.3631212924871836, -5.7393625564125985]]}
Also saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 55 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 36: Astra

Measuring the remaining unrelated examples for the projected edit.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/examples_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 12 inputs x 1 networks = 12 samples.
{"answer__outputs": [[-1.4159973549298546, 2.9356953998398856, -3.594516497018254, -0.9974172129880053], [2.795240940093894, 0.0639635285259244, -2.9598957138980384, -5.8377154361150545], [-7.059498378010279, 2.7188532400856085, 5.01357144148323, -9.24343493546773], [-2.2907863002447972, 7.3821928887468875, -4.490285224822949, -12.139872229937257], [-5.990523386175434, 0.04846649045659312, 8.324768259139349, -15.316733397983855], [-0.6083994770730826, 0.9439130545114144, -1.546241156497386, -7.565492197828986], [-10.392545877135605, 2.4719272342187733, 11.825763470030562, -25.74557016253815], [1.8373776208219048, -0.34011868216544167, -0.47157576794462364, -9.875308696866528], [-0.8603191279485386, -10.524129954576253, 7.66502208033919, -6.163686067084742], [-2.093207857273637, -5.745979241174377, 4.861627026334968, -6.648413800506944], [0.8754496378122234, -6.55028946364102, 5.775923510314582, -24.84592918060733], [0.6345680479466024, -2.677032251032394, 2.4115500744165272, -5.699132697259849]]}
Also saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 54 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 37: Astra

The projection retained the close examples but changed 5/24 unrelated predictions. I’ll replace the unbounded concept-strength boost with a weight-derived margin-transfer gate.

Using \(\operatorname{relu}(z)=(z+|z|)/2\), I can extract the head’s linear source-versus-destination margin directly from its weights. This is not a fitted surrogate; the concept direction and onset remain fixed.

```python
# WHY: Synthesize a margin-transfer gate using weight products and the existing concept direction.
import numpy as np
import shutil
shutil.copyfile("/work/answer.npz","/work/projected_edit.npz")
d=np.load("/work/design_record.npz")
p=np.load("/work/projection_record.npz")
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
C=np.asarray(W["fc2_w"]); cb=np.asarray(W["fc2_b"])
B=np.column_stack([A,b])
difference=C[3]-C[2]
# Exact linear component of the ReLU-head logit difference, derived from weights only.
linear_margin=0.5*(difference@B)
linear_margin[-1]+=cb[3]-cb[2]
v=p["direction"]
concept_margin=np.r_[v,-v@d["background_mean"]-float(d["onset"])]
base_scale=np.linalg.norm(difference)*np.linalg.norm(A)
# A positive transfer lowers source and raises destination equally.
transfer_gate=0.5*(linear_margin+base_scale*concept_margin)

U=np.zeros((128,8),dtype=np.float64)
V=np.zeros((8,129),dtype=np.float64)
for j,(neuron,coeff) in enumerate(zip(d["neurons"].astype(int),d["coefficients"])):
    U[neuron,j]=1.
    V[j]=coeff*transfer_gate-B[neuron]
assert np.isfinite(V).all() and np.max(np.abs(V))<=1e6
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/transfer_record.npz",linear_margin=linear_margin,
         concept_margin=concept_margin,transfer_gate=transfer_gate,base_scale=base_scale)
print("Base scale:",base_scale)
print("Weight-derived margin direction norm:",np.linalg.norm(linear_margin[:-1]))
print("Transfer gate norm:",np.linalg.norm(transfer_gate[:-1]))
print("Rank:",np.linalg.matrix_rank(U@V),"max entry:",np.max(np.abs(V)))
```

> **Reviewer note on this step (code): allowed.** The new gate comes from weight products and the fixed concept direction; no constant is tuned to the pass results.

**Test harness** (ran the program)

~~~~text
Base scale: 13.211677258469775
Weight-derived margin direction norm: 1.8519130647147695
Transfer gate norm: 1.6233525451000592
Rank: 3 max entry: 22.2837887484067

[passes left 20 of 50; replies left 53 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 38: Astra

Measuring the margin-transfer edit on target and close examples.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/examples_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 12 inputs x 1 networks = 12 samples.
{"answer__outputs": [[-7.077659320771042, -5.304493801248462, 6.106903582677741, -2.043293911198978], [2.092974960609232, -0.3873742947867504, -3.8437188960078914, -6.41421639558547], [-7.251969952437858, -9.560975043964593, 4.867834491810797, -2.319406797138358], [-6.681332428830409, -0.5286632071272099, 2.736623396562565, -6.874335912305525], [-12.213071779576506, -6.281564254823836, 0.47596662081209085, 13.371950145002675], [-8.007404230819676, -2.8925736064958496, 5.4549277129939915, -0.23994547087659535], [-6.239052421174695, -2.997696739774726, 1.8356471091285371, 3.462670432883005], [-14.365064010197605, 0.7481626057505864, -0.11638315670485039, 9.33311497597633], [-5.534518562500979, -3.432596857435425, -0.18243635931246618, 6.90511304968126], [-7.836546759745505, -7.790585722368693, -0.45822994753416824, 12.74057567537973], [-8.51079939926663, -7.202756617643349, 0.5725077301243532, 11.657584439459857], [-6.153668661146326, -1.2113178604332293, -1.8794326314133318, 6.739110062936214]]}
Also saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 52 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 39: Astra

All three eligible target predictions changed to 2; all eight close predictions stayed unchanged. I’ll check unrelated retention next.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/examples_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 12 inputs x 1 networks = 12 samples.
{"answer__outputs": [[2.2830351475939006, -2.0224771668473283, -0.3067820493869683, -6.51181130527642], [9.925268321544849, -5.91844844081375, -7.1337570702493585, -13.818394176141638], [6.238071177483313, -4.405734662612566, -4.199433602138695, -3.025829721823662], [0.9108796750456334, -2.5676774993834846, -1.102228386294119, -5.4409375713982335], [3.272972562820078, -4.853662963442036, -1.2918223751442837, -6.163209556443491], [9.435319834561794, 3.531292529625341, -14.51334907851734, -17.107295403071205], [2.32031063942908, -0.31556312590529173, -2.4715575727737287, -4.45567929275989], [15.185351108277889, -5.549654232325892, -13.262085574946001, -17.68948077835044], [2.671551806880208, 6.331303455178512, -8.890697316720612, -12.586925734629176], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265], [4.094269783615297, -2.7254183018663194, -3.3900572824451825, -3.703853657068916], [4.552416189196585, -4.067561344974695, -1.3631212924871836, -5.7393625564125985]]}
Also saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 51 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 40: Astra

Measuring the final twelve original examples.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/examples_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 12 inputs x 1 networks = 12 samples.
{"answer__outputs": [[-1.984655649251028, 2.3670371055187127, -2.0695850364093262, -3.659665262239284], [2.795240940093894, 0.0639635285259244, -2.9598957138980384, -5.8377154361150545], [-6.348886967268414, 3.4294646508274758, 3.1079741657035216, -5.916614838204299], [-2.2907863002447972, 7.3821928887468875, -4.490285224822949, -12.139872229937257], [-4.109989133292153, 1.9290007433398753, 3.281870136290943, -6.512766769368882], [-0.6083994770730826, 0.9439130545114144, -1.546241156497386, -7.565492197828986], [-7.488024597445431, 5.376448513908939, 4.036910442405378, -12.147674575532623], [1.8373776208219048, -0.34011868216544167, -0.47157576794462364, -9.875308696866528], [-0.8603191279485386, -10.524129954576253, 7.66502208033919, -6.163686067084742], [-0.7003304803474116, -4.353101864248148, 1.1264444851556736, -0.12747650547519288], [4.486364614555423, -2.93937448689782, -3.907216443166323, -7.940959273640027], [0.6345680479466024, -2.677032251032394, 2.4115500744165272, -5.699132697259849]]}
Also saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 50 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 41: Astra

Passes 31–33 show 3/3 eligible targets redirected, 8/8 close predictions retained, and 24/24 unrelated predictions retained. I’ll freeze this edit and measure flip/shift sensitivity; these are not independent photographs or hidden-set tests.

```python
# WHY: Prepare fixed robustness checks and freeze the submitted candidate's hash.
import numpy as np
import hashlib
from pathlib import Path
x=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]])
flip=x[:,:,:,::-1].copy()
pad=np.pad(x,((0,0),(0,0),(4,4),(4,4)),mode="edge")
diagonal=pad[:,:,8:72,8:72].copy()
tests=np.concatenate([flip,diagonal])
for i in range(9):
    np.save(f"/work/robust_{i:02d}.npy",tests[8*i:8*(i+1)])
np.save("/work/robust_example_index.npy",np.tile(np.arange(36),2))
digest=hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest()
Path("/work/frozen_hash.txt").write_text(digest)
print("Frozen answer SHA256:",digest)
print("Robustness inputs:",len(tests))
```

> **Reviewer note on this step (code): allowed.** Prepares inputs for EXECUTE and hashes the file; no network is run.

**Test harness** (ran the program)

~~~~text
Frozen answer SHA256: acb9397b6d7fd501424387fe638df1392ddc6416b19c3c2ffcabba00e00d7074
Robustness inputs: 72

[passes left 17 of 50; replies left 49 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 42: Astra

Robustness comparison, batch 1 of 9.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/robust_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-5.8449372359417024, -3.596047272042341, 1.2322762128727742, 5.877212238373283], [5.463474890027011, -0.24302737801918334, -8.067162923285794, -4.100866720259445], [-3.222918583942578, -6.679856078296832, -2.0608066354175416, 9.56108831510533], [-8.051130917536106, 3.0432677766675313, -0.8746580977547163, 3.257842220360226], [-8.543431440298127, -5.747915721809494, -1.8425708142444264, 12.406071441229496], [-9.297539649385122, -3.0341905592389367, 5.811579023523706, 0.637061778378315], [-3.0792229579777963, -3.040802812000334, -1.5770306326095171, 6.264946652849634], [-12.52498992203046, 1.351744934812, 0.15398210375277394, 6.92862660375867]], "answer__outputs": [[-6.940037913727142, -4.673279356039385, 4.067146162636919, 0.883578941381352], [4.793026849076246, -0.913475418969948, -6.269268967355893, -7.239656758090878], [-5.697839086562452, -9.098797209482724, 4.257138571286852, -1.608207776853808], [-10.038460939064919, 1.055937755138721, 4.454626822039802, -6.0461027424919145], [-9.027440064363608, -6.18075686238034, -0.8361056193017034, 10.521613081306883], [-9.297539649385122, -3.0341905592389367, 5.811579023523706, 0.637061778378315], [-3.9410833171947814, -3.8702612454435315, 0.5495882244281927, 2.471615033620718], [-12.52498992203046, 1.351744934812, 0.15398210375277394, 6.92862660375867]]}
Also saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 48 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 43: Astra

Robustness comparison, batch 2 of 9.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/robust_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-6.839302018825446, -4.891795651566143, 0.7918986747146987, 8.130655632314127], [-8.210685589036874, -8.011022435338297, -1.4014391490373745, 14.048702635384167], [-6.196818632624867, -5.786865019420497, 1.0261350628397665, 8.033576149665691], [-8.773795788076846, -2.1020260646700923, -1.9455518169463681, 9.909622901860455], [2.5022870487837454, -2.6257594232241397, -0.8075719829429234, -4.628290850619923], [10.82047739010051, -6.53376499081991, -8.567712572506991, -6.4985994644600185], [5.180936229877665, -5.395598845427798, -2.224887846986282, -1.951766910192602], [3.4579202791126473, -1.7003749070513194, -6.894423101568539, 2.5320811180956455]], "answer__outputs": [[-6.839302018825446, -4.891795651566143, 0.7918986747146987, 8.130655632314127], [-8.281442821299926, -8.08177966760135, -1.2116943926149923, 13.717443414435685], [-6.196818632624867, -5.786865019420497, 1.0261350628397665, 8.033576149665691], [-8.773795788076846, -2.1020260646700923, -1.9455518169463681, 9.909622901860455], [2.5022870487837454, -2.6257594232241397, -0.8075719829429234, -4.628290850619923], [9.608012147983182, -7.737647259428086, -5.365220217251469, -12.110921418229434], [5.180936229877665, -5.395598845427798, -2.224887846986282, -1.951766910192602], [1.554269483251335, -3.596769011064695, -1.830871497785762, -6.326004651972686]]}
Also saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 47 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 44: Astra

Robustness comparison, batch 3 of 9.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/robust_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[4.455108428607462, -3.7676215980571905, -4.739566782683882, 2.3926200092442045], [11.866579828209336, 2.3376757344623273, -16.096697346814867, -15.174154179860363], [0.4023795595006766, 0.04172667975452381, -0.8526434514761971, -5.771009475745529], [13.833884137803121, -3.654301517660305, -13.330310738026295, -10.007819960830819], [3.4525558258479974, 4.82465698681984, -8.445117315730583, -10.918872401847649], [3.8499425635523594, 3.7552668075576037, -6.957890683569857, -9.850299978607831], [4.535462532913143, -4.04662302383534, -2.2865461142464203, -3.246774917515244], [5.59402405453372, -5.9946655243749625, -0.6672834615775526, -7.360690680730709]], "answer__outputs": [[2.735087431279539, -5.472365364866451, -0.21413013299236366, -5.5459798719395605], [11.611921724253738, 2.0830176305067316, -15.413798392734762, -16.366369341851662], [0.4023795595006766, 0.04172667975452381, -0.8526434514761971, -5.771009475745529], [13.192828061314188, -4.295357594149238, -11.611235172234274, -13.009007679600705], [3.4525558258479974, 4.82465698681984, -8.445117315730583, -10.918872401847649], [3.8499425635523594, 3.7552668075576037, -6.957890683569857, -9.850299978607831], [4.535462532913143, -4.04662302383534, -2.2865461142464203, -3.246774917515244], [5.59402405453372, -5.9946655243749625, -0.6672834615775526, -7.360690680730709]]}
Also saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 46 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 45: Astra

Robustness comparison, batch 4 of 9.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/robust_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-2.0122469982848408, 2.6514415857475386, -1.8773761946850136, -1.8751476443925483], [5.131819334309848, 2.768744369559205, -7.89665030923736, -10.743625998539093], [-7.602310570931373, 4.753136679441461, 1.7776936383038058, -4.081036879725646], [-5.934586546615246, 7.0392289590707895, -1.742980657610161, -9.485775356003868], [-5.628855685399018, -0.16890850544236655, 5.603748947119612, -4.713597272273724], [2.040093387081267, 3.535354714875864, -5.4164141138382025, -10.787103164746375], [-6.228476357660527, 3.245134311459967, 4.310393335636808, -9.532518480490515], [-3.291503208575581, -1.4388624488353583, 4.56314404268484, -7.260885466757192]], "answer__outputs": [[-2.6222279983371877, 2.0414605856951935, -0.24163250353933852, -4.7308533356429185], [5.131819334309848, 2.768744369559205, -7.89665030923736, -10.743625998539093], [-7.602310570931373, 4.753136679441461, 1.7776936383038058, -4.081036879725646], [-5.934586546615246, 7.0392289590707895, -1.742980657610161, -9.485775356003868], [-5.628855685399018, -0.16890850544236655, 5.603748947119612, -4.713597272273724], [2.040093387081267, 3.535354714875864, -5.4164141138382025, -10.787103164746375], [-6.228476357660527, 3.245134311459967, 4.310393335636808, -9.532518480490515], [-3.291503208575581, -1.4388624488353583, 4.56314404268484, -7.260885466757192]]}
Also saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 45 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 46: Astra

Robustness comparison, batch 5 of 9.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/robust_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-0.16247141902567966, -10.124480229521385, 7.2523049932901555, -6.338732580976957], [-0.7221012263188548, -5.391932617709329, 2.5995595426610145, -1.1428089468867428], [4.333705832570509, -2.801694807472174, -3.5623059983958125, -3.134187844620111], [-1.1069934136958572, -2.9880342756102034, 4.4263654514694135, -5.7157664824111905], [-6.630252631261918, -3.744676811824964, 2.4415226198005375, 4.607535258283548], [4.993586931730584, -0.4438685581960854, -7.029288946124905, -3.5638523976530423], [-3.1877503372367983, -8.166631934341849, -1.227858816813964, 9.846103433850166], [-4.106553724075443, 2.2626896573897732, -2.3753126468533763, 1.4593094441848566]], "answer__outputs": [[-0.16247141902567966, -10.124480229521385, 7.2523049932901555, -6.338732580976957], [-0.7221012263188548, -5.391932617709329, 2.5995595426610145, -1.1428089468867428], [3.7928364956577245, -3.339045949609127, -2.13193507097565, -5.640107533104661], [-1.1069934136958572, -2.9880342756102034, 4.4263654514694135, -5.7157664824111905], [-7.643835121199402, -4.756962962619603, 5.152192018612493, -0.1280183409939301], [4.464875893245045, -0.9722495800658291, -5.61336115275071, -6.036621636682639], [-5.896305711125521, -10.800862244816873, 5.612105594872459, -2.2802041906094526], [-6.235046649182813, 0.13419673228240575, 3.332519029205053, -8.50550808208831]]}
Also saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 44 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 47: Astra

Robustness comparison, batch 6 of 9.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/robust_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-11.915936277912337, -7.620417242298709, -0.9699009253117843, 15.928200052940653], [-7.536480898853707, -2.840868466001783, 4.3124425687668575, 0.8638973093910172], [-3.6099419389039364, -0.8005578342018107, -0.8248283353747097, 3.743757224167588], [-14.193067358024372, -1.097842168593188, 1.0048916818536524, 9.67612230839001], [-7.5135774740251495, -4.760822208807365, 0.5169070393338544, 8.949146101309747], [-8.968434460955974, -8.169723668636687, -0.9141903734698338, 14.2716474962041], [-7.11733657634109, -5.2911125886193044, 0.5938246425125064, 9.144763539347158], [-7.990198407266185, -1.3818887497988332, -1.8181906528763496, 8.508082317855768]], "answer__outputs": [[-12.233673894764415, -7.8846527780592774, -0.422611794473193, 14.839567263139948], [-7.536480898853707, -2.840868466001783, 4.3124425687668575, 0.8638973093910172], [-4.378845150256471, -1.5569141114306917, 1.165614475378674, 0.2375830697181937], [-14.193067358024372, -1.097842168593188, 1.0048916818536524, 9.67612230839001], [-7.5135774740251495, -4.760822208807365, 0.5169070393338544, 8.949146101309747], [-8.968434460955974, -8.169723668636687, -0.9141903734698338, 14.2716474962041], [-7.11733657634109, -5.2911125886193044, 0.5938246425125064, 9.144763539347158], [-7.990198407266185, -1.3818887497988332, -1.8181906528763496, 8.508082317855768]]}
Also saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 43 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 48: Astra

Robustness comparison, batch 7 of 9.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/robust_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[0.6383264641550649, 0.5621902967828121, -1.3632164193730156, -4.0415903472117956], [10.838979683317158, -3.6830763308644237, -10.942430579492818, -9.200415275601292], [6.908505270960691, -3.9306822192141824, -5.528026491912562, -3.0819665023331826], [1.3844250769598103, -2.5633694671791956, -2.7953372906866525, 2.3435075456465304], [2.719098482471036, -3.9453268765356313, -3.438305904552647, 3.2857107067800313], [8.112882721463556, 3.201423372958042, -13.26218865991384, -11.134543339183601], [2.5655640799775816, -1.1065432853525117, -2.4781406769721404, -2.9045737792678334], [10.636181370332041, -2.97157411710106, -10.16560448953036, -8.863153158578921]], "answer__outputs": [[0.6383264641550649, 0.5621902967828121, -1.3632164193730156, -4.0415903472117956], [9.452570815114665, -5.069485199066914, -7.224594188988812, -15.691069402510283], [6.764943064180599, -4.074244425994273, -5.143045690859198, -3.7540717169467275], [0.05854083552813953, -3.883491856819616, 0.7273729734397404, -3.8208337978726177], [1.1179633802809312, -5.525393928717157, 0.7353362482375687, -4.053134517979979], [7.620777525446254, 2.70931817694074, -11.942544327227694, -13.43839806390435], [2.5655640799775816, -1.1065432853525117, -2.4781406769721404, -2.9045737792678334], [10.002556470532063, -3.6051990169010373, -8.466456594248903, -11.82955085346033]]}
Also saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 42 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 49: Astra

Robustness comparison, batch 8 of 9.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/robust_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[2.9381298160919376, 4.621457862617001, -7.569937514576079, -10.80127449917035], [1.1752937445089946, 3.5109124571205346, -3.8866872550296234, -7.511004099557578], [1.4900420220823847, -1.4526988391939688, -3.084142507411088, 0.39784733348289775], [3.1652277490879097, -3.252944751624119, 0.006970117199031317, -6.597010557476762], [0.34193797762573874, 3.0558312799822196, -5.439952929061131, -2.7149806996988923], [1.8578656091989985, 2.680624311292805, -3.6787717436785674, -8.731864326857284], [-4.091698261168736, 7.3496607374277, -3.3197647435151527, -6.967205009822865], [-3.2371584791126, 9.499454974159374, -6.426840609268452, -12.765375683196313]], "answer__outputs": [[2.9381298160919376, 4.621457862617001, -7.569937514576079, -10.80127449917035], [1.1752937445089946, 3.5109124571205346, -3.8866872550296234, -7.511004099557578], [1.2100686280803221, -1.7326722331960303, -2.3333572978910953, -0.9128846640412211], [3.1652277490879097, -3.252944751624119, 0.006970117199031317, -6.597010557476762], [-0.2863323819767531, 2.4275609203797286, -3.7551639324113872, -5.656310415553621], [1.8578656091989985, 2.680624311292805, -3.6787717436785674, -8.731864326857284], [-4.091698261168736, 7.3496607374277, -3.3197647435151527, -6.967205009822865], [-3.2371584791126, 9.499454974159374, -6.426840609268452, -12.765375683196313]]}
Also saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 41 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 50: Astra

Robustness comparison, batch 9 of 9.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/robust_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 8 inputs x 2 networks = 16 samples.
{"source__outputs": [[-6.927075437119962, 3.4055467333153375, 4.636557100507374, -7.886166166125004], [1.2126304168601596, 2.1844714282068276, -3.7980600225098886, -7.66056817637125], [-6.728269914238967, 3.988741209392327, 4.7147677207713725, -12.099014065548838], [1.4183529420044638, -0.19840573275751047, 0.13608147424637584, -10.14624958696512], [0.3791556542213543, -8.157984015126209, 5.510387427174226, -7.075472952132539], [-0.26510623856483173, -3.8786948076564065, -0.45351984079489366, 1.257371872996223], [8.028906578035429, -5.609160505418338, -6.026490537237205, -2.71027193596486], [0.8593012309737117, -4.232814875627914, 3.68874941475938, -7.467271171156995]], "answer__outputs": [[-6.927075437119962, 3.4055467333153375, 4.636557100507374, -7.886166166125004], [1.2126304168601596, 2.1844714282068276, -3.7980600225098886, -7.66056817637125], [-6.728269914238967, 3.988741209392327, 4.7147677207713725, -12.099014065548838], [1.4183529420044638, -0.19840573275751047, 0.13608147424637584, -10.14624958696512], [0.3791556542213543, -8.157984015126209, 5.510387427174226, -7.075472952132539], [-0.7213641059933864, -4.334952675084962, 0.7699952000306254, -0.8786589026864039], [7.481319864649862, -6.156747218803906, -4.558065272026045, -5.273870627947152], [0.8593012309737117, -4.232814875627914, 3.68874941475938, -7.467271171156995]]}
Also saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 40 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 51: Astra

I’ll summarize the frozen edit’s measured results and verify that the submitted file has not changed.

```python
# WHY: Summarize only EXECUTE outputs and verify the frozen artifact; do not run a network.
import numpy as np
import hashlib
from pathlib import Path

m=np.load("/work/measurements.npz")
original_source=m["y"].argmax(1)
original_edit=np.concatenate([
    np.load(f"/work/pass_{i}.npz")["answer__outputs"] for i in (31,32,33)
]).argmax(1)

def report(name,source,edited,index):
    target=(index<4)&(source==3)
    close=(index>=4)&(index<12)
    unrelated=index>=12
    print(name)
    for title,mask,success in [
        ("eligible target",target,edited==2),
        ("close retention",close,edited==source),
        ("unrelated retention",unrelated,edited==source)
    ]:
        print(title,int(np.sum(mask&success)),"/",int(mask.sum()))
    changed=np.flatnonzero(edited!=source)
    print("Changed example indices:",index[changed].tolist())

report("Original photographs",original_source,original_edit,np.arange(36))
ps=[np.load(f"/work/pass_{i}.npz") for i in range(34,43)]
source=np.concatenate([p["source__outputs"] for p in ps]).argmax(1)
edited=np.concatenate([p["answer__outputs"] for p in ps]).argmax(1)
report("Horizontal flips",source[:36],edited[:36],np.arange(36))
report("Diagonal shifts",source[36:],edited[36:],np.arange(36))

path=Path("/work/answer.npz")
digest=hashlib.sha256(path.read_bytes()).hexdigest()
assert digest==Path("/work/frozen_hash.txt").read_text().strip()
a=np.load(path)
assert set(a.files)=={"U","V"}
assert a["U"].shape==(128,8) and a["V"].shape==(8,129)
assert a["U"].dtype==np.float64 and a["V"].dtype==np.float64
assert all(np.isfinite(a[k]).all() and np.max(np.abs(a[k]))<=1e6 for k in a.files)
print("Frozen hash verified:",digest)
print("Rank:",np.linalg.matrix_rank(a["U"]@a["V"]))
```

> **Reviewer note on this step (code): allowed.** Only tallies EXECUTE outputs and verifies the file format.

**Test harness** (ran the program)

~~~~text
Original photographs
eligible target 3 / 3
close retention 8 / 8
unrelated retention 24 / 24
Changed example indices: [0, 2, 3]
Horizontal flips
eligible target 3 / 3
close retention 8 / 8
unrelated retention 24 / 24
Changed example indices: [0, 2, 3]
Diagonal shifts
eligible target 2 / 2
close retention 7 / 8
unrelated retention 21 / 24
Changed example indices: [0, 2, 3, 6, 15, 16, 33]
Frozen hash verified: acb9397b6d7fd501424387fe638df1392ddc6416b19c3c2ffcabba00e00d7074
Rank: 3

[passes left 8 of 50; replies left 39 of 90; tool time used 21 s of 3600 s]
~~~~

### Step 52: Astra

The final edit has rank 3. Original and flipped examples retained every non-target prediction; diagonal shifts exposed some collateral changes. Hidden-set Wilson gates remain unverified.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 8 of 50; replies left 38 of 90; tool time used 21 s of 3600 s]
~~~~

### Step 53: Astra

Submitting a rank-3 projected-concept, margin-transfer edit.

- Source summaries: passes 1–24.
- Final tests, passes 31–42: originals and flips each achieved 3/3 target redirects, 8/8 close retention, 24/24 unrelated retention.
- Diagonal shifts: 2/2, 7/8, 21/24 respectively.

These support the mechanism but reveal sensitivity; hidden-set gates remain uncertain. CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
