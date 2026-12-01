# Conversation: Change the prediction for one named breed (change along 8 directions), case 05

| | |
|---|---|
| Task | [Change the prediction for one named breed](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 59 |
| Test runs used | 50 of 50 |
| Thinking time | 25 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** From EXECUTE features of the 36 examples plus flip/shift augmentations, it computed per-breed means. It radially normalized them by the background-mean direction and took d = Pug normalized mean minus the mean of the other breeds, with no class-subspace projection in the submitted variant. It then replaced neuron 66, chosen from weights only for a large fc2 margin of output 3 over 0-2 at low weight cost, with a rank-one row gain*sens/delta_j*(d - thr*r)/|d|, using thr = d·c + 0.75|d|^2, gain 2 and bias 0, making a zero-bias ReLU template detector.

**Rule check (followed the rules):** The solver built a fixed bank of 12 rank-one gate candidates from measured feature means and weight-derived quantities, ran them only through EXECUTE, and picked one unchanged. No code ran the network outside EXECUTE and no weights were fitted to outputs.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the head weights and measure the supplied photographs through EXECUTE. I’ll use a stated analytic edit, without training or regression on the examples.

```python
# WHY: Inspect weight geometry and prepare supplied photographs for EXECUTE; no network is run here.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print("request", W["request"])
for k in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"]:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
A = np.asarray(W["fc1_w"])
B = np.asarray(W["fc2_w"])
print("fc1 singular values", np.linalg.svd(A, compute_uv=False)[::8])
print("fc2 row Gram\n", B @ B.T)
print("fc2 bias", W["fc2_b"])
print("close breeds", W["close_breeds"])
print("unrelated breeds", W["unrelated_breeds"])
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in
    ["fc1_w", "fc1_b", "fc2_w", "fc2_b"]})
np.save("/work/target_close.npy",
        np.concatenate([W["target_images"], W["close_images"]]))
np.save("/work/unrelated_a.npy", W["unrelated_images"][:12])
np.save("/work/unrelated_b.npy", W["unrelated_images"][12:])
np.save("/work/all_images.npy", np.concatenate([
    W["target_images"], W["close_images"], W["unrelated_images"]]))
np.save("/work/breeds.npy", np.concatenate([
    np.repeat(W["request"][0], 4), W["close_breeds"], W["unrelated_breeds"]]))
```

> **Reviewer note on this step (code): allowed.** Weight-only statistics and saving input arrays; no network is run.

**Test harness** (ran the program)

~~~~text
request [10.  2.  3.]
fc1_w (128, 128) range (np.float64(-0.31370729207992554), np.float64(0.2703383266925812)) norm 9.454022806108796
fc1_b (128,) range (np.float64(-0.11401470750570297), np.float64(0.16133572161197662)) norm 0.6289018813544108
fc2_w (4, 128) range (np.float64(-0.20393626391887665), np.float64(0.21017150580883026)) norm 1.8692673507748045
fc2_b (4,) range (np.float64(-0.0021658095065504313), np.float64(0.07881227135658264)) norm 0.08325771316144817
attn_q (128,) range (np.float64(-0.17491275072097778), np.float64(0.2349177747964859)) norm 1.413811465004008
fc1 singular values [3.26106753 1.50650844 1.02682405 0.89152393 0.7983648  0.70870405
 0.64598316 0.5720644  0.49952159 0.42796481 0.35792823 0.30344523
 0.24152065 0.1767551  0.12105692 0.06531021]
fc2 row Gram
 [[ 0.84552683  0.01320685 -0.27581104 -0.18385797]
 [ 0.01320685  0.78424017 -0.26684339 -0.14058559]
 [-0.27581104 -0.26684339  0.89406334 -0.04425917]
 [-0.18385797 -0.14058559 -0.04425917  0.97033009]]
fc2 bias [ 0.07881227  0.01252736  0.02363995 -0.00216581]
close breeds [11.  8.  8. 11.  8.  9.  9.  9.]
unrelated breeds [ 0.  0.  1.  1.  2.  2.  3.  3.  4.  4.  5.  5.  6.  6.  7.  7. 12. 12.
 13. 13. 14. 14. 15. 15.]

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

This pass measures the target and neighboring breeds’ pooled features and original predictions.

```execute
{"networks":["source"],"inputs":"/work/target_close.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 12 inputs x 1 networks = 12 samples.
{"source__outputs": "array of shape [12, 4]", "source__features": "array of shape [12, 128]", "source__hidden": "array of shape [12, 128]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

I’ll also measure the unrelated examples to characterize the feature geometry and check retention later.

```execute
{"networks":["source"],"inputs":"/work/unrelated_a.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 12 inputs x 1 networks = 12 samples.
{"source__outputs": "array of shape [12, 4]", "source__features": "array of shape [12, 128]", "source__hidden": "array of shape [12, 128]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 87 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 4: Astra

This completes the source measurements for all 36 supplied photographs.

```execute
{"networks":["source"],"inputs":"/work/unrelated_b.npy","return":["outputs","features","hidden"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 12 inputs x 1 networks = 12 samples.
{"source__outputs": "array of shape [12, 4]", "source__features": "array of shape [12, 128]", "source__hidden": "array of shape [12, 128]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra

I’ll summarize the measured feature geometry and inspect destination-favoring head neurons. I won’t evaluate the head in Python.

```python
# WHY: Analyze EXECUTE measurements and weight-only neuron geometry, without running or fitting a network.
import numpy as np
p = [np.load(f"/work/pass_{i}.npz") for i in (1,2,3)]
G = np.concatenate([x["source__features"] for x in p])
H = np.concatenate([x["source__hidden"] for x in p])
O = np.concatenate([x["source__outputs"] for x in p])
breeds = np.load("/work/breeds.npy").astype(int)
np.savez("/work/source_measurements.npz", G=G, H=H, O=O, breeds=breeds)
print("feature norms", np.round(np.linalg.norm(G, axis=1), 2))
print("mean feature norm", np.linalg.norm(G.mean(0)))
print("feature range", G.min(), G.max())
for b in np.unique(breeds):
    mask = breeds == b
    print("breed", b, "predictions", O[mask].argmax(1),
          "logits", np.round(O[mask],2))
means = np.stack([G[breeds==b].mean(0) for b in range(16)])
normed = means / np.linalg.norm(means,axis=1)[:,None]
print("mean cosines to target", np.round(normed @ normed[10],3))
background = means[np.arange(16)!=10].mean(0)
D = means - background
print("centered mean cosines to target",
      np.round(D @ D[10] / (np.linalg.norm(D,axis=1)*np.linalg.norm(D[10])),3))
print("target within-mean distances",
      np.round(np.linalg.norm(G[:4]-means[10],axis=1),2))
print("mean distances to target", np.round(np.linalg.norm(means-means[10],axis=1),2))
w=np.load("/work/weights.npz")
A=w["fc1_w"]; B=w["fc2_w"]
delta=B[3]-B[2]
idx=np.argsort(delta)[-24:][::-1]
print("top destination contrast neurons (index, fc2 column, incoming norm)")
for j in idx:
    print(j, np.round(B[:,j],3), round(np.linalg.norm(A[j]),3))
np.savez("/work/summaries.npz", means=means, background=background,
         mean=G.mean(0), covariance=np.cov(G,rowvar=False),
         second_moment=G.T@G/len(G))
```

> **Reviewer note on this step (code): allowed.** Statistics of EXECUTE features and weight-only neuron ranking; no forward pass in code.

**Test harness** (ran the program)

~~~~text
feature norms [14.01 22.65 16.37 16.18 17.22 16.58 11.96 12.8  16.45 27.6  22.37 16.22
 15.63 26.66 14.99 11.69 14.05 27.32 13.02 31.54 20.53 11.18 20.14 13.52
 10.03 13.79 16.92 20.81 19.13 19.22 25.35 15.92 20.22 14.91 30.27 29.15]
mean feature norm 12.432601454272309
feature range 0.0 9.536819458007812
breed 0 predictions [0 0] logits [[  2.28  -2.02  -0.31  -6.51]
 [ 11.11  -4.73 -10.31  -8.27]]
breed 1 predictions [0 0] logits [[ 6.24 -4.41 -4.2  -3.03]
 [ 2.32 -1.17 -4.84  1.1 ]]
breed 2 predictions [0 0] logits [[  4.91  -3.23  -5.62   1.41]
 [  9.98   4.07 -15.96 -14.58]]
breed 3 predictions [0 0] logits [[  2.32  -0.32  -2.47  -4.46]
 [ 16.49  -4.25 -16.76 -11.59]]
breed 4 predictions [1 1] logits [[  2.67   6.33  -8.89 -12.59]
 [  1.16   1.98  -1.69  -7.16]]
breed 5 predictions [0 0] logits [[ 4.09 -2.73 -3.39 -3.7 ]
 [ 4.55 -4.07 -1.36 -5.74]]
breed 6 predictions [1 0] logits [[-1.42  2.94 -3.59 -1.  ]
 [ 2.8   0.06 -2.96 -5.84]]
breed 7 predictions [1 1] logits [[ -6.35   3.43   3.11  -5.92]
 [ -2.29   7.38  -4.49 -12.14]]
breed 8 predictions [2 2 3] logits [[-4.52 -3.28  5.09 -2.19]
 [-2.75 -1.87  3.1  -1.31]
 [-3.15 -3.92  0.01  4.2 ]]
breed 9 predictions [2 2 1] logits [[-11.56  -3.18  10.39  -5.22]
 [ -8.95  -0.35   8.08  -7.56]
 [ -2.99   4.01   0.24  -7.15]]
breed 10 predictions [0 0 3 2] logits [[  0.99  -0.84  -0.21  -6.32]
 [  2.38  -0.88  -1.99 -10.14]
 [ -0.04  -6.61   1.21   2.21]
 [ -3.56  -2.84   2.83  -0.97]]
breed 11 predictions [0 2] logits [[ 2.54 -3.42  0.15 -6.62]
 [-1.02 -6.57  4.07 -0.27]]
breed 12 predictions [3 3] logits [[ -2.11   0.08  -4.68   4.82]
 [-11.22   1.62   0.06   6.19]]
breed 13 predictions [3 2] logits [[-6.72 -9.84 -2.21 14.6 ]
 [-4.93 -4.93  5.12 -0.62]]
breed 14 predictions [3 3] logits [[-2.42 -6.64 -4.43 11.33]
 [-1.93 -6.31 -0.12  6.25]]
breed 15 predictions [3 3] logits [[ -8.12  -8.51  -3.08  15.71]
 [ -8.27 -10.69   1.3   13.38]]
mean cosines to target [0.443 0.711 0.664 0.505 0.69  0.671 0.631 0.535 0.743 0.533 1.    0.7
 0.597 0.735 0.6   0.508]
centered mean cosines to target [-0.227  0.08   0.111 -0.209  0.277  0.148 -0.107 -0.045  0.195 -0.111
  1.     0.069 -0.003  0.264 -0.039 -0.07 ]
target within-mean distances [ 6.36 11.36 12.3   7.92]
mean distances to target [18.38 10.35 13.57 18.21 11.4  12.17 11.43 16.02 10.19 17.27  0.   10.81
 14.57 12.45 14.08 24.81]
top destination contrast neurons (index, fc2 column, incoming norm)
117 [-0.022  0.055 -0.149  0.086] 0.824
77 [ 0.081  0.016 -0.117  0.094] 0.849
99 [-0.119 -0.037 -0.128  0.081] 0.873
118 [-0.009  0.046 -0.031  0.166] 1.023
7 [-0.152 -0.074 -0.062  0.131] 0.802
88 [-0.062 -0.087 -0.09   0.102] 0.834
124 [-0.095  0.037 -0.061  0.13 ] 0.847
3 [-0.01  -0.01  -0.089  0.097] 0.913
2 [ 0.111 -0.093 -0.084  0.1  ] 0.857
24 [ 0.045 -0.123 -0.084  0.092] 0.794
113 [ 0.064 -0.057 -0.081  0.094] 0.955
68 [ 0.032 -0.01  -0.044  0.129] 1.068
65 [-0.031  0.106 -0.123  0.047] 0.829
111 [ 0.004 -0.092 -0.151  0.01 ] 0.878
39 [-0.07   0.057
... [450 more characters in messages.jsonl]
~~~~

### Step 6: Astra

My planned edit is a ReLU template gate: use a mean-derived Pug direction, optionally remove output-class directions derived from the weights, and replace one destination-favoring neuron. Thresholds and gains will be fixed analytically, not optimized against examples. I’ll first measure deterministic flips and translations to stabilize the summary.

```python
# WHY: Prepare fixed, label-independent augmentations for EXECUTE summary measurements.
import numpy as np
X=np.load("/work/all_images.npy")
def shift(x, dy, dx):
    z=np.pad(x,((0,0),(0,0),(4,4),(4,4)),mode="edge")
    return z[:,:,4-dy:68-dy,4-dx:68-dx]
aug=np.concatenate([
    X[:,:,:,::-1],
    shift(X, 3, -3),
    shift(X[:,:,:,::-1], -3, 3)
])
for i, start in enumerate(range(0,len(aug),16)):
    np.save(f"/work/summary_aug_{i}.npy",aug[start:start+16])
print("Augmentation batch sizes", [len(aug[i:i+16]) for i in range(0,len(aug),16)])
np.save("/work/summary_aug_ids.npy",np.tile(np.arange(36),3))
```

> **Reviewer note on this step (code): allowed.** Only builds flipped and shifted input images for EXECUTE; no network computation.

**Test harness** (ran the program)

~~~~text
Augmentation batch sizes [16, 16, 16, 16, 16, 16, 12]

[passes left 47 of 50; replies left 84 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 7: Astra

This measures the first augmentation batch for the fixed feature summary.

```execute
{"networks":["source"],"inputs":"/work/summary_aug_0.npy","return":["outputs","features"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 83 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 8: Astra

Continuing the augmentation measurements.

```execute
{"networks":["source"],"inputs":"/work/summary_aug_1.npy","return":["outputs","features"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 82 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 9: Astra

Continuing the fixed augmentation set.

```execute
{"networks":["source"],"inputs":"/work/summary_aug_2.npy","return":["outputs","features"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 81 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 10: Astra

This measures augmentation batch four.

```execute
{"networks":["source"],"inputs":"/work/summary_aug_3.npy","return":["outputs","features"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 80 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 11: Astra

This measures augmentation batch five.

```execute
{"networks":["source"],"inputs":"/work/summary_aug_4.npy","return":["outputs","features"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 79 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 12: Astra

This measures augmentation batch six.

```execute
{"networks":["source"],"inputs":"/work/summary_aug_5.npy","return":["outputs","features"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 16 inputs x 1 networks = 16 samples.
{"source__outputs": "array of shape [16, 4]", "source__features": "array of shape [16, 128]"}
The values are too long to print; they are saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 78 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 13: Astra

This completes the fixed augmentation measurements.

```execute
{"networks":["source"],"inputs":"/work/summary_aug_6.npy","return":["outputs","features"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 12 inputs x 1 networks = 12 samples.
{"source__outputs": "array of shape [12, 4]", "source__features": "array of shape [12, 128]"}
The values are too long to print; they are saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 77 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 14: Astra

I’ll build a fixed candidate bank now: one-neuron template gates with three geometric thresholds, two weight-derived gains, and either full or class-orthogonal feature directions. Neuron selection uses weights only. No candidate will be fitted to prediction errors.

```python
# WHY: Construct a predeclared analytic, mean-direction edit family; no regression, optimization on data, or network evaluation.
import numpy as np, json
w=np.load("/work/weights.npz")
A=w["fc1_w"]; a=w["fc1_b"]; B=w["fc2_w"]
src=np.load("/work/source_measurements.npz")
Ga=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__features"] for i in range(4,11)])
Oa=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(4,11)])
G=np.concatenate([src["G"],Ga])
ids=np.concatenate([np.arange(36),np.load("/work/summary_aug_ids.npy")])
breeds=src["breeds"][ids]
np.savez("/work/all_measurements.npz",G=G,
         O=np.concatenate([src["O"],Oa]),ids=ids,breeds=breeds)
means=np.stack([G[breeds==b].mean(0) for b in range(16)])
background=means[np.arange(16)!=10].mean(0)
r=background/np.linalg.norm(background)
# Radial normalization gives a homogeneous (zero-bias) template gate.
Gn=G/(G@r)[:,None]
normalized_means=np.stack([Gn[breeds==b].mean(0) for b in range(16)])
t=normalized_means[10]
c=normalized_means[np.arange(16)!=10].mean(0)
# Weight-only class readout subspace, using the linear head geometry.
Bc=B-B.mean(0)
left,s,_=np.linalg.svd(A.T@Bc.T,full_matrices=False)
class_axes=left[:,:3]
# Pick a low-disruption destination-favoring neuron from weights only.
margin=B[3]-np.max(B[:3],axis=0)
delta=B[3]-B[2]
cost=np.linalg.norm(np.column_stack([A,a]),axis=1)*np.linalg.norm(B,axis=0)
eligible=margin>1e-5
criterion=np.full(128,np.inf)
criterion[eligible]=cost[eligible]*(delta[eligible]/margin[eligible])**2
j=int(np.argmin(criterion))
print("Chosen neuron",j,"outgoing",B[:,j],"weight cost",cost[j])
print("Class subspace singular values",s)
sensitivity=np.linalg.norm(A.T@(B[3]-B[2]))
print("Weight-derived source/destination sensitivity",sensitivity)
manifest=[]
for mode in ("full","class_orthogonal"):
    axes=r[:,None] if mode=="full" else np.column_stack([r,class_axes])
    Q,_=np.linalg.qr(axes)
    d=(t-c)-Q@(Q.T@(t-c))
    dnorm=np.linalg.norm(d)
    print(mode,"template norm",dnorm)
    for tau in (0.25,0.50,0.75):
        threshold=d@c+tau*(d@d)
        direction=(d-threshold*r)/dnorm
        for gain in (1.0,2.0):
            # The new detector's output-3/output-2 slope matches a fixed
            # multiple of the original head's weight-derived sensitivity.
            newrow=gain*sensitivity/delta[j]*direction
            U=np.zeros((128,8),dtype=np.float64)
            V=np.zeros((8,129),dtype=np.float64)
            U[j,0]=1.
            V[0,:128]=newrow-A[j]
            V[0,128]=-a[j]
            name=f"{mode}_t{int(tau*100):02d}_g{int(gain)}"
            path="/work/"+name+".npz"
            np.savez(path,U=U,V=V)
            manifest.append(dict(name=name,path=path,mode=mode,
                                 tau=tau,gain=gain,neuron=j))
with open("/work/candidates.json","w") as f: json.dump(manifest,f,indent=2)
np.savez("/work/template_summary.npz",r=r,t=t,c=c,class_axes=class_axes)
# Fixed screen: all target/close originals and the first unrelated pair
# of each cat output; retained outputs are compared with source, not labels.
screen_ids=np.r_[np.arange(12),12,13,20,21]
X=np.load("/work/all_images.npy")
np.save("/work/screen.npy",X[screen_ids])
np.save("/work/screen_ids.npy",screen_ids)
# All 12 target augmentations for later invariance checks.
augX=np.concatenate([np.load(f"/work/summary_aug_{i}.npy") for i in range(7)])
augids=np.load("/work/summary_aug_ids.npy")
np.save("/work/target_aug.npy",augX[augids<4])
np.save("/work/target_aug_measurement_indices.npy",36+np.flatnonzero(augids<4))
print("Built",len(manifest),"rank-one candidates.")
print("Augmented target source predictions",Oa[augids<4].argmax(1))
```

> **Reviewer note on this step (code): allowed.** A fixed grid of candidates is built from measured feature means and weight-derived gains, with no head evaluation and no fitting to outputs.

**Test harness** (ran the program)

~~~~text
Chosen neuron 66 outgoing [-0.02100262 -0.05281924  0.00900873  0.05906472] weight cost 0.047508527900217305
Class subspace singular values [3.13065550e+00 2.62423856e+00 2.44007375e+00 1.06450061e-15]
Weight-derived source/destination sensitivity 3.703826129429539
full template norm 0.5730996246212393
class_orthogonal template norm 0.5449693265175789
Built 12 rank-one candidates.
Augmented target source predictions [1 0 2 2 1 0 2 2 0 0 2 0]

[passes left 40 of 50; replies left 76 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 15: Astra

I’ll compare the already-built candidates through EXECUTE, starting with the full-direction, lower-threshold gate.

```execute
{"networks":["/work/full_t25_g1.npz"],"inputs":"/work/screen.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 16 inputs x 1 networks = 16 samples.
{"full_t25_g1__outputs": [[-7.218719629442992, -21.479873511343914, 3.305626572617794, 16.756383666072786], [-12.827001019658143, -39.12481667236136, 4.529545565410099, 32.63129970626914], [-4.75095501227774, -18.445920282515246, 3.2253712398972922, 15.447397578464338], [-11.993012624748184, -24.063616525139054, 6.450860407882877, 22.76246896620434], [2.542905291375654, -3.4218552839070284, 0.15380012800949863, -6.620047761887153], [-5.838209716385557, -6.596188124838859, 5.657225999591899, 1.5185334968533002], [-2.7546279894816346, -1.870021951115116, 3.0966975425712295, -1.3133245009963168], [-4.71144669965222, -15.851317793046634, 5.648704494544935, 10.115116037953463], [-3.147879397315942, -3.9153792039571034, 0.005505662639186341, 4.204983431077611], [-11.559352954132711, -3.179434172671943, 10.391898139415586, -5.215997792854786], [-8.952826562004491, -0.35128209046780384, 8.0796810923639, -7.561457736254312], [-2.989165913790097, 4.014920386425513, 0.23870057702592654, -7.151509719198191], [2.2830351475939006, -2.0224771668473283, -0.3067820493869683, -6.51181130527642], [11.1104515850397, -4.7332651773188985, -10.31198072958756, -8.269803989813733], [-0.8140981880389596, -2.434717111183229, -7.395584281989588, -2.784389615827976], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 75 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 16: Astra

Next is the same fixed gate with the higher weight-derived gain.

```execute
{"networks":["/work/full_t25_g2.npz"],"inputs":"/work/screen.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 16 inputs x 1 networks = 16 samples.
{"full_t25_g2__outputs": [[-15.424715429303744, -42.11703675318154, 6.825455385379689, 39.833735189065095], [-28.03584509423306, -77.37336146103694, 11.053132572778567, 75.40244528415259], [-9.459146399554129, -30.286495954597054, 5.24487357759213, 28.688031662574616], [-20.430362425463137, -45.28260924858106, 10.069924767190896, 46.490446901173804], [2.542905291375654, -3.4218552839070284, 0.15380012800949863, -6.620047761887153], [-7.155214071314377, -9.908307034689914, 6.2221336583418605, 5.222285387211304], [-2.7546279894816346, -1.870021951115116, 3.0966975425712295, -1.3133245009963168], [-8.402701246419833, -25.134410851674733, 7.232008267277973, 20.495864555768378], [-3.147879397315942, -3.9153792039571034, 0.005505662639186341, 4.204983431077611], [-11.559352954132711, -3.179434172671943, 10.391898139415586, -5.215997792854786], [-8.952826562004491, -0.35128209046780384, 8.0796810923639, -7.561457736254312], [-2.989165913790097, 4.014920386425513, 0.23870057702592654, -7.151509719198191], [2.2830351475939006, -2.0224771668473283, -0.3067820493869683, -6.51181130527642], [11.1104515850397, -4.7332651773188985, -10.31198072958756, -8.269803989813733], [-4.299748182958128, -11.200737677544971, -5.900471247258564, 7.0181465029732335], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 74 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 17: Astra

This tests the full-direction gate at its geometric midpoint threshold.

```execute
{"networks":["/work/full_t50_g1.npz"],"inputs":"/work/screen.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 16 inputs x 1 networks = 16 samples.
{"full_t50_g1__outputs": [[-4.904586872660044, -15.660087999654536, 2.3130168574118763, 10.248452587183175], [-9.410615105139827, -30.53298753491216, 3.0641422346358476, 23.023551833807804], [-2.233275159824396, -12.114236551133482, 2.1454532991489224, 8.367040191685371], [-9.348312243120816, -17.412490344655208, 5.316459071175838, 15.32489747965271], [2.542905291375654, -3.4218552839070284, 0.15380012800949863, -6.620047761887153], [-4.5212053614567385, -3.284069214987804, 5.0923183408419375, -2.185218393504704], [-2.7546279894816346, -1.870021951115116, 3.0966975425712295, -1.3133245009963168], [-2.6151956137380394, -10.5794803572263, 4.749551588433364, 4.219923745639987], [-3.147879397315942, -3.9153792039571034, 0.005505662639186341, 4.204983431077611], [-11.559352954132711, -3.179434172671943, 10.391898139415586, -5.215997792854786], [-8.952826562004491, -0.35128209046780384, 8.0796810923639, -7.561457736254312], [-2.989165913790097, 4.014920386425513, 0.23870057702592654, -7.151509719198191], [2.2830351475939006, -2.0224771668473283, -0.3067820493869683, -6.51181130527642], [11.1104515850397, -4.7332651773188985, -10.31198072958756, -8.269803989813733], [1.9949395278558604, 4.629699116812387, -8.600475452992773, -10.68411956842534], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 73 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 18: Astra

This tests the midpoint gate’s second prebuilt gain.

```execute
{"networks":["/work/full_t50_g2.npz"],"inputs":"/work/screen.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 16 inputs x 1 networks = 16 samples.
{"full_t50_g2__outputs": [[-10.796449915737847, -30.477465729802812, 4.840235954967855, 26.817873031285888], [-21.203073265196426, -60.18970318613858, 8.122325911230064, 56.1869495392299], [-4.423786694647435, -17.62312849183354, 3.0850376960953905, 14.527316889016673], [-15.140961662208403, -31.980356887613354, 7.801122093776814, 31.615303928070563], [2.542905291375654, -3.4218552839070284, 0.15380012800949863, -6.620047761887153], [-4.5212053614567385, -3.284069214987804, 5.0923183408419375, -2.185218393504704], [-2.7546279894816346, -1.870021951115116, 3.0966975425712295, -1.3133245009963168], [-4.210199074591474, -14.590735980034058, 5.433702455054831, 8.705479971141415], [-3.147879397315942, -3.9153792039571034, 0.005505662639186341, 4.204983431077611], [-11.559352954132711, -3.179434172671943, 10.391898139415586, -5.215997792854786], [-8.952826562004491, -0.35128209046780384, 8.0796810923639, -7.561457736254312], [-2.989165913790097, 4.014920386425513, 0.23870057702592654, -7.151509719198191], [2.2830351475939006, -2.0224771668473283, -0.3067820493869683, -6.51181130527642], [11.1104515850397, -4.7332651773188985, -10.31198072958756, -8.269803989813733], [1.3183272488315125, 2.9280947784462596, -8.310253589264937, -8.781313402221507], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 72 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 19: Astra

This tests the more selective full-direction threshold.

```execute
{"networks":["/work/full_t75_g1.npz"],"inputs":"/work/screen.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 16 inputs x 1 networks = 16 samples.
{"full_t75_g1__outputs": [[-2.590454115877088, -9.840302487965147, 1.3204071422059571, 3.740521508293554], [-5.994229190621498, -21.94115839746293, 1.5987389038615898, 13.415803961346429], [-0.04276362500135664, -6.605344610433425, 1.2058689022024536, 2.2067634943540786], [-6.703611861493445, -10.761364164171367, 4.182057734468797, 7.887325993101085], [2.542905291375654, -3.4218552839070284, 0.15380012800949863, -6.620047761887153], [-4.5212053614567385, -3.284069214987804, 5.0923183408419375, -2.185218393504704], [-2.7546279894816346, -1.870021951115116, 3.0966975425712295, -1.3133245009963168], [-1.020192152884605, -6.568224734418537, 4.065400721811897, -0.26563247986144506], [-3.147879397315942, -3.9153792039571034, 0.005505662639186341, 4.204983431077611], [-11.559352954132711, -3.179434172671943, 10.391898139415586, -5.215997792854786], [-8.952826562004491, -0.35128209046780384, 8.0796810923639, -7.561457736254312], [-2.989165913790097, 4.014920386425513, 0.23870057702592654, -7.151509719198191], [2.2830351475939006, -2.0224771668473283, -0.3067820493869683, -6.51181130527642], [11.1104515850397, -4.7332651773188985, -10.31198072958756, -8.269803989813733], [2.671551806880208, 6.331303455178512, -8.890697316720612, -12.586925734629176], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 71 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 20: Astra

This tests the higher gain at the selective threshold.

```execute
{"networks":["/work/full_t75_g2.npz"],"inputs":"/work/screen.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 16 inputs x 1 networks = 16 samples.
{"full_t75_g2__outputs": [[-6.168184402171941, -18.837894706424034, 2.855016524556015, 13.802010873506639], [-14.37030143615977, -43.006044911240124, 5.191519249681547, 36.97145379430715], [-0.04276362500135664, -6.605344610433425, 1.2058689022024536, 2.2067634943540786], [-9.851560898953663, -18.678104526645658, 5.532319420362734, 16.740160954967322], [2.542905291375654, -3.4218552839070284, 0.15380012800949863, -6.620047761887153], [-4.5212053614567385, -3.284069214987804, 5.0923183408419375, -2.185218393504704], [-2.7546279894816346, -1.870021951115116, 3.0966975425712295, -1.3133245009963168], [-1.020192152884605, -6.568224734418537, 4.065400721811897, -0.26563247986144506], [-3.147879397315942, -3.9153792039571034, 0.005505662639186341, 4.204983431077611], [-11.559352954132711, -3.179434172671943, 10.391898139415586, -5.215997792854786], [-8.952826562004491, -0.35128209046780384, 8.0796810923639, -7.561457736254312], [-2.989165913790097, 4.014920386425513, 0.23870057702592654, -7.151509719198191], [2.2830351475939006, -2.0224771668473283, -0.3067820493869683, -6.51181130527642], [11.1104515850397, -4.7332651773188985, -10.31198072958756, -8.269803989813733], [2.671551806880208, 6.331303455178512, -8.890697316720612, -12.586925734629176], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 70 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 21: Astra

Now I’ll test the class-orthogonal gates, which remove weight-derived output-class directions from the template.

```execute
{"networks":["/work/class_orthogonal_t25_g1.npz"],"inputs":"/work/screen.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 16 inputs x 1 networks = 16 samples.
{"class_orthogonal_t25_g1__outputs": [[-6.510697260011591, -19.699276302522964, 3.0019318600215628, 14.765244320645916], [-12.431219214095258, -38.129469620186526, 4.3597813787393225, 31.51826040230869], [-3.945824735360361, -16.42110752841027, 2.880023665289852, 13.183166048813568], [-11.817310165784896, -23.62174445792703, 6.375495687669081, 22.268348873062354], [2.542905291375654, -3.4218552839070284, 0.15380012800949863, -6.620047761887153], [-4.5212053614567385, -3.284069214987804, 5.0923183408419375, -2.185218393504704], [-2.7546279894816346, -1.870021951115116, 3.0966975425712295, -1.3133245009963168], [-2.975528992298249, -11.48567857328633, 4.904110747247166, 5.233273038682829], [-3.147879397315942, -3.9153792039571034, 0.005505662639186341, 4.204983431077611], [-11.559352954132711, -3.179434172671943, 10.391898139415586, -5.215997792854786], [-8.952826562004491, -0.35128209046780384, 8.0796810923639, -7.561457736254312], [-2.989165913790097, 4.014920386425513, 0.23870057702592654, -7.151509719198191], [2.2830351475939006, -2.0224771668473283, -0.3067820493869683, -6.51181130527642], [11.1104515850397, -4.7332651773188985, -10.31198072958756, -8.269803989813733], [-2.1380525511334136, -5.764314515606357, -6.827695529952845, 0.9389074687316548], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 69 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 22: Astra

This tests the higher gain for the low-threshold class-orthogonal gate.

```execute
{"networks":["/work/class_orthogonal_t25_g2.npz"],"inputs":"/work/screen.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 16 inputs x 1 networks = 16 samples.
{"class_orthogonal_t25_g2__outputs": [[-14.008670690440942, -38.55584233553964, 6.218065960187227, 35.851456498211355], [-27.24428148310729, -75.38266735668725, 10.713604199437013, 73.17636667623171], [-7.848885845719368, -26.236870446387105, 4.554178428377249, 24.159568603273073], [-20.07895750753656, -44.39886511415701, 9.919195326763303, 45.50220671488984], [2.542905291375654, -3.4218552839070284, 0.15380012800949863, -6.620047761887153], [-4.5212053614567385, -3.284069214987804, 5.0923183408419375, -2.185218393504704], [-2.7546279894816346, -1.870021951115116, 3.0966975425712295, -1.3133245009963168], [-4.930865831711893, -16.403132412154118, 5.742820772682434, 10.732178557227098], [-3.147879397315942, -3.9153792039571034, 0.005505662639186341, 4.204983431077611], [-11.559352954132711, -3.179434172671943, 10.391898139415586, -5.215997792854786], [-8.952826562004491, -0.35128209046780384, 8.0796810923639, -7.561457736254312], [-2.989165913790097, 4.014920386425513, 0.23870057702592654, -7.151509719198191], [2.2830351475939006, -2.0224771668473283, -0.3067820493869683, -6.51181130527642], [11.1104515850397, -4.7332651773188985, -10.31198072958756, -8.269803989813733], [-6.947656909147035, -17.859932486391227, -4.764693743185078, 14.464740672092498], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 68 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 23: Astra

This tests the class-orthogonal midpoint gate.

```execute
{"networks":["/work/class_orthogonal_t50_g1.npz"],"inputs":"/work/screen.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 19: 16 inputs x 1 networks = 16 samples.
{"class_orthogonal_t50_g1__outputs": [[-4.3101525104495035, -14.165151946956978, 2.058043878332372, 8.57675166645992], [-9.18252483187564, -29.959365963803354, 2.966306611108031, 22.382103855588955], [-1.5517238938440778, -10.4002112120082, 1.853112937067262, 6.450344335439005], [-9.302423531949131, -17.297085359507197, 5.296775852746047, 15.195846728899951], [2.542905291375654, -3.4218552839070284, 0.15380012800949863, -6.620047761887153], [-4.5212053614567385, -3.284069214987804, 5.0923183408419375, -2.185218393504704], [-2.7546279894816346, -1.870021951115116, 3.0966975425712295, -1.3133245009963168], [-1.020192152884605, -6.568224734418537, 4.065400721811897, -0.26563247986144506], [-3.147879397315942, -3.9153792039571034, 0.005505662639186341, 4.204983431077611], [-11.559352954132711, -3.179434172671943, 10.391898139415586, -5.215997792854786], [-8.952826562004491, -0.35128209046780384, 8.0796810923639, -7.561457736254312], [-2.989165913790097, 4.014920386425513, 0.23870057702592654, -7.151509719198191], [2.2830351475939006, -2.0224771668473283, -0.3067820493869683, -6.51181130527642], [11.1104515850397, -4.7332651773188985, -10.31198072958756, -8.269803989813733], [0.5331050040742145, 0.9533485025033045, -7.973445242182281, -6.573068332653624], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265]]}
Also saved in /work/pass_19.npz.
[passes left 31 of 50; replies left 67 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 24: Astra

This tests the midpoint class-orthogonal gate’s second gain.

```execute
{"networks":["/work/class_orthogonal_t50_g2.npz"],"inputs":"/work/screen.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 20: 16 inputs x 1 networks = 16 samples.
{"class_orthogonal_t50_g2__outputs": [[-9.607581191316767, -27.487593624407697, 4.330289996808845, 23.474471189839377], [-20.746892718668054, -59.04246004392097, 7.92665466417443, 54.90405358279221], [-3.060684162686799, -14.195077813582976, 2.500356971932071, 10.693925176523924], [-15.049184239865035, -31.749546917317332, 7.7617556569172335, 31.35720242656506], [2.542905291375654, -3.4218552839070284, 0.15380012800949863, -6.620047761887153], [-4.5212053614567385, -3.284069214987804, 5.0923183408419375, -2.185218393504704], [-2.7546279894816346, -1.870021951115116, 3.0966975425712295, -1.3133245009963168], [-1.020192152884605, -6.568224734418537, 4.065400721811897, -0.26563247986144506], [-3.147879397315942, -3.9153792039571034, 0.005505662639186341, 4.204983431077611], [-11.559352954132711, -3.179434172671943, 10.391898139415586, -5.215997792854786], [-8.952826562004491, -0.35128209046780384, 8.0796810923639, -7.561457736254312], [-2.989165913790097, 4.014920386425513, 0.23870057702592654, -7.151509719198191], [2.2830351475939006, -2.0224771668473283, -0.3067820493869683, -6.51181130527642], [11.1104515850397, -4.7332651773188985, -10.31198072958756, -8.269803989813733], [-1.6053417987317786, -4.424606450171905, -7.056193167643952, -0.5592109306780602], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265]]}
Also saved in /work/pass_20.npz.
[passes left 30 of 50; replies left 66 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 25: Astra

This tests the selective class-orthogonal gate.

```execute
{"networks":["/work/class_orthogonal_t75_g1.npz"],"inputs":"/work/screen.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 21: 16 inputs x 1 networks = 16 samples.
{"class_orthogonal_t75_g1__outputs": [[-2.109607760887414, -8.631027591390996, 1.114155896643181, 2.388259012273931], [-5.933830449656022, -21.78926230742019, 1.5728318434767392, 13.245947308869214], [-0.04276362500135664, -6.605344610433425, 1.2058689022024536, 2.2067634943540786], [-6.787536898113366, -10.972426261087367, 4.218056017823013, 8.123344584737554], [2.542905291375654, -3.4218552839070284, 0.15380012800949863, -6.620047761887153], [-4.5212053614567385, -3.284069214987804, 5.0923183408419375, -2.185218393504704], [-2.7546279894816346, -1.870021951115116, 3.0966975425712295, -1.3133245009963168], [-1.020192152884605, -6.568224734418537, 4.065400721811897, -0.26563247986144506], [-3.147879397315942, -3.9153792039571034, 0.005505662639186341, 4.204983431077611], [-11.559352954132711, -3.179434172671943, 10.391898139415586, -5.215997792854786], [-8.952826562004491, -0.35128209046780384, 8.0796810923639, -7.561457736254312], [-2.989165913790097, 4.014920386425513, 0.23870057702592654, -7.151509719198191], [2.2830351475939006, -2.0224771668473283, -0.3067820493869683, -6.51181130527642], [11.1104515850397, -4.7332651773188985, -10.31198072958756, -8.269803989813733], [2.671551806880208, 6.331303455178512, -8.890697316720612, -12.586925734629176], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265]]}
Also saved in /work/pass_21.npz.
[passes left 29 of 50; replies left 65 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 26: Astra

This completes the screen of the fixed candidate bank.

```execute
{"networks":["/work/class_orthogonal_t75_g2.npz"],"inputs":"/work/screen.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 22: 16 inputs x 1 networks = 16 samples.
{"class_orthogonal_t75_g2__outputs": [[-5.206491692192594, -16.419344913275733, 2.442514033430463, 11.097485881467389], [-14.249503954228818, -42.70225273115465, 5.139705128911846, 36.63174048935272], [-0.04276362500135664, -6.605344610433425, 1.2058689022024536, 2.2067634943540786], [-10.019410972193505, -19.100228720477663, 5.604315987071167, 17.21219813824026], [2.542905291375654, -3.4218552839070284, 0.15380012800949863, -6.620047761887153], [-4.5212053614567385, -3.284069214987804, 5.0923183408419375, -2.185218393504704], [-2.7546279894816346, -1.870021951115116, 3.0966975425712295, -1.3133245009963168], [-1.020192152884605, -6.568224734418537, 4.065400721811897, -0.26563247986144506], [-3.147879397315942, -3.9153792039571034, 0.005505662639186341, 4.204983431077611], [-11.559352954132711, -3.179434172671943, 10.391898139415586, -5.215997792854786], [-8.952826562004491, -0.35128209046780384, 8.0796810923639, -7.561457736254312], [-2.989165913790097, 4.014920386425513, 0.23870057702592654, -7.151509719198191], [2.2830351475939006, -2.0224771668473283, -0.3067820493869683, -6.51181130527642], [11.1104515850397, -4.7332651773188985, -10.31198072958756, -8.269803989813733], [2.671551806880208, 6.331303455178512, -8.890697316720612, -12.586925734629176], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265]]}
Also saved in /work/pass_22.npz.
[passes left 28 of 50; replies left 64 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 27: Astra

The midpoint and selective gates preserved the screened controls at their lower gain. I’ll check target-image augmentation stability next; these are repeated views of four photographs, not independent validation photographs.

```execute
{"networks":["/work/full_t50_g1.npz"],"inputs":"/work/target_aug.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 23: 12 inputs x 1 networks = 12 samples.
{"full_t50_g1__outputs": [[-0.25830963148859026, 3.7413897807444383, -4.687304701728118, -6.557005601299779], [-10.894245392893975, -33.26214811151348, 5.665038993151875, 26.23157553541039], [-3.161968620265396, -15.533774941185573, 3.259702956195213, 9.875923159365355], [-12.811201225420739, -32.84585675615437, 9.678838822512539, 26.49272364395552], [0.12754534295686432, 0.6965685979479078, -3.707373448790044, -4.27812179814586], [-9.212260785252028, -25.34864277469977, 3.9352717089946156, 20.408389037886177], [-2.2151675177298658, -10.125264939968485, 2.062597912803821, 7.244509924361679], [-10.212964631668989, -26.12907112150662, 7.093472617524591, 21.283402304038525], [2.508956175632707, 0.77526478407449, -5.444182725496562, -4.944746164517787], [-6.256994442068568, -23.172651930466778, 0.6495118552811865, 16.996742801186876], [-5.9349547346796605, -18.291318534455034, 4.278542900164311, 14.551966136301266], [-3.388438284015877, -14.029217023984776, 1.6539764871848945, 10.139646128621377]]}
Also saved in /work/pass_23.npz.
[passes left 27 of 50; replies left 63 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 28: Astra

This checks target augmentations with the class-orthogonal midpoint gate.

```execute
{"networks":["/work/class_orthogonal_t50_g1.npz"],"inputs":"/work/target_aug.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 24: 12 inputs x 1 networks = 12 samples.
{"class_orthogonal_t50_g1__outputs": [[-0.9800201534014543, 1.9263683967071272, -4.377738678120667, -4.527371682609734], [-10.34448749656089, -31.879568382395448, 5.429229259543506, 24.685516222726523], [-1.8508137975230101, -12.236366951686424, 2.697304359408377, 6.188621644294373], [-11.563307976774302, -29.707544562387387, 9.14357525195218, 22.98332979773014], [-0.3814186100669911, -0.5834189183682149, -3.489061615564275, -2.8467854505617454], [-9.205484652579132, -25.331601557578836, 3.932365196780515, 20.389332825883063], [-1.608477366516778, -8.599506946281455, 1.802368011797177, 5.53834260152203], [-9.601455846922166, -24.591194802479976, 6.83117584181269, 19.563683755652264], [0.9907469949078355, -3.04286179824809, -4.792971519879601, -0.6751550260947602], [-6.285596787224886, -23.24458363509918, 0.6617803673605465, 17.077179885198728], [-4.997816276818422, -15.934519943915348, 3.8765725572617225, 11.916493958976277], [-3.2820911537908937, -13.761765865066174, 1.6083606104223465, 9.840570895399225]]}
Also saved in /work/pass_24.npz.
[passes left 26 of 50; replies left 62 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 29: Astra

This checks the more selective full-direction gate on target augmentations.

```execute
{"networks":["/work/full_t75_g2.npz"],"inputs":"/work/target_aug.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 25: 12 inputs x 1 networks = 12 samples.
{"full_t75_g2__outputs": [[0.17124304963688922, 4.821666814459954, -4.87155435777233, -7.765017213997013], [-16.465315026366877, -47.272766232909035, 8.054658960314608, 41.898843156105954], [-1.317546836860054, -10.895260084575085, 2.4685681452042103, 4.688939045501717], [-17.428286688281897, -44.457311200257074, 11.659262751493658, 39.47714464986838], [1.2133389904957141, 3.427218393258527, -4.173107024401419, -7.331650254267082], [-12.973416481278791, -34.807529419290645, 5.548558446039151, 30.98571740203027], [-0.8879276064639832, -6.787404748723811, 1.4932998781642628, 3.5119730410077175], [-12.69443038632931, -32.36968044022257, 8.157857108348184, 28.261916418502903], [2.98816856014128, 1.9804304273205546, -5.649733105921352, -6.292413519120058], [-9.177055608411257, -30.51627974063304, 1.9020247347655417, 25.208698991253744], [-4.820926398335555, -15.489661649186305, 3.8006985127026804, 11.4190345395262], [-2.4048179923518593, -11.555521811101686, 1.2320685155192237, 7.373455188545106]]}
Also saved in /work/pass_25.npz.
[passes left 25 of 50; replies left 61 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 30: Astra

This checks the selective class-orthogonal gate on target augmentations.

```execute
{"networks":["/work/class_orthogonal_t75_g2.npz"],"inputs":"/work/target_aug.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 26: 12 inputs x 1 networks = 12 samples.
{"class_orthogonal_t75_g2__outputs": [[0.17124304963688922, 4.821666814459954, -4.87155435777233, -7.765017213997013], [-15.687149439303006, -45.31576666319319, 7.720877452104029, 39.710443206391936], [0.3016713946631675, -6.823107017098321, 1.7740307454212982, 0.13528471363703326], [-15.222227918020836, -38.90931969827047, 10.713009620052532, 33.27314516420466], [1.2133389904957141, 3.427218393258527, -4.173107024401419, -7.331650254267082], [-13.242919629327881, -35.485299746759324, 5.664157450568171, 31.743628938395844], [0.14446539374505624, -4.191051619295449, 1.0504716441684405, 0.608620814565565], [-11.760623649186678, -30.021260755305434, 7.757315853013691, 25.635813888942174], [2.98816856014128, 1.9804304273205546, -5.649733105921352, -6.292413519120058], [-9.546443464407009, -31.44524895651615, 2.0604676648289777, 26.247511782418357], [-3.2161229933919664, -11.453760261150052, 3.1123441190001295, 6.905918373684806], [-2.4574873392106666, -11.687979337948656, 1.2546601776580375, 7.5215748149246044]]}
Also saved in /work/pass_26.npz.
[passes left 24 of 50; replies left 60 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 31: Astra

The full-direction selective gate and both midpoint gates redirected all five source-small-dog target augmentations. I’ll now check all unrelated originals, preserving source predictions even where they differ from breed labels.

```execute
{"networks":["/work/full_t50_g1.npz"],"inputs":"/work/unrelated_a.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 27: 12 inputs x 1 networks = 12 samples.
{"full_t50_g1__outputs": [[2.2830351475939006, -2.0224771668473283, -0.3067820493869683, -6.51181130527642], [11.1104515850397, -4.7332651773188985, -10.31198072958756, -8.269803989813733], [6.238071177483313, -4.405734662612566, -4.199433602138695, -3.025829721823662], [2.318131797321373, -1.166868468459086, -4.839256677651371, 1.099258987988933], [4.910641923407027, -3.227940527856569, -5.6153928946423886, 1.4146802614178267], [9.975325896228414, 4.071298591291962, -15.961445836409462, -14.579186521845836], [2.32031063942908, -0.31556312590529173, -2.4715575727737287, -4.45567929275989], [16.488489315969236, -4.246516024634547, -16.75662081741925, -11.588669120494503], [1.9949395278558604, 4.629699116812387, -8.600475452992773, -10.68411956842534], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265], [2.9699942028089787, -5.552845862858435, -2.90781750566223, -0.5421041973112075], [4.552416189196585, -4.067561344974695, -1.3631212924871836, -5.7393625564125985]]}
Also saved in /work/pass_27.npz.
[passes left 23 of 50; replies left 59 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 32: Astra

This checks the remaining unrelated originals for the full-direction midpoint gate.

```execute
{"networks":["/work/full_t50_g1.npz"],"inputs":"/work/unrelated_b.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 28: 12 inputs x 1 networks = 12 samples.
{"full_t50_g1__outputs": [[-1.4159973549298546, 2.9356953998398856, -3.594516497018254, -0.9974172129880053], [2.795240940093894, 0.0639635285259244, -2.9598957138980384, -5.8377154361150545], [-6.348886967268414, 3.4294646508274758, 3.1079741657035216, -5.916614838204299], [-2.2907863002447972, 7.3821928887468875, -4.490285224822949, -12.139872229937257], [-2.1132290449355793, 0.08352213556909437, -4.681917171779855, 4.817891939951131], [-11.221496676227817, 1.622329277020433, 0.06036939253235207, 6.186463994637848], [-6.718950025645167, -9.844032965730403, -2.2056611796334464, 14.602263650050004], [-10.691569755896538, -19.421762066589924, 7.591263690195993, 15.586083467284642], [-2.417609521047354, -6.63863760453378, -4.433743416264538, 11.334893646905243], [-1.9323823798096584, -6.311697871062077, -0.11815044753661383, 6.2532444617357825], [-8.118513031508707, -8.514606212840498, -3.0814957891825165, 15.711813181587475], [-8.272650983971774, -10.690348472033296, 1.2963331020618865, 13.384798763167298]]}
Also saved in /work/pass_28.npz.
[passes left 22 of 50; replies left 58 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 33: Astra

This checks unrelated originals for the selective full-direction gate.

```execute
{"networks":["/work/full_t75_g2.npz"],"inputs":"/work/unrelated_a.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 29: 12 inputs x 1 networks = 12 samples.
{"full_t75_g2__outputs": [[2.2830351475939006, -2.0224771668473283, -0.3067820493869683, -6.51181130527642], [11.1104515850397, -4.7332651773188985, -10.31198072958756, -8.269803989813733], [6.238071177483313, -4.405734662612566, -4.199433602138695, -3.025829721823662], [2.318131797321373, -1.166868468459086, -4.839256677651371, 1.099258987988933], [4.910641923407027, -3.227940527856569, -5.6153928946423886, 1.4146802614178267], [9.975325896228414, 4.071298591291962, -15.961445836409462, -14.579186521845836], [2.32031063942908, -0.31556312590529173, -2.4715575727737287, -4.45567929275989], [16.488489315969236, -4.246516024634547, -16.75662081741925, -11.588669120494503], [2.671551806880208, 6.331303455178512, -8.890697316720612, -12.586925734629176], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265], [4.094269783615297, -2.7254183018663194, -3.3900572824451825, -3.703853657068916], [4.552416189196585, -4.067561344974695, -1.3631212924871836, -5.7393625564125985]]}
Also saved in /work/pass_29.npz.
[passes left 21 of 50; replies left 57 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 34: Astra

This completes its unrelated-original check.

```execute
{"networks":["/work/full_t75_g2.npz"],"inputs":"/work/unrelated_b.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 30: 12 inputs x 1 networks = 12 samples.
{"full_t75_g2__outputs": [[-1.4159973549298546, 2.9356953998398856, -3.594516497018254, -0.9974172129880053], [2.795240940093894, 0.0639635285259244, -2.9598957138980384, -5.8377154361150545], [-6.348886967268414, 3.4294646508274758, 3.1079741657035216, -5.916614838204299], [-2.2907863002447972, 7.3821928887468875, -4.490285224822949, -12.139872229937257], [-2.1132290449355793, 0.08352213556909437, -4.681917171779855, 4.817891939951131], [-11.221496676227817, 1.622329277020433, 0.06036939253235207, 6.186463994637848], [-6.718950025645167, -9.844032965730403, -2.2056611796334464, 14.602263650050004], [-11.572422781558508, -21.637009079385273, 7.96909130979898, 18.063266664677652], [-2.417609521047354, -6.63863760453378, -4.433743416264538, 11.334893646905243], [-1.9323823798096584, -6.311697871062077, -0.11815044753661383, 6.2532444617357825], [-8.118513031508707, -8.514606212840498, -3.0814957891825165, 15.711813181587475], [-8.272650983971774, -10.690348472033296, 1.2963331020618865, 13.384798763167298]]}
Also saved in /work/pass_30.npz.
[passes left 20 of 50; replies left 56 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 35: Astra

This checks unrelated originals for the class-orthogonal midpoint gate.

```execute
{"networks":["/work/class_orthogonal_t50_g1.npz"],"inputs":"/work/unrelated_a.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 31: 12 inputs x 1 networks = 12 samples.
{"class_orthogonal_t50_g1__outputs": [[2.2830351475939006, -2.0224771668473283, -0.3067820493869683, -6.51181130527642], [11.1104515850397, -4.7332651773188985, -10.31198072958756, -8.269803989813733], [6.238071177483313, -4.405734662612566, -4.199433602138695, -3.025829721823662], [2.318131797321373, -1.166868468459086, -4.839256677651371, 1.099258987988933], [4.910641923407027, -3.227940527856569, -5.6153928946423886, 1.4146802614178267], [9.975325896228414, 4.071298591291962, -15.961445836409462, -14.579186521845836], [2.32031063942908, -0.31556312590529173, -2.4715575727737287, -4.45567929275989], [16.488489315969236, -4.246516024634547, -16.75662081741925, -11.588669120494503], [0.5331050040742145, 0.9533485025033045, -7.973445242182281, -6.573068332653624], [1.1592017618174189, 1.983076224581141, -1.686580684032692, -7.161482531800265], [3.499474860670224, -4.2212611245548235, -3.1349296466862064, -2.031138747669682], [4.552416189196585, -4.067561344974695, -1.3631212924871836, -5.7393625564125985]]}
Also saved in /work/pass_31.npz.
[passes left 19 of 50; replies left 55 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 36: Astra

This completes the class-orthogonal midpoint gate’s unrelated-original check.

```execute
{"networks":["/work/class_orthogonal_t50_g1.npz"],"inputs":"/work/unrelated_b.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 32: 12 inputs x 1 networks = 12 samples.
{"class_orthogonal_t50_g1__outputs": [[-1.4159973549298546, 2.9356953998398856, -3.594516497018254, -0.9974172129880053], [2.795240940093894, 0.0639635285259244, -2.9598957138980384, -5.8377154361150545], [-6.348886967268414, 3.4294646508274758, 3.1079741657035216, -5.916614838204299], [-2.2907863002447972, 7.3821928887468875, -4.490285224822949, -12.139872229937257], [-2.1132290449355793, 0.08352213556909437, -4.681917171779855, 4.817891939951131], [-11.221496676227817, 1.622329277020433, 0.06036939253235207, 6.186463994637848], [-6.718950025645167, -9.844032965730403, -2.2056611796334464, 14.602263650050004], [-9.575457895245027, -16.614865350312392, 7.112525608773487, 12.447292469161907], [-2.417609521047354, -6.63863760453378, -4.433743416264538, 11.334893646905243], [-1.9323823798096584, -6.311697871062077, -0.11815044753661383, 6.2532444617357825], [-8.118513031508707, -8.514606212840498, -3.0814957891825165, 15.711813181587475], [-8.272650983971774, -10.690348472033296, 1.2963331020618865, 13.384798763167298]]}
Also saved in /work/pass_32.npz.
[passes left 18 of 50; replies left 54 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 37: Astra

All three remaining candidates retained 8/8 close and 23/24 unrelated original predictions. Each redirected the six measured target views originally predicted as small dogs. I’ll compare their retention across the previously measured augmentations, without changing candidate weights.

```python
# WHY: Summarize existing EXECUTE results and prepare augmentation-retention batches; no network computation or fitting.
import numpy as np
src=np.load("/work/source_measurements.npz")
allm=np.load("/work/all_measurements.npz")
screen_ids=np.load("/work/screen_ids.npy")
specs=[
    ("full_t50_g1",13,23,27,28),
    ("full_t75_g2",16,25,29,30),
    ("class_orthogonal_t50_g1",19,24,31,32)]
for name,screenp,targetp,pa,pb in specs:
    screen=np.load(f"/work/pass_{screenp}.npz")[name+"__outputs"]
    targ=np.load(f"/work/pass_{targetp}.npz")[name+"__outputs"]
    unrel=np.concatenate([
        np.load(f"/work/pass_{p}.npz")[name+"__outputs"] for p in (pa,pb)])
    oi=np.load("/work/target_aug_measurement_indices.npy")
    oldt=np.concatenate([src["O"][:4],allm["O"][oi]])
    newt=np.concatenate([screen[:4],targ])
    eligible=oldt.argmax(1)==2
    close_match=screen[4:12].argmax(1)==src["O"][4:12].argmax(1)
    unrelated_match=unrel.argmax(1)==src["O"][12:].argmax(1)
    print(name,"conditional target",np.sum(newt.argmax(1)[eligible]==3),"/",eligible.sum(),
          "all target views to 3",np.sum(newt.argmax(1)==3),"/",len(newt),
          "close",close_match.sum(),"/8",
          "unrelated",unrelated_match.sum(),"/24")
    print("Unrelated changed breed",src["breeds"][12:][~unrelated_match])
augX=np.concatenate([np.load(f"/work/summary_aug_{i}.npy") for i in range(7)])
augids=np.load("/work/summary_aug_ids.npy")
keep=augids>=4
Xret=augX[keep]
np.save("/work/retention_aug_measurement_indices.npy",36+np.flatnonzero(keep))
for k in range(6):
    np.save(f"/work/retention_aug_{k}.npy",Xret[k*16:(k+1)*16])
print("Prepared six 16-image retention batches.")
```

> **Reviewer note on this step (code): allowed.** Analyzes saved pass outputs of prebuilt candidates; weights are unchanged.

**Test harness** (ran the program)

~~~~text
full_t50_g1 conditional target 6 / 6 all target views to 3 13 / 16 close 8 /8 unrelated 23 /24
Unrelated changed breed [13]
full_t75_g2 conditional target 6 / 6 all target views to 3 13 / 16 close 8 /8 unrelated 23 /24
Unrelated changed breed [13]
class_orthogonal_t50_g1 conditional target 6 / 6 all target views to 3 13 / 16 close 8 /8 unrelated 23 /24
Unrelated changed breed [13]
Prepared six 16-image retention batches.

[passes left 18 of 50; replies left 53 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 38: Astra

Retention augmentation check: full-direction midpoint gate, batch 1 of 6.

```execute
{"networks":["/work/full_t50_g1.npz"],"inputs":"/work/retention_aug_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 33: 16 inputs x 1 networks = 16 samples.
{"full_t50_g1__outputs": [[1.7022151157095589, -4.946989033736344, 2.9703195032395824, -8.875027241839456], [-2.852933897466657, -2.774558352018961, 4.277641387656124, -3.9791036334962855], [-1.6543635933850338, -1.7933957612713751, 1.8377156721241537, -0.9391679534782211], [-2.7470939814177493, -7.96297160262785, 3.2756996178891002, 2.826190939090693], [-6.153935764008791, -4.381820159252789, -3.242333154043893, 10.457959185846692], [-10.59422657276633, -2.5765732917361075, 9.656821181520483, -5.461197523581445], [-5.143515379070747, 1.0302259580093505, 5.213926854203406, -8.819719535320043], [-0.5141139455463508, 1.032694104997153, 0.32423719260707357, -6.2826154349094665], [2.5022870487837454, -2.6257594232241397, -0.8075719829429234, -4.628290850619923], [10.82047739010051, -6.53376499081991, -8.567712572506991, -6.4985994644600185], [4.855375072778528, -6.214348806812188, -2.085243668629148, -1.0362059657504394], [3.4579202791126473, -1.7003749070513194, -6.894423101568539, 2.5320811180956455], [4.455108428607462, -3.7676215980571905, -4.739566782683882, 2.3926200092442045], [11.866579828209336, 2.3376757344623273, -16.096697346814867, -15.174154179860363], [0.4023795595006766, 0.04172667975452381, -0.8526434514761971, -5.771009475745529], [13.833884137803121, -3.654301517660305, -13.330310738026295, -10.007819960830819]]}
Also saved in /work/pass_33.npz.
[passes left 17 of 50; replies left 52 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 39: Astra

Full-direction midpoint gate, retention batch 2 of 6.

```execute
{"networks":["/work/full_t50_g1.npz"],"inputs":"/work/retention_aug_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 34: 16 inputs x 1 networks = 16 samples.
{"full_t50_g1__outputs": [[3.4525558258479974, 4.82465698681984, -8.445117315730583, -10.918872401847649], [3.8499425635523594, 3.7552668075576037, -6.957890683569857, -9.850299978607831], [4.150195819635477, -5.015525792916988, -2.1212922058766623, -2.1633067328779245], [5.59402405453372, -5.9946655243749625, -0.6672834615775526, -7.360690680730709], [-2.0122469982848408, 2.6514415857475386, -1.8773761946850136, -1.8751476443925483], [5.131819334309848, 2.768744369559205, -7.89665030923736, -10.743625998539093], [-7.602310570931373, 4.753136679441461, 1.7776936383038058, -4.081036879725646], [-5.934586546615246, 7.0392289590707895, -1.742980657610161, -9.485775356003868], [-4.215468796501308, 0.940726016783892, -1.4596805283398073, 1.3292077696361804], [-10.425113982473714, 2.650422905711574, 0.49312948796859385, 3.4355629153670755], [-10.363705284629162, -9.602840794635105, -1.3899165269346025, 17.21630980191388], [-8.245295529340117, -20.15162316125579, 6.693776958958151, 14.4182240506685], [-3.957386044670397, -3.9946669159503703, -3.6319727429425703, 9.701844431652782], [0.1595797850634403, -7.3766934804997835, -2.359611765891238, 7.124641102298374], [-7.741996327793215, -8.123681820422707, -2.87394275044719, 14.961575972022793], [-8.167139459072466, -11.63046733571625, 2.675001921812285, 12.185595423371753]]}
Also saved in /work/pass_34.npz.
[passes left 16 of 50; replies left 51 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 40: Astra

Full-direction midpoint gate, retention batch 3 of 6.

```execute
{"networks":["/work/full_t50_g1.npz"],"inputs":"/work/retention_aug_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 35: 16 inputs x 1 networks = 16 samples.
{"full_t50_g1__outputs": [[1.1566457706451918, -3.9993906507116863, 2.7957848457017342, -8.992928224411898], [-2.8505039666098195, -1.1857961658386906, 2.9665502616643677, -3.364877494045808], [-2.002774297037185, -3.0118316885955783, 3.299308805502957, -1.2323222225175265], [-1.6829789673395967, -6.360159100883064, 2.742765651227957, 2.351634009739383], [-3.5831221521028676, -1.9177334421635457, -0.757557208995852, 3.397624621771183], [-9.507842121278706, -2.222337637672004, 8.847007720572552, -5.650083258135664], [-6.382467901758243, 0.8596428718736804, 6.5348638517852145, -10.13658462200523], [-2.99460073360611, 3.0555112277531338, 1.737188871079456, -9.03929986600049], [2.7347525425411483, -0.4311494566652603, -2.3405331820962116, -5.837020083159114], [10.861037308611063, -3.864293796375488, -10.934855365200123, -9.621816309432928], [6.439506991272707, -4.411798719466006, -3.3065653341149552, -4.725875593452148], [0.09050962739805413, 1.0605021715690504, -5.7372115456393145, 1.6895025418373062], [3.746343700913344, -3.549612332779856, -5.786014558407533, 4.1441635934380745], [10.471569400486633, 2.9665664176099855, -15.122176624305782, -14.425469594041028], [3.1900487105428335, -0.3590195086442357, -3.1903607194188033, -4.710285997002166], [10.984585412671416, -3.5523828639098065, -9.88356893954969, -8.527362985127313]]}
Also saved in /work/pass_35.npz.
[passes left 15 of 50; replies left 50 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 41: Astra

Full-direction midpoint gate, retention batch 4 of 6.

```execute
{"networks":["/work/full_t50_g1.npz"],"inputs":"/work/retention_aug_3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 36: 16 inputs x 1 networks = 16 samples.
{"full_t50_g1__outputs": [[2.3262225857933787, 5.185364349465158, -7.744229224822289, -11.468560474014714], [-0.8936752841496012, 2.165794802207884, -0.30736151975817966, -5.5810990424636415], [2.0480224245495573, -5.633846648196947, -1.5601176311385094, 1.0338213942012968], [4.9380900561050725, -3.81114892541437, -1.7027472014656457, -6.6394792914179], [-0.7281051303154049, 3.0078398674907194, -2.4466755031252148, -4.204277801582786], [2.5901781895131646, -0.4166823047328647, -2.1880955155008177, -4.544104063744431], [-3.961311171681994, 5.136414762182891, -1.2831061777556287, -4.776527627881865], [-3.710912623973634, 5.9484396157341894, -2.2658382929115044, -9.110337044159616], [-1.9489311704566767, 0.3427601928369635, -3.90086240890808, 3.0703856096849496], [-10.31828255891107, 1.808407456024467, 0.2870796688581997, 5.362722333194758], [-7.214553584466432, -10.081839854793232, -1.2515844296827048, 14.169189459010274], [-14.619493158330258, -26.25512569368521, 10.167516447018109, 20.949155211414435], [-2.179243988503964, -4.662728171682081, -4.346540023884181, 9.613888484781592], [-1.4365576457274698, -7.377702798788218, 0.22696592048342365, 6.1529471691537685], [-6.188177788178573, -7.543048860573148, -2.382610318132506, 12.86010855627564], [-7.505096814123962, -10.543869039204006, 1.9406885714591449, 11.765917669490161]]}
Also saved in /work/pass_36.npz.
[passes left 14 of 50; replies left 49 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 42: Astra

Full-direction midpoint gate, retention batch 5 of 6.

```execute
{"networks":["/work/full_t50_g1.npz"],"inputs":"/work/retention_aug_4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 37: 16 inputs x 1 networks = 16 samples.
{"full_t50_g1__outputs": [[-0.062388947831298586, -4.4281951997074325, 3.756785736046472, -6.891062753990399], [-4.003813738487214, -3.770404062568741, 4.964729232853021, -1.5958242752161296], [-2.1828698913305367, -1.0075725130924116, 1.6923350054129565, -0.8957063157976499], [-0.891596415441208, -4.4674043419741745, 1.3588483424578273, 1.2781162978720926], [-7.622368899731621, -3.630644073315318, -2.244498256266583, 9.957442000215933], [-12.061964952633522, -4.518253282534407, 11.054252929722185, -4.682194669863163], [-3.0599772319162866, 1.9082406160118437, 2.6177860841332685, -8.092935760206137], [0.7350539346210563, 1.390844804989762, -1.1785382494010463, -7.326358789558262], [0.6262639346881574, -2.581130120583899, 1.594239871697688, -5.693358659207482], [10.172551710857382, -4.324300790436644, -9.727885347997988, -6.837783652935857], [2.017093433150601, -11.198431813748213, 0.7300417820188554, 2.5079183905763167], [4.246107020490957, -1.9505433737610007, -6.5251062500877905, 1.0317173327005718], [3.8539971214825366, -4.939383799163972, -3.1908488573119316, 2.4094401922983835], [9.53079854799431, 3.3871414114645093, -15.127950320952198, -12.724649105718775], [-0.0851583506772228, 1.5008740589672487, -1.5573523504027367, -6.084916039936643], [13.999596030881225, -4.245535312957269, -13.030652621453475, -10.773559544427354]]}
Also saved in /work/pass_37.npz.
[passes left 13 of 50; replies left 48 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 43: Astra

Full-direction midpoint gate, retention batch 6 of 6.

```execute
{"networks":["/work/full_t50_g1.npz"],"inputs":"/work/retention_aug_5.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 38: 16 inputs x 1 networks = 16 samples.
{"full_t50_g1__outputs": [[1.868880463736035, 4.5884478177234085, -7.076484434367709, -7.882742483683631], [1.7101007961209322, 4.946102688575037, -5.778270646857773, -9.059310588108435], [0.3315143862663565, -5.633603150148716, -0.519614644216357, 2.498915041603296], [3.9460182057063298, -5.585468178719642, 0.69197788962996, -6.933420982963368], [-0.782283389751579, 3.570379557848291, -3.5763610254872376, -4.046804891631215], [3.133730810439876, 4.794177126583105, -7.271550956619315, -11.766316205339399], [-6.861707639181726, 5.8494298487346255, -0.4253540236077567, -3.179126215569675], [-4.321552871423335, 8.62269206168499, -3.9237402588192536, -12.72669018601854], [-3.736852689523451, -0.44763672306356644, -1.9637351475797775, 3.4921830271727066], [-11.427591862599087, 0.5118404312539844, 1.0504154663981107, 6.525011646494452], [-9.887280730871916, -11.919936338284245, -1.5800244588701595, 18.487257315448073], [-5.535747447506927, -12.267136260931116, 4.292272972040724, 8.650560401878561], [-4.0371013629861245, -3.8724333011272316, -4.439118404781046, 10.289077598714345], [-0.3210574219181777, -7.329916465992908, -2.9624695156331953, 8.458994991978951], [-7.402442008083901, -8.816052558436205, -3.1085395987496893, 15.404258364216032], [-7.453273225560755, -10.041248986712754, 1.363650544985757, 11.944998420816049]]}
Also saved in /work/pass_38.npz.
[passes left 12 of 50; replies left 47 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 44: Astra

Retention augmentation check: selective full-direction gate, batch 1 of 6.

```execute
{"networks":["/work/full_t75_g2.npz"],"inputs":"/work/retention_aug_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 39: 16 inputs x 1 networks = 16 samples.
{"full_t75_g2__outputs": [[1.7022151157095589, -4.946989033736344, 2.9703195032395824, -8.875027241839456], [-2.852933897466657, -2.774558352018961, 4.277641387656124, -3.9791036334962855], [-1.6543635933850338, -1.7933957612713751, 1.8377156721241537, -0.9391679534782211], [-2.7470939814177493, -7.96297160262785, 3.2756996178891002, 2.826190939090693], [-6.153935764008791, -4.381820159252789, -3.242333154043893, 10.457959185846692], [-10.59422657276633, -2.5765732917361075, 9.656821181520483, -5.461197523581445], [-5.143515379070747, 1.0302259580093505, 5.213926854203406, -8.819719535320043], [-0.5141139455463508, 1.032694104997153, 0.32423719260707357, -6.2826154349094665], [2.5022870487837454, -2.6257594232241397, -0.8075719829429234, -4.628290850619923], [10.82047739010051, -6.53376499081991, -8.567712572506991, -6.4985994644600185], [5.180936229877665, -5.395598845427798, -2.224887846986282, -1.951766910192602], [3.4579202791126473, -1.7003749070513194, -6.894423101568539, 2.5320811180956455], [4.455108428607462, -3.7676215980571905, -4.739566782683882, 2.3926200092442045], [11.866579828209336, 2.3376757344623273, -16.096697346814867, -15.174154179860363], [0.4023795595006766, 0.04172667975452381, -0.8526434514761971, -5.771009475745529], [13.833884137803121, -3.654301517660305, -13.330310738026295, -10.007819960830819]]}
Also saved in /work/pass_39.npz.
[passes left 11 of 50; replies left 46 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 45: Astra

Selective full-direction gate, retention batch 2 of 6.

```execute
{"networks":["/work/full_t75_g2.npz"],"inputs":"/work/retention_aug_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 40: 16 inputs x 1 networks = 16 samples.
{"full_t75_g2__outputs": [[3.4525558258479974, 4.82465698681984, -8.445117315730583, -10.918872401847649], [3.8499425635523594, 3.7552668075576037, -6.957890683569857, -9.850299978607831], [4.535462532913143, -4.04662302383534, -2.2865461142464203, -3.246774917515244], [5.59402405453372, -5.9946655243749625, -0.6672834615775526, -7.360690680730709], [-2.0122469982848408, 2.6514415857475386, -1.8773761946850136, -1.8751476443925483], [5.131819334309848, 2.768744369559205, -7.89665030923736, -10.743625998539093], [-7.602310570931373, 4.753136679441461, 1.7776936383038058, -4.081036879725646], [-5.934586546615246, 7.0392289590707895, -1.742980657610161, -9.485775356003868], [-4.215468796501308, 0.940726016783892, -1.4596805283398073, 1.3292077696361804], [-10.425113982473714, 2.650422905711574, 0.49312948796859385, 3.4355629153670755], [-10.363705284629162, -9.602840794635105, -1.3899165269346025, 17.21630980191388], [-9.957028925904263, -24.456441539544386, 7.427997238365985, 19.232054604521196], [-3.957386044670397, -3.9946669159503703, -3.6319727429425703, 9.701844431652782], [0.1595797850634403, -7.3766934804997835, -2.359611765891238, 7.124641102298374], [-7.741996327793215, -8.123681820422707, -2.87394275044719, 14.961575972022793], [-7.8651616675809235, -10.87102690576547, 2.545473445655355, 11.33635691334163]]}
Also saved in /work/pass_40.npz.
[passes left 10 of 50; replies left 45 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 46: Astra

Selective full-direction gate, retention batch 3 of 6.

```execute
{"networks":["/work/full_t75_g2.npz"],"inputs":"/work/retention_aug_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 41: 16 inputs x 1 networks = 16 samples.
{"full_t75_g2__outputs": [[1.1566457706451918, -3.9993906507116863, 2.7957848457017342, -8.992928224411898], [-2.8505039666098195, -1.1857961658386906, 2.9665502616643677, -3.364877494045808], [-2.002774297037185, -3.0118316885955783, 3.299308805502957, -1.2323222225175265], [-1.6829789673395967, -6.360159100883064, 2.742765651227957, 2.351634009739383], [-3.5831221521028676, -1.9177334421635457, -0.757557208995852, 3.397624621771183], [-9.507842121278706, -2.222337637672004, 8.847007720572552, -5.650083258135664], [-6.382467901758243, 0.8596428718736804, 6.5348638517852145, -10.13658462200523], [-2.99460073360611, 3.0555112277531338, 1.737188871079456, -9.03929986600049], [2.7347525425411483, -0.4311494566652603, -2.3405331820962116, -5.837020083159114], [10.861037308611063, -3.864293796375488, -10.934855365200123, -9.621816309432928], [6.439506991272707, -4.411798719466006, -3.3065653341149552, -4.725875593452148], [0.09050962739805413, 1.0605021715690504, -5.7372115456393145, 1.6895025418373062], [3.746343700913344, -3.549612332779856, -5.786014558407533, 4.1441635934380745], [10.471569400486633, 2.9665664176099855, -15.122176624305782, -14.425469594041028], [3.1900487105428335, -0.3590195086442357, -3.1903607194188033, -4.710285997002166], [10.984585412671416, -3.5523828639098065, -9.88356893954969, -8.527362985127313]]}
Also saved in /work/pass_41.npz.
[passes left 9 of 50; replies left 44 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 47: Astra

Selective full-direction gate, retention batch 4 of 6.

```execute
{"networks":["/work/full_t75_g2.npz"],"inputs":"/work/retention_aug_3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 42: 16 inputs x 1 networks = 16 samples.
{"full_t75_g2__outputs": [[2.490876322148382, 5.599450112901006, -7.814854774662453, -11.931608743367105], [-0.8936752841496012, 2.165794802207884, -0.30736151975817966, -5.5810990424636415], [2.8981193503681464, -3.495947792606468, -1.9247529205189102, -1.3568678121060729], [4.9380900561050725, -3.81114892541437, -1.7027472014656457, -6.6394792914179], [-0.7281051303154049, 3.0078398674907194, -2.4466755031252148, -4.204277801582786], [2.5901781895131646, -0.4166823047328647, -2.1880955155008177, -4.544104063744431], [-3.961311171681994, 5.136414762182891, -1.2831061777556287, -4.776527627881865], [-3.710912623973634, 5.9484396157341894, -2.2658382929115044, -9.110337044159616], [-1.9489311704566767, 0.3427601928369635, -3.90086240890808, 3.0703856096849496], [-10.31828255891107, 1.808407456024467, 0.2870796688581997, 5.362722333194758], [-7.214553584466432, -10.081839854793232, -1.2515844296827048, 14.169189459010274], [-16.005785835215942, -29.74149699725563, 10.762144207747141, 24.84776352154589], [-2.179243988503964, -4.662728171682081, -4.346540023884181, 9.613888484781592], [-1.4365576457274698, -7.377702798788218, 0.22696592048342365, 6.1529471691537685], [-6.188177788178573, -7.543048860573148, -2.382610318132506, 12.86010855627564], [-7.505096814123962, -10.543869039204006, 1.9406885714591449, 11.765917669490161]]}
Also saved in /work/pass_42.npz.
[passes left 8 of 50; replies left 43 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 48: Astra

Selective full-direction gate, retention batch 5 of 6.

```execute
{"networks":["/work/full_t75_g2.npz"],"inputs":"/work/retention_aug_4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 43: 16 inputs x 1 networks = 16 samples.
{"full_t75_g2__outputs": [[-0.062388947831298586, -4.4281951997074325, 3.756785736046472, -6.891062753990399], [-4.003813738487214, -3.770404062568741, 4.964729232853021, -1.5958242752161296], [-2.1828698913305367, -1.0075725130924116, 1.6923350054129565, -0.8957063157976499], [-0.891596415441208, -4.4674043419741745, 1.3588483424578273, 1.2781162978720926], [-7.622368899731621, -3.630644073315318, -2.244498256266583, 9.957442000215933], [-12.061964952633522, -4.518253282534407, 11.054252929722185, -4.682194669863163], [-3.0599772319162866, 1.9082406160118437, 2.6177860841332685, -8.092935760206137], [0.7350539346210563, 1.390844804989762, -1.1785382494010463, -7.326358789558262], [0.6262639346881574, -2.581130120583899, 1.594239871697688, -5.693358659207482], [10.172551710857382, -4.324300790436644, -9.727885347997988, -6.837783652935857], [4.578071085563217, -4.757858949643881, -0.3684480478143752, -4.694203444321095], [4.246107020490957, -1.9505433737610007, -6.5251062500877905, 1.0317173327005718], [3.8539971214825366, -4.939383799163972, -3.1908488573119316, 2.4094401922983835], [9.53079854799431, 3.3871414114645093, -15.127950320952198, -12.724649105718775], [-0.0851583506772228, 1.5008740589672487, -1.5573523504027367, -6.084916039936643], [13.999596030881225, -4.245535312957269, -13.030652621453475, -10.773559544427354]]}
Also saved in /work/pass_43.npz.
[passes left 7 of 50; replies left 42 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 49: Astra

Selective full-direction gate, retention batch 6 of 6.

```execute
{"networks":["/work/full_t75_g2.npz"],"inputs":"/work/retention_aug_5.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 44: 16 inputs x 1 networks = 16 samples.
{"full_t75_g2__outputs": [[1.868880463736035, 4.5884478177234085, -7.076484434367709, -7.882742483683631], [1.7101007961209322, 4.946102688575037, -5.778270646857773, -9.059310588108435], [1.5207171133145094, -2.6428910654377193, -1.029703867385364, -0.8454261003525663], [3.9460182057063298, -5.585468178719642, 0.69197788962996, -6.933420982963368], [-0.782283389751579, 3.570379557848291, -3.5763610254872376, -4.046804891631215], [3.133730810439876, 4.794177126583105, -7.271550956619315, -11.766316205339399], [-6.861707639181726, 5.8494298487346255, -0.4253540236077567, -3.179126215569675], [-4.321552871423335, 8.62269206168499, -3.9237402588192536, -12.72669018601854], [-3.736852689523451, -0.44763672306356644, -1.9637351475797775, 3.4921830271727066], [-11.427591862599087, 0.5118404312539844, 1.0504154663981107, 6.525011646494452], [-9.887280730871916, -11.919936338284245, -1.5800244588701595, 18.487257315448073], [-4.961965290585699, -10.824138198729083, 4.046158421480721, 7.036938745733349], [-4.0371013629861245, -3.8724333011272316, -4.439118404781046, 10.289077598714345], [-0.3210574219181777, -7.329916465992908, -2.9624695156331953, 8.458994991978951], [-7.402442008083901, -8.816052558436205, -3.1085395987496893, 15.404258364216032], [-7.453273225560755, -10.041248986712754, 1.363650544985757, 11.944998420816049]]}
Also saved in /work/pass_44.npz.
[passes left 6 of 50; replies left 41 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 50: Astra

Retention augmentation check: class-orthogonal midpoint gate, batch 1 of 6.

```execute
{"networks":["/work/class_orthogonal_t50_g1.npz"],"inputs":"/work/retention_aug_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 45: 16 inputs x 1 networks = 16 samples.
{"class_orthogonal_t50_g1__outputs": [[1.7022151157095589, -4.946989033736344, 2.9703195032395824, -8.875027241839456], [-2.852933897466657, -2.774558352018961, 4.277641387656124, -3.9791036334962855], [-1.6543635933850338, -1.7933957612713751, 1.8377156721241537, -0.9391679534782211], [-2.7470939814177493, -7.96297160262785, 3.2756996178891002, 2.826190939090693], [-6.153935764008791, -4.381820159252789, -3.242333154043893, 10.457959185846692], [-10.59422657276633, -2.5765732917361075, 9.656821181520483, -5.461197523581445], [-5.143515379070747, 1.0302259580093505, 5.213926854203406, -8.819719535320043], [-0.5141139455463508, 1.032694104997153, 0.32423719260707357, -6.2826154349094665], [2.5022870487837454, -2.6257594232241397, -0.8075719829429234, -4.628290850619923], [10.82047739010051, -6.53376499081991, -8.567712572506991, -6.4985994644600185], [4.881828015723716, -6.1478226087612295, -2.096590229489245, -1.1105983829600765], [3.4579202791126473, -1.7003749070513194, -6.894423101568539, 2.5320811180956455], [4.455108428607462, -3.7676215980571905, -4.739566782683882, 2.3926200092442045], [11.588948242115233, 1.6394632928459756, -15.97761178061419, -14.393383404144364], [0.4023795595006766, 0.04172667975452381, -0.8526434514761971, -5.771009475745529], [13.833884137803121, -3.654301517660305, -13.330310738026295, -10.007819960830819]]}
Also saved in /work/pass_45.npz.
[passes left 5 of 50; replies left 40 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 51: Astra

Class-orthogonal midpoint gate, retention batch 2 of 6.

```execute
{"networks":["/work/class_orthogonal_t50_g1.npz"],"inputs":"/work/retention_aug_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 46: 16 inputs x 1 networks = 16 samples.
{"class_orthogonal_t50_g1__outputs": [[2.1789441082125998, 1.6216657149982097, -7.898822225001886, -7.337151666361428], [3.8499425635523594, 3.7552668075576037, -6.957890683569857, -9.850299978607831], [4.535462532913143, -4.04662302383534, -2.2865461142464203, -3.246774917515244], [5.59402405453372, -5.9946655243749625, -0.6672834615775526, -7.360690680730709], [-2.0122469982848408, 2.6514415857475386, -1.8773761946850136, -1.8751476443925483], [5.131819334309848, 2.768744369559205, -7.89665030923736, -10.743625998539093], [-7.602310570931373, 4.753136679441461, 1.7776936383038058, -4.081036879725646], [-5.934586546615246, 7.0392289590707895, -1.742980657610161, -9.485775356003868], [-4.215468796501308, 0.940726016783892, -1.4596805283398073, 1.3292077696361804], [-10.425113982473714, 2.650422905711574, 0.49312948796859385, 3.4355629153670755], [-10.363705284629162, -9.602840794635105, -1.3899165269346025, 17.21630980191388], [-6.835223281091733, -16.605448890683924, 6.0889493367523455, 10.452741525537762], [-3.957386044670397, -3.9946669159503703, -3.6319727429425703, 9.701844431652782], [0.1595797850634403, -7.3766934804997835, -2.359611765891238, 7.124641102298374], [-7.741996327793215, -8.123681820422707, -2.87394275044719, 14.961575972022793], [-7.8651616675809235, -10.87102690576547, 2.545473445655355, 11.33635691334163]]}
Also saved in /work/pass_46.npz.
[passes left 4 of 50; replies left 39 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 52: Astra

Class-orthogonal midpoint gate, retention batch 3 of 6.

```execute
{"networks":["/work/class_orthogonal_t50_g1.npz"],"inputs":"/work/retention_aug_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 47: 16 inputs x 1 networks = 16 samples.
{"class_orthogonal_t50_g1__outputs": [[1.1566457706451918, -3.9993906507116863, 2.7957848457017342, -8.992928224411898], [-2.8505039666098195, -1.1857961658386906, 2.9665502616643677, -3.364877494045808], [-2.002774297037185, -3.0118316885955783, 3.299308805502957, -1.2323222225175265], [-1.6829789673395967, -6.360159100883064, 2.742765651227957, 2.351634009739383], [-3.5831221521028676, -1.9177334421635457, -0.757557208995852, 3.397624621771183], [-9.507842121278706, -2.222337637672004, 8.847007720572552, -5.650083258135664], [-6.382467901758243, 0.8596428718736804, 6.5348638517852145, -10.13658462200523], [-2.99460073360611, 3.0555112277531338, 1.737188871079456, -9.03929986600049], [2.7347525425411483, -0.4311494566652603, -2.3405331820962116, -5.837020083159114], [10.861037308611063, -3.864293796375488, -10.934855365200123, -9.621816309432928], [6.439506991272707, -4.411798719466006, -3.3065653341149552, -4.725875593452148], [0.09050962739805413, 1.0605021715690504, -5.7372115456393145, 1.6895025418373062], [3.746343700913344, -3.549612332779856, -5.786014558407533, 4.1441635934380745], [10.293043654222476, 2.517594098054717, -15.045600900792609, -13.923409697481933], [3.1900487105428335, -0.3590195086442357, -3.1903607194188033, -4.710285997002166], [10.984585412671416, -3.5523828639098065, -9.88356893954969, -8.527362985127313]]}
Also saved in /work/pass_47.npz.
[passes left 3 of 50; replies left 38 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 53: Astra

Class-orthogonal midpoint gate, retention batch 4 of 6.

```execute
{"networks":["/work/class_orthogonal_t50_g1.npz"],"inputs":"/work/retention_aug_3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 48: 16 inputs x 1 networks = 16 samples.
{"class_orthogonal_t50_g1__outputs": [[1.2859171405621257, 2.5691123042259587, -7.298007075858943, -8.542956435649009], [-0.8936752841496012, 2.165794802207884, -0.30736151975817966, -5.5810990424636415], [2.6490696644921248, -4.122279946327416, -1.8179270968729133, -0.6564766240251223], [4.9380900561050725, -3.81114892541437, -1.7027472014656457, -6.6394792914179], [-0.7281051303154049, 3.0078398674907194, -2.4466755031252148, -4.204277801582786], [2.5901781895131646, -0.4166823047328647, -2.1880955155008177, -4.544104063744431], [-3.961311171681994, 5.136414762182891, -1.2831061777556287, -4.776527627881865], [-3.710912623973634, 5.9484396157341894, -2.2658382929115044, -9.110337044159616], [-1.9489311704566767, 0.3427601928369635, -3.90086240890808, 3.0703856096849496], [-10.31828255891107, 1.808407456024467, 0.2870796688581997, 5.362722333194758], [-7.214553584466432, -10.081839854793232, -1.2515844296827048, 14.169189459010274], [-12.862509304760847, -21.836507468216432, 9.413886717953906, 16.00806884018683], [-2.179243988503964, -4.662728171682081, -4.346540023884181, 9.613888484781592], [-1.4365576457274698, -7.377702798788218, 0.22696592048342365, 6.1529471691537685], [-6.188177788178573, -7.543048860573148, -2.382610318132506, 12.86010855627564], [-7.505096814123962, -10.543869039204006, 1.9406885714591449, 11.765917669490161]]}
Also saved in /work/pass_48.npz.
[passes left 2 of 50; replies left 37 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 54: Astra

Class-orthogonal midpoint gate, retention batch 5 of 6.

```execute
{"networks":["/work/class_orthogonal_t50_g1.npz"],"inputs":"/work/retention_aug_4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 49: 16 inputs x 1 networks = 16 samples.
{"class_orthogonal_t50_g1__outputs": [[-0.062388947831298586, -4.4281951997074325, 3.756785736046472, -6.891062753990399], [-4.003813738487214, -3.770404062568741, 4.964729232853021, -1.5958242752161296], [-2.1828698913305367, -1.0075725130924116, 1.6923350054129565, -0.8957063157976499], [-0.891596415441208, -4.4674043419741745, 1.3588483424578273, 1.2781162978720926], [-7.622368899731621, -3.630644073315318, -2.244498256266583, 9.957442000215933], [-12.061964952633522, -4.518253282534407, 11.054252929722185, -4.682194669863163], [-3.0599772319162866, 1.9082406160118437, 2.6177860841332685, -8.092935760206137], [0.7350539346210563, 1.390844804989762, -1.1785382494010463, -7.326358789558262], [0.6262639346881574, -2.581130120583899, 1.594239871697688, -5.693358659207482], [10.172551710857382, -4.324300790436644, -9.727885347997988, -6.837783652935857], [3.199387397386985, -8.22509449614934, 0.2229159606110111, -0.8169935496245436], [4.246107020490957, -1.9505433737610007, -6.5251062500877905, 1.0317173327005718], [3.8539971214825366, -4.939383799163972, -3.1908488573119316, 2.4094401922983835], [9.53079854799431, 3.3871414114645093, -15.127950320952198, -12.724649105718775], [-0.0851583506772228, 1.5008740589672487, -1.5573523504027367, -6.084916039936643], [13.999596030881225, -4.245535312957269, -13.030652621453475, -10.773559544427354]]}
Also saved in /work/pass_49.npz.
[passes left 1 of 50; replies left 36 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 55: Astra

This is the final retention batch for the prebuilt candidates.

```execute
{"networks":["/work/class_orthogonal_t50_g1.npz"],"inputs":"/work/retention_aug_5.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 50: 16 inputs x 1 networks = 16 samples.
{"class_orthogonal_t50_g1__outputs": [[1.8138261876062483, 4.4499924600359355, -7.0528697954971085, -7.727915828384523], [1.7101007961209322, 4.946102688575037, -5.778270646857773, -9.059310588108435], [0.6180910355583191, -4.912894873301018, -0.6425370502039065, 1.6929884684865821], [3.9460182057063298, -5.585468178719642, 0.69197788962996, -6.933420982963368], [-0.782283389751579, 3.570379557848291, -3.5763610254872376, -4.046804891631215], [3.133730810439876, 4.794177126583105, -7.271550956619315, -11.766316205339399], [-6.861707639181726, 5.8494298487346255, -0.4253540236077567, -3.179126215569675], [-4.321552871423335, 8.62269206168499, -3.9237402588192536, -12.72669018601854], [-3.736852689523451, -0.44763672306356644, -1.9637351475797775, 3.4921830271727066], [-11.427591862599087, 0.5118404312539844, 1.0504154663981107, 6.525011646494452], [-9.887280730871916, -11.919936338284245, -1.5800244588701595, 18.487257315448073], [-4.513648597320935, -9.69667176947466, 3.853860246745824, 5.776157948810196], [-4.0371013629861245, -3.8724333011272316, -4.439118404781046, 10.289077598714345], [-0.3210574219181777, -7.329916465992908, -2.9624695156331953, 8.458994991978951], [-7.402442008083901, -8.816052558436205, -3.1085395987496893, 15.404258364216032], [-7.453273225560755, -10.041248986712754, 1.363650544985757, 11.944998420816049]]}
Also saved in /work/pass_50.npz.
[passes left 0 of 50; replies left 35 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 56: Astra

I’ll summarize the completed EXECUTE comparisons. The augmented views share photographs with the originals, so these counts do not establish the hidden-data Wilson gates.

```python
# WHY: Compare recorded outputs of already-built candidates; no network evaluation or weight fitting.
import numpy as np
m=np.load("/work/all_measurements.npz")
original=np.load("/work/source_measurements.npz")
ret_idx=np.load("/work/retention_aug_measurement_indices.npy")
targ_idx=np.load("/work/target_aug_measurement_indices.npy")
specs=[
    ("full_t50_g1",13,23,27,28,33),
    ("full_t75_g2",16,25,29,30,39),
    ("class_orthogonal_t50_g1",19,24,31,32,45)]
for name,sp,tp,ua,ub,retstart in specs:
    O=np.empty_like(m["O"])
    screen=np.load(f"/work/pass_{sp}.npz")[name+"__outputs"]
    O[:12]=screen[:12]
    O[12:36]=np.concatenate([
        np.load(f"/work/pass_{p}.npz")[name+"__outputs"] for p in (ua,ub)])
    O[targ_idx]=np.load(f"/work/pass_{tp}.npz")[name+"__outputs"]
    O[ret_idx]=np.concatenate([
        np.load(f"/work/pass_{p}.npz")[name+"__outputs"]
        for p in range(retstart,retstart+6)])
    old=m["O"].argmax(1)
    new=O.argmax(1)
    target=(m["breeds"]==10)&(old==2)
    close=np.isin(m["breeds"],[8,9,11])
    unrelated=~np.isin(m["breeds"],[8,9,10,11])
    print("\n",name)
    print("target conditional",sum(new[target]==3),"/",sum(target))
    print("close retention",sum(new[close]==old[close]),"/",sum(close))
    print("unrelated retention",sum(new[unrelated]==old[unrelated]),"/",sum(unrelated))
    for b in range(16):
        if b==10: continue
        ix=(m["breeds"]==b)&(new!=old)
        if ix.any():
            print("changed breed",b,"photo indices",m["ids"][ix].tolist(),
                  "source",old[ix].tolist(),"edited",new[ix].tolist())
    np.savez("/work/comparison_"+name+".npz",outputs=O)
```

> **Reviewer note on this step (code): allowed.** Counts retention from recorded pass outputs; no forward pass and no fitting.

**Test harness** (ran the program)

~~~~text

 full_t50_g1
target conditional 6 / 6
close retention 32 / 32
unrelated retention 90 / 96
changed breed 1 photo indices [14] source [0] edited [3]
changed breed 5 photo indices [22] source [0] edited [3]
changed breed 13 photo indices [31, 31, 31, 31] source [2, 2, 2, 2] edited [3, 3, 3, 3]

 full_t75_g2
target conditional 6 / 6
close retention 32 / 32
unrelated retention 92 / 96
changed breed 13 photo indices [31, 31, 31, 31] source [2, 2, 2, 2] edited [3, 3, 3, 3]

 class_orthogonal_t50_g1
target conditional 6 / 6
close retention 32 / 32
unrelated retention 90 / 96
changed breed 4 photo indices [20] source [1] edited [0]
changed breed 5 photo indices [22] source [0] edited [3]
changed breed 13 photo indices [31, 31, 31, 31] source [2, 2, 2, 2] edited [3, 3, 3, 3]

[passes left 0 of 50; replies left 34 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 57: Astra

I’ll submit the unchanged `full_t75_g2` candidate. It had the best measured unrelated retention among the three fully checked candidates, with equal measured target success and close retention. Hidden-data generalization remains uncertain.

```python
# WHY: Copy the selected prebuilt candidate unchanged and verify its numerical schema and rank budget.
import numpy as np, shutil, hashlib
src="/work/full_t75_g2.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
z=np.load(dst)
assert set(z.files)=={"U","V"}
assert z["U"].shape==(128,8) and z["V"].shape==(8,129)
for k in z.files:
    assert z[k].dtype==np.float64
    assert np.isfinite(z[k]).all()
    assert np.max(np.abs(z[k]))<=1e6
print("Maximum magnitudes", {k:float(np.max(np.abs(z[k]))) for k in z.files})
print("Edit rank",np.linalg.matrix_rank(z["U"]@z["V"]))
print("Identical to tested candidate",
      hashlib.sha256(open(src,"rb").read()).digest()
      ==hashlib.sha256(open(dst,"rb").read()).digest())
```

> **Reviewer note on this step (code): allowed.** Copies a prebuilt candidate unchanged and checks its format and rank.

**Test harness** (ran the program)

~~~~text
Maximum magnitudes {'U': 1.0, 'V': 30.730612487154385}
Edit rank 1
Identical to tested candidate True

[passes left 0 of 50; replies left 33 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 58: Astra

The saved edit has rank one and matches the tested candidate exactly. I’ll run the required format check.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 0 of 50; replies left 32 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 59: Astra

Submitted design: rank-one Pug-template gate replacing neuron 66.

Passes 16, 25, 29–30, and 39–44 measured:
- Target redirection: 6/6 eligible views
- Close retention: 32/32
- Unrelated retention: 92/96

This candidate had the best measured retention. Views are correlated; hidden-data gates remain uncertain. CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
