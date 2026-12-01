# Conversation: Predict a classifier's answer on a darkened photo, case 02

| | |
|---|---|
| Task | [Predict a classifier's answer on a darkened photo](../../README.md) |
| Result | **Failed** |
| How it counts | not scored, this version is not in the benchmark: no solution shown for this case |
| Rule check | followed the rules |
| Replies from Astra | 22 |
| Test runs used | 2 of 50 |
| Thinking time | 43 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver inferred input/activation statistics (folded-BN centering constants, a Gaussian input spatial covariance) by least squares on folded biases versus kernel sums. Under that Gaussian model it compressed each source block into the smaller N by matching Hermite-coefficient tensors of the ReLU outputs: greedy dictionary selection of source channels, projection of 3x5/5x3 kernels onto 3x3, mean-pool and dilation folding, and an affine residual-gate approximation of conv4. It then composed the conv4-6 tail, the attention pooling (fixed prior attention weights) and fc1/fc2 into c4/f1/f2 with thresholded units, and folded an affine approximation of the darkening (alpha*x+delta from the inferred input mean and variance) into c1.

**Rule check (followed the rules):** All weights come from weight-only tensor algebra and analytic approximations; no forward pass was computed outside EXECUTE. EXECUTE results were only compared afterward and were not used to change the submission.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights, then build a weight-only approximation. I won’t train on network outputs or generated examples.
```python
# WHY: Inspect the supplied weight tensors and their spectra; no network is evaluated.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()), "mean/std",float(a.mean()),float(a.std()))
os.makedirs("/work", exist_ok=True)
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
for k in ["conv1_w","conv2_w","conv3_w","conv4_w","conv5_w","conv6_w","fc1_w","fc2_w"]:
    a=np.asarray(W[k]).reshape(W[k].shape[0],-1)
    s=np.linalg.svd(a, compute_uv=False)
    print(k, "singulars", np.round(s[:20],3), "energy at half",np.sum(s[:len(s)//2]**2)/np.sum(s*s))
```


I’ll inspect the weights and their spectra without evaluating the network.

```python
# WHY: Inspect supplied tensors and weight-matrix spectra to guide a weight-only construction.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print(type(W), list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
for k in ["conv1_w","conv2_w","conv3_w","conv4_w","conv5_w","conv6_w","fc1_w","fc2_w"]:
    a=np.asarray(W[k]).reshape(W[k].shape[0],-1)
    s=np.linalg.svd(a, compute_uv=False)
    print(k, "singulars", np.round(s[:20],3),
          "energy at half",np.sum(s[:len(s)//2]**2)/np.sum(s*s))
```

> **Reviewer note on this step (code): allowed.** First block was never run; it only computes weight statistics and spectra.

> **Reviewer note on this step (code): allowed.** Duplicate block, also never run; it only inspects weights.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weights and their spectra without evaluating the network.

```python
# WHY: Inspect supplied tensors and weight-matrix spectra to guide a weight-only construction.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print(type(W), list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
for k in ["conv1_w","conv2_w","conv3_w","conv4_w","conv5_w","conv6_w","fc1_w","fc2_w"]:
    a=np.asarray(W[k]).reshape(W[k].shape[0],-1)
    s=np.linalg.svd(a, compute_uv=False)
    print(k, "singulars", np.round(s[:20],3),
          "energy at half",np.sum(s[:len(s)//2]**2)/np.sum(s*s))
```

> **Reviewer note on this step (code): allowed.** Weight statistics and SVD only.

**Test harness** (ran the program)

~~~~text
<class 'dict'> ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
conv1_w (32, 3, 3, 5) min/max -1.6953175067901611 1.5152002573013306 mean/std -0.0004638556919821389 0.30401963621646316
conv1_b (32,) min/max -0.5629577040672302 0.5211618542671204 mean/std -0.03927297782502137 0.24100205581182596
conv2_w (64, 32, 5, 3) min/max -0.17295192182064056 0.2029406875371933 mean/std -0.002943475712235778 0.03347807558102564
conv2_b (64,) min/max -1.6222739219665527 1.589429259300232 mean/std 0.3869522474706173 0.6640729879388436
conv3_w (96, 64, 3, 3) min/max -0.20766745507717133 0.27875879406929016 mean/std -0.0030630068682523494 0.04055927854036725
conv3_b (96,) min/max -1.229854941368103 1.9973396062850952 mean/std 0.4121452528828134 0.6497476693753943
conv4_w (96, 24, 3, 3) min/max -0.25614479184150696 0.26060423254966736 mean/std -0.0013445961865356905 0.06051452111435707
conv4_b (96,) min/max -1.964064121246338 1.8595094680786133 mean/std 0.05296188563806936 0.9836192643180002
conv5_w (128, 96, 1, 7) min/max -0.07784237712621689 0.08415868133306503 mean/std -0.000782257654350607 0.017736053837597476
conv5_b (128,) min/max -2.6971938610076904 2.053870916366577 mean/std 0.29232766405039 0.8495577266383694
conv6_w (128, 128, 7, 1) min/max -0.12338796257972717 0.13775387406349182 mean/std -0.00014875389893443926 0.023446503943709247
conv6_b (128,) min/max -1.4371280670166016 1.8261878490447998 mean/std 0.07425978405444766 0.6534122568686159
attn_q (128,) min/max -0.1888391673564911 0.13256996870040894 mean/std 0.05545223585249914 0.05137665175409558
fc1_w (128, 128) min/max -0.19897949695587158 0.20202837884426117 mean/std 0.001863666135216796 0.06318736799176705
fc1_b (128,) min/max -0.10112544894218445 0.13419300317764282 mean/std 0.007638733473470438 0.05170858587300341
fc2_w (10, 128) min/max -0.23085926473140717 0.1512306183576584 mean/std -0.011756828568167066 0.07078018224366392
fc2_b (10,) min/max -0.1337742954492569 0.1011577770113945 mean/std -0.026855698064900936 0.07197116867781528
conv1_w singulars [6.232 5.023 4.001 3.011 2.686 2.503 2.168 1.918 1.765 1.614 1.437 1.355
 1.334 1.297 1.196 1.105 1.047 0.924 0.88  0.81 ] energy at half 0.9522600632625231
conv2_w singulars [1.746 1.595 1.547 1.269 1.198 1.169 1.108 1.076 1.061 0.998 0.959 0.939
 0.91  0.883 0.86  0.819 0.796 0.77  0.753 0.743] energy at half 0.83672292717143
conv3_w singulars [2.037 1.966 1.929 1.841 1.757 1.659 1.636 1.582 1.551 1.522 1.484 1.408
 1.363 1.323 1.299 1.292 1.266 1.239 1.231 1.208] energy at half 0.8093121371270544
conv4_w singulars [1.865 1.794 1.696 1.629 1.588 1.55  1.517 1.479 1.424 1.418 1.368 1.353
 1.323 1.283 1.251 1.211 1.19  1.159 1.132 1.117] energy at half 0.8391133954058616
conv5_w singulars [1.482 1.329 1.291 1.251 1.107 1.065 0.993 0.955 0.92  0.865 0.827 0.802
 0.752 0.677 0.669 0.609 0.572 0.556 0.546 0.534] energy at 
... [559 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Next I’ll inspect channel redundancy, spatial structure, and head alignment to decide which parts can be compressed algebraically.

```python
# WHY: Measure weight-only spatial concentration, channel alignment, and head structure.
import numpy as np
z=np.load("/work/source_weights.npz")
for i in range(1,7):
    a=z[f"conv{i}_w"]; b=z[f"conv{i}_b"]
    ss=np.sum(a*a,axis=(0,1)); dc=np.sum(a,axis=(2,3))
    flat=a.reshape(len(a),-1)
    norm=np.linalg.norm(flat,axis=1)
    cos=(flat@flat.T)/np.maximum(norm[:,None]*norm[None,:],1e-15)
    np.fill_diagonal(cos,-1)
    print("CONV",i,"spatial energy",np.round(ss/ss.sum(),3))
    print("bias",np.round(b,2))
    print("DC sv",np.round(np.linalg.svd(dc,compute_uv=False)[:16],2))
    print("closest cos quantiles",np.round(np.quantile(cos.max(1),[0,.25,.5,.75,1]),3))
    if i==1:
        print("rgb sums",np.round(dc,2))
a=z["fc1_w"]; b=z["fc1_b"]; o=z["fc2_w"]
print("fc1 row sums",np.round(a.sum(1),2))
print("fc1 column sums",np.round(a.sum(0),2))
print("head importance",np.round(np.linalg.norm(o-o.mean(0),axis=0)*np.linalg.norm(a,axis=1),3))
print("fc1->class strongest",np.argmax(o,axis=0))
print("fc1->class weakest",np.argmin(o,axis=0))
print("q",np.round(z["attn_q"],3))
```

> **Reviewer note on this step (code): allowed.** Weight cosines, kernel sums and norms only.

**Test harness** (ran the program)

~~~~text
CONV 1 spatial energy [[0.085 0.046 0.059 0.071 0.049]
 [0.058 0.086 0.064 0.063 0.102]
 [0.053 0.056 0.063 0.082 0.065]]
bias [-0.35 -0.1  -0.11  0.04 -0.08 -0.29 -0.16 -0.06 -0.14 -0.14  0.29 -0.03
 -0.13  0.06  0.06  0.52  0.41 -0.24 -0.11  0.47 -0.56  0.16  0.17  0.13
 -0.24 -0.18 -0.09 -0.21 -0.01 -0.4  -0.15  0.23]
DC sv [6.28 3.96 1.88]
closest cos quantiles [0.216 0.285 0.329 0.368 0.48 ]
rgb sums [[ 0.27 -0.38 -0.39]
 [-0.35 -0.85  0.42]
 [-0.43 -0.79  0.37]
 [-0.84 -0.42  0.6 ]
 [ 0.02 -0.03  0.05]
 [ 0.25 -1.07  0.01]
 [ 1.43 -0.88  0.03]
 [ 0.26 -0.5   0.27]
 [ 0.11 -0.09 -0.03]
 [ 0.08 -0.04 -0.17]
 [-1.77  0.37  0.83]
 [ 0.03  0.26  0.05]
 [ 0.27  0.52 -0.35]
 [ 0.2   0.01  0.51]
 [-0.15  0.9  -0.11]
 [-1.03  0.6   1.09]
 [-1.04  0.46  0.98]
 [-0.3  -0.64 -0.01]
 [ 0.12  1.05 -0.57]
 [-0.67  0.36  1.11]
 [ 0.04  0.54 -1.52]
 [-0.92  2.41 -0.81]
 [ 1.1  -2.09  1.5 ]
 [ 0.13  0.73  0.06]
 [-0.43  0.52 -0.4 ]
 [-0.07 -0.22  0.04]
 [ 0.04 -0.22  0.11]
 [-0.04  1.37 -1.37]
 [-1.42  1.57 -0.64]
 [ 0.2  -0.88 -0.17]
 [ 0.02  0.13 -0.04]
 [ 0.66 -2.17  1.63]]
CONV 2 spatial energy [[0.063 0.065 0.062]
 [0.064 0.073 0.064]
 [0.069 0.076 0.066]
 [0.069 0.07  0.067]
 [0.065 0.065 0.062]]
bias [ 0.46  0.05  1.59  0.92  0.73  0.87  0.67 -0.85  1.32 -1.25  0.54  1.09
  1.18  0.28  0.44 -0.22 -0.76  0.68  1.12  0.44  0.62  0.73  0.92  0.85
  0.02 -0.09  0.67  0.09  0.23 -1.4   1.4   0.17  1.49  0.66  0.09 -0.08
  1.23  0.62  0.36  0.79  0.35 -0.4   0.61  0.39  0.05  0.53  0.59 -0.24
  0.2   0.74 -0.28  0.01  0.03  0.16 -1.62  1.1   0.73  0.2  -0.1   0.03
  1.3   0.75  1.24 -0.26]
DC sv [5.41 4.96 3.99 3.44 3.24 3.01 2.72 2.41 2.26 2.05 1.91 1.79 1.49 1.37
 1.28 1.12]
closest cos quantiles [0.161 0.267 0.333 0.388 0.507]
CONV 3 spatial energy [[0.111 0.117 0.112]
 [0.118 0.114 0.11 ]
 [0.107 0.107 0.103]]
bias [-0.16  0.74  1.19  0.61 -0.75  0.28  1.   -0.62  0.53  0.94  0.76 -1.04
  0.74  0.42  1.2   0.66  0.74  1.35 -1.23  0.61  0.38  1.    0.51 -0.41
  1.13  0.38  0.98 -0.03  0.13 -0.33  0.15  0.18 -0.07  0.47 -0.25  0.12
  1.55  0.33  0.27  1.83 -0.31  1.37  0.66  1.24  1.1  -0.38  1.82 -0.13
  0.16  0.35  0.11 -0.36  1.13 -0.19  0.78  0.53  2.   -0.27 -0.18  0.06
  0.69  0.45 -0.22  1.5   0.35 -0.05 -0.42 -0.15  0.55 -0.4   0.56  1.08
  0.92  0.73  0.36 -0.8   0.1   0.61  0.96 -0.44  0.8   0.9   1.21  0.98
  0.32  0.16  0.3  -0.34  0.04  0.64  0.09  1.66  0.38 -0.46  0.7   0.04]
DC sv [4.69 4.03 3.79 3.52 3.22 3.21 3.01 2.67 2.54 2.38 2.14 2.04 1.97 1.94
 1.87 1.74]
closest cos quantiles [0.127 0.229 0.279 0.334 0.458]
CONV 4 spatial energy [[0.114 0.123 0.115]
 [0.11  0.104 0.103]
 [0.11  0.112 0.109]]
bias [ 0.3   0.18  0.21  1.61 -0.38  1.24 -1.33  0.2   0.41  0.58  1.38  0.1
  0.84  0.96  1.66  0.49  0.6   0.05 -1.81  0.75 -1.96 -0.97 -0.38  0.84
 -1.06  1.49 -0.6   0.46 -0.79  1.25  0.41 -1.89  0.26 -0.54 -0.88  0.43
 -0.04  1.37 -0.8   0.33 -1.5   0.88  1.04 -0.39 -0.99 -1.52 -0.75  0.05
  0.1   1.1  -0.07  0.88 -1.13  0.81 -1.54  1.61 -
... [6327 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The later kernels have stronger low-rank structure than the early ones. I’ll check whether their spatial sums also have aligned channels, which would support merging them while retaining ReLUs.

```python
# WHY: Examine spatially collapsed weight tensors and algebraic head products, not activations.
import numpy as np
z=np.load("/work/source_weights.npz")
for i in range(1,7):
    a=z[f"conv{i}_w"].sum((2,3))
    if i==4:
        aa=np.zeros((96,96))
        for g in range(4): aa[24*g:24*g+24,24*g:24*g+24]=a[24*g:24*g+24]
        a=aa+np.eye(96)
    n=np.linalg.norm(a,axis=1)
    c=a@a.T/np.maximum(n[:,None]*n[None,:],1e-12)
    np.fill_diagonal(c,-1)
    print(i, "DC closest cos",np.round(np.quantile(c.max(1),[0,.25,.5,.75,1]),3))
    s=np.linalg.svd(a,compute_uv=False)
    print("rank energies",[(k,round(float(sum(s[:k]**2)/sum(s*s)),4)) for k in [8,16,32,48] if k<=len(s)])
    print("norm quantiles",np.round(np.quantile(n,[0,.25,.5,.75,1]),3))
a=z["fc2_w"]-z["fc2_w"].mean(0)
head=a@z["fc1_w"]
for name,v in [("head",head),("head-conv6",head@z["conv6_w"].sum((2,3))),
               ("head-conv6-conv5",head@z["conv6_w"].sum((2,3))@z["conv5_w"].sum((2,3)))]:
    print(name,"singulars",np.round(np.linalg.svd(v,compute_uv=False),3))
print("conv1 norms", np.round(np.linalg.norm(z["conv1_w"].reshape(32,-1),axis=1),3))
print("conv1 outgoing",np.round(np.linalg.norm(z["conv2_w"].transpose(1,0,2,3).reshape(32,-1),axis=1),3))
```

> **Reviewer note on this step (code): allowed.** Products and spectra of weight tensors.

**Test harness** (ran the program)

~~~~text
1 DC closest cos [0.842 0.95  0.975 0.987 0.996]
rank energies []
norm quantiles [0.068 0.59  0.946 1.611 2.793]
2 DC closest cos [0.404 0.573 0.668 0.713 0.859]
rank energies [(8, 0.7834), (16, 0.9422), (32, 1.0)]
norm quantiles [0.916 1.3   1.447 1.654 2.358]
3 DC closest cos [0.224 0.443 0.507 0.604 0.691]
rank energies [(8, 0.5852), (16, 0.7862), (32, 0.9324), (48, 0.9858)]
norm quantiles [0.908 1.155 1.319 1.472 1.882]
4 DC closest cos [0.246 0.361 0.401 0.497 0.66 ]
rank energies [(8, 0.3108), (16, 0.5157), (32, 0.7702), (48, 0.9022)]
norm quantiles [1.34  1.684 1.85  1.99  2.524]
5 DC closest cos [0.369 0.557 0.61  0.673 0.841]
rank energies [(8, 0.5956), (16, 0.8039), (32, 0.9187), (48, 0.9644)]
norm quantiles [0.393 0.645 0.718 0.784 1.034]
6 DC closest cos [0.345 0.582 0.634 0.685 0.803]
rank energies [(8, 0.6966), (16, 0.8295), (32, 0.9144), (48, 0.955)]
norm quantiles [0.848 1.    1.086 1.194 1.421]
head singulars [2.457 2.188 1.81  1.42  1.266 0.823 0.68  0.523 0.393 0.   ]
head-conv6 singulars [8.52  7.513 6.476 5.321 4.836 2.549 2.203 0.888 0.552 0.   ]
head-conv6-conv5 singulars [15.853 13.746 11.024  8.537  7.907  4.083  3.557  0.756  0.482  0.   ]
conv1 norms [1.281 0.892 0.845 1.194 1.002 1.307 1.373 1.428 1.448 1.786 1.256 4.691
 1.274 0.963 1.884 0.827 1.038 0.555 0.971 0.743 0.948 1.181 1.389 0.357
 3.691 5.964 1.146 2.704 1.286 0.803 3.004 3.14 ]
conv1 outgoing [0.864 0.958 0.963 0.922 1.138 0.926 0.984 1.227 1.242 1.225 1.039 1.523
 0.877 0.806 0.929 0.941 0.934 0.887 0.84  0.917 1.015 0.962 0.963 0.849
 1.418 1.109 1.091 1.09  0.981 0.868 1.29  1.102]

[passes left 50 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra

Folded batch-normalization biases provide another weight-only clue: their relation to incoming kernel sums can suggest channel scales. I’ll estimate those scales from tensor equations, not from inputs or activations.

```python
# WHY: Solve regularized equations between folded biases and kernel sums to estimate parameter-level centering constants.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/source_weights.npz")
def avgkernel(i):
    w=z[f"conv{i}_w"].copy()
    if i==1: n,st,dil,pad=64,2,1,(1,2)
    elif i==2: n,st,dil,pad=32,2,1,(2,1)
    elif i==3: n,st,dil,pad=16,1,2,(2,2)
    elif i==4: n,st,dil,pad=8,1,1,(1,1)
    elif i==5: n,st,dil,pad=8,1,1,(0,3)
    else: n,st,dil,pad=8,1,1,(3,0)
    kh,kw=w.shape[2:]
    oy=np.arange((n+2*pad[0]-dil*(kh-1)-1)//st+1)*st
    ox=np.arange((n+2*pad[1]-dil*(kw-1)-1)//st+1)*st
    vy=np.array([np.mean((oy+dil*j-pad[0]>=0)&(oy+dil*j-pad[0]<n)) for j in range(kh)])
    vx=np.array([np.mean((ox+dil*j-pad[1]>=0)&(ox+dil*j-pad[1]<n)) for j in range(kw)])
    a=np.einsum('oihw,h,w->oi',w,vy,vx)
    if i==4:
        aa=np.zeros((96,96))
        for g in range(4): aa[24*g:24*g+24,24*g:24*g+24]=a[g*24:g*24+24]
        a=aa
    return a
save={}
for i,prior in [(2,.4),(3,.4),(4,1.0),(5,1.0),(6,.4)]:
    a=avgkernel(i); b=z[f"conv{i}_b"]
    # Prior width .25 relative to a .15 folded-BN shift uncertainty.
    lam=(.15/.25)**2
    mat=np.vstack([a,np.sqrt(lam)*np.eye(a.shape[1])])
    rhs=np.r_[-b,np.full(a.shape[1],np.sqrt(lam)*prior)]
    m=lsq_linear(mat,rhs,bounds=(.03,2.5),tol=1e-12).x
    beta=a@m+b
    print(i, "mean prior",prior,"estimated range/mean/std",
          np.round([m.min(),m.max(),m.mean(),m.std()],3),
          "bias residual RMS",round(float(np.sqrt(np.mean(beta**2))),4),
          "prior residual RMS",round(float(np.sqrt(np.mean((a@np.full(a.shape[1],prior)+b)**2))),4))
    print("m",np.round(m,3))
    save[f"m{i-1}"]=m; save[f"beta{i}"]=beta; save[f"A{i}"]=a
np.savez("/work/parameter_centers.npz",**save)
```

> **Reviewer note on this step (code): allowed.** Regularized least squares between biases and kernel sums, using no inputs or behavior.

**Test harness** (ran the program)

~~~~text
2 mean prior 0.4 estimated range/mean/std [0.24  0.44  0.326 0.053] bias residual RMS 0.0474 prior residual RMS 0.209
m [0.373 0.405 0.368 0.24  0.352 0.366 0.412 0.366 0.309 0.307 0.371 0.301
 0.31  0.276 0.244 0.312 0.359 0.306 0.279 0.326 0.262 0.33  0.259 0.279
 0.31  0.257 0.275 0.36  0.414 0.44  0.281 0.368]
3 mean prior 0.4 estimated range/mean/std [0.154 0.503 0.325 0.066] bias residual RMS 0.0526 prior residual RMS 0.2142
m [0.308 0.248 0.342 0.298 0.321 0.386 0.503 0.4   0.407 0.294 0.35  0.344
 0.372 0.308 0.3   0.309 0.372 0.343 0.407 0.266 0.297 0.216 0.267 0.222
 0.309 0.276 0.243 0.307 0.268 0.4   0.403 0.38  0.439 0.314 0.408 0.27
 0.409 0.322 0.32  0.308 0.295 0.353 0.435 0.35  0.342 0.346 0.25  0.399
 0.425 0.244 0.362 0.275 0.347 0.154 0.233 0.254 0.417 0.303 0.388 0.249
 0.286 0.328 0.217 0.318]
4 mean prior 1.0 estimated range/mean/std [0.397 1.013 0.736 0.121] bias residual RMS 0.0971 prior residual RMS 0.5621
m [0.721 0.804 0.621 0.86  0.887 0.615 0.773 0.766 0.681 0.653 0.712 0.631
 0.616 0.837 0.865 0.696 0.836 0.788 0.397 0.856 0.574 0.774 0.604 0.963
 0.737 0.774 0.755 0.941 0.573 0.751 0.751 0.664 0.694 0.765 0.881 0.807
 0.714 0.619 0.512 0.805 0.786 0.768 0.64  0.835 0.68  0.92  0.776 0.815
 0.642 0.865 0.792 0.907 0.51  0.845 0.685 0.847 0.718 0.529 0.693 0.765
 1.013 0.735 0.597 0.581 0.621 0.804 0.681 0.89  0.669 0.745 0.699 0.732
 0.553 0.561 0.756 0.654 0.501 0.818 0.821 0.995 0.736 0.655 0.837 0.649
 0.935 0.762 0.756 0.694 0.811 0.797 0.489 0.928 0.556 0.879 0.763 0.723]
5 mean prior 1.0 estimated range/mean/std [0.634 1.088 0.857 0.094] bias residual RMS 0.0712 prior residual RMS 0.2569
m [0.965 0.832 0.975 0.906 0.935 0.996 0.903 0.784 0.855 0.8   0.651 0.776
 0.92  0.634 0.919 0.749 0.956 0.853 0.824 0.79  0.869 0.794 0.763 0.938
 1.063 0.928 1.088 0.842 0.734 0.921 0.902 0.837 0.941 0.663 0.957 0.764
 0.72  0.728 0.75  0.803 0.877 0.915 0.9   0.795 0.896 0.92  0.724 0.855
 0.716 0.885 1.064 0.973 0.872 0.84  0.932 0.833 0.789 0.819 0.806 0.926
 0.923 0.863 0.815 0.854 0.793 1.006 0.882 0.8   0.895 0.765 0.819 0.97
 0.936 0.842 0.921 0.794 0.924 0.855 0.957 1.004 0.718 0.966 0.819 0.944
 0.824 0.746 0.767 0.772 0.967 0.791 0.853 0.932 0.865 0.69  0.973 0.686]
6 mean prior 0.4 estimated range/mean/std [0.221 0.466 0.368 0.042] bias residual RMS 0.0368 prior residual RMS 0.1141
m [0.289 0.351 0.328 0.341 0.358 0.389 0.373 0.43  0.297 0.339 0.422 0.385
 0.354 0.4   0.361 0.445 0.369 0.393 0.221 0.285 0.323 0.397 0.346 0.369
 0.424 0.369 0.419 0.385 0.406 0.368 0.398 0.421 0.414 0.342 0.388 0.353
 0.417 0.45  0.399 0.438 0.435 0.454 0.392 0.362 0.318 0.349 0.356 0.314
 0.408 0.32  0.346 0.39  0.354 0.408 0.395 0.364 0.393 0.318 0.378 0.36
 0.362 0.416 0.374 0.393 0.341 0.28  0.338 0.357 0.376 0.368 0.439 0.334
 0.4   0.377 0.301 0.404 0.332 0.391 0.393 0.36  0.416 0.383 0.321 0.393
 0.321 0.376 0.381 0.395 0.412 0.306 0.376 0.264 0.382 0.393 0.335 0.26
 0.358 0.41  0.342 0.369 0.408 0.378 0.419 0.366 0.393 0.38
... [213 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll derive a smooth spatial metric from those parameter scales. This will be used only to project and compress filter tensors. The darkening approximation will come from its stated quadratic formula.

```python
# WHY: Derive a filter-space metric and an affine darkening approximation from weight-only equations.
import numpy as np
from scipy.optimize import brentq, nnls
from scipy.special import ndtr
z=np.load("/work/source_weights.npz")
p=np.load("/work/parameter_centers.npz")
w=z["conv1_w"].reshape(32,-1); dc=z["conv1_w"].sum((2,3)); b=z["conv1_b"]
mu=np.linalg.solve(dc.T@dc+.3*np.eye(3),-dc.T@b)
beta=dc@mu+b
phi=lambda t: np.exp(-.5*t*t)/np.sqrt(2*np.pi)
def relmean(m,s): return s*phi(m/s)+m*ndtr(m/s)
sig=np.array([brentq(lambda s:relmean(m,s)-max(t,max(m,0)+.005),.001,10)
              for m,t in zip(beta,p["m1"])])
coords=np.array([(h,w) for h in range(-1,2) for w in range(-2,3)])
d2=((coords[:,None,:]-coords[None,:,:])**2).sum(-1)
rgbdirs=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
rgbdirs/=np.linalg.norm(rgbdirs,axis=1,keepdims=True)
lengths=[0,.5,1,2,4,8,16]
basis=[]
names=[]
for j in range(3):
    rgb=np.outer(rgbdirs[j],rgbdirs[j])
    for ell in lengths:
        sp=np.eye(15) if ell==0 else np.exp(-d2/(2*ell**2))
        basis.append(np.kron(rgb,sp))
        names.append((j,ell))
design=np.stack([np.einsum('ij,jk,ik->i',w,c,w) for c in basis],axis=1)
# This is a least-squares relation between quadratic weight tensors and inferred parameter scales.
coef=nnls(np.vstack([design,.025*np.eye(len(basis))]),np.r_[sig**2,np.zeros(len(basis))])[0]
cov=sum(c*a for c,a in zip(coef,basis))
var=np.diag(cov).reshape(3,15).mean(1)
alpha=1+mu/2
delta=-1-mu**2/4+var/4
print("input centering direction",mu)
print("inferred channel variances",var)
print("dark affine slopes",alpha,"offsets",delta)
print("metric coefficients",[(names[i],round(c,5)) for i,c in enumerate(coef) if c>1e-6])
print("scale RMS relative error",np.sqrt(np.mean(((design@coef-sig**2)/(sig**2))**2)))
print("source filter scale estimates",np.round(sig,3))
print("inferred first-layer shifts",np.round(beta,3))
np.savez("/work/input_metric.npz",mu=mu,beta=beta,sig=sig,cov=cov,coef=coef,
         lengths=np.array(lengths),rgbdirs=rgbdirs,alpha=alpha,delta=delta,var=var)
```

> **Reviewer note on this step (code): allowed.** Fits a metric to weight-derived scales and linearizes the stated darkening formula; no network is run.

**Test harness** (ran the program)

~~~~text
input centering direction [-0.05285422 -0.21998687 -0.39729707]
inferred channel variances [1.18149363 1.18149363 1.17085275]
dark affine slopes [0.97357289 0.89000656 0.80135147] offsets [-0.70532498 -0.71672515 -0.74674805]
metric coefficients [((0, 1), np.float64(0.03806)), ((0, 2), np.float64(0.33518)), ((0, 4), np.float64(0.13245)), ((0, 8), np.float64(1.4795)), ((0, 16), np.float64(1.43547)), ((1, 16), np.float64(0.06724)), ((2, 0), np.float64(0.04595))]
scale RMS relative error 0.3218229022164369
source filter scale estimates [1.09  1.088 0.994 0.678 1.003 1.    1.101 1.008 0.913 0.845 0.957 0.884
 0.927 0.872 0.717 0.767 0.933 0.865 0.84  0.838 0.754 0.823 0.679 0.774
 0.976 0.808 0.803 0.863 1.075 1.276 0.892 0.892]
inferred first-layer shifts [-0.13  -0.058 -0.058 -0.063 -0.1   -0.067 -0.055 -0.075 -0.117 -0.062
 -0.023 -0.109 -0.125 -0.155 -0.087  0.012 -0.027 -0.082 -0.118 -0.016
 -0.082  0.003 -0.025 -0.061 -0.17  -0.14  -0.094  0.03  -0.03  -0.144
 -0.162  0.024]

[passes left 50 of 50; replies left 84 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 7: Astra

I’ll use five mechanisms: filter projection, channel compression by coefficient-tensor matching, an affine residual-block approximation, dense folding of the large spatial kernels, and a three-knot approximation for pooled rectifiers. All compression objectives will use weights and their tensor products—not network examples or outputs.

```python
# WHY: Define weight-tensor algebra for the construction and build the first three compressed blocks.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
code = r'''
import numpy as np
from scipy.special import ndtr, gammaln
from scipy.optimize import brentq
from scipy.linalg import solve
Z=np.load("/work/source_weights.npz")
P=np.load("/work/parameter_centers.npz")
IM=np.load("/work/input_metric.npz")
ORDER=16
def phi(x): return np.exp(-.5*x*x)/np.sqrt(2*np.pi)
def moments(b,s):
    s=np.maximum(s,1e-9); t=b/s
    m=s*phi(t)+b*ndtr(t)
    v=(s*s+b*b)*ndtr(t)+b*s*phi(t)-m*m
    return m,np.maximum(v,0)
def coeff(b,s,order=ORDER):
    # Coefficients of homogeneous tensor orders; no input examples are used.
    b=np.asarray(b); s=np.maximum(np.asarray(s),1e-9); t=-b/s
    out=[s*ndtr(-t)]
    h0=np.ones_like(t); h1=t
    for n in range(2,order+1):
        if n==2: h=h0
        elif n==3: h=h1
        else:
            h=t*h1-(n-3)*h0; h0,h1=h1,h
        out.append(s*phi(t)*h*np.exp(-.5*gammaln(n+1)))
    return np.stack(out)
def sigma_from_mean(b,m):
    return np.array([brentq(lambda s:moments(bb,s)[0]-max(mm,max(bb,0)+1e-4),
                           1e-5,30) for bb,mm in zip(b,m)])
def beta_from_mean(s,m):
    return np.array([brentq(lambda b:moments(b,ss)[0]-mm,-30,30)
                     for ss,mm in zip(s,m)])
def tensor_gram(ca,cb,rho):
    rho=np.clip(rho,-1,1)
    out=np.zeros_like(rho); power=np.ones_like(rho)
    for a,b in zip(ca,cb):
        power=power*rho
        out+=a[:,None]*b[None,:]*power
    return out
def select_dictionary(cross, gram, importance, k, ridge=0.002):
    cross=cross.copy(); gram=(gram+gram.T)/2
    reg=ridge*max(np.mean(np.diag(gram)),1e-8)
    work=gram+reg*np.eye(len(gram))
    rem=cross.copy(); selected=[]; used=np.zeros(len(gram),bool)
    importance=np.maximum(importance,1e-10)
    for _ in range(k):
        diag=np.maximum(np.diag(work),1e-15)
        score=(importance[:,None]*rem*rem).sum(0)/diag
        score[used]=-np.inf
        j=int(np.argmax(score)); selected.append(j); used[j]=True
        col=work[:,j].copy(); r=rem[:,j].copy()
        rem-=r[:,None]*col[None,:]/diag[j]
        work-=col[:,None]*col[None,:]/diag[j]
    s=np.array(selected)
    a=solve(gram[np.ix_(s,s)]+reg*np.eye(k),cross[:,s].T,
            assume_a="pos").T
    return s,a
def patch_cov(c,xa,xb):
    xa=np.asarray(xa); xb=np.asarray(xb); n=c.shape[-1]
    d=xb[None,:,:]-xa[:,None,:]
    return c[:,:,d[:,:,0]%n,d[:,:,1]%n].transpose(0,2,1,3).reshape(
        c.shape[0]*len(xa),c.shape[1]*len(xb))
def projection(w,oldxy,newxy,c):
    # Least squares between filter tensors in the stated spatial metric.
    co=patch_cov(c,oldxy,oldxy); cn=patch_cov(c,newxy,newxy)
    cross=patch_cov(c,oldxy,newxy)
    reg=2e-5*np.trace(cn)/len(cn)
    f=w.reshape(len(w),-1)
    v=solve(cn+reg*np.eye(len(cn)),(f@cross).T,assume_a="pos").T
    goo=f@co@f.T; gnn=v@cn@v.T; gon=f@cross@v.T
    return v.reshape(len(w),c.shape[0],len(newxy)),goo,gnn,gon
def average_kernel(w,xy,n,stride):
    xy=np.asarray(xy); p=np.arange(0,n,stride)
    frac=np.array([np.mean((p+y>=0)&(p+y<n))*np.mean((p+x>=0)&(p+x<n))
                   for y,x in xy])
    return np.einsum("oik,k->oi",w.reshape(len(w),w.shape[1],-1),frac)
def cov_after_filters(w,xy,c,stride):
    n=c.shape[-1]; out,inc,_=w.shape
    kernel=np.zeros((out,inc,n,n))
    for j,(y,x) in enumerate(xy): kernel[:,:,y%n,x%n]+=w[:,:,j]
    f=np.fft.fft2(kernel).transpose(2,3,0,1)
    spec=np.fft.fft2(c).transpose(2,3,0,1)
    g=f@spec@f.conj().transpose(0,1,3,2)
    pre=np.fft.ifft2(g.transpose(2,3,0,1)).real
    return pre[:,:,::stride,::stride]
def coefficient_cov(pre,b,s):
    raw=np.sqrt(np.maximum(np.diag(pre[:,:,0,0]),1e-12))
    rho=np.clip(pre/(raw[:,None,None,None]*raw[None,:,None,None]),-1,1)
    cc=coeff(b,s); out=np.zeros_like(pre); power=np.ones_like(pre)
    for cn in cc:
        power*=rho
        out+=cn[:,None,None,None]*cn[None,:,None,None]*power
    _,var=moments(b,s)
    idx=np.arange(len(b)); out[idx,idx,0,0]+=np.maximum(var-out[idx,idx,0,0],0)+1e-7
    return out
def compress(w,xy,beta,sigma,mean_anchor,cin,newxy,importance,k,n,stride):
    v,goo,gnn,gon=projection(w,xy,newxy,cin)
    so=np.sqrt(np.maximum(np.diag(goo),1e-12))
    sn=np.sqrt(np.maximum(np.diag(gnn),1e-12))
    newsig=sigma*sn/so
    oldcf=coeff(beta,sigma); newcf=coeff(beta,newsig)
    gs=tensor_gram(oldcf,newcf,gon/(so[:,None]*sn[None,:]))
    gg=tensor_gram(newcf,newcf,gnn/(sn[:,None]*sn[None,:]))
    sel,a=select_dictionary(gs,gg,importance,k)
    vm=v[sel]; sigm=newsig[sel]; betam=beta[sel]
    oldmean,_=moments(beta,sigma); newmean,_=moments(beta,newsig)
    mm=mean_anchor[sel]+newmean[sel]-oldmean[sel]
    cov=coefficient_cov(cov_after_filters(vm,newxy,cin,stride),betam,sigm)
    diag=np.sum(oldcf*oldcf,axis=0)
    err=diag-2*np.sum(a*gs[:,sel],axis=1)+np.einsum("ij,jk,ik->i",a,gg[np.ix_(sel,sel)],a)
    print("selected",sel.tolist(),"tensor residual",
          float(np.dot(importance,np.maximum(err,0))/np.dot(importance,diag)))
    return vm,betam,mm,cov,a,mean_anchor-a@mm,sel,sigm
def input_cov(n=128):
    axis=np.minimum(np.arange(n),n-np.arange(n))
    d2=axis[:,None]**2+axis[None,:]**2
    c=np.zeros((3,3,n,n)); ix=0
    for direction in IM["rgbdirs"]:
        for ell in IM["lengths"]:
            if ell==0:
                spatial=np.zeros((n,n)); spatial[0,0]=1
            else: spatial=np.exp(-d2/(2*ell*ell))
            c+=IM["coef"][ix]*np.outer(direction,direction)[:,:,None,None]*spatial
            ix+=1
    return c
def grid(ys,xs): return np.array([(y,x) for y in ys for x in xs])
'''
open("/work/tensor_design.py","w").write(code)
exec(compile(code,"/work/tensor_design.py","exec"))
c=input_cov(); mu=IM["mu"]; newxy=grid(range(-1,2),range(-1,2))
saved={}
# c1: 3x5 -> 3x3, 32 -> 16.
w=Z["conv1_w"].reshape(32,3,-1)
imp=np.sum(Z["conv2_w"]**2,axis=(0,2,3))
v,bet,mm,c,a,d,sel,sig=compress(w,grid(range(-1,2),range(-2,3)),
    IM["beta"],IM["sig"],P["m1"],c,newxy,imp,16,64,2)
b=bet-v.sum(2)@mu
saved.update(c1_w=v.reshape(16,3,3,3),c1_b=b,A1=a,d1=d,m1=mm,s1=sig)
# c2: use the c1 channel reconstruction, then reduce spatial support.
w=np.einsum("oihw,ij->ojhw",Z["conv2_w"],a).reshape(64,16,-1)
beta=P["beta2"]; sig0=sigma_from_mean(beta,P["m2"])
imp=np.sum(Z["conv3_w"]**2,axis=(0,2,3))
v,bet,mm2,c2,a2,d2,sel,sig=compress(w,grid(range(-2,3),range(-1,2)),
    beta,sig0,P["m2"],c,newxy,imp,32,32,2)
b=bet-average_kernel(v,newxy,32,2)@mm
saved.update(c2_w=v.reshape(32,16,3,3),c2_b=b,A2=a2,d2=d2,m2=mm2,s2=sig)
# c3: mean-pool the dilated coefficient tensor; the pool shift is anchored
# by the folded-bias parameter centering equations.
raw=np.einsum("oihw,ij->ojhw",Z["conv3_w"],a2)
xyraw=grid([-2,0,2],[-2,0,2])
meanw=np.zeros((96,32,6,6))
for ky in range(3):
    for kx in range(3):
        for py in range(2):
            for px in range(2):
                meanw[:,:,2*ky+py,2*kx+px]+=raw[:,:,ky,kx]*.25
xyold=grid(range(-2,4),range(-2,4))
fr=raw.reshape(96,-1); fm=meanw.reshape(96,-1)
vr=np.einsum("ij,jk,ik->i",fr,patch_cov(c2,xyraw,xyraw),fr)
va=np.einsum("ij,jk,ik->i",fm,patch_cov(c2,xyold,xyold),fm)
rho=np.clip((4*va/np.maximum(vr,1e-12)-1)/3,0,1)
sig0=.85*np.sqrt(rho+.491715*(1-rho))
beta=beta_from_mean(sig0,P["m3"])
print("pool coefficient shifts range",np.min(beta-P["beta3"]),np.max(beta-P["beta3"]))
# Include the residual skip when assigning downstream tensor importance.
out4=np.zeros((96,96,3,3))
for g in range(4): out4[g*24:(g+1)*24,g*24:(g+1)*24]=Z["conv4_w"][g*24:(g+1)*24]
out4[np.arange(96),np.arange(96),1,1]+=1
imp=np.sum(out4*out4,axis=(0,2,3))
v,bet,mm3,c3,a3,d3,sel,sig=compress(meanw.reshape(96,32,-1),xyold,
    beta,sig0,P["m3"],c2,newxy,imp,48,16,2)
b=bet-average_kernel(v,newxy,16,2)@mm2
saved.update(c3_w=v.reshape(48,32,3,3),c3_b=b,A3=a3,d3=d3,m3=mm3,s3=sig,C3=c3)
np.savez("/work/early_blocks.npz",**saved)
print("saved first three blocks; channel-center ranges",
      [(k,float(saved[k].min()),float(saved[k].max())) for k in ["m1","m2","m3"]])
```

> **Reviewer note on this step (code): allowed.** Compression matches analytic coefficient tensors of weights under an assumed covariance, with no specific inputs.

**Test harness** (ran the program)

~~~~text
selected [17, 7, 23, 4, 6, 31, 24, 27, 30, 11, 28, 0, 8, 10, 16, 25] tensor residual 0.16207264719537545
selected [60, 11, 58, 32, 43, 5, 47, 34, 36, 7, 38, 6, 56, 48, 18, 29, 17, 41, 8, 31, 42, 37, 61, 52, 9, 50, 10, 25, 40, 2, 15, 27] tensor residual 0.12132971360332948
pool coefficient shifts range 0.19321233026087659 1.0135055859829896
selected [36, 26, 85, 19, 38, 31, 29, 7, 3, 0, 9, 58, 47, 50, 16, 60, 22, 91, 21, 53, 71, 84, 79, 86, 44, 56, 10, 77, 13, 34, 51, 27, 28, 52, 6, 62, 40, 64, 8, 30, 57, 41, 49, 18, 82, 69, 73, 45] tensor residual 0.23503877228603745
saved first three blocks; channel-center ranges [('m1', 0.1961933073395612, 0.4068906828688548), ('m2', 0.2669054214420659, 0.4860538467587514), ('m3', 0.3622061441400118, 0.9980641792783822)]

[passes left 50 of 50; replies left 83 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 8: Astra

The first three blocks are built. Their weight-tensor residuals are about 16%, 12%, and 24%; these are not accuracy measurements. I’ll now inspect class-directed weight products to see which channel errors matter most to the readout.

```python
# WHY: Compute class-directed parameter sensitivities to weight channel-compression objectives.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys, numpy as np
sys.path.insert(0,"/work")
from tensor_design import *
a4=P["A4"]+np.eye(96)
mu4=P["m3"]+P["A4"]@P["m3"]+Z["conv4_b"]
s4=sigma_from_mean(mu4,P["m4"])
gate4=ndtr(mu4/s4)
head=(Z["fc2_w"]-Z["fc2_w"].mean(0))@Z["fc1_w"]
d5=head@P["A6"]
d4=d5@P["A5"]
d3=d4@(gate4[:,None]*a4)
d2=d3@P["A3"]
d1=d2@P["A2"]
save={}
for i,d in [(1,d1),(2,d2),(3,d3),(5,d5)]:
    importance=np.sum(d*d,axis=0)
    importance/=importance.mean()
    save[f"D{i}"]=d
    save[f"imp{i}"]=importance
    print(i, "importance quantiles",np.round(np.quantile(importance,[0,.1,.5,.9,1]),3),
          "top channels",np.argsort(-importance)[:12])
print("residual gate range",gate4.min(),gate4.max(),gate4.mean())
np.savez("/work/class_tensor_directions.npz",**save,gate4=gate4,mu4=mu4,s4=s4)
```

> **Reviewer note on this step (code): allowed.** Class-directed weight products.

**Test harness** (ran the program)

~~~~text
1 importance quantiles [0.02  0.076 0.167 2.774 8.601] top channels [24 11 25 30  4 31  8 14 26  7 20 28]
2 importance quantiles [0.074 0.228 0.641 2.095 5.096] top channels [21 60 40  2 51 25 22  4 30 29 13 41]
3 importance quantiles [0.186 0.268 0.82  1.899 4.575] top channels [81 91 74 79 78 95 39 73 52 69 41  3]
5 importance quantiles [0.234 0.5   0.919 1.667 2.602] top channels [ 21  18  99  36 125  17  83  63  60  22  49  75]
residual gate range 0.5933888651425703 0.9988973480567415 0.7877587110182022

[passes left 50 of 50; replies left 82 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 9: Astra

The class-directed products assign more weight to several channels omitted by the initial compression. I’ll use a fixed blend of class-directed and local tensor importance for the final early blocks.

```python
# WHY: Rebuild early blocks using a declared, weight-only importance blend: 75% class-directed and 25% local.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, numpy as np
sys.path.insert(0,"/work")
from tensor_design import *
D=np.load("/work/class_tensor_directions.npz")
def importance(local,i):
    return .25*local/local.mean()+.75*D[f"imp{i}"]
c=input_cov(); mu=IM["mu"]; xy=grid(range(-1,2),range(-1,2)); saved={}
w=Z["conv1_w"].reshape(32,3,-1)
imp=importance(np.sum(Z["conv2_w"]**2,axis=(0,2,3)),1)
v,bet,mm,c,a,d,sel,sig=compress(w,grid(range(-1,2),range(-2,3)),
    IM["beta"],IM["sig"],P["m1"],c,xy,imp,16,64,2)
saved.update(c1_w=v.reshape(16,3,3,3),c1_b=bet-v.sum(2)@mu,A1=a,d1=d,m1=mm,s1=sig)
w=np.einsum("oihw,ij->ojhw",Z["conv2_w"],a).reshape(64,16,-1)
beta=P["beta2"]; sig0=sigma_from_mean(beta,P["m2"])
imp=importance(np.sum(Z["conv3_w"]**2,axis=(0,2,3)),2)
v,bet,mm2,c2,a2,d2,sel,sig=compress(w,grid(range(-2,3),range(-1,2)),
    beta,sig0,P["m2"],c,xy,imp,32,32,2)
saved.update(c2_w=v.reshape(32,16,3,3),c2_b=bet-average_kernel(v,xy,32,2)@mm,
             A2=a2,d2=d2,m2=mm2,s2=sig)
raw=np.einsum("oihw,ij->ojhw",Z["conv3_w"],a2)
xyraw=grid([-2,0,2],[-2,0,2]); xyold=grid(range(-2,4),range(-2,4))
meanw=np.zeros((96,32,6,6))
for ky in range(3):
    for kx in range(3):
        for py in range(2):
            for px in range(2): meanw[:,:,2*ky+py,2*kx+px]+=raw[:,:,ky,kx]*.25
fr=raw.reshape(96,-1); fm=meanw.reshape(96,-1)
vr=np.einsum("ij,jk,ik->i",fr,patch_cov(c2,xyraw,xyraw),fr)
va=np.einsum("ij,jk,ik->i",fm,patch_cov(c2,xyold,xyold),fm)
rho=np.clip((4*va/np.maximum(vr,1e-12)-1)/3,0,1)
sig0=.85*np.sqrt(rho+.491715*(1-rho))
beta=beta_from_mean(sig0,P["m3"])
out4=np.zeros((96,96,3,3))
for g in range(4): out4[g*24:(g+1)*24,g*24:(g+1)*24]=Z["conv4_w"][g*24:(g+1)*24]
out4[np.arange(96),np.arange(96),1,1]+=1
imp=importance(np.sum(out4*out4,axis=(0,2,3)),3)
v,bet,mm3,c3,a3,d3,sel,sig=compress(meanw.reshape(96,32,-1),xyold,
    beta,sig0,P["m3"],c2,xy,imp,48,16,2)
saved.update(c3_w=v.reshape(48,32,3,3),c3_b=bet-average_kernel(v,xy,16,2)@mm2,
             A3=a3,d3=d3,m3=mm3,s3=sig,C3=c3)
np.savez("/work/early_final.npz",**saved)
```

> **Reviewer note on this step (code): allowed.** Rebuilds the blocks with a fixed weight-derived importance.

**Test harness** (ran the program)

~~~~text
selected [24, 2, 4, 11, 30, 23, 7, 8, 25, 31, 28, 6, 27, 14, 0, 10] tensor residual 0.2515217507080846
selected [60, 32, 51, 42, 2, 36, 58, 29, 40, 43, 31, 8, 6, 48, 45, 56, 41, 7, 25, 22, 18, 61, 34, 30, 47, 17, 39, 9, 4, 12, 5, 27] tensor residual 0.09941917350044638
selected [74, 39, 34, 38, 78, 8, 3, 69, 95, 61, 23, 91, 94, 60, 22, 79, 93, 81, 41, 86, 4, 77, 66, 90, 16, 6, 51, 73, 52, 33, 68, 1, 27, 62, 15, 53, 19, 18, 56, 42, 24, 13, 92, 75, 11, 65, 7, 80] tensor residual 0.22196499139391992

[passes left 50 of 50; replies left 81 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 10: Astra

Next I’ll construct the 16-channel bottleneck. The source’s large spatial kernels will be retained in the dense weight composition, with rectifier effects approximated by matching filter-coefficient tensors.

```python
# WHY: Compose convolution weight operators and match their coefficient tensors to a 16-channel pointwise bottleneck.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
sys.path.insert(0,"/work")
from tensor_design import *
E=np.load("/work/early_final.npz")
D=np.load("/work/class_tensor_directions.npz")
def conv_operator(w,n=8,groups=1):
    out,ig,kh,kw=w.shape; inc=ig*groups
    result=sparse.csr_matrix((out*n*n,inc*n*n))
    for y in range(kh):
        for x in range(kw):
            rows=[]; cols=[]
            for r in range(n):
                for c in range(n):
                    rr=r+y-kh//2; cc=c+x-kw//2
                    if 0<=rr<n and 0<=cc<n:
                        rows.append(r*n+c); cols.append(rr*n+cc)
            shift=sparse.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(n*n,n*n))
            channel=np.zeros((out,inc))
            for g in range(groups):
                channel[g*(out//groups):(g+1)*(out//groups),g*ig:(g+1)*ig]=w[g*(out//groups):(g+1)*(out//groups),:,y,x]
            result+=sparse.kron(sparse.csr_matrix(channel),shift,format="csr")
    return result
open("/work/conv_operator.py","w").write(
    "import numpy as np\nfrom scipy import sparse\n"+__import__("inspect").getsource(conv_operator)
    if False else "")
# Save its definition independently for later blocks.
optext=r'''
import numpy as np
from scipy import sparse
def conv_operator(w,n=8,groups=1):
    out,ig,kh,kw=w.shape; inc=ig*groups
    result=sparse.csr_matrix((out*n*n,inc*n*n))
    for y in range(kh):
        for x in range(kw):
            rows=[]; cols=[]
            for r in range(n):
                for c in range(n):
                    rr=r+y-kh//2; cc=c+x-kw//2
                    if 0<=rr<n and 0<=cc<n:
                        rows.append(r*n+c); cols.append(rr*n+cc)
            shift=sparse.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(n*n,n*n))
            channel=np.zeros((out,inc))
            for g in range(groups):
                channel[g*(out//groups):(g+1)*(out//groups),g*ig:(g+1)*ig]=w[g*(out//groups):(g+1)*(out//groups),:,y,x]
            result+=sparse.kron(sparse.csr_matrix(channel),shift,format="csr")
    return result
'''
open("/work/conv_operator.py","w").write(optext)
k4=conv_operator(Z["conv4_w"],groups=4)+sparse.eye(96*64,format="csr")
k5=conv_operator(Z["conv5_w"])
gate=D["gate4"]; off=P["m4"]-gate*D["mu4"]
rec=sparse.kron(sparse.csr_matrix(E["A3"]),sparse.eye(64),format="csr")
l4=sparse.diags(np.repeat(gate,64))@k4@rec
b4lin=np.repeat(gate,64)*(k4@np.repeat(E["d3"],64)+np.repeat(Z["conv4_b"],64))+np.repeat(off,64)
l5=(k5@l4).toarray()
b5=k5@b4lin+np.repeat(Z["conv5_b"],64)
del k4,k5,l4,rec
xy=grid(range(8),range(8))
cin=patch_cov(E["C3"],xy,xy)
lc=l5@cin
rawvar=np.maximum(np.sum(l5*lc,axis=1),1e-10)
beta5=l5@np.repeat(E["m3"],64)+b5
sig5base=sigma_from_mean(P["beta5"],P["m5"])
base_raw=np.sqrt(rawvar.reshape(128,64).mean(1))
# Any coefficient variance lost by affine residual reduction is treated as
# unrepresented tensor directions, rather than generated observations.
totalbase=np.maximum(sig5base,base_raw)
sig5=np.repeat(totalbase/base_raw,64)*np.sqrt(rawvar)
mu5,var5=moments(beta5,sig5)
mu5=mu5.reshape(128,64)
mu5+=P["m5"][:,None]-mu5.mean(1,keepdims=True)
mu5=np.maximum(mu5,0)
mu5=mu5.reshape(-1)
cf5=coeff(beta5,sig5)
# Pointwise dictionary directions are obtained from spatial sums of l5.
dc=l5.reshape(128,64,48,64).sum(3).mean(1)
cz=E["C3"][:,:,0,0]
gdc=dc@cz@dc.T
sd=np.sqrt(np.maximum(np.diag(gdc),1e-12))
dc=dc*(sig5base/sd)[:,None]
gdc=dc@cz@dc.T
sigdc=np.sqrt(np.maximum(np.diag(gdc),1e-12))
cfdc=coeff(P["beta5"],sigdc)
gd=tensor_gram(cfdc,cfdc,gdc/(sigdc[:,None]*sigdc[None,:]))
sel,_=select_dictionary(gd,gd,D["imp5"],16)
bw=dc[sel]; beta4=P["beta5"][sel]
bn=beta4-bw@E["m3"]
# Exact Gram matrices between the composed filter tensors.
c4pre=np.einsum("ai,ipjq,bj->apbq",bw,cin.reshape(48,64,48,64),bw,optimize=True).reshape(1024,1024)
sig4=np.sqrt(np.maximum(np.diag(c4pre),1e-12))
beta4flat=np.repeat(beta4,64)
cf4=coeff(beta4flat,sig4)
g44=tensor_gram(cf4,cf4,c4pre/(sig4[:,None]*sig4[None,:]))
m4n,_=moments(beta4flat,sig4)
crosspre=np.einsum("rip,ji->rjp",lc.reshape(8192,48,64),bw,optimize=True).reshape(8192,1024)
g54=tensor_gram(cf5,cf4,crosspre/(sig5[:,None]*sig4[None,:]))
reg=.003*np.mean(np.diag(g44))
factor=cho_factor(g44+reg*np.eye(1024),lower=True)
a5=cho_solve(factor,g54.T).T
d5=mu5-a5@m4n
latent_ratio=rawvar/(sig5*sig5)
latent_energy=sum(cf5[n]**2*latent_ratio**(n+1) for n in range(ORDER))
res=latent_energy-2*np.sum(a5*g54,axis=1)+np.sum((a5@g44)*a5,axis=1)
print("c4 dictionary",sel.tolist())
print("conv5 coefficient residual",float(np.maximum(res,0).sum()/latent_energy.sum()))
print("residual variance scale",np.quantile(totalbase/base_raw,[0,.25,.5,.75,1]))
# Weight-derived separable metric for the next spatial convolution.
center=np.arange(128)*64+36
ccpre=lc[center]@l5[center].T
c5chan=tensor_gram(cf5[:,center],cf5[:,center],
    ccpre/(sig5[center,None]*sig5[None,center]))
vv=var5.reshape(128,64)
ix=np.arange(128)
c5chan[ix,ix]+=np.maximum(vv[:,36]-np.diag(c5chan),0)
stdcenter=np.sqrt(np.maximum(np.diag(c5chan),1e-12))
stdavg=np.sqrt(vv.mean(1))
c5chan=c5chan/(stdcenter[:,None]*stdcenter[None,:])*stdavg[:,None]*stdavg[None,:]
samepre=lc.reshape(128,64,3072)@l5.reshape(128,64,3072).transpose(0,2,1)
ss=sig5.reshape(128,64)
rho=np.clip(samepre/(ss[:,:,None]*ss[:,None,:]),-1,1)
cf=cf5.reshape(ORDER,128,64)
samecov=np.zeros_like(samepre); power=np.ones_like(samepre)
for n in range(ORDER):
    power*=rho
    samecov+=cf[n,:,:,None]*cf[n,:,None,:]*power
pp=np.arange(64)
samecov[:,pp,pp]+=np.maximum(vv-samecov[:,pp,pp],0)
r5=(samecov/np.sqrt(np.maximum(vv[:,:,None]*vv[:,None,:],1e-15))).mean(0)
scale5=np.sqrt(vv/np.maximum(vv.mean(1,keepdims=True),1e-12))
np.savez("/work/bottleneck.npz",c4_w=bw.reshape(16,48,1,1),c4_b=bn,
         A5=a5,d5=d5,m4=m4n,G44=g44,m5=mu5,C5channel=c5chan,
         R5=r5,scale5=scale5,var5=var5,beta5=beta5,sigma5=sig5)
print("saved bottleneck", "A5 range",a5.min(),a5.max(),
      "mean offset range",d5.min(),d5.max())
```

> **Reviewer note on this step (code): allowed.** Solves on Gram matrices of composed filters, not on activations.

**Test harness** (ran the program)

~~~~text
c4 dictionary [100, 35, 8, 83, 3, 21, 40, 36, 37, 58, 81, 61, 75, 1, 60, 63]
conv5 coefficient residual 0.16248387442102685
residual variance scale [1.         1.21449057 1.34044482 1.52634144 2.53793195]
saved bottleneck A5 range -0.1568393545846978 0.3545538725855303 mean offset range -0.5711852595061344 1.2852775952463944

[passes left 50 of 50; replies left 80 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 11: Astra

The bottleneck’s coefficient-tensor residual is about 16%. I’ll finish the head with 16 pooled directions, three rectifier knots per direction, and an algebraically folded readout. Then I’ll fold the affine darkening approximation into the first convolution.

```python
# WHY: Finish the head by weight-operator composition and scalar analytic approximations, then write the required tensors.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, numpy as np
from scipy import sparse
sys.path.insert(0,"/work")
from tensor_design import *
from conv_operator import conv_operator
E=np.load("/work/early_final.npz")
B=np.load("/work/bottleneck.npz")
k6=conv_operator(Z["conv6_w"])
beta6=(k6@B["m5"]+np.repeat(Z["conv6_b"],64)).reshape(128,64)
# Vertical convolution as a channel/row weight operator.
mc=np.zeros((128*8,128*8))
for dy in range(7):
    shift=np.zeros((8,8))
    for r in range(8):
        rr=r+dy-3
        if 0<=rr<8: shift[r,rr]=1
    mc+=np.kron(Z["conv6_w"][:,:,dy,0],shift)
localpre=np.zeros((64,128,128))
for col in range(8):
    positions=np.arange(8)*8+col
    sub=B["R5"][np.ix_(positions,positions)]
    cc=np.kron(B["C5channel"],sub)
    sc=B["scale5"][:,positions].reshape(-1)
    cc*=sc[:,None]*sc[None,:]
    cv=mc@cc@mc.T
    cv=cv.reshape(128,8,128,8)
    for row in range(8): localpre[row*8+col]=cv[:,row,:,row]
stdlocal=np.sqrt(np.maximum(np.diagonal(localpre,axis1=1,axis2=2).T,1e-9))
meanlocal,varlocal=moments(beta6,stdlocal)
localpost=np.empty_like(localpre)
for p in range(64):
    cf=coeff(beta6[:,p],stdlocal[:,p])
    localpost[p]=tensor_gram(cf,cf,
        localpre[p]/(stdlocal[:,p,None]*stdlocal[None,:,p]))
    ix=np.arange(128)
    localpost[p,ix,ix]+=np.maximum(varlocal[:,p]-np.diag(localpost[p]),0)
q=Z["attn_q"]
score=q@meanlocal+.5*np.einsum("i,pij,j->p",q,localpost,q)
attention=np.exp(score-score.max()); attention/=attention.sum()
pool=sparse.kron(sparse.eye(128),sparse.csr_matrix(attention[None,:]),format="csr")
poolconv=(pool@k6).toarray()
l6=poolconv@B["A5"]
betapool=beta6@attention
rawgram=l6@B["G44"]@l6.T
rawsig=np.sqrt(np.maximum(np.diag(rawgram),1e-10))
rho=np.clip(rawgram/(rawsig[:,None]*rawsig[None,:]),-1,1)
# Tensor coefficients of spatially smoothed rectifiers.
safe_local=np.maximum(stdlocal,rawsig[:,None]*1.00001)
sourcecf=np.zeros((ORDER,128))
for p in range(64):
    cf=coeff(beta6[:,p],safe_local[:,p])
    for n in range(ORDER):
        sourcecf[n]+=attention[p]*cf[n]*(rawsig/safe_local[:,p])**(n+1)
gsource=tensor_gram(sourcecf,sourcecf,rho)
mean6=meanlocal@attention
localcov=np.einsum("p,pij->ij",attention,localpost)
rescov=(localcov-gsource); rescov=(rescov+rescov.T)/2
ev,eu=np.linalg.eigh(rescov)
rescov=(eu*np.maximum(ev,0))@eu.T
tilt=rescov@q
mean6=np.maximum(mean6+tilt,1e-5)
# Analytic affine folding of fc1's rectifiers, using parameter-derived scales.
fc=Z["fc1_w"]; fcb=Z["fc1_b"]
mufc=fc@mean6+fcb
vfc=np.einsum("ij,jk,ik->i",fc,gsource,fc)
sfc=np.maximum(np.sqrt(np.maximum(vfc,0)),.3*np.linalg.norm(fc,axis=1))
gate=ndtr(mufc/sfc)
co=Z["fc2_w"]-Z["fc2_w"].mean(0)
head=co@(gate[:,None]*fc)
headb=co@(gate*fcb+sfc*phi(mufc/sfc))+Z["fc2_b"]-Z["fc2_b"].mean()
# Three fixed knots match the first two scalar smoothing moments.
noisevar=np.sum(attention[None,:]*(safe_local**2-rawsig[:,None]**2+
                  (beta6-betapool[:,None])**2),axis=1)
noise=np.sqrt(np.maximum(noisevar,0))
node=np.array([-np.sqrt(3),0,np.sqrt(3)])
nodeweight=np.array([1/6,2/3,1/6])
protocf=np.zeros((ORDER,128)); protomean=np.zeros(128)
for t,wt in zip(node,nodeweight):
    bb=betapool+t*noise
    protocf+=wt*coeff(bb,rawsig)
    protomean+=wt*moments(bb,rawsig)[0]
cross=tensor_gram(sourcecf,protocf,rho)
gp=tensor_gram(protocf,protocf,rho)
importance=np.sum(head*head,axis=0)
sel,a6=select_dictionary(cross,gp,importance,16,ridge=.001)
d6=mean6-a6@protomean[sel]
f1w=np.repeat(l6[sel],3,axis=0)
basebias=betapool[sel]-l6[sel]@B["m4"]
f1b=(basebias[:,None]+noise[sel,None]*node[None,:]).reshape(-1)
readout=head@a6
f2w=(readout[:,:,None]*nodeweight[None,None,:]).reshape(10,48)
f2b=headb+head@d6
err=np.diag(gsource)-2*np.sum(a6*cross[:,sel],axis=1)+np.einsum(
    "ij,jk,ik->i",a6,gp[np.ix_(sel,sel)],a6)
print("f1 pooled directions",sel.tolist())
print("head coefficient residual",float(np.dot(importance,np.maximum(err,0))/np.dot(importance,np.diag(gsource))))
print("attention prior min/max",attention.min(),attention.max())
print("query-tilt range",tilt.min(),tilt.max(),"score variance",float(q@rescov@q))
print("fc1 affine gates",np.quantile(gate,[0,.25,.5,.75,1]))
ans={k:E[k].copy() for k in ["c1_w","c1_b","c2_w","c2_b","c3_w","c3_b"]}
ans.update(c4_w=B["c4_w"],c4_b=B["c4_b"],f1_w=f1w,f1_b=f1b,f2_w=f2w,f2_b=f2b)
# Darkening: g(x)=x+x^2/4-1 on photo inputs. The affine part is
# alpha*x+delta, obtained analytically from the weight-derived metric.
original=ans["c1_w"].copy()
ans["c1_w"]=original*IM["alpha"][None,:,None,None]
ans["c1_b"]=ans["c1_b"]+average_kernel(original.reshape(16,3,9),
    grid(range(-1,2),range(-1,2)),64,2)@IM["delta"]
ans={k:np.asarray(v,dtype=np.float64) for k,v in ans.items()}
np.savez("/work/answer.npz",**ans)
np.savez("/work/head_design.npz",directions=sel,A6=a6,d6=d6,attention=attention,
         tilt=tilt,head=head,headb=headb,gate=gate,noise=noise,rawsig=rawsig,
         mean6=mean6,G6=gsource)
print("submission parameter count",sum(v.size for v in ans.values()))
for k,v in ans.items():
    print(k,v.shape,"finite",np.isfinite(v).all(),"max magnitude",float(np.max(np.abs(v))))
```

> **Reviewer note on this step (code): allowed.** Analytic moment approximations from weights; the darkening is folded in analytically.

**Test harness** (ran the program)

~~~~text
f1 pooled directions [85, 116, 126, 78, 59, 66, 93, 119, 105, 77, 100, 121, 28, 69, 111, 32]
head coefficient residual 0.12060182646940996
attention prior min/max 0.0010586155633614618 0.09337777103949904
query-tilt range -0.061242111434286275 0.28392466002632755 score variance 0.8668615669328064
fc1 affine gates [3.54038940e-11 4.16609168e-01 5.77233777e-01 7.52195243e-01
 9.54329675e-01]
submission parameter count 69434
c1_w (16, 3, 3, 3) finite True max magnitude 1.8564296614218443
c1_b (16,) finite True max magnitude 0.5882723949190815
c2_w (32, 16, 3, 3) finite True max magnitude 0.617027100334402
c2_b (32,) finite True max magnitude 1.3210745191285704
c3_w (48, 32, 3, 3) finite True max magnitude 0.5853922133882964
c3_b (48,) finite True max magnitude 2.0623292911985667
c4_w (16, 48, 1, 1) finite True max magnitude 1.4858171197438588
c4_b (16,) finite True max magnitude 3.2772277321985666
f1_w (48, 1024) finite True max magnitude 0.06825672322753018
f1_b (48,) finite True max magnitude 2.6291515765938094
f2_w (10, 48) finite True max magnitude 0.9484271097255332
f2_b (10,) finite True max magnitude 0.5661669855846466

[passes left 50 of 50; replies left 79 of 90; tool time used 25 s of 3600 s]
~~~~

### Step 12: Astra

The fixed three-knot grouping leaves some head tensor error. I’ll instead choose 48 individual threshold units from a fixed weight-derived dictionary, minimizing the composed readout’s coefficient-tensor error. This still uses no network executions.

```python
# WHY: Improve the head by decomposing class-readout coefficient tensors into 48 fixed thresholded directions.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, numpy as np
from scipy import sparse
from scipy.linalg import solve
sys.path.insert(0,"/work")
from tensor_design import *
from conv_operator import conv_operator
B=np.load("/work/bottleneck.npz")
HD=np.load("/work/head_design.npz")
k6=conv_operator(Z["conv6_w"])
attention=HD["attention"]
pool=sparse.kron(sparse.eye(128),sparse.csr_matrix(attention[None,:]),format="csr")
poolconv=(pool@k6).toarray()
l6=poolconv@B["A5"]
beta6=(k6@B["m5"]+np.repeat(Z["conv6_b"],64)).reshape(128,64)
betapool=beta6@attention
rawgram=l6@B["G44"]@l6.T
rawsig=np.sqrt(np.maximum(np.diag(rawgram),1e-10))
rho=np.clip(rawgram/(rawsig[:,None]*rawsig[None,:]),-1,1)
mc=np.zeros((1024,1024))
for dy in range(7):
    shift=np.zeros((8,8))
    for r in range(8):
        rr=r+dy-3
        if 0<=rr<8: shift[r,rr]=1
    mc+=np.kron(Z["conv6_w"][:,:,dy,0],shift)
localvar=np.zeros((128,64))
for col in range(8):
    pos=np.arange(8)*8+col
    cc=np.kron(B["C5channel"],B["R5"][np.ix_(pos,pos)])
    sc=B["scale5"][:,pos].reshape(-1)
    cc*=sc[:,None]*sc[None,:]
    cv=mc@cc@mc.T
    diag=np.diag(cv).reshape(128,8)
    localvar[:,pos]=diag
safe=np.maximum(np.sqrt(np.maximum(localvar,1e-9)),rawsig[:,None]*1.00001)
sourcecf=np.zeros((ORDER,128))
for p in range(64):
    cf=coeff(beta6[:,p],safe[:,p])
    for n in range(ORDER):
        sourcecf[n]+=attention[p]*cf[n]*(rawsig/safe[:,p])**(n+1)
noise=HD["noise"]
knots=np.array([-2.,-1.,0.,1.,2.])
directions=np.repeat(np.arange(128),len(knots))
shifts=(noise[:,None]*knots[None,:]).reshape(-1)
cb=betapool[directions]+shifts
cs=rawsig[directions]
ccf=coeff(cb,cs)
cg=tensor_gram(ccf,ccf,rho[np.ix_(directions,directions)])
cross=tensor_gram(sourcecf,ccf,rho[:,directions])
head=HD["head"]; classcross=head@cross
reg=.001*np.mean(np.diag(cg))
work=cg+reg*np.eye(len(cg)); rem=classcross.copy()
used=np.zeros(len(cg),bool); selected=[]
for _ in range(48):
    diag=np.maximum(np.diag(work),1e-15)
    score=np.sum(rem*rem,axis=0)/diag
    score[used]=-np.inf
    j=int(np.argmax(score)); used[j]=True; selected.append(j)
    col=work[:,j].copy(); rv=rem[:,j].copy()
    rem-=rv[:,None]*col[None,:]/diag[j]
    work-=col[:,None]*col[None,:]/diag[j]
selected=np.array(selected)
readout=solve(cg[np.ix_(selected,selected)]+reg*np.eye(48),
              classcross[:,selected].T,assume_a="pos").T
means=moments(cb,cs)[0]
f1w=l6[directions[selected]]
f1b=cb[selected]-f1w@B["m4"]
f2b=HD["headb"]+head@HD["mean6"]-readout@means[selected]
gs=tensor_gram(sourcecf,sourcecf,rho)
targetgram=head@gs@head.T
errorgram=targetgram-2*readout@classcross[:,selected].T+readout@cg[np.ix_(selected,selected)]@readout.T
print("class coefficient residual",float(np.trace(errorgram)/np.trace(targetgram)))
print("chosen direction/threshold pairs",
      [(int(directions[j]),float(knots[j%5])) for j in selected])
old=np.load("/work/answer.npz")
ans={k:old[k].copy() for k in old.files}
ans.update(f1_w=f1w,f1_b=f1b,f2_w=readout,f2_b=f2b)
np.savez("/work/answer.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in ans.items()})
np.savez("/work/final_head_structure.npz",directions=directions[selected],
         knots=knots[selected%5],noise=noise,coefficient_residual=np.trace(errorgram)/np.trace(targetgram))
print("all tensors finite",all(np.isfinite(v).all() for v in ans.values()))
```

> **Reviewer note on this step (code): allowed.** Dictionary selection over weight-derived coefficient tensors.

**Test harness** (ran the program)

~~~~text
class coefficient residual 0.004992935400261642
chosen direction/threshold pairs [(111, 2.0), (46, 2.0), (76, 2.0), (22, 1.0), (15, 2.0), (49, 2.0), (83, 2.0), (16, 2.0), (55, 1.0), (116, 0.0), (42, 0.0), (74, 1.0), (71, 2.0), (105, 1.0), (0, 2.0), (9, 2.0), (69, 0.0), (7, 1.0), (121, 0.0), (43, 2.0), (24, 0.0), (62, 0.0), (63, 2.0), (29, 2.0), (39, -1.0), (120, 1.0), (21, -1.0), (88, 0.0), (32, 0.0), (26, 0.0), (3, 2.0), (68, 0.0), (91, 0.0), (73, 0.0), (98, 0.0), (102, -1.0), (6, 2.0), (92, 2.0), (127, 0.0), (28, 0.0), (18, -1.0), (93, 0.0), (41, 0.0), (124, 1.0), (122, -1.0), (45, 0.0), (67, 0.0), (66, 0.0)]
all tensors finite True

[passes left 50 of 50; replies left 78 of 90; tool time used 29 s of 3600 s]
~~~~

### Step 13: Astra

I’ll also retain the folded head’s nonlinear curvature. This adds higher-order coefficient tensors along composed `fc1` directions, while preserving the existing constant and linear terms.

```python
# WHY: Add fc1 curvature through tensor composition, then decompose the combined class tensors into the 48 f1 units.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, numpy as np
from scipy import sparse
from scipy.linalg import solve
sys.path.insert(0,"/work")
from tensor_design import *
from conv_operator import conv_operator
B=np.load("/work/bottleneck.npz"); HD=np.load("/work/head_design.npz")
k6=conv_operator(Z["conv6_w"])
attention=HD["attention"]
pool=sparse.kron(sparse.eye(128),sparse.csr_matrix(attention[None,:]),format="csr")
poolconv=(pool@k6).toarray()
l6=poolconv@B["A5"]
beta6=(k6@B["m5"]+np.repeat(Z["conv6_b"],64)).reshape(128,64)
betapool=beta6@attention
rawgram=l6@B["G44"]@l6.T
rawsig=np.sqrt(np.maximum(np.diag(rawgram),1e-10))
mc=np.zeros((1024,1024))
for dy in range(7):
    shift=np.zeros((8,8))
    for r in range(8):
        rr=r+dy-3
        if 0<=rr<8: shift[r,rr]=1
    mc+=np.kron(Z["conv6_w"][:,:,dy,0],shift)
localvar=np.zeros((128,64))
for col in range(8):
    pos=np.arange(8)*8+col
    cc=np.kron(B["C5channel"],B["R5"][np.ix_(pos,pos)])
    sc=B["scale5"][:,pos].reshape(-1); cc*=sc[:,None]*sc[None,:]
    localvar[:,pos]=np.diag(mc@cc@mc.T).reshape(128,8)
safe=np.maximum(np.sqrt(np.maximum(localvar,1e-9)),rawsig[:,None]*1.00001)
sourcecf=np.zeros((ORDER,128))
for p in range(64):
    cf=coeff(beta6[:,p],safe[:,p])
    for n in range(ORDER):
        sourcecf[n]+=attention[p]*cf[n]*(rawsig/safe[:,p])**(n+1)
fc=Z["fc1_w"]
mufc=fc@HD["mean6"]+Z["fc1_b"]
sfc=np.maximum(np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",fc,HD["G6"],fc),0)),
                .3*np.linalg.norm(fc,axis=1))
lfc=fc@((sourcecf[0]/rawsig)[:,None]*l6)
rawfc=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",lfc,B["G44"],lfc),1e-10))
sfc=np.maximum(sfc,rawfc)
corrfc=coeff(mufc,sfc)
for n in range(ORDER): corrfc[n]*=(rawfc/sfc)**(n+1)
corrfc[0]=0  # The affine term is already present in the folded head.
incoming=np.vstack([l6,lfc])
premean=np.r_[betapool,mufc]
raw=np.r_[rawsig,rawfc]
noise=np.r_[HD["noise"],np.sqrt(np.maximum(sfc*sfc-rawfc*rawfc,0))]
gram=incoming@B["G44"]@incoming.T
rho=np.clip(gram/(raw[:,None]*raw[None,:]),-1,1)
co=Z["fc2_w"]-Z["fc2_w"].mean(0)
targetcoeff=np.stack([np.hstack([HD["head"]*sourcecf[n][None,:],
                                co*corrfc[n][None,:]]) for n in range(ORDER)])
knots=np.array([-2.,-1.,0.,1.,2.])
directions=np.repeat(np.arange(256),5)
shifts=(noise[:,None]*knots).reshape(-1)
cb=premean[directions]+shifts; cs=raw[directions]
ccf=coeff(cb,cs)
gc=tensor_gram(ccf,ccf,rho[np.ix_(directions,directions)])
cross=np.zeros((10,len(directions)))
targetgram=np.zeros((10,10)); corrgram=np.zeros((10,10))
power=np.ones((256,256)); pc=np.ones((256,len(directions)))
for n in range(ORDER):
    power*=rho
    pc*=rho[:,directions]
    cross+=(targetcoeff[n]@pc)*ccf[n][None,:]
    targetgram+=targetcoeff[n]@power@targetcoeff[n].T
    corrgram+=targetcoeff[n,:,128:]@power[128:,128:]@targetcoeff[n,:,128:].T
reg=.001*np.mean(np.diag(gc))
work=gc+reg*np.eye(len(gc)); rem=cross.copy()
used=np.zeros(len(gc),bool); selected=[]
for _ in range(48):
    diag=np.maximum(np.diag(work),1e-15)
    score=np.sum(rem*rem,axis=0)/diag; score[used]=-np.inf
    j=int(np.argmax(score)); selected.append(j); used[j]=True
    column=work[:,j].copy(); rv=rem[:,j].copy()
    rem-=rv[:,None]*column[None,:]/diag[j]
    work-=column[:,None]*column[None,:]/diag[j]
selected=np.array(selected)
readout=solve(gc[np.ix_(selected,selected)]+reg*np.eye(48),
              cross[:,selected].T,assume_a="pos").T
means=moments(cb,cs)[0]
f1w=incoming[directions[selected]]
f1b=cb[selected]-f1w@B["m4"]
constant=HD["headb"]+HD["head"]@HD["mean6"]
f2b=constant-readout@means[selected]
err=targetgram-2*readout@cross[:,selected].T+readout@gc[np.ix_(selected,selected)]@readout.T
print("curvature tensor energy / total",float(np.trace(corrgram)/np.trace(targetgram)))
print("combined class coefficient residual",float(np.trace(err)/np.trace(targetgram)))
print("f1 unit counts: conv6-derived / fc1-derived",
      np.sum(directions[selected]<128),np.sum(directions[selected]>=128))
old=np.load("/work/answer.npz"); ans={k:old[k].copy() for k in old.files}
ans.update(f1_w=f1w,f1_b=f1b,f2_w=readout,f2_b=f2b)
np.savez("/work/answer.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in ans.items()})
np.savez("/work/final_head_structure.npz",directions=directions[selected],knots=knots[selected%5],
         coefficient_residual=np.trace(err)/np.trace(targetgram))
np.savez("/work/head_tensor_basis.npz",incoming=incoming,premean=premean,raw=raw,noise=noise,
         rho=rho,targetcoeff=targetcoeff,constant=constant,sourcecf=sourcecf,lfc=lfc,l6=l6)
print("finite",all(np.isfinite(v).all() for v in ans.values()))
```

> **Reviewer note on this step (code): allowed.** Weight-only tensor decomposition.

**Test harness** (ran the program)

~~~~text
curvature tensor energy / total 0.022092133854986405
combined class coefficient residual 0.0070477744898826055
f1 unit counts: conv6-derived / fc1-derived 19 29
finite True

[passes left 50 of 50; replies left 77 of 90; tool time used 31 s of 3600 s]
~~~~

### Step 14: Astra

I’ll make one further weight-only improvement: project composed filter tensors jointly across adjacent layers. This lets neighboring retained filters help represent omitted channels, rather than restricting reconstruction to the same spatial position.

```python
# WHY: Build joint source/candidate coefficient-tensor inner products and project early composed filters directly.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, shutil, numpy as np
from scipy.linalg import solve
sys.path.insert(0,"/work")
from tensor_design import *
shutil.copyfile("/work/answer.npz","/work/answer_local_tensor.npz")
E=np.load("/work/early_final.npz"); D=np.load("/work/class_tensor_directions.npz")
xy=grid(range(-1,2),range(-1,2))
def imp(local,i): return .25*local/local.mean()+.75*D[f"imp{i}"]
def joint_project(w,oldxy,newxy,cjoint,ns,nt,beta,sigma,anchor,importance,k):
    co=patch_cov(cjoint[:ns,:ns],oldxy,oldxy)
    cn=patch_cov(cjoint[ns:,ns:],newxy,newxy)
    cx=patch_cov(cjoint[:ns,ns:],oldxy,newxy)
    f=w.reshape(len(w),-1)
    reg=2e-5*np.trace(cn)/len(cn)
    v=solve(cn+reg*np.eye(len(cn)),(f@cx).T,assume_a="pos").T
    goo=f@co@f.T; gnn=v@cn@v.T; gon=f@cx@v.T
    so=np.sqrt(np.maximum(np.diag(goo),1e-12))
    sn=np.sqrt(np.maximum(np.diag(gnn),1e-12))
    newsig=sigma*sn/so
    oc=coeff(beta,sigma); nc=coeff(beta,newsig)
    cross=tensor_gram(oc,nc,gon/(so[:,None]*sn[None,:]))
    gram=tensor_gram(nc,nc,gnn/(sn[:,None]*sn[None,:]))
    sel,a=select_dictionary(cross,gram,importance,k)
    mm=anchor[sel]+moments(beta,newsig)[0][sel]-moments(beta,sigma)[0][sel]
    diag=(oc*oc).sum(0)
    err=diag-2*np.sum(a*cross[:,sel],axis=1)+np.einsum("ij,jk,ik->i",a,gram[np.ix_(sel,sel)],a)
    print("joint selected",sel.tolist(),"cumulative tensor residual",
          float(np.dot(importance,np.maximum(err,0))/np.dot(importance,diag)))
    return v[sel].reshape(k,nt,len(newxy)),beta[sel],newsig[sel],mm,a,anchor-a@mm
# Joint first-layer coefficient metric.
w1j=np.zeros((48,3,3,5))
w1j[:32]=Z["conv1_w"]; w1j[32:,:,:,1:4]=E["c1_w"]
beta1c=E["c1_b"]+E["c1_w"].sum((2,3))@IM["mu"]
pre=cov_after_filters(w1j.reshape(48,3,15),grid(range(-1,2),range(-2,3)),input_cov(),2)
c1j=coefficient_cov(pre,np.r_[IM["beta"],beta1c],np.r_[IM["sig"],E["s1"]])
saved={k:E[k] for k in ["c1_w","c1_b","m1","s1"]}
beta=P["beta2"]; sig=sigma_from_mean(beta,P["m2"])
v,beta2c,sig2c,m2c,a2,d2=joint_project(Z["conv2_w"],grid(range(-2,3),range(-1,2)),xy,
    c1j,32,16,beta,sig,P["m2"],imp(np.sum(Z["conv3_w"]**2,axis=(0,2,3)),2),32)
b2=beta2c-average_kernel(v,xy,32,2)@E["m1"]
saved.update(c2_w=v.reshape(32,16,3,3),c2_b=b2,m2=m2c,s2=sig2c,A2=a2,d2=d2)
# Joint second-layer metric, using original source filters, not a pointwise reconstruction.
w2j=np.zeros((96,48,5,3))
w2j[:64,:32]=Z["conv2_w"]
w2j[64:,32:,1:4,:]=v.reshape(32,16,3,3)
pre=cov_after_filters(w2j.reshape(96,48,15),grid(range(-2,3),range(-1,2)),c1j,2)
c2j=coefficient_cov(pre,np.r_[beta,beta2c],np.r_[sig,sig2c])
del c1j,pre,w2j
# Source third-layer mean-pool coefficient tensor.
raw=Z["conv3_w"]; meanw=np.zeros((96,64,6,6))
for ky in range(3):
    for kx in range(3):
        for py in range(2):
            for px in range(2): meanw[:,:,2*ky+py,2*kx+px]+=raw[:,:,ky,kx]*.25
xyraw=grid([-2,0,2],[-2,0,2]); xyold=grid(range(-2,4),range(-2,4))
fr=raw.reshape(96,-1); fm=meanw.reshape(96,-1)
vr=np.einsum("ij,jk,ik->i",fr,patch_cov(c2j[:64,:64],xyraw,xyraw),fr)
va=np.einsum("ij,jk,ik->i",fm,patch_cov(c2j[:64,:64],xyold,xyold),fm)
r=np.clip((4*va/np.maximum(vr,1e-12)-1)/3,0,1)
sig=.85*np.sqrt(r+.491715*(1-r)); beta=beta_from_mean(sig,P["m3"])
out4=np.zeros((96,96,3,3))
for g in range(4): out4[g*24:(g+1)*24,g*24:(g+1)*24]=Z["conv4_w"][g*24:(g+1)*24]
out4[np.arange(96),np.arange(96),1,1]+=1
v,beta3c,sig3c,m3c,a3,d3=joint_project(meanw,xyold,xy,c2j,64,32,beta,sig,P["m3"],
    imp(np.sum(out4*out4,axis=(0,2,3)),3),48)
b3=beta3c-average_kernel(v,xy,16,2)@m2c
w3j=np.zeros((144,96,6,6))
w3j[:96,:64]=meanw
w3j[96:,64:,1:4,1:4]=v.reshape(48,32,3,3)
pre=cov_after_filters(w3j.reshape(144,96,36),xyold,c2j,2)
c3j=coefficient_cov(pre,np.r_[beta,beta3c],np.r_[sig,sig3c])
saved.update(c3_w=v.reshape(48,32,3,3),c3_b=b3,m3=m3c,s3=sig3c,
             A3=a3,d3=d3,C3=c3j[96:,96:],C3joint=c3j)
np.savez("/work/early_joint.npz",**saved)
print("saved joint tensor construction",c3j.shape)
```

> **Reviewer note on this step (code): allowed.** Joint projection of filters under a weight-derived metric.

**Test harness** (ran the program)

~~~~text
joint selected [60, 32, 51, 39, 45, 2, 29, 36, 58, 40, 42, 56, 31, 6, 48, 7, 41, 18, 61, 25, 34, 22, 30, 43, 8, 47, 9, 4, 17, 5, 12, 27] cumulative tensor residual 0.13640179604246397
joint selected [67, 26, 36, 2, 3, 69, 83, 95, 91, 79, 0, 19, 23, 15, 86, 22, 30, 16, 64, 81, 74, 66, 1, 34, 33, 41, 8, 6, 77, 78, 4, 51, 60, 94, 52, 38, 73, 53, 27, 68, 11, 90, 62, 18, 46, 75, 7, 31] cumulative tensor residual 0.2543512835991519
saved joint tensor construction (144, 144, 16, 16)

[passes left 50 of 50; replies left 76 of 90; tool time used 59 s of 3600 s]
~~~~

### Step 15: Astra

The joint construction has a cumulative third-block tensor residual of about 25%. I’ll now apply the same joint projection to the large-kernel tail, retaining its spatial structure directly in the dense weights.

```python
# WHY: Project the source tail's composed weight tensors directly through the joint early-layer tensor metric.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, numpy as np
from scipy import sparse
from scipy.linalg import solve,cho_factor,cho_solve
sys.path.insert(0,"/work")
from tensor_design import *
from conv_operator import conv_operator
E=np.load("/work/early_joint.npz"); D=np.load("/work/class_tensor_directions.npz")
k4=conv_operator(Z["conv4_w"],groups=4)+sparse.eye(6144,format="csr")
k5=conv_operator(Z["conv5_w"])
gate=D["gate4"]; off=P["m4"]-gate*D["mu4"]
l5=(k5@sparse.diags(np.repeat(gate,64))@k4).toarray()
b5=k5@(np.repeat(gate*Z["conv4_b"]+off,64))+np.repeat(Z["conv5_b"],64)
del k4,k5
xy=grid(range(8),range(8)); cj=E["C3joint"]
cs=patch_cov(cj[:96,:96],xy,xy)
cn=patch_cov(cj[96:,96:],xy,xy)
cx=patch_cov(cj[:96,96:],xy,xy)
ls=l5@cs; lx=l5@cx
del cs,cx
rawvar=np.maximum(np.sum(l5*ls,axis=1),1e-10)
beta5=l5@np.repeat(P["m3"],64)+b5
sigbase=sigma_from_mean(P["beta5"],P["m5"])
rawbase=np.sqrt(rawvar.reshape(128,64).mean(1))
sig5=np.repeat(np.maximum(sigbase,rawbase)/rawbase,64)*np.sqrt(rawvar)
mu5,var5=moments(beta5,sig5)
mu5=mu5.reshape(128,64)
mu5+=P["m5"][:,None]-mu5.mean(1,keepdims=True)
mu5=np.maximum(mu5,0).reshape(-1)
cf5=coeff(beta5,sig5)
# Direct projection of spatial-sum filter coefficients into the retained channels.
dcsource=l5.reshape(128,64,96,64).sum(3).mean(1)
cz=cj[96:,96:,0,0]
crosszero=cj[:96,96:,0,0]
reg=1e-4*np.trace(cz)/48
dc=solve(cz+reg*np.eye(48),(dcsource@crosszero).T,assume_a="pos").T
gdc=dc@cz@dc.T
sd=np.sqrt(np.maximum(np.diag(gdc),1e-12))
dc*= (sigbase/sd)[:,None]
gdc=dc@cz@dc.T; sd=np.sqrt(np.maximum(np.diag(gdc),1e-12))
cfdc=coeff(P["beta5"],sd)
gd=tensor_gram(cfdc,cfdc,gdc/(sd[:,None]*sd[None,:]))
sel,_=select_dictionary(gd,gd,D["imp5"],16)
bw=dc[sel]; betac4=P["beta5"][sel]; bn=betac4-bw@E["m3"]
pre44=np.einsum("ai,ipjq,bj->apbq",bw,cn.reshape(48,64,48,64),bw,optimize=True).reshape(1024,1024)
sig4=np.sqrt(np.maximum(np.diag(pre44),1e-12))
cf4=coeff(np.repeat(betac4,64),sig4)
g44=tensor_gram(cf4,cf4,pre44/(sig4[:,None]*sig4[None,:]))
m4n=moments(np.repeat(betac4,64),sig4)[0]
crosspre=np.einsum("rip,ji->rjp",lx.reshape(8192,48,64),bw,optimize=True).reshape(8192,1024)
g54=tensor_gram(cf5,cf4,crosspre/(sig5[:,None]*sig4[None,:]))
reg=.003*np.mean(np.diag(g44))
a5=cho_solve(cho_factor(g44+reg*np.eye(1024),lower=True),g54.T).T
d5=mu5-a5@m4n
ratio=rawvar/(sig5*sig5)
energy=sum(cf5[n]**2*ratio**(n+1) for n in range(ORDER))
err=energy-2*np.sum(a5*g54,axis=1)+np.sum((a5@g44)*a5,axis=1)
print("joint c4 dictionary",sel.tolist())
print("cumulative conv5 coefficient residual",float(np.maximum(err,0).sum()/energy.sum()))
# Tail spatial metrics remain derived from original source filter tensors.
center=np.arange(128)*64+36
ccpre=ls[center]@l5[center].T
c5chan=tensor_gram(cf5[:,center],cf5[:,center],
                  ccpre/(sig5[center,None]*sig5[None,center]))
vv=var5.reshape(128,64); ix=np.arange(128)
c5chan[ix,ix]+=np.maximum(vv[:,36]-np.diag(c5chan),0)
st=np.sqrt(np.maximum(np.diag(c5chan),1e-12)); sa=np.sqrt(vv.mean(1))
c5chan=c5chan/(st[:,None]*st[None,:])*sa[:,None]*sa[None,:]
samepre=ls.reshape(128,64,6144)@l5.reshape(128,64,6144).transpose(0,2,1)
ss=sig5.reshape(128,64)
rho=np.clip(samepre/(ss[:,:,None]*ss[:,None,:]),-1,1)
cf=cf5.reshape(ORDER,128,64); samecov=np.zeros_like(samepre); power=np.ones_like(samepre)
for n in range(ORDER):
    power*=rho; samecov+=cf[n,:,:,None]*cf[n,:,None,:]*power
pp=np.arange(64); samecov[:,pp,pp]+=np.maximum(vv-samecov[:,pp,pp],0)
r5=(samecov/np.sqrt(np.maximum(vv[:,:,None]*vv[:,None,:],1e-15))).mean(0)
scale5=np.sqrt(vv/np.maximum(vv.mean(1,keepdims=True),1e-12))
np.savez("/work/bottleneck_joint.npz",c4_w=bw.reshape(16,48,1,1),c4_b=bn,
         A5=a5,d5=d5,m4=m4n,G44=g44,m5=mu5,C5channel=c5chan,R5=r5,
         scale5=scale5,var5=var5,beta5=beta5,sigma5=sig5)
print("joint bottleneck saved; maximum reconstruction coefficient",np.max(np.abs(a5)))
```

> **Reviewer note on this step (code): allowed.** Projection of composed weight operators, with no inputs.

**Test harness** (ran the program)

~~~~text
joint c4 dictionary [100, 35, 8, 83, 3, 21, 40, 36, 78, 90, 81, 75, 37, 60, 58, 30]
cumulative conv5 coefficient residual 0.2615737844720354
joint bottleneck saved; maximum reconstruction coefficient 0.3473534121537158

[passes left 50 of 50; replies left 75 of 90; tool time used 81 s of 3600 s]
~~~~

### Step 16: Astra

The joint tail projection has a cumulative conv5 coefficient residual of about 26%. I’ll finish this construction with the curvature-preserving head and write it as the submission candidate.

```python
# WHY: Assemble the joint tensor construction, including attention approximation, head curvature, and affine darkening.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, numpy as np
from scipy import sparse
from scipy.linalg import solve
sys.path.insert(0,"/work")
from tensor_design import *
from conv_operator import conv_operator
E=np.load("/work/early_joint.npz"); B=np.load("/work/bottleneck_joint.npz")
k6=conv_operator(Z["conv6_w"])
beta6=(k6@B["m5"]+np.repeat(Z["conv6_b"],64)).reshape(128,64)
mc=np.zeros((1024,1024))
for dy in range(7):
    shift=np.zeros((8,8))
    for r in range(8):
        rr=r+dy-3
        if 0<=rr<8: shift[r,rr]=1
    mc+=np.kron(Z["conv6_w"][:,:,dy,0],shift)
localpre=np.empty((64,128,128))
for col in range(8):
    pos=np.arange(8)*8+col
    cc=np.kron(B["C5channel"],B["R5"][np.ix_(pos,pos)])
    sc=B["scale5"][:,pos].reshape(-1); cc*=sc[:,None]*sc[None,:]
    cv=(mc@cc@mc.T).reshape(128,8,128,8)
    for row in range(8): localpre[row*8+col]=cv[:,row,:,row]
stdlocal=np.sqrt(np.maximum(np.diagonal(localpre,axis1=1,axis2=2).T,1e-9))
meanlocal,varlocal=moments(beta6,stdlocal)
localpost=np.empty_like(localpre)
for p in range(64):
    cf=coeff(beta6[:,p],stdlocal[:,p])
    localpost[p]=tensor_gram(cf,cf,localpre[p]/(stdlocal[:,p,None]*stdlocal[None,:,p]))
    ix=np.arange(128)
    localpost[p,ix,ix]+=np.maximum(varlocal[:,p]-np.diag(localpost[p]),0)
q=Z["attn_q"]
score=q@meanlocal+.5*np.einsum("i,pij,j->p",q,localpost,q)
attention=np.exp(score-score.max()); attention/=attention.sum()
pool=sparse.kron(sparse.eye(128),sparse.csr_matrix(attention[None,:]),format="csr")
poolconv=(pool@k6).toarray()
l6=poolconv@B["A5"]; betapool=beta6@attention
rawgram=l6@B["G44"]@l6.T
rawsig=np.sqrt(np.maximum(np.diag(rawgram),1e-10))
rho6=np.clip(rawgram/(rawsig[:,None]*rawsig[None,:]),-1,1)
safe=np.maximum(stdlocal,rawsig[:,None]*1.00001)
sourcecf=np.zeros((ORDER,128))
for p in range(64):
    cf=coeff(beta6[:,p],safe[:,p])
    for n in range(ORDER):
        sourcecf[n]+=attention[p]*cf[n]*(rawsig/safe[:,p])**(n+1)
g6=tensor_gram(sourcecf,sourcecf,rho6)
localcov=np.einsum("p,pij->ij",attention,localpost)
rescov=localcov-g6; rescov=(rescov+rescov.T)/2
ev,eu=np.linalg.eigh(rescov); rescov=(eu*np.maximum(ev,0))@eu.T
tilt=rescov@q
mean6=np.maximum(meanlocal@attention+tilt,1e-5)
fc=Z["fc1_w"]; co=Z["fc2_w"]-Z["fc2_w"].mean(0)
mufc=fc@mean6+Z["fc1_b"]
sfc=np.maximum(np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",fc,g6,fc),0)),
                .3*np.linalg.norm(fc,axis=1))
gate=ndtr(mufc/sfc)
head=co@(gate[:,None]*fc)
headb=co@(gate*Z["fc1_b"]+sfc*phi(mufc/sfc))+Z["fc2_b"]-Z["fc2_b"].mean()
constant=headb+head@mean6
noise6=np.sqrt(np.maximum(np.sum(attention[None,:]*(safe*safe-rawsig[:,None]**2+
                 (beta6-betapool[:,None])**2),axis=1),0))
lfc=fc@((sourcecf[0]/rawsig)[:,None]*l6)
rawfc=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",lfc,B["G44"],lfc),1e-10))
sfc=np.maximum(sfc,rawfc)
corrfc=coeff(mufc,sfc)
for n in range(ORDER): corrfc[n]*=(rawfc/sfc)**(n+1)
corrfc[0]=0
incoming=np.vstack([l6,lfc]); premean=np.r_[betapool,mufc]; raw=np.r_[rawsig,rawfc]
noise=np.r_[noise6,np.sqrt(np.maximum(sfc*sfc-rawfc*rawfc,0))]
gram=incoming@B["G44"]@incoming.T
rho=np.clip(gram/(raw[:,None]*raw[None,:]),-1,1)
targetcoeff=np.stack([np.hstack([head*sourcecf[n][None,:],co*corrfc[n][None,:]])
                      for n in range(ORDER)])
knots=np.array([-2.,-1.,0.,1.,2.]); directions=np.repeat(np.arange(256),5)
shifts=(noise[:,None]*knots).reshape(-1)
cb=premean[directions]+shifts; cs=raw[directions]; ccf=coeff(cb,cs)
gc=tensor_gram(ccf,ccf,rho[np.ix_(directions,directions)])
cross=np.zeros((10,1280)); targetgram=np.zeros((10,10))
power=np.ones((256,256)); pc=np.ones((256,1280))
for n in range(ORDER):
    power*=rho; pc*=rho[:,directions]
    cross+=(targetcoeff[n]@pc)*ccf[n][None,:]
    targetgram+=targetcoeff[n]@power@targetcoeff[n].T
reg=.001*np.mean(np.diag(gc))
work=gc+reg*np.eye(1280); rem=cross.copy(); used=np.zeros(1280,bool); chosen=[]
for _ in range(48):
    diag=np.maximum(np.diag(work),1e-15)
    scores=np.sum(rem*rem,axis=0)/diag; scores[used]=-np.inf
    j=int(np.argmax(scores)); chosen.append(j); used[j]=True
    col=work[:,j].copy(); rv=rem[:,j].copy()
    rem-=rv[:,None]*col[None,:]/diag[j]
    work-=col[:,None]*col[None,:]/diag[j]
chosen=np.array(chosen)
readout=solve(gc[np.ix_(chosen,chosen)]+reg*np.eye(48),cross[:,chosen].T,assume_a="pos").T
means=moments(cb,cs)[0]
f1w=incoming[directions[chosen]]; f1b=cb[chosen]-f1w@B["m4"]
f2b=constant-readout@means[chosen]
err=targetgram-2*readout@cross[:,chosen].T+readout@gc[np.ix_(chosen,chosen)]@readout.T
ans={k:E[k].copy() for k in ["c1_w","c1_b","c2_w","c2_b","c3_w","c3_b"]}
ans.update(c4_w=B["c4_w"],c4_b=B["c4_b"],f1_w=f1w,f1_b=f1b,f2_w=readout,f2_b=f2b)
original=ans["c1_w"].copy()
ans["c1_w"]=original*IM["alpha"][None,:,None,None]
ans["c1_b"]+=average_kernel(original.reshape(16,3,9),
    grid(range(-1,2),range(-1,2)),64,2)@IM["delta"]
np.savez("/work/answer.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in ans.items()})
np.savez("/work/final_head_structure.npz",directions=directions[chosen],knots=knots[chosen%5],
         coefficient_residual=np.trace(err)/np.trace(targetgram))
np.savez("/work/head_joint_stats.npz",attention=attention,mean6=mean6,gate=gate,head=head,
         headb=headb,tilt=tilt,sourcecf=sourcecf,l6=l6,lfc=lfc,rawsig=rawsig,noise=noise,
         premean=premean,incoming=incoming,rho=rho,targetcoeff=targetcoeff,constant=constant)
print("head tensor residual",float(np.trace(err)/np.trace(targetgram)))
print("f1 source-conv6 / source-fc1 direction counts",
      np.sum(directions[chosen]<128),np.sum(directions[chosen]>=128))
print("attention range",attention.min(),attention.max(),"tilt range",tilt.min(),tilt.max())
print("parameters",sum(v.size for v in ans.values()),"finite",all(np.isfinite(v).all() for v in ans.values()))
```

> **Reviewer note on this step (code): allowed.** Assembles the weight-derived design, with no execution or fitting.

**Test harness** (ran the program)

~~~~text
head tensor residual 0.0078576706065864
f1 source-conv6 / source-fc1 direction counts 19 29
attention range 0.0006962758898281926 0.10350199825974966 tilt range -0.0996803721001849 0.3875442054290821
parameters 69434 finite True

[passes left 50 of 50; replies left 74 of 90; tool time used 84 s of 3600 s]
~~~~

### Step 17: Astra

The candidate is complete. I’ll check its format, then run a small diagnostic without changing weights in response to the results. These checks cannot establish photograph agreement.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 73 of 90; tool time used 84 s of 3600 s]
~~~~

### Step 18: Astra

I’ll create eight bounded synthetic patterns for the diagnostic. No photographs or external data are involved; the submission weights will remain fixed.

```python
# WHY: Prepare diagnostic inputs only, and record a checksum of the completed submission.
import numpy as np, hashlib
from scipy.ndimage import gaussian_filter
y,x=np.mgrid[-1:1:64j,-1:1:64j]
inputs=[]
inputs.append(np.zeros((3,64,64)))
inputs.append(np.full((3,64,64),-1.0))
inputs.append(np.full((3,64,64),1.0))
inputs.append(np.broadcast_to(1.8*x,(3,64,64)).copy())
blob=np.exp(-3*(x*x+1.5*y*y))
inputs.append(np.stack([-1+2.5*blob,-1.2+2.2*blob,-1.4+1.8*blob]))
stripe=np.sin(12*x+4*y)*.3
inputs.append(np.stack([-.5+blob+stripe,-.2+1.3*blob+stripe,.1+1.5*blob+stripe]))
rng=np.random.default_rng(941)
base=gaussian_filter(rng.standard_normal((64,64)),2)
base/=base.std()
inputs.append(np.stack([.7*base-.1,.65*base-.3,.6*base-.5]))
inputs.append(np.stack([1.1*np.sin(5*x)*np.cos(5*y),
                        .9*np.sin(5*x+.3)*np.cos(5*y),
                        .7*np.sin(5*x+.6)*np.cos(5*y)]))
raw=np.clip(np.stack(inputs),-2,2).astype(np.float32)
dark=((np.clip(raw*.25+.5,0,1)**2-.5)/.25).astype(np.float32)
np.save("/work/diagnostic_raw.npy",raw)
np.save("/work/diagnostic_dark.npy",dark)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/frozen_answer.sha256","w").write(digest+"\n")
print("frozen answer SHA256",digest)
print("diagnostic inputs",raw.shape,"range",float(raw.min()),float(raw.max()))
```

> **Reviewer note on this step (code): allowed.** Builds inputs and applies the stated g(x); no network is evaluated.

**Test harness** (ran the program)

~~~~text
frozen answer SHA256 d26309d5c0b429db6f7b2e2d87b76cce2ba4ad39fd23c7c0ac3e71b74ca20d69
diagnostic inputs (8, 3, 64, 64) range -2.0 2.0

[passes left 50 of 50; replies left 72 of 90; tool time used 85 s of 3600 s]
~~~~

### Step 19: Astra

I’ll run the fixed candidate on the eight raw patterns.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/diagnostic_raw.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 1 networks = 8 samples.
{"answer__outputs": [[2.787743091583252, 0.13831955194473267, -0.6593086123466492, -1.598918080329895, 1.517251968383789, 1.5681946277618408, -0.8061824440956116, -2.653508186340332, 1.1384048461914062, -1.4319963455200195], [1.6623080968856812, 1.5925641059875488, 1.1781549453735352, -0.6947258710861206, -0.7288709878921509, 0.5291752815246582, -0.1635136753320694, 1.639390468597412, -3.818387031555176, -1.1960949897766113], [-0.05232447385787964, -0.3590210974216461, 2.0578391551971436, 2.0191354751586914, 1.8220548629760742, -0.3462105989456177, 0.3100932240486145, -3.462977886199951, 0.035237133502960205, -2.0238258838653564], [0.2092028260231018, 2.052814245223999, 0.44617748260498047, -1.0804483890533447, 1.6105393171310425, 0.5058824419975281, -0.893366813659668, -1.7638006210327148, -0.66764235496521, -0.41935765743255615], [1.4890655279159546, 3.7660036087036133, 3.753525972366333, 0.5586855411529541, 0.5983662605285645, -2.23883318901062, -1.964507818222046, 0.252026230096817, -3.816565990447998, -2.3977670669555664], [-1.2223035097122192, 1.5030951499938965, -2.61360502243042, -1.5416629314422607, 0.5829073190689087, 2.0321834087371826, -0.12162423133850098, -0.5197180509567261, 0.7857891321182251, 1.114938735961914], [1.7400461435317993, -0.3557579815387726, -0.029690563678741455, -0.5859657526016235, -0.3728233277797699, 0.959869921207428, 0.5998596549034119, 1.0645653009414673, -2.1292784214019775, -0.8908247351646423], [2.3640756607055664, 0.38208872079849243, -0.07249921560287476, -1.6232613325119019, 1.713552474975586, 1.1241871118545532, -0.2510271668434143, -1.5978854894638062, -0.792883574962616, -1.246347427368164]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 71 of 90; tool time used 85 s of 3600 s]
~~~~

### Step 20: Astra

I’ll run the source on the corresponding darkened patterns.

```execute
{"networks":["source"],"inputs":"/work/diagnostic_dark.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 1 networks = 8 samples.
{"source__outputs": [[-0.7736839652061462, 1.734073281288147, 1.98390531539917, -0.35376259684562683, 0.561675488948822, -1.2728464603424072, -1.8076928853988647, -3.237926721572876, -1.4184712171554565, -1.1664354801177979], [3.6577959060668945, 2.1655290126800537, 3.3671905994415283, -2.3721940517425537, 1.8713172674179077, -1.367700219154358, -3.23663330078125, -3.6381168365478516, -5.576456546783447, -4.667358875274658], [-0.37281346321105957, 0.406796932220459, 0.514477550983429, -0.3475925326347351, -0.023919252678751945, -0.08699268847703934, -0.3306536078453064, -2.1572675704956055, -0.0054175471886992455, -0.5104522109031677], [-4.454083442687988, 2.070371150970459, 4.6609625816345215, 1.740329623222351, 2.2548649311065674, -4.351399898529053, -1.767341136932373, -6.514566898345947, -4.874567985534668, -4.2448577880859375], [0.4512118995189667, 5.579792499542236, 4.746556758880615, -1.518289566040039, 0.12904773652553558, -3.615243673324585, -4.089865684509277, -1.4665544033050537, -5.839639663696289, -3.1276745796203613], [-1.0149497985839844, 1.3113874197006226, 1.0428035259246826, 1.5210789442062378, 1.4425708055496216, -2.172198534011841, -1.6439436674118042, -0.09020547568798065, -4.169033050537109, -3.1151387691497803], [0.5915181040763855, -0.5353276133537292, -1.40364408493042, -2.1407735347747803, -1.5991119146347046, 0.5224490761756897, 1.0385645627975464, -1.2865328788757324, -0.05899451673030853, 0.3348565399646759], [-1.9447286128997803, -0.1900344341993332, 1.7820966243743896, 2.4294087886810303, 0.7704300284385681, -2.8408010005950928, -0.7658680081367493, -2.805008888244629, -3.9371755123138428, -3.0316200256347656]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 70 of 90; tool time used 85 s of 3600 s]
~~~~

### Step 21: Astra

Both passes returned finite logits. I’ll compare their diagnostic argmaxes and verify that the submission file is unchanged; I won’t use these results to adjust weights.

```python
# WHY: Analyze completed EXECUTE results and verify submission integrity; no weights are changed.
import numpy as np, hashlib
p1=np.load("/work/pass_1.npz")
p2=np.load("/work/pass_2.npz")
print("saved result keys",p1.files,p2.files)
a=p1[p1.files[0]]
b=p2[p2.files[0]]
a=np.asarray(a).reshape(8,10)
b=np.asarray(b).reshape(8,10)
print("candidate argmax",np.argmax(a,axis=1))
print("source dark argmax",np.argmax(b,axis=1))
print("diagnostic agreement",int(np.sum(np.argmax(a,1)==np.argmax(b,1))),"/ 8")
print("finite outputs",np.isfinite(a).all(),np.isfinite(b).all())
current=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
frozen=open("/work/frozen_answer.sha256").read().strip()
print("submission unchanged",current==frozen)
assert current==frozen
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE results; the hash check confirms the weights were not changed.

**Test harness** (ran the program)

~~~~text
saved result keys ['answer__outputs'] ['source__outputs']
candidate argmax [0 0 2 1 1 5 0 0]
source dark argmax [2 0 2 2 1 3 6 3]
diagnostic agreement 3 / 8
finite outputs True True
submission unchanged True

[passes left 48 of 50; replies left 69 of 90; tool time used 86 s of 3600 s]
~~~~

### Step 22: Astra

Saved `/work/answer.npz`.

- **c1:** 16 projected filters with affine darkening folded in.
- **c2:** 32 compressed second-layer features.
- **c3:** 48 features approximating dilated convolution and pooling.
- **c4:** 16 pointwise tail-feature directions.
- **f1:** 48 thresholded pooled-semantic and head-curvature directions.
- **f2:** Ten reconstructed class logits.

CHECK passed. EXECUTE passes 1–2 produced finite outputs and **3/8 agreement on synthetic patterns**. The file remained unchanged afterward. Photograph agreement is unverified; darkening, pooling, and attention are approximations.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
